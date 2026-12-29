"""저장된 Validation 점수로 c3 점수를 세 가지로 살펴본다. 학습 없음, GPU 없음, 읽기만 함, test 는 쓰지 않음.

  1. c3 점수만으로 다시 재기: 인기도가 비슷한 (정답, 오답) 쌍에서 더 흔한 c3 에 높은 점수를 준 비율을
     전체 점수(c1+c2+c3), c1+c2 점수, c3 점수로 각각 잰다. 쌍의 정의는 popularity_c3_v1 과 같다.
  2. c3 점수 깎기:      S' = c1 + c2 + c3 − β · log(c3 Train 정답 횟수 + 1)
  3. c3 비중 줄이기:    S' = c1 + c2 + w · c3          (2 와 비교하기 위한 것)

β 와 w 는 seed 평균 Validation Top-1 이 가장 높은 값으로 고른다. 고른 값이 우연인지 보려고, Validation 을 시간순으로
반으로 나눠 한쪽에서 고르고 다른 쪽에서 잰 Top-1 도 낸다. 동점이면 1/(동점 수) 로 센다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / d) for d in ("popularity_c3_v1", "soft_target_diag_v1", "v2_yeomin_rerun")]
from analyze_test import load_clicks  # noqa: E402
from measure_popularity_c3 import answer_pairs, popularity  # noqa: E402
from val_bias import load_pred, pct, train_counts  # noqa: E402

BETAS = [0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
WEIGHTS = [1, 0.9, 0.75, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.1, 0]
LP = ["c1_log_prob", "c2_log_prob", "c3_log_prob"]
TOL = 1e-6


def top_share(score: np.ndarray) -> np.ndarray:
    """행마다 1등 후보에 1, 나머지 0. 동점이면 나눠 갖는다."""
    top = score >= score.max(1, keepdims=True) - TOL
    return top / top.sum(1, keepdims=True)


def load(path: str, val_ids: set):
    d = load_pred(Path(path), val_ids)
    x = pd.read_parquet(path, columns=["sample_index", "article_id", "impression_time", "candidate_score", *LP])
    x = x.sort_values(["sample_index", "article_id"]).reset_index(drop=True)
    if d.duplicated(["sample_index", "article_id"]).any():
        sys.exit(f"한 행에 같은 기사가 두 번 있음: {path}")
    d["impression_time"] = pd.to_datetime(x.impression_time)
    s = x[LP].to_numpy(dtype=float)
    if d.impression_time.isna().any() or not np.isfinite(s).all():
        sys.exit(f"시각이나 점수가 비어 있음: {path}")
    if np.abs(s.sum(1) - x.candidate_score.to_numpy(dtype=float)).max() > 1e-3:
        sys.exit(f"c1+c2+c3 점수의 합이 저장된 전체 점수와 다름: {path}")
    pick = d.is_top1.to_numpy(dtype=float).reshape(-1, 5)
    key = d[["sample_index", "impression_id", "article_id", "label", "impression_time", "c1", "c2", "c3"]]
    return key, s.reshape(-1, 5, 3), pick


def sweep(scores: list, f, values: list, label: np.ndarray) -> np.ndarray:
    """[값, seed, 행] 맞힘."""
    return np.stack([np.stack([(top_share(f(s, v)) * label).sum(1) for s in scores]) for v in values])


def summarize(hit: np.ndarray, values: list, early: np.ndarray) -> dict:
    """values[0] 이 원래 점수다."""
    by = hit.mean(2)                                    # [값, seed]
    m = by.mean(1)
    b = int(m.argmax())
    # 한쪽 절반에서 고르고 다른 쪽에서 잰다
    held = np.zeros(hit.shape[1:])
    chosen = {}
    for name, fit in (("앞 절반에서 고름", early), ("뒤 절반에서 고름", ~early)):
        k = int(hit[:, :, fit].mean((1, 2)).argmax())
        chosen[name] = values[k]
        held[:, ~fit] = hit[k][:, ~fit]
    return {"값별 Top-1": {str(v): {"평균": float(m[i]), "seed 별": by[i].tolist()} for i, v in enumerate(values)},
            "고른 값": values[b], "고른 값이 끝값": b == len(values) - 1, "Top-1": float(m[b]), "원래와 차이": float(m[b] - m[0]),
            "seed 별 차이": (by[b] - by[0]).tolist(),
            "반씩 나눠 확인": {**chosen, "Top-1": float(held.mean()), "원래와 차이": float(held.mean() - m[0]),
                         "seed 별 차이": (held.mean(1) - by[0]).tolist()}}


def detail(scores: list, f, v, label, cnt) -> dict:
    """드문 c3 와 흔한 c3 가 정답인 행의 Top-1, 가장 흔한 c3 후보를 고른 비율."""
    pick = np.mean([top_share(f(s, v)) for s in scores], axis=0)
    hit, ans = (pick * label).sum(1), (cnt * label).sum(1)
    top = cnt == cnt.max(1, keepdims=True)
    one = (top.sum(1) == 1) & (cnt.max(1) > 0)
    mean = lambda x: float(x.mean()) if len(x) else None
    return {"정답 c3 가 100회 미만": {"행": int((ans < 100).sum()), "Top-1": mean(hit[ans < 100])},
            "정답 c3 가 100회 이상": {"행": int((ans >= 100).sum()), "Top-1": mean(hit[ans >= 100])},
            "가장 흔한 c3 후보": {"행": int(one.sum()), "정답이었던 비율": mean((label * top)[one].sum(1)),
                             "모델이 고른 비율": mean((pick * top)[one].sum(1))}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--pred", action="append", required=True, help="같은 모델의 seed 별 예측. 이름=파일 (여러 번)")
    ap.add_argument("--window-hours", type=float, default=12.0)
    ap.add_argument("--similar", type=float, default=0.2)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if "test" in a.val.name.lower():
        sys.exit(f"test 파일은 쓰지 않습니다: {a.val}")
    if a.out.exists():
        sys.exit(f"이미 있음 (덮어쓰지 않음): {a.out}")
    if any("=" not in p for p in a.pred):
        sys.exit("--pred 는 이름=파일 형식이어야 합니다")
    preds = dict(p.split("=", 1) for p in a.pred)
    if len(preds) != len(a.pred):
        sys.exit("--pred 이름이 겹칩니다")

    val_ids = set(pd.read_parquet(a.val, columns=["impression_id"]).impression_id.astype(str))
    c3_count = train_counts(a.exp)["c3"]
    base, scores, picks = None, [], []
    for name, p in preds.items():
        key, s, pick = load(p, val_ids)
        if base is None:
            base = key
        elif not key.equals(base):
            sys.exit(f"{name} 의 후보가 첫 번째 예측과 다름: {p}")
        scores.append(s)
        picks.append(pick)
    label = base.label.to_numpy().astype(int).reshape(-1, 5)
    cnt = base.c3.map(c3_count).fillna(0).to_numpy().astype(np.int64).reshape(-1, 5)
    t = base.impression_time.to_numpy().astype("datetime64[s]").astype(np.int64)
    row_t = t.reshape(-1, 5)[:, 0]
    early = np.zeros(len(row_t), dtype=bool)
    early[np.argsort(row_t, kind="stable")[:len(row_t) // 2]] = True

    res = {"validation": str(a.val), "행": len(label), "모델": list(preds),
           "저장된 1등 기준 Top-1": {n: float((k * label).sum(1).mean()) for n, k in zip(preds, picks)}}
    print(f"\nValidation 행 {len(label):,} · 저장된 1등 기준 Top-1: "
          + " · ".join(f"{n} {pct(v)}" for n, v in res["저장된 1등 기준 Top-1"].items()))

    print("클릭 기록 읽는 중 ...", flush=True)
    pop = popularity(base.article_id.to_numpy().astype(np.int64), t, load_clicks(a.raw),
                     int(a.window_hours * 3600)).reshape(-1, 5)
    print("\n==== 1. 더 흔한 c3 쪽에 높은 점수를 준 비율 (어떤 점수로 비교하나)")
    r1 = res["1. 어떤 점수가 쏠렸나"] = {}
    for part, f in (("c1+c2+c3", lambda s: s.sum(2)), ("c1+c2", lambda s: s[:, :, :2].sum(2)), ("c3 만", lambda s: s[:, :, 2])):
        per = {n: answer_pairs(cnt, pop, label, f(s), a.similar) for n, s in zip(preds, scores)}
        r1[part] = per
        for kind in ("인기도가 비슷한 쌍", "전체 쌍"):
            v = [per[n][kind]["모델이 더 흔한 코드에 높은 점수"] for n in preds]
            g = per[next(iter(preds))][kind]
            if g["쌍"]:
                print(f" {part:<9} {kind} {g['쌍']:,}: 실제 정답 {pct(g['정답이 더 흔한 코드'])}"
                      f" · 모델 평균 {pct(np.mean(v))} (" + " · ".join(f"{n} {pct(x)}" for n, x in zip(preds, v)) + ")")

    pen = np.log1p(cnt)
    ways = {"2. c3 점수 깎기": ("β", BETAS, lambda s, v: s.sum(2) - v * pen),
            "3. c3 비중 줄이기": ("w", WEIGHTS, lambda s, v: s[:, :, 0] + s[:, :, 1] + v * s[:, :, 2])}
    d0 = res["원래 점수"] = detail(scores, ways["2. c3 점수 깎기"][2], 0, label, cnt)
    signed = lambda xs: " · ".join(f"{x:+.2%}" for x in xs)
    for name, (sym, values, f) in ways.items():
        r = summarize(sweep(scores, f, values, label), values, early)
        r["자세히"] = detail(scores, f, r["고른 값"], label, cnt)
        res[name] = r
        print(f"\n==== {name} (첫 줄이 원래 점수)")
        for v in values:
            x = r["값별 Top-1"][str(v)]
            print(f"  {sym} = {v:<5} {pct(x['평균'])}  ({' · '.join(pct(y) for y in x['seed 별'])})" + ("  ← 고름" if v == r["고른 값"] else ""))
        print(f"  고른 값: 원래와 차이 {r['원래와 차이']:+.2%} (seed 별 {signed(r['seed 별 차이'])})"
              + ("  ※ 가장 끝값이라 더 넓게 봐야 함" if r["고른 값이 끝값"] else ""))
        h = r["반씩 나눠 확인"]
        print(f"  반씩 나눠 확인: {sym} = {h['앞 절반에서 고름']}, {h['뒤 절반에서 고름']} → Top-1 {pct(h['Top-1'])},"
              f" 원래와 차이 {h['원래와 차이']:+.2%} (seed 별 {signed(h['seed 별 차이'])})")
        for k in ("정답 c3 가 100회 미만", "정답 c3 가 100회 이상"):
            print(f"  {k} ({d0[k]['행']:,}행): {pct(d0[k]['Top-1'])} → {pct(r['자세히'][k]['Top-1'])}")
        k = "가장 흔한 c3 후보"
        print(f"  {k}를 고른 비율: {pct(d0[k]['모델이 고른 비율'])} → {pct(r['자세히'][k]['모델이 고른 비율'])}"
              f" (실제 정답 {pct(d0[k]['정답이었던 비율'])})")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {a.out}\nC3_ADJUST_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
