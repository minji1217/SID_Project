"""'기사 인기도' 와 '그 기사 코드의 Train 정답 횟수' 가 얼마나 같이 움직이는지 잰다.
학습 없음 · GPU 없음 · 읽기만 함 · Validation 만 사용 (test 는 쓰지 않음).

    python measure_popularity_c3.py --exp <후보 실험 폴더> --val <validation 앞 절반 파일> --raw <data/raw> \
        --pred base=<기준 val 예측.parquet> [--pred m2=<...>] --out <새 결과.json>

두 값
  인기도    = 노출 시각 바로 전 N시간(기본 12) 동안 전체 사용자가 그 기사를 클릭한 횟수. 기사와 시각마다 다르다.
  코드 횟수 = Train 정답 기사의 코드로 나온 횟수. 코드마다 하나로 고정이다. c3 와 (c1,c2) 를 각각 본다.
  (정의는 v2_yeomin_rerun/popularity_fusion.py, soft_target_diag_v1/val_bias.py 와 같다)

재는 것
  1. 후보 5개 중 '코드가 가장 흔한 기사' 와 '인기도가 가장 높은 기사' 가 같은 비율. 관계가 없으면 20%.
     동점이면 그중 하나를 무작위로 고른다고 보고 기대값으로 센다.
  2. 후보 두 개씩 비교해서 '코드가 더 흔한 쪽이 인기도도 더 높은' 비율. 관계가 없으면 50%.
     두 기사가 모두 Train 에 있던 기사일 때 / 모두 새 기사일 때로도 나눠 본다. 순위상관(행 안에서 계산한 평균)도 같이 낸다.
  3. 인기도가 비슷한 (정답, 오답) 쌍에서
       정답이 더 흔한 코드였던 비율   → 50% 에 가까우면, 인기도가 같을 때 코드가 흔한지는 정답을 맞히는 데 도움이 안 된다
       모델이 더 흔한 코드에 높은 점수를 준 비율 → 위 비율보다 높으면, 인기도로 설명되지 않는 쏠림이 있다
     '비슷하다' = log(1+클릭 수) 차이가 --similar 이하 (기본 0.2, 약 1.2배 이내).
  4. 코드가 가장 흔한 후보(하나뿐인 행)를 그 후보의 인기도 순위(1~5위)로 나눠, 정답이었던 비율과 모델이 고른 비율을 비교.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "soft_target_diag_v1"), str(HERE.parent / "v2_yeomin_rerun")]
from analyze_test import load_clicks  # noqa: E402
from val_bias import TRAIN_REL, UNITS, code_key, list_col, load_pred, pct, train_counts  # noqa: E402

PAIRS = np.array(list(combinations(range(5), 2)))   # 후보 5개에서 나오는 10쌍


def popularity(ids: np.ndarray, t: np.ndarray, clicks: dict, window_s: int) -> np.ndarray:
    """노출 시각 t 바로 전 window_s 초 동안의 클릭 수. t 와 같은 시각의 클릭은 넣지 않는다."""
    out = np.zeros(len(ids), dtype=np.int64)
    for a, idx in pd.Series(np.arange(len(ids))).groupby(ids).groups.items():
        arr = clicks.get(a)
        if arr is not None:
            i = np.asarray(idx)
            out[i] = np.searchsorted(arr, t[i], "left") - np.searchsorted(arr, t[i] - window_s, "left")
    return out


def ratio(num: float, den: int):
    return float(num / den) if den else None


def same_top(code: np.ndarray, pop: np.ndarray) -> dict:
    """1. 가장 흔한 코드와 가장 높은 인기도가 같은 후보인 비율. 5개가 모두 같은 값인 행은 뺀다."""
    ok = (code.max(1) > code.min(1)) & (pop.max(1) > pop.min(1))
    A, B = code[ok] == code[ok].max(1, keepdims=True), pop[ok] == pop[ok].max(1, keepdims=True)
    hit = (A & B).sum(1) / (A.sum(1) * B.sum(1))
    return {"행": int(ok.sum()), "같은 비율": ratio(hit.sum(), len(hit)), "관계가 없을 때": 0.2}


def pair_agree(code: np.ndarray, pop: np.ndarray, use: np.ndarray | None = None) -> dict:
    """2. 후보 두 개 중 코드가 더 흔한 쪽이 인기도도 더 높은 비율. 어느 한쪽이라도 같은 쌍은 뺀다."""
    i, j = PAIRS[:, 0], PAIRS[:, 1]
    dc, dp = code[:, i] - code[:, j], pop[:, i] - pop[:, j]
    ok = (dc != 0) & (dp != 0)
    if use is not None:
        ok &= use[:, i] & use[:, j]
    return {"쌍": int(ok.sum()), "같은 방향 비율": ratio((np.sign(dc) == np.sign(dp))[ok].sum(), int(ok.sum())),
            "관계가 없을 때": 0.5}


def rank5(x: np.ndarray) -> np.ndarray:
    """행 안 순위 (작은 값부터 1, 동점은 평균 순위)."""
    less = (x[:, None, :] < x[:, :, None]).sum(2)
    equal = (x[:, None, :] == x[:, :, None]).sum(2)
    return less + (equal + 1) / 2


def rank_corr(code: np.ndarray, pop: np.ndarray):
    a, b = rank5(code) - 3.0, rank5(pop) - 3.0          # 순위 평균은 늘 3
    den = np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
    ok = den > 0
    return ratio(((a * b).sum(1)[ok] / den[ok]).sum(), int(ok.sum()))


def answer_pairs(code, pop, label, score, similar: float) -> dict:
    """3. (정답, 오답) 쌍. 코드 횟수가 같은 쌍은 뺀다. 모델 점수가 같으면 0.5 로 센다."""
    n = len(code)
    p = label.argmax(1)
    r = np.arange(n)
    neg = label == 0
    dc = (code[r, p][:, None] - code)[neg]               # 정답 − 오답
    dl = np.abs(np.log1p(pop[r, p])[:, None] - np.log1p(pop))[neg]
    ds = (score[r, p][:, None] - score)[neg]
    out = {}
    for name, m in (("전체 쌍", dc != 0), ("인기도가 비슷한 쌍", (dc != 0) & (dl <= similar + 1e-12))):
        k = int(m.sum())
        model = np.where(ds[m] == 0, 0.5, np.sign(ds[m]) == np.sign(dc[m]))
        out[name] = {"쌍": k, "정답이 더 흔한 코드": ratio((dc[m] > 0).sum(), k),
                     "모델이 더 흔한 코드에 높은 점수": ratio(model.sum(), k)}
    return out


def by_pop_rank(code, pop, label, pick) -> dict:
    """4. 가장 흔한 코드 후보를 인기도 순위로 나눔. 순위 = 1 + 그보다 인기도가 높은 후보 수 (동점이면 같은 순위)."""
    top = code == code.max(1, keepdims=True)
    ok = (top.sum(1) == 1) & (code.max(1) > 0)
    r = np.arange(len(code))
    k = top.argmax(1)
    rank = 1 + (pop > pop[r, k][:, None]).sum(1)
    out = {}
    for g in ["전체", 1, 2, 3, 4, 5]:
        m = ok if g == "전체" else ok & (rank == g)
        c = int(m.sum())
        out["전체" if g == "전체" else f"{g}위"] = {
            "행": c, "정답이었던 비율": ratio(label[r, k][m].sum(), c), "모델이 고른 비율": ratio(pick[r, k][m].sum(), c)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=Path, required=True, help="후보 실험 폴더 (SID, Train 후보 파일)")
    ap.add_argument("--val", type=Path, required=True, help="validation 앞 절반 파일 (예측에 쓴 것)")
    ap.add_argument("--raw", type=Path, required=True, help="원본 폴더 (train, validation 의 behaviors.parquet)")
    ap.add_argument("--pred", action="append", required=True, help="이름=예측 parquet (여러 번)")
    ap.add_argument("--window-hours", type=float, default=12.0)
    ap.add_argument("--similar", type=float, default=0.2, help="인기도가 비슷하다고 볼 log(1+클릭 수) 차이")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.window_hours <= 0 or a.similar < 0:
        sys.exit("--window-hours 는 0 보다 크고 --similar 는 0 이상이어야 합니다")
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
    cnt = train_counts(a.exp)
    tr = a.exp / TRAIN_REL
    seen = np.union1d(np.unique(list_col(tr, "candidate_article_ids").astype(np.int64)),
                      np.unique(list_col(tr, "history_article_ids").astype(np.int64)))

    # 후보, 라벨, 시각은 모델마다 같아야 한다. 점수와 고른 후보만 다르다.
    base, model = None, {}
    for name, p in preds.items():
        d = load_pred(Path(p), val_ids)
        x = pd.read_parquet(p, columns=["sample_index", "article_id", "impression_time", "candidate_score"])
        x = x.sort_values(["sample_index", "article_id"]).reset_index(drop=True)
        if d.duplicated(["sample_index", "article_id"]).any():
            sys.exit(f"한 행에 같은 기사가 두 번 있음: {p}")
        d["impression_time"] = pd.to_datetime(x.impression_time)
        if d.impression_time.isna().any() or not np.isfinite(x.candidate_score.to_numpy(dtype=float)).all():
            sys.exit(f"시각이나 점수가 비어 있음: {p}")
        key = d[["sample_index", "impression_id", "article_id", "label", "impression_time", "c1", "c2", "c3"]]
        if base is None:
            base = key
        elif len(key) != len(base) or not key.equals(base):
            sys.exit(f"{name} 의 후보가 첫 번째 예측과 다름: {p}")
        model[name] = (x.candidate_score.to_numpy(dtype=float).reshape(-1, 5), d.is_top1.to_numpy(dtype=float).reshape(-1, 5))

    print("클릭 기록 읽는 중 ...", flush=True)
    clicks = load_clicks(a.raw)
    ids = base.article_id.to_numpy().astype(np.int64)
    t = base.impression_time.to_numpy().astype("datetime64[s]").astype(np.int64)
    pop = popularity(ids, t, clicks, int(a.window_hours * 3600)).reshape(-1, 5)
    old = np.isin(ids, seen).reshape(-1, 5)
    label = base.label.to_numpy().astype(int).reshape(-1, 5)

    res = {"validation": str(a.val), "행": int(len(pop)), "인기도 시간(시간)": a.window_hours, "비슷한 인기도 기준": a.similar,
           "인기도가 0 인 후보 비율": float((pop == 0).mean()), "새 기사 후보 비율": float((~old).mean()),
           "정답 중 새 기사 비율": float((~old)[label == 1].mean()),
           "클릭 기록": int(sum(len(v) for v in clicks.values())),
           "인기도 중앙값": {"정답": float(np.median(pop[label == 1])), "오답": float(np.median(pop[label == 0]))},
           "인기도가 0 인 비율": {"정답": float((pop[label == 1] == 0).mean()), "오답": float((pop[label == 0] == 0).mean())},
           "Top-1": {n: float(k[label == 1].mean()) for n, (_, k) in model.items()}, "단위": {}}
    print(f"\nValidation 행 {len(pop):,} · 새 기사 후보 {pct(res['새 기사 후보 비율'])} · 클릭이 0 인 후보 {pct(res['인기도가 0 인 후보 비율'])}")
    m0, z0 = res["인기도 중앙값"], res["인기도가 0 인 비율"]
    print(f"클릭 기록 {res['클릭 기록']:,}개 · 인기도 중앙값 정답 {m0['정답']:.0f}, 오답 {m0['오답']:.0f}"
          f" · 클릭 0 비율 정답 {pct(z0['정답'])}, 오답 {pct(z0['오답'])}")
    print("Top-1: " + " · ".join(f"{n} {pct(v)}" for n, v in res["Top-1"].items()) + "  (이미 아는 값과 같은지 확인)")

    for u, cols in UNITS.items():
        code = pd.Series(code_key(base, cols)).map(cnt[u]).fillna(0).to_numpy().astype(np.int64).reshape(-1, 5)
        r = {"1. 가장 흔한 코드 = 가장 인기 있는 기사": same_top(code, pop),
             "2. 두 후보 비교": {"전체": pair_agree(code, pop), "둘 다 Train 기사": pair_agree(code, pop, old),
                            "둘 다 새 기사": pair_agree(code, pop, ~old)},
             "2. 순위상관 평균": rank_corr(code, pop), "모델": {}}
        for n, (s, k) in model.items():
            r["모델"][n] = {"3. 정답과 오답 쌍": answer_pairs(code, pop, label, s, a.similar),
                          "4. 가장 흔한 코드 후보의 인기도 순위별": by_pop_rank(code, pop, label, k)}
        res["단위"][u] = r

        o = r["1. 가장 흔한 코드 = 가장 인기 있는 기사"]
        print(f"\n==== {u}\n 1. 가장 흔한 {u} 후보와 가장 인기 있는 후보가 같음: {pct(o['같은 비율'])} (관계 없으면 20%) · {o['행']:,}행")
        print(" 2. 더 흔한 쪽이 인기도도 높음 (관계 없으면 50%): " + " · ".join(
            f"{k} {pct(v['같은 방향 비율'])} ({v['쌍']:,}쌍)" for k, v in r["2. 두 후보 비교"].items()))
        c = r["2. 순위상관 평균"]
        print(f"    순위상관 평균: {'-' if c is None else format(c, '.3f')} (관계 없으면 0)")
        for n, m in r["모델"].items():
            for k, v in m["3. 정답과 오답 쌍"].items():
                print(f" 3. [{n}] {k} {v['쌍']:,}: 정답이 더 흔함 {pct(v['정답이 더 흔한 코드'])}"
                      f" · 모델이 더 흔한 쪽에 높은 점수 {pct(v['모델이 더 흔한 코드에 높은 점수'])}")
            for k, v in m["4. 가장 흔한 코드 후보의 인기도 순위별"].items():
                print(f" 4. [{n}] 인기도 {k:>3} {v['행']:>8,}행: 정답 {pct(v['정답이었던 비율'])} · 모델이 고름 {pct(v['모델이 고른 비율'])}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {a.out}\nPOPULARITY_C3_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
