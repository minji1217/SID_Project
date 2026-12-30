"""여섯 모델의 저장된 점수에 GRUT 식 인기도를 똑같은 방법으로 더해 비교한다 (학습 · GPU 없음, 읽기만).

  최종 점수 = 모델 점수 / 크기 + λ · 인기도
  인기도 = ln(1 + 노출 직전 12시간 클릭 수 / 같은 12시간에 전체 기사 중 가장 많은 클릭 수)     (GRUT 논문 식 9 · 10. 창 길이만 우리에게 맞춤)
  크기 = 그 모델의 Validation 문제 안 후보 점수 표준편차의 평균. 모델마다 점수 단위가 달라 같은 λ 후보표를 쓰려고 나눈다 (순위는 안 바뀜)
  λ = 모델 · seed 마다 Validation 앞 절반 Top-1 이 가장 높은 값 (같으면 작은 쪽). 모두 고른 뒤에 Test 를 한 번 잰다
  SID 모델 점수 = c1 + c2 + w · c3.  기준 · 실험 1 · 실험 2 는 w = 0.25 (Validation 에서 정한 값), 참고로 w = 1
  TIGER = RQ-VAE 부터 공개 코드로 만든 순수 TIGER. 점수도 원래대로 w = 1, 참고로 w = 0.25
  클릭 수 = 모든 사용자의 클릭, [노출 시각 − 12시간, 노출 시각). 그 노출의 클릭과 나중 클릭은 들어가지 않는다
  TIGER 말고는 모두 같은 문제 · 같은 후보 5개로 잰다. 후보가 다르거나 빠진 문제가 1% 를 넘으면 멈춘다
  TIGER 는 SID 가 달라 후보 파일이 따로다 (같은 규칙 · 같은 seed 로 만듦). 그래서 인기도만 쓴 값도 TIGER 문제로 따로 재서 뺀다
결과 (이미 있으면 멈춤): picks.json (Test 를 보기 전에 저장), result.json, per_seed.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v2_yeomin_rerun"))
from popularity_fusion import metrics  # noqa: E402
from popularity_window import BIG, counts  # noqa: E402
from surge_fusion import load_click_log, to_s  # noqa: E402

SEEDS = (42, 123, 2026)
W_MAIN, W_REF = 0.25, 1.0
LP = ["c1_log_prob", "c2_log_prob", "c3_log_prob"]
WINDOW_H = 12.0
LAMS = [0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100, 200, 500]     # 모든 모델이 같은 후보표
KEY = 10 ** 9                       # 문제 번호 = impression_id · KEY + 정답 기사 (기사 번호 < 1e9)
MIN_COMMON = 0.99
WAYS = ("그대로", "+인기도")
O = "data/output"
V2 = f"{O}/fixedcluster_v1/v2"
RUN, PURE = "c2fixed_a0p5_g1_s42", "tigerrq_s42"          # 후보 폴더: 공통, 순수 TIGER
# 이름: (SID 모델인가, Validation 점수, Test 점수)
MODELS = {
    "기준": (True, f"{O}/soft_target_diag_v1/valpred/base_seed{{seed}}.parquet", f"{O}/c2_fixed_v1/transformer/a0p5_g1_seed{{seed}}/test_candidate_scores.parquet"),
    "실험 1": (True, f"{O}/codebook_vector_v1/a0p5_g1_init_seed{{seed}}/val_pred.parquet", f"{O}/codebook_both_v1/test/init_seed{{seed}}.parquet"),
    "실험 2": (True, f"{O}/codebook_vector_v1/a0p5_g1_freeze_seed{{seed}}/val_pred.parquet", f"{O}/codebook_both_v1/test/freeze_seed{{seed}}.parquet"),
    "TIGER": (True, f"{O}/popularity_compare_v1/tiger_pure_val/seed{{seed}}.parquet", f"{V2}/tiger/{PURE}_seed{{seed}}_v1cfg/test_candidate_scores.parquet"),
    "NAML": (False, f"{V2}/naml/{RUN}_a_sublast_fix/final/best_seed{{seed}}/val_candidate_scores.parquet", f"{V2}/naml/{RUN}_a_sublast_fix/final/best_seed{{seed}}/test_candidate_scores.parquet"),
    "NRMS": (False, f"{V2}/nrms/{RUN}_ts_fix/final/best_seed{{seed}}/val_candidate_scores.parquet", f"{V2}/nrms/{RUN}_ts_fix/final/best_seed{{seed}}/test_candidate_scores.parquet"),
}
SPLIT = {"val": "validation_sequences_1pos4neg_half.parquet", "test": "test_sequences_1pos4neg.parquet"}
# 지금까지 보고한 Test Top-1 (인기도 없음). 다시 잰 '그대로' 값과 맞는지 보기만 한다
REPORTED = {("기준", 0.25): 30.48, ("실험 1", 0.25): 31.27, ("실험 2", 0.25): 31.61, ("기준", 1.0): 28.87, ("실험 1", 1.0): 30.13,
            ("실험 2", 1.0): 30.82, ("TIGER", 1.0): 20.27, ("NAML", None): 29.37, ("NRMS", None): 26.24}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def groups(models: list[str]) -> dict[str, list[str]]:
    """후보 폴더 → 그 후보로 잰 모델들."""
    g = {RUN: [m for m in models if m != "TIGER"], PURE: [m for m in models if m == "TIGER"]}
    return {k: v for k, v in g.items() if v}


def needed(root: Path, exps: Path, raw: Path, models: list[str]) -> list[Path]:
    fs = [exps / g / "split" / f for g in groups(models) for f in SPLIT.values()] + [raw / s / "behaviors.parquet" for s in ("train", "validation")]
    return fs + [root / t.format(seed=s) for m in models for t in MODELS[m][1:] for s in SEEDS]


def questions(path: Path) -> dict:
    """후보 파일 → 문제 번호 순서로 정렬한 문제들 (후보는 기사 번호 순)."""
    d = pd.read_parquet(path, columns=["impression_id", "impression_time", "candidate_article_ids", "candidate_labels"])
    art = np.stack(d.candidate_article_ids.to_numpy()).astype(np.int64)
    y = np.stack(d.candidate_labels.to_numpy()).astype(np.int64)
    if art.shape[1] != 5 or (y.sum(1) != 1).any():
        sys.exit(f"후보 5개 · 정답 1개가 아닌 문제가 있음: {path}")
    k = d.impression_id.astype(np.int64).to_numpy() * KEY + (art * y).sum(1)
    if len(np.unique(k)) != len(k):
        sys.exit(f"같은 문제 (노출 + 정답) 가 두 번 있음: {path}")
    o, c = np.argsort(k), np.argsort(art, 1)
    return {"key": k[o], "art": np.take_along_axis(art, c, 1)[o], "y": np.take_along_axis(y, c, 1)[o], "t": to_s(d.impression_time)[o]}


def aligned(path: Path, q: dict, sid: bool) -> tuple[np.ndarray, np.ndarray]:
    """모델 점수를 문제 순서에 맞춘다 → (점수 [문제, 5(, 3)], 그 문제의 점수가 있는가)."""
    cols = LP if sid else ["candidate_score"]
    d = pd.read_parquet(path, columns=["sample_index", "impression_id", "article_id", "label", *cols])
    d["article_id"] = d.article_id.astype(np.int64)
    d = d.sort_values(["sample_index", "article_id"], kind="stable")
    if len(d) % 5 or (d.sample_index.to_numpy().reshape(-1, 5) != d.sample_index.to_numpy()[::5, None]).any() or d.sample_index.nunique() * 5 != len(d):
        sys.exit(f"문제마다 후보가 5개가 아님: {path}")
    art, y = d.article_id.to_numpy().reshape(-1, 5), d.label.to_numpy().astype(np.int64).reshape(-1, 5)
    s = d[cols].to_numpy(np.float64).reshape(-1, 5, len(cols))
    if (y.sum(1) != 1).any() or not np.isfinite(s).all():
        sys.exit(f"정답이 1개가 아니거나 점수가 비어 있음: {path}")
    k = d.impression_id.astype(np.int64).to_numpy()[::5] * KEY + (art * y).sum(1)
    if len(np.unique(k)) != len(k):
        sys.exit(f"같은 문제가 두 번 있음: {path}")
    i = np.minimum(np.searchsorted(q["key"], k), len(q["key"]) - 1)
    if (q["key"][i] != k).any():
        sys.exit(f"후보 파일에 없는 문제가 있음 ({(q['key'][i] != k).sum():,}개): {path}")
    if not np.array_equal(q["art"][i], art):
        sys.exit(f"후보 5개가 후보 파일과 다른 문제가 있음: {path}")
    out, have = np.zeros((len(q["key"]), 5, len(cols))), np.zeros(len(q["key"]), bool)
    out[i], have[i] = s, True
    return (out if sid else out[:, :, 0]), have


def window_max(clicks: np.ndarray, t: np.ndarray, hours: float) -> np.ndarray:
    """시각마다 [t − hours, t) 안에서 가장 많이 클릭된 기사의 클릭 수 (전체 기사 기준)."""
    ct = clicks % BIG
    o = np.argsort(ct, kind="stable")
    ct, a = ct[o], np.unique(clicks // BIG, return_inverse=True)[1][o].tolist()
    ut, back = np.unique(t, return_inverse=True)
    hi, lo = np.searchsorted(ct, ut, "left").tolist(), np.searchsorted(ct, ut - int(hours * 3600), "left").tolist()
    cnt, freq, top, i, j = [0] * (max(a, default=0) + 1), [0] * (len(a) + 2), 0, 0, 0      # freq[c] = 클릭 수가 c 인 기사 수
    out = np.zeros(len(ut), np.int64)
    for q, (h, l) in enumerate(zip(hi, lo)):
        for x in a[i:h]:
            c = cnt[x]; freq[c] -= 1; cnt[x] = c = c + 1; freq[c] += 1
            if c > top:
                top = c
        i = h
        for x in a[j:l]:
            c = cnt[x]; freq[c] -= 1; cnt[x] = c - 1; freq[c - 1] += 1
        j = l
        while top and freq[top] <= 0:
            top -= 1
        out[q] = top
    return out[back]


def load_split(root: Path, exp: Path, models: list[str], split: str, clicks: np.ndarray) -> dict:
    q = questions(exp / "split" / SPLIT[split])
    S, have = {}, np.ones(len(q["key"]), bool)
    for m in models:
        sid, *tmpl = MODELS[m]
        for s in SEEDS:
            S[m, s], h = aligned(root / tmpl[split == "test"].format(seed=s), q, sid)
            if not h.all():
                log(f"  {split} {m} seed {s}: 점수가 없는 문제 {(~h).sum():,}개")
            have &= h
    n = int(have.sum())
    log(f"{split} ({', '.join(models)}): 후보 파일 {len(have):,}문제 중 모든 모델에 있는 {n:,}문제로 비교")
    if n < MIN_COMMON * len(have):
        sys.exit(f"{split}: 모든 모델에 있는 문제가 {n / len(have):.1%} 뿐이라 멈춤 (서로 다른 후보 파일로 만든 점수인지 확인)")
    art, t = q["art"][have], q["t"][have]
    tt = np.repeat(t, 5)
    n_click = counts(clicks, art.ravel(), tt, WINDOW_H)
    most = np.repeat(window_max(clicks, t, WINDOW_H), 5)
    if (n_click > most).any():
        sys.exit("후보의 클릭 수가 전체 최댓값보다 큼 (계산 오류)")
    pop = np.log1p(n_click / np.maximum(most, 1))
    return {"S": {k: v[have] for k, v in S.items()}, "y": q["y"][have], "pop": pop.reshape(-1, 5), "n": n}


def top1(s: np.ndarray, y: np.ndarray) -> float:
    """동점이면 기대값 (metrics 의 top1 과 같음)."""
    pos = s[y][:, None]
    return float(np.where((s > pos).any(1), 0.0, 1.0 / (s == pos).sum(1)).mean())


def pick(s, D: dict) -> tuple[float, float]:
    y = D["y"] == 1
    grid = {l: top1(s + l * D["pop"], y) for l in LAMS}
    l = max(grid, key=lambda k: (grid[k], -k))
    return float(l), grid[l]


def score(raw: np.ndarray, w: float | None) -> np.ndarray:
    return raw if w is None else raw[:, :, 0] + raw[:, :, 1] + w * raw[:, :, 2]


def variants(models: list[str], ref: bool) -> list[tuple[str, float | None]]:
    """(모델, c3 비중). ref = 참고 표."""
    w = lambda m: W_REF if (m == "TIGER") != ref else W_MAIN                  # noqa: E731
    return [(m, w(m) if MODELS[m][0] else None) for m in models if MODELS[m][0] or not ref]


def choose(Ds: dict, models: list[str]) -> dict:
    """Validation 만 보고 λ 를 모두 고른다."""
    out = {"인기도만 val": {g: top1(D["pop"], D["y"] == 1) for g, D in Ds.items()}, "모델": []}
    for m, w in variants(models, False) + variants(models, True):
        D = Ds[PURE if m == "TIGER" else RUN]
        for sd in SEEDS:
            s = score(D["S"][m, sd], w)
            size = float(s.std(1).mean())
            if size <= 0:
                sys.exit(f"{m} seed {sd}: 후보 점수가 모두 같음")
            s = s / size
            for way, (l, v) in zip(WAYS, ((0.0, top1(s, D["y"] == 1)), pick(s, D))):
                out["모델"].append({"model": m, "w": w, "seed": sd, "way": way, "size": size, "λ": l, "val": v, "edge": l == max(LAMS)})
    return out


def test_once(Ds: dict, picks: dict) -> tuple[dict, pd.DataFrame]:
    full = lambda s, D: metrics(pd.DataFrame({"label": D["y"].ravel()}), s)     # noqa: E731
    rows = []
    for p in picks["모델"]:
        D = Ds[PURE if p["model"] == "TIGER" else RUN]
        s = score(D["S"][p["model"], p["seed"]], p["w"]) / p["size"] + p["λ"] * D["pop"]
        rows.append({**p, **{f"test_{k}": v for k, v in full(s, D).items()}})
    return {g: {"n": D["n"], **full(D["pop"], D)} for g, D in Ds.items()}, pd.DataFrame(rows)


def report(only: dict, r: pd.DataFrame, models: list[str]) -> list[dict]:
    pc = lambda x: f"{x * 100:.2f}%"                                          # noqa: E731
    print("\n== 인기도만 (모델 없음), Test ==")
    for g, o in only.items():
        print(f"{'TIGER 문제' if g == PURE else '공통 문제'} {o['n']:,}개: Top-1 {pc(o['top1'])} · AUC {o['auc']:.4f} · MRR {o['mrr']:.4f} · nDCG@5 {o['ndcg@5']:.4f}")
    summ = []
    for title, ref in ((f"c3 비중 {W_MAIN} (TIGER 는 원래대로 1, NAML · NRMS 는 c3 가 없음)", False), (f"참고: c3 비중 {W_REF:g} (TIGER 는 {W_MAIN})", True)):
        if not variants(models, ref):
            continue
        print(f"\n== {title}, Test Top-1 (seed 3개 평균) ==")
        print(f"{'모델':<6} | {'그대로':>7} | {'+인기도':>7} | (+인기도) − 인기도만")
        warn = []
        for m, w in variants(models, ref):
            g = r[(r.model == m) & (r.w.isna() if w is None else r.w == w)]
            T = {way: g[g.way == way].sort_values("seed").test_top1.to_numpy() for way in WAYS}
            d = T["+인기도"] - only[PURE if m == "TIGER" else RUN]["top1"]
            print(f"{m:<6} | {pc(T['그대로'].mean()):>7} | {pc(T['+인기도'].mean()):>7} | {d.mean() * 100:+.2f}%" + ("" if (d > 0).all() or (d < 0).all() else " (seed 마다 방향 다름)"))
            for way in WAYS:
                x = g[g.way == way]
                summ.append({"model": m, "w": w, "way": way, "top1_std": float(x.test_top1.std(ddof=1)), "val_top1": float(x.val.mean()),
                             **{k: float(x[f"test_{k}"].mean()) for k in ("top1", "auc", "mrr", "ndcg@5")}})
            old = REPORTED.get((m, w))
            if old is not None and abs(T["그대로"].mean() * 100 - old) > 0.02:
                warn.append(f"  주의: {m} '그대로' 가 전에 보고한 {old:.2f}% 와 다름")
        for x in warn:
            print(x)
    e = r[r.edge]
    print(f"\n고른 λ 가 후보표 끝에 걸린 경우: {len(e)}개 / {(r.way == '+인기도').sum()}개" + ("" if e.empty else " → " + ", ".join(f"{x.model} s{x.seed}" for _, x in e.iterrows())))
    return summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."), help="data/output 이 있는 폴더")
    ap.add_argument("--exps", type=Path, required=True, help="후보 폴더들이 있는 곳")
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--check", action="store_true", help="필요한 파일이 있는지만 본다")
    a = ap.parse_args()
    fs = needed(a.root, a.exps, a.raw, a.models)
    miss = [f for f in fs if not f.is_file()]
    print(f"필요한 파일 {len(fs)}개 중 {len(fs) - len(miss)}개 있음")
    for f in miss:
        print(f"  없음: {f}")
    if a.check or miss:
        sys.exit(1 if miss else 0)
    files = [a.out / f for f in ("picks.json", "result.json", "per_seed.csv")]
    if any(f.exists() for f in files):
        sys.exit(f"이미 결과가 있음 (덮어쓰지 않음): {a.out}")
    log("클릭 기록 읽는 중")
    c = load_click_log(a.raw)
    clicks = np.sort(c.a.to_numpy() * BIG + c.t.to_numpy())
    val = {g: load_split(a.root, a.exps / g, ms, "val", clicks) for g, ms in groups(a.models).items()}
    log("Validation 으로 λ 고르는 중")
    picks = choose(val, a.models)
    a.out.mkdir(parents=True, exist_ok=True)
    files[0].write_text(json.dumps(picks, ensure_ascii=False, indent=2), encoding="utf-8")
    n_val = {g: D["n"] for g, D in val.items()}
    del val
    log("고르기 끝. Test 를 한 번 재는 중")
    test = {g: load_split(a.root, a.exps / g, ms, "test", clicks) for g, ms in groups(a.models).items()}
    only, r = test_once(test, picks)
    summ = report(only, r, a.models)
    r.to_csv(files[2], index=False)
    files[1].write_text(json.dumps({"window_hours": WINDOW_H, "n_val": n_val, "인기도만": only, "모델 평균": summ}, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"저장: {a.out}")
    print("POPULARITY_COMPARE_DONE")


if __name__ == "__main__":
    main()
