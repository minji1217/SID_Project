"""SID 외우기 진단: Transformer 가 "train 에서 정답으로 자주 나온 SID" 를 history 와 상관없이 높게 주는가? (학습 · 결합 없음, 읽기만)

    python experiments/v2_yeomin_rerun/sid_memorization_diag.py                       # H · R, seed 42 · 123 · 2026
    python experiments/v2_yeomin_rerun/sid_memorization_diag.py --runs h --seeds 42

재는 것 (validation · test 따로, seed 마다)
  train 정답 횟수   train 1pos4neg 의 정답(target) 기사 · SID 를 센다.
                    기사 횟수 = 그 기사가 train 정답이었던 횟수, SID 횟수 = 같은 (c1, c2, c3) 기사들이 train 정답이었던 횟수,
                    사건 횟수 = 같은 (c1, c2) 기사들이 train 정답이었던 횟수
  ① 새 기사 비율     정답 후보 중 train 정답에 한 번도 없던 기사 비율, train 후보(정답 · 오답)에도 없던 기사 비율
  ② 외우기 강도      후보 전체에서 Spearman 상관: c3 log 확률 vs log(1 + SID 횟수), c2 log 확률 vs log(1 + 사건 횟수),
                    모델 점수 vs log(1 + SID 횟수). 양수로 크면 train 에서 자주 나온 SID 를 높게 준다(외우기).
  ③ 외운 게 test 에서 도움 되나
                    행 안 AUC (같은 행의 정답 vs 오답 4개, 동점 0.5, 모든 행의 짝을 모아 한 번에):
                    SID 횟수 · 사건 횟수 자체, c1 · c2 · c3 log 확률, 모델 점수.
                    SID 횟수의 행 안 AUC 가 0.5 근처면 "train 에서 자주 나온 SID" 는 test 정답을 못 가린다.
  ④ 구간표          SID 횟수 구간(0, 1~9, 10~99, 100~999, 1000+)별 후보 수, 정답 비율(아무 후보 = 20%),
                    c1 · c2 · c3 log 확률 평균, 모델 점수 평균.
                    log 확률은 횟수 따라 오르는데 정답 비율은 그만큼 안 오르면 → 외운 게 test 에서 잡음.

입력
  train 1pos4neg  <PRE>/experiments/<prefix><run>/candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet
  예측            <V2>/transformer/<run>_seed<seed>/{val,test}_candidate_scores.parquet
결과: 화면 + <V2>/analysis/sid_memorization_diag/ (이미 있으면 _2, _3 …)
  result.json, <run>_seed<seed>_<split>_bins.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_test import REPO  # noqa: E402

BINS = [(0, 0), (1, 9), (10, 99), (100, 999), (1000, 10 ** 12)]
PRED_COLS = ["sample_index", "article_id", "label", "c1", "c2", "c3",
             "c1_log_prob", "c2_log_prob", "c3_log_prob", "candidate_score"]


def log(msg):
    print(msg, flush=True)


def new_out_dir(base: Path) -> Path:
    d, i = base, 2
    while d.exists():
        d, i = base.with_name(f"{base.name}_{i}"), i + 1
    d.mkdir(parents=True)
    return d


def flat(table, col) -> np.ndarray:
    return pc.list_flatten(table.column(col).combine_chunks()).to_numpy(zero_copy_only=False).astype(np.int64)


def sid_key(c1, c2, c3=None) -> np.ndarray:
    k = c1.astype(np.int64) * 100_000 + c2.astype(np.int64)
    return k if c3 is None else k * 100_000 + c3.astype(np.int64)


def lookup(keys: np.ndarray, uniq: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    pos = np.minimum(np.searchsorted(uniq, keys), len(uniq) - 1)
    return np.where(uniq[pos] == keys, cnt[pos], 0)


def row_auc(x: np.ndarray, y: np.ndarray) -> float:
    """같은 행(5칸)의 정답 vs 오답 4개. P(정답 > 오답) + 0.5 P(같음), 모든 행의 짝을 모아 한 번에."""
    X, Y = x.reshape(-1, 5), y.reshape(-1, 5) == 1
    xp = np.where(Y, X, 0).sum(1)[:, None]
    neg = ~Y
    gt = ((xp > X) & neg).sum()
    eq = ((xp == X) & neg).sum()
    return float((gt + 0.5 * eq) / neg.sum())


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def load_train(path: Path) -> dict:
    t = pq.read_table(path, columns=["candidate_article_ids", "target_article_ids", "target_c1", "target_c2", "target_c3"])
    ta = flat(t, "target_article_ids")
    tc1, tc2, tc3 = flat(t, "target_c1"), flat(t, "target_c2"), flat(t, "target_c3")
    if not (len(ta) == len(tc1) == t.num_rows):
        raise ValueError(f"{path.name}: 행마다 정답이 하나가 아닙니다")
    out = {"rows": t.num_rows, "cand_arts": np.unique(flat(t, "candidate_article_ids"))}
    for name, k in [("art", ta), ("sid", sid_key(tc1, tc2, tc3)), ("ev", sid_key(tc1, tc2))]:
        out[name] = np.unique(k, return_counts=True)
    ua, ca = out["art"]
    order = np.sort(ca)[::-1]
    out["summary"] = {"train 행(정답 수)": int(t.num_rows), "정답 기사 종류": int(len(ua)),
                      "정답 SID 종류": int(len(out["sid"][0])), "정답 사건(c1,c2) 종류": int(len(out["ev"][0])),
                      "기사당 정답 횟수 중앙값": float(np.median(ca)),
                      "상위 1% 기사가 차지하는 정답 비율": float(order[: max(1, len(order) // 100)].sum() / order.sum()),
                      "정답 중 'train 정답 100번 이상 기사' 비율": float(ca[ca >= 100].sum() / ca.sum())}
    return out


def analyze(p: pd.DataFrame, tr: dict) -> dict:
    y = p.label.to_numpy().astype(int)
    pos = y == 1
    aid = p.article_id.to_numpy().astype(np.int64)
    n_art = lookup(aid, *tr["art"])
    n_sid = lookup(sid_key(p.c1.to_numpy(), p.c2.to_numpy(), p.c3.to_numpy()), *tr["sid"])
    n_ev = lookup(sid_key(p.c1.to_numpy(), p.c2.to_numpy()), *tr["ev"])
    in_cand = np.isin(aid, tr["cand_arts"])
    L1, L2, L3 = (p[f"c{i}_log_prob"].to_numpy() for i in (1, 2, 3))
    S = p.candidate_score.to_numpy()

    res = {
        "rows": int(len(y) // 5),
        "① 새 기사": {"정답 중 train 정답에 없던 기사": float((n_art[pos] == 0).mean()),
                    "정답 중 train 후보에도 없던 기사": float((~in_cand[pos]).mean()),
                    "오답 중 train 정답에 없던 기사": float((n_art[~pos] == 0).mean()),
                    "정답 중 SID 가 train 정답에 없던 것": float((n_sid[pos] == 0).mean())},
        "② 외우기 강도 (Spearman, 후보 전체)": {
            "c3 log 확률 vs SID 횟수": spearman(L3, np.log1p(n_sid)),
            "c2 log 확률 vs 사건 횟수": spearman(L2, np.log1p(n_ev)),
            "모델 점수 vs SID 횟수": spearman(S, np.log1p(n_sid)),
            "모델 점수 vs 기사 횟수": spearman(S, np.log1p(n_art))},
        "③ 행 안 AUC": {"SID 횟수": row_auc(n_sid, y), "사건 횟수": row_auc(n_ev, y), "기사 횟수": row_auc(n_art, y),
                       "c1 log 확률": row_auc(L1, y), "c2 log 확률": row_auc(L2, y), "c3 log 확률": row_auc(L3, y),
                       "모델 점수": row_auc(S, y)},
    }
    bins = []
    for lo, hi in BINS:
        m = (n_sid >= lo) & (n_sid <= hi)
        name = f"{lo}" if lo == hi else (f"{lo}~{hi}" if hi < 10 ** 12 else f"{lo}+")
        bins.append({"SID 횟수": name, "후보 수": int(m.sum()), "후보 비율": float(m.mean()),
                     "정답 비율": float(pos[m].mean()) if m.any() else float("nan"),
                     "정답 중 비율": float(m[pos].mean()),
                     **{f"c{i} log 확률": float(L[m].mean()) if m.any() else float("nan") for i, L in ((1, L1), (2, L2), (3, L3))},
                     "모델 점수": float(S[m].mean()) if m.any() else float("nan")})
    res["④ 구간표"] = bins
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["h", "r"])
    ap.add_argument("--seeds", nargs="+", default=["42", "123", "2026"])
    ap.add_argument("--pre", default=str(REPO / "data/output/fixedcluster_v1"))
    ap.add_argument("--v2", default=None, help="기본 <pre>/v2")
    ap.add_argument("--exp-prefix", default="v2_")
    a = ap.parse_args()
    pre = Path(a.pre).expanduser()
    v2 = Path(a.v2).expanduser() if a.v2 else pre / "v2"

    out, result = None, {"runs": {}}
    for run in a.runs:
        tpath = pre / "experiments" / f"{a.exp_prefix}{run}" / "candidate_1pos4neg_shuffled" / "train_sequences_1pos4neg.parquet"
        if not tpath.exists():
            log(f"[{run}] train 1pos4neg 없음 → 건너뜀: {tpath}")
            continue
        tr = load_train(tpath)
        log(f"\n######## {run.upper()} · train 정답 요약 ########")
        for k, v in tr["summary"].items():
            log(f"  {k}: {v:.1%}" if isinstance(v, float) and v <= 1 and "비율" in k else f"  {k}: {v:,}" if isinstance(v, int) else f"  {k}: {v:g}")
        result["runs"][run] = {"train": tr["summary"], "seeds": {}}
        for seed in a.seeds:
            tdir = v2 / "transformer" / f"{run}_seed{seed}"
            result["runs"][run]["seeds"][seed] = {}
            for split, fname in [("val", "val_candidate_scores.parquet"), ("test", "test_candidate_scores.parquet")]:
                f = tdir / fname
                if not f.exists():
                    log(f"[{run} seed {seed}] {fname} 없음 → 건너뜀")
                    continue
                p = pd.read_parquet(f, columns=PRED_COLS).sort_values("sample_index", kind="stable").reset_index(drop=True)
                if len(p) != 5 * p.sample_index.nunique():
                    raise ValueError(f"{f}: 행마다 후보 5개가 아닙니다")
                gap = np.abs(p[["c1_log_prob", "c2_log_prob", "c3_log_prob"]].sum(axis=1) - p.candidate_score).max()
                if gap > 1e-3:
                    raise ValueError(f"{f}: c1+c2+c3 log 확률 합이 candidate_score 와 다릅니다 (최대 차이 {gap:.4g})")
                r = analyze(p, tr)
                result["runs"][run]["seeds"][seed][split] = r
                out = out or new_out_dir(v2 / "analysis" / "sid_memorization_diag")
                pd.DataFrame(r["④ 구간표"]).to_csv(out / f"{run}_seed{seed}_{split}_bins.csv", index=False, encoding="utf-8-sig")

                sname = "validation" if split == "val" else "test"
                log(f"\n===== {run.upper()} · seed {seed} · {sname} ({r['rows']:,}행) =====")
                for sec in ["① 새 기사", "② 외우기 강도 (Spearman, 후보 전체)", "③ 행 안 AUC"]:
                    fmt = "{:.1%}" if sec.startswith("①") else "{:+.3f}" if sec.startswith("②") else "{:.3f}"
                    log(f"  {sec}: " + " · ".join(f"{k} {fmt.format(v)}" for k, v in r[sec].items()))
                log(f"  ④ {'SID 횟수':>10} {'후보 비율':>9} {'정답 비율':>9} {'정답 중':>8} {'c1 logP':>8} {'c2 logP':>8} {'c3 logP':>8} {'모델 점수':>9}")
                for b in r["④ 구간표"]:
                    log(f"    {b['SID 횟수']:>10} {b['후보 비율']:9.1%} {b['정답 비율']:9.1%} {b['정답 중 비율']:8.1%} "
                        f"{b['c1 log 확률']:8.2f} {b['c2 log 확률']:8.2f} {b['c3 log 확률']:8.2f} {b['모델 점수']:9.2f}")

    if out is None:
        sys.exit("돌린 실험이 없습니다 (입력 경로 확인)")
    log("\n######## seed 평균 ########")
    for run, rr in result["runs"].items():
        for split in ["val", "test"]:
            rs = [v[split] for v in rr["seeds"].values() if split in v]
            if not rs:
                continue
            log(f"\n{run.upper()} · {'validation' if split == 'val' else 'test'} (seed {len(rs)}개 평균)")
            for sec in ["① 새 기사", "② 외우기 강도 (Spearman, 후보 전체)", "③ 행 안 AUC"]:
                fmt = "{:.1%}" if sec.startswith("①") else "{:+.3f}" if sec.startswith("②") else "{:.3f}"
                avg = {k: float(np.mean([r[sec][k] for r in rs])) for k in rs[0][sec]}
                rr.setdefault("mean", {}).setdefault(split, {})[sec] = avg
                log(f"  {sec}: " + " · ".join(f"{k} {fmt.format(v)}" for k, v in avg.items()))
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"\n저장: {out}")


if __name__ == "__main__":
    main()
