"""Transformer 의 c2 확률과 매칭이 같은 정보를 담고 있나? (학습 · 결합 없음, 읽기만)

    python experiments/v2_yeomin_rerun/c2_matching_corr.py                    # H · R, seed 42 · 123 · 2026
    python experiments/v2_yeomin_rerun/c2_matching_corr.py --runs h --seeds 42

정의
  매칭 M      surge_fusion.py 와 같다. history 마지막 50개, τ = ∞ (시각을 찾은 항목 무게 1), ν = 0.2 (최종에서 고른 값).
              M = history 에서 후보와 (c1, c2) 가 같은 비율, 없으면 0.2 × 같은 c1 비율, 그것도 없으면 0.
  사건 인기   train 1pos4neg 정답 중 후보와 (c1, c2) 가 같은 정답 수 (sid_memorization_diag.py 와 같다)
  L2          Transformer 의 log P(c2 | c1),  L12 = log P(c1) + log P(c2 | c1)

재는 것 (validation · test 따로, seed 마다, 마지막에 seed 평균)
  ① 상관 (Spearman, 후보 전체): L2 vs M, L12 vs M, L2 vs 사건 인기, M vs 사건 인기
  ② 행 안 순서 일치: 같은 행에서 M 이 다른 후보 쌍 중 L2 (L12) 도 같은 방향인 비율. 0.5 = 무관, 1 = 순서가 완전히 같음
  ③ L2 순위를 무엇이 더 설명하나: rank(L2) 를 rank(M) 과 rank(사건 인기) 로 회귀한 표준화 계수와 R²
  ④ 매칭이 c2 의 실수를 고치나: 같은 행의 (정답, 오답) 쌍 중 L2 가 틀린 쌍(오답 L2 ≥ 정답 L2)에서
     M 이 정답을 더 높게 주는 비율 · 반대로 틀리는 비율 · 같음 비율. 그리고 L2 가 맞은 쌍에서 같은 것.
     행 안 AUC: M, L2, L12
보는 법: ①② 가 크면(상관 0.6 이상, 순서 일치 0.8 이상) Transformer 가 이미 매칭 정보를 담고 있다.
         작고 ③ 에서 사건 인기 계수가 매칭 계수보다 크면, c2 는 개인 history 보다 train 사건 인기를 더 따른다.
입력: surge_fusion.py 와 같은 예측 · 1pos4neg · 원본 (history 시각 복원용), train 1pos4neg
결과: 화면 + <V2>/analysis/c2_matching_corr/ (이미 있으면 _2, _3 …)  result.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_test import REPO  # noqa: E402
from sid_memorization_diag import load_train, lookup, new_out_dir, row_auc, sid_key, spearman  # noqa: E402
from surge_fusion import HistoryTimes, load_split, match_features, matching, paths  # noqa: E402

NU = 0.2
TAU = float("inf")


def log(msg):
    print(msg, flush=True)


def row_pairs(a: np.ndarray, b: np.ndarray) -> float:
    """같은 행 후보 쌍 중 a 가 다른 쌍에서 b 도 같은 방향인 비율 (b 동점은 0.5)."""
    A, B = a.reshape(-1, 5), b.reshape(-1, 5)
    agree = tot = 0.0
    for i in range(5):
        for j in range(i + 1, 5):
            da, db = A[:, i] - A[:, j], B[:, i] - B[:, j]
            m = da != 0
            agree += (np.sign(da[m]) == np.sign(db[m])).sum() + 0.5 * (db[m] == 0).sum()
            tot += m.sum()
    return float(agree / tot) if tot else float("nan")


def fix_rate(L2: np.ndarray, M: np.ndarray, y: np.ndarray) -> dict:
    """(정답, 오답) 쌍을 L2 가 틀린 쌍 · 맞은 쌍으로 나눠, M 의 판정 비율."""
    Lr, Mr, Y = L2.reshape(-1, 5), M.reshape(-1, 5), y.reshape(-1, 5) == 1
    lp = np.where(Y, Lr, 0).sum(1)[:, None]
    mp = np.where(Y, Mr, 0).sum(1)[:, None]
    neg = ~Y
    wrong, right = neg & (Lr >= lp), neg & (Lr < lp)
    out = {}
    for name, m in [("L2 가 틀린 쌍", wrong), ("L2 가 맞은 쌍", right)]:
        n = m.sum()
        out[name] = {"쌍 비율": float(n / neg.sum()),
                     "M 이 정답 쪽": float(((mp > Mr) & m).sum() / n) if n else float("nan"),
                     "M 이 오답 쪽": float(((mp < Mr) & m).sum() / n) if n else float("nan"),
                     "M 같음": float(((mp == Mr) & m).sum() / n) if n else float("nan")}
    return out


def std_reg(y: np.ndarray, xs: dict) -> dict:
    """순위를 표준화해 최소제곱. 표준화 계수와 R²."""
    z = lambda v: (lambda r: (r - r.mean()) / r.std())(pd.Series(v).rank().to_numpy())
    Y = z(y)
    X = np.column_stack([z(v) for v in xs.values()])
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    r2 = 1 - ((Y - X @ beta) ** 2).sum() / (Y ** 2).sum()
    return {**{f"계수 {k}": float(b) for k, b in zip(xs, beta)}, "R²": float(r2)}


def analyze(p: pd.DataFrame, M: np.ndarray, missing: float, tr: dict) -> dict:
    y = p.label.to_numpy().astype(int)
    L2 = p.c2_log_prob.to_numpy()
    L12 = p.c1_log_prob.to_numpy() + L2
    ev_cnt = np.log1p(lookup(sid_key(p.c1.to_numpy(), p.c2.to_numpy()), *tr["ev"]))
    return {
        "rows": int(len(y) // 5), "history 시각 못 찾음": missing,
        "① 상관 (Spearman)": {"L2 vs 매칭": spearman(L2, M), "L12 vs 매칭": spearman(L12, M),
                             "L2 vs 사건 인기": spearman(L2, ev_cnt), "매칭 vs 사건 인기": spearman(M, ev_cnt)},
        "② 행 안 순서 일치": {"L2": row_pairs(M, L2), "L12": row_pairs(M, L12)},
        "③ rank(L2) 회귀": std_reg(L2, {"매칭": M, "사건 인기": ev_cnt}),
        "④ 매칭이 c2 실수를 고치나": fix_rate(L2, M, y),
        "행 안 AUC": {"매칭": row_auc(M, y), "L2": row_auc(L2, y), "L12": row_auc(L12, y)},
    }


def show(r: dict, title: str):
    log(f"\n===== {title} =====")
    for sec in ["① 상관 (Spearman)", "② 행 안 순서 일치", "③ rank(L2) 회귀", "행 안 AUC"]:
        fmt = "{:+.3f}" if sec[0] in "①③" else "{:.3f}"
        log(f"  {sec}: " + " · ".join(f"{k} {fmt.format(v)}" for k, v in r[sec].items()))
    for k, v in r["④ 매칭이 c2 실수를 고치나"].items():
        log(f"  ④ {k} (오답 쌍의 {v['쌍 비율']:.1%}): 매칭이 정답 쪽 {v['M 이 정답 쪽']:.1%} · 오답 쪽 {v['M 이 오답 쪽']:.1%} · 같음 {v['M 같음']:.1%}")


def mean_tree(rs: list):
    if isinstance(rs[0], dict):
        return {k: mean_tree([r[k] for r in rs]) for k in rs[0]}
    return float(np.mean(rs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["h", "r"])
    ap.add_argument("--seeds", nargs="+", default=["42", "123", "2026"])
    ap.add_argument("--pre", default=str(REPO / "data/output/fixedcluster_v1"))
    ap.add_argument("--v2", default=None, help="기본 <pre>/v2")
    ap.add_argument("--raw", default=str(REPO / "data/raw"))
    ap.add_argument("--exp-prefix", default="v2_")
    a = ap.parse_args()
    pre = Path(a.pre).expanduser()
    v2 = Path(a.v2).expanduser() if a.v2 else pre / "v2"

    log("history 시각 표 만드는 중")
    ht = HistoryTimes(Path(a.raw).expanduser())
    out, result = None, {"tau": "inf", "nu": NU, "max_history": 50, "runs": {}}
    for run in a.runs:
        tpath = pre / "experiments" / f"{a.exp_prefix}{run}" / "candidate_1pos4neg_shuffled" / "train_sequences_1pos4neg.parquet"
        if not tpath.exists():
            log(f"[{run}] train 1pos4neg 없음 → 건너뜀: {tpath}")
            continue
        tr = load_train(tpath)
        rr = result["runs"][run] = {"seeds": {}}
        cache = {}
        for seed in a.seeds:
            P = paths(run, pre, v2, a.exp_prefix, seed)
            for split in ["val", "test"]:
                need = [P["pred"][split], P["seq"][split]]
                if not all(x.exists() for x in need):
                    log(f"[{run} seed {seed}] {split} 입력 없음 → 건너뜀")
                    continue
                p, seq = load_split(P["pred"][split], P["seq"][split], levels=True)
                key = (sid_key(p.c1.to_numpy(), p.c2.to_numpy()), p.article_id.to_numpy())
                if split not in cache or not all(np.array_equal(x, z) for x, z in zip(key, cache[split][0])):
                    mf = match_features(p, seq, ht, [TAU], 50)          # 매칭은 seed 와 무관 → 한 번만
                    cache[split] = (key, matching(mf[TAU], NU), mf["history_time_missing"])
                r = analyze(p, cache[split][1], cache[split][2], tr)
                rr["seeds"].setdefault(seed, {})[split] = r
                out = out or new_out_dir(v2 / "analysis" / "c2_matching_corr")
                show(r, f"{run.upper()} · seed {seed} · {'validation' if split == 'val' else 'test'} ({r['rows']:,}행)")

    if out is None:
        sys.exit("돌린 실험이 없습니다 (입력 경로 확인)")
    log("\n######## seed 평균 ########")
    for run, rr in result["runs"].items():
        for split in ["val", "test"]:
            rs = [v[split] for v in rr["seeds"].values() if split in v]
            if rs:
                m = rr.setdefault("mean", {})[split] = mean_tree(rs)
                show(m, f"{run.upper()} · {'validation' if split == 'val' else 'test'} (seed {len(rs)}개 평균)")
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"\n저장: {out}")


if __name__ == "__main__":
    main()
