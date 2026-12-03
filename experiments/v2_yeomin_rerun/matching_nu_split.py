"""매칭 효과 나누기: "사건 (c1, c2) 이 같아서" 받은 몫과 "c1 만 같아서" 받은 몫 (재학습 없음)

    python experiments/v2_yeomin_rerun/matching_nu_split.py                    # H · R, seed 42 · 123 · 2026, 12시간 창
    python experiments/v2_yeomin_rerun/matching_nu_split.py --runs h --seeds 42

surge_fusion.py (--wide-grid --window-hours 12, history 50개) 의 +SID(A) · +매칭(C) 을 그대로 다시 고르고,
같은 방법으로 두 변형을 더 고른다. 가중치는 모두 validation Top-1 최고 (동점이면 0 에 가까운 값), test 는 한 번.

  +SID           점수 = 모델 + λ·인기 + μ·나이                                     (A, 기준)
  +매칭          + c · M,  M = 사건 비율, 없으면 ν × c1 비율   (ν 도 고름 = 지금 최종)   (C)
  +매칭 ν = 0    같은 격자에서 ν = 0 만: 사건이 같은 후보만 점수, c1 만 같으면 0        (사건 몫)
  +c1 비율만     + c · (history 중 후보와 c1 이 같은 비율), 사건은 안 봄                  (참고)

  사건 몫 = (+매칭 ν=0) − (+SID),  c1 몫 = (+매칭) − (+매칭 ν=0),  전체 = (+매칭) − (+SID)
  ※ +SID · +매칭 의 test Top-1 이 예전 결과 (덱의 숫자) 와 같은지 함께 출력한다 (같은 계산인지 확인).
결과: 화면 + <V2>/analysis/matching_nu_split/ (이미 있으면 _2, _3 …)  result.json
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_test import REPO  # noqa: E402
from popularity_fusion import LAMBDAS, MUS, metrics  # noqa: E402
from sid_memorization_diag import new_out_dir  # noqa: E402
from surge_fusion import (C_MATCH, NUS, TAUS, WIDE, HistoryTimes, count_window, load_click_log, load_split,  # noqa: E402
                          match_features, matching, paths, pick, sorted_times_by, to_s, top1_fast)

TAUS_W, NUS_W, C_W = TAUS + WIDE["TAUS"], NUS + WIDE["NUS"], C_MATCH + WIDE["C_MATCH"]
# 예전 결과 (test Top-1 %, seed 42 · 123 · 2026) — 같은 계산인지 확인용
PREV = {"A": {"h": [44.77, 44.60, 44.98], "r": [44.91, 44.86, 44.80]},
        "C": {"h": [45.45, 45.33, 45.69], "r": [45.50, 45.44, 45.46]}}
SEEDS_ALL = ["42", "123", "2026"]


def log(msg):
    print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["h", "r"])
    ap.add_argument("--seeds", nargs="+", default=SEEDS_ALL)
    ap.add_argument("--pre", default=str(REPO / "data/output/fixedcluster_v1"))
    ap.add_argument("--v2", default=None, help="기본 <pre>/v2")
    ap.add_argument("--raw", default=str(REPO / "data/raw"))
    ap.add_argument("--exp-prefix", default="v2_")
    ap.add_argument("--window-hours", type=float, default=12.0)
    a = ap.parse_args()
    pre = Path(a.pre).expanduser()
    v2 = Path(a.v2).expanduser() if a.v2 else pre / "v2"
    raw = Path(a.raw).expanduser()
    window_s = int(a.window_hours * 3600)

    log("클릭 기록 · 발행 시각 · history 시각 읽는 중")
    clicks = load_click_log(raw)
    by_art = sorted_times_by(clicks.a.to_numpy(), clicks.t.to_numpy())
    arts = pd.read_parquet(raw / "articles.parquet", columns=["article_id", "published_time"])
    pub = dict(zip(arts.article_id.astype(np.int64), to_s(arts.published_time)))
    ht = HistoryTimes(raw)

    out, result = None, {"window_hours": a.window_hours, "grid": {"LAMBDAS": LAMBDAS, "MUS": MUS, "TAUS": TAUS_W, "NUS": NUS_W, "C": C_W}, "runs": {}}
    for run in a.runs:
        for seed in a.seeds:
            P = paths(run, pre, v2, a.exp_prefix, seed)
            need = [*P["seq"].values(), *P["pred"].values()]
            if not all(x.exists() for x in need):
                log(f"[{run} seed {seed}] 입력 없음 → 건너뜀")
                continue
            log(f"\n[{run} seed {seed}] 특징 계산")
            D = {}
            for split in ["val", "test"]:
                p, seq = load_split(P["pred"][split], P["seq"][split])
                aid, t = p.article_id.to_numpy(), p.t.to_numpy()
                lp = np.log1p(count_window(by_art, aid, t, window_s))
                pt = np.array([pub.get(x, np.nan) for x in aid], dtype="float64")
                la = np.log1p(np.nan_to_num(np.clip((t - pt) / 3600.0, 0, None), nan=0.0))
                mf = match_features(p, seq, ht, TAUS_W, 50)
                D[split] = (p, p.candidate_score.to_numpy(), lp, la, mf)
            (pv, sv, lpv, lav, mv), (pt_, st, lpt, lat, mt) = D["val"], D["test"]
            Yv = pv.label.to_numpy()

            log(f"[{run} seed {seed}] 가중치 고르기 (validation)")
            gA = {(l, m): top1_fast(sv + l * lpv + m * lav, Yv) for l in LAMBDAS for m in MUS}
            Mv = {(tau, nu): matching(mv[tau], nu) for tau in TAUS_W for nu in NUS_W}
            Kv = {tau: mv[tau][2] for tau in TAUS_W}                    # c1 비율만
            gC, gK = {}, {}
            for l, m in itertools.product(LAMBDAS, MUS):
                base = sv + l * lpv + m * lav
                for (tau, nu), M in Mv.items():
                    for c in C_W:
                        gC[(l, m, tau, nu, c)] = top1_fast(base + c * M, Yv)
                for tau, K in Kv.items():
                    for c in C_W:
                        gK[(l, m, tau, c)] = top1_fast(base + c * K, Yv)
            bA, bC, bK = pick(gA), pick(gC), pick(gK)
            g0 = {k: v for k, v in gC.items() if k[3] == 0}
            b0 = pick(g0)

            def test_c(b):
                l, m, tau, nu, c = b
                return metrics(pt_, st + l * lpt + m * lat + c * matching(mt[tau], nu))
            l, m, tau, c = bK
            res = {
                "+SID": {"best": bA, "val_top1": gA[bA], "test": metrics(pt_, st + bA[0] * lpt + bA[1] * lat)},
                "+매칭": {"best": bC, "val_top1": gC[bC], "test": test_c(bC)},
                "+매칭 ν=0 (사건만)": {"best": b0, "val_top1": g0[b0], "test": test_c(b0)},
                "+c1 비율만": {"best": bK, "val_top1": gK[bK], "test": metrics(pt_, st + l * lpt + m * lat + c * mt[tau][2])},
            }
            result["runs"].setdefault(run, {})[seed] = res
            out = out or new_out_dir(v2 / "analysis" / "matching_nu_split")
            log(f"===== {run.upper()} · seed {seed} =====")
            for k, r in res.items():
                log(f"  {k:<16} validation {r['val_top1']:.2%} · test Top-1 {r['test']['top1']:.2%} · AUC {r['test']['auc']:.4f}   가중치 {r['best']}")
            i = SEEDS_ALL.index(seed) if seed in SEEDS_ALL else None
            if i is not None:
                for k, key in [("+SID", "A"), ("+매칭", "C")]:
                    prev = PREV[key][run][i]
                    now = round(res[k]["test"]["top1"] * 100, 2)
                    log(f"  확인: {k} test {now:.2f} vs 예전 {prev:.2f} → {'같음' if abs(now - prev) < 0.015 else '다름 (확인 필요)'}")

    if out is None:
        sys.exit("돌린 실험이 없습니다 (입력 경로 확인)")
    log("\n######## 요약: test Top-1 오른 폭 (%p), seed 평균 ########")
    for run, rr in result["runs"].items():
        T = {k: np.mean([rr[s][k]["test"]["top1"] for s in rr]) * 100 for k in next(iter(rr.values()))}
        V = {k: np.mean([rr[s][k]["val_top1"] for s in rr]) * 100 for k in next(iter(rr.values()))}
        summ = {"seed 수": len(rr),
                "test": {"전체 (+매칭 − +SID)": T["+매칭"] - T["+SID"], "사건 몫 (ν=0 − +SID)": T["+매칭 ν=0 (사건만)"] - T["+SID"],
                         "c1 몫 (+매칭 − ν=0)": T["+매칭"] - T["+매칭 ν=0 (사건만)"], "참고: c1 비율만 − +SID": T["+c1 비율만"] - T["+SID"]},
                "validation": {"전체": V["+매칭"] - V["+SID"], "사건 몫": V["+매칭 ν=0 (사건만)"] - V["+SID"],
                               "c1 몫": V["+매칭"] - V["+매칭 ν=0 (사건만)"], "참고: c1 비율만": V["+c1 비율만"] - V["+SID"]},
                "test Top-1 평균": T, "validation Top-1 평균": V}
        rr["요약"] = summ
        log(f"\n{run.upper()} (seed {len(rr) - 1}개)")
        for sp in ("validation", "test"):
            log(f"  {sp}: " + " · ".join(f"{k} {v:+.2f}" for k, v in summ[sp].items()))
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    log(f"\n저장: {out}")


if __name__ == "__main__":
    main()
