"""카테고리 버전 최종: 매칭 대신 "history 중 후보와 c1 이 같은 비율" 을 더한다 (재학습 없음)

    python experiments/v2_yeomin_rerun/category_final.py                      # H · R, seed 42 · 123 · 2026, 12시간 창
    python experiments/v2_yeomin_rerun/category_final.py --runs h --seeds 42

matching_nu_split.py 결과: 매칭 효과의 거의 전부가 "c1 만 같아서" 받은 몫이었고, c1 비율만 더한 쪽이 validation · test 모두 높았다.
그래서 c1 비율을 최종 항으로 바꿔 다시 고른다. 가중치는 모두 validation Top-1 최고 (동점이면 0 에 가까운 값), test 는 한 번.

  카테고리 비율 K(τ) = history 마지막 50개 중 후보와 c1 이 같은 항목의 무게 합 ÷ 전체 무게 합,  무게 = exp(−(T − 읽은 시각)/τ)
  +SID         점수 = 모델 + λ·인기 + μ·나이                                   (기준, 예전과 같은 격자)
  +카테고리     + c · K(τ)          λ 격자를 넓힘 (예전 끝값 10 위로 15 · 20 · 30)   ← matching_nu_split 에서 H 가 λ = 10 (끝)
    (확인)     λ 를 예전 격자로만 고른 값 = matching_nu_split 의 "+c1 비율만" 과 같아야 한다
  최종(카테고리) 레벨 가중치: L1 + a2·L2 + a3·L3 + λ·인기 + μ·나이 + c·K(τ)
               a2 · a3 는 전부 (7 × 7), λ · μ · c 는 +카테고리 에서 고른 값의 목록상 ±1 이웃, τ 는 고정  (예전 최종 G 와 같은 방식)

SID 없는 기준선 (Transformer 점수 없음, seed 와 무관 → run 마다 한 번 고르고 seed 마다 같은 행인지 확인)
  인기·나이만            λ·인기 + μ·나이                 λ 13개(0 빼고) × μ 10개  (pop_age_only.py 와 같다 → 43.88 · 43.91 확인)
  인기·나이 + 카테고리    λ·인기 + μ·나이 + c·K(τ)        같은 λ · μ × τ × c
  SID 몫 (카테고리 위에) = (+카테고리) − (인기·나이 + 카테고리)   ← 0 근처면 SID 기여는 카테고리 수준
  ※ Transformer 점수가 없으므로 λ · μ · c 는 비율만 의미가 있다 (λ 를 0.05..10 으로 두면 비율이 넓게 덮인다).
결과: 화면 + <V2>/analysis/category_final/ (이미 있으면 _2, _3 …)  result.json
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
from surge_fusion import (C_MATCH, LEVEL_COLS, TAUS, WIDE, HistoryTimes, count_window, load_click_log,  # noqa: E402
                          load_split, match_features, paths, pick, sorted_times_by, to_s, top1_fast)

TAUS_W, C_W = TAUS + WIDE["TAUS"], C_MATCH + WIDE["C_MATCH"]
LAMBDAS_X = LAMBDAS + [15, 20, 30]
A2 = [0, 0.1, 0.25, 0.5, 0.75, 1, 1.5]
A3 = [0, 0.05, 0.1, 0.25, 0.5, 0.75, 1]
SEEDS_ALL = ["42", "123", "2026"]
# 비교용 예전 숫자 (test Top-1 %, seed 42 · 123 · 2026)
PREV_K = {"h": [45.80, 45.81, 45.83], "r": [46.04, 46.05, 45.98]}      # matching_nu_split "+c1 비율만"
PREV_PA = {"h": 43.88, "r": 43.91}                                    # pop_age_only "인기 + 나이" (test)
OLD = {"+매칭": {"h": [45.45, 45.33, 45.69], "r": [45.50, 45.44, 45.46]},
       "예전 최종 (레벨 + 매칭)": {"h": [45.76, 45.60, 45.76], "r": [45.61, 45.96, 45.96]}}


def log(msg):
    print(msg, flush=True)


def near(L, x):
    i = L.index(x)
    return L[max(0, i - 1): i + 2]


def edges(name, best, lists):
    return [f"{name}: {v} 가 격자 끝 ({L[0]}..{L[-1]})" for v, L in zip(best, lists) if len(L) > 1 and v in (L[0], L[-1]) and v != 0]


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

    out = None
    base_cache = {}
    result = {"window_hours": a.window_hours, "grid": {"LAMBDAS": LAMBDAS_X, "MUS": MUS, "TAUS": TAUS_W, "C": C_W, "A2": A2, "A3": A3}, "runs": {}}
    for run in a.runs:
        for seed in a.seeds:
            P = paths(run, pre, v2, a.exp_prefix, seed)
            if not all(x.exists() for x in [*P["seq"].values(), *P["pred"].values()]):
                log(f"[{run} seed {seed}] 입력 없음 → 건너뜀")
                continue
            log(f"\n[{run} seed {seed}] 특징 계산")
            D = {}
            for split in ["val", "test"]:
                p, seq = load_split(P["pred"][split], P["seq"][split], levels=True)
                aid, t = p.article_id.to_numpy(), p.t.to_numpy()
                lp = np.log1p(count_window(by_art, aid, t, window_s))
                pt = np.array([pub.get(x, np.nan) for x in aid], dtype="float64")
                la = np.log1p(np.nan_to_num(np.clip((t - pt) / 3600.0, 0, None), nan=0.0))
                mf = match_features(p, seq, ht, TAUS_W, 50)
                L = [p[c].to_numpy() for c in LEVEL_COLS]
                if float(np.abs(L[0] + L[1] + L[2] - p.candidate_score.to_numpy()).max()) > 1e-3:
                    raise ValueError(f"[{run} seed {seed}] c1+c2+c3 log 확률 합이 candidate_score 와 다릅니다")
                D[split] = dict(p=p, s=p.candidate_score.to_numpy(), lp=lp, la=la, K={tau: mf[tau][2] for tau in TAUS_W}, L=L)
            V, T = D["val"], D["test"]
            Yv = V["p"].label.to_numpy()

            # SID 없는 기준선: run 마다 한 번 (행 · 정답이 seed 마다 같은지 확인)
            ids = tuple(np.concatenate([X["p"].article_id.to_numpy(), X["p"].label.to_numpy()]) for X in (V, T))
            if run not in base_cache:
                log(f"[{run}] SID 없는 기준선 고르기 (validation)")
                gP = {(l, m): top1_fast(l * V["lp"] + m * V["la"], Yv) for l in LAMBDAS if l != 0 for m in MUS}
                gB = {}
                for l, m in itertools.product([x for x in LAMBDAS if x != 0], MUS):
                    base = l * V["lp"] + m * V["la"]
                    for tau, K in V["K"].items():
                        for c in C_W:
                            gB[(l, m, tau, c)] = top1_fast(base + c * K, Yv)
                bP, bB = pick(gP), pick(gB)
                l_, m_, t_, c_ = bB
                base_cache[run] = (ids, {
                    "인기·나이만 (SID 없음)": {"best": bP, "val_top1": gP[bP], "test": metrics(T["p"], bP[0] * T["lp"] + bP[1] * T["la"])},
                    "인기·나이 + 카테고리 (SID 없음)": {"best": bB, "val_top1": gB[bB],
                                                 "test": metrics(T["p"], l_ * T["lp"] + m_ * T["la"] + c_ * T["K"][t_])},
                }, [])          # Transformer 점수가 없으면 λ · μ · c 의 비율만 의미 → "격자 끝" 알림은 쓰지 않는다
            elif not all(np.array_equal(x, z) for x, z in zip(ids, base_cache[run][0])):
                raise ValueError(f"[{run} seed {seed}] 행 · 정답이 앞 seed 와 다릅니다 (기준선을 다시 써야 함)")
            base_res, base_warn = base_cache[run][1], base_cache[run][2]

            log(f"[{run} seed {seed}] 가중치 고르기 (validation)")
            gA = {(l, m): top1_fast(V["s"] + l * V["lp"] + m * V["la"], Yv) for l in LAMBDAS for m in MUS}
            gK = {}
            for l, m in itertools.product(LAMBDAS_X, MUS):
                base = V["s"] + l * V["lp"] + m * V["la"]
                for tau, K in V["K"].items():
                    for c in C_W:
                        gK[(l, m, tau, c)] = top1_fast(base + c * K, Yv)
            bA, bK = pick(gA), pick(gK)
            gK0 = {k: v for k, v in gK.items() if k[0] in LAMBDAS}
            bK0 = pick(gK0)
            lK, mK, tK, cK = bK
            lvl = lambda D_, a2, a3: D_["L"][0] + a2 * D_["L"][1] + a3 * D_["L"][2]
            gG = {(a2, a3, l, m, tK, c): top1_fast(lvl(V, a2, a3) + l * V["lp"] + m * V["la"] + c * V["K"][tK], Yv)
                  for a2 in A2 for a3 in A3 for l in near(LAMBDAS_X, lK) for m in near(MUS, mK) for c in near(C_W, cK)}
            bG = pick(gG)

            def tk(b):
                l, m, tau, c = b
                return metrics(T["p"], T["s"] + l * T["lp"] + m * T["la"] + c * T["K"][tau])
            a2, a3, l, m, tau, c = bG
            res = {
                **base_res,
                "+SID": {"best": bA, "val_top1": gA[bA], "test": metrics(T["p"], T["s"] + bA[0] * T["lp"] + bA[1] * T["la"])},
                "+카테고리 (예전 λ 격자, 확인용)": {"best": bK0, "val_top1": gK0[bK0], "test": tk(bK0)},
                "+카테고리": {"best": bK, "val_top1": gK[bK], "test": tk(bK)},
                "최종 (레벨 + 카테고리)": {"best": bG, "val_top1": gG[bG],
                                     "test": metrics(T["p"], lvl(T, a2, a3) + l * T["lp"] + m * T["la"] + c * T["K"][tau])},
            }
            warn = base_warn + edges("+카테고리", bK, [LAMBDAS_X, MUS, TAUS_W, C_W]) + edges("최종", bG, [A2, A3])
            result["runs"].setdefault(run, {})[seed] = {**res, "격자 끝 알림": warn}
            out = out or new_out_dir(v2 / "analysis" / "category_final")
            log(f"===== {run.upper()} · seed {seed} =====")
            for k, r in res.items():
                log(f"  {k:<26} validation {r['val_top1']:.2%} · test Top-1 {r['test']['top1']:.2%} · AUC {r['test']['auc']:.4f}   가중치 {r['best']}")
            if seed in SEEDS_ALL:
                now, prev = round(res["+카테고리 (예전 λ 격자, 확인용)"]["test"]["top1"] * 100, 2), PREV_K[run][SEEDS_ALL.index(seed)]
                log(f"  확인: 예전 λ 격자 test {now:.2f} vs matching_nu_split {prev:.2f} → {'같음' if abs(now - prev) < 0.015 else '다름 (확인 필요)'}")
            pa = round(res["인기·나이만 (SID 없음)"]["test"]["top1"] * 100, 2)
            log(f"  확인: 인기·나이만 test {pa:.2f} vs pop_age_only {PREV_PA[run]:.2f} → {'같음' if abs(pa - PREV_PA[run]) < 0.015 else '다름 (확인 필요)'}")
            for w_ in warn:
                log(f"  주의 {w_}")

    if out is None:
        sys.exit("돌린 실험이 없습니다 (입력 경로 확인)")
    log("\n######## 요약: seed 평균 Top-1 (%) ########")
    for run, rr in result["runs"].items():
        seeds = [s for s in rr if s in SEEDS_ALL or s.isdigit()]
        names = ["인기·나이만 (SID 없음)", "인기·나이 + 카테고리 (SID 없음)", "+SID", "+카테고리", "최종 (레벨 + 카테고리)"]
        Tm = {k: float(np.mean([rr[s][k]["test"]["top1"] for s in seeds]) * 100) for k in names}
        Vm = {k: float(np.mean([rr[s][k]["val_top1"] for s in seeds]) * 100) for k in names}
        idx = [SEEDS_ALL.index(s) for s in seeds if s in SEEDS_ALL]
        oldm = {k: float(np.mean([v[run][i] for i in idx])) for k, v in OLD.items()} if idx else {}
        gap = lambda M: {"SID 몫 (카테고리 없이) = +SID − 인기·나이만": M["+SID"] - M["인기·나이만 (SID 없음)"],
                         "SID 몫 (카테고리 위에) = +카테고리 − 인기·나이+카테고리": M["+카테고리"] - M["인기·나이 + 카테고리 (SID 없음)"],
                         "최종 − 인기·나이+카테고리": M["최종 (레벨 + 카테고리)"] - M["인기·나이 + 카테고리 (SID 없음)"]}
        rr["요약"] = {"seed": seeds, "test": Tm, "validation": Vm, "SID 몫 (test, %p)": gap(Tm), "SID 몫 (validation, %p)": gap(Vm),
                     "예전 test (같은 seed 평균)": oldm}
        log(f"\n{run.upper()} (seed {len(seeds)}개)")
        log("  validation: " + " · ".join(f"{k} {v:.2f}" for k, v in Vm.items()))
        log("  test:       " + " · ".join(f"{k} {v:.2f}" for k, v in Tm.items()))
        for sp in ("validation", "test"):
            log(f"  SID 몫 ({sp}, %p): " + " · ".join(f"{k} {v:+.2f}" for k, v in rr["요약"][f"SID 몫 ({sp}, %p)"].items()))
        if oldm:
            log("  예전 test:  " + " · ".join(f"{k} {v:.2f}" for k, v in oldm.items()))
            log(f"  최종 바뀐 폭 (test): 최종(카테고리) − 예전 최종 = {Tm['최종 (레벨 + 카테고리)'] - oldm['예전 최종 (레벨 + 매칭)']:+.2f}")
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    log(f"\n저장: {out}")


if __name__ == "__main__":
    main()
