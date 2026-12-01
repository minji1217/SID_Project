"""사건인기(아이디어 1) 진단: 자기 클릭이 적은 후보에서 사건인기가 정답 · 오답을 구분하나? (학습 · 결합 없음, 읽기만)

    python experiments/v2_yeomin_rerun/idea1_lowclick_diag.py                 # H · R, 12시간 창
    python experiments/v2_yeomin_rerun/idea1_lowclick_diag.py --runs h --window-hours 12

정의는 surge_fusion.py 와 같다.
  자기 클릭 n    = 노출 시각 T 직전 창 [T − 창, T) 동안 전체 사용자가 그 후보 기사를 클릭한 횟수
                   (클릭 기록 = train + validation behaviors, 클릭 시각 = 그 노출의 시각)
  사건인기 e     = 같은 창에서 후보와 (c1, c2) 가 같은 기사들의 클릭 수 − n  (자기 클릭 뺀 것, 변형 ①)
  사건인기(포함) = 자기 클릭 포함한 사건 클릭 수 (원래 아이디어 1)
후보 행 · SID 는 Transformer 예측 파일(seed 는 상관없음, 후보 · 라벨만 씀)과 각 실험 SID 파일에서 읽는다.

출력 (화면 + <V2>/analysis/idea1_lowclick_diag/ , 이미 있으면 _2, _3 …)
  <run>_<split>_click_dist.csv   자기 클릭 수 구간별 정답 · 오답 후보 비율과 누적 비율 (k 를 정하는 데 씀)
  <run>_<split>_by_k.csv          k 마다 "자기 클릭 ≤ k" 후보 묶음에서
      n_pos, n_neg            정답 · 오답 후보 수
      pos_share               그 묶음에서 정답 비율 (아무 후보 = 20%)
      rows_pos_low            자기 클릭 ≤ k 인 정답이 있는 행 비율 (= 사건인기가 정답을 끌어올릴 수 있는 행의 최대치)
      auc_pool                묶음 전체에서 사건인기 e 로 정답 > 오답 일 확률 (동점 0.5) — 0.5 면 구분 못 함
      auc_pool_incl           같은 것, 자기 클릭 포함 사건인기
      auc_row                 같은 행 안에서만 비교: 자기 클릭 ≤ k 인 정답 vs 같은 행의 자기 클릭 ≤ k 인 오답
      pairs_row               auc_row 에 쓴 (정답, 오답) 쌍 수
      e_pos_med, e_neg_med    묶음에서 정답 · 오답의 사건인기 e 중앙값
  result.json                     위 전체
  <run>_<split>_by_age_k.csv      "최신이면서 클릭이 적은" 후보: 나이 ≤ a 시간 그리고 자기 클릭 ≤ k (a = 1 · 2 · 3 · 6 · 12 · 전체)
      by_k 와 같은 열 + age_h. 갓 나와서 아직 클릭이 안 쌓인 기사만 골라 사건인기가 도움이 되는지 본다.
      (나이 = 노출 시각 − 발행 시각, 시간)
보는 법: auc_row (가장 직접적인 기준) 가 0.55 ~ 0.6 이상인 k 가 있으면 결합 실험(사건인기 × [자기 클릭 ≤ k])을 해 볼 만하다.
         0.5 근처면 자기 클릭이 적은 후보 안에서도 사건인기가 정답을 못 가려내므로 결합해도 오르지 않는다.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_test import REPO  # noqa: E402
from surge_fusion import count_window, load_click_log, load_split, paths, sorted_times_by, to_s  # noqa: E402

KS = [0, 1, 2, 3, 5, 10, 20, 50]
AGES = [1, 2, 3, 6, 12, None]          # None = 나이 조건 없음
KS_AGE = [0, 2, 5, 10, 20, 50]
BINS = [(0, 0), (1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 49), (50, 99), (100, 199), (200, 499), (500, 10 ** 9)]


def log(msg):
    print(msg, flush=True)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(정답 값 > 오답 값) + 0.5 P(같음). 순위 합으로 한 번에."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    x = np.concatenate([pos, neg])
    r = pd.Series(x).rank(method="average").to_numpy()
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def row_auc(e: np.ndarray, y: np.ndarray, low: np.ndarray) -> tuple:
    """행(5칸) 안에서 자기 클릭 ≤ k 인 정답과 같은 행의 자기 클릭 ≤ k 인 오답 쌍만 비교."""
    E, Y, Lw = e.reshape(-1, 5), y.reshape(-1, 5) == 1, low.reshape(-1, 5)
    pos_ok = (Y & Lw).any(1)
    ep = np.where(Y, E, 0).sum(1)                       # 행의 정답 e
    negm = (~Y) & Lw & pos_ok[:, None]                  # 비교할 오답
    gt = ((ep[:, None] > E) & negm).sum()
    eq = ((ep[:, None] == E) & negm).sum()
    n = int(negm.sum())
    return (float((gt + 0.5 * eq) / n) if n else float("nan")), n


def stats(e, n_ev, y, low):
    pos = y == 1
    lp, ln = low & pos, low & ~pos
    ra, rn = row_auc(e, y, low)
    return {"n_pos": int(lp.sum()), "n_neg": int(ln.sum()), "pos_share": float(lp.sum() / max(low.sum(), 1)),
            "rows_pos_low": float(lp.reshape(-1, 5).any(1).mean()),
            "auc_pool": auc(e[lp], e[ln]), "auc_pool_incl": auc(n_ev[lp], n_ev[ln]), "auc_row": ra, "pairs_row": rn,
            "e_pos_med": float(np.median(e[lp])) if lp.any() else float("nan"),
            "e_neg_med": float(np.median(e[ln])) if ln.any() else float("nan")}


def new_out_dir(base: Path) -> Path:
    d, i = base, 2
    while d.exists():
        d, i = base.with_name(f"{base.name}_{i}"), i + 1
    d.mkdir(parents=True)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["h", "r"])
    ap.add_argument("--seed", default="42", help="후보 · 라벨을 읽을 예측 파일의 seed (결과와 무관)")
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

    log("클릭 기록 읽는 중")
    clicks = load_click_log(raw)
    by_art = sorted_times_by(clicks.a.to_numpy(), clicks.t.to_numpy())
    arts = pd.read_parquet(raw / "articles.parquet", columns=["article_id", "published_time"])
    pub = dict(zip(arts.article_id.astype(np.int64), to_s(arts.published_time)))

    out = None
    result = {"window_hours": a.window_hours, "ks": KS, "runs": {}}
    for run in a.runs:
        P = paths(run, pre, v2, a.exp_prefix, a.seed)
        need = [P["sid"], *P["seq"].values(), *P["pred"].values()]
        miss = [str(x) for x in need if not x.exists()]
        if miss:
            log(f"[{run}] 입력 없음 → 건너뜀: {miss}")
            continue
        out = out or new_out_dir(v2 / "analysis" / "idea1_lowclick_diag")
        sid = pd.read_parquet(P["sid"], columns=["article_id", "c1", "c2"])
        a2e = dict(zip(sid.article_id.astype(np.int64), sid.c1.astype(np.int64) * 100_000 + sid.c2.astype(np.int64)))
        cev = clicks.a.map(a2e)
        ok = cev.notna().to_numpy()
        by_ev = sorted_times_by(cev[ok].astype(np.int64).to_numpy(), clicks.t.to_numpy()[ok])
        result["runs"][run] = {}
        for split in ["val", "test"]:
            p, _ = load_split(P["pred"][split], P["seq"][split])
            aid, t = p.article_id.to_numpy(), p.t.to_numpy()
            n_own = count_window(by_art, aid, t, window_s)
            ev = p.c1.to_numpy().astype(np.int64) * 100_000 + p.c2.to_numpy().astype(np.int64)
            n_ev = count_window(by_ev, ev, t, window_s)
            e_other = np.clip(n_ev - n_own, 0, None)
            y = p.label.to_numpy()
            pos = y == 1

            dist = []
            for lo, hi in BINS:
                m = (n_own >= lo) & (n_own <= hi)
                dist.append({"자기 클릭": f"{lo}" if lo == hi else (f"{lo}~{hi}" if hi < 10 ** 9 else f"{lo}+"),
                             "정답 비율": float(m[pos].mean()), "오답 비율": float(m[~pos].mean()),
                             "정답 누적": float((n_own[pos] <= hi).mean()), "오답 누적": float((n_own[~pos] <= hi).mean())})
            q = lambda x: {f"p{k}": float(np.percentile(x, k)) for k in (10, 25, 50, 75, 90)}

            byk = [{"k": k, **stats(e_other, n_ev, y, n_own <= k)} for k in KS]
            pt = np.array([pub.get(int(x), np.nan) for x in aid], dtype="float64")
            age_h = np.nan_to_num(np.clip((t - pt) / 3600.0, 0, None), nan=1e9)
            byak = [{"age_h": "전체" if a_ is None else a_, "k": k,
                     **stats(e_other, n_ev, y, (n_own <= k) & (age_h <= (1e18 if a_ is None else a_)))}
                    for a_ in AGES for k in KS_AGE]
            pd.DataFrame(dist).to_csv(out / f"{run}_{split}_click_dist.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(byk).to_csv(out / f"{run}_{split}_by_k.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(byak).to_csv(out / f"{run}_{split}_by_age_k.csv", index=False, encoding="utf-8-sig")
            result["runs"][run][split] = {"rows": int(len(y) // 5), "own_clicks_pos": q(n_own[pos]), "own_clicks_neg": q(n_own[~pos]),
                                          "dist": dist, "by_k": byk, "by_age_k": byak,
                                          "age_pos": q(age_h[pos]), "age_neg": q(age_h[~pos])}

            log(f"\n===== {run.upper()} · {split} ({len(y) // 5:,}행, 창 {a.window_hours:g}시간) =====")
            log(f"자기 클릭 수 분위수 (p10 / p25 / p50 / p75 / p90)  정답 {[round(v) for v in q(n_own[pos]).values()]}"
                f"  오답 {[round(v) for v in q(n_own[~pos]).values()]}")
            log(f"{'자기 클릭':>10} {'정답 비율':>9} {'오답 비율':>9} {'정답 누적':>9} {'오답 누적':>9}")
            for r in dist:
                log(f"{r['자기 클릭']:>10} {r['정답 비율']:9.2%} {r['오답 비율']:9.2%} {r['정답 누적']:9.2%} {r['오답 누적']:9.2%}")
            log(f"\n{'k':>4} {'정답 수':>8} {'오답 수':>8} {'정답 비율':>9} {'영향 행':>8} {'AUC 묶음':>8} {'(포함)':>7} {'AUC 행안':>8} {'쌍 수':>8} {'e 정답 중앙':>10} {'e 오답 중앙':>10}")
            for r in byk:
                log(f"{r['k']:>4} {r['n_pos']:>8,} {r['n_neg']:>8,} {r['pos_share']:9.2%} {r['rows_pos_low']:8.2%} "
                    f"{r['auc_pool']:8.3f} {r['auc_pool_incl']:7.3f} {r['auc_row']:8.3f} {r['pairs_row']:>8,} {r['e_pos_med']:10.0f} {r['e_neg_med']:10.0f}")
            log(f"\n[최신 · 클릭 적은 후보] 나이 분위수 (p10 / p25 / p50 / p75 / p90, 시간)  정답 {[round(v, 1) for v in q(age_h[pos]).values()]}"
                f"  오답 {[round(v, 1) for v in q(age_h[~pos]).values()]}")
            log(f"{'나이≤':>6} {'k':>4} {'정답 수':>8} {'오답 수':>8} {'정답 비율':>9} {'영향 행':>8} {'AUC 행안':>8} {'쌍 수':>8} {'e 정답':>7} {'e 오답':>7}")
            for r in byak:
                a_ = r["age_h"]
                log(f"{(str(a_) + 'h') if a_ != '전체' else '전체':>6} {r['k']:>4} {r['n_pos']:>8,} {r['n_neg']:>8,} {r['pos_share']:9.2%} "
                    f"{r['rows_pos_low']:8.2%} {r['auc_row']:8.3f} {r['pairs_row']:>8,} {r['e_pos_med']:7.0f} {r['e_neg_med']:7.0f}")

    if out is None:
        sys.exit("돌린 실험이 없습니다 (입력 경로 확인)")
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"\n저장: {out}")


if __name__ == "__main__":
    main()
