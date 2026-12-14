"""진단 3: 점수 분해. Transformer 의 후보 점수 = c1 점수 + c2 점수 + c3 점수 중 c3 점수가 Top-1 에 얼마나 도움이 되는지 본다.
학습 없음 · GPU 없음. 기존 test 결과 파일(seed 3개)만 읽는다. 기존 파일은 고치지 않는다.

    cd ~/minji/SID_tune
    python experiments/code_rarity_v1/diagnose_score_parts.py \
        --exp  data/output/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42 \
        --tf   data/output/c2_fixed_v1/transformer \
        --variant a0p5_g1 \
        --out  data/output/code_rarity_v1/score_parts_c2fixed_orig.json

보는 것
  1. 점수 조합별 Top-1: c1+c2+c3 (원래), c3 무게 1.5 · 0.75 · 0.5 · 0.25 · 0 (= c1+c2), c1 · c2 · c3 하나씩, 하나씩 뺀 것
     · test 결과로 무게를 고르면 test 를 보고 맞춘 셈이므로, 이 표는 '방향을 보는 진단'으로만 쓴다.
     · 모델은 c3 를 포함해 학습됐으므로 'c3 를 뺀 점수' ≠ 'c3 없이 학습한 모델'.
  2. c3 점수가 1등을 바꾼 행: c1+c2 로 고른 것과 c1+c2+c3 로 고른 것을 비교해 맞게 바꾼 행 · 틀리게 바꾼 행
  3. 1 · 2 를 정답 c3 의 Train 정답 횟수 구간(0 · 1–9 · 10–99 · 100–999 · 1000+)별로
  4. seed 별 Top-1 과 seed 간 차이 (나중 실험의 성공 기준이 우연보다 큰지 보는 데 씀)

동점 처리: 한 행에서 최고점이 k 개 후보에 같이 있으면, 정답이 그 안에 있을 때 1/k 로 센다 (무작위로 하나 고르는 것의 기댓값).
c1 점수만 쓰면 같은 c1 후보끼리 점수가 같아 동점이 흔하기 때문.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_code_rarity import BIN_NAMES, BINS, SEEDS, SID_REL, TRAIN_REL, list_col, pct  # noqa: E402

LEVELS = ("c1", "c2", "c3")
# 이름 → (c1, c2, c3) 무게
COMBOS = {
    "c1+c2+c3 (원래)": (1, 1, 1),
    "c3 ×1.5": (1, 1, 1.5),
    "c3 ×0.75": (1, 1, 0.75),
    "c3 ×0.5": (1, 1, 0.5),
    "c3 ×0.25": (1, 1, 0.25),
    "c1+c2 (c3 뺌)": (1, 1, 0),
    "c1+c3 (c2 뺌)": (1, 0, 1),
    "c2+c3 (c1 뺌)": (0, 1, 1),
    "c1 만": (1, 0, 0),
    "c2 만": (0, 1, 0),
    "c3 만": (0, 0, 1),
}
BASE, NO_C3 = "c1+c2+c3 (원래)", "c1+c2 (c3 뺌)"
TOL = 1e-6  # 점수 동점 판정


def train_c3_counts(exp: Path) -> pd.Series:
    """c3 번호마다 Train 1pos4neg 정답 기사의 c3 로 나온 행 수."""
    sid = pd.read_parquet(exp / SID_REL, columns=["article_id", "c3"])
    sid["article_id"] = sid.article_id.astype(np.int64)
    if sid.article_id.duplicated().any():
        sys.exit("SID 파일에 같은 기사가 두 번 있음")
    sid = sid.set_index("article_id")
    tr = exp / TRAIN_REL
    _, cand = list_col(tr, "candidate_article_ids")
    _, lab = list_col(tr, "candidate_labels")
    if len(cand) != len(lab) or len(cand) % 5:
        sys.exit(f"Train 후보 수가 맞지 않음: {tr}")
    pos = cand[lab.astype(np.int64) == 1].astype(np.int64)
    if len(pos) != len(cand) // 5:
        sys.exit("Train 행마다 정답이 1개가 아님")
    idx = sid.index.get_indexer(pos)
    if (idx < 0).any():
        sys.exit(f"SID 가 없는 Train 정답 기사 {(idx < 0).sum()}개")
    print(f"Train 행 {len(pos):,}")
    return sid.iloc[idx].c3.astype(np.int64).value_counts()


def load_seed(path: Path) -> pd.DataFrame:
    cols = ["sample_index", "article_id", "label", "is_top1", "c1", "c2", "c3"] + [f"{l}_log_prob" for l in LEVELS]
    d = pd.read_parquet(path, columns=cols)
    g = d.groupby("sample_index")
    if (g.size() != 5).any() or (g.label.sum() != 1).any():
        sys.exit(f"후보 5개 · 정답 1개가 아닌 행이 있음: {path}")
    if (g.is_top1.sum() != 1).any():
        sys.exit(f"1등 표시가 1개가 아닌 행이 있음: {path}")
    return d.sort_values(["sample_index", "article_id"]).reset_index(drop=True)


def row_correct(score: np.ndarray, label: np.ndarray) -> np.ndarray:
    """score, label: [행, 5]. 행마다 맞힘 기댓값 (동점이면 1/k)."""
    mx = score.max(axis=1, keepdims=True)
    top = score >= mx - TOL
    return (top & (label == 1)).sum(axis=1) / top.sum(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=Path, required=True, help="후보 실험 폴더 (SID · Train 후보 파일이 있는 곳)")
    ap.add_argument("--tf", type=Path, required=True, help="Transformer 결과 폴더 (<variant>_seed<s>/test_candidate_scores.parquet)")
    ap.add_argument("--variant", default="a0p5_g1")
    ap.add_argument("--out", type=Path, default=None, help="결과 json (이미 있으면 쓰지 않고 멈춤)")
    a = ap.parse_args()
    if a.out and a.out.exists():
        sys.exit(f"이미 있음 (덮어쓰지 않음): {a.out}")

    cnt = train_c3_counts(a.exp)

    per_seed = {k: [] for k in COMBOS}       # seed 별 Top-1
    row_acc = {k: None for k in COMBOS}      # 행별 맞힘 (seed 평균)
    agree = []
    key = None
    for s in SEEDS:
        p = a.tf / f"{a.variant}_seed{s}" / "test_candidate_scores.parquet"
        if not p.exists():
            sys.exit(f"없음: {p}")
        d = load_seed(p)
        k_ = d[["sample_index", "article_id"]]
        if key is None:
            key = k_.copy()
            lab = d.label.to_numpy().reshape(-1, 5)
            ans_c3 = d.c3.to_numpy().reshape(-1, 5)[lab == 1]
        elif not k_.equals(key):
            sys.exit(f"seed {s} 의 test 후보가 seed {SEEDS[0]} 과 다름")
        lp = {l: d[f"{l}_log_prob"].to_numpy(dtype=np.float64).reshape(-1, 5) for l in LEVELS}
        # 확인: 원래 점수의 1등이 파일의 1등 표시와 같은가
        full = lp["c1"] + lp["c2"] + lp["c3"]
        top1 = d.is_top1.to_numpy().reshape(-1, 5)
        agree.append(float((full.argmax(1) == top1.argmax(1)).mean()))
        for name, w in COMBOS.items():
            sc = w[0] * lp["c1"] + w[1] * lp["c2"] + w[2] * lp["c3"]
            r = row_correct(sc, lab)
            per_seed[name].append(float(r.mean()))
            row_acc[name] = r / len(SEEDS) if row_acc[name] is None else row_acc[name] + r / len(SEEDS)

    n = len(ans_c3)
    print(f"test 행 {n:,} · 원래 점수의 1등이 파일 1등 표시와 같은 비율 (seed 별): " + " · ".join(f"{x:.4%}" for x in agree))
    if min(agree) < 0.999:
        print("  ※ 0.1% 넘게 다름: 점수 열과 1등 표시가 같은 실행에서 나온 것인지 확인 필요")

    # ---- 1. 조합별 Top-1
    res = {"test 행": int(n), "1등 일치율": agree, "조합": {}}
    base = float(np.mean(per_seed[BASE]))
    print("\n==== 1. 점수 조합별 Top-1 (seed 3개 평균, 괄호 = seed 별)")
    for name in COMBOS:
        m = float(np.mean(per_seed[name]))
        res["조합"][name] = {"Top-1": m, "seed 별": per_seed[name], "원래와 차이": m - base}
        print(f"  {name:<16} {m:7.2%}  ({' · '.join(f'{x:.2%}' for x in per_seed[name])})  원래 대비 {m - base:+.2%}")
    print("  ※ 무작위로 고르면 20%. test 로 무게를 고르면 안 됨 (진단용)")

    # ---- 2. c3 가 1등을 바꾼 행
    diff = row_acc[BASE] - row_acc[NO_C3]
    helped, hurt = float(diff[diff > 0].sum()), float(-diff[diff < 0].sum()) + 0.0  # + 0.0: -0 표시 방지
    changed = int((np.abs(diff) > 1e-12).sum())
    res["c3 가 바꾼 행"] = {"바뀐 행": changed, "맞게 바꿈 (행 수 어림)": helped, "틀리게 바꿈 (행 수 어림)": hurt,
                         "순효과 (Top-1)": (helped - hurt) / n}
    print("\n==== 2. c3 점수가 1등을 바꾼 행 (c1+c2 의 1등 vs c1+c2+c3 의 1등, seed 3개 평균)")
    print(f"  결과가 달라진 행 {changed:,}개 · 맞게 바꿈 약 {helped:,.0f}행 · 틀리게 바꿈 약 {hurt:,.0f}행"
          f" → 순효과 {(helped - hurt) / n:+.2%}")

    # ---- 3. 정답 c3 의 Train 정답 횟수 구간별
    pos_cnt = pd.Series(ans_c3).map(cnt).fillna(0).astype(np.int64).to_numpy()
    b = pd.cut(pos_cnt, BINS, labels=BIN_NAMES)
    show = [BASE, "c3 ×0.5", NO_C3, "c3 만"]
    res["구간별"] = {}
    print("\n==== 3. 정답 c3 의 Train 정답 횟수 구간별 Top-1 · c3 가 바꾼 행")
    print(f"  {'구간':<9}{'행':>9}  " + "  ".join(f"{x:>14}" for x in show) + "   맞게 · 틀리게 바꿈")
    for name in BIN_NAMES:
        m = np.asarray(b == name)
        if not m.any():
            continue
        tops = {k: float(row_acc[k][m].mean()) for k in show}
        dm = diff[m]
        h, u = float(dm[dm > 0].sum()), float(-dm[dm < 0].sum()) + 0.0
        res["구간별"][name] = {"행": int(m.sum()), "Top-1": tops, "맞게 바꿈": h, "틀리게 바꿈": u}
        print(f"  {name + '회':<9}{int(m.sum()):>9,}  " + "  ".join(f"{tops[k]:>14.1%}" for k in show) + f"   {h:,.0f} · {u:,.0f}")

    # ---- 4. seed 간 차이
    bs = per_seed[BASE]
    res["seed 간 차이"] = {"seed 별 Top-1": bs, "최대-최소": max(bs) - min(bs), "표준편차": float(np.std(bs, ddof=1))}
    print(f"\n==== 4. 원래 점수의 seed 별 Top-1: {' · '.join(f'{x:.2%}' for x in bs)}"
          f"  (최대-최소 {max(bs) - min(bs):.2%}, 표준편차 {np.std(bs, ddof=1):.2%})")

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n저장: {a.out}")
    print("SCORE_PARTS_DONE")


if __name__ == "__main__":
    main()
