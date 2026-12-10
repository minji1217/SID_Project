"""TODO1 진단 6 (견고성 확인): 과하게 고른 코드 몇 개의 채운 새 기사를 빼면 차이가 남는지 본다 (읽기만, 학습 없음).

    python experiments/llm_entity_fill_v1/diagnose_without_top_codes.py \
        --old-tf   data/output/c2_fixed_v1/transformer \
        --new-tf   data/output/llm_entity_fill_v1/regen/c2/transformer \
        --pre      data/output/llm_entity_fill_v1/regen/pre \
        --changes  data/output/llm_entity_fill_v1/regen/raw/augment_changes.parquet \
        --out      data/output/llm_entity_fill_v1/regen/diagnose_without_top_codes.json

  1. LLM 채움 모델이 채운 새 기사를 가장 과하게 고른 (c1,c2,c3) 코드를 순서대로 센다
     (과하게 고름 = 고른 횟수 − 정답 횟수, seed 3개 평균. diagnose_filled_sid_codes.py 의 3번과 같은 순위)
  2. 위 N 개 코드 (N = 0 · 1 · 2 · 3 · 5 · 10) 의 채운 새 기사가 후보로 낀 문제를 뺀다
  3. 남은 문제에서 기존 · LLM 채움 Top-1 비교
     - 같은 문제 (정답 · 오답 4개 같음) 만: 차이 · bootstrap 95% · seed별
     - 공식 전체 (각자 자기 test 문제) 에서 같은 기사들이 낀 문제를 뺀 것도 함께
  빼고 나서 차이가 0 근처 → −0.61% 는 기사 몇 개 때문. 차이가 남음 → 넓은 효과도 있음.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_test_drop import SEEDS, load_runs  # noqa: E402

CODE = ["c1", "c2", "c3"]
NS = (0, 1, 2, 3, 5, 10)


def pct(x):
    return f"{x:.2%}" if x == x else "-"


def new_articles(pre: Path) -> set:
    p = pre / "exports" / "rqvae_inputs" / "validation_article_master.parquet"
    return set(pd.read_parquet(p, columns=["article_id"]).article_id.astype(np.int64))


def picks(tf: Path, var: str) -> pd.DataFrame:
    """후보 행마다 seed 3개 평균 '1등으로 고름' (같은 순서인지 확인)."""
    base = None
    for s in SEEDS:
        p = tf / f"{var}_seed{s}" / "test_candidate_scores.parquet"
        if not p.exists():
            sys.exit(f"없음: {p}")
        d = pd.read_parquet(p, columns=["sample_index", "article_id", "label", "is_top1"] + CODE)
        if base is None:
            base = d[["sample_index", "article_id", "label"] + CODE].copy()
            base["pick"] = 0.0
        elif not (d.sample_index.equals(base.sample_index) and d.article_id.equals(base.article_id)):
            sys.exit(f"seed {s} 의 test 후보 순서가 다름: {tf}")
        base["pick"] += d.is_top1.astype(float).to_numpy() / len(SEEDS)
    base["article_id"] = base.article_id.astype(np.int64)
    return base


def has_any(df: pd.DataFrame, arts: set, negs_col: str) -> np.ndarray:
    if not arts:
        return np.zeros(len(df), bool)
    return (df.pos.isin(arts) | df[negs_col].map(lambda t: any(x in arts for x in t))).to_numpy()


def main():
    ap = argparse.ArgumentParser()
    for k in ("old-tf", "new-tf", "pre", "changes"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--variant", default="a0p5_g1")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    ch = pd.read_parquet(a.changes, columns=["article_id", "n_added"])
    filled = set(ch[ch.n_added > 0].article_id.astype(np.int64))
    nf_set = filled & new_articles(a.pre)
    print(f"채운 새 기사 {len(nf_set):,}")

    # 1. 과하게 고른 코드 순위 (LLM 채움 모델, 채운 새 기사만)
    d = picks(a.new_tf, a.variant)
    nf = d[d.article_id.isin(nf_set)]
    rank = nf.groupby(CODE).agg(occ=("label", "size"), picks=("pick", "sum"), pos=("label", "sum")).reset_index()
    rank["over"] = rank.picks - rank.pos
    rank = rank.sort_values("over", ascending=False).reset_index(drop=True)
    total_over = float(nf.pick.sum() - nf.label.sum())
    print(f"\n1. 과하게 고른 코드 순위 (채운 새 기사 전체 과하게 고름 {total_over:,.0f})")
    for r in rank.head(max(NS)).itertuples():
        print(f"   {r.Index + 1:>2}. ({r.c1},{r.c2},{r.c3}) 등장 {r.occ:,} · 고름 {r.picks:,.0f} · 정답 {int(r.pos):,}"
              f" · 과하게 {r.over:,.0f}")
    arts_by_code = nf.groupby(CODE).article_id.agg(lambda v: set(int(x) for x in v))

    # 2 · 3
    O, N = load_runs(a.old_tf, a.variant), load_runs(a.new_tf, a.variant)
    j = O.merge(N, on=["impression_id", "pos"], how="inner", suffixes=("_o", "_n"))
    same = j[j.negs_o == j.negs_n].reset_index(drop=True)
    rng = np.random.default_rng(0)
    res = {"채운 새 기사": len(nf_set), "과하게 고름 전체": total_over,
           "코드 순위": [{"코드": [int(r.c1), int(r.c2), int(r.c3)], "등장": int(r.occ), "고름": float(r.picks),
                       "정답": int(r.pos), "과하게 고름": float(r.over)} for r in rank.head(max(NS)).itertuples()],
           "뺀 결과": {}}
    print(f"\n2 · 3. 위 N 개 코드의 채운 새 기사가 낀 문제를 빼고 Top-1 (같은 문제 {len(same):,} 행 · 공식 기존 {len(O):,} · LLM {len(N):,})")
    for n in NS:
        arts = set().union(*[arts_by_code[tuple(r)] for r in rank.head(n)[CODE].itertuples(index=False)]) if n else set()
        keep = ~has_any(same, arts, "negs_o")
        s = same[keep]
        diff = (s.correct_n - s.correct_o).to_numpy()
        bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(a.boot)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        ps_o = {k: float(s[f"correct_{k}_o"].mean()) for k in SEEDS}
        ps_n = {k: float(s[f"correct_{k}_n"].mean()) for k in SEEDS}
        oo, nn = O[~has_any(O, arts, "negs")], N[~has_any(N, arts, "negs")]
        row = {"뺀 기사": len(arts), "뺀 문제 (같은 문제)": int((~keep).sum()), "남은 같은 문제": int(len(s)),
               "기존 Top-1": float(s.correct_o.mean()), "LLM Top-1": float(s.correct_n.mean()),
               "차이": float(diff.mean()), "bootstrap 95%": [float(lo), float(hi)],
               "seed별 기존": ps_o, "seed별 LLM": ps_n,
               "공식 전체에서 빼고": {"기존 행": int(len(oo)), "LLM 행": int(len(nn)),
                              "기존 Top-1": float(oo.correct.mean()), "LLM Top-1": float(nn.correct.mean())}}
        res["뺀 결과"][str(n)] = row
        print(f"\n   [코드 {n}개 · 기사 {len(arts)}개 뺌] 뺀 문제 {(~keep).sum():,} ({(~keep).mean():.1%}) · 남은 {len(s):,}")
        print(f"     같은 문제  기존 {pct(row['기존 Top-1'])} · LLM {pct(row['LLM Top-1'])} · 차이 {100 * diff.mean():+.2f}%"
              f" · 95% [{100 * lo:+.2f}%, {100 * hi:+.2f}%]")
        print("     seed별 기존 " + " · ".join(f"{k}: {pct(v)}" for k, v in ps_o.items())
              + " / LLM " + " · ".join(f"{k}: {pct(v)}" for k, v in ps_n.items()))
        g = row["공식 전체에서 빼고"]
        print(f"     공식 전체  기존 {pct(g['기존 Top-1'])} ({g['기존 행']:,}행) · LLM {pct(g['LLM Top-1'])} ({g['LLM 행']:,}행)"
              f" · 차이 {100 * (g['LLM Top-1'] - g['기존 Top-1']):+.2f}%")

    if a.out:
        if a.out.exists():
            print(f"\n{a.out} 이 이미 있어 쓰지 않음")
        else:
            a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str))
            print(f"\n저장: {a.out}")
    print("DIAGNOSE_WITHOUT_TOP_CODES_DONE")


if __name__ == "__main__":
    main()
