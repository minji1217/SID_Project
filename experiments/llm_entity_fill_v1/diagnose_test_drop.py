"""TODO1 진단: LLM 개체 채움 뒤 test Top-1 이 왜 내려갔는지 본다 (읽기만, 학습 없음).

    python experiments/llm_entity_fill_v1/diagnose_test_drop.py \
        --old-exp  data/output/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42 \
        --new-exp  data/output/llm_entity_fill_v1/regen/pre/experiments/llmfill_a0p5_g1_s42 \
        --old-tf   data/output/c2_fixed_v1/transformer \
        --new-tf   data/output/llm_entity_fill_v1/regen/c2/transformer \
        --changes  data/output/llm_entity_fill_v1/regen/raw/augment_changes.parquet \
        --out      data/output/llm_entity_fill_v1/regen/diagnose_test_drop.json

보는 것
  1. SID 모양: (c1) · (c1,c2) · (c1,c2,c3) 종류 수, 같은 (c1,c2,c3) 를 다른 기사와 나눠 쓰는 비율
     — 전체 / LLM 채운 기사 / 나머지 로 나눠서. 그리고 기존과 새 SID 가 기사를 얼마나 비슷하게 묶는지 (ARI)
  2. Test 문제 비교: 오답 후보 4개는 SID 를 보고 고르므로 SID 가 바뀌면 문제도 일부 바뀐다.
     (impression, 정답) 이 같고 오답 4개까지 같은 행 = "같은 문제". 같은 문제 / 한쪽에만 있는 문제로 나눠 Top-1
  3. 같은 문제에서 짝 비교: 기존만 맞힘 · 새것만 맞힘 개수 (seed 3개 평균), 행을 다시 뽑는 bootstrap 95% 구간
     (이 구간은 test 문제 표본 흔들림만 담는다. 학습 · RQ-VAE · KMeans 의 흔들림은 담지 않음)
  4. LLM 채운 기사가 끼어 있는 문제인지로 나눠 Top-1: 정답이 채운 기사 / 오답에만 있음 / 없음
  5. 단계별: 후보 5개 중 정답의 c1 점수(c1_log_prob)가 가장 높은 비율 — c1 단계에서 이미 틀리는지
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = (42, 123, 2026)
SID_REL = "post_rqvae/article_semantic_ids.parquet"


def pct(x):
    return f"{x:.2%}" if x == x else "-"


def sid_shape(sid: pd.DataFrame, targets: set) -> dict:
    out = {}
    key = list(zip(sid.c1, sid.c2, sid.c3))
    size = pd.Series(key).map(pd.Series(key).value_counts())
    is_t = sid.article_id.isin(targets).to_numpy()
    for name, m in (("전체", np.ones(len(sid), bool)), ("LLM 채운 기사", is_t), ("나머지", ~is_t)):
        s = sid[m]
        out[name] = {
            "기사": int(m.sum()),
            "c1 종류": int(s.c1.nunique()),
            "(c1,c2) 종류": int(s[["c1", "c2"]].drop_duplicates().shape[0]),
            "(c1,c2,c3) 종류": int(s[["c1", "c2", "c3"]].drop_duplicates().shape[0]),
            "(c1,c2,c3) 를 다른 기사와 나눠 씀": float((size.to_numpy()[m] > 1).mean()) if m.any() else float("nan"),
        }
    return out


def load_pred(tf_root: Path, var: str, seed: int) -> pd.DataFrame:
    p = tf_root / f"{var}_seed{seed}" / "test_candidate_scores.parquet"
    if not p.exists():
        sys.exit(f"없음: {p}")
    d = pd.read_parquet(p, columns=["sample_index", "impression_id", "article_id", "label",
                                    "candidate_score", "c1_log_prob", "top1_correct"])
    if (d.groupby("sample_index").size() != 5).any():
        sys.exit(f"후보가 5개가 아닌 행이 있음: {p}")
    d["article_id"] = d.article_id.astype(np.int64)
    pos = d[d.label == 1].set_index("sample_index").article_id
    if len(pos) != d.sample_index.nunique():
        sys.exit(f"정답이 1개가 아닌 행이 있음: {p}")
    neg = d[d.label == 0].groupby("sample_index").article_id.agg(lambda v: tuple(sorted(int(x) for x in v)))
    # c1 단계: 정답의 c1 점수가 후보 중 가장 높은가 (동점 포함)
    c1max = d.groupby("sample_index").c1_log_prob.max()
    c1pos = d[d.label == 1].set_index("sample_index").c1_log_prob
    first = d.groupby("sample_index").first()
    r = pd.DataFrame({
        "impression_id": first.impression_id.astype(np.int64),
        "pos": pos, "negs": neg,
        "correct": first.top1_correct.astype(float),
        "c1_hit": (c1pos >= c1max - 1e-9).astype(float),
    })
    return r.reset_index()


def load_runs(tf_root: Path, var: str) -> pd.DataFrame:
    """seed 3개를 (impression, 정답, 오답) 행으로 합친다. seed 끼리 문제가 같은지 확인."""
    base = None
    for s in SEEDS:
        r = load_pred(tf_root, var, s)
        if base is None:
            base = r[["impression_id", "pos", "negs"]].copy()
        elif not (r[["impression_id", "pos", "negs"]].equals(base[["impression_id", "pos", "negs"]])):
            sys.exit(f"seed {s} 의 test 문제가 seed {SEEDS[0]} 와 다름: {tf_root}")
        base[f"correct_{s}"] = r.correct.to_numpy()
        base[f"c1hit_{s}"] = r.c1_hit.to_numpy()
    base["correct"] = base[[f"correct_{s}" for s in SEEDS]].mean(axis=1)
    base["c1_hit"] = base[[f"c1hit_{s}" for s in SEEDS]].mean(axis=1)
    if base.duplicated(["impression_id", "pos"]).any():
        sys.exit(f"(impression, 정답) 이 겹치는 행이 있음: {tf_root}")
    return base


def top1(df, col="correct"):
    return float(df[col].mean()) if len(df) else float("nan")


def per_seed(df):
    return {s: float(df[f"correct_{s}"].mean()) if len(df) else float("nan") for s in SEEDS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-exp", required=True)
    ap.add_argument("--new-exp", required=True)
    ap.add_argument("--old-tf", required=True)
    ap.add_argument("--new-tf", required=True)
    ap.add_argument("--changes", required=True, help="augment_changes.parquet (LLM 채운 대상 기사)")
    ap.add_argument("--variant", default="a0p5_g1")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default=None, help="결과 json (이미 있으면 쓰지 않음)")
    a = ap.parse_args()

    ch = pd.read_parquet(a.changes, columns=["article_id", "split", "n_added"])
    targets = set(ch.article_id.astype(np.int64))
    filled = set(ch[ch.n_added > 0].article_id.astype(np.int64))
    print(f"LLM 채운 대상 {len(targets):,} (실제로 개체가 더해진 기사 {len(filled):,})")
    res = {"대상": len(targets), "개체가 더해진 대상": len(filled)}

    # 1. SID 모양
    from sklearn.metrics import adjusted_rand_score
    so = pd.read_parquet(Path(a.old_exp) / SID_REL, columns=["article_id", "c1", "c2", "c3"])
    sn = pd.read_parquet(Path(a.new_exp) / SID_REL, columns=["article_id", "c1", "c2", "c3"])
    for s in (so, sn):
        s["article_id"] = s.article_id.astype(np.int64)
    if set(so.article_id) != set(sn.article_id):
        sys.exit("기존 · 새 SID 파일의 기사 목록이 다름")
    shape = {"기존": sid_shape(so, targets), "LLM": sid_shape(sn, targets)}
    res["SID 모양"] = shape
    print("\n1. SID 모양 (기존 → LLM)")
    for g in ("전체", "LLM 채운 기사", "나머지"):
        o, n = shape["기존"][g], shape["LLM"][g]
        print(f"   [{g}] 기사 {o['기사']:,} · c1 {o['c1 종류']} → {n['c1 종류']} · (c1,c2) {o['(c1,c2) 종류']:,} → {n['(c1,c2) 종류']:,}"
              f" · (c1,c2,c3) {o['(c1,c2,c3) 종류']:,} → {n['(c1,c2,c3) 종류']:,}"
              f" · 나눠 씀 {pct(o['(c1,c2,c3) 를 다른 기사와 나눠 씀'])} → {pct(n['(c1,c2,c3) 를 다른 기사와 나눠 씀'])}")
    m = so.merge(sn, on="article_id", suffixes=("_o", "_n"))
    lab = lambda d, cols: pd.factorize(pd.Series(list(zip(*[d[c] for c in cols]))))[0]
    ari = {}
    for name, cols in (("c1", ["c1"]), ("(c1,c2)", ["c1", "c2"]), ("(c1,c2,c3)", ["c1", "c2", "c3"])):
        ari[name] = float(adjusted_rand_score(lab(m, [c + "_o" for c in cols]), lab(m, [c + "_n" for c in cols])))
    res["기존·LLM SID 묶음 비슷한 정도 (ARI, 1=같음)"] = ari
    print("   기존과 LLM 이 기사를 같은 묶음으로 넣는 정도 (ARI, 1 이면 똑같음): "
          + " · ".join(f"{k} {v:.3f}" for k, v in ari.items()))

    # 2. Test 문제 비교
    O, N = load_runs(Path(a.old_tf), a.variant), load_runs(Path(a.new_tf), a.variant)
    j = O.merge(N, on=["impression_id", "pos"], how="outer", suffixes=("_o", "_n"), indicator=True)
    same = j[(j._merge == "both") & (j.negs_o == j.negs_n)]
    diffneg = j[(j._merge == "both") & (j.negs_o != j.negs_n)]
    only_o, only_n = j[j._merge == "left_only"], j[j._merge == "right_only"]
    print(f"\n2. Test 문제: 기존 {len(O):,} 행 · LLM {len(N):,} 행")
    rows = [
        ("공식 전체", O, N, "correct"),
        ("같은 문제 (정답 · 오답 4개 같음)", same, same, None),
        ("정답은 같고 오답이 다름", diffneg, diffneg, None),
        ("기존에만 있는 문제", only_o, None, None),
        ("LLM 에만 있는 문제", None, only_n, None),
    ]
    t2 = {}
    for name, do, dn, _ in rows:
        vo = top1(do, "correct_o" if do is not None and "correct_o" in do else "correct") if do is not None else float("nan")
        vn = top1(dn, "correct_n" if dn is not None and "correct_n" in dn else "correct") if dn is not None else float("nan")
        n = len(do) if do is not None else len(dn)
        t2[name] = {"행": int(n), "기존 Top-1": vo, "LLM Top-1": vn}
        print(f"   {name:24s} {n:>8,} 행 · 기존 {pct(vo)} · LLM {pct(vn)}"
              + (f" · 차이 {100 * (vn - vo):+.2f}%" if vo == vo and vn == vn else ""))
    res["Test 문제 비교"] = t2

    # 3. 같은 문제 짝 비교
    d = (same.correct_n - same.correct_o).to_numpy()
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(a.boot)] if len(d) else [np.nan]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    only_old = int(((same.correct_o > 0.5) & (same.correct_n < 0.5)).sum())
    only_new = int(((same.correct_n > 0.5) & (same.correct_o < 0.5)).sum())
    ps_o = {s: float(same[f"correct_{s}_o"].mean()) for s in SEEDS}
    ps_n = {s: float(same[f"correct_{s}_n"].mean()) for s in SEEDS}
    res["같은 문제 짝 비교"] = {"차이 평균": float(d.mean()) if len(d) else None, "bootstrap 95%": [float(lo), float(hi)],
                          "기존만 맞힘(seed 과반)": only_old, "LLM 만 맞힘(seed 과반)": only_new,
                          "seed별 기존": ps_o, "seed별 LLM": ps_n}
    print(f"\n3. 같은 문제 {len(same):,} 행 짝 비교 (seed 3개 평균)")
    print(f"   차이 {100 * d.mean():+.2f}% · bootstrap 95% [{100 * lo:+.2f}%, {100 * hi:+.2f}%] (test 표본 흔들림만)")
    print(f"   seed 과반 기준 기존만 맞힘 {only_old:,} · LLM 만 맞힘 {only_new:,}")
    print("   seed별 기존 " + " · ".join(f"{s}: {pct(v)}" for s, v in ps_o.items())
          + " / LLM " + " · ".join(f"{s}: {pct(v)}" for s, v in ps_n.items()))

    # 4. LLM 채운 기사가 끼어 있는지
    def kind(row):
        if row.pos in filled:
            return "정답이 채운 기사"
        if any(x in filled for x in row.negs_o):
            return "오답에만 채운 기사"
        return "채운 기사 없음"
    t4 = {}
    print("\n4. 같은 문제를 LLM 채운 기사가 끼어 있는지로 나눔")
    if len(same):
        k = same.apply(kind, axis=1)
        for g in ("정답이 채운 기사", "오답에만 채운 기사", "채운 기사 없음"):
            s = same[k == g]
            vo, vn = top1(s, "correct_o"), top1(s, "correct_n")
            t4[g] = {"행": int(len(s)), "기존 Top-1": vo, "LLM Top-1": vn}
            print(f"   {g:14s} {len(s):>8,} 행 ({len(s) / len(same):.1%}) · 기존 {pct(vo)} · LLM {pct(vn)}"
                  + (f" · 차이 {100 * (vn - vo):+.2f}%" if len(s) else ""))
    res["채운 기사 포함 여부"] = t4

    # 5. c1 단계
    t5 = {"공식 전체": {"기존": top1(O, "c1_hit"), "LLM": top1(N, "c1_hit")},
          "같은 문제": {"기존": top1(same, "c1_hit_o"), "LLM": top1(same, "c1_hit_n")}}
    res["c1 단계에서 정답 점수가 가장 높은 비율"] = t5
    print("\n5. 후보 5개 중 정답의 c1 점수가 가장 높은 비율 (동점 포함)")
    for g, v in t5.items():
        print(f"   {g:10s} 기존 {pct(v['기존'])} · LLM {pct(v['LLM'])} · 차이 {100 * (v['LLM'] - v['기존']):+.2f}%")

    if a.out:
        out = Path(a.out)
        if out.exists():
            print(f"\n{out} 이 이미 있어 쓰지 않음")
        else:
            out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str))
            print(f"\n저장: {out}")
    print("DIAGNOSE_TEST_DROP_DONE")


if __name__ == "__main__":
    main()
