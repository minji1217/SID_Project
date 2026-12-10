"""TODO1 진단 2: "채운 기사를 모델이 더 자주 고르게 됐다"는 해석이 맞는지 본다 (읽기만, 학습 없음).

    python experiments/llm_entity_fill_v1/diagnose_filled_popularity.py \
        --old-exp  data/output/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42 \
        --new-exp  data/output/llm_entity_fill_v1/regen/pre/experiments/llmfill_a0p5_g1_s42 \
        --old-tf   data/output/c2_fixed_v1/transformer \
        --new-tf   data/output/llm_entity_fill_v1/regen/c2/transformer \
        --changes  data/output/llm_entity_fill_v1/regen/raw/augment_changes.parquet \
        --out      data/output/llm_entity_fill_v1/regen/diagnose_filled_popularity.json

해석: 개체가 없던 기사는 원래 덜 클릭되는 종류였고, 예전 SID 는 그 기사들을 따로 모아 "잘 안 클릭되는 묶음"으로
학습됐다. LLM 개체를 넣자 다른 기사와 섞인 묶음으로 옮겨 가 그 신호가 흐려졌다. 이게 맞다면:
  A. 채운 기사의 정답 비율(후보로 나왔을 때 정답인 비율)이 다른 기사보다 낮다 (보통 기사는 약 20%: 후보 5개 중 정답 1개)
  B. 모델이 채운 기사를 1등으로 고르는 비율이 기존보다 늘었다 (같은 문제에서)
  C. 채운 기사가 속한 SID 묶음의 "Train 정답 비율"이 기존보다 올라갔다 (덜 클릭되는 묶음 → 보통 묶음)
     그리고 채운 기사끼리 모여 있던 정도(묶음 안 채운 기사 비율)가 줄었다
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SEEDS = (42, 123, 2026)
TRAIN_REL = "candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet"
TEST_REL = "split/test_sequences_1pos4neg.parquet"
SID_REL = "post_rqvae/article_semantic_ids.parquet"


def pct(x):
    return f"{x:.2%}" if x == x else "-"


def occurrences(path: Path) -> pd.DataFrame:
    """후보 파일 → 후보 하나당 한 줄 (row, article_id, label)."""
    t = pq.read_table(path, columns=["candidate_article_ids", "candidate_labels"])
    ids = t.column("candidate_article_ids").combine_chunks()
    lab = t.column("candidate_labels").combine_chunks()
    n = np.diff(ids.offsets.to_numpy())
    if not (n == 5).all() or not (np.diff(lab.offsets.to_numpy()) == 5).all():
        sys.exit(f"후보가 5개가 아닌 행이 있음: {path}")
    return pd.DataFrame({"row": np.repeat(np.arange(len(n)), 5),
                         "article_id": ids.flatten().to_numpy().astype(np.int64),
                         "label": lab.flatten().to_numpy().astype(np.int64)})


def pos_share(occ: pd.DataFrame, mask) -> tuple:
    s = occ[mask]
    return int(len(s)), float(s.label.mean()) if len(s) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-exp", required=True)
    ap.add_argument("--new-exp", required=True)
    ap.add_argument("--old-tf", required=True)
    ap.add_argument("--new-tf", required=True)
    ap.add_argument("--changes", required=True)
    ap.add_argument("--variant", default="a0p5_g1")
    ap.add_argument("--out", default=None, help="결과 json (이미 있으면 쓰지 않음)")
    a = ap.parse_args()
    res = {}

    ch = pd.read_parquet(a.changes, columns=["article_id", "split", "kind", "n_added"])
    ch["article_id"] = ch.article_id.astype(np.int64)
    filled = set(ch[ch.n_added > 0].article_id)
    kind = dict(zip(ch.article_id, ch.split.astype(str) + " · " + ch.kind.astype(str)))
    print(f"채운 기사 (개체가 실제로 더해진 대상) {len(filled):,}")

    # ---------------------------------------------------------------- A. 채운 기사는 덜 클릭되나 (기존 후보 파일)
    print("\nA. 후보로 나왔을 때 정답인 비율 (보통 약 20%) — 기존 후보 파일 기준")
    resA = {}
    for name, rel in (("Train 후보", TRAIN_REL), ("Test 후보", TEST_REL)):
        occ = occurrences(Path(a.old_exp) / rel)
        f = occ.article_id.isin(filled).to_numpy()
        nf, pf = pos_share(occ, f)
        no, po = pos_share(occ, ~f)
        resA[name] = {"채운 기사": {"후보 등장": nf, "정답 비율": pf}, "나머지": {"후보 등장": no, "정답 비율": po}}
        print(f"   [{name}] 채운 기사 {nf:,}번 등장 · 정답 {pct(pf)}  /  나머지 {no:,}번 · 정답 {pct(po)}"
              + (f"  → 채운 기사는 나머지의 {pf / po:.2f}배" if po == po and po > 0 and pf == pf else ""))
        sub = occ[f].assign(k=lambda d: d.article_id.map(kind))
        for k, g in sub.groupby("k"):
            print(f"      {k:28s} {len(g):>9,}번 · 정답 {pct(g.label.mean())}")
            resA[name].setdefault("종류별", {})[k] = {"후보 등장": int(len(g)), "정답 비율": float(g.label.mean())}
        del occ
    res["A 정답 비율"] = resA

    # ---------------------------------------------------------------- B. 모델이 채운 기사를 1등으로 더 고르나
    print("\nB. 채운 기사가 후보에 있는 같은 문제에서, 모델이 채운 기사를 1등으로 고른 비율")

    def load(tf: Path, s: int) -> pd.DataFrame:
        p = tf / f"{a.variant}_seed{s}" / "test_candidate_scores.parquet"
        if not p.exists():
            sys.exit(f"없음: {p}")
        d = pd.read_parquet(p, columns=["sample_index", "impression_id", "article_id", "label", "is_top1"])
        d["article_id"] = d.article_id.astype(np.int64)
        d["f"] = d.article_id.isin(filled)
        g = d.groupby("sample_index")
        out = pd.DataFrame({
            "impression_id": g.impression_id.first().astype(np.int64),
            "key": g.article_id.agg(lambda v: tuple(sorted(int(x) for x in v))),
            "pos": d[d.label == 1].set_index("sample_index").article_id,
            "n_f": g.f.sum(),
            "pick_f": d[d.is_top1].set_index("sample_index").f,
            "pick_f_neg": d[d.is_top1 & (d.label == 0)].set_index("sample_index").f.reindex(g.size().index, fill_value=False),
        })
        return out.reset_index(drop=True)

    resB = {}
    for s in SEEDS:
        o, n = load(Path(a.old_tf), s), load(Path(a.new_tf), s)
        m = o.merge(n, on=["impression_id", "pos", "key"], suffixes=("_o", "_n"))
        m = m[m.n_f_o > 0]
        neg_only = m[~m.pos.isin(filled)]
        r = {"문제 수": int(len(m)), "무작위 기대": float(m.n_f_o.mean() / 5),
             "기존": float(m.pick_f_o.mean()), "LLM": float(m.pick_f_n.mean()),
             "오답에만 있을 때 기존": float(neg_only.pick_f_o.mean()), "오답에만 있을 때 LLM": float(neg_only.pick_f_n.mean())}
        resB[s] = r
        print(f"   seed {s}: 문제 {r['문제 수']:,} · 무작위로 고르면 {pct(r['무작위 기대'])} · 기존 {pct(r['기존'])} → LLM {pct(r['LLM'])}"
              f"  |  오답에만 있을 때 (고르면 틀림) 기존 {pct(r['오답에만 있을 때 기존'])} → LLM {pct(r['오답에만 있을 때 LLM'])}")
    res["B 1등으로 고른 비율"] = resB

    # ---------------------------------------------------------------- C. 채운 기사가 속한 SID 묶음은 어떤 묶음인가
    print("\nC. Test 후보에 나온 채운 기사가 속한 묶음의 'Train 정답 비율' (각 실험의 SID · Train 후보로 계산)")
    resC = {}
    for side, exp in (("기존", Path(a.old_exp)), ("LLM", Path(a.new_exp))):
        sid = pd.read_parquet(exp / SID_REL, columns=["article_id", "c1", "c2", "c3"])
        sid["article_id"] = sid.article_id.astype(np.int64)
        sid["f"] = sid.article_id.isin(filled)
        tr = occurrences(exp / TRAIN_REL).merge(sid, on="article_id", how="left")
        te = occurrences(exp / TEST_REL).merge(sid, on="article_id", how="left")
        if tr.c1.isna().any() or te.c1.isna().any():
            sys.exit(f"SID 가 없는 후보 기사가 있음: {exp}")
        resC[side] = {}
        for lvl, cols in (("(c1,c2)", ["c1", "c2"]), ("(c1,c2,c3)", ["c1", "c2", "c3"])):
            rate = tr.groupby(cols).label.mean().rename("rate")
            share = sid.groupby(cols).f.mean().rename("share")
            t = te.merge(rate, left_on=cols, right_index=True, how="left").merge(share, left_on=cols, right_index=True, how="left")
            out = {}
            for g, msk in (("채운 기사", t.article_id.isin(filled)), ("나머지", ~t.article_id.isin(filled))):
                s = t[msk]
                out[g] = {"묶음 Train 정답 비율": float(s.rate.mean()), "Train 에 없는 묶음 비율": float(s.rate.isna().mean()),
                          "묶음 안 채운 기사 비율": float(s.share.mean())}
            resC[side][lvl] = out
    for lvl in ("(c1,c2)", "(c1,c2,c3)"):
        for g in ("채운 기사", "나머지"):
            o, n = resC["기존"][lvl][g], resC["LLM"][lvl][g]
            print(f"   {lvl:10s} [{g}] 묶음 Train 정답 비율 {pct(o['묶음 Train 정답 비율'])} → {pct(n['묶음 Train 정답 비율'])}"
                  f" · 묶음 안 채운 기사 비율 {pct(o['묶음 안 채운 기사 비율'])} → {pct(n['묶음 안 채운 기사 비율'])}"
                  f" · Train 에 없는 묶음 {pct(o['Train 에 없는 묶음 비율'])} → {pct(n['Train 에 없는 묶음 비율'])}")
    res["C 묶음"] = resC

    if a.out:
        out = Path(a.out)
        if out.exists():
            print(f"\n{out} 이 이미 있어 쓰지 않음")
        else:
            out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str))
            print(f"\n저장: {out}")
    print("DIAGNOSE_FILLED_POPULARITY_DONE")


if __name__ == "__main__":
    main()
