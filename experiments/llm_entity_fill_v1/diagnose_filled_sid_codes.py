"""TODO1 진단 5: 모델이 채운 새 기사를 왜 실제보다 훨씬 많이 고르는지, SID 코드로 본다 (읽기만, 학습 없음).

    python experiments/llm_entity_fill_v1/diagnose_filled_sid_codes.py \
        --old-exp  data/output/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42 \
        --new-exp  data/output/llm_entity_fill_v1/regen/pre/experiments/llmfill_a0p5_g1_s42 \
        --old-tf   data/output/c2_fixed_v1/transformer \
        --new-tf   data/output/llm_entity_fill_v1/regen/c2/transformer \
        --pre      data/output/llm_entity_fill_v1/regen/pre \
        --changes  data/output/llm_entity_fill_v1/regen/raw/augment_changes.parquet \
        --articles data/raw/articles.parquet \
        --out      data/output/llm_entity_fill_v1/regen/diagnose_filled_sid_codes.json

  1. 단계별 점수: 후보마다 c1 · c2 · c3 점수(log prob)가 같은 문제 다른 후보 평균보다 얼마나 높은지
     → (Train/새 기사) × (원래/채운) 별 평균. 어느 단계에서 채운 새 기사를 높게 보는지
  2. 코드 성격: 후보 기사의 (c1,c2,c3) 코드가 Train 후보에서 정답이었던 비율 · 정답 횟수, 코드 크기, 코드 안 채운 기사 비율
  3. LLM 채움 모델이 가장 과하게 고른 코드 10개 (고른 횟수 − 정답 횟수) 와 그 안의 기사 제목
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
SID_REL = "post_rqvae/article_semantic_ids.parquet"
CODE = ["c1", "c2", "c3"]


def pct(x):
    return f"{x:.1%}" if x == x else "-"


def occurrences(path: Path) -> pd.DataFrame:
    t = pq.read_table(path, columns=["candidate_article_ids", "candidate_labels"])
    ids = t.column("candidate_article_ids").combine_chunks()
    lab = t.column("candidate_labels").combine_chunks()
    if not (np.diff(ids.offsets.to_numpy()) == 5).all():
        sys.exit(f"후보가 5개가 아닌 행이 있음: {path}")
    return pd.DataFrame({"article_id": ids.flatten().to_numpy().astype(np.int64),
                         "label": lab.flatten().to_numpy().astype(np.int64)})


def split_of(pre: Path) -> dict:
    out = {}
    for f, name in (("article_master.parquet", "Train 기사"), ("validation_article_master.parquet", "새 기사")):
        p = pre / "exports" / "rqvae_inputs" / f
        for x in pd.read_parquet(p, columns=["article_id"]).article_id.astype(np.int64):
            out[int(x)] = name
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("old-exp", "new-exp", "old-tf", "new-tf", "pre", "changes"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--articles", type=Path, default=None, help="제목을 볼 원문 (없으면 제목 생략)")
    ap.add_argument("--variant", default="a0p5_g1")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    ch = pd.read_parquet(a.changes, columns=["article_id", "n_added"])
    ch["article_id"] = ch.article_id.astype(np.int64)
    targets, filled = set(ch.article_id), set(ch[ch.n_added > 0].article_id)
    split = split_of(a.pre)
    res = {}

    def code_table(exp: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
        sid = pd.read_parquet(exp / SID_REL, columns=["article_id"] + CODE)
        sid["article_id"] = sid.article_id.astype(np.int64)
        sid["f"] = sid.article_id.isin(filled)
        tr = occurrences(exp / TRAIN_REL).merge(sid[["article_id"] + CODE], on="article_id", how="left")
        if tr.c1.isna().any():
            sys.exit(f"SID 가 없는 Train 후보 기사: {exp}")
        g = tr.groupby(CODE).label.agg(train_rate="mean", train_pos="sum", train_occ="size")
        size = sid.groupby(CODE).agg(code_size=("article_id", "size"), code_filled=("f", "mean"))
        return sid, g.join(size, how="outer").reset_index()

    def load(tf: Path, codes: pd.DataFrame) -> pd.DataFrame:
        base = None
        for s in SEEDS:
            p = tf / f"{a.variant}_seed{s}" / "test_candidate_scores.parquet"
            if not p.exists():
                sys.exit(f"없음: {p}")
            d = pd.read_parquet(p, columns=["sample_index", "article_id", "label", "is_top1"] + CODE
                                + ["c1_log_prob", "c2_log_prob", "c3_log_prob"])
            for lv in ("c1", "c2", "c3"):
                col = f"{lv}_log_prob"
                d[f"d_{lv}"] = d[col] - d.groupby("sample_index")[col].transform("mean")
            if base is None:
                base = d[["sample_index", "article_id", "label"] + CODE].copy()
                for k in ("pick", "d_c1", "d_c2", "d_c3"):
                    base[k] = 0.0
            elif not (d.sample_index.equals(base.sample_index) and d.article_id.equals(base.article_id)):
                sys.exit(f"seed {s} 의 test 후보 순서가 다름: {tf}")
            base["pick"] += d.is_top1.astype(float).to_numpy() / len(SEEDS)
            for lv in ("c1", "c2", "c3"):
                base[f"d_{lv}"] += d[f"d_{lv}"].to_numpy() / len(SEEDS)
        base["article_id"] = base.article_id.astype(np.int64)
        base["split"] = base.article_id.map(split)
        base["role"] = np.where(base.article_id.isin(filled), "채운 기사",
                                np.where(base.article_id.isin(targets), "대상 · 못 채움", "원래 기사"))
        return base.merge(codes, on=CODE, how="left")

    sides = {}
    for side, exp, tf in (("기존", a.old_exp, a.old_tf), ("LLM", a.new_exp, a.new_tf)):
        sid, codes = code_table(exp)
        sides[side] = (sid, codes, load(tf, codes))

    # 1 · 2
    print("1 · 2. 후보 기사 무리별: 단계별 점수 차이 (같은 문제 다른 후보 평균 대비, log prob) · 코드 성격")
    t12 = {}
    for side in ("기존", "LLM"):
        d = sides[side][2]
        d = d[d.role != "대상 · 못 채움"]
        g = d.groupby(["split", "role"]).agg(
            n=("label", "size"), pos=("label", "mean"), pick=("pick", "mean"),
            d_c1=("d_c1", "mean"), d_c2=("d_c2", "mean"), d_c3=("d_c3", "mean"),
            train_rate=("train_rate", "mean"), no_train=("train_rate", lambda s: s.isna().mean()),
            train_pos=("train_pos", "median"), code_size=("code_size", "median"), code_filled=("code_filled", "mean"))
        t12[side] = {" · ".join(k): {c: float(v) for c, v in r.items()} for k, r in g.iterrows()}
        print(f"\n   [{side}]")
        for k, r in g.iterrows():
            print(f"   {' · '.join(k):18s} {int(r.n):>8,}번 · 정답 {pct(r.pos):>6} · 고름 {pct(r.pick):>6}"
                  f" | 점수 차이 c1 {r.d_c1:+.2f} · c2 {r.d_c2:+.2f} · c3 {r.d_c3:+.2f}"
                  f" | 코드 Train 정답 비율 {pct(r.train_rate)} (Train 에 없는 코드 {pct(r.no_train)})"
                  f" · 코드 크기 중앙값 {r.code_size:.0f} · 코드 안 채운 기사 {pct(r.code_filled)}")
    res["1·2 무리별"] = t12

    # 3
    titles = {}
    if a.articles and a.articles.exists():
        cols = pq.read_schema(a.articles).names
        tcol = "title" if "title" in cols else None
        if tcol:
            tt = pd.read_parquet(a.articles, columns=["article_id", tcol])
            titles = dict(zip(tt.article_id.astype(np.int64), tt[tcol].astype(str)))
    sid_n, codes_n, d = sides["LLM"]
    nf = d[(d.split == "새 기사") & (d.role == "채운 기사")]
    top = nf.groupby(CODE).agg(occ=("label", "size"), picks=("pick", "sum"), pos=("label", "sum")).reset_index()
    top["over"] = top.picks - top.pos
    top = top.sort_values("over", ascending=False).head(a.top).merge(codes_n, on=CODE, how="left")
    print(f"\n3. LLM 채움 모델이 채운 새 기사 중 가장 과하게 고른 코드 {a.top}개 (과하게 고름 = 고른 횟수 − 정답 횟수, seed 평균)")
    t3 = []
    for r in top.itertuples():
        mem = sid_n[(sid_n.c1 == r.c1) & (sid_n.c2 == r.c2) & (sid_n.c3 == r.c3)]
        ex_f = [titles.get(int(x), str(x)) for x in mem[mem.f].article_id.head(3)]
        ex_o = [titles.get(int(x), str(x)) for x in mem[~mem.f].article_id.head(2)]
        row = {"코드": [int(r.c1), int(r.c2), int(r.c3)], "등장": int(r.occ), "고름": float(r.picks), "정답": int(r.pos),
               "과하게 고름": float(r.over), "코드 기사 수": int(r.code_size), "코드 안 채운 기사": float(r.code_filled),
               "코드 Train 정답 비율": float(r.train_rate) if r.train_rate == r.train_rate else None,
               "코드 Train 정답 횟수": int(r.train_pos) if r.train_pos == r.train_pos else 0,
               "채운 기사 제목": ex_f, "원래 기사 제목": ex_o}
        t3.append(row)
        print(f"   ({r.c1},{r.c2},{r.c3}) 등장 {r.occ:,} · 고름 {r.picks:.0f} · 정답 {int(r.pos)} · 과하게 {r.over:.0f}"
              f" | 코드 기사 {int(r.code_size)}개 (채운 {pct(r.code_filled)}) · Train 정답 비율 {pct(r.train_rate)}"
              f" ({row['코드 Train 정답 횟수']}번)")
        for s in ex_f:
            print(f"        채운: {s[:90]}")
        for s in ex_o:
            print(f"        원래: {s[:90]}")
    res["3 과하게 고른 코드"] = t3
    share = top.over.sum() / max(nf.pick.sum() - nf.label.sum(), 1e-9)
    print(f"   위 {a.top}개 코드가 채운 새 기사 전체의 '과하게 고름'에서 차지하는 몫 {pct(share)}")
    res["상위 코드 몫"] = float(share)

    if a.out:
        if a.out.exists():
            print(f"\n{a.out} 이 이미 있어 쓰지 않음")
        else:
            a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str))
            print(f"\n저장: {a.out}")
    print("DIAGNOSE_FILLED_SID_CODES_DONE")


if __name__ == "__main__":
    main()
