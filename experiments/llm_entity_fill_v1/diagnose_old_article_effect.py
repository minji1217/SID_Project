"""TODO1 진단 4: 채운 기사가 덜 클릭되는 것은 "개체가 없어서"인가, "옛 기사여서"인가 (읽기만, 학습 없음).

    python experiments/llm_entity_fill_v1/diagnose_old_article_effect.py \
        --pre      data/output/llm_entity_fill_v1/regen/pre \
        --changes  data/output/llm_entity_fill_v1/regen/raw/augment_changes.parquet \
        --old-tf   data/output/c2_fixed_v1/transformer \
        --new-tf   data/output/llm_entity_fill_v1/regen/c2/transformer \
        --out      data/output/llm_entity_fill_v1/regen/diagnose_old_article_effect.json

Test 후보에 나온 기사 하나하나를 (Train 기사 / 새 기사) × (원래 기사 / 채운 기사) × (노출 시각 기준 기사 나이)로 나눠
  - 정답 비율 (실제로 클릭된 비율)
  - 모델이 1등으로 고른 비율 (seed 3개 평균, 기존 · LLM 채움)
을 본다. 같은 나이 칸 안에서도 채운 기사의 정답 비율이 원래 기사보다 낮으면 "개체 없음" 쪽 효과,
나이 칸 안에서는 비슷하면 "옛 기사" 효과다.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SEEDS = (42, 123, 2026)
AGE_BINS = [-np.inf, 0, 1, 3, 7, 30, np.inf]
AGE_LABELS = ["노출보다 늦음", "1일 안", "1~3일", "3~7일", "7~30일", "30일 넘음"]


def pct(x):
    return f"{x:.1%}" if x == x else "-"


def naive(s: pd.Series) -> pd.Series:
    s = pd.to_datetime(s)
    return s.dt.tz_convert("UTC").dt.tz_localize(None) if s.dt.tz is not None else s


def published(pre: Path) -> pd.DataFrame:
    out = []
    for f, split in (("article_master.parquet", "Train 기사"), ("validation_article_master.parquet", "새 기사")):
        for d in (pre / "exports" / "rqvae_inputs", pre / "model_inputs"):
            p = d / f
            if p.exists():
                if "published_time" in pq.read_schema(p).names:
                    m = pd.read_parquet(p, columns=["article_id", "published_time"])
                    m["split"] = split
                    out.append(m)
                    break
        else:
            sys.exit(f"published_time 이 있는 {f} 를 찾지 못함 ({pre})")
    m = pd.concat(out, ignore_index=True)
    m["article_id"] = m.article_id.astype(np.int64)
    m["published_time"] = naive(m.published_time)
    if m.article_id.duplicated().any():
        sys.exit("Train · 새 기사 목록에 겹치는 기사가 있음")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", type=Path, required=True)
    ap.add_argument("--changes", type=Path, required=True)
    ap.add_argument("--old-tf", type=Path, required=True)
    ap.add_argument("--new-tf", type=Path, required=True)
    ap.add_argument("--variant", default="a0p5_g1")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    ch = pd.read_parquet(a.changes, columns=["article_id", "n_added"])
    ch["article_id"] = ch.article_id.astype(np.int64)
    targets, filled = set(ch.article_id), set(ch[ch.n_added > 0].article_id)
    pub = published(a.pre)

    def load(tf: Path) -> pd.DataFrame:
        base = None
        for s in SEEDS:
            p = tf / f"{a.variant}_seed{s}" / "test_candidate_scores.parquet"
            if not p.exists():
                sys.exit(f"없음: {p}")
            d = pd.read_parquet(p, columns=["sample_index", "impression_time", "article_id", "label", "is_top1"])
            if base is None:
                base = d.drop(columns="is_top1").copy()
            elif not (d.sample_index.equals(base.sample_index) and d.article_id.equals(base.article_id)):
                sys.exit(f"seed {s} 의 test 후보 순서가 seed {SEEDS[0]} 와 다름: {tf}")
            base[f"top_{s}"] = d.is_top1.astype(float).to_numpy()
        base["pick"] = base[[f"top_{s}" for s in SEEDS]].mean(axis=1)
        base["article_id"] = base.article_id.astype(np.int64)
        base = base.merge(pub, on="article_id", how="left")
        if base.split.isna().any():
            sys.exit(f"Train · 새 기사 목록에 없는 후보 기사 {int(base.split.isna().sum())}개: {tf}")
        t = naive(base.impression_time)
        if not (t.dt.year.between(2000, 2100)).all():
            sys.exit("impression_time 을 시각으로 읽지 못함")
        base["age_days"] = (t - base.published_time).dt.total_seconds() / 86400
        base["age"] = pd.cut(base.age_days, AGE_BINS, labels=AGE_LABELS, right=False)
        base["role"] = np.where(base.article_id.isin(filled), "채운 기사",
                                np.where(base.article_id.isin(targets), "대상 · 못 채움", "원래 기사"))
        return base

    O, N = load(a.old_tf), load(a.new_tf)
    res = {}

    def table(keys, title):
        print(f"\n{title}")
        go = O.groupby(keys, observed=True).agg(n=("label", "size"), pos=("label", "mean"), pick_o=("pick", "mean"))
        gn = N.groupby(keys, observed=True).agg(pick_n=("pick", "mean"))
        g = go.join(gn, how="left")
        rows = []
        for k, r in g.iterrows():
            k = k if isinstance(k, tuple) else (k,)
            if r.n < 50:
                continue
            rows.append({"칸": " · ".join(map(str, k)), "후보 등장": int(r.n), "정답 비율": float(r.pos),
                         "기존 1등 비율": float(r.pick_o), "LLM 1등 비율": float(r.pick_n)})
            print(f"   {' · '.join(map(str, k)):32s} {int(r.n):>8,}번 · 정답 {pct(r.pos):>6} · 1등으로 고름 기존 {pct(r.pick_o):>6}"
                  f" → LLM {pct(r.pick_n):>6}")
        return rows

    res["출처 × 원래/채운"] = table(["split", "role"], "1. 기사 출처 × 원래/채운 (Test 후보, 기존 Test 문제 기준. 50번 미만 칸은 뺌)")
    res["나이"] = table(["age"], "2. 기사 나이 (노출 시각 − 발행 시각)만으로 나눔")
    res["출처 × 나이 × 원래/채운"] = table(["split", "age", "role"], "3. 같은 출처 · 같은 나이 칸 안에서 원래 기사 vs 채운 기사")
    med = O.groupby(["split", "role"]).age_days.median()
    res["나이 중앙값(일)"] = {" · ".join(k): float(v) for k, v in med.items()}
    print("\n   나이 중앙값(일): " + " · ".join(f"{' '.join(k)} {v:.1f}" for k, v in med.items()))
    print("   (정답 비율은 기존 Test 문제 기준. LLM 채움 문제는 99%가 같아 거의 같다)")

    if a.out:
        if a.out.exists():
            print(f"\n{a.out} 이 이미 있어 쓰지 않음")
        else:
            a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str))
            print(f"\n저장: {a.out}")
    print("DIAGNOSE_OLD_ARTICLE_EFFECT_DONE")


if __name__ == "__main__":
    main()
