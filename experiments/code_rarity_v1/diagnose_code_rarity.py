"""Transformer 진단: test 후보의 SID 코드가 Train 에서 얼마나 자주 나왔는지, 그리고 드문 코드에서 더 틀리는지 본다.
읽기만 하고 학습은 없다. 기존 파일은 고치지 않는다.

    cd ~/minji/SID_tune
    python experiments/code_rarity_v1/diagnose_code_rarity.py \
        --exp  data/output/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42 \
        --tf   data/output/c2_fixed_v1/transformer \
        --variant a0p5_g1 \
        --out  data/output/code_rarity_v1/c2fixed_orig.json

왜: Transformer 는 c1 · c2 · c3 번호마다 무작위에서 시작하는 임베딩을 학습한다. Train 에서 거의 안 나온 코드는
임베딩이 거의 학습되지 않는다. 코드북 벡터(C2 중심 · C3 코드북)를 입력에 넣는 아이디어는 이 문제를 겨냥한다.
그 문제가 실제로 있는지(드문 코드가 test 에 많은지, 거기서 더 틀리는지)를 학습 전에 확인한다.

보는 것 (코드 단위 3가지: (c1,c2) · c3 · (c1,c2,c3))
  1. Train 에서 코드가 나온 횟수 두 가지
       정답 횟수   = Train 후보(정답 1 + 오답 4) 중 정답 기사의 코드로 나온 횟수 (모델이 '맞혀야 할 답'으로 본 횟수)
       히스토리 횟수 = Train 행의 히스토리(최대 50개) 기사 코드로 나온 횟수 (모델 입력으로 본 횟수)
     test 정답 · test 오답 기사의 코드가 Train 에서 0번 나온 비율
  2. test 정답 코드의 Train 정답 횟수 구간(0 · 1–9 · 10–99 · 100–999 · 1000+)별 Top-1 (seed 3개 평균)
  3. 후보 5개 중 Train 정답 횟수가 가장 많은 코드를 가진 후보: 그게 정답인 비율, 모델이 그걸 고른 비율
     (모델이 '자주 본 코드' 쪽으로 기우는지)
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
UNITS = {"(c1,c2)": ["c1", "c2"], "c3": ["c3"], "(c1,c2,c3)": ["c1", "c2", "c3"]}
BINS = [-1, 0, 9, 99, 999, np.inf]
BIN_NAMES = ["0", "1–9", "10–99", "100–999", "1000+"]


def pct(x):
    return f"{x:.1%}" if x == x else "-"


def list_col(path: Path, col: str) -> tuple[np.ndarray, np.ndarray]:
    """리스트 칸을 (행 번호, 값) 으로 편다."""
    arr = pq.read_table(path, columns=[col]).column(col).combine_chunks()
    off = arr.offsets.to_numpy()
    vals = arr.flatten().to_numpy()
    rows = np.repeat(np.arange(len(off) - 1), np.diff(off))
    return rows, vals


def code_key(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """코드를 정수 하나로 (문자열보다 메모리가 적다). 각 자리는 0 ~ 9,999 안이어야 한다."""
    k = pd.Series(np.zeros(len(df), dtype=np.int64), index=df.index)
    for c in cols:
        v = df[c].astype(np.int64)
        if (v < 0).any() or (v >= 10_000).any():
            sys.exit(f"{c} 값이 0 ~ 9,999 밖")
        k = k * 10_000 + v
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=Path, required=True, help="후보 실험 폴더 (SID · Train 후보 파일이 있는 곳)")
    ap.add_argument("--tf", type=Path, required=True, help="Transformer 결과 폴더 (<variant>_seed<s>/test_candidate_scores.parquet)")
    ap.add_argument("--variant", default="a0p5_g1")
    ap.add_argument("--out", type=Path, default=None, help="결과 json (이미 있으면 쓰지 않고 멈춤)")
    a = ap.parse_args()
    if a.out and a.out.exists():
        sys.exit(f"이미 있음 (덮어쓰지 않음): {a.out}")

    sid = pd.read_parquet(a.exp / SID_REL, columns=["article_id", "c1", "c2", "c3"])
    sid["article_id"] = sid.article_id.astype(np.int64)
    if sid.article_id.duplicated().any():
        sys.exit("SID 파일에 같은 기사가 두 번 있음")
    sid = sid.set_index("article_id")

    # ---- Train 에서 코드가 나온 횟수
    tr = a.exp / TRAIN_REL
    _, cand = list_col(tr, "candidate_article_ids")
    _, lab = list_col(tr, "candidate_labels")
    if len(cand) != len(lab) or len(cand) % 5:
        sys.exit(f"Train 후보 수가 맞지 않음: {tr}")
    pos_ids = cand[lab.astype(np.int64) == 1].astype(np.int64)
    n_train_rows = len(cand) // 5
    if len(pos_ids) != n_train_rows:
        sys.exit("Train 행마다 정답이 1개가 아님")
    _, hist = list_col(tr, "history_article_ids")
    hist = hist.astype(np.int64)
    miss = (~pd.Index(pos_ids).isin(sid.index)).sum() + (~pd.Index(hist).isin(sid.index)).sum()
    if miss:
        sys.exit(f"SID 가 없는 Train 기사 {miss}개")
    P = sid.iloc[sid.index.get_indexer(pos_ids)].reset_index(drop=True)
    H = sid.iloc[sid.index.get_indexer(hist)].reset_index(drop=True)
    cnt = {}
    for u, cols in UNITS.items():
        cnt[u] = {"정답": code_key(P, cols).value_counts(), "히스토리": code_key(H, cols).value_counts()}
    print(f"Train 행 {n_train_rows:,} · 정답 {len(pos_ids):,} · 히스토리 기사 {len(hist):,}")

    # ---- test 후보 (seed 3개)
    base = None
    for s in SEEDS:
        p = a.tf / f"{a.variant}_seed{s}" / "test_candidate_scores.parquet"
        if not p.exists():
            sys.exit(f"없음: {p}")
        d = pd.read_parquet(p, columns=["sample_index", "article_id", "label", "is_top1", "c1", "c2", "c3"])
        if (d.groupby("sample_index").size() != 5).any() or (d.groupby("sample_index").label.sum() != 1).any():
            sys.exit(f"후보 5개 · 정답 1개가 아닌 행이 있음: {p}")
        d = d.sort_values(["sample_index", "article_id"]).reset_index(drop=True)
        if base is None:
            base = d[["sample_index", "article_id", "label", "c1", "c2", "c3"]].copy()
            base["pick"] = 0.0
        elif not (d.sample_index.equals(base.sample_index) and d.article_id.equals(base.article_id)):
            sys.exit(f"seed {s} 의 test 후보가 seed {SEEDS[0]} 과 다름")
        base["pick"] += d.is_top1.astype(float).to_numpy() / len(SEEDS)
    T = base
    n_rows = T.sample_index.nunique()
    top1_all = float(T.loc[T.label == 1, "pick"].mean())
    print(f"test 행 {n_rows:,} · Top-1 (seed 3개 평균) {top1_all:.2%}")
    res = {"Train 행": int(n_train_rows), "test 행": int(n_rows), "test Top-1": top1_all, "단위": {}}

    for u, cols in UNITS.items():
        key = code_key(T, cols)
        T[f"pos_{u}"] = key.map(cnt[u]["정답"]).fillna(0).astype(np.int64)
        T[f"his_{u}"] = key.map(cnt[u]["히스토리"]).fillna(0).astype(np.int64)
        r = {}
        print(f"\n==== 코드 단위 {u}  (Train 정답에 나온 코드 {len(cnt[u]['정답']):,}종 · 히스토리에 나온 코드 {len(cnt[u]['히스토리']):,}종)")

        # 1. Train 에서 0번
        t1 = {}
        for who, m in (("test 정답", T.label == 1), ("test 오답", T.label == 0)):
            t1[who] = {"Train 정답 0번": float((T.loc[m, f"pos_{u}"] == 0).mean()),
                       "히스토리 0번": float((T.loc[m, f"his_{u}"] == 0).mean()),
                       "Train 정답 횟수 중앙값": float(T.loc[m, f"pos_{u}"].median())}
            print(f"   {who}: Train 정답으로 0번 {pct(t1[who]['Train 정답 0번'])} · 히스토리에 0번 {pct(t1[who]['히스토리 0번'])}"
                  f" · Train 정답 횟수 중앙값 {t1[who]['Train 정답 횟수 중앙값']:.0f}")
        r["Train 에서 0번"] = t1

        # 2. 정답 코드 빈도 구간별 Top-1
        pos = T[T.label == 1].copy()
        pos["bin"] = pd.cut(pos[f"pos_{u}"], BINS, labels=BIN_NAMES)
        g = pos.groupby("bin", observed=False).agg(n=("pick", "size"), top1=("pick", "mean"))
        r["정답 코드 빈도 구간별 Top-1"] = {k: {"행": int(v.n), "행 비율": float(v.n / n_rows), "Top-1": float(v.top1) if v.n else None}
                                    for k, v in g.iterrows()}
        print("   정답 코드의 Train 정답 횟수 구간별 Top-1:")
        for k, v in g.iterrows():
            print(f"     {k:>8}번  {int(v.n):>8,}행 ({pct(v.n / n_rows):>6}) · Top-1 {pct(v.top1) if v.n else '-'}")

        # 3. 자주 본 코드 쪽으로 기우는지
        c = T[f"pos_{u}"]
        mx = T.groupby("sample_index")[f"pos_{u}"].transform("max")
        T["is_max"] = (c == mx) & (mx > 0)
        n_max = T.groupby("sample_index").is_max.transform("sum")
        uniq = T[n_max == 1]                       # 가장 자주 본 코드가 후보 하나뿐인 행만
        rows_u = uniq.sample_index.nunique()
        mx_rows = uniq[uniq.is_max]
        r["가장 자주 본 코드"] = {"해당 행": int(rows_u), "그 후보가 정답": float(mx_rows.label.mean()),
                           "모델이 그 후보를 고름": float(mx_rows.pick.mean()), "무작위로 고를 때": 0.2}
        print(f"   후보 5개 중 Train 정답 횟수가 가장 많은 코드가 하나인 행 {rows_u:,}개: 그 후보가 정답 {pct(mx_rows.label.mean())}"
              f" · 모델이 그 후보를 고름 {pct(mx_rows.pick.mean())} (무작위 20%)")
        res["단위"][u] = r

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n저장: {a.out}")
    print("CODE_RARITY_DONE")


if __name__ == "__main__":
    main()
