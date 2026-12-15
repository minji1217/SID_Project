"""Validation 에서 'Train 에서 자주 나온 코드 쪽으로 기우는지' 를 모델별로 비교한다 (test 는 쓰지 않음).

    python val_bias.py --exp <후보 실험 폴더> --val <validation 앞 절반 파일> \
        --pred base=<기준 val 예측.parquet> --pred soft=<소프트 val 예측.parquet> \
        [--val-summary base=<val_summary.json> ...] --out <결과.json>

예측 파일은 여민 predict_sid.py 를 --test_path <validation 앞 절반> 으로 돌린 결과 (run_diag.sh PHASE=valpred).
읽기만 한다. --val 경로에 'test' 가 들어 있거나, 예측 행이 validation 파일과 다르면 멈춘다.

모델마다 보는 것 (code_rarity_v1/diagnose_code_rarity.py 와 같은 정의, 대상만 validation)
  1. Top-1 (val_summary.json 을 주면 학습 때 Validation Top-1 과 같은지도 확인)
  2. 정답 C3 의 Train 정답 횟수 구간(0 · 1–9 · 10–99 · 100–999 · 1000+)별 Top-1
  3. 후보 5개 중 Train 정답 횟수가 가장 많은 코드를 가진 후보 (그런 후보가 하나뿐인 행):
     그게 정답인 비율 vs 모델이 그걸 고른 비율  (c3 · (c1,c2) 각각)
  4. 모델이 고른 후보 코드의 Train 정답 횟수 중앙값 (정답 후보의 중앙값과 비교)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TRAIN_REL = "candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet"
SID_REL = "post_rqvae/article_semantic_ids.parquet"
UNITS = {"c3": ["c3"], "(c1,c2)": ["c1", "c2"]}
BINS = [-1, 0, 9, 99, 999, np.inf]
BIN_NAMES = ["0", "1–9", "10–99", "100–999", "1000+"]


def pct(x):
    """None(행 없음) · NaN 은 '-', 0 은 0.00% 로 표시."""
    return "-" if x is None or x != x else f"{x:.2%}"


def list_col(path: Path, col: str) -> np.ndarray:
    arr = pq.read_table(path, columns=[col]).column(col).combine_chunks()
    return arr.flatten().to_numpy()


def code_key(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    k = np.zeros(len(df), dtype=np.int64)
    for c in cols:
        v = df[c].to_numpy().astype(np.int64)
        if (v < 0).any() or (v >= 10_000).any():
            sys.exit(f"{c} 값이 0 ~ 9,999 밖")
        k = k * 10_000 + v
    return k


def train_counts(exp: Path) -> dict:
    sid = pd.read_parquet(exp / SID_REL, columns=["article_id", "c1", "c2", "c3"])
    sid["article_id"] = sid.article_id.astype(np.int64)
    if sid.article_id.duplicated().any():
        sys.exit("SID 파일에 같은 기사가 두 번 있음")
    sid = sid.set_index("article_id")
    tr = exp / TRAIN_REL
    cand, lab = list_col(tr, "candidate_article_ids").astype(np.int64), list_col(tr, "candidate_labels")
    if len(cand) != len(lab) or len(cand) % 5:
        sys.exit(f"Train 후보 수가 맞지 않음: {tr}")
    pos = cand[lab.astype(np.int64) == 1]
    if len(pos) != len(cand) // 5:
        sys.exit("Train 행마다 정답이 1개가 아님")
    idx = sid.index.get_indexer(pos)
    if (idx < 0).any():
        sys.exit(f"SID 가 없는 Train 정답 기사 {(idx < 0).sum()}개")
    P = sid.iloc[idx].reset_index(drop=True)
    print(f"Train 정답 {len(pos):,}개 (코드별 횟수를 셈)")
    return {u: pd.Series(code_key(P, cols)).value_counts() for u, cols in UNITS.items()}


def load_pred(path: Path, val_ids: set) -> pd.DataFrame:
    d = pd.read_parquet(path, columns=["sample_index", "impression_id", "article_id", "label", "is_top1", "c1", "c2", "c3"])
    g = d.groupby("sample_index")
    if (g.size() != 5).any() or (g.label.sum() != 1).any() or (g.is_top1.sum() != 1).any():
        sys.exit(f"후보 5개 · 정답 1개 · 고른 후보 1개가 아닌 행이 있음: {path}")
    ids = set(d.impression_id.astype(str).unique())
    # 여민 Dataset 이 히스토리 빈 행을 뺄 수 있어 '부분집합' 이면 통과 (학습 때 Validation 도 같은 Dataset)
    if not ids <= val_ids:
        sys.exit(f"{path}: validation 파일에 없는 impression 이 예측에 있음 ({len(ids - val_ids):,}개). test 예측인지 확인")
    return d.sort_values(["sample_index", "article_id"]).reset_index(drop=True)


def analyse(T: pd.DataFrame, cnt: dict) -> dict:
    n_rows = T.sample_index.nunique()
    top1 = float(T.loc[T.label == 1, "is_top1"].astype(float).mean())
    r = {"행": int(n_rows), "Top-1": top1, "단위": {}}
    for u, cols in UNITS.items():
        c = pd.Series(code_key(T, cols)).map(cnt[u]).fillna(0).astype(np.int64).to_numpy()
        T = T.assign(cnt=c)
        pos = T[T.label == 1]
        b = pd.cut(pos.cnt, BINS, labels=BIN_NAMES)
        g = pos.assign(bin=b, hit=pos.is_top1.astype(float)).groupby("bin", observed=False).agg(n=("hit", "size"), top1=("hit", "mean"))
        bins = {k: {"행": int(v.n), "Top-1": float(v.top1) if v.n else None} for k, v in g.iterrows()}
        mx = T.groupby("sample_index").cnt.transform("max")
        is_max = (T.cnt == mx) & (mx > 0)
        n_max = is_max.groupby(T.sample_index).transform("sum")
        sel = T[is_max & (n_max == 1)]
        picked = T[T.is_top1]
        r["단위"][u] = {
            "정답 코드 빈도 구간별 Top-1": bins,
            "가장 자주 본 코드": {"해당 행": int(len(sel)), "그 후보가 정답": float(sel.label.mean()) if len(sel) else None,
                           "모델이 그 후보를 고름": float(sel.is_top1.astype(float).mean()) if len(sel) else None},
            "고른 후보 Train 정답 횟수 중앙값": float(picked.cnt.median()),
            "정답 후보 Train 정답 횟수 중앙값": float(pos.cnt.median()),
        }
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True, help="validation 앞 절반 파일 (예측에 쓴 것)")
    ap.add_argument("--pred", action="append", required=True, help="이름=예측 parquet (여러 번)")
    ap.add_argument("--val-summary", action="append", default=[], help="이름=val_summary.json (Top-1 일치 확인)")
    ap.add_argument("--atol", type=float, default=2e-4, help="val_summary 와 Top-1 허용 차이 (비율)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if "test" in a.val.name.lower():
        sys.exit(f"test 파일은 쓰지 않습니다: {a.val}")
    if a.out and a.out.exists():
        sys.exit(f"이미 있음 (덮어쓰지 않음): {a.out}")
    preds = dict(p.split("=", 1) for p in a.pred)
    sums = dict(p.split("=", 1) for p in a.val_summary)
    val_ids = set(pd.read_parquet(a.val, columns=["impression_id"]).impression_id.astype(str))
    cnt = train_counts(a.exp)

    res, ok = {"validation": str(a.val), "모델": {}}, True
    for name, p in preds.items():
        T = load_pred(Path(p), val_ids)
        r = analyse(T, cnt)
        if name in sums:
            want = float(json.loads(Path(sums[name]).read_text())["validation_top1"])
            r["val_summary Top-1"] = want
            r["val_summary 와 같음"] = abs(want - r["Top-1"]) <= a.atol
            ok &= r["val_summary 와 같음"]
        res["모델"][name] = r

    names = list(res["모델"])
    print(f"\nValidation 행 {res['모델'][names[0]]['행']:,}")
    print("Top-1: " + " · ".join(f"{n} {pct(res['모델'][n]['Top-1'])}" + (
        f" (학습 때 {pct(res['모델'][n]['val_summary Top-1'])} {'같음' if res['모델'][n]['val_summary 와 같음'] else '다름!'})"
        if "val_summary Top-1" in res["모델"][n] else "") for n in names))
    for u in UNITS:
        print(f"\n==== 코드 단위 {u}")
        print(f"   정답 코드의 Train 정답 횟수 구간별 Top-1 (행 수는 모델과 상관없이 같음)")
        print(f"     {'구간':>8} {'행':>8} " + " ".join(f"{n:>10}" for n in names))
        for k in BIN_NAMES:
            b0 = res["모델"][names[0]]["단위"][u]["정답 코드 빈도 구간별 Top-1"][k]
            print(f"     {k:>8} {b0['행']:>8,} " + " ".join(
                f"{pct(res['모델'][n]['단위'][u]['정답 코드 빈도 구간별 Top-1'][k]['Top-1']):>10}" for n in names))
        m0 = res["모델"][names[0]]["단위"][u]["가장 자주 본 코드"]
        print(f"   가장 자주 본 코드가 후보 하나뿐인 행 {m0['해당 행']:,}: 그 후보가 정답 {pct(m0['그 후보가 정답'])}")
        for n in names:
            m = res["모델"][n]["단위"][u]
            print(f"     {n:>10}: 그 후보를 고름 {pct(m['가장 자주 본 코드']['모델이 그 후보를 고름'])}"
                  f" · 고른 후보 Train 횟수 중앙값 {m['고른 후보 Train 정답 횟수 중앙값']:.0f}"
                  f" (정답 후보 중앙값 {m['정답 후보 Train 정답 횟수 중앙값']:.0f})")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n저장: {a.out}")
    print("VAL_BIAS_DONE" if ok else "VAL_BIAS_DONE (val_summary 와 Top-1 이 다른 모델이 있음)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
