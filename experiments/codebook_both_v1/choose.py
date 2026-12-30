"""Validation 으로 실험 1 · 2 · 3 중 하나를 고른다 (test 는 쓰지 않음).

규칙 (결과를 보기 전에 정함): c3 비중 w = 0.25 로 고정하고, seed 3개 평균 Validation Top-1 이 가장 높은 것 하나.
--write 를 주면 final_choice.txt 에 적는다. 이미 있으면 바꾸지 않는다. run_test.sh 는 이 파일에 적힌 것만 Test 한다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring import RARE, SEEDS, W, ids_of, load, table, train_counts  # noqa: E402

LABEL = {"init": "실험1", "freeze": "실험2", "both": "실험3"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--base", required=True, help="기준 Validation 예측 경로, {seed} 포함")
    ap.add_argument("--pred", required=True, help="실험 Validation 예측 경로, {mode} {seed} 포함 (실험 1 · 2)")
    ap.add_argument("--both", required=True, help="실험 3 폴더 경로, {seed} 포함")
    ap.add_argument("--choice", type=Path, required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    if a.write and a.choice.exists():
        sys.exit(f"이미 정했습니다: {a.choice} = {a.choice.read_text().split()[0]} (바꾸지 않음)")
    paths = {"기준": [Path(a.base.format(seed=s)) for s in SEEDS]}
    paths |= {LABEL[m]: [Path(a.pred.format(mode=m, seed=s)) for s in SEEDS] for m in ("init", "freeze")}
    paths["실험3"] = [Path(a.both.format(seed=s)) / "val_pred.parquet" for s in SEEDS]
    miss = [str(p) for ps in paths.values() for p in ps if not p.is_file()]
    if miss:
        sys.exit("아직 없는 예측 (세 실험 모두 seed 3개가 있어야 고를 수 있음):\n  " + "\n  ".join(miss))
    ids = ids_of(a.exp / "split/validation_sequences_1pos4neg_half.parquet")
    cnt = train_counts(a.exp)["c3"]
    preds = {n: [load(p, ids, cnt) for p in ps] for n, ps in paths.items()}
    key = preds["기준"][0]["key"]
    if any(not np.array_equal(p["key"], key) for ps in preds.values() for p in ps):
        sys.exit("모델마다 평가한 행이 다름")
    r = table(preds)

    print("\n실험 3 의 번호별 벡터 D 크기 (|D| / |코드북 × W| 의 중앙값, c3)")
    for s in SEEDS:
        z = np.load(Path(a.both.format(seed=s)) / "delta_ratio_best.npz")
        n = cnt.reindex(range(len(z["c3_embedding"]))).fillna(0).to_numpy()
        print(f"  seed {s:<4} | " + " | ".join(
            f"{'넣을 때 A' if t == 'c3_embedding' else '점수 줄 때 B'}: " + " · ".join(
                f"{b} {np.median(z[t][(n > lo) & (n <= hi)]):.3f}" if ((n > lo) & (n <= hi)).any() else f"{b} -" for b, lo, hi in RARE)
            for t in ("c3_embedding", "c3_head")))

    best = max(LABEL, key=lambda m: r[(LABEL[m], W)]["Top-1"])
    diff = [x - y for x, y in zip(r[(LABEL[best], W)]["seeds"], r[("기준", W)]["seeds"])]
    print(f"\n규칙에 따른 선택: {LABEL[best]} ({best}) · 기준과 차이 (w = {W}) " + " · ".join(f"{d * 100:+.2f}%" for d in diff))
    if a.write:
        a.choice.parent.mkdir(parents=True, exist_ok=True)
        a.choice.write_text(f"{best}\n", encoding="utf-8")
        print(f"적음: {a.choice}")
    else:
        print("적지 않음 (정하려면 --write)")
    print("CHOOSE_DONE")


if __name__ == "__main__":
    main()
