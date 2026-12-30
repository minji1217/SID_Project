"""Test 예측으로 기준과 고른 모델을 비교한다. 두 모델 모두 w = 1 과 w = 0.25 (Validation 에서 정한 값) 에서만 잰다.

--model 을 안 주면 기준 모델만 잰다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring import SEEDS, W, ids_of, load, table, train_counts  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--base", required=True, help="기준 Test 예측 경로, {seed} 포함")
    ap.add_argument("--model", action="append", default=[], help="이름=Test 예측 경로, {seed} 포함")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.out and a.out.exists():
        sys.exit(f"이미 있음 (덮어쓰지 않음): {a.out}")
    ids = ids_of(a.exp / "split/test_sequences_1pos4neg.parquet")
    cnt = train_counts(a.exp)["c3"]
    preds = {n: [load(Path(p.format(seed=s)), ids, cnt) for s in SEEDS] for n, p in [("기준", a.base), *(m.split("=", 1) for m in a.model)]}
    key = preds["기준"][0]["key"]
    if any(not np.array_equal(p["key"], key) for ps in preds.values() for p in ps):
        sys.exit("모델마다 평가한 행이 다름")
    print(f"Test {len(preds['기준'][0]['y']):,}줄")
    for n, ps in preds.items():
        print(f"{n}: 저장된 Top-1 (w = 1, 여민 지표) 평균 {np.mean([p['saved_top1'] for p in ps]):.2%}")
    r = table(preds)
    for n in list(preds)[1:]:
        for w in (1, W):
            d = [x - y for x, y in zip(r[(n, w)]["seeds"], r[("기준", w)]["seeds"])]
            print(f"{n} − 기준 (w = {w:g}): 평균 {np.mean(d) * 100:+.2f}% · seed 별 " + " · ".join(f"{x * 100:+.2f}%" for x in d))
    if a.out:
        a.out.write_text(json.dumps({f"{n}|w={w:g}": v for (n, w), v in r.items()}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TEST_REPORT_DONE")


if __name__ == "__main__":
    main()
