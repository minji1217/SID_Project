"""c3 비중 줄이기와 흔한 c3 깎기를 함께 쓰면 더 오르는지 잰다. 학습 없음, GPU 없음, 읽기만 함, test 는 쓰지 않음.

    S' = c1 + c2 + w · c3 − β · log(c3 Train 정답 횟수 + 1)

  1. w = 0.25 로 고정하고 β 만 바꾼다
  2. w 와 β 를 모든 조합으로 바꾼다
비교 대상은 비중만 줄인 것(β = 0)이다. 조합은 고를 값이 많아 같은 데이터로 재면 늘 같거나 높게 나온다. 그래서 '더 올랐나' 는
Validation 을 시간순으로 반으로 나눠 한쪽에서 고르고 다른 쪽에서 잰 Top-1 로 판단한다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "c3_adjust_v1"))
from measure_c3_adjust import WEIGHTS, detail, load, summarize, sweep  # noqa: E402
from val_bias import pct, train_counts  # noqa: E402

BETAS = [0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3]
FIXED_W = 0.25


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--pred", action="append", required=True, help="같은 모델의 seed 별 예측. 이름=파일 (여러 번)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if "test" in a.val.name.lower():
        sys.exit(f"test 파일은 쓰지 않습니다: {a.val}")
    if a.out.exists():
        sys.exit(f"이미 있음 (덮어쓰지 않음): {a.out}")
    if any("=" not in p for p in a.pred):
        sys.exit("--pred 는 이름=파일 형식이어야 합니다")
    preds = dict(p.split("=", 1) for p in a.pred)
    if len(preds) != len(a.pred):
        sys.exit("--pred 이름이 겹칩니다")

    val_ids = set(pd.read_parquet(a.val, columns=["impression_id"]).impression_id.astype(str))
    c3_count = train_counts(a.exp)["c3"]
    base, scores = None, []
    for name, p in preds.items():
        key, s, _ = load(p, val_ids)
        if base is None:
            base = key
        elif not key.equals(base):
            sys.exit(f"{name} 의 후보가 첫 번째 예측과 다름: {p}")
        scores.append(s)
    label = base.label.to_numpy().astype(int).reshape(-1, 5)
    cnt = base.c3.map(c3_count).fillna(0).to_numpy().astype(np.int64).reshape(-1, 5)
    t = base.impression_time.to_numpy().astype("datetime64[s]").astype(np.int64).reshape(-1, 5)[:, 0]
    early = np.zeros(len(t), dtype=bool)
    early[np.argsort(t, kind="stable")[:len(t) // 2]] = True
    pen = np.log1p(cnt)
    f = lambda s, v: s[:, :, 0] + s[:, :, 1] + v[0] * s[:, :, 2] - v[1] * pen

    grid = [(w, b) for w in WEIGHTS for b in BETAS]                 # 첫 값 (1, 0) 이 원래 점수
    hit = sweep(scores, f, grid, label)
    pick = lambda keep: [i for i, v in enumerate(grid) if keep(v)]
    sets = {"비중만 (β = 0)": pick(lambda v: v[1] == 0),
            "w 0.25 고정 + 깎기": [0] + pick(lambda v: v[0] == FIXED_W),   # 원래 점수를 첫 값으로 둔다
            "w 와 β 모두": list(range(len(grid)))}
    res = {"validation": str(a.val), "행": len(label), "모델": list(preds), "방법": {}}
    print(f"\nValidation 행 {len(label):,} · 원래 Top-1 {pct(hit[0].mean())}, w 0.25 만 {pct(hit[grid.index((FIXED_W, 0))].mean())}  (이미 아는 값과 같은지 확인)")

    print("\n==== 1. w = 0.25 에 깎기를 더함")
    for b in BETAS:
        x = hit[grid.index((FIXED_W, b))].mean(1)
        print(f"  β = {b:<5} {pct(x.mean())}  ({' · '.join(pct(y) for y in x)})")

    print("\n==== 2. 모든 조합의 Top-1 (seed 평균, 가로 β, 세로 w)")
    print("      " + " ".join(f"{b:>7}" for b in BETAS))
    for w in WEIGHTS:
        print(f"{w:>5} " + " ".join(f"{pct(hit[grid.index((w, b))].mean()):>7}" for b in BETAS))

    print("\n==== 3. 비중만 줄인 것보다 더 오르나")
    for name, idx in sets.items():
        vals = [grid[i] for i in idx]
        r = summarize(hit[idx], vals, early)
        r.pop("고른 값이 끝값")
        r["자세히"] = detail(scores, f, r["고른 값"], label, cnt)
        res["방법"][name] = r
        h, d = r["반씩 나눠 확인"], r["자세히"]
        show = lambda v: f"w {v[0]}, β {v[1]}"
        print(f"  {name}: 고른 값 {show(r['고른 값'])} · Top-1 {pct(r['Top-1'])}")
        print(f"     반씩 나눠 확인 {pct(h['Top-1'])} (앞 절반 {show(h['앞 절반에서 고름'])} / 뒤 절반 {show(h['뒤 절반에서 고름'])})")
        print(f"     정답 c3 100회 미만 {pct(d['정답 c3 가 100회 미만']['Top-1'])} · 100회 이상 {pct(d['정답 c3 가 100회 이상']['Top-1'])}"
              f" · 가장 흔한 c3 후보를 고름 {pct(d['가장 흔한 c3 후보']['모델이 고른 비율'])} (실제 정답 {pct(d['가장 흔한 c3 후보']['정답이었던 비율'])})")
    ref = res["방법"]["비중만 (β = 0)"]["반씩 나눠 확인"]
    res["비중만과 차이 (반씩 나눠 확인)"] = {}
    for name in list(sets)[1:]:
        h = res["방법"][name]["반씩 나눠 확인"]
        per = [x - y for x, y in zip(h["seed 별 차이"], ref["seed 별 차이"])]
        res["비중만과 차이 (반씩 나눠 확인)"][name] = {"평균": h["Top-1"] - ref["Top-1"], "seed 별": per}
        print(f"  → {name} − 비중만 (반씩 나눠 확인): {h['Top-1'] - ref['Top-1']:+.2%} (seed 별 {' · '.join(f'{x:+.2%}' for x in per)})")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {a.out}\nC3_COMBO_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
