"""m 을 정하기 전에 저장된 예측에서 g = 정답 점수 − 최고 오답 점수의 분포를 본다. 읽기만 하고 CPU 로 돈다.

    python measure_gap.py --pred s42=<valpred/base_seed42.parquet> [--pred s123=...] [--margins 0,0.5,1,2]

- 벌점이 걸리는 줄 = g < m. m = 0 이면 '정답이 1등이 아닌 줄' 과 거의 같다 (동점 제외).
- 저장된 예측은 Validation 이라 Train 에서 벌점이 걸리는 비율과는 다를 수 있다. Train 비율은 학습 로그의 '걸린 줄' 로 본다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def gaps(path: Path) -> tuple[np.ndarray, float]:
    d = pd.read_parquet(path, columns=["sample_index", "label", "candidate_score", "is_top1"])
    d = d.sort_values("sample_index", kind="stable")
    if len(d) % 5 or not (d.groupby("sample_index").size() == 5).all():
        sys.exit(f"후보 5개가 아닌 행이 있음: {path}")
    s = d.candidate_score.to_numpy(np.float64).reshape(-1, 5)
    y = d.label.to_numpy(np.float64).reshape(-1, 5) == 1
    if not (y.sum(axis=1) == 1).all():
        sys.exit(f"정답이 1개가 아닌 행이 있음: {path}")
    top1 = float(d.is_top1.to_numpy(bool).reshape(-1, 5)[y].mean())
    return s[y] - np.where(y, -np.inf, s).max(axis=1), top1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", action="append", required=True, metavar="이름=파일")
    ap.add_argument("--margins", default="0,0.25,0.5,1,1.5,2,3")
    a = ap.parse_args()
    ms = [float(x) for x in a.margins.split(",")]
    for item in a.pred:
        name, _, path = item.partition("=")
        if not path:
            ap.error("--pred 는 이름=파일")
        g, top1 = gaps(Path(path))
        wrong, right = g[g < 0], g[g > 0]
        print(f"\n== {name}: {len(g):,}줄 · Top-1 {top1:.2%} · 동점 {np.mean(g == 0):.2%}")
        print("   간격 g 분위수  " + " · ".join(f"{q}% {np.percentile(g, q):.3f}" for q in (10, 25, 50, 75, 90)))
        if len(wrong) and len(right):
            print(f"   틀린 줄: 정답이 뒤진 폭 중앙값 {-np.median(wrong):.3f} · 맞힌 줄: 정답이 앞선 폭 중앙값 {np.median(right):.3f}")
        print("   m      벌점 걸린 줄   그중 이미 맞힌 줄(전체 대비)   평균 벌점")
        for m in ms:
            print(f"   {m:<5g}  {np.mean(g < m):>8.2%}   {np.mean((g < m) & (g > 0)):>16.2%}   {np.maximum(0, m - g).mean():>18.4f}")


if __name__ == "__main__":
    main()
