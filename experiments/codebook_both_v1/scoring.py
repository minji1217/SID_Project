"""저장된 후보 점수로 지표를 다시 잰다 (학습 · GPU 없음, 읽기만).   S' = c1 + c2 + w · c3

동점은 순서에 따라 달라지지 않게, 가능한 순위의 평균으로 센다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "soft_target_diag_v1"))
from val_bias import load_pred, train_counts  # noqa: E402,F401

SEEDS = (42, 123, 2026)
W = 0.25            # 기준 모델 seed 3개 Validation 평균이 가장 높았던 값. Test 를 보고 바꾸지 않는다
LP = ["c1_log_prob", "c2_log_prob", "c3_log_prob"]
METRICS = ("Top-1", "AUC", "MRR", "nDCG@5")
RARE = (("0회", -1, 0), ("1~9회", 0, 9), ("10회 이상", 9, np.inf))
TOL = 1e-6


def ids_of(path: Path) -> set:
    return set(pd.read_parquet(path, columns=["impression_id"]).impression_id.astype(str))


def load(path: Path, ids: set, c3_count: pd.Series) -> dict:
    d = load_pred(Path(path), ids)
    s = pd.read_parquet(path, columns=["sample_index", "article_id", *LP]).sort_values(["sample_index", "article_id"])
    y = d.label.to_numpy().astype(int).reshape(-1, 5)
    cnt = d.c3.map(c3_count).fillna(0).to_numpy().reshape(-1, 5)
    return {"s": s[LP].to_numpy(float).reshape(-1, 5, 3), "y": y, "count": (cnt * y).sum(1),
            "saved_top1": float(d.loc[d.label == 1, "is_top1"].astype(float).mean()),
            "key": d[["sample_index", "article_id", "label"]].astype(str).agg("|".join, axis=1).to_numpy()}


def measure(p: dict, w: float) -> dict:
    """행별 지표 (정답이 하나, 후보 다섯)."""
    s = p["s"][:, :, 0] + p["s"][:, :, 1] + w * p["s"][:, :, 2]
    pos = (s * p["y"]).sum(1, keepdims=True)
    neg = p["y"] == 0
    above = ((s > pos + TOL) & neg).sum(1)
    tie = ((np.abs(s - pos) <= TOL) & neg).sum(1)
    pos_rank = above[:, None] + 1 + np.arange(5)             # 동점일 때 가능한 순위들
    ok = np.arange(5) <= tie[:, None]
    mean = lambda v: np.where(ok, v, 0).sum(1) / (tie + 1)   # noqa: E731
    return {"Top-1": mean(pos_rank == 1), "AUC": 1 - (above + tie / 2) / 4, "MRR": mean(1 / pos_rank),
            "nDCG@5": mean(1 / np.log2(pos_rank + 1))}


def table(preds: dict[str, list[dict]], weights=(1, W)) -> dict:
    """{모델: [seed 별 예측]} → 화면에 표를 찍고 seed 평균을 돌려준다."""
    res = {}
    for w in weights:
        print(f"\n== c3 비중 w = {w:g} ==")
        print(f"{'모델':<8} | " + " ".join(f"{'s' + str(s):>7}" for s in SEEDS) + " |  Top-1 평균 | AUC    MRR    nDCG@5 | 정답 c3 " + " · ".join(b[0] for b in RARE))
        for name, ps in preds.items():
            m = [measure(p, w) for p in ps]
            mean = {k: float(np.mean([x[k].mean() for x in m])) for k in METRICS}
            rare = [float(np.mean([x["Top-1"][(p["count"] > lo) & (p["count"] <= hi)].mean() for x, p in zip(m, ps)])) for _, lo, hi in RARE]
            res[(name, w)] = {**mean, "seeds": [float(x["Top-1"].mean()) for x in m], "rare": rare}
            print(f"{name:<8} | " + " ".join(f"{t:7.2%}" for t in res[(name, w)]["seeds"]) + f" |  {mean['Top-1']:7.2%}   | "
                  + "  ".join(f"{mean[k]:.4f}"[:6] for k in METRICS[1:]) + " | " + " · ".join(f"{r:.2%}" for r in rare))
    return res
