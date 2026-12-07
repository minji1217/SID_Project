"""히스토리 N 결과와 히스토리 50 결과를 한 표로 (test, seed 3개 평균).

    python experiments/v2_yeomin_rerun/collect_hist5.py ~/minji/SID_Project/data/output/fixedcluster_v1/v2 [--hist 5]

Ours   transformer/<run>_seed<seed>/test_metrics.json (50) · transformer/<run>_hist<N>_seed<seed>/ (N)
NRMS · NAML  <폴더>/summary.json 의 final (seed 3개). R 은 H 설정 고정(_fix).
저장: <V2>/results_hist<N>.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("v2")
ap.add_argument("--hist", type=int, default=5)
a = ap.parse_args()
v2, N = Path(a.v2).expanduser(), a.hist
SEEDS = ["42", "123", "2026"]


def ours(run, tag):
    rows = []
    for s in SEEDS:
        f = v2 / "transformer" / f"{run}{tag}_seed{s}" / "test_metrics.json"
        if f.exists():
            m = json.loads(f.read_text())
            rows.append({"seed": s, "top1": m.get("top1_accuracy"), "auc": m.get("auc"), "mrr": m.get("mrr"),
                         "ndcg@5": m.get("ndcg@5"), "rows": m.get("num_impressions")})
    return rows


def recsys(folder):
    f = v2 / folder / "summary.json"
    if not f.exists():
        return [], None
    s = json.loads(f.read_text())
    rows = [{"seed": str(x["seed"]), "top1": x["test_top1"], "auc": x["test_auc"], "mrr": x["test_mrr"],
             "ndcg@5": x["test_ndcg@5"], "rows": None} for x in s["final"]]
    return rows, s.get("chosen")


MODELS = [  # 이름, 히스토리 50 위치, 히스토리 N 위치
    ("Ours V1", ("ours", "v1", ""), ("ours", "v1", f"_hist{N}")),
    ("Ours H", ("ours", "h", ""), ("ours", "h", f"_hist{N}")),
    ("Ours R", ("ours", "r", ""), ("ours", "r", f"_hist{N}")),
    ("NRMS 제목 H", ("rec", "nrms/h"), ("rec", f"nrms/h_hist{N}_fix")),
    ("NRMS 제목 R", ("rec", "nrms/r_fix"), ("rec", f"nrms/r_hist{N}_fix")),
    ("NRMS 제목+부제목 H", ("rec", "nrms/h_ts"), ("rec", f"nrms/h_ts_hist{N}_fix")),
    ("NRMS 제목+부제목 R", ("rec", "nrms/r_ts_fix"), ("rec", f"nrms/r_ts_hist{N}_fix")),
    ("NAML H", ("rec", "naml/h_a_sublast"), ("rec", f"naml/h_a_sublast_hist{N}_fix")),
    ("NAML R", ("rec", "naml/r_a_sublast_fix"), ("rec", f"naml/r_a_sublast_hist{N}_fix")),
]


def load(spec):
    if spec[0] == "ours":
        return ours(spec[1], spec[2]), None
    return recsys(spec[1])


out = []
for name, s50, sN in MODELS:
    for hist, spec in ((50, s50), (N, sN)):
        rows, ch = load(spec)
        if not rows:
            out.append({"모델": name, "history": hist, "seed 수": 0})
            continue
        d = pd.DataFrame(rows)
        out.append({"모델": name, "history": hist, "seed 수": len(d),
                    "lr·dropout": f"{ch['lr']:g}·{ch['dropout']:g}" if ch else "V1 gin",
                    "Top-1": d.top1.mean(), "± (%p)": d.top1.std(ddof=1) * 100 if len(d) > 1 else None,
                    "AUC": d.auc.mean(), "MRR": d.mrr.mean(), "nDCG@5": d["ndcg@5"].mean(),
                    "seed별 Top-1": " / ".join(f"{x:.2%}" for x in d.top1),
                    "test 행": "/".join(str(x) for x in d.rows) if d.rows.notna().all() else ""})
T = pd.DataFrame(out)
pd.set_option("display.width", 250)
print(T.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# 히스토리 N − 50 (Top-1, %p)
diff = []
for name, *_ in MODELS:
    t = T[T["모델"] == name].set_index("history")
    if {50, N} <= set(t.index) and "Top-1" in t and t["Top-1"].notna().all():
        diff.append(f"  {name}: {(t.loc[N, 'Top-1'] - t.loc[50, 'Top-1']) * 100:+.2f}%p")
if diff:
    print(f"\nTop-1 변화 (히스토리 {N} − 50):")
    print("\n".join(diff))
T.to_csv(v2 / f"results_hist{N}.csv", index=False)
print(f"\n저장: {v2 / f'results_hist{N}.csv'}")
