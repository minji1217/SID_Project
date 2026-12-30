cd ~/minji/SID_tune
OMP_NUM_THREADS=2 nice -n 10 python - <<'PY' 2>&1 | tee ~/minji/w_test.txt
import sys, os, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, os.path.expanduser("~/minji/both_fe2a60e/experiments/codebook_both_v1"))
import scoring as S
D = Path("data/output"); E = D / "fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42"
F = {"기준": "c2_fixed_v1/transformer/a0p5_g1_seed%s/test_candidate_scores.parquet", "실험1": "codebook_both_v1/test/init_seed%s.parquet", "실험2": "codebook_both_v1/test/freeze_seed%s.parquet"}
cnt = S.train_counts(E)["c3"]; P, key = {}, None
for n, f in F.items():
    for s in S.SEEDS:
        d = pd.read_parquet(D / (f % s), columns=["sample_index", "article_id", "label", "c3", *S.LP])
        d["article_id"] = d.article_id.astype("int64"); d = d.sort_values(["sample_index", "article_id"])
        k = d[["sample_index", "article_id"]].to_numpy(); key = k if key is None else key
        assert np.array_equal(k, key), "평가한 행이 다름"
        y = d.label.to_numpy().astype(int).reshape(-1, 5); c = d.c3.map(cnt).fillna(0).to_numpy().reshape(-1, 5)
        P[n, s] = d[S.LP].to_numpy(float).reshape(-1, 5, 3)
rare = (c * y).sum(1) < 100
def ok(p, w):
    x = np.round((p * np.array(w, float)).sum(2), 9); m = x == x.max(1, keepdims=True)
    return (m * y).sum(1) / m.sum(1)
R = {"그대로": {n: (1, 1) for n in F}, "지금 쓰는 값": {n: (1, 0.25) for n in F}, "Validation 에서 가장 높은 값": {n: (0.75, 0.25) for n in F},
     "c2 를 뺌": {"기준": (0, 0.2), "실험1": (0, 0.2), "실험2": (0, 0.25)}, "c3 를 뺌": {n: (0.75, 0) for n in F}}
print(f"\nTest {len(y):,}문제 · Top-1 (%) · 비중은 모두 Validation 에서 정한 값\n모델 | c1 : c2 : c3 | seed 42 / 123 / 2026 | 평균 | 지금 값과 차이 | 드묾 | 흔함")
for n in F:
    base = np.mean([ok(P[n, s], (1, 1, 0.25)).mean() for s in S.SEEDS]) * 100
    for t, q in R.items():
        b, w = q[n]; o = [ok(P[n, s], (1, b, w)) for s in S.SEEDS]; v = [x.mean() * 100 for x in o]
        r = [np.mean([x[m].mean() for x in o]) * 100 for m in (rare, ~rare)]
        print(f"{n} | 1 : {b} : {w} ({t}) | " + " / ".join(f"{x:.2f}" for x in v) + f" | {np.mean(v):.2f} | {np.mean(v) - base:+.2f} | {r[0]:.2f} | {r[1]:.2f}")
print("\nWTEST_DONE")
PY
