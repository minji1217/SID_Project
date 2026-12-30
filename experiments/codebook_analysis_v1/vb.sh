cd ~/minji/SID_tune
OMP_NUM_THREADS=2 nice -n 10 python - <<'PY' 2>&1 | tee ~/minji/val_bias12.txt
import sys, os, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, os.path.expanduser("~/minji/both_fe2a60e/experiments/codebook_both_v1"))
import scoring as S
D = Path("data/output"); E = D / "fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42"
F = {"기준": "soft_target_diag_v1/valpred/base_seed%s.parquet", "실험1": "codebook_vector_v1/a0p5_g1_init_seed%s/val_pred.parquet", "실험2": "codebook_vector_v1/a0p5_g1_freeze_seed%s/val_pred.parquet"}
ids = S.ids_of(E / "split/validation_sequences_1pos4neg_half.parquet"); cnt = S.train_counts(E)["c3"]
R, key = {}, None
for n, f in F.items():
    for s in S.SEEDS:
        d = pd.read_parquet(D / (f % s), columns=["sample_index", "article_id", "impression_id", "label", "c3", *S.LP]).sort_values(["sample_index", "article_id"])
        assert set(d.impression_id.astype(str).unique()) <= ids, "Validation 예측이 아님"
        k = d[["sample_index", "article_id"]].to_numpy(); key = k if key is None else key
        assert np.array_equal(k, key), "평가한 행이 다름"
        y = d.label.to_numpy().astype(int).reshape(-1, 5); c = d.c3.map(cnt).fillna(0).to_numpy().reshape(-1, 5)
        top = c.argmax(1); one = (c == c.max(1, keepdims=True)).sum(1) == 1
        p = d[S.LP].to_numpy(float).reshape(-1, 5, 3)
        for w in (1, S.W): R[n, s, w] = ((p * [1, 1, w]).sum(2).argmax(1) == top)[one].mean() * 100
real = (y.argmax(1) == top)[one].mean() * 100
print(f"\nValidation {len(y):,}줄 · 가장 흔한 c3 후보가 하나뿐인 줄 {one.mean():.1%} · 그 후보가 실제 정답 {real:.2f}%")
for w in (1, S.W):
    print(f"\n== 가장 흔한 c3 후보를 고른 비율 (%), c3 비중 {w} ==\n모델  | seed 42 |    123 |   2026 |  평균 | 실제보다 더 고름")
    for n in F:
        v = [R[n, s, w] for s in S.SEEDS]
        print(f"{n} | " + " | ".join(f"{a:6.2f}" for a in v) + f" | {np.mean(v):.2f} | {np.mean(v) - real:+.2f}")
print("VALBIAS_DONE")
PY
