cd ~/minji/SID_tune
OMP_NUM_THREADS=2 nice -n 10 python - <<'PY' 2>&1 | tee ~/minji/w_grid_val.txt
import sys, os, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, os.path.expanduser("~/minji/both_fe2a60e/experiments/codebook_both_v1"))
import scoring as S
D = Path("data/output"); E = D / "fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42"
F = {"기준": "soft_target_diag_v1/valpred/base_seed%s.parquet", "실험1": "codebook_vector_v1/a0p5_g1_init_seed%s/val_pred.parquet", "실험2": "codebook_vector_v1/a0p5_g1_freeze_seed%s/val_pred.parquet"}
ids = S.ids_of(E / "split/validation_sequences_1pos4neg_half.parquet"); cnt = S.train_counts(E)["c3"]
P, key = {}, None
for n, f in F.items():
    for s in S.SEEDS:
        d = pd.read_parquet(D / (f % s), columns=["sample_index", "article_id", "impression_id", "label", "c3", *S.LP]).sort_values(["sample_index", "article_id"])
        assert set(d.impression_id.astype(str).unique()) <= ids, "Validation 예측이 아님"
        k = d[["sample_index", "article_id"]].to_numpy(); key = k if key is None else key
        assert np.array_equal(k, key), "평가한 행이 다름"
        y = d.label.to_numpy().astype(int).reshape(-1, 5); c = d.c3.map(cnt).fillna(0).to_numpy().reshape(-1, 5)
        P[n, s] = d[S.LP].to_numpy(float).reshape(-1, 5, 3)
rare = (c * y).sum(1) < 100
def ok(p, w):
    x = np.round((p * np.array(w, float)).sum(2), 9); m = x == x.max(1, keepdims=True)
    return (m * y).sum(1) / m.sum(1)
B = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2]; C = [0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1]
T = {(n, b, w): [ok(P[n, s], (1, b, w)).mean() * 100 for s in S.SEEDS] for n in F for b in B for w in C}
top = lambda n, bs, ws: max(((b, w) for b in bs for w in ws), key=lambda q: np.mean(T[n, q[0], q[1]]))
print(f"\nValidation {len(y):,}문제 · Top-1 (%) · c1 비중은 1 로 고정, c2 와 c3 비중만 바꿈 ({len(B)} x {len(C)} = {len(B) * len(C)}가지)")
for n in F:
    print(f"\n== {n}: seed 3개 평균 (줄 = c2 비중, 칸 = c3 비중) ==\n c2  | " + " ".join(f"{w:>6}" for w in C))
    for b in B: print(f"{b:>4} | " + " ".join(f"{np.mean(T[n, b, w]):6.2f}" for w in C))
print("\n== 요약 ==\n모델 | c1 : c2 : c3 | seed 42 / 123 / 2026 | 평균 | 드묾 | 흔함")
for n in F:
    for t, (b, w) in (("그대로", (1, 1)), ("c3 만 0.25", (1, 0.25)), ("가장 높은 값", top(n, B, C)), ("기준 모델에서 고른 값", top("기준", B, C)), ("c2 를 뺌", top(n, [0], C)), ("c3 를 뺌", top(n, B, [0]))):
        r = [np.mean([ok(P[n, s], (1, b, w))[m].mean() for s in S.SEEDS]) * 100 for m in (rare, ~rare)]
        print(f"{n} | 1 : {b} : {w} ({t}) | " + " / ".join(f"{v:.2f}" for v in T[n, b, w]) + f" | {np.mean(T[n, b, w]):.2f} | {r[0]:.2f} | {r[1]:.2f}")
print("\nGRID_DONE")
PY
