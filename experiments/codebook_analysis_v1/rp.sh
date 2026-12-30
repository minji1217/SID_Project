cd ~/minji/SID_tune
OMP_NUM_THREADS=2 nice -n 10 python - <<'PY' 2>&1 | tee ~/minji/rare_pick.txt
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
        y = d.label.to_numpy().astype(int).reshape(-1, 5); c3 = d.c3.to_numpy().reshape(-1, 5); c = d.c3.map(cnt).fillna(0).to_numpy().reshape(-1, 5)
        p = d[S.LP].to_numpy(float).reshape(-1, 5, 3)
        for w in (1, S.W, 0): P[n, s, w] = (p * [1, 1, w]).sum(2).argmax(1)
ans = y.argmax(1); top = c.argmax(1); mx = c == c.max(1, keepdims=True); one = mx.sum(1) == 1; rare = (c * y).sum(1) < 100
same = np.array([len(set(a[m])) == 1 for a, m in zip(c3[~one], mx[~one])])
print(f"\n[동점] 가장 흔한 후보가 둘 이상인 문제 {(~one).sum():,}개 ({(~one).mean():.1%}) · 그중 c3 번호 자체가 같음 {same.mean():.1%}, 번호는 다른데 횟수만 같음 {1 - same.mean():.1%}")
for g, m in (("전체", one), ("정답 c3 가 드묾 (100번 미만)", one & rare), ("정답 c3 가 흔함 (100번 이상)", one & ~rare)):
    print(f"\n== {g}: {m.sum():,}개 · 가장 흔한 후보가 실제 정답 {(ans == top)[m].mean() * 100:.2f}% ==\n모델 | 비중 | 정답을 고름 | 가장 흔한 후보를 고름 | 틀린 문제 중 가장 흔한 후보를 고름")
    for w in (1, S.W, 0):
        for n in F:
            q = np.array([[(P[n, s, w] == ans)[m].mean(), (P[n, s, w] == top)[m].mean(), (P[n, s, w] == top)[m & ~(P[n, s, w] == ans)].mean()] for s in S.SEEDS]).mean(0) * 100
            print(f"{n} | {w} | {q[0]:.2f} | {q[1]:.2f} | {q[2]:.2f}")
print("\nRAREPICK_DONE")
PY
