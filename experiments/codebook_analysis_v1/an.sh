cd ~/minji/SID_tune
OMP_NUM_THREADS=2 nice -n 10 python - <<'PY' 2>&1 | tee ~/minji/test12_more.txt
import sys, os, time, itertools, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, os.path.expanduser("~/minji/both_fe2a60e/experiments/codebook_both_v1"))
import scoring as S
D = Path("data/output"); E = D / "fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42"
F = {"기준": "c2_fixed_v1/transformer/a0p5_g1_seed%s/test_candidate_scores.parquet", "실험1": "codebook_both_v1/test/init_seed%s.parquet", "실험2": "codebook_both_v1/test/freeze_seed%s.parquet"}
while True:
    left = [f % s for f in F.values() for s in S.SEEDS if not (D / (f % s)).is_file()]
    if not left: break
    print(f"예측 {len(left)}개가 아직 안 끝나서 기다리는 중", flush=True); time.sleep(20)
cnt = S.train_counts(E)["c3"]
OK, PICK, key = {}, {}, None
for n, f in F.items():
    for s in S.SEEDS:
        d = pd.read_parquet(D / (f % s), columns=["sample_index", "article_id", "label", "c3", *S.LP])
        d["article_id"] = d.article_id.astype("int64"); d = d.sort_values(["sample_index", "article_id"])
        k = d[["sample_index", "article_id"]].to_numpy(); key = k if key is None else key
        assert np.array_equal(k, key), "평가한 행이 다름"
        y = d.label.to_numpy().astype(int).reshape(-1, 5); c = d.c3.map(cnt).fillna(0).to_numpy().reshape(-1, 5)
        p = {"s": d[S.LP].to_numpy(float).reshape(-1, 5, 3), "y": y}
        for w in (1, S.W):
            OK[n, s, w] = S.measure(p, w)["Top-1"] > 0.999
            PICK[n, s, w] = (p["s"] * [1, 1, w]).sum(2).argmax(1)
rare = (c * y).sum(1) < 100; top = c.argmax(1); one = (c == c.max(1, keepdims=True)).sum(1) == 1
G = [("전체", rare | ~rare), ("드묾", rare), ("흔함", ~rare)]
pc = lambda v: f"{np.mean(v) * 100:6.2f}"
for w in (1, S.W):
    print(f"\n######## c3 비중 {w} (Test, 단위 %) ########")
    print("\n[4-1] 기준과 비교: 틀림→맞음 / 맞음→틀림 (같은 seed, 3개 평균)")
    for n in ("실험1", "실험2"):
        print(f"{n} | " + " | ".join(f"{g} {pc([(OK[n, s, w] & ~OK['기준', s, w])[m].mean() for s in S.SEEDS])} / {pc([(~OK[n, s, w] & OK['기준', s, w])[m].mean() for s in S.SEEDS])}" for g, m in G))
    print("\n[4-2] 두 모델 중 하나라도 맞힌 비율 (서로 다른 seed 끼리 짝지은 평균)")
    for a, b in (("기준", "기준"), ("실험1", "실험1"), ("실험2", "실험2"), ("실험1", "실험2")):
        prs = [(s, t) for s, t in itertools.permutations(S.SEEDS, 2)]
        print(f"{a} + {b} | " + " | ".join(f"{g} {pc([(OK[a, s, w] | OK[b, t, w])[m].mean() for s, t in prs])}" for g, m in G))
    print("\n[4-3] 실험 1 과 2 (같은 seed, 3개 평균): 둘 다 맞음 / 1만 / 2만 / 둘 다 틀림")
    for g, m in G:
        q = [[(A & B)[m].mean(), (A & ~B)[m].mean(), (~A & B)[m].mean(), (~A & ~B)[m].mean()] for A, B in ((OK["실험1", s, w], OK["실험2", s, w]) for s in S.SEEDS)]
        print(f"{g} | " + " / ".join(f"{v * 100:.2f}" for v in np.mean(q, 0)))
    print(f"\n[5] 가장 흔한 c3 를 가진 후보를 고른 비율 (그런 후보가 하나뿐인 {one.mean():.1%} 의 줄)")
    print(f"실제 정답인 비율 {pc((y.argmax(1) == top)[one])} | " + " | ".join(f"{n} {pc([(PICK[n, s, w] == top)[one].mean() for s in S.SEEDS])}" for n in F))
print("\nMORE12_DONE")
PY
