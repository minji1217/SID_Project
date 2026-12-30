cd ~/minji/SID_tune
cat > ~/minji/test12.sh <<'SH'
#!/usr/bin/env bash
# 실험 1 · 2 의 Test (seed 3개). 학습 없음. 끝난 예측은 다시 만들지 않는다.
set -euo pipefail
cd ~/minji/SID_tune
echo 1000 > /proc/self/oom_score_adj     # 메모리가 모자라면 M4 가 아니라 이 작업이 먼저 멈추게
export OMP_NUM_THREADS=1
YM=$HOME/minji/yeomin_code_22028ba/Transformer
D=$PWD/data/output; E=$D/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42; O=$D/codebook_both_v1/test
[[ "$(git -C "$YM" rev-parse HEAD)" == 22028ba1e8762802d2c3c8dd56926f1d180f1961 && -z "$(git -C "$YM" status --porcelain -- .)" ]] || { echo "멈춤: Transformer 코드가 기준과 다름"; exit 1; }
mkdir -p "$O"
for S in 42 123 2026; do for M in init freeze; do
    P=$O/${M}_seed$S.parquet; R=$D/codebook_vector_v1/a0p5_g1_${M}_seed$S
    [[ -f "$P" ]] && { echo "이미 있음: $M seed $S"; continue; }
    A=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    (( A > 999999 )) || { echo "멈춤: 남은 메모리 ${A}MB (4000MB 필요)"; exit 1; }
    echo "$(TZ=Asia/Seoul date +%H:%M) 예측 시작: $M seed $S (남은 메모리 ${A}MB)"
    (cd "$YM" && nice -n 10 python - --config "$R/transformer.gin" --checkpoint "$R/checkpoint_best.pt" \
        --test_path "$E/split/test_sequences_1pos4neg.parquet" --output_path "$O/.part_${M}_$S.parquet" <<'PY'
import os, sys
from types import SimpleNamespace
sys.path.insert(0, os.getcwd())
import torch
import predict_sid as P
P.__file__ = os.path.join(os.getcwd(), "predict_sid.py")
KEYS = ("candidate_scores", "c1_log_probs", "c2_log_probs", "c3_log_probs")
run = P.predict
class OnGpu:                              # 점수 계산만 GPU, 결과 정리는 CPU (M4 와 GPU 를 덜 다투게)
    def __init__(self, model, dev): self.m, self.d = model, dev
    def eval(self): self.m.eval()
    def __call__(self, **k):
        o = self.m(**{a: b.to(self.d) for a, b in k.items()})
        return SimpleNamespace(**{a: getattr(o, a).cpu() for a in KEYS})
P.predict = lambda model, dataloader, device: run(OnGpu(model, device), dataloader, torch.device("cpu"))
P.main()
PY
    ) > "$O/${M}_seed$S.log" 2>&1 || { tail -15 "$O/${M}_seed$S.log"; echo "멈춤: 예측 실패"; exit 1; }
    mv "$O/.part_${M}_$S.parquet" "$P"
done; done
echo "$(TZ=Asia/Seoul date +%H:%M) 예측 끝, 비교 시작"
python - <<'PY'
import sys, os, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, os.path.expanduser("~/minji/both_fe2a60e/experiments/codebook_both_v1"))
import scoring as S
D = Path("data/output"); E = D / "fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42"
P = {"기준": "c2_fixed_v1/transformer/a0p5_g1_seed%s/test_candidate_scores.parquet", "실험1": "codebook_both_v1/test/init_seed%s.parquet", "실험2": "codebook_both_v1/test/freeze_seed%s.parquet"}
ids = S.ids_of(E / "split/test_sequences_1pos4neg.parquet"); cnt = S.train_counts(E)["c3"]
R, key = {}, None
for name, f in P.items():
    for s in S.SEEDS:
        x = D / (f % s)
        d = pd.read_parquet(x, columns=["sample_index", "article_id", "impression_id", "label", "c3", *S.LP])
        d["article_id"] = d.article_id.astype("int64"); d = d.sort_values(["sample_index", "article_id"])
        assert set(d.impression_id.astype(str).unique()) <= ids, f"Test 예측이 아님: {x}"
        y = d.label.to_numpy().astype(int).reshape(-1, 5); assert (y.sum(1) == 1).all()
        k = d[["sample_index", "article_id"]].to_numpy(); key = k if key is None else key
        assert np.array_equal(k, key), f"평가한 행이 다름: {x}"
        c = (d.c3.map(cnt).fillna(0).to_numpy().reshape(-1, 5) * y).sum(1)
        p = {"s": d[S.LP].to_numpy(float).reshape(-1, 5, 3), "y": y}
        for w in (1, S.W):
            m = S.measure(p, w); h = m["Top-1"]
            R.setdefault((w, name), []).append([h.mean(), m["AUC"].mean(), m["MRR"].mean(), m["nDCG@5"].mean(), h[c < 100].mean(), h[c >= 100].mean()])
print(f"\nTest {len(y):,}줄 · 정답 c3 가 드묾(100회 미만) {(c < 100).mean():.1%}")
for w in (1, S.W):
    print(f"\n== c3 비중 {w} ==\n모델  | seed 42   123  2026 | Top-1 평균 (기준과 차이) |  AUC    MRR   nDCG@5 | 드묾 / 흔함")
    b = np.mean(R[w, "기준"], 0)
    for name in P:
        r = np.array(R[w, name]); a = r.mean(0)
        print(f"{name} | " + " ".join(f"{v * 100:6.2f}" for v in r[:, 0]) + f" | {a[0] * 100:.2f} ({(a[0] - b[0]) * 100:+.2f}) | {a[1]:.4f} {a[2]:.4f} {a[3]:.4f} | {a[4] * 100:.2f} / {a[5] * 100:.2f}")
print("TEST12_DONE")
PY
SH
nohup bash ~/minji/test12.sh > ~/minji/test12.log 2>&1 &
sleep 5; cat ~/minji/test12.log
