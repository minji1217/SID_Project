#!/usr/bin/env bash
# 순위 로스 hard-negative 가중 실험: 오답 j 의 가중치 wⱼ = 1 + γ · simⱼ (simⱼ = 정답과 SID 앞자리가 같은 단계 수 / 3).
# 기준: C2 고정 a0p5_g1 · 원래 NER · 튜닝 전. 보조 로스 없음. 기존 코드 · 기존 결과는 고치지 않는다.
# 결과는 모두 $ROOT (기본 data/output/hardneg_rank_v1) 아래 새 폴더. test 는 아직 하지 않는다.
#
#   cd ~/minji/SID_tune
#   PHASE=select GAMMA=1 SEED=42 bash <코드 폴더>/experiments/hardneg_rank_v1/run_hardneg_rank.sh   # 학습 + Validation (약 1시간)
#
# 환경변수: GAMMA (필수) · SEED 42 · C2_VARIANT a0p5_g1 · RQ_SEED 42 · PYTHON python · NUM_EPOCHS (스모크용, 폴더 끝 _ep<값>)
#           PRE · BASE_TF · YM_DIR · ROOT 는 soft_target_v1/run_soft_target.sh 와 같은 기본값
set -euo pipefail
die() { echo "멈춤: $*" >&2; exit 1; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PHASE="${PHASE:?PHASE=select}"
[[ "$PHASE" == "select" ]] || die "PHASE 는 select 만 (test 는 Validation 결과를 보고 따로 정함): $PHASE"
GAMMA="${GAMMA:?GAMMA 를 주세요 (예: 0.5 · 1 · 2)}"
C2_VARIANT="${C2_VARIANT:-a0p5_g1}"; RQ_SEED="${RQ_SEED:-42}"; SEED="${SEED:-42}"
PYTHON="${PYTHON:-python}"
"$PYTHON" -c "import sys; g=float(sys.argv[1]); sys.exit(0 if g >= 0 else 1)" "$GAMMA" 2>/dev/null || die "GAMMA 는 0 이상의 숫자: $GAMMA"
YM_REF="22028ba1e8762802d2c3c8dd56926f1d180f1961"
YM="$(realpath -m "${YM_DIR:-$HOME/minji/yeomin_code_${YM_REF:0:7}}")"
PRE="$(realpath -m "${PRE:-data/output/fixedcluster_v1}")"
E="$PRE/experiments/c2fixed_${C2_VARIANT}_s${RQ_SEED}"
BASE_TF="$(realpath -m "${BASE_TF:-data/output/c2_fixed_v1/transformer}")"
ROOT="$(realpath -m "${ROOT:-data/output/hardneg_rank_v1}")"
TRAIN="$E/candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet"
VAL="$E/split/validation_sequences_1pos4neg_half.parquet"
SID="$E/post_rqvae/article_semantic_ids.parquet"
case "$ROOT" in */soft_target_v1|*/soft_target_v1/*|*/c2_fixed_v1|*/c2_fixed_v1/*) die "ROOT 가 기존 결과 폴더입니다. 새 폴더를 쓰세요: $ROOT";; esac

for f in "$TRAIN" "$VAL" "$SID"; do [[ -f "$f" ]] || die "없음: $f (~/minji/SID_tune 에서 실행했는지 확인)"; done
grep -q "CANDIDATES_CHECK_PASSED" "$E/compare_candidates.txt" 2>/dev/null || die "$E 의 후보 비교가 통과하지 않았습니다"
[[ -d "$YM/Transformer" ]] || die "여민 코드가 없습니다: $YM"
[[ "$(git -C "$YM" rev-parse HEAD)" == "$YM_REF" ]] || die "$YM 가 $YM_REF 가 아닙니다"
[[ -z "$(git -C "$YM" status --porcelain -- Transformer)" ]] || die "$YM/Transformer 에 수정된 파일이 있습니다"
GPU_OK() { [[ "${ALLOW_CPU:-0}" == "1" ]] || "$PYTHON" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || die "GPU 를 못 찾았습니다"; }

SUFFIX=""; [[ -n "${NUM_EPOCHS:-}" ]] && SUFFIX="_ep${NUM_EPOCHS}"
OUT="$ROOT/${C2_VARIANT}_gamma${GAMMA}_seed${SEED}${SUFFIX}"
BASE_GIN="$BASE_TF/${C2_VARIANT}_seed${SEED}/transformer.gin"
[[ -f "$BASE_GIN" ]] || die "기준 실험 gin 이 없습니다: $BASE_GIN"
[[ -e "$OUT" ]] && die "$OUT 가 이미 있습니다 (덮어쓰지 않음)"
GPU_OK
mkdir -p "$OUT"
# 기준 실험 gin 그대로, 저장 폴더만 바꿈 (스모크면 epoch 수도). 경로 · seed 가 기대와 같은지 확인
"$PYTHON" - "$BASE_GIN" "$OUT/transformer.gin" "$TRAIN" "$VAL" "$OUT" "$SEED" "${NUM_EPOCHS:-}" <<'EOF'
import re, sys
src, dst, train, val, save, seed, epochs = sys.argv[1:8]
t = open(src, encoding="utf-8").read()
def get(k):
    m = re.findall(rf"^{re.escape(k)}\s*=\s*(.*?)\s*(#.*)?$", t, flags=re.M)
    assert len(m) == 1, k
    return m[0][0].strip().strip('"')
assert get("train.train_path") == train, ("train_path 가 다름", get("train.train_path"), train)
assert get("train.validation_path") == val, ("validation_path 가 다름", get("train.validation_path"), val)
assert get("train.seed") == seed, ("seed 가 다름", get("train.seed"), seed)
rep = {"train.save_dir": f'"{save}"'}
if epochs:
    rep["train.num_epochs"] = epochs
for k, v in rep.items():
    t, n = re.subn(rf"^{re.escape(k)}\s*=.*$", f"{k} = {v}", t, flags=re.M)
    assert n == 1, k
open(dst, "w", encoding="utf-8").write(t)
EOF
code_sha() { sha256sum "$HERE"/hardneg_rank.py "$HERE"/train_hardneg.py | sha256sum | cut -c1-12; }
{
    echo "experiment  hardneg_rank_v1 (순위 로스 hard-negative 가중, w = 1 + γ·sim)"
    echo "code_sha    $(code_sha) ($HERE)"
    echo "yeomin_code $YM_REF ($YM)"
    echo "gamma       $GAMMA"; echo "seed        $SEED"
    echo "base_gin    $BASE_GIN"; echo "train       $TRAIN"; echo "validation  $VAL"
    echo "sid         $SID ($(sha256sum "$SID" | cut -c1-12))"
    date -u +"started_utc %Y-%m-%dT%H:%M:%SZ"
} > "$OUT/provenance.txt"
STATUS=0
KEEP=(); [[ "${KEEP_EPOCH_CKPT:-0}" == "1" ]] && KEEP=(--keep-epoch-ckpt)
cd "$YM/Transformer"
echo "-- 학습 (로그 $OUT/train.log)"
"$PYTHON" "$HERE/train_hardneg.py" --ym . --config "$OUT/transformer.gin" --sid-path "$SID" \
    --gamma "$GAMMA" "${KEEP[@]}" > "$OUT/train.log" 2>&1 || STATUS=$?
date -u +"finished_utc %Y-%m-%dT%H:%M:%SZ (exit $STATUS)" >> "$OUT/provenance.txt"
[[ $STATUS -eq 0 ]] || { tail -30 "$OUT/train.log"; die "학습 실패"; }
"$PYTHON" - "$OUT" "$GAMMA" "$SEED" <<'EOF'
import json, sys, torch
out, gamma, seed = sys.argv[1:4]
ck = torch.load(f"{out}/checkpoint_best.pt", map_location="cpu", weights_only=False)
fin = torch.load(f"{out}/checkpoint_final.pt", map_location="cpu", weights_only=False)
s = {"gamma": float(gamma), "seed": int(seed), "best_epoch": int(ck["epoch"]), "last_epoch": int(fin["epoch"]),
     "validation_top1": float(ck["validation_top1_accuracy"]), "validation_loss": float(ck["validation_loss"])}
json.dump(s, open(f"{out}/val_summary.json", "w"), indent=2)
print(f"   Validation 앞 절반 Top-1 {s['validation_top1']:.4%} (best epoch {s['best_epoch']} / 마지막 {s['last_epoch']})")
EOF
echo "== 완료 (test 는 하지 않음): $OUT"
