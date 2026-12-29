#!/usr/bin/env bash
# c2 · c3 번호의 벡터를 RQ-VAE 의 C2 중심 · C3 코드북 벡터로 쓰는 Transformer. 로스는 기준과 같은 L_rank.
#   MODE=init    코드북 벡터에서 시작하고 학습하면서 바뀜
#   MODE=freeze  코드북 벡터는 고정하고 크기 맞추는 층만 학습
# 기준: C2 고정 a0p5_g1 · 원래 NER · 튜닝 전. 기존 코드 · 기존 결과는 고치지 않는다.
# 결과는 모두 $ROOT (기본 data/output/codebook_vector_v1) 아래 새 폴더. Validation 만 쓰고 test 는 막아 둔다.
#
#   cd ~/minji/SID_tune
#   PHASE=select  MODE=init SEED=42 bash <코드 폴더>/experiments/codebook_vector_v1/run_codebook.sh   # 학습 + Validation 예측
#   PHASE=valpred MODE=init SEED=42 bash <...>/run_codebook.sh   # 학습은 끝났는데 예측만 실패했을 때 다시
#
# 환경변수: MODE (필수) · SEED 42 · C2_VARIANT a0p5_g1 · RQ_SEED 42 · PYTHON python · NUM_EPOCHS (스모크용, 폴더 끝 _ep<값>)
#           PRE · BASE_TF · YM_DIR · ROOT · RQ · SID_DIR · RQVAE_CODE 는 아래 기본값
set -euo pipefail
die() { echo "멈춤: $*" >&2; exit 1; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PHASE="${PHASE:?PHASE=select 또는 valpred}"
[[ "$PHASE" == "select" || "$PHASE" == "valpred" ]] || die "PHASE 는 select · valpred 만 (test 는 막아 둠): $PHASE"
MODE="${MODE:?MODE=init 또는 freeze}"
[[ "$MODE" == "init" || "$MODE" == "freeze" ]] || die "MODE 는 init · freeze 만: $MODE"
C2_VARIANT="${C2_VARIANT:-a0p5_g1}"; RQ_SEED="${RQ_SEED:-42}"; SEED="${SEED:-42}"
PYTHON="${PYTHON:-python}"
YM_REF="22028ba1e8762802d2c3c8dd56926f1d180f1961"
YM="$(realpath -m "${YM_DIR:-$HOME/minji/yeomin_code_${YM_REF:0:7}}")"
PRE="$(realpath -m "${PRE:-data/output/fixedcluster_v1}")"
E="$PRE/experiments/c2fixed_${C2_VARIANT}_s${RQ_SEED}"
BASE_TF="$(realpath -m "${BASE_TF:-data/output/c2_fixed_v1/transformer}")"
ROOT="$(realpath -m "${ROOT:-data/output/codebook_vector_v1}")"
RQ="$(realpath -m "${RQ:-data/output/rqvae/c2fixed_${C2_VARIANT}_lu0.05_m0.5_s${RQ_SEED}/checkpoint_best_rec.pt}")"
SID_DIR="$(realpath -m "${SID_DIR:-data/output/c2_fixed_v1/sid/${C2_VARIANT}_s${RQ_SEED}}")"
RQVAE_CODE="$(realpath -m "${RQVAE_CODE:-$HOME/minji/rqvae_uni_code_127ae7e/RQVAE}")"
TRAIN="$E/candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet"
VAL="$E/split/validation_sequences_1pos4neg_half.parquet"
SID="$E/post_rqvae/article_semantic_ids.parquet"
case "$ROOT" in */soft_target_v1|*/soft_target_v1/*|*/c2_fixed_v1|*/c2_fixed_v1/*|*/hardneg_rank_v1|*/hardneg_rank_v1/*|*/m4_margin_v1|*/m4_margin_v1/*|*/soft_target_diag_v1|*/soft_target_diag_v1/*) die "ROOT 가 기존 결과 폴더입니다. 새 폴더를 쓰세요: $ROOT";; esac

for f in "$TRAIN" "$VAL" "$SID" "$RQ"; do [[ -f "$f" ]] || die "없음: $f (~/minji/SID_tune 에서 실행했는지 확인)"; done
grep -q "CANDIDATES_CHECK_PASSED" "$E/compare_candidates.txt" 2>/dev/null || die "$E 의 후보 비교가 통과하지 않았습니다"
[[ -d "$YM/Transformer" ]] || die "여민 코드가 없습니다: $YM"
[[ "$(git -C "$YM" rev-parse HEAD)" == "$YM_REF" ]] || die "$YM 가 $YM_REF 가 아닙니다"
[[ -z "$(git -C "$YM" status --porcelain -- Transformer)" ]] || die "$YM/Transformer 에 수정된 파일이 있습니다"
GPU_OK() { [[ "${ALLOW_CPU:-0}" == "1" ]] || "$PYTHON" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || die "GPU 를 못 찾았습니다"; }

SUFFIX=""; [[ -n "${NUM_EPOCHS:-}" ]] && SUFFIX="_ep${NUM_EPOCHS}"
OUT="$ROOT/${C2_VARIANT}_${MODE}_seed${SEED}${SUFFIX}"
BASE_GIN="$BASE_TF/${C2_VARIANT}_seed${SEED}/transformer.gin"
[[ -f "$BASE_GIN" ]] || die "기준 실험 gin 이 없습니다: $BASE_GIN"
predict_val() {   # 여민 predict_sid.py 로 Validation 앞 절반만 예측 (c3 쏠림 · c3 비중 계산에 씀)
    local P="$OUT/val_pred.parquet"
    [[ -f "$OUT/checkpoint_best.pt" && -f "$OUT/transformer.gin" ]] || die "$OUT 에 checkpoint_best.pt · transformer.gin 이 없습니다"
    [[ -e "$P" ]] && die "$P 가 이미 있습니다 (덮어쓰지 않음)"
    echo "-- Validation 앞 절반 예측 (test 아님): $P"
    (cd "$YM/Transformer" && "$PYTHON" predict_sid.py --config "$OUT/transformer.gin" --checkpoint "$OUT/checkpoint_best.pt" \
        --test_path "$VAL" --output_path "$P") > "$OUT/val_pred.log" 2>&1 \
        || { tail -20 "$OUT/val_pred.log"; die "예측 실패 (학습 결과는 남아 있음. PHASE=valpred 로 다시)"; }
}
if [[ "$PHASE" == "valpred" ]]; then GPU_OK; predict_val; echo "== 완료: $OUT/val_pred.parquet"; exit 0; fi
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
code_sha() { sha256sum "$HERE"/codebook_model.py "$HERE"/make_codebooks.py "$HERE"/train_codebook.py | sha256sum | cut -c1-12; }
{
    echo "experiment  codebook_vector_v1 (c2 · c3 벡터 = RQ-VAE 코드북)"
    echo "code_sha    $(code_sha) ($HERE)"
    echo "yeomin_code $YM_REF ($YM)"
    echo "mode        $MODE"; echo "rq          $RQ ($(sha256sum "$RQ" | cut -c1-12))"; echo "seed        $SEED"
    echo "base_gin    $BASE_GIN"; echo "train       $TRAIN"; echo "validation  $VAL"
    echo "sid         $SID ($(sha256sum "$SID" | cut -c1-12))"
    date -u +"started_utc %Y-%m-%dT%H:%M:%SZ"
} > "$OUT/provenance.txt"
echo "-- 코드북 벡터 꺼내기"
"$PYTHON" "$HERE/make_codebooks.py" --rq "$RQ" --variant "$C2_VARIANT" --sid "$SID" --sid-dir "$SID_DIR" \
    --rqvae-code "$RQVAE_CODE" --out "$OUT/codebooks.npz" 2>&1 | tee "$OUT/codebooks.log" || die "코드북 벡터를 꺼내지 못했습니다"
STATUS=0
KEEP=(); [[ "${KEEP_EPOCH_CKPT:-0}" == "1" ]] && KEEP=(--keep-epoch-ckpt)
cd "$YM/Transformer"
echo "-- 학습 (로그 $OUT/train.log)"
"$PYTHON" "$HERE/train_codebook.py" --ym . --config "$OUT/transformer.gin" --sid-path "$SID" \
    --mode "$MODE" --codebooks "$OUT/codebooks.npz" "${KEEP[@]}" > "$OUT/train.log" 2>&1 || STATUS=$?
date -u +"finished_utc %Y-%m-%dT%H:%M:%SZ (exit $STATUS)" >> "$OUT/provenance.txt"
[[ $STATUS -eq 0 ]] || { tail -30 "$OUT/train.log"; die "학습 실패"; }
"$PYTHON" - "$OUT" "$MODE" "$SEED" <<'EOF'
import json, sys, torch
out, mode, seed = sys.argv[1:4]
ck = torch.load(f"{out}/checkpoint_best.pt", map_location="cpu", weights_only=False)
fin = torch.load(f"{out}/checkpoint_final.pt", map_location="cpu", weights_only=False)
s = {"mode": mode, "seed": int(seed), "best_epoch": int(ck["epoch"]), "last_epoch": int(fin["epoch"]),
     "validation_top1": float(ck["validation_top1_accuracy"]), "validation_loss": float(ck["validation_loss"])}
json.dump(s, open(f"{out}/val_summary.json", "w"), indent=2)
print(f"   Validation 앞 절반 Top-1 {s['validation_top1']:.4%} (best epoch {s['best_epoch']} / 마지막 {s['last_epoch']})")
EOF
predict_val
echo "== 완료 (test 는 하지 않음): $OUT"
