#!/usr/bin/env bash
# 4단계-2: Transformer (V1 · History 50 설정 그대로, 여민 코드 22028ba, fp32). 고르기와 Test 를 나눈다.
#
#   cd ~/minji/SID_Project
#   PHASE=select C2_VARIANT=a1_g0p5 SEED=42 CUDA_VISIBLE_DEVICES=0 nohup bash experiments/c2_fixed_center_v1/run_c2fixed_transformer.sh > ~/minji/c2fixed_tf_a1_g0p5_s42.log 2>&1 &
#
#   PHASE=select  학습 + Validation 앞 절반만 (best epoch = Validation Top-1 최고, 기존과 같음). Test 는 건드리지 않는다.
#                 결과: <C2_ROOT>/transformer/<변형>_seed<SEED>/ (transformer.gin, checkpoint_best.pt, train.log, val_summary.json)
#   PHASE=test    final_choice.txt 에 적힌 변형만 가능. 같은 폴더의 checkpoint_best.pt 로 Test 예측 + 지표 (한 번만, 있으면 멈춤)
#
# 순서: 네 변형 seed 42 select → choose_variant.py 로 Validation Top-1 최고 변형을 final_choice.txt 에 적음
#       → 그 변형 seed 123 · 2026 select → 세 seed 모두 test
#
# 환경변수
#   PHASE (필수) · C2_VARIANT (필수) · SEED  Transformer seed 기본 42 (42 / 123 / 2026)
#   RQ_SEED  SID 를 만든 RQ-VAE seed, 기본 42.   EXP  후보 실험 폴더 이름, 기본 c2fixed_<변형>_s<RQ_SEED>
#   C2_ROOT 기본 <repo>/data/output/c2_fixed_v1,  PRE_DIR · YM_DIR · PYTHON 은 common.sh 와 같음
#   (스모크) NUM_EPOCHS 로 epoch 수 변경 → 폴더 끝에 _ep<값>
#   (튜닝 실험 전용, 주지 않으면 기존과 똑같이 동작)
#   LR · DROPOUT  train.learning_rate · NewsEncoderDecoderTransformer.dropout_rate 를 이 값으로 (기본: V1 gin 값 5e-5 · 0.0)
#   OUT_DIR       결과 폴더 (기본 <C2_ROOT>/transformer/<변형>_seed<SEED>)
#   CHOICE_FILE · CHOICE_KEY  test 허용 조건: CHOICE_FILE 첫 줄 == CHOICE_KEY (기본 final_choice.txt 와 변형 이름)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../v2_yeomin_rerun/common.sh"

PHASE="${PHASE:?PHASE=select 또는 test}"
C2_VARIANT="${C2_VARIANT:?C2_VARIANT 를 주세요}"
SEED="${SEED:-42}"; RQ_SEED="${RQ_SEED:-42}"
C2_ROOT="$(realpath -m "${C2_ROOT:-$REPO_ROOT/data/output/c2_fixed_v1}")"
EXP="${EXP:-c2fixed_${C2_VARIANT}_s${RQ_SEED}}"
E="$PRE/experiments/$EXP"
TRAIN="$E/candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet"
VAL="$E/split/validation_sequences_1pos4neg_half.parquet"
TEST="$E/split/test_sequences_1pos4neg.parquet"
SID="$E/post_rqvae/article_semantic_ids.parquet"
SUFFIX=""; [[ -n "${NUM_EPOCHS:-}" ]] && SUFFIX="_ep${NUM_EPOCHS}"
OUT="$(realpath -m "${OUT_DIR:-$C2_ROOT/transformer/${C2_VARIANT}_seed${SEED}${SUFFIX}}")"

echo "== 4-2 Transformer ($PHASE): $C2_VARIANT · seed $SEED · 후보 $E → $OUT"
check_yeomin_code
for f in "$TRAIN" "$VAL" "$TEST" "$SID"; do [[ -f "$f" ]] || die "없음: $f (run_c2fixed_candidates.sh 먼저)"; done
grep -q "CANDIDATES_CHECK_PASSED" "$E/compare_candidates.txt" 2>/dev/null || die "$E 의 후보 비교가 통과하지 않았습니다"

if [[ "$PHASE" == "select" ]]; then
    check_gpu
    "$PYTHON" "$CODE/check_candidates.py" "$TRAIN" "$VAL" "$TEST"
    new_out_dir "$OUT"
    # V1 gin 에 경로 · seed 만 바꿔 넣는다 (4_transformer.sh 와 같은 방법)
    "$PYTHON" - "$REPO_ROOT/experiments/transformer_v1_config/transformer_ebnerd_v1.gin" "$OUT/transformer.gin" \
        "$TRAIN" "$VAL" "$OUT" "$SEED" "${NUM_EPOCHS:-}" "${LR:-}" "${DROPOUT:-}" <<'EOF'
import re, sys
src, dst, train, val, save, seed, epochs, lr, dropout = sys.argv[1:10]
t = open(src, encoding="utf-8").read()
rep = {"train.train_path": f'"{train}"', "train.validation_path": f'"{val}"', "train.save_dir": f'"{save}"', "train.seed": seed}
if epochs:
    rep["train.num_epochs"] = epochs
if lr:
    rep["train.learning_rate"] = repr(float(lr))
if dropout:
    rep["NewsEncoderDecoderTransformer.dropout_rate"] = repr(float(dropout))
for k, v in rep.items():
    t, n = re.subn(rf"^{re.escape(k)}\s*=.*$", f"{k} = {v}", t, flags=re.M)
    assert n == 1, k
open(dst, "w", encoding="utf-8").write(t)
EOF
    provenance "$OUT" "c2_variant  $C2_VARIANT" "phase       select" "seed        $SEED" "lr          ${LR:-V1 gin}" "dropout     ${DROPOUT:-V1 gin}" "train       $TRAIN" "validation  $VAL" \
        "sid         $SID ($(sha256sum "$SID" | cut -c1-12))"
    STATUS=0
    cd "$YM/Transformer"
    echo "-- 학습 (로그 $OUT/train.log)"
    "$PYTHON" train_transformer.py --config "$OUT/transformer.gin" --sid-path "$SID" > "$OUT/train.log" 2>&1 || STATUS=$?
    [[ $STATUS -eq 0 ]] || { finish_provenance "$OUT" "$STATUS"; tail -30 "$OUT/train.log"; die "학습 실패"; }
    grep -E "vocab size" "$OUT/train.log" || true
    "$PYTHON" - "$OUT" "$C2_VARIANT" "$SEED" <<'EOF'
import json, sys, torch
out, v, seed = sys.argv[1:4]
ck = torch.load(f"{out}/checkpoint_best.pt", map_location="cpu", weights_only=False)
fin = torch.load(f"{out}/checkpoint_final.pt", map_location="cpu", weights_only=False)
s = {"c2_variant": v, "seed": int(seed), "best_epoch": int(ck["epoch"]), "last_epoch": int(fin["epoch"]),
     "validation_top1": float(ck["validation_top1_accuracy"]), "validation_loss": float(ck["validation_loss"])}
json.dump(s, open(f"{out}/val_summary.json", "w"), indent=2)
print(f"   Validation 앞 절반 Top-1 {s['validation_top1']:.4%} (best epoch {s['best_epoch']} / 마지막 {s['last_epoch']})")
EOF
    finish_provenance "$OUT" 0
    # 디스크 절약: 중간 epoch 체크포인트는 쓰지 않으므로 지운다 (best · final 은 남김). KEEP_EPOCH_CKPT=1 이면 남김
    if [[ "${KEEP_EPOCH_CKPT:-0}" != "1" && -f "$OUT/checkpoint_best.pt" && -f "$OUT/val_summary.json" ]]; then
        n_ck=$(find "$OUT" -maxdepth 1 -name "checkpoint_epoch_*.pt" | wc -l)
        find "$OUT" -maxdepth 1 -name "checkpoint_epoch_*.pt" -delete
        echo "   중간 epoch 체크포인트 ${n_ck}개 지움 (best · final 남김)"
    fi
    echo "== 완료 (Test 는 하지 않음): $OUT"
elif [[ "$PHASE" == "test" ]]; then
    CHOICE="${CHOICE_FILE:-$C2_ROOT/transformer/final_choice.txt}"
    KEY="${CHOICE_KEY:-$C2_VARIANT}"
    [[ -f "$CHOICE" ]] || die "$CHOICE 가 없습니다 (최종 선택을 먼저 정함)"
    [[ "$(head -1 "$CHOICE" | tr -d '[:space:]')" == "$(echo "$KEY" | tr -d '[:space:]')" ]] || die "최종 선택은 $(head -1 "$CHOICE") 입니다. 다른 설정($KEY)은 Test 하지 않습니다"
    [[ -f "$OUT/checkpoint_best.pt" && -f "$OUT/val_summary.json" ]] || die "$OUT 에 select 결과가 없습니다"
    [[ -e "$OUT/test_metrics.json" || -e "$OUT/test_candidate_scores.parquet" ]] && die "이미 Test 했습니다: $OUT (덮어쓰지 않음)"
    check_gpu
    STATUS=0
    cd "$YM/Transformer"
    echo "-- test 예측 (같은 gin, best checkpoint)"
    "$PYTHON" predict_sid.py --config "$OUT/transformer.gin" --checkpoint "$OUT/checkpoint_best.pt" \
        --test_path "$TEST" --output_path "$OUT/test_candidate_scores.parquet" > "$OUT/predict.log" 2>&1 || STATUS=$?
    [[ $STATUS -eq 0 ]] || { tail -30 "$OUT/predict.log"; die "예측 실패"; }
    echo "-- 지표"
    "$PYTHON" evaluate/metrics.py --prediction_path "$OUT/test_candidate_scores.parquet" \
        --output_path "$OUT/test_metrics.json" > "$OUT/metrics.log" 2>&1 || STATUS=$?
    [[ $STATUS -eq 0 ]] || { tail -30 "$OUT/metrics.log"; die "지표 계산 실패"; }
    date -u +"test_utc     %Y-%m-%dT%H:%M:%SZ  test $TEST" >> "$OUT/provenance.txt"
    cat "$OUT/test_metrics.json"; echo
    echo "== 완료: $OUT"
else
    die "PHASE 는 select 또는 test"
fi
