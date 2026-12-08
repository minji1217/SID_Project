#!/usr/bin/env bash
# 3단계: 학습된 C2 고정 RQ-VAE(best_rec)로 기사 SID (c1, c2, c3, c4) 만들기 + numpy 로 다시 계산해 대조
#
#   cd ~/minji/SID_Project
#   C2_VARIANT=a1_g0p5 bash experiments/c2_fixed_center_v1/run_c2fixed_sid.sh > ~/minji/c2fixed_sid_a1_g0p5.log 2>&1
#
# 환경변수
#   C2_VARIANT  a0p5_g0p5 | a0p5_g1 | a1_g0p5 | a1_g1   (필수)
#   SEED        RQ-VAE seed, 기본 42 (H · R 처럼 seed 42 모델의 SID 를 쓴다)
#   RQ_DIR      기본 <repo>/data/output/rqvae/c2fixed_<변형>_lu0.05_m0.5_s<SEED>   (2단계 결과)
#   OUT_DIR     기본 <C2_ROOT>/sid/<변형>_s<SEED>   (이미 있으면 멈춤)
#   INPUT_DIR · C2_ROOT · UNI_DIR · PYTHON  2단계와 같음
#   SMOKE=1     스모크 RQ-VAE 결과(_smoke)로, OUT 끝에 _smoke
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$CODE/../.." && pwd)"
C2_VARIANT="${C2_VARIANT:?C2_VARIANT 를 주세요}"
SEED="${SEED:-42}"
SUFFIX=""; [[ "${SMOKE:-0}" == "1" ]] && SUFFIX="_smoke"
INPUT="$(realpath -m "${INPUT_DIR:-$REPO_ROOT/data/output/fixedcluster_v1/exports/rqvae_inputs}")"
C2_ROOT="$(realpath -m "${C2_ROOT:-$REPO_ROOT/data/output/c2_fixed_v1}")"
C2_DIR="$C2_ROOT/$C2_VARIANT"
RQ="$(realpath -m "${RQ_DIR:-$REPO_ROOT/data/output/rqvae/c2fixed_${C2_VARIANT}_lu0.05_m0.5_s${SEED}${SUFFIX}}")"
CKPT="$RQ/checkpoint_best_rec.pt"
OUT="$(realpath -m "${OUT_DIR:-$C2_ROOT/sid/${C2_VARIANT}_s${SEED}${SUFFIX}}")"
UNI_DIR="$(realpath -m "${UNI_DIR:-$HOME/minji/rqvae_uni_code_127ae7e}")"
PYTHON="${PYTHON:-python}"
export PYTHONUNBUFFERED=1

echo "== 3단계 SID: C2 $C2_VARIANT · checkpoint $CKPT → $OUT"
[[ -f "$CKPT" ]] || { echo "없음: $CKPT (2단계 run_c2fixed_rqvae.sh 먼저)"; exit 1; }
[[ -f "$RQ/c2fixed_check.json" ]] || { echo "없음: $RQ/c2fixed_check.json (2단계가 끝까지 안 됨)"; exit 1; }
"$PYTHON" -c "import json,sys; sys.exit(0 if json.load(open('$RQ/c2fixed_check.json'))['ok'] else 1)" \
    || { echo "2단계 checkpoint 확인이 실패한 결과입니다"; exit 1; }
[[ -d "$UNI_DIR/RQVAE" ]] || { echo "없음: $UNI_DIR/RQVAE"; exit 1; }
[[ -e "$OUT" ]] && { echo "$OUT 가 이미 있습니다 (덮어쓰지 않음)"; exit 1; }

cd "$UNI_DIR/RQVAE"
"$PYTHON" "$CODE/gen_sid_c2fixed.py" --checkpoint "$CKPT" --input-dir "$INPUT" --c2-dir "$C2_DIR" \
    --code-dir "$CODE" --out-dir "$OUT"
echo "== numpy 로 다시 계산해 대조"
"$PYTHON" "$CODE/tests/test_gen_sid.py" --sid-dir "$OUT" --checkpoint "$CKPT" --input-dir "$INPUT" --c2-dir "$C2_DIR" \
    | tee "$OUT/test_gen_sid.txt"
grep -q "ALL_GEN_SID_TESTS_PASSED" "$OUT/test_gen_sid.txt" || { echo "SID 대조 실패"; exit 1; }
echo "SID 파일: $OUT/article_semantic_ids.parquet"
echo "== DONE"
