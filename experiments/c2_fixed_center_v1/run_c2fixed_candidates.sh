#!/usr/bin/env bash
# 4단계-1: C2 고정 SID 로 시퀀스 → 1pos4neg → 후보 순서 섞기 → Validation 앞 절반 / Test
# 기존 H · R 과 같은 스크립트 순서 · 같은 규칙 · 같은 seed (experiments/v2_yeomin_rerun/3_build_candidates.sh 와 같음)
#
#   cd ~/minji/SID_Project
#   C2_VARIANT=a1_g0p5 bash experiments/c2_fixed_center_v1/run_c2fixed_candidates.sh > ~/minji/c2fixed_cand_a1_g0p5.log 2>&1
#
# 환경변수
#   C2_VARIANT  (필수),  SEED  RQ-VAE seed 기본 42
#   SID_PATH    기본 <C2_ROOT>/sid/<변형>_s<SEED>/article_semantic_ids.parquet
#   EXP         기본 c2fixed_<변형>_s<SEED>  → 결과 $PRE/experiments/$EXP/ (이미 있으면 멈춤)
#   OLD_EXP     비교할 기존 실험, 기본 v2_h   (OLD_DIR 로 폴더를 직접 줄 수도 있음)
#   C2_ROOT 기본 <repo>/data/output/c2_fixed_v1,  PRE_DIR · YM_DIR · PYTHON 은 common.sh 와 같음
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../v2_yeomin_rerun/common.sh"   # PRE · YM · check_yeomin_code · provenance (CODE 는 v2_yeomin_rerun 폴더)

C2_VARIANT="${C2_VARIANT:?C2_VARIANT 를 주세요}"
SEED="${SEED:-42}"
C2_ROOT="$(realpath -m "${C2_ROOT:-$REPO_ROOT/data/output/c2_fixed_v1}")"
SID="$(realpath -m "${SID_PATH:-$C2_ROOT/sid/${C2_VARIANT}_s${SEED}/article_semantic_ids.parquet}")"
EXP="${EXP:-c2fixed_${C2_VARIANT}_s${SEED}}"
E="$PRE/experiments/$EXP"
OLD="$(realpath -m "${OLD_DIR:-$PRE/experiments/${OLD_EXP:-v2_h}}")"   # OLD_DIR: 다른 전처리 폴더의 실험과 비교할 때
export SID_OUTPUT_DIR="$PRE"

echo "== 4-1 시퀀스·1pos4neg·섞기·split: C2 $C2_VARIANT · SID $SID → $E"
check_yeomin_code
[[ -f "$SID" ]] || die "SID 파일 없음: $SID (3단계 run_c2fixed_sid.sh 먼저)"
[[ -e "$E" ]] && die "$E 가 이미 있습니다 (덮어쓰지 않음)"
[[ -d "$OLD" ]] || die "비교할 기존 실험 폴더가 없습니다: $OLD"
cd "$REPO_ROOT"

"$PYTHON" -m src.main post-rqvae --experiment "$EXP" --sid-path "$SID"
provenance "$E" "c2_variant  $C2_VARIANT" "sid         $SID ($(sha256sum "$SID" | cut -c1-12))"

"$PYTHON" -m src.build_1pos4neg_sequences --out-dir "$E/candidate_1pos4neg" \
    --path "$E/post_rqvae/train_sequences.parquet" --path "$E/post_rqvae/validation_sequences.parquet" \
    --report "$E/candidate_1pos4neg/report.json"

"$PYTHON" -m src.shuffle_candidate_order --input-dir "$E/candidate_1pos4neg" \
    --output-dir "$E/candidate_1pos4neg_shuffled" --report "$E/candidate_1pos4neg_shuffled/report.json"

(cd "$YM/Transformer" && "$PYTHON" split_validation.py --input_dir "$E/candidate_1pos4neg_shuffled" --output_dir "$E/split")

"$PYTHON" "$CODE/check_candidates.py" \
    "$E/candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet" \
    "$E/split/validation_sequences_1pos4neg_half.parquet" \
    "$E/split/test_sequences_1pos4neg.parquet" | tee "$E/check_candidates.txt"

echo "== 기존 실험($(basename "$OLD"))과 비교"
STATUS=0
"$PYTHON" "$HERE/preflight/compare_candidates.py" --new "$E" --old "$OLD" | tee "$E/compare_candidates.txt" || true
grep -q "CANDIDATES_CHECK_PASSED" "$E/compare_candidates.txt" || STATUS=1
finish_provenance "$E" "$STATUS"
[[ $STATUS -eq 0 ]] || die "후보 비교 실패 ($E/compare_candidates.txt)"
echo "== 완료: $E"
