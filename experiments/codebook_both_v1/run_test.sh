#!/usr/bin/env bash
# 고른 실험 하나만 Test 한다 (seed 42 · 123 · 2026). choose.py --write 가 만든 final_choice.txt 가 있어야 한다.
# 기준 모델은 저장된 Test 예측을 읽기만 한다. 두 모델 모두 w = 1 과 w = 0.25 에서 비교한다.
#
#   cd ~/minji/SID_tune
#   bash <코드 폴더>/experiments/codebook_both_v1/run_test.sh
#
# 결과: $ROOT/test/<mode>_seed<SEED>.parquet · test_report.json. 끝난 seed 의 예측은 다시 만들지 않는다.
set -euo pipefail
die() { echo "멈춤: $*" >&2; exit 1; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
C2_VARIANT="${C2_VARIANT:-a0p5_g1}"; RQ_SEED="${RQ_SEED:-42}"; PYTHON="${PYTHON:-python}"
YM_REF="22028ba1e8762802d2c3c8dd56926f1d180f1961"
YM="$(realpath -m "${YM_DIR:-$HOME/minji/yeomin_code_${YM_REF:0:7}}")"
E="$(realpath -m "${PRE:-data/output/fixedcluster_v1}")/experiments/c2fixed_${C2_VARIANT}_s${RQ_SEED}"
BASE_TF="$(realpath -m "${BASE_TF:-data/output/c2_fixed_v1/transformer}")"
VEC_ROOT="$(realpath -m "${VEC_ROOT:-data/output/codebook_vector_v1}")"
ROOT="$(realpath -m "${ROOT:-data/output/codebook_both_v1}")"
TEST="$E/split/test_sequences_1pos4neg.parquet"

CHOICE="$ROOT/final_choice.txt"
[[ -f "$CHOICE" ]] || die "$CHOICE 가 없습니다 (choose.py --write 로 하나를 먼저 정함)"
MODE="$(head -1 "$CHOICE" | tr -d '[:space:]')"
case "$MODE" in init|freeze) SRC="$VEC_ROOT";; both) SRC="$ROOT";; *) die "final_choice.txt 의 값이 이상함: $MODE";; esac
[[ -e "$ROOT/test/test_report.json" ]] && die "이미 Test 했습니다: $ROOT/test/test_report.json (덮어쓰지 않음)"
[[ -f "$TEST" ]] || die "없음: $TEST (~/minji/SID_tune 에서 실행했는지 확인)"
[[ "$(git -C "$YM" rev-parse HEAD)" == "$YM_REF" ]] || die "$YM 가 $YM_REF 가 아닙니다"
[[ -z "$(git -C "$YM" status --porcelain -- Transformer)" ]] || die "$YM/Transformer 에 수정된 파일이 있습니다"
for S in 42 123 2026; do
    M="$SRC/${C2_VARIANT}_${MODE}_seed$S"
    for f in "$M/checkpoint_best.pt" "$M/transformer.gin" "$BASE_TF/${C2_VARIANT}_seed$S/test_candidate_scores.parquet"; do [[ -f "$f" ]] || die "없음: $f"; done
done
[[ "${ALLOW_CPU:-0}" == "1" ]] || "$PYTHON" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || die "GPU 를 못 찾았습니다"

mkdir -p "$ROOT/test"
for S in 42 123 2026; do
    M="$SRC/${C2_VARIANT}_${MODE}_seed$S"; P="$ROOT/test/${MODE}_seed$S.parquet"
    [[ -f "$P" ]] && { echo "-- 이미 있음, 그대로 씀: $P"; continue; }
    echo "-- Test 예측: $MODE seed $S"
    (cd "$YM/Transformer" && "$PYTHON" predict_sid.py --config "$M/transformer.gin" --checkpoint "$M/checkpoint_best.pt" \
        --test_path "$TEST" --output_path "$ROOT/test/.part_$S.parquet") > "$ROOT/test/${MODE}_seed$S.log" 2>&1 \
        || { tail -20 "$ROOT/test/${MODE}_seed$S.log"; die "예측 실패"; }
    mv "$ROOT/test/.part_$S.parquet" "$P"
done
"$PYTHON" "$HERE/report_test.py" --exp "$E" --base "$BASE_TF/${C2_VARIANT}_seed{seed}/test_candidate_scores.parquet" \
    --model "$MODE=$ROOT/test/${MODE}_seed{seed}.parquet" --out "$ROOT/test/test_report.json" 2>&1 | tee "$ROOT/test/test_report.txt"
