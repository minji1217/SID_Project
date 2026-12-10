#!/usr/bin/env bash
# TODO1 1단계 품질 테스트 (Train 기사 300개). 단계별로 실행한다. 돈이 드는 건 submit 뿐이다.
#
#   bash experiments/llm_entity_fill_v1/run_quality.sh prepare   # 요청 파일 + 입력 토큰 어림 (무료)
#   bash experiments/llm_entity_fill_v1/run_quality.sh submit    # Batch 로 보냄 (한 번만)
#   bash experiments/llm_entity_fill_v1/run_quality.sh fetch     # 끝날 때까지 기다렸다 받고 → 채점
#
# 환경변수: ANTHROPIC_API_KEY (필수, export 로만) · MODEL (기본 claude-haiku-5-5) · EFFORT
#           N_EXAMPLES (기본 5) · EXAMPLE_MODE (기본 per_article, p1 방식은 per_category) · INPUT_DIR · MAP · RAW_DIR · OUT · PYTHON
# 같은 seed 라 모델 · 예시 설정을 바꿔도 같은 300개 기사. 결과 폴더는 설정별로 따로 생김.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CODE="$REPO_ROOT/experiments/llm_entity_fill_v1"
INPUT="${INPUT_DIR:-$REPO_ROOT/data/output/fixedcluster_v1/exports/rqvae_inputs}"
MAP="${MAP:-$REPO_ROOT/data/output/fixedcluster_v1/model_inputs/entity_normalization_map.parquet}"
RAW="${RAW_DIR:-$REPO_ROOT/data/raw}"
MODEL="${MODEL:-claude-haiku-5-5}"
N_EXAMPLES="${N_EXAMPLES:-5}"
EXAMPLE_MODE="${EXAMPLE_MODE:-per_article}"
# 폴더 이름: p2 = 프롬프트 버전 (common.py PROMPT_VERSION 과 맞출 것) · ex5 = 기사마다 예시 5개 · ex5cat = 카테고리마다 같은 예시 5개
TAG="p2_ex${N_EXAMPLES}"; [ "$EXAMPLE_MODE" = per_category ] && TAG="${TAG}cat"
OUT="${OUT:-$REPO_ROOT/data/output/llm_entity_fill_v1/quality_${MODEL}_${TAG}}"
PYTHON="${PYTHON:-python}"
EFFORT="${EFFORT:-low}"
COMMON=(--input-dir "$INPUT" --map "$MAP" --raw-dir "$RAW")
cd "$CODE"

case "${1:-}" in
  prepare)
    "$PYTHON" make_requests.py --stage quality --n 300 --seed 42 --model "$MODEL" --effort "$EFFORT" \
      --n-examples "$N_EXAMPLES" --example-mode "$EXAMPLE_MODE" --out-dir "$OUT" "${COMMON[@]}"
    "$PYTHON" run_batch.py estimate --out-dir "$OUT"
    echo "PREPARE_DONE  다음: bash $0 submit" ;;
  submit)
    "$PYTHON" run_batch.py submit --out-dir "$OUT"
    echo "SUBMIT_DONE  다음: bash $0 fetch" ;;
  fetch)
    "$PYTHON" run_batch.py fetch --out-dir "$OUT" --wait
    "$PYTHON" eval_quality.py --out-dir "$OUT" "${COMMON[@]}"
    echo "QUALITY_DONE  보고서: $OUT/quality_report.md" ;;
  *)
    echo "사용법: bash $0 prepare | submit | fetch"; exit 1 ;;
esac
