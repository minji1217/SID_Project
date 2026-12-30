#!/usr/bin/env bash
# 품질 테스트 기사 300개를 덴마크어 NER(DaCy 4종류 모델)로 다시 뽑아 원래 NER · LLM 과 비교한다. 돈 안 듦.
#
#   bash experiments/ner_audit_v1/run_dacy4.sh setup     # DaCy 전용 가상환경 + 모델 설치 (한 번만, 디스크 약 8GB)
#   bash experiments/ner_audit_v1/run_dacy4.sh extract   # 300개 개체 뽑기 (CPU)
#   bash experiments/ner_audit_v1/run_dacy4.sh compare   # 비교 → <QUALITY>/dacy4/dacy4_report.md
#
# 환경변수: DACY_ENV (기본 ~/dacy4_env) · QUALITY (LLM 품질 테스트 폴더) · INPUT_DIR · MAP · RAW_DIR · PYTHON
# 프로젝트 환경은 건드리지 않는다. 결과는 덮어쓰지 않는다.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CODE="$REPO_ROOT/experiments/ner_audit_v1"
DACY_ENV="${DACY_ENV:-$HOME/dacy4_env}"
QUALITY="${QUALITY:-$REPO_ROOT/data/output/llm_entity_fill_v1/quality_claude-haiku-5-5_p2_ex5}"
INPUT="${INPUT_DIR:-$REPO_ROOT/data/output/fixedcluster_v1/exports/rqvae_inputs}"
MAP="${MAP:-$REPO_ROOT/data/output/fixedcluster_v1/model_inputs/entity_normalization_map.parquet}"
RAW="${RAW_DIR:-$REPO_ROOT/data/raw}"
PYTHON="${PYTHON:-python}"
OUT="$QUALITY/dacy4"
WHL_URL="https://huggingface.co/chcaa/da_dacy_large_trf/resolve/main/da_dacy_large_trf-any-py3-none-any.whl"
# 받은 파일 이름에 버전이 없어서 설치 도구가 거부한다 → 버전(0.2.0)을 넣은 이름으로 저장
WHL="$DACY_ENV/wheels/da_dacy_large_trf-0.2.0-py3-none-any.whl"

case "${1:-}" in
  setup)
    if ! command -v uv >/dev/null 2>&1; then "$PYTHON" -m pip install --user uv; export PATH="$HOME/.local/bin:$PATH"; fi
    [ -d "$DACY_ENV" ] || uv venv -p 3.11 "$DACY_ENV"
    mkdir -p "$DACY_ENV/wheels"
    [ -s "$WHL" ] || curl -L --fail -o "$WHL" "$WHL_URL"
    VIRTUAL_ENV="$DACY_ENV" uv pip install "spacy>=3.5.2,<3.6" "spacy-transformers>=1.2.3,<1.3" \
      "spacy-experimental>=0.6.2,<0.7" "numpy<2" polars "$WHL"
    env -u PYTHONPATH "$DACY_ENV/bin/python" -c "import spacy; n=spacy.load('da_dacy_large_trf', exclude=['coref','span_resolver','span_cleaner','entity_linker']); print('labels', n.get_pipe('ner').labels)"
    echo "SETUP_DONE  다음: bash $0 extract" ;;
  extract)
    env -u PYTHONPATH "$DACY_ENV/bin/python" "$CODE/dacy4_extract.py" --quality-dir "$QUALITY" --raw-dir "$RAW" --out-dir "$OUT"
    echo "EXTRACT_DONE  다음: bash $0 compare" ;;
  compare)
    "$PYTHON" "$CODE/dacy4_compare.py" --quality-dir "$QUALITY" --dacy-dir "$OUT" \
      --input-dir "$INPUT" --map "$MAP" --raw-dir "$RAW"
    echo "COMPARE_DONE  보고서: $OUT/dacy4_report.md" ;;
  *)
    echo "사용법: bash $0 {setup|extract|compare}"; exit 1 ;;
esac
