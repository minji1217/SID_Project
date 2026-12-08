#!/usr/bin/env bash
# 본 학습 전 사전 확인 1~7 을 차례로 돌린다. 하나라도 실패하면 그 자리에서 멈춘다.
#
#   cd ~/minji/SID_Project
#   C2_VARIANT=a1_g0p5 CUDA_VISIBLE_DEVICES=0 nohup bash experiments/c2_fixed_center_v1/preflight_c2fixed.sh > ~/minji/c2fixed_preflight.log 2>&1 &
#
#   P1 기존 실제 설정과 대조 (check_settings_vs_final.py: V1 · H · R checkpoint gin vs 이번 gin, Transformer gin)
#   P2 C2 배분 (네 변형 모두): 합계 128, 카테고리별 1 ≤ k ≤ 사건 수, 독립 재계산과 같음, 중심 = 사건 가중 평균
#   P3 새 기사 (네 변형 모두): 사건 생성 · 갱신 · C2 상속, UNK 예외
#   P5 실제 데이터 1 epoch 스모크: loss · gradient · C2 중심 고정 · C3 학습 · checkpoint 저장 · 복원 → 스모크 SID + numpy 대조
#   P4 스모크 SID 로 후보 파일을 만들어 기존 H 와 비교 (같은 규칙 · seed, C123 동점 0, SID 무관한 부분 동일)
#   P6 데이터 누수
#   P7 구조 때문에 달라지는 gin 항목 (P1 결과로 확인: 없음)
#
# 결과: <C2_ROOT>/preflight/<변형>_<TAG>/ (단계별 로그, 스모크 RQ-VAE · SID). 이미 있으면 멈춤.
# 후보 파일(P4)은 $PRE/experiments/c2fixed_<변형>_preflight_<TAG>/ 에 생긴다 (기존 실험 폴더는 읽기만).
#
# 환경변수: C2_VARIANT (기본 a1_g0p5) · TAG (기본 UTC 시각) · INPUT_DIR · C2_ROOT · RAW_DIR · UNI_DIR · V2_DIR · PYTHON · A_CKPT
#           SKIP_P4=1  후보 비교를 건너뜀 (시간이 오래 걸릴 때. 이 경우 마지막 줄은 PREFLIGHT_PASSED_WITHOUT_P4)
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$CODE/../.." && pwd)"
C2_VARIANT="${C2_VARIANT:-a1_g0p5}"
TAG="${TAG:-$(date -u +%Y%m%d_%H%M)}"
INPUT="$(realpath -m "${INPUT_DIR:-$REPO_ROOT/data/output/fixedcluster_v1/exports/rqvae_inputs}")"
C2_ROOT="$(realpath -m "${C2_ROOT:-$REPO_ROOT/data/output/c2_fixed_v1}")"
RAW="$(realpath -m "${RAW_DIR:-$REPO_ROOT/data/raw}")"
UNI_DIR="$(realpath -m "${UNI_DIR:-$HOME/minji/rqvae_uni_code_127ae7e}")"
PYTHON="${PYTHON:-python}"
PF="$C2_ROOT/preflight/${C2_VARIANT}_${TAG}"
export PYTHONUNBUFFERED=1 INPUT_DIR="$INPUT" C2_ROOT UNI_DIR PYTHON

[[ -e "$PF" ]] && { echo "$PF 가 이미 있습니다 (덮어쓰지 않음)"; exit 1; }
mkdir -p "$PF"
echo "== 사전 확인 · C2 $C2_VARIANT · 로그 $PF"
echo "   repo $(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$REPO_ROOT" rev-parse --short HEAD)"

step() {   # $1 = 이름, $2 = 통과 표시 문자열, 나머지 = 명령
    local name="$1" mark="$2"; shift 2
    echo; echo "== $name"
    local st=0
    "$@" > "$PF/$name.log" 2>&1 || st=$?
    tail -n 40 "$PF/$name.log"
    if [[ $st -ne 0 ]] || ! grep -q "$mark" "$PF/$name.log"; then
        echo "멈춤: $name 실패 (exit $st, 로그 $PF/$name.log)"; echo "PREFLIGHT_FAILED $name" | tee "$PF/RESULT"; exit 1
    fi
}

step P1_settings "SETTINGS_MATCH_FINAL" "$PYTHON" "$CODE/check_settings_vs_final.py" --uni-dir "$UNI_DIR" \
    --v2-dir "$(realpath -m "${V2_DIR:-$REPO_ROOT/data/output/fixedcluster_v1/v2}")" \
    ${A_CKPT:+--v1-ckpt "$A_CKPT"}
step P2_alloc "ALLOC_C2_CHECK_PASSED" "$PYTHON" "$CODE/preflight/check_alloc_c2.py" --c2-root "$C2_ROOT" --input-dir "$INPUT"
step P3_new_articles "NEW_ARTICLE_CHECK_PASSED" "$PYTHON" "$CODE/preflight/check_new_articles.py" --c2-root "$C2_ROOT" --input-dir "$INPUT"

step P5a_smoke_train "== DONE" env SMOKE=1 C2_VARIANT="$C2_VARIANT" OUT_DIR="$PF/rq_smoke" bash "$CODE/run_c2fixed_rqvae.sh"
step P5b_smoke_verify "SMOKE_VERIFY_PASSED" bash -c "cd '$UNI_DIR/RQVAE' && '$PYTHON' '$CODE/preflight/smoke_verify.py' \
    --smoke-dir '$PF/rq_smoke' --input-dir '$INPUT' --c2-dir '$C2_ROOT/$C2_VARIANT' --code-dir '$CODE'"
step P5c_smoke_sid "ALL_GEN_SID_TESTS_PASSED" env C2_VARIANT="$C2_VARIANT" RQ_DIR="$PF/rq_smoke" OUT_DIR="$PF/sid_smoke" \
    bash "$CODE/run_c2fixed_sid.sh"

if [[ "${SKIP_P4:-0}" == "1" ]]; then
    echo; echo "== P4_candidates 건너뜀 (SKIP_P4=1)"
else
    step P4_candidates "CANDIDATES_CHECK_PASSED" env C2_VARIANT="$C2_VARIANT" \
        SID_PATH="$PF/sid_smoke/article_semantic_ids.parquet" EXP="c2fixed_${C2_VARIANT}_preflight_${TAG}" \
        bash "$CODE/run_c2fixed_candidates.sh"
fi

step P6_leakage "LEAKAGE_CHECK_PASSED" "$PYTHON" "$CODE/preflight/check_leakage.py" --c2-root "$C2_ROOT" --input-dir "$INPUT" --raw-dir "$RAW"

echo; echo "== P7 구조 때문에 달라지는 gin 항목"
{
    echo "RQ-VAE gin 41개 항목 중 구조 때문에 값이 바뀌는 항목: 없음 (P1 에서 V1 · H · R checkpoint 와 모두 같음 확인)"
    echo "구조 변경은 모두 코드 쪽: 모델 클래스(C2 중심 buffer, Q3 만), Dataset(기사별 c2), C3 초기화(Train 기사 z KMeans 512)"
    echo "같은 값이지만 뜻이 달라지는 항목: λcb · λcom 은 C3 단계에만 걸림, λuniq 는 (c1, c2, c3) 기준"
    echo "Transformer gin: V1 · History 50 그대로 (경로 · seed 만 바뀜)"
} | tee "$PF/P7_gin.log"

if [[ "${SKIP_P4:-0}" == "1" ]]; then echo "PREFLIGHT_PASSED_WITHOUT_P4" | tee "$PF/RESULT"; else echo "PREFLIGHT_ALL_PASSED" | tee "$PF/RESULT"; fi
