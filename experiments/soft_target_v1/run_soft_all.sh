#!/usr/bin/env bash
# select 9번 (seed 3개 × λ 3개) 을 차례로 돌리고, 끝나면 Validation 평균으로 λ 를 고른다. test 는 하지 않는다.
# ε 추가 실험: EPS=0.05 LAMS=<고른 λ> 처럼 λ 하나만 주면 select 3번만 하고 고르기는 건너뛴다 (ε 고르기는 choose-eps).
#
#   cd ~/minji/SID_tune
#   nohup bash ~/minji/soft_target_v1/run_soft_all.sh > ~/minji/soft_target_all.log 2>&1 &
#
# 이미 끝난 실행 (val_summary.json 있음) 은 건너뛴다. 하나라도 실패하면 거기서 멈춘다.
# 환경변수는 run_soft_target.sh 와 같음 (C2_VARIANT · EPS · ROOT · PYTHON …). LAMS · SEEDS 로 목록을 바꿀 수 있음.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
C2_VARIANT="${C2_VARIANT:-a0p5_g1}"; EPS="${EPS:-0.1}"
ROOT="$(realpath -m "${ROOT:-data/output/soft_target_v1}")"
LAMS="${LAMS:-0.1 0.3 0.5}"; SEEDS="${SEEDS:-42 123 2026}"
TAG="${C2_VARIANT}_eps${EPS}"
[[ -n "${NUM_EPOCHS:-}" ]] && { echo "멈춤: NUM_EPOCHS (스모크) 는 run_soft_target.sh 로 하나씩 돌리세요" >&2; exit 1; }

for SEED in $SEEDS; do
    for LAMBDA in $LAMS; do
        OUT="$ROOT/${TAG}_lam${LAMBDA}_seed${SEED}"
        if [[ -f "$OUT/val_summary.json" ]]; then
            echo "== 건너뜀 (이미 끝남): $OUT"; continue
        fi
        echo "== $(TZ=Asia/Seoul date +'%m-%d %H:%M KST') 시작: λ $LAMBDA · seed $SEED"
        PHASE=select LAMBDA="$LAMBDA" SEED="$SEED" C2_VARIANT="$C2_VARIANT" EPS="$EPS" ROOT="$ROOT" \
            bash "$HERE/run_soft_target.sh"
    done
done
read -r -a LAM_ARR <<< "$LAMS"
if [[ ${#LAM_ARR[@]} -eq 1 ]]; then
    echo "== $(TZ=Asia/Seoul date +'%m-%d %H:%M KST') 끝 (λ 하나라 λ 고르기 건너뜀). ε 고르기: choose_lambda.py choose-eps"
    exit 0
fi
echo "== $(TZ=Asia/Seoul date +'%m-%d %H:%M KST') 모두 끝. λ 고르기"
# shellcheck disable=SC2086
"${PYTHON:-python}" "$HERE/choose_lambda.py" choose --root "$ROOT" --tag "$TAG" --lams $LAMS --seeds $SEEDS
