#!/usr/bin/env bash
# 여섯 모델 (기준 · 실험 1 · 실험 2 · TIGER · NAML · NRMS) 에 GRUT 식 인기도를 똑같이 더해 비교한다. 학습 없음, 기존 파일은 읽기만.
#   PHASE=check   bash run.sh     필요한 파일이 있는지만 본다 (아무것도 만들지 않음)
#   PHASE=tiger   bash run.sh     TIGER 의 Validation 점수만 뽑는다 (GPU 권장)
#   PHASE=compare bash run.sh     비교표를 만든다 (CPU 만 씀)
#   PHASE=all     bash run.sh     check → tiger → compare (기본)
#   TIGER = RQ-VAE 부터 공개 코드로 만든 순수 TIGER (후보 파일이 따로라 문제 수가 조금 다름)
#   MODELS="기준,실험 1"           일부 모델만 (쉼표로 나눔). TIGER 를 빼면 tiger 단계도 건너뛴다
# 결과: data/output/popularity_compare_v1/ (이미 있으면 덮어쓰지 않고 멈춤)
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"; PHASE="${PHASE:-all}"
ROOT="${ROOT:-$HOME/minji/SID_tune}"
EXPS="${EXPS:-$ROOT/data/output/fixedcluster_v1/experiments}"
RAW="${RAW:-$ROOT/data/raw}"
OUT="${OUT:-$ROOT/data/output/popularity_compare_v1/result_pure_tiger}"
TDIR="$ROOT/data/output/fixedcluster_v1/v2/tiger/tigerrq_s42_seed{seed}_v1cfg"
TVAL="$ROOT/data/output/popularity_compare_v1/tiger_pure_val/seed{seed}.parquet"
IFS=',' read -r -a M <<< "${MODELS:-기준,실험 1,실험 2,TIGER,NAML,NRMS}"
ARGS=(--root "$ROOT" --exps "$EXPS" --raw "$RAW" --out "$OUT" --models "${M[@]}")
[[ "$PHASE" =~ ^(check|tiger|compare|all)$ ]] || { echo "PHASE 는 check, tiger, compare, all"; exit 1; }
USE_TIGER=0; for m in "${M[@]}"; do [[ "$m" == "TIGER" ]] && USE_TIGER=1; done

need_tiger() { local s; for s in 42 123 2026; do [[ -f "${TVAL/\{seed\}/$s}" ]] || return 0; done; return 1; }
check() {
    local bad=0 s f others=()
    for m in "${M[@]}"; do [[ "$m" == "TIGER" ]] || others+=("$m"); done
    if (( ${#others[@]} )); then "$PYTHON" "$HERE/compare_popularity.py" "${ARGS[@]:0:8}" --models "${others[@]}" --check || bad=1; fi
    if (( USE_TIGER )); then
        local fs=(test_candidate_scores.parquet) d
        if need_tiger; then fs+=(checkpoint_best.pt run_summary.json); fi          # Validation 점수를 아직 안 뽑았을 때만 모델 파일이 필요
        for s in 42 123 2026; do for f in "${fs[@]}"; do
            [[ -f "${TDIR/\{seed\}/$s}/$f" ]] || { echo "  없음: ${TDIR/\{seed\}/$s}/$f"; bad=1; }
        done; done
        for d in validation_sequences_1pos4neg_half test_sequences_1pos4neg; do
            [[ -f "$EXPS/tigerrq_s42/split/$d.parquet" ]] || { echo "  없음: $EXPS/tigerrq_s42/split/$d.parquet"; bad=1; }
        done
        if need_tiger; then echo "TIGER Validation 점수: 아직 없음 (tiger 단계에서 만듦)"; else echo "TIGER Validation 점수: 있음"; fi
    fi
    (( bad == 0 )) && echo "CHECK_OK" || { echo "없는 파일이 있어 멈춤"; return 1; }
}
START=$SECONDS
check
if (( USE_TIGER )) && [[ "$PHASE" == "tiger" || "$PHASE" == "all" ]]; then
    "$PYTHON" "$HERE/tiger_val_scores.py" --run-dir "$TDIR" --val "$EXPS/tigerrq_s42/split/validation_sequences_1pos4neg_half.parquet" --out "$TVAL"
fi
if [[ "$PHASE" == "compare" || "$PHASE" == "all" ]]; then "$PYTHON" "$HERE/compare_popularity.py" "${ARGS[@]}"; fi
echo "걸린 시간 $(( (SECONDS - START) / 60 ))분 $(( (SECONDS - START) % 60 ))초"
