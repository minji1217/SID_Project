#!/usr/bin/env bash
# hard-negative 방향 소프트 타깃 (교수님 제안: 정답과 비슷한 코드를 높이지 말고 낮추기). 기준: C2 고정 a0p5_g1 · 튜닝 전.
# q 표만 새로 만들고, 학습 · Validation 은 soft_target_v1/run_soft_target.sh (PHASE=select) 를 그대로 부른다.
# 기존 코드 · 기존 결과는 고치지 않는다. 결과는 모두 $ROOT (기본 data/output/hardneg_soft_v1/<방식>) 아래 새 폴더.
#
#   cd ~/minji/SID_tune
#   PHASE=precompute MODE=flip                bash <코드 폴더>/experiments/hardneg_soft_v1/run_hardneg.sh   # q 표 (CPU 몇 분)
#   PHASE=select     MODE=flip LAMBDA=0.1 SEED=42 bash …/run_hardneg.sh                                     # 학습 + Validation
#   MODE=far 도 같다 (가까운 코드 비율 NEAR_FRAC, 기본 0.1)
#   test 는 아직 하지 않는다 (Validation 결과를 보고 정한 뒤 따로).
#
# 환경변수: MODE (flip · far, 필수) · NEAR_FRAC 0.1 · EPS 0.1 · C2_VARIANT a0p5_g1 · RQ_SEED 42 · SEED 42 · LAMBDA
#           PRE · RQ · RQVAE_CODE · PYTHON · ROOT 는 run_soft_target.sh 와 같은 기본값
set -euo pipefail
die() { echo "멈춤: $*" >&2; exit 1; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOFT="$HERE/../soft_target_v1"

PHASE="${PHASE:?PHASE=precompute · select}"
MODE="${MODE:?MODE=flip · far}"
[[ "$MODE" == "flip" || "$MODE" == "far" ]] || die "MODE 는 flip 또는 far: $MODE"
C2_VARIANT="${C2_VARIANT:-a0p5_g1}"; RQ_SEED="${RQ_SEED:-42}"; EPS="${EPS:-0.1}"; NEAR_FRAC="${NEAR_FRAC:-0.1}"
PYTHON="${PYTHON:-python}"
PRE="$(realpath -m "${PRE:-data/output/fixedcluster_v1}")"
E="$PRE/experiments/c2fixed_${C2_VARIANT}_s${RQ_SEED}"
RQ="$(realpath -m "${RQ:-data/output/rqvae/c2fixed_${C2_VARIANT}_lu0.05_m0.5_s${RQ_SEED}/checkpoint_best_rec.pt}")"
RQVAE_CODE="$(realpath -m "${RQVAE_CODE:-$HOME/minji/rqvae_uni_code_127ae7e/RQVAE}")"
if [[ "$MODE" == "far" ]]; then DEFAULT_ROOT="data/output/hardneg_soft_v1/far_n${NEAR_FRAC}"; else DEFAULT_ROOT="data/output/hardneg_soft_v1/flip"; fi
ROOT="$(realpath -m "${ROOT:-$DEFAULT_ROOT}")"
QDIR="$ROOT/q_${C2_VARIANT}_eps${EPS}"     # run_soft_target.sh 가 찾는 위치와 같음
[[ -f "$SOFT/run_soft_target.sh" ]] || die "soft_target_v1 코드가 같은 코드 폴더에 없습니다: $SOFT"

case "$PHASE" in
precompute)
    [[ -e "$QDIR" ]] && die "$QDIR 가 이미 있습니다 (덮어쓰지 않음)"
    "$PYTHON" "$HERE/precompute_hardneg_q.py" --mode "$MODE" --near-frac "$NEAR_FRAC" --rq "$RQ" --exp "$E" \
        --variant "$C2_VARIANT" --eps "$EPS" --out "$QDIR" --rqvae-code "$RQVAE_CODE"
    {
        echo "experiment hardneg_soft_v1 mode=$MODE near_frac=$NEAR_FRAC eps=$EPS"
        echo "code_sha   $(sha256sum "$HERE"/hardneg_q.py "$HERE"/precompute_hardneg_q.py "$SOFT"/soft_target.py "$SOFT"/precompute_soft_targets.py | sha256sum | cut -c1-12)"
    } > "$QDIR/provenance.txt"
    ;;
select)
    [[ -f "$QDIR/meta.json" ]] || die "q 표가 없습니다: $QDIR (PHASE=precompute MODE=$MODE 먼저)"
    "$PYTHON" - "$QDIR/meta.json" "$MODE" "$EPS" <<'EOF' || die "q 표의 방식 · ε 이 다릅니다: $QDIR"
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
assert m.get("experiment") == "hardneg_soft_v1" and m.get("mode") == sys.argv[2] and float(m["eps"]) == float(sys.argv[3])
EOF
    PHASE=select ROOT="$ROOT" EPS="$EPS" C2_VARIANT="$C2_VARIANT" RQ_SEED="$RQ_SEED" PRE="$PRE" RQ="$RQ" \
        RQVAE_CODE="$RQVAE_CODE" PYTHON="$PYTHON" bash "$SOFT/run_soft_target.sh"
    ;;
*)
    die "PHASE 는 precompute 또는 select (test 는 Validation 결과를 보고 따로 정함): $PHASE"
    ;;
esac
