#!/usr/bin/env bash
# 소프트 타깃 결과 점검 (λ = 0 재현 · ε = 0 대조 · 작은 λ · 원인 분석). test 는 어떤 PHASE 에서도 쓰지 않는다.
# 기존 코드 · 기존 결과(soft_target_v1 폴더 · 기준 실험 폴더)는 읽기만 한다. 새 결과는 모두 $DROOT 아래 새 폴더.
#
#   cd ~/minji/SID_tune
#   PHASE=sid                                   bash ~/minji/soft_target_diag_v1/run_diag.sh  # 번호 순서 점검 (CPU 몇 분)
#   PHASE=init  SEED=42                         bash …/run_diag.sh   # 초기 가중치 · 학습 전 Validation 재현 (GPU 몇 분)
#   PHASE=run   LAMBDA=0 EPS=0.1 SEED=42        bash …/run_diag.sh   # 학습 + Validation (약 50분). λ 0 · ε 0 · 작은 λ
#   PHASE=config RUN_NAME=eps0.1_lam0_seed42    bash …/run_diag.sh   # 그 실험의 gin · 데이터가 기준과 같은지
#   PHASE=logs   RUN_NAME=eps0.1_lam0_seed42    bash …/run_diag.sh   # epoch 별 값을 기준 train.log 와 비교
#   PHASE=valpred NAME=base SEED=42             bash …/run_diag.sh   # 기준 best 로 Validation 예측 (test 아님)
#   PHASE=valpred NAME=soft RUN=<소프트 실험 폴더> bash …/run_diag.sh  # 소프트 best 로 Validation 예측
#   PHASE=valbias                               bash …/run_diag.sh   # valpred 결과 전부로 C3 · C2 빈도 쏠림 비교
#   PHASE=grad NAME=init|base|soft [RUN=…] SEED=42 bash …/run_diag.sh  # 기울기 진단 (GPU 몇 분)
#
# 환경변수 (모두 기본값 있음)
#   C2_VARIANT a0p5_g1 · RQ_SEED 42 · SEED 42 · PRE · RQ · BASE_TF · YM_DIR · RQVAE_CODE · PYTHON (run_soft_target.sh 와 같음)
#   DROOT     data/output/soft_target_diag_v1   (점검 결과 · 새 학습 결과 · 새 q 표)
#   INPUT_DIR data/output/fixedcluster_v1/exports/rqvae_inputs · C2_DIR data/output/c2_fixed_v1/<변형>
#   BATCHES   기울기 진단 배치 수 (기본 50)
set -euo pipefail
die() { echo "멈춤: $*" >&2; exit 1; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOFT="$(cd "$HERE/../soft_target_v1" 2>/dev/null && pwd)" || die "soft_target_v1 폴더가 옆에 없습니다 ($HERE/../soft_target_v1)"

PHASE="${PHASE:?PHASE=sid · init · run · config · logs · valpred · valbias · grad}"
C2_VARIANT="${C2_VARIANT:-a0p5_g1}"; RQ_SEED="${RQ_SEED:-42}"; SEED="${SEED:-42}"
PYTHON="${PYTHON:-python}"
YM_REF="22028ba1e8762802d2c3c8dd56926f1d180f1961"
YM="$(realpath -m "${YM_DIR:-$HOME/minji/yeomin_code_${YM_REF:0:7}}")"
RQVAE_CODE="$(realpath -m "${RQVAE_CODE:-$HOME/minji/rqvae_uni_code_127ae7e/RQVAE}")"
PRE="$(realpath -m "${PRE:-data/output/fixedcluster_v1}")"
E="$PRE/experiments/c2fixed_${C2_VARIANT}_s${RQ_SEED}"
RQ="$(realpath -m "${RQ:-data/output/rqvae/c2fixed_${C2_VARIANT}_lu0.05_m0.5_s${RQ_SEED}/checkpoint_best_rec.pt}")"
BASE_TF="$(realpath -m "${BASE_TF:-data/output/c2_fixed_v1/transformer}")"
DROOT="$(realpath -m "${DROOT:-data/output/soft_target_diag_v1}")"
INPUT_DIR="$(realpath -m "${INPUT_DIR:-data/output/fixedcluster_v1/exports/rqvae_inputs}")"
C2_DIR="$(realpath -m "${C2_DIR:-data/output/c2_fixed_v1/$C2_VARIANT}")"
TRAIN="$E/candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet"
VAL="$E/split/validation_sequences_1pos4neg_half.parquet"
SID="$E/post_rqvae/article_semantic_ids.parquet"
BASE="$BASE_TF/${C2_VARIANT}_seed${SEED}"
Q01="$DROOT/q_${C2_VARIANT}_eps0.1"
case "$DROOT" in */soft_target_v1|*/soft_target_v1/*) die "DROOT 가 기존 soft_target_v1 결과 폴더입니다. 새 폴더를 쓰세요";; esac

for f in "$TRAIN" "$VAL" "$SID"; do [[ -f "$f" ]] || die "없음: $f (~/minji/SID_tune 에서 실행했는지 확인)"; done
need_ym() {
    [[ -d "$YM/Transformer" ]] || die "여민 코드가 없습니다: $YM"
    [[ "$(git -C "$YM" rev-parse HEAD)" == "$YM_REF" ]] || die "$YM 가 $YM_REF 가 아닙니다"
    [[ -z "$(git -C "$YM" status --porcelain -- Transformer)" ]] || die "$YM/Transformer 에 수정된 파일이 있습니다"
}
GPU_OK() { [[ "${ALLOW_CPU:-0}" == "1" ]] || "$PYTHON" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || die "GPU 를 못 찾았습니다"; }
new_file() { [[ -e "$1" ]] && die "이미 있습니다 (덮어쓰지 않음): $1"; mkdir -p "$(dirname "$1")"; }
soft_env() { env C2_VARIANT="$C2_VARIANT" RQ_SEED="$RQ_SEED" PRE="$PRE" RQ="$RQ" BASE_TF="$BASE_TF" ROOT="$DROOT" \
             YM_DIR="$YM" RQVAE_CODE="$RQVAE_CODE" PYTHON="$PYTHON" "$@"; }
ensure_q() {   # $1 = ε. 없으면 새로 만든다 (기존 soft_target_v1 의 q 폴더는 건드리지 않음)
    [[ -f "$DROOT/q_${C2_VARIANT}_eps$1/meta.json" ]] || soft_env PHASE=precompute EPS="$1" bash "$SOFT/run_soft_target.sh"
}
make_gin() {   # $1 = 원본 gin, $2 = 새 gin, $3 = save_dir, $4 = num_epochs (빈칸이면 그대로)
    "$PYTHON" - "$@" <<'EOF'
import re, sys
src, dst, save, epochs = sys.argv[1:5]
t = open(src, encoding="utf-8").read()
rep = {"train.save_dir": f'"{save}"'}
if epochs:
    rep["train.num_epochs"] = epochs
for k, v in rep.items():
    t, n = re.subn(rf"^{re.escape(k)}\s*=.*$", f"{k} = {v}", t, flags=re.M)
    assert n == 1, k
open(dst, "w", encoding="utf-8").write(t)
EOF
}
run_dir() {    # RUN (폴더) 또는 RUN_NAME (eps<ε>_lam<λ>_seed<s>) → 소프트 실험 폴더
    if [[ -n "${RUN:-}" ]]; then realpath -m "$RUN"; else echo "$DROOT/${C2_VARIANT}_${RUN_NAME:?RUN 또는 RUN_NAME 을 주세요}"; fi
}

case "$PHASE" in
sid)
    ensure_q 0.1
    OUTJ="$DROOT/checks/sid_order_${C2_VARIANT}.json"; new_file "$OUTJ"
    "$PYTHON" "$HERE/sid_order_check.py" --rq "$RQ" --variant "$C2_VARIANT" --exp "$E" --input-dir "$INPUT_DIR" \
        --c2-dir "$C2_DIR" --q-dir "$Q01" --rqvae-code "$RQVAE_CODE" --out "$OUTJ"
    ;;
init)
    need_ym; GPU_OK; ensure_q 0.1
    [[ -f "$BASE/transformer.gin" && -f "$BASE/train.log" ]] || die "기준 실험 폴더가 없습니다: $BASE"
    D="$DROOT/init_seed${SEED}"; [[ -e "$D" ]] && die "$D 가 이미 있습니다 (덮어쓰지 않음)"
    mkdir -p "$D/yeomin" "$D/soft"
    make_gin "$BASE/transformer.gin" "$D/yeomin/transformer.gin" "$D/yeomin" 0
    make_gin "$BASE/transformer.gin" "$D/soft/transformer.gin" "$D/soft" 0
    cd "$YM/Transformer"
    echo "-- 여민 학습 코드 epoch 0 (초기 가중치 저장 + 학습 전 Validation)"
    "$PYTHON" train_transformer.py --config "$D/yeomin/transformer.gin" --sid-path "$SID" > "$D/yeomin/train.log" 2>&1 \
        || { tail -20 "$D/yeomin/train.log"; die "실패"; }
    echo "-- 소프트 학습 코드 λ = 0, epoch 0"
    "$PYTHON" "$SOFT/train_soft.py" --ym . --config "$D/soft/transformer.gin" --sid-path "$SID" --soft-dir "$Q01" --lam 0 \
        > "$D/soft/train.log" 2>&1 || { tail -20 "$D/soft/train.log"; die "실패"; }
    cd - > /dev/null
    "$PYTHON" "$HERE/repro_check.py" init --ym-out "$D/yeomin" --soft-out "$D/soft" --base "$BASE" --out "$D/init_check.json"
    ;;
run)
    LAMBDA="${LAMBDA:?LAMBDA 를 주세요 (예: 0 · 0.001 · 0.01 · 0.05 · 0.1)}"; EPS="${EPS:-0.1}"
    ensure_q "$EPS"
    soft_env PHASE=select LAMBDA="$LAMBDA" EPS="$EPS" SEED="$SEED" bash "$SOFT/run_soft_target.sh"
    ;;
config)
    R="$(run_dir)"; OUTJ="$R/check_config.json"; new_file "$OUTJ"
    "$PYTHON" "$HERE/repro_check.py" config --base "$BASE" --run "$R" --out "$OUTJ"
    ;;
logs)
    R="$(run_dir)"; OUTJ="$R/check_logs_vs_base.json"; new_file "$OUTJ"
    "$PYTHON" "$HERE/repro_check.py" logs --base "$BASE" --run "$R" --tol "${TOL:-0.3}" --out "$OUTJ"
    ;;
valpred)
    need_ym; GPU_OK
    NAME="${NAME:?NAME 을 주세요 (base · soft 등)}"
    if [[ "$NAME" == base* && -z "${RUN:-}" ]]; then SRC="$BASE"; else SRC="$(run_dir)"; fi
    [[ -f "$SRC/checkpoint_best.pt" && -f "$SRC/transformer.gin" ]] || die "$SRC 에 checkpoint_best.pt · transformer.gin 이 없습니다"
    P="$DROOT/valpred/${NAME}_seed${SEED}.parquet"; new_file "$P"
    echo "$SRC" > "${P%.parquet}.source.txt"
    cd "$YM/Transformer"
    echo "-- Validation 앞 절반 예측 (여민 predict_sid.py, test 아님): $SRC → $P"
    "$PYTHON" predict_sid.py --config "$SRC/transformer.gin" --checkpoint "$SRC/checkpoint_best.pt" \
        --test_path "$VAL" --output_path "$P" > "${P%.parquet}.log" 2>&1 || { tail -20 "${P%.parquet}.log"; die "예측 실패"; }
    echo "== 완료: $P"
    ;;
valbias)
    shopt -s nullglob
    ARGS=()
    for p in "$DROOT"/valpred/*.parquet; do
        n="$(basename "${p%.parquet}")"; ARGS+=(--pred "$n=$p")
        s="$(head -1 "${p%.parquet}.source.txt")/val_summary.json"; [[ -f "$s" ]] && ARGS+=(--val-summary "$n=$s")
    done
    [[ ${#ARGS[@]} -gt 0 ]] || die "$DROOT/valpred 에 예측이 없습니다 (PHASE=valpred 먼저)"
    OUTJ="$DROOT/checks/val_bias_$(date -u +%Y%m%dT%H%M%S).json"; new_file "$OUTJ"
    "$PYTHON" "$HERE/val_bias.py" --exp "$E" --val "$VAL" "${ARGS[@]}" --out "$OUTJ"
    ;;
grad)
    need_ym; GPU_OK; ensure_q "${EPS:-0.1}"
    NAME="${NAME:?NAME 을 주세요 (init · base · soft)}"
    CK=(); GIN="$BASE/transformer.gin"
    if [[ "$NAME" == base* ]]; then CK=(--checkpoint "$BASE/checkpoint_best.pt")
    elif [[ "$NAME" != init* ]]; then R="$(run_dir)"; CK=(--checkpoint "$R/checkpoint_best.pt"); GIN="$R/transformer.gin"; fi
    OUTJ="$DROOT/checks/grad_${NAME}_seed${SEED}_eps${EPS:-0.1}.json"; new_file "$OUTJ"
    cd "$YM/Transformer"
    "$PYTHON" "$HERE/grad_diag.py" --ym . --config "$GIN" --sid-path "$SID" --soft-dir "$DROOT/q_${C2_VARIANT}_eps${EPS:-0.1}" \
        "${CK[@]}" --batches "${BATCHES:-50}" --out "$OUTJ"
    ;;
*)
    die "PHASE 는 sid · init · run · config · logs · valpred · valbias · grad"
    ;;
esac
