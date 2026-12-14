#!/usr/bin/env bash
# 소프트 타깃 보조 로스 실험 (교수님 PMD/RMD 제안, A 방식). 기준: C2 고정 a0p5_g1 · 원래 NER · 튜닝 전 (test Top-1 28.87%).
# 기존 코드 · 기존 결과는 고치지 않는다. 결과는 모두 $ROOT (기본 data/output/soft_target_v1) 아래 새 폴더.
#
#   cd ~/minji/SID_tune
#   PHASE=precompute                bash ~/minji/soft_target_v1/run_soft_target.sh   # q 표 (CPU 몇 분)
#   PHASE=select LAMBDA=0.3 SEED=42 bash ~/minji/soft_target_v1/run_soft_target.sh   # 학습 + Validation (약 1시간)
#   PHASE=test   EPS=0.1 LAMBDA=0.3 SEED=42 bash …/run_soft_target.sh   # 최종 (λ, ε) 만 test (한 번만)
#   test 는 final_choice_soft_<변형>.txt (choose_lambda.py choose-eps 가 씀) 에 적힌 "eps<ε>_lam<λ>" 만 허용
#
# 환경변수 (모두 기본값 있음)
#   C2_VARIANT a0p5_g1 · RQ_SEED 42 · EPS 0.1 · SEED 42 (42 / 123 / 2026)
#   PRE      data/output/fixedcluster_v1            (후보 실험 폴더: $PRE/experiments/c2fixed_<변형>_s<RQ_SEED>)
#   RQ       data/output/rqvae/c2fixed_<변형>_lu0.05_m0.5_s<RQ_SEED>/checkpoint_best_rec.pt
#   BASE_TF  data/output/c2_fixed_v1/transformer     (기준 실험. 같은 seed 의 transformer.gin 을 그대로 복사해 씀)
#   ROOT     data/output/soft_target_v1
#   YM_DIR   ~/minji/yeomin_code_22028ba (22028ba, 수정 없음 확인) · RQVAE_CODE ~/minji/rqvae_uni_code_127ae7e/RQVAE
#   PYTHON   python · NUM_EPOCHS (스모크용, 폴더 끝에 _ep<값>) · KEEP_EPOCH_CKPT=1 이면 epoch 마다 checkpoint 도 저장 (기본: best · final 만)
set -euo pipefail
die() { echo "멈춤: $*" >&2; exit 1; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PHASE="${PHASE:?PHASE=precompute · select · test}"
C2_VARIANT="${C2_VARIANT:-a0p5_g1}"; RQ_SEED="${RQ_SEED:-42}"; EPS="${EPS:-0.1}"; SEED="${SEED:-42}"
PYTHON="${PYTHON:-python}"
YM_REF="22028ba1e8762802d2c3c8dd56926f1d180f1961"
YM="$(realpath -m "${YM_DIR:-$HOME/minji/yeomin_code_${YM_REF:0:7}}")"
RQVAE_CODE="$(realpath -m "${RQVAE_CODE:-$HOME/minji/rqvae_uni_code_127ae7e/RQVAE}")"
PRE="$(realpath -m "${PRE:-data/output/fixedcluster_v1}")"
E="$PRE/experiments/c2fixed_${C2_VARIANT}_s${RQ_SEED}"
RQ="$(realpath -m "${RQ:-data/output/rqvae/c2fixed_${C2_VARIANT}_lu0.05_m0.5_s${RQ_SEED}/checkpoint_best_rec.pt}")"
BASE_TF="$(realpath -m "${BASE_TF:-data/output/c2_fixed_v1/transformer}")"
ROOT="$(realpath -m "${ROOT:-data/output/soft_target_v1}")"
TAG="${C2_VARIANT}_eps${EPS}"
QDIR="$ROOT/q_${TAG}"
TRAIN="$E/candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet"
VAL="$E/split/validation_sequences_1pos4neg_half.parquet"
TEST="$E/split/test_sequences_1pos4neg.parquet"
SID="$E/post_rqvae/article_semantic_ids.parquet"

for f in "$TRAIN" "$VAL" "$TEST" "$SID"; do [[ -f "$f" ]] || die "없음: $f (~/minji/SID_tune 에서 실행했는지 확인)"; done
grep -q "CANDIDATES_CHECK_PASSED" "$E/compare_candidates.txt" 2>/dev/null || die "$E 의 후보 비교가 통과하지 않았습니다"
[[ -d "$YM/Transformer" ]] || die "여민 코드가 없습니다: $YM"
[[ "$(git -C "$YM" rev-parse HEAD)" == "$YM_REF" ]] || die "$YM 가 $YM_REF 가 아닙니다"
[[ -z "$(git -C "$YM" status --porcelain -- Transformer)" ]] || die "$YM/Transformer 에 수정된 파일이 있습니다"
code_sha() { sha256sum "$HERE"/soft_target.py "$HERE"/train_soft.py "$HERE"/precompute_soft_targets.py | sha256sum | cut -c1-12; }

if [[ "$PHASE" == "precompute" ]]; then
    [[ -e "$QDIR" ]] && die "$QDIR 가 이미 있습니다 (덮어쓰지 않음)"
    "$PYTHON" "$HERE/precompute_soft_targets.py" --rq "$RQ" --exp "$E" --variant "$C2_VARIANT" --eps "$EPS" \
        --out "$QDIR" --rqvae-code "$RQVAE_CODE"
    echo "code_sha $(code_sha)" > "$QDIR/provenance.txt"
    exit 0
fi

LAMBDA="${LAMBDA:?LAMBDA 를 주세요 (0.1 · 0.3 · 0.5)}"
SUFFIX=""; [[ -n "${NUM_EPOCHS:-}" ]] && SUFFIX="_ep${NUM_EPOCHS}"
OUT="$ROOT/${TAG}_lam${LAMBDA}_seed${SEED}${SUFFIX}"
GPU_OK() { [[ "${ALLOW_CPU:-0}" == "1" ]] || "$PYTHON" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || die "GPU 를 못 찾았습니다"; }

if [[ "$PHASE" == "select" ]]; then
    [[ -f "$QDIR/meta.json" ]] || die "q 표가 없습니다: $QDIR (PHASE=precompute 먼저)"
    BASE_GIN="$BASE_TF/${C2_VARIANT}_seed${SEED}/transformer.gin"
    [[ -f "$BASE_GIN" ]] || die "기준 실험 gin 이 없습니다: $BASE_GIN"
    [[ -e "$OUT" ]] && die "$OUT 가 이미 있습니다 (덮어쓰지 않음)"
    GPU_OK
    mkdir -p "$OUT"
    # 기준 실험 gin 그대로, 저장 폴더만 바꿈 (스모크면 epoch 수도). 경로 · seed 가 기대와 같은지 확인
    "$PYTHON" - "$BASE_GIN" "$OUT/transformer.gin" "$TRAIN" "$VAL" "$OUT" "$SEED" "${NUM_EPOCHS:-}" <<'EOF'
import re, sys
src, dst, train, val, save, seed, epochs = sys.argv[1:8]
t = open(src, encoding="utf-8").read()
def get(k):
    m = re.findall(rf"^{re.escape(k)}\s*=\s*(.*?)\s*(#.*)?$", t, flags=re.M)
    assert len(m) == 1, k
    return m[0][0].strip().strip('"')
assert get("train.train_path") == train, ("train_path 가 다름", get("train.train_path"), train)
assert get("train.validation_path") == val, ("validation_path 가 다름", get("train.validation_path"), val)
assert get("train.seed") == seed, ("seed 가 다름", get("train.seed"), seed)
rep = {"train.save_dir": f'"{save}"'}
if epochs:
    rep["train.num_epochs"] = epochs
for k, v in rep.items():
    t, n = re.subn(rf"^{re.escape(k)}\s*=.*$", f"{k} = {v}", t, flags=re.M)
    assert n == 1, k
open(dst, "w", encoding="utf-8").write(t)
EOF
    {
        echo "experiment  soft_target_v1 (PMD/RMD 보조 로스, A 방식)"
        echo "code_sha    $(code_sha) ($HERE)"
        echo "yeomin_code $YM_REF ($YM)"
        echo "lambda      $LAMBDA"; echo "eps         $EPS"; echo "seed        $SEED"; echo "q_dir       $QDIR"
        echo "base_gin    $BASE_GIN"; echo "train       $TRAIN"; echo "validation  $VAL"
        echo "sid         $SID ($(sha256sum "$SID" | cut -c1-12))"
        date -u +"started_utc %Y-%m-%dT%H:%M:%SZ"
    } > "$OUT/provenance.txt"
    STATUS=0
    KEEP=(); [[ "${KEEP_EPOCH_CKPT:-0}" == "1" ]] && KEEP=(--keep-epoch-ckpt)
    cd "$YM/Transformer"
    echo "-- 학습 (로그 $OUT/train.log)"
    "$PYTHON" "$HERE/train_soft.py" --ym . --config "$OUT/transformer.gin" --sid-path "$SID" \
        --soft-dir "$QDIR" --lam "$LAMBDA" "${KEEP[@]}" > "$OUT/train.log" 2>&1 || STATUS=$?
    date -u +"finished_utc %Y-%m-%dT%H:%M:%SZ (exit $STATUS)" >> "$OUT/provenance.txt"
    [[ $STATUS -eq 0 ]] || { tail -30 "$OUT/train.log"; die "학습 실패"; }
    "$PYTHON" - "$OUT" "$LAMBDA" "$EPS" "$SEED" <<'EOF'
import json, sys, torch
out, lam, eps, seed = sys.argv[1:5]
ck = torch.load(f"{out}/checkpoint_best.pt", map_location="cpu", weights_only=False)
fin = torch.load(f"{out}/checkpoint_final.pt", map_location="cpu", weights_only=False)
s = {"lam": float(lam), "eps": float(eps), "seed": int(seed), "best_epoch": int(ck["epoch"]), "last_epoch": int(fin["epoch"]),
     "validation_top1": float(ck["validation_top1_accuracy"]), "validation_loss": float(ck["validation_loss"])}
json.dump(s, open(f"{out}/val_summary.json", "w"), indent=2)
print(f"   Validation 앞 절반 Top-1 {s['validation_top1']:.4%} (best epoch {s['best_epoch']} / 마지막 {s['last_epoch']})")
EOF
    if [[ "${KEEP_EPOCH_CKPT:-0}" != "1" ]]; then
        find "$OUT" -maxdepth 1 -name "checkpoint_epoch_*.pt" -delete
    fi
    echo "== 완료 (test 는 하지 않음): $OUT"
elif [[ "$PHASE" == "test" ]]; then
    CHOICE="$ROOT/final_choice_soft_${C2_VARIANT}.txt"
    [[ -f "$CHOICE" ]] || die "$CHOICE 가 없습니다 (λ 와 ε 을 모두 고른 뒤: choose_lambda.py choose-eps)"
    [[ "$(head -1 "$CHOICE" | tr -d '[:space:]')" == "eps${EPS}_lam${LAMBDA}" ]] || die "최종 선택은 $(head -1 "$CHOICE") 입니다. ε $EPS · λ $LAMBDA 는 test 하지 않습니다"
    [[ -f "$OUT/checkpoint_best.pt" && -f "$OUT/val_summary.json" ]] || die "$OUT 에 select 결과가 없습니다"
    [[ -e "$OUT/test_metrics.json" || -e "$OUT/test_candidate_scores.parquet" ]] && die "이미 test 했습니다: $OUT"
    GPU_OK
    STATUS=0
    cd "$YM/Transformer"
    echo "-- test 예측 (여민 predict_sid.py 그대로, best checkpoint)"
    "$PYTHON" predict_sid.py --config "$OUT/transformer.gin" --checkpoint "$OUT/checkpoint_best.pt" \
        --test_path "$TEST" --output_path "$OUT/test_candidate_scores.parquet" > "$OUT/predict.log" 2>&1 || STATUS=$?
    [[ $STATUS -eq 0 ]] || { tail -30 "$OUT/predict.log"; die "예측 실패"; }
    "$PYTHON" evaluate/metrics.py --prediction_path "$OUT/test_candidate_scores.parquet" \
        --output_path "$OUT/test_metrics.json" > "$OUT/metrics.log" 2>&1 || STATUS=$?
    [[ $STATUS -eq 0 ]] || { tail -30 "$OUT/metrics.log"; die "지표 계산 실패"; }
    date -u +"test_utc     %Y-%m-%dT%H:%M:%SZ  test $TEST" >> "$OUT/provenance.txt"
    cat "$OUT/test_metrics.json"; echo
    echo "== 완료: $OUT"
else
    die "PHASE 는 precompute · select · test"
fi
