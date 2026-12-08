#!/usr/bin/env bash
# 탐색 실험 1단계: C2 고정 RQ-VAE 를 바꾼 uniq 손실 / 묶음 배치로 학습한다.
# c2_fixed_center_v1/run_c2fixed_rqvae.sh 와 같은 순서 · 같은 검사 · 같은 gin 이고, 아래만 다르다 (기존 파일은 고치지 않음).
#
#   cd ~/minji/SID_Project
#   C2_VARIANT=a0p5_g1 UNIQ_MODE=free UNIQ_LAMBDA=0.05 UNIQ_MARGIN=0.1 UNIQ_START=1 UNIQ_RAMP=20 \
#     bash experiments/c2_fixed_uniq_v1/run_c2uniq_rqvae.sh > ~/minji/c2uniq_rq.log 2>&1
#
# 환경변수 (그 밖의 것은 run_c2fixed_rqvae.sh 와 같음)
#   UNIQ_MODE    free (빈 칸으로 보내기, 기본) | code (두 번째 코드로, 몰림 생김) | code_batch | cos (기존 식)
#   UNIQ_START   free: 켜는 에폭 (기본 1) · UNIQ_RAMP: 0 → 1 로 늘리는 에폭 수 (기본 20). 늦게 켜면 best_rec checkpoint 가 켜기 전 에폭일 수 있음
#   UNIQ_LAMBDA  uniq 가중치, 기본 0.05 (gin 과 같은 값)
#   UNIQ_MARGIN  code: m (기본 0.1) / cos: 코사인 기준 (기본 0.5)
#   UNIQ_CB_GRAD 1 이면 code 모드에서 코드북에도 기울기 (기본 0: Encoder 만)
#   GROUPS_PER_BATCH 0 = 기존 무작위 배치 (기본). 8 이면 C2 묶음 8개 × 32개씩 모아 뽑기 (비교용)
#   OUT_DIR      기본 <repo>/data/output/rqvae/c2uniq_<변형>_<모드>_l<가중치>_m<m>_g<묶음>_s<SEED>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE="$(cd "$HERE/../c2_fixed_center_v1" && pwd)"
UNI_TOOLS="$(cd "$CODE/../rqvae_uni_fixedcluster_v1" && pwd)"
REPO_ROOT="$(cd "$CODE/../.." && pwd)"
C2_VARIANT="${C2_VARIANT:?C2_VARIANT 를 주세요 (a0p5_g0p5 | a0p5_g1 | a1_g0p5 | a1_g1)}"
SEED="${SEED:-42}"
INPUT="$(realpath -m "${INPUT_DIR:-$REPO_ROOT/data/output/fixedcluster_v1/exports/rqvae_inputs}")"
C2_ROOT="$(realpath -m "${C2_ROOT:-$REPO_ROOT/data/output/c2_fixed_v1}")"
C2_DIR="$C2_ROOT/$C2_VARIANT"
UNI_REF="${UNI_REF:-127ae7e}"
UNI_DIR="$(realpath -m "${UNI_DIR:-$HOME/minji/rqvae_uni_code_$UNI_REF}")"
PYTHON="${PYTHON:-python}"
SUFFIX=""; [[ "${SMOKE:-0}" == "1" ]] && SUFFIX="_smoke"
UNIQ_MODE="${UNIQ_MODE:-free}"
UNIQ_START="${UNIQ_START:-1}"
UNIQ_RAMP="${UNIQ_RAMP:-20}"
UNIQ_LAMBDA="${UNIQ_LAMBDA:-0.05}"
if [[ "$UNIQ_MODE" != "cos" ]]; then UNIQ_MARGIN="${UNIQ_MARGIN:-0.1}"; else UNIQ_MARGIN="${UNIQ_MARGIN:-0.5}"; fi
GPB="${GROUPS_PER_BATCH:-0}"
TAG="${UNIQ_MODE}_l${UNIQ_LAMBDA}_m${UNIQ_MARGIN}_g${GPB}"
[[ "$UNIQ_MODE" == "free" ]] && TAG="${TAG}_st${UNIQ_START}r${UNIQ_RAMP}"
[[ "${UNIQ_CB_GRAD:-0}" == "1" ]] && TAG="${TAG}_cbgrad"
OUT="$(realpath -m "${OUT_DIR:-$REPO_ROOT/data/output/rqvae/c2uniq_${C2_VARIANT}_${TAG}_s${SEED}${SUFFIX}}")"
export PYTHONUNBUFFERED=1

A_CKPT="${A_CKPT:-$HOME/minji/checkpoint_best_rec.pt}"
A_SHA_PREFIX="dcb276f8"
if [[ "${SMOKE:-0}" != "1" ]]; then
    [[ -z "${GIN_EXTRA:-}" ]] || { echo "멈춤: 본 학습에서는 GIN_EXTRA 를 쓸 수 없습니다 (H · R 과 같은 설정이어야 함)"; exit 1; }
    [[ -f "$A_CKPT" ]] || { echo "멈춤: V1 RQ-VAE checkpoint 가 없습니다: $A_CKPT (A_CKPT 로 경로 지정)"; exit 1; }
    A_SHA="$(sha256sum "$A_CKPT" | cut -c1-64)"
    [[ "$A_SHA" == "$A_SHA_PREFIX"* ]] || { echo "멈춤: $A_CKPT 의 sha256 이 $A_SHA_PREFIX… 가 아닙니다 ($A_SHA)"; exit 1; }
fi

echo "== 0. 설정"
echo "   repo    $REPO_ROOT ($(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$REPO_ROOT" rev-parse --short HEAD))"
echo "   input   $INPUT"
echo "   c2      $C2_DIR"
echo "   code    $UNI_DIR (uniqueness-loss-experiment @ $UNI_REF)"
echo "   out     $OUT"
echo "   seed    $SEED   smoke ${SMOKE:-0}"

echo "== 1. 입력 확인"
for f in article_master.parquet validation_article_master.parquet article_embeddings.npy event_master.parquet manifest.json; do
    [[ -f "$INPUT/$f" ]] || { echo "없음: $INPUT/$f"; exit 1; }
done
for f in article_c2.parquet new_article_c2.parquet c2_centers.npy category_k.parquet summary.json new_article_c2_summary.json; do
    [[ -f "$C2_DIR/$f" ]] || { echo "없음: $C2_DIR/$f  (1단계 build_c2.py, 1b assign_new_articles.py 먼저)"; exit 1; }
done
"$PYTHON" - "$INPUT" "$C2_DIR" <<'EOF'
import json, sys
import numpy as np, pandas as pd
d, c = sys.argv[1], sys.argv[2]
man = json.load(open(f"{d}/manifest.json", encoding="utf-8"))
assert man["validation"]["event_entity"]["status"] == "PASS", "manifest 검사 실패"
tr = pd.read_parquet(f"{d}/article_master.parquet")
va = pd.read_parquet(f"{d}/validation_article_master.parquet")
emb = np.load(f"{d}/article_embeddings.npy", mmap_mode="r")
tc = pd.read_parquet(f"{c}/article_c2.parquet")
vc = pd.read_parquet(f"{c}/new_article_c2.parquet")
cen = np.load(f"{c}/c2_centers.npy")
ck = pd.read_parquet(f"{c}/category_k.parquet")
print(f"   train 기사 {len(tr):,} · validation-only {len(va):,} · 임베딩 {emb.shape} · C2 중심 {cen.shape}")
assert cen.shape == (128, emb.shape[1]) and np.isfinite(cen).all()
assert set(tc.article_id) == set(tr.article_id) and len(tc) == len(tr), "Train C2 가 article_master 와 다름"
assert set(vc.article_id) == set(va.article_id) and len(vc) == len(va), "새 기사 C2 가 validation_article_master 와 다름"
assert tc.c2.between(0, 127).all() and vc.c2.between(0, 127).all()
assert int(ck.k_c.sum()) == 128
assert not set(tr.article_id) & set(va.article_id)
own = np.empty(128, dtype=int)
for r in ck.itertuples():
    own[r.c2_start:r.c2_end + 1] = r.model_category_id
assert (own[tc.c2.to_numpy()] == tc.model_category_id.to_numpy()).all(), "Train C2 번호대 위반"
m = vc.model_category_id.to_numpy() != 0
assert (own[vc.c2.to_numpy()[m]] == vc.model_category_id.to_numpy()[m]).all(), "새 기사 C2 번호대 위반 (UNK 제외)"
print(f"   C2: Train 쓴 코드 {tc.c2.nunique()} · 새 기사 쓴 코드 {vc.c2.nunique()} · 새 기사 UNK {int((~m).sum())}")
if (len(tr), len(va)) != (10419, 2741):
    print("   주의: 기대값(10,419 / 2,741)과 다릅니다.")
EOF

[[ -e "$OUT" ]] && { echo "$OUT 가 이미 있습니다 (덮어쓰지 않음)"; exit 1; }

echo "== 2. 학습 코드 (uniqueness-loss-experiment @ $UNI_REF)"
git -C "$REPO_ROOT" fetch -q origin uniqueness-loss-experiment || true
WANT="$(git -C "$REPO_ROOT" rev-parse "$UNI_REF^{commit}")"
if [[ -d "$UNI_DIR" ]]; then
    HAVE="$(git -C "$UNI_DIR" rev-parse HEAD)"
    [[ "$HAVE" == "$WANT" ]] || { echo "$UNI_DIR 가 $HAVE 입니다 ($WANT 이어야 함)"; exit 1; }
    [[ -z "$(git -C "$UNI_DIR" status --porcelain -- RQVAE)" ]] || { echo "$UNI_DIR/RQVAE 에 수정된 파일이 있습니다"; exit 1; }
else
    git -C "$REPO_ROOT" worktree add --detach "$UNI_DIR" "$WANT"
fi
echo "   $(git -C "$UNI_DIR" log -1 --format='%h %ad %s' --date=short)"

if [[ "${ALLOW_CPU:-0}" != "1" ]]; then
    "$PYTHON" -c "import torch, sys; ok = torch.cuda.is_available(); print('   cuda', ok, torch.__version__); sys.exit(0 if ok else 1)" \
        || { echo "GPU 를 못 찾았습니다 (CUDA_VISIBLE_DEVICES 확인)"; exit 1; }
fi

echo "== 3. gin (UNI 그대로 + 입력/저장 경로/seed)"
mkdir -p "$OUT"
EXTRA=()
if [[ "${SMOKE:-0}" == "1" ]]; then
    EXTRA=(--extra train.epochs=1 train.eval_every_epochs=1 train.early_stopping=False train.save_model_every_epochs=1000)
    [[ "${ALLOW_CPU:-0}" == "1" ]] && EXTRA+=(train.amp=False)
fi
[[ -n "${GIN_EXTRA:-}" ]] && { [[ ${#EXTRA[@]} -eq 0 ]] && EXTRA=(--extra); read -r -a _ge <<< "$GIN_EXTRA"; EXTRA+=("${_ge[@]}"); }
"$PYTHON" "$UNI_TOOLS/make_gin.py" --src "$UNI_DIR/RQVAE/configs/rqvae_ebnerd_wd001_uni.gin" \
    --out "$OUT/rqvae_c2fixed.gin" --dataset_folder "$INPUT" --save_dir "$OUT" --seed "$SEED" "${EXTRA[@]}"

{
    echo "repo            $(git -C "$REPO_ROOT" rev-parse HEAD) ($(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD))"
    echo "train_code      $WANT (uniqueness-loss-experiment, 고치지 않음)"
    echo "input_dir       $INPUT"
    echo "c2_dir          $C2_DIR"
    echo "seed            $SEED"
    echo "model           C2 고정: z = Encoder(e5 - C2 중심[c2]), Q3 만 학습, x_hat = 중심 + Decoder(q3)"
    echo "uniq            mode $UNIQ_MODE · lambda $UNIQ_LAMBDA · margin $UNIQ_MARGIN · cb_grad ${UNIQ_CB_GRAD:-0} · groups $GPB · start $UNIQ_START · ramp $UNIQ_RAMP (탐색 실험)"
    date -u +"started_utc     %Y-%m-%dT%H:%M:%SZ"
} > "$OUT/provenance.txt"
(cd "$INPUT" && sha256sum article_master.parquet validation_article_master.parquet article_embeddings.npy event_master.parquet) > "$OUT/inputs.sha256"
(cd "$C2_DIR" && sha256sum article_c2.parquet new_article_c2.parquet c2_centers.npy category_k.parquet) >> "$OUT/inputs.sha256"
cp "$INPUT/manifest.json" "$OUT/inputs_manifest.json"
cp "$CODE/c2fixed_rqvae.py" "$HERE/c2uniq_rqvae.py" "$HERE/train_c2uniq.py" "$OUT/"

if [[ "${SMOKE:-0}" != "1" ]]; then
    echo "== 3-1. V1 RQ-VAE(A) checkpoint 의 gin_config 와 비교 (필수)"
    "$PYTHON" "$UNI_TOOLS/check_against_a.py" "$A_CKPT" "$OUT/rqvae_c2fixed.gin" "$UNI_DIR/RQVAE" | tee "$OUT/check_against_a.txt" \
        || { echo "A 와 설정이 다릅니다. 학습하지 않고 멈춥니다."; exit 1; }
    echo "a_checkpoint    $A_CKPT ($A_SHA)" >> "$OUT/provenance.txt"
fi

echo "== 4. 학습 (로그: $OUT/train.log · 진행 중 표: python $UNI_TOOLS/parse_log.py $OUT)"
cd "$UNI_DIR/RQVAE"
STATUS=0
"$PYTHON" "$OUT/train_c2uniq.py" "$OUT/rqvae_c2fixed.gin" --c2-dir "$C2_DIR" --code-dir "$OUT" --uniq-dir "$OUT" \
    --uniq-mode "$UNIQ_MODE" --uniq-lambda "$UNIQ_LAMBDA" --uniq-margin "$UNIQ_MARGIN" --groups-per-batch "$GPB" --uniq-start-epoch "$UNIQ_START" --uniq-ramp-epochs "$UNIQ_RAMP" $([[ "${UNIQ_CB_GRAD:-0}" == "1" ]] && echo --uniq-cb-grad) > "$OUT/train.log" 2>&1 || STATUS=$?
grep -q "^\[C2FIXED\] Q3 K-means 입력" "$OUT/train.log" || { echo "Q3 초기화 로그가 없습니다"; [[ $STATUS -ne 0 ]] || STATUS=1; }
date -u +"finished_utc    %Y-%m-%dT%H:%M:%SZ (exit $STATUS)" >> "$OUT/provenance.txt"

echo "== 5. 지표 CSV"
"$PYTHON" "$UNI_TOOLS/parse_log.py" "$OUT" || true
if [[ $STATUS -ne 0 ]]; then echo "학습 실패 (exit $STATUS). 마지막 로그:"; tail -30 "$OUT/train.log"; exit $STATUS; fi
grep -E "^\[(C2FIXED|C2UNIQ)\]" "$OUT/train.log"
ls -la "$OUT" | grep -E "checkpoint|gin|log|json" || true
echo "SID 생성에 쓸 checkpoint: $OUT/checkpoint_best_rec.pt"
echo "== DONE"
