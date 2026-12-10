#!/usr/bin/env bash
# TODO2 (12/10 랩미팅): RQ-VAE 까지 공개 TIGER 코드로 SID → 우리 1pos4neg 규칙으로 후보 → 공개 TIGER(우리 V1 설정) seed 3개
#
#   cd ~/minji/SID_tune
#   CUDA_VISIBLE_DEVICES=0 nohup bash experiments/tiger_rqvae_v1/run_tiger_rqvae.sh > ~/minji/tigerrq_chain.log 2>&1 &
#
# 단계 (끝난 단계는 건너뛴다. 끝나지 않은 폴더가 있으면 멈춘다. 지우거나 덮어쓰는 것 없음)
#   1. RQ-VAE 학습   공개 RQ-VAE 구조 + 우리 V1 설정  → data/output/rqvae/tigerrq_s<SEED>/
#   2. SID          best_rec checkpoint 로 Train · Validation 전용 기사 SID → data/output/tiger_rqvae_v1/sid_s<SEED>/
#   3. 후보          C2 고정 때와 같은 스크립트 · 규칙 · seed (run_c2fixed_candidates.sh) → $PRE/experiments/tigerrq_s<SEED>/
#   4. TIGER        공개 TIGER 모델, 우리 Transformer V1 설정 (7_tiger_reference.sh CFG=v1), seed 42 · 123 · 2026
#                   → $V2/tiger/tigerrq_s<SEED>_seed<모델 seed>_v1cfg/
#
# 환경변수
#   SEED      RQ-VAE seed, 기본 42 (다른 실험처럼 SID 는 seed 42 RQ-VAE 하나로 만든다)
#   A_CKPT    V1 RQ-VAE checkpoint (설정 비교용), 기본 ~/minji/checkpoint_best_rec.pt (sha256 dcb276f8…)
#   STOP_AFTER  1 · 2 · 3 이면 그 단계까지만
#   PRE_DIR · V2_DIR · YM_DIR · PYTHON 은 v2_yeomin_rerun/common.sh 와 같음
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../v2_yeomin_rerun/common.sh"      # REPO_ROOT · PRE · INPUT · V2 · PYTHON · die · check_gpu

SEED="${SEED:-42}"
A_CKPT="${A_CKPT:-$HOME/minji/checkpoint_best_rec.pt}"
STOP_AFTER="${STOP_AFTER:-4}"
RQ="$REPO_ROOT/data/output/rqvae/tigerrq_s${SEED}"
SIDDIR="$REPO_ROOT/data/output/tiger_rqvae_v1/sid_s${SEED}"
EXP="tigerrq_s${SEED}"
E="$PRE/experiments/$EXP"
export PYTHONPATH="$HERE/../uni_tiger_reference_v1/reference${PYTHONPATH:+:$PYTHONPATH}"   # 공개 data/schemas.py

now() { TZ=Asia/Seoul date +"%m/%d %H:%M KST"; }
say() { echo "[$(now)] $*"; }

say "== TODO2 공개 TIGER RQ-VAE 체인 · RQ-VAE seed $SEED"
say "   repo $(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$REPO_ROOT" rev-parse --short HEAD) · 입력 $INPUT"
for f in article_master.parquet validation_article_master.parquet article_embeddings.npy; do
    [[ -f "$INPUT/$f" ]] || die "입력 없음: $INPUT/$f"
done
check_gpu

# ---- 1. RQ-VAE
if [[ -f "$RQ/train_summary.json" && -f "$RQ/checkpoint_best_rec.pt" ]]; then
    say "1. RQ-VAE 이미 끝남: $RQ"
else
    [[ -e "$RQ" ]] && die "$RQ 가 있는데 끝나지 않았습니다 (확인 후 이름을 바꾸세요. 지우지 않음)"
    [[ -f "$A_CKPT" ]] || die "V1 RQ-VAE checkpoint 가 없습니다: $A_CKPT"
    A_SHA="$(sha256sum "$A_CKPT" | cut -c1-64)"
    [[ "$A_SHA" == dcb276f8* ]] || die "$A_CKPT 의 sha256 이 dcb276f8… 가 아닙니다 ($A_SHA)"
    say "1. RQ-VAE 학습 → $RQ (로그 $RQ/train.log)"
    mkdir -p "$RQ"
    {
        echo "repo        $(git -C "$REPO_ROOT" rev-parse HEAD)"
        echo "public_code EdoardoBotta/RQ-VAE-Recommender@957d32b (experiments/tiger_rqvae_v1/reference, 바이트 동일)"
        echo "settings    V1 RQ-VAE gin_config ($A_CKPT, $A_SHA) 와 같음, 고유성 손실 없음"
        echo "input       $INPUT"
        echo "seed        $SEED"
        date -u +"started_utc %Y-%m-%dT%H:%M:%SZ"
    } > "$RQ/provenance.txt"
    (cd "$INPUT" && sha256sum article_master.parquet validation_article_master.parquet article_embeddings.npy) > "$RQ/inputs.sha256"
    cp "$HERE/tiger_rqvae.py" "$RQ/"
    "$PYTHON" "$HERE/tiger_rqvae.py" train --input-dir "$INPUT" --out-dir "$RQ/run" --a-ckpt "$A_CKPT" --seed "$SEED" \
        > "$RQ/train.log" 2>&1 || { tail -30 "$RQ/train.log"; die "RQ-VAE 학습 실패"; }
    mv "$RQ"/run/* "$RQ"/ && rmdir "$RQ/run"
    date -u +"finished_utc %Y-%m-%dT%H:%M:%SZ" >> "$RQ/provenance.txt"
    grep -E "^\[설정\]|^\[KMeans\]|^\[EarlyStopping\]|^\[완료\]" "$RQ/train.log"
fi
[[ "$STOP_AFTER" == "1" ]] && { say "1단계까지만"; exit 0; }

# ---- 2. SID
if [[ -f "$SIDDIR/sid_metrics.json" ]]; then
    say "2. SID 이미 있음: $SIDDIR"
else
    [[ -e "$SIDDIR" ]] && die "$SIDDIR 가 있는데 끝나지 않았습니다"
    say "2. SID → $SIDDIR"
    "$PYTHON" "$HERE/tiger_rqvae.py" sid --input-dir "$INPUT" --checkpoint "$RQ/checkpoint_best_rec.pt" --out-dir "$SIDDIR" \
        > "$RQ/sid.log" 2>&1 || { tail -30 "$RQ/sid.log"; die "SID 만들기 실패"; }
    cp "$RQ/sid.log" "$SIDDIR/"
fi
"$PYTHON" - "$SIDDIR/sid_metrics.json" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"   checkpoint epoch {m['checkpoint_epoch']} · numpy 대조 다른 기사 {m['numpy_mismatch']}")
for k in ("train", "validation_only"):
    s = m[k]
    print(f"   {k}: 기사 {s['기사']:,} · 코드 {s['c1 종류']}/{s['c2 종류']}/{s['c3 종류']} · 충돌률 {s['충돌률']:.1%} · "
          f"c4 최대 {s['c4 최댓값']} · c1 카테고리 순도 {s['c1 카테고리 순도']:.1%}")
EOF
[[ "$STOP_AFTER" == "2" ]] && { say "2단계까지만"; exit 0; }

# ---- 3. 후보 (C2 고정과 같은 스크립트)
if [[ -f "$E/split/test_sequences_1pos4neg.parquet" && -f "$E/compare_candidates.txt" ]]; then
    say "3. 후보 이미 있음: $E"
else
    [[ -e "$E" ]] && die "$E 가 있는데 끝나지 않았습니다"
    say "3. 후보 → $E (로그 ~/minji/tigerrq_cand_s${SEED}.log)"
    C2_VARIANT=tigerrq SEED="$SEED" SID_PATH="$SIDDIR/article_semantic_ids.parquet" EXP="$EXP" \
        bash "$REPO_ROOT/experiments/c2_fixed_center_v1/run_c2fixed_candidates.sh" > "$HOME/minji/tigerrq_cand_s${SEED}.log" 2>&1 \
        || { tail -30 "$HOME/minji/tigerrq_cand_s${SEED}.log"; die "후보 만들기 실패"; }
fi
"$PYTHON" -c "
import pandas as pd
for n in ('split/validation_sequences_1pos4neg_half', 'split/test_sequences_1pos4neg'):
    print(f'   {n.split(\"/\")[1]}: {len(pd.read_parquet(\"$E/\" + n + \".parquet\")):,}행')
"
[[ "$STOP_AFTER" == "3" ]] && { say "3단계까지만"; exit 0; }

# ---- 4. TIGER (우리 V1 설정) seed 3개
declare -a RESULT=()
for s in 42 123 2026; do
    out="$V2/tiger/${EXP}_seed${s}_v1cfg"; log="$HOME/minji/tigerrq_tiger_s${s}.log"
    if [[ -f "$out/test_metrics.json" ]]; then RESULT+=("이미 끝남  seed $s"); continue; fi
    say "4. TIGER seed $s → $out (로그 $log)"
    if RUN="$EXP" SEED="$s" CFG=v1 bash "$REPO_ROOT/experiments/v2_yeomin_rerun/7_tiger_reference.sh" > "$log" 2>&1; then
        RESULT+=("성공  seed $s")
    else
        RESULT+=("실패  seed $s (로그 $log)"); tail -5 "$log"
    fi
done
printf '   %s\n' "${RESULT[@]}"
"$PYTHON" - "$V2/tiger" "$EXP" <<'EOF'
import json, sys
from pathlib import Path
root, exp = Path(sys.argv[1]), sys.argv[2]
vals = []
for s in (42, 123, 2026):
    p = root / f"{exp}_seed{s}_v1cfg" / "test_metrics.json"
    if p.exists():
        m = json.load(open(p))
        vals.append(m["top1_accuracy"])
        print(f"   seed {s}: Top-1 {m['top1_accuracy']:.4f} · AUC {m['auc']:.4f} · MRR {m['mrr']:.4f} · nDCG@5 {m['ndcg@5']:.4f}")
nums = [v for v in vals if isinstance(v, (int, float))]
if nums:
    import statistics as st
    print(f"   Top-1 평균 {st.mean(nums):.4f}" + (f" ± {st.stdev(nums):.4f}" if len(nums) > 1 else ""))
EOF
say "== 끝"
echo "TIGERRQ_CHAIN_DONE"
