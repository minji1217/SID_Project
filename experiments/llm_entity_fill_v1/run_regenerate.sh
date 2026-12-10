#!/usr/bin/env bash
# TODO1 3단계: LLM 개체를 넣은 원문으로 전처리부터 다시 → C2 → 새 기사 C2 → RQ-VAE → SID → 후보 → Transformer → Test.
# 설정은 C2 고정 튜닝 전(α 0.5 · γ 1 · k 128, Transformer V1 gin: lr 5e-5 · dropout 0, seed 42 / 123 / 2026) 그대로.
# 기존 결과(fixedcluster_v1 · c2_fixed_v1 · 원본 data/raw)는 읽기만 한다. 새 결과는 REGEN_ROOT 와
# <RQ_BASE>/llmfill_* 에만 쓴다.
#
#   cd ~/minji/SID_tune
#   CUDA_VISIBLE_DEVICES=0 nohup bash experiments/llm_entity_fill_v1/run_regenerate.sh > ~/minji/llmfill_regen.log 2>&1 &
#
# 중간에 멈춰도 다시 실행하면 끝난 단계는 건너뛴다. 덜 끝난 폴더는 지우지 않고 <폴더>.stopped_<UTC 시각> 로 옆에 둔다.
# STOP_AFTER=compare  전처리 · C2 · 비교 점검까지만 (GPU 학습 전에 바뀐 내용 먼저 보기)
#
# 환경변수 (기본값)
#   FILL_DIR    data/output/llm_entity_fill_v1/fill_claude-haiku-5-5_p2_ex5   (2단계 결과)
#   REGEN_ROOT  data/output/llm_entity_fill_v1/regen
#   RAW_DIR     data/raw   (원본, 읽기만)       OLD_PRE  data/output/fixedcluster_v1     OLD_C2  data/output/c2_fixed_v1
#   OLD_EXP_DIR <OLD_PRE>/experiments/c2fixed_a0p5_g1_s42   (후보 비교 대상 = 튜닝 전 C2 고정 후보)
#   RQ_BASE     data/output/rqvae      LOG_DIR ~/minji/llmfill_regen_logs      PYTHON python
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CENTER="$(cd "${CENTER_DIR:-$HERE/../c2_fixed_center_v1}" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
FILL="$(realpath -m "${FILL_DIR:-$REPO_ROOT/data/output/llm_entity_fill_v1/fill_claude-haiku-5-5_p2_ex5}")"
REGEN="$(realpath -m "${REGEN_ROOT:-$REPO_ROOT/data/output/llm_entity_fill_v1/regen}")"
RAW="$(realpath -m "${RAW_DIR:-$REPO_ROOT/data/raw}")"
OLD_PRE="$(realpath -m "${OLD_PRE:-$REPO_ROOT/data/output/fixedcluster_v1}")"
OLD_C2="$(realpath -m "${OLD_C2:-$REPO_ROOT/data/output/c2_fixed_v1}")"
OLD_EXP="$(realpath -m "${OLD_EXP_DIR:-$OLD_PRE/experiments/c2fixed_a0p5_g1_s42}")"
RQ_BASE="$(realpath -m "${RQ_BASE:-$REPO_ROOT/data/output/rqvae}")"
LOGS="$(realpath -m "${LOG_DIR:-$HOME/minji/llmfill_regen_logs}")"
PYTHON="${PYTHON:-python}"
export PYTHON PYTHONUNBUFFERED=1
VAR="a0p5_g1"
PRE="$REGEN/pre"; C2="$REGEN/c2"; AUG="$REGEN/raw"
INPUT="$PRE/exports/rqvae_inputs"
RQ="$RQ_BASE/llmfill_${VAR}_lu0.05_m0.5_s42"
EXP="llmfill_${VAR}_s42"
mkdir -p "$REGEN" "$LOGS"
say() { echo "[$(date -u +%m-%d\ %H:%M) UTC] $*"; }
die() { say "멈춤: $*"; exit 1; }
aside() {
    [[ -e "$1" ]] || return 0
    local to="$1.stopped_$(date -u +%m%d_%H%M%S)"
    mv "$1" "$to"; say "  덜 끝난 폴더를 옆으로 옮김: $to"
}
ok_json() { [[ -f "$1" ]] && "$PYTHON" -c "import json,sys; sys.exit(0 if json.load(open('$1'))['ok'] else 1)" 2>/dev/null; }

say "LLM 결과 $FILL · 새 결과 $REGEN · 기존 $OLD_PRE , $OLD_C2 (읽기만) · 로그 $LOGS"
[[ -f "$FILL/llm_entities.parquet" ]] || die "2단계 결과가 없습니다: $FILL/llm_entities.parquet"
[[ -f "$OLD_C2/shared/new_article_events.parquet" ]] || die "기존 C2 결과가 없습니다: $OLD_C2"
grep -qs CANDIDATES_CHECK_PASSED "$OLD_EXP/compare_candidates.txt" || die "비교할 기존 후보가 없습니다: $OLD_EXP"

# ---------------------------------------------------------------- 1. LLM 개체를 넣은 원문 복사본
if grep -qs AUGMENT_COMPLETE "$LOGS/augment.log" && [[ -f "$AUG/augment_report.json" ]]; then say "1. 원문 복사본 이미 있음"; else
    aside "$AUG"; say "1. 원문 복사본 만들기"
    (cd "$HERE" && "$PYTHON" build_augmented_articles.py --articles "$RAW/articles.parquet" --fill-dir "$FILL" --out-dir "$AUG") \
        > "$LOGS/augment.log" 2>&1 || die "원문 복사본 실패 ($LOGS/augment.log)"
fi
grep -E "대상|표기 맞춤|주의" "$LOGS/augment.log" | sed 's/^/   /'
export SID_ARTICLES_PATH="$AUG/articles.parquet"   # 이 아래 src 는 모두 이 기사 파일을 읽는다

# ---------------------------------------------------------------- 2. 전처리 전체 (변환표 · IDF · 흔한 개체 · 사건 모두 새로)
if [[ -f "$REGEN/pre.done" ]]; then say "2. 전처리 이미 끝남"; else
    aside "$PRE"; say "2. 전처리 (GPU, e5 임베딩 포함)"
    (cd "$REPO_ROOT" && SID_OUTPUT_DIR="$PRE" "$PYTHON" -m src.main preprocess) > "$LOGS/preprocess.log" 2>&1 \
        || die "전처리 실패 ($LOGS/preprocess.log)"
    grep -q PREPROCESS_COMPLETE "$LOGS/preprocess.log" || die "전처리 끝 표시가 없습니다 ($LOGS/preprocess.log)"
    echo "articles $SID_ARTICLES_PATH $(date -u +%FT%TZ)" > "$REGEN/pre.done"
fi

# ---------------------------------------------------------------- 3. C2 (α 0.5 · γ 1 · k 128) + 새 기사 C2
if [[ -f "$C2/shared/new_events_summary.json" ]]; then say "3. C2 이미 있음"; else
    aside "$C2"; say "3. C2 만들기 ($VAR, k 128)"
    "$PYTHON" "$CENTER/build_c2.py" --input-dir "$INPUT" --raw-dir "$RAW" --out-root "$C2" \
        --alphas 0.5 --gammas 1 --k-total 128 > "$LOGS/build_c2.log" 2>&1 || die "build_c2 실패 ($LOGS/build_c2.log)"
    [[ -d "$C2/$VAR" ]] || die "$C2/$VAR 가 없습니다"
    "$PYTHON" "$CENTER/assign_new_articles.py" --input-dir "$INPUT" --c2-root "$C2" \
        > "$LOGS/assign.log" 2>&1 || die "새 기사 C2 실패 ($LOGS/assign.log)"
fi
grep -h "규칙 확인\|새 기사" "$LOGS/build_c2.log" "$LOGS/assign.log" 2>/dev/null | sed 's/^/   /' || true

# ---------------------------------------------------------------- 4. 기존과 비교 (읽기만)
if ok_json "$REGEN/regen_compare.json"; then say "4. 비교 이미 끝남"; else
    [[ -e "$REGEN/regen_compare.json" ]] && aside "$REGEN/regen_compare.json"
    say "4. 기존 전처리 · C2 와 비교"
    "$PYTHON" "$HERE/compare_regen.py" --old-pre "$OLD_PRE" --new-pre "$PRE" --old-c2 "$OLD_C2" --new-c2 "$C2" \
        --changes "$AUG/augment_changes.parquet" --out "$REGEN/regen_compare.json" | tee "$LOGS/compare.txt" \
        || die "비교 점검 실패 ($LOGS/compare.txt)"
fi
[[ "${STOP_AFTER:-}" == "compare" ]] && { say "STOP_AFTER=compare → 여기서 멈춤"; exit 0; }

# ---------------------------------------------------------------- 5. RQ-VAE → SID → 후보
if ok_json "$RQ/c2fixed_check.json"; then say "5. RQ-VAE 이미 끝남"; else
    aside "$RQ"; say "5. RQ-VAE (seed 42)"
    INPUT_DIR="$INPUT" C2_ROOT="$C2" C2_VARIANT="$VAR" SEED=42 OUT_DIR="$RQ" bash "$CENTER/run_c2fixed_rqvae.sh" \
        > "$LOGS/rqvae.log" 2>&1 || die "RQ-VAE 실패 ($LOGS/rqvae.log)"
fi
if grep -qs ALL_GEN_SID_TESTS_PASSED "$C2/sid/${VAR}_s42/test_gen_sid.txt"; then say "6. SID 이미 끝남"; else
    aside "$C2/sid/${VAR}_s42"; say "6. SID"
    INPUT_DIR="$INPUT" C2_ROOT="$C2" C2_VARIANT="$VAR" SEED=42 RQ_DIR="$RQ" bash "$CENTER/run_c2fixed_sid.sh" \
        > "$LOGS/sid.log" 2>&1 || die "SID 실패 ($LOGS/sid.log)"
fi
if grep -qs CANDIDATES_CHECK_PASSED "$PRE/experiments/$EXP/compare_candidates.txt"; then say "7. 후보 이미 끝남"; else
    aside "$PRE/experiments/$EXP"; say "7. 후보 (기존 튜닝 전 후보와 비교)"
    PRE_DIR="$PRE" C2_ROOT="$C2" C2_VARIANT="$VAR" SEED=42 EXP="$EXP" OLD_DIR="$OLD_EXP" \
        bash "$CENTER/run_c2fixed_candidates.sh" > "$LOGS/candidates.log" 2>&1 || die "후보 실패 ($LOGS/candidates.log)"
fi

# ---------------------------------------------------------------- 8. Transformer select seed 3개 → Test 한 번
for s in 42 123 2026; do
    out="$C2/transformer/${VAR}_seed$s"
    if [[ -f "$out/val_summary.json" ]]; then say "8. Transformer seed $s 이미 끝남"; continue; fi
    aside "$out"; say "8. Transformer seed $s (V1 gin 그대로)"
    PHASE=select PRE_DIR="$PRE" C2_ROOT="$C2" C2_VARIANT="$VAR" EXP="$EXP" SEED="$s" OUT_DIR="$out" \
        bash "$CENTER/run_c2fixed_transformer.sh" > "$LOGS/tf_select_s$s.log" 2>&1 || die "Transformer seed $s 실패 ($LOGS/tf_select_s$s.log)"
    say "   $(grep 'Validation 앞 절반' "$LOGS/tf_select_s$s.log" | sed 's/^ *//')"
done
CHOICE="$C2/transformer/final_choice.txt"
if [[ ! -f "$CHOICE" ]]; then   # 고른 것이 아니라 정해 둔 설정 (튜닝 전 C2 고정과 같은 설정)
    printf '%s\n# TODO1 재생성: 고르지 않고 정해 둔 설정 (튜닝 전 C2 고정과 같음). Test 는 seed 3개 한 번씩\n' "$VAR" > "$CHOICE"
fi
for s in 42 123 2026; do
    out="$C2/transformer/${VAR}_seed$s"
    if [[ -f "$out/test_metrics.json" ]]; then say "9. Test seed $s 이미 끝남"; continue; fi
    say "9. Test seed $s"
    PHASE=test PRE_DIR="$PRE" C2_ROOT="$C2" C2_VARIANT="$VAR" EXP="$EXP" SEED="$s" OUT_DIR="$out" \
        bash "$CENTER/run_c2fixed_transformer.sh" > "$LOGS/tf_test_s$s.log" 2>&1 || die "Test seed $s 실패 ($LOGS/tf_test_s$s.log)"
done
say "10. 요약 (튜닝 전 C2 고정 결과와 비교)"
"$PYTHON" - "$C2" "$OLD_C2" "$VAR" <<'EOF' | tee "$LOGS/summary.txt"
import json, statistics as st, sys
from pathlib import Path
new, old, v = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
def get(root):
    r = []
    for s in (42, 123, 2026):
        p = root / "transformer" / f"{v}_seed{s}"
        if not (p / "test_metrics.json").exists():
            return None
        r.append((s, json.loads((p / "test_metrics.json").read_text()), json.loads((p / "val_summary.json").read_text())))
    return r
res = {}
for name, root in (("llm_fill", new), ("before", old)):
    r = get(root)
    if r is None:
        print(f"{name}: 결과 없음 ({root})"); continue
    t = [m["top1_accuracy"] * 100 for _, m, _ in r]
    res[name] = {"test_top1_mean": st.mean(t), "test_top1_sd": st.stdev(t),
                 "val_top1_mean": st.mean(x["validation_top1"] * 100 for _, _, x in r),
                 **{f"test_{k}_mean": st.mean(m[k] for _, m, _ in r) for k in ("auc", "mrr", "ndcg@5")},
                 "per_seed_top1": dict(zip((s for s, _, _ in r), t))}
    q = res[name]
    print(f"{name:9s} test Top-1 {q['test_top1_mean']:.2f}% ± {q['test_top1_sd']:.2f} · Validation {q['val_top1_mean']:.2f}%"
          f" · AUC {q['test_auc_mean']:.4f} · MRR {q['test_mrr_mean']:.4f} · nDCG@5 {q['test_ndcg@5_mean']:.4f}")
if len(res) == 2:
    print(f"차이 (LLM 채움 − 전): {res['llm_fill']['test_top1_mean'] - res['before']['test_top1_mean']:+.2f}%")
out = new.parent / "regen_summary.json"
if not out.exists():
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2))
EOF
say "REGEN_ALL_DONE"
