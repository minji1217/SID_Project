#!/usr/bin/env bash
# TODO1 흔들림 재기: LLM 채움 없이 "기존" 파이프라인을 C2 부터 다시 돌려, 다시 돌리기만으로 test Top-1 이 얼마나 움직이는지 본다.
# 전처리는 기존 것(fixedcluster_v1)을 그대로 쓰고, C2(KMeans) seed 와 RQ-VAE seed 만 바꾼다.
#   → 새 C2 → 새 기사 C2 → RQ-VAE → SID → 후보 → Transformer seed 42 / 123 / 2026 → Test → 기존 · LLM 채움과 비교
# 설정은 그대로 (α 0.5 · γ 1 · k 128, Transformer V1 gin: lr 5e-5 · dropout 0).
# 기존 결과(fixedcluster_v1 의 전처리 · c2_fixed_v1 · LLM 채움 결과)는 읽기만 한다. 새 결과는 RERUN_ROOT,
# <RQ_BASE>/rerun_*, <PRE>/experiments/rerun_* 에만 쓴다 (이미 있으면 멈추거나 건너뜀, 덮어쓰지 않음).
#
#   cd ~/minji/SID_tune
#   CUDA_VISIBLE_DEVICES=0 nohup bash experiments/llm_entity_fill_v1/run_rerun_noise.sh > ~/minji/rerun_noise_c2s7_rqs7.log 2>&1 &
#
# 중간에 멈춰도 다시 실행하면 끝난 단계는 건너뛴다. 덜 끝난 폴더는 지우지 않고 <폴더>.stopped_<UTC 시각> 로 옆에 둔다.
#
# 환경변수 (기본값)
#   C2_SEED 7 · RQ_SEED 7     (둘 다 42 로 주면 "똑같은 설정으로 다시 돌리면 같은 결과가 나오나" 확인)
#   PRE_DIR     data/output/fixedcluster_v1          (기존 전처리, 읽기만 + experiments/ 아래 새 폴더 하나)
#   RAW_DIR     data/raw                             (원본, 읽기만)
#   OLD_C2      data/output/c2_fixed_v1              OLD_EXP_DIR <PRE>/experiments/c2fixed_a0p5_g1_s42
#   LLM_C2      data/output/llm_entity_fill_v1/regen/c2      (비교용, 없으면 비교에서 뺌)
#   RERUN_ROOT  data/output/llm_entity_fill_v1/rerun_noise/c2s<C2_SEED>_rqs<RQ_SEED>
#   RQ_BASE     data/output/rqvae      LOG_DIR ~/minji/rerun_noise_logs/c2s<C2_SEED>_rqs<RQ_SEED>      PYTHON python
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CENTER="$(cd "${CENTER_DIR:-$HERE/../c2_fixed_center_v1}" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
C2_SEED="${C2_SEED:-7}"; RQ_SEED="${RQ_SEED:-7}"
TAG="c2s${C2_SEED}_rqs${RQ_SEED}"
PRE="$(realpath -m "${PRE_DIR:-$REPO_ROOT/data/output/fixedcluster_v1}")"
RAW="$(realpath -m "${RAW_DIR:-$REPO_ROOT/data/raw}")"
OLD_C2="$(realpath -m "${OLD_C2:-$REPO_ROOT/data/output/c2_fixed_v1}")"
OLD_EXP="$(realpath -m "${OLD_EXP_DIR:-$PRE/experiments/c2fixed_a0p5_g1_s42}")"
LLM_C2="$(realpath -m "${LLM_C2:-$REPO_ROOT/data/output/llm_entity_fill_v1/regen/c2}")"
ROOT="$(realpath -m "${RERUN_ROOT:-$REPO_ROOT/data/output/llm_entity_fill_v1/rerun_noise/$TAG}")"
RQ_BASE="$(realpath -m "${RQ_BASE:-$REPO_ROOT/data/output/rqvae}")"
LOGS="$(realpath -m "${LOG_DIR:-$HOME/minji/rerun_noise_logs/$TAG}")"
PYTHON="${PYTHON:-python}"
export PYTHON PYTHONUNBUFFERED=1
VAR="a0p5_g1"
INPUT="$PRE/exports/rqvae_inputs"
C2="$ROOT/c2"
RQ="$RQ_BASE/rerun_${VAR}_${TAG}_lu0.05_m0.5"
EXP="rerun_${VAR}_${TAG}"
mkdir -p "$ROOT" "$LOGS"
say() { echo "[$(date -u +%m-%d\ %H:%M) UTC] $*"; }
die() { say "멈춤: $*"; exit 1; }
aside() {
    [[ -e "$1" ]] || return 0
    local to="$1.stopped_$(date -u +%m%d_%H%M%S)"
    mv "$1" "$to"; say "  덜 끝난 폴더를 옆으로 옮김: $to"
}
ok_json() { [[ -f "$1" ]] && "$PYTHON" -c "import json,sys; sys.exit(0 if json.load(open('$1'))['ok'] else 1)" 2>/dev/null; }

say "다시 돌리기 흔들림: C2 seed $C2_SEED · RQ-VAE seed $RQ_SEED · 전처리 $PRE (읽기만) · 새 결과 $ROOT · 로그 $LOGS"
[[ -f "$INPUT/manifest.json" ]] || die "기존 전처리 결과가 없습니다: $INPUT"
[[ -f "$OLD_C2/transformer/${VAR}_seed42/test_candidate_scores.parquet" ]] || die "기존 Test 결과가 없습니다: $OLD_C2/transformer"
grep -qs CANDIDATES_CHECK_PASSED "$OLD_EXP/compare_candidates.txt" || die "비교할 기존 후보가 없습니다: $OLD_EXP"
[[ "$ROOT" != "$OLD_C2" && "$ROOT" != "$LLM_C2" ]] || die "RERUN_ROOT 가 기존 결과 폴더와 같습니다"
df -h "$REPO_ROOT/data/output" | tail -1 | awk '{print "   남은 디스크 " $4}'

# ---------------------------------------------------------------- 1. C2 (같은 설정, KMeans seed 만 C2_SEED) + 새 기사 C2
if [[ -f "$C2/shared/new_events_summary.json" ]]; then say "1. C2 이미 있음"; else
    aside "$C2"; say "1. C2 만들기 ($VAR, k 128, KMeans seed $C2_SEED)"
    "$PYTHON" "$CENTER/build_c2.py" --input-dir "$INPUT" --raw-dir "$RAW" --out-root "$C2" \
        --alphas 0.5 --gammas 1 --k-total 128 --seed "$C2_SEED" > "$LOGS/build_c2.log" 2>&1 || die "build_c2 실패 ($LOGS/build_c2.log)"
    [[ -d "$C2/$VAR" ]] || die "$C2/$VAR 가 없습니다"
    "$PYTHON" "$CENTER/assign_new_articles.py" --input-dir "$INPUT" --c2-root "$C2" \
        > "$LOGS/assign.log" 2>&1 || die "새 기사 C2 실패 ($LOGS/assign.log)"
fi
"$PYTHON" - "$OLD_C2/$VAR/article_c2.parquet" "$C2/$VAR/article_c2.parquet" <<'EOF' || true
import sys, pandas as pd
from sklearn.metrics import adjusted_rand_score
o, n = (pd.read_parquet(p, columns=["article_id", "c2"]) for p in sys.argv[1:3])
m = o.merge(n, on="article_id", suffixes=("_o", "_n"))
print(f"   기존 C2 와 같은 묶음 정도 (Train 기사, ARI 1=같음): {adjusted_rand_score(m.c2_o, m.c2_n):.3f} · 같은 번호 {(m.c2_o == m.c2_n).mean():.1%}")
EOF

# ---------------------------------------------------------------- 2. RQ-VAE → SID → 후보
if ok_json "$RQ/c2fixed_check.json"; then say "2. RQ-VAE 이미 끝남"; else
    aside "$RQ"; say "2. RQ-VAE (seed $RQ_SEED)"
    INPUT_DIR="$INPUT" C2_ROOT="$C2" C2_VARIANT="$VAR" SEED="$RQ_SEED" OUT_DIR="$RQ" bash "$CENTER/run_c2fixed_rqvae.sh" \
        > "$LOGS/rqvae.log" 2>&1 || die "RQ-VAE 실패 ($LOGS/rqvae.log)"
fi
SIDDIR="$C2/sid/${VAR}_s${RQ_SEED}"
if grep -qs ALL_GEN_SID_TESTS_PASSED "$SIDDIR/test_gen_sid.txt"; then say "3. SID 이미 끝남"; else
    aside "$SIDDIR"; say "3. SID"
    INPUT_DIR="$INPUT" C2_ROOT="$C2" C2_VARIANT="$VAR" SEED="$RQ_SEED" RQ_DIR="$RQ" OUT_DIR="$SIDDIR" \
        bash "$CENTER/run_c2fixed_sid.sh" > "$LOGS/sid.log" 2>&1 || die "SID 실패 ($LOGS/sid.log)"
fi
if grep -qs CANDIDATES_CHECK_PASSED "$PRE/experiments/$EXP/compare_candidates.txt"; then say "4. 후보 이미 끝남"; else
    aside "$PRE/experiments/$EXP"; say "4. 후보 (기존 후보와 비교)"
    PRE_DIR="$PRE" C2_ROOT="$C2" C2_VARIANT="$VAR" SEED="$RQ_SEED" EXP="$EXP" OLD_DIR="$OLD_EXP" \
        SID_PATH="$SIDDIR/article_semantic_ids.parquet" \
        bash "$CENTER/run_c2fixed_candidates.sh" > "$LOGS/candidates.log" 2>&1 || die "후보 실패 ($LOGS/candidates.log)"
fi

# ---------------------------------------------------------------- 5. Transformer select seed 3개 → Test 한 번
for s in 42 123 2026; do
    out="$C2/transformer/${VAR}_seed$s"
    if [[ -f "$out/val_summary.json" ]]; then say "5. Transformer seed $s 이미 끝남"; continue; fi
    aside "$out"; say "5. Transformer seed $s (V1 gin 그대로)"
    PHASE=select PRE_DIR="$PRE" C2_ROOT="$C2" C2_VARIANT="$VAR" EXP="$EXP" SEED="$s" RQ_SEED="$RQ_SEED" OUT_DIR="$out" \
        bash "$CENTER/run_c2fixed_transformer.sh" > "$LOGS/tf_select_s$s.log" 2>&1 || die "Transformer seed $s 실패 ($LOGS/tf_select_s$s.log)"
    say "   $(grep 'Validation 앞 절반' "$LOGS/tf_select_s$s.log" | sed 's/^ *//')"
done
CHOICE="$C2/transformer/final_choice.txt"
if [[ ! -f "$CHOICE" ]]; then   # 고른 것이 아니라 정해 둔 설정 (기존과 같은 설정)
    printf '%s\n# 다시 돌리기 흔들림 재기: 고르지 않고 정해 둔 설정 (기존과 같음). Test 는 seed 3개 한 번씩\n' "$VAR" > "$CHOICE"
fi
for s in 42 123 2026; do
    out="$C2/transformer/${VAR}_seed$s"
    if [[ -f "$out/test_metrics.json" ]]; then say "6. Test seed $s 이미 끝남"; continue; fi
    say "6. Test seed $s"
    PHASE=test PRE_DIR="$PRE" C2_ROOT="$C2" C2_VARIANT="$VAR" EXP="$EXP" SEED="$s" RQ_SEED="$RQ_SEED" OUT_DIR="$out" \
        bash "$CENTER/run_c2fixed_transformer.sh" > "$LOGS/tf_test_s$s.log" 2>&1 || die "Test seed $s 실패 ($LOGS/tf_test_s$s.log)"
done

say "7. 요약 (기존 · 다시 돌린 기존 · LLM 채움)"
"$PYTHON" - "$OLD_C2" "$C2" "$LLM_C2" "$VAR" "$TAG" <<'EOF' | tee "$LOGS/summary.txt"
import json, statistics as st, sys
from pathlib import Path
old, new, llm, v, tag = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
def get(root):
    r = {}
    for s in (42, 123, 2026):
        p = root / "transformer" / f"{v}_seed{s}" / "test_metrics.json"
        if not p.exists():
            return None
        r[s] = json.loads(p.read_text())
    return r
res = {}
for name, root in (("기존", old), (f"다시 돌린 기존 ({tag})", new), ("LLM 채움", llm)):
    r = get(root)
    if r is None:
        print(f"{name}: 결과 없음 ({root})"); continue
    t = {s: m["top1_accuracy"] * 100 for s, m in r.items()}
    res[name] = {"test_top1_mean": st.mean(t.values()), "test_top1_sd": st.stdev(t.values()), "per_seed_top1": t,
                 **{f"test_{k}_mean": st.mean(m[k] for m in r.values()) for k in ("auc", "mrr", "ndcg@5")}}
    q = res[name]
    print(f"{name:24s} test Top-1 {q['test_top1_mean']:.2f}% ± {q['test_top1_sd']:.2f}"
          f" (seed " + " · ".join(f"{s}: {x:.2f}" for s, x in t.items()) + ")"
          f" · AUC {q['test_auc_mean']:.4f} · MRR {q['test_mrr_mean']:.4f} · nDCG@5 {q['test_ndcg@5_mean']:.4f}")
names = list(res)
if "기존" in res:
    for n in names[1:]:
        print(f"차이 ({n} − 기존): {res[n]['test_top1_mean'] - res['기존']['test_top1_mean']:+.2f}%")
out = new.parent / "rerun_summary.json"
if not out.exists():
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2))
EOF

say "8. 같은 문제 짝 비교 (기존 vs 다시 돌린 기존). 아래 출력의 'LLM' 은 '다시 돌린 기존' 을 뜻함"
if [[ ! -f "$ROOT/diagnose_rerun_vs_old.json" ]]; then
    "$PYTHON" "$HERE/diagnose_test_drop.py" --old-exp "$OLD_EXP" --new-exp "$PRE/experiments/$EXP" \
        --old-tf "$OLD_C2/transformer" --new-tf "$C2/transformer" \
        --changes "$REPO_ROOT/data/output/llm_entity_fill_v1/regen/raw/augment_changes.parquet" \
        --out "$ROOT/diagnose_rerun_vs_old.json" | tee "$LOGS/diagnose_rerun_vs_old.txt" || say "   짝 비교 실패 (학습 결과는 그대로 있음)"
fi
say "RERUN_NOISE_DONE"
