#!/usr/bin/env bash
# TODO1 흔들림 재기: 전처리는 그대로 두고 C2(KMeans) seed 와 RQ-VAE seed 만 바꿔 C2 부터 다시 돌린다.
#   → 새 C2 → 새 기사 C2 → RQ-VAE → SID → 후보 → Transformer seed 42 / 123 / 2026 → Test → 요약 · 같은 문제 짝 비교
# 설정은 그대로 (α 0.5 · γ 1 · k 128, Transformer V1 gin: lr 5e-5 · dropout 0).
#
# DATA=old (기본): LLM 채움 없는 기존 전처리(fixedcluster_v1). "다시 돌리기만으로 얼마나 흔들리나". 짝 비교 상대 = 기존 (seed 42)
# DATA=llm       : LLM 채움 전처리(regen/pre, 기사 파일 regen/raw/articles.parquet). 같은 seed 의 "다시 돌린 기존" 과 짝 비교
#                  → "기존 vs LLM 채움" 비교를 앞쪽 seed 를 바꿔 한 번 더 한다 (seed 42 에서는 −0.61%).
#
# 기존 결과(전처리 · c2_fixed_v1 · LLM 채움 regen · DATA=old 결과)는 읽기만 한다. 새 결과는 RERUN_ROOT,
# <RQ_BASE>/rerun_*, <PRE>/experiments/rerun_* 에만 쓴다 (이미 있으면 멈추거나 건너뜀, 덮어쓰지 않음).
#
#   cd ~/minji/SID_tune
#   CUDA_VISIBLE_DEVICES=0 nohup bash experiments/llm_entity_fill_v1/run_rerun_noise.sh > ~/minji/rerun_noise_c2s7_rqs7.log 2>&1 &
#   DATA=llm CUDA_VISIBLE_DEVICES=0 nohup bash experiments/llm_entity_fill_v1/run_rerun_noise.sh > ~/minji/rerun_noise_llm_c2s7_rqs7.log 2>&1 &
#   PLAN_ONLY=1 DATA=llm bash experiments/llm_entity_fill_v1/run_rerun_noise.sh     # 경로 · 준비물만 확인하고 끝 (아무것도 안 만듦)
#
# 중간에 멈춰도 다시 실행하면 끝난 단계는 건너뛴다. 덜 끝난 폴더는 지우지 않고 <폴더>.stopped_<UTC 시각> 로 옆에 둔다.
#
# 환경변수 (기본값)
#   DATA old · C2_SEED 7 · RQ_SEED 7   (DATA=old 에서 둘 다 42 로 주면 "똑같은 설정으로 다시 돌리면 같은 결과가 나오나" 확인)
#   OLD_PRE     data/output/fixedcluster_v1          (기존 전처리, 읽기만)
#   LLM_REGEN   data/output/llm_entity_fill_v1/regen (LLM 채움 결과: pre · raw · c2, 읽기만)
#   PRE_DIR     DATA=old → OLD_PRE · DATA=llm → LLM_REGEN/pre   (읽기만 + experiments/ 아래 새 폴더 하나)
#   RAW_DIR     data/raw                             (원본, 읽기만)
#   OLD_C2      data/output/c2_fixed_v1              OLD_EXP_DIR <OLD_PRE>/experiments/c2fixed_a0p5_g1_s42 (후보 점검 상대)
#   LLM_C2      <LLM_REGEN>/c2                       (요약용, 없으면 요약에서 뺌)
#   RERUN_ROOT  data/output/llm_entity_fill_v1/rerun_noise/<TAG>   TAG = c2s<C2_SEED>_rqs<RQ_SEED> (DATA=llm 이면 앞에 llm_)
#   NOISE_BASE  data/output/llm_entity_fill_v1/rerun_noise   (DATA=old 결과를 찾는 곳)
#   RQ_BASE     data/output/rqvae      LOG_DIR ~/minji/rerun_noise_logs/<TAG>      PYTHON python
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CENTER="$(cd "${CENTER_DIR:-$HERE/../c2_fixed_center_v1}" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
DATA="${DATA:-old}"
[[ "$DATA" == old || "$DATA" == llm ]] || { echo "DATA 는 old 또는 llm 이어야 합니다 (지금: $DATA)"; exit 1; }
C2_SEED="${C2_SEED:-7}"; RQ_SEED="${RQ_SEED:-7}"
SEEDTAG="c2s${C2_SEED}_rqs${RQ_SEED}"
if [[ "$DATA" == llm ]]; then TAG="llm_$SEEDTAG"; else TAG="$SEEDTAG"; fi
OLD_PRE="$(realpath -m "${OLD_PRE:-$REPO_ROOT/data/output/fixedcluster_v1}")"
LLM_REGEN="$(realpath -m "${LLM_REGEN:-$REPO_ROOT/data/output/llm_entity_fill_v1/regen}")"
if [[ "$DATA" == llm ]]; then PRE_DEFAULT="$LLM_REGEN/pre"; else PRE_DEFAULT="$OLD_PRE"; fi
PRE="$(realpath -m "${PRE_DIR:-$PRE_DEFAULT}")"
RAW="$(realpath -m "${RAW_DIR:-$REPO_ROOT/data/raw}")"
OLD_C2="$(realpath -m "${OLD_C2:-$REPO_ROOT/data/output/c2_fixed_v1}")"
OLD_EXP="$(realpath -m "${OLD_EXP_DIR:-$OLD_PRE/experiments/c2fixed_a0p5_g1_s42}")"
LLM_C2="$(realpath -m "${LLM_C2:-$LLM_REGEN/c2}")"
NOISE_BASE="$(realpath -m "${NOISE_BASE:-$REPO_ROOT/data/output/llm_entity_fill_v1/rerun_noise}")"
ROOT="$(realpath -m "${RERUN_ROOT:-$NOISE_BASE/$TAG}")"
RQ_BASE="$(realpath -m "${RQ_BASE:-$REPO_ROOT/data/output/rqvae}")"
LOGS="$(realpath -m "${LOG_DIR:-$HOME/minji/rerun_noise_logs/$TAG}")"
PYTHON="${PYTHON:-python}"
export PYTHON PYTHONUNBUFFERED=1
VAR="a0p5_g1"
INPUT="$PRE/exports/rqvae_inputs"
C2="$ROOT/c2"
RQ="$RQ_BASE/rerun_${VAR}_${TAG}_lu0.05_m0.5"
EXP="rerun_${VAR}_${TAG}"
CHANGES="$LLM_REGEN/raw/augment_changes.parquet"
if [[ "$DATA" == llm ]]; then
    # LLM 채움 재생성(run_regenerate.sh)과 같게: src 는 LLM 개체를 넣은 기사 파일을 읽는다
    export SID_ARTICLES_PATH="$LLM_REGEN/raw/articles.parquet"
    SAME_DATA_C2="$LLM_C2"; SAME_DATA_NAME="LLM 채움 C2 (seed 42)"
    # 짝 비교 상대: 같은 앞쪽 seed 로 다시 돌린 기존 (DATA=old 결과)
    BASE_NAME="다시 돌린 기존 ($SEEDTAG)"
    BASE_EXP="$OLD_PRE/experiments/rerun_${VAR}_${SEEDTAG}"; BASE_TF="$NOISE_BASE/$SEEDTAG/c2/transformer"
    NEW_NAME="LLM 채움 다시 ($SEEDTAG)"
    DIAG="$ROOT/diagnose_llm_vs_rerun.json"; DIAG_TXT="$LOGS/diagnose_llm_vs_rerun.txt"
else
    unset SID_ARTICLES_PATH   # 기존 데이터: 원본 기사 파일 (밖에서 설정돼 있어도 쓰지 않음)
    SAME_DATA_C2="$OLD_C2"; SAME_DATA_NAME="기존 C2 (seed 42)"
    BASE_NAME="기존"; BASE_EXP="$OLD_EXP"; BASE_TF="$OLD_C2/transformer"
    NEW_NAME="다시 돌린 기존 ($SEEDTAG)"
    DIAG="$ROOT/diagnose_rerun_vs_old.json"; DIAG_TXT="$LOGS/diagnose_rerun_vs_old.txt"
fi
say() { echo "[$(date -u +%m-%d\ %H:%M) UTC] $*"; }
die() { say "멈춤: $*"; exit 1; }
aside() {
    [[ -e "$1" ]] || return 0
    local to="$1.stopped_$(date -u +%m%d_%H%M%S)"
    mv "$1" "$to"; say "  덜 끝난 폴더를 옆으로 옮김: $to"
}
ok_json() { [[ -f "$1" ]] && "$PYTHON" -c "import json,sys; sys.exit(0 if json.load(open('$1'))['ok'] else 1)" 2>/dev/null; }

say "흔들림 재기 DATA=$DATA: C2 seed $C2_SEED · RQ-VAE seed $RQ_SEED · 전처리 $PRE (읽기만) · 새 결과 $ROOT · 로그 $LOGS"
[[ -n "${SID_ARTICLES_PATH:-}" ]] && say "   기사 파일 $SID_ARTICLES_PATH"
say "   RQ-VAE $RQ · 후보 $PRE/experiments/$EXP · 짝 비교 상대 $BASE_NAME"
[[ -f "$INPUT/manifest.json" ]] || die "전처리 결과가 없습니다: $INPUT"
[[ -f "$OLD_C2/transformer/${VAR}_seed42/test_candidate_scores.parquet" ]] || die "기존 Test 결과가 없습니다: $OLD_C2/transformer"
grep -qs CANDIDATES_CHECK_PASSED "$OLD_EXP/compare_candidates.txt" || die "비교할 기존 후보가 없습니다: $OLD_EXP"
if [[ "$DATA" == llm ]]; then
    [[ -f "$LLM_REGEN/pre.done" ]] || die "LLM 채움 전처리가 끝나지 않았습니다: $LLM_REGEN/pre.done"
    [[ -f "$SID_ARTICLES_PATH" ]] || die "LLM 개체를 넣은 기사 파일이 없습니다: $SID_ARTICLES_PATH"
fi
for p in "$OLD_C2" "$LLM_C2" "$OLD_PRE" "$LLM_REGEN"; do
    [[ "$ROOT" != "$p" ]] || die "RERUN_ROOT 가 기존 결과 폴더와 같습니다: $p"
done
[[ "$DATA" == old || "$ROOT" != "$NOISE_BASE/$SEEDTAG" ]] || die "DATA=llm 결과가 DATA=old 결과 폴더로 갑니다"
if [[ -f "$BASE_TF/${VAR}_seed42/test_metrics.json" && -d "$BASE_EXP" ]]; then
    say "   짝 비교 상대 있음: $BASE_TF"
else
    say "   주의: 짝 비교 상대가 아직 없습니다 ($BASE_TF). 학습은 돌고, 마지막 짝 비교만 건너뜁니다"
fi
df -h "$REPO_ROOT/data/output" | tail -1 | awk '{print "   남은 디스크 " $4}'
if [[ -n "${PLAN_ONLY:-}" ]]; then say "PLAN_ONLY → 확인만 하고 끝"; exit 0; fi
mkdir -p "$ROOT" "$LOGS"

# ---------------------------------------------------------------- 1. C2 (같은 설정, KMeans seed 만 C2_SEED) + 새 기사 C2
if [[ -f "$C2/shared/new_events_summary.json" ]]; then say "1. C2 이미 있음"; else
    aside "$C2"; say "1. C2 만들기 ($VAR, k 128, KMeans seed $C2_SEED)"
    "$PYTHON" "$CENTER/build_c2.py" --input-dir "$INPUT" --raw-dir "$RAW" --out-root "$C2" \
        --alphas 0.5 --gammas 1 --k-total 128 --seed "$C2_SEED" > "$LOGS/build_c2.log" 2>&1 || die "build_c2 실패 ($LOGS/build_c2.log)"
    [[ -d "$C2/$VAR" ]] || die "$C2/$VAR 가 없습니다"
    "$PYTHON" "$CENTER/assign_new_articles.py" --input-dir "$INPUT" --c2-root "$C2" \
        > "$LOGS/assign.log" 2>&1 || die "새 기사 C2 실패 ($LOGS/assign.log)"
fi
"$PYTHON" - "$SAME_DATA_C2/$VAR/article_c2.parquet" "$C2/$VAR/article_c2.parquet" "$SAME_DATA_NAME" <<'EOF' || true
import sys, pandas as pd
from sklearn.metrics import adjusted_rand_score
o, n = (pd.read_parquet(p, columns=["article_id", "c2"]) for p in sys.argv[1:3])
m = o.merge(n, on="article_id", suffixes=("_o", "_n"))
print(f"   {sys.argv[3]} 와 같은 묶음 정도 (Train 기사, ARI 1=같음): {adjusted_rand_score(m.c2_o, m.c2_n):.3f} · 같은 번호 {(m.c2_o == m.c2_n).mean():.1%}")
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
    printf '%s\n# 다시 돌리기 흔들림 재기 (DATA=%s): 고르지 않고 정해 둔 설정 (기존과 같음). Test 는 seed 3개 한 번씩\n' "$VAR" "$DATA" > "$CHOICE"
fi
for s in 42 123 2026; do
    out="$C2/transformer/${VAR}_seed$s"
    if [[ -f "$out/test_metrics.json" ]]; then say "6. Test seed $s 이미 끝남"; continue; fi
    say "6. Test seed $s"
    PHASE=test PRE_DIR="$PRE" C2_ROOT="$C2" C2_VARIANT="$VAR" EXP="$EXP" SEED="$s" RQ_SEED="$RQ_SEED" OUT_DIR="$out" \
        bash "$CENTER/run_c2fixed_transformer.sh" > "$LOGS/tf_test_s$s.log" 2>&1 || die "Test seed $s 실패 ($LOGS/tf_test_s$s.log)"
done

# ---------------------------------------------------------------- 7. 요약: 줄마다 (이름, 결과 폴더), 차이는 (뒤 − 앞) 짝
say "7. 요약"
if [[ "$DATA" == llm ]]; then
    ROWS=("기존" "$OLD_C2" "다시 돌린 기존 ($SEEDTAG)" "$NOISE_BASE/$SEEDTAG/c2" "LLM 채움" "$LLM_C2" "$NEW_NAME" "$C2")
    PAIRS="0:1,0:2,1:3,0:3"
else
    ROWS=("기존" "$OLD_C2" "$NEW_NAME" "$C2" "LLM 채움" "$LLM_C2")
    PAIRS="0:1,0:2"
fi
"$PYTHON" - "$VAR" "$ROOT/rerun_summary.json" "$PAIRS" "${ROWS[@]}" <<'EOF' | tee "$LOGS/summary.txt"
import json, statistics as st, sys
from pathlib import Path
v, out, pairs, rest = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
rows = [(rest[i], Path(rest[i + 1])) for i in range(0, len(rest), 2)]
def get(root):
    r = {}
    for s in (42, 123, 2026):
        p = root / "transformer" / f"{v}_seed{s}" / "test_metrics.json"
        if not p.exists():
            return None
        r[s] = json.loads(p.read_text())
    return r
res = {}
for name, root in rows:
    r = get(root)
    if r is None:
        print(f"{name}: 결과 없음 ({root})"); continue
    t = {s: m["top1_accuracy"] * 100 for s, m in r.items()}
    res[name] = {"test_top1_mean": st.mean(t.values()), "test_top1_sd": st.stdev(t.values()), "per_seed_top1": t,
                 **{f"test_{k}_mean": st.mean(m[k] for m in r.values()) for k in ("auc", "mrr", "ndcg@5")}}
    q = res[name]
    print(f"{name:26s} test Top-1 {q['test_top1_mean']:.2f}% ± {q['test_top1_sd']:.2f}"
          f" (seed " + " · ".join(f"{s}: {x:.2f}" for s, x in t.items()) + ")"
          f" · AUC {q['test_auc_mean']:.4f} · MRR {q['test_mrr_mean']:.4f} · nDCG@5 {q['test_ndcg@5_mean']:.4f}")
diffs = {}
for pr in pairs.split(","):
    a, b = (rows[int(x)][0] for x in pr.split(":"))
    if a in res and b in res:
        d = res[b]["test_top1_mean"] - res[a]["test_top1_mean"]
        diffs[f"{b} − {a}"] = d
        print(f"차이 ({b} − {a}): {d:+.2f}%")
if not out.exists():
    out.write_text(json.dumps({"rows": res, "diffs": diffs}, ensure_ascii=False, indent=2))
EOF

say "8. 같은 문제 짝 비교 ($BASE_NAME vs $NEW_NAME). 아래 출력의 '기존' 은 '$BASE_NAME', 'LLM' 은 '$NEW_NAME' 을 뜻함"
if [[ -f "$DIAG" ]]; then say "   짝 비교 이미 있음: $DIAG"
elif [[ ! -f "$BASE_TF/${VAR}_seed42/test_metrics.json" || ! -d "$BASE_EXP" ]]; then say "   짝 비교 상대가 없어 건너뜀 ($BASE_TF)"
else
    "$PYTHON" "$HERE/diagnose_test_drop.py" --old-exp "$BASE_EXP" --new-exp "$PRE/experiments/$EXP" \
        --old-tf "$BASE_TF" --new-tf "$C2/transformer" --changes "$CHANGES" \
        --out "$DIAG" | tee "$DIAG_TXT" || say "   짝 비교 실패 (학습 결과는 그대로 있음)"
fi
say "RERUN_NOISE_DONE"
