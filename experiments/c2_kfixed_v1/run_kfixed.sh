#!/usr/bin/env bash
# 카테고리별 C2 개수 K 고정 실험: 모든 카테고리 k_c = min(K, 그 카테고리 사건 수).
# C2 → 새 기사 C2 → RQ-VAE(C3, 처음부터) → SID → 후보 → Transformer seed 3개 → Test 한 번.
# K 만 바꾸고 나머지는 C2 고정 튜닝 전과 같다 (α 0.5, RQ-VAE V1 설정 seed 42, Transformer V1 gin lr 5e-5 · dropout 0).
#
#   VERSION=orig  원래 NER 개체 (C2 고정 튜닝 전, 비교 대상 data/output/c2_fixed_v1)
#   VERSION=llm   LLM 으로 개체를 채운 버전 (비교 대상 data/output/llm_entity_fill_v1/regen/c2)
#
#   cd ~/minji/SID_tune
#   VERSION=orig nohup bash experiments/c2_kfixed_v1/run_kfixed.sh > ~/minji/kfixed_orig.log 2>&1 &
#   (orig 가 끝난 뒤) VERSION=llm nohup bash experiments/c2_kfixed_v1/run_kfixed.sh > ~/minji/kfixed_llm.log 2>&1 &
#   GPU 가 하나라 두 버전은 차례로 돈다. 버전 하나에 결과 약 2.4GB (+ 학습 중 잠깐 약 1.4GB), 디스크 여유를 먼저 본다.
#
# 기존 코드(c2_fixed_center_v1 등)는 고치지 않고 불러 쓰기만 한다. C2 만드는 코드는 이 폴더의 사본 build_c2_kfixed.py.
# 기존 결과(fixedcluster_v1 · c2_fixed_v1 · llm_entity_fill_v1/regen)는 읽기만 한다. 새 결과는
#   data/output/c2_kfixed_v1/<VERSION>_k<K>/ , data/output/rqvae/kfixed_<VERSION>_k<K>_* , <전처리>/experiments/kfixed_<VERSION>_k<K>_s42 에만 쓴다.
# 중간에 멈춰도 다시 실행하면 끝난 단계는 건너뛴다. 덜 끝난 폴더는 지우지 않고 <폴더>.stopped_<UTC 시각> 로 옆에 둔다.
#
# 환경변수 (기본값)
#   VERSION (필수: orig | llm)    KS "3 5" (차례로)    STOP_AFTER=c2 이면 C2 만들고 멈춤 (GPU 전에 칸 수 확인)
#   OUT_BASE data/output/c2_kfixed_v1   RQ_BASE data/output/rqvae   RAW_DIR data/raw   LOG_DIR ~/minji/kfixed_logs   PYTHON python
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CENTER="$(cd "${CENTER_DIR:-$HERE/../c2_fixed_center_v1}" && pwd)"   # CENTER_DIR 은 흐름 시험용
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
VERSION="${VERSION:?VERSION=orig 또는 VERSION=llm 을 주세요}"
KS="${KS:-3 5}"
RAW="$(realpath -m "${RAW_DIR:-$REPO_ROOT/data/raw}")"
OUT_BASE="$(realpath -m "${OUT_BASE:-$REPO_ROOT/data/output/c2_kfixed_v1}")"
RQ_BASE="$(realpath -m "${RQ_BASE:-$REPO_ROOT/data/output/rqvae}")"
LOGS="$(realpath -m "${LOG_DIR:-$HOME/minji/kfixed_logs}")/$VERSION"
PYTHON="${PYTHON:-python}"
export PYTHON PYTHONUNBUFFERED=1
ALPHA=0.5
SEEDS="42 123 2026"

case "$VERSION" in
    orig)
        PRE="$(realpath -m "${ORIG_PRE:-$REPO_ROOT/data/output/fixedcluster_v1}")"
        BASE_C2="$(realpath -m "${ORIG_C2:-$REPO_ROOT/data/output/c2_fixed_v1}")"
        OLD_EXP="$PRE/experiments/c2fixed_a0p5_g1_s42"
        ;;
    llm)
        REGEN="$(realpath -m "${REGEN_ROOT:-$REPO_ROOT/data/output/llm_entity_fill_v1/regen}")"
        PRE="$REGEN/pre"
        BASE_C2="$REGEN/c2"
        OLD_EXP="$PRE/experiments/llmfill_a0p5_g1_s42"
        [[ -f "$REGEN/raw/articles.parquet" ]] || { echo "멈춤: LLM 원문 복사본이 없습니다: $REGEN/raw/articles.parquet"; exit 1; }
        export SID_ARTICLES_PATH="$REGEN/raw/articles.parquet"   # LLM 버전 전처리와 같은 기사 파일
        ;;
    *) echo "멈춤: VERSION 은 orig 또는 llm"; exit 1 ;;
esac
INPUT="$PRE/exports/rqvae_inputs"
CATMAP="$PRE/model_inputs/category_mapping.parquet"
mkdir -p "$OUT_BASE" "$LOGS"
say() { echo "[$(date -u +%m-%d\ %H:%M) UTC] $*"; }
die() { say "멈춤: $*"; exit 1; }
aside() {   # 덜 끝난 폴더를 지우지 않고 옆으로 (이름만 바꿈)
    [[ -e "$1" ]] || return 0
    local to="$1.stopped_$(date -u +%m%d_%H%M%S)"
    mv "$1" "$to"; say "  덜 끝난 폴더를 옆으로 옮김: $to"
}
ok_json() { [[ -f "$1" ]] && "$PYTHON" -c "import json,sys; sys.exit(0 if json.load(open('$1'))['ok'] else 1)" 2>/dev/null; }

say "VERSION $VERSION · K $KS · 전처리 $PRE (읽기만) · 비교 대상 $BASE_C2 (읽기만) · 새 결과 $OUT_BASE · 로그 $LOGS"
[[ -f "$INPUT/article_master.parquet" ]] || die "전처리 결과가 없습니다: $INPUT"
grep -qs CANDIDATES_CHECK_PASSED "$OLD_EXP/compare_candidates.txt" || die "비교할 기존 후보가 없습니다: $OLD_EXP"
for s in $SEEDS; do
    [[ -f "$BASE_C2/transformer/a0p5_g1_seed$s/test_metrics.json" ]] || die "비교 대상 Test 결과가 없습니다: $BASE_C2/transformer/a0p5_g1_seed$s"
done
CATARG=(); [[ -f "$CATMAP" ]] && CATARG=(--category-mapping "$CATMAP")

run_k() {
    local K="$1"
    [[ "$K" =~ ^[1-9][0-9]*$ ]] || die "K 는 1 이상 정수: $K"
    local tag="${VERSION}_k$K" VAR="a0p5_gk$K"
    local C2="$OUT_BASE/$tag"
    local RQ="$RQ_BASE/kfixed_${tag}_lu0.05_m0.5_s42" EXP="kfixed_${tag}_s42"
    say "==== $tag (변형 $VAR)"

    # ---- 1. C2 (모든 카테고리 k_c = min(K, 사건 수)) + 새 기사 C2
    if [[ -f "$C2/shared/new_events_summary.json" ]]; then say "1. C2 이미 있음"; else
        aside "$C2"; say "1. C2 만들기"
        "$PYTHON" "$HERE/build_c2_kfixed.py" --input-dir "$INPUT" --raw-dir "$RAW" --out-root "$C2" \
            --alphas "$ALPHA" --k-per-category "$K" "${CATARG[@]}" > "$LOGS/build_k$K.log" 2>&1 \
            || die "build_c2 실패 ($LOGS/build_k$K.log)"
        [[ -f "$C2/$VAR/summary.json" ]] || die "$C2/$VAR 가 없습니다"
        "$PYTHON" "$CENTER/assign_new_articles.py" --input-dir "$INPUT" --c2-root "$C2" \
            > "$LOGS/assign_k$K.log" 2>&1 || die "새 기사 C2 실패 ($LOGS/assign_k$K.log)"
    fi
    "$PYTHON" - "$C2/$VAR" <<'EOF'
import json, sys
import polars as pl
d = sys.argv[1]
s = json.load(open(f"{d}/summary.json", encoding="utf-8"))
ck = pl.read_parquet(f"{d}/category_k.parquet")
low = ck.filter(pl.col("k_c") < s["k_per_category"])
print(f"   C2 개수 {s['k_total']} (카테고리 {ck.height}개 × 최대 {s['k_per_category']}), 사건 수가 적어 덜 받은 카테고리 {low.height}개"
      + (": " + ", ".join(f"{r['category'] or r['model_category_id']} {r['k_c']}" for r in low.iter_rows(named=True)) if low.height else ""))
print(f"   빈 C2 {s['empty_codes']}, 코드당 기사 (최소 · 중앙 · 최대) {s['articles_per_code']['min']} · {s['articles_per_code']['median']:g} · {s['articles_per_code']['max']}, "
      f"C2가 설명한 분산 {s['variance_explained_by_c2']:.3f}")
EOF
    [[ "${STOP_AFTER:-}" == "c2" ]] && return 0

    # ---- 2. RQ-VAE → SID → 후보
    if ok_json "$RQ/c2fixed_check.json"; then say "2. RQ-VAE 이미 끝남"; else
        aside "$RQ"; say "2. RQ-VAE (seed 42, 처음부터)"
        INPUT_DIR="$INPUT" C2_ROOT="$C2" C2_VARIANT="$VAR" SEED=42 OUT_DIR="$RQ" bash "$CENTER/run_c2fixed_rqvae.sh" \
            > "$LOGS/rqvae_k$K.log" 2>&1 || die "RQ-VAE 실패 ($LOGS/rqvae_k$K.log)"
    fi
    if grep -qs ALL_GEN_SID_TESTS_PASSED "$C2/sid/${VAR}_s42/test_gen_sid.txt"; then say "3. SID 이미 끝남"; else
        aside "$C2/sid/${VAR}_s42"; say "3. SID"
        INPUT_DIR="$INPUT" C2_ROOT="$C2" C2_VARIANT="$VAR" SEED=42 RQ_DIR="$RQ" bash "$CENTER/run_c2fixed_sid.sh" \
            > "$LOGS/sid_k$K.log" 2>&1 || die "SID 실패 ($LOGS/sid_k$K.log)"
    fi
    if grep -qs CANDIDATES_CHECK_PASSED "$PRE/experiments/$EXP/compare_candidates.txt"; then say "4. 후보 이미 끝남"; else
        aside "$PRE/experiments/$EXP"; say "4. 후보 (기존 K 비례 후보와 비교)"
        PRE_DIR="$PRE" C2_ROOT="$C2" C2_VARIANT="$VAR" SEED=42 EXP="$EXP" OLD_DIR="$OLD_EXP" \
            bash "$CENTER/run_c2fixed_candidates.sh" > "$LOGS/candidates_k$K.log" 2>&1 || die "후보 실패 ($LOGS/candidates_k$K.log)"
    fi

    # ---- 3. Transformer select seed 3개 → Test 한 번 (고르는 단계 없음: 정해 둔 설정)
    for s in $SEEDS; do
        local out="$C2/transformer/${VAR}_seed$s"
        if [[ -f "$out/val_summary.json" ]]; then say "5. Transformer seed $s 이미 끝남"; continue; fi
        aside "$out"; say "5. Transformer seed $s (V1 gin 그대로)"
        PHASE=select PRE_DIR="$PRE" C2_ROOT="$C2" C2_VARIANT="$VAR" EXP="$EXP" SEED="$s" OUT_DIR="$out" \
            bash "$CENTER/run_c2fixed_transformer.sh" > "$LOGS/tf_select_k${K}_s$s.log" 2>&1 \
            || die "Transformer seed $s 실패 ($LOGS/tf_select_k${K}_s$s.log)"
        say "   $(grep 'Validation 앞 절반' "$LOGS/tf_select_k${K}_s$s.log" | sed 's/^ *//')"
    done
    local CHOICE="$C2/transformer/final_choice.txt"
    if [[ ! -f "$CHOICE" ]]; then
        printf '%s\n# K 고정 실험: 고르지 않고 정해 둔 설정 (C2 고정 튜닝 전과 같음). Test 는 seed 3개 한 번씩\n' "$VAR" > "$CHOICE"
    fi
    for s in $SEEDS; do
        local out="$C2/transformer/${VAR}_seed$s"
        if [[ -f "$out/test_metrics.json" ]]; then say "6. Test seed $s 이미 끝남"; continue; fi
        say "6. Test seed $s"
        PHASE=test PRE_DIR="$PRE" C2_ROOT="$C2" C2_VARIANT="$VAR" EXP="$EXP" SEED="$s" OUT_DIR="$out" \
            bash "$CENTER/run_c2fixed_transformer.sh" > "$LOGS/tf_test_k${K}_s$s.log" 2>&1 \
            || die "Test seed $s 실패 ($LOGS/tf_test_k${K}_s$s.log)"
    done
}

for K in $KS; do run_k "$K"; done
[[ "${STOP_AFTER:-}" == "c2" ]] && { say "STOP_AFTER=c2 → 여기서 멈춤"; exit 0; }

say "7. 요약 (K 비례 128 = 지금 방식과 비교)"
"$PYTHON" - "$VERSION" "$BASE_C2" "$OUT_BASE" "$KS" <<'EOF' | tee "$LOGS/summary.txt"
import json, statistics as st, sys, time
from pathlib import Path
ver, base, out_base, ks = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4].split()
def get(c2root, var):
    r = []
    for s in (42, 123, 2026):
        p = c2root / "transformer" / f"{var}_seed{s}"
        if not (p / "test_metrics.json").exists():
            return None
        r.append((s, json.loads((p / "test_metrics.json").read_text()), json.loads((p / "val_summary.json").read_text())))
    return r
rows = [("K 비례 (합 128)", base, "a0p5_g1")] + [(f"K = {k} 고정", out_base / f"{ver}_k{k}", f"a0p5_gk{k}") for k in ks]
res = {}
for name, root, var in rows:
    r = get(root, var)
    if r is None:
        print(f"{name}: 결과 없음 ({root})"); continue
    t = [m["top1_accuracy"] * 100 for _, m, _ in r]
    q = {"test_top1_mean": st.mean(t), "test_top1_sd": st.stdev(t),
         "val_top1_mean": st.mean(x["validation_top1"] * 100 for _, _, x in r),
         **{f"test_{k}_mean": st.mean(m[k] for _, m, _ in r) for k in ("auc", "mrr", "ndcg@5")},
         "per_seed_top1": dict(zip((s for s, _, _ in r), t)),
         "k_total": json.loads((root / var / "summary.json").read_text())["k_total"]}
    res[name] = q
    print(f"{name:14s} C2 {q['k_total']:>3}개 · test Top-1 {q['test_top1_mean']:.2f}% ± {q['test_top1_sd']:.2f} · Validation {q['val_top1_mean']:.2f}%"
          f" · AUC {q['test_auc_mean']:.4f} · MRR {q['test_mrr_mean']:.4f} · nDCG@5 {q['test_ndcg@5_mean']:.4f}")
b = res.get("K 비례 (합 128)")
if b:
    for name, q in res.items():
        if name != "K 비례 (합 128)":
            print(f"차이 ({name} − K 비례): {q['test_top1_mean'] - b['test_top1_mean']:+.2f}%")
out = out_base / f"{ver}_summary_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}.json"
out.write_text(json.dumps({"version": ver, "base": str(base), "results": res}, ensure_ascii=False, indent=2))
print(f"저장: {out}")
EOF
say "KFIXED_ALL_DONE $VERSION"
