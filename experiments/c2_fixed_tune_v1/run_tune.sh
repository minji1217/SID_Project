#!/usr/bin/env bash
# C2 고정 튜닝 실험: (A) C2 설정 5개 추가 → 9개 중 고르기 → (B) Transformer lr · dropout 그리드 → seed 3개 → Test 한 번.
# 지금 결과(c2_fixed_v1 아래 모든 것, final_choice.txt)는 읽기만 하고 고치지 않는다. 새 결과는 TUNE_ROOT 와
# data/output/rqvae/c2tune_* , <PRE>/experiments/c2tune_* 에만 쓴다.
#
#   cd ~/minji/SID_Project            (claude/c2-fixed-tune 브랜치를 꺼낸 폴더)
#   nohup bash experiments/c2_fixed_tune_v1/run_tune.sh > ~/minji/c2tune.log 2>&1 &
#
# 중간에 멈춰도 다시 실행하면 끝난 단계는 건너뛴다 (끝까지 된 결과만 "끝남"으로 본다).
# 덜 끝난 폴더가 남아 있으면 지우지 않고 <폴더>.stopped_<UTC 시각> 로 이름만 바꿔 옆에 두고 그 단계를 다시 한다.
#
# 환경변수: INPUT_DIR · RAW_DIR · TUNE_ROOT(기본 data/output/c2_tune) · LOG_DIR(기본 ~/minji/c2tune_logs) · PYTHON
#           STOP_AFTER=A  이면 C2 설정 고르기까지만
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CENTER="$(cd "${CENTER_DIR:-$HERE/../c2_fixed_center_v1}" && pwd)"   # CENTER_DIR 은 흐름 시험용
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
INPUT="$(realpath -m "${INPUT_DIR:-$REPO_ROOT/data/output/fixedcluster_v1/exports/rqvae_inputs}")"
RAW="$(realpath -m "${RAW_DIR:-$REPO_ROOT/data/raw}")"
PRE="$(realpath -m "${PRE_DIR:-$REPO_ROOT/data/output/fixedcluster_v1}")"
OLD="$(realpath -m "${OLD_ROOT:-$REPO_ROOT/data/output/c2_fixed_v1}")"
TUNE="$(realpath -m "${TUNE_ROOT:-$REPO_ROOT/data/output/c2_tune}")"
RQ_BASE="$(realpath -m "${RQ_BASE:-$REPO_ROOT/data/output/rqvae}")"
LOGS="$(realpath -m "${LOG_DIR:-$HOME/minji/c2tune_logs}")"
PYTHON="${PYTHON:-python}"
export PYTHON
mkdir -p "$TUNE" "$LOGS"
say() { echo "[$(date -u +%m-%d\ %H:%M) UTC] $*"; }
die() { say "멈춤: $*"; exit 1; }
aside() {   # 덜 끝난 폴더를 지우지 않고 옆으로 (이름만 바꿈)
    [[ -e "$1" ]] || return 0
    local to="$1.stopped_$(date -u +%m%d_%H%M%S)"
    mv "$1" "$to"; say "  덜 끝난 폴더를 옆으로 옮김: $to"
}
ok_json() { [[ -f "$1" ]] && "$PYTHON" -c "import json,sys; sys.exit(0 if json.load(open('$1'))['ok'] else 1)" 2>/dev/null; }

say "TUNE_ROOT $TUNE · 기존 결과 $OLD (읽기만) · 로그 $LOGS"
[[ -f "$OLD/transformer/final_choice.txt" ]] || die "기존 결과가 없습니다: $OLD"

# ---------------------------------------------------------------- A-1. 새 C2 만들기 + 새 기사 C2
build() {   # $1 = k 폴더 이름, $2 = k_total, $3 = γ, $4.. = --alphas 값들
    local kd="$1" kt="$2" g="$3"; shift 3
    local root="$TUNE/$kd"
    if [[ -f "$root/shared/new_events_summary.json" ]]; then say "C2 $kd 이미 있음 (건너뜀)"; return; fi
    if [[ -d "$root" ]]; then   # build_c2 가 덜 끝났거나 새 기사 C2 가 덜 끝났으면 통째로 옆으로
        local n_ok; n_ok=$(find "$root" -mindepth 2 -maxdepth 2 -name summary.json -path "$root/a*_g*/*" | wc -l)
        if [[ $n_ok -ne $# || -e "$root/shared/new_article_events.parquet" ]]; then aside "$root"; fi
    fi
    if [[ ! -d "$root" ]]; then
        say "C2 만들기: $kd (k_total $kt, α $*, γ $g)"
        "$PYTHON" "$CENTER/build_c2.py" --input-dir "$INPUT" --raw-dir "$RAW" --out-root "$root" \
            --alphas "$@" --gammas "$g" --k-total "$kt" > "$LOGS/build_$kd.log" 2>&1 || die "build_c2 실패 ($LOGS/build_$kd.log)"
    fi
    say "새 기사 C2: $kd"
    "$PYTHON" "$CENTER/assign_new_articles.py" --input-dir "$INPUT" --c2-root "$root" \
        > "$LOGS/assign_$kd.log" 2>&1 || die "assign_new_articles 실패 ($LOGS/assign_$kd.log)"
}
build k128 128 1 0 0.25
build k256 256 1 0.5
build k128g1p5 128 1.5 0.5 0.25

# ---------------------------------------------------------------- A-2. 새 설정 5개: RQ-VAE → SID → 후보 → Transformer (seed 42, 지금 설정)
pipeline() {   # $1 = k 폴더, $2 = 변형
    local kd="$1" v="$2" tag="$1_$2"
    local root="$TUNE/$kd" rq="$RQ_BASE/c2tune_${1}_${2}_lu0.05_m0.5_s42" exp="c2tune_${1}_${2}_s42"
    if ok_json "$rq/c2fixed_check.json"; then say "$tag RQ-VAE 이미 끝남"; else
        aside "$rq"; say "$tag RQ-VAE"
        C2_ROOT="$root" C2_VARIANT="$v" SEED=42 OUT_DIR="$rq" bash "$CENTER/run_c2fixed_rqvae.sh" \
            > "$LOGS/rq_$tag.log" 2>&1 || die "$tag RQ-VAE 실패 ($LOGS/rq_$tag.log)"
    fi
    if grep -qs ALL_GEN_SID_TESTS_PASSED "$root/sid/${v}_s42/test_gen_sid.txt"; then say "$tag SID 이미 끝남"; else
        aside "$root/sid/${v}_s42"; say "$tag SID"
        C2_ROOT="$root" C2_VARIANT="$v" SEED=42 RQ_DIR="$rq" bash "$CENTER/run_c2fixed_sid.sh" \
            > "$LOGS/sid_$tag.log" 2>&1 || die "$tag SID 실패 ($LOGS/sid_$tag.log)"
    fi
    if grep -qs CANDIDATES_CHECK_PASSED "$PRE/experiments/$exp/compare_candidates.txt"; then say "$tag 후보 이미 끝남"; else
        aside "$PRE/experiments/$exp"; say "$tag 후보"
        C2_ROOT="$root" C2_VARIANT="$v" SEED=42 EXP="$exp" bash "$CENTER/run_c2fixed_candidates.sh" \
            > "$LOGS/cand_$tag.log" 2>&1 || die "$tag 후보 실패 ($LOGS/cand_$tag.log)"
    fi
    tf_select "$root" "$v" "$exp" 42 "$tag"
}
tf_select() {   # 지금 Transformer 설정으로 select. $1 root $2 변형 $3 EXP $4 seed $5 tag [$6 결과 폴더]
    local out="${6:-$1/transformer/${2}_seed$4}"
    if [[ -f "$out/val_summary.json" ]]; then say "$5 Transformer seed $4 이미 끝남"; return; fi
    aside "$out"; say "$5 Transformer seed $4"
    PHASE=select C2_ROOT="$1" C2_VARIANT="$2" EXP="$3" SEED="$4" OUT_DIR="$out" bash "$CENTER/run_c2fixed_transformer.sh" \
        > "$LOGS/tf_$5_s$4.log" 2>&1 || die "$5 Transformer seed $4 실패 ($LOGS/tf_$5_s$4.log)"
    say "$5 seed $4: $(grep 'Validation 앞 절반' "$LOGS/tf_$5_s$4.log" | sed 's/^ *//')"
}
pipeline k128 a0_g1
pipeline k128 a0p25_g1
pipeline k256 a0p5_g1
pipeline k128g1p5 a0p5_g1p5
pipeline k128g1p5 a0p25_g1p5

# ---------------------------------------------------------------- A-3. C2 설정 고르기 (필요하면 seed 123 · 2026 더)
choose_c2() { "$PYTHON" "$HERE/choose_tune.py" c2 --tune-root "$TUNE" --old-root "$OLD" | tee "$LOGS/choose_c2.txt"; return "${PIPESTATUS[0]}"; }
set +e; choose_c2; rc=$?; set -e
if [[ $rc -eq 2 ]]; then
    for item in $(grep '^NEED_SEEDS' "$LOGS/choose_c2.txt" | cut -d' ' -f2-); do
        tag="${item%%:*}"; s="${item##*:}"
        case "$tag" in
            base_*) v="${tag#base_}"; mkdir -p "$TUNE/base_seeds"   # 기존 폴더에는 쓰지 않는다
                    tf_select "$OLD" "$v" "c2fixed_${v}_s42" "$s" "$tag" "$TUNE/base_seeds/${v}_seed$s" ;;
            k128_*|k256_*|k128g1p5_*) kd="${tag%%_*}"; v="${tag#*_}"; tf_select "$TUNE/$kd" "$v" "c2tune_${kd}_${v}_s42" "$s" "$tag" ;;
            *) die "모르는 설정 $tag" ;;
        esac
    done
    set +e; choose_c2; rc=$?; set -e
fi
[[ $rc -eq 0 && -f "$TUNE/c2_choice.json" ]] || die "C2 설정을 고르지 못했습니다 ($LOGS/choose_c2.txt)"
read -r TAG ROOT VAR EXP < <("$PYTHON" -c "import json; c=json.load(open('$TUNE/c2_choice.json')); print(c['tag'], c['root'], c['variant'], c['exp'])")
say "C2 설정: $TAG"
[[ "${STOP_AFTER:-}" == "A" ]] && { say "STOP_AFTER=A → 여기서 멈춤"; exit 0; }

# ---------------------------------------------------------------- B-1. Transformer lr · dropout 그리드 (seed 42)
grid_run() {   # $1 lr $2 dropout $3 seed $4 phase
    local out="$TUNE/grid/${TAG}_lr$1_do$2_seed$3"
    if [[ "$4" == "select" && -f "$out/val_summary.json" ]]; then say "그리드 lr $1 · dropout $2 · seed $3 이미 끝남"; return; fi
    if [[ "$4" == "test" && -f "$out/test_metrics.json" ]]; then say "Test seed $3 이미 끝남"; return; fi
    [[ "$4" == "select" ]] && aside "$out"
    say "$4: lr $1 · dropout $2 · seed $3"
    mkdir -p "$TUNE/grid"
    PHASE="$4" C2_ROOT="$ROOT" C2_VARIANT="$VAR" EXP="$EXP" SEED="$3" LR="$1" DROPOUT="$2" OUT_DIR="$out" \
        CHOICE_FILE="$TUNE/grid_choice.txt" CHOICE_KEY="$TAG $1 $2" \
        bash "$CENTER/run_c2fixed_transformer.sh" > "$LOGS/grid_$4_lr$1_do$2_s$3.log" 2>&1 \
        || die "$4 lr $1 · dropout $2 · seed $3 실패 ($LOGS/grid_$4_lr$1_do$2_s$3.log)"
    [[ "$4" == "select" ]] && say "  $(grep 'Validation 앞 절반' "$LOGS/grid_$4_lr$1_do$2_s$3.log" | sed 's/^ *//')"
    return 0
}
while read -r lr do; do grid_run "$lr" "$do" 42 select; done < <("$PYTHON" "$HERE/choose_tune.py" grid-list --tune-root "$TUNE")
"$PYTHON" "$HERE/choose_tune.py" grid --tune-root "$TUNE" | tee "$LOGS/choose_grid.txt"
[[ -f "$TUNE/grid_choice.txt" ]] || die "Transformer 설정을 고르지 못했습니다 ($LOGS/choose_grid.txt)"
read -r _ LR DO < "$TUNE/grid_choice.txt"
say "Transformer 설정: lr $LR · dropout $DO"

# ---------------------------------------------------------------- B-2. 고른 설정 seed 123 · 2026 → Test seed 3개
grid_run "$LR" "$DO" 123 select
grid_run "$LR" "$DO" 2026 select
for s in 42 123 2026; do grid_run "$LR" "$DO" "$s" test; done
"$PYTHON" "$HERE/choose_tune.py" summary --tune-root "$TUNE" | tee "$LOGS/summary.txt"
say "TUNE_ALL_DONE"
