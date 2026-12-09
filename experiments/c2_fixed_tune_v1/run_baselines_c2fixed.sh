#!/usr/bin/env bash
# NAML · NRMS 제목 · NRMS 제목+부제목을 C2 고정 후보로 돌린다 (12/9, 방법 A).
# H 에서 고른 lr · dropout 을 그대로 쓰고 그리드 없이 seed 42 · 123 · 2026 만 돈다 (R 때와 같은 방식).
# 짝이 되는 우리 모델 = "C2 고정 · 튜닝 전" (Transformer 도 V1 설정 그대로).
#
#   cd ~/minji/SID_tune
#   CUDA_VISIBLE_DEVICES=0 nohup bash experiments/c2_fixed_tune_v1/run_baselines_c2fixed.sh > ~/minji/c2base_chain.log 2>&1 &
#
# 순서 (GPU 1개라 하나씩)
#   1) NRMS 제목            설정 = nrms/h/summary.json 의 chosen           → nrms/<RUN>_fix
#   2) NRMS 제목+부제목     설정 = nrms/h_ts/summary.json 의 chosen        → nrms/<RUN>_ts_fix
#   3) NAML (A, 하위 마지막) 설정 = naml/h_a_sublast/summary.json 의 chosen → naml/<RUN>_a_sublast_fix
#   RUN 기본 c2fixed_a0p5_g1_s42 (고른 C2 설정 α 0.5 · γ 1 · 128 의 후보 폴더 $PRE/experiments/<RUN>/)
#   이미 끝난 단계(summary.json 있음)는 건너뛴다. 끝나지 않은 결과 폴더가 있으면 그 단계는 9_*.sh 가 멈춘다.
#   앞 단계가 실패해도 다음 단계로 넘어가고, 로그 끝에 단계별 결과를 적는다.
#
# 지우는 것 없음 (MIND 변환 폴더 mind_* 도 남긴다).
# DRY=1 이면 실행하지 않고 할 일만 적는다.
# 로그: 단계마다 ~/minji/c2base_<이름>.log
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../v2_yeomin_rerun/common.sh"

RUN="${RUN:-c2fixed_a0p5_g1_s42}"
NRMS_PY="${NRMS_PY:-$HOME/minji/nrms_env/bin/python}"
LOGDIR="${LOGDIR:-$HOME/minji}"
DRY="${DRY:-0}"
S="$REPO_ROOT/experiments/v2_yeomin_rerun"
declare -a RESULT=()

now() { TZ=Asia/Seoul date +"%m/%d %H:%M KST"; }
say() { echo "[$(now)] $*"; }

chosen() {     # $1 = summary.json → "lr dropout"
    "$NRMS_PY" -c "import json,sys; c=json.load(open(sys.argv[1]))['chosen']; print(f\"{c['lr']:g} {c['dropout']:g}\")" "$1"
}

step() {       # $1 = 이름, $2 = 로그 이름, $3 = 결과 summary.json, 나머지 = 환경변수 + 스크립트
    local nm="$1" log="$LOGDIR/c2base_$2.log" done_json="$3"; shift 3
    if [[ -f "$done_json" ]]; then
        RESULT+=("이미 끝남  $nm ($done_json)"); say "이미 끝남: $nm"; return 0
    fi
    if [[ "$DRY" == "1" ]]; then
        RESULT+=("할 일  $nm"); say "할 일: $nm → $log :: $*"; return 0
    fi
    say "시작: $nm → $log"
    if env "$@" > "$log" 2>&1; then
        RESULT+=("성공  $nm")
        say "성공: $nm"; grep -E "^최종 lr" "$log" | tail -1
    else
        RESULT+=("실패  $nm (로그 $log)")
        say "실패: $nm (로그 $log 끝부분)"; tail -5 "$log"
    fi
}

run_one() {    # $1 = 이름, $2 = 로그 이름, $3 = H summary.json, $4 = 결과 summary.json, $5 = 스크립트, 나머지 = 환경변수
    local nm="$1" lg="$2" hsum="$3" out="$4" sc="$5"; shift 5
    local LR DO
    if read -r LR DO < <(chosen "$hsum"); then
        say "$nm: H 에서 고른 설정 lr $LR · dropout $DO"
        step "$nm (lr $LR · dropout $DO)" "$lg" "$out" RUN="$RUN" "$@" LR="$LR" DROPOUT="$DO" PARALLEL=1 bash "$S/$sc"
    else
        RESULT+=("실패  $nm ($hsum 에서 설정을 못 읽음)")
    fi
}

E="$PRE/experiments/$RUN"
say "== C2 고정 후보로 NAML · NRMS (H 설정 그대로, seed 3개): $E"
[[ -f "$E/split/test_sequences_1pos4neg.parquet" ]] || die "C2 고정 후보가 없습니다: $E"
say "디스크 남은 자리: $(df -h --output=avail "$HOME" | tail -1 | tr -d ' ')"

run_one "NRMS 제목" nrms_title "$V2/nrms/h/summary.json" "$V2/nrms/${RUN}_fix/summary.json" \
    9_nrms.sh TEXT=title
run_one "NRMS 제목+부제목" nrms_ts "$V2/nrms/h_ts/summary.json" "$V2/nrms/${RUN}_ts_fix/summary.json" \
    9_nrms.sh TEXT=title_subtitle
run_one "NAML (A, 하위 마지막)" naml "$V2/naml/h_a_sublast/summary.json" "$V2/naml/${RUN}_a_sublast_fix/summary.json" \
    9_naml.sh TEXT=a SUBCAT=last

say "디스크 남은 자리: $(df -h --output=avail "$HOME" | tail -1 | tr -d ' ')"
say "== 체인 끝. 단계별 결과:"
printf '  %s\n' "${RESULT[@]}"
[[ "$DRY" == "1" ]] || echo "C2BASE_CHAIN_DONE"
