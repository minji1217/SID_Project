#!/usr/bin/env bash
# R 행 실험 3개를 사람이 없어도 차례로 돌린다 (12/4). H 에서 고른 설정(lr · dropout)을 그대로 R 행에 쓴다.
#   CUDA_VISIBLE_DEVICES=0 nohup bash experiments/v2_yeomin_rerun/9_r_chain.sh > ~/minji/v2_r_chain2.log 2>&1 &
# (12/4 저녁: NAML 하위 카테고리를 마지막으로 바꾸면서 다시 시작. 처음 로그는 v2_r_chain.log)
#
# 순서
#   1) NRMS 제목+부제목 H 가 끝나기를 기다림 (nrms/h_ts/summary.json)
#   2) NRMS 제목 R     설정 = nrms/h/summary.json 의 chosen      → nrms/r_fix
#   3) NRMS 제목+부제목 R  설정 = nrms/h_ts/summary.json 의 chosen   → nrms/r_ts_fix
#   4) NAML (A, 하위 카테고리 = 마지막) H 가 끝나기를 기다림 (naml/h_a_sublast/summary.json)
#   5) NAML (A, 하위 카테고리 = 마지막) R  설정 = naml/h_a_sublast/summary.json 의 chosen → naml/r_a_sublast_fix
#   각 단계는 앞 단계가 실패해도 다음으로 넘어가고, 로그 끝에 단계별 결과를 모아 적는다.
#
# 디스크: MIND 변환 폴더(mind_*)는 결과가 아니라 입력이라 같은 스크립트로 똑같이 다시 만들 수 있다.
#   CLEAN=1(기본) 이면 "그 변환을 쓰는 실행이 끝난(summary.json 있음)" 변환 폴더만 지운다. 결과 폴더는 지우지 않는다.
#   CLEAN=0 이면 아무것도 지우지 않는다.
# 로그: 단계마다 ~/minji/v2_<이름>.log
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

CLEAN="${CLEAN:-1}"
WAIT_SEC="${WAIT_SEC:-300}"
NRMS_PY="${NRMS_PY:-$HOME/minji/nrms_env/bin/python}"
LOGDIR="${LOGDIR:-$HOME/minji}"
S="$REPO_ROOT/experiments/v2_yeomin_rerun"
declare -a RESULT=()

now() { TZ=Asia/Seoul date +"%m/%d %H:%M KST"; }
say() { echo "[$(now)] $*"; }

wait_for() {   # $1 = 기다릴 파일, $2 = 설명
    say "기다림: $2 ($1)"
    until [[ -f "$1" ]]; do sleep "$WAIT_SEC"; done
    say "끝남 확인: $2"
}

chosen() {     # $1 = summary.json → "lr dropout"
    "$NRMS_PY" -c "import json,sys; c=json.load(open(sys.argv[1]))['chosen']; print(f\"{c['lr']:g} {c['dropout']:g}\")" "$1"
}

clean_mind() { # $1 = 변환 폴더, $2 = 그 변환을 쓰는 실행의 summary.json
    [[ "$CLEAN" == "1" ]] || return 0
    if [[ -d "$1" && -f "$2" ]]; then
        say "변환 폴더 지움 (다시 만들 수 있는 입력, 실행 끝남): $1 ($(du -sh "$1" | cut -f1))"
        rm -rf -- "$1"
    fi
    say "디스크 남은 자리: $(df -h --output=avail "$HOME" | tail -1 | tr -d ' ')"
}

step() {       # $1 = 이름, $2 = 로그 이름, 나머지 = 환경변수 + 스크립트
    local nm="$1" log="$LOGDIR/v2_$2.log"; shift 2
    say "시작: $nm → $log"
    if env "$@" > "$log" 2>&1; then
        RESULT+=("성공  $nm")
        say "성공: $nm"; grep -E "^최종 lr" "$log" | tail -1
    else
        RESULT+=("실패  $nm (로그 $log)")
        say "실패: $nm (로그 $log 끝부분)"; tail -5 "$log"
    fi
}

say "== R 행 실험 체인 시작 (CLEAN=$CLEAN)"
say "디스크 남은 자리: $(df -h --output=avail "$HOME" | tail -1 | tr -d ' ')"

# --- NRMS: 제목 + 부제목 H 가 끝난 뒤 ---
wait_for "$V2/nrms/h_ts/summary.json" "NRMS 제목+부제목 H"
clean_mind "$V2/nrms/mind_h" "$V2/nrms/h/summary.json"
clean_mind "$V2/nrms/mind_h_ts" "$V2/nrms/h_ts/summary.json"

if read -r LR DO < <(chosen "$V2/nrms/h/summary.json"); then
    say "NRMS 제목 H 에서 고른 설정: lr $LR · dropout $DO"
    step "NRMS 제목 R (lr $LR · dropout $DO)" nrms_r_fix \
        RUN=r TEXT=title LR="$LR" DROPOUT="$DO" PARALLEL=1 bash "$S/9_nrms.sh"
    clean_mind "$V2/nrms/mind_r" "$V2/nrms/r_fix/summary.json"
else
    RESULT+=("실패  NRMS 제목 R (nrms/h/summary.json 에서 설정을 못 읽음)")
fi

if read -r LR DO < <(chosen "$V2/nrms/h_ts/summary.json"); then
    say "NRMS 제목+부제목 H 에서 고른 설정: lr $LR · dropout $DO"
    step "NRMS 제목+부제목 R (lr $LR · dropout $DO)" nrms_ts_r_fix \
        RUN=r TEXT=title_subtitle LR="$LR" DROPOUT="$DO" PARALLEL=1 bash "$S/9_nrms.sh"
    clean_mind "$V2/nrms/mind_r_ts" "$V2/nrms/r_ts_fix/summary.json"
else
    RESULT+=("실패  NRMS 제목+부제목 R (nrms/h_ts/summary.json 에서 설정을 못 읽음)")
fi

# --- NAML (A, 하위 카테고리 = 마지막): H 가 끝난 뒤 (NAML 둘을 같이 돌리면 GPU 메모리가 모자라서 기다린다) ---
wait_for "$V2/naml/h_a_sublast/summary.json" "NAML (A, 하위 마지막) H"
clean_mind "$V2/naml/mind_h_a_sublast" "$V2/naml/h_a_sublast/summary.json"

if read -r LR DO < <(chosen "$V2/naml/h_a_sublast/summary.json"); then
    say "NAML (A, 하위 마지막) H 에서 고른 설정: lr $LR · dropout $DO"
    step "NAML (A, 하위 마지막) R (lr $LR · dropout $DO)" naml_a_sublast_r_fix \
        RUN=r TEXT=a SUBCAT=last LR="$LR" DROPOUT="$DO" PARALLEL=1 bash "$S/9_naml.sh"
    clean_mind "$V2/naml/mind_r_a_sublast" "$V2/naml/r_a_sublast_fix/summary.json"
else
    RESULT+=("실패  NAML (A, 하위 마지막) R (naml/h_a_sublast/summary.json 에서 설정을 못 읽음)")
fi

say "== 체인 끝. 단계별 결과:"
printf '  %s\n' "${RESULT[@]}"
