#!/usr/bin/env bash
# 공개 TIGER 를 C2 고정 SID · C2 고정 후보로 돌린다 (12/10). H · R · V1 때와 같은 4개:
#   CFG=v1 (우리 Transformer V1 설정에 맞춤) seed 42 · 123 · 2026  → tiger/<RUN>_seed<seed>_v1cfg
#   CFG=ref (공개 구현 설정 그대로)          seed 42              → tiger/<RUN>_seed42
# 앞 체인(NAML · NRMS)이 GPU 를 쓰는 동안은 기다렸다가 시작한다 (WAIT_FOR 파일이 생길 때까지).
#
#   cd ~/minji/SID_tune
#   CUDA_VISIBLE_DEVICES=0 nohup bash experiments/c2_fixed_tune_v1/run_tiger_c2fixed.sh > ~/minji/c2tiger_chain.log 2>&1 &
#
#   RUN      기본 c2fixed_a0p5_g1_s42
#   WAIT_FOR 기본 NAML 마지막 결과 (naml/<RUN>_a_sublast_fix/summary.json). 빈 값이면 기다리지 않음
#   이미 끝난 실행(test_metrics.json 있음)은 건너뛴다. 끝나지 않은 폴더가 있으면 그 실행은 7_tiger_reference.sh 가 멈춘다.
#   지우는 것 없음. DRY=1 이면 할 일만 적는다.
# 로그: 실행마다 ~/minji/c2tiger_<이름>.log
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../v2_yeomin_rerun/common.sh"

RUN="${RUN:-c2fixed_a0p5_g1_s42}"
WAIT_FOR="${WAIT_FOR-$V2/naml/${RUN}_a_sublast_fix/summary.json}"
WAIT_SEC="${WAIT_SEC:-300}"
LOGDIR="${LOGDIR:-$HOME/minji}"
DRY="${DRY:-0}"
S="$REPO_ROOT/experiments/v2_yeomin_rerun"
declare -a RESULT=()

now() { TZ=Asia/Seoul date +"%m/%d %H:%M KST"; }
say() { echo "[$(now)] $*"; }

one() {   # $1 = CFG, $2 = seed
    local cfg="$1" seed="$2" out="$V2/tiger/${RUN}_seed$2" nm log
    [[ "$cfg" == "v1" ]] && out="${out}_v1cfg"
    nm="TIGER $cfg seed $seed"; log="$LOGDIR/c2tiger_${cfg}_s${seed}.log"
    if [[ -f "$out/test_metrics.json" ]]; then RESULT+=("이미 끝남  $nm"); say "이미 끝남: $nm"; return 0; fi
    if [[ "$DRY" == "1" ]]; then RESULT+=("할 일  $nm → $out"); say "할 일: $nm → $out"; return 0; fi
    say "시작: $nm → $log"
    if RUN="$RUN" SEED="$seed" CFG="$cfg" bash "$S/7_tiger_reference.sh" > "$log" 2>&1; then
        RESULT+=("성공  $nm"); say "성공: $nm"; grep -E "Test|test" "$log" | tail -2
    else
        RESULT+=("실패  $nm (로그 $log)"); say "실패: $nm"; tail -5 "$log"
    fi
}

E="$PRE/experiments/$RUN"
say "== C2 고정 후보로 TIGER: $E"
[[ -f "$E/post_rqvae/train_sequences.parquet" && -f "$E/split/test_sequences_1pos4neg.parquet" ]] || die "C2 고정 후보가 없습니다: $E"
if [[ -n "$WAIT_FOR" && "$DRY" != "1" ]]; then
    say "기다림: 앞 체인 끝 ($WAIT_FOR)"
    until [[ -f "$WAIT_FOR" ]]; do sleep "$WAIT_SEC"; done
    say "앞 체인 끝 확인"
fi
say "디스크 남은 자리: $(df -h --output=avail "$HOME" | tail -1 | tr -d ' ')"

for s in 42 123 2026; do one v1 "$s"; done
one ref 42

say "디스크 남은 자리: $(df -h --output=avail "$HOME" | tail -1 | tr -d ' ')"
say "== 체인 끝. 실행별 결과:"
printf '  %s\n' "${RESULT[@]}"
[[ "$DRY" == "1" ]] || echo "C2TIGER_CHAIN_DONE"
