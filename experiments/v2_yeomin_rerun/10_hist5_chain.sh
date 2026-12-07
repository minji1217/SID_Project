#!/usr/bin/env bash
# 히스토리 5 실험 27개를 사람이 없어도 하나씩 차례로 돌린다 (교수님 12/7: 모든 모델이 히스토리 50에서 고른 lr · dropout 그대로).
#   cd ~/minji/SID_Project
#   CUDA_VISIBLE_DEVICES=0 nohup bash experiments/v2_yeomin_rerun/10_hist5_chain.sh > ~/minji/v2_hist5_chain.log 2>&1 &
#
# 세 모델 모두 history 의 최근 N개를 쓴다 (여민 Transformer: history[-N:], Recommenders @cc47866 반복자: history[-his_size:]).
# 1pos4neg · SID 는 히스토리 50 과 같은 파일을 쓴다. 바뀌는 것은 "최근 몇 개를 보느냐" 하나뿐이다.
#
# 순서 (GPU 1개라 하나씩)
#   1) Ours (Transformer)  V1 · H · R × seed 42 · 123 · 2026          설정 = V1 gin 그대로, max_history 만 5  → transformer/<run>_seed<seed>_hist5
#   2) NRMS 제목            H · R   설정 = nrms/h/summary.json 의 chosen    → nrms/h_hist5_fix, nrms/r_hist5_fix
#   3) NRMS 제목+부제목     H · R   설정 = nrms/h_ts/summary.json 의 chosen → nrms/h_ts_hist5_fix, nrms/r_ts_hist5_fix
#   4) NAML (A, 하위 마지막) H · R  설정 = naml/h_a_sublast/summary.json 의 chosen → naml/h_a_sublast_hist5_fix, naml/r_a_sublast_hist5_fix
#   R 은 히스토리 50 때처럼 H 에서 고른 설정을 그대로 쓴다. NRMS · NAML 은 그리드 없이 seed 3개만 돈다.
#   각 단계는 앞 단계가 실패해도 다음으로 넘어가고, 로그 끝에 단계별 결과와 결과 표(collect_hist5.py)를 적는다.
#   이미 끝난 실행은 건너뛰므로, 중간에 멈췄으면 같은 명령으로 다시 시작하면 된다 (끝나지 않은 폴더가 있으면 그 단계는 멈춤 → 확인 후 정리).
#
# 지우는 것 없음. MIND 변환 폴더(mind_*)는 히스토리 50 체인이 지웠으면 처음 한 번 다시 만든다 (같은 스크립트, 같은 결과).
# 로그: 단계마다 ~/minji/v2_hist5_<이름>.log
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

HIST="${HIST:-5}"
NRMS_PY="${NRMS_PY:-$HOME/minji/nrms_env/bin/python}"
LOGDIR="${LOGDIR:-$HOME/minji}"
S="$REPO_ROOT/experiments/v2_yeomin_rerun"
declare -a RESULT=()

now() { TZ=Asia/Seoul date +"%m/%d %H:%M KST"; }
say() { echo "[$(now)] $*"; }

chosen() {     # $1 = summary.json → "lr dropout"
    "$NRMS_PY" -c "import json,sys; c=json.load(open(sys.argv[1]))['chosen']; print(f\"{c['lr']:g} {c['dropout']:g}\")" "$1"
}

step() {       # $1 = 이름, $2 = 로그 이름, 나머지 = 환경변수 + 스크립트
    local nm="$1" log="$LOGDIR/v2_hist${HIST}_$2.log"; shift 2
    say "시작: $nm → $log"
    if env "$@" > "$log" 2>&1; then
        RESULT+=("성공  $nm")
        say "성공: $nm"; grep -E "^최종 lr|top1_accuracy" "$log" | tail -1
    else
        RESULT+=("실패  $nm (로그 $log)")
        say "실패: $nm (로그 $log 끝부분)"; tail -5 "$log"
    fi
}

say "== 히스토리 $HIST 체인 시작"
say "디스크 남은 자리: $(df -h --output=avail "$HOME" | tail -1 | tr -d ' ')"
say "Ours 설정 (V1 gin, 히스토리 50 결과 폴더와 같은지 확인용):"
grep -E "learning_rate|dropout_rate|max_history_length" "$REPO_ROOT/experiments/transformer_v1_config/transformer_ebnerd_v1.gin" | sed 's/^/    /'
for r in v1 h r; do
    g="$V2/transformer/${r}_seed42/transformer.gin"
    [[ -f "$g" ]] && say "  히스토리 50 $r seed42: $(grep -hE '^(train.learning_rate|NewsEncoderDecoderTransformer.dropout_rate)' "$g" | tr '\n' ' ')"
done

# --- 1) Ours (Transformer) ---
for r in v1 h r; do
    for s in 42 123 2026; do
        out="$V2/transformer/${r}_seed${s}_hist${HIST}"
        if [[ -f "$out/test_metrics.json" ]]; then
            say "건너뜀 (이미 끝남): Ours $r seed $s"; RESULT+=("건너뜀 Ours $r seed $s"); continue
        fi
        step "Ours $r seed $s (max_history $HIST)" "tf_${r}_s${s}" \
            RUN="$r" SEED="$s" MAX_HISTORY="$HIST" bash "$S/4_transformer.sh"
    done
done

# --- 2), 3) NRMS ---
for spec in "title:h:제목" "title_subtitle:h_ts:제목+부제목"; do
    IFS=: read -r text hdir label <<< "$spec"
    if read -r LR DO < <(chosen "$V2/nrms/$hdir/summary.json"); then
        say "NRMS $label: 히스토리 50 H 에서 고른 설정 lr $LR · dropout $DO"
        for r in h r; do
            step "NRMS $label $r (lr $LR · dropout $DO · history $HIST)" "nrms_${text}_${r}" \
                RUN="$r" TEXT="$text" HIS_SIZE="$HIST" LR="$LR" DROPOUT="$DO" PARALLEL=1 bash "$S/9_nrms.sh"
        done
    else
        RESULT+=("실패  NRMS $label (nrms/$hdir/summary.json 에서 설정을 못 읽음)")
    fi
done

# --- 4) NAML (A, 하위 카테고리 = 마지막) ---
if read -r LR DO < <(chosen "$V2/naml/h_a_sublast/summary.json"); then
    say "NAML: 히스토리 50 H 에서 고른 설정 lr $LR · dropout $DO"
    for r in h r; do
        step "NAML $r (lr $LR · dropout $DO · history $HIST)" "naml_${r}" \
            RUN="$r" TEXT=a SUBCAT=last HIS_SIZE="$HIST" LR="$LR" DROPOUT="$DO" PARALLEL=1 bash "$S/9_naml.sh"
    done
else
    RESULT+=("실패  NAML (naml/h_a_sublast/summary.json 에서 설정을 못 읽음)")
fi

say "== 체인 끝. 단계별 결과:"
printf '  %s\n' "${RESULT[@]}"
say "== 결과 표 (test, seed 3개 평균)"
"$PYTHON" "$S/collect_hist5.py" "$V2" --hist "$HIST" || say "결과 표 만들기 실패"
