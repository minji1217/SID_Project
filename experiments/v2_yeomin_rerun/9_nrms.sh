#!/usr/bin/env bash
# 오리지널 NRMS (Microsoft Recommenders 공개 코드, 모델 수정 없음) 를 우리 1pos4neg 로: 변환 → 그리드서치 → seed 3개.
#   RUN=h CUDA_VISIBLE_DEVICES=0 nohup bash experiments/v2_yeomin_rerun/9_nrms.sh > ~/minji/v2_nrms_h.log 2>&1 &
#
# 준비 (한 번)
#   1) TensorFlow 2.15 환경 (공개 코드가 TF < 2.16 필요, 지금 PyTorch 환경과 따로):
#      python3.10 -m venv ~/minji/nrms_env
#      ~/minji/nrms_env/bin/pip install "tensorflow[and-cuda]==2.15.*" "git+https://github.com/recommenders-team/recommenders@cc47866b0599721f8544d1cc850a5a1db091acb3" polars pyarrow pandas
#   2) 덴마크어 fastText:  mkdir -p ~/minji/fasttext && wget -c -P ~/minji/fasttext https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.da.300.vec.gz
#
#   RUN   h(기본) | r | v1   어느 실험의 1pos4neg 행을 쓸지 (NRMS 는 SID 를 안 쓴다)
#         c2fixed_<변형>_s<seed> (예: c2fixed_a0p5_g1_s42)  C2 고정 SID 로 만든 후보 = $PRE/experiments/<RUN>/ (12/9)
#   TEXT  title(기본, 제목만) | title_subtitle (제목 + 부제목, 30단어까지. 교수님 12/3)
#         title_subtitle 결과는 이름 끝에 _ts 가 붙은 폴더에 따로 생긴다 (제목만 결과는 그대로)
#   LR · DROPOUT  둘 다 주면 그리드 없이 이 설정 하나만 seed 42 · 123 · 2026 으로 돈다 (예: H 에서 고른 설정을 R 행에).
#              결과 폴더 이름 끝에 _fix 가 붙는다 (전체 그리드 결과와 섞이지 않음).
#   HIS_SIZE history 최근 몇 개 (기본 50). 50 이 아니면 결과 폴더 이름에 _hist<값> 이 붙는다 (변환 폴더는 50 과 같이 씀:
#            변환에는 history 전체가 들어가고 공개 반복자가 최근 N개로 자른다). 예: 히스토리 5 = HIS_SIZE=5 LR=.. DROPOUT=..
#   NRMS_PY  기본 ~/minji/nrms_env/bin/python     FT  기본 ~/minji/fasttext/cc.da.300.vec.gz
#   PARALLEL 동시 실행 수 (기본 2)                 (테스트용) LIMIT=<행 수>, EPOCHS=<n>
# 결과: $V2/nrms/mind_<RUN>[_ts]/ (변환), $V2/nrms/<RUN>[_ts]/grid/…, final/…, summary.csv, summary.json
# NRMS + 인기 + 나이 (끝난 뒤): python experiments/v2_yeomin_rerun/popularity_window.py --runs h \
#     --pred-template '{v2}/nrms/{run}/final/best_seed{seed}/{split}_candidate_scores.parquet' --out-name nrms_window
#   (TEXT=title_subtitle 이면 {run} 뒤에 _ts:  '{v2}/nrms/{run}_ts/final/…' --out-name nrms_ts_window)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

RUN="${RUN:-h}"; NRMS_PY="${NRMS_PY:-$HOME/minji/nrms_env/bin/python}"; FT="${FT:-$HOME/minji/fasttext/cc.da.300.vec.gz}"
PARALLEL="${PARALLEL:-2}"
HIS_SIZE="${HIS_SIZE:-50}"
[[ "$HIS_SIZE" =~ ^[1-9][0-9]*$ ]] || die "HIS_SIZE 는 양의 정수"
HS=""; [[ "$HIS_SIZE" != "50" ]] && HS="_hist$HIS_SIZE"
TEXT="${TEXT:-title}"
case "$TEXT" in
    title) TS="" ;;
    title_subtitle) TS="_ts" ;;
    *) die "TEXT 는 title, title_subtitle" ;;
esac
case "$RUN" in
    v1) D=/home/ubuntu/shared/datasets/ebnerd
        TRAIN="$D/train_sequences_1pos4neg.parquet"; VAL="$D/validation_sequences_1pos4neg_half.parquet"; TEST="$D/test_sequences_1pos4neg.parquet" ;;
    h|r) E="$PRE/experiments/${EXP_PREFIX}${RUN}"
        TRAIN="$E/candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet"
        VAL="$E/split/validation_sequences_1pos4neg_half.parquet"; TEST="$E/split/test_sequences_1pos4neg.parquet" ;;
    c2fixed_*|c2tune_*) E="$PRE/experiments/$RUN"   # C2 고정 SID 로 만든 후보 (같은 스크립트 · 같은 규칙 · 같은 seed)
        [[ -d "$E" ]] || die "후보 폴더가 없습니다: $E"
        TRAIN="$E/candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet"
        VAL="$E/split/validation_sequences_1pos4neg_half.parquet"; TEST="$E/split/test_sequences_1pos4neg.parquet" ;;
    *) die "RUN 은 h, r, v1, c2fixed_<변형>_s<seed>" ;;
esac
T="$REPO_ROOT/experiments/nrms_recommenders_v1"
DATA="$V2/nrms/mind_${RUN}${TS}${LIMIT:+_limit$LIMIT}"
ROOT="$V2/nrms/${RUN}${TS}${LIMIT:+_limit$LIMIT}${HS}"
if [[ -n "${LR:-}${DROPOUT:-}" ]]; then
    [[ -n "${LR:-}" && -n "${DROPOUT:-}" ]] || die "LR 과 DROPOUT 은 함께 준다"
    ROOT="${ROOT}_fix"; SETTING="lr $LR · dropout $DROPOUT 고정 (그리드 없음)"
else
    SETTING="그리드서치 9개"
fi

echo "== NRMS (Microsoft Recommenders): 행 $RUN · 텍스트 $TEXT → $ROOT"
[[ -x "$NRMS_PY" ]] || die "TensorFlow 환경이 없습니다: $NRMS_PY (위 준비 1)"
"$NRMS_PY" -c "import tensorflow as tf, sys; g=tf.config.list_physical_devices('GPU'); print('TF', tf.__version__, 'GPU', g); sys.exit(0 if g or '${ALLOW_CPU:-0}'=='1' else 1)" \
    || die "TensorFlow 가 GPU 를 못 찾았습니다"
for f in "$TRAIN" "$VAL" "$TEST" "$REPO_ROOT/data/raw/articles.parquet" "$FT"; do [[ -f "$f" ]] || die "없음: $f"; done

if [[ ! -f "$DATA/vocab_stats.json" ]]; then
    [[ -e "$DATA" ]] && die "$DATA 가 끝나지 않은 채 있습니다 (지우고 다시)"
    echo "-- MIND 형식으로 변환"
    "$NRMS_PY" "$T/prepare_mind.py" --train "$TRAIN" --validation "$VAL" --test "$TEST" \
        --articles "$REPO_ROOT/data/raw/articles.parquet" --fasttext "$FT" --out "$DATA" --view "$TEXT" ${LIMIT:+--limit "$LIMIT"}
else
    echo "-- 변환 결과 있음: $DATA"
fi
mkdir -p "$ROOT"
provenance "$ROOT" "run         $RUN (NRMS, Microsoft Recommenders @cc47866, 텍스트 $TEXT)" "data        $DATA" "train       $TRAIN" "validation  $VAL" "test        $TEST" "fasttext    $FT" "setting     $SETTING" "his_size    $HIS_SIZE"
echo "-- $SETTING (seed 42) → 최종 seed 123 · 2026"
"$NRMS_PY" "$T/grid_nrms.py" --data "$DATA" --root "$ROOT" --python "$NRMS_PY" --parallel "$PARALLEL" ${EPOCHS:+--epochs "$EPOCHS"} ${LR:+--lrs "$LR"} ${DROPOUT:+--dropouts "$DROPOUT"} --his-size "$HIS_SIZE"
echo "== 완료: $ROOT/summary.csv"
