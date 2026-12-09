#!/usr/bin/env bash
# NAML (Microsoft Recommenders 공개 코드, 모델 수정 없음) 를 우리 1pos4neg 로: 변환 → 그리드서치 → seed 3개. (교수님 12/3)
#   RUN=h CUDA_VISIBLE_DEVICES=0 nohup bash experiments/v2_yeomin_rerun/9_naml.sh > ~/minji/v2_naml_h.log 2>&1 &
#
# NRMS(9_nrms.sh)와 같은 환경 · 같은 fastText · 같은 그리드 (lr 5e-5 · 1e-4 · 2e-4 × dropout 0.1 · 0.2 · 0.3, seed 42 → 최종 123 · 2026).
# 설정은 공개 코드 MIND 예제(naml.yaml) 그대로: 제목 30단어 · 본문 50단어 · CNN 필터 400 · 창 3 · 카테고리 임베딩 100 · history 50.
# 기사 텍스트 (TEXT 로 고름. 카테고리 칸 = category 는 둘 다 같고, 하위 카테고리 칸은 SUBCAT 으로 고름):
#   TEXT=a (기본, 교수님 12/4 결정)  제목 칸 = 제목 + 부제목 (30단어), 본문 칸 = 본문 (앞 50단어)   → 폴더 끝에 _a
#   TEXT=b (12/4 이전 방식)          제목 칸 = 제목, 본문 칸 = 부제목 + 본문 (앞 50단어)          → 폴더 이름 그대로
#
#   RUN   h(기본) | r | v1   어느 실험의 1pos4neg 행을 쓸지 (NAML 은 SID 를 안 쓴다)
#         c2fixed_<변형>_s<seed> (예: c2fixed_a0p5_g1_s42)  C2 고정 SID 로 만든 후보 = $PRE/experiments/<RUN>/ (12/9)
#   SUBCAT  하위 카테고리 칸에 넣을 것 (EB-NeRD 는 기사마다 0~5개, 넓은 → 좁은 순서)
#           last  (기본, 12/4 저녁 결정) 마지막 = 가장 좁은 분류. MIND 하위 카테고리와 뜻이 같다 → 폴더 끝에 _sublast
#           first (12/4 저녁 이전 방식) 첫 번째 = 가장 넓은 분류 → 폴더 이름 그대로
#   BODY_SIZE  본문 칸 단어 수. 50(기본) = 공개 코드 MIND 설정. 300 = 저자 공개 코드 설정 (원 논문 데이터는 실제 본문).
#              50 이 아니면 결과 폴더 이름 끝에 _b<값> 이 붙는다 (기본 결과와 섞이지 않음).
#   LR · DROPOUT  둘 다 주면 그리드 없이 이 설정 하나만 seed 42 · 123 · 2026 으로 돈다 (예: H 에서 고른 설정을 R 행에).
#              결과 폴더 이름 끝에 _fix 가 붙는다 (전체 그리드 결과와 섞이지 않음).
#   HIS_SIZE history 최근 몇 개 (기본 50). 50 이 아니면 결과 폴더 이름에 _hist<값> 이 붙는다 (변환 폴더는 50 과 같이 씀:
#            변환에는 history 전체가 들어가고 공개 반복자가 최근 N개로 자른다). 예: 히스토리 5 = HIS_SIZE=5 LR=.. DROPOUT=..
#   NRMS_PY  기본 ~/minji/nrms_env/bin/python     FT  기본 ~/minji/fasttext/cc.da.300.vec.gz
#   PARALLEL 동시 실행 수 (기본 2)                 (테스트용) LIMIT=<행 수>, EPOCHS=<n>
# 결과: $V2/naml/mind_<RUN>[_a][_sublast][_b<BODY_SIZE>]/ (변환), $V2/naml/<RUN>[_a][_sublast][_b<BODY_SIZE>]/grid/…, final/…, summary.csv, summary.json
# NAML + 인기 + 나이 (끝난 뒤): python experiments/v2_yeomin_rerun/popularity_window.py --runs h \
#     --pred-template '{v2}/naml/{run}_a_sublast/final/best_seed{seed}/{split}_candidate_scores.parquet' --out-name naml_a_window
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

RUN="${RUN:-h}"; NRMS_PY="${NRMS_PY:-$HOME/minji/nrms_env/bin/python}"; FT="${FT:-$HOME/minji/fasttext/cc.da.300.vec.gz}"
PARALLEL="${PARALLEL:-2}"
HIS_SIZE="${HIS_SIZE:-50}"
[[ "$HIS_SIZE" =~ ^[1-9][0-9]*$ ]] || die "HIS_SIZE 는 양의 정수"
HS=""; [[ "$HIS_SIZE" != "50" ]] && HS="_hist$HIS_SIZE"
BODY_SIZE="${BODY_SIZE:-50}"
[[ "$BODY_SIZE" =~ ^[1-9][0-9]*$ ]] || die "BODY_SIZE 는 양의 정수"
BS=""; [[ "$BODY_SIZE" != "50" ]] && BS="_b$BODY_SIZE"
SUBCAT="${SUBCAT:-last}"
case "$SUBCAT" in
    last)  SC="_sublast"; SUBCAT_DESC="하위 카테고리 = 마지막 (가장 좁은 분류)" ;;
    first) SC="";         SUBCAT_DESC="하위 카테고리 = 첫 번째 (가장 넓은 분류)" ;;
    *) die "SUBCAT 은 last, first" ;;
esac
TEXT="${TEXT:-a}"
case "$TEXT" in
    a) VIEW=naml_a; TX="_a"; TEXT_DESC="제목 칸 = 제목 + 부제목, 본문 칸 = 본문" ;;
    b) VIEW=naml;   TX="";   TEXT_DESC="제목 칸 = 제목, 본문 칸 = 부제목 + 본문" ;;
    *) die "TEXT 는 a, b" ;;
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
DATA="$V2/naml/mind_${RUN}${TX}${SC}${BS}${LIMIT:+_limit$LIMIT}"
ROOT="$V2/naml/${RUN}${TX}${SC}${BS}${LIMIT:+_limit$LIMIT}${HS}"
if [[ -n "${LR:-}${DROPOUT:-}" ]]; then
    [[ -n "${LR:-}" && -n "${DROPOUT:-}" ]] || die "LR 과 DROPOUT 은 함께 준다"
    ROOT="${ROOT}_fix"; SETTING="lr $LR · dropout $DROPOUT 고정 (그리드 없음)"
else
    SETTING="그리드서치 9개"
fi

echo "== NAML (Microsoft Recommenders): 행 $RUN · $TEXT_DESC · $SUBCAT_DESC · 본문 칸 $BODY_SIZE 단어 → $ROOT"
[[ -x "$NRMS_PY" ]] || die "TensorFlow 환경이 없습니다: $NRMS_PY (9_nrms.sh 준비 1)"
"$NRMS_PY" -c "import tensorflow as tf, sys; g=tf.config.list_physical_devices('GPU'); print('TF', tf.__version__, 'GPU', g); sys.exit(0 if g or '${ALLOW_CPU:-0}'=='1' else 1)" \
    || die "TensorFlow 가 GPU 를 못 찾았습니다"
for f in "$TRAIN" "$VAL" "$TEST" "$REPO_ROOT/data/raw/articles.parquet" "$FT"; do [[ -f "$f" ]] || die "없음: $f"; done

if [[ ! -f "$DATA/vocab_stats.json" ]]; then
    [[ -e "$DATA" ]] && die "$DATA 가 끝나지 않은 채 있습니다 (지우고 다시)"
    echo "-- MIND 형식으로 변환 ($TEXT_DESC · 카테고리 · 하위 카테고리)"
    "$NRMS_PY" "$T/prepare_mind.py" --train "$TRAIN" --validation "$VAL" --test "$TEST" \
        --articles "$REPO_ROOT/data/raw/articles.parquet" --fasttext "$FT" --out "$DATA" --view "$VIEW" --subcat "$SUBCAT" --body-size "$BODY_SIZE" ${LIMIT:+--limit "$LIMIT"}
else
    echo "-- 변환 결과 있음: $DATA"
fi
mkdir -p "$ROOT"
provenance "$ROOT" "run         $RUN (NAML, Microsoft Recommenders @cc47866, TEXT=$TEXT: $TEXT_DESC, $SUBCAT_DESC, 본문 칸 $BODY_SIZE)" "data        $DATA" "train       $TRAIN" "validation  $VAL" "test        $TEST" "fasttext    $FT" "setting     $SETTING" "his_size    $HIS_SIZE"
echo "-- $SETTING (seed 42) → 최종 seed 123 · 2026"
"$NRMS_PY" "$T/grid_nrms.py" --model naml --data "$DATA" --root "$ROOT" --python "$NRMS_PY" --parallel "$PARALLEL" ${EPOCHS:+--epochs "$EPOCHS"} ${LR:+--lrs "$LR"} ${DROPOUT:+--dropouts "$DROPOUT"} --his-size "$HIS_SIZE"
echo "== 완료: $ROOT/summary.csv"
