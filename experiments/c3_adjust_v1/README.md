# c3_adjust_v1: c3 점수만 따로 보고, 깎거나 줄여 보기

저장된 Validation 점수(기준 모델, seed 3개)만 읽는다. 학습과 GPU 가 필요 없고 test 는 쓰지 않는다.

| 번호 | 하는 일 | 읽는 법 |
|---|---|---|
| 1 | 인기도가 비슷한 정답과 오답에서 더 흔한 c3 에 높은 점수를 준 비율을 전체, c1+c2, c3 점수로 각각 잰다 | c3 만 봤을 때 실제 정답 비율보다 높으면 쏠림이 c3 점수에 있다 |
| 2 | c3 점수 깎기: c1 + c2 + c3 − β · log(Train 정답 횟수 + 1) | β = 0 이 원래 점수 |
| 3 | c3 비중 줄이기: c1 + c2 + w · c3 | w = 1 이 원래 점수. 2 가 이것보다 나아야 '흔한 만큼 빼는 것' 의 효과라고 말할 수 있다 |

β 와 w 는 Validation 으로 고르고 같은 Validation 으로 잰다. 그래서 '반씩 나눠 확인' 줄(한쪽 절반에서 고르고 다른 쪽에서 잼)도 함께 본다.

## 실행

`popularity_c3_v1`, `soft_target_diag_v1`, `v2_yeomin_rerun` 폴더가 나란히 있어야 한다.

```
cd ~/minji/SID_tune
E=data/output/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42
P=data/output/soft_target_diag_v1/valpred
OMP_NUM_THREADS=2 nice -n 10 python <코드 위치>/experiments/c3_adjust_v1/measure_c3_adjust.py \
    --exp $E --val $E/split/validation_sequences_1pos4neg_half.parquet --raw data/raw \
    --pred s42=$P/base_seed42.parquet --pred s123=$P/base_seed123.parquet --pred s2026=$P/base_seed2026.parquet \
    --out data/output/c3_adjust_v1/val_base_3seeds.json
```

## 맞게 읽었는지 확인하는 값 (이전 기록)

Validation 122,404행 · s42 의 Top-1 27.93%, seed 3개 평균 27.94%
1번 `c1+c2+c3` 의 s42: 비슷한 쌍 46,246개에서 실제 정답 50.52%, 모델 63.34%

시험: `python experiments/c3_adjust_v1/tests/test_c3_adjust_offline.py`
