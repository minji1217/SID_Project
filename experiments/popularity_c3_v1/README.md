# popularity_c3_v1: 기사 인기도와 c3 정답 횟수가 같이 움직이나

Train 에서 정답으로 많이 나온 c3 를 가진 기사가 **노출되는 그때도** 인기 있는 기사인지 잰다.
학습과 GPU 가 필요 없고 읽기만 한다. Validation 만 쓰고 test 는 쓰지 않는다.

| 값 | 뜻 | 바뀌는 단위 |
|---|---|---|
| 인기도 | 노출 직전 12시간 동안 전체 사용자가 그 기사를 클릭한 횟수 | 기사와 시각마다 |
| 코드 횟수 | Train 정답 기사의 c3 (또는 c1,c2) 로 나온 횟수 | 코드마다 고정 |

## 재는 것과 읽는 법

| 번호 | 재는 것 | 관계가 없을 때 | 읽는 법 |
|---|---|---|---|
| 1 | 후보 5개 중 가장 흔한 코드의 기사 = 가장 인기 있는 기사인 비율 | 20% | 훨씬 높으면 같이 움직인다 |
| 2 | 후보 두 개 중 코드가 더 흔한 쪽이 인기도도 높은 비율 (Train 기사끼리, 새 기사끼리도) | 50% | 새 기사끼리가 50% 근처면, 흔한 코드라고 지금 인기 있는 것은 아니다 |
| 3 | 인기도가 비슷한 정답과 오답 중 더 흔한 코드가 정답인 비율, 모델이 더 흔한 코드에 높은 점수를 준 비율 | 50% | 모델 비율이 정답 비율보다 높으면, 인기로 설명되지 않는 쏠림이다 |
| 4 | 가장 흔한 코드 후보를 인기도 순위별로 나눠, 정답인 비율과 모델이 고른 비율 | - | 인기 없는 순위에서도 많이 고르면 번호 때문에 고른 것이다 |

3번에서 '비슷하다' 는 log(1+클릭 수) 차이 0.2 이하 (약 1.2배 이내). 처음에 정한 값이고, 바꾸려면 `--similar`.
함께 움직이는지를 재는 것이라 원인을 증명하지는 않는다.

## 실행

`soft_target_diag_v1/val_bias.py` 와 `v2_yeomin_rerun/analyze_test.py` 의 함수를 그대로 쓰므로 세 폴더가 나란히 있어야 한다.

```
cd ~/minji/SID_tune
E=data/output/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42
P=data/output/soft_target_diag_v1/valpred
OMP_NUM_THREADS=2 nice -n 10 python <코드 위치>/experiments/popularity_c3_v1/measure_popularity_c3.py \
    --exp $E --val $E/split/validation_sequences_1pos4neg_half.parquet --raw data/raw \
    --pred base=$P/base_seed42.parquet --pred soft=$P/lam0.1_seed42.parquet \
    --pred m1=$P/flip_seed42.parquet --pred m2=$P/far_seed42.parquet \
    --out data/output/popularity_c3_v1/val_seed42_12h.json
```

결과 파일이 이미 있으면 멈춘다.

## 파일을 맞게 읽었는지 확인하는 값 (이전 실행 기록)

Validation 122,404행 · Train 정답 232,647개 · 클릭 기록 480,566개 · Top-1 27.93 / 23.83 / 23.78 / 23.84 (기준, 소프트, M1, M2)
인기도 중앙값 정답 132, 오답 41 · 클릭 0 비율 정답 1.39%, 오답 8.16%
4번 c3 '전체' 줄: 120,795행 · 정답 21.40% · 모델이 고름 33.45 / 37.45 / 37.19 / 37.24

시험(가짜 데이터, 손계산과 대조): `python experiments/popularity_c3_v1/tests/test_popularity_c3_offline.py`
