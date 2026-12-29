# c3_combo_v1: c3 비중 줄이기와 흔한 c3 깎기를 함께 쓰기

`S' = c1 + c2 + w · c3 − β · log(c3 Train 정답 횟수 + 1)`

저장된 Validation 점수(기준 모델, seed 3개)만 읽는다. 학습과 GPU 가 필요 없고 test 는 쓰지 않는다.
비중만 줄인 것(β = 0)보다 더 오르는지는 '반씩 나눠 확인' 의 차이로 판단한다. 조합은 고를 값이 많아, 고른 데이터로 다시 재면 늘 같거나 높기 때문이다.

`c3_adjust_v1`, `popularity_c3_v1`, `soft_target_diag_v1`, `v2_yeomin_rerun` 폴더가 나란히 있어야 한다.

```
cd ~/minji/SID_tune
E=data/output/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42
P=data/output/soft_target_diag_v1/valpred
OMP_NUM_THREADS=2 nice -n 10 python <코드 위치>/experiments/c3_combo_v1/measure_c3_combo.py \
    --exp $E --val $E/split/validation_sequences_1pos4neg_half.parquet \
    --pred s42=$P/base_seed42.parquet --pred s123=$P/base_seed123.parquet --pred s2026=$P/base_seed2026.parquet \
    --out data/output/c3_combo_v1/val_base_3seeds.json
```

확인하는 값: Validation 122,404행 · 원래 27.94% · w 0.25 만 29.73% · 비중만의 '반씩 나눠 확인' 29.70%

시험: `python experiments/c3_combo_v1/tests/test_c3_combo_offline.py`
