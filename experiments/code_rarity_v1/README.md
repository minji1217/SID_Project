# code_rarity_v1: test 후보 SID 코드가 Train 에서 얼마나 드문지 진단

Transformer 는 c1 · c2 · c3 번호마다 무작위에서 시작하는 임베딩을 학습한다. Train 에서 거의 안 나온 코드는 임베딩이 거의 학습되지 않는다.
코드북 벡터(C2 중심 · C3 코드북, 카테고리 평균 벡터)를 Transformer 입력에 넣는 아이디어를 검토하기 전에,
드문 코드가 test 에 얼마나 있는지, 거기서 더 틀리는지를 학습 없이 확인한다.

- 읽기만 한다. 기존 코드 · 결과는 고치지 않는다. `--out` 이 이미 있으면 멈춘다.
- 입력: 후보 실험 폴더(SID, Train 후보 파일) + Transformer 결과 폴더(seed 3개의 test_candidate_scores.parquet)
- 출력: 코드 단위 (c1,c2) · c3 · (c1,c2,c3) 별로
  1. test 정답 · 오답 코드가 Train 정답 / 히스토리에 0번 나온 비율
  2. 정답 코드의 Train 정답 횟수 구간별 Top-1
  3. 후보 중 Train 에서 가장 자주 본 코드를 모델이 고르는 비율 (정답 비율과 비교)

```
cd ~/minji/SID_tune
python experiments/code_rarity_v1/diagnose_code_rarity.py \
    --exp  data/output/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42 \
    --tf   data/output/c2_fixed_v1/transformer \
    --variant a0p5_g1 \
    --out  data/output/code_rarity_v1/c2fixed_orig.json
```

시험: `python experiments/code_rarity_v1/tests/test_code_rarity_offline.py` (가짜 데이터, 손계산과 대조)
