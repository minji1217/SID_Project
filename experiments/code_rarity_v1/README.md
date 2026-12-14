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

## 진단 2: 이웃 겹침 (`diagnose_neighbor_overlap.py`)

학습된 Transformer 의 c2 · c3 표(입력 임베딩 · 출력 점수표)가 코드북(C2 중심 · C3 코드북)과 같은 '내용상 이웃'을 이미 갖고 있는지 본다.
코드북 벡터를 인코더 입력에 넣을지, 디코더 출력에 넣을지 고르기 위한 진단. 저장된 checkpoint 를 읽기만 하고 CPU 로 돈다.

```
cd ~/minji/SID_tune
python experiments/code_rarity_v1/diagnose_neighbor_overlap.py \
    --rq   data/output/rqvae/c2fixed_a0p5_g1_lu0.05_m0.5_s42/checkpoint_best_rec.pt \
    --exp  data/output/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42 \
    --tf   data/output/c2_fixed_v1/transformer \
    --variant a0p5_g1 \
    --out  data/output/code_rarity_v1/neighbor_overlap_c2fixed_orig.json
```

- 이웃 겹침: 번호마다 코사인 상위 k(기본 10)개 이웃이 코드북과 학습된 표에서 몇 % 겹치나 (무작위 기준 k/(번호 수 − 1)). seed 끼리 겹침도 같이.
- 코사인 순위상관, 번호의 Train 정답 횟수 구간별 겹침, 출력 bias 와 Train 정답 횟수의 순위상관.

시험: `python experiments/code_rarity_v1/tests/test_neighbor_overlap_offline.py`

## 진단 3: 점수 분해 (`diagnose_score_parts.py`)

후보 점수 = c1 점수 + c2 점수 + c3 점수 중 c3 점수가 Top-1 에 도움이 되는지 본다. 기존 test 결과 파일(seed 3개)의
`c1_log_prob` · `c2_log_prob` · `c3_log_prob` 만 다시 더해 보므로 학습 · GPU 가 없다.

```
cd ~/minji/SID_tune
python experiments/code_rarity_v1/diagnose_score_parts.py \
    --exp  data/output/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42 \
    --tf   data/output/c2_fixed_v1/transformer \
    --variant a0p5_g1 \
    --out  data/output/code_rarity_v1/score_parts_c2fixed_orig.json
```

- 점수 조합별 Top-1 (c3 무게 1.5 · 1 · 0.75 · 0.5 · 0.25 · 0, 하나씩 · 하나씩 뺀 것). 동점이면 1/k 로 셈.
- c3 점수가 1등을 바꾼 행: 맞게 바꾼 행 · 틀리게 바꾼 행 (정답 c3 의 Train 정답 횟수 구간별로도).
- seed 별 Top-1 과 seed 간 차이.
- test 로 무게를 고르면 test 를 보고 맞춘 셈이므로 방향을 보는 진단으로만 쓴다. 모델은 c3 를 포함해 학습됐으므로
  'c3 를 뺀 점수' ≠ 'c3 없이 학습한 모델'.

시험: `python experiments/code_rarity_v1/tests/test_score_parts_offline.py`
