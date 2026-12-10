# tiger_rqvae_v1: RQ-VAE 까지 공개 TIGER 코드로 (TODO2, 12/10 랩미팅)

지금까지의 TIGER 실험은 SID 를 우리 RQ-VAE(c1 = 카테고리, 사건 · C2 고정 등)로 만들고 추천 모델만 공개 TIGER 였다.
이번에는 **SID 를 만드는 RQ-VAE 까지 공개 TIGER 코드**로 바꾼다. 설정은 모두 우리 것, 1pos4neg 는 우리 코드 · 규칙 그대로.

| | 지금까지 TIGER | 이번 (TODO2) |
|---|---|---|
| RQ-VAE 구조 | 우리 것 | 공개 TIGER 재현 구현 `EdoardoBotta/RQ-VAE-Recommender@957d32b` 의 RQ-VAE |
| RQ-VAE 설정 | V1 | V1 과 같음 (아래 표), 고유성 손실 없음 |
| c1 | 카테고리로 고정 | e5 에서 학습 (코드 25개) |
| 1pos4neg | 우리 규칙 | 우리 규칙 · 같은 스크립트 · 같은 seed, **새 SID 로 새로 만듦** (test 행 수가 조금 달라짐) |
| 추천 모델 | 공개 TIGER, 우리 Transformer V1 설정 (`CFG=v1`) | 같음 |

## 공개 코드에서 그대로 쓰는 것

`reference/` 는 공개 저장소 파일을 바이트 그대로 복사한 것이다 (`reference/SHA256SUMS`, 학습 · SID 만들 때마다 확인).

- `modules/rqvae.py` `RqVae`: 인코더 MLP(bias 없음) · 디코더 MLP · 잔차 양자화 3단계 · `get_semantic_ids`
- `modules/quantize.py` `Quantize`: L2 거리 최근접, STE, 코드북 KMeans 초기화
- `modules/loss.py`: 복원 손실 = 차이 제곱 합, 양자화 손실 = codebook + β · commitment
- `init/kmeans.py`: 공개 KMeans (자리마다 첫 forward 의 입력으로)
- `data/schemas.py` 는 `../uni_tiger_reference_v1/reference/` 의 같은 원본을 쓴다 (`.gitignore` 의 `data` 규칙 때문)

## 공개 코드와 다른 곳 (모두 `tiger_rqvae.py` 안, 공개 파일은 안 고침)

| # | 공개 코드 | 이번 | 이유 |
|---|---|---|---|
| 1 | 세 자리 코드북 크기가 하나 (`codebook_size`) | 25 · 128 · 512 | 우리 설정. 만든 뒤 `layers` 를 같은 `Quantize` 로 크기만 바꿔 다시 만든다 |
| 2 | 손실 = 복원 + (codebook + β · commitment), β 하나 | 1.0 · 복원 + 0.25 · (codebook + 0.4 · commitment) = 우리 0.25 · codebook + 0.1 · commitment | 우리 손실 가중치 |
| 3 | 정해진 iteration 수만큼 학습 | 우리 학습 방식: epoch 단위, 10 epoch 마다 Validation 전용 기사로 평가, early stopping(최소 200, patience 20, min_delta 0.001), 복원 손실 최소 checkpoint | 우리 설정 |
| 4 | KMeans 초기화 입력 = 첫 batch (최대 20,000개), autocast 안 | Train 기사 전부(10,419개), fp32 | 기사 수가 20,000 보다 적어 결과적으로 같은 입력. KMeans 는 fp32 로 |
| 5 | (공개 forward 의 `l2norm` 줄) | 그대로 둠 | `n_cat_features = 0` 이면 `x_hat[..., :-0]` 이 빈 텐서라 x_hat 이 바뀌지 않는다. 공개 코드와 같은 계산 |

SID 를 만들 때는 공개 `SemanticIdTokenizer` 처럼 KMeans 초기화를 끈다 (켜 두면 첫 forward 에서 코드북을 덮어쓴다).
c4 는 기존 SID 와 같은 식: (c1, c2, c3) 묶음 안 순번, Train(article_master 순서) 먼저 그다음 Validation 전용 기사.

## 설정 (V1 RQ-VAE checkpoint 의 gin_config 와 항목별로 비교, 하나라도 다르면 학습 안 함)

입력 768 · 인코더 768 → 512 → 128 · 코드북 25 / 128 / 512 · STE · 정규화 없음 · AdamW lr 2e-4 · weight decay 0 · batch 256 ·
fp16 · 최대 1283 epoch · 10 epoch 마다 평가 · early stopping 최소 200 · patience 20 · min_delta 0.001 · 손실 1.0 / 0.25 / 0.1 · seed 42.
쓰지 않는 것: 고유성 손실(0.05), KMeans n_init 10, Gumbel 온도 (공개 구조에 해당 부분 없음 · STE).

## 실행 (AWS)

```bash
cd ~/minji/SID_tune
CUDA_VISIBLE_DEVICES=0 nohup bash experiments/tiger_rqvae_v1/run_tiger_rqvae.sh > ~/minji/tigerrq_chain.log 2>&1 &
```

| 단계 | 결과 |
|---|---|
| 1. RQ-VAE 학습 | `data/output/rqvae/tigerrq_s42/` (checkpoint_best_rec.pt, epoch_log.csv, train_summary.json, settings.json) |
| 2. SID | `data/output/tiger_rqvae_v1/sid_s42/` (article_semantic_ids.parquet, sid_metrics.json: 충돌률 · 코드 사용 수 · c1 카테고리 순도) |
| 3. 후보 | `$PRE/experiments/tigerrq_s42/` (`run_c2fixed_candidates.sh` 와 같은 스크립트) |
| 4. TIGER v1 설정 seed 42 · 123 · 2026 | `$PRE/v2/tiger/tigerrq_s42_seed<seed>_v1cfg/` |

끝난 단계는 건너뛰고, 끝나지 않은 폴더가 있으면 멈춘다 (지우거나 덮어쓰지 않음). `STOP_AFTER=2` 처럼 중간까지만 돌릴 수 있다.

## 시험 (CPU, 가짜 데이터)

- V1 gin 비교: 같은 gin 은 통과, `lambda_com` 하나만 바꾸면 멈춤
- 학습 → early stopping → best_rec 저장, SID 만들기 → numpy(fp64)로 다시 계산한 SID 와 다른 기사 0
- 체인 스크립트 1 · 2단계 (`STOP_AFTER=2`)
