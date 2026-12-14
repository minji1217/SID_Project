# soft_target_v1: 소프트 타깃 보조 로스 (PMD/RMD 아이디어, A 방식)

기존 코드와 기존 결과는 바꾸지 않는다. Transformer 코드(22028ba)는 import 만 하고, 학습 루프만 이 폴더에 복사해 보조 로스를 더했다.

## 무엇을 하나

- 로스: `L = L_rank + λ (CE₁ + CE₂ + CE₃)`. `L_rank` 는 기존 그대로 (후보 5개 CE).
- 보조 CE 는 **정답 후보 1개**의 C1 · C2 · C3 전체 확률 분포에만 건다. 오답 후보에는 걸지 않는다.
- 타깃 q (학습 전에 한 번 계산해 저장)
  - C1: one-hot
  - C2: 정답 1−ε, 나머지 ε 는 **같은 C1 안의 C2 끼리만** `exp(−d/τ_c)` 비율로 나눔. 다른 C1 의 C2 는 0. C2 가 1개뿐인 C1 은 one-hot.
    `d` = C2 중심 벡터 사이 제곱거리, `τ_c` = 그 C1 안 C2 쌍 거리의 중앙값.
  - C3: 정답 1−ε, 나머지 ε 는 C3 코드북 512개 전체에 `exp(−d/τ₃)` 비율로. `τ₃` = 전체 쌍 거리의 중앙값.
- Transformer 의 SID 임베딩 · 출력층은 기존처럼 랜덤 초기화. 코드북 · 중심 벡터는 q 계산에만 쓴다.
- 설정: λ ∈ {0.1, 0.3, 0.5} (ε 0.1 에서), 그다음 ε ∈ {0.05, 0.1, 0.2} (고른 λ 에서), seed 42 · 123 · 2026. τ 는 중앙값 규칙으로 자동 계산 (튜닝 안 함).
- 기준: C2 고정 a0p5_g1, C2 128개, 원래 NER, 튜닝 전 (`data/output/c2_fixed_v1/transformer/a0p5_g1_seed*`). 같은 gin 을 복사해 저장 폴더만 바꾼다.
- 고르는 순서 (모두 Validation 앞 절반 Top-1 의 seed 3개 평균)
  1. ε 0.1 에서 λ 0.1 · 0.3 · 0.5 × seed 3개 (9번) → λ 고르기 (`choose`)
  2. 고른 λ 로 ε 0.05 · 0.2 × seed 3개 (6번) → ε 0.05 · 0.1 · 0.2 중 고르기 (`choose-eps`, 같으면 0.1)
  3. 최종 (λ, ε) 만 test, seed 3개 평균. test 는 `final_choice_soft_<변형>.txt` 에 적힌 것만 허용

## 파일

| 파일 | 하는 일 |
|---|---|
| `soft_target.py` | q 계산, 보조 로스 (`SoftTargetLoss`), 전체 logit 받아 두기 (`FullLogitCapture`) |
| `precompute_soft_targets.py` | RQ-VAE checkpoint 와 SID 에서 q_c2 · q_c3 를 만들고 점검 (Train 정답 C1 이 <UNK> 이면 멈춤) |
| `train_soft.py` | 기존 학습 루프 복사 + 보조 로스. λ = 0 이면 기존과 같은 checkpoint |
| `run_soft_target.sh` | PHASE=precompute · select · test 한 번씩 |
| `run_soft_all.sh` | select 9번 + λ 고르기. `EPS=0.05 LAMS=<λ>` 처럼 λ 하나면 select 3번만 |
| `choose_lambda.py` | λ 고르기 (choose), ε 고르기 (choose-eps), test 결과와 기준 비교 (summary) |
| `tests/` | 가짜 데이터 점검 2개 |

## 결과 폴더 (`data/output/soft_target_v1/`)

- `q_<변형>_eps<ε>/`: q_c2.npy · q_c3.npy · c2_to_c1.npy · meta.json (τ, 1개뿐인 C1, Train 정답 점검)
- `<변형>_eps<ε>_lam<λ>_seed<seed>/`: transformer.gin · checkpoint_best.pt · checkpoint_final.pt · train.log · epoch_history.json (보조 로스 포함) · soft_config.json · val_summary.json · provenance.txt (test 후: test_candidate_scores.parquet · test_metrics.json)
- `final_choice_<변형>_eps0.1.txt` (고른 λ) · `final_choice_soft_<변형>.txt` (최종 λ · ε) · `choice_table_….json` · `test_summary_soft_<변형>.json`
