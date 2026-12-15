# soft_target_diag_v1 — 소프트 타깃 결과 점검

소프트 타깃 보조 로스(soft_target_v1)는 λ 0.1 · 0.3 · 0.5 모두 기준보다 Validation Top-1 이 낮았다.
이 폴더는 그 원인을 확인하는 점검 스크립트다. 로스 식 · 모델 구조 · 기존 코드 · 기존 결과는 바꾸지 않는다.
**test 는 어떤 단계에서도 쓰지 않는다** (모두 Validation 앞 절반 · Train 만).

| 점검 | 스크립트 | 무엇을 보나 |
|---|---|---|
| 1. ε = 0 대조 | soft_target_v1/precompute_soft_targets.py (ε = 0 허용) | q₂ · q₃ 를 one-hot 으로 두면 (보통 CE) 결과가 어떤지 |
| 2. λ = 0 재현 | repro_check.py (config · init · logs) | 소프트 학습 코드가 λ = 0 에서 기준 결과를 다시 내는지 |
| 3. C3 빈도 쏠림 | val_bias.py | Validation 에서 Train 에 자주 나온 코드를 더 고르는지 (기준 vs 소프트) |
| 4. 기울기 | grad_diag.py | 랭킹 로스와 보조 CE 기울기의 크기 · 방향 (묶음별), clip 뒤 랭킹 기울기 배율 |
| 5. 번호 순서 | sid_order_check.py | SID C3 번호 = q 를 만든 코드북 줄 번호, C2 번호 = C2 중심 줄 번호 |

## 실행 (AWS, `cd ~/minji/SID_tune`)

모든 결과는 `data/output/soft_target_diag_v1/` 아래 새 폴더. 이미 있으면 멈춘다.
기존 `data/output/soft_target_v1/` (9개 실험) 와 기준 실험 폴더는 읽기만 한다.

```
S=~/minji/soft_target_diag_v1/run_diag.sh
PHASE=sid  bash $S                                   # 5. 번호 순서 (CPU 몇 분)
PHASE=init SEED=42 bash $S                           # 2. 초기 가중치 · 학습 전 Validation (GPU 몇 분)
PHASE=run  LAMBDA=0   EPS=0.1 SEED=42 bash $S        # 2. λ = 0 학습 (약 50분)
PHASE=config RUN_NAME=eps0.1_lam0_seed42 bash $S
PHASE=logs   RUN_NAME=eps0.1_lam0_seed42 bash $S
PHASE=run  LAMBDA=0.1 EPS=0   SEED=42 bash $S        # 1. ε = 0 대조
PHASE=run  LAMBDA=0.001 SEED=42 bash $S              # 작은 λ (0.001 · 0.01 · 0.05)
PHASE=valpred NAME=base SEED=42 bash $S              # 3. 기준 best 로 Validation 예측
PHASE=valpred NAME=lam0.1 RUN=data/output/soft_target_v1/a0p5_g1_eps0.1_lam0.1_seed42 SEED=42 bash $S
PHASE=valbias bash $S
PHASE=grad NAME=init SEED=42 bash $S                 # 4. 기울기 (초기 가중치 · 기준 best · 소프트 best)
PHASE=grad NAME=base SEED=42 bash $S
PHASE=grad NAME=lam0.1 RUN=data/output/soft_target_v1/a0p5_g1_eps0.1_lam0.1_seed42 SEED=42 bash $S
```

## 판정

- `init`: 여민 학습 코드와 소프트 학습 코드(λ = 0)의 epoch 0 가중치가 비트 단위로 같아야 한다.
  학습 전 Validation 줄이 기준 train.log 와 같으면 `INIT_SAME_AS_BASE` (데이터 · 초기화 · 평가가 기준과 같음).
- `logs`: λ = 0 학습의 epoch 별 Validation Top-1 이 기준과 `--tol` (기본 0.3%) 안이면 `LOGS_CLOSE`.
  GPU 의 cudnn 은 결정적이지 않아 (여민 set_seed 에 deterministic 설정 없음) 완전히 같지 않을 수 있다.
- `sid`: 진짜 차이 0 이면 `SID_ORDER_OK`. 대조(중심 한 칸 밀기 · 코드북 뒤집기) 일치율이 낮아야 점검이 의미 있다.
- `valbias`: 예측으로 다시 센 Top-1 이 학습 때 Validation Top-1 과 같아야 한다 (예측이 올바른지 확인).

## 시험 (가짜 데이터, CPU)

```
python experiments/soft_target_diag_v1/tests/test_diag_offline.py --ym-root ~/minji/yeomin_code_22028ba
python experiments/soft_target_v1/tests/test_soft_target_offline.py --ym ~/minji/yeomin_code_22028ba/Transformer
```
