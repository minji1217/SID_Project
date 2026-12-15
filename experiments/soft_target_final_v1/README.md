# soft_target_final_v1 — 최종 λ 고르기 → test 한 번

교수님 결정 (12/15): ε 는 0.1 로 고정하고 더 탐색하지 않는다. λ 6개(0.5 · 0.3 · 0.1 · 0.05 · 0.01 · 0.001)를
seed 3개씩 돌린 Validation 결과로 λ 하나를 고르고, 그 λ 만 test 한다.

- λ 0.1 · 0.3 · 0.5 → `data/output/soft_target_v1/` (예전 9개, 읽기만)
- λ 0.05 · 0.01 · 0.001 → `data/output/soft_target_diag_v1/`
- `choose_final.py` 가 두 폴더를 함께 읽어 λ 마다 seed 3개 평균을 내고 가장 높은 λ 를 고른다 (같으면 작은 λ).
  고른 λ 가 있는 폴더에 `final_choice_soft_a0p5_g1.txt` (`eps0.1_lam<λ>`) 를 쓴다. 이미 있으면 멈춘다.
- test 는 기존 `soft_target_v1/run_soft_target.sh PHASE=test` 를 그대로 쓴다. 이 스크립트는 선택 파일에 적힌 것만 test 한다.
- 기존 코드 · 기존 결과는 바꾸지 않는다. 새 파일은 선택 파일 · 표 json, 그리고 test 결과(고른 λ 폴더 안)뿐.

## 실행 (AWS, 18개 학습이 모두 끝난 뒤)

```
cd ~/minji/SID_tune
C=~/minji/<코드 폴더>/experiments
python $C/soft_target_final_v1/choose_final.py --dry-run     # 1. 표만 보기
python $C/soft_target_final_v1/choose_final.py               # 2. 고르기 (선택 파일 씀)
R=<2번이 출력한 결과 폴더>; L=<2번이 고른 λ>
for SD in 42 123 2026; do                                    # 3. 고른 λ 만 test (seed 3개)
  PHASE=test EPS=0.1 LAMBDA=$L SEED=$SD ROOT=$R bash $C/soft_target_v1/run_soft_target.sh || break
done
python $C/soft_target_v1/choose_lambda.py summary --root $R --variant a0p5_g1 \
    --baseline data/output/c2_fixed_v1/transformer           # 4. 기준(test 28.87%)과 비교
```

## 시험 (가짜 결과, CPU, 몇 초)

```
python experiments/soft_target_final_v1/tests/test_choose_final.py --ym-root ~/minji/yeomin_code_22028ba
```
정상 선택 · dry-run · 덮어쓰기 막기 · 빠진 결과 · seed 불일치 · 동점 · 예전 폴더 선택 · 중복 λ,
그리고 run_soft_target.sh 의 test 관문이 고른 λ 만 통과시키는지 (실제 test 는 하지 않음) 본다.
