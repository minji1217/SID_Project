# GRUT 식 인기도를 모든 모델에 똑같이 더한 비교

기준 · 실험 1 · 실험 2 · TIGER · NAML · NRMS 의 저장된 후보 점수에 인기도를 같은 방법으로 더해 비교한다. 다시 학습하지 않는다.

- 최종 점수: 모델 점수 / 크기 + λ · 인기도
- 인기도: ln(1 + 직전 12시간 클릭 수 / 같은 12시간에 전체 기사 중 가장 많은 클릭 수). GRUT 논문 식 9 · 10 이고, 창 길이 12시간은 우리 데이터에 맞춘 것
- 클릭 수: 모든 사용자의 클릭. 그 노출의 클릭과 나중 클릭은 세지 않는다
- λ: 모델 · seed 마다 Validation 앞 절반 Top-1 로 고르고, 모두 고른 뒤 Test 를 한 번 잰다. 후보표는 모든 모델이 같다
- TIGER: RQ-VAE 부터 공개 코드로 만든 순수 TIGER (`tiger_rqvae_v1`). 점수도 원래대로 c3 비중 1
- c3 비중: 기준 · 실험 1 · 실험 2 는 0.25. 반대 경우 (세 모델 1, TIGER 0.25) 는 참고 표
- TIGER 말고는 모두 같은 문제 · 같은 후보 5개로 비교한다. TIGER 는 SID 가 달라 후보 파일이 따로이고 (같은 규칙 · 같은 seed), 인기도만 쓴 값도 TIGER 문제로 따로 잰다
- 표: 그대로 / +인기도, 인기도만, 그리고 (+인기도) − 인기도만 (모델이 인기도 위에 더해 주는 만큼)
- TIGER 는 Test 점수만 저장돼 있어서, 저장된 모델로 Validation 점수를 먼저 뽑는다 (학습 때 기록과 다르면 멈춤)

```bash
PHASE=check bash experiments/popularity_compare_v1/run.sh    # 파일 확인만
bash experiments/popularity_compare_v1/run.sh                # 전체
python experiments/popularity_compare_v1/tests/test_offline.py   # 가짜 데이터 시험
```

결과는 `data/output/popularity_compare_v1/result_pure_tiger/` (picks.json, result.json, per_seed.csv). 이미 있으면 덮어쓰지 않고 멈춘다.
