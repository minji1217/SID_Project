# TODO1: 개체가 빈 기사를 LLM 으로 채우기

사건 비교에 쓸 개체가 없는 기사(개체가 없거나 흔한 개체뿐인 기사)에 LLM 으로 개체를 채우고,
C2 고정 설정(α 0.5 · γ 1 · 128, Transformer V1 lr 5e-5 · dropout 0)을 그대로 다시 돌려 28.87% 와 비교한다.

## 정한 것
- **주 실험: 재생성** (교수님 결정, LLM 개체도 원래 개체와 차별 없이 처리).
  개체가 빈 기사에 LLM 개체를 넣은 원문으로 **같은 전처리를 처음부터 다시** 돌린다.
  변환표 · IDF · 흔한 개체 목록 · 사건이 모두 새로 만들어진다.
  - 개체가 아예 없던 기사: LLM 개체만. 흔한 개체만 있던 기사: 원래 개체 + LLM 개체.
- 참고: 지금 표를 고정하고 적용만 하는 방식도 응답 원문(`raw_results.jsonl`)만 있으면 API 없이 돌릴 수 있다.
- 모델: 먼저 `claude-haiku-5-5` (싸다. 전체 약 3,000개도 대략 1달러 수준으로 어림). 품질이 부족하면 같은 300개를
  `MODEL=claude-opus-5-5` 로 다시 시험해 비교한다 (전체 대략 25~40달러로 어림). 실제 금액은 품질 테스트 사용량으로 다시 계산.
- Batch API (일반 가격의 50%), 출력은 JSON 형식 고정, effort `low` (바꿀 수 있음).
- 입력: 제목 + 부제목 + 본문 (본문 15,000자 넘으면 자르고 개수 기록). 클릭 · 노출 정보는 넣지 않는다.
- LLM 에게 "본문 표기 그대로" 뽑게 한다 (원래 NER 과 같은 방식. 소유격 · 하이픈 정리는 전처리가 한다).
- 프롬프트: p2 (p1 에 "원문에 없는 개체 · 외부 지식 · 애매한 개체 · 예시 개체 베끼기 금지" 규칙을 더한 것).
- 예시: **대상 기사마다 새로 5개** 뽑는다. 같은 카테고리의 개체 있는 Train 기사 (본문 300~2,000자, 개체 2~15개) 중에서,
  대상 기사와 72시간 안에 나온 기사는 뺀다 (같은 사건 기사가 예시로 들어가 답이 새는 것을 막음). 품질 테스트에서는 시험 기사 300개도 뺀다.
  같은 카테고리 후보가 모자라면 다른 카테고리에서 채운다. (seed, article_id) 로 정해져서 다시 만들어도 같은 예시. 정답은 원래 NER.
  p1 처럼 카테고리마다 같은 예시는 `EXAMPLE_MODE=per_category`.
- API 키는 `export ANTHROPIC_API_KEY=...` 로만 넣는다. 파일에 적지 않는다.

## 순서
1. **품질 테스트** (`run_quality.sh`): 개체가 있는 Train 기사 300개 (카테고리 비율대로, seed 42)의 개체를
   LLM 이 다시 뽑게 하고 원래 개체와 비교한다. 실제 토큰으로 전체 비용을 다시 계산한다.
2. **전체 채우기**: `make_requests.py --stage fill` → `run_batch.py submit / fetch`.
3. **다시 돌리기**: LLM 개체를 넣은 원문으로 전처리 전체(변환표 · IDF · 흔한 개체 · 사건) → C2 → RQ-VAE → SID → 후보 → Transformer. (1단계 결과를 보고 만든다)

## 1단계 실행 (AWS)
```bash
cd ~/minji/SID_tune
pip install anthropic          # 처음 한 번
export ANTHROPIC_API_KEY=...   # 채팅에 붙이지 말 것
bash experiments/llm_entity_fill_v1/run_quality.sh prepare   # 무료. 요청 300개 + 입력 토큰 어림
bash experiments/llm_entity_fill_v1/run_quality.sh submit    # 유료. 한 번만 보냄
bash experiments/llm_entity_fill_v1/run_quality.sh fetch     # 끝나면 받고 채점
```
출력: `data/output/llm_entity_fill_v1/quality_<모델>_p2_ex5/` (이미 있으면 멈춤. 덮어쓰지 않음).
예시 개수 · 방식은 `N_EXAMPLES=5 EXAMPLE_MODE=per_article` 로 바꿀 수 있고, 폴더 이름도 따라 바뀐다.
p1 결과는 `quality_<모델>/` 에 있다.

| 파일 | 내용 |
|---|---|
| requests.jsonl · targets.parquet · examples.parquet · settings.json | 보낸 요청 · 대상 · 예시 · 설정 |
| batch.json | batch id (두 번 보내지 않도록) |
| raw_results.jsonl | 응답 원문 전체 |
| llm_entities.parquet | 기사별 개체 목록 · 토큰 |
| quality_report.md / .json | 채점 결과 · 비용 어림 |
| per_article.parquet · link_pairs.parquet | 기사별 차이 · 사건 연결 짝 |

## 보고서에서 볼 것
- **사건 연결 (전부 줄)**: "LLM 만 연결(잘못 연결)" 이 적어야 한다. 틀린 개체가 남의 사건을 묶는 쪽이 더 위험하다.
- **사건 비교용 개체 정밀도 (LLM 개체 전부)**: 흔한 개체를 뺀 개체 기준. 재생성에서 실제로 사건 묶기에 쓰이는 값이다.
- **목록 일치율**: 낮으면 LLM 이 원래 NER 과 다른 표기를 많이 쓴다는 뜻. 재생성하면 이 표기들이 개수 세기에 섞인다.
- **비용**: 2단계 대상 수로 늘린 어림 금액.

## 점검
```bash
python experiments/llm_entity_fill_v1/tests/test_offline.py   # API 없이 가짜 데이터로 전체 흐름 확인
```
