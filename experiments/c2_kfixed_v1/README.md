# 카테고리별 C2 개수 K 고정 실험

지금 방식은 카테고리마다 C2 개수를 클릭 수요에 비례해 나눈다 (합 128).
이 실험은 모든 카테고리에 같은 개수를 준다: k_c = min(K, 그 카테고리 사건 수). K = 3, 5.

- 두 버전에서 각각 돈다:
  - `orig`: 원래 NER 개체 (C2 고정 튜닝 전)
  - `llm`: LLM 으로 개체를 채운 버전
- 단계마다 새로 만든다: C2 → 새 기사 C2 → RQ-VAE (C3, 처음부터, seed 42) → SID → 후보 → Transformer seed 42 · 123 · 2026 → Test 한 번.
- K 말고는 그대로다: α 0.5, RQ-VAE V1 설정, Transformer V1 gin (lr 5e-5, dropout 0).
- C2 총개수는 K × 카테고리 수보다 조금 적다. 사건이 K 개보다 적은 카테고리는 사건 수만큼만 받기 때문이다.
- 기존 코드는 한 줄도 고치지 않았다. C2 를 만드는 코드는 이 폴더의 사본 `build_c2_kfixed.py` 다.
  원본 `c2_fixed_center_v1/build_c2.py` 에 `--k-per-category` (필수) 하나만 더했다.
  나머지 단계는 기존 스크립트를 고치지 않고 불러 쓴다.

## 실행 (AWS)

```bash
cd ~/minji/SID_tune
# 1) C2 만 만들고 칸 수 확인 (GPU 안 씀, 몇 분)
VERSION=orig STOP_AFTER=c2 bash experiments/c2_kfixed_v1/run_kfixed.sh
VERSION=llm  STOP_AFTER=c2 bash experiments/c2_kfixed_v1/run_kfixed.sh

# 2) 전체 (GPU 가 하나라 버전을 차례로. 버전 안에서는 K 3 → 5 차례로, 버전 하나에 어림 약 6시간)
VERSION=orig nohup bash experiments/c2_kfixed_v1/run_kfixed.sh > ~/minji/kfixed_orig.log 2>&1 &
# orig 가 끝나면 (마지막 줄 KFIXED_ALL_DONE orig)
VERSION=llm  nohup bash experiments/c2_kfixed_v1/run_kfixed.sh > ~/minji/kfixed_llm.log 2>&1 &
tail -f ~/minji/kfixed_orig.log
```

- 디스크: 버전 하나에 결과 약 2.4GB, 학습 중에는 중간 체크포인트가 잠깐 약 1.4GB 더 쌓인다 (어림). 시작 전에 `df -h ~` 로 여유를 본다.

- 끝나면 로그 마지막 줄이 `KFIXED_ALL_DONE orig` (또는 `llm`) 다.
- 요약 표는 로그 끝과 `data/output/c2_kfixed_v1/<버전>_summary_<UTC>.json` 에 있다.
- 중간에 멈춰도 같은 명령을 다시 실행하면 된다. 끝난 단계는 건너뛴다.
- 덜 끝난 폴더는 지우지 않는다. `<폴더>.stopped_<시각>` 으로 이름만 바꿔 옆에 둔다.

## 결과가 생기는 곳 (기존 결과는 읽기만)

- C2 · SID · Transformer: `data/output/c2_kfixed_v1/<버전>_k<K>/`
- RQ-VAE: `data/output/rqvae/kfixed_<버전>_k<K>_lu0.05_m0.5_s42/`
- 후보: `<전처리 폴더>/experiments/kfixed_<버전>_k<K>_s42/`
  - orig 의 전처리 폴더: `data/output/fixedcluster_v1`
  - llm 의 전처리 폴더: `data/output/llm_entity_fill_v1/regen/pre`
- 단계별 로그: `~/minji/kfixed_logs/<버전>/`
