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

## 결과 (2026-12-12 ~ 13 실행, AWS)

test Top-1, Transformer seed 42 · 123 · 2026 평균 ± 표준편차. C2 · RQ-VAE 는 seed 42 한 번.

| 설정 | C2 수 | 원래 NER 개체 | LLM 개체 채움 |
|---|---|---|---|
| K 비례 (기존, 비교 대상) | 128 | 28.87% ± 0.20 | 28.26% ± 0.54 |
| K = 3 고정 | 70 | 28.09% ± 0.55 (−0.78%) | 28.67% ± 0.19 (+0.41%) |
| K = 5 고정 | 109 | 29.49% ± 0.13 (+0.62%) | 27.65% ± 0.12 (−0.61%) |

- 두 버전에서 방향이 반대라 K 고정이 일관되게 좋거나 나쁘다고 보기 어렵다.
- 덜 받은 카테고리 (두 버전 같음): K = 3 bibliotek 2 · video 2 / K = 5 bibliotek 2 · dagsorden 3 · om_ekstra_bladet 4 · services 3 · video 2.
- SID (c1, c2, c3) 종류 · 충돌률 (기사 13,160개):
  - 원래 NER: 비례 6,770 · 0.67 / K3 4,556 · 0.83 / K5 6,067 · 0.73
  - LLM 채움: 비례 6,960 · 0.66 / K3 4,697 · 0.82 / K5 5,846 · 0.75
  - C2 를 줄이면 SID 가 거칠어지지만 test Top-1 은 이와 함께 움직이지 않았다.
- 요약 파일: `data/output/c2_kfixed_v1/orig_summary_20261212_203034.json`, `llm_summary_20261213_023156.json`.
- 보고서: `reports/EBNERD_History_50_C2Fixed_KFixed.html` (.pdf).
- 걸린 시간: 버전 하나에 약 6 ~ 6.5시간 (orig 14:01 ~ 20:30 UTC, llm 20:30 ~ 02:31 UTC). 이 실험 결과가 쓴 디스크: 버전 하나에 약 2.2GB (C2 · SID · Transformer 0.77 + RQ-VAE 0.24 + 후보 1.24).

### 실행 전에 한 디스크 정리 (AWS, 2026-12-12)

- 끝난 실험 23개 폴더의 중간 epoch 체크포인트(`checkpoint_epoch_*.pt`) 삭제, 약 2.2GB. best · final 은 남김.
- `~/minji/fasttext` (덴마크어 fastText 벡터 `cc.da.300.vec.gz`, NRMS · NAML 용) 삭제, 1.2GB.
  - 지문 기록: `~/minji/fasttext_sha256.txt` (sha256 `f49ce666…`). 다시 필요하면 fastText 공식 배포 파일을 받아 지문을 맞춰 본다.
