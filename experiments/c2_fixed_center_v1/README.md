# C2 고정 전처리 (1단계)

C2 번호와 C2 중심(e5 공간)을 RQ-VAE 학습 전에 정해 둔다. 이후 RQ-VAE는 잔차 r = e5 − C2 중심만 받아 C3를 학습한다(2단계).

## 하는 일

| 순서 | 내용 |
|---|---|
| 0. 규칙 확인 | 카테고리 제한 없이 사건을 다시 묶어 기존 Train 사건(`article_master.event_id`)과 똑같은지 본다. 다르면 멈춘다. |
| 1. 사건 | 기존과 같은 규칙(IDF 가중 Jaccard ≥ 0.3, 72시간, union-find, high-DF 개체 제외)을 **같은 카테고리 기사끼리만** 적용 |
| 2. 클릭 | Train `behaviors.parquet` 의 `article_ids_clicked` 를 기사별로 셈 |
| 3. 사건 벡터 · 무게 | z(E) = 소속 기사 e5 평균, W(E) = Σ (1 + 클릭)^α |
| 4. k_c | D_c = 카테고리 W 합, k_c ∝ D_c^γ, 1 ≤ k_c ≤ 그 카테고리 사건 수, 합 128 (최대 나머지 방식) |
| 5. 가중 KMeans | 카테고리마다 `KMeans(n_clusters=k_c, n_init=10, random_state=42).fit(Z, sample_weight=W)` |
| 6. C2 · 잔차 | C2 번호는 카테고리 전용 번호대. 중심 = 묶음 안 사건 z 의 W 가중 평균. r = e5 − 중심 |

α, γ ∈ {0.5, 1} 4벌을 한 번에 만든다. Train 데이터만 쓴다.

## AWS 실행

입력은 고정 클러스터 전처리 결과(`data/output/fixedcluster_v1/`)다. 결과는 새 폴더 `data/output/c2_fixed_v1/` 에만 쓴다. 폴더가 이미 있으면 아무것도 쓰지 않고 멈춘다.

```bash
cd ~/minji/SID_Project
git status --short
git fetch origin claude/preprocess-fixed-cluster
git checkout claude/preprocess-fixed-cluster
git pull --ff-only origin claude/preprocess-fixed-cluster
ls data/output/fixedcluster_v1/exports/rqvae_inputs
python experiments/c2_fixed_center_v1/build_c2.py --input-dir data/output/fixedcluster_v1/exports/rqvae_inputs --raw-dir data/raw --out-root data/output/c2_fixed_v1 --category-mapping data/output/fixedcluster_v1/model_inputs/category_mapping.parquet > ~/minji/c2_fixed_v1.log 2>&1
tail -12 ~/minji/c2_fixed_v1.log
```

- `git status --short` 에 수정된 파일이 없어야 한다.
- GPU는 쓰지 않는다 (CPU, 몇 분).
- 로그 첫 부분에 `규칙 확인: … 기존 Train 사건 9,794 → 같음` 이 나와야 한다.
- 마지막 줄이 `C2_PREPROCESS_COMPLETE` 이면 끝.

## 출력

`data/output/c2_fixed_v1/`

| 파일 | 내용 |
|---|---|
| `shared/train_clicks.parquet` | 기사별 Train 클릭 수 |
| `shared/article_events.parquet` | 기사 → 카테고리 안 사건 (`event_id`), 기존 사건 (`old_event_id`) |
| `shared/events.parquet` | 사건: 카테고리, 기사 수, 클릭 합, 시작 · 마지막 시각, 개체 목록 (새 기사 붙일 때 씀) |
| `shared/events_summary.json` | 사건 수, 1개짜리 사건 수, 최대 크기 |
| `a<α>_g<γ>/article_c2.parquet` | Train 기사별 C2 번호. 행 순서 = 잔차 행 순서 |
| `a<α>_g<γ>/c2_centers.npy` | C2 중심 (128, 768). 행 = C2 번호 |
| `a<α>_g<γ>/train_residuals.npy` | 잔차 r (Train 기사 수, 768) |
| `a<α>_g<γ>/c2_codes.parquet` | C2 번호별 카테고리 · 사건 수 · 기사 수 · 무게 |
| `a<α>_g<γ>/category_k.parquet` | 카테고리별 D_c, 몫, k_c, 번호대 |
| `a<α>_g<γ>/event_c2.parquet` | 사건 → C2, 사건 무게 W |
| `a<α>_g<γ>/summary.json` | 설정, 빈 코드 수, 코드당 기사 수, 잔차 크기, C2가 설명한 분산, 입력 해시 |

변형 폴더 이름: `a0p5_g0p5`, `a0p5_g1`, `a1_g0p5`, `a1_g1` (p = 소수점).

## 1b단계: 새 기사(Validation · Test 전용 기사)의 사건과 C2

`build_c2.py` 다음에 돌린다. RQ-VAE 체크포인트를 고를 때 Validation 전용 기사의 C2가 필요해서 RQ-VAE 학습 전에 만든다.

### 규칙 (기본안 A: 사건 개체 합집합)

새 기사를 `published_time` 순서(같으면 article_id 순)로 하나씩 본다.

1. 후보 사건 = 같은 카테고리의 사건 중 `0 ≤ 기사 시각 − 사건 마지막 기사 시각 ≤ 72시간` 이고, IDF 가중 Jaccard(기사 개체, **사건 개체 합집합**) ≥ 0.3 인 사건. Train 사건과 앞서 만든 새 사건을 모두 포함한다.
2. 후보가 있으면 Jaccard가 가장 큰 사건에 붙인다. 같으면 사건 번호가 작은 쪽. 그 사건의 개체 합집합과 마지막 시각을 갱신하고, **C2는 사건의 C2를 그대로 따른다.**
3. 후보가 없으면 새 사건을 만든다. 새 사건의 C2는 그 카테고리 번호대 안에서 e5와 가장 가까운 C2 중심(유클리드 거리, 같으면 작은 번호)으로 정하고 이후 고정한다.
4. `<UNK>` 카테고리(Train에 없는 카테고리): `<UNK>` 새 사건끼리만 비교한다. C2는 128개 중심 전체에서 가장 가까운 것.
5. 코사인 대체 규칙은 쓰지 않는다. 사건 합치기 · 앞 기사 재배정은 하지 않는다.

앞 기사 배정은 뒤 기사에 영향을 받지 않는다(미래 정보 없음). 기사마다 따로 비교하는 방식(B)은 필요할 때만 Validation에서 비교 실험으로 본다.

### AWS 실행

```bash
cd ~/minji/SID_Project
python experiments/c2_fixed_center_v1/assign_new_articles.py --input-dir data/output/fixedcluster_v1/exports/rqvae_inputs --c2-root data/output/c2_fixed_v1 > ~/minji/c2_new_articles.log 2>&1
tail -20 ~/minji/c2_new_articles.log
```

- 마지막 줄이 `NEW_ARTICLE_C2_COMPLETE` 이면 끝. 이미 결과 파일이 있으면 쓰지 않고 멈춘다.
- 로그의 `번호대 위반 0` 을 확인한다.

### 출력

| 파일 | 내용 |
|---|---|
| `shared/new_article_events.parquet` | 새 기사별 사건 번호, 붙은 방식(`train_event` · `new_event_first` · `new_event_joined`), Jaccard, 후보 수, 처리 순서 |
| `shared/new_events_summary.json` | 방식별 기사 수, 새 사건 수, 새 기사를 받은 Train 사건 수, `<UNK>` · 개체 없는 기사 수, 규칙, 입력 해시 |
| `a<α>_g<γ>/new_article_c2.parquet` | 새 기사별 C2, C2 주인 카테고리, 중심까지 거리² |
| `a<α>_g<γ>/new_article_c2_summary.json` | 방식별 수, 번호대 위반 수, 쓴 C2 수, 새 사건 첫 기사의 중심까지 거리² 평균 |

## 확인한 것 (이 세션, 가짜 데이터)

- k_c 배정: 실제 데이터 카테고리 수요로 미리 계산해 둔 4벌 표와 모든 카테고리가 같음
- 사건: 전수 비교(모든 기사 쌍)로 다시 묶은 결과와 같음. 사건이 카테고리를 넘지 않음
- 규칙 확인: 기존 사건 번호를 일부러 틀리게 주면 멈추고 출력 폴더를 만들지 않음
- 잔차 = e5 − 중심, 번호대 안에 C2, 중심 = 사건 z 의 W 가중 평균, 모든 사건이 자기 카테고리 안 가장 가까운 중심에 붙음
- 출력 폴더가 있으면 멈춤
- 1b단계: 규칙 A를 따로 전수 구현한 결과와 사건 번호가 같음, 뒤 기사를 빼도 앞 기사 배정이 같음, 다른 카테고리 사건에 붙지 않음, 새 사건 C2 상속 · 가장 가까운 중심 · 번호대 확인, 경계 사례(합집합 희석 0.267 → 새 사건, 정확히 0.3 → 붙음, 72시간 → 붙음 / 72시간 + 1초 → 안 붙음, 미래 사건 제외, 동점 → 작은 번호, 개체 없는 기사 → 각자 새 사건)

## 2단계 설정: 기존 최종 실험과 같게 (임의 변경 없음)

- RQ-VAE 하이퍼파라미터 = V1 RQ-VAE checkpoint(sha256 `dcb276f8…`) 안의 `gin_config` = H · R 학습 설정 (UNI gin + λuniq 0.05). 후배 기본 gin(lr 1e-4, wd 0.01, latent 256, C3 256, λcb 1.0, λcom 0.25, λuniq 미기재 → 0.1)은 쓰지 않는다.
- `run_c2fixed_rqvae.sh` 본 학습은 V1 checkpoint(기본 `~/minji/checkpoint_best_rec.pt`)가 있고 해시가 맞아야 시작하며, gin 을 그 `gin_config` 와 항목별로 비교해 다르면 멈춘다. `GIN_EXTRA` 는 `SMOKE=1` 에서만 허용.
- Transformer = `experiments/transformer_v1_config/transformer_ebnerd_v1.gin` (V1 재실행 · H · R 과 같음).
- 설정 대조 (AWS, 읽기만): `python experiments/c2_fixed_center_v1/check_settings_vs_final.py` → 마지막 줄 `SETTINGS_MATCH_FINAL`.
- 항목별 표: `reports/C2고정_설정대조표.html`

## 2 ~ 4단계 실행 순서 (AWS)

결과는 모두 새 폴더에만 쓴다 (폴더가 이미 있으면 멈춤). 기존 V1 · H · R 결과 폴더는 읽기만 한다.

| 순서 | 명령 | 결과 |
|---|---|---|
| 0. 사전 확인 1~7 | `C2_VARIANT=a1_g0p5 bash experiments/c2_fixed_center_v1/preflight_c2fixed.sh` | `data/output/c2_fixed_v1/preflight/<변형>_<시각>/` · 마지막 줄 `PREFLIGHT_ALL_PASSED` |
| 1. RQ-VAE (C3만) | `C2_VARIANT=<변형> SEED=42 bash experiments/c2_fixed_center_v1/run_c2fixed_rqvae.sh` | `data/output/rqvae/c2fixed_<변형>_lu0.05_m0.5_s42/` |
| 2. SID | `C2_VARIANT=<변형> bash experiments/c2_fixed_center_v1/run_c2fixed_sid.sh` | `data/output/c2_fixed_v1/sid/<변형>_s42/` |
| 3. 후보 | `C2_VARIANT=<변형> bash experiments/c2_fixed_center_v1/run_c2fixed_candidates.sh` | `data/output/fixedcluster_v1/experiments/c2fixed_<변형>_s42/` (기존 H 와 비교 포함) |
| 4. Transformer 고르기 | `PHASE=select C2_VARIANT=<변형> SEED=42 bash experiments/c2_fixed_center_v1/run_c2fixed_transformer.sh` | `data/output/c2_fixed_v1/transformer/<변형>_seed42/val_summary.json` (Test 안 함) |
| 5. 변형 정하기 | `python experiments/c2_fixed_center_v1/choose_variant.py --write` | 네 변형 Validation 앞 절반 Top-1 최고 → `final_choice.txt` |
| 6. 다른 seed | 정한 변형만 `PHASE=select SEED=123`, `SEED=2026` | |
| 7. Test (한 번) | 정한 변형만 `PHASE=test SEED=42 / 123 / 2026` | `test_metrics.json` (이미 있으면 멈춤, 다른 변형은 거부) |

사전 확인 내용
- P1 `check_settings_vs_final.py`: V1 · H · R checkpoint 의 gin_config 와 이번 gin, Transformer gin 을 항목별 비교. 대조 대상 파일이 없으면 실패
- P2 `preflight/check_alloc_c2.py`: 네 변형 C2 배분 합계 128, 1 ≤ k_c ≤ 사건 수, 독립 재계산과 같음, 번호대 · 중심 · 잔차
- P3 `preflight/check_new_articles.py`: 새 기사 사건 생성 · 갱신 · C2 상속, UNK 예외 (전수 재구현과 비교)
- P5 스모크 1 epoch (`preflight/smoke_verify.py`, SID + `tests/test_gen_sid.py`): loss · 기울기 · C2 중심 고정 · C3 학습 · 저장 / 복원
- P4 `preflight/compare_candidates.py`: 후보는 SID 를 보고 고르므로 기존과 일부 다름. 같은 규칙 · seed, 한 행 안 C123 동점 0, 섞기, SID 와 무관한 부분(사용자 · 시각 · history) 동일, Validation / Test 시간 분리. 겹침 비율은 보고만
- P6 `preflight/check_leakage.py`: 클릭 수 = Train behaviors 만, 사건 · 중심 = Train 기사만, IDF = Train 기사 수, 미래 사건에 붙지 않음
- P7 구조 때문에 바뀌는 gin 항목: 없음 (구조 변경은 모두 코드 쪽)
