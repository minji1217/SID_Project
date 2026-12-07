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

## 확인한 것 (이 세션, 가짜 데이터)

- k_c 배정: 실제 데이터 카테고리 수요로 미리 계산해 둔 4벌 표와 모든 카테고리가 같음
- 사건: 전수 비교(모든 기사 쌍)로 다시 묶은 결과와 같음. 사건이 카테고리를 넘지 않음
- 규칙 확인: 기존 사건 번호를 일부러 틀리게 주면 멈추고 출력 폴더를 만들지 않음
- 잔차 = e5 − 중심, 번호대 안에 C2, 중심 = 사건 z 의 W 가중 평균, 모든 사건이 자기 카테고리 안 가장 가까운 중심에 붙음
- 출력 폴더가 있으면 멈춤
