"""K 고정 실험 전용 사본. 원본 experiments/c2_fixed_center_v1/build_c2.py 는 건드리지 않는다.
바뀐 점은 --k-per-category K (필수) 하나: 모든 카테고리 k_c = min(K, 사건 수), 변형 폴더 a<α>_gk<K>.
나머지(사건 묶기 · 클릭 가중 · KMeans · 중심 · 잔차 · 출력 파일)는 원본과 한 글자도 다르지 않다.

C2 고정 전처리: 카테고리 안 사건 → 클릭 가중 KMeans → 기사별 C2 번호 · C2 중심 · 잔차.

    python experiments/c2_kfixed_v1/build_c2_kfixed.py \
        --input-dir data/output/fixedcluster_v1/exports/rqvae_inputs \
        --raw-dir data/raw \
        --out-root data/output/c2_fixed_v1

입력 (읽기만 함)
  <input-dir>/article_master.parquet     Train 기사 (article_id, embedding_row, model_category_id, published_time)
  <input-dir>/article_embeddings.npy     e5 (행 = embedding_row, 길이 1로 정규화된 값)
  <input-dir>/article_entities.parquet   (article_id, canonical_entity_key)
  <input-dir>/entity_idf.parquet         Train IDF, is_high_df
  <input-dir>/entity_idf_meta.json       unseen IDF, 임계값 0.3, 72시간, high-DF 1%
  <raw-dir>/train/behaviors.parquet      Train 클릭 (article_ids_clicked)

방법
  0. 규칙 확인: 카테고리 제한 없이 먼저 돌려 기존 Train 사건(article_master.event_id)과 똑같은지 본다.
     다르면 멈춘다.
  1. 사건: 기존 Train 사건과 같은 규칙(IDF 가중 Jaccard ≥ 0.3, 72시간, union-find, high-DF 개체 제외)을
     같은 카테고리 기사끼리만 적용한다.
  2. 클릭: Train behaviors 의 article_ids_clicked 를 기사별로 센다 (dataset_stats 와 같은 필터).
  3. 사건 벡터 z(E) = 소속 기사 e5 평균, 사건 무게 W(E) = Σ (1 + 클릭)^α.
  4. 카테고리 수요 D_c = Σ W(E), k_c ∝ D_c^γ (최소 1, 최대 = 그 카테고리 사건 수),
     합은 최대 나머지 방식으로 k_total(128)에 맞춘다.
     (--k-per-category K 를 주면 대신 모든 카테고리 k_c = min(K, 그 카테고리 사건 수), k_total = Σ k_c.
      변형 폴더 이름은 a<α>_gk<K> — γ 자리에 "카테고리마다 K개 고정" 표시)
  5. 카테고리마다 KMeans(n_clusters=k_c, n_init=10, random_state=seed).fit(Z, sample_weight=W).
     C2 번호는 카테고리 전용 번호대 (카테고리 번호 순, 번호대 안에서는 무게 큰 묶음부터).
     C2 중심 = 묶음 안 사건 z 의 W 가중 평균 (e5 공간).
  6. 기사 C2 = 자기 사건의 C2, 잔차 r = e5 − C2 중심.

출력 (<out-root>, 이미 있으면 멈춤. 덮어쓰지 않음)
  shared/train_clicks.parquet      기사별 Train 클릭 수
  shared/article_events.parquet    기사 → 카테고리 안 사건
  shared/events.parquet            사건 (카테고리, 기사 수, 클릭 합, 시작 · 마지막 시각, 개체 목록)
  shared/events_summary.json       사건 수 · 크기 분포
  a<α>_g<γ>/article_c2.parquet     Train 기사별 C2 (embedding_row 순서 = 잔차 행 순서)
  a<α>_g<γ>/c2_centers.npy         (k_total, 768) float32. 행 = C2 번호
  a<α>_g<γ>/train_residuals.npy    (Train 기사 수, 768) float32. 행 = article_c2.parquet 행
  a<α>_g<γ>/c2_codes.parquet       C2 번호별 카테고리 · 사건 수 · 기사 수 · 무게
  a<α>_g<γ>/category_k.parquet     카테고리별 D_c, 몫, k_c, 번호대
  a<α>_g<γ>/event_c2.parquet       사건 → C2, 사건 무게
  a<α>_g<γ>/summary.json           설정 · 개수 · 잔차 크기 · 입력 해시
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl


# ---------------------------------------------------------------- 사건 규칙 (src/build_train.py 와 같음)
class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def idf_weighted_jaccard(left: set, right: set, idf: dict, unseen: float) -> float:
    if not left or not right:
        return 0.0
    inter = left & right
    if not inter:
        return 0.0
    num = sum(idf.get(e, unseen) for e in inter)
    den = sum(idf.get(e, unseen) for e in left | right)
    return 0.0 if den <= 0.0 else float(num / den)


def build_category_events(arts: list[dict], idf: dict, unseen: float, threshold: float,
                          window: timedelta) -> tuple[list[list[dict]], dict]:
    """arts: 한 카테고리 기사들. 반환: 사건 목록 (각 사건 = 기사 목록, 시간순)."""
    arts = sorted(arts, key=lambda a: (a["published_time"], a["article_id"]))
    n = len(arts)
    uf = UnionFind(n)
    pairs = edges = 0
    for i in range(n):
        ti, ei = arts[i]["published_time"], arts[i]["entities"]
        for j in range(i + 1, n):
            if arts[j]["published_time"] - ti > window:
                break
            pairs += 1
            if idf_weighted_jaccard(ei, arts[j]["entities"], idf, unseen) < threshold:
                continue
            uf.union(i, j)
            edges += 1
    comp: dict[int, list[dict]] = {}
    for i in range(n):
        comp.setdefault(uf.find(i), []).append(arts[i])
    events = [sorted(m, key=lambda a: (a["published_time"], a["article_id"])) for m in comp.values()]
    return events, {"time_candidate_pairs": pairs, "similarity_edges": edges}


# ---------------------------------------------------------------- k_c 배정
def allocate_codes(demand: dict, cap: dict, k_total: int, gamma: float, k_min: int = 1) -> tuple[dict, dict]:
    """k_c ∝ D_c^γ, k_min ≤ k_c ≤ cap_c, Σ k_c = k_total. 최대 나머지 방식.

    ① 몫 = 남은 칸 × D_c^γ / Σ D^γ (아직 고정 안 된 카테고리끼리)
    ② 몫이 cap 보다 큰 카테고리는 cap 으로, (그런 것이 없으면) 몫이 k_min 보다 작은 카테고리는 k_min 으로
       고정하고 나머지끼리 ①부터 다시 나눈다.
    ③ 위반이 없으면 내림 후 남는 칸을 소수점 아래가 큰 카테고리부터 1칸씩 준다
       (동점이면 D_c 큰 쪽, 그다음 카테고리 번호 작은 쪽).
    """
    cats = sorted(demand)
    if any(cap[c] < k_min for c in cats):
        raise ValueError("사건 수가 k_min 보다 적은 카테고리가 있습니다")
    if k_min * len(cats) > k_total:
        raise ValueError(f"카테고리 {len(cats)}개 × k_min {k_min} > k_total {k_total}")
    if sum(cap[c] for c in cats) < k_total:
        raise ValueError(f"사건 수 합 {sum(cap[c] for c in cats)} < k_total {k_total}")
    power = {c: float(demand[c]) ** gamma for c in cats}
    fixed: dict = {}
    for _ in range(2 * len(cats) + 2):
        free = [c for c in cats if c not in fixed]
        budget = k_total - sum(fixed.values())
        tot = sum(power[c] for c in free)
        quota = {c: budget * power[c] / tot for c in free}
        high = [c for c in free if quota[c] > cap[c]]
        if high:
            fixed.update({c: cap[c] for c in high})
            continue
        low = [c for c in free if quota[c] < k_min]
        if low:
            fixed.update({c: k_min for c in low})
            continue
        k = {c: int(math.floor(quota[c])) for c in free}
        rest = budget - sum(k.values())
        order = sorted(free, key=lambda c: (-(quota[c] - k[c]), -power[c], c))
        for c in order[:rest]:
            k[c] += 1
        over = [c for c in free if k[c] > cap[c]]
        if over:  # 몫이 cap 과 같은데 +1 을 받은 경우
            fixed.update({c: cap[c] for c in over})
            continue
        final_quota = {**{c: float(v) for c, v in fixed.items()}, **quota}
        k.update(fixed)
        assert sum(k.values()) == k_total
        assert all(k_min <= k[c] <= cap[c] for c in cats)
        return k, final_quota
    raise RuntimeError("k_c 배정이 끝나지 않았습니다")


def allocate_fixed(cap: dict, k_per_category: int) -> tuple[dict, dict]:
    """모든 카테고리 k_c = min(K, 사건 수). 클릭 수요와 무관. 합은 그 결과 그대로 (k_total = Σ k_c)."""
    if k_per_category < 1:
        raise ValueError("k_per_category 는 1 이상")
    k = {c: min(int(k_per_category), int(cap[c])) for c in sorted(cap)}
    if any(v < 1 for v in k.values()):
        raise ValueError("사건이 없는 카테고리가 있습니다")
    return k, {c: float(v) for c, v in k.items()}


# ---------------------------------------------------------------- 보조
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fmt(x: float) -> str:
    return ("%g" % x).replace(".", "p")


def log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def train_clicks(raw_dir: Path) -> pl.DataFrame:
    beh = pl.read_parquet(raw_dir / "train" / "behaviors.parquet",
                          columns=["impression_id", "user_id", "article_ids_clicked"])
    beh = beh.filter(pl.col("impression_id").is_not_null() & pl.col("user_id").is_not_null()
                     & pl.col("article_ids_clicked").is_not_null()
                     & (pl.col("article_ids_clicked").list.len() > 0))
    return (beh.select(pl.col("article_ids_clicked").explode().alias("article_id")).drop_nulls()
            .with_columns(pl.col("article_id").cast(pl.Int64))
            .group_by("article_id").len().rename({"len": "clicks"})
            .with_columns(pl.col("clicks").cast(pl.Int64)))


# ---------------------------------------------------------------- 본체
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, type=Path)
    ap.add_argument("--raw-dir", required=True, type=Path)
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--k-total", type=int, default=128)
    ap.add_argument("--k-min", type=int, default=1)
    ap.add_argument("--k-per-category", type=int, required=True,
                    help="모든 카테고리 k_c = min(이 값, 사건 수). --gammas · --k-total 은 쓰지 않음")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-init", type=int, default=10)
    ap.add_argument("--threshold", type=float, default=None,
                    help="(선택) 사건 묶기 유사도 기준. 없으면 entity_idf_meta.json 값(0.3). 규칙 확인은 항상 meta 값으로 한다")
    ap.add_argument("--category-mapping", type=Path, default=None,
                    help="(선택) model_inputs/category_mapping.parquet. 요약에 카테고리 이름을 붙임")
    args = ap.parse_args()
    fixed_k = args.k_per_category
    if fixed_k is not None and fixed_k < 1:
        print("[멈춤] --k-per-category 는 1 이상이어야 합니다")
        return 1

    from sklearn.cluster import KMeans  # 무거워서 여기서 import

    inp, out_root = args.input_dir, args.out_root
    if out_root.exists():
        print(f"[멈춤] 출력 폴더가 이미 있습니다: {out_root}  (덮어쓰지 않습니다. 다른 --out-root 를 주세요)")
        return 1

    # ---- 입력
    files = ["article_master.parquet", "article_embeddings.npy", "article_entities.parquet",
             "entity_idf.parquet", "entity_idf_meta.json"]
    for f in files:
        if not (inp / f).exists():
            print(f"[멈춤] 입력 파일 없음: {inp / f}")
            return 1
    beh_path = args.raw_dir / "train" / "behaviors.parquet"
    if not beh_path.exists():
        print(f"[멈춤] 입력 파일 없음: {beh_path}")
        return 1
    log("입력 해시 계산")
    input_hashes = {f: sha256(inp / f) for f in files}
    input_hashes["train/behaviors.parquet"] = sha256(beh_path)

    meta = json.loads((inp / "entity_idf_meta.json").read_text(encoding="utf-8"))
    rule_threshold = float(meta["entity_similarity_threshold"])   # 기존 전처리 기준 (규칙 확인용)
    threshold = rule_threshold if args.threshold is None else float(args.threshold)
    if threshold != rule_threshold:
        log(f"사건 기준 {threshold} (기존 전처리 {rule_threshold} 대신). 규칙 확인은 {rule_threshold} 로 한다")
    window = timedelta(hours=int(meta["time_window_hours"]))
    unseen = float(meta["unseen_entity_idf"])
    idf_df = pl.read_parquet(inp / "entity_idf.parquet")
    idf = dict(zip(idf_df["entity"].to_list(), idf_df["idf"].to_list()))
    high_df = set(idf_df.filter(pl.col("is_high_df"))["entity"].to_list())

    am = pl.read_parquet(inp / "article_master.parquet",
                         columns=["article_id", "embedding_row", "model_category_id", "published_time", "event_id"])
    am = am.rename({"event_id": "old_event_id"})
    am = am.with_columns(pl.col("article_id").cast(pl.Int64), pl.col("embedding_row").cast(pl.Int64),
                         pl.col("model_category_id").cast(pl.Int64)).sort("embedding_row")
    if am["article_id"].n_unique() != am.height:
        print("[멈춤] article_master 에 중복 article_id")
        return 1
    emb = np.load(inp / "article_embeddings.npy", mmap_mode="r")
    rows = am["embedding_row"].to_numpy()
    E = np.asarray(emb[rows], dtype=np.float64)
    norms = np.linalg.norm(E, axis=1)
    log(f"Train 기사 {am.height:,}  e5 {E.shape[1]}차원  길이 평균 {norms.mean():.4f} (최소 {norms.min():.4f}, 최대 {norms.max():.4f})")
    if abs(norms.mean() - 1.0) > 1e-3:
        print("[경고] e5 길이가 1이 아닙니다. 정규화된 임베딩인지 확인하세요.")

    ents = pl.read_parquet(inp / "article_entities.parquet").with_columns(pl.col("article_id").cast(pl.Int64))
    key_col = "canonical_entity_key" if "canonical_entity_key" in ents.columns else ents.columns[1]
    ent_map: dict[int, set] = {}
    for aid, key in zip(ents["article_id"].to_list(), ents[key_col].to_list()):
        if key is not None:
            ent_map.setdefault(aid, set()).add(key)

    clicks = train_clicks(args.raw_dir)
    am = (am.join(clicks, on="article_id", how="left").with_columns(pl.col("clicks").fill_null(0))
          .sort("embedding_row"))
    assert (am["embedding_row"].to_numpy() == rows).all()  # E 의 행 순서와 같음
    log(f"Train 클릭: 클릭 있는 기사 {int((am['clicks'] > 0).sum()):,} / {am.height:,}, 클릭 합 {int(am['clicks'].sum()):,}")

    # ---- 1. 카테고리 안 사건
    t0 = time.time()
    by_cat: dict[int, list[dict]] = {}
    for i, r in enumerate(am.iter_rows(named=True)):
        by_cat.setdefault(r["model_category_id"], []).append({
            "idx": i, "article_id": r["article_id"], "published_time": r["published_time"],
            "entities": ent_map.get(r["article_id"], set()) - high_df,
        })
    # 0. 규칙 확인: 카테고리 제한 없이 돌리면 기존 Train 사건(article_master.event_id)과 같아야 한다
    all_arts = [a for c in by_cat for a in by_cat[c]]
    cross, _ = build_category_events(all_arts, idf, unseen, rule_threshold, window)
    old_ev = am["old_event_id"].to_list()
    same = len(cross) == len(set(old_ev)) and all(len({old_ev[a["idx"]] for a in m}) == 1 for m in cross)
    log(f"규칙 확인: 카테고리 제한 없이 {len(cross):,} 사건, 기존 Train 사건 {len(set(old_ev)):,} → "
        + ("같음" if same else "다름"))
    if not same:
        print("[멈춤] 기존 사건 규칙을 재현하지 못했습니다. 입력 폴더가 같은 전처리 결과인지 확인하세요.")
        return 1

    comps, stats = [], {"time_candidate_pairs": 0, "similarity_edges": 0}
    for cat in sorted(by_cat):
        evs, st = build_category_events(by_cat[cat], idf, unseen, threshold, window)
        for k in stats:
            stats[k] += st[k]
        comps.extend((cat, ev) for ev in evs)
    # 사건 번호: 기존과 같이 (시작 시각, 첫 기사 id) 순
    comps.sort(key=lambda x: (x[1][0]["published_time"], x[1][0]["article_id"]))
    n_ev = len(comps)
    ev_of_idx = np.full(am.height, -1, dtype=np.int64)
    ev_rows = []
    for eid, (cat, members) in enumerate(comps):
        es = set()
        for a in members:
            ev_of_idx[a["idx"]] = eid
            es |= a["entities"]
        ev_rows.append({"event_id": eid, "model_category_id": cat, "n_articles": len(members),
                        "first_article_id": members[0]["article_id"],
                        "event_start_time": members[0]["published_time"],
                        "event_last_added_time": members[-1]["published_time"],
                        "event_entities": sorted(es)})
    assert (ev_of_idx >= 0).all()
    am = am.with_columns(pl.Series("event_id", ev_of_idx))
    events = pl.DataFrame(ev_rows)
    sizes = events["n_articles"].to_numpy()
    ev_summary = {
        "train_articles": am.height, "events": n_ev,
        "singleton_events": int((sizes == 1).sum()), "max_event_articles": int(sizes.max()),
        "mean_event_articles": float(sizes.mean()),
        "categories": len(by_cat), **stats,
        "cross_category_events_reproduced": len(cross),
        "rule": {"threshold": threshold, "preprocess_threshold": rule_threshold, "time_window_hours": int(meta["time_window_hours"]),
                 "high_df_entities_removed": len(high_df), "same_category_only": True},
        "seconds": round(time.time() - t0, 1),
    }
    log(f"카테고리 안 사건 {n_ev:,} (1개짜리 {ev_summary['singleton_events']:,}, 최대 {ev_summary['max_event_articles']}), {ev_summary['seconds']}초")

    ev_idx = [np.array([a["idx"] for a in m], dtype=np.int64) for _, m in comps]
    ev_cat = events["model_category_id"].to_numpy()
    Z = np.stack([E[ix].mean(0) for ix in ev_idx])  # (n_ev, d)
    clicks_np = am["clicks"].to_numpy().astype(np.float64)
    ev_clicks = np.array([clicks_np[ix].sum() for ix in ev_idx])
    events = events.with_columns(pl.Series("clicks", ev_clicks.astype(np.int64)))

    cat_names = {}
    if args.category_mapping and args.category_mapping.exists():
        cm = pl.read_parquet(args.category_mapping)
        name_col = "category_str" if "category_str" in cm.columns else cm.columns[0]
        cat_names = dict(zip(cm["model_category_id"].cast(pl.Int64).to_list(), cm[name_col].to_list()))

    # ---- 저장 (공통)
    shared = out_root / "shared"
    shared.mkdir(parents=True)
    am.select("article_id", "clicks").write_parquet(shared / "train_clicks.parquet")
    am.select("article_id", "embedding_row", "model_category_id", "published_time", "event_id",
              "old_event_id").write_parquet(
        shared / "article_events.parquet")
    events.write_parquet(shared / "events.parquet")
    (shared / "events_summary.json").write_text(json.dumps(ev_summary, ensure_ascii=False, indent=2, default=str),
                                               encoding="utf-8")

    cats = sorted(by_cat)
    cap = {c: int((ev_cat == c).sum()) for c in cats}
    all_summ = []

    # ---- 2. 변형마다
    for alpha in args.alphas:
        art_w = (1.0 + clicks_np) ** alpha
        W = np.array([art_w[ix].sum() for ix in ev_idx])
        demand = {c: float(W[ev_cat == c].sum()) for c in cats}
        for gamma in ([None] if fixed_k is not None else args.gammas):
            if fixed_k is None:
                name = f"a{fmt(alpha)}_g{fmt(gamma)}"
                k, quota = allocate_codes(demand, cap, args.k_total, gamma, args.k_min)
                k_total = args.k_total
            else:
                name = f"a{fmt(alpha)}_gk{fixed_k}"
                k, quota = allocate_fixed(cap, fixed_k)
                k_total = sum(k.values())
            vdir = out_root / name
            vdir.mkdir()
            t0 = time.time()

            ev_c2 = np.full(n_ev, -1, dtype=np.int64)
            centers = np.zeros((k_total, E.shape[1]), dtype=np.float64)
            code_rows, cat_rows = [], []
            start = 0
            empty = 0
            for c in cats:
                sel = np.where(ev_cat == c)[0]
                Zc, Wc, kc = Z[sel], W[sel], k[c]
                km = KMeans(n_clusters=kc, n_init=args.n_init, random_state=args.seed).fit(Zc, sample_weight=Wc)
                lab = km.labels_
                # 번호대 안 순서: 묶음 무게 큰 순 (동점이면 KMeans 번호)
                wsum = np.array([Wc[lab == j].sum() for j in range(kc)])
                order = sorted(range(kc), key=lambda j: (-wsum[j], j))
                remap = {old: start + new for new, old in enumerate(order)}
                for j in range(kc):
                    code = remap[j]
                    m = lab == j
                    if m.any():
                        centers[code] = (Zc[m] * Wc[m, None]).sum(0) / Wc[m].sum()
                    else:
                        centers[code] = km.cluster_centers_[j]
                        empty += 1
                    ev_c2[sel[m]] = code
                    code_rows.append({"c2": code, "model_category_id": c, "n_events": int(m.sum()),
                                      "n_articles": int(sum(len(ev_idx[e]) for e in sel[m])),
                                      "weight": float(Wc[m].sum()), "clicks": int(ev_clicks[sel[m]].sum())})
                cat_rows.append({"model_category_id": c, "category": cat_names.get(c),
                                 "n_articles": len(by_cat[c]), "n_events": cap[c],
                                 "clicks": int(ev_clicks[sel].sum()), "D_c": demand[c],
                                 "quota_final": float(quota[c]), "k_c": kc,
                                 "c2_start": start, "c2_end": start + kc - 1})
                start += kc
            assert start == k_total and (ev_c2 >= 0).all()

            # 같은 중심이 두 번 이상 나왔는지 (같은 벡터 사건만 있는 카테고리 등)
            _, uniq_inv, uniq_cnt = np.unique(centers.astype(np.float32), axis=0, return_inverse=True,
                                              return_counts=True)
            duplicate_centers = int((uniq_cnt[uniq_inv.reshape(-1)] > 1).sum())
            art_c2 = ev_c2[ev_of_idx]
            R = E - centers[art_c2]
            rn = np.linalg.norm(R, axis=1)
            cos = (E * centers[art_c2]).sum(1) / (norms * np.linalg.norm(centers[art_c2], axis=1) + 1e-12)
            mean_e = E.mean(0)
            tot_var = float(((E - mean_e) ** 2).sum())
            res_var = float((R ** 2).sum())
            per_code = np.bincount(art_c2, minlength=k_total)

            am.select("article_id", "embedding_row", "model_category_id", "event_id").with_columns(
                pl.Series("c2", art_c2)).write_parquet(vdir / "article_c2.parquet")
            np.save(vdir / "c2_centers.npy", centers.astype(np.float32))
            np.save(vdir / "train_residuals.npy", R.astype(np.float32))
            pl.DataFrame(code_rows).sort("c2").write_parquet(vdir / "c2_codes.parquet")
            pl.DataFrame(cat_rows).write_parquet(vdir / "category_k.parquet")
            pl.DataFrame({"event_id": np.arange(n_ev), "model_category_id": ev_cat, "c2": ev_c2,
                          "weight": W}).write_parquet(vdir / "event_c2.parquet")
            summ = {
                "variant": name, "alpha": alpha, "gamma": gamma, "k_total": k_total,
                "k_per_category": fixed_k,
                "k_min": args.k_min, "seed": args.seed, "n_init": args.n_init,
                "train_articles": am.height, "events": n_ev, "categories": len(cats),
                "empty_codes": empty,
                "used_codes": int((np.bincount(art_c2, minlength=k_total) > 0).sum()),
                "duplicate_center_codes": duplicate_centers,
                "articles_per_code": {"min": int(per_code.min()), "median": float(np.median(per_code)),
                                      "max": int(per_code.max())},
                "events_per_code": {"min": int(min(r["n_events"] for r in code_rows)),
                                    "max": int(max(r["n_events"] for r in code_rows))},
                "residual_norm": {"mean": float(rn.mean()), "median": float(np.median(rn)), "max": float(rn.max())},
                "cos_e5_center_mean": float(cos.mean()),
                "variance_explained_by_c2": 1.0 - res_var / tot_var,
                "k_c": {str(c): k[c] for c in cats},
                "input_dir": str(inp), "input_sha256": input_hashes,
                "seconds": round(time.time() - t0, 1),
            }
            (vdir / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
            all_summ.append(summ)
            log(f"{name}: k_c 최대 {max(k.values())} · 1개인 카테고리 {sum(v == 1 for v in k.values())}, "
                f"빈 코드 {empty}, 중복 중심 {duplicate_centers}, 잔차 길이 평균 {rn.mean():.4f}, C2가 설명한 분산 {summ['variance_explained_by_c2']:.3f}, "
                f"{summ['seconds']}초")

    # ---- 한눈에 보기
    print()
    print("변형        k_c(상위 4)        빈코드  기사/코드(최소·중앙·최대)  잔차길이  설명분산")
    for s in all_summ:
        top = sorted(s["k_c"].values(), reverse=True)[:4]
        apc = s["articles_per_code"]
        print(f"{s['variant']:<11} {str(top):<18} {s['empty_codes']:>5}  "
              f"{apc['min']:>4} · {apc['median']:>6.1f} · {apc['max']:>5}       "
              f"{s['residual_norm']['mean']:.4f}    {s['variance_explained_by_c2']:.3f}")
    print(f"\nC2_PREPROCESS_COMPLETE  {out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
