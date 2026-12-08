"""C2 고정 1b단계: Validation-only(새) 기사에 C2를 준다. RQ-VAE 학습 전에 돌린다.

    python experiments/c2_fixed_center_v1/assign_new_articles.py \
        --input-dir data/output/fixedcluster_v1/exports/rqvae_inputs \
        --c2-root data/output/c2_fixed_v1

규칙 (주 실험 = A: 사건 개체 합집합과 비교, 기존 Validation 배정 코드와 같은 틀)
  1. 새 기사를 발행 시각 순(같으면 article_id 순)으로 한 개씩 처리한다.
  2. 후보 사건: 같은 카테고리 사건 중 0 ≤ (기사 시각 − 사건 마지막 기사 시각) ≤ 72시간.
     <UNK>(model_category_id 0)는 Train 사건이 없으므로 <UNK> 새 사건끼리만 비교한다.
  3. 기사 개체(흔한 개체 제외)와 사건 개체 합집합의 IDF 가중 Jaccard (Train IDF, 미등록 개체는 unseen IDF).
  4. 0.3 이상인 사건 중 유사도 최대, 같으면 사건 번호가 작은 사건에 붙는다.
     → 그 사건의 C2를 받고, 사건 합집합에 기사 개체를 더하고, 마지막 시각을 갱신한다.
  5. 없으면 새 사건을 만든다. C2 = 자기 카테고리 번호대 안에서 e5 유클리드 거리가 가장 가까운 C2 중심
     (같으면 작은 번호). <UNK>만 128개 전체에서 고른다. 새 사건의 C2는 이후 바꾸지 않는다.
  사건끼리 합치지 않고, 이미 배정한 기사의 C2를 바꾸지 않는다. 코사인 fallback 없음.
  Validation 클릭 · 노출 · 전처리 Validation 사건 번호는 읽지 않는다.

사건에 붙는지(사건 상태)는 C2 변형(α, γ)과 무관하므로 한 번만 계산하고,
새 사건의 C2(최근접 중심)만 변형마다 따로 정한다.

입력 (읽기만)
  <input-dir>/validation_article_master.parquet, article_embeddings.npy, article_entities.parquet,
  entity_idf.parquet, entity_idf_meta.json
  <c2-root>/shared/events.parquet, shared/article_events.parquet   (build_c2.py 결과)
  <c2-root>/a*_g*/event_c2.parquet, c2_centers.npy, category_k.parquet

출력 (이미 있으면 멈춤)
  <c2-root>/shared/new_article_events.parquet   새 기사 → 사건 (붙음/새 사건, 유사도, 후보 수)
  <c2-root>/shared/new_events_summary.json
  <c2-root>/a*_g*/new_article_c2.parquet       새 기사별 C2
  <c2-root>/a*_g*/new_article_c2_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_c2 import idf_weighted_jaccard, log, sha256  # noqa: E402

UNK = 0


def assign_events(arts: list[dict], events: list[dict], idf: dict, unseen: float,
                  threshold: float, window: timedelta) -> list[dict]:
    """규칙 A. arts 는 발행 순으로 정렬돼 있어야 한다. events 는 Train 사건 (제자리에서 갱신됨).

    반환: 기사마다 {event_id, matched, similarity, n_over_threshold, n_time_candidates}
    """
    by_cat: dict[int, list[int]] = {}
    inverted: dict[tuple, set] = {}
    for i, e in enumerate(events):
        by_cat.setdefault(e["cat"], []).append(i)
        for t in e["entities"]:
            inverted.setdefault((e["cat"], t), set()).add(i)
    out = []
    next_id = max((e["event_id"] for e in events), default=-1) + 1
    for a in arts:
        cat, t_new, ents = a["cat"], a["time"], a["entities"]
        # 시간 후보 수 (기록용)
        n_time = 0
        for i in by_cat.get(cat, ()):
            gap = t_new - events[i]["last"]
            if timedelta(0) <= gap <= window:
                n_time += 1
        # 개체가 겹치는 같은 카테고리 사건만 유사도 계산 (θ > 0 이라 안 겹치면 0)
        cands = set()
        for t in ents:
            cands |= inverted.get((cat, t), set())
        best, best_sim, n_over = None, -1.0, 0
        for i in sorted(cands, key=lambda j: events[j]["event_id"]):
            gap = t_new - events[i]["last"]
            if gap < timedelta(0) or gap > window:
                continue
            sim = idf_weighted_jaccard(ents, events[i]["entities"], idf, unseen)
            if sim < threshold:
                continue
            n_over += 1
            if sim > best_sim:  # 같으면 앞(번호 작은) 사건 유지
                best, best_sim = i, sim
        if best is not None:
            e = events[best]
            new_tokens = ents - e["entities"]
            e["entities"] |= ents
            for t in new_tokens:
                inverted.setdefault((cat, t), set()).add(best)
            if t_new > e["last"]:
                e["last"] = t_new
            e["n_new"] += 1
            out.append({"event_id": e["event_id"], "matched": True, "similarity": best_sim,
                        "n_over_threshold": n_over, "n_time_candidates": n_time})
        else:
            eid = next_id
            next_id += 1
            events.append({"event_id": eid, "cat": cat, "entities": set(ents), "last": t_new,
                           "first": t_new, "origin": "new", "first_article_id": a["article_id"], "n_new": 1})
            idx = len(events) - 1
            by_cat.setdefault(cat, []).append(idx)
            for t in ents:
                inverted.setdefault((cat, t), set()).add(idx)
            out.append({"event_id": eid, "matched": False, "similarity": float("nan"),
                        "n_over_threshold": 0, "n_time_candidates": n_time})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, type=Path)
    ap.add_argument("--c2-root", required=True, type=Path)
    args = ap.parse_args()
    inp, root = args.input_dir, args.c2_root

    variants = sorted(p for p in root.glob("a*_g*") if p.is_dir())
    if not variants:
        print(f"[멈춤] 변형 폴더가 없습니다: {root} (build_c2.py 를 먼저 돌리세요)")
        return 1
    targets = [root / "shared/new_article_events.parquet", root / "shared/new_events_summary.json"]
    targets += [v / f for v in variants for f in ("new_article_c2.parquet", "new_article_c2_summary.json")]
    exist = [str(t) for t in targets if t.exists()]
    if exist:
        print("[멈춤] 결과 파일이 이미 있습니다 (덮어쓰지 않음):\n  " + "\n  ".join(exist))
        return 1
    files = ["validation_article_master.parquet", "article_embeddings.npy", "article_entities.parquet",
             "entity_idf.parquet", "entity_idf_meta.json"]
    for f in files:
        if not (inp / f).exists():
            print(f"[멈춤] 입력 파일 없음: {inp / f}")
            return 1

    # ---- Train 기준 값
    meta = json.loads((inp / "entity_idf_meta.json").read_text(encoding="utf-8"))
    threshold = float(meta["entity_similarity_threshold"])
    # Train 사건을 만든 기준(build_c2 --threshold)과 같게 한다. 기본은 meta 값과 같음
    ev_sum = root / "shared/events_summary.json"
    if ev_sum.exists():
        th_build = float(json.loads(ev_sum.read_text(encoding="utf-8"))["rule"]["threshold"])
        if th_build != threshold:
            log(f"사건 기준 {th_build} (Train 사건과 같게, 전처리 {threshold} 대신)")
            threshold = th_build
    window = timedelta(hours=int(meta["time_window_hours"]))
    unseen = float(meta["unseen_entity_idf"])
    idf_df = pl.read_parquet(inp / "entity_idf.parquet")
    idf = dict(zip(idf_df["entity"].to_list(), idf_df["idf"].to_list()))
    high_df = set(idf_df.filter(pl.col("is_high_df"))["entity"].to_list())

    ev_df = pl.read_parquet(root / "shared/events.parquet")
    train_ids = set(pl.read_parquet(root / "shared/article_events.parquet", columns=["article_id"])["article_id"].to_list())
    events = [{"event_id": int(r["event_id"]), "cat": int(r["model_category_id"]),
               "entities": set(r["event_entities"]), "last": r["event_last_added_time"],
               "first": r["event_start_time"], "origin": "train", "first_article_id": int(r["first_article_id"]),
               "n_new": 0} for r in ev_df.iter_rows(named=True)]
    events.sort(key=lambda e: e["event_id"])
    n_train_events = len(events)
    train_cats = {e["cat"] for e in events}

    # ---- 새 기사
    vm = pl.read_parquet(inp / "validation_article_master.parquet",
                         columns=["article_id", "embedding_row", "model_category_id", "published_time"])
    vm = vm.with_columns(pl.col("article_id").cast(pl.Int64), pl.col("embedding_row").cast(pl.Int64),
                         pl.col("model_category_id").cast(pl.Int64))
    if vm["article_id"].n_unique() != vm.height:
        print("[멈춤] validation_article_master 에 중복 article_id")
        return 1
    overlap = set(vm["article_id"].to_list()) & train_ids
    if overlap:
        print(f"[멈춤] Train 기사와 겹치는 새 기사가 있습니다 (Train SID 를 써야 함): {sorted(overlap)[:10]}")
        return 1
    if vm["published_time"].null_count():
        print("[멈춤] 발행 시각이 없는 새 기사가 있습니다")
        return 1
    vm = vm.sort(["published_time", "article_id"])
    ents_df = pl.read_parquet(inp / "article_entities.parquet").with_columns(pl.col("article_id").cast(pl.Int64))
    key_col = "canonical_entity_key" if "canonical_entity_key" in ents_df.columns else ents_df.columns[1]
    ent_map: dict[int, set] = {}
    for aid, key in zip(ents_df["article_id"].to_list(), ents_df[key_col].to_list()):
        if key is not None:
            ent_map.setdefault(aid, set()).add(key)
    arts = [{"article_id": r["article_id"], "cat": r["model_category_id"], "time": r["published_time"],
             "entities": ent_map.get(r["article_id"], set()) - high_df} for r in vm.iter_rows(named=True)]
    unknown_cat = sorted({a["cat"] for a in arts} - train_cats - {UNK})
    if unknown_cat:
        print(f"[멈춤] Train 사건이 없는 카테고리 번호(<UNK> 아님): {unknown_cat}")
        return 1

    t0 = time.time()
    res = assign_events(arts, events, idf, unseen, threshold, window)
    log(f"새 기사 {len(arts):,}: 기존 사건에 붙음 {sum(r['matched'] for r in res):,}, "
        f"새 사건 {len(events) - n_train_events:,}, {time.time() - t0:.1f}초")

    ne = vm.select("article_id", "embedding_row", "model_category_id", "published_time").with_columns(
        pl.Series("event_id", [r["event_id"] for r in res], dtype=pl.Int64),
        pl.Series("matched", [r["matched"] for r in res]),
        pl.Series("event_origin", ["train" if r["event_id"] < n_train_events else "new" for r in res]),
        pl.Series("similarity", [r["similarity"] for r in res], dtype=pl.Float64),
        pl.Series("n_over_threshold", [r["n_over_threshold"] for r in res], dtype=pl.Int64),
        pl.Series("n_time_candidates", [r["n_time_candidates"] for r in res], dtype=pl.Int64),
        pl.Series("n_entities", [len(a["entities"]) for a in arts], dtype=pl.Int64),
        pl.Series("process_order", np.arange(len(arts)), dtype=pl.Int64),
    )
    # 어떻게 C2 를 받았나: Train 사건 상속 / 새 사건 첫 기사(최근접) / 새 사건에 붙음(상속)
    new_ev_first = {e["event_id"]: e["first_article_id"] for e in events[n_train_events:]}
    how = ["train_event" if r["event_id"] < n_train_events
           else ("new_event_first" if new_ev_first[r["event_id"]] == a["article_id"] else "new_event_joined")
           for r, a in zip(res, arts)]
    ne = ne.with_columns(pl.Series("how", how))
    span_h = [((e["last"] - e["first"]).total_seconds() / 3600) for e in events if e["n_new"] > 0]
    summ = {
        "new_articles": len(arts),
        "how": {k: int(v) for k, v in zip(*np.unique(ne["how"].to_numpy(), return_counts=True))},
        "new_events": len(events) - n_train_events,
        "train_events_that_got_new_articles": sum(1 for e in events[:n_train_events] if e["n_new"] > 0),
        "unk_articles": int((ne["model_category_id"] == UNK).sum()),
        "no_entity_articles": int((ne["n_entities"] == 0).sum()),
        "multi_candidate_articles(>=2 events over threshold)": int((ne["n_over_threshold"] >= 2).sum()),
        "touched_events_span_hours": {"max": float(max(span_h)) if span_h else 0.0,
                                      "over_72h": int(sum(s > 72 for s in span_h))},
        "rule": {"compare": "event entity union (A)", "time_from": "event last article",
                 "threshold": threshold, "time_window_hours": int(meta["time_window_hours"]),
                 "tie": "smaller event_id", "same_category_only": True, "unk": "UNK new events only",
                 "cosine_fallback": False},
        "input_sha256": {f: sha256(inp / f) for f in files},
    }
    ne.write_parquet(root / "shared/new_article_events.parquet")
    (root / "shared/new_events_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2,
                                                                     default=str), encoding="utf-8")

    # ---- 변형마다 C2
    emb = np.load(inp / "article_embeddings.npy", mmap_mode="r")
    E = np.asarray(emb[ne["embedding_row"].to_numpy()], dtype=np.float64)
    norms = np.linalg.norm(E, axis=1)
    if abs(norms.mean() - 1.0) > 1e-3:
        print("[경고] 새 기사 e5 길이가 1이 아닙니다.")
    ev_ids = ne["event_id"].to_numpy()
    cats = ne["model_category_id"].to_numpy()
    for v in variants:
        C = np.load(v / "c2_centers.npy").astype(np.float64)
        ck = pl.read_parquet(v / "category_k.parquet")
        band = {int(r["model_category_id"]): (int(r["c2_start"]), int(r["c2_end"])) for r in ck.iter_rows(named=True)}
        owner = np.empty(C.shape[0], dtype=np.int64)
        for c, (s, e) in band.items():
            owner[s:e + 1] = c
        ec = pl.read_parquet(v / "event_c2.parquet")
        ev_c2 = dict(zip(ec["event_id"].to_list(), ec["c2"].to_list()))
        c2 = np.full(len(ne), -1, dtype=np.int64)
        dist_new = np.full(len(ne), np.nan)
        for i in range(len(ne)):  # 처리 순서대로: 새 사건의 첫 기사가 먼저 나온다
            eid = int(ev_ids[i])
            if eid in ev_c2:
                c2[i] = ev_c2[eid]
                continue
            cat = int(cats[i])
            s, e = (0, C.shape[0] - 1) if cat == UNK else band[cat]
            d = ((C[s:e + 1] - E[i]) ** 2).sum(1)
            j = int(np.argmin(d))  # 같으면 작은 번호
            c2[i] = s + j
            dist_new[i] = float(d[j])
            ev_c2[eid] = s + j  # 새 사건 C2 고정 → 뒤 기사는 상속
        assert (c2 >= 0).all()
        own = owner[c2]
        viol = int(((own != cats) & (cats != UNK)).sum())
        if viol:
            print(f"[멈춤] {v.name}: 번호대를 벗어난 C2 {viol}건")
            return 1
        out = ne.select("article_id", "embedding_row", "model_category_id", "published_time", "event_id",
                        "how").with_columns(pl.Series("c2", c2), pl.Series("c2_owner_category", own),
                                            pl.Series("nearest_dist2", dist_new))
        out.write_parquet(v / "new_article_c2.parquet")
        vs = {"variant": v.name, "new_articles": len(ne),
              "c2_by_how": {h: int((out["how"] == h).sum()) for h in ["train_event", "new_event_first", "new_event_joined"]},
              "band_violations_excluding_unk": viol,
              "unk_articles": int((cats == UNK).sum()),
              "distinct_c2_used": int(len(np.unique(c2))),
              "nearest_dist2_mean": float(np.nanmean(dist_new)) if np.isfinite(dist_new).any() else None}
        (v / "new_article_c2_summary.json").write_text(json.dumps(vs, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"{v.name}: 새 기사 C2 {len(ne):,} (번호대 위반 0, 쓴 C2 {vs['distinct_c2_used']}개)")

    print()
    for k, val in summ.items():
        if k not in ("rule", "input_sha256"):
            print(f"  {k}: {val}")
    print(f"\nNEW_ARTICLE_C2_COMPLETE  {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
