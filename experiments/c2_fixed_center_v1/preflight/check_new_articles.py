"""사전 확인 3: 새 기사(Validation 전용) 사건 · C2 를 1b 코드 없이 다시 계산해 대조한다 (읽기만).

    python check_new_articles.py --c2-root data/output/c2_fixed_v1 --input-dir <rqvae_inputs>

  a. 전수 재구현(색인 없이 매번 모든 사건을 훑음)과 사건 번호 · 붙은 방식이 같음
     - 같은 카테고리 사건만, 0 ≤ 기사 시각 − 사건 마지막 시각 ≤ 72h, IDF 가중 Jaccard(기사 개체, 사건 개체 합집합) ≥ 0.3
     - 가장 큰 유사도, 같으면 사건 번호 작은 쪽. 붙으면 합집합 · 마지막 시각 갱신. 못 붙으면 새 사건
     - 개체가 없거나 무게 합이 0 이면 못 붙음, Train 에 없던 개체 IDF = 전처리 meta 값, 흔한 개체 제외
  b. 앞 기사 배정은 뒤 기사에 영향받지 않음 (1b 코드에 앞 k 개만 넣어도 같은 결과)
  c. <UNK>: <UNK> 기사는 <UNK> 새 사건에만 붙고, Train 사건 · 다른 카테고리 사건에 붙지 않음
  d. 변형마다 C2: Train 사건에 붙음 → 그 사건 C2 / 새 사건 첫 기사 → 자기 번호대 안 최근접 중심
     (<UNK> 는 128개 전체) / 새 사건 뒤 기사 → 첫 기사 C2 상속. <UNK> 외에는 번호대 위반 0
"""
import argparse
import copy
import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

UNK = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c2-root", required=True)
    ap.add_argument("--input-dir", required=True)
    a = ap.parse_args()
    root, inp = Path(a.c2_root), Path(a.input_dir)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from assign_new_articles import assign_events  # b 에서만 (1b 코드의 앞 k 개 불변 확인)

    meta = json.loads((inp / "entity_idf_meta.json").read_text())
    th, win, unseen = meta["entity_similarity_threshold"], timedelta(hours=meta["time_window_hours"]), meta["unseen_entity_idf"]
    idf_df = pl.read_parquet(inp / "entity_idf.parquet")
    idf = dict(zip(idf_df["entity"], idf_df["idf"]))
    high = set(idf_df.filter(pl.col("is_high_df"))["entity"])
    fails = 0

    def chk(ok, msg):
        nonlocal fails
        print(("   통과  " if ok else "   실패  ") + msg)
        fails += 0 if ok else 1

    def jac(x, y):
        inter = x & y
        if not inter:
            return 0.0
        den = sum(idf.get(e, unseen) for e in x | y)
        return sum(idf.get(e, unseen) for e in inter) / den if den > 0 else 0.0

    ev_df = pl.read_parquet(root / "shared/events.parquet")
    base = [{"event_id": r["event_id"], "cat": r["model_category_id"], "entities": set(r["event_entities"]),
             "last": r["event_last_added_time"], "first": r["event_start_time"], "origin": "train",
             "first_article_id": r["first_article_id"], "n_new": 0} for r in ev_df.iter_rows(named=True)]
    n_train_ev = len(base)
    vm = pl.read_parquet(inp / "validation_article_master.parquet").sort(["published_time", "article_id"])
    ents = {}
    for aid, k in pl.read_parquet(inp / "article_entities.parquet").iter_rows():
        ents.setdefault(aid, set()).add(k)
    arts = [{"article_id": r["article_id"], "cat": r["model_category_id"], "time": r["published_time"],
             "entities": ents.get(r["article_id"], set()) - high} for r in vm.iter_rows(named=True)]
    train_ids = set(pl.read_parquet(inp / "article_master.parquet")["article_id"])
    chk(not (train_ids & set(vm["article_id"])), f"새 기사 {len(arts):,}개는 Train 기사와 겹치지 않음")

    # ---- a. 전수 재구현
    evs = sorted(copy.deepcopy(base), key=lambda e: e["event_id"])  # 새 사건은 번호가 커지며 뒤에 붙으므로 늘 번호 순
    ref, how = [], []
    first_of = {}
    for x in arts:
        best, bs = None, -1.0
        for e in evs:
            if e["cat"] != x["cat"]:
                continue
            g = x["time"] - e["last"]
            if g < timedelta(0) or g > win:
                continue
            s = jac(x["entities"], e["entities"])
            if s >= th and s > bs:
                best, bs = e, s
        if best is None:
            nid = max(e["event_id"] for e in evs) + 1
            evs.append({"event_id": nid, "cat": x["cat"], "entities": set(x["entities"]), "last": x["time"]})
            ref.append(nid)
            how.append("new_event_first")
        else:
            best["entities"] |= x["entities"]
            best["last"] = max(best["last"], x["time"])
            ref.append(best["event_id"])
            how.append("train_event" if best["event_id"] < n_train_ev else "new_event_joined")
    ne = pl.read_parquet(root / "shared/new_article_events.parquet").sort("process_order")
    chk(ne["article_id"].to_list() == [x["article_id"] for x in arts], "처리 순서 = (발행 시각, article_id) 순")
    chk(ne["event_id"].to_list() == ref, "사건 번호 = 전수 재구현")
    chk(ne["how"].to_list() == how, "붙은 방식(train_event · new_event_first · new_event_joined) = 전수 재구현")
    cnt = {h: how.count(h) for h in ["train_event", "new_event_first", "new_event_joined"]}
    n_unk = sum(x["cat"] == UNK for x in arts)
    n_noent = sum(not x["entities"] for x in arts)
    print(f"   방식별 {cnt} · <UNK> {n_unk} · 개체 없는 기사 {n_noent}")

    # ---- b. 미래 기사 불변 (1b 코드)
    full = assign_events(arts, copy.deepcopy(base), idf, unseen, th, win)
    n = len(arts)
    ks = sorted({1, n // 3, n // 2, n - 1} - {0})
    ok = all([r["event_id"] for r in assign_events(arts[:k], copy.deepcopy(base), idf, unseen, th, win)]
             == [r["event_id"] for r in full[:k]] for k in ks)
    chk(ok and [r["event_id"] for r in full] == ref, f"뒤 기사를 빼도 앞 기사 배정이 같음 (k = {', '.join(map(str, ks))})")

    # ---- c. 카테고리 · <UNK>
    ev_cat = {e["event_id"]: e["cat"] for e in evs}
    chk(all(ev_cat[eid] == x["cat"] for eid, x in zip(ref, arts)), "모든 기사가 같은 카테고리 사건에만 붙음")
    chk(all(eid >= n_train_ev for eid, x in zip(ref, arts) if x["cat"] == UNK), "<UNK> 기사는 Train 사건에 붙지 않음 (<UNK> 새 사건끼리만)")

    # ---- d. 변형별 C2
    emb = np.load(inp / "article_embeddings.npy", mmap_mode="r")
    for v in sorted(p for p in root.glob("a*_g*") if p.is_dir()):
        out = pl.read_parquet(v / "new_article_c2.parquet").join(ne.select("article_id", "process_order"), on="article_id").sort("process_order")
        C = np.load(v / "c2_centers.npy").astype(np.float64)
        ck = pl.read_parquet(v / "category_k.parquet")
        band = {r["model_category_id"]: (r["c2_start"], r["c2_end"]) for r in ck.iter_rows(named=True)}
        ec = dict(pl.read_parquet(v / "event_c2.parquet").select("event_id", "c2").iter_rows())
        first_c2, bad, viol = {}, 0, 0
        for r in out.iter_rows(named=True):
            eid = r["event_id"]
            if eid in ec:
                bad += int(r["c2"] != ec[eid] or r["how"] != "train_event")
            elif eid not in first_c2:
                s0, s1 = (0, C.shape[0] - 1) if r["model_category_id"] == UNK else band[r["model_category_id"]]
                d = ((C[s0:s1 + 1] - np.asarray(emb[r["embedding_row"]], dtype=np.float64)) ** 2).sum(1)
                bad += int(r["c2"] != s0 + int(np.argmin(d)) or r["how"] != "new_event_first")
                first_c2[eid] = r["c2"]
            else:
                bad += int(r["c2"] != first_c2[eid] or r["how"] != "new_event_joined")
            if r["model_category_id"] != UNK:
                s0, s1 = band[r["model_category_id"]]
                viol += int(not s0 <= r["c2"] <= s1)
        chk(out.height == n and bad == 0 and viol == 0,
            f"{v.name}: Train 사건 C2 상속 · 새 사건 최근접(<UNK> 128개 전체) · 새 사건 상속 (틀림 {bad}, 번호대 위반 {viol})")
    print(f"\n{'NEW_ARTICLE_CHECK_PASSED' if fails == 0 else f'NEW_ARTICLE_CHECK_FAILED ({fails})'}")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
