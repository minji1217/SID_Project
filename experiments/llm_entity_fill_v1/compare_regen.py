"""3단계 점검: 기존 전처리 · C2 와 LLM 개체를 넣고 다시 만든 것을 비교한다 (읽기만).

  python experiments/llm_entity_fill_v1/compare_regen.py \
      --old-pre data/output/fixedcluster_v1 --new-pre <regen>/pre \
      --old-c2 data/output/c2_fixed_v1 --new-c2 <regen>/c2 \
      --changes <regen>/raw/augment_changes.parquet --out <regen>/regen_compare.json

반드시 통과 (하나라도 실패하면 REGEN_CHECK_FAILED)
  a. Train · 새 기사 목록과 순서(embedding_row)가 같다 (개체는 기사 선별 · 임베딩에 안 쓰임)
  b. 임베딩이 같다 (제목 · 부제목만 씀. GPU 계산 차이 1e-4 까지 허용)
보고 (기준 없음)
  변환표 · 흔한 개체 목록 · 개체 수 변화, 기존 기사(대상 아님) 중 개체 키 · 사건 짝이 바뀐 기사 수,
  대상 기사 중 다른 기사와 사건으로 묶인 수, 새 기사 중 기존 사건에 붙은 수
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl


def rq(pre: Path) -> Path:
    return pre / "exports" / "rqvae_inputs"


def entity_sets(pre: Path) -> dict[int, frozenset]:
    e = pl.read_parquet(rq(pre) / "article_entities.parquet")
    col = "canonical_entity_key" if "canonical_entity_key" in e.columns else e.columns[1]
    d = defaultdict(set)
    for a, k in zip(e["article_id"].cast(pl.Int64).to_list(), e[col].to_list()):
        if k is not None:
            d[a].add(k)
    return {a: frozenset(s) for a, s in d.items()}


def partners(aids: list[int], evs: list[int], keep: set[int]) -> dict[int, frozenset]:
    """기사마다 같은 사건의 다른 기사 (keep 안에서만)."""
    m = defaultdict(set)
    for a, e in zip(aids, evs):
        m[e].add(a)
    return {a: frozenset(x for x in m[e] if x != a and x in keep) for a, e in zip(aids, evs)}


def ev_stats(evs: list[int]) -> dict:
    s = pl.Series(evs).value_counts()
    c = s["count"]
    return {"events": s.height, "single_article_events": int((c == 1).sum()),
            "articles_in_multi_events": int(c.filter(c > 1).sum())}


def main() -> int:
    ap = argparse.ArgumentParser()
    for k in ("old-pre", "new-pre", "old-c2", "new-c2", "changes", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"[멈춤] 이미 있습니다: {a.out}")
    fails = 0
    res: dict = {}

    def chk(ok: bool, msg: str):
        nonlocal fails
        print(("   통과  " if ok else "   실패  ") + msg, flush=True)
        fails += 0 if ok else 1

    ch = pl.read_parquet(a.changes)
    targets = set(ch["article_id"].to_list())
    got = set(ch.filter(pl.col("n_added") > 0)["article_id"].to_list())

    # ---- a. 기사 목록 · b. 임베딩
    print("[기사 · 임베딩]")
    cols = ["article_id", "embedding_row"]
    for f in ("article_master.parquet", "validation_article_master.parquet"):
        o = pl.read_parquet(rq(a.old_pre) / f, columns=cols).sort("embedding_row")
        n = pl.read_parquet(rq(a.new_pre) / f, columns=cols).sort("embedding_row")
        chk(o.equals(n), f"{f}: 기사 {n.height:,}개, 목록 · 순서 같음")
    eo = np.load(rq(a.old_pre) / "article_embeddings.npy", mmap_mode="r")
    en = np.load(rq(a.new_pre) / "article_embeddings.npy", mmap_mode="r")
    diff = float(np.abs(np.asarray(eo, dtype=np.float32) - np.asarray(en, dtype=np.float32)).max()) \
        if eo.shape == en.shape else float("inf")
    chk(diff <= 1e-4, f"임베딩 {en.shape}, 최대 차이 {diff:.2e}")
    res["embedding_max_abs_diff"] = diff

    train_ids = pl.read_parquet(rq(a.new_pre) / "article_master.parquet", columns=["article_id"])["article_id"] \
        .cast(pl.Int64).to_list()
    new_ids = pl.read_parquet(rq(a.new_pre) / "validation_article_master.parquet", columns=["article_id"])["article_id"] \
        .cast(pl.Int64).to_list()
    t_set = set(train_ids)
    keep_train = t_set - targets   # 대상이 아닌 기존 Train 기사

    # ---- 변환표
    print("\n[변환표]")
    mo = pl.read_parquet(a.old_pre / "model_inputs/entity_normalization_map.parquet")
    mn = pl.read_parquet(a.new_pre / "model_inputs/entity_normalization_map.parquet")
    pair = lambda m: set(zip(m["rule"].to_list(), m["variant_entity_key"].to_list(), m["canonical_entity_key"].to_list()))
    po, pn = pair(mo), pair(mn)
    res["map"] = {"old_rows": mo.height, "new_rows": mn.height, "added": len(pn - po), "removed": len(po - pn),
                  "added_examples": sorted(pn - po)[:15], "removed_examples": sorted(po - pn)[:15]}
    print(f"   보고  {mo.height} 줄 → {mn.height} 줄 (새로 생김 {len(pn - po)}, 사라짐 {len(po - pn)})")
    for r in sorted(po - pn)[:10]:
        print(f"         사라짐 {r[0]}: {r[1]} → {r[2]}")
    for r in sorted(pn - po)[:10]:
        print(f"         새로   {r[0]}: {r[1]} → {r[2]}")

    # ---- IDF · 흔한 개체
    print("\n[개체 목록 · 흔한 개체]")
    io = pl.read_parquet(rq(a.old_pre) / "entity_idf.parquet")
    inn = pl.read_parquet(rq(a.new_pre) / "entity_idf.parquet")
    ho = set(io.filter(pl.col("is_high_df"))["entity"].to_list())
    hn = set(inn.filter(pl.col("is_high_df"))["entity"].to_list())
    dfc = "document_frequency" if "document_frequency" in io.columns else "idf"
    j = io.select("entity", pl.col(dfc).alias("o")).join(inn.select("entity", pl.col(dfc).alias("n")), on="entity", how="full",
                                                          coalesce=True)
    res["idf"] = {"old_entities": io.height, "new_entities": inn.height,
                  "only_new": int(j["o"].is_null().sum()), "only_old": int(j["n"].is_null().sum()),
                  "df_changed": int(((j["o"] != j["n"]) & j["o"].is_not_null() & j["n"].is_not_null()).sum()),
                  "high_df_old": len(ho), "high_df_new": len(hn),
                  "high_df_added": sorted(hn - ho), "high_df_removed": sorted(ho - hn)}
    r = res["idf"]
    print(f"   보고  Train 개체 {r['old_entities']:,} → {r['new_entities']:,} (새 개체 {r['only_new']:,}, 사라진 개체 {r['only_old']:,},"
          f" 기사 수가 바뀐 개체 {r['df_changed']:,})")
    print(f"   보고  흔한 개체 {len(ho)} → {len(hn)} · 새로 흔해짐 {sorted(hn - ho)} · 흔하지 않게 됨 {sorted(ho - hn)}")

    # ---- 기존 기사 개체 키
    print("\n[기존 기사 (대상 아님)]")
    so, sn = entity_sets(a.old_pre), entity_sets(a.new_pre)
    key_changed = [x for x in keep_train | (set(new_ids) - targets) if so.get(x, frozenset()) != sn.get(x, frozenset())]
    clu = lambda s, h: s - h
    clu_changed = [x for x in keep_train if clu(so.get(x, frozenset()), ho) != clu(sn.get(x, frozenset()), hn)]
    # 대상 기사 중 LLM 개체를 넣고도 사건 비교용 개체(개체 − 새 흔한 개체)가 없는 기사
    print("\n[대상 기사: 넣은 뒤에도 사건 비교에 쓸 개체가 없는 기사]")
    kinds = dict(zip(ch["article_id"].to_list(), ch["kind"].to_list())) if "kind" in ch.columns else {}
    splits = dict(zip(ch["article_id"].to_list(), ch["split"].to_list())) if "split" in ch.columns else {}
    still = {}
    for x in sorted(targets):
        k = f"{splits.get(x, '?')}_{kinds.get(x, '?')}"
        d = still.setdefault(k, {"n": 0, "still_empty": 0, "llm_none_added": 0, "only_common_after": 0,
                                 "due_to_newly_common": 0})
        d["n"] += 1
        s = sn.get(x, frozenset())
        if not (s - hn):
            d["still_empty"] += 1
            d["llm_none_added"] += x not in got
            d["only_common_after"] += bool(s)
            d["due_to_newly_common"] += bool(s & (hn - ho))
    res["targets_still_no_clustering_entity"] = still
    for k, d in still.items():
        print(f"   보고  {k}: {d['n']:,}개 중 여전히 없음 {d['still_empty']:,}"
              f" (LLM 이 새 개체를 안 줌 {d['llm_none_added']:,} · 개체는 있지만 모두 흔한 개체 {d['only_common_after']:,}"
              f", 그중 새로 흔해진 개체가 있는 기사 {d['due_to_newly_common']:,})")

    # 대상이 아닌 원래 기사 (Train · 새 기사) 중 사건 비교용 개체가 있었는데 0개가 된 기사
    print("\n[대상 아닌 원래 기사: 사건 비교용 개체가 0개가 된 기사]")
    lost = {}
    for name, pool in (("train", keep_train), ("new", set(new_ids) - targets)):
        before = [x for x in pool if so.get(x, frozenset()) - ho]
        gone = [x for x in before if not (sn.get(x, frozenset()) - hn)]
        lost[name] = {"had_clustering_entity": len(before), "became_empty": len(gone),
                      "due_to_newly_common": sum(bool(sn.get(x, frozenset()) & (hn - ho)) for x in gone),
                      "examples": sorted(gone)[:10]}
        r = lost[name]
        print(f"   보고  {name}: 비교용 개체가 있던 {r['had_clustering_entity']:,}개 중 0개가 됨 {r['became_empty']:,}"
              f" (그중 새로 흔해진 개체 때문 {r['due_to_newly_common']:,})")
    res["non_targets_became_empty"] = lost
    res["existing_key_set_changed"] = len(key_changed)
    res["existing_train_clustering_set_changed"] = len(clu_changed)
    print(f"   보고  개체 키가 바뀐 기사 {len(key_changed):,} (변환표 변화 때문) · "
          f"사건 비교용 개체가 바뀐 Train 기사 {len(clu_changed):,} (변환표 · 흔한 개체 변화 때문)")

    # ---- 사건 (C2 고정에서 쓰는 카테고리 안 사건)
    print("\n[사건: C2 고정의 카테고리 안 사건]")
    ao = pl.read_parquet(a.old_c2 / "shared/article_events.parquet", columns=["article_id", "event_id"])
    an = pl.read_parquet(a.new_c2 / "shared/article_events.parquet", columns=["article_id", "event_id"])
    ao = dict(zip(ao["article_id"].cast(pl.Int64).to_list(), ao["event_id"].to_list()))
    an = dict(zip(an["article_id"].cast(pl.Int64).to_list(), an["event_id"].to_list()))
    chk(set(ao) == set(an) == t_set, "C2 사건 표의 Train 기사가 같음")
    ids = sorted(t_set)
    eo_, en_ = [ao[x] for x in ids], [an[x] for x in ids]
    res["events_old"], res["events_new"] = ev_stats(eo_), ev_stats(en_)
    print(f"   보고  사건 {res['events_old']['events']:,} → {res['events_new']['events']:,} · "
          f"두 기사 이상 묶인 기사 {res['events_old']['articles_in_multi_events']:,} → {res['events_new']['articles_in_multi_events']:,}")
    po_, pn_ = partners(ids, eo_, keep_train), partners(ids, en_, keep_train)
    moved = [x for x in keep_train if po_[x] != pn_[x]]
    pa_o, pa_n = partners(ids, eo_, t_set), partners(ids, en_, t_set)
    joined_target = [x for x in keep_train if pa_n[x] - pa_o[x] & targets]
    res["existing_train_partner_changed"] = len(moved)
    res["existing_train_joined_by_target"] = len(joined_target)
    print(f"   보고  기존 Train 기사 {len(keep_train):,} 중 같은 사건의 기존 기사 짝이 바뀐 기사 {len(moved):,}"
          f" · 대상 기사가 새로 같은 사건에 들어온 기사 {len(joined_target):,}")
    tt = [x for x in ids if x in targets]
    res["train_targets"] = {"n": len(tt), "got_entities": len([x for x in tt if x in got]),
                            "in_multi_event_old": sum(bool(pa_o[x]) for x in tt),
                            "in_multi_event_new": sum(bool(pa_n[x]) for x in tt)}
    r = res["train_targets"]
    print(f"   보고  대상 Train 기사 {r['n']:,} (개체 받음 {r['got_entities']:,}): 다른 기사와 같은 사건 "
          f"{r['in_multi_event_old']:,} → {r['in_multi_event_new']:,}")

    # ---- 새 기사
    print("\n[새 기사: 기존 사건에 붙었는지]")
    no = pl.read_parquet(a.old_c2 / "shared/new_article_events.parquet", columns=["article_id", "event_id", "matched"])
    nn = pl.read_parquet(a.new_c2 / "shared/new_article_events.parquet", columns=["article_id", "event_id", "matched"])
    mem_o, mem_n = defaultdict(set), defaultdict(set)
    for x, e in ao.items():
        mem_o[e].add(x)
    for x, e in an.items():
        mem_n[e].add(x)

    def link(df, mem):
        return {int(x): (frozenset(mem[e] & keep_train) if m else None)
                for x, e, m in zip(df["article_id"].to_list(), df["event_id"].to_list(), df["matched"].to_list())}
    lo, ln = link(no, mem_o), link(nn, mem_n)
    chk(set(lo) == set(ln) == set(new_ids), "새 기사 목록이 같음")
    nt = [x for x in new_ids if x in targets]
    nk = [x for x in new_ids if x not in targets]
    res["new_articles"] = {
        "n": len(new_ids), "matched_old": sum(v is not None for v in lo.values()),
        "matched_new": sum(v is not None for v in ln.values()),
        "targets": len(nt), "targets_matched_old": sum(lo[x] is not None for x in nt),
        "targets_matched_new": sum(ln[x] is not None for x in nt),
        "non_target_link_changed": sum(lo[x] != ln[x] for x in nk)}
    r = res["new_articles"]
    print(f"   보고  새 기사 {r['n']:,}: 앞서 나온 사건(Train 또는 먼저 나온 새 기사)에 붙음 {r['matched_old']:,} → {r['matched_new']:,}"
          f" · 대상 {r['targets']:,} 중 {r['targets_matched_old']:,} → {r['targets_matched_new']:,}"
          f" · 대상 아닌 새 기사 중 붙는 곳이 바뀐 기사 {r['non_target_link_changed']:,}")

    res["ok"] = fails == 0
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=list), encoding="utf-8")
    print(f"\n{'REGEN_CHECK_PASSED' if fails == 0 else f'REGEN_CHECK_FAILED ({fails})'} → {a.out}")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
