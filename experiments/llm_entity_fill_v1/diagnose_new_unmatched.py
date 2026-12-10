"""진단 (읽기만): 새 기사가 왜 앞서 나온 사건에 못 붙었나. 가장 비슷한 사건과의 유사도를 0.3 아래까지 본다.

  python experiments/llm_entity_fill_v1/diagnose_new_unmatched.py \
      --input-dir data/output/fixedcluster_v1/exports/rqvae_inputs --c2-root data/output/c2_fixed_v1 --label 기존
  python experiments/llm_entity_fill_v1/diagnose_new_unmatched.py \
      --input-dir data/output/llm_entity_fill_v1/regen/pre/exports/rqvae_inputs \
      --c2-root data/output/llm_entity_fill_v1/regen/c2 --label "LLM 채움"

방법
  새 기사 배정(assign_new_articles.py)과 똑같은 순서 · 규칙으로 다시 처리하면서, 기사마다
  "72시간 안 같은 카테고리 사건 중 가장 높은 유사도"(0.3 미만도)를 기록한다.
  다시 처리한 결과(붙은 사건 · 붙음 여부)가 저장된 new_article_events.parquet 과 하나라도 다르면 멈춘다.

보고
  못 붙은 기사(시간 후보 · 개체 모두 있음)를 가장 높은 유사도로 나눔: 0 (겹치는 개체 없음) · 0~0.1 · 0.1~0.2 · 0.2~0.25 · 0.25~0.3
  기준을 0.25 · 0.2 · 0.15 로 낮추면 붙었을 기사 수 (어림: 앞 기사가 붙으며 사건이 커지는 효과는 빼고 셈)
  0.2~0.3 인 기사 예시 (제목 · 겹친 개체) → 같은 이야기인데 놓친 건지 직접 읽어 보기
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import timedelta
from pathlib import Path

import polars as pl

CENTER = Path(__file__).resolve().parents[1] / "c2_fixed_center_v1"
sys.path.insert(0, str(CENTER))
from assign_new_articles import assign_events  # noqa: E402
from build_c2 import idf_weighted_jaccard  # noqa: E402

BINS = [(0.0, 0.0, "0 (겹치는 개체 없음)"), (0.0, 0.1, "0 초과 ~ 0.1"), (0.1, 0.2, "0.1 ~ 0.2"),
        (0.2, 0.25, "0.2 ~ 0.25"), (0.25, 0.3, "0.25 ~ 0.3")]


def replay(arts: list[dict], events: list[dict], idf: dict, unseen: float, threshold: float,
           window: timedelta) -> list[dict]:
    """assign_events 와 같은 규칙. 덧붙여 기록: best_any (기준 아래 포함 최고 유사도), 그 사건, 겹친 개체."""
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
        n_time = sum(1 for i in by_cat.get(cat, ()) if timedelta(0) <= t_new - events[i]["last"] <= window)
        cands = set()
        for t in ents:
            cands |= inverted.get((cat, t), set())
        best, best_sim, n_over = None, -1.0, 0
        any_i, any_sim, n_share = None, 0.0, 0
        for i in sorted(cands, key=lambda j: events[j]["event_id"]):
            gap = t_new - events[i]["last"]
            if gap < timedelta(0) or gap > window:
                continue
            sim = idf_weighted_jaccard(ents, events[i]["entities"], idf, unseen)
            n_share += 1
            if sim > any_sim:
                any_i, any_sim = i, sim
            if sim < threshold:
                continue
            n_over += 1
            if sim > best_sim:
                best, best_sim = i, sim
        rec = {"article_id": a["article_id"], "n_time": n_time, "n_entities": len(ents), "n_share": n_share,
               "best_any": any_sim,
               "best_any_origin": None if any_i is None else events[any_i]["origin"],
               "shared": sorted(ents & events[any_i]["entities"]) if any_i is not None else []}
        if best is not None:
            e = events[best]
            new_tokens = ents - e["entities"]
            e["entities"] |= ents
            for t in new_tokens:
                inverted.setdefault((cat, t), set()).add(best)
            if t_new > e["last"]:
                e["last"] = t_new
            e["n_new"] += 1
            rec.update(event_id=e["event_id"], matched=True)
        else:
            eid = next_id
            next_id += 1
            events.append({"event_id": eid, "cat": cat, "entities": set(ents), "last": t_new, "first": t_new,
                           "origin": "new", "first_article_id": a["article_id"], "n_new": 1})
            idx = len(events) - 1
            by_cat.setdefault(cat, []).append(idx)
            for t in ents:
                inverted.setdefault((cat, t), set()).add(idx)
            rec.update(event_id=eid, matched=False)
        out.append(rec)
    return out


def load(inp: Path, root: Path):
    meta = json.loads((inp / "entity_idf_meta.json").read_text(encoding="utf-8"))
    threshold = float(meta["entity_similarity_threshold"])
    ev_sum = root / "shared/events_summary.json"
    if ev_sum.exists():
        threshold = float(json.loads(ev_sum.read_text(encoding="utf-8"))["rule"]["threshold"])
    window = timedelta(hours=int(meta["time_window_hours"]))
    unseen = float(meta["unseen_entity_idf"])
    idf_df = pl.read_parquet(inp / "entity_idf.parquet")
    idf = dict(zip(idf_df["entity"].to_list(), idf_df["idf"].to_list()))
    high_df = set(idf_df.filter(pl.col("is_high_df"))["entity"].to_list())
    ev_df = pl.read_parquet(root / "shared/events.parquet")
    events = [{"event_id": int(r["event_id"]), "cat": int(r["model_category_id"]),
               "entities": set(r["event_entities"]), "last": r["event_last_added_time"],
               "first": r["event_start_time"], "origin": "train", "first_article_id": int(r["first_article_id"]),
               "n_new": 0} for r in ev_df.iter_rows(named=True)]
    events.sort(key=lambda e: e["event_id"])
    vm = pl.read_parquet(inp / "validation_article_master.parquet",
                         columns=["article_id", "model_category_id", "published_time"])
    vm = vm.with_columns(pl.col("article_id").cast(pl.Int64), pl.col("model_category_id").cast(pl.Int64))
    vm = vm.sort(["published_time", "article_id"])
    ents_df = pl.read_parquet(inp / "article_entities.parquet").with_columns(pl.col("article_id").cast(pl.Int64))
    key_col = "canonical_entity_key" if "canonical_entity_key" in ents_df.columns else ents_df.columns[1]
    ent_map: dict[int, set] = {}
    for aid, key in zip(ents_df["article_id"].to_list(), ents_df[key_col].to_list()):
        if key is not None:
            ent_map.setdefault(aid, set()).add(key)
    arts = [{"article_id": r["article_id"], "cat": r["model_category_id"], "time": r["published_time"],
             "entities": ent_map.get(r["article_id"], set()) - high_df} for r in vm.iter_rows(named=True)]
    return arts, events, idf, unseen, threshold, window


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--c2-root", type=Path, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--articles", type=Path, default=None, help="제목을 보여줄 원문 (기본: <저장소>/data/raw/articles.parquet)")
    ap.add_argument("--n-examples", type=int, default=12)
    ap.add_argument("--out", type=Path, default=None, help="(선택) 기사별 결과 parquet. 이미 있으면 멈춤")
    a = ap.parse_args()
    if a.out is not None and a.out.exists():
        raise SystemExit(f"[멈춤] 이미 있습니다: {a.out}")

    arts, events, idf, unseen, th, window = load(a.input_dir, a.c2_root)
    official = assign_events(arts, copy.deepcopy(events), idf, unseen, th, window)
    rec = replay(arts, copy.deepcopy(events), idf, unseen, th, window)
    saved = pl.read_parquet(a.c2_root / "shared/new_article_events.parquet", columns=["article_id", "event_id", "matched"])
    saved = {int(x): (int(e), bool(m)) for x, e, m in saved.iter_rows()}
    bad_off = sum((o["event_id"], o["matched"]) != (r["event_id"], r["matched"]) for o, r in zip(official, rec))
    bad_saved = sum(saved.get(r["article_id"]) != (r["event_id"], r["matched"]) for r in rec)
    if bad_off or bad_saved or len(saved) != len(rec):
        print(f"[멈춤] 다시 처리한 결과가 다릅니다: 배정 코드와 {bad_off}개, 저장 파일과 {bad_saved}개")
        return 1
    print(f"== {a.label}  새 기사 {len(rec):,} · 기준 {th} · 시간 창 {window} · 다시 처리 결과가 저장 파일과 같음 (확인)")

    df = pl.DataFrame([{k: v for k, v in r.items() if k != "shared"} for r in rec],
                      schema_overrides={"best_any_origin": pl.String, "best_any": pl.Float64}, infer_schema_length=None)
    um = df.filter(~pl.col("matched"))
    print(f"\n못 붙은 기사 {um.height:,}")
    print(f"  72시간 안 같은 카테고리 사건 0개      {int((um['n_time'] == 0).sum()):>6,}")
    print(f"  비교할 개체 0개 (시간 후보는 있음)    {int(((um['n_time'] > 0) & (um['n_entities'] == 0)).sum()):>6,}")
    core = um.filter((pl.col("n_time") > 0) & (pl.col("n_entities") > 0))
    print(f"  시간 후보 · 개체 다 있음             {core.height:>6,}  ← 아래로 나눔 (가장 높은 유사도)")
    for lo, hi, name in BINS:
        if lo == hi:
            n = int((core["best_any"] == 0).sum())
        else:
            n = int(((core["best_any"] > lo) & (core["best_any"] < hi)).sum()) if lo == 0 else \
                int(((core["best_any"] >= lo) & (core["best_any"] < hi)).sum())
        print(f"    {name:<22} {n:>6,}  ({n / max(core.height, 1):.1%})")
    print(f"  겹치는 개체가 있는 시간 후보 사건 수: 중앙값 {core['n_share'].median()} · 최대 {core['n_share'].max()}")
    print("\n기준을 낮추면 더 붙었을 기사 (어림, 사건이 커지는 효과는 뺌)")
    for t in (0.25, 0.2, 0.15):
        n = int((core["best_any"] >= t).sum())
        print(f"  {t:<5} +{n:,}  → 새 사건 비율 약 {(df.height - df['matched'].sum() - n) / df.height:.1%}"
              f" (지금 {(df.height - df['matched'].sum()) / df.height:.1%})")
    m = df.filter(pl.col("matched"))
    print(f"\n붙은 기사 {m.height:,} 의 유사도: 중앙값 {m['best_any'].median():.3f} · 최소 {m['best_any'].min() if m.height else 0:.3f}")

    # 예시: 0.2 ~ 0.3
    near = [r for r in rec if not r["matched"] and r["n_time"] > 0 and 0.2 <= r["best_any"] < th]
    near.sort(key=lambda r: -r["best_any"])
    arts_path = a.articles or (Path(__file__).resolve().parents[2] / "data/raw/articles.parquet")
    titles = {}
    if arts_path.exists() and near:
        ids = [r["article_id"] for r in near[:a.n_examples]]
        t = pl.read_parquet(arts_path, columns=["article_id", "title"]).with_columns(pl.col("article_id").cast(pl.Int64))
        titles = dict(t.filter(pl.col("article_id").is_in(ids)).iter_rows())
    print(f"\n0.2 ~ 0.3 로 아깝게 못 붙은 기사 예시 (유사도 높은 순, {min(len(near), a.n_examples)} / {len(near)})")
    for r in near[:a.n_examples]:
        print(f"  {r['article_id']}  {r['best_any']:.3f}  [{r['best_any_origin']} 사건]  {titles.get(r['article_id'], '')[:70]}")
        print(f"      겹친 개체: {', '.join(r['shared'][:6])}")

    if a.out is not None:
        df.write_parquet(a.out)
        print(f"\n기사별 결과 → {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
