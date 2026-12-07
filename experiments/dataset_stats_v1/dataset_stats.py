"""EB-NeRD 규모 집계 (Train / Validation).

읽기만 하고 원본 · 기존 결과는 건드리지 않는다. 결과는 새 폴더에만 쓴다.

실행 (저장소 루트에서):
    python experiments/dataset_stats_v1/dataset_stats.py

입력: data/raw/articles.parquet, data/raw/{train,validation}/{behaviors,history}.parquet
선택 입력(있으면 같이 비교): data/output/model_inputs/{train_used_article_ids,validation_used_article_ids,article_events}.parquet
출력: data/output/dataset_stats_v1/stats.json, per_category.csv (폴더가 이미 있으면 멈춘다)

기사 집합 규칙은 src/build_train.collect_train_used_article_ids와 같게 맞췄다:
history의 article_id_fixed + behaviors의 article_id · 클릭 · 노출(inview), 그중 articles.parquet에 있는 기사.
(원본 코드의 유효 기사 필터와 behavior 7개 조건 중 일부는 생략했으므로, 처리된 파일이 있으면 그 수를 같이 출력한다.)
"""
import json
import math
import sys
import unicodedata
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MI = ROOT / "data" / "output" / "model_inputs"
OUT = ROOT / "data" / "output" / "dataset_stats_v1"
DF_RATIO = 0.01  # 사건 계산에서 빼는 흔한 개체 기준 (config.EVENT_MAX_ENTITY_DF_RATIO)


def norm_text(x):
    if x is None:
        return None
    t = " ".join(unicodedata.normalize("NFKC", str(x)).strip().split()).lower()
    return t or None


def norm_group(x):
    if x is None:
        return None
    g = unicodedata.normalize("NFKC", str(x)).strip().upper()
    return g or None


def used_ids(split, valid_ids):
    hist = pl.read_parquet(RAW / split / "history.parquet", columns=["user_id", "article_id_fixed"])
    beh = pl.read_parquet(
        RAW / split / "behaviors.parquet",
        columns=["impression_id", "user_id", "article_id", "article_ids_clicked", "article_ids_inview"],
    )
    beh = beh.filter(pl.col("impression_id").is_not_null() & pl.col("user_id").is_not_null()
                     & pl.col("article_ids_clicked").is_not_null()
                     & (pl.col("article_ids_clicked").list.len() > 0))
    s = set(hist.get_column("article_id_fixed").explode().drop_nulls().to_list())
    s |= set(beh.get_column("article_id").drop_nulls().to_list())
    s |= set(beh.get_column("article_ids_clicked").explode().drop_nulls().to_list())
    s |= set(beh.get_column("article_ids_inview").explode().drop_nulls().to_list())
    s &= valid_ids
    hl = hist.get_column("article_id_fixed").list.len()
    info = {
        "users_history": int(hist.get_column("user_id").n_unique()),
        "users_behaviors": int(beh.get_column("user_id").n_unique()),
        "impressions": int(beh.height),
        "clicks": int(beh.get_column("article_ids_clicked").list.len().sum()),
        "inview_per_impression_mean": round(float(beh.get_column("article_ids_inview").list.len().mean()), 2),
        "history_len_mean": round(float(hl.mean()), 1),
        "history_len_median": float(hl.median()),
        "history_len_le5_users": int((hl <= 5).sum()),
        "history_len_ge50_users": int((hl >= 50).sum()),
    }
    clicks = (beh.select(pl.col("article_ids_clicked").explode().alias("article_id"))
              .drop_nulls().group_by("article_id").len().rename({"len": "clicks"}))
    return s, info, clicks


def article_stats(arts, ids, train_entities=None, train_subcats=None, train_cats=None):
    a = arts.filter(pl.col("article_id").is_in(list(ids)))
    cats = set(a.get_column("cat").drop_nulls().to_list())
    sub_all = a.select(pl.col("subcategory").explode()).drop_nulls().get_column("subcategory")
    sub_set = set(sub_all.to_list())
    last = a.get_column("sub_last")
    pairs = a.filter(pl.col("sub_last").is_not_null()).select(["cat", "sub_last"]).unique()
    ent_lists = a.get_column("ent").to_list()
    ent_set = set()
    df = {}
    n_ent = []
    for es in ent_lists:
        es = set(es or [])
        n_ent.append(len(es))
        ent_set |= es
        for e in es:
            df[e] = df.get(e, 0) + 1
    n = a.height
    common = sum(1 for v in df.values() if v >= DF_RATIO * n)
    raw_mentions = int(a.get_column("ner_clusters").list.len().fill_null(0).sum())
    out = {
        "articles": n,
        "categories": len(cats),
        "articles_no_category": int(a.get_column("cat").is_null().sum()),
        "subcategories_any_position": len(sub_set),
        "subcategories_last": int(last.drop_nulls().n_unique()),
        "category_lastsub_pairs": int(pairs.height),
        "articles_no_subcategory": int(last.is_null().sum()),
        "subcategories_per_article_mean": round(float(a.get_column("subcategory").list.len().fill_null(0).mean()), 2),
        "entity_mentions_raw": raw_mentions,
        "entities_unique_normalized": len(ent_set),
        "entities_per_article_mean": round(sum(n_ent) / max(n, 1), 2),
        "entities_per_article_median": sorted(n_ent)[n // 2] if n else 0,
        "articles_no_entity": sum(1 for k in n_ent if k == 0),
        "entities_in_1_article_only": sum(1 for v in df.values() if v == 1),
        "entities_common_df_ge_1pct": common,
    }
    if train_entities is not None:
        out["entities_unseen_in_train"] = len(ent_set - train_entities)
        out["subcategories_unseen_in_train"] = len(sub_set - train_subcats)
        out["categories_unseen_in_train"] = len(cats - train_cats)
    return out, ent_set, sub_set, cats, a


def main():
    if OUT.exists():
        sys.exit(f"{OUT} 가 이미 있습니다. 덮어쓰지 않으려고 멈춥니다. 다른 이름으로 바꿔 실행하세요.")
    arts = pl.read_parquet(RAW / "articles.parquet",
                           columns=["article_id", "category_str", "subcategory", "ner_clusters", "entity_groups"])
    ents = []
    for nc, eg in zip(arts.get_column("ner_clusters").to_list(), arts.get_column("entity_groups").to_list()):
        s = set()
        if nc is not None and eg is not None and len(nc) == len(eg):
            for t, g in zip(nc, eg):
                t, g = norm_text(t), norm_group(g)
                if t and g:
                    s.add(f"{g}::{t}")
        ents.append(sorted(s))
    arts = arts.with_columns(
        pl.Series("ent", ents),
        pl.col("category_str").cast(pl.Utf8).str.strip_chars().replace("", None).alias("cat"),
        pl.col("subcategory").list.last().alias("sub_last"),
    )
    valid = set(arts.get_column("article_id").to_list())

    tr_ids, tr_info, tr_clicks = used_ids("train", valid)
    va_ids, va_info, _ = used_ids("validation", valid)
    tr, tr_ent, tr_sub, tr_cat, tr_a = article_stats(arts, tr_ids)
    va, _, _, _, _ = article_stats(arts, va_ids, tr_ent, tr_sub, tr_cat)
    vo, _, _, _, _ = article_stats(arts, va_ids - tr_ids, tr_ent, tr_sub, tr_cat)

    res = {
        "articles_in_file": len(valid),
        "train": {**tr, **tr_info},
        "validation": {**va, **va_info},
        "validation_only_new": vo,
        "overlap_train_validation_articles": len(tr_ids & va_ids),
    }
    for name, f in [("train_used_processed", "train_used_article_ids.parquet"),
                    ("validation_used_processed", "validation_used_article_ids.parquet")]:
        p = MI / f
        if p.exists():
            res[name] = int(pl.read_parquet(p, columns=["article_id"]).height)

    # 카테고리별 (Train 기준) + Validation 기사 수
    ev = None
    if (MI / "article_events.parquet").exists():
        ev = pl.read_parquet(MI / "article_events.parquet")
        ev = ev.select([c for c in ev.columns if c in ("article_id", "event_id")])
        res["train_events_current"] = int(ev.get_column("event_id").n_unique())
        sizes = ev.group_by("event_id").len().get_column("len")
        res["train_events_single_article"] = int((sizes == 1).sum())
    t = tr_a.join(tr_clicks, on="article_id", how="left").with_columns(pl.col("clicks").fill_null(0))
    t = t.with_columns(pl.col("cat").fill_null("<UNK>"),
                       (1 + pl.col("clicks")).alias("w1"),
                       (1 + pl.col("clicks")).cast(pl.Float64).sqrt().alias("w05"))
    if ev is not None:
        t = t.join(ev, on="article_id", how="left")
    va_a = arts.filter(pl.col("article_id").is_in(list(va_ids))).with_columns(pl.col("cat").fill_null("<UNK>"))
    vcount = va_a.group_by("cat").len().rename({"len": "val_articles"})
    aggs = [pl.len().alias("train_articles"), pl.col("clicks").sum().alias("train_clicks"),
            pl.col("w1").sum().alias("D_alpha1"), pl.col("w05").sum().round(1).alias("D_alpha05"),
            pl.col("sub_last").drop_nulls().n_unique().alias("subcats_last"),
            pl.col("ent").explode().drop_nulls().n_unique().alias("entities")]
    if ev is not None:
        aggs.append(pl.col("event_id").drop_nulls().n_unique().alias("events_current"))
    per = (t.group_by("cat").agg(aggs).join(vcount, on="cat", how="left")
           .with_columns(pl.col("val_articles").fill_null(0)).sort("train_articles", descending=True))
    OUT.mkdir(parents=True)
    per.write_csv(OUT / "per_category.csv")
    (OUT / "stats.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    with pl.Config(tbl_rows=40, tbl_cols=20, tbl_width_chars=200):
        print(per)


if __name__ == "__main__":
    main()
