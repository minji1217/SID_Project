"""LLM 요청 파일 만들기 (API 는 부르지 않음).

  # 1단계: 품질 테스트. 개체가 있는 Train 기사 300개 (카테고리 비율대로, seed 42)
  python experiments/llm_entity_fill_v1/make_requests.py --stage quality \
      --input-dir data/output/fixedcluster_v1/exports/rqvae_inputs \
      --map data/output/fixedcluster_v1/model_inputs/entity_normalization_map.parquet \
      --raw-dir data/raw --out-dir data/output/llm_entity_fill_v1/quality

  # 2단계: 전체 채우기. 사건 비교에 쓸 개체가 없는 Train 기사 + 새 기사
  python experiments/llm_entity_fill_v1/make_requests.py --stage fill ... --out-dir data/output/llm_entity_fill_v1/fill

"사건 비교에 쓸 개체가 없다" = 개체가 없거나 흔한 개체(Train 1% 이상)뿐이다.
예시 기사: 카테고리마다 같은 2개 (대상 기사와 겹치지 않음, 본문이 짧고 개체가 있는 Train 기사).

출력 (<out-dir>, 이미 있으면 멈춤)
  requests.jsonl      Batch 요청 (한 줄 = 기사 하나)
  targets.parquet     article_id · split · 카테고리 · custom_id · 본문 잘림 여부 · 원래 개체 수
  examples.parquet    카테고리별 예시 기사
  settings.json       설정 · 개수 · 입력 해시
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from common import (UNK_CATEGORY, Inputs, build_request, custom_id_of, ensure_new, examples_block, log,
                    raw_entity_list, sha256, write_json_new, write_parquet_new)


def allocate(counts: dict[int, int], total: int) -> dict[int, int]:
    """카테고리별 뽑을 개수: 비율대로, 나머지는 큰 소수점 순 (최대 나머지 방식)."""
    n = sum(counts.values())
    if total > n:
        raise SystemExit(f"[멈춤] 뽑을 수 {total} > 대상 {n}")
    raw = {c: total * v / n for c, v in counts.items()}
    out = {c: int(np.floor(x)) for c, x in raw.items()}
    rest = total - sum(out.values())
    for c in sorted(raw, key=lambda c: (-(raw[c] - out[c]), c))[:rest]:
        out[c] += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["quality", "fill"], required=True)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--map", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=300, help="quality 단계 기사 수")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="claude-haiku-5-5", choices=["claude-haiku-5-5", "claude-opus-5-5"])
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--max-body-chars", type=int, default=15000, help="본문이 이보다 길면 자름 (자른 기사 수는 기록)")
    ap.add_argument("--n-examples", type=int, default=2)
    ap.add_argument("--example-body-min", type=int, default=300)
    ap.add_argument("--example-body-max", type=int, default=2000)
    args = ap.parse_args()

    out = args.out_dir
    files = [out / f for f in ("requests.jsonl", "targets.parquet", "examples.parquet", "settings.json")]
    ensure_new(*files)
    inp = Inputs(args.input_dir, args.map, args.raw_dir)
    rng = np.random.RandomState(args.seed)

    train = inp.train.with_columns(
        pl.Series("n_raw", [len(inp.entities.get(a, ())) for a in inp.train["article_id"].to_list()]),
        pl.Series("n_clu", [len(inp.clustering_set(a)) for a in inp.train["article_id"].to_list()]),
    ).with_columns(pl.lit("train").alias("split"))
    new = inp.new.with_columns(
        pl.Series("n_raw", [len(inp.entities.get(a, ())) for a in inp.new["article_id"].to_list()]),
        pl.Series("n_clu", [len(inp.clustering_set(a)) for a in inp.new["article_id"].to_list()]),
    ).with_columns(pl.lit("new").alias("split"))

    counts = {
        "train_articles": train.height,
        "train_no_entity": int((train["n_raw"] == 0).sum()),
        "train_only_common_entity": int(((train["n_raw"] > 0) & (train["n_clu"] == 0)).sum()),
        "new_articles": new.height,
        "new_no_entity": int((new["n_raw"] == 0).sum()),
        "new_only_common_entity": int(((new["n_raw"] > 0) & (new["n_clu"] == 0)).sum()),
    }
    log("기사 수: " + json.dumps(counts, ensure_ascii=False))

    eligible = train.filter(pl.col("n_clu") > 0)  # 사건 비교에 쓸 개체가 있는 Train 기사
    if args.stage == "quality":
        cat_counts = dict(eligible.group_by("model_category_id").len().iter_rows())
        alloc = allocate(cat_counts, args.n)
        picked = []
        for cat in sorted(alloc):
            ids = sorted(eligible.filter(pl.col("model_category_id") == cat)["article_id"].to_list())
            picked += [int(x) for x in rng.choice(ids, size=alloc[cat], replace=False)] if alloc[cat] else []
        targets = eligible.filter(pl.col("article_id").is_in(picked))
        log(f"품질 테스트: 개체 있는 Train {eligible.height:,}개 중 {targets.height}개 (카테고리 {sum(v > 0 for v in alloc.values())}개)")
    else:
        targets = pl.concat([train.filter(pl.col("n_clu") == 0), new.filter(pl.col("n_clu") == 0)])
        log(f"전체 채우기: Train {int((targets['split'] == 'train').sum()):,} + 새 기사 {int((targets['split'] == 'new').sum()):,}"
            f" = {targets.height:,}")
    targets = targets.sort("split", "article_id", descending=[True, False])
    target_ids = set(targets["article_id"].to_list())

    # ---- 예시 기사 (카테고리별 같은 n개)
    pool_ids = [a for a in eligible["article_id"].to_list() if a not in target_ids]
    pool = inp.load_texts(pool_ids).join(eligible.select("article_id", "model_category_id"), on="article_id")
    pool = pool.with_columns(pl.col("body").fill_null("").str.len_chars().alias("body_len"))
    pool = pool.filter(pl.col("body_len").is_between(args.example_body_min, args.example_body_max))
    pool = pool.with_columns(pl.Series("n_ex", [len(raw_entity_list(r)) for r in pool.iter_rows(named=True)]))
    pool = pool.filter(pl.col("n_ex").is_between(2, 15)).sort("article_id")

    cats = sorted(set(targets["model_category_id"].to_list()))
    example_rows, ex_records = {}, []
    for cat in cats:
        cand = pool.filter(pl.col("model_category_id") == cat)
        source = "same_category"
        if cand.height < args.n_examples:  # 예: <UNK> 카테고리
            cand, source = pool, "any_category"
        idx = sorted(rng.choice(cand.height, size=args.n_examples, replace=False).tolist())
        rows = [cand.row(i, named=True) for i in idx]
        example_rows[cat] = rows
        for r in rows:
            ex_records.append({"model_category_id": cat, "article_id": r["article_id"], "source": source,
                               "body_len": r["body_len"], "n_entities": r["n_ex"]})

    # ---- 요청
    texts = {r["article_id"]: r for r in inp.load_texts(sorted(target_ids)).iter_rows(named=True)}
    blocks = {cat: examples_block(rows, args.example_body_max) for cat, rows in example_rows.items()}
    out.mkdir(parents=True, exist_ok=True)
    cut_flags, n_written = [], 0
    with open(out / "requests.jsonl", "x", encoding="utf-8") as f:
        for r in targets.iter_rows(named=True):
            req, cut = build_request(custom_id_of(r["article_id"]), texts[r["article_id"]], blocks[r["model_category_id"]],
                                     args.model, args.effort, args.max_tokens, args.max_body_chars)
            f.write(json.dumps(req, ensure_ascii=False) + "\n")
            cut_flags.append(cut)
            n_written += 1

    targets = targets.with_columns(
        pl.col("article_id").map_elements(custom_id_of, return_dtype=pl.String).alias("custom_id"),
        pl.Series("body_cut", cut_flags),
    ).select("article_id", "custom_id", "split", "model_category_id", "published_time", "n_raw", "n_clu", "body_cut")
    write_parquet_new(targets, out / "targets.parquet")
    write_parquet_new(pl.DataFrame(ex_records), out / "examples.parquet")
    write_json_new(out / "settings.json", {
        "stage": args.stage, "model": args.model, "effort": args.effort, "max_tokens": args.max_tokens,
        "max_body_chars": args.max_body_chars, "n_examples": args.n_examples, "seed": args.seed,
        "n_requests": n_written, "n_body_cut": int(sum(cut_flags)), "counts": counts,
        "scoring_normalization": "채점용 어림: 지금 변환표 적용 (기본 정리 → 소유격 → 하이픈). 주 실험은 3단계에서 전처리를 다시 돌림",
        "input_hashes": {p.name: sha256(p) for p in [args.map, args.input_dir / "article_entities.parquet",
                                                      args.input_dir / "entity_idf.parquet"]},
    })
    log(f"요청 {n_written:,}개 저장 (본문 자름 {sum(cut_flags)}개) → {out / 'requests.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
