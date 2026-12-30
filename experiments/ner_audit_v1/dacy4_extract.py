"""덴마크어 NER(DaCy 4종류 모델)로 품질 테스트 기사 300개의 개체를 뽑는다.

DaCy 전용 가상환경에서 실행한다 (프로젝트 환경과 섞지 않음). 설치는 run_dacy4.sh setup 참고.

  <dacy_env>/bin/python experiments/ner_audit_v1/dacy4_extract.py \
      --quality-dir data/output/llm_entity_fill_v1/quality_claude-haiku-5-5_p2_ex5 \
      --raw-dir data/raw --out-dir <quality-dir>/dacy4

- 모델: da_dacy_large_trf (DaNE 학습, 개체 종류 PER · ORG · LOC · MISC). transformer + ner 만 켠다.
- 글: 제목 · 부제목 · 본문을 빈 줄로 이어 붙인다. 본문은 LLM 품질 테스트와 같은 길이에서 자른다.
- 출력 (덮어쓰지 않음): dacy4_entities.parquet (article_id · label · text · start_char · end_char),
                        dacy4_meta.json (모델 · 버전 · 기사 수 · 걸린 시간)
"""
from __future__ import annotations

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import polars as pl

KEEP_PIPES = ["transformer", "ner"]
EXCLUDE_PIPES = ["tagger", "morphologizer", "trainable_lemmatizer", "attribute_ruler", "lemmatizer", "parser",
                 "coref", "span_resolver", "span_cleaner", "entity_linker"]


def build_text(title: str | None, subtitle: str | None, body: str | None, max_body_chars: int) -> str:
    body = (body or "").strip()
    if len(body) > max_body_chars:
        body = body[:max_body_chars]
    parts = [(title or "").strip(), (subtitle or "").strip(), body]
    return "\n\n".join(p for p in parts if p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality-dir", type=Path, required=True, help="LLM 품질 테스트 폴더 (targets.parquet · settings.json)")
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", default="da_dacy_large_trf")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="시험용: 앞에서 이만큼만 (0 = 전부)")
    args = ap.parse_args()

    out = args.out_dir
    dsts = [out / "dacy4_entities.parquet", out / "dacy4_meta.json"]
    if any(p.exists() for p in dsts):
        raise SystemExit(f"[멈춤] 이미 결과가 있습니다 (덮어쓰지 않음): {[str(p) for p in dsts if p.exists()]}")
    out.mkdir(parents=True, exist_ok=True)

    settings = json.loads((args.quality_dir / "settings.json").read_text(encoding="utf-8"))
    if settings.get("stage") != "quality":
        raise SystemExit("[멈춤] quality 단계 폴더가 아닙니다")
    max_body = int(settings.get("max_body_chars", 15000))
    ids = pl.read_parquet(args.quality_dir / "targets.parquet")["article_id"].cast(pl.Int64).to_list()
    if args.limit:
        ids = ids[: args.limit]

    arts = (pl.read_parquet(args.raw_dir / "articles.parquet", columns=["article_id", "title", "subtitle", "body"])
            .with_columns(pl.col("article_id").cast(pl.Int64)).filter(pl.col("article_id").is_in(ids)))
    miss = set(ids) - set(arts["article_id"].to_list())
    if miss:
        raise SystemExit(f"[멈춤] 원문이 없는 기사 {len(miss)}개: {sorted(miss)[:5]}")
    rows = {r["article_id"]: r for r in arts.iter_rows(named=True)}
    texts = [build_text(rows[a]["title"], rows[a]["subtitle"], rows[a]["body"], max_body) for a in ids]

    import spacy  # DaCy 환경에서만 있음

    t0 = time.time()
    nlp = spacy.load(args.model, exclude=EXCLUDE_PIPES)
    if nlp.pipe_names != KEEP_PIPES:
        raise SystemExit(f"[멈춤] 켜진 단계가 예상과 다릅니다: {nlp.pipe_names}")
    labels = list(nlp.get_pipe("ner").labels)
    print(f"[dacy4] 모델 {args.model} · 켠 단계 {nlp.pipe_names} · 종류 {labels} · 불러오기 {time.time() - t0:.1f}s", flush=True)
    if sorted(labels) != ["LOC", "MISC", "ORG", "PER"]:
        raise SystemExit(f"[멈춤] 4종류 모델이 아닙니다: {labels}")

    ents, t1 = [], time.time()
    for k, (aid, doc) in enumerate(zip(ids, nlp.pipe(texts, batch_size=args.batch_size)), 1):
        for e in doc.ents:
            ents.append({"article_id": aid, "label": e.label_, "text": e.text,
                         "start_char": e.start_char, "end_char": e.end_char})
        if k % 50 == 0 or k == len(ids):
            el = time.time() - t1
            print(f"[dacy4] {k}/{len(ids)} 기사 · {el:.0f}s (기사당 {el / k:.2f}s)", flush=True)

    df = pl.DataFrame(ents, schema={"article_id": pl.Int64, "label": pl.String, "text": pl.String,
                                    "start_char": pl.Int64, "end_char": pl.Int64})
    df.write_parquet(out / "dacy4_entities.parquet")
    meta = {"model": args.model, "model_version": nlp.meta.get("version"), "labels": labels,
            "spacy": version("spacy"), "spacy_transformers": version("spacy-transformers"),
            "n_articles": len(ids), "n_entities": df.height, "max_body_chars": max_body,
            "seconds": round(time.time() - t1, 1), "article_ids": ids}
    (out / "dacy4_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[dacy4] 개체 {df.height:,}개 → {out / 'dacy4_entities.parquet'}", flush=True)
    print("DACY4_EXTRACT_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
