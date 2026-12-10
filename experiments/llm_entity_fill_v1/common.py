"""TODO1 LLM 개체 채우기: 공통 함수.

- 입력 파일 읽기 (Train/새 기사 목록, 개체, IDF, 변환표, 원문)
- LLM 개체 정리 (채점용 어림): 기본 정리 → 소유격 표 → 하이픈 표. 지금 변환표를 적용한다.
  주 실험(재생성)은 3단계에서 전처리를 처음부터 다시 돌려 표를 새로 만든다.
- 사건 유사도 (C2 고정 build_c2.py 와 같은 함수)
- 요청(프롬프트 · 출력 형식) 만들기

어떤 파일도 덮어쓰지 않는다: 쓰기 전에 ensure_new() 로 확인한다.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "experiments" / "c2_fixed_center_v1"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# 원래 전처리와 같은 함수를 그대로 쓴다 (복사하지 않음)
from src.entity_processing import make_entity_key, normalize_entity_group, normalize_entity_text  # noqa: E402
from build_c2 import idf_weighted_jaccard  # noqa: E402

ENTITY_TYPES = ["PER", "ORG", "LOC", "PROD", "EVENT", "MISC"]
UNK_CATEGORY = 0


# ---------------------------------------------------------------- 파일
def log(msg: str) -> None:
    print(msg, flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_new(*paths: Path) -> None:
    """이미 있는 파일이면 멈춘다 (덮어쓰기 금지)."""
    exist = [str(p) for p in paths if Path(p).exists()]
    if exist:
        raise SystemExit("[멈춤] 이미 있는 파일입니다. 덮어쓰지 않습니다:\n  " + "\n  ".join(exist))


def write_json_new(path: Path, obj: Any) -> None:
    ensure_new(path)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def write_parquet_new(df: pl.DataFrame, path: Path) -> None:
    ensure_new(path)
    df.write_parquet(path)


class Inputs:
    """사건 묶기 입력 (C2 고정과 같은 폴더) + 변환표 + 원문."""

    def __init__(self, input_dir: Path, map_path: Path, raw_dir: Path):
        self.input_dir, self.map_path, self.raw_dir = Path(input_dir), Path(map_path), Path(raw_dir)
        need = [self.input_dir / f for f in ("article_master.parquet", "validation_article_master.parquet",
                                             "article_entities.parquet", "entity_idf.parquet",
                                             "entity_idf_meta.json")]
        need += [self.map_path, self.raw_dir / "articles.parquet"]
        miss = [str(p) for p in need if not p.exists()]
        if miss:
            raise SystemExit("[멈춤] 입력 파일이 없습니다:\n  " + "\n  ".join(miss))

        meta = json.loads((self.input_dir / "entity_idf_meta.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.threshold = float(meta["entity_similarity_threshold"])
        self.window = timedelta(hours=int(meta["time_window_hours"]))
        self.unseen = float(meta["unseen_entity_idf"])

        idf_df = pl.read_parquet(self.input_dir / "entity_idf.parquet")
        self.idf = dict(zip(idf_df["entity"].to_list(), idf_df["idf"].to_list()))
        self.high_df = set(idf_df.filter(pl.col("is_high_df"))["entity"].to_list())
        self.vocab = set(self.idf)  # Train 개체 목록 (최종 이름 기준)

        cols = ["article_id", "model_category_id", "published_time"]
        tr = pl.read_parquet(self.input_dir / "article_master.parquet", columns=cols)
        va = pl.read_parquet(self.input_dir / "validation_article_master.parquet", columns=cols)
        self.train = tr.with_columns(pl.col("article_id").cast(pl.Int64), pl.col("model_category_id").cast(pl.Int64))
        self.new = va.with_columns(pl.col("article_id").cast(pl.Int64), pl.col("model_category_id").cast(pl.Int64))
        overlap = set(self.train["article_id"].to_list()) & set(self.new["article_id"].to_list())
        if overlap:
            raise SystemExit(f"[멈춤] Train 과 새 기사 목록이 겹칩니다: {sorted(overlap)[:5]}")

        ents = pl.read_parquet(self.input_dir / "article_entities.parquet")
        key_col = "canonical_entity_key" if "canonical_entity_key" in ents.columns else ents.columns[1]
        self.entities: dict[int, set[str]] = {}
        for aid, key in zip(ents["article_id"].cast(pl.Int64).to_list(), ents[key_col].to_list()):
            if key is not None:
                self.entities.setdefault(aid, set()).add(str(key))

        m = pl.read_parquet(self.map_path)
        self.possessive_map = dict(zip(*m.filter(pl.col("rule") == "safe_possessive_v1")
                                       .select("variant_entity_key", "canonical_entity_key").to_dict(as_series=False).values()))
        self.hyphen_map = dict(zip(*m.filter(pl.col("rule") == "safe_hyphen_v2")
                                   .select("variant_entity_key", "canonical_entity_key").to_dict(as_series=False).values()))
        other = m.filter(~pl.col("rule").is_in(["safe_possessive_v1", "safe_hyphen_v2"])).height
        if other:
            raise SystemExit(f"[멈춤] 변환표에 모르는 규칙이 {other}줄 있습니다")

    def clustering_set(self, article_id: int) -> set[str]:
        """사건 비교에 쓰는 개체 = 개체 − 흔한 개체."""
        return self.entities.get(article_id, set()) - self.high_df

    def load_texts(self, article_ids: list[int]) -> pl.DataFrame:
        cols = ["article_id", "title", "subtitle", "body", "ner_clusters", "entity_groups"]
        df = pl.read_parquet(self.raw_dir / "articles.parquet", columns=cols)
        df = df.with_columns(pl.col("article_id").cast(pl.Int64)).filter(pl.col("article_id").is_in(article_ids))
        miss = set(article_ids) - set(df["article_id"].to_list())
        if miss:
            raise SystemExit(f"[멈춤] 원문이 없는 기사 {len(miss)}개: {sorted(miss)[:5]}")
        return df


# ---------------------------------------------------------------- LLM 개체 정리 (적용만)
def canonical_key(inp: Inputs, entity_type: str, name: str) -> tuple[str | None, str]:
    """(종류, 이름) → 최종 키. 반환: (키 또는 None, 어떤 단계가 바꿨는지)."""
    text = normalize_entity_text(name)
    group = normalize_entity_group(entity_type)
    if text is None or group is None:
        return None, "empty"
    key = make_entity_key(group, text)
    after_pos = inp.possessive_map.get(key, key)
    final = inp.hyphen_map.get(after_pos, after_pos)
    how = "none"
    if after_pos != key:
        how = "possessive"
    if final != after_pos:
        how = "hyphen" if how == "none" else "possessive+hyphen"
    return final, how


def llm_keys(inp: Inputs, entities: list[dict]) -> dict:
    """LLM 출력 목록 → 키 집합. 목록에 있는 것(kept)과 없는 것(dropped)을 나눈다."""
    all_keys: set[str] = set()
    changed = 0
    for e in entities:
        key, how = canonical_key(inp, e.get("type", ""), e.get("name", ""))
        if key is None:
            continue
        all_keys.add(key)
        changed += how != "none"
    kept = {k for k in all_keys if k in inp.vocab}
    return {"all": all_keys, "kept": kept, "dropped": all_keys - kept, "map_changed": changed}


def similarity(inp: Inputs, left: set, right: set) -> float:
    return idf_weighted_jaccard(left, right, inp.idf, inp.unseen)


# ---------------------------------------------------------------- 요청 만들기
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ENTITY_TYPES},
                    "name": {"type": "string"},
                },
                "required": ["type", "name"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["entities"],
    "additionalProperties": False,
}

# p1: 첫 버전. p2: 원문에 없는 개체 · 외부 지식 · 애매한 개체 · 예시 개체 베끼기를 막는 규칙 추가.
PROMPT_VERSION = "p2"

INSTRUCTIONS = """You extract named entities from Danish news articles (Ekstra Bladet). The output is used to decide which articles report on the same story, so a wrong entity is worse than a missed one: a wrong entity can join unrelated stories.

Extract each distinct named entity that appears in the title, subtitle or body, once, with one type:
- PER: a named person
- ORG: a named organisation (company, club, party, authority, media outlet, band)
- LOC: a named place (country, city, region, street, venue, building)
- PROD: a named product, brand, title of a work, app, vehicle or model
- EVENT: a named event (tournament, festival, war, election, named storm)
- MISC: any other proper name or proper-name expression (nationality or group adjective, language, award, other names)

Rules:
1. Only entities that actually appear in the title, subtitle or body of the target article.
2. Copy each name exactly as it is written in the text: same spelling, capitalisation, Danish form, possessive -s and hyphens.
3. Do not translate, expand, shorten, correct or normalise names.
4. Do not use outside knowledge to infer or add entities that are not written in the text.
5. Only proper names. No common nouns, pronouns, job titles without a name, dates, numbers or amounts.
6. If the same entity appears in several forms and the context makes clear they are the same entity, give the fullest form that appears in the text, once.
7. If you are not sure whether something is a named entity, or which type it has, leave it out.
8. If the article has no named entities, return an empty list.

The examples below are other articles from the same newspaper, mostly from the same section, with the entities found by the existing NER system. Follow their choice of entities, types and spelling. Do not copy entities from the examples into your answer unless they also appear in the target article."""


def article_text(row: dict, max_body_chars: int) -> tuple[str, bool]:
    title = (row.get("title") or "").strip()
    subtitle = (row.get("subtitle") or "").strip()
    body = (row.get("body") or "").strip()
    cut = len(body) > max_body_chars
    if cut:
        body = body[:max_body_chars] + " …"
    return f"Title: {title}\nSubtitle: {subtitle}\nBody: {body}", cut


def raw_entity_list(row: dict) -> list[dict]:
    """원래 NER 개체 (예시 정답용). 같은 (종류, 이름)은 한 번만, 처음 나온 순서."""
    out, seen = [], set()
    for name, group in zip(row.get("ner_clusters") or [], row.get("entity_groups") or []):
        g = normalize_entity_group(group)
        if g not in ENTITY_TYPES or not str(name).strip():
            continue
        k = (g, str(name).strip())
        if k not in seen:
            seen.add(k)
            out.append({"type": g, "name": str(name).strip()})
    return out


def examples_block(example_rows: list[dict], max_body_chars: int) -> str:
    parts = []
    for i, row in enumerate(example_rows, 1):
        text, _ = article_text(row, max_body_chars)
        answer = json.dumps({"entities": raw_entity_list(row)}, ensure_ascii=False)
        parts.append(f"<example {i}>\n{text}\nAnswer: {answer}\n</example {i}>")
    return "Examples:\n\n" + "\n\n".join(parts)


def build_request(custom_id: str, row: dict, examples: str, model: str, effort: str,
                  max_tokens: int, max_body_chars: int, cache_examples: bool = False) -> tuple[dict, bool]:
    """cache_examples: 예시가 여러 요청에서 같을 때(카테고리 고정)만 예시까지 캐시. 기사마다 다르면 지시문만 캐시."""
    text, cut = article_text(row, max_body_chars)
    cache = {"cache_control": {"type": "ephemeral"}}
    params = {
        "model": model,
        "max_tokens": max_tokens,
        "system": [
            {"type": "text", "text": INSTRUCTIONS, **({} if cache_examples else cache)},
            {"type": "text", "text": examples, **(cache if cache_examples else {})},
        ],
        "messages": [{"role": "user", "content": f"Extract the named entities from this article.\n\n{text}"}],
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
    }
    return {"custom_id": custom_id, "params": params}, cut


def custom_id_of(article_id: int) -> str:
    return f"art-{int(article_id)}"


def article_id_of(custom_id: str) -> int:
    return int(custom_id.split("-", 1)[1])
