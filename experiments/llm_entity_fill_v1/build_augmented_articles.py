"""3단계-1: LLM 개체를 넣은 원문 복사본 만들기 (원본 articles.parquet 은 읽기만).

  python experiments/llm_entity_fill_v1/build_augmented_articles.py \
      --articles data/raw/articles.parquet \
      --fill-dir data/output/llm_entity_fill_v1/fill_claude-haiku-5-5_p2_ex5 \
      --out-dir  data/output/llm_entity_fill_v1/regen/raw

넣는 규칙 (교수님 결정: LLM 개체도 원래 개체와 차별 없이 처리)
  - 대상 = 2단계 채우기 대상 (사건 비교에 쓸 개체가 없던 Train 기사 + 새 기사).
  - 원래 ner_clusters · entity_groups 는 그대로 두고 LLM 개체를 뒤에 덧붙인다.
      개체가 아예 없던 기사 → 결과적으로 LLM 개체만.  흔한 개체만 있던 기사 → 원래 개체 + LLM 개체.
  - 같은 (종류, 이름) 은 한 번만 (전처리와 같은 정규화로 비교: NFKC · 공백 · 소문자).
  - LLM 표기를 원래 NER 표기에 맞춘다 (원래 NER 실측: 붙은 하이픈 0개 · 아포스트로피 0개).
      a-b → a - b   (하이픈 앞뒤에 공백)
      끝의 's · ’s  → 뺌   (영어식 소유격)
      끝의 마침표 · 이름 가운데 아포스트로피는 그대로 (개수만 기록)
  - LLM 응답이 실패한 기사는 그대로 둔다 (개수 기록).
  - LLM 응답 원문(raw_results.jsonl)과 llm_entities.parquet 은 고치지 않는다.

출력 (<out-dir>, 이미 있으면 멈춤)
  articles.parquet           원문 복사본 (ner_clusters · entity_groups 만 다름. 행 순서 · 다른 열 그대로)
  augment_changes.parquet    대상 기사별: 종류 · 원래 개수 · LLM 개수 · 넣은 개수 · 표기 맞춤 개수
  augment_report.json        개수 요약 · 입력 해시
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.entity_processing import normalize_entity_group, normalize_entity_text  # noqa: E402

from common import ENTITY_TYPES, ensure_new, log, sha256, write_json_new, write_parquet_new  # noqa: E402

HYPHEN_ATTACHED = re.compile(r"(?<=\S)-(?=\S)")
POSSESSIVE_END = re.compile(r"['’]s$")
APOSTROPHES = ("'", "’")


def align_surface(name: str) -> tuple[str, dict]:
    """LLM 이름 → 원래 NER 표기. 반환: (새 이름, 무엇을 바꿨는지 · 무엇이 남았는지)."""
    s = " ".join(str(name).split())
    f = {"hyphen": False, "possessive": False, "trailing_period": False, "apostrophe_left": False}
    t = HYPHEN_ATTACHED.sub(" - ", s)
    f["hyphen"] = t != s
    u = POSSESSIVE_END.sub("", t).rstrip()
    f["possessive"] = u != t
    f["trailing_period"] = u.endswith(".")
    f["apostrophe_left"] = any(a in u for a in APOSTROPHES)
    return u, f


def key_of(group, name):
    g, n = normalize_entity_group(group), normalize_entity_text(name)
    return None if g is None or n is None else (g, n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--articles", type=Path, required=True, help="원본 articles.parquet (읽기만)")
    ap.add_argument("--fill-dir", type=Path, required=True, help="2단계 결과 폴더 (targets.parquet · llm_entities.parquet)")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()

    out = a.out_dir
    files = [out / f for f in ("articles.parquet", "augment_changes.parquet", "augment_report.json")]
    ensure_new(*files)
    for p in (a.articles, a.fill_dir / "targets.parquet", a.fill_dir / "llm_entities.parquet"):
        if not p.exists():
            raise SystemExit(f"[멈춤] 없음: {p}")
    if a.articles.resolve().parent == out.resolve():
        raise SystemExit("[멈춤] 출력 폴더가 원본과 같습니다")

    targets = pl.read_parquet(a.fill_dir / "targets.parquet", columns=["article_id", "split", "n_raw", "n_clu"])
    if targets["article_id"].is_duplicated().any() or (targets["n_clu"] != 0).any():
        raise SystemExit("[멈춤] targets.parquet 이 채우기 대상 형식이 아닙니다 (중복 또는 사건 비교 개체가 있는 기사)")
    llm = pl.read_parquet(a.fill_dir / "llm_entities.parquet", columns=["article_id", "entities_json", "parse_error"])
    llm_map = {int(r["article_id"]): r for r in llm.iter_rows(named=True)}

    arts = pl.read_parquet(a.articles)
    ids = [int(x) for x in arts["article_id"].to_list()]
    pos = {aid: i for i, aid in enumerate(ids)}
    if len(pos) != len(ids):
        raise SystemExit("[멈춤] 원본에 중복 article_id")
    ner = arts["ner_clusters"].to_list()
    grp = arts["entity_groups"].to_list()

    rows = []
    tot = {"hyphen": 0, "possessive": 0, "trailing_period": 0, "apostrophe_left": 0,
           "empty_after_align": 0, "bad_type": 0, "duplicate": 0}
    for t in targets.iter_rows(named=True):
        aid = int(t["article_id"])
        kind = "no_entity" if t["n_raw"] == 0 else "only_common"
        if aid not in pos:
            raise SystemExit(f"[멈춤] 원본에 없는 대상 기사: {aid}")
        i = pos[aid]
        n0, g0 = list(ner[i] or []), list(grp[i] or [])
        if len(n0) != len(g0):
            raise SystemExit(f"[멈춤] 원본 개체 · 종류 길이가 다른 기사 {aid} (전처리에서 빠지는 기사라 대상일 수 없음)")
        r = llm_map.get(aid)
        row = {"article_id": aid, "split": t["split"], "kind": kind, "n_orig": len(n0), "status": "ok",
               "n_llm": 0, "n_added": 0, "n_hyphen": 0, "n_possessive": 0, "n_duplicate": 0}
        if r is None or r["entities_json"] is None:
            row["status"] = "no_response" if r is None else "failed"
            rows.append(row)
            continue
        ents = json.loads(r["entities_json"])
        row["n_llm"] = len(ents)
        seen = {k for k in (key_of(g, n) for n, g in zip(n0, g0)) if k is not None}
        for e in ents:
            if e.get("type") not in ENTITY_TYPES:
                tot["bad_type"] += 1
                continue
            name, f = align_surface(e.get("name", ""))
            for k in ("hyphen", "possessive", "trailing_period", "apostrophe_left"):
                tot[k] += f[k]
            row["n_hyphen"] += f["hyphen"]
            row["n_possessive"] += f["possessive"]
            k = key_of(e["type"], name)
            if k is None:
                tot["empty_after_align"] += 1
                continue
            if k in seen:
                tot["duplicate"] += 1
                row["n_duplicate"] += 1
                continue
            seen.add(k)
            n0.append(name)
            g0.append(e["type"])
            row["n_added"] += 1
        ner[i], grp[i] = n0, g0
        rows.append(row)

    new = arts.with_columns(pl.Series("ner_clusters", ner, dtype=arts.schema["ner_clusters"]),
                            pl.Series("entity_groups", grp, dtype=arts.schema["entity_groups"]))
    ch = pl.DataFrame(rows)

    # ---- 확인: 대상 밖 기사 · 다른 열은 그대로, 길이 같음
    cols = ["ner_clusters", "entity_groups"]
    if not new.drop(cols).equals(arts.drop(cols)):
        raise SystemExit("[멈춤] 개체 열 말고 다른 열이 달라졌습니다")
    tset = set(targets["article_id"].to_list())
    old_n, old_g = arts["ner_clusters"].to_list(), arts["entity_groups"].to_list()
    touched = [aid for aid, a0, b0, a1, b1 in zip(ids, old_n, old_g, ner, grp)
               if list(a0 or []) != list(a1 or []) or list(b0 or []) != list(b1 or [])]
    if set(touched) - tset:
        raise SystemExit("[멈춤] 대상이 아닌 기사가 바뀌었습니다")
    bad_len = sum(len(x or []) != len(y or []) for x, y in zip(ner, grp))
    bad_len0 = sum(len(x or []) != len(y or []) for x, y in zip(old_n, old_g))
    if bad_len != bad_len0:
        raise SystemExit("[멈춤] 개체 · 종류 길이가 다른 기사 수가 바뀌었습니다")

    out.mkdir(parents=True, exist_ok=True)
    write_parquet_new(new, out / "articles.parquet")
    write_parquet_new(ch, out / "augment_changes.parquet")
    back = pl.read_parquet(out / "articles.parquet")
    if not back.equals(new):
        raise SystemExit("[멈춤] 저장한 파일을 다시 읽었더니 다릅니다")

    def cnt(df):
        return {"articles": df.height, "llm_ok": int((df["status"] == "ok").sum()),
                "llm_failed_or_missing": int((df["status"] != "ok").sum()),
                "got_entities": int((df["n_added"] > 0).sum()), "llm_entities": int(df["n_llm"].sum()),
                "added": int(df["n_added"].sum()), "duplicate_of_original": int(df["n_duplicate"].sum())}
    summ = {
        "articles_in": str(a.articles), "articles_in_sha256": sha256(a.articles),
        "articles_out_sha256": sha256(out / "articles.parquet"),
        "fill_dir": str(a.fill_dir), "llm_entities_sha256": sha256(a.fill_dir / "llm_entities.parquet"),
        "settings": json.loads((a.fill_dir / "settings.json").read_text(encoding="utf-8"))
        if (a.fill_dir / "settings.json").exists() else None,
        "rows": new.height, "targets": cnt(ch),
        "by_kind": {f"{s}_{k}": cnt(ch.filter((pl.col("split") == s) & (pl.col("kind") == k)))
                    for s in ("train", "new") for k in ("no_entity", "only_common")},
        "surface": {"hyphen_spaced": tot["hyphen"], "possessive_removed": tot["possessive"],
                    "trailing_period_kept": tot["trailing_period"], "apostrophe_kept": tot["apostrophe_left"],
                    "empty_after_align": tot["empty_after_align"], "bad_type": tot["bad_type"]},
        "length_mismatch_articles_same_as_original": bad_len0,
    }
    write_json_new(out / "augment_report.json", summ)
    c = summ["targets"]
    log(f"대상 {c['articles']:,}: LLM 응답 {c['llm_ok']:,} (실패 · 없음 {c['llm_failed_or_missing']:,}) → "
        f"개체를 받은 기사 {c['got_entities']:,}, 넣은 개체 {c['added']:,} (원래 개체와 겹쳐 뺀 것 {c['duplicate_of_original']:,})")
    for k, v in summ["by_kind"].items():
        log(f"  {k}: {v['articles']:,}개 중 개체를 받은 기사 {v['got_entities']:,}, 넣은 개체 {v['added']:,}")
    s = summ["surface"]
    log(f"표기 맞춤: 하이픈 띄움 {s['hyphen_spaced']:,} · 끝 's 뺌 {s['possessive_removed']:,} · "
        f"끝 마침표(그대로) {s['trailing_period_kept']:,} · 아포스트로피 남음(그대로) {s['apostrophe_kept']:,} · "
        f"빈 이름 {s['empty_after_align']} · 모르는 종류 {s['bad_type']}")
    if c["llm_failed_or_missing"]:
        log(f"[주의] LLM 응답이 없는 기사 {c['llm_failed_or_missing']}개는 원래대로 둡니다")
    log(f"저장 → {out / 'articles.parquet'}")
    log("AUGMENT_COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
