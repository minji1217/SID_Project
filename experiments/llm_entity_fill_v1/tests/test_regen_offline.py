"""3단계-1 점검 (API · GPU 없이, 가짜 데이터).

  python experiments/llm_entity_fill_v1/tests/test_regen_offline.py

1. 가짜 원문 8개 + 가짜 2단계 결과 (대상 5개: 개체 없음 3 · 흔한 개체만 1 · 응답 실패 1)
2. build_augmented_articles → 넣은 개체 · 표기 맞춤 · 대상 밖 기사 그대로 확인
3. SID_ARTICLES_PATH 로 전처리 첫 단계(build_valid_articles)가 복사본을 읽는지 확인
4. 다시 실행하면 덮어쓰지 않고 멈추는지 확인
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
PY = sys.executable


def run(*args: str, cwd=HERE, env=None, expect_fail=False) -> str:
    p = subprocess.run([PY, *args], cwd=cwd, capture_output=True, text=True, env={**os.environ, **(env or {})})
    assert (p.returncode != 0) == expect_fail, p.stdout + p.stderr
    return p.stdout + p.stderr


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        raw, fill, out = root / "raw", root / "fill", root / "regen_raw"
        raw.mkdir(); fill.mkdir()
        t0 = datetime(2023, 5, 1, 8)
        ner = {1: [], 2: [], 3: None, 4: ["Danmark"], 5: [], 6: ["Mette Frederiksen", "Danmark"], 7: ["Aalborg"], 8: []}
        grp = {1: [], 2: [], 3: None, 4: ["LOC"], 5: [], 6: ["PER", "LOC"], 7: ["LOC"], 8: []}
        arts = pl.DataFrame({
            "article_id": pl.Series(list(ner), dtype=pl.Int32),
            "title": [f"Titel {i}" for i in ner], "subtitle": ["Under"] * 8, "body": ["Tekst"] * 8,
            "category": [1] * 8, "category_str": ["nyheder"] * 8,
            "published_time": [t0 + timedelta(hours=i) for i in ner],
            "ner_clusters": pl.Series(list(ner.values()), dtype=pl.List(pl.String)),
            "entity_groups": pl.Series(list(grp.values()), dtype=pl.List(pl.String)),
            "sentiment_label": ["Neutral"] * 8,
        })
        arts.write_parquet(raw / "articles.parquet")
        sha_before = subprocess.run(["sha256sum", str(raw / "articles.parquet")], capture_output=True, text=True).stdout
        # 대상: 1 · 2 · 3 (개체 없음, 3 은 원문 null), 4 (흔한 개체만), 5 (응답 실패). 8 은 대상 아님.
        pl.DataFrame({"article_id": [1, 2, 3, 4, 5], "split": ["train", "train", "new", "train", "new"],
                      "n_raw": [0, 0, 0, 1, 0], "n_clu": [0] * 5}).write_parquet(fill / "targets.parquet")
        llm = {
            1: [{"type": "ORG", "name": "Coca-Cola"}, {"type": "PER", "name": "Trump's"}, {"type": "PER", "name": "Trump"}],
            2: [{"type": "PER", "name": "O'Brien"}, {"type": "ORG", "name": "A/S."}, {"type": "MISC", "name": "'s"}],
            3: [{"type": "LOC", "name": "S-tog"}],
            4: [{"type": "LOC", "name": "danmark"}, {"type": "PER", "name": "Lars Løkke"}],
        }
        rows = [{"article_id": a, "entities_json": json.dumps(e), "parse_error": None} for a, e in llm.items()]
        rows.append({"article_id": 5, "entities_json": None, "parse_error": "x"})
        pl.DataFrame(rows, schema={"article_id": pl.Int64, "entities_json": pl.String, "parse_error": pl.String}) \
            .write_parquet(fill / "llm_entities.parquet")
        (fill / "settings.json").write_text(json.dumps({"model": "test", "prompt_version": "p2"}))

        log = run("build_augmented_articles.py", "--articles", str(raw / "articles.parquet"),
                  "--fill-dir", str(fill), "--out-dir", str(out))
        assert "AUGMENT_COMPLETE" in log, log
        new = pl.read_parquet(out / "articles.parquet")
        got = {r["article_id"]: list(zip(r["ner_clusters"] or [], r["entity_groups"] or [])) for r in new.iter_rows(named=True)}
        assert got[1] == [("Coca - Cola", "ORG"), ("Trump", "PER")], got[1]           # 하이픈 띄움 · 's 뺌 · 같은 이름 한 번
        assert got[2] == [("O'Brien", "PER"), ("A/S.", "ORG")], got[2]                # 가운데 아포스트로피 · 끝 마침표 그대로, 빈 이름 뺌
        assert got[3] == [("S - tog", "LOC")], got[3]                                 # 원문 null → LLM 개체만
        assert got[4] == [("Danmark", "LOC"), ("Lars Løkke", "PER")], got[4]           # 원래 개체 + LLM (겹치는 danmark 뺌)
        assert got[5] == [] and got[6] == [("Mette Frederiksen", "PER"), ("Danmark", "LOC")] and got[8] == []
        assert new["article_id"].dtype == pl.Int32 and new.drop("ner_clusters", "entity_groups").equals(
            arts.drop("ner_clusters", "entity_groups"))
        rep = json.loads((out / "augment_report.json").read_text())
        assert rep["targets"]["added"] == 6 and rep["targets"]["llm_failed_or_missing"] == 1, rep["targets"]
        assert rep["targets"]["duplicate_of_original"] == 2, rep["targets"]
        s = rep["surface"]
        assert (s["hyphen_spaced"], s["possessive_removed"], s["trailing_period_kept"], s["apostrophe_kept"],
                s["empty_after_align"]) == (2, 2, 1, 1, 1), s
        ch = pl.read_parquet(out / "augment_changes.parquet")
        assert ch.filter(pl.col("article_id") == 4)["kind"].item() == "only_common"
        assert ch.filter(pl.col("article_id") == 5)["status"].item() == "failed"
        assert subprocess.run(["sha256sum", str(raw / "articles.parquet")], capture_output=True, text=True).stdout == sha_before

        # 전처리 첫 단계가 복사본을 읽는지
        code = ("import json, polars as pl; from src import config; from src.build_train import build_valid_articles; "
                "r = build_valid_articles(); b = pl.read_parquet(config.ARTICLES_BASE_PATH); "
                "print('PATH', config.ARTICLES_PATH); "
                "print('N1', b.filter(pl.col('article_id') == 1)['ner_clusters'].to_list())")
        o = run("-c", code, cwd=REPO, env={"SID_ARTICLES_PATH": str(out / "articles.parquet"),
                                            "SID_OUTPUT_DIR": str(root / "pre")})
        assert f"PATH {out / 'articles.parquet'}" in o, o
        assert "Coca - Cola" in o, o

        # 다시 실행하면 멈춤
        o = run("build_augmented_articles.py", "--articles", str(raw / "articles.parquet"),
                "--fill-dir", str(fill), "--out-dir", str(out), expect_fail=True)
        assert "이미" in o or "exists" in o, o
    print("통과")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
