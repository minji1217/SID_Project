"""diagnose_entity_counts.py 점검 (가짜 데이터).

  python experiments/llm_entity_fill_v1/tests/test_diagnose_entity_counts_offline.py

Train 1~4 · 새 기사 5~6. 채운 기사 = 3 (원래 개체 없음) · 6 (흔한 개체 Danmark + LLM). 4 는 대상이지만 못 채움.
원래 NER 에 이상한 이름: "dk" (2글자 · 소문자), "2023" (숫자만), "Paris" 가 LOC 와 PER 로 두 번.
기존 C2: 1 · 2 한 사건. LLM C2: 1 · 2 · 3 한 사건.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parents[1]

with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    raw = pl.DataFrame({
        "article_id": [1, 2, 3, 4, 5, 6],
        "ner_clusters": [["Paris", "dk", "Macron"], ["Paris", "2023"], ["Novo Nordisk", "Lars Fruergaard Jørgensen", "Paris"],
                         [], ["Mette Frederiksen"], ["Danmark", "Odense", "Brian Holm"]],
        "entity_groups": [["LOC", "ORG", "PER"], ["PER", "MISC"], ["ORG", "PER", "LOC"], [], ["PER"], ["LOC", "LOC", "PER"]],
    })
    raw.write_parquet(t / "articles.parquet")
    pl.DataFrame({"article_id": [3, 4, 6], "split": ["train", "train", "validation"], "kind": ["no_entity", "no_entity", "only_common"],
                  "n_orig": [0, 0, 1], "n_added": [3, 0, 2]}).write_parquet(t / "ch.parquet")
    rq = t / "pre/exports/rqvae_inputs"
    rq.mkdir(parents=True)
    pl.DataFrame({"article_id": [1, 2, 3, 4]}).write_parquet(rq / "article_master.parquet")
    pl.DataFrame({"article_id": [5, 6]}).write_parquet(rq / "validation_article_master.parquet")
    pl.DataFrame({"entity": ["paris", "danmark"], "is_high_df": [False, True]}).write_parquet(rq / "entity_idf.parquet")
    rows = [(1, "paris"), (1, "dk"), (1, "macron"), (2, "paris"), (2, "2023"), (3, "novo nordisk"),
            (3, "lars fruergaard jørgensen"), (3, "paris"), (5, "mette frederiksen"), (6, "danmark"), (6, "odense"), (6, "brian holm")]
    pl.DataFrame({"article_id": [r[0] for r in rows], "canonical_entity_key": [r[1] for r in rows]}).write_parquet(rq / "article_entities.parquet")
    for name, evs in (("oc2", [0, 0, 1, 2]), ("c2", [0, 0, 0, 2])):
        (t / name / "shared").mkdir(parents=True)
        pl.DataFrame({"article_id": [1, 2, 3, 4], "event_id": evs}).write_parquet(t / name / "shared/article_events.parquet")
    out = t / "res.json"
    cmd = [sys.executable, str(HERE / "diagnose_entity_counts.py"), "--raw", str(t / "articles.parquet"), "--changes", str(t / "ch.parquet"),
           "--pre", str(t / "pre"), "--c2", str(t / "c2"), "--old-c2", str(t / "oc2"), "--out", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout, p.stderr)
    assert p.returncode == 0 and "DIAGNOSE_ENTITY_COUNTS_DONE" in p.stdout
    r = json.loads(out.read_text())
    c = r["1 기사당 개체 수"]
    assert c["Train · 원래 기사"]["개체 종류"]["기사"] == 2 and c["Train · 원래 기사"]["개체 종류"]["평균"] == 2.5
    assert c["Train · 채운 기사"]["개체 종류"]["평균"] == 3
    assert c["새 기사 · 채운 기사"]["사건 비교용"]["평균"] == 2   # danmark 는 흔한 개체
    ner, llm = r["2 이상한 모양"]["NER"], r["2 이상한 모양"]["LLM"]
    assert ner["이름 등장"] == 7 and llm["이름 등장"] == 5        # 6 의 Danmark 는 NER (n_orig 1)
    assert ner["1~2글자"]["등장"] == 1 and ner["숫자만 (기호 포함)"]["등장"] == 1 and ner["소문자로 시작"]["등장"] == 1
    assert ner["같은 이름이 여러 종류"]["고유 이름"] == 1            # paris: LOC · PER
    e = r["3 사건 묶임"]
    assert e["기존"]["채운 기사"]["묶임"] == 0 and e["LLM 채움"]["채운 기사"]["묶임"] == 1
    assert abs(e["LLM 채움"]["원래 기사"]["짝 중 채운 기사"] - 0.5) < 1e-9
    assert "쓰지 않음" in subprocess.run(cmd, capture_output=True, text=True).stdout
    print("통과")
