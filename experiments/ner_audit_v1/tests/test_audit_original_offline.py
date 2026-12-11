"""audit_original_ner.py 점검 (가짜 데이터).

  python experiments/ner_audit_v1/tests/test_audit_original_offline.py

기사 1 (Train): Tina Turner 기사. NER = tina turner · roll · let · together · i · usa(원문에 없음) · turn(부분 단어)
기사 2 (Train): ner_clusters null.   기사 3 (Train): 빈 리스트.   기사 4 (새 기사): 흔한 개체 danmark 만.
기사 5 (새 기사): Danmark 가 LOC 와 ORG 둘 다 (같은 기사 안 유형 2개).   기사 6 (Train): 원본엔 있는데 전처리 표에 없음.
"""
import json
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]

with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    arts = pl.DataFrame({
        "article_id": [1, 2, 3, 4, 5, 6, 99],
        "title": ["Tina Turner er død", "Ingen", "Tom", "Danmark vinder", "Danmark og Danmark", "Novo", "x"],
        "subtitle": ["", "", "", "", "", "", ""],
        "body": ["Hun sang Let's Stay Together og rock 'n' roll. I alt mange hits. Turnering.", "", "kort", "Danmark.", "Landsholdet Danmark.", "Novo Nordisk", ""],
        "published_time": [datetime(2023, 5, 25), datetime(2010, 1, 1), datetime(2023, 5, 20), datetime(2023, 6, 1),
                           datetime(2023, 6, 2), datetime(2022, 1, 1), datetime(2023, 1, 1)],
        "category_str": ["underholdning", "nyheder", "nyheder", "sport", "sport", "erhverv", "x"],
        "article_type": ["article_default"] * 7,
        "ner_clusters": [["Tina Turner", "roll", "let", "together", "i", "USA", "turn"], None, [], ["Danmark"], ["Danmark", "Danmark"], ["Novo Nordisk"], ["x"]],
        "entity_groups": [["PER", "PER", "PROD", "PROD", "PROD", "LOC", "MISC"], None, [], ["LOC"], ["LOC", "ORG"], ["ORG"], ["MISC"]],
    })
    raw = t / "articles.parquet"
    arts.write_parquet(raw)
    rq = t / "pre/exports/rqvae_inputs"
    rq.mkdir(parents=True)
    pl.DataFrame({"article_id": [1, 2, 3, 6]}).write_parquet(rq / "article_master.parquet")
    pl.DataFrame({"article_id": [4, 5]}).write_parquet(rq / "validation_article_master.parquet")
    pl.DataFrame({"article_id": [1, 1, 1, 1, 1, 1, 1, 4, 5, 5],
                  "canonical_entity_key": ["PER::tina turner", "PER::roll", "PROD::let", "PROD::together", "PROD::i", "LOC::usa", "MISC::turn",
                                           "LOC::danmark", "LOC::danmark", "ORG::danmark"]}).write_parquet(rq / "article_entities.parquet")
    pl.DataFrame({"entity": ["LOC::danmark", "PER::tina turner"], "is_high_df": [True, False]}).write_parquet(rq / "entity_idf.parquet")
    out = t / "out"
    cmd = [sys.executable, str(HERE / "audit_original_ner.py"), "--raw", str(raw), "--pre", str(t / "pre"), "--out", str(out),
           "--n-verify", "5", "--n-random", "5"]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    print(p.stdout, p.stderr)
    assert p.returncode == 0 and "AUDIT_ORIGINAL_NER_DONE" in p.stdout
    r = json.loads((out / "audit.json").read_text())
    assert r["대상"]["원본에서 찾음"] == 6
    c = r["1-1 열 상태"]["교차"]
    assert c["null × null"]["분자"] == 1 and c["빈 리스트 × 빈 리스트"]["분자"] == 1
    st = pl.read_parquet(out / "article_status.parquet")
    s = dict(zip(st["article_id"].to_list(), st["status"].to_list()))
    assert s[2] == "원본부터 없음" and s[3] == "원본부터 없음"
    assert s[6] == "원본은 있으나 전처리 뒤 없음" and s[4] == "흔한 개체만" and s[1] == "사건 비교용 있음"
    md = pl.read_parquet(out / "mention_checks.parquet")
    w = dict(zip(md.filter(pl.col("article_id") == 1)["name"].to_list(), md.filter(pl.col("article_id") == 1)["where"].to_list()))
    assert w["tina turner"] == "단어로 있음"
    assert w["let"] == "아포스트로피 옆 조각으로만 있음", w
    assert w["roll"] == "단어로 있음"          # "'n' roll" 의 roll 은 앞이 공백이라 단어로 셈 (조각 여부는 사람이 판단)
    assert w["usa"] == "원문에 없음" and w["turn"] == "다른 단어의 일부로만 있음"
    assert w["i"] == "단어로 있음"             # "I alt" 의 I 는 단어로 있음 (오류 판정은 표본 검증에서)
    d = r["2-2 같은 이름 여러 유형"]
    assert d["D. 같은 기사 안에서 같은 이름에 유형 2개 이상 / 전체 (기사, 이름)"]["분자"] == 1
    assert d["B. 여러 유형으로 나온 고유 이름 / 전체 고유 이름"]["분자"] == 1
    assert d["A. 여러 유형으로 나온 이름의 등장 / 전체 이름 등장 (예전 29.9% 와 같은 방식)"]["분자"] == 3
    v = pl.read_csv(out / "verify_sample.csv")
    assert {"원문에 없음", "무작위 기준"} <= set(v["sample_group"].to_list())
    assert all("【" in c for c, w in zip(v["context"].to_list(), v["where"].to_list()) if w == "단어로 있음")
    assert "멈춤" in subprocess.run(cmd, capture_output=True, text=True, cwd=REPO).stdout
    print("통과")
