"""API 없이 전체 흐름 점검 (가짜 데이터 · 가짜 응답).

  python experiments/llm_entity_fill_v1/tests/test_offline.py

1. 작은 가짜 입력을 만든다 (Train 40 · 새 기사 10, 카테고리 3개, 흔한 개체 1개, 변환표 2줄)
2. make_requests (quality 6개 · fill) → 요청 내용 확인
3. 가짜 응답(raw_results.jsonl): 원래 개체를 소유격 · 하이픈 표기로 바꿔 돌려주고, 오류 1개 · 잘림 1개 섞음
4. run_batch parse → eval_quality → 숫자 확인
5. 다시 실행하면 덮어쓰지 않고 멈추는지 확인
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*args: str, expect_fail: bool = False) -> str:
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    p = subprocess.run([PY, *args], cwd=HERE, capture_output=True, text=True, env=env)
    if expect_fail:
        assert p.returncode != 0, p.stdout + p.stderr
    else:
        assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout + p.stderr


def make_inputs(root: Path) -> dict:
    inp, raw = root / "inputs", root / "raw"
    inp.mkdir(); raw.mkdir()
    t0 = datetime(2023, 5, 1, 8)
    people = ["Rupert Murdoch", "Mette Frederiksen", "Lars Løkke", "Tom Brady", "Anna Holm"]
    places = ["Aalborg", "Roland Garros", "Aarhus Lufthavn"]
    arts, ents_rows, master, vmaster = [], [], [], []
    for i in range(50):
        aid = 1000 + i
        cat = 1 + i % 3
        t = t0 + timedelta(hours=6 * (i // 3))
        if i % 7 == 0:          # 개체 없음
            ner, grp = [], []
        elif i % 11 == 0:       # 흔한 개체만
            ner, grp = ["Danmark"], ["LOC"]
        else:
            ner = [people[i % 5], places[i % 3], "Danmark"]
            grp = ["PER", "LOC", "LOC"]
        body = (f"{ner[0]} talte i dag. " if ner else "Ingen navne her. ") + "Lang tekst. " * (30 + i)
        arts.append({"article_id": aid, "title": f"Titel {i}", "subtitle": "Undertitel", "body": body,
                     "ner_clusters": ner, "entity_groups": grp})
        for n, g in zip(ner, grp):
            ents_rows.append({"article_id": aid, "canonical_entity_key": f"{g}::{n.lower()}"})
        row = {"article_id": aid, "embedding_row": i, "model_category_id": cat, "published_time": t}
        (master if i < 40 else vmaster).append({**row, "event_id": i} if i < 40 else row)
    pl.DataFrame(arts).write_parquet(raw / "articles.parquet")
    pl.DataFrame(master).write_parquet(inp / "article_master.parquet")
    pl.DataFrame(vmaster).write_parquet(inp / "validation_article_master.parquet")
    ents = pl.DataFrame(ents_rows)
    ents.write_parquet(inp / "article_entities.parquet")
    n = 40
    tr = ents.filter(pl.col("article_id") < 1040).unique()
    df = tr.group_by("canonical_entity_key").len().rename({"canonical_entity_key": "entity", "len": "document_frequency"})
    df = df.with_columns(
        (((n + 1) / (pl.col("document_frequency") + 1)).log() + 1).alias("idf"),
        (pl.col("document_frequency") / n).alias("document_frequency_ratio"),
        (pl.col("entity") == "LOC::danmark").alias("is_high_df"),
    )
    df.write_parquet(inp / "entity_idf.parquet")
    (inp / "entity_idf_meta.json").write_text(json.dumps({
        "train_article_count": n, "unseen_entity_idf": math.log(n + 1) + 1,
        "entity_similarity_threshold": 0.3, "time_window_hours": 72, "max_entity_df_ratio": 0.01}))
    mp = pl.DataFrame([
        {"entity_group": "PER", "variant_entity": "rupert murdochs", "base_entity": "rupert murdoch",
         "variant_entity_key": "PER::rupert murdochs", "canonical_entity_key": "PER::rupert murdoch",
         "variant_article_df": 4, "base_article_df": 4, "rule": "safe_possessive_v1"},
        {"entity_group": "LOC", "variant_entity": "roland - garros", "base_entity": "roland garros",
         "variant_entity_key": "LOC::roland - garros", "canonical_entity_key": "LOC::roland garros",
         "variant_article_df": 1, "base_article_df": 3, "rule": "safe_hyphen_v2"},
    ])
    mp.write_parquet(root / "map.parquet")
    return {"input": inp, "raw": raw, "map": root / "map.parquet", "articles": {a["article_id"]: a for a in arts}}


def fake_results(out: Path, articles: dict) -> None:
    reqs = [json.loads(l) for l in (out / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    lines = []
    for k, r in enumerate(reqs):
        aid = int(r["custom_id"].split("-")[1])
        a = articles[aid]
        ents = []
        for n, g in zip(a["ner_clusters"], a["entity_groups"]):
            n = {"Rupert Murdoch": "Rupert Murdochs", "Roland Garros": "Roland - Garros"}.get(n, n)  # 표 적용 확인용
            ents.append({"type": g, "name": n})
        if k == 1:
            ents.append({"type": "ORG", "name": "Ukendt Firma"})          # 목록에 없는 개체 → 버려짐
        usage = {"input_tokens": 1500, "output_tokens": 300, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 900}
        if k == 2:
            res = {"type": "errored", "error": {"type": "error", "error": {"type": "api_error", "message": "x"}}}
        elif k == 3:
            res = {"type": "succeeded", "message": {"stop_reason": "max_tokens", "usage": usage,
                                                    "content": [{"type": "text", "text": "{\"entities\": [{"}]}}
        else:
            res = {"type": "succeeded", "message": {"stop_reason": "end_turn", "usage": usage, "content": [
                {"type": "thinking", "thinking": ""}, {"type": "text", "text": json.dumps({"entities": ents})}]}}
        lines.append(json.dumps({"custom_id": r["custom_id"], "result": res}))
    (out / "raw_results.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        d = make_inputs(root)
        common = ["--input-dir", str(d["input"]), "--map", str(d["map"]), "--raw-dir", str(d["raw"])]
        q = root / "quality"
        log = run("make_requests.py", "--stage", "quality", "--n", "6", "--out-dir", str(q), "--example-body-min", "50",
                  "--example-body-max", "5000", "--n-examples", "3", "--example-exclude-hours", "12", *common)
        print(log)
        reqs = [json.loads(l) for l in (q / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(reqs) == 6
        p = reqs[0]["params"]
        assert p["model"] == "claude-haiku-5-5" and p["output_config"]["format"]["type"] == "json_schema"
        # 기사마다 예시가 다르므로 지시문만 캐시
        assert p["system"][0]["cache_control"] == {"type": "ephemeral"} and "cache_control" not in p["system"][1]
        assert p["system"][1]["text"].count("Answer:") == 3
        tg = pl.read_parquet(q / "targets.parquet")
        assert (tg["n_clu"] > 0).all() and (tg["split"] == "train").all()
        ex = pl.read_parquet(q / "examples.parquet")
        assert not set(ex["article_id"].to_list()) & set(tg["article_id"].to_list()), "예시와 대상이 겹침"
        assert ex.height == 6 * 3 and set(ex.group_by("target_article_id").len()["len"].to_list()) == {3}
        assert (ex["hours_from_target"] > 12).all(), "시간 창 안의 기사가 예시로 들어감"
        assert ex.group_by("target_article_id").agg(pl.col("article_id").n_unique())["article_id"].min() == 3
        assert len({tuple(g["article_id"].to_list()) for _, g in ex.group_by("target_article_id")}) > 1, "기사마다 예시가 같음"
        # 같은 설정으로 다시 만들면 같은 예시 (seed · article_id 로 고정)
        q2 = root / "quality_again"
        run("make_requests.py", "--stage", "quality", "--n", "6", "--out-dir", str(q2), "--example-body-min", "50",
            "--example-body-max", "5000", "--n-examples", "3", "--example-exclude-hours", "12", *common)
        assert pl.read_parquet(q2 / "examples.parquet").equals(ex), "다시 만들었는데 예시가 다름"
        # p1 방식 (카테고리마다 같은 예시): 예시까지 캐시
        q3 = root / "quality_cat"
        run("make_requests.py", "--stage", "quality", "--n", "6", "--out-dir", str(q3), "--example-body-min", "50",
            "--example-body-max", "5000", "--n-examples", "2", "--example-mode", "per_category", *common)
        p3 = json.loads((q3 / "requests.jsonl").read_text(encoding="utf-8").splitlines()[0])["params"]
        assert p3["system"][1]["cache_control"] == {"type": "ephemeral"} and "cache_control" not in p3["system"][0]
        assert pl.read_parquet(q3 / "examples.parquet").height == 3 * 2

        fake_results(q, d["articles"])
        print(run("run_batch.py", "parse", "--out-dir", str(q)))
        le = pl.read_parquet(q / "llm_entities.parquet")
        assert le.height == 6 and le["entities_json"].null_count() == 2
        print(run("eval_quality.py", "--out-dir", str(q), *common))
        rep = json.loads((q / "quality_report.json").read_text(encoding="utf-8"))
        m = rep["entity_match_all"]
        # 소유격 · 하이픈 표기도 표로 되돌아가서 원래 개체와 맞아야 함. 추가한 1개만 틀림
        assert m["recall"] == 1.0, m
        assert m["n_pred"] == m["tp"] + 1, m
        assert rep["entity_match_kept_only"]["precision"] == 1.0, rep["entity_match_kept_only"]
        assert rep["map_changed_items"] >= 1, rep
        for key in ("links_all", "links_kept"):
            assert rep[key]["llm_only_wrong"] == 0 and rep[key]["gold_only_missed"] == 0, rep[key]
        assert rep["entity_match_clustering_all"]["n_pred"] == rep["entity_match_clustering_kept"]["n_pred"] + 1
        assert rep["n_failed"] == 2
        assert "Murdochs" not in json.dumps(rep)  # 보고서 키는 정리된 이름

        # 덮어쓰기 금지
        run("eval_quality.py", "--out-dir", str(q), *common, expect_fail=True)
        run("make_requests.py", "--stage", "quality", "--n", "6", "--out-dir", str(q), *common, expect_fail=True)
        run("run_batch.py", "parse", "--out-dir", str(q), expect_fail=True)

        f = root / "fill"
        log = run("make_requests.py", "--stage", "fill", "--out-dir", str(f), "--example-body-min", "50",
                  "--example-body-max", "5000", "--n-examples", "3", "--example-exclude-hours", "12", *common)
        print(log)
        tf = pl.read_parquet(f / "targets.parquet")
        assert (tf["n_clu"] == 0).all()
        assert set(tf["split"].to_list()) == {"train", "new"}
        s = json.loads((f / "settings.json").read_text(encoding="utf-8"))["counts"]
        assert tf.height == s["train_no_entity"] + s["train_only_common_entity"] + s["new_no_entity"] + s["new_only_common_entity"]
        # API 키 없으면 보내지 않고 멈춤
        out = run("run_batch.py", "submit", "--out-dir", str(f), expect_fail=True)
        assert "ANTHROPIC_API_KEY" in out
    print("통과")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
