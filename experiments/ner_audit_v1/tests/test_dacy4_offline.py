"""DaCy 4종류 비교 점검 (가짜 데이터).

  python experiments/ner_audit_v1/tests/test_dacy4_offline.py [--dacy-python <DaCy 환경 python>]

1. LLM 품질 테스트 가짜 폴더를 만든다 (llm_entity_fill_v1 테스트의 가짜 입력 재사용 · 기사 6개)
2. --dacy-python 이 있으면 실제 모델로 extract, 없으면 가짜 dacy4 출력을 쓴다
3. compare → 숫자 확인 (4종류 맞춤 · 이름 표 · 흔한 개체 빼기)
4. 다시 실행하면 덮어쓰지 않고 멈추는지 확인
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parents[1]
LLM = HERE.parent / "llm_entity_fill_v1"
sys.path.insert(0, str(LLM / "tests"))
from test_offline import make_inputs  # noqa: E402


def run(py: str, *args: str, expect_fail: bool = False, clean_env: bool = False) -> str:
    env = {k: v for k, v in os.environ.items() if not (clean_env and k == "PYTHONPATH")}  # DaCy 환경과 안 섞이게
    p = subprocess.run([py, *args], cwd=HERE, capture_output=True, text=True, env=env)
    out = p.stdout + p.stderr
    assert (p.returncode != 0) == expect_fail, out
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dacy-python", default="")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        d = make_inputs(root)
        q = root / "quality"
        q.mkdir()
        ids = [1001, 1002, 1003, 1004, 1005, 1006]
        pl.DataFrame({"article_id": ids, "custom_id": [f"a-{i}" for i in ids], "model_category_id": [1, 2, 3, 1, 2, 3]}
                     ).write_parquet(q / "targets.parquet")
        (q / "settings.json").write_text(json.dumps({"stage": "quality", "max_body_chars": 15000}))
        llm = {}
        for aid in ids:
            art = d["articles"][aid]
            ents = [{"type": g, "name": n} for n, g in zip(art["ner_clusters"], art["entity_groups"])]
            if aid == 1002:
                ents = [{"type": "PROD", "name": "Rupert Murdochs"}, {"type": "EVENT", "name": "Roland - Garros"}]
            llm[aid] = json.dumps(ents)
        llm[1006] = None  # LLM 실패 기사 → 셋 다 뺌
        pl.DataFrame({"article_id": ids, "custom_id": [f"a-{i}" for i in ids], "entities_json": [llm[i] for i in ids]},
                     schema_overrides={"entities_json": pl.String}).write_parquet(q / "llm_entities.parquet")

        out = q / "dacy4"
        if a.dacy_python:
            log = run(a.dacy_python, "dacy4_extract.py", "--quality-dir", str(q), "--raw-dir", str(d["raw"]),
                      "--out-dir", str(out), clean_env=True)
            print(log)
            assert "DACY4_EXTRACT_DONE" in log
            de = pl.read_parquet(out / "dacy4_entities.parquet")
            assert set(de["label"].unique().to_list()) <= {"PER", "ORG", "LOC", "MISC"}
            run(a.dacy_python, "dacy4_extract.py", "--quality-dir", str(q), "--raw-dir", str(d["raw"]),
                "--out-dir", str(out), expect_fail=True, clean_env=True)
        else:
            out.mkdir()
            rows = []
            for aid in ids:
                art = d["articles"][aid]
                for n, g in zip(art["ner_clusters"], art["entity_groups"]):
                    rows.append({"article_id": aid, "label": "MISC" if aid == 1003 else g, "text": n,
                                 "start_char": 0, "end_char": len(n)})
            rows.append({"article_id": 1002, "label": "ORG", "text": "s", "start_char": 0, "end_char": 1})
            pl.DataFrame(rows).write_parquet(out / "dacy4_entities.parquet")
            (out / "dacy4_meta.json").write_text(json.dumps({"model": "fake", "n_articles": 6, "seconds": 0,
                                                             "article_ids": ids}))

        common = ["--input-dir", str(d["input"]), "--map", str(d["map"]), "--raw-dir", str(d["raw"])]
        log = run(sys.executable, "dacy4_compare.py", "--quality-dir", str(q), "--dacy-dir", str(out), *common)
        print(log)
        assert "DACY4_COMPARE_DONE" in log
        rep = json.loads((out / "dacy4_report.json").read_text())
        assert rep["n_articles"] == 5
        per = {r["article_id"]: r for r in pl.read_parquet(out / "dacy4_per_article.parquet").iter_rows(named=True)}
        # 1002: LLM 의 PROD/EVENT → MISC, 소유격 · 하이픈 표는 이름 기준으로 적용
        assert per[1002]["llm"] == ["MISC::roland garros", "MISC::rupert murdoch"], per[1002]["llm"]
        assert "LOC::danmark" in per[1002]["orig"] and per[1002]["n_clu_orig"] == 2  # 흔한 개체 빠짐
        if not a.dacy_python:
            assert rep["vs_orig"]["llm"]["name_only"]["recall"] < 1.0
            assert rep["counts"]["dacy"]["short_names_le2"] == 1
            assert dict(rep["type_conf_orig_to_dacy"]).get("PER→MISC", 0) >= 1
            assert rep["multi_type_within_300"]["dacy"]["multi"] >= 1
        run(sys.executable, "dacy4_compare.py", "--quality-dir", str(q), "--dacy-dir", str(out), *common, expect_fail=True)
    print("TEST_DACY4_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
