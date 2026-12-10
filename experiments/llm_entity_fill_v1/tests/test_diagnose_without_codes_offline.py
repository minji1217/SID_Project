"""diagnose_without_top_codes.py 점검 (가짜 데이터).

  python experiments/llm_entity_fill_v1/tests/test_diagnose_without_codes_offline.py

문제 20개. 정답은 늘 원래 새 기사 100+k. 채운 새 기사 7 (코드 (0,0,1)) 은 문제 0~7 의 오답, 8 (코드 (0,0,2)) 은 문제 8~11 의 오답.
기존 모델은 늘 정답을 고르고, LLM 모델은 7 · 8 이 있으면 그것을 고른다.
기대: 코드 0개 뺌 → 차이 −60% / 1위 코드 = (0,0,1) / 1개 뺌 → 남은 12문제 · 차이 −33.33% / 2개 뺌 → 남은 8문제 · 차이 0.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]


def code(aid):
    return {7: 1, 8: 2}.get(aid, aid + 10)


def preds(root: Path, llm: bool):
    for s in (42, 123, 2026):
        rows = []
        for k in range(20):
            neg = 7 if k < 8 else (8 if k < 12 else 6)
            cands = [100 + k, neg, 3, 4, 5]
            top = 1 if (llm and neg in (7, 8)) else 0
            for i, aid in enumerate(cands):
                rows.append({"sample_index": k, "impression_id": 1000 + k, "article_id": aid, "label": int(i == 0),
                             "is_top1": i == top, "top1_correct": top == 0, "candidate_score": float(i == top),
                             "c1_log_prob": -1.0, "c1": 0, "c2": 0, "c3": code(aid)})
        p = root / f"a0p5_g1_seed{s}"
        p.mkdir(parents=True)
        pd.DataFrame(rows).to_parquet(p / "test_candidate_scores.parquet")


with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    preds(t / "otf", False)
    preds(t / "ntf", True)
    rq = t / "pre/exports/rqvae_inputs"
    rq.mkdir(parents=True)
    pd.DataFrame({"article_id": [1, 2, 3, 4, 5, 6]}).to_parquet(rq / "article_master.parquet")
    pd.DataFrame({"article_id": [7, 8] + list(range(100, 120))}).to_parquet(rq / "validation_article_master.parquet")
    pd.DataFrame({"article_id": [1, 7, 8, 9], "n_added": [2, 3, 1, 0]}).to_parquet(t / "ch.parquet")
    out = t / "res.json"
    cmd = [sys.executable, str(HERE / "diagnose_without_top_codes.py"), "--old-tf", str(t / "otf"), "--new-tf", str(t / "ntf"),
           "--pre", str(t / "pre"), "--changes", str(t / "ch.parquet"), "--boot", "200", "--out", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout, p.stderr)
    assert p.returncode == 0 and "DIAGNOSE_WITHOUT_TOP_CODES_DONE" in p.stdout
    r = json.loads(out.read_text())
    assert r["채운 새 기사"] == 2
    assert r["코드 순위"][0]["코드"] == [0, 0, 1] and r["코드 순위"][0]["과하게 고름"] == 8
    v = r["뺀 결과"]
    assert abs(v["0"]["차이"] + 0.6) < 1e-9 and v["0"]["남은 같은 문제"] == 20
    assert v["1"]["남은 같은 문제"] == 12 and abs(v["1"]["차이"] + 4 / 12) < 1e-9 and v["1"]["뺀 기사"] == 1
    assert v["2"]["남은 같은 문제"] == 8 and abs(v["2"]["차이"]) < 1e-9
    assert v["2"]["공식 전체에서 빼고"]["LLM 행"] == 8 and v["2"]["공식 전체에서 빼고"]["LLM Top-1"] == 1
    assert "쓰지 않음" in subprocess.run(cmd, capture_output=True, text=True).stdout
    print("통과")
