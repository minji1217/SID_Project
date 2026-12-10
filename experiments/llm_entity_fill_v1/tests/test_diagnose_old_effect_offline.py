"""diagnose_old_article_effect.py 점검 (가짜 데이터).

  python experiments/llm_entity_fill_v1/tests/test_diagnose_old_effect_offline.py

Train 기사 1~6 (발행 5/1), 새 기사 7~16 (발행 6/1). 노출은 모두 6/1 12시.
채운 기사 = 1 · 2 (Train) · 7 (새 기사). 문제 60개, 정답은 늘 새 기사.
기대: Train 기사는 원래 · 채운 모두 정답 0%, 나이 칸 "30일 넘음". 새 기사는 "1일 안".
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]

with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    rq = t / "pre/exports/rqvae_inputs"
    rq.mkdir(parents=True)
    pd.DataFrame({"article_id": range(1, 7), "published_time": pd.Timestamp("2023-05-01")}).to_parquet(rq / "article_master.parquet")
    pd.DataFrame({"article_id": range(7, 17), "published_time": pd.Timestamp("2023-06-01")}).to_parquet(rq / "validation_article_master.parquet")
    pd.DataFrame({"article_id": [1, 2, 7], "n_added": [3, 2, 4]}).to_parquet(t / "ch.parquet")
    for name, pick_filled in (("otf", False), ("ntf", True)):
        for s in (42, 123, 2026):
            rows = []
            for k in range(60):
                cands = [7 + k % 10, 1 + k % 6, 1 + (k + 1) % 6, 1 + (k + 2) % 6, 1 + (k + 3) % 6]
                top = next((i for i, x in enumerate(cands) if x in (1, 2)), 0) if pick_filled else 0
                for i, aid in enumerate(cands):
                    rows.append({"sample_index": k, "impression_time": pd.Timestamp("2023-06-01 12:00"), "article_id": aid,
                                 "label": float(i == 0), "is_top1": i == top})
            p = t / name / f"a0p5_g1_seed{s}"
            p.mkdir(parents=True)
            pd.DataFrame(rows).to_parquet(p / "test_candidate_scores.parquet")
    out = t / "res.json"
    cmd = [sys.executable, str(HERE / "diagnose_old_article_effect.py"), "--pre", str(t / "pre"), "--changes", str(t / "ch.parquet"),
           "--old-tf", str(t / "otf"), "--new-tf", str(t / "ntf"), "--out", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout, p.stderr)
    assert p.returncode == 0 and "DIAGNOSE_OLD_ARTICLE_EFFECT_DONE" in p.stdout
    r = json.loads(out.read_text())
    rows = {x["칸"]: x for x in r["출처 × 원래/채운"]}
    assert rows["Train 기사 · 채운 기사"]["정답 비율"] == 0 and rows["Train 기사 · 원래 기사"]["정답 비율"] == 0
    assert rows["새 기사 · 원래 기사"]["정답 비율"] == 1
    assert rows["Train 기사 · 채운 기사"]["기존 1등 비율"] == 0 and rows["Train 기사 · 채운 기사"]["LLM 1등 비율"] > 0
    ages = {x["칸"] for x in r["나이"]}
    assert ages == {"1일 안", "30일 넘음"}
    assert "쓰지 않음" in subprocess.run(cmd, capture_output=True, text=True).stdout
    print("통과")
