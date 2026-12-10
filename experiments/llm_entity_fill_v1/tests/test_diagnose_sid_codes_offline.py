"""diagnose_filled_sid_codes.py 점검 (가짜 데이터).

  python experiments/llm_entity_fill_v1/tests/test_diagnose_sid_codes_offline.py

Train 기사 1~6, 새 기사 7~12. 채운 새 기사 = 7 · 8 (LLM SID 에서 같은 코드 (0,0,9), Train 채운 기사 1 도 같은 코드).
LLM 모델은 7 · 8 을 늘 1등으로 고르고 c3 점수를 높게 준다. 정답은 늘 원래 새 기사.
기대: [LLM] 새 기사 · 채운 기사 고름 100%, c3 점수 차이 > 0, 과하게 고른 코드 1위 = (0,0,9).
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]


def exp(root: Path, c3_of):
    (root / "candidate_1pos4neg_shuffled").mkdir(parents=True)
    rows = [([2, 1, 3, 4, 5], 0), ([3, 1, 2, 4, 6], 0), ([4, 1, 2, 5, 6], 0)]
    pd.DataFrame({"candidate_article_ids": [r[0] for r in rows],
                  "candidate_labels": [[int(i == r[1]) for i in range(5)] for r in rows]}) \
        .to_parquet(root / "candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet")
    (root / "post_rqvae").mkdir(parents=True)
    pd.DataFrame({"article_id": range(1, 13), "c1": 0, "c2": 0, "c3": [c3_of(i) for i in range(1, 13)]}) \
        .to_parquet(root / "post_rqvae/article_semantic_ids.parquet")
    return root


def preds(root: Path, c3_of, pick_filled: bool):
    for s in (42, 123, 2026):
        rows = []
        for k in range(20):
            cands = [9 + k % 4, 7 + k % 2, 3, 4, 5]
            top = 1 if pick_filled else 0
            for i, aid in enumerate(cands):
                rows.append({"sample_index": k, "article_id": aid, "label": float(i == 0), "is_top1": i == top,
                             "c1": 0, "c2": 0, "c3": c3_of(aid), "c1_log_prob": -1.0, "c2_log_prob": -1.0,
                             "c3_log_prob": (0.0 if (pick_filled and aid in (7, 8)) else -2.0)})
        p = root / f"a0p5_g1_seed{s}"
        p.mkdir(parents=True)
        pd.DataFrame(rows).to_parquet(p / "test_candidate_scores.parquet")


with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    old_c3 = lambda i: i
    new_c3 = lambda i: 9 if i in (1, 7, 8) else i + 20
    exp(t / "old", old_c3)
    exp(t / "new", new_c3)
    preds(t / "otf", old_c3, False)
    preds(t / "ntf", new_c3, True)
    rq = t / "pre/exports/rqvae_inputs"
    rq.mkdir(parents=True)
    pd.DataFrame({"article_id": range(1, 7)}).to_parquet(rq / "article_master.parquet")
    pd.DataFrame({"article_id": range(7, 13)}).to_parquet(rq / "validation_article_master.parquet")
    pd.DataFrame({"article_id": [1, 7, 8], "n_added": [2, 3, 1]}).to_parquet(t / "ch.parquet")
    pd.DataFrame({"article_id": range(1, 13), "title": [f"제목 {i}" for i in range(1, 13)]}).to_parquet(t / "articles.parquet")
    out = t / "res.json"
    cmd = [sys.executable, str(HERE / "diagnose_filled_sid_codes.py"), "--old-exp", str(t / "old"), "--new-exp", str(t / "new"),
           "--old-tf", str(t / "otf"), "--new-tf", str(t / "ntf"), "--pre", str(t / "pre"), "--changes", str(t / "ch.parquet"),
           "--articles", str(t / "articles.parquet"), "--out", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout, p.stderr)
    assert p.returncode == 0 and "DIAGNOSE_FILLED_SID_CODES_DONE" in p.stdout
    r = json.loads(out.read_text())
    g = r["1·2 무리별"]["LLM"]["새 기사 · 채운 기사"]
    assert g["pick"] == 1 and g["d_c3"] > 0 and g["d_c1"] == 0
    assert r["1·2 무리별"]["기존"]["새 기사 · 채운 기사"]["pick"] == 0
    top = r["3 과하게 고른 코드"][0]
    assert top["코드"] == [0, 0, 9] and top["코드 기사 수"] == 3 and abs(top["코드 안 채운 기사"] - 1) < 1e-9
    assert "제목 7" in top["채운 기사 제목"]
    assert "쓰지 않음" in subprocess.run(cmd, capture_output=True, text=True).stdout
    print("통과")
