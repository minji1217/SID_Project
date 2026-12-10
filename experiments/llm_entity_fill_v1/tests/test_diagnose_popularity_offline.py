"""diagnose_filled_popularity.py 점검 (가짜 데이터, GPU 없이).

  python experiments/llm_entity_fill_v1/tests/test_diagnose_popularity_offline.py

가짜 기사 1~10, 채운 기사 = 1 · 2 (개체 더해짐), 3 은 대상이지만 개체 안 더해짐.
Train 후보: 기사 1 · 2 는 늘 오답 → 채운 기사 정답 비율 0%.
기존 SID: 1 · 2 만 따로 (c1,c2)=(0,9) 묶음 → 묶음 Train 정답 비율 0%, 묶음 안 채운 기사 100%.
LLM SID: 1 · 2 가 정답이 자주 나오는 (0,0) 묶음으로 옮김 → 묶음 정답 비율 올라감, 채운 기사 비율 내려감.
예측: 기존은 채운 기사를 1등으로 안 고름, LLM 은 고름.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]


def cand(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"candidate_article_ids": [r[0] for r in rows],
                  "candidate_labels": [[int(i == r[1]) for i in range(5)] for r in rows]}).to_parquet(path)


def exp(root: Path, c2_of):
    cand(root / "candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet",
         [([4, 1, 2, 5, 6], 0), ([5, 1, 2, 4, 6], 0), ([6, 1, 2, 4, 5], 0)])
    cand(root / "split/test_sequences_1pos4neg.parquet", [([7, 1, 8, 9, 10], 0), ([2, 7, 8, 9, 10], 0)])
    (root / "post_rqvae").mkdir(parents=True)
    pd.DataFrame({"article_id": range(1, 11), "c1": 0, "c2": [c2_of(i) for i in range(1, 11)], "c3": 0}) \
        .to_parquet(root / "post_rqvae/article_semantic_ids.parquet")


def preds(root: Path, pick_filled: bool):
    for s in (42, 123, 2026):
        rows = []
        for k, (cands, pos) in enumerate([([7, 1, 8, 9, 10], 0), ([2, 7, 8, 9, 10], 0)]):
            top = next(i for i, x in enumerate(cands) if x in (1, 2)) if pick_filled else next(i for i, x in enumerate(cands) if x not in (1, 2))
            for i, aid in enumerate(cands):
                rows.append({"sample_index": k, "impression_id": 100 + k, "article_id": aid,
                             "label": float(i == pos), "is_top1": i == top})
        p = root / f"a0p5_g1_seed{s}"
        p.mkdir(parents=True)
        pd.DataFrame(rows).to_parquet(p / "test_candidate_scores.parquet")


with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    exp(t / "old", lambda i: 9 if i in (1, 2) else 0)
    exp(t / "new", lambda i: 0 if i in (1, 2, 4) else 1)
    preds(t / "otf", False)
    preds(t / "ntf", True)
    pd.DataFrame({"article_id": [1, 2, 3], "split": "train", "kind": "no_entity", "n_added": [2, 1, 0]}).to_parquet(t / "ch.parquet")
    out = t / "res.json"
    cmd = [sys.executable, str(HERE / "diagnose_filled_popularity.py"), "--old-exp", str(t / "old"), "--new-exp", str(t / "new"),
           "--old-tf", str(t / "otf"), "--new-tf", str(t / "ntf"), "--changes", str(t / "ch.parquet"), "--out", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout, p.stderr)
    assert p.returncode == 0 and "DIAGNOSE_FILLED_POPULARITY_DONE" in p.stdout
    r = json.loads(out.read_text())
    A = r["A 정답 비율"]["Train 후보"]
    assert A["채운 기사"]["후보 등장"] == 6 and A["채운 기사"]["정답 비율"] == 0
    B = r["B 1등으로 고른 비율"]["42"]
    assert B["문제 수"] == 2 and B["기존"] == 0 and B["LLM"] == 1
    assert B["오답에만 있을 때 기존"] == 0 and B["오답에만 있을 때 LLM"] == 1
    Co, Cn = r["C 묶음"]["기존"]["(c1,c2)"]["채운 기사"], r["C 묶음"]["LLM"]["(c1,c2)"]["채운 기사"]
    assert Co["묶음 Train 정답 비율"] == 0 and Cn["묶음 Train 정답 비율"] > 0
    assert Co["묶음 안 채운 기사 비율"] == 1 and Cn["묶음 안 채운 기사 비율"] < 1
    assert "쓰지 않음" in subprocess.run(cmd, capture_output=True, text=True).stdout
    print("통과")
