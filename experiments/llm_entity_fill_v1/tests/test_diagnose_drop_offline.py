"""diagnose_test_drop.py 점검 (가짜 데이터, GPU 없이).

  python experiments/llm_entity_fill_v1/tests/test_diagnose_drop_offline.py

가짜 기사 20개 (대상 = 1~4), test 3문제:
  문제 A: 기존 · LLM 정답 · 오답 같음 (정답이 채운 기사 1)  → 기존 맞힘, LLM 틀림 (seed 3개 모두)
  문제 B: 정답 같고 오답 하나 다름                           → 둘 다 맞힘
  문제 C: 기존에만 / 문제 D: LLM 에만
기대: 같은 문제 1행, 차이 -100%, 기존만 맞힘 1, '정답이 채운 기사' 1행
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]


def sid(path: Path, shift: int):
    path.parent.mkdir(parents=True)
    pd.DataFrame({"article_id": range(1, 21), "c1": [i % 3 for i in range(20)],
                  "c2": [(i + shift) % 4 for i in range(20)], "c3": [i for i in range(20)]}).to_parquet(path)


def preds(root: Path, problems):
    """problems: [(impression, 후보 5개, 정답 자리, 맞힘 여부)]"""
    for s in (42, 123, 2026):
        rows = []
        for k, (imp, cands, pos_i, ok) in enumerate(problems):
            top = pos_i if ok else (pos_i + 1) % 5
            for i, aid in enumerate(cands):
                rows.append({"sample_index": k, "impression_id": imp, "article_id": aid, "label": float(i == pos_i),
                             "candidate_score": 1.0 if i == top else 0.0, "c1_log_prob": 1.0 if i == top else 0.0,
                             "top1_correct": ok})
        p = root / f"a0p5_g1_seed{s}"
        p.mkdir(parents=True)
        pd.DataFrame(rows).to_parquet(p / "test_candidate_scores.parquet")


with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    sid(t / "old/post_rqvae/article_semantic_ids.parquet", 0)
    sid(t / "new/post_rqvae/article_semantic_ids.parquet", 1)
    preds(t / "otf", [(100, [1, 5, 6, 7, 8], 0, True), (200, [9, 10, 11, 12, 13], 2, True), (300, [14, 15, 16, 17, 18], 1, True)])
    preds(t / "ntf", [(100, [1, 5, 6, 7, 8], 0, False), (200, [9, 10, 11, 12, 19], 2, True), (400, [2, 15, 16, 17, 18], 0, False)])
    pd.DataFrame({"article_id": [1, 2, 3, 4], "split": "validation", "n_added": [3, 2, 0, 1]}).to_parquet(t / "ch.parquet")
    out = t / "res.json"
    cmd = [sys.executable, str(HERE / "diagnose_test_drop.py"), "--old-exp", str(t / "old"), "--new-exp", str(t / "new"),
           "--old-tf", str(t / "otf"), "--new-tf", str(t / "ntf"), "--changes", str(t / "ch.parquet"),
           "--boot", "50", "--out", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout, p.stderr)
    assert p.returncode == 0 and "DIAGNOSE_TEST_DROP_DONE" in p.stdout
    r = json.loads(out.read_text())
    t2 = r["Test 문제 비교"]
    assert t2["같은 문제 (정답 · 오답 4개 같음)"]["행"] == 1
    assert t2["정답은 같고 오답이 다름"]["행"] == 1
    assert t2["기존에만 있는 문제"]["행"] == 1 and t2["LLM 에만 있는 문제"]["행"] == 1
    assert abs(t2["공식 전체"]["기존 Top-1"] - 1.0) < 1e-9 and abs(t2["공식 전체"]["LLM Top-1"] - 1 / 3) < 1e-9
    pr = r["같은 문제 짝 비교"]
    assert abs(pr["차이 평균"] + 1.0) < 1e-9 and pr["기존만 맞힘(seed 과반)"] == 1 and pr["LLM 만 맞힘(seed 과반)"] == 0
    assert r["채운 기사 포함 여부"]["정답이 채운 기사"]["행"] == 1
    assert r["SID 모양"]["기존"]["LLM 채운 기사"]["기사"] == 4
    # 다시 실행하면 json 을 덮어쓰지 않음
    p2 = subprocess.run(cmd, capture_output=True, text=True)
    assert "쓰지 않음" in p2.stdout
    print("통과")
