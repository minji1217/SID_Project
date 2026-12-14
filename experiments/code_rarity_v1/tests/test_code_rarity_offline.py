"""가짜 데이터로 diagnose_code_rarity.py 를 돌려 숫자를 손으로 계산한 값과 맞춰 본다."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent.parent
SCRIPT = HERE / "diagnose_code_rarity.py"


def build(root: Path):
    exp, tf = root / "exp", root / "tf"
    (exp / "post_rqvae").mkdir(parents=True)
    (exp / "candidate_1pos4neg_shuffled").mkdir(parents=True)
    # 기사 1~10. 코드: 기사 1,2 는 (0,0,0) · 3 (0,1,5) · 4 (1,2,7) · 5~10 은 저마다 다른 코드
    sid = pd.DataFrame({"article_id": range(1, 11),
                        "c1": [0, 0, 0, 1, 1, 1, 2, 2, 2, 2],
                        "c2": [0, 0, 1, 2, 3, 4, 5, 6, 7, 8],
                        "c3": [0, 0, 5, 7, 9, 9, 1, 2, 3, 4]})
    sid.to_parquet(exp / "post_rqvae/article_semantic_ids.parquet")
    # Train 3행: 정답은 기사 1, 1, 3. 히스토리 [1,2] [4] [1]
    t = pa.table({"candidate_article_ids": [[1, 5, 6, 7, 8], [6, 1, 7, 8, 9], [3, 5, 6, 7, 8]],
                  "candidate_labels": [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, 0, 0, 0, 0]],
                  "history_article_ids": [[1, 2], [4], [1]]})
    pq.write_table(t, exp / "candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet")
    # test 2행. 행 0: 정답 2 (코드 (0,0,0): Train 정답 2번), 오답 5,6,7,8 (0번) → 가장 자주 본 코드 = 정답
    #          행 1: 정답 10 (0번), 오답 3 (1번), 4, 5, 6 → 가장 자주 본 코드 = 오답 3
    rows = []
    for s in (42, 123, 2026):
        d = tf / f"v_seed{s}"
        d.mkdir(parents=True)
        recs = []
        for si, (ids, pos, top) in enumerate((([2, 5, 6, 7, 8], 2, 2), ([10, 3, 4, 5, 6], 10, 3 if s != 42 else 10))):
            for a in ids:
                r = sid[sid.article_id == a].iloc[0]
                recs.append({"sample_index": si, "article_id": a, "label": int(a == pos), "is_top1": a == top,
                             "c1": int(r.c1), "c2": int(r.c2), "c3": int(r.c3)})
        pd.DataFrame(recs).to_parquet(d / "test_candidate_scores.parquet")
    return exp, tf


def main():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        exp, tf = build(root)
        out = root / "out.json"
        p = subprocess.run([sys.executable, str(SCRIPT), "--exp", str(exp), "--tf", str(tf), "--variant", "v", "--out", str(out)],
                           capture_output=True, text=True)
        print(p.stdout[-1500:], p.stderr[-1500:])
        assert p.returncode == 0 and "CODE_RARITY_DONE" in p.stdout
        r = json.loads(out.read_text())
        assert r["Train 행"] == 3 and r["test 행"] == 2
        # Top-1: 행 0 은 세 seed 모두 맞힘(1), 행 1 은 seed 42 만 맞힘(1/3) → 평균 2/3
        assert abs(r["test Top-1"] - (1 + 1 / 3) / 2) < 1e-9
        u = r["단위"]["(c1,c2,c3)"]
        # test 정답 2개: 기사 2 (Train 정답 2번), 기사 10 (0번) → 0번 비율 50%
        assert abs(u["Train 에서 0번"]["test 정답"]["Train 정답 0번"] - 0.5) < 1e-9
        # 히스토리: 기사 2 의 코드 (0,0,0) 는 히스토리에 3번(1,2,1), 기사 10 은 0번 → 50%
        assert abs(u["Train 에서 0번"]["test 정답"]["히스토리 0번"] - 0.5) < 1e-9
        b = u["정답 코드 빈도 구간별 Top-1"]
        assert b["0"]["행"] == 1 and abs(b["0"]["Top-1"] - 1 / 3) < 1e-9
        assert b["1–9"]["행"] == 1 and abs(b["1–9"]["Top-1"] - 1) < 1e-9
        m = u["가장 자주 본 코드"]
        # 두 행 모두 가장 자주 본 코드가 하나: 행 0 은 정답(2), 행 1 은 오답(3). 고름: 행 0 1.0, 행 1 은 seed 123·2026 이 3 을 고름 2/3
        assert m["해당 행"] == 2 and abs(m["그 후보가 정답"] - 0.5) < 1e-9
        assert abs(m["모델이 그 후보를 고름"] - (1 + 2 / 3) / 2) < 1e-9
        # (c1,c2) 단위: 기사 3 코드 (0,1) Train 정답 1번
        assert r["단위"]["(c1,c2)"]["정답 코드 빈도 구간별 Top-1"]["1–9"]["행"] == 1
        # 덮어쓰지 않음
        p2 = subprocess.run([sys.executable, str(SCRIPT), "--exp", str(exp), "--tf", str(tf), "--variant", "v", "--out", str(out)],
                            capture_output=True, text=True)
        assert p2.returncode != 0 and "덮어쓰지 않음" in (p2.stdout + p2.stderr)
    print("ALL_CODE_RARITY_TESTS_PASSED")


if __name__ == "__main__":
    main()
