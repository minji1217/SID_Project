"""가짜 데이터로 손계산과 대조한다: python experiments/c3_combo_v1/tests/test_c3_combo_offline.py"""
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import measure_c3_combo as M  # noqa: E402
from val_bias import SID_REL, TRAIN_REL  # noqa: E402

near = lambda x, y: abs(x - y) < 1e-9
T0 = pd.Timestamp("2023-05-25 12:00:00")
# c3 의 Train 정답 횟수: 1 → 150번, 2 → 3번, 나머지 0번. 기사 번호 = c2 = c3
# 짝수 줄(정답 = 드문 2): 1 = −2.0 − w, 2 = −2.3 − w      → 비중만으로는 늘 1 이 이긴다. 3.63β > 0.3 (β 0.1 부터) 이면 2 가 이긴다
# 홀수 줄(정답 = 흔한 1): 1 = −2.0 − 2w, 2 = −1.0 − 4w − … → 1 이 이기려면 2w − 3.63β > 1
LINES = {0: ({1: (-2.0, -1.0), 2: (-2.3, -1.0)}, 2), 1: ({1: (-2.0, -2.0), 2: (-1.0, -4.0)}, 1)}


def pred(path):
    rows = []
    for s in range(8):
        sc, ans = LINES[s % 2]
        for a in range(1, 6):
            c12, c3 = sc.get(a, (-20.0, -1.0))
            rows.append(dict(sample_index=s, impression_id=s, impression_time=T0 + pd.Timedelta(hours=s), article_id=str(a),
                             label=float(a == ans), c1=1, c2=a, c3=a, is_top1=a == 1, c1_log_prob=0.0, c2_log_prob=c12,
                             c3_log_prob=c3, candidate_score=c12 + c3))
    pd.DataFrame(rows).sample(frac=1, random_state=0).to_parquet(path)


def stops(args):
    try:
        M.main(args)
    except SystemExit:
        return True
    return False


with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    for p in (d / "e" / SID_REL, d / "e" / TRAIN_REL):
        p.parent.mkdir(parents=True)
    pd.DataFrame({"article_id": range(1, 6), "c1": 1, "c2": range(1, 6), "c3": range(1, 6)}).to_parquet(d / "e" / SID_REL)
    pos = [1] * 150 + [2] * 3
    pd.DataFrame({"candidate_article_ids": [[p] + [a for a in range(1, 6) if a != p] for p in pos],
                  "candidate_labels": [[1, 0, 0, 0, 0]] * len(pos)}).to_parquet(d / "e" / TRAIN_REL)
    pd.DataFrame({"impression_id": range(8)}).to_parquet(d / "val.parquet")
    pred(d / "a.parquet"); pred(d / "b.parquet")
    args = ["--exp", str(d / "e"), "--val", str(d / "val.parquet"), "--pred", f"s1={d/'a.parquet'}", "--pred", f"s2={d/'b.parquet'}"]
    before = {p: p.read_bytes() for p in d.rglob("*.parquet")}
    assert M.main(args + ["--out", str(d / "o.json")]) == 0
    r = json.loads((d / "o.json").read_text())
    a, b, c = (r["방법"][k] for k in ("비중만 (β = 0)", "w 0.25 고정 + 깎기", "w 와 β 모두"))
    v = c["값별 Top-1"]
    assert near(v["(1, 0)"]["평균"], .5)                      # 홀수 줄만 맞음 (2 > 1)
    assert near(v["(0.25, 0)"]["평균"], 0) and near(v["(0.25, 0.1)"]["평균"], .5)   # 0.5 < 1 이라 홀수 줄은 틀림, β 0.1 이면 짝수 줄 맞음
    assert near(v["(1, 0.1)"]["평균"], 1) and near(v["(1, 0.075)"]["평균"], .5)      # 0.363 > 0.3, 0.272 < 0.3
    assert near(v["(1, 0.3)"]["평균"], .5)                    # 2 − 1.089 < 1 이라 홀수 줄을 놓침
    assert near(a["Top-1"], .5) and c["고른 값"] == [1, 0.1] and near(c["Top-1"], 1)
    assert near(c["반씩 나눠 확인"]["Top-1"], 1) and near(b["Top-1"], .5)
    assert near(r["비중만과 차이 (반씩 나눠 확인)"]["w 와 β 모두"]["평균"], .5)
    assert stops(args + ["--out", str(d / "o.json")])
    (d / "test_x.parquet").write_bytes((d / "val.parquet").read_bytes())
    assert stops(args + ["--val", str(d / "test_x.parquet"), "--out", str(d / "p.json")]) and not (d / "p.json").exists()
    assert all(p.read_bytes() == x for p, x in before.items())
print("OK")
