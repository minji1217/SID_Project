"""가짜 데이터로 손계산과 대조한다: python experiments/c3_adjust_v1/tests/test_c3_adjust_offline.py"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import measure_c3_adjust as M  # noqa: E402
from val_bias import SID_REL, TRAIN_REL  # noqa: E402

T0 = pd.Timestamp("2023-05-25 12:00:00")
near = lambda x, y: abs(x - y) < 1e-9
# Train 정답 횟수: c3=1 → 150번, c3=2 → 3번, 나머지 0번. 기사 번호 = c3
C12 = {1: -2.0, 2: -1.5, 3: -4.0, 4: -4.0, 5: -4.0}
C3 = {1: -1.0, 2: -2.0, 3: -3.0, 4: -3.0, 5: -3.0}


def pred(path, broken=False):
    """4행. 정답은 0~2행이 드문 기사 2, 3행이 흔한 기사 1. 원래 점수: 기사 1 = −3.0, 기사 2 = −3.5 → 늘 1을 고름."""
    rows = [dict(sample_index=s, impression_id=s, impression_time=T0 + pd.Timedelta(hours=s), article_id=str(a),
                 label=float(a == (1 if s == 3 else 2)), c1=1, c2=a, c3=a, is_top1=a == 1,
                 c1_log_prob=-0.5, c2_log_prob=C12[a] + 0.5, c3_log_prob=C3[a], candidate_score=C12[a] + C3[a] + broken)
            for s in range(4) for a in range(1, 6)]
    pd.DataFrame(rows).sample(frac=1, random_state=0).to_parquet(path)


def stops(args):
    try:
        M.main(args)
    except SystemExit:
        return True
    return False


with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    for p in (d / "e" / SID_REL, d / "e" / TRAIN_REL, d / "raw/train/x", d / "raw/validation/x"):
        p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"article_id": range(1, 6), "c1": 1, "c2": range(1, 6), "c3": range(1, 6)}).to_parquet(d / "e" / SID_REL)
    pos = [1] * 150 + [2] * 3
    pd.DataFrame({"candidate_article_ids": [[p] + [a for a in range(1, 6) if a != p] for p in pos],
                  "candidate_labels": [[1, 0, 0, 0, 0]] * len(pos)}).to_parquet(d / "e" / TRAIN_REL)
    pd.DataFrame({"impression_id": range(4)}).to_parquet(d / "val.parquet")
    clk = pd.DataFrame({"impression_time": [T0 - pd.Timedelta(hours=1)] * 2, "article_ids_clicked": [[1], [2]]})
    clk.iloc[:1].to_parquet(d / "raw/train/behaviors.parquet")
    clk.iloc[1:].to_parquet(d / "raw/validation/behaviors.parquet")
    pred(d / "a.parquet"); pred(d / "b.parquet"); pred(d / "bad.parquet", True)
    args = ["--exp", str(d / "e"), "--val", str(d / "val.parquet"), "--raw", str(d / "raw"),
            "--pred", f"s1={d/'a.parquet'}", "--pred", f"s2={d/'b.parquet'}"]
    before = {p: p.read_bytes() for p in d.rglob("*.parquet")}
    assert M.main(args + ["--out", str(d / "o.json")]) == 0
    r = json.loads((d / "o.json").read_text())
    assert near(r["저장된 1등 기준 Top-1"]["s1"], .25)
    # 인기도가 같은 쌍은 기사 1 과 2 (행마다 하나). c1+c2 는 드문 2 가 높고, c3 와 합계는 흔한 1 이 높다
    one = {k: v["s1"]["인기도가 비슷한 쌍"] for k, v in r["1. 어떤 점수가 쏠렸나"].items()}
    assert [one[k]["모델이 더 흔한 코드에 높은 점수"] for k in ("c1+c2+c3", "c1+c2", "c3 만")] == [1, 0, 1]
    assert all(v["쌍"] == 4 and near(v["정답이 더 흔한 코드"], .25) for v in one.values())
    # 깎기: β·(log151 − log4) = 3.63β > 0.5 면 2 가 1등 → β 0.15 부터. β 가 더 크면 횟수 0 인 3·4·5 (−7) 는?
    #   2 의 점수 −3.5 − 1.386β ≥ −4.89 라서 늘 이긴다. 따라서 처음 최고인 0.15 를 고른다
    x = r["2. c3 점수 깎기"]
    assert near(x["값별 Top-1"]["0.1"]["평균"], .25) and near(x["값별 Top-1"]["0.15"]["평균"], .75) and near(x["값별 Top-1"]["1.0"]["평균"], .75)
    assert x["고른 값"] == .15 and near(x["원래와 차이"], .5) and not x["고른 값이 끝값"]
    # 비중: 1 = −2 − w, 2 = −1.5 − 2w. w < 0.5 면 2, w = 0.5 면 동점 (모든 행 0.5)
    y = r["3. c3 비중 줄이기"]
    assert near(y["값별 Top-1"]["0.5"]["평균"], .5) and near(y["값별 Top-1"]["0.6"]["평균"], .25) and y["고른 값"] == .4 and near(y["Top-1"], .75)
    # 앞 절반(0,1행)에서 0.15 → 뒤에서 2행 맞고 3행 틀림. 뒤 절반(2,3행)은 모든 값이 0.5 로 같아 원래(β=0) → 앞에서 둘 다 틀림
    h = x["반씩 나눠 확인"]
    assert h["앞 절반에서 고름"] == .15 and h["뒤 절반에서 고름"] == 0 and near(h["Top-1"], .25)
    assert near(r["원래 점수"]["정답 c3 가 100회 미만"]["Top-1"], 0) and near(x["자세히"]["정답 c3 가 100회 미만"]["Top-1"], 1)
    assert near(x["자세히"]["정답 c3 가 100회 이상"]["Top-1"], 0) and near(r["원래 점수"]["가장 흔한 c3 후보"]["모델이 고른 비율"], 1)
    assert near(x["자세히"]["가장 흔한 c3 후보"]["모델이 고른 비율"], 0) and near(r["원래 점수"]["가장 흔한 c3 후보"]["정답이었던 비율"], .25)
    # 멈춰야 하는 경우
    new = ["--out", str(d / "p.json")]
    assert stops(args + ["--out", str(d / "o.json")]) and stops(args + ["--pred", f"bad={d/'bad.parquet'}"] + new)
    (d / "test_x.parquet").write_bytes((d / "val.parquet").read_bytes())
    assert stops(args + ["--val", str(d / "test_x.parquet")] + new) and not (d / "p.json").exists()
    assert all(p.read_bytes() == b for p, b in before.items())
print("OK")
