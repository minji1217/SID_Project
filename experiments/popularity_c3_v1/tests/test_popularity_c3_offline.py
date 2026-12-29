"""가짜 데이터로 손계산과 대조한다: python experiments/popularity_c3_v1/tests/test_popularity_c3_offline.py"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import measure_popularity_c3 as M  # noqa: E402

T0 = pd.Timestamp("2023-05-25 12:00:00")
H = pd.Timedelta(hours=1)
near = lambda x, y: abs(x - y) < 1e-9


def make(d: Path):
    """기사 1~5 는 Train 기사, 6~10 은 새 기사. c3 의 Train 정답 횟수: c3=1 → 4번, 2 → 3번, 3 → 2번, 4 → 1번, 5 → 0번."""
    exp = d / "exp"
    for p in (exp / "post_rqvae", exp / "candidate_1pos4neg_shuffled", d / "raw/train", d / "raw/validation"):
        p.mkdir(parents=True)
    pd.DataFrame({"article_id": range(1, 11), "c1": 1, "c2": [1, 2, 3, 4, 5] * 2, "c3": [1, 2, 3, 4, 5] * 2}
                 ).to_parquet(exp / M_SID)
    pos = [1] * 4 + [2] * 3 + [3] * 2 + [4]
    pd.DataFrame({"candidate_article_ids": [[p] + [a for a in range(1, 6) if a != p] for p in pos],
                  "candidate_labels": [[1, 0, 0, 0, 0]] * 10, "history_article_ids": [[1, 2]] * 10}
                 ).to_parquet(exp / M.TRAIN_REL)
    pd.DataFrame({"impression_id": [100, 200]}).to_parquet(d / "val.parquet")
    # 첫 줄(기사 1~5) 클릭 수 5·4·3·2·1, 둘째 줄(6~10) 1·2·3·4·5. 12시간보다 오래된 클릭, 같은 시각, 미래 클릭은 빠져야 한다.
    clk = [(a, T0 - H) for a, n in zip(range(1, 6), (5, 4, 3, 2, 1)) for _ in range(n)]
    clk += [(a, T0 - 2 * H) for a, n in zip(range(6, 11), (1, 2, 3, 4, 5)) for _ in range(n)]
    clk += [(5, T0 - 13 * H)] * 50 + [(5, T0)] * 50 + [(5, T0 + H)] * 50
    b = pd.DataFrame({"impression_time": [t for _, t in clk], "article_ids_clicked": [[a] for a, _ in clk]})
    b.iloc[::2].to_parquet(d / "raw/train/behaviors.parquet")
    b.iloc[1::2].to_parquet(d / "raw/validation/behaviors.parquet")
    pred(d / "base.parquet")


def pred(path, first=1):
    """줄 0 정답 = 기사 2, 줄 1 정답 = 기사 10. 모델은 늘 흔한 c3 에 높은 점수를 준다 (c3=1 을 고름)."""
    rows = []
    for s, imp, arts, ans in ((0, 100, range(first, first + 5), first + 1), (1, 200, range(6, 11), 10)):
        for a in arts:
            c = (a - 1) % 5 + 1
            rows.append(dict(sample_index=s, impression_id=imp, impression_time=T0, article_id=str(a), label=float(a == ans),
                             c1=1, c2=c, c3=c, candidate_score=-float(c), is_top1=c == 1))
    pd.DataFrame(rows).sample(frac=1, random_state=0).to_parquet(path)


def stops(args) -> bool:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            M.main(args)
    except SystemExit:
        return True
    return False


M_SID = "post_rqvae/article_semantic_ids.parquet"
with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    make(d)
    args = ["--exp", str(d / "exp"), "--val", str(d / "val.parquet"), "--raw", str(d / "raw"), "--pred", f"base={d/'base.parquet'}"]
    before = {p: p.read_bytes() for p in d.rglob("*.parquet")}
    assert M.main(args + ["--out", str(d / "o.json")]) == 0
    r = json.loads((d / "o.json").read_text())
    assert r["행"] == 2 and near(r["Top-1"]["base"], 0) and near(r["새 기사 후보 비율"], .5) and near(r["정답 중 새 기사 비율"], .5)
    assert r["인기도가 0 인 후보 비율"] == 0 and r["클릭 기록"] == 180
    assert r["인기도 중앙값"] == {"정답": 4.5, "오답": 2.5}                               # 정답 4, 5 · 오답 5 3 2 1 1 2 3 4
    for u in ("c3", "(c1,c2)"):
        x = r["단위"][u]
        assert near(x["1. 가장 흔한 코드 = 가장 인기 있는 기사"]["같은 비율"], .5)       # 줄 0 만 같음
        p2 = x["2. 두 후보 비교"]
        assert [p2[k]["쌍"] for k in p2] == [20, 10, 10] and [p2[k]["같은 방향 비율"] for k in p2] == [.5, 1.0, 0.0]
        assert near(x["2. 순위상관 평균"], 0)                                          # +1 과 −1 의 평균
        m = x["모델"]["base"]
        # 줄 0: 정답(3번)은 오답 4개 중 3개보다 흔함. 줄 1: 정답(0번)은 0개. 모델은 늘 흔한 쪽
        a3 = m["3. 정답과 오답 쌍"]["전체 쌍"]
        assert a3["쌍"] == 8 and near(a3["정답이 더 흔한 코드"], 3 / 8) and near(a3["모델이 더 흔한 코드에 높은 점수"], 1)
        # 클릭 4 vs 5 (log 차 0.182), 5 vs 4 만 0.2 이하. 4 vs 3 은 0.223 이라 빠진다 → 두 쌍 모두 오답이 더 흔함
        s3 = m["3. 정답과 오답 쌍"]["인기도가 비슷한 쌍"]
        assert s3["쌍"] == 2 and near(s3["정답이 더 흔한 코드"], 0) and near(s3["모델이 더 흔한 코드에 높은 점수"], 1)
        k4 = m["4. 가장 흔한 코드 후보의 인기도 순위별"]
        assert k4["전체"]["행"] == 2 and k4["1위"]["행"] == 1 and k4["5위"]["행"] == 1 and k4["2위"]["모델이 고른 비율"] is None
        assert near(k4["전체"]["모델이 고른 비율"], 1) and near(k4["전체"]["정답이었던 비율"], 0)
    # 멈춰야 하는 경우
    assert stops(args + ["--out", str(d / "o.json")])                                       # 이미 있는 결과
    (d / "test_x.parquet").write_bytes((d / "val.parquet").read_bytes())
    assert stops(args[:3] + [str(d / "test_x.parquet")] + args[4:] + ["--out", str(d / "p.json")])
    pred(d / "other.parquet", first=2)                                                      # 후보가 다른 예측
    assert stops(args + ["--pred", f"m2={d/'other.parquet'}", "--out", str(d / "p.json")])
    assert not (d / "p.json").exists()
    assert all(p.read_bytes() == b for p, b in before.items())                              # 입력은 그대로

# 관계가 없는 무작위 값 → 20%, 50%, 0. 동점이 많아도 기준이 그대로여야 한다
g = np.random.default_rng(0)
c, p = g.integers(0, 4, (200_000, 5)), g.integers(0, 3, (200_000, 5))
assert abs(M.same_top(c, p)["같은 비율"] - .2) < .003 and abs(M.pair_agree(c, p)["같은 방향 비율"] - .5) < .003
assert abs(M.rank_corr(c, p)) < .005
q = np.nanmean([pd.Series(a).corr(pd.Series(b), "spearman") for a, b in zip(c[:300], p[:300])])
assert near(M.rank_corr(c[:300], p[:300]), q)                                              # pandas 와 같은 값
print("OK")
