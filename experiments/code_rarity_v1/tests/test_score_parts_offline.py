"""가짜 데이터로 diagnose_score_parts.py 를 확인한다 (손으로 계산한 값과 비교)."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent.parent
SCRIPT = HERE / "diagnose_score_parts.py"
sys.path.insert(0, str(HERE))
import diagnose_score_parts as D  # noqa: E402
from diagnose_code_rarity import SID_REL, TRAIN_REL  # noqa: E402


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  ok:", msg)


def close(a, b, tol=1e-9):
    return abs(a - b) < tol


# test 행 3개. 행마다 후보 5개 (기사 id), 정답 위치, c1 · c2 · c3 점수
ROWS = [
    # 행 0: 정답 100 (c3=0, Train 0회). c3 가 101 쪽으로 바꿔서 틀림
    dict(ids=[100, 101, 102, 103, 104], ans=0, c3=[0, 5, 5, 5, 5],
         lp1=[-1, -1, -1, -1, -1], lp2=[-1, -2, -3, -3, -3], lp3=[-3, -1, -2, -2, -2]),
    # 행 1: 정답 106 (c3=1, Train 5회). c3 가 맞게 바꿈
    dict(ids=[105, 106, 107, 108, 109], ans=1, c3=[5, 1, 5, 5, 5],
         lp1=[-1, -1, -2, -2, -2], lp2=[-1, -2, -3, -3, -3], lp3=[-3, -0.5, -3, -3, -3]),
    # 행 2: 정답 112 (c3=2, Train 2000회). 어느 조합이든 맞힘 (c3 · c2 만 쓰면 5개 동점)
    dict(ids=[110, 111, 112, 113, 114], ans=2, c3=[5, 5, 2, 5, 5],
         lp1=[-2, -2, -1, -2, -2], lp2=[-1, -1, -1, -1, -1], lp3=[-1, -1, -1, -1, -1]),
]


def test_row_correct():
    print("[1] 동점 처리")
    lab = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]])
    sc = np.array([[0, 0, -1, -1, -1], [5, 5, 5, 5, 5]], dtype=float)
    r = D.row_correct(sc, lab)
    check(close(r[0], 0.5) and close(r[1], 0.2), "2개 동점 → 1/2, 5개 동점 → 1/5")


def build(root: Path, seed_variation=False):
    exp, tf = root / "exp", root / "tf"
    (exp / "post_rqvae").mkdir(parents=True)
    (exp / "candidate_1pos4neg_shuffled").mkdir(parents=True)
    # 기사 SID
    art = {}
    for r in ROWS:
        for i, c3 in zip(r["ids"], r["c3"]):
            art[i] = c3
    # Train 정답 횟수: c3=0 → 0, c3=1 → 5, c3=2 → 2000, c3=5 → 50. Train 전용 기사 900~903
    train_art = {900: 1, 901: 2, 902: 5, 903: 7}
    art.update(train_art)
    sid = pd.DataFrame({"article_id": list(art), "c1": 0, "c2": 0, "c3": list(art.values())})
    sid.to_parquet(exp / SID_REL, index=False)
    pos = [900] * 5 + [901] * 2000 + [902] * 50
    cands = [[p, 903, 903, 903, 903] for p in pos]
    labs = [[1, 0, 0, 0, 0]] * len(pos)
    pq.write_table(pa.table({"candidate_article_ids": cands, "candidate_labels": labs}), exp / TRAIN_REL)
    # seed 별 test 결과
    for s in D.SEEDS:
        recs = []
        for k, r in enumerate(ROWS):
            lp3 = list(r["lp3"])
            if seed_variation and s == 123 and k == 1:
                lp3 = [-3, -2.5, -3, -3, -3]        # seed 123 은 행 1 을 틀림
            full = np.array(r["lp1"]) + np.array(r["lp2"]) + np.array(lp3)
            for j in range(5):
                recs.append(dict(sample_index=k, article_id=r["ids"][j], label=int(j == r["ans"]),
                                 is_top1=bool(j == int(full.argmax())), c1=0, c2=0, c3=r["c3"][j],
                                 c1_log_prob=float(r["lp1"][j]), c2_log_prob=float(r["lp2"][j]), c3_log_prob=float(lp3[j])))
        d = tf / f"v_seed{s}"
        d.mkdir(parents=True)
        pd.DataFrame(recs).sample(frac=1, random_state=s).to_parquet(d / "test_candidate_scores.parquet", index=False)
    return exp, tf


def run(exp, tf, out):
    p = subprocess.run([sys.executable, str(SCRIPT), "--exp", str(exp), "--tf", str(tf), "--variant", "v", "--out", str(out)],
                       capture_output=True, text=True)
    return p


def test_pipeline_same_seeds():
    print("[2] seed 3개 같은 점수 · 손계산 대조")
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        exp, tf = build(root)
        out = root / "o.json"
        p = run(exp, tf, out)
        print(p.stdout[-1500:])
        check(p.returncode == 0 and "SCORE_PARTS_DONE" in p.stdout, "정상 종료")
        r = json.loads(out.read_text(encoding="utf-8"))
        c = r["조합"]
        check(r["1등 일치율"] == [1.0, 1.0, 1.0], "원래 점수 1등 = 파일 1등 표시")
        check(close(c["c1+c2+c3 (원래)"]["Top-1"], 2 / 3), "원래 = (0+1+1)/3")
        check(close(c["c1+c2 (c3 뺌)"]["Top-1"], 2 / 3), "c3 뺌 = (1+0+1)/3")
        check(close(c["c3 만"]["Top-1"], (0 + 1 + 0.2) / 3), "c3 만 = (0+1+0.2)/3 (행 2 는 5개 동점)")
        check(close(c["c1 만"]["Top-1"], (0.2 + 0.5 + 1) / 3), "c1 만 = (0.2+0.5+1)/3")
        check(close(c["c2 만"]["Top-1"], (1 + 0 + 0.2) / 3), "c2 만 = (1+0+0.2)/3")
        check(close(c["c3 ×0.5"]["Top-1"], (0.5 + 1 + 1) / 3), "c3 ×0.5 = (0.5+1+1)/3 (행 0 은 2개 동점)")
        ch = r["c3 가 바꾼 행"]
        check(ch["바뀐 행"] == 2 and close(ch["맞게 바꿈 (행 수 어림)"], 1) and close(ch["틀리게 바꿈 (행 수 어림)"], 1),
              "c3 가 바꾼 행 2개: 맞게 1 · 틀리게 1")
        b = r["구간별"]
        check(set(b) == {"0", "1–9", "1000+"}, "구간: 0회 · 1–9회 · 1000회+ 만 있음")
        check(close(b["0"]["Top-1"]["c1+c2+c3 (원래)"], 0) and close(b["0"]["Top-1"]["c1+c2 (c3 뺌)"], 1), "0회: 원래 0 · c3 뺌 1")
        check(close(b["1–9"]["맞게 바꿈"], 1) and close(b["0"]["틀리게 바꿈"], 1), "구간별 맞게 · 틀리게 바꿈")
        check(close(r["seed 간 차이"]["최대-최소"], 0), "seed 간 차이 0")
        # 덮어쓰기 거부
        p2 = run(exp, tf, out)
        check(p2.returncode != 0 and "덮어쓰지 않음" in (p2.stdout + p2.stderr), "이미 있는 --out 은 덮어쓰지 않음")


def test_pipeline_seed_variation():
    print("[3] seed 123 만 행 1 을 틀림")
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        exp, tf = build(root, seed_variation=True)
        out = root / "o.json"
        p = run(exp, tf, out)
        check(p.returncode == 0, "정상 종료")
        r = json.loads(out.read_text(encoding="utf-8"))
        bs = r["조합"]["c1+c2+c3 (원래)"]["seed 별"]
        check(all(close(x, y) for x, y in zip(bs, [2 / 3, 1 / 3, 2 / 3])), "seed 별 원래 Top-1 = 2/3 · 1/3 · 2/3")
        check(close(r["seed 간 차이"]["표준편차"], float(np.std([2 / 3, 1 / 3, 2 / 3], ddof=1))), "seed 표준편차")
        ch = r["c3 가 바꾼 행"]
        check(close(ch["맞게 바꿈 (행 수 어림)"], 2 / 3) and close(ch["틀리게 바꿈 (행 수 어림)"], 1), "맞게 2/3 행 · 틀리게 1 행")


def test_bad_input():
    print("[4] 후보가 5개가 아닌 행 → 멈춤")
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        exp, tf = build(root)
        f = tf / "v_seed42" / "test_candidate_scores.parquet"
        d = pd.read_parquet(f)
        d = d[~((d.sample_index == 0) & (d.article_id == 104))]
        d.to_parquet(f, index=False)
        p = run(exp, tf, root / "o.json")
        check(p.returncode != 0 and "후보 5개" in (p.stdout + p.stderr), "후보 4개 행이 있으면 멈춤")


if __name__ == "__main__":
    test_row_correct()
    test_pipeline_same_seeds()
    test_pipeline_seed_variation()
    test_bad_input()
    print("ALL_SCORE_PARTS_TESTS_PASSED")
