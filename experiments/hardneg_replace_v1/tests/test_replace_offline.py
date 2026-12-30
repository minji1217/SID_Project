"""가짜 데이터로 닮은 오답 교체를 확인한다 (CPU, 몇 분). 실제 데이터 · GPU 는 쓰지 않는다.

    python experiments/hardneg_replace_v1/tests/test_replace_offline.py --ym <여민 코드의 Transformer 폴더>

1. 교체 규칙: 쉬운 오답만 바뀜, 새 SID 는 정답과 c1 · c2 같고 c3 다름, 정답 · 라벨 · 다른 후보 · history 그대로,
   후보 SID 겹침 없음, 원본 df 는 그대로, 같은 seed 면 같은 결과, frac 0 이면 그대로, 닮은 SID 없으면 c1 만 같은 것으로
2. 학습: --frac 0 은 여민 train_transformer.py 와 같은 checkpoint, --frac 1 은 Train 만 바뀌고 다른 모델,
   여민 predict_sid.py 가 읽음, parquet 파일은 바뀌지 않음, 잘못된 --frac 은 멈춤
3. run_replace.sh 가 잘못된 설정에서 멈추는지
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent.parent
SOFT = HERE.parent / "soft_target_v1"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SOFT / "tests"))
from replace_neg import replace_negatives  # noqa: E402
from test_soft_target_offline import make_data, make_gin, run  # noqa: E402

YM: Path = None


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  ok:", msg)


def lists(df, col):
    return [[int(x) for x in v] for v in df[col]]


def toy():
    """정답 위치 0. 오답: c1 다름 2개 · c1 만 같음 1개 · c1 c2 같음 1개."""
    rows = []
    for i in range(200):
        c = [(1, 5, 7), (2, 1, 1), (3, 2, 2), (1, 6, 0), (1, 5, 9)]
        if i % 2:
            c = [(1, 5, 3), (2, 1, 1), (3, 2, 2), (1, 6, 0), (1, 5, 9)]   # 다른 c3 를 풀에 넣기
        rows.append({"candidate_c1": [x[0] for x in c], "candidate_c2": [x[1] for x in c],
                     "candidate_c3": [x[2] for x in c], "candidate_labels": [1.0, 0, 0, 0, 0],
                     "candidate_article_ids": [100 * i + k for k in range(5)],
                     "history_c1": [4, 4], "history_c2": [0, 1], "history_c3": [2, 3], "history_c4": [0, 0]})
    rows.append({"candidate_c1": [8, 9, 10, 11, 12], "candidate_c2": [0, 0, 0, 0, 0], "candidate_c3": [0, 0, 0, 0, 0],
                 "candidate_labels": [0, 0, 1.0, 0, 0], "candidate_article_ids": [1, 2, 3, 4, 5],
                 "history_c1": [4], "history_c2": [0], "history_c3": [2], "history_c4": [0]})   # 닮은 SID 가 없는 줄
    return pd.DataFrame(rows)


def test_rule():
    print("1. 교체 규칙")
    df = toy()
    before = df.copy(deep=True)
    new, st = replace_negatives(df, 1.0, seed=3)
    check(df.equals(before), "원본 df 는 바뀌지 않음")
    old_c = list(zip(lists(df, "candidate_c1"), lists(df, "candidate_c2"), lists(df, "candidate_c3")))
    new_c = list(zip(lists(new, "candidate_c1"), lists(new, "candidate_c2"), lists(new, "candidate_c3")))
    lab = lists(df, "candidate_labels")
    n_changed, ok_rule, ok_rest, ok_distinct = 0, True, True, True
    for r in range(len(df)):
        p = int(np.argmax(lab[r]))
        o = list(zip(*old_c[r]))
        n = list(zip(*new_c[r]))
        diff = [j for j in range(5) if o[j] != n[j]]
        if diff:
            n_changed += 1
            j = diff[0]
            ok_rule &= (len(diff) == 1 and j != p and o[j][0] != o[p][0]
                        and n[j][0] == o[p][0] and n[j][1] == o[p][1] and n[j][2] != o[p][2])
        ok_distinct &= len(set(n)) == 5
    check(ok_rule, "바뀐 줄마다 오답 1개만, 그것도 c1 부터 다른 오답만 바뀌고, 새 SID 는 정답과 c1 · c2 같고 c3 다름")
    check(ok_distinct, "한 줄 안 후보 5개의 (c1, c2, c3) 가 겹치지 않음")
    for col in ("candidate_labels", "history_c1", "history_c2", "history_c3", "history_c4"):
        ok_rest &= new[col].map(list).tolist() == df[col].map(list).tolist()
    check(ok_rest, "라벨 · history 는 그대로")
    check(n_changed == st["replaced"] == 200 and st["skipped_no_similar_sid"] == 1,
          f"frac 1: 200줄 모두 교체, 닮은 SID 가 없는 1줄은 건너뜀 ({st})")
    ids_new, ids_old = lists(new, "candidate_article_ids"), lists(df, "candidate_article_ids")
    check(all(sum(a != b for a, b in zip(x, y)) <= 1 for x, y in zip(ids_new, ids_old)), "기사 id 도 바뀐 자리만 바뀜")
    again, _ = replace_negatives(df, 1.0, seed=3)
    other, _ = replace_negatives(df, 1.0, seed=4)
    check(again.equals(new) and not other.equals(new), "같은 seed 면 같은 결과, 다른 seed 면 다른 결과")
    zero, st0 = replace_negatives(df, 0.0, seed=3)
    check(zero.equals(df) and st0["replaced"] == 0, "frac 0 이면 아무것도 바뀌지 않음")
    half, sth = replace_negatives(df, 0.5, seed=3)
    check(60 <= sth["chosen"] <= 140, f"frac 0.5 이면 약 절반 선택 ({sth['chosen']}/{len(df)})")

    # (c1, c2) 가 같은 SID 가 없으면 c1 만 같은 SID 로
    d2 = pd.DataFrame([{"candidate_c1": [1, 2, 3, 1, 4], "candidate_c2": [5, 1, 1, 6, 1], "candidate_c3": [7, 0, 0, 0, 0],
                        "candidate_labels": [1.0, 0, 0, 0, 0], "candidate_article_ids": [1, 2, 3, 4, 5],
                        "history_c1": [1], "history_c2": [1], "history_c3": [1], "history_c4": [0]}] * 3
                      + [{"candidate_c1": [1, 2, 3, 4, 5], "candidate_c2": [8, 1, 1, 1, 1], "candidate_c3": [0, 1, 1, 1, 1],
                          "candidate_labels": [0, 1.0, 0, 0, 0], "candidate_article_ids": [6, 7, 8, 9, 10],
                          "history_c1": [1], "history_c2": [1], "history_c3": [1], "history_c4": [0]}])
    n2, s2 = replace_negatives(d2, 1.0, seed=0)
    trip = [list(zip(*[lists(n2, c)[r] for c in ("candidate_c1", "candidate_c2", "candidate_c3")])) for r in range(3)]
    check(s2["replaced_sim_1of3"] == 3 and all((1, 8, 0) in trip[r] for r in range(3)),
          f"정답과 c1 · c2 같은 SID 가 없으면 c1 만 같은 SID (c2 다름) 로 바꿈 ({s2})")
    seen = {x for r in range(len(df)) for x in old_c[r] and zip(*old_c[r])}
    check(all(x in seen for r in range(len(new)) for x in zip(*new_c[r])), "새로 넣은 SID 는 모두 Train 후보에 나온 것")
    for bad in (-0.1, 1.5):
        try:
            replace_negatives(df, bad, 0)
            check(False, f"frac={bad} 를 받으면 안 됨")
        except ValueError:
            check(True, f"frac={bad} 이면 멈춤")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_pipeline(root: Path):
    print("2. 학습 (가짜 데이터)")
    rng = np.random.default_rng(11)
    exp = make_data(root / "d", rng)
    sid = exp / "post_rqvae/article_semantic_ids.parquet"
    tr = exp / "candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet"
    va = exp / "split/validation_sequences_1pos4neg_half.parquet"
    h0 = (sha(tr), sha(va))
    g_base, g0, g1 = root / "base.gin", root / "f0.gin", root / "f1.gin"
    make_gin(g_base, exp, root / "out_base")
    make_gin(g0, exp, root / "out_f0")
    make_gin(g1, exp, root / "out_f1")
    run([sys.executable, "train_transformer.py", "--config", g_base, "--sid-path", sid], cwd=YM)
    run([sys.executable, HERE / "train_replace.py", "--ym", YM, "--config", g0, "--sid-path", sid, "--frac", 0], cwd=YM)
    for name in ("checkpoint_best.pt", "checkpoint_final.pt"):
        a = torch.load(root / "out_base" / name, weights_only=False)
        b = torch.load(root / "out_f0" / name, weights_only=False)
        same = all(torch.equal(a["model_state_dict"][k], b["model_state_dict"][k]) for k in a["model_state_dict"])
        check(same and a["epoch"] == b["epoch"] and a["validation_top1_accuracy"] == b["validation_top1_accuracy"],
              f"--frac 0 {name}: 파라미터 · epoch · Validation Top-1 이 여민 학습과 같음")
    r = run([sys.executable, HERE / "train_replace.py", "--ym", YM, "--config", g1, "--sid-path", sid, "--frac", 1], cwd=YM)
    cfg = json.loads((root / "out_f1/replace_config.json").read_text())
    st = cfg["stats"]
    check(cfg["frac"] == 1.0 and st["replaced"] > 0 and st["rows"] == len(pd.read_parquet(tr)),
          f"--frac 1: Train 만 교체 ({st['replaced']}/{st['rows']}줄), 기록 저장")
    check(r.stdout.count("Replace negatives:") == 1, "교체는 Train 읽기에서 한 번만 (Validation 은 그대로)")
    hist = json.loads((root / "out_f1/epoch_history.json").read_text())
    h0b = json.loads((root / "out_f0/epoch_history.json").read_text())
    check(hist[0]["train_neg_sim_share"][2] > h0b[0]["train_neg_sim_share"][2]
          and hist[0]["val_neg_sim_share"] == h0b[0]["val_neg_sim_share"],
          f"Train 의 c1·c2 같은 오답 비율만 늘고 ({h0b[0]['train_neg_sim_share'][2]:.3f} → "
          f"{hist[0]['train_neg_sim_share'][2]:.3f}) Validation 비율은 그대로")
    a = torch.load(root / "out_base/checkpoint_final.pt", weights_only=False)
    b = torch.load(root / "out_f1/checkpoint_final.pt", weights_only=False)
    check(any(not torch.equal(a["model_state_dict"][k], b["model_state_dict"][k]) for k in a["model_state_dict"]),
          "--frac 1 은 다른 모델이 나옴")
    check((sha(tr), sha(va)) == h0, "Train · Validation parquet 파일은 바뀌지 않음")
    pred = root / "pred.parquet"
    run([sys.executable, "predict_sid.py", "--config", g1, "--checkpoint", root / "out_f1/checkpoint_best.pt",
         "--test_path", exp / "split/test_sequences_1pos4neg.parquet", "--output_path", pred], cwd=YM)
    check(pred.exists(), "--frac 1 checkpoint 를 여민 predict_sid.py 가 그대로 읽음")
    r = run([sys.executable, HERE / "train_replace.py", "--ym", YM, "--config", g1, "--sid-path", sid, "--frac", 1.5],
            cwd=YM, ok=False)
    check(r.returncode != 0, "--frac 1.5 면 멈춤")


def test_script(root: Path):
    print("3. run_replace.sh")
    sh = HERE / "run_replace.sh"
    work = root / "w"
    work.mkdir()
    env = {**os.environ, "YM_DIR": str(root / "no_ym")}

    def go(**kw):
        return subprocess.run(["bash", str(sh)], cwd=work, env={**env, **{k: str(v) for k, v in kw.items()}},
                              capture_output=True, text=True)
    r = go(PHASE="test", FRAC=0.5)
    check(r.returncode != 0 and "select 만" in r.stderr, "PHASE=test 는 막힘")
    r = go(PHASE="select")
    check(r.returncode != 0 and "FRAC" in r.stderr, "FRAC 이 없으면 멈춤")
    for bad in (-1, 1.5, "abc"):
        r = go(PHASE="select", FRAC=bad)
        check(r.returncode != 0 and "0 ~ 1" in r.stderr, f"FRAC={bad} 이면 멈춤")
    r = go(PHASE="select", FRAC=0.5, REPLACE_SEED="x")
    check(r.returncode != 0 and "REPLACE_SEED" in r.stderr, "REPLACE_SEED 가 정수가 아니면 멈춤")
    for old in ("soft_target_v1", "hardneg_rank_v1"):
        r = go(PHASE="select", FRAC=0.5, ROOT=str(work / "data/output" / old))
        check(r.returncode != 0 and "기존 결과 폴더" in r.stderr, f"ROOT 가 기존 {old} 결과 폴더면 멈춤")
    r = go(PHASE="select", FRAC=0.5)
    check(r.returncode != 0 and "없음:" in r.stderr and not (work / "data/output/hardneg_replace_v1").exists(),
          "데이터가 없으면 멈추고 결과 폴더를 만들지 않음")


def main():
    global YM
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym", type=Path, default=Path.home() / "minji/yeomin_code_22028ba/Transformer")
    YM = ap.parse_args().ym.resolve()
    if not (YM / "train_transformer.py").exists():
        sys.exit(f"여민 Transformer 폴더가 아님: {YM}")
    test_rule()
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        test_pipeline(root)
        test_script(root)
    print("모두 통과")


if __name__ == "__main__":
    main()
