"""가짜 데이터로 실험 3 과 Test 비교 코드를 확인한다 (CPU). 실제 데이터 · GPU 는 쓰지 않는다.

    python experiments/codebook_both_v1/tests/test_both_offline.py --ym <여민 코드의 Transformer 폴더> [--only model|score|train|script]

model   표 = Z @ W + D 인지, 출발점이 실험 1 · 2 와 같은지, 저장했다가 기준 모델로 읽어도 점수가 같은지
score   지표가 여민 metrics.py 와 같은지, 동점 처리, w 적용
train   학습 후 D 가 배워졌는지, best 의 D 크기 기록
script  학습 → 고르기 → Test 까지 끝까지, 안전장치
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent.parent
for p in (HERE.parent / "soft_target_v1/tests", HERE.parent / "codebook_vector_v1/tests", HERE):
    sys.path.insert(0, str(p))
import both_model as B  # noqa: E402
import scoring as S  # noqa: E402
import test_codebook_offline as O  # noqa: E402
from test_soft_target_offline import V, check, make_data, make_gin, make_rq, run  # noqa: E402

YM: Path = None


def test_model():
    print("1. 모델")
    rng = np.random.default_rng(1)
    books = {"c2": rng.normal(size=(9, 6)), "c3": rng.normal(size=(12, 4))}
    base, fz, m = O.new_model(), O.new_model(), O.new_model()
    B.C.apply_codebooks(fz, "freeze", books)
    torch.manual_seed(5)
    a = torch.rand(3)
    torch.manual_seed(5)
    info = B.apply_both(m, "both", books)
    check(torch.equal(a, torch.rand(3)), "전역 난수를 쓰지 않음")
    ex, ef, sb = B.export_both(m), B.C.export_state_dict(fz), base.state_dict()
    check(info["mode"] == "both" and set(ex) == set(sb) and all(ex[k].shape == sb[k].shape for k in sb), "저장 모양이 기준 모델과 같음")
    check(all(torch.equal(ex[k], ef[k]) for k in ex), "학습 전에는 실험 2 와 완전히 같은 모델 (= 실험 1 과도 같음)")
    p = {k for k, _ in m.named_parameters()}
    check(all({f"{n}.adapter", f"{n}.delta"} <= p and f"{n}.z" not in p for n in B.NAMES), "배우는 것은 W 와 D, 코드북 벡터는 고정")
    check({k for k in p if not k.endswith((".adapter", ".delta"))} == {k for k, _ in base.named_parameters()} - {f"{n}.weight" for n in B.NAMES},
          "나머지 파라미터는 기준과 같음")
    check(all(not r.any() for r in B.delta_ratio(m).values()), "D 는 0 에서 시작")
    with torch.no_grad():
        for n in B.NAMES:
            t = getattr(m, n)
            t.adapter.add_(torch.randn(16, 16) * 0.1), t.delta.add_(torch.randn_like(t.delta) * 0.1)
    n = B.NAMES[0]
    t = getattr(m, n)
    check(torch.equal(B.export_both(m)[f"{n}.weight"], t.z @ t.adapter + t.delta), "표 = Z @ W + D")
    g = O.new_model()
    g.load_state_dict(B.export_both(m))
    h = torch.randint(0, 3, (4, 6, 4)), torch.ones(4, 6, dtype=torch.bool), torch.randint(0, 5, (4, 5, 3))
    m.eval(), g.eval()
    check(torch.equal(m(*h).candidate_scores, g(*h).candidate_scores), "저장했다가 기준 모델로 읽어도 점수가 같음")
    m(*h).candidate_scores[:, 0].sum().backward()
    check(all(getattr(m, n).delta.grad.abs().sum() > 0 and getattr(m, n).adapter.grad.abs().sum() > 0 for n in B.NAMES), "표 4개의 W 와 D 모두 학습 신호를 받음")
    try:
        B.apply_both(O.new_model(), "init", books)
    except ValueError:
        check(True, "both 가 아니면 멈춤")
    else:
        check(False, "both 가 아닌 mode")


def test_score():
    print("2. 지표")
    sys.path.insert(0, str(YM))
    from evaluate.metrics import evaluate_ranking
    rng = np.random.default_rng(0)
    s, y = np.log(rng.random((300, 5, 3))), np.eye(5, dtype=int)[rng.integers(0, 5, 300)]
    for w in (1, 0.25, 0):
        m = S.measure({"s": s, "y": y}, w)
        t = s[:, :, 0] + s[:, :, 1] + w * s[:, :, 2]
        o = evaluate_ranking(pd.DataFrame({"g": np.repeat(np.arange(300), 5), "label": y.ravel(), "candidate_score": t.ravel()}), "g")
        want = [o["top1_accuracy"], o["auc"], o["mrr"], o["ndcg@5"]]
        check(np.allclose([m[k].mean() for k in S.METRICS], want, atol=1e-12), f"w = {w}: 여민 지표와 같음")
    z = np.zeros((1, 5, 3))
    z[0, 3:, 0] = -9                                          # 정답(0번)과 오답 둘이 동점, 나머지 둘은 아래
    m = S.measure({"s": z, "y": np.eye(5, dtype=int)[:1]}, 1)
    check(np.allclose([m[k][0] for k in S.METRICS], [1 / 3, 3 / 4, (1 + 1 / 2 + 1 / 3) / 3, (1 + 1 / np.log2(3) + 0.5) / 3]), "동점 3개: 가능한 순위의 평균")


def test_train(root: Path):
    print("3. 학습 (가짜 데이터)")
    exp = make_data(root / "d", np.random.default_rng(7))
    sid = exp / "post_rqvae/article_semantic_ids.parquet"
    rng = np.random.default_rng(2)
    np.savez(root / "b.npz", c2=rng.normal(size=(V["c2"], 6)), c3=rng.normal(size=(V["c3"], 4)))
    r = {}
    for n, code in (("freeze", HERE.parent / "codebook_vector_v1/train_codebook.py"), ("both", HERE / "train_both.py")):
        make_gin(root / f"{n}.gin", exp, root / f"out_{n}")
        r[n] = run([sys.executable, code, "--ym", YM, "--config", root / f"{n}.gin", "--sid-path", sid, "--mode", n, "--codebooks", root / "b.npz"], cwd=YM).stdout
    first = {n: re.search(r"Before Training\n(.*)\n(.*)", t).groups() for n, t in r.items()}
    check(first["both"] == first["freeze"], "학습 전 점수가 실험 2 와 같음")
    ck = {n: torch.load(root / f"out_{n}/checkpoint_best.pt", weights_only=False)["model_state_dict"] for n in r}
    check(set(ck["both"]) == set(ck["freeze"]) and any(not torch.equal(ck["both"][k], ck["freeze"][k]) for k in ck["both"]), "학습 후 실험 2 와 다른 모델, 저장 모양은 같음")
    z = np.load(root / "out_both/delta_ratio_best.npz")
    check(set(z.files) == set(B.NAMES) and all(len(z[n]) == ck["both"][f"{n}.weight"].shape[0] and z[n].max() > 0 for n in B.NAMES), "best 의 번호별 D 크기가 저장되고 0 이 아님")
    check(len(json.loads((root / "out_both/epoch_history.json").read_text())) == 3 and not list((root / "out_both").glob("checkpoint_epoch_*")), "epoch 기록 있음 · epoch 마다 저장하지 않음")


def test_script(root: Path):
    print("4. run_both.sh → choose.py → run_test.sh")
    work, repo = root / "w", YM.parent
    work.mkdir()
    env = {**os.environ, "YM_DIR": str(repo), "PYTHON": sys.executable, "ALLOW_CPU": "1", "RQVAE_CODE": str(root / "none")}

    def sh(code, **kw):
        return subprocess.run(["bash", str(code)], cwd=work, capture_output=True, text=True, env={**env, **{k: str(v) for k, v in kw.items()}})
    both, test, vec = HERE / "run_both.sh", HERE / "run_test.sh", HERE.parent / "codebook_vector_v1/run_codebook.sh"
    for kw, msg in ((dict(PHASE="test"), "test 는 막아 둠"), (dict(PHASE="select", ROOT=work / "data/output/codebook_vector_v1"), "기존 결과 폴더"), (dict(PHASE="select"), "없음:")):
        r = sh(both, **kw)
        check(r.returncode != 0 and msg in r.stderr, f"멈춤: {msg}")
    r = sh(test)
    check(r.returncode != 0 and "final_choice.txt 가 없습니다" in r.stderr and not (work / "data").exists(), "고르기 전에는 Test 를 못 함")

    exp = work / "data/output/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42"
    exp.parent.mkdir(parents=True)
    make_data(root / "d2", np.random.default_rng(3)).rename(exp)
    (exp / "compare_candidates.txt").write_text("CANDIDATES_CHECK_PASSED\n")
    val, tst = exp / "split/validation_sequences_1pos4neg_half.parquet", exp / "split/test_sequences_1pos4neg.parquet"
    d = pd.read_parquet(val)
    d["impression_id"] = d.impression_id.astype(str) + "9"    # Test 는 Validation 과 다른 노출
    d.iloc[: len(d) // 2].to_parquet(tst)
    rq = work / "data/output/rqvae/c2fixed_a0p5_g1_lu0.05_m0.5_s42/checkpoint_best_rec.pt"
    rq.parent.mkdir(parents=True)
    make_rq(rq, np.random.default_rng(4), variant="a0p5_g1")
    sdir = work / "data/output/c2_fixed_v1/sid/a0p5_g1_s42"
    sdir.mkdir(parents=True)
    sid = exp / "post_rqvae/article_semantic_ids.parquet"
    shutil.copy(sid, sdir)
    (sdir / "provenance.json").write_text(json.dumps({"checkpoint_sha256": hashlib.sha256(rq.read_bytes()).hexdigest()}))
    bval = work / "base_val"
    bval.mkdir()
    for s in S.SEEDS:                                          # 기준 모델: 여민 학습 · 예측 그대로
        b = work / f"data/output/c2_fixed_v1/transformer/a0p5_g1_seed{s}"
        b.mkdir(parents=True)
        make_gin(b / "transformer.gin", exp, b, epochs=1)
        t = (b / "transformer.gin").read_text()
        (b / "transformer.gin").write_text(re.sub(r"^train\.seed\s*=.*$", f"train.seed = {s}", t, flags=re.M))
        run([sys.executable, "train_transformer.py", "--config", b / "transformer.gin", "--sid-path", sid], cwd=YM)
        for path, out in ((val, bval / f"base_seed{s}.parquet"), (tst, b / "test_candidate_scores.parquet")):
            run([sys.executable, "predict_sid.py", "--config", b / "transformer.gin", "--checkpoint", b / "checkpoint_best.pt", "--test_path", path, "--output_path", out], cwd=YM)
    for s in S.SEEDS:
        for code, kw in ((vec, {"MODE": "init"}), (vec, {"MODE": "freeze"}), (both, {})):
            if s == 2026 and code == both:
                continue
            r = sh(code, PHASE="select", SEED=s, **kw)
            if r.returncode:
                raise AssertionError(r.stdout + r.stderr)
    root3, vroot = work / "data/output/codebook_both_v1", work / "data/output/codebook_vector_v1"
    o = root3 / "a0p5_g1_both_seed42"
    p = pd.read_parquet(o / "val_pred.parquet")
    check(abs(p.loc[p.label == 1, "is_top1"].mean() - json.loads((o / "val_summary.json").read_text())["validation_top1"]) < 1e-9, "실험 3: 예측으로 다시 센 Top-1 = 학습 때 Top-1")
    r = sh(both, PHASE="select", SEED=42)
    check(r.returncode != 0 and "이미 있습니다" in r.stderr, "다시 돌리면 덮어쓰지 않고 멈춤")

    def choose(*x):
        return subprocess.run([sys.executable, str(HERE / "choose.py"), "--exp", str(exp), "--base", str(bval / "base_seed{seed}.parquet"),
                               "--pred", str(vroot / "a0p5_g1_{mode}_seed{seed}/val_pred.parquet"), "--both", str(root3 / "a0p5_g1_both_seed{seed}"),
                               "--choice", str(root3 / "final_choice.txt"), *x], capture_output=True, text=True)
    r = choose("--write")
    check(r.returncode != 0 and "both_seed2026" in r.stderr and not (root3 / "final_choice.txt").exists(), "seed 가 하나라도 없으면 고르지 않음")
    r = sh(both, PHASE="select", SEED=2026)
    check(r.returncode == 0, "남은 seed 학습")
    r = choose()
    check(r.returncode == 0 and "CHOOSE_DONE" in r.stdout and not (root3 / "final_choice.txt").exists(), "--write 가 없으면 보기만 함")
    r = choose("--write")
    pick = (root3 / "final_choice.txt").read_text().strip()
    ids, cnt = S.ids_of(val), S.train_counts(exp)["c3"]
    score = {m: np.mean([S.measure(S.load(q / f"a0p5_g1_{m}_seed{s}/val_pred.parquet", ids, cnt), 0.25)["Top-1"].mean() for s in S.SEEDS])
             for m, q in (("init", vroot), ("freeze", vroot), ("both", root3))}
    check(score[pick] == max(score.values()), f"w = 0.25 평균이 가장 높은 것을 고름 ({pick})")
    r = choose("--write")
    check(r.returncode != 0 and "이미 정했습니다" in r.stderr, "한 번 정하면 바꾸지 않음")
    before = {f: f.read_bytes() for f in work.glob("data/output/c2_fixed_v1/transformer/*/test_candidate_scores.parquet")}
    r = sh(test)
    if r.returncode:
        raise AssertionError(r.stdout + r.stderr)
    j = json.loads((root3 / "test/test_report.json").read_text())
    check("TEST_REPORT_DONE" in r.stdout and set(j) == {f"{n}|w={w}" for n in ("기준", pick) for w in ("1", "0.25")}, "Test: 기준과 고른 것만, w = 1 과 0.25")
    q = pd.read_parquet(root3 / f"test/{pick}_seed42.parquet")
    check(set(q.impression_id.astype(str)) <= S.ids_of(tst) and all(f.read_bytes() == b for f, b in before.items()), "Test 파일로 예측했고, 기준 예측은 그대로")
    r = sh(test)
    check(r.returncode != 0 and "이미 Test 했습니다" in r.stderr, "Test 는 한 번만")
    r = subprocess.run([sys.executable, str(HERE / "report_test.py"), "--exp", str(exp), "--base", str(bval / "base_seed{seed}.parquet")], capture_output=True, text=True)
    check(r.returncode != 0, "Test 자리에 Validation 예측을 주면 멈춤")


def main():
    global YM
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym", type=Path, default=Path.home() / "minji/yeomin_code_22028ba/Transformer")
    ap.add_argument("--only", choices=("model", "score", "train", "script"))
    a = ap.parse_args()
    YM = O.YM = a.ym.resolve()
    if not (YM / "train_transformer.py").exists():
        sys.exit(f"여민 Transformer 폴더가 아님: {YM}")
    with tempfile.TemporaryDirectory() as t:
        for name, fn in (("model", test_model), ("score", test_score), ("train", lambda: test_train(Path(t))), ("script", lambda: test_script(Path(t)))):
            if a.only in (None, name):
                fn()
    print("모두 통과")


if __name__ == "__main__":
    main()
