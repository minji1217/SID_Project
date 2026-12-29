"""가짜 데이터로 M4 (최고 오답과의 간격 벌점) 를 확인한다 (CPU). 실제 데이터 · GPU 는 쓰지 않는다.

    python experiments/m4_margin_v1/tests/test_margin_offline.py --ym <여민 코드의 Transformer 폴더> [--only loss|train|script]

loss    손계산 · 최고 오답 고르기 · 기울기 방향 · μ = 0 이면 기존 로스와 같음 · 잘못된 입력 · measure_gap.py
train   μ = 0 학습이 여민 train_transformer.py 와 같은 checkpoint, μ > 0 은 다른 모델이고 기록값이 맞음
script  run_margin.sh 의 안전장치, 그리고 학습 → Validation 예측까지 끝까지 실행
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "soft_target_v1/tests"))
import margin_loss as M  # noqa: E402
from test_soft_target_offline import check, make_data, make_gin, run  # noqa: E402

YM: Path = None


def base_loss():
    sys.path.insert(0, str(YM))
    from modules.loss import TransformerLoss
    return TransformerLoss(lambda_preference=1.0)


def onehot(pos, n=5):
    return torch.nn.functional.one_hot(torch.tensor(pos), n).float()


def test_loss():
    print("1. 손계산")
    s = torch.tensor([[-2.0, -4.0, -2.5, -5.0, -6.0],      # 정답 0번, 최고 오답 2번: g = 0.5
                      [-1.0, -3.0, -4.0, -5.0, -3.5],      # 정답 1번, 최고 오답 0번: g = -2
                      [-7.0, -8.0, -9.0, -6.0, -1.0]])     # 정답 4번, 최고 오답 3번: g = 5
    y = onehot([0, 1, 4])
    check(torch.allclose(M.score_gap(s, torch.tensor([0, 1, 4])), torch.tensor([0.5, -2.0, 5.0])), "g = 0.5 · −2 · 5")
    o = M.MarginRankLoss(base_loss(), 0.3, 1.0)(s, y)
    check(abs(float(o.penalty) - (0.5 + 3.0 + 0.0) / 3) < 1e-6, "m = 1 벌점 = (0.5 + 3 + 0) / 3")
    check(abs(float(o.total_loss) - float(o.preference_loss) - 0.3 * 3.5 / 3) < 1e-6, "total = L_rank + μ · 벌점")
    check(abs(float(o.active_share) - 2 / 3) < 1e-6 and abs(float(o.mean_gap) - 3.5 / 3) < 1e-6, "걸린 줄 2/3 · 평균 간격")

    print("2. 벌점의 기울기")
    s2 = s.clone().requires_grad_()
    g = torch.autograd.grad(torch.relu(1.0 - M.score_gap(s2, torch.tensor([0, 1, 4]))).sum(), s2)[0]
    want = torch.tensor([[-1.0, 0, 1, 0, 0], [1.0, -1, 0, 0, 0], [0.0, 0, 0, 0, 0]])
    check(torch.equal(g, want), "정답은 올리고 최고 오답만 내림 · 나머지 오답 0 · 충분히 앞선 줄 0")

    print("3. μ = 0")
    gen = torch.Generator().manual_seed(0)
    s3, y3 = torch.randn(6, 5, generator=gen, requires_grad=True), onehot([0, 1, 2, 3, 4, 0])
    b = base_loss()
    lb, lm = b(candidate_scores=s3, candidate_labels=y3).total_loss, M.MarginRankLoss(b, 0.0, 1.0)(s3, y3).total_loss
    check(torch.equal(lb, lm) and torch.equal(*(torch.autograd.grad(x, s3)[0] for x in (lb, lm))), "로스 · 기울기가 기존과 비트 단위로 같음")

    print("4. 잘못된 입력")
    for mu, m in ((-0.1, 1), (float("nan"), 1), (1, -1), (1, float("inf"))):
        try:
            M.MarginRankLoss(b, mu, m)
        except ValueError:
            check(True, f"μ={mu} m={m} 이면 멈춤")
        else:
            check(False, f"μ={mu} m={m} 를 받으면 안 됨")
    try:
        M.MarginRankLoss(b, 1.0, 1.0)(s, torch.ones(3, 5))
    except ValueError:
        check(True, "정답이 1개가 아니면 멈춤 (여민 점검 그대로)")
    else:
        check(False, "정답 여러 개를 받으면 안 됨")

    print("5. measure_gap.py")
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "p.parquet"
        pd.DataFrame({"sample_index": np.repeat(np.arange(3), 5), "label": y.numpy().ravel(),
                      "candidate_score": s.numpy().ravel().astype(float),
                      "is_top1": (s == s.max(1, keepdim=True).values).numpy().ravel()}).sample(frac=1, random_state=1).to_parquet(p)
        out = run([sys.executable, HERE / "measure_gap.py", "--pred", f"x={p}", "--margins", "0,1"]).stdout
        rows = {l.split()[0]: l.split()[1:] for l in out.splitlines() if l.strip()[:2] in ("0 ", "1 ")}
        check("Top-1 66.67%" in out and rows["0"][0] == "33.33%" and rows["1"] == ["66.67%", "33.33%", "1.1667"],
              "Top-1 · 걸린 줄 비율 · 평균 벌점이 손계산과 같음 (행 순서가 섞여도)")


def same_state(a, b):
    return all(torch.equal(a["model_state_dict"][k], b["model_state_dict"][k]) for k in a["model_state_dict"])


def test_train(root: Path):
    print("6. 학습 (가짜 데이터)")
    exp = make_data(root / "d", np.random.default_rng(7))
    sid = exp / "post_rqvae/article_semantic_ids.parquet"
    for n in ("base", "mu0", "mu1"):
        make_gin(root / f"{n}.gin", exp, root / f"out_{n}")
    run([sys.executable, "train_transformer.py", "--config", root / "base.gin", "--sid-path", sid], cwd=YM)

    def tr(n, mu, ok=True):
        return run([sys.executable, HERE / "train_margin.py", "--ym", YM, "--config", root / f"{n}.gin", "--sid-path", sid,
                    "--mu", mu, "--margin", 1], cwd=YM, ok=ok)
    r = tr("mu0", 0)
    tr("mu1", 1)
    ld = lambda n, f: torch.load(root / f"out_{n}" / f, weights_only=False)   # noqa: E731
    for f in ("checkpoint_best.pt", "checkpoint_final.pt"):
        a, b = ld("base", f), ld("mu0", f)
        check(same_state(a, b) and a["epoch"] == b["epoch"] and a["validation_top1_accuracy"] == b["validation_top1_accuracy"],
              f"μ=0 {f}: 파라미터 · epoch · Validation Top-1 이 여민 학습과 같음")
    check("Margin | μ=0.0 m=1.0" in r.stdout, "로그에 간격 정보 출력")
    check(not same_state(ld("base", "checkpoint_final.pt"), ld("mu1", "checkpoint_final.pt")), "μ=1 은 다른 모델")
    h = json.loads((root / "out_mu1/epoch_history.json").read_text())
    check(len(h) == 3 and all(abs(e[f"{s}_loss_with_penalty"] - e[f"{s}_preference_loss"] - e[f"{s}_penalty"]) < 1e-9
                              and 0 < e[f"{s}_active_share"] <= 1 for e in h for s in ("train", "val")), "μ=1 epoch 기록 3개가 맞음")
    check(tr("mu1", -1, ok=False).returncode != 0, "--mu 음수면 멈춤")


def test_script(root: Path):
    print("7. run_margin.sh")
    work, repo = root / "w", YM.parent
    work.mkdir()

    def go(**kw):
        return subprocess.run(["bash", str(HERE / "run_margin.sh")], cwd=work, capture_output=True, text=True,
                              env={**os.environ, "YM_DIR": str(repo), "PYTHON": sys.executable, "ALLOW_CPU": "1",
                                   **{k: str(v) for k, v in kw.items()}})
    ok = dict(PHASE="select", MU=0.5, MARGIN=1)
    for kw, msg in ((dict(ok, PHASE="test"), "test 는 막아 둠"), (dict(PHASE="select", MARGIN=1), "MU"),
                    (dict(PHASE="select", MU=1), "MARGIN"), (dict(ok, MU=-1), "0 이상"), (dict(ok, MARGIN="abc"), "0 이상"),
                    (dict(ok, ROOT=work / "data/output/hardneg_rank_v1"), "기존 결과 폴더"), (ok, "없음:")):
        r = go(**kw)
        check(r.returncode != 0 and msg in r.stderr, f"멈춤: {msg}")
    check(not (work / "data").exists(), "멈추면 결과 폴더를 만들지 않음")

    src = make_data(root / "d2", np.random.default_rng(3))
    exp = work / "data/output/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42"
    exp.parent.mkdir(parents=True)
    src.rename(exp)
    (exp / "compare_candidates.txt").write_text("CANDIDATES_CHECK_PASSED\n")
    bdir = work / "data/output/c2_fixed_v1/transformer/a0p5_g1_seed42"
    bdir.mkdir(parents=True)
    make_gin(bdir / "transformer.gin", exp, bdir, epochs=1)
    before = (bdir / "transformer.gin").read_bytes()
    r = go(**ok)
    out = work / "data/output/m4_margin_v1/a0p5_g1_mu0.5_m1_seed42"
    check(r.returncode == 0, "끝까지 실행" if r.returncode == 0 else r.stdout + r.stderr)
    s = json.loads((out / "val_summary.json").read_text())
    d = pd.read_parquet(out / "val_pred.parquet")
    top1 = d.loc[d.label == 1, "is_top1"].mean()
    check(s["mu"] == 0.5 and s["margin"] == 1.0 and abs(top1 - s["validation_top1"]) < 1e-9, "예측으로 다시 센 Top-1 = 학습 때 Top-1")
    check((bdir / "transformer.gin").read_bytes() == before and [p.name for p in bdir.iterdir()] == ["transformer.gin"], "기준 실험 폴더는 그대로")
    r = go(**ok)
    check(r.returncode != 0 and "이미 있습니다" in r.stderr, "같은 설정을 다시 돌리면 덮어쓰지 않고 멈춤")
    r = go(**dict(ok, PHASE="valpred"))
    check(r.returncode != 0 and "이미 있습니다" in r.stderr, "예측이 있으면 valpred 도 멈춤")
    (out / "val_pred.parquet").rename(out / "moved.parquet")
    r = go(**dict(ok, PHASE="valpred"))
    check(r.returncode == 0 and pd.read_parquet(out / "val_pred.parquet").equals(d), "PHASE=valpred 로 예측만 다시 만들면 같은 값")


def main():
    global YM
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym", type=Path, default=Path.home() / "minji/yeomin_code_22028ba/Transformer")
    ap.add_argument("--only", choices=("loss", "train", "script"))
    a = ap.parse_args()
    YM = a.ym.resolve()
    if not (YM / "train_transformer.py").exists():
        sys.exit(f"여민 Transformer 폴더가 아님: {YM}")
    with tempfile.TemporaryDirectory() as t:
        if a.only in (None, "loss"):
            test_loss()
        if a.only in (None, "train"):
            test_train(Path(t))
        if a.only in (None, "script"):
            test_script(Path(t))
    print("모두 통과")


if __name__ == "__main__":
    main()
