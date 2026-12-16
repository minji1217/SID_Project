"""가짜 데이터로 순위 로스 hard-negative 가중을 확인한다 (CPU, 몇 분). 실제 데이터 · GPU 는 쓰지 않는다.

    python experiments/hardneg_rank_v1/tests/test_hardneg_rank_offline.py --ym <여민 코드의 Transformer 폴더>

1. sim: SID 앞자리가 같은 단계 수 / 3 (c1 다름 0 · c1 만 1/3 · c1 c2 2/3 · 모두 1, 앞이 다르면 뒤가 같아도 0)
2. γ = 0 이면 여민 TransformerLoss 와 로스 · 기울기가 똑같음
3. 손계산: 점수가 모두 같을 때 로스 = log(1 + Σ wⱼ)
4. 비슷한 오답일수록 기울기가 큼, 정답 위치의 sim 은 로스에 영향 없음, 기록값(평균 w · sim 비율)
5. 잘못된 입력 (γ < 0, 라벨 오류, SID 모양)
6. γ = 0 학습이 여민 train_transformer.py 와 같은 checkpoint, γ > 0 학습 결과를 여민 predict_sid.py 가 읽음
7. run_hardneg_rank.sh 가 잘못된 설정에서 멈추는지
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent.parent
SOFT = HERE.parent / "soft_target_v1"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SOFT / "tests"))
import hardneg_rank as H  # noqa: E402
from test_soft_target_offline import make_data, make_gin, run  # noqa: E402

YM: Path = None


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  ok:", msg)


def base_loss():
    sys.path.insert(0, str(YM))
    from modules.loss import TransformerLoss
    return TransformerLoss(lambda_preference=1.0)


def sids(rows):
    return torch.tensor(rows, dtype=torch.long)


def test_sim():
    print("1. sim")
    c = sids([[[1, 5, 7], [1, 5, 9], [1, 6, 7], [2, 5, 7], [1, 5, 7]],
              [[3, 1, 1], [3, 1, 1], [4, 1, 1], [3, 2, 2], [3, 1, 2]]])
    s = H.prefix_sim(c, torch.tensor([0, 1]))
    want = torch.tensor([[1, 2 / 3, 1 / 3, 0, 1], [1, 1, 0, 1 / 3, 2 / 3]])
    check(torch.allclose(s, want), "단계별 sim: (1,5,9)→2/3 · (1,6,7)→1/3 · (2,5,7)→0 · 같은 SID→1")
    check(float(s[0, 3]) == 0.0, "c1 이 다르면 c2 · c3 가 같아도 0 (앞자리부터 연속으로만 셈)")
    c4 = torch.cat([c, torch.zeros(2, 5, 1, dtype=torch.long)], dim=2)
    check(torch.equal(H.prefix_sim(c4, torch.tensor([0, 1])), s), "넷째 자리가 있어도 앞 세 자리만 씀")


def test_gamma0():
    print("2. γ = 0 이면 기존 로스와 같음")
    g = torch.Generator().manual_seed(0)
    scores = torch.randn(6, 5, generator=g, requires_grad=True)
    labels = torch.zeros(6, 5)
    labels[torch.arange(6), torch.tensor([0, 1, 2, 3, 4, 0])] = 1
    c = torch.randint(0, 3, (6, 5, 3), generator=g)
    b = base_loss()
    lb = b(candidate_scores=scores, candidate_labels=labels).total_loss
    gb, = torch.autograd.grad(lb, scores)
    lh = H.HardNegRankLoss(b, 0.0)(scores, labels, c)
    gh, = torch.autograd.grad(lh.total_loss, scores)
    check(torch.equal(lb.detach(), lh.total_loss.detach()) and torch.equal(gb, gh), "로스 · 기울기가 비트 단위로 같음")
    check(torch.equal(lh.plain_loss, lh.preference_loss.detach()) and float(lh.mean_neg_weight) == 1.0,
          "plain = 가중 로스, 평균 w = 1")


def test_hand():
    print("3. 손계산")
    scores = torch.zeros(1, 5)
    labels = torch.tensor([[1.0, 0, 0, 0, 0]])
    c = sids([[[1, 5, 7], [1, 5, 9], [1, 6, 7], [2, 5, 7], [1, 5, 7]]])     # 오답 sim 2/3 · 1/3 · 0 · 1
    for gamma in (1.0, 2.0):
        w = [1 + gamma * x for x in (2 / 3, 1 / 3, 0, 1)]
        want = math.log(1 + sum(w))
        out = H.HardNegRankLoss(base_loss(), gamma)(scores, labels, c)
        check(abs(float(out.total_loss) - want) < 1e-6, f"γ={gamma}: 로스 {float(out.total_loss):.6f} = log(1 + {sum(w):.4f})")
        check(abs(float(out.mean_neg_weight) - sum(w) / 4) < 1e-6, f"γ={gamma}: 평균 w {sum(w) / 4:.4f}")
    check(abs(float(out.plain_loss) - math.log(5)) < 1e-6, "plain = log 5 (가중치 없는 기존 로스)")
    check(torch.allclose(out.share_sim, torch.tensor([0.25, 0.25, 0.25, 0.25])), "오답 sim 비율 0·⅓·⅔·1 = 각 1/4")


def test_grad():
    print("4. 기울기 · 정답 위치")
    scores = torch.zeros(1, 5, requires_grad=True)
    labels = torch.tensor([[1.0, 0, 0, 0, 0]])
    c = sids([[[1, 5, 7], [1, 5, 9], [1, 6, 7], [2, 5, 7], [2, 6, 8]]])
    out = H.HardNegRankLoss(base_loss(), 1.0)(scores, labels, c)
    g, = torch.autograd.grad(out.total_loss, scores)
    check(g[0, 1] > g[0, 2] > g[0, 3] and torch.isclose(g[0, 3], g[0, 4]),
          f"점수가 같으면 비슷한 오답일수록 밀어내는 힘이 큼 ({g[0, 1]:.4f} > {g[0, 2]:.4f} > {g[0, 3]:.4f} = {g[0, 4]:.4f})")
    check(g[0, 0] < 0, "정답 점수는 올리는 방향")
    s2 = torch.randn(1, 5)
    lab = torch.tensor([[0, 0, 1.0, 0, 0]])
    far = sids([[[1, 1, 1], [2, 2, 2], [9, 9, 9], [3, 3, 3], [4, 4, 4]]])    # 정답과 c1 이 같은 오답 없음
    out = H.HardNegRankLoss(base_loss(), 1.5)(s2, lab, far)
    check(torch.isclose(out.total_loss, out.plain_loss) and float(out.mean_neg_weight) == 1.0,
          "정답과 닮은 오답이 없으면 γ 가 커도 기존 로스와 같음 (정답 자신의 sim 1 은 가중치에 안 들어감)")
    near = far.clone()
    near[0, 0] = torch.tensor([9, 9, 1])                                    # 오답 하나를 정답과 c1 c2 같게
    out2 = H.HardNegRankLoss(base_loss(), 1.5)(s2, lab, near)
    check(bool(out2.total_loss > out.total_loss), "닮은 오답이 생기면 로스가 커짐")


def test_bad():
    print("5. 잘못된 입력")
    for bad in (-0.1, float("nan")):
        try:
            H.HardNegRankLoss(base_loss(), bad)
            check(False, f"γ={bad} 를 받으면 안 됨")
        except ValueError:
            check(True, f"γ={bad} 이면 멈춤")
    scores = torch.zeros(1, 5)
    c = sids([[[1, 1, 1]] * 5])
    try:
        H.HardNegRankLoss(base_loss(), 1.0)(scores, torch.tensor([[1.0, 1, 0, 0, 0]]), c)
        check(False, "정답 2개를 받으면 안 됨")
    except ValueError:
        check(True, "정답이 2개면 멈춤 (여민 로스 점검 그대로)")
    try:
        H.prefix_sim(torch.zeros(1, 5, 2, dtype=torch.long), torch.tensor([0]))
        check(False, "SID 2자리를 받으면 안 됨")
    except ValueError:
        check(True, "SID 가 세 자리보다 짧으면 멈춤")


def test_pipeline(root: Path):
    print("6. 학습 (가짜 데이터)")
    rng = np.random.default_rng(7)
    exp = make_data(root / "d", rng)
    sid = exp / "post_rqvae/article_semantic_ids.parquet"
    g_base, g0 = root / "base.gin", root / "g0.gin"
    make_gin(g_base, exp, root / "out_base")
    make_gin(g0, exp, root / "out_g0")
    run([sys.executable, "train_transformer.py", "--config", g_base, "--sid-path", sid], cwd=YM)
    r = run([sys.executable, HERE / "train_hardneg.py", "--ym", YM, "--config", g0, "--sid-path", sid, "--gamma", 0], cwd=YM)
    for name in ("checkpoint_best.pt", "checkpoint_final.pt"):
        a = torch.load(root / "out_base" / name, weights_only=False)
        b = torch.load(root / "out_g0" / name, weights_only=False)
        same = all(torch.equal(a["model_state_dict"][k], b["model_state_dict"][k]) for k in a["model_state_dict"])
        check(same and a["epoch"] == b["epoch"] and a["validation_top1_accuracy"] == b["validation_top1_accuracy"],
              f"γ=0 {name}: 파라미터 · epoch {a['epoch']} · Validation Top-1 {a['validation_top1_accuracy']:.4f} 모두 여민 학습과 같음")
    check("HardNeg | γ=0.0" in r.stdout, "로그에 가중 정보 출력")
    check(not list((root / "out_g0").glob("checkpoint_epoch_*.pt")), "기본: epoch 마다 checkpoint 저장 안 함")

    g1 = root / "g1.gin"
    make_gin(g1, exp, root / "out_g1")
    r = run([sys.executable, HERE / "train_hardneg.py", "--ym", YM, "--config", g1, "--sid-path", sid, "--gamma", 2], cwd=YM)
    hist = json.loads((root / "out_g1/epoch_history.json").read_text())
    cfg = json.loads((root / "out_g1/hardneg_config.json").read_text())
    check(len(hist) == 3 and cfg["gamma"] == 2.0 and all(h["train_mean_neg_weight"] > 1 for h in hist)
          and all(abs(sum(h["val_neg_sim_share"]) - 1) < 1e-4 for h in hist),
          f"γ=2: epoch 기록 3개, 평균 w > 1 ({hist[0]['train_mean_neg_weight']:.3f}), sim 비율 합 1")
    a = torch.load(root / "out_base/checkpoint_final.pt", weights_only=False)
    b = torch.load(root / "out_g1/checkpoint_final.pt", weights_only=False)
    check(any(not torch.equal(a["model_state_dict"][k], b["model_state_dict"][k]) for k in a["model_state_dict"]),
          "γ=2 는 γ=0 과 다른 모델이 나옴")
    pred = root / "pred.parquet"
    run([sys.executable, "predict_sid.py", "--config", g1, "--checkpoint", root / "out_g1/checkpoint_best.pt",
         "--test_path", exp / "split/test_sequences_1pos4neg.parquet", "--output_path", pred], cwd=YM)
    check(pred.exists(), "γ=2 checkpoint 를 여민 predict_sid.py 가 그대로 읽음")
    r = run([sys.executable, HERE / "train_hardneg.py", "--ym", YM, "--config", g1, "--sid-path", sid, "--gamma", -1],
            cwd=YM, ok=False)
    check(r.returncode != 0, "--gamma 음수면 멈춤")


def test_script(root: Path):
    print("7. run_hardneg_rank.sh")
    sh = HERE / "run_hardneg_rank.sh"
    work = root / "w"
    work.mkdir()
    env = {**os.environ, "YM_DIR": str(root / "no_ym")}

    def go(**kw):
        return subprocess.run(["bash", str(sh)], cwd=work, env={**env, **{k: str(v) for k, v in kw.items()}},
                              capture_output=True, text=True)
    r = go(PHASE="test", GAMMA=1)
    check(r.returncode != 0 and "select 만" in r.stderr, "PHASE=test 는 막힘")
    r = go(PHASE="select")
    check(r.returncode != 0 and "GAMMA" in r.stderr, "GAMMA 가 없으면 멈춤")
    for bad in (-1, "abc"):
        r = go(PHASE="select", GAMMA=bad)
        check(r.returncode != 0 and "0 이상" in r.stderr, f"GAMMA={bad} 이면 멈춤")
    r = go(PHASE="select", GAMMA=1, ROOT=str(work / "data/output/soft_target_v1"))
    check(r.returncode != 0 and "기존 결과 폴더" in r.stderr, "ROOT 가 기존 soft_target_v1 결과 폴더면 멈춤")
    r = go(PHASE="select", GAMMA=1)
    check(r.returncode != 0 and "없음:" in r.stderr and not (work / "data/output/hardneg_rank_v1").exists(),
          "데이터가 없으면 멈추고 결과 폴더를 만들지 않음")


def main():
    global YM
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym", type=Path, default=Path.home() / "minji/yeomin_code_22028ba/Transformer")
    YM = ap.parse_args().ym.resolve()
    if not (YM / "train_transformer.py").exists():
        sys.exit(f"여민 Transformer 폴더가 아님: {YM}")
    test_sim()
    test_gamma0()
    test_hand()
    test_grad()
    test_bad()
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        test_pipeline(root)
        test_script(root)
    print("모두 통과")


if __name__ == "__main__":
    main()
