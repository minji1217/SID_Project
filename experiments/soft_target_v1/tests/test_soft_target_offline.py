"""가짜 데이터로 소프트 타깃 보조 로스를 확인한다 (CPU, 몇 분).

    python experiments/soft_target_v1/tests/test_soft_target_offline.py --ym <여민 코드의 Transformer 폴더>

1. q 계산이 문서(PMD_RMD v6) 손계산 예시와 같은지 (C2 스포츠 4~8 · C3 7~11 · C2 1개 카테고리 one-hot)
2. 보조 CE 가 문서 예시 값과 같은지 (L_rank 0.902868, CE₂ 0.977565, CE₃ 0.800856, CE₁ 0.510826, 합 1.131792)
3. 전체 logits 를 받아 두는 방식이 원래 후보 점수를 바꾸지 않는지
4. λ = 0 이면 여민 train_transformer.py 와 같은 checkpoint 가 나오는지 (학습 루프 복사가 정확한지)
5. λ > 0 학습 결과를 여민 predict_sid.py 가 그대로 읽는지
6. 사전 계산 CLI: 정상 입력 · 잘못된 입력에서 멈추는지
7. ε = 0 (대조 실험): q 가 단위행렬, 보조 CE 가 보통 CE 와 같음
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import soft_target as S  # noqa: E402

YM: Path = None   # main 에서 정함


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  ok:", msg)


def close(a, b, tol=1e-6):
    return abs(float(a) - float(b)) < tol


# ---------------------------------------------------------------- 1. q 계산
DOC_Q = [0.9, 0.061304, 0.028958, 0.008297, 0.001442]


def toy_c2():
    # 스포츠(C1=1): 문서의 C2 4~8 → 여기 번호 0~4, (0,0)~(4,0). 경제(C1=2): 5~7, (0,0)(2,0)(4,0). 정치(C1=3): 8 하나뿐
    centers = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [0, 0], [2, 0], [4, 0], [9, 9]], float)
    return centers, np.array([1, 1, 1, 1, 1, 2, 2, 2, 3])


def test_q():
    print("1. q 계산 (문서 손계산과 비교)")
    centers, c2c1 = toy_c2()
    q2, m2 = S.build_q_c2(centers, c2c1, 0.1)
    check(close(m2["tau_by_c1"][1], 4) and close(m2["tau_by_c1"][2], 4), "τ 스포츠 = 4, 경제 = 4 (상삼각 쌍 거리 중앙값)")
    check(all(close(a, b) for a, b in zip(q2[0, :5], DOC_Q)), f"q₂(정답 4번) = {np.round(q2[0, :5], 6).tolist()}")
    check(not q2[0, 5:].any(), "다른 카테고리 C2 는 0")
    check(q2[8, 8] == 1.0 and q2[8].sum() == 1.0 and m2["singleton_c1"] == [3], "C2 1개뿐인 카테고리는 one-hot (1.0)")
    S.check_q(q2, 0.1, c2c1)
    check(True, "q₂ 행 합 1 · 대각 · 다른 카테고리 0 점검 통과")
    cb = np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], float)
    q3, m3 = S.build_q_c3(cb, 0.1)
    check(close(m3["tau"], 8), "τ₃ = 8")
    check(all(close(a, b) for a, b in zip(q3[0], DOC_Q)), f"q₃(정답 7번) = {np.round(q3[0], 6).tolist()}")
    S.check_q(q3, 0.1)
    # 거리 · τ 를 같은 비율로 키우면 q 그대로
    q3b, _ = S.build_q_c3(cb * 3, 0.1)
    check(np.allclose(q3, q3b), "거리와 τ 가 같은 비율로 커지면 q 는 같음")
    # ε = 0 (대조 실험): q₂ · q₃ 가 정확히 단위행렬 (one-hot)
    q2z, _ = S.build_q_c2(centers, c2c1, 0.0)
    q3z, _ = S.build_q_c3(cb, 0.0)
    S.check_q(q2z, 0.0, c2c1)
    S.check_q(q3z, 0.0)
    check(np.array_equal(q2z, np.eye(9)) and np.array_equal(q3z, np.eye(5)), "ε = 0 이면 q₂ · q₃ = 단위행렬 (one-hot)")
    # 멈춰야 하는 경우
    for name, fn in [("τ = 0 (같은 카테고리 중심이 모두 같음)",
                      lambda: S.build_q_c2(np.zeros((3, 2)), np.array([1, 1, 1]), 0.1)),
                     ("C1 이 <UNK> 인 C2", lambda: S.build_q_c2(centers, np.array([0, 1, 1, 1, 1, 2, 2, 2, 3]), 0.1)),
                     ("행 합이 1 아님", lambda: S.check_q(q3 * 1.01, 0.1))]:
        try:
            fn()
            raise AssertionError(f"멈추지 않음: {name}")
        except ValueError:
            check(True, f"멈춤: {name}")


# ---------------------------------------------------------------- 2. 보조 CE
def test_ce():
    print("2. 보조 CE (문서 예시 값과 비교)")
    sys.path.insert(0, str(YM))
    from modules.loss import TransformerLoss
    from modules.model import TransformerModelOutput

    centers, c2c1 = toy_c2()
    q2, _ = S.build_q_c2(centers, c2c1, 0.1)
    cb = np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], float)
    q3, _ = S.build_q_c3(cb, 0.1)
    # 후보 5개: 정답 A 는 2번째 자리 (자리를 섞어도 라벨로 찾는지 확인)
    probs = [0.081, 0.12, 0.05, 0.027, 0.018]             # B, A, C, D, E 의 확률 곱
    scores = torch.log(torch.tensor([probs], dtype=torch.float64)).float()
    labels = torch.tensor([[0, 1, 0, 0, 0]], dtype=torch.float32)
    sids = torch.tensor([[[1, 1, 2], [1, 0, 0], [2, 5, 1], [3, 8, 3], [1, 2, 2]]])
    # 정답 후보 A 의 전체 분포 (문서 표). 다른 후보 줄은 아무 값
    p1 = [0.02, 0.6, 0.25, 0.13]                          # C1 0~3, 정답 1
    p2 = [0.4, 0.3, 0.15, 0.1, 0.03, 0.01, 0.005, 0.003, 0.002]   # 다른 C1 합 0.02
    p3 = [0.5, 0.2, 0.15, 0.1, 0.05]
    def lg(p):
        t = torch.log(torch.tensor(p, dtype=torch.float64)).float()
        return torch.stack([torch.randn_like(t), t, torch.randn_like(t), torch.randn_like(t), torch.randn_like(t)])
    logits = TransformerModelOutput(c1_logits=lg(p1), c2_logits=lg(p2), c3_logits=lg(p3))
    loss = S.SoftTargetLoss(TransformerLoss(lambda_preference=1.0), q2, q3, lam=0.1)
    out = loss(candidate_scores=scores, candidate_labels=labels, candidate_sids=sids, logits=logits)
    check(close(out.preference_loss, 0.902868), f"L_rank = {out.preference_loss.item():.6f} (문서 0.902868)")
    check(close(out.aux_c2, 0.977565, 2e-6), f"CE₂ = {out.aux_c2.item():.6f} (문서 0.977565)")
    check(close(out.aux_c3, 0.800856, 2e-6), f"CE₃ = {out.aux_c3.item():.6f} (문서 0.800856)")
    check(close(out.aux_c1, 0.510826), f"CE₁ = {out.aux_c1.item():.6f} (문서 0.510826, one-hot)")
    check(close(out.total_loss, 1.131792, 2e-6), f"최종 Loss = {out.total_loss.item():.6f} (문서 1.131792)")
    loss0 = S.SoftTargetLoss(TransformerLoss(lambda_preference=1.0), q2, q3, lam=0.0)
    out0 = loss0(candidate_scores=scores, candidate_labels=labels, candidate_sids=sids, logits=logits)
    check(out0.total_loss.item() == out0.preference_loss.item(), "λ = 0 이면 최종 Loss = 랭킹 로스")
    lossz = S.SoftTargetLoss(TransformerLoss(lambda_preference=1.0), np.eye(9), np.eye(5), lam=0.1)
    outz = lossz(candidate_scores=scores, candidate_labels=labels, candidate_sids=sids, logits=logits)
    ce = torch.nn.functional.cross_entropy
    check(close(outz.aux_c2, ce(logits.c2_logits[1:2], torch.tensor([0]))) and
          close(outz.aux_c3, ce(logits.c3_logits[1:2], torch.tensor([0]))) and close(outz.aux_c1, out.aux_c1),
          f"ε = 0 이면 CE₂ · CE₃ = 보통 CE (-log p(정답) = {-math.log(0.4):.6f} · {-math.log(0.5):.6f})")


# ---------------------------------------------------------------- 가짜 데이터
V = {"c1": 4, "c2": 9, "c3": 5, "c4": 3}
C2C1 = toy_c2()[1]


def make_data(root: Path, rng: np.random.Generator, bad_unk=False):
    # (c1, c2, c3) 가 겹치지 않는 기사 (후보 5개는 서로 다른 (c1, c2, c3) 여야 함)
    uniq = {(int(c2), int(c3)): int(c4) for c2, c3, c4 in
            zip(rng.integers(0, V["c2"], 200), rng.integers(0, V["c3"], 200), rng.integers(0, V["c4"], 200))}
    arts = sorted((int(C2C1[c2]), c2, c3, c4) for (c2, c3), c4 in uniq.items())
    sid = pd.DataFrame(arts, columns=["c1", "c2", "c3", "c4"])
    sid.insert(0, "article_id", np.arange(len(sid)))
    # <UNK> 새 기사 하나 (C1 0, C2 는 아무 번호): C2 → C1 대응에서 빠져야 함
    sid.loc[len(sid)] = [len(sid), 0, 3, 1, 0]

    def rows(n, split):
        recs = []
        for i in range(n):
            h = rng.choice(len(arts), size=int(rng.integers(1, 6)), replace=False)
            c = rng.choice(len(arts), size=5, replace=False)
            lab = [0.0] * 5
            lab[int(rng.integers(0, 5))] = 1.0
            recs.append({"impression_id": f"{split}{i}", "user_id": int(i % 7), "impression_time": int(i),
                         **{f"history_{lv}": [arts[j][k] for j in h] for k, lv in enumerate(("c1", "c2", "c3", "c4"))},
                         **{f"candidate_{lv}": [arts[j][k] for j in c] for k, lv in enumerate(("c1", "c2", "c3"))},
                         "candidate_labels": lab, "candidate_article_ids": [int(j) for j in c]})
        if bad_unk:
            p = recs[0]["candidate_labels"].index(1.0)
            recs[0]["candidate_c1"][p] = 0
        return pd.DataFrame(recs)

    exp = root / "exp"
    (exp / "post_rqvae").mkdir(parents=True)
    (exp / "candidate_1pos4neg_shuffled").mkdir()
    (exp / "split").mkdir()
    sid.to_parquet(exp / "post_rqvae/article_semantic_ids.parquet", index=False)
    rows(96, "tr").to_parquet(exp / "candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet", index=False)
    rows(40, "va").to_parquet(exp / "split/validation_sequences_1pos4neg_half.parquet", index=False)
    rows(40, "te").to_parquet(exp / "split/test_sequences_1pos4neg.parquet", index=False)
    return exp


def make_rq(path: Path, rng: np.random.Generator, variant="v"):
    cfg = {"model": "c2_fixed_center_v1", "c2_variant": variant, "c2_codebook_size": V["c2"],
           "c3_codebook_size": V["c3"], "embed_dim": 4}
    sd = {"quantizer_3.embedding.weight": torch.tensor(rng.normal(size=(V["c3"], 4)), dtype=torch.float32),
          "c2_centers": torch.tensor(rng.normal(size=(V["c2"], 6)), dtype=torch.float32)}
    torch.save({"model_config": cfg, "model": sd, "epoch": 3}, path)


def make_gin(path: Path, exp: Path, save: Path, epochs=3):
    path.write_text(f"""
NewsSequenceDataset.max_history_length = 50
NewsSequenceDataset.drop_empty_history = True
NewsSequenceDataset.validate_data = True
NewsEncoderDecoderTransformer.d_model = 16
NewsEncoderDecoderTransformer.num_heads = 2
NewsEncoderDecoderTransformer.d_ff = 32
NewsEncoderDecoderTransformer.num_layers = 1
NewsEncoderDecoderTransformer.dropout_rate = 0.0
NewsEncoderDecoderTransformer.use_sep = False
TransformerLoss.lambda_preference = 1.0
train.train_path = "{exp}/candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet"
train.validation_path = "{exp}/split/validation_sequences_1pos4neg_half.parquet"
train.save_dir = "{save}"
train.batch_size = 16
train.num_epochs = {epochs}
train.learning_rate = 0.003
train.weight_decay = 0.0
train.gradient_clip_norm = 1.0
train.num_workers = 0
train.seed = 42
train.early_stopping_patience = 5
""", encoding="utf-8")


def run(cmd, cwd=None, ok=True):
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True)
    if ok and r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise AssertionError(f"실패: {' '.join(map(str, cmd))}")
    return r


# ---------------------------------------------------------------- 3. 전체 logits 받기
def test_capture(root: Path):
    print("3. 전체 logits 를 받아 두어도 후보 점수가 그대로인지")
    import gin
    sys.path.insert(0, str(YM))
    from modules.model import NewsEncoderDecoderTransformer
    gin.clear_config()
    for k, v in {"d_model": 16, "num_heads": 2, "d_ff": 32, "num_layers": 1, "dropout_rate": 0.0, "use_sep": False,
                 **{f"{lv}_vocab_size": n for lv, n in V.items()}}.items():
        gin.bind_parameter(f"NewsEncoderDecoderTransformer.{k}", v)
    torch.manual_seed(0)
    m1 = NewsEncoderDecoderTransformer().eval()
    m2 = NewsEncoderDecoderTransformer().eval()
    m2.load_state_dict(m1.state_dict())
    cap = S.FullLogitCapture(m2)
    hist = torch.tensor([[[1, 0, 2, 1], [2, 5, 1, 0], [0, 0, 0, 0]]] * 2)
    mask = torch.tensor([[True, True, False]] * 2)
    cand = torch.tensor([[[1, 0, 0], [1, 1, 2], [2, 5, 1], [3, 8, 3], [1, 2, 2]],
                         [[2, 6, 4], [1, 3, 0], [2, 5, 1], [3, 8, 3], [1, 2, 2]]])
    with torch.no_grad():
        o1 = m1(history_sids=hist, history_mask=mask, candidate_sids=cand)
        o2 = m2(history_sids=hist, history_mask=mask, candidate_sids=cand)
        full = cap.pop()
    check(torch.equal(o1.candidate_scores, o2.candidate_scores), "후보 점수 완전히 같음")
    lp3 = torch.log_softmax(full.c3_logits, -1).reshape(2, 5, -1).gather(2, cand[:, :, 2:3]).squeeze(2)
    check(torch.allclose(lp3, o2.c3_log_probs), "받아 둔 전체 분포에서 꺼낸 c3 log p = 원래 c3_log_probs")
    check(set(m1.state_dict()) == set(m2.state_dict()), "파라미터 이름 그대로 (checkpoint 호환)")
    gin.clear_config()


# ---------------------------------------------------------------- 4 · 5 · 6. 학습 · 예측 · 사전 계산
def test_pipeline(root: Path):
    print("6. 사전 계산 CLI")
    rng = np.random.default_rng(7)
    exp = make_data(root / "d", rng)
    rq = root / "rq.pt"
    make_rq(rq, rng)
    pre = HERE / "precompute_soft_targets.py"
    qdir = root / "q"
    r = run([sys.executable, pre, "--rq", rq, "--exp", exp, "--variant", "v", "--eps", 0.1, "--out", qdir])
    meta = json.loads((qdir / "meta.json").read_text())
    check(meta["c2"]["singleton_c1"] == [3] and meta["c2"]["c2_count_by_c1"] == {"1": 5, "2": 3, "3": 1},
          "C2 → C1 대응 (<UNK> 기사 제외), 1개뿐인 카테고리 [3]")
    check(meta["train_positive_check"]["pos_c1_c2_band_mismatch"] == 0 and meta["train_positive_check"]["pos_c1_unk"] == 0,
          f"Train 정답 점검 통과 (1개뿐인 카테고리가 정답인 행 {meta['train_positive_check']['pos_in_singleton_c1']})")
    q2, q3 = np.load(qdir / "q_c2.npy"), np.load(qdir / "q_c3.npy")
    check(q2.shape == (9, 9) and q3.shape == (5, 5) and np.allclose(q2.sum(1), 1) and np.allclose(q3.sum(1), 1),
          "q 표 모양 · 행 합")
    run([sys.executable, pre, "--rq", rq, "--exp", exp, "--variant", "v", "--eps", 0, "--out", root / "q0"])
    check(np.array_equal(np.load(root / "q0/q_c2.npy"), np.eye(9)) and np.array_equal(np.load(root / "q0/q_c3.npy"), np.eye(5))
          and json.loads((root / "q0/meta.json").read_text())["eps"] == 0.0, "--eps 0 허용: q 표가 단위행렬")
    for bad in (-0.1, 1.0):
        r = run([sys.executable, pre, "--rq", rq, "--exp", exp, "--variant", "v", "--eps", bad, "--out", root / "q_e"], ok=False)
        check(r.returncode != 0 and not (root / "q_e").exists(), f"--eps {bad} 이면 멈춤")
    r = run([sys.executable, pre, "--rq", rq, "--exp", exp, "--variant", "v", "--out", qdir], ok=False)
    check(r.returncode != 0 and "이미 있음" in r.stderr, "--out 이 이미 있으면 멈춤")
    r = run([sys.executable, pre, "--rq", rq, "--exp", exp, "--variant", "other", "--out", root / "q_x"], ok=False)
    check(r.returncode != 0, "C2 변형 이름이 다르면 멈춤")
    exp_bad = make_data(root / "bad", np.random.default_rng(7), bad_unk=True)
    r = run([sys.executable, pre, "--rq", rq, "--exp", exp_bad, "--variant", "v", "--out", root / "q_bad"], ok=False)
    check(r.returncode != 0 and not (root / "q_bad").exists(), "Train 정답 C1 이 <UNK> 이면 멈추고 아무것도 쓰지 않음")

    print("4. λ = 0 이면 여민 학습과 같은 checkpoint")
    sid = exp / "post_rqvae/article_semantic_ids.parquet"
    g_base, g_soft = root / "base.gin", root / "soft.gin"
    make_gin(g_base, exp, root / "out_base")
    make_gin(g_soft, exp, root / "out_l0")
    run([sys.executable, "train_transformer.py", "--config", g_base, "--sid-path", sid], cwd=YM)
    r = run([sys.executable, HERE / "train_soft.py", "--ym", YM, "--config", g_soft, "--sid-path", sid,
             "--soft-dir", qdir, "--lam", 0], cwd=YM)
    for name in ("checkpoint_best.pt", "checkpoint_final.pt"):
        a = torch.load(root / "out_base" / name, weights_only=False)
        b = torch.load(root / "out_l0" / name, weights_only=False)
        same = all(torch.equal(a["model_state_dict"][k], b["model_state_dict"][k]) for k in a["model_state_dict"])
        check(same and a["epoch"] == b["epoch"] and a["validation_top1_accuracy"] == b["validation_top1_accuracy"],
              f"{name}: 파라미터 · epoch {a['epoch']} · Validation Top-1 {a['validation_top1_accuracy']:.4f} 모두 같음")
    check("Soft aux | λ=0.0" in r.stdout, "로그에 보조 로스 값 출력")
    check(not list((root / "out_l0").glob("checkpoint_epoch_*.pt")) and len(list((root / "out_base").glob("checkpoint_epoch_*.pt"))) == 3,
          "기본: epoch 마다 checkpoint 를 저장하지 않음 (best · final 만)")
    g_keep = root / "soft_keep.gin"
    make_gin(g_keep, exp, root / "out_l0k")
    run([sys.executable, HERE / "train_soft.py", "--ym", YM, "--config", g_keep, "--sid-path", sid,
         "--soft-dir", qdir, "--lam", 0, "--keep-epoch-ckpt"], cwd=YM)
    same = True
    for ep in (1, 2, 3):
        a = torch.load(root / f"out_base/checkpoint_epoch_{ep}.pt", weights_only=False)["model_state_dict"]
        b = torch.load(root / f"out_l0k/checkpoint_epoch_{ep}.pt", weights_only=False)["model_state_dict"]
        same &= all(torch.equal(a[k], b[k]) for k in a)
    b = torch.load(root / "out_l0k/checkpoint_best.pt", weights_only=False)["model_state_dict"]
    a = torch.load(root / "out_l0/checkpoint_best.pt", weights_only=False)["model_state_dict"]
    check(same and all(torch.equal(a[k], b[k]) for k in a),
          "--keep-epoch-ckpt 면 epoch 파일도 여민과 같고, 저장 여부와 상관없이 best 가 같음")

    print("5. λ = 0.5 학습 → 여민 predict_sid.py 로 예측")
    g5 = root / "soft5.gin"
    make_gin(g5, exp, root / "out_l05")
    run([sys.executable, HERE / "train_soft.py", "--ym", YM, "--config", g5, "--sid-path", sid,
         "--soft-dir", qdir, "--lam", 0.5], cwd=YM)
    a = torch.load(root / "out_base/checkpoint_final.pt", weights_only=False)["model_state_dict"]
    b = torch.load(root / "out_l05/checkpoint_final.pt", weights_only=False)["model_state_dict"]
    check(not torch.equal(a["c3_head.weight"], b["c3_head.weight"]), "λ > 0 이면 학습 결과가 달라짐 (보조 로스가 반영됨)")
    hist = json.loads((root / "out_l05/epoch_history.json").read_text())
    check(all(math.isfinite(h["train_aux_c2"]) and h["train_aux_c3"] > 0 for h in hist),
          f"epoch 별 보조 로스 기록 (C3: {[round(h['train_aux_c3'], 4) for h in hist]})")
    cfg = json.loads((root / "out_l05/soft_config.json").read_text())
    check(cfg["lam"] == 0.5 and cfg["eps"] == 0.1, "soft_config.json 에 λ · ε 기록")
    pred = root / "out_l05/test_candidate_scores.parquet"
    run([sys.executable, "predict_sid.py", "--config", g5, "--checkpoint", root / "out_l05/checkpoint_best.pt",
         "--test_path", exp / "split/test_sequences_1pos4neg.parquet", "--output_path", pred], cwd=YM)
    d = pd.read_parquet(pred)
    check(len(d) == 40 * 5, "여민 predict_sid.py 가 checkpoint 를 그대로 읽어 test 200줄 예측")

    print("   head 크기와 q 표가 다르면 멈춤")
    q_small = root / "q_small"
    q_small.mkdir()
    for f in ("meta.json", "c2_to_c1.npy"):
        (q_small / f).write_bytes((qdir / f).read_bytes())
    np.save(q_small / "q_c2.npy", np.eye(8))
    np.save(q_small / "q_c3.npy", np.eye(5))
    g6 = root / "soft6.gin"
    make_gin(g6, exp, root / "out_bad", epochs=1)
    r = run([sys.executable, HERE / "train_soft.py", "--ym", YM, "--config", g6, "--sid-path", sid,
             "--soft-dir", q_small, "--lam", 0.1], cwd=YM, ok=False)
    check(r.returncode != 0 and "q 표" in (r.stderr + r.stdout), "C2 head 9개 vs q 표 8개 → 멈춤")


def main():
    global YM
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym", type=Path, default=Path.home() / "minji/yeomin_code_22028ba/Transformer")
    YM = ap.parse_args().ym.resolve()
    if not (YM / "train_transformer.py").exists():
        sys.exit(f"여민 Transformer 폴더가 아님: {YM}")
    test_q()
    test_ce()
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        test_capture(root)
        test_pipeline(root)
    print("모두 통과")


if __name__ == "__main__":
    main()
