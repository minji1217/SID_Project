"""run_diag.sh 와 점검 스크립트 4개를 가짜 데이터로 시험한다 (CPU, 몇 분).

    python tests/test_diag_offline.py --ym-root ~/minji/yeomin_code_22028ba

--ym-root 는 여민 코드 22028ba 가 수정 없이 checkout 된 git 폴더.
  A. 번호 순서 점검: 맞는 SID 는 통과, c3 번호를 한 칸 민 SID 는 잡아냄
  B. 초기 가중치 재현: 여민 · 소프트(λ=0) epoch 0 결과가 같고, 학습 전 Validation 이 기준 로그와 같음 / 로그를 바꾸면 잡아냄
  C. λ = 0 학습: gin · 데이터가 기준과 같고, epoch 별 값이 기준 train.log 와 같음 (CPU 는 결정적) / λ 0.5 는 다름
     ε = 0 q 표 · 새 폴더에서는 test 가 막힘 · 기존 soft_target_v1 폴더를 DROOT 로 쓰면 멈춤
  D. Validation 예측 → 쏠림 진단: Top-1 이 학습 때 Validation Top-1 과 같음, test 파일은 거부
  E. 기울기 진단: 자체 점검 통과, λ 배율이 λ 에 비례
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
DIAG = HERE.parent
SOFT = DIAG.parent / "soft_target_v1"
sys.path.insert(0, str(SOFT / "tests"))
import test_soft_target_offline as t  # noqa: E402

SCRIPT = DIAG / "run_diag.sh"
check = t.check


def sh(work: Path, env: dict, ok=True, script=SCRIPT):
    r = subprocess.run(["bash", str(script)], cwd=work, env={**os.environ, **env}, capture_output=True, text=True)
    if ok and r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise AssertionError(f"실패: {env}")
    return r


def py(*args, ok=True, cwd=None):
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, cwd=cwd)
    if ok and r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise AssertionError(f"실패: {args}")
    return r


def make_rq_with_encoder(path: Path, rng, sid_path: Path, inp: Path, c2dir: Path):
    """인코더 가중치가 있는 가짜 C2 고정 RQ-VAE 와, 그 인코더로 c3 를 다시 정한 SID 를 만든다."""
    D, H, K = 6, 8, 4
    sid = pd.read_parquet(sid_path)
    while True:   # C3 번호 5개가 모두 나오게 (head 크기 = SID 최댓값 + 1 이 바뀌지 않도록)
        W0, W2 = rng.normal(size=(H, D)), rng.normal(size=(K, H))
        Q, C = rng.normal(size=(t.V["c3"], K)), rng.normal(size=(t.V["c2"], D))
        emb = rng.normal(size=(len(sid), D)).astype(np.float32)
        z = np.maximum((emb.astype(np.float64) - C.astype(np.float32).astype(np.float64)[sid.c2.to_numpy()])
                       @ W0.astype(np.float32).astype(np.float64).T, 0) @ W2.astype(np.float32).astype(np.float64).T
        Qd = Q.astype(np.float32).astype(np.float64)
        d = (z ** 2).sum(1, keepdims=True) - 2 * z @ Qd.T + (Qd ** 2).sum(1)[None]
        srt = np.sort(d, 1)
        if len(set(d.argmin(1))) == t.V["c3"] and (srt[:, 1] - srt[:, 0]).min() > 1e-3:
            break
    cfg = {"model": "c2_fixed_center_v1", "c2_variant": "v", "c2_codebook_size": t.V["c2"],
           "c3_codebook_size": t.V["c3"], "embed_dim": K, "codebook_sim_vq": False, "codebook_normalize": False}
    sd = {"encoder.mlp.0.weight": torch.tensor(W0, dtype=torch.float32),
          "encoder.mlp.2.weight": torch.tensor(W2, dtype=torch.float32),
          "quantizer_3.embedding.weight": torch.tensor(Q, dtype=torch.float32),
          "c2_centers": torch.tensor(C, dtype=torch.float32)}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_config": cfg, "model": sd, "epoch": 3}, path)
    sid["c3"] = d.argmin(1)
    sid["embedding_row"] = np.arange(len(sid))
    sid.to_parquet(sid_path, index=False)
    inp.mkdir(parents=True, exist_ok=True)
    np.save(inp / "article_embeddings.npy", emb)
    c2dir.mkdir(parents=True, exist_ok=True)
    np.save(c2dir / "c2_centers.npy", C.astype(np.float32))
    sid[["article_id", "c2"]].to_parquet(c2dir / "article_c2.parquet", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym-root", type=Path, default=Path.home() / "minji/yeomin_code_22028ba")
    ym = ap.parse_args().ym_root.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "repo"
        rng = np.random.default_rng(5)
        exp_parent = work / "data/output/fixedcluster_v1/experiments"
        exp_parent.mkdir(parents=True)
        exp = t.make_data(Path(tmp) / "mk", rng).rename(exp_parent / "c2fixed_v_s42")
        (exp / "compare_candidates.txt").write_text("CANDIDATES_CHECK_PASSED\n")
        sid = exp / "post_rqvae/article_semantic_ids.parquet"
        rq = work / "data/output/rqvae/c2fixed_v_lu0.05_m0.5_s42/checkpoint_best_rec.pt"
        make_rq_with_encoder(rq, rng, sid, work / "data/output/fixedcluster_v1/exports/rqvae_inputs",
                             work / "data/output/c2_fixed_v1/v")
        # 기준 실험 (여민 학습 그대로, 3 epoch)
        base = work / "data/output/c2_fixed_v1/transformer/v_seed42"
        base.mkdir(parents=True)
        t.make_gin(base / "transformer.gin", exp, base, epochs=3)
        sha12 = subprocess.run(["sha256sum", str(sid)], capture_output=True, text=True).stdout[:12]
        (base / "provenance.txt").write_text(f"sid         {sid} ({sha12})\nstarted_utc 2099-01-01T00:00:00Z\n")
        r = subprocess.run([sys.executable, "train_transformer.py", "--config", base / "transformer.gin", "--sid-path", sid],
                           cwd=ym / "Transformer", capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        (base / "train.log").write_text(r.stdout)
        ck = torch.load(base / "checkpoint_best.pt", weights_only=False)
        (base / "val_summary.json").write_text(json.dumps({"validation_top1": float(ck["validation_top1_accuracy"]),
                                                          "best_epoch": int(ck["epoch"])}))
        for f in base.glob("checkpoint_epoch_*.pt"):
            f.unlink()
        env = {"C2_VARIANT": "v", "YM_DIR": str(ym), "RQVAE_CODE": str(Path(tmp) / "none"), "ALLOW_CPU": "1",
               "PYTHON": sys.executable}
        droot = work / "data/output/soft_target_diag_v1"

        print("A. 번호 순서 점검")
        r = sh(work, {**env, "PHASE": "sid"})
        res = json.loads((droot / "checks/sid_order_v.json").read_text())
        check("SID_ORDER_OK" in r.stdout and res["3_c3"]["hard_mismatch"] == 0 and res["1_c2_centers_same"],
              f"맞는 SID 통과 (c3 {res['3_c3']['match']}/{res['3_c3']['articles']} 같음)")
        check(res["control_sensitive"], f"대조: 중심 한 칸 밀기 일치 {res['3_c3']['control_c2_shift_match_rate']:.0%} · "
              f"코드북 뒤집기 일치 {res['3_c3']['control_codebook_reversed_match_rate']:.0%} (낮아야 함)")
        check((droot / "q_v_eps0.1/meta.json").exists() and not (work / "data/output/soft_target_v1").exists(),
              "q 표는 새 폴더에만 만듦 (기존 soft_target_v1 폴더 안 건드림)")
        r = sh(work, {**env, "PHASE": "sid"}, ok=False)
        check(r.returncode != 0 and "이미 있습니다" in r.stderr, "결과 json 이 있으면 멈춤")
        bad = Path(tmp) / "bad_exp"
        shutil.copytree(exp, bad)
        s = pd.read_parquet(bad / "post_rqvae/article_semantic_ids.parquet")
        s["c3"] = (s.c3 + 1) % t.V["c3"]
        s.to_parquet(bad / "post_rqvae/article_semantic_ids.parquet", index=False)
        r = py(DIAG / "sid_order_check.py", "--rq", rq, "--variant", "v", "--exp", bad,
               "--input-dir", work / "data/output/fixedcluster_v1/exports/rqvae_inputs",
               "--c2-dir", work / "data/output/c2_fixed_v1/v", "--q-dir", droot / "q_v_eps0.1",
               "--rqvae-code", Path(tmp) / "none", ok=False)
        check(r.returncode != 0 and "SID_ORDER_PROBLEM" in r.stdout and "진짜 차이 0" not in r.stdout,
              "c3 번호를 한 칸 민 SID 는 잡아냄")

        print("B. 초기 가중치 · 학습 전 Validation 재현")
        r = sh(work, {**env, "PHASE": "init", "SEED": "42"})
        ic = json.loads((droot / "init_seed42/init_check.json").read_text())
        check(ic["verdict"] == "INIT_SAME_AS_BASE" and ic["init_weights_same"],
              "여민 · 소프트 epoch 0 초기 가중치 같음, 학습 전 Validation 이 기준 로그와 완전히 같음")
        tl = base / "train.log"
        orig = tl.read_text()
        lines = orig.splitlines()
        i = next(k for k, l in enumerate(lines) if l.startswith("Validation Top-1 Accuracy="))
        c = int(lines[i].split("Correct=")[1].split("/")[0].replace(",", ""))
        lines[i] = lines[i].replace(f"Correct={c:,}/", f"Correct={c + 1:,}/")
        tl.write_text("\n".join(lines) + "\n")
        r = py(DIAG / "repro_check.py", "init", "--ym-out", droot / "init_seed42/yeomin",
               "--soft-out", droot / "init_seed42/soft", "--base", base, ok=False)
        check(r.returncode != 0 and "INIT_DIFFERENT" in r.stdout, "기준 로그의 학습 전 맞힌 수가 다르면 잡아냄")
        tl.write_text(orig)

        print("C. λ = 0 학습 · 설정 · epoch 비교")
        sh(work, {**env, "PHASE": "run", "LAMBDA": "0", "SEED": "42"})
        run0 = droot / "v_eps0.1_lam0_seed42"
        check((run0 / "val_summary.json").exists(), "λ = 0 학습 완료 (새 폴더)")
        r = sh(work, {**env, "PHASE": "config", "RUN_NAME": "eps0.1_lam0_seed42"})
        check("CONFIG_SAME" in r.stdout, "gin 은 save_dir 만 다름, SID 해시 같음")
        r = sh(work, {**env, "PHASE": "logs", "RUN_NAME": "eps0.1_lam0_seed42"})
        lg = json.loads((run0 / "check_logs_vs_base.json").read_text())
        check(lg["verdict"] == "LOGS_IDENTICAL" and lg["best_epoch_base"] == lg["best_epoch_run"],
              f"epoch 별 값이 기준 train.log 와 같음 (best epoch {lg['best_epoch_base']})")
        sh(work, {**env, "PHASE": "run", "LAMBDA": "0.5", "SEED": "42"})
        r = sh(work, {**env, "PHASE": "logs", "RUN_NAME": "eps0.1_lam0.5_seed42"})
        lg5 = json.loads((droot / "v_eps0.1_lam0.5_seed42/check_logs_vs_base.json").read_text())
        check(lg5["verdict"] != "LOGS_IDENTICAL", f"λ = 0.5 는 기준과 다름 ({lg5['verdict']}, 최대 차이 {lg5['max_abs_val_top1_diff']:.2f}%)")
        g = run0 / "transformer.gin"
        g.write_text(g.read_text().replace("train.learning_rate = 0.003", "train.learning_rate = 0.004"))
        (run0 / "check_config.json").unlink()
        r = sh(work, {**env, "PHASE": "config", "RUN_NAME": "eps0.1_lam0_seed42"}, ok=False)
        check(r.returncode != 0 and "CONFIG_DIFFERENT" in r.stdout and "train.learning_rate" in r.stdout,
              "gin 의 다른 값(learning_rate)이 다르면 잡아냄")
        sh(work, {**env, "PHASE": "run", "LAMBDA": "0.1", "EPS": "0", "SEED": "42"})
        check(np.array_equal(np.load(droot / "q_v_eps0/q_c3.npy"), np.eye(t.V["c3"]))
              and (droot / "v_eps0_lam0.1_seed42/val_summary.json").exists(), "ε = 0 q 표(단위행렬) 만들고 학습 완료")
        r = sh(work, {**env, "PHASE": "test", "LAMBDA": "0", "EPS": "0.1", "ROOT": str(droot)}, ok=False,
               script=SOFT / "run_soft_target.sh")
        check(r.returncode != 0 and "final_choice" in r.stderr and not list(droot.rglob("test_*")), "점검 폴더에서는 test 가 막힘")
        r = sh(work, {**env, "PHASE": "sid", "DROOT": str(work / "data/output/soft_target_v1")}, ok=False)
        check(r.returncode != 0 and "기존 soft_target_v1" in r.stderr, "DROOT 에 기존 soft_target_v1 폴더를 주면 멈춤")

        print("D. Validation 예측 → 쏠림 진단")
        sh(work, {**env, "PHASE": "valpred", "NAME": "base", "SEED": "42"})
        sh(work, {**env, "PHASE": "valpred", "NAME": "soft05", "RUN_NAME": "eps0.1_lam0.5_seed42", "SEED": "42"})
        r = sh(work, {**env, "PHASE": "valpred", "NAME": "base", "SEED": "42"}, ok=False)
        check(r.returncode != 0 and "이미 있습니다" in r.stderr, "예측 파일이 있으면 멈춤")
        r = sh(work, {**env, "PHASE": "valbias"})
        vb = json.loads(next((droot / "checks").glob("val_bias_*.json")).read_text())
        check("VAL_BIAS_DONE" in r.stdout and all(m["val_summary 와 같음"] for m in vb["모델"].values()),
              "예측으로 다시 센 Top-1 = 학습 때 Validation Top-1 (두 모델)")
        check(set(vb["모델"]) == {"base_seed42", "soft05_seed42"} and "c3" in vb["모델"]["base_seed42"]["단위"],
              "모델별 C3 · (C1,C2) 빈도 쏠림 표")
        r = py(DIAG / "val_bias.py", "--exp", exp, "--val", exp / "split/test_sequences_1pos4neg.parquet",
               "--pred", f"x={droot / 'valpred/base_seed42.parquet'}", ok=False)
        check(r.returncode != 0 and "test 파일은 쓰지 않습니다" in r.stderr, "--val 에 test 파일을 주면 거부")
        tp = Path(tmp) / "te_pred.parquet"
        py(ym / "Transformer/predict_sid.py", "--config", base / "transformer.gin", "--checkpoint", base / "checkpoint_best.pt",
           "--test_path", exp / "split/test_sequences_1pos4neg.parquet", "--output_path", tp, cwd=ym / "Transformer")
        r = py(DIAG / "val_bias.py", "--exp", exp, "--val", exp / "split/validation_sequences_1pos4neg_half.parquet",
               "--pred", f"x={tp}", ok=False)
        check(r.returncode != 0 and "validation 파일에 없는" in r.stderr, "test 예측 파일을 validation 으로 넣으면 거부")

        print("E. 기울기 진단")
        for name, extra in (("init", {}), ("base", {}), ("soft05", {"RUN_NAME": "eps0.1_lam0.5_seed42"})):
            r = sh(work, {**env, "PHASE": "grad", "NAME": name, "SEED": "42", "BATCHES": "4", **extra})
            check("자체 점검" in r.stdout and "GRAD_DIAG_DONE" in r.stdout, f"{name}: 네 기울기 합 = 전체 로스 기울기")
        gd = json.loads((droot / "checks/grad_base_seed42_eps0.1.json").read_text())
        rt = gd["lambda"]
        check(abs(rt["0.1"]["ratio"] / rt["0.01"]["ratio"] - 10) < 1e-6, "||λ·g_aux||/||g_rank|| 가 λ 에 비례")
        check(set(gd["groups"]) >= {"임베딩", "encoder", "decoder", "c1_head", "c2_head", "c3_head", "전체"},
              "파라미터 묶음별 표")
        check(gd["groups"]["c1_head"]["norm_mean"]["ce2"] == 0 and gd["groups"]["c3_head"]["norm_mean"]["ce3"] > 0,
              "CE₂ 는 c1 head 를 움직이지 않음, CE₃ 는 c3 head 를 움직임 (묶음 나누기 확인)")
    print("모두 통과")


if __name__ == "__main__":
    main()
