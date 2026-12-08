"""
탐색 실험: C2 고정 RQ-VAE 학습 + 바꾼 uniq 손실 / 묶음 배치. c2_fixed_center_v1/train_c2fixed.py 와 같은 흐름이고
아래만 다르다 (기존 파일은 고치지 않음).

    cd <UNI_DIR>/RQVAE
    python <이 파일> <gin> --c2-dir <c2_fixed_v1>/<변형> --code-dir <c2_fixed_center_v1> --uniq-dir <c2_fixed_uniq_v1> \
        --uniq-mode code --uniq-lambda 0.05 --uniq-margin 0.1

  T.RqVae      -> C2UniqRqVae (파라미터는 C2FixedRqVae 와 같음, forward 의 uniq 손실만 다름)
  T.NewsArticleDataset -> code 모드에서 Train 기사 번호를 같이 넘기는 C2UniqArticleDataset (충돌표 조회용)
  T.DataLoader -> Train 학습 loader 만 C2 묶음 배치 (--groups-per-batch > 0 일 때, 기본 0 = 기존 배치)
gin(학습률 · epoch · early stopping 등)은 기존과 같다. 바꾼 값은 checkpoint 의 model_config["uniq_variant"] 와
c2fixed_check.json 에 남는다.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gin")
    ap.add_argument("--c2-dir", required=True, help="c2_fixed_v1/<변형> 폴더 (1단계 · 1b 결과)")
    ap.add_argument("--code-dir", required=True, help="c2fixed_rqvae.py 가 있는 폴더")
    ap.add_argument("--uniq-dir", required=True, help="c2uniq_rqvae.py 가 있는 폴더")
    ap.add_argument("--uniq-mode", choices=["cos", "code", "code_batch", "free"], default="free",
                    help="free = 빈 칸으로 보내기 (기본) · code = 두 번째 코드로 (몰림 생김) · code_batch = 배치 안에서만 · cos = 기존")
    ap.add_argument("--uniq-start-epoch", type=int, default=1, help="free: 이 에폭부터 켠다")
    ap.add_argument("--uniq-ramp-epochs", type=int, default=20, help="free: 이 에폭 수 동안 0 → 1")
    ap.add_argument("--uniq-lambda", type=float, default=None, help="기본: gin 값 (0.05)")
    ap.add_argument("--uniq-margin", type=float, default=None, help="cos: 코사인 기준(기본 gin 0.5) / code: m (기본 0.1)")
    ap.add_argument("--uniq-cb-grad", action="store_true", help="code 모드에서 코드북에도 기울기")
    ap.add_argument("--groups-per-batch", type=int, default=0, help="0 = 기존 무작위 배치")
    a = ap.parse_args()
    sys.path.insert(0, a.code_dir)
    sys.path.insert(0, a.uniq_dir)

    import gin
    import numpy as np
    import torch

    import train_rqvae as T
    import c2fixed_rqvae as C
    import c2uniq_rqvae as U

    c2_dir = Path(a.c2_dir).resolve()
    centers = np.load(c2_dir / "c2_centers.npy")
    for f in ["article_c2.parquet", "new_article_c2.parquet", "c2_centers.npy", "summary.json"]:
        if not (c2_dir / f).exists():
            raise SystemExit(f"없음: {c2_dir / f} (1단계 build_c2.py · 1b assign_new_articles.py 먼저)")
    gin.parse_config_file(a.gin)
    save_dir = Path(gin.query_parameter("train.save_dir_root"))
    C.C2_CONFIG.update({
        "centers": centers,
        "train_c2": str(c2_dir / "article_c2.parquet"),
        "validation_c2": str(c2_dir / "new_article_c2.parquet"),
        "save_dir": str(save_dir),
        "info": {"c2_dir": str(c2_dir), "c2_variant": c2_dir.name},
    })
    called = {"init": 0}
    orig_init = C.initialize_c3_codebook

    def init_wrapper(*args, **kwargs):
        called["init"] += 1
        return orig_init(*args, **kwargs)

    U.UNIQ_CONFIG.update({"mode": a.uniq_mode, "lambda_uniq": a.uniq_lambda, "margin": a.uniq_margin,
                          "cb_grad": a.uniq_cb_grad, "groups_per_batch": a.groups_per_batch,
                          "seed": int(gin.query_parameter("train.seed")),
                          "start_epoch": a.uniq_start_epoch, "ramp_epochs": a.uniq_ramp_epochs})
    T.RqVae = U.C2UniqRqVae
    T.DataLoader = U.make_dataloader_factory(T.DataLoader)
    print(f"[C2UNIQ] uniq {a.uniq_mode} · lambda {a.uniq_lambda if a.uniq_lambda is not None else 'gin'} · "
          f"margin {a.uniq_margin if a.uniq_margin is not None else '기본'} · cb_grad {a.uniq_cb_grad} · "
          f"묶음 배치 {a.groups_per_batch}" + (f" · 시작 에폭 {a.uniq_start_epoch} · 늘리는 에폭 {a.uniq_ramp_epochs}" if a.uniq_mode == "free" else ""), flush=True)
    T.NewsArticleDataset = U.C2UniqArticleDataset if a.uniq_mode in ("code", "free") else C.C2FixedArticleDataset
    T.initialize_c2_codebook = init_wrapper
    print(f"[C2FIXED] C2 고정 RQ-VAE · C2 {c2_dir.name} · 중심 {centers.shape} sha256 {C.array_sha256(centers.astype(np.float32))[:12]}",
          flush=True)
    T.train()

    # ---- 학습 후 확인
    if called["init"] != 1:
        raise SystemExit(f"[C2FIXED] Q3 초기화가 {called['init']}번 불렸습니다 (1번이어야 함)")
    want = torch.from_numpy(centers.astype(np.float32))
    report = {"c2_dir": str(c2_dir), "c3_init": C.C2_CONFIG.get("c3_init"),
              "uniq_config": {k: v for k, v in U.UNIQ_CONFIG.items()},
              "collision_table_log": list(U.TABLE_LOG),
              "dataset_rows": C.C2_CONFIG.get("dataset_rows"), "checkpoints": {}}
    ok = True
    for p in sorted(save_dir.glob("checkpoint_*.pt")) + [save_dir / "init_state.pt"]:
        if not p.exists():
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["model"]
        same = torch.equal(sd["c2_centers"].cpu(), want)
        bad_keys = [k for k in sd if k.startswith(("quantizer_1", "quantizer_2"))]
        prefixes = sorted({k.split(".")[0] for k in sd if k != "c2_centers"})
        row = {"c2_centers_unchanged": bool(same), "q1_q2_keys": bad_keys, "param_groups": prefixes,
               "epoch": ck.get("epoch"), "uniq_variant": (ck.get("model_config") or {}).get("uniq_variant")}
        report["checkpoints"][p.name] = row
        ok &= same and not bad_keys and prefixes == ["decoder", "encoder", "quantizer_3"]
    report["ok"] = bool(ok)
    (save_dir / "c2fixed_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                                                 encoding="utf-8")
    print(f"[C2FIXED] checkpoint 확인 {'통과' if ok else '실패'}: C2 중심 불변 · Q1/Q2 없음 · 학습 대상 encoder/decoder/quantizer_3",
          flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
