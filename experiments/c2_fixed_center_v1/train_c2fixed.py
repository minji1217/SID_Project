"""2단계: C2 고정 RQ-VAE 학습 (C3만). UNI 학습 루프(train_rqvae.train)를 그대로 쓴다.

UNI 코드(uniqueness-loss-experiment @ 127ae7e)의 RQVAE/ 폴더 안에서 실행한다 (run_c2fixed_rqvae.sh 가 부른다).

    cd <UNI_DIR>/RQVAE
    python <이 파일> <gin> --c2-dir <c2_fixed_v1>/<변형> --code-dir <이 폴더>

바꿔 끼우는 것 (train_rqvae.py 파일은 고치지 않음)
  T.RqVae                  -> C2FixedRqVae            (C2 중심 buffer, Encoder(e5 - 중심), Q3 만)
  T.NewsArticleDataset     -> C2FixedArticleDataset   (기사별 (c1, c2))
  T.initialize_c2_codebook -> initialize_c3_codebook  (Train 기사 z 전체 KMeans 512)
그 밖의 것(최적화기, AMP, 손실 평균, 10 epoch마다 평가, early stopping, best_rec · best_total · 주기 · final checkpoint)은 UNI 와 같다.

학습이 끝나면 checkpoint 마다 확인해서 c2fixed_check.json 에 남긴다.
  - C2 중심 buffer 가 입력 c2_centers.npy 와 비트까지 같음 (학습 전후 불변)
  - Q1 · Q2 파라미터 없음, 학습 파라미터 = encoder · decoder · quantizer_3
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
    a = ap.parse_args()
    sys.path.insert(0, a.code_dir)

    import gin
    import numpy as np
    import torch

    import train_rqvae as T
    import c2fixed_rqvae as C

    c2_dir = Path(a.c2_dir).resolve()
    centers = np.load(c2_dir / "c2_centers.npy")
    for f in ["article_c2.parquet", "new_article_c2.parquet", "c2_centers.npy", "summary.json"]:
        if not (c2_dir / f).exists():
            raise SystemExit(f"없음: {c2_dir / f} (1단계 build_c2.py · 1b assign_new_articles.py 먼저)")
    gin.parse_config_file(a.gin)
    save_dir = Path(gin.query_parameter("train.save_dir_root"))
    k_gin = int(gin.query_parameter("train.vae_c2_codebook_size"))
    if centers.shape[0] != k_gin:
        # C2 개수를 바꾼 튜닝 실험(예: 256)에서만: gin 파일(= A 와 비교하는 설정)은 그대로 두고 C2 개수만 중심 개수에 맞춘다.
        gin.bind_parameter("train.vae_c2_codebook_size", int(centers.shape[0]))
        print(f"[C2FIXED] C2 개수 {k_gin} → {centers.shape[0]} (C2 중심 개수에 맞춤)", flush=True)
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

    T.RqVae = C.C2FixedRqVae
    T.NewsArticleDataset = C.C2FixedArticleDataset
    T.initialize_c2_codebook = init_wrapper
    print(f"[C2FIXED] C2 고정 RQ-VAE · C2 {c2_dir.name} · 중심 {centers.shape} sha256 {C.array_sha256(centers.astype(np.float32))[:12]}",
          flush=True)
    T.train()

    # ---- 학습 후 확인
    if called["init"] != 1:
        raise SystemExit(f"[C2FIXED] Q3 초기화가 {called['init']}번 불렸습니다 (1번이어야 함)")
    want = torch.from_numpy(centers.astype(np.float32))
    report = {"c2_dir": str(c2_dir), "c3_init": C.C2_CONFIG.get("c3_init"),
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
               "epoch": ck.get("epoch")}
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
