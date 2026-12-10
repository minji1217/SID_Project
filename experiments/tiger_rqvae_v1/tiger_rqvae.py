"""TODO2 (12/10 랩미팅): RQ-VAE 까지 공개 TIGER 코드로 SID 를 만든다. 설정은 우리 V1 RQ-VAE 와 같게.

구조 = 공개 TIGER 재현 구현 EdoardoBotta/RQ-VAE-Recommender @ 957d32b 의 RQ-VAE
       (reference/ 에 원본 그대로 복사, 바이트 동일. SHA256SUMS 로 확인)
설정 = 우리 V1 RQ-VAE(UNI, H · R · C2 고정과 같은 checkpoint 의 gin_config) 숫자 그대로. 고유성 손실만 뺀다 (공개 구조에 없음)

공개 코드에서 그대로 쓰는 것
  RqVae (인코더 MLP · 디코더 MLP · 잔차 양자화 3단계 · get_semantic_ids), Quantize (L2 거리 최근접, STE),
  QuantizeLoss (codebook + β · commitment), ReconstructionLoss (차이 제곱 합), kmeans_init_ (첫 학습 batch 로 단계마다 KMeans)
  → c1 도 학습한다 (카테고리로 고정하지 않음). 사건 · C2 중심 · 고유성 손실 없음.

공개 파일은 고치지 않고 이 스크립트에서만 바꾸는 것 (README 「공개 코드와 다른 곳」)
  1. 자리별 코드북 크기 25 · 128 · 512 (공개 RqVae 는 세 자리 크기가 하나). 만든 뒤 layers 를 같은 Quantize 로 다시 만든다.
  2. 손실 가중치: 우리 λ_cb 0.25 · λ_com 0.1 → 공개 QuantizeLoss(β = λ_com/λ_cb = 0.4) 에 λ_cb 를 곱한다
     (0.25 · (codebook + 0.4 · commitment) = 0.25 · codebook + 0.1 · commitment). 손실 계산 줄은 공개 RqVae.forward 와 같다.
  3. 학습 반복: 공개 코드는 정해진 iteration 수만큼 돈다. 우리 설정대로 epoch 단위 · 10 epoch 마다 Validation 전용 기사로 평가 ·
     early stopping (최소 200 epoch, patience 20, min_delta 0.001) · 복원 손실 최소 checkpoint(best_rec) 로 돈다.
  4. KMeans 초기화는 공개 코드처럼 첫 batch 로 하되, 그 batch = Train 기사 전부(10,419개 < 공개 코드 상한 20,000), fp32.

    python tiger_rqvae.py train --input-dir <rqvae_inputs> --out-dir <새 폴더> --a-ckpt <V1 checkpoint_best_rec.pt> [--seed 42]
    python tiger_rqvae.py sid   --input-dir <rqvae_inputs> --checkpoint <out>/checkpoint_best_rec.pt --out-dir <새 폴더>

공개 모듈을 import 하려면 PYTHONPATH 에 reference/ 와 공개 data/schemas.py 가 있는 폴더가 있어야 한다 (run_tiger_rqvae.sh 가 넣는다).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# 우리 V1 RQ-VAE 설정 (UNI gin). train 단계에서 V1 checkpoint 의 gin_config 와 항목별로 비교해 하나라도 다르면 멈춘다.
OURS = {
    "train.epochs": 1283,
    "train.batch_size": 256,
    "train.learning_rate": 0.0002,
    "train.weight_decay": 0.0,
    "train.gradient_accumulate_every": 1,
    "train.vae_input_dim": 768,
    "train.vae_hidden_dims": [512],
    "train.vae_embed_dim": 128,
    "train.vae_num_categories": 25,      # → c1 코드북 크기 (여기서는 카테고리가 아니라 학습하는 코드 25개)
    "train.vae_c2_codebook_size": 128,
    "train.vae_c3_codebook_size": 512,
    "train.vae_codebook_normalize": False,
    "train.vae_sim_vq": False,
    "train.vae_codebook_mode": "%QuantizeForwardMode.STE",
    "train.lambda_rec": 1.0,
    "train.lambda_cb": 0.25,
    "train.lambda_com": 0.1,
    "train.amp": True,
    "train.mixed_precision_type": "fp16",
    "train.eval_every_epochs": 10,
    "train.early_stopping": True,
    "train.early_stopping_min_epochs": 200,
    "train.early_stopping_patience": 20,
    "train.early_stopping_min_delta": 0.001,
}
NOT_USED = {  # V1 gin 에 있지만 공개 구조에 해당 부분이 없어 쓰지 않는 것 (값은 기록만)
    "train.lambda_uniq": "고유성 손실 없음 (공개 RQ-VAE 에 없음)",
    "train.uniqueness_margin": "고유성 손실 없음",
    "train.kmeans_n_init": "공개 kmeans_init_ 에는 n_init 이 없음 (한 번)",
    "train.kmeans_encode_batch_size": "KMeans 입력은 Train 기사 전부를 한 번에",
    "train.gumbel_t0": "STE 라 쓰지 않음", "train.gumbel_min_t": "STE 라 쓰지 않음", "train.gumbel_anneal_rate": "STE 라 쓰지 않음",
}


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_reference():
    """reference/ 가 공개 코드 원본과 바이트 동일한지 (SHA256SUMS)."""
    bad = []
    for line in (HERE / "reference" / "SHA256SUMS").read_text().splitlines():
        want, name = line.split(None, 1)
        if file_sha256(HERE / "reference" / name.strip()) != want:
            bad.append(name)
    if bad:
        raise SystemExit(f"reference/ 파일이 공개 원본과 다릅니다: {bad}")


# ---------------------------------------------------------------- 설정
def parse_gin(text: str) -> dict:
    vals = {}
    for line in text.splitlines():
        m = re.match(r"^\s*(train\.[A-Za-z0-9_]+)\s*=\s*(.+?)\s*(#.*)?$", line)
        if m:
            vals[m.group(1)] = m.group(2).strip()
    return vals


def norm(v) -> str:
    if isinstance(v, bool):
        v = str(v)
    elif isinstance(v, list):
        v = "[" + ",".join(str(x) for x in v) + "]"
    v = str(v).replace("'", "").replace('"', "").replace(" ", "")
    if v.startswith("%"):
        return "%" + ".".join(v[1:].split(".")[-2:])
    try:
        return repr(float(v))
    except ValueError:
        return v


def check_against_v1(a_ckpt: Path, a_gin_text: str | None = None) -> dict:
    """V1 checkpoint 의 gin_config 와 OURS 가 같은지. 다르면 멈춘다. 반환: 비교 기록."""
    if a_gin_text is None:
        import torch
        ck = torch.load(a_ckpt, map_location="cpu", weights_only=False)
        a_gin_text = ck.get("gin_config")
        if not a_gin_text:
            raise SystemExit(f"{a_ckpt} 에 gin_config 가 없습니다")
    a = parse_gin(a_gin_text)
    rows, diff = [], []
    for k, v in OURS.items():
        if k not in a:
            diff.append(f"{k}: V1 gin 에 없음")
            continue
        same = norm(a[k]) == norm(v)
        rows.append({"항목": k, "V1": a[k], "이번": v, "같음": same})
        if not same:
            diff.append(f"{k}: V1={a[k]} · 이번={v}")
    unused = {k: {"V1": a.get(k), "이유": why} for k, why in NOT_USED.items()}
    print(f"[설정] V1 gin 과 비교 {len(OURS)}개 · 다름 {len(diff)}개")
    for k, u in unused.items():
        print(f"   안 씀 {k} = {u['V1']} ({u['이유']})")
    if diff:
        for d in diff:
            print("   다름", d)
        raise SystemExit("V1 설정과 다릅니다. 학습하지 않습니다.")
    return {"compared": rows, "not_used": unused}


def settings() -> dict:
    o = OURS
    return {
        "input_dim": o["train.vae_input_dim"], "hidden_dims": list(o["train.vae_hidden_dims"]),
        "embed_dim": o["train.vae_embed_dim"],
        "codebook_sizes": [o["train.vae_num_categories"], o["train.vae_c2_codebook_size"], o["train.vae_c3_codebook_size"]],
        "lr": o["train.learning_rate"], "weight_decay": o["train.weight_decay"], "batch_size": o["train.batch_size"],
        "epochs": o["train.epochs"], "eval_every": o["train.eval_every_epochs"],
        "early_stopping": o["train.early_stopping"], "min_epochs": o["train.early_stopping_min_epochs"],
        "patience": o["train.early_stopping_patience"], "min_delta": o["train.early_stopping_min_delta"],
        "lambda_rec": o["train.lambda_rec"], "lambda_cb": o["train.lambda_cb"], "lambda_com": o["train.lambda_com"],
        "amp": o["train.amp"], "mixed_precision": o["train.mixed_precision_type"],
    }


# ---------------------------------------------------------------- 데이터
def load_inputs(input_dir: Path):
    import numpy as np
    import pandas as pd
    tr = pd.read_parquet(input_dir / "article_master.parquet").reset_index(drop=True)
    va = pd.read_parquet(input_dir / "validation_article_master.parquet").reset_index(drop=True)
    emb = np.load(input_dir / "article_embeddings.npy", mmap_mode="r")
    for name, df in (("article_master", tr), ("validation_article_master", va)):
        miss = {"article_id", "embedding_row", "model_category_id"} - set(df.columns)
        if miss:
            raise SystemExit(f"{name} 에 열이 없습니다: {sorted(miss)}")
    if emb.ndim != 2 or emb.shape[1] != OURS["train.vae_input_dim"]:
        raise SystemExit(f"임베딩 모양이 다릅니다: {emb.shape}")
    if set(tr.article_id) & set(va.article_id):
        raise SystemExit("Train 과 Validation 전용 기사가 겹칩니다")
    xtr = np.asarray(emb[tr.embedding_row.astype(int).to_numpy()], dtype=np.float32)
    xva = np.asarray(emb[va.embedding_row.astype(int).to_numpy()], dtype=np.float32)
    if not (np.isfinite(xtr).all() and np.isfinite(xva).all()):
        raise SystemExit("임베딩에 NaN/inf 가 있습니다")
    return tr, va, xtr, xva


# ---------------------------------------------------------------- 모델
def build_model(sizes, s, kmeans_init: bool):
    """공개 RqVae 를 만들고, 자리별 코드북 크기만 바꾼다 (같은 Quantize 클래스, 같은 인자)."""
    from torch import nn
    from modules.quantize import Quantize, QuantizeForwardMode
    from modules.rqvae import RqVae

    beta = s["lambda_com"] / s["lambda_cb"]
    m = RqVae(
        input_dim=s["input_dim"], embed_dim=s["embed_dim"], hidden_dims=s["hidden_dims"],
        codebook_size=max(sizes), codebook_kmeans_init=kmeans_init, codebook_normalize=False,
        codebook_sim_vq=False, codebook_mode=QuantizeForwardMode.STE, n_layers=len(sizes),
        commitment_weight=beta, n_cat_features=0,
    )
    # 바꾼 곳 1: 자리별 코드북 크기 (공개 RqVae.__init__ 의 layers 와 같은 식, n_embed 만 자리별)
    m.layers = nn.ModuleList([
        Quantize(embed_dim=s["embed_dim"], n_embed=k, forward_mode=QuantizeForwardMode.STE, do_kmeans_init=kmeans_init,
                 codebook_normalize=False, sim_vq=False, commitment_weight=beta)
        for k in sizes
    ])
    m.codebook_size = list(sizes)
    return m


def losses(m, x, s):
    """공개 RqVae.forward 와 같은 계산 + 바꾼 곳 2 (λ_rec · λ_cb 곱). 반환: (loss, rec, quant, sem_ids), loss 는 batch 평균."""
    import torch
    from modules.normalize import l2norm
    quantized = m.get_semantic_ids(x, 0.2)   # gumbel_t 는 STE 에서 쓰지 않음 (공개 학습 코드 값 0.2)
    embs = quantized.embeddings
    x_hat = m.decode(embs.sum(axis=-1))
    # 공개 forward 그대로. n_cat_features = 0 이면 x_hat[..., :-0] 가 빈 텐서라 x_hat 은 바뀌지 않는다.
    x_hat = torch.cat([l2norm(x_hat[..., : -m.n_cat_feats]), x_hat[..., -m.n_cat_feats:]], axis=-1)
    rec = m.reconstruction_loss(x_hat, x)
    quant = quantized.quantize_loss
    loss = (s["lambda_rec"] * rec + s["lambda_cb"] * quant).mean()
    return loss, rec.mean(), quant.mean(), quantized.sem_ids


def set_seed(seed: int):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(m, x_all, s, device, bs=512):
    import torch
    m.eval()
    tot = {"loss": 0.0, "rec": 0.0, "quant": 0.0}
    n = 0
    ids = []
    with torch.no_grad():
        for i in range(0, len(x_all), bs):
            xb = x_all[i:i + bs].to(device)
            loss, rec, quant, sid = losses(m, xb, s)
            b = xb.shape[0]
            tot["loss"] += float(loss) * b
            tot["rec"] += float(rec) * b
            tot["quant"] += float(quant) * b
            n += b
            ids.append(sid.cpu())
    out = {k: v / n for k, v in tot.items()}
    sid = torch.cat(ids)
    _, cnt = torch.unique(sid, dim=0, return_counts=True)
    out["collision"] = float((cnt[cnt > 1].sum() / len(sid)).item())   # (c1,c2,c3) 가 겹치는 기사 비율
    out["used"] = [int(torch.unique(sid[:, j]).numel()) for j in range(sid.shape[1])]
    return out


def train(a):
    import numpy as np
    import torch
    from accelerate import Accelerator

    check_reference()
    out = Path(a.out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} 가 이미 있습니다 (덮어쓰지 않음)")
    out.mkdir(parents=True, exist_ok=True)
    if a.a_ckpt:
        cmp = check_against_v1(Path(a.a_ckpt))
    elif a.smoke:
        cmp = {"compared": "스모크: V1 비교 안 함"}
    else:
        raise SystemExit("--a-ckpt (V1 RQ-VAE checkpoint) 가 필요합니다")
    s = settings()
    if a.smoke:
        s.update(epochs=a.epochs or 3, eval_every=1, min_epochs=0, patience=2, amp=False)
    sizes = s["codebook_sizes"]
    (out / "settings.json").write_text(json.dumps({"settings": s, "v1_compare": cmp, "seed": a.seed,
                                                   "public_code": "EdoardoBotta/RQ-VAE-Recommender@957d32b"},
                                                  ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    set_seed(a.seed)
    tr, va, xtr, xva = load_inputs(Path(a.input_dir))
    print(f"[데이터] Train {len(tr):,} · Validation 전용 {len(va):,} · 차원 {xtr.shape[1]}", flush=True)
    acc = Accelerator(split_batches=True, mixed_precision=s["mixed_precision"] if s["amp"] else "no")
    dev = acc.device
    m = build_model(sizes, s, kmeans_init=True).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=s["lr"], weight_decay=s["weight_decay"])
    opt = acc.prepare(opt)
    Xtr = torch.from_numpy(xtr)
    Xva = torch.from_numpy(xva)

    # 바꾼 곳 4: KMeans 초기화 = 공개 코드처럼 학습 전 첫 forward 에서 자리마다 (Train 기사 전부, fp32)
    m.train()
    with torch.no_grad():
        m.get_semantic_ids(Xtr.to(dev), 0.2)
    assert all(l.kmeans_initted for l in m.layers)
    print(f"[KMeans] 자리별 코드북 {sizes} 을 Train 기사 {len(Xtr):,}개로 초기화", flush=True)
    torch.save({"model": m.state_dict(), "epoch": 0, "codebook_sizes": sizes, "settings": s}, out / "init_state.pt")

    log_f = open(out / "epoch_log.csv", "w", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    log.writerow(["epoch", "train_loss", "train_rec", "train_quant", "val_loss", "val_rec", "val_quant",
                  "val_collision", "train_collision", "used_c1", "used_c2", "used_c3", "sec"])
    best_tot = best_rec = math.inf
    best_tot_ep = best_rec_ep = None
    counter, stopped = 0, False
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    ep = 0
    for ep in range(1, s["epochs"] + 1):
        m.train()
        perm = torch.randperm(len(Xtr), generator=g)
        sums = np.zeros(3)
        for i in range(0, len(perm), s["batch_size"]):
            xb = Xtr[perm[i:i + s["batch_size"]]].to(dev)
            opt.zero_grad()
            with acc.autocast():
                loss, rec, quant, _ = losses(m, xb, s)
            acc.backward(loss)
            opt.step()
            sums += np.array([loss.item(), rec.item(), quant.item()]) * len(xb)
        sums /= len(Xtr)
        if not np.isfinite(sums).all():
            raise SystemExit(f"epoch {ep}: 손실이 NaN/inf")
        if ep % s["eval_every"] == 0 or ep == s["epochs"]:
            v = evaluate(m, Xva, s, dev)
            t = evaluate(m, Xtr, s, dev)
            log.writerow([ep, *[f"{x:.6f}" for x in sums], f"{v['loss']:.6f}", f"{v['rec']:.6f}", f"{v['quant']:.6f}",
                          f"{v['collision']:.4f}", f"{t['collision']:.4f}", *t["used"], f"{time.time() - t0:.0f}"])
            log_f.flush()
            imp_t = v["loss"] < best_tot - s["min_delta"]
            imp_r = v["rec"] < best_rec - s["min_delta"]
            if imp_t:
                best_tot, best_tot_ep = v["loss"], ep
            if imp_r:
                best_rec, best_rec_ep = v["rec"], ep
            state = {"model": m.state_dict(), "epoch": ep, "codebook_sizes": sizes, "settings": s,
                     "validation": v, "best_rec": best_rec, "best_rec_epoch": best_rec_ep}
            if imp_t:
                torch.save(state, out / "checkpoint_best_total.pt")
            if imp_r:
                torch.save(state, out / "checkpoint_best_rec.pt")
            if imp_t or imp_r:
                counter = 0
            elif ep >= s["min_epochs"]:
                counter += 1
            print(f"[epoch {ep}] train {sums[0]:.4f} (rec {sums[1]:.4f}) · val {v['loss']:.4f} (rec {v['rec']:.4f}) · "
                  f"Train 겹침 {t['collision']:.3f} · 사용 코드 {t['used']} · counter {counter}/{s['patience']} · "
                  f"best_rec {best_rec:.4f}@{best_rec_ep} · {time.time() - t0:.0f}s", flush=True)
            if s["early_stopping"] and ep >= s["min_epochs"] and counter >= s["patience"]:
                stopped = True
                print(f"[EarlyStopping] epoch {ep} 에서 멈춤", flush=True)
                break
    log_f.close()
    torch.save({"model": m.state_dict(), "epoch": ep, "codebook_sizes": sizes, "settings": s}, out / "checkpoint_final.pt")
    summary = {"last_epoch": ep, "early_stopped": stopped, "best_rec": best_rec, "best_rec_epoch": best_rec_ep,
               "best_total": best_tot, "best_total_epoch": best_tot_ep, "seconds": round(time.time() - t0)}
    (out / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[완료] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    print("TIGER_RQVAE_TRAIN_COMPLETE", flush=True)


# ---------------------------------------------------------------- SID
def numpy_ids(sd, x, n_levels):
    """state_dict 로 numpy(fp64) 에서 다시 계산한 (c1, c2, c3). 인코더 = Linear(bias 없음) · ReLU · Linear."""
    import numpy as np
    W = [sd[k].double().numpy() for k in sorted(k for k in sd if k.startswith("encoder.mlp.") and k.endswith(".weight"))]
    h = x.astype(np.float64)
    for i, w in enumerate(W):
        h = h @ w.T
        if i < len(W) - 1:
            h = np.maximum(h, 0)
    ids = []
    for j in range(n_levels):
        cb = sd[f"layers.{j}.embedding.weight"].double().numpy()
        d = (h ** 2).sum(1, keepdims=True) + (cb ** 2).sum(1)[None] - 2 * h @ cb.T
        c = d.argmin(1)
        ids.append(c)
        h = h - cb[c]
    return np.stack(ids, 1)


def make_sid(a):
    import numpy as np
    import pandas as pd
    import torch

    check_reference()
    out = Path(a.out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} 가 이미 있습니다 (덮어쓰지 않음)")
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    s, sizes = ck["settings"], ck["codebook_sizes"]
    # SID 를 만들 때는 KMeans 초기화를 끈다 (공개 SemanticIdTokenizer 와 같음). 켜 두면 첫 forward 에서 코드북을 덮어쓴다.
    m = build_model(sizes, s, kmeans_init=False)
    m.load_state_dict(ck["model"], strict=True)
    m.eval()
    tr, va, xtr, xva = load_inputs(Path(a.input_dir))
    X = np.concatenate([xtr, xva])
    with torch.no_grad():
        ids = torch.cat([m.get_semantic_ids(torch.from_numpy(X[i:i + 512])).sem_ids for i in range(0, len(X), 512)]).numpy()
    if not torch.equal(dict(m.state_dict())["layers.0.embedding.weight"], ck["model"]["layers.0.embedding.weight"]):
        raise SystemExit("SID 만드는 중 코드북이 바뀌었습니다")
    ref = numpy_ids(ck["model"], X, len(sizes))
    mismatch = int((ref != ids).any(1).sum())
    print(f"[대조] numpy(fp64) 로 다시 계산한 SID 와 다른 기사 {mismatch:,} / {len(X):,}", flush=True)
    if mismatch > max(1, int(0.001 * len(X))):
        raise SystemExit("torch 와 numpy SID 가 0.1% 넘게 다릅니다")

    meta = pd.concat([tr.assign(split="train"), va.assign(split="validation_only")], ignore_index=True)
    sid = pd.DataFrame({"article_id": meta.article_id.to_numpy(),
                        "c1": ids[:, 0].astype(np.int64), "c2": ids[:, 1].astype(np.int64), "c3": ids[:, 2].astype(np.int64)})
    # c4 = (c1, c2, c3) 묶음 안 순번. Train(article_master 순서) 먼저, 그다음 Validation 전용 기사. 기존 SID 와 같은 식
    sid["c4"] = sid.groupby(["c1", "c2", "c3"], sort=False).cumcount().astype(np.int64)
    for j, k in enumerate(sizes):
        if not sid[f"c{j + 1}"].between(0, k - 1).all():
            raise SystemExit(f"c{j + 1} 범위 밖")
    out.mkdir(parents=True, exist_ok=True)
    sid.to_parquet(out / "article_semantic_ids.parquet", index=False)
    detail = sid.assign(split=meta.split.to_numpy(), model_category_id=meta.model_category_id.to_numpy())
    detail.to_parquet(out / "article_semantic_ids_detail.parquet", index=False)

    def stats(d):
        dup = d.duplicated(["c1", "c2", "c3"], keep=False)
        g = d.groupby(["c1", "c2", "c3"]).size()
        cat = d.groupby("c1").model_category_id.agg(lambda c: c.value_counts().iloc[0]).sum() / len(d)
        return {"기사": int(len(d)), "c1 종류": int(d.c1.nunique()), "c2 종류": int(d.c2.nunique()),
                "c3 종류": int(d.c3.nunique()), "(c1,c2,c3) 조합": int(len(g)), "충돌률": round(float(dup.mean()), 4),
                "c4>0 비율": round(float((d.c4 > 0).mean()), 4), "c4 최댓값": int(d.c4.max()),
                "가장 큰 묶음": int(g.max()),
                "c1 카테고리 순도": round(float(cat), 4)}   # c1 마다 가장 많은 카테고리 비율 (1 이면 c1 = 카테고리)
    met = {"checkpoint": str(a.checkpoint), "checkpoint_epoch": ck.get("epoch"),
           "checkpoint_sha256": file_sha256(Path(a.checkpoint)), "numpy_mismatch": mismatch,
           "train": stats(detail[detail.split == "train"]), "validation_only": stats(detail[detail.split == "validation_only"]),
           "all": stats(detail)}
    (out / "sid_metrics.json").write_text(json.dumps(met, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(met, ensure_ascii=False, indent=2), flush=True)
    print(f"SID 파일: {out / 'article_semantic_ids.parquet'}", flush=True)
    print("TIGER_RQVAE_SID_COMPLETE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--input-dir", required=True)
    t.add_argument("--out-dir", required=True)
    t.add_argument("--a-ckpt", default=None, help="V1 RQ-VAE checkpoint (설정 비교용, 본 학습 필수)")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--smoke", action="store_true", help="몇 epoch 만 (CPU 시험용)")
    t.add_argument("--epochs", type=int, default=None, help="--smoke 에서만")
    s = sub.add_parser("sid")
    s.add_argument("--input-dir", required=True)
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(HERE / "reference"))
    if a.cmd == "train":
        if a.epochs and not a.smoke:
            raise SystemExit("--epochs 는 --smoke 에서만")
        train(a)
    else:
        make_sid(a)


if __name__ == "__main__":
    main()
