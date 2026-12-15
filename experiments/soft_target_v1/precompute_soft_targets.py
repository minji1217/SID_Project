"""학습 전에 한 번: C2 · C3 소프트 타깃 표 q₂ (128×128) · q₃ (512×512) 를 만든다.

    cd ~/minji/SID_tune
    python ~/minji/soft_target_v1/precompute_soft_targets.py \
        --rq    data/output/rqvae/c2fixed_a0p5_g1_lu0.05_m0.5_s42/checkpoint_best_rec.pt \
        --exp   data/output/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42 \
        --variant a0p5_g1 --eps 0.1 \
        --out   data/output/soft_target_v1/q_a0p5_g1_eps0.1

입력은 읽기만 한다. --out 이 이미 있으면 멈춘다.
- C3 코드북 · C2 중심: SID 를 만든 C2 고정 RQ-VAE checkpoint 안의 값 (학습 중 고정)
- C2 → C1 대응: SID 파일에서 <UNK> 아닌 기사로 만든다 (C2 하나는 C1 하나에만 속해야 함)
- Train 정답 후보 점검: 정답의 C1 이 <UNK> 이거나 C2 번호대와 다르면 멈춘다 (q₂ 를 정할 수 없음)
출력: q_c2.npy · q_c3.npy (float64), c2_to_c1.npy, meta.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from soft_target import UNK_C1, build_q_c2, build_q_c3, check_q  # noqa: E402

SID_REL = "post_rqvae/article_semantic_ids.parquet"
TRAIN_REL = "candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def load_rq(rq_path: Path, variant: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """code_rarity_v1/diagnose_neighbor_overlap.py 의 load_reference 와 같은 방법."""
    if not rq_path.exists():
        sys.exit(f"없음: {rq_path}")
    try:
        ck = torch.load(rq_path, map_location="cpu", weights_only=False)
    except ModuleNotFoundError as e:
        sys.exit(f"RQ-VAE checkpoint 를 읽으려면 RQ-VAE 코드가 필요함 ({e}). --rqvae-code 를 확인하세요")
    cfg = dict(ck.get("model_config", {}))
    if cfg.get("model") != "c2_fixed_center_v1":
        sys.exit(f"C2 고정 RQ-VAE checkpoint 가 아님: model={cfg.get('model')}")
    if cfg.get("c2_variant") != variant:
        sys.exit(f"checkpoint 의 C2 변형 {cfg.get('c2_variant')} != --variant {variant}")
    sd = ck["model"]
    cb = sd["quantizer_3.embedding.weight"].double()
    if cfg.get("codebook_sim_vq"):
        cb = cb @ sd["quantizer_3.out_proj.0.weight"].double().T
    if cfg.get("codebook_normalize"):
        cb = torch.nn.functional.normalize(cb, p=2, dim=1, eps=1e-8)
    if tuple(cb.shape) != (cfg["c3_codebook_size"], cfg["embed_dim"]):
        sys.exit(f"C3 코드북 모양 {tuple(cb.shape)} 이 설정과 다름")
    centers = sd["c2_centers"].double()
    if centers.shape[0] != cfg["c2_codebook_size"]:
        sys.exit(f"C2 중심 수 {centers.shape[0]} 이 설정과 다름")
    info = {"epoch": ck.get("epoch"), "c3_codebook": list(cb.shape), "c2_centers": list(centers.shape),
            "sim_vq": bool(cfg.get("codebook_sim_vq")), "normalize": bool(cfg.get("codebook_normalize"))}
    print(f"RQ-VAE {rq_path} · C3 코드북 {tuple(cb.shape)} · C2 중심 {tuple(centers.shape)}")
    return cb.numpy(), centers.numpy(), info


def c2_to_c1_from_sid(sid: pd.DataFrame, n2: int) -> np.ndarray:
    known = sid[sid.c1 != UNK_C1]
    per = known.groupby("c2").c1.nunique()
    bad = per[per != 1]
    if len(bad):
        sys.exit(f"C1 이 둘 이상인 C2 가 있음 (<UNK> 제외): {bad.index.tolist()[:10]}")
    m = known.groupby("c2").c1.first()
    missing = sorted(set(range(n2)) - set(m.index.tolist()))
    if missing:
        sys.exit(f"<UNK> 아닌 기사가 없는 C2 번호: {missing[:10]} (C1 을 정할 수 없음)")
    if m.index.max() >= n2:
        sys.exit(f"C2 번호 {m.index.max()} ≥ C2 중심 수 {n2}")
    return m.reindex(range(n2)).to_numpy(np.int64)


def train_positive_check(train_path: Path, c2_to_c1: np.ndarray, n3: int) -> dict:
    t = pq.read_table(train_path, columns=["candidate_c1", "candidate_c2", "candidate_c3", "candidate_labels"])
    lab = t.column("candidate_labels").to_pylist()
    pos = np.array([int(np.argmax(r)) for r in lab])
    if any(sum(1 for v in r if v == 1) != 1 for r in lab):
        sys.exit("Train 행 중 정답이 1개가 아닌 행이 있음")
    take = lambda col: np.array([r[i] for r, i in zip(t.column(col).to_pylist(), pos)], dtype=np.int64)
    c1, c2, c3 = take("candidate_c1"), take("candidate_c2"), take("candidate_c3")
    n2 = len(c2_to_c1)
    res = {"train_rows": int(len(pos)),
           "pos_c1_unk": int((c1 == UNK_C1).sum()),
           "pos_c2_out_of_range": int(((c2 < 0) | (c2 >= n2)).sum()),
           "pos_c3_out_of_range": int(((c3 < 0) | (c3 >= n3)).sum())}
    ok = (c2 >= 0) & (c2 < n2)
    res["pos_c1_c2_band_mismatch"] = int((c2_to_c1[c2[ok]] != c1[ok]).sum())
    res["pos_in_singleton_c1"] = None
    if ok.all() and res["pos_c1_c2_band_mismatch"] == 0:
        sizes = np.bincount(c2_to_c1)
        res["pos_in_singleton_c1"] = int((sizes[c2_to_c1[c2]] == 1).sum())
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq", type=Path, required=True, help="SID 를 만든 C2 고정 RQ-VAE checkpoint")
    ap.add_argument("--exp", type=Path, required=True, help="후보 실험 폴더 (post_rqvae/ · candidate_1pos4neg_shuffled/)")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rqvae-code", type=Path, default=Path.home() / "minji/rqvae_uni_code_127ae7e/RQVAE",
                    help="RQ-VAE checkpoint 안 설정 객체를 읽는 데만 씀")
    a = ap.parse_args()
    if not 0 <= a.eps < 1:          # ε = 0: q₂ · q₃ 가 one-hot (대조 실험용)
        sys.exit("ε 는 0 이상 1 미만")
    if a.out.exists():
        sys.exit(f"이미 있음 (덮어쓰지 않음): {a.out}")
    if a.rqvae_code.exists():
        sys.path.insert(0, str(a.rqvae_code.resolve()))
    sid_path, train_path = a.exp / SID_REL, a.exp / TRAIN_REL
    for p in (sid_path, train_path):
        if not p.exists():
            sys.exit(f"없음: {p}")

    cb, centers, rq_info = load_rq(a.rq, a.variant)
    n2, n3 = centers.shape[0], cb.shape[0]
    sid = pd.read_parquet(sid_path, columns=["c1", "c2", "c3"])
    head = {lv: int(sid[lv].max()) + 1 for lv in ("c1", "c2", "c3")}
    print(f"SID {sid_path}: head 크기 (최댓값 + 1) {head}")
    if head["c2"] != n2 or head["c3"] != n3:
        sys.exit(f"Transformer head 크기 (c2 {head['c2']}, c3 {head['c3']}) 와 코드북 (C2 {n2}, C3 {n3}) 이 다름")
    c2c1 = c2_to_c1_from_sid(sid, n2)

    chk = train_positive_check(train_path, c2c1, n3)
    print("Train 정답 점검:", chk)
    if chk["pos_c1_unk"] or chk["pos_c2_out_of_range"] or chk["pos_c3_out_of_range"] or chk["pos_c1_c2_band_mismatch"]:
        sys.exit("Train 정답 중 q 를 정할 수 없는 행이 있음 (위 숫자). 임의로 처리하지 않고 멈춤")

    q3, m3 = build_q_c3(cb, a.eps)
    q2, m2 = build_q_c2(centers, c2c1, a.eps)
    check_q(q3, a.eps)
    check_q(q2, a.eps, c2c1)

    a.out.mkdir(parents=True)
    np.save(a.out / "q_c2.npy", q2)
    np.save(a.out / "q_c3.npy", q3)
    np.save(a.out / "c2_to_c1.npy", c2c1)
    meta = {"eps": a.eps, "variant": a.variant,
            "inputs": {"rq": str(a.rq), "rq_sha256_16": sha(a.rq), "sid": str(sid_path), "sid_sha256_16": sha(sid_path),
                       "train": str(train_path), "train_sha256_16": sha(train_path)},
            "rq": rq_info, "head_size": head,
            "c3": m3, "c2": {**m2, "num_singleton_c1": len(m2["singleton_c1"])},
            "train_positive_check": chk,
            "q_c3_offdiag_max": float((q3 - np.diag(np.diag(q3))).max()),
            "q_c2_offdiag_max": float((q2 - np.diag(np.diag(q2))).max())}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"τ₃ = {m3['tau']:.6g} · C2 τ 카테고리 {len(m2['tau_by_c1'])}개 · C2 1개뿐인 카테고리 {len(m2['singleton_c1'])}개 "
          f"({m2['singleton_c1']}) · 그 카테고리가 정답인 Train 행 {chk['pos_in_singleton_c1']:,}")
    print(f"저장: {a.out}")


if __name__ == "__main__":
    main()
