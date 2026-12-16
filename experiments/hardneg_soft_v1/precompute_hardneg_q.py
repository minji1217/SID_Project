"""학습 전에 한 번: hard-negative 방향 q₂ (128×128) · q₃ (512×512) 를 만든다. 방식은 hardneg_q.py 설명 참고.

    cd ~/minji/SID_tune
    python <코드 폴더>/experiments/hardneg_soft_v1/precompute_hardneg_q.py --mode flip \
        --rq  data/output/rqvae/c2fixed_a0p5_g1_lu0.05_m0.5_s42/checkpoint_best_rec.pt \
        --exp data/output/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42 \
        --variant a0p5_g1 --eps 0.1 --out data/output/hardneg_soft_v1/flip/q_a0p5_g1_eps0.1

입력 읽기 · 점검은 soft_target_v1/precompute_soft_targets.py 의 함수를 그대로 쓴다 (그 파일은 고치지 않음).
출력 형식도 같다: q_c2.npy · q_c3.npy (float64), c2_to_c1.npy, meta.json
→ soft_target_v1 의 train_soft.py · run_soft_target.sh (PHASE=select) 가 그대로 읽는다. --out 이 있으면 멈춘다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "soft_target_v1"))
from hardneg_q import MODES, build_q_c2_mode, build_q_c3_mode, check_q_mode  # noqa: E402
from precompute_soft_targets import (SID_REL, TRAIN_REL, c2_to_c1_from_sid, load_rq, sha,  # noqa: E402
                                     train_positive_check)
from soft_target import sq_dist  # noqa: E402


def c3_share(codebook: np.ndarray, q3: np.ndarray, eps: float) -> dict:
    """확인용: 정답 C3 마다, 거리 순으로 가까운 10% · 먼 10% 코드가 받은 ε 몫의 평균 (방향이 맞는지 보는 숫자)."""
    d = sq_dist(codebook)
    n = d.shape[0]
    m = max(1, int(np.floor(0.1 * (n - 1) + 1e-12)))
    near, far = [], []
    for y in range(n):
        others = np.array([k for k in range(n) if k != y])
        order = others[np.lexsort((others, d[y, others]))]
        near.append(q3[y, order[:m]].sum() / eps)
        far.append(q3[y, order[-m:]].sum() / eps)
    return {"codes_each": m, "near10": float(np.mean(near)), "far10": float(np.mean(far))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=MODES, help="flip: exp(+d/τ) · far: 가까운 K 개 0, 나머지 균등")
    ap.add_argument("--near-frac", type=float, default=0.1, help="far 에서 0 을 줄 가까운 코드 비율 (기본 0.1)")
    ap.add_argument("--rq", type=Path, required=True)
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rqvae-code", type=Path, default=Path.home() / "minji/rqvae_uni_code_127ae7e/RQVAE")
    a = ap.parse_args()
    if not 0 < a.eps < 1:
        sys.exit("ε 는 0 초과 1 미만 (ε = 0 은 방향이 없는 one-hot 이라 이 스크립트 대상이 아님)")
    if not 0 < a.near_frac < 1:
        sys.exit("--near-frac 는 0 초과 1 미만")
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

    q3, m3 = build_q_c3_mode(cb, a.eps, a.mode, a.near_frac)
    q2, m2 = build_q_c2_mode(centers, c2c1, a.eps, a.mode, a.near_frac)
    check_q_mode(q3, a.eps, m3["onehot_codes"])
    check_q_mode(q2, a.eps, m2["onehot_c2"], c2c1)

    a.out.mkdir(parents=True)
    np.save(a.out / "q_c2.npy", q2)
    np.save(a.out / "q_c3.npy", q3)
    np.save(a.out / "c2_to_c1.npy", c2c1)
    off3 = q3 - np.diag(np.diag(q3))
    meta_share = c3_share(cb, q3, a.eps)
    meta = {"experiment": "hardneg_soft_v1", "mode": a.mode,
            "near_frac": a.near_frac if a.mode == "far" else None,
            "eps": a.eps, "variant": a.variant,
            "inputs": {"rq": str(a.rq), "rq_sha256_16": sha(a.rq), "sid": str(sid_path), "sid_sha256_16": sha(sid_path),
                       "train": str(train_path), "train_sha256_16": sha(train_path)},
            "rq": rq_info, "head_size": head,
            "c3": m3, "c2": {**m2, "num_singleton_c1": len(m2["singleton_c1"])},
            "train_positive_check": chk,
            "q_c3_offdiag_max": float(off3.max()),
            "q_c2_offdiag_max": float((q2 - np.diag(np.diag(q2))).max()),
            "c3_eps_share": meta_share}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"mode {a.mode} · ε {a.eps} · τ₃ = {m3['tau']:.6g}"
          + (f" · C3 에서 0 을 받는 가까운 코드 {m3['near_k']}개" if a.mode == "far" else "")
          + f" · C2 one-hot 행 {len(m2['onehot_c2'])}개 (C2 1개뿐인 C1 {len(m2['singleton_c1'])}개 포함)")
    print(f"q₃ 대각 밖 최댓값 {meta['q_c3_offdiag_max']:.6g} · q₂ 대각 밖 최댓값 {meta['q_c2_offdiag_max']:.6g}")
    print(f"C3 의 ε 몫 (행 평균): 정답과 가까운 10% 코드 {meta_share['near10']:.2%} · 먼 10% 코드 {meta_share['far10']:.2%}")
    print(f"저장: {a.out}")


if __name__ == "__main__":
    main()
