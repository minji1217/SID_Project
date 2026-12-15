"""q 표 ↔ SID 번호 ↔ RQ-VAE 코드북의 '번호 순서' 가 서로 맞는지 점검 (읽기만, 학습 없음).

    cd ~/minji/SID_tune
    python sid_order_check.py --rq <C2 고정 RQ-VAE checkpoint_best_rec.pt> --variant a0p5_g1 \
        --exp <후보 실험 폴더> --input-dir <rqvae_inputs> --c2-dir <c2_fixed_v1/<변형>> --q-dir <q 폴더> \
        [--rqvae-code ~/minji/rqvae_uni_code_127ae7e/RQVAE] [--out <결과.json>]

왜: q₃[y] 는 'C3 코드북 y 번째 줄' 과의 거리로 만든다. Transformer 의 C3 번호 y 가 정말 그 줄이어야 소프트 타깃이 맞다.
(C2 도 같음: SID C2 번호 k = C2 중심 k 번째 줄)

확인
  1. q 를 만들 때 읽은 C2 중심 (checkpoint buffer) = c2_centers.npy (비트 단위)
  2. Transformer 가 쓰는 SID 의 c2 = 1단계 C2 파일(article_c2 · new_article_c2)의 c2
  3. SID 의 c3 = argmin_j ||Encoder(e5 − 중심[c2]) − 코드북[j]||²  (q 를 만들 때 쓴 코드북 그대로, 기사 전체)
     · 대조: 중심 번호를 한 칸 밀거나 코드북 줄 순서를 뒤집으면 일치율이 크게 떨어져야 함 (점검이 민감한지)
  4. q 폴더의 q_c2 · q_c3 · c2_to_c1 = 지금 코드북 · SID 로 다시 만든 표, meta 의 입력 해시 = 지금 파일
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
SOFT = HERE.parent / "soft_target_v1"
sys.path.insert(0, str(SOFT))
from soft_target import build_q_c2, build_q_c3  # noqa: E402
import precompute_soft_targets as P  # noqa: E402

TIE = 1e-4      # 1등 · 2등 거리 차이가 이보다 작으면 fp32 동점 근처 (SID 생성 시험과 같은 기준)


def encoder_fn(sd: dict):
    """checkpoint 의 encoder.mlp.<i> 선형층을 순서대로 (사이에 ReLU). SID 생성 시험(test_gen_sid)과 같은 계산."""
    idx = sorted(int(m.group(1)) for k in sd if (m := re.fullmatch(r"encoder\.mlp\.(\d+)\.weight", k)))
    if not idx:
        sys.exit("checkpoint 에 encoder.mlp.<i>.weight 가 없음")
    W = [sd[f"encoder.mlp.{i}.weight"].double().numpy() for i in idx]
    B = [sd[f"encoder.mlp.{i}.bias"].double().numpy() if f"encoder.mlp.{i}.bias" in sd else None for i in idx]

    def f(x):
        for j, (w, b) in enumerate(zip(W, B)):
            x = x @ w.T + (b if b is not None else 0)
            if j < len(W) - 1:
                x = np.maximum(x, 0)
        return x
    return f


def nearest(z: np.ndarray, cb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = (z ** 2).sum(1, keepdims=True) - 2 * z @ cb.T + (cb ** 2).sum(1)[None]
    s = np.partition(d, 1, axis=1)[:, :2]
    return d.argmin(1), np.abs(s[:, 1] - s[:, 0])


def embedding_rows(sid: pd.DataFrame, inp: Path) -> np.ndarray:
    if "embedding_row" in sid.columns:
        return sid.embedding_row.to_numpy().astype(np.int64)
    parts = []
    for f in ("article_master.parquet", "validation_article_master.parquet"):
        p = inp / f
        if p.exists():
            d = pd.read_parquet(p)
            if "embedding_row" in d.columns:
                parts.append(d[["article_id", "embedding_row"]])
    if not parts:
        sys.exit("SID 파일 · article master 어디에도 embedding_row 가 없음")
    m = pd.concat(parts).drop_duplicates("article_id").set_index("article_id").embedding_row
    r = m.reindex(sid.article_id.astype(np.int64)).to_numpy()
    if np.isnan(r.astype(float)).any():
        sys.exit("embedding_row 를 찾지 못한 기사가 있음")
    return r.astype(np.int64)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--c2-dir", type=Path, required=True)
    ap.add_argument("--q-dir", type=Path, required=True)
    ap.add_argument("--rqvae-code", type=Path, default=Path.home() / "minji/rqvae_uni_code_127ae7e/RQVAE")
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.out and a.out.exists():
        sys.exit(f"이미 있음 (덮어쓰지 않음): {a.out}")
    if a.rqvae_code.exists():
        sys.path.insert(0, str(a.rqvae_code.resolve()))
    res, ok = {}, True

    cb, centers, info = P.load_rq(a.rq, a.variant)               # q 를 만들 때와 같은 함수 · 같은 값
    if info["sim_vq"] or info["normalize"]:
        sys.exit("codebook sim_vq · normalize 가 켜진 모델은 이 점검이 다루지 않음 (Encoder 출력 변환이 달라짐)")
    sd = torch.load(a.rq, map_location="cpu", weights_only=False)["model"]
    enc = encoder_fn(sd)

    # 1. C2 중심
    want = np.load(a.c2_dir / "c2_centers.npy").astype(np.float32)
    c1ok = want.shape == centers.shape and np.array_equal(want, centers.astype(np.float32))
    res["1_c2_centers_same"] = bool(c1ok)
    print(f"1. q 에 쓴 C2 중심 = c2_centers.npy {want.shape}: {'같음' if c1ok else '다름!'}")
    ok &= c1ok

    # 2. SID c2 = 1단계 C2 파일
    sid_path = a.exp / P.SID_REL
    sid = pd.read_parquet(sid_path)
    ref = pd.concat([pd.read_parquet(a.c2_dir / f, columns=["article_id", "c2"])
                     for f in ("article_c2.parquet", "new_article_c2.parquet") if (a.c2_dir / f).exists()])
    ref = ref.drop_duplicates("article_id").set_index("article_id").c2
    got = ref.reindex(sid.article_id.astype(np.int64))
    have = got.notna().to_numpy()
    mism2 = int((got[have].astype(np.int64).to_numpy() != sid.c2.to_numpy()[have]).sum())
    res["2_c2"] = {"articles": int(len(sid)), "with_c2_file": int(have.sum()), "mismatch": mism2}
    print(f"2. SID c2 = 1단계 C2 파일: 기사 {len(sid):,} 중 C2 파일에 있는 {int(have.sum()):,}개, 다른 기사 {mism2}개")
    ok &= mism2 == 0 and have.all()

    # 3. c3 다시 계산 (+ 대조 두 가지)
    rows = embedding_rows(sid, a.input_dir)
    emb = np.load(a.input_dir / "article_embeddings.npy", mmap_mode="r")
    c2, c3 = sid.c2.to_numpy().astype(np.int64), sid.c3.to_numpy().astype(np.int64)
    n2 = centers.shape[0]
    hit, tie_miss, hard_miss, hit_shift, hit_rev = 0, 0, 0, 0, 0
    for s in range(0, len(sid), a.chunk):
        sl = slice(s, s + a.chunk)
        x = np.asarray(emb[rows[sl]], dtype=np.float64)
        y, gap = nearest(enc(x - centers[c2[sl]]), cb)
        m = y == c3[sl]
        hit += int(m.sum())
        tie_miss += int((~m & (gap < TIE)).sum())
        hard_miss += int((~m & (gap >= TIE)).sum())
        ys, _ = nearest(enc(x - centers[(c2[sl] + 1) % n2]), cb)
        hit_shift += int((ys == c3[sl]).sum())
        yr, _ = nearest(enc(x - centers[c2[sl]]), cb[::-1])
        hit_rev += int((yr == c3[sl]).sum())
    n = len(sid)
    res["3_c3"] = {"articles": n, "match": hit, "tie_mismatch": tie_miss, "hard_mismatch": hard_miss,
                   "control_c2_shift_match_rate": hit_shift / n, "control_codebook_reversed_match_rate": hit_rev / n}
    print(f"3. SID c3 = 코드북 argmin: {hit:,}/{n:,} 같음 · 동점 근처 차이 {tie_miss} · 진짜 차이 {hard_miss}")
    print(f"   대조: C2 중심 번호를 한 칸 밀면 일치 {hit_shift / n:.1%} · 코드북 줄 순서를 뒤집으면 일치 {hit_rev / n:.1%}")
    ok &= hard_miss == 0
    sens = hit_shift / n < 0.9 and hit_rev / n < 0.9
    if not sens:
        print("   주의: 대조 일치율이 높음 (점검이 순서 차이를 잘 못 가려냄)")

    # 4. q 폴더가 지금 파일로 다시 만든 것과 같은지
    meta = json.loads((a.q_dir / "meta.json").read_text(encoding="utf-8"))
    c2c1_now = P.c2_to_c1_from_sid(sid[["c1", "c2", "c3"]], n2)
    c2c1_saved = np.load(a.q_dir / "c2_to_c1.npy")
    q3_now, _ = build_q_c3(cb, meta["eps"])
    q2_now, _ = build_q_c2(centers, c2c1_now, meta["eps"])
    d3 = float(np.abs(q3_now - np.load(a.q_dir / "q_c3.npy")).max())
    d2 = float(np.abs(q2_now - np.load(a.q_dir / "q_c2.npy")).max())
    sha_ok = {"rq": P.sha(a.rq) == meta["inputs"]["rq_sha256_16"], "sid": P.sha(sid_path) == meta["inputs"]["sid_sha256_16"]}
    q_ok = np.array_equal(c2c1_now, c2c1_saved) and d3 <= 1e-12 and d2 <= 1e-12 and all(sha_ok.values())
    res["4_q"] = {"eps": meta["eps"], "c2_to_c1_same": bool(np.array_equal(c2c1_now, c2c1_saved)),
                  "q_c3_max_abs_diff": d3, "q_c2_max_abs_diff": d2, "input_sha_same": sha_ok}
    print(f"4. q 폴더 (ε={meta['eps']}) = 지금 다시 만든 표: c2→c1 {'같음' if res['4_q']['c2_to_c1_same'] else '다름'} · "
          f"q₃ 최대 차이 {d3:.1e} · q₂ 최대 차이 {d2:.1e} · 입력 해시 {sha_ok}")
    ok &= q_ok
    res["ok"] = bool(ok)
    res["control_sensitive"] = bool(sens)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"저장: {a.out}")
    print("SID_ORDER_OK" if ok else "SID_ORDER_PROBLEM")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
