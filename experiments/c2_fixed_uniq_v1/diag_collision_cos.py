"""0단계 진단: 학습된 C2 고정 RQ-VAE 에서, (c1, c2, c3) 가 같은 Train 기사 쌍(충돌 쌍)의 z 코사인을 잰다.

기존 uniq 손실은 충돌 쌍의 cos(z_a, z_b) 가 margin(0.5) 보다 클 때만 벌점을 준다.
충돌 쌍 대부분이 cos <= 0.5 라면 "충돌해도 벌점이 0" 이라는 설명이 맞다.

UNI 코드의 RQVAE/ 폴더 안에서 실행한다 (modules · data 를 import 하기 위해).

    cd <UNI_DIR>/RQVAE
    python <이 파일> --checkpoint <rqvae 결과>/checkpoint_best_rec.pt \
        --input-dir <rqvae_inputs> --c2-dir <c2_fixed_v1>/<변형> \
        --code-dir <repo>/experiments/c2_fixed_center_v1 --out-json <결과 json>

출력 (화면 + json)
  - 충돌 쌍 수, 충돌률 (gen_sid 와 같은 정의)
  - 충돌 쌍 cos 분포 (분위수), cos <= margin 인 비율 (= 기존 손실로는 벌점 0 인 쌍)
  - 기존 uniq 손실 값 (Train 전체 충돌 쌍 기준 평균 hinge)
  - 비교용: 같은 (c1, c2) 이지만 c3 가 다른 쌍의 cos 분포 (표본)
  - |q3| (공통 성분) 와 |z - q3| (기사만의 차이) 크기
읽기만 하고 아무것도 고치지 않는다.
"""
import argparse
import json
import sys
from pathlib import Path


def quantiles(v):
    import numpy as np
    if len(v) == 0:
        return {}
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    return {f"q{int(q * 100):02d}": float(np.quantile(v, q)) for q in qs} | {"mean": float(np.mean(v))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--c2-dir", required=True)
    ap.add_argument("--code-dir", required=True, help="c2fixed_rqvae.py 가 있는 폴더 (experiments/c2_fixed_center_v1)")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--margin", type=float, default=None, help="기본: checkpoint 설정의 uniqueness_margin")
    ap.add_argument("--sample-pairs", type=int, default=20000, help="비교용 (같은 c1·c2, 다른 c3) 쌍 표본 수")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    sys.path.insert(0, a.code_dir)

    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    import c2fixed_rqvae as C

    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = dict(ck["model_config"])
    if cfg.get("model") != "c2_fixed_center_v1":
        raise SystemExit(f"C2 고정 모델 checkpoint 가 아닙니다: {cfg.get('model')}")
    c2_dir = Path(a.c2_dir).resolve()
    if cfg.get("c2_variant") != c2_dir.name:
        raise SystemExit(f"checkpoint 변형 {cfg.get('c2_variant')} != --c2-dir {c2_dir.name}")
    centers = np.load(c2_dir / "c2_centers.npy")
    kw = {k: cfg[k] for k in ["input_dim", "embed_dim", "hidden_dims", "num_categories", "c2_codebook_size",
                              "c3_codebook_size", "codebook_normalize", "codebook_sim_vq", "codebook_mode",
                              "lambda_rec", "lambda_cb", "lambda_com", "lambda_uniq", "uniqueness_margin"]}
    model = C.C2FixedRqVae(**kw, c2_centers=centers, c2_info={"c2_dir": str(c2_dir), "c2_variant": c2_dir.name})
    model.load_state_dict(ck["model"], strict=True)
    model.to(dev).eval()
    margin = cfg["uniqueness_margin"] if a.margin is None else a.margin

    C.C2_CONFIG.update({"centers": centers, "train_c2": str(c2_dir / "article_c2.parquet"),
                        "validation_c2": str(c2_dir / "new_article_c2.parquet")})
    ds = C.C2FixedArticleDataset(str(Path(a.input_dir).resolve()), split="train")
    zs, q3s, ids = [], [], []
    with torch.inference_mode():
        for b in DataLoader(ds, batch_size=a.batch_size, shuffle=False):
            x, cat = b["x"].to(dev).float(), b["category_id"].to(dev)
            o = model.get_semantic_ids(x, cat)
            zs.append(o.z.float().cpu())
            q3s.append(o.q3.float().cpu())
            ids.append(o.sem_ids.cpu())
    z = torch.cat(zs).numpy()
    q3 = torch.cat(q3s).numpy()
    sid = torch.cat(ids).numpy().astype(np.int64)
    n = len(z)
    zn = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)

    # 충돌 쌍: (c1, c2, c3) 같은 모든 쌍
    key3 = (sid[:, 0] * 1000 + sid[:, 1]) * 10000 + sid[:, 2]
    order = np.argsort(key3, kind="stable")
    ks = key3[order]
    bounds = np.flatnonzero(np.diff(ks)) + 1
    groups = np.split(order, bounds)
    cos_coll = []
    for g in groups:
        if len(g) < 2:
            continue
        s = zn[g] @ zn[g].T
        iu = np.triu_indices(len(g), 1)
        cos_coll.append(s[iu])
    cos_coll = np.concatenate(cos_coll) if cos_coll else np.zeros(0)
    in_coll = np.zeros(n, bool)
    for g in groups:
        if len(g) > 1:
            in_coll[g] = True

    # 비교: 같은 (c1, c2) · 다른 c3 쌍 표본
    rng = np.random.default_rng(0)
    key2 = sid[:, 0] * 1000 + sid[:, 1]
    by2 = {}
    for i, k in enumerate(key2):
        by2.setdefault(int(k), []).append(i)
    pools = [np.array(v) for v in by2.values() if len(v) > 1]
    sizes = np.array([len(p) for p in pools], float)
    cos_diff = []
    if len(pools):
        pick = rng.choice(len(pools), size=a.sample_pairs, p=sizes * (sizes - 1) / (sizes * (sizes - 1)).sum())
        for pi in pick:
            p = pools[pi]
            i, j = rng.choice(p, 2, replace=False)
            if sid[i, 2] != sid[j, 2]:
                cos_diff.append(float(zn[i] @ zn[j]))
    cos_diff = np.array(cos_diff)

    common = np.linalg.norm(q3, axis=1)
    own = np.linalg.norm(z - q3, axis=1)
    res = {
        "checkpoint": str(Path(a.checkpoint).resolve()), "checkpoint_epoch": ck.get("epoch"),
        "c2_variant": c2_dir.name, "margin": margin, "train_articles": int(n),
        "collision_rate": float(in_coll.mean()),
        "collision_pairs": int(len(cos_coll)),
        "collision_pair_cos": quantiles(cos_coll),
        "collision_pairs_cos_le_margin": float((cos_coll <= margin).mean()) if len(cos_coll) else None,
        "old_uniq_loss_all_pairs": float(np.clip(cos_coll - margin, 0, None).mean()) if len(cos_coll) else 0.0,
        "same_c1c2_diff_c3_cos_sample": quantiles(cos_diff),
        "norm_q3_common": quantiles(common),
        "norm_z_minus_q3_own": quantiles(own),
    }
    print(f"[DIAG] {c2_dir.name} · checkpoint epoch {res['checkpoint_epoch']} · Train {n:,} · 충돌률 {res['collision_rate']:.4f} · 충돌 쌍 {res['collision_pairs']:,}")
    cc = res["collision_pair_cos"]
    if cc:
        print(f"[DIAG] 충돌 쌍 cos: 5% {cc['q05']:.3f} · 25% {cc['q25']:.3f} · 중앙 {cc['q50']:.3f} · 75% {cc['q75']:.3f} · 95% {cc['q95']:.3f}")
        print(f"[DIAG] 충돌 쌍 중 cos <= {margin} (기존 손실로 벌점 0): {res['collision_pairs_cos_le_margin']:.1%}")
        print(f"[DIAG] 기존 uniq 손실 (모든 충돌 쌍 평균 hinge): {res['old_uniq_loss_all_pairs']:.4f}")
    cd = res["same_c1c2_diff_c3_cos_sample"]
    if cd:
        print(f"[DIAG] 비교: 같은 c1·c2, 다른 c3 쌍 cos 중앙 {cd['q50']:.3f} (표본 {len(cos_diff):,})")
    print(f"[DIAG] |q3| 중앙 {res['norm_q3_common']['q50']:.3f} · |z − q3| 중앙 {res['norm_z_minus_q3_own']['q50']:.3f}")
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[DIAG] 저장: {a.out_json}")
    print("DIAG_DONE")


if __name__ == "__main__":
    main()
