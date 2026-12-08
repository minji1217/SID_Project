"""3단계: C2 고정 RQ-VAE 최종 checkpoint 로 Train · 새 기사 SID (c1, c2, c3, c4) 만들기 + SID 자체 평가.

UNI 코드(uniqueness-loss-experiment @ 127ae7e)의 RQVAE/ 폴더 안에서 실행한다 (run_c2fixed_sid.sh 가 부른다).

    cd <UNI_DIR>/RQVAE
    python <이 파일> --checkpoint <학습 폴더>/checkpoint_best_rec.pt --input-dir <rqvae_inputs> \
        --c2-dir <c2_fixed_v1>/<변형> --code-dir <이 폴더> --out-dir <새 폴더>

하는 일
  1. checkpoint 의 C2 중심 buffer 가 입력 c2_centers.npy 와 비트까지 같은지, 변형 이름이 같은지 확인 (다르면 멈춤)
  2. c1 = 카테고리, c2 = 1단계(Train) · 1b단계(새 기사)에서 고정한 값 그대로
     c3 = argmin_j ||Encoder(e5 - 중심[c2]) - Q3[j]||²  (eval 모드, fp32, 기존 generate_semantic_ids.py 와 같은 방식)
  3. c4 = (c1, c2, c3) 묶음 안 순번. Train 기사(article_master 순서) 먼저, 그다음 새 기사(1b 처리 순서 = 시각 순)
     기존 assign_disambiguation_c4 와 같은 groupby(sort=False).cumcount()
  4. SID 자체 평가 (sid_metrics.json)
     - 재구성: 기사별 ||e5 - x_hat||² 평균, x_hat = 중심 + Decoder(Q3[c3])   (원래 e5 공간에서 비교)
               '중심만' (x_hat = 중심) 값도 같이 → Decoder 가 더한 몫
               model.forward 의 reconstruction_loss 평균과 같은지 확인
     - 충돌률 (기존 정의: (c1, c2, c3) 가 같은 기사가 둘 이상인 기사 비율, keep=False), c4>0 비율, c4 최댓값
     - C2 · C3 사용 수, (c1, c2) 마다 쓴 C3 수, 큰 묶음, 충돌 쌍 수와 그중 같은 사건 쌍 비율
     - 새 기사 배정 방식별(기존 사건 / 새 사건 첫 기사 / 새 사건 뒤 기사) 수와 충돌률, <UNK> 기사 수

출력 (out-dir, 이미 있으면 멈춤)
  train_article_semantic_ids.parquet        Train 기사
  validation_article_semantic_ids.parquet   새 기사 (Validation 전용)
  article_semantic_ids.parquet              둘을 합친 것 = Transformer 입력 (article_id, c1, c2, c3, c4 + 참고 열)
  sid_metrics.json, largest_groups.csv, c1c2_c3_usage.csv, provenance.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

UNK = 0


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_c4(train_df, new_df):
    """Train 먼저, 그다음 새 기사 순서로 (c1, c2, c3) 묶음 안 순번. 기존 assign_disambiguation_c4 와 같은 식."""
    import numpy as np
    import pandas as pd
    allr = pd.concat([train_df, new_df], ignore_index=True)
    if allr["article_id"].duplicated().any():
        raise RuntimeError("Train 과 새 기사에 같은 article_id 가 있습니다 (새 기사는 Validation 전용이어야 함)")
    allr["c4"] = allr.groupby(["c1", "c2", "c3"], sort=False).cumcount().astype(np.int64)
    return allr


def sid_stats(a) -> dict:
    """기존 sid_quality.py 와 같은 정의 + 충돌 쌍."""
    import numpy as np
    n = len(a)
    if n == 0:
        return {"기사": 0}
    coll = a.duplicated(["c1", "c2", "c3"], keep=False)
    g = a.groupby(["c1", "c2", "c3"]).size()
    pairs = int((g * (g - 1) // 2).sum())
    # 충돌 쌍 중 같은 사건 쌍
    same_ev = 0
    for _, sz in a.groupby(["c1", "c2", "c3", "event_id"]).size().items():
        same_ev += int(sz * (sz - 1) // 2)
    return {
        "기사": int(n),
        "c1 종류": int(a.c1.nunique()), "c2 종류": int(a.c2.nunique()), "c3 종류": int(a.c3.nunique()),
        "(c1,c2) 조합": int(a[["c1", "c2"]].drop_duplicates().shape[0]),
        "(c1,c2,c3) 조합": int(g.shape[0]),
        "충돌률": float(coll.mean()),
        "c4>0 비율": float((a.c4 > 0).mean()),
        "c4 최댓값": int(a.c4.max()),
        "묶음 크기 최댓값": int(g.max()),
        "충돌 쌍": pairs,
        "충돌 쌍 중 같은 사건 비율": (same_ev / pairs) if pairs else None,
        "SID(c1,c2,c3,c4) 고유": bool(not a.duplicated(["c1", "c2", "c3", "c4"]).any()),
        "_c4 분포": {str(k): int(v) for k, v in a.c4.clip(upper=10).value_counts().sort_index().items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--input-dir", required=True, help="rqvae_inputs (article_master, validation_article_master, article_embeddings.npy)")
    ap.add_argument("--c2-dir", required=True, help="c2_fixed_v1/<변형>")
    ap.add_argument("--code-dir", required=True, help="c2fixed_rqvae.py 가 있는 폴더")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    sys.path.insert(0, a.code_dir)

    out = Path(a.out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"[멈춤] 출력 폴더가 이미 있습니다 (덮어쓰지 않음): {out}")

    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader

    import c2fixed_rqvae as C

    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    ckpt_p, c2_dir, inp = Path(a.checkpoint).resolve(), Path(a.c2_dir).resolve(), Path(a.input_dir).resolve()

    # ---- 1. checkpoint · C2 중심 확인
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = dict(ck["model_config"])
    if cfg.get("model") != "c2_fixed_center_v1":
        raise SystemExit(f"[멈춤] C2 고정 모델 checkpoint 가 아닙니다: model={cfg.get('model')}")
    if cfg.get("c2_variant") != c2_dir.name:
        raise SystemExit(f"[멈춤] checkpoint 의 C2 변형 {cfg.get('c2_variant')} != --c2-dir {c2_dir.name}")
    centers = np.load(c2_dir / "c2_centers.npy")
    want = torch.from_numpy(centers.astype(np.float32))
    buf = ck["model"]["c2_centers"].float()
    if not torch.equal(buf, want):
        raise SystemExit("[멈춤] checkpoint 의 C2 중심 buffer 가 c2_centers.npy 와 다릅니다")
    if C.array_sha256(centers.astype(np.float32)) != cfg.get("c2_centers_sha256"):
        raise SystemExit("[멈춤] C2 중심 해시가 checkpoint 기록과 다릅니다")
    bad = [k for k in ck["model"] if k.startswith(("quantizer_1", "quantizer_2"))]
    if bad:
        raise SystemExit(f"[멈춤] checkpoint 에 Q1 · Q2 가 있습니다: {bad}")

    kw = {k: cfg[k] for k in ["input_dim", "embed_dim", "hidden_dims", "num_categories", "c2_codebook_size",
                              "c3_codebook_size", "codebook_normalize", "codebook_sim_vq", "codebook_mode",
                              "lambda_rec", "lambda_cb", "lambda_com", "lambda_uniq", "uniqueness_margin"]}
    model = C.C2FixedRqVae(**kw, c2_centers=centers, c2_info={"c2_dir": str(c2_dir), "c2_variant": c2_dir.name})
    model.load_state_dict(ck["model"], strict=True)
    model.to(dev).eval()
    print(f"[SID] checkpoint {ckpt_p.name} (epoch {ck.get('epoch')}) · C2 {c2_dir.name} · 중심 확인 통과 · {dev}",
          flush=True)

    # ---- 2. 데이터 (학습과 같은 Dataset 클래스: C2 파일과 article_master 대조 포함)
    C.C2_CONFIG.update({"centers": centers, "train_c2": str(c2_dir / "article_c2.parquet"),
                        "validation_c2": str(c2_dir / "new_article_c2.parquet")})
    ds = {s: C.C2FixedArticleDataset(str(inp), split=s) for s in ["train", "validation"]}

    @torch.inference_mode()
    def run(dataset):
        dl = DataLoader(dataset, batch_size=a.batch_size, shuffle=False, num_workers=0)
        ids, c3s, rec, base, rec_fwd = [], [], [], [], 0.0
        for b in dl:
            x, cat = b["x"].to(dev).float(), b["category_id"].to(dev)
            o = model.get_semantic_ids(x, cat)
            if not torch.equal(o.sem_ids[:, :2], cat.long()):
                raise RuntimeError("c1 · c2 가 입력과 다릅니다")
            x_hat = o.center + model.decode(o.q3)          # 원래 e5 공간 복원 = 중심 + r_hat
            rec.append(((x - x_hat) ** 2).sum(-1).cpu())
            base.append(((x - o.center) ** 2).sum(-1).cpu())
            rec_fwd += float(model(x, cat).reconstruction_loss) * x.shape[0]
            ids.append(b["article_id"] if not torch.is_tensor(b["article_id"]) else b["article_id"].cpu())
            c3s.append(o.sem_ids[:, 2].cpu())
        rec, base = torch.cat(rec).numpy(), torch.cat(base).numpy()
        aid = np.concatenate([np.asarray(i) for i in ids])
        return aid, torch.cat(c3s).numpy().astype(np.int64), rec, base, rec_fwd / len(dataset)

    res = {}
    for s, d in ds.items():
        aid, c3, rec, base, rec_fwd = run(d)
        am = d.article_master
        if not (aid.astype(np.int64) == am["article_id"].astype(np.int64).to_numpy()).all():
            raise RuntimeError(f"{s}: DataLoader 순서가 article_master 와 다릅니다")
        if not np.isclose(rec.mean(), rec_fwd, rtol=1e-4, atol=1e-6):
            raise RuntimeError(f"{s}: 재구성 두 계산이 다릅니다 {rec.mean()} vs {rec_fwd}")
        res[s] = dict(c3=c3, rec=rec, base=base, rec_fwd=rec_fwd)
        print(f"[SID] {s}: {len(c3):,}개 · 재구성 {rec.mean():.6f} (중심만 {base.mean():.6f})", flush=True)

    # ---- 3. 표 만들기
    tm = ds["train"].article_master
    train_df = pd.DataFrame({
        "article_id": tm["article_id"].astype(np.int64).to_numpy(),
        "embedding_row": tm["embedding_row"].astype(np.int64).to_numpy(),
        "event_id": pd.read_parquet(c2_dir / "article_c2.parquet", columns=["article_id", "event_id"])
                      .set_index("article_id").loc[tm["article_id"].to_numpy(), "event_id"].astype(np.int64).to_numpy(),
        "split": "train",
        "c1": ds["train"].c1, "c2": ds["train"].c2, "c3": res["train"]["c3"],
        "how": "train",
        "rec": res["train"]["rec"],
    })
    vm = ds["validation"].article_master
    nac = pd.read_parquet(c2_dir / "new_article_c2.parquet")
    nae = pd.read_parquet(c2_dir.parent / "shared" / "new_article_events.parquet",
                          columns=["article_id", "process_order"])
    nac = nac.merge(nae, on="article_id", how="left", validate="1:1")
    if nac["process_order"].isna().any():
        raise RuntimeError("new_article_events 에 처리 순서가 없는 새 기사가 있습니다")
    val_df = pd.DataFrame({
        "article_id": vm["article_id"].astype(np.int64).to_numpy(),
        "embedding_row": vm["embedding_row"].astype(np.int64).to_numpy(),
        "split": "validation",
        "c1": ds["validation"].c1, "c2": ds["validation"].c2, "c3": res["validation"]["c3"],
        "rec": res["validation"]["rec"],
    }).merge(nac[["article_id", "event_id", "how", "process_order", "c2"]].rename(columns={"c2": "_c2"}),
             on="article_id", how="left", validate="1:1")
    if (val_df["_c2"] != val_df["c2"]).any():
        raise RuntimeError("새 기사 C2 가 1b 결과와 다릅니다")
    val_df = (val_df.sort_values("process_order", kind="stable").drop(columns=["_c2"]).reset_index(drop=True))
    val_df["event_id"] = val_df["event_id"].astype(np.int64)
    val_df = val_df[["article_id", "embedding_row", "event_id", "split", "c1", "c2", "c3", "how", "rec",
                     "process_order"]]

    allr = assign_c4(train_df, val_df)
    c4 = dict(zip(allr["article_id"], allr["c4"]))
    train_df["c4"] = train_df["article_id"].map(c4).astype(np.int64)
    val_df["c4"] = val_df["article_id"].map(c4).astype(np.int64)
    if allr.duplicated(["c1", "c2", "c3", "c4"]).any():
        raise RuntimeError("SID (c1, c2, c3, c4) 가 겹칩니다")

    # ---- 4. 평가
    m = {"checkpoint": str(ckpt_p), "checkpoint_epoch": ck.get("epoch"), "c2_variant": c2_dir.name,
         "c3_init": None, "rows": {"train": len(train_df), "validation": len(val_df), "all": len(allr)}}
    init_p = ckpt_p.parent / "init_state.pt"
    if init_p.exists():
        m["c3_init"] = torch.load(init_p, map_location="cpu", weights_only=False).get("c3_init")
    m["재구성 (||e5 - (중심 + r_hat)||² 기사 평균)"] = {
        s: {"x_hat=중심+r_hat": float(r["rec"].mean()), "x_hat=중심만": float(r["base"].mean()),
            "model.forward 같은 값": float(r["rec_fwd"]),
            "Decoder 가 줄인 비율": float(1 - r["rec"].mean() / r["base"].mean()) if r["base"].mean() > 0 else None}
        for s, r in res.items()}
    m["충돌 (기존 정의)"] = {"train": sid_stats(train_df), "validation(새 기사)": sid_stats(val_df),
                         "전체": sid_stats(allr)}
    # 새 기사만 놓고 보면 Train 기사와 겹치는 것도 충돌이다 → 새 기사가 들어간 묶음 기준
    g_all = allr.groupby(["c1", "c2", "c3"])["article_id"].transform("size")
    m["새 기사 중 Train 또는 다른 새 기사와 (c1,c2,c3) 가 같은 비율"] = float((g_all[allr.split == "validation"] > 1).mean()) \
        if (allr.split == "validation").any() else None
    m["배정 방식별 (새 기사)"] = {}
    for h, sub in allr[allr.split == "validation"].groupby("how"):
        gs = g_all.loc[sub.index]
        m["배정 방식별 (새 기사)"][h] = {"기사": int(len(sub)), "c4>0 비율": float((sub.c4 > 0).mean()),
                                    "전체 기준 충돌 비율": float((gs > 1).mean()),
                                    "재구성 평균": float(sub.rec.mean())}
    m["<UNK> 기사"] = {"train": int((train_df.c1 == UNK).sum()), "validation": int((val_df.c1 == UNK).sum())}
    m["코드 사용"] = {
        "C2 쓴 수 / 128": {s: int(df.c2.nunique()) for s, df in [("train", train_df), ("validation", val_df), ("all", allr)]},
        "C3 쓴 수 / 512": {s: int(df.c3.nunique()) for s, df in [("train", train_df), ("validation", val_df), ("all", allr)]},
    }
    u = allr.groupby(["c1", "c2"]).agg(articles=("article_id", "size"), events=("event_id", "nunique"),
                                       c3_used=("c3", "nunique")).reset_index()
    u["articles_per_c3"] = u.articles / u.c3_used
    m["(c1,c2) 마다 쓴 C3 수"] = {"묶음 수": int(len(u)), "평균": float(u.c3_used.mean()),
                              "중앙값": float(u.c3_used.median()), "최소": int(u.c3_used.min()),
                              "최대": int(u.c3_used.max()), "C3 하나만 쓴 (c1,c2)": int((u.c3_used == 1).sum())}
    grp = allr.groupby(["c1", "c2", "c3"]).agg(
        size=("article_id", "size"), events=("event_id", "nunique"),
        train=("split", lambda s: int((s == "train").sum())),
        validation=("split", lambda s: int((s == "validation").sum())),
        article_ids=("article_id", lambda s: " ".join(map(str, list(s)[:20])))).reset_index()
    grp = grp.sort_values(["size", "c1", "c2", "c3"], ascending=[False, True, True, True])
    m["큰 묶음 상위 10"] = grp.head(10).drop(columns=["article_ids"]).to_dict(orient="records")
    m["c4 어휘"] = {"c4 최댓값": int(allr.c4.max()), "필요한 c4 크기 (최댓값+1)": int(allr.c4.max()) + 1}

    # ---- 5. 쓰기
    out.mkdir(parents=True, exist_ok=True)
    cols = ["article_id", "embedding_row", "event_id", "split", "c1", "c2", "c3", "c4", "how"]
    train_df[cols].to_parquet(out / "train_article_semantic_ids.parquet", index=False)
    val_df[cols + ["process_order"]].to_parquet(out / "validation_article_semantic_ids.parquet", index=False)
    allr[cols].to_parquet(out / "article_semantic_ids.parquet", index=False)
    grp.head(200).to_csv(out / "largest_groups.csv", index=False)
    u.to_csv(out / "c1c2_c3_usage.csv", index=False)
    (out / "sid_metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    prov = {"checkpoint": str(ckpt_p), "checkpoint_sha256": file_sha256(ckpt_p),
            "c2_dir": str(c2_dir), "input_dir": str(inp),
            "inputs_sha256": {f: file_sha256(p) for f, p in {
                "article_master.parquet": inp / "article_master.parquet",
                "validation_article_master.parquet": inp / "validation_article_master.parquet",
                "c2_centers.npy": c2_dir / "c2_centers.npy",
                "article_c2.parquet": c2_dir / "article_c2.parquet",
                "new_article_c2.parquet": c2_dir / "new_article_c2.parquet"}.items()},
            "precision": "fp32, model.eval()", "c4_order": "train(article_master 순서) -> 새 기사(process_order)"}
    (out / "provenance.json").write_text(json.dumps(prov, ensure_ascii=False, indent=2), encoding="utf-8")

    s = m["충돌 (기존 정의)"]
    print(f"[SID] 충돌률 train {s['train']['충돌률']:.4f} · 새 기사 {s['validation(새 기사)'].get('충돌률', float('nan')):.4f}"
          f" · 전체 {s['전체']['충돌률']:.4f} · c4 최댓값 {m['c4 어휘']['c4 최댓값']}", flush=True)
    print(f"[SID] C3 사용 {m['코드 사용']['C3 쓴 수 / 512']} · <UNK> {m['<UNK> 기사']}", flush=True)
    print(f"SID_C2FIXED_COMPLETE  {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
