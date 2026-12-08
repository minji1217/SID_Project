"""사전 확인 5: 실제 데이터 1 epoch 스모크 결과로 연결을 확인한다 (스모크 폴더는 읽기만).

    cd <UNI_DIR>/RQVAE   (checkpoint 안의 modules.* 를 읽으려고)
    python <이 파일> --smoke-dir <스모크 OUT> --input-dir <rqvae_inputs> --c2-dir <c2_fixed_v1>/<변형> --code-dir <c2_fixed_center_v1 폴더>

  1. 학습 완료 · 지표(loss · rec · cb · com · uniq) 유한값 · c2fixed_check.json 통과
  2. Q3 초기화 = Train 기사 수 (Validation 안 씀)
  3. 학습 전(init_state) → 1 epoch 후: Encoder · Decoder · Q3 가 바뀜, C2 중심은 비트까지 같음
  4. 실제 Train 배치 1개로 backward: 기울기가 Encoder · Decoder · Q3 에 모두 0 이 아니게 흐름, C2 중심은 학습 대상 아님
  5. 저장 → 다시 읽기: 새 모델에 strict 로 넣으면 같은 SID · 같은 loss, optimizer 상태도 그대로 읽힘 (이어 학습 가능)
"""
import argparse
import io
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))


def main():
    ap = argparse.ArgumentParser()
    for k in ["--smoke-dir", "--input-dir", "--c2-dir", "--code-dir"]:
        ap.add_argument(k, required=True)
    ap.add_argument("--batch-size", type=int, default=256)
    a = ap.parse_args()
    sys.path.insert(0, a.code_dir)

    import numpy as np
    import pandas as pd
    import torch
    from torch.optim import AdamW
    from torch.utils.data import DataLoader

    import c2fixed_rqvae as C

    sd, inp, c2d = Path(a.smoke_dir), Path(a.input_dir), Path(a.c2_dir)
    fails = 0

    def chk(ok, msg):
        nonlocal fails
        print(("   통과  " if ok else "   실패  ") + msg, flush=True)
        fails += 0 if ok else 1

    # 1
    summ = json.loads((sd / "summary.json").read_text())
    chk(bool(summ.get("finished")), f"학습 완료 (epoch {summ.get('last_epoch')})")
    for f in ["metrics_train.csv", "metrics_validation.csv"]:
        m = pd.read_csv(sd / f)
        cols = [c for c in ["loss", "rec", "cb", "com", "uniq"] if c in m.columns]
        chk(len(m) > 0 and bool(np.isfinite(m[cols].to_numpy()).all()), f"{f}: {m[cols].iloc[-1].to_dict()} 유한값")
    rep = json.loads((sd / "c2fixed_check.json").read_text())
    chk(bool(rep.get("ok")), "c2fixed_check.json: 모든 checkpoint 에서 C2 중심 불변 · Q1/Q2 없음 · 학습 대상 encoder/decoder/quantizer_3")

    # 2
    n_train = len(pd.read_parquet(inp / "article_master.parquet", columns=["article_id"]))
    chk(int(rep["c3_init"]["articles"]) == n_train and int(rep["dataset_rows"]["train"]) == n_train,
        f"Q3 초기화 기사 {rep['c3_init']['articles']} = Train 기사 {n_train}")

    # 3
    centers = np.load(c2d / "c2_centers.npy").astype(np.float32)
    want = torch.from_numpy(centers)
    init = torch.load(sd / "init_state.pt", map_location="cpu", weights_only=False)["model"]
    ck = torch.load(sd / "checkpoint_final.pt", map_location="cpu", weights_only=False)
    fin = ck["model"]
    for g in ["encoder", "decoder", "quantizer_3"]:
        keys = [k for k in fin if k.startswith(g + ".")]
        diff = max(float((fin[k].float() - init[k].float()).abs().max()) for k in keys)
        chk(diff > 0, f"{g}: 1 epoch 동안 바뀜 (최대 변화 {diff:.2e})")
    chk(torch.equal(init["c2_centers"], want) and torch.equal(fin["c2_centers"], want),
        "C2 중심: 학습 전 = 1 epoch 후 = c2_centers.npy (비트까지 같음)")

    # 4
    cfg = ck["model_config"]
    kw = {k: cfg[k] for k in ["input_dim", "embed_dim", "hidden_dims", "num_categories", "c2_codebook_size",
                              "c3_codebook_size", "codebook_normalize", "codebook_sim_vq", "codebook_mode",
                              "lambda_rec", "lambda_cb", "lambda_com", "lambda_uniq", "uniqueness_margin"]}
    info = {"c2_dir": str(c2d), "c2_variant": c2d.name}

    def fresh():
        m = C.C2FixedRqVae(**kw, c2_centers=centers, c2_info=info)
        return m

    model = fresh()
    model.load_state_dict(fin, strict=True)
    C.C2_CONFIG.update({"centers": centers, "train_c2": str(c2d / "article_c2.parquet"),
                        "validation_c2": str(c2d / "new_article_c2.parquet")})
    ds = C.C2FixedArticleDataset(str(inp), split="train")
    batch = next(iter(DataLoader(ds, batch_size=a.batch_size, shuffle=False)))
    x, cat = batch["x"].float(), batch["category_id"]
    names = [n for n, _ in model.named_parameters()]
    chk(not any("c2_centers" in n for n in names) and not model.c2_centers.requires_grad,
        "C2 중심은 학습 파라미터가 아님 (buffer, requires_grad=False)")
    model.train()
    out = model(x, cat)
    out.loss.backward()
    lv, rv = out.loss.detach().item(), out.reconstruction_loss.detach().item()
    chk(math.isfinite(lv), f"배치 loss {lv:.6f} (rec {rv:.6f})")
    for g in ["encoder", "decoder", "quantizer_3"]:
        gn = sum(float(p.grad.norm()) for n, p in model.named_parameters() if n.startswith(g + ".") and p.grad is not None)
        chk(gn > 0 and math.isfinite(gn), f"{g}: 기울기 norm {gn:.3e}")
    chk(model.c2_centers.grad is None, "C2 중심: 기울기 없음")

    # 5
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        s1 = model.get_semantic_ids(x, cat).sem_ids
        l1 = float(model(x, cat).loss)
    buf = io.BytesIO()
    torch.save({"model": model.state_dict(), "model_config": model.config}, buf)
    buf.seek(0)
    re = torch.load(buf, map_location="cpu", weights_only=False)
    m2 = fresh()
    m2.load_state_dict(re["model"], strict=True)
    m2.eval()
    with torch.no_grad():
        s2 = m2.get_semantic_ids(x, cat).sem_ids
        l2 = float(m2(x, cat).loss)
    chk(torch.equal(s1, s2) and l1 == l2, f"저장 → 다시 읽기: SID 같음, loss 같음 ({l1:.6f})")
    # checkpoint 파일 그대로 읽은 모델과도 같아야 함
    m3 = fresh()
    m3.load_state_dict(torch.load(sd / "checkpoint_final.pt", map_location="cpu", weights_only=False)["model"], strict=True)
    m3.eval()
    with torch.no_grad():
        chk(torch.equal(m3.get_semantic_ids(x, cat).sem_ids, s1), "checkpoint_final.pt 를 새로 읽은 모델도 같은 SID")
    try:
        opt = AdamW(params=m3.parameters(), lr=1e-3)
        opt.load_state_dict(ck["optimizer"])
        n_state = len(opt.state)
        chk(n_state == len(list(m3.parameters())), f"optimizer 상태 읽힘 (파라미터 {n_state}개, 이어 학습 가능)")
    except Exception as e:  # noqa: BLE001
        chk(False, f"optimizer 상태 읽기 실패: {e}")
    print(f"\n{'SMOKE_VERIFY_PASSED' if fails == 0 else f'SMOKE_VERIFY_FAILED ({fails})'}")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
