"""기울기(gradient) 진단: 랭킹 로스와 보조 CE 가 파라미터를 같은 방향으로 미는지, 얼마나 세게 미는지.

    cd ~/minji/yeomin_code_22028ba/Transformer
    python grad_diag.py --ym . --config <기준 transformer.gin> --sid-path <SID> --soft-dir <q 폴더> \
        [--checkpoint <checkpoint_best.pt>] --batches 50 --lams 0.001,0.01,0.1,0.3 --out <결과.json>

학습은 하지 않는다 (optimizer step 없음). Train 배치 N 개에서, 같은 forward 하나로 네 로스의 기울기를 따로 구한다.
  L_rank (기존 랭킹 로스) · CE₁ · CE₂ · CE₃ (정답 후보 하나, train_soft.py 와 같은 SoftTargetLoss)
파라미터 묶음(임베딩 · encoder · decoder · c1/c2/c3 head · 기타)마다
  - 기울기 크기 ||g||
  - 랭킹 기울기와의 cos (1 = 같은 방향, 0 = 무관, 음수 = 반대 방향)
λ 마다
  - ||λ·g_aux|| / ||g_rank|| (보조 쪽이 랭킹 쪽보다 몇 배 센지)
  - 학습 때처럼 합친 기울기 전체 크기에 clip(1.0) 을 걸면 랭킹 쪽이 몇 배로 줄어드는지
--checkpoint 가 없으면 seed 초기 가중치 (train.seed, 학습 시작 때와 같은 초기화).
배치 순서는 --seed 로 고정한 섞기 (모델 비교 때 같은 배치를 쓰도록).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gin
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SOFT = HERE.parent / "soft_target_v1"
sys.path.insert(0, str(SOFT))
from soft_target import FullLogitCapture, SoftTargetLoss  # noqa: E402

PIECES = ["rank", "ce1", "ce2", "ce3", "aux"]


def group_of(name: str) -> str:
    if name.endswith("_embedding") or "_embedding." in name or name.startswith(("c1_emb", "c2_emb", "c3_emb", "c4_emb")):
        return "임베딩"
    for g in ("encoder", "decoder", "c1_head", "c2_head", "c3_head"):
        if name.startswith(g + ".") or name == g:
            return g
    return "기타"


def flat(grads, params, idx) -> torch.Tensor:
    return torch.cat([(grads[i] if grads[i] is not None else torch.zeros_like(params[i])).reshape(-1) for i in idx])


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    na, nb = a.norm(), b.norm()
    return float((a @ b) / (na * nb)) if na > 0 and nb > 0 else float("nan")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--sid-path", required=True)
    ap.add_argument("--soft-dir", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--batches", type=int, default=50)
    ap.add_argument("--lams", default="0.001,0.01,0.05,0.1,0.3,0.5")
    ap.add_argument("--seed", type=int, default=0, help="배치 섞기 seed (모델 비교 때 같게)")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.out and a.out.exists():
        sys.exit(f"이미 있음 (덮어쓰지 않음): {a.out}")
    lams = [float(x) for x in a.lams.split(",")]

    sys.path.insert(0, str(a.ym.resolve()))
    import train_transformer as base   # 여민 모듈
    sys.path.insert(0, str(SOFT))
    import train_soft as TS
    TS.base = base                     # train_soft 의 gin 읽기 함수가 여민 모듈을 쓰도록
    load_q, train_kwargs_from_gin = TS.load_q, TS.train_kwargs_from_gin
    gin.parse_config_file(str(a.config))
    base.inject_sid_vocab_sizes(base.resolve_sid_path(a.sid_path))
    kw = train_kwargs_from_gin()
    if "test" in Path(str(kw["train_path"])).name.lower():
        sys.exit("train_path 가 test 파일입니다")

    base.set_seed(kw["seed"])
    device = base.get_device()
    model = base.NewsEncoderDecoderTransformer().to(device)
    src = "seed 초기 가중치"
    if a.checkpoint:
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        src = f"{a.checkpoint} (epoch {ck.get('epoch')})"
    q2, q3, meta = load_q(a.soft_dir.resolve())
    capture = FullLogitCapture(model)
    loss_fn = SoftTargetLoss(base.TransformerLoss(), q2, q3, lam=1.0).to(device)
    print(f"모델: {src} · q: ε={meta['eps']} · 장치 {device}")

    from torch.utils.data import DataLoader
    ds = base.NewsSequenceDataset(parquet_path=str(base.resolve_path(kw["train_path"])))
    gen = torch.Generator().manual_seed(a.seed)
    dl = DataLoader(ds, batch_size=kw["batch_size"], shuffle=True, generator=gen, num_workers=0,
                    collate_fn=base.collate_news_sequences)

    names, params = zip(*[(n, p) for n, p in model.named_parameters() if p.requires_grad])
    groups: dict[str, list[int]] = {}
    for i, n in enumerate(names):
        groups.setdefault(group_of(n), []).append(i)
    groups["전체"] = list(range(len(params)))
    print("파라미터 묶음: " + " · ".join(f"{g} {sum(params[i].numel() for i in idx):,}" for g, idx in groups.items()))

    model.train()          # 학습 때와 같은 모드 (dropout 이 있으면 한 forward 의 같은 mask 를 네 로스가 공유)
    rec = {g: {"norm": {p: [] for p in PIECES}, "cos": {p: [] for p in PIECES[1:]}} for g in groups}
    lam_rec = {lam: {"ratio": [], "rank_scale_after_clip": [], "cos_rank_total": []} for lam in lams}
    vals = {p: [] for p in PIECES}
    for bi, batch in enumerate(dl):
        if bi >= a.batches:
            break
        out = model(history_sids=batch["history_sids"].to(device), history_mask=batch["history_mask"].to(device),
                    candidate_sids=batch["candidate_sids"].to(device))
        labels = batch["candidate_labels"].to(device)
        lo = loss_fn(candidate_scores=out.candidate_scores, candidate_labels=labels,
                     candidate_sids=batch["candidate_sids"].to(device), logits=capture.pop())
        rank = loss_fn.base(candidate_scores=out.candidate_scores, candidate_labels=labels).total_loss  # 학습 때 L_rank
        L = {"rank": rank, "ce1": lo.aux_c1, "ce2": lo.aux_c2, "ce3": lo.aux_c3}
        G = {}
        for k in ("rank", "ce1", "ce2", "ce3"):
            G[k] = torch.autograd.grad(L[k], params, retain_graph=True, allow_unused=True)
            vals[k].append(float(L[k]))
        vals["aux"].append(vals["ce1"][-1] + vals["ce2"][-1] + vals["ce3"][-1])
        if bi == 0:   # 자체 점검: 따로 구한 기울기 합 = 학습 때 쓰는 전체 로스(λ=1)의 기울기
            gt = flat(torch.autograd.grad(lo.total_loss, params, retain_graph=True, allow_unused=True), params, groups["전체"])
            gs = sum(flat(G[k], params, groups["전체"]) for k in ("rank", "ce1", "ce2", "ce3"))
            err = float((gt - gs).norm() / gt.norm())
            if err > 1e-4:
                sys.exit(f"기울기 나누기 점검 실패 (상대 오차 {err:.2e})")
            print(f"자체 점검: 네 기울기의 합 = 전체 로스 기울기 (상대 오차 {err:.1e})")
        for g, idx in groups.items():
            v = {k: flat(G[k], params, idx) for k in ("rank", "ce1", "ce2", "ce3")}
            v["aux"] = v["ce1"] + v["ce2"] + v["ce3"]
            for k in PIECES:
                rec[g]["norm"][k].append(float(v[k].norm()))
            for k in PIECES[1:]:
                rec[g]["cos"][k].append(cos(v["rank"], v[k]))
            if g == "전체":
                for lam in lams:
                    tot = v["rank"] + lam * v["aux"]
                    tn = float(tot.norm())
                    lam_rec[lam]["ratio"].append(float((lam * v["aux"]).norm() / v["rank"].norm()))
                    lam_rec[lam]["rank_scale_after_clip"].append(min(1.0, a.clip / tn) if tn > 0 else 1.0)
                    lam_rec[lam]["cos_rank_total"].append(cos(v["rank"], tot))
        del G
    n = len(vals["rank"])
    if n == 0:
        sys.exit("배치가 없음")
    m = lambda xs: float(np.nanmean(xs))
    sd = lambda xs: float(np.nanstd(xs))
    res = {"model": src, "batches": n, "eps": meta["eps"], "loss_mean": {k: m(v) for k, v in vals.items()},
           "groups": {g: {"norm_mean": {k: m(v) for k, v in r["norm"].items()},
                          "cos_with_rank_mean": {k: m(v) for k, v in r["cos"].items()},
                          "cos_with_rank_sd": {k: sd(v) for k, v in r["cos"].items()}} for g, r in rec.items()},
           "lambda": {str(l): {k: m(v) for k, v in r.items()} for l, r in lam_rec.items()}}

    print(f"\n배치 {n}개 평균 로스: " + " · ".join(f"{k} {v:.4f}" for k, v in res["loss_mean"].items()))
    print(f"\n{'묶음':>8} | {'||g_rank||':>10} {'||g_CE1||':>10} {'||g_CE2||':>10} {'||g_CE3||':>10} | "
          f"{'cos(rank,CE1)':>13} {'cos(rank,CE2)':>13} {'cos(rank,CE3)':>13} {'cos(rank,합)':>12}")
    for g, r in res["groups"].items():
        nm, cs = r["norm_mean"], r["cos_with_rank_mean"]
        print(f"{g:>8} | {nm['rank']:>10.4g} {nm['ce1']:>10.4g} {nm['ce2']:>10.4g} {nm['ce3']:>10.4g} | "
              f"{cs['ce1']:>13.3f} {cs['ce2']:>13.3f} {cs['ce3']:>13.3f} {cs['aux']:>12.3f}")
    print(f"\n{'λ':>6} | {'||λ·g_aux|| / ||g_rank||':>24} | {'clip 뒤 랭킹 기울기 배율':>22} | {'cos(rank, 합친 기울기)':>20}")
    for l, r in res["lambda"].items():
        print(f"{l:>6} | {r['ratio']:>24.3f} | {r['rank_scale_after_clip']:>22.3f} | {r['cos_rank_total']:>20.3f}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n저장: {a.out}")
    print("GRAD_DIAG_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
