"""여민 Transformer 학습(train_transformer.py)에 소프트 타깃 보조 로스만 더한 학습.

    cd ~/minji/yeomin_code_22028ba/Transformer
    python ~/minji/soft_target_v1/train_soft.py --ym . --config <gin> --sid-path <SID> --soft-dir <q 폴더> --lam 0.3

- 여민 코드는 고치지 않는다. 모델 · 데이터 · 랭킹 로스 · 지표 · checkpoint 저장은 여민 모듈을 import 해서 그대로 쓴다.
- 아래 train_one_epoch · evaluate · train 은 여민 train_transformer.py 의 같은 함수를 복사해, 로스 부분만 바꿨다
  (호출 순서 · 난수 사용 순서 그대로. --lam 0 이면 여민 학습과 같은 checkpoint 가 나오는지 시험으로 확인).
- epoch 선택: Validation Top-1 최고 (여민과 같음). 로그의 loss 는 보조 로스를 포함한 값.
- gin 은 기준 실험과 같은 파일을 쓴다 (train.* · 모델 설정). λ 와 q 표는 gin 이 아니라 인자로 받는다
  → test 예측은 여민 predict_sid.py 를 그대로 쓴다 (파라미터가 늘지 않아 checkpoint 가 그대로 읽힘).
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import gin
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from soft_target import FullLogitCapture, SoftTargetLoss  # noqa: E402

base = None   # 여민 train_transformer 모듈 (main 에서 import)


def _aux_zero() -> dict:
    return {"aux_c1_sum": 0.0, "aux_c2_sum": 0.0, "aux_c3_sum": 0.0}


def _aux_add(aux: dict, loss_output, batch_size: int) -> None:
    aux["aux_c1_sum"] += loss_output.aux_c1.item() * batch_size
    aux["aux_c2_sum"] += loss_output.aux_c2.item() * batch_size
    aux["aux_c3_sum"] += loss_output.aux_c3.item() * batch_size


def _finalize(metrics: dict, aux: dict, loss_fn: SoftTargetLoss) -> dict:
    out = base.finalize_metrics(metrics=metrics, loss_fn=loss_fn)   # 여민 지표 (total_loss = 랭킹만)
    n = out["num_impressions"]
    for k in ("c1", "c2", "c3"):
        out[f"aux_{k}"] = aux[f"aux_{k}_sum"] / n
    out["total_loss"] = out["total_loss"] + loss_fn.lam * (out["aux_c1"] + out["aux_c2"] + out["aux_c3"])
    return out


def _print_aux(split: str, m: dict, lam: float) -> None:
    print(f"{split} Soft aux | λ={lam} | C1={m['aux_c1']:.6f} | C2={m['aux_c2']:.6f} | C3={m['aux_c3']:.6f}")


def _step(model, capture, loss_fn, batch, device):
    history_sids = batch["history_sids"].to(device, non_blocking=True)
    history_mask = batch["history_mask"].to(device, non_blocking=True)
    candidate_sids = batch["candidate_sids"].to(device, non_blocking=True)
    candidate_labels = batch["candidate_labels"].to(device, non_blocking=True)
    model_output = model(history_sids=history_sids, history_mask=history_mask, candidate_sids=candidate_sids)
    loss_output = loss_fn(candidate_scores=model_output.candidate_scores, candidate_labels=candidate_labels,
                          candidate_sids=candidate_sids, logits=capture.pop())
    return model_output, loss_output, candidate_labels


def train_one_epoch(model, capture, loss_fn, dataloader, optimizer, device, gradient_clip_norm=1.0) -> dict:
    model.train()
    metrics = base.create_metric_dict()
    aux = _aux_zero()
    for batch in dataloader:
        optimizer.zero_grad(set_to_none=True)
        model_output, loss_output, candidate_labels = _step(model, capture, loss_fn, batch, device)
        loss_output.total_loss.backward()
        if gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip_norm)
        optimizer.step()
        base.update_metrics(metrics=metrics, loss_output=loss_output, model_output=model_output,
                            candidate_labels=candidate_labels)
        _aux_add(aux, loss_output, model_output.candidate_scores.shape[0])
    return _finalize(metrics, aux, loss_fn)


@torch.no_grad()
def evaluate(model, capture, loss_fn, dataloader, device) -> dict:
    model.eval()
    metrics = base.create_metric_dict()
    aux = _aux_zero()
    for batch in dataloader:
        model_output, loss_output, candidate_labels = _step(model, capture, loss_fn, batch, device)
        base.update_metrics(metrics=metrics, loss_output=loss_output, model_output=model_output,
                            candidate_labels=candidate_labels)
        _aux_add(aux, loss_output, model_output.candidate_scores.shape[0])
    return _finalize(metrics, aux, loss_fn)


def load_q(soft_dir: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    meta = json.loads((soft_dir / "meta.json").read_text(encoding="utf-8"))
    q2, q3 = np.load(soft_dir / "q_c2.npy"), np.load(soft_dir / "q_c3.npy")
    for name, q in (("q_c2", q2), ("q_c3", q3)):
        if q.ndim != 2 or q.shape[0] != q.shape[1] or np.abs(q.sum(1) - 1).max() > 1e-6:
            raise ValueError(f"{name} 표가 올바르지 않음: {q.shape}")
    return q2, q3, meta


def train(*, lam: float, soft_dir: Path, train_path: str, validation_path: str, save_dir: str,
          batch_size: int, num_epochs: int, learning_rate: float, weight_decay: float,
          gradient_clip_norm, num_workers: int, seed: int, early_stopping_patience,
          keep_epoch_ckpt: bool = False) -> None:
    from torch.optim import AdamW
    from torch.utils.data import DataLoader

    base.set_seed(seed)
    device = base.get_device()
    print()
    print("Transformer Training (soft target auxiliary loss)")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_path = base.resolve_path(train_path)
    validation_path = base.resolve_path(validation_path)
    save_dir = base.resolve_path(save_dir)
    print("Train path      :", train_path)
    print("Validation path :", validation_path)
    print("Save directory  :", save_dir)
    if not train_path.exists():
        raise FileNotFoundError(f"Train file not found:\n{train_path}")
    if not validation_path.exists():
        raise FileNotFoundError(f"Validation file not found:\n{validation_path}")

    q2, q3, meta = load_q(soft_dir)
    print(f"Soft target: {soft_dir} · ε={meta['eps']} · τ₃={meta['c3']['tau']:.6g} · λ={lam}")

    train_dataset = base.NewsSequenceDataset(parquet_path=str(train_path))
    validation_dataset = base.NewsSequenceDataset(parquet_path=str(validation_path))
    print("Train samples      :", f"{len(train_dataset):,}")
    print("Validation samples :", f"{len(validation_dataset):,}")

    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              collate_fn=base.collate_news_sequences, pin_memory=(device.type == "cuda"))
    validation_loader = DataLoader(dataset=validation_dataset, batch_size=batch_size, shuffle=False,
                                   num_workers=num_workers, collate_fn=base.collate_news_sequences,
                                   pin_memory=(device.type == "cuda"))

    model = base.NewsEncoderDecoderTransformer().to(device)
    capture = FullLogitCapture(model)
    loss_fn = SoftTargetLoss(base.TransformerLoss(), q2, q3, lam).to(device)
    if model.c2_head.out_features != q2.shape[0] or model.c3_head.out_features != q3.shape[0]:
        raise ValueError(f"head 크기 (c2 {model.c2_head.out_features}, c3 {model.c3_head.out_features}) 와 "
                         f"q 표 ({q2.shape[0]}, {q3.shape[0]}) 가 다름")

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    total_parameters = sum(p.numel() for p in model.parameters())
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total parameters     :", f"{total_parameters:,}")
    print("Trainable parameters :", f"{trainable_parameters:,}")

    print()
    print("Before Training")
    m = evaluate(model, capture, loss_fn, validation_loader, device)
    base.print_metrics("Validation", m)
    _print_aux("Validation", m, lam)

    best_validation_top1 = -float("inf")
    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "soft_config.json").write_text(json.dumps(
        {"lam": lam, "soft_dir": str(soft_dir), "eps": meta["eps"], "tau_c3": meta["c3"]["tau"],
         "q_inputs": meta["inputs"]}, indent=2, ensure_ascii=False), encoding="utf-8")

    epoch = 0
    validation_loss = float("inf")
    validation_top1 = 0.0
    history = []
    for epoch in range(1, num_epochs + 1):
        print()
        print(f"Epoch {epoch}/{num_epochs}")
        train_metrics = train_one_epoch(model, capture, loss_fn, train_loader, optimizer, device, gradient_clip_norm)
        base.print_metrics("Train", train_metrics)
        _print_aux("Train", train_metrics, lam)
        validation_metrics = evaluate(model, capture, loss_fn, validation_loader, device)
        base.print_metrics("Validation", validation_metrics)
        _print_aux("Validation", validation_metrics, lam)
        validation_loss = validation_metrics["total_loss"]
        validation_top1 = validation_metrics["top1_accuracy"]
        history.append({"epoch": epoch, **{f"train_{k}": train_metrics[k] for k in
                                           ("top1_accuracy", "preference_loss", "aux_c1", "aux_c2", "aux_c3")},
                        **{f"val_{k}": validation_metrics[k] for k in
                           ("top1_accuracy", "preference_loss", "aux_c1", "aux_c2", "aux_c3")}})
        (save_dir / "epoch_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        # epoch 마다 저장은 기본으로 끔 (디스크 절약). 다시 읽는 곳이 없고, 저장 여부는 학습 계산 · 난수에 영향 없음
        if keep_epoch_ckpt:
            base.save_checkpoint(path=save_dir / f"checkpoint_epoch_{epoch}.pt", model=model, optimizer=optimizer,
                                 epoch=epoch, validation_loss=validation_loss, validation_top1_accuracy=validation_top1)
        if validation_top1 > best_validation_top1:          # 여민과 같은 기준: Validation Top-1
            best_validation_top1 = validation_top1
            best_validation_loss = validation_loss
            epochs_without_improvement = 0
            base.save_checkpoint(path=save_dir / "checkpoint_best.pt", model=model, optimizer=optimizer,
                                 epoch=epoch, validation_loss=validation_loss,
                                 validation_top1_accuracy=validation_top1)
            print(f"✓ Best checkpoint updated (Validation Top-1={best_validation_top1:.4%}, "
                  f"Loss={best_validation_loss:.6f})")
        else:
            epochs_without_improvement += 1
            print("Validation Top-1 did not improve.")
        if early_stopping_patience is not None and epochs_without_improvement >= early_stopping_patience:
            print(f"Early stopping. No validation Top-1 improvement for {early_stopping_patience} epochs.")
            break

    base.save_checkpoint(path=save_dir / "checkpoint_final.pt", model=model, optimizer=optimizer, epoch=epoch,
                         validation_loss=validation_loss, validation_top1_accuracy=validation_top1)
    print()
    print("Training Finished")
    print("Best validation Top-1:", f"{best_validation_top1:.4%}")
    print("Loss at best checkpoint:", f"{best_validation_loss:.6f}")
    print("Best checkpoint:", save_dir / "checkpoint_best.pt")


def train_kwargs_from_gin() -> dict:
    """gin 의 train.* 바인딩을 읽는다. 바인딩이 없으면 여민 train() 의 기본값 (여민 학습과 같은 값)."""
    sig = inspect.signature(base.train)
    kw = {}
    for name, p in sig.parameters.items():
        try:
            kw[name] = gin.query_parameter(f"train.{name}")
        except ValueError:
            if p.default is inspect.Parameter.empty:
                raise ValueError(f"gin 에 train.{name} 이 없음")
            kw[name] = p.default
    return kw


def main(argv=None) -> None:
    global base
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym", type=Path, required=True, help="여민 코드의 Transformer 폴더")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--sid-path", type=str, required=True)
    ap.add_argument("--soft-dir", type=Path, required=True)
    ap.add_argument("--lam", type=float, required=True)
    ap.add_argument("--keep-epoch-ckpt", action="store_true", help="epoch 마다 checkpoint_epoch_<n>.pt 도 저장 (기본: 저장 안 함)")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(a.ym.resolve()))
    import train_transformer as ym_train   # 여민 모듈 (gin 등록 포함)
    base = ym_train
    print("Gin config:", a.config)
    gin.parse_config_file(str(a.config))
    base.inject_sid_vocab_sizes(base.resolve_sid_path(a.sid_path))
    train(lam=a.lam, soft_dir=a.soft_dir.resolve(), keep_epoch_ckpt=a.keep_epoch_ckpt, **train_kwargs_from_gin())


if __name__ == "__main__":
    main()
