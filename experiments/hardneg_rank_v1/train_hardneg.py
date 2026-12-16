"""여민 Transformer 학습(train_transformer.py)에서 순위 로스만 hard-negative 가중 로스로 바꾼 학습.

    cd ~/minji/yeomin_code_22028ba/Transformer
    python <코드 폴더>/experiments/hardneg_rank_v1/train_hardneg.py --ym . --config <gin> --sid-path <SID> --gamma 1

- 여민 코드는 고치지 않는다. 모델 · 데이터 · 지표 · checkpoint 저장은 여민 모듈을 import 해서 그대로 쓴다.
- 학습 루프는 soft_target_v1/train_soft.py 와 같은 구조(여민 train 을 복사, 로스만 바꿈). 보조 로스는 없다.
- γ = 0 이면 여민 학습과 같은 checkpoint 가 나오는지 시험으로 확인한다.
- epoch 선택: Validation Top-1 최고 (여민과 같음). 로그의 loss 는 가중 로스, plain 은 가중치 없는 기존 로스.
- 모델 파라미터가 늘지 않으므로 test 예측은 여민 predict_sid.py 를 그대로 쓴다.
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import gin
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hardneg_rank import NUM_LEVELS, HardNegRankLoss  # noqa: E402

base = None   # 여민 train_transformer 모듈 (main 에서 import)


def _extra_zero() -> dict:
    return {"plain_sum": 0.0, "w_sum": 0.0, "share_sum": torch.zeros(NUM_LEVELS + 1)}


def _extra_add(ex: dict, lo, b: int) -> None:
    ex["plain_sum"] += lo.plain_loss.item() * b
    ex["w_sum"] += lo.mean_neg_weight.item() * b
    ex["share_sum"] += lo.share_sim.cpu() * b


def _finalize(metrics: dict, ex: dict, loss_fn) -> dict:
    out = base.finalize_metrics(metrics=metrics, loss_fn=loss_fn)
    n = out["num_impressions"]
    out["plain_loss"] = ex["plain_sum"] / n
    out["mean_neg_weight"] = ex["w_sum"] / n
    out["neg_sim_share"] = [round(float(x) / n, 6) for x in ex["share_sum"]]
    return out


def _print_extra(split: str, m: dict, gamma: float) -> None:
    sh = " · ".join(f"{x:.3f}" for x in m["neg_sim_share"])
    print(f"{split} HardNeg | γ={gamma} | plain={m['plain_loss']:.6f} | mean w={m['mean_neg_weight']:.4f} | "
          f"오답 sim 0·⅓·⅔·1 비율={sh}")


def _step(model, loss_fn, batch, device):
    history_sids = batch["history_sids"].to(device, non_blocking=True)
    history_mask = batch["history_mask"].to(device, non_blocking=True)
    candidate_sids = batch["candidate_sids"].to(device, non_blocking=True)
    candidate_labels = batch["candidate_labels"].to(device, non_blocking=True)
    model_output = model(history_sids=history_sids, history_mask=history_mask, candidate_sids=candidate_sids)
    loss_output = loss_fn(candidate_scores=model_output.candidate_scores, candidate_labels=candidate_labels,
                          candidate_sids=candidate_sids)
    return model_output, loss_output, candidate_labels


def train_one_epoch(model, loss_fn, dataloader, optimizer, device, gradient_clip_norm=1.0) -> dict:
    model.train()
    metrics = base.create_metric_dict()
    ex = _extra_zero()
    for batch in dataloader:
        optimizer.zero_grad(set_to_none=True)
        model_output, loss_output, candidate_labels = _step(model, loss_fn, batch, device)
        loss_output.total_loss.backward()
        if gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip_norm)
        optimizer.step()
        base.update_metrics(metrics=metrics, loss_output=loss_output, model_output=model_output,
                            candidate_labels=candidate_labels)
        _extra_add(ex, loss_output, model_output.candidate_scores.shape[0])
    return _finalize(metrics, ex, loss_fn)


@torch.no_grad()
def evaluate(model, loss_fn, dataloader, device) -> dict:
    model.eval()
    metrics = base.create_metric_dict()
    ex = _extra_zero()
    for batch in dataloader:
        model_output, loss_output, candidate_labels = _step(model, loss_fn, batch, device)
        base.update_metrics(metrics=metrics, loss_output=loss_output, model_output=model_output,
                            candidate_labels=candidate_labels)
        _extra_add(ex, loss_output, model_output.candidate_scores.shape[0])
    return _finalize(metrics, ex, loss_fn)


def train(*, gamma: float, train_path: str, validation_path: str, save_dir: str,
          batch_size: int, num_epochs: int, learning_rate: float, weight_decay: float,
          gradient_clip_norm, num_workers: int, seed: int, early_stopping_patience,
          keep_epoch_ckpt: bool = False) -> None:
    from torch.optim import AdamW
    from torch.utils.data import DataLoader

    base.set_seed(seed)
    device = base.get_device()
    print()
    print("Transformer Training (hard-negative weighted ranking loss)")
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
    print(f"Hard-negative: w = 1 + γ · sim, γ={gamma}")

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
    loss_fn = HardNegRankLoss(base.TransformerLoss(), gamma).to(device)

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    total_parameters = sum(p.numel() for p in model.parameters())
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total parameters     :", f"{total_parameters:,}")
    print("Trainable parameters :", f"{trainable_parameters:,}")

    print()
    print("Before Training")
    m = evaluate(model, loss_fn, validation_loader, device)
    base.print_metrics("Validation", m)
    _print_extra("Validation", m, gamma)

    best_validation_top1 = -float("inf")
    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "hardneg_config.json").write_text(json.dumps(
        {"gamma": gamma, "weight": "w = 1 + gamma * sim (negatives only)",
         "sim": "SID prefix match levels / 3 (c1, c2, c3)"}, indent=2, ensure_ascii=False), encoding="utf-8")

    epoch = 0
    validation_loss = float("inf")
    validation_top1 = 0.0
    history = []
    keys = ("top1_accuracy", "preference_loss", "plain_loss", "mean_neg_weight", "neg_sim_share")
    for epoch in range(1, num_epochs + 1):
        print()
        print(f"Epoch {epoch}/{num_epochs}")
        train_metrics = train_one_epoch(model, loss_fn, train_loader, optimizer, device, gradient_clip_norm)
        base.print_metrics("Train", train_metrics)
        _print_extra("Train", train_metrics, gamma)
        validation_metrics = evaluate(model, loss_fn, validation_loader, device)
        base.print_metrics("Validation", validation_metrics)
        _print_extra("Validation", validation_metrics, gamma)
        validation_loss = validation_metrics["total_loss"]
        validation_top1 = validation_metrics["top1_accuracy"]
        history.append({"epoch": epoch, **{f"train_{k}": train_metrics[k] for k in keys},
                        **{f"val_{k}": validation_metrics[k] for k in keys}})
        (save_dir / "epoch_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        # epoch 마다 저장은 기본으로 끔 (디스크 절약). 저장 여부는 학습 계산 · 난수에 영향 없음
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
    ap.add_argument("--gamma", type=float, required=True)
    ap.add_argument("--keep-epoch-ckpt", action="store_true", help="epoch 마다 checkpoint_epoch_<n>.pt 도 저장 (기본: 저장 안 함)")
    a = ap.parse_args(argv)
    if not a.gamma >= 0:
        ap.error("--gamma 는 0 이상")
    sys.path.insert(0, str(a.ym.resolve()))
    import train_transformer as ym_train   # 여민 모듈 (gin 등록 포함)
    base = ym_train
    print("Gin config:", a.config)
    gin.parse_config_file(str(a.config))
    base.inject_sid_vocab_sizes(base.resolve_sid_path(a.sid_path))
    train(gamma=a.gamma, keep_epoch_ckpt=a.keep_epoch_ckpt, **train_kwargs_from_gin())


if __name__ == "__main__":
    main()
