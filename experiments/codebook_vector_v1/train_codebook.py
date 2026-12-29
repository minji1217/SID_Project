"""여민 Transformer 학습을 그대로 부르되, c2 · c3 번호의 벡터만 RQ-VAE 코드북 벡터로 바꾼 학습.

    cd ~/minji/yeomin_code_22028ba/Transformer
    python <코드 폴더>/experiments/codebook_vector_v1/train_codebook.py --ym . --config <gin> --sid-path <SID> \
        --mode init|freeze --codebooks <codebooks.npz>

- 여민 코드 파일은 고치지 않는다. 학습 루프 · 데이터 · 로스 · 지표 · epoch 선택은 여민 train() 그대로다.
- 이 프로세스 안에서만 세 가지를 바꿔 끼운다: 모델 만들기(표 바꾸기), 저장(기준과 같은 모양으로), 지표 출력(epoch 기록).
- epoch 마다 저장하는 파일은 기본으로 만들지 않는다 (디스크 절약, 학습 계산과 무관).
- 예측은 여민 predict_sid.py 를 그대로 쓴다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import gin
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from codebook_model import MODES, apply_codebooks, export_state_dict  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym", type=Path, required=True, help="여민 코드의 Transformer 폴더")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--sid-path", required=True)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--codebooks", type=Path, help="make_codebooks.py 가 만든 npz (none 이 아니면 필수)")
    ap.add_argument("--keep-epoch-ckpt", action="store_true")
    a = ap.parse_args()
    if a.mode != "none" and a.codebooks is None:
        ap.error("--codebooks 가 필요함")
    books = dict(np.load(a.codebooks)) if a.mode != "none" else None

    sys.path.insert(0, str(a.ym.resolve()))
    import train_transformer as base
    gin.parse_config_file(str(a.config))
    base.inject_sid_vocab_sizes(base.resolve_sid_path(a.sid_path))
    save_dir = base.resolve_path(gin.query_parameter("train.save_dir"))
    save_dir.mkdir(parents=True, exist_ok=True)

    make_model, save, show = base.NewsEncoderDecoderTransformer, base.save_checkpoint, base.print_metrics
    history: list[dict] = []

    def codebook_model():
        model = make_model()
        info = apply_codebooks(model, a.mode, books)
        (save_dir / "codebook_config.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Codebook:", json.dumps(info, ensure_ascii=False))
        return model

    def save_checkpoint(path, model, **kw):
        if Path(path).name.startswith("checkpoint_epoch_") and not a.keep_epoch_ckpt:
            return
        save(path=path, model=SimpleNamespace(state_dict=lambda: export_state_dict(model)), **kw)

    def print_metrics(split, m):
        show(split, m)
        if split == "Train":
            history.append({"epoch": len(history) + 1})
        if history:                                         # 학습 전 Validation 은 기록하지 않음
            history[-1].update({f"{'train' if split == 'Train' else 'val'}_{k}": m[k] for k in ("top1_accuracy", "preference_loss")})
        if history and split == "Validation":
            (save_dir / "epoch_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            sys.stdout.flush()

    base.NewsEncoderDecoderTransformer = codebook_model
    base.save_checkpoint = save_checkpoint
    base.print_metrics = print_metrics
    base.train()


if __name__ == "__main__":
    main()
