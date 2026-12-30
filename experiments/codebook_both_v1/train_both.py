"""실험 3 학습. codebook_vector_v1/train_codebook.py 를 그대로 부르고, 모델에 끼우는 부분만 both_model 로 바꾼다.

    python train_both.py --ym <여민 Transformer 폴더> --config <gin> --sid-path <SID> --mode both --codebooks <npz>

best epoch 의 번호별 |D| 크기를 delta_ratio_best.npz 로 남긴다 (드문 번호의 D 가 정말 작은지 확인용).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from both_model import apply_both, delta_ratio, export_both  # noqa: E402
import train_codebook as T  # noqa: E402  (both_model 이 codebook_vector_v1 을 경로에 넣음)


def main() -> None:
    sys.path.insert(0, str(Path(sys.argv[sys.argv.index("--ym") + 1]).resolve()))
    import train_transformer as base
    save, live = base.save_checkpoint, {}

    def apply(model, mode, books):
        live["model"] = model
        return apply_both(model, mode, books)

    def save_checkpoint(path, model, **kw):
        save(path=path, model=model, **kw)
        if Path(path).name == "checkpoint_best.pt":
            np.savez(Path(path).with_name("delta_ratio_best.npz"), **delta_ratio(live["model"]))

    base.save_checkpoint = save_checkpoint
    T.MODES, T.apply_codebooks, T.export_state_dict = ("both",), apply, export_both
    T.main()


if __name__ == "__main__":
    main()
