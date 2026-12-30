"""Train 후보의 쉬운 오답 1개를 닮은 오답으로 바꿔서 학습한다 (로스 · 모델 · Validation 은 기존과 같음).

    cd ~/minji/yeomin_code_22028ba/Transformer
    python <코드 폴더>/experiments/hardneg_replace_v1/train_replace.py --ym . --config <gin> --sid-path <SID> --frac 0.5

- 학습 루프는 hardneg_rank_v1/train_hardneg.py 를 γ = 0 으로 그대로 쓴다 (γ = 0 = 여민 순위 로스, 시험으로 확인됨).
- 바꾸는 곳은 Train 데이터 하나뿐. 여민 NewsSequenceDataset 이 Train parquet 를 읽은 직후 메모리 안에서만 바꾼다.
  parquet 파일은 새로 쓰지 않는다. Validation 은 그대로 읽는다.
- --frac 0 이면 아무것도 바꾸지 않아 여민 학습과 같은 checkpoint 가 나온다 (시험으로 확인).
- 로그의 "Train HardNeg ... 오답 sim 비율" 에서 닮은 오답 비율이 늘었는지 볼 수 있다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gin

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "hardneg_rank_v1"))
import train_hardneg as th  # noqa: E402
from replace_neg import replace_negatives  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym", type=Path, required=True, help="여민 코드의 Transformer 폴더")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--sid-path", type=str, required=True)
    ap.add_argument("--frac", type=float, required=True, help="Train 줄 중 오답 1개를 바꿀 비율 (0 ~ 1)")
    ap.add_argument("--replace-seed", type=int, default=0, help="어느 줄 · 어느 SID 를 고를지 정하는 seed")
    ap.add_argument("--keep-epoch-ckpt", action="store_true")
    a = ap.parse_args(argv)
    if not 0 <= a.frac <= 1:
        ap.error("--frac 은 0 ~ 1")
    sys.path.insert(0, str(a.ym.resolve()))
    import train_transformer as ym_train   # 여민 모듈 (gin 등록 포함)
    th.base = ym_train
    print("Gin config:", a.config)
    gin.parse_config_file(str(a.config))
    ym_train.inject_sid_vocab_sizes(ym_train.resolve_sid_path(a.sid_path))
    kw = th.train_kwargs_from_gin()

    train_path = ym_train.resolve_path(kw["train_path"]).resolve()
    original = ym_train.NewsSequenceDataset
    stats = {}

    def dataset(parquet_path, **k):           # 이 실행 안에서만 Train 읽기에 끼어든다 (여민 파일은 그대로)
        ds = original(parquet_path=parquet_path, **k)
        if Path(parquet_path).resolve() == train_path:
            ds.df, s = replace_negatives(ds.df, a.frac, a.replace_seed)
            stats.update(s)
            print("Replace negatives:", json.dumps(s, ensure_ascii=False))
        return ds

    ym_train.NewsSequenceDataset = dataset
    try:
        th.train(gamma=0.0, keep_epoch_ckpt=a.keep_epoch_ckpt, **kw)
    finally:
        ym_train.NewsSequenceDataset = original
    if not stats:
        raise RuntimeError("Train 데이터를 찾지 못해 바꾸지 못했습니다")
    save_dir = ym_train.resolve_path(kw["save_dir"])
    (save_dir / "replace_config.json").write_text(json.dumps(
        {"frac": a.frac, "replace_seed": a.replace_seed,
         "rule": "per Train row with prob frac: one sim-0 negative -> Train-candidate SID with same (c1,c2), "
                 "different c3 (fallback same c1, different c2); validation untouched", "stats": stats},
        indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
