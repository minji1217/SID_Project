"""이미 학습된 TIGER (checkpoint_best.pt) 로 Validation 후보 점수만 뽑는다 (다시 학습하지 않음).

모델 · 데이터 읽기 · 채점은 eventc2_tiger_reference_v1/run_reference.py 의 함수를 그대로 쓴다.
다시 잰 Validation Top-1 이 학습 때 기록 (run_summary.json) 과 0.02% 넘게 다르면 저장하지 않고 멈춘다.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

T = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(T / "eventc2_tiger_reference_v1"), str(T / "uni_tiger_reference_v1/reference")]
import run_reference as R  # noqa: E402
import modules.model as ref_model  # noqa: E402  (공개 구현 원본)

BASE_T5 = ref_model.T5Config


def build(ck: dict, device):
    c = ck["config"]
    over = {k: v for k, v in (("d_kv", c["d_kv"]), ("dropout_rate", c["dropout"])) if v is not None}
    ref_model.T5Config = functools.partial(BASE_T5, **over) if over else BASE_T5     # 학습 때와 같은 방법 (이 프로그램 안에서만)
    m = R.EncoderDecoderRetrievalModel(
        codebooks=ck["model"]["codebooks"].cpu(), num_hierarchies=R.N_LAYERS, num_embeddings_per_hierarchy=R.CODEBOOK,
        t5_d_model=c["d_model"], t5_num_heads=c["heads"], t5_d_ff=c["d_ff"], t5_num_layers=c["layers"],
        top_k_for_generation=10, should_add_sep_token=not c["no_sep"], num_user_bins=None)
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="학습 결과 폴더, {seed} 포함")
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--out", required=True, help="저장할 파일, {seed} 포함")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    ap.add_argument("--batch-size", type=int, default=512)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"장치 {device}", flush=True)
    data = {}
    for s in a.seeds:
        d, out = Path(a.run_dir.format(seed=s)), Path(a.out.format(seed=s))
        if out.exists():
            print(f"seed {s}: 이미 있음, 건너뜀 ({out})", flush=True)
            continue
        ck = torch.load(d / "checkpoint_best.pt", map_location="cpu", weights_only=False)
        h = ck["config"]["max_history"]
        if h not in data:
            data[h] = R.load_split(a.val, h, None, need_candidates=True)
        v = data[h]
        r, lp, score = R.evaluate(build(ck, device), v, device, a.batch_size)
        old = json.loads((d / "run_summary.json").read_text())["validation_best"]["top1_accuracy"]
        print(f"seed {s}: Validation {v['n']:,}문제, Top-1 {r['top1_accuracy']:.4%} (학습 때 {old:.4%})", flush=True)
        if abs(r["top1_accuracy"] - old) > 2e-4:
            sys.exit(f"seed {s}: 학습 때 기록과 달라 저장하지 않고 멈춤")
        n = v["n"]
        df = pd.DataFrame({"sample_index": np.repeat(np.arange(n), 5), "impression_id": np.repeat(v["impression_id"], 5),
                           "article_id": v["candidate_article_ids"].reshape(-1), "label": v["candidate_labels"].reshape(-1).astype(float),
                           "candidate_score": score.reshape(-1), **{f"{l}_log_prob": lp[..., k].reshape(-1) for k, l in enumerate(R.LEVELS)}})
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + f".tmp{os.getpid()}")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, out)
    print("TIGER_VAL_DONE")


if __name__ == "__main__":
    main()
