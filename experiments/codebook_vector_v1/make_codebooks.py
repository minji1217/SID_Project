"""SID 를 만든 RQ-VAE checkpoint 에서 C2 중심 · C3 코드북 벡터를 꺼내 npz 로 저장한다 (읽기만, 학습 없음).

RQ-VAE 코드와 Transformer 코드에 같은 이름의 폴더(modules)가 있어서, 학습과 다른 프로세스로 돌린다.
--sid-dir (RQ-VAE 로 SID 를 만든 폴더) 이 있으면, 이 checkpoint 로 만든 SID 가 학습에 쓰는 SID 와 같은지 확인한다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "soft_target_v1"))
from precompute_soft_targets import load_rq  # noqa: E402


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sid_table(p: Path) -> pd.DataFrame:
    d = pd.read_parquet(p, columns=["article_id", "c1", "c2", "c3"]).astype({"article_id": str})
    return d.sort_values("article_id").reset_index(drop=True).astype({c: "int64" for c in ("c1", "c2", "c3")})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq", type=Path, required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--sid", type=Path, required=True, help="Transformer 학습에 쓰는 article_semantic_ids.parquet")
    ap.add_argument("--sid-dir", type=Path, required=True, help="SID 생성 폴더 (provenance.json · article_semantic_ids.parquet)")
    ap.add_argument("--rqvae-code", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} 가 이미 있습니다 (덮어쓰지 않음)")
    if a.rqvae_code.exists():
        sys.path.insert(0, str(a.rqvae_code.resolve()))
    c3, c2, _ = load_rq(a.rq, a.variant)
    sid = sid_table(a.sid)
    for level, v in (("c2", c2), ("c3", c3)):
        if sid[level].min() < 0 or sid[level].max() >= len(v):
            sys.exit(f"SID 의 {level} 번호가 코드북 범위를 벗어남: 최대 {sid[level].max()}, 코드북 {len(v)}")
    prov = a.sid_dir / "provenance.json"
    if prov.exists():
        want = json.loads(prov.read_text(encoding="utf-8")).get("checkpoint_sha256")
        if want != sha256(a.rq):
            sys.exit(f"SID 를 만든 checkpoint 와 --rq 가 다름: {prov}")
        if not sid.equals(sid_table(a.sid_dir / "article_semantic_ids.parquet")):
            sys.exit(f"학습용 SID 와 {a.sid_dir} 의 SID 가 다름")
        print("SID 확인: 이 checkpoint 로 만든 SID 가 맞음")
    else:
        print(f"SID 확인: 못 함 ({prov} 가 없음). 번호 범위만 확인함")
    np.savez(a.out, c2=c2, c3=c3)
    print(f"저장 {a.out} · C2 {c2.shape} · C3 {c3.shape}")


if __name__ == "__main__":
    main()
