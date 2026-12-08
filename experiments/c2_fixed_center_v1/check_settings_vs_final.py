"""C2 고정 실험 설정이 기존 최종 실험(V1 · H · R)에서 실제로 쓴 설정과 같은지 항목별로 대조한다 (읽기만, 아무것도 쓰지 않음).

    cd ~/minji/SID_Project
    python experiments/c2_fixed_center_v1/check_settings_vs_final.py

대조 대상 (있는 것만)
  RQ-VAE  V1 = ~/minji/checkpoint_best_rec.pt (UNI, sha256 dcb276f8…) 의 gin_config
          H  = <V2>/rqvae/h_s42/checkpoint_best_rec.pt 의 gin_config,  R = <V2>/rqvae/r_s42/... 의 gin_config
          이번 = make_gin.py 로 만든 C2 고정 본 학습 gin (UNI gin + λuniq 0.05, run_c2fixed_rqvae.sh 와 같은 명령)
  Transformer  V1 · H · R = <V2>/transformer/{v1,h,r}_seed42/transformer.gin (실제 학습에 넣은 파일)
               이번 = experiments/transformer_v1_config/transformer_ebnerd_v1.gin (4_transformer.sh 가 경로 · seed 만 바꿔 씀)
경로(dataset_folder, save_dir_root, pretrained_rqvae_path, train_path, validation_path, save_dir)와 seed 는 비교에서 뺀다.
하나라도 다르면 종료 코드 1.
"""
import argparse
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SKIP = {"train.dataset_folder", "train.save_dir_root", "train.pretrained_rqvae_path", "train.seed",
        "train.train_path", "train.validation_path", "train.save_dir"}


def parse(text: str) -> dict:
    vals = {}
    for line in text.splitlines():
        m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*\.[A-Za-z0-9_]+)\s*=\s*(.+?)\s*(#.*)?$", line)
        if m:
            vals[m.group(1)] = m.group(2).strip()
    return vals


def norm(v) -> str:
    v = str(v).replace("'", '"').replace(" ", "")
    if v.startswith("%"):
        return "%" + ".".join(v[1:].split(".")[-2:])
    try:
        return repr(float(v))
    except ValueError:
        return v


def ckpt_gin(path: Path, code_dir: Path):
    sys.path.insert(0, str(code_dir))
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck.get("gin_config") or ""


def table(title: str, cols: dict) -> int:
    names = list(cols)
    keys = sorted(set().union(*[set(d) for d in cols.values()]) - SKIP)
    print(f"\n== {title}  (기준 = {names[-1]})")
    print("   " + "항목".ljust(46) + "".join(n[:14].ljust(16) for n in names) + "판정")
    bad = 0
    for k in keys:
        vals = [cols[n].get(k) for n in names]
        ref = norm(vals[-1])
        diff = [n for n, v in zip(names, vals) if v is not None and norm(v) != ref]
        miss = [n for n, v in zip(names, vals) if v is None]
        mark = "같음" if not diff and not miss else ("다름: " + ",".join(diff) if diff else "") + \
               (" 없음: " + ",".join(miss) if miss else "")
        if diff or miss:
            bad += 1
        print("   " + k.ljust(46) + "".join(str(v)[:14].ljust(16) for v in vals) + mark)
    print(f"   → 다른 항목 {bad}개 (경로 · seed 제외)")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-ckpt", default=str(Path.home() / "minji/checkpoint_best_rec.pt"))
    ap.add_argument("--v2-dir", default=str(REPO / "data/output/fixedcluster_v1/v2"))
    ap.add_argument("--uni-dir", default=str(Path.home() / "minji/rqvae_uni_code_127ae7e"))
    ap.add_argument("--allow-missing", action="store_true", help="대조 대상 파일이 없어도 진행 (기본: 없으면 실패)")
    a = ap.parse_args()
    missing = []
    v2, uni = Path(a.v2_dir), Path(a.uni_dir)

    # ---- RQ-VAE
    cols = {}
    p = Path(a.v1_ckpt)
    if p.exists():
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        print(f"V1 checkpoint {p} sha256 {sha[:12]}" + ("" if sha.startswith("dcb276f8") else "  [경고: dcb276f8… 아님]"))
        cols["V1(A)"] = parse(ckpt_gin(p, uni / "RQVAE"))
    else:
        missing.append(str(p))
    for run in ["h", "r"]:
        q = v2 / f"rqvae/{run}_s42/checkpoint_best_rec.pt"
        if q.exists():
            cols[run.upper()] = parse(ckpt_gin(q, uni / "RQVAE"))
        else:
            missing.append(str(q))
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "c2fixed.gin"
        subprocess.run([sys.executable, str(REPO / "experiments/rqvae_uni_fixedcluster_v1/make_gin.py"),
                        "--src", str(uni / "RQVAE/configs/rqvae_ebnerd_wd001_uni.gin"), "--out", str(out),
                        "--dataset_folder", td, "--save_dir", td, "--seed", "42"], check=True, capture_output=True)
        cols["C2고정(이번)"] = parse(out.read_text(encoding="utf-8"))
    bad = table("RQ-VAE 학습 설정", cols)

    # ---- Transformer
    cols = {}
    for run in ["v1", "h", "r"]:
        q = v2 / f"transformer/{run}_seed42/transformer.gin"
        if q.exists():
            cols[run.upper()] = parse(q.read_text(encoding="utf-8"))
        else:
            missing.append(str(q))
    cols["C2고정(이번)"] = parse((REPO / "experiments/transformer_v1_config/transformer_ebnerd_v1.gin").read_text(encoding="utf-8"))
    bad += table("Transformer 학습 설정", cols)

    if missing:
        print("\n대조 대상 파일이 없습니다 (이것과는 비교하지 못함):\n   " + "\n   ".join(missing))
        if not a.allow_missing:
            bad += len(missing)
    print("\nSETTINGS_MATCH_FINAL" if bad == 0 else f"\nSETTINGS_DIFFER ({bad})")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
