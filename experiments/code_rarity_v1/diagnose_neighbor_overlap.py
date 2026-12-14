"""Transformer 진단 2: 학습된 c2 · c3 표가 코드북의 '내용상 이웃'을 이미 알고 있는지 본다.
읽기만 하고 학습은 없다. 기존 파일은 고치지 않는다. CPU 로 돈다.

    cd ~/minji/SID_tune
    python experiments/code_rarity_v1/diagnose_neighbor_overlap.py \
        --rq   data/output/rqvae/c2fixed_a0p5_g1_lu0.05_m0.5_s42/checkpoint_best_rec.pt \
        --exp  data/output/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42 \
        --tf   data/output/c2_fixed_v1/transformer \
        --variant a0p5_g1 \
        --out  data/output/code_rarity_v1/neighbor_overlap_c2fixed_orig.json

왜: 코드북 벡터(C2 중심 · C3 코드북)를 Transformer 에 넣는 실험을 하기 전에, 넣을 곳을 고른다.
  - 학습된 표가 코드북과 같은 이웃을 이미 갖고 있으면, 코드북을 넣어도 더해 줄 것이 적다.
  - 이웃이 거의 안 겹치면 여지가 있다 (다만 '클릭상 비슷함'이 '내용상 비슷함'과 원래 다를 수도 있다).

보는 표 (기본 실험의 seed 3개 checkpoint_best.pt)
  c3 입력 임베딩   c3_embedding  : 히스토리(인코더 입력) 기사의 c3
  c3 출력 점수표   c3_head.weight: 후보의 c3 점수 (디코더 출력)
  c2 입력 임베딩   c2_embedding  : 히스토리 기사의 c2 + 디코더 입력의 후보 c2
  c2 출력 점수표   c2_head.weight: 후보의 c2 점수
기준 벡터
  c3: RQ-VAE 의 C3 코드북 (out_proj · 정규화 설정이 있으면 SID 를 만들 때와 같게 적용)
  c2: C2 중심 (e5 768차원, RQ-VAE checkpoint 안 buffer)

지표
  1. 이웃 겹침: 번호마다 코사인으로 가장 가까운 번호 k개를 기준 벡터와 학습된 표에서 각각 구해 겹치는 비율의 평균.
     무작위 기준 = k / (번호 수 - 1).  seed 끼리 이웃 겹침(학습된 표 두 개 사이)도 같이 본다 (학습이 얼마나 안정적인지).
  2. 코사인 순위상관: 모든 번호 쌍의 코사인(기준 vs 학습)을 순위로 바꾼 상관 (Spearman).
  3. 번호의 Train 정답 횟수 구간별 이웃 겹침 (드문 번호일수록 덜 겹치는지).
  4. 출력 점수표 bias 와 번호의 Train 정답 횟수의 순위상관 (모델이 번호별 인기를 bias 로 외웠는지).
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_code_rarity import BIN_NAMES, BINS, SEEDS, SID_REL, TRAIN_REL, list_col, pct  # noqa: E402

TABLES = {  # 이름: (state_dict 키, 설명)
    "c3": [("입력 임베딩", "c3_embedding.weight", "히스토리(인코더 입력)"),
           ("출력 점수표", "c3_head.weight", "후보 점수(디코더 출력)")],
    "c2": [("입력 임베딩", "c2_embedding.weight", "히스토리 + 디코더 입력"),
           ("출력 점수표", "c2_head.weight", "후보 점수(디코더 출력)")],
}
BIAS = {"c3": "c3_head.bias", "c2": "c2_head.bias"}


# ---------------------------------------------------------------- 계산
def cosine(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    if (n == 0).any():
        sys.exit("길이 0 인 벡터가 있음 (코사인 계산 불가)")
    x = x / n
    return x @ x.T


def neighbors(sim: np.ndarray, k: int) -> np.ndarray:
    """번호마다 자기 자신을 뺀 코사인 상위 k개 (동점은 작은 번호 우선)."""
    s = sim.copy()
    np.fill_diagonal(s, -np.inf)
    order = np.lexsort((np.broadcast_to(np.arange(s.shape[1]), s.shape), -s), axis=1)
    return order[:, :k]


def overlap(nb_a: np.ndarray, nb_b: np.ndarray) -> np.ndarray:
    """번호마다 두 이웃 목록이 겹치는 비율."""
    k = nb_a.shape[1]
    return np.array([len(set(a) & set(b)) / k for a, b in zip(nb_a, nb_b)])


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def pair_spearman(sim_a: np.ndarray, sim_b: np.ndarray) -> float:
    iu = np.triu_indices(sim_a.shape[0], k=1)
    return spearman(sim_a[iu], sim_b[iu])


# ---------------------------------------------------------------- 읽기
def load_reference(rq_path: Path, variant: str) -> dict:
    if not rq_path.exists():
        sys.exit(f"없음: {rq_path}")
    try:
        ck = torch.load(rq_path, map_location="cpu", weights_only=False)
    except ModuleNotFoundError as e:
        sys.exit(f"RQ-VAE checkpoint 를 읽으려면 RQ-VAE 코드가 필요함 ({e}). --rqvae-code 로 UNI 코드의 RQVAE 폴더를 주세요")
    cfg = dict(ck.get("model_config", {}))
    if cfg.get("model") != "c2_fixed_center_v1":
        sys.exit(f"C2 고정 RQ-VAE checkpoint 가 아님: model={cfg.get('model')}")
    if cfg.get("c2_variant") != variant:
        sys.exit(f"RQ-VAE checkpoint 의 C2 변형 {cfg.get('c2_variant')} != --variant {variant}")
    sd = ck["model"]
    cb = sd["quantizer_3.embedding.weight"].float()
    if cfg.get("codebook_sim_vq"):
        cb = cb @ sd["quantizer_3.out_proj.0.weight"].float().T
    if cfg.get("codebook_normalize"):
        cb = torch.nn.functional.normalize(cb, p=2, dim=1, eps=1e-8)
    if tuple(cb.shape) != (cfg["c3_codebook_size"], cfg["embed_dim"]):
        sys.exit(f"C3 코드북 모양 {tuple(cb.shape)} 이 설정과 다름")
    centers = sd["c2_centers"].float()
    if centers.shape[0] != cfg["c2_codebook_size"]:
        sys.exit(f"C2 중심 수 {centers.shape[0]} 이 설정과 다름")
    print(f"RQ-VAE {rq_path} (epoch {ck.get('epoch')}) · C3 코드북 {tuple(cb.shape)} · C2 중심 {tuple(centers.shape)}"
          f" · sim_vq {bool(cfg.get('codebook_sim_vq'))} · 정규화 {bool(cfg.get('codebook_normalize'))}")
    return {"c3": cb.numpy(), "c2": centers.numpy()}


def load_tf(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"없음: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    keys = [t[1] for v in TABLES.values() for t in v] + list(BIAS.values())
    miss = [k for k in keys if k not in sd]
    if miss:
        sys.exit(f"{path} 에 없는 키: {miss}")
    print(f"Transformer {path} (best epoch {ck.get('epoch')})")
    return {k: sd[k].float().numpy() for k in keys}


def train_pos_counts(exp: Path) -> dict:
    sid = pd.read_parquet(exp / SID_REL, columns=["article_id", "c2", "c3"])
    sid["article_id"] = sid.article_id.astype(np.int64)
    if sid.article_id.duplicated().any():
        sys.exit("SID 파일에 같은 기사가 두 번 있음")
    sid = sid.set_index("article_id")
    tr = exp / TRAIN_REL
    _, cand = list_col(tr, "candidate_article_ids")
    _, lab = list_col(tr, "candidate_labels")
    if len(cand) != len(lab) or len(cand) % 5:
        sys.exit(f"Train 후보 수가 맞지 않음: {tr}")
    pos = cand[lab.astype(np.int64) == 1].astype(np.int64)
    if len(pos) != len(cand) // 5:
        sys.exit("Train 행마다 정답이 1개가 아님")
    idx = sid.index.get_indexer(pos)
    if (idx < 0).any():
        sys.exit(f"SID 가 없는 Train 정답 기사 {(idx < 0).sum()}개")
    P = sid.iloc[idx]
    print(f"Train 정답 {len(pos):,}개")
    return {u: P[u].astype(np.int64).value_counts() for u in ("c2", "c3")}


# ---------------------------------------------------------------- 본체
def analyse(unit: str, ref: np.ndarray, tfs: dict, counts: pd.Series, k: int) -> dict:
    n_ref = ref.shape[0]
    n_tf = {s: t[TABLES[unit][0][1]].shape[0] for s, t in tfs.items()}
    if len(set(n_tf.values())) != 1:
        sys.exit(f"{unit}: seed 마다 번호 수가 다름 {n_tf}")
    n = next(iter(n_tf.values()))
    if n > n_ref:
        sys.exit(f"{unit}: Transformer 번호 수 {n} > 코드북 {n_ref}")
    if n < n_ref:
        print(f"  [참고] {unit}: Transformer 번호 수 {n} < 코드북 {n_ref} → 앞 {n}개만 비교")
    if k >= n:
        sys.exit(f"이웃 수 k={k} 가 번호 수 {n} 이상")

    ref_sim = cosine(ref[:n])
    ref_nb = neighbors(ref_sim, k)
    freq = counts.reindex(range(n), fill_value=0).to_numpy()
    bins = pd.cut(pd.Series(freq), BINS, labels=BIN_NAMES)
    base = k / (n - 1)
    out = {"번호 수": int(n), "이웃 수": k, "무작위 기준": base, "표": {}}

    print(f"\n==== {unit}  (번호 {n}개 · 이웃 {k}개 · 무작위로 고를 때 겹침 {pct(base)})")
    print(f"  {'표':<12} {'코드북과 이웃 겹침':>14} {'seed끼리 이웃 겹침':>14} {'코사인 순위상관':>12}")
    per_bin = {}
    for name, key, desc in TABLES[unit]:
        sims = {s: cosine(t[key]) for s, t in tfs.items()}
        nbs = {s: neighbors(v, k) for s, v in sims.items()}
        ov = {s: overlap(ref_nb, nb) for s, nb in nbs.items()}
        ov_mean = np.mean([v for v in ov.values()], axis=0)           # 번호별, seed 평균
        ss = [float(overlap(nbs[a], nbs[b]).mean()) for a, b in combinations(sorted(nbs), 2)]
        rho = [pair_spearman(ref_sim, v) for v in sims.values()]
        r = {"설명": desc, "코드북과 이웃 겹침": float(ov_mean.mean()),
             "코드북과 이웃 겹침 (seed별)": {str(s): float(v.mean()) for s, v in ov.items()},
             "seed끼리 이웃 겹침": float(np.mean(ss)) if ss else None,
             "코사인 순위상관": float(np.mean(rho))}
        g = pd.DataFrame({"bin": bins, "ov": ov_mean}).groupby("bin", observed=False).ov.agg(["size", "mean"])
        r["Train 정답 횟수 구간별 코드북과 이웃 겹침"] = {
            b: {"번호 수": int(v["size"]), "겹침": float(v["mean"]) if v["size"] else None} for b, v in g.iterrows()}
        per_bin[name] = g
        out["표"][name] = r
        print(f"  {name:<12} {pct(r['코드북과 이웃 겹침']):>14} {pct(r['seed끼리 이웃 겹침']) if ss else '-':>14}"
              f" {r['코사인 순위상관']:>12.3f}   ({desc})")

    print("  번호의 Train 정답 횟수 구간별 코드북과 이웃 겹침:")
    names = [t[0] for t in TABLES[unit]]
    print(f"     {'구간':>8} {'번호 수':>6} " + " ".join(f"{nm:>10}" for nm in names))
    for b in BIN_NAMES:
        sz = int(per_bin[names[0]].loc[b, "size"])
        vals = [per_bin[nm].loc[b, "mean"] if sz else float("nan") for nm in names]
        print(f"     {b:>8}번 {sz:>6} " + " ".join(f"{pct(v):>10}" for v in vals))

    bias = np.mean([t[BIAS[unit]] for t in tfs.values()], axis=0)
    rb = spearman(bias, np.log1p(freq))
    out["출력 bias 와 Train 정답 횟수 순위상관"] = rb
    print(f"  출력 점수표 bias 와 번호의 Train 정답 횟수 순위상관: {rb:.3f}  (1 에 가까울수록 번호별 인기를 bias 로 외움)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq", type=Path, required=True, help="C2 고정 RQ-VAE checkpoint (SID 를 만든 것)")
    ap.add_argument("--exp", type=Path, required=True, help="후보 실험 폴더 (SID · Train 후보 파일)")
    ap.add_argument("--tf", type=Path, required=True, help="Transformer 결과 폴더 (<variant>_seed<s>/checkpoint_best.pt)")
    ap.add_argument("--variant", default="a0p5_g1")
    ap.add_argument("--rqvae-code", type=Path, default=Path.home() / "minji/rqvae_uni_code_127ae7e/RQVAE",
                    help="RQ-VAE checkpoint 를 만든 UNI 코드의 RQVAE 폴더 (checkpoint 안 설정 객체를 읽는 데만 씀)")
    ap.add_argument("--k", type=int, default=10, help="이웃 수")
    ap.add_argument("--out", type=Path, default=None, help="결과 json (이미 있으면 쓰지 않고 멈춤)")
    a = ap.parse_args()
    if a.out and a.out.exists():
        sys.exit(f"이미 있음 (덮어쓰지 않음): {a.out}")

    if a.rqvae_code.is_dir():
        sys.path.insert(0, str(a.rqvae_code.resolve()))
    ref = load_reference(a.rq, a.variant)
    tfs = {s: load_tf(a.tf / f"{a.variant}_seed{s}" / "checkpoint_best.pt") for s in SEEDS}
    counts = train_pos_counts(a.exp)
    res = {"rq": str(a.rq), "exp": str(a.exp), "tf": str(a.tf), "variant": a.variant, "seeds": list(SEEDS), "단위": {}}
    for unit in ("c3", "c2"):
        res["단위"][unit] = analyse(unit, ref[unit], tfs, counts[unit], a.k)

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n저장: {a.out}")
    print("NEIGHBOR_OVERLAP_DONE")


if __name__ == "__main__":
    main()
