"""RQ-VAE 의 C2 중심 · C3 코드북 벡터를 Transformer 의 번호 벡터로 쓰기.

바뀌는 표 4개:  c2_embedding · c3_embedding (인코더 · 디코더 입력, 벡터 A),  c2_head · c3_head (후보 점수, 벡터 B)
그대로:         c1 · c4 (코드북 벡터가 없음), head 의 bias, Transformer 본체. 난수도 기준 모델과 똑같이 쓴다.

크기 맞추기 (fit_to_dim): 평균을 빼고 → d_model 칸으로 옮기고(번호 사이 거리 그대로) → 원래 랜덤 표와 같은 크기로 맞춘다.

mode
  none    아무것도 바꾸지 않음 (기준과 같음, 시험용)
  init    표의 시작 값만 바꿈. 학습하면서 A 와 B 가 따로 바뀐다
  freeze  코드북 벡터 Z 는 고정하고, 표 = Z @ W 의 W 만 학습한다. W 는 표마다 따로 있고 단위행렬에서 시작
          → 학습 전에는 init 과 완전히 같은 모델이다
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

MODES = ("none", "init", "freeze")
TABLES = {"c2": ("c2_embedding", "c2_head"), "c3": ("c3_embedding", "c3_head")}


def fit_to_dim(v: np.ndarray, dim: int, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """[번호 수, 원래 칸] → [번호 수, dim]. 돌려주는 값: 벡터, 남은 정보 비율 (1 이면 번호 사이 거리가 그대로)."""
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 2 or not np.isfinite(v).all():
        raise ValueError("코드북 벡터는 유한한 2차원 배열이어야 함")
    v = v - v.mean(0)
    u, s, _ = np.linalg.svd(v, full_matrices=False)
    if s[0] <= 1e-12:
        raise ValueError("코드북 벡터가 모두 같음")
    k = min(dim, len(s))
    z = np.zeros((len(v), dim))
    z[:, :k] = u[:, :k] * s[:k]
    rot, _ = np.linalg.qr(rng.normal(size=(dim, dim)))     # 특정 칸에 몰리지 않게 돌림 (거리는 그대로)
    return z @ rot, float((s[:k] ** 2).sum() / (s ** 2).sum())


class FrozenEmbedding(nn.Module):
    def __init__(self, z: Tensor):
        super().__init__()
        self.register_buffer("z", z)
        self.adapter = nn.Parameter(torch.eye(z.shape[1]))

    def table(self) -> Tensor:
        return self.z @ self.adapter

    def forward(self, ids: Tensor) -> Tensor:
        return F.embedding(ids, self.table())


class FrozenHead(FrozenEmbedding):
    def __init__(self, z: Tensor, bias: Tensor):
        super().__init__(z)
        self.bias = nn.Parameter(bias.clone())

    def forward(self, h: Tensor) -> Tensor:
        return F.linear(h, self.table(), self.bias)


@torch.no_grad()
def apply_codebooks(model: nn.Module, mode: str, books: dict[str, np.ndarray] | None, seed: int = 0) -> dict:
    """만들어진 기준 모델의 c2 · c3 표를 바꾼다. 전역 난수는 쓰지 않는다."""
    if mode not in MODES:
        raise ValueError(f"mode 는 {MODES}: {mode}")
    info = {"mode": mode}
    if mode == "none":
        return info
    rng = np.random.default_rng(seed)
    for level, names in TABLES.items():
        n, dim = getattr(model, names[0]).weight.shape
        if books[level].shape[0] < n:
            raise ValueError(f"{level} 번호 수 {n} 이 코드북 {books[level].shape[0]} 보다 큼")
        z, kept = fit_to_dim(books[level][:n], dim, rng)
        rms = float(np.sqrt((z ** 2).mean()))
        info[level] = {"codebook": list(books[level].shape), "table": [n, dim], "kept_variance": kept}
        for name in names:
            old = getattr(model, name)
            target = float(old.weight.double().pow(2).mean().sqrt())
            new = torch.tensor(z * (target / rms), dtype=old.weight.dtype)
            info[level][f"{name}_rms"] = target
            if mode == "init":
                old.weight.copy_(new)
            else:
                setattr(model, name, FrozenEmbedding(new) if name.endswith("embedding") else FrozenHead(new, old.bias))
    return info


@torch.no_grad()
def export_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """기준 모델과 같은 이름 · 모양의 state_dict. freeze 도 여민 predict_sid.py 가 그대로 읽을 수 있다."""
    out = model.state_dict()
    for name in (n for names in TABLES.values() for n in names):
        m = getattr(model, name)
        if isinstance(m, FrozenEmbedding):
            out[f"{name}.weight"] = m.table().detach().clone()
            del out[f"{name}.z"], out[f"{name}.adapter"]
    return out
