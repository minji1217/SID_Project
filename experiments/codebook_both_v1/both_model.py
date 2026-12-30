"""실험 3: 코드북 벡터는 고정하고(실험 2), 번호마다 따로 배우는 벡터 D 를 더한다(실험 1 의 장점).

    표 = Z @ W + D      Z 코드북 벡터 (고정) · W 모든 번호가 같이 쓰는 변환 (단위행렬에서 시작) · D 번호별 벡터 (0 에서 시작)

표 4개 (c2 · c3 의 입력용 A, 점수용 B) 가 W 와 D 를 각각 따로 갖는다. 학습 전에는 실험 1 · 2 와 완전히 같은 모델이다.
Z 만들기 · 크기 맞추기는 codebook_vector_v1 의 것을 그대로 쓴다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "codebook_vector_v1"))
import codebook_model as C  # noqa: E402

NAMES = [n for names in C.TABLES.values() for n in names]


class BothEmbedding(C.FrozenEmbedding):
    def __init__(self, z: Tensor):
        super().__init__(z)
        self.delta = nn.Parameter(torch.zeros_like(z))

    def table(self) -> Tensor:
        return self.z @ self.adapter + self.delta


class BothHead(C.FrozenHead):
    def __init__(self, z: Tensor, bias: Tensor):
        super().__init__(z, bias)
        self.delta = nn.Parameter(torch.zeros_like(z))

    def table(self) -> Tensor:
        return self.z @ self.adapter + self.delta


def apply_both(model: nn.Module, mode: str, books: dict) -> dict:
    if mode != "both":
        raise ValueError(f"mode 는 both 만: {mode}")
    info = C.apply_codebooks(model, "freeze", books)
    for n in NAMES:
        m = getattr(model, n)
        setattr(model, n, BothHead(m.z, m.bias) if isinstance(m, C.FrozenHead) else BothEmbedding(m.z))
    return {**info, "mode": mode}


@torch.no_grad()
def export_both(model: nn.Module) -> dict[str, Tensor]:
    """기준 모델과 같은 이름 · 모양 (표 하나로 합침). 여민 predict_sid.py 가 그대로 읽는다."""
    out = C.export_state_dict(model)
    for n in NAMES:
        del out[f"{n}.delta"]
    return out


@torch.no_grad()
def delta_ratio(model: nn.Module) -> dict:
    """번호마다 |D| / |Z @ W|. 0 이면 코드북이 정한 자리를 그대로 쓰는 것."""
    return {n: (m.delta.norm(dim=1) / (m.z @ m.adapter).norm(dim=1).clamp_min(1e-12)).cpu().numpy()
            for n in NAMES for m in [getattr(model, n)]}
