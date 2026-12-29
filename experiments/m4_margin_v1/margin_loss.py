"""순위 로스에 '모델 점수가 가장 높은 오답' 과의 간격(margin) 벌점을 더한 로스 (M4).

    L = L_rank + μ · 평균( max(0, m − g) ),   g = 정답 점수 − 최고 오답 점수
    점수 = log P(c1) + log P(c2|c1) + log P(c3|c1,c2)   (여민 모델의 candidate_scores 그대로)
    최고 오답 = 그 줄의 오답 4개 중 지금 모델 점수가 가장 높은 것. 배치마다 다시 고른다.
    L_rank = 후보 5개 점수의 cross entropy (여민 TransformerLoss 그대로)

μ = 0 이면 기존 로스와 정확히 같다. 모델 · 점수 계산 · 평가(Top-1)는 바꾸지 않는다.
정답과 (c1, c2, c3) 가 같은 오답이 최고 오답이면 g = 0 이고, 벌점은 있어도 기울기는 서로 지워진다.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn


def score_gap(candidate_scores: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """[B, 5] 점수, [B] 정답 위치 → [B] 정답 점수 − 최고 오답 점수."""
    is_pos = torch.zeros_like(candidate_scores, dtype=torch.bool).scatter_(1, pos.unsqueeze(1), True)
    s_pos = candidate_scores.gather(1, pos.unsqueeze(1)).squeeze(1)
    top_neg = candidate_scores.masked_fill(is_pos, float("-inf")).max(dim=1).values
    return s_pos - top_neg


class MarginLossOutput(NamedTuple):
    total_loss: torch.Tensor         # 학습에 쓰는 로스 = λ_pref · L_rank + μ · 벌점
    preference_loss: torch.Tensor    # L_rank (여민 지표 코드가 읽음)
    penalty: torch.Tensor            # μ 를 곱하기 전 벌점의 배치 평균
    active_share: torch.Tensor       # 벌점이 걸린 줄(g < m) 비율
    mean_gap: torch.Tensor           # g 의 배치 평균


class MarginRankLoss(nn.Module):
    def __init__(self, base_loss: nn.Module, mu: float, margin: float) -> None:
        super().__init__()
        if not (math.isfinite(mu) and mu >= 0):
            raise ValueError("μ 는 0 이상의 유한한 숫자")
        if not (math.isfinite(margin) and margin >= 0):
            raise ValueError("m 은 0 이상의 유한한 숫자")
        self.base = base_loss
        self.mu = float(mu)
        self.margin = float(margin)
        self.lambda_preference = base_loss.lambda_preference   # 여민 finalize_metrics 가 읽음

    def forward(self, candidate_scores: torch.Tensor, candidate_labels: torch.Tensor) -> MarginLossOutput:
        rank = self.base(candidate_scores=candidate_scores, candidate_labels=candidate_labels)   # 모양 · 라벨 점검 포함
        gap = score_gap(candidate_scores, candidate_labels.float().argmax(dim=1).long())
        penalty = torch.relu(self.margin - gap).mean()
        total = rank.total_loss if self.mu == 0 else rank.total_loss + self.mu * penalty
        g = gap.detach()
        return MarginLossOutput(total, rank.preference_loss, penalty.detach(),
                                (g < self.margin).float().mean(), g.mean())
