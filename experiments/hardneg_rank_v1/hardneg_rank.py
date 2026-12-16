"""순위 로스에서 SID 가 정답과 비슷한 오답에 가중치를 더 주는 hard-negative 로스.

기존 (여민 TransformerLoss):
    L_rank = −log( e^{S₊} / (e^{S₊} + Σⱼ e^{Sⱼ}) )                 (후보 5개 점수 S 에 cross entropy)
이번:
    L_hn   = −log( e^{S₊} / (e^{S₊} + Σⱼ wⱼ · e^{Sⱼ}) ),   wⱼ = 1 + γ · simⱼ
    simⱼ   = 오답 j 와 정답의 SID 앞자리가 몇 단계까지 같은지 / 3
             (c1 다름 0 · c1 만 같음 1/3 · c1 c2 같음 2/3 · c1 c2 c3 모두 같음 1)
    γ = 0 이면 기존 로스와 정확히 같다 (log 1 = 0 을 더함).

구현: 오답 점수에 log wⱼ 를 더한 뒤 보통 cross entropy (e^{S + log w} = w · e^S). 정답 점수는 그대로.
모델 · 점수 계산 · 평가(Top-1)는 바꾸지 않는다. 가중치는 로스에만 들어간다.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

NUM_LEVELS = 3   # c1 · c2 · c3


def prefix_sim(candidate_sids: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """[B, 5, ≥3] 후보 SID, [B] 정답 위치 → [B, 5] 정답과 앞자리가 같은 단계 수 / 3 (정답 자신은 1)."""
    if candidate_sids.ndim != 3 or candidate_sids.shape[2] < NUM_LEVELS:
        raise ValueError(f"candidate_sids 는 [B, 5, ≥3] 이어야 함: {tuple(candidate_sids.shape)}")
    rows = torch.arange(candidate_sids.shape[0], device=candidate_sids.device)
    y = candidate_sids[rows, pos, :NUM_LEVELS].unsqueeze(1)                   # [B, 1, 3]
    eq = (candidate_sids[:, :, :NUM_LEVELS] == y).to(torch.int64)             # [B, 5, 3]
    prefix = torch.cumprod(eq, dim=2).sum(dim=2)                              # 앞에서부터 연속으로 같은 단계 수
    return prefix.to(torch.float32) / NUM_LEVELS


class HardNegLossOutput(NamedTuple):
    total_loss: torch.Tensor
    preference_loss: torch.Tensor     # 학습에 쓰는 가중 로스 (여민 지표 코드가 읽음)
    plain_loss: torch.Tensor          # 가중치 없는 기존 로스 (비교용 기록)
    mean_neg_weight: torch.Tensor     # 오답 4개 wⱼ 평균
    share_sim: torch.Tensor           # [4] 오답 중 sim 0 · 1/3 · 2/3 · 1 비율


class HardNegRankLoss(nn.Module):
    def __init__(self, base_loss: nn.Module, gamma: float) -> None:
        super().__init__()
        if not gamma >= 0:
            raise ValueError("γ 는 0 이상")
        self.base = base_loss
        self.gamma = float(gamma)
        self.lambda_preference = base_loss.lambda_preference   # 여민 finalize_metrics 가 읽음

    def forward(self, candidate_scores, candidate_labels, candidate_sids) -> HardNegLossOutput:
        plain = self.base(candidate_scores=candidate_scores, candidate_labels=candidate_labels)   # 모양 · 라벨 점검 포함
        pos = candidate_labels.float().argmax(dim=1).long()
        neg = candidate_labels.float() == 0
        sim = prefix_sim(candidate_sids, pos)
        w = torch.where(neg, 1.0 + self.gamma * sim, torch.ones_like(sim))
        adj = candidate_scores + torch.log(w).to(candidate_scores.dtype)
        loss = F.cross_entropy(adj, pos)
        s = sim[neg]
        share = torch.stack([(s == k / NUM_LEVELS).float().mean() for k in range(NUM_LEVELS + 1)])
        return HardNegLossOutput(self.lambda_preference * loss, loss, plain.preference_loss.detach(),
                                 w[neg].mean().detach(), share.detach())
