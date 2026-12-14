"""PMD/RMD 아이디어의 거리 기반 소프트 타깃 보조 로스 (교수님 제안 A 방식).

L = L_rank + λ · (CE₁ + CE₂ + CE₃)
  L_rank : 기존 후보 5개 랭킹 로스 (라벨 1,0,0,0,0 그대로, 여민 TransformerLoss 그대로 사용)
  CE_l   : 정답 후보 하나의 레벨 l head 전체 분포 p_l 과 목표 분포 q_l 의 CE. 오답 후보에는 적용하지 않음.
  q₁     : one-hot (C1 은 코드북 벡터가 없음, 2026-12-14 교수님 답변)
  q₂     : 정답 C2 에 1-ε. 나머지 ε 는 같은 C1 에 속한 C2 에만 exp(-d/τ_c) 비례로 나눔. 다른 C1 의 C2 는 0.
           τ_c = 그 카테고리 안 서로 다른 C2 중심 쌍의 제곱 거리 중앙값. C2 가 1개뿐인 카테고리는 one-hot.
  q₃     : 정답 C3 에 1-ε. 나머지 ε 는 512개 전체에 exp(-d/τ₃) 비례. τ₃ = 서로 다른 코드 쌍 제곱 거리 중앙값.
  d      : 제곱 유클리드 거리 (C2 = 768차원 C2 중심, C3 = 128차원 RQ-VAE 코드북)

Transformer 임베딩 · 출력층은 기존처럼 무작위 초기화. 코드북 벡터는 q 계산에만 쓴다.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

UNK_C1 = 0          # <UNK> 카테고리 번호 (Train 기사가 없어 C2 번호대가 없음)
ROW_SUM_TOL = 1e-9


# ---------------------------------------------------------------- q 표 만들기 (numpy, float64)
def sq_dist(x: np.ndarray) -> np.ndarray:
    """행끼리 제곱 유클리드 거리. 좌표 차이를 직접 제곱해 더한다 (전개식의 반올림 오차를 피함)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("벡터 표가 2차원 유한값이 아님")
    d = np.empty((x.shape[0], x.shape[0]), dtype=np.float64)
    for i in range(x.shape[0]):
        d[i] = ((x - x[i]) ** 2).sum(1)
    return d


def median_tau(d: np.ndarray, idx) -> float:
    """idx 코드끼리 서로 다른 쌍(상삼각, 자기 자신 제외)의 제곱 거리 중앙값."""
    idx = np.asarray(idx)
    if len(idx) < 2:
        raise ValueError("코드가 2개 미만이면 τ 를 정할 수 없음")
    iu = np.triu_indices(len(idx), k=1)
    tau = float(np.median(d[np.ix_(idx, idx)][iu]))
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError(f"τ = {tau} (0 이하). 중심 · 코드북 벡터가 겹치는지 확인 필요. 임의로 처리하지 않고 멈춤")
    return tau


def q_row(d_row: np.ndarray, y: int, tau: float, eps: float) -> np.ndarray:
    """정답 y 에 1-ε, 나머지에 ε · exp(-d/τ) / Σ_{k'≠y} exp(-d/τ). d_row 는 같은 그룹 코드만."""
    a = -np.asarray(d_row, dtype=np.float64) / tau
    a[y] = -np.inf
    a = a - a.max()
    w = np.exp(a)
    q = eps * w / w.sum()
    q[y] = 1.0 - eps
    return q


def build_q_c3(codebook: np.ndarray, eps: float) -> tuple[np.ndarray, dict]:
    d = sq_dist(codebook)
    n = d.shape[0]
    tau = median_tau(d, np.arange(n))
    q = np.stack([q_row(d[y], y, tau, eps) for y in range(n)])
    return q, {"tau": tau, "num_codes": n, "num_pairs": n * (n - 1) // 2}


def build_q_c2(centers: np.ndarray, c2_to_c1: np.ndarray, eps: float) -> tuple[np.ndarray, dict]:
    """c2_to_c1[k] = C2 k 가 속한 C1 (UNK 아님). 같은 C1 안에서만 ε 를 나눈다."""
    d = sq_dist(centers)
    n = d.shape[0]
    c2_to_c1 = np.asarray(c2_to_c1)
    if c2_to_c1.shape != (n,):
        raise ValueError(f"c2_to_c1 길이 {c2_to_c1.shape} != C2 수 {n}")
    if (c2_to_c1 == UNK_C1).any() or (c2_to_c1 < 0).any():
        raise ValueError("C1 이 정해지지 않았거나 <UNK> 인 C2 가 있음")
    q = np.zeros((n, n), dtype=np.float64)
    taus, singletons, sizes = {}, [], {}
    for c1 in sorted(set(c2_to_c1.tolist())):
        g = np.flatnonzero(c2_to_c1 == c1)
        sizes[int(c1)] = int(len(g))
        if len(g) == 1:                       # 교수님 답변: one-hot
            q[g[0], g[0]] = 1.0
            singletons.append(int(c1))
            continue
        tau = median_tau(d, g)
        taus[int(c1)] = tau
        sub = d[np.ix_(g, g)]
        for j, y in enumerate(g):
            q[y, g] = q_row(sub[j], j, tau, eps)
    return q, {"tau_by_c1": taus, "singleton_c1": singletons, "c2_count_by_c1": sizes}


def check_q(q: np.ndarray, eps: float, c2_to_c1: np.ndarray | None = None) -> None:
    if not np.isfinite(q).all() or (q < 0).any():
        raise ValueError("q 에 음수 · NaN 이 있음")
    rs = q.sum(1)
    if np.abs(rs - 1).max() > ROW_SUM_TOL:
        raise ValueError(f"q 행 합이 1이 아님 (최대 오차 {np.abs(rs - 1).max():.2e})")
    diag = np.diag(q)
    if c2_to_c1 is None:
        if np.abs(diag - (1 - eps)).max() > ROW_SUM_TOL:
            raise ValueError("q 대각이 1-ε 가 아님")
        return
    for y in range(q.shape[0]):
        same = c2_to_c1 == c2_to_c1[y]
        want = 1.0 if same.sum() == 1 else 1 - eps
        if abs(diag[y] - want) > ROW_SUM_TOL:
            raise ValueError(f"q₂[{y},{y}] = {diag[y]} != {want}")
        if q[y, ~same].any():
            raise ValueError(f"q₂[{y}] 가 다른 C1 의 C2 에 확률을 줌")


# ---------------------------------------------------------------- 학습 중 (torch)
class FullLogitCapture:
    """여민 모델의 score_candidates 는 고치지 않고, 안에서 부르는 _get_sid_logits 출력(전체 logits)만 받아 둔다.
    후보 점수 계산은 원래 코드 그대로. 파라미터를 추가하지 않으므로 checkpoint 는 원래 predict_sid.py 로 읽힌다."""

    def __init__(self, model: nn.Module) -> None:
        self.out = None
        orig = model._get_sid_logits

        def wrapped(*args, **kwargs):
            o = orig(*args, **kwargs)
            self.out = o
            return o

        model._get_sid_logits = wrapped

    def pop(self):
        if self.out is None:
            raise RuntimeError("전체 logits 가 없음 (score_candidates 가 _get_sid_logits 를 부르지 않음)")
        o, self.out = self.out, None
        return o


class SoftLossOutput(NamedTuple):
    total_loss: torch.Tensor
    preference_loss: torch.Tensor
    aux_c1: torch.Tensor
    aux_c2: torch.Tensor
    aux_c3: torch.Tensor


def soft_ce(log_p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """행마다 −Σ_k q(k) log p(k)."""
    return -(q * log_p).sum(-1)


class SoftTargetLoss(nn.Module):
    def __init__(self, base_loss: nn.Module, q2: np.ndarray, q3: np.ndarray, lam: float) -> None:
        super().__init__()
        if lam < 0:
            raise ValueError("λ 는 0 이상")
        self.base = base_loss
        self.lam = float(lam)
        self.lambda_preference = base_loss.lambda_preference   # 여민 finalize_metrics 가 읽음
        self.register_buffer("q2", torch.as_tensor(np.asarray(q2), dtype=torch.float32))
        self.register_buffer("q3", torch.as_tensor(np.asarray(q3), dtype=torch.float32))

    def forward(self, candidate_scores, candidate_labels, candidate_sids, logits) -> SoftLossOutput:
        base = self.base(candidate_scores=candidate_scores, candidate_labels=candidate_labels)
        b, n = candidate_scores.shape
        pos = candidate_labels.argmax(dim=1)
        rows = torch.arange(b, device=candidate_scores.device)
        y = candidate_sids[rows, pos]                                         # 정답 후보 (c1, c2, c3)
        lp = [torch.log_softmax(t.reshape(b, n, -1)[rows, pos], dim=-1)       # 정답 후보 전체 분포 log p
              for t in (logits.c1_logits, logits.c2_logits, logits.c3_logits)]
        if lp[1].shape[-1] != self.q2.shape[1] or lp[2].shape[-1] != self.q3.shape[1]:
            raise ValueError(f"head 크기 (c2 {lp[1].shape[-1]}, c3 {lp[2].shape[-1]}) 와 q 표 "
                             f"({self.q2.shape[1]}, {self.q3.shape[1]}) 가 다름")
        aux1 = -lp[0].gather(1, y[:, 0:1]).squeeze(1).mean()                 # one-hot CE
        aux2 = soft_ce(lp[1], self.q2[y[:, 1]]).mean()
        aux3 = soft_ce(lp[2], self.q3[y[:, 2]]).mean()
        total = base.total_loss + self.lam * (aux1 + aux2 + aux3)
        return SoftLossOutput(total, base.preference_loss, aux1, aux2, aux3)
