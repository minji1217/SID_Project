"""hard-negative 방향 소프트 타깃 q 표 (소프트 타깃 실험의 반대 방향). numpy 만 쓴다.

기존 soft_target_v1 (easy-negative 방향):
  정답 코드에 1-ε, 나머지 ε 를 exp(-d/τ) 비례로 → 정답과 가까운 코드일수록 많이 받음

이 폴더 (hard-negative 방향, 교수님 제안):
  flip : 정답 코드에 1-ε, 나머지 ε 를 exp(+d/τ) 비례로 → 가까운 코드일수록 적게, 먼 코드일수록 많이
  far  : 정답과 가장 가까운 K 개 코드에는 0, 나머지 코드에 ε 를 똑같이 나눔
         K = max(1, ⌊near_frac × (같은 그룹 코드 수 − 1)⌋). 거리가 같으면 번호가 작은 코드를 먼저 0 으로.
         0 을 주고 나서 남는 코드가 없으면 그 정답은 one-hot.
그룹 · τ 는 기존과 같다
  C1 : one-hot (바꾸지 않음)
  C2 : 같은 C1 에 속한 C2 끼리만. C2 가 1개뿐인 C1 은 one-hot. τ = 그 C1 안 서로 다른 C2 쌍 제곱 거리 중앙값
  C3 : 512 개 전체. τ₃ = 서로 다른 코드 쌍 제곱 거리 중앙값
  d  : 제곱 유클리드 거리 (기존 sq_dist 그대로)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "soft_target_v1"))
from soft_target import ROW_SUM_TOL, UNK_C1, median_tau, sq_dist  # noqa: E402

MODES = ("flip", "far")


def near_k(n_other: int, near_frac: float) -> int:
    """정답 말고 같은 그룹 코드가 n_other 개일 때, 0 을 줄 가까운 코드 수."""
    return max(1, int(np.floor(near_frac * n_other + 1e-12)))


def q_row_mode(d_row: np.ndarray, y: int, eps: float, mode: str, tau: float | None = None,
               near_frac: float = 0.1) -> tuple[np.ndarray, bool]:
    """한 정답 코드 y 의 q 행 (같은 그룹 코드만). 반환: (q, one-hot 이 되었는지)."""
    d_row = np.asarray(d_row, dtype=np.float64)
    n = len(d_row)
    q = np.zeros(n, dtype=np.float64)
    if n == 1:
        q[y] = 1.0
        return q, True
    if mode == "flip":
        if tau is None or not tau > 0:
            raise ValueError("flip 은 τ > 0 이 필요")
        a = d_row / tau
        a[y] = -np.inf
        a = a - a.max()
        w = np.exp(a)
        q = eps * w / w.sum()
        q[y] = 1.0 - eps
        return q, False
    if mode == "far":
        others = np.array([k for k in range(n) if k != y])
        order = others[np.lexsort((others, d_row[others]))]     # 거리 오름차순, 같으면 번호 순
        far = order[near_k(len(others), near_frac):]
        if len(far) == 0:
            q[y] = 1.0
            return q, True
        q[far] = eps / len(far)
        q[y] = 1.0 - eps
        return q, False
    raise ValueError(f"mode 는 {MODES} 중 하나: {mode}")


def build_q_c3_mode(codebook: np.ndarray, eps: float, mode: str, near_frac: float = 0.1) -> tuple[np.ndarray, dict]:
    d = sq_dist(codebook)
    n = d.shape[0]
    tau = median_tau(d, np.arange(n))
    rows = [q_row_mode(d[y], y, eps, mode, tau, near_frac) for y in range(n)]
    q = np.stack([r[0] for r in rows])
    meta = {"tau": tau, "num_codes": n, "num_pairs": n * (n - 1) // 2,
            "onehot_codes": [y for y, r in enumerate(rows) if r[1]]}
    if mode == "far":
        meta["near_k"] = near_k(n - 1, near_frac)
    return q, meta


def build_q_c2_mode(centers: np.ndarray, c2_to_c1: np.ndarray, eps: float, mode: str,
                    near_frac: float = 0.1) -> tuple[np.ndarray, dict]:
    d = sq_dist(centers)
    n = d.shape[0]
    c2_to_c1 = np.asarray(c2_to_c1)
    if c2_to_c1.shape != (n,):
        raise ValueError(f"c2_to_c1 길이 {c2_to_c1.shape} != C2 수 {n}")
    if (c2_to_c1 == UNK_C1).any() or (c2_to_c1 < 0).any():
        raise ValueError("C1 이 정해지지 않았거나 <UNK> 인 C2 가 있음")
    q = np.zeros((n, n), dtype=np.float64)
    taus, singletons, sizes, onehot_c2, ks = {}, [], {}, [], {}
    for c1 in sorted(set(c2_to_c1.tolist())):
        g = np.flatnonzero(c2_to_c1 == c1)
        sizes[int(c1)] = int(len(g))
        if len(g) == 1:
            q[g[0], g[0]] = 1.0
            singletons.append(int(c1))
            onehot_c2.append(int(g[0]))
            continue
        tau = median_tau(d, g)
        taus[int(c1)] = tau
        if mode == "far":
            ks[int(c1)] = near_k(len(g) - 1, near_frac)
        sub = d[np.ix_(g, g)]
        for j, y in enumerate(g):
            row, oh = q_row_mode(sub[j], j, eps, mode, tau, near_frac)
            q[y, g] = row
            if oh:
                onehot_c2.append(int(y))
    meta = {"tau_by_c1": taus, "singleton_c1": singletons, "c2_count_by_c1": sizes,
            "onehot_c2": sorted(onehot_c2)}
    if mode == "far":
        meta["near_k_by_c1"] = ks
    return q, meta


def check_q_mode(q: np.ndarray, eps: float, onehot_rows, c2_to_c1: np.ndarray | None = None) -> None:
    """음수 · NaN 없음, 행 합 1, 대각 = 1-ε (one-hot 행은 1), C2 는 다른 C1 에 0."""
    q = np.asarray(q)
    if q.ndim != 2 or q.shape[0] != q.shape[1]:
        raise ValueError(f"q 모양이 정사각이 아님: {q.shape}")
    if not np.isfinite(q).all() or (q < 0).any():
        raise ValueError("q 에 음수 · NaN 이 있음")
    rs = q.sum(1)
    if np.abs(rs - 1).max() > ROW_SUM_TOL:
        raise ValueError(f"q 행 합이 1이 아님 (최대 오차 {np.abs(rs - 1).max():.2e})")
    oh = set(int(x) for x in onehot_rows)
    for y in range(q.shape[0]):
        want = 1.0 if y in oh else 1.0 - eps
        if abs(q[y, y] - want) > ROW_SUM_TOL:
            raise ValueError(f"q[{y},{y}] = {q[y, y]} != {want}")
        if c2_to_c1 is not None and q[y, np.asarray(c2_to_c1) != c2_to_c1[y]].any():
            raise ValueError(f"q₂[{y}] 가 다른 C1 의 C2 에 확률을 줌")
