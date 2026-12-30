"""Train 후보에서 쉬운 오답 1개를 정답과 SID 가 닮은 오답으로 바꾼다 (메모리에서만, 파일은 쓰지 않음).

규칙 (Train 의 각 줄)
  1. 확률 frac 으로 이 줄을 바꿀지 정한다.
  2. 바꿀 자리: 정답과 c1 부터 다른 오답 (sim 0) 중 하나를 무작위로. 그런 오답이 없으면 바꾸지 않는다.
  3. 넣을 SID: Train 후보에 나온 (c1, c2, c3) 중 정답과 c1 · c2 가 같고 c3 가 다른 것 (sim ⅔).
     Train 후보에 나온 횟수에 비례해서 뽑는다 (자주 노출된 기사 SID 가 더 자주 뽑힘).
     그 줄의 다른 후보와 (c1, c2, c3) 가 겹치는 c3 는 미리 빼고 뽑는다.
     정답과 c1 · c2 가 같은 SID 가 없으면 c1 만 같고 c2 가 다른 것 (sim ⅓) 으로, 그것도 없으면 바꾸지 않는다.
  4. 정답 · 라벨 · 나머지 오답 · history 는 그대로. 후보 순서도 그대로 (바뀐 자리의 기사 id 만 뽑힌 기사로).
Validation · test 는 건드리지 않는다. 뽑는 후보 SID 도 Train 후보에서만 모은다 (미래 기사 SID 를 쓰지 않음).
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

LEVELS = ("candidate_c1", "candidate_c2", "candidate_c3")
MAX_TRIES = 20


def _rows(df: pd.DataFrame):
    c1, c2, c3 = (df[c].map(lambda v: [int(x) for x in v]).tolist() for c in LEVELS)
    lab = df["candidate_labels"].map(lambda v: [float(x) for x in v]).tolist()
    ids = (df["candidate_article_ids"].map(lambda v: [int(x) for x in v]).tolist()
           if "candidate_article_ids" in df.columns else None)
    return c1, c2, c3, lab, ids


def build_pool(df: pd.DataFrame):
    """Train 후보에 나온 SID 를 센다.
    c3_by12[(c1, c2)] = (c3 값 배열, 나온 횟수 배열) · c2_by1[c1] = (c2 값 배열, 나온 횟수 배열)
    arts[(c1, c2, c3)] = 그 SID 로 후보에 나온 기사 id 배열 (나온 횟수만큼 반복)"""
    c1, c2, c3, _, ids = _rows(df)
    n12, n1, arts = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    for r in range(len(c1)):
        for j in range(len(c1[r])):
            a, b, c = c1[r][j], c2[r][j], c3[r][j]
            n12[(a, b)][c] += 1
            n1[a][b] += 1
            arts[(a, b, c)].append(ids[r][j] if ids is not None else -1)
    pack = lambda cnt: (np.fromiter(cnt.keys(), dtype=np.int64), np.fromiter(cnt.values(), dtype=np.float64))
    return ({k: pack(v) for k, v in n12.items()}, {k: pack(v) for k, v in n1.items()},
            {k: np.asarray(v, dtype=np.int64) for k, v in arts.items()})


def _draw(rng, vals, cnt, exclude):
    """횟수 비례로 vals 중 하나 (exclude 는 뺌). 남는 게 없으면 None."""
    w = cnt.copy()
    if exclude:
        w[np.isin(vals, list(exclude))] = 0
    tot = w.sum()
    if tot <= 0:
        return None
    i = int(np.searchsorted(np.cumsum(w), rng.random() * tot, side="right"))
    return int(vals[min(i, len(vals) - 1)])


def replace_negatives(df: pd.DataFrame, frac: float, seed: int):
    """df 복사본에서 일부 줄의 쉬운 오답 1개를 닮은 오답으로 바꾼다. (새 df, 통계) 를 돌려준다."""
    if not 0 <= frac <= 1:
        raise ValueError(f"frac 은 0 ~ 1: {frac}")
    out = df.copy()
    c1, c2, c3, lab, ids = _rows(df)
    c3_by12, c2_by1, arts = build_pool(df)
    rng = np.random.default_rng(seed)
    stats = {"rows": len(c1), "chosen": 0, "replaced_sim_2of3": 0, "replaced_sim_1of3": 0,
             "skipped_no_easy_negative": 0, "skipped_no_similar_sid": 0}

    def pick_c3(a, b, taken, extra=()):
        if (a, b) not in c3_by12:
            return None
        excl = {t[2] for t in taken if t[0] == a and t[1] == b} | set(extra)
        return _draw(rng, *c3_by12[(a, b)], excl)

    for r in range(len(c1)):
        if frac == 0 or rng.random() >= frac:
            continue
        stats["chosen"] += 1
        if sum(1 for x in lab[r] if x == 1) != 1:
            raise ValueError(f"정답이 1개가 아닌 줄: {r}")
        p = int(np.argmax(lab[r]))
        easy = [j for j in range(len(lab[r])) if j != p and c1[r][j] != c1[r][p]]
        if not easy:
            stats["skipped_no_easy_negative"] += 1
            continue
        j = easy[int(rng.integers(len(easy)))]
        taken = {(c1[r][k], c2[r][k], c3[r][k]) for k in range(len(lab[r])) if k != j}
        a, b = c1[r][p], c2[r][p]
        new = None
        c = pick_c3(a, b, taken)                       # 1순위: c1 · c2 같고 c3 다름 (정답 c3 는 taken 에 있어 빠짐)
        if c is not None:
            new, kind = (a, b, c), "replaced_sim_2of3"
        else:                                           # 2순위: c1 만 같고 c2 다름
            bad_c2 = {b}
            for _ in range(MAX_TRIES):
                b2 = _draw(rng, *c2_by1[a], bad_c2)
                if b2 is None:
                    break
                c = pick_c3(a, b2, taken)
                if c is not None:
                    new, kind = (a, b2, c), "replaced_sim_1of3"
                    break
                bad_c2.add(b2)                          # 이 c2 는 남는 c3 가 없음 → 빼고 다시
        if new is None:
            stats["skipped_no_similar_sid"] += 1
            continue
        stats[kind] += 1
        c1[r][j], c2[r][j], c3[r][j] = new
        if ids is not None:
            pool = arts[new]
            ids[r][j] = int(pool[int(rng.integers(len(pool)))])
    out["candidate_c1"], out["candidate_c2"], out["candidate_c3"] = c1, c2, c3
    if ids is not None:
        out["candidate_article_ids"] = ids
    stats["replaced"] = stats["replaced_sim_2of3"] + stats["replaced_sim_1of3"]
    return out, stats
