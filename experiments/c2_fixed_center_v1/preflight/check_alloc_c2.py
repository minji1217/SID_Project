"""사전 확인 2: C2 코드 배분 · 번호대 · 중심을 1단계 코드 없이 다시 계산해 대조한다 (읽기만).

    python check_alloc_c2.py --c2-root data/output/c2_fixed_v1 --input-dir <rqvae_inputs>

변형(a*_g*)마다
  a. Σ k_c = 128, 1 ≤ k_c ≤ 그 카테고리 사건 수, <UNK>(0) 번호대 없음
  b. k_c 를 독립 구현(문서의 순서)으로 다시 계산 → 같음
  c. 번호대: 카테고리 번호 순서로 이어 붙고 0..127 을 빈틈 · 겹침 없이 덮음, 모든 C2 코드에 사건 ≥ 1 (빈 코드 0)
  d. 사건 무게 W(E) = Σ (1 + 클릭)^α, D_c = 카테고리 W 합
  e. C2 중심 = 묶음 안 사건 z(E)(= 기사 e5 평균)의 W 가중 평균, 중복 중심 0
  f. 기사 C2 = 사건 C2, 사건은 자기 카테고리 번호대 안 C2 만 받음, 잔차 = e5 − 중심
  g. (참고) 사건이 자기 번호대에서 가장 가까운 중심에 붙은 비율 (KMeans 수렴 확인용, 실패 조건 아님)
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl

UNK = 0


def alloc_ref(D: dict, cap: dict, total: int, gamma: float, kmin: int = 1) -> dict:
    """문서에 적은 순서 그대로 (build_c2.allocate_codes 와 따로 작성)."""
    cats = sorted(D)
    fixed = {}
    while True:
        free = [c for c in cats if c not in fixed]
        left = total - sum(fixed.values())
        s = sum(D[c] ** gamma for c in free)
        q = {c: left * D[c] ** gamma / s for c in free}
        over = [c for c in free if q[c] > cap[c]]
        if over:
            for c in over:
                fixed[c] = cap[c]
            continue
        under = [c for c in free if q[c] < kmin]
        if under:
            for c in under:
                fixed[c] = kmin
            continue
        k = {c: math.floor(q[c]) for c in free}
        rest = left - sum(k.values())
        for c in sorted(free, key=lambda c: (-(q[c] - k[c]), -(D[c] ** gamma), c))[:rest]:
            k[c] += 1
        bad = [c for c in free if k[c] > cap[c]]
        if bad:
            for c in bad:
                fixed[c] = cap[c]
            continue
        k.update(fixed)
        return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c2-root", required=True)
    ap.add_argument("--input-dir", required=True)
    a = ap.parse_args()
    root, inp = Path(a.c2_root), Path(a.input_dir)
    am = pl.read_parquet(inp / "article_master.parquet")
    emb = np.load(inp / "article_embeddings.npy", mmap_mode="r")
    ae = pl.read_parquet(root / "shared/article_events.parquet")
    clk = dict(zip(*pl.read_parquet(root / "shared/train_clicks.parquet").to_dict(as_series=False).values()))
    assert set(ae["article_id"]) == set(am["article_id"]) and ae.height == am.height, "사건 표 기사 = Train 기사"
    ev_of = dict(zip(ae["article_id"], ae["event_id"]))
    ev_cat = dict(zip(ae["event_id"], ae["model_category_id"]))
    rows_of = {}
    for aid, eid, row in ae.select("article_id", "event_id", "embedding_row").iter_rows():
        rows_of.setdefault(eid, []).append((aid, row))
    evs = sorted(rows_of)
    Z = np.stack([np.asarray(emb[[r for _, r in rows_of[e]]], dtype=np.float64).mean(0) for e in evs])
    zi = {e: i for i, e in enumerate(evs)}
    n_ev_cat = {}
    for e in evs:
        n_ev_cat[ev_cat[e]] = n_ev_cat.get(ev_cat[e], 0) + 1
    fails = 0

    def chk(ok, msg):
        nonlocal fails
        print(("   통과  " if ok else "   실패  ") + msg)
        fails += 0 if ok else 1

    variants = sorted(p for p in root.glob("a*_g*") if p.is_dir())
    chk(len(variants) == 4, f"변형 {len(variants)}벌 ({', '.join(v.name for v in variants)})")
    for v in variants:
        s = json.loads((v / "summary.json").read_text())
        al, ga, kt = s["alpha"], s["gamma"], s["k_total"]
        print(f"\n== {v.name} (α {al}, γ {ga}, k_total {kt})")
        ck = pl.read_parquet(v / "category_k.parquet").sort("model_category_id")
        k = dict(zip(ck["model_category_id"], ck["k_c"]))
        chk(kt == 128 and sum(k.values()) == 128, f"Σ k_c = {sum(k.values())} (128)")
        chk(UNK not in k, "<UNK> 번호대 없음")
        chk(all(1 <= k[c] <= n_ev_cat[c] for c in k), "1 ≤ k_c ≤ 그 카테고리 사건 수 (모든 카테고리)")
        chk(set(k) == set(n_ev_cat), "Train 사건이 있는 카테고리 = 번호대를 받은 카테고리")
        # d. 무게 · 수요
        W = {e: sum((1 + clk.get(aid, 0)) ** al for aid, _ in rows_of[e]) for e in evs}
        D = {}
        for e in evs:
            D[ev_cat[e]] = D.get(ev_cat[e], 0.0) + W[e]
        chk(all(abs(D[c] - r) <= 1e-6 * max(1, D[c]) for c, r in zip(ck["model_category_id"], ck["D_c"])),
            "D_c = Σ (1 + 클릭)^α (다시 계산과 같음)")
        ec = pl.read_parquet(v / "event_c2.parquet")
        chk(all(abs(W[e] - w) <= 1e-6 * max(1, W[e]) for e, w in zip(ec["event_id"], ec["weight"])), "사건 무게 W(E) 같음")
        # b. 배분
        kr = alloc_ref(D, n_ev_cat, 128, ga)
        chk(kr == k, "k_c 독립 계산과 같음" + ("" if kr == k else f"  다른 곳 {[(c, k.get(c), kr.get(c)) for c in kr if kr[c] != k.get(c)]}"))
        # c. 번호대
        start, ok = 0, True
        for r in ck.iter_rows(named=True):
            ok &= r["c2_start"] == start and r["c2_end"] == start + r["k_c"] - 1
            start += r["k_c"]
        chk(ok and start == 128, "번호대: 카테고리 번호 순서로 0..127 을 빈틈 · 겹침 없이 덮음")
        codes = pl.read_parquet(v / "c2_codes.parquet")
        chk(codes.height == 128 and codes["n_events"].min() >= 1, f"빈 C2 코드 {int((codes['n_events'] == 0).sum())}개 (0)")
        # e. 중심
        C = np.load(v / "c2_centers.npy").astype(np.float64)
        e2c = dict(zip(ec["event_id"], ec["c2"]))
        Cr = np.zeros_like(C)
        for c2 in range(128):
            m = [e for e in evs if e2c[e] == c2]
            w = np.array([W[e] for e in m])
            Cr[c2] = (Z[[zi[e] for e in m]] * w[:, None]).sum(0) / w.sum()
        err = float(np.abs(Cr - C).max())
        chk(err < 1e-6, f"C2 중심 = 사건 z 의 W 가중 평균 (최대 차이 {err:.2e})")
        dup = 128 - np.unique(C.astype(np.float32), axis=0).shape[0]
        chk(dup == 0, f"중복 중심 {dup}개 (0)")
        # f. 기사 C2 · 번호대 · 잔차
        band = {r["model_category_id"]: (r["c2_start"], r["c2_end"]) for r in ck.iter_rows(named=True)}
        chk(all(band[ev_cat[e]][0] <= e2c[e] <= band[ev_cat[e]][1] for e in evs), "모든 사건이 자기 카테고리 번호대 안 C2")
        acs = pl.read_parquet(v / "article_c2.parquet")
        chk(acs.height == am.height and set(acs["article_id"]) == set(am["article_id"]) and not acs["article_id"].is_duplicated().any(),
            "article_c2 기사 = Train 기사 (중복 없음, 학습 · SID 생성은 article_id 로 붙임)")
        chk(all(e2c[ev_of[x]] == c for x, c in zip(acs["article_id"], acs["c2"])), "기사 C2 = 소속 사건 C2")
        res = np.load(v / "train_residuals.npy", mmap_mode="r")
        idx = np.linspace(0, len(acs) - 1, min(500, len(acs))).astype(int)
        X = np.asarray(emb[acs["embedding_row"].to_numpy()[idx]], dtype=np.float64)
        rerr = float(np.abs(np.asarray(res[idx], dtype=np.float64) - (X - C[acs["c2"].to_numpy()[idx]])).max())
        chk(rerr < 1e-5, f"잔차 = e5 − 중심 (표본 {len(idx)}개, 최대 차이 {rerr:.2e})")
        # g. 참고
        near = 0
        for e in evs:
            s0, s1 = band[ev_cat[e]]
            near += int(s0 + np.argmin(((C[s0:s1 + 1] - Z[zi[e]]) ** 2).sum(1)) == e2c[e])
        print(f"   참고  사건이 자기 번호대에서 가장 가까운 중심에 붙은 비율 {near / len(evs):.4f}")
        print("   k_c: " + ", ".join(f"{c}:{k[c]}" for c in sorted(k)))
    print(f"\n{'ALLOC_C2_CHECK_PASSED' if fails == 0 else f'ALLOC_C2_CHECK_FAILED ({fails})'}")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
