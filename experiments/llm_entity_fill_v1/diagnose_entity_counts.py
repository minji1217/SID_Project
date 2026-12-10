"""TODO1 진단 3: 데이터셋 NER 개체와 LLM 개체가 양 · 모양에서 얼마나 다른지 센다 (읽기만, 학습 없음).

    python experiments/llm_entity_fill_v1/diagnose_entity_counts.py \
        --raw      data/output/llm_entity_fill_v1/regen/raw/articles.parquet \
        --changes  data/output/llm_entity_fill_v1/regen/raw/augment_changes.parquet \
        --pre      data/output/llm_entity_fill_v1/regen/pre \
        --c2       data/output/llm_entity_fill_v1/regen/c2 \
        --old-c2   data/output/c2_fixed_v1 \
        --out      data/output/llm_entity_fill_v1/regen/diagnose_entity_counts.json

가설: 데이터셋 NER 은 개체를 적게 뽑고 이상한 개체도 섞여 있다. LLM 으로 채운 기사는 개체가 풍부해져
원래 기사와 사건 비교에서 다르게 움직이고, 그래서 성능이 떨어졌을 수 있다.

  1. 기사당 개체 수: 원래 기사(NER) vs 채운 기사(LLM). 개체 종류 수와 사건 비교용 수(흔한 개체 뺌)
  2. 이상한 모양의 개체: 1~2글자 · 숫자만 · 숫자 섞임 · 소문자로 시작 · 5단어 이상 · 문장부호로 시작/끝 ·
     같은 이름이 여러 종류. NER 과 LLM 각각, 예시와 함께
  3. 사건으로 묶인 비율 (Train, LLM 채움 C2): 원래 · 채운 기사별, 묶인 짝이 원래 기사인지 채운 기사인지
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.entity_processing import normalize_entity_group, normalize_entity_text  # noqa: E402

PATTERNS = {
    "1~2글자": lambda s: len(s) <= 2,
    "숫자만 (기호 포함)": lambda s: bool(re.fullmatch(r"[\d\W_]+", s)),
    "숫자 섞임": lambda s: bool(re.search(r"\d", s)) and not re.fullmatch(r"[\d\W_]+", s),
    "소문자로 시작": lambda s: s[:1].islower(),
    "5단어 이상": lambda s: len(s.split()) >= 5,
    "문장부호로 시작 · 끝": lambda s: bool(re.match(r"[^\w(\"'’]", s) or re.search(r"[^\w.)\"'’]$", s)),
}


def pct(x):
    return f"{x:.1%}" if x == x else "-"


def stats(v: list[int]) -> dict:
    a = np.asarray(v, dtype=float)
    if not len(a):
        return {"기사": 0}
    return {"기사": int(len(a)), "평균": float(a.mean()), "중앙값": float(np.median(a)), "90%": float(np.percentile(a, 90)),
            "0개": float((a == 0).mean()), "1개 이하": float((a <= 1).mean()), "2개 이하": float((a <= 2).mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True, help="LLM 개체를 넣은 원문 복사본")
    ap.add_argument("--changes", type=Path, required=True)
    ap.add_argument("--pre", type=Path, required=True, help="LLM 채움 전처리 결과 폴더")
    ap.add_argument("--c2", type=Path, required=True, help="LLM 채움 C2 폴더")
    ap.add_argument("--old-c2", type=Path, required=True, help="기존 C2 폴더 (원래 기사 묶임 비율 비교용)")
    ap.add_argument("--n-examples", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    res: dict = {}
    rq = a.pre / "exports" / "rqvae_inputs"

    ch = pl.read_parquet(a.changes).with_columns(pl.col("article_id").cast(pl.Int64))
    targets = set(ch["article_id"].to_list())
    filled = set(ch.filter(pl.col("n_added") > 0)["article_id"].to_list())
    n_orig = dict(zip(ch["article_id"].to_list(), ch["n_orig"].to_list()))
    kind = dict(zip(ch["article_id"].to_list(), ch["kind"].to_list()))
    train_ids = set(pl.read_parquet(rq / "article_master.parquet", columns=["article_id"])["article_id"].cast(pl.Int64).to_list())
    new_ids = set(pl.read_parquet(rq / "validation_article_master.parquet", columns=["article_id"])["article_id"].cast(pl.Int64).to_list())
    role = lambda x: "채운 기사" if x in filled else ("대상 · 못 채움" if x in targets else "원래 기사")
    print(f"Train {len(train_ids):,} · 새 기사 {len(new_ids):,} · 채운 기사 {len(filled):,}")

    # ------------------------------------------------------------ 1. 기사당 개체 수
    idf = pl.read_parquet(rq / "entity_idf.parquet")
    high = set(idf.filter(pl.col("is_high_df"))["entity"].to_list())
    ents = pl.read_parquet(rq / "article_entities.parquet").with_columns(pl.col("article_id").cast(pl.Int64))
    kc = "canonical_entity_key" if "canonical_entity_key" in ents.columns else ents.columns[1]
    keys = defaultdict(set)
    for x, k in zip(ents["article_id"].to_list(), ents[kc].to_list()):
        if k is not None:
            keys[x].add(k)

    raw = pl.read_parquet(a.raw, columns=["article_id", "ner_clusters", "entity_groups"]) \
        .with_columns(pl.col("article_id").cast(pl.Int64)).filter(pl.col("article_id").is_in(list(train_ids | new_ids)))
    # 이름마다 출처 (NER / LLM): 채운 기사는 앞 n_orig 개가 원래 NER, 그 뒤가 LLM
    src_items = {"NER": [], "LLM": []}   # (article_id, 표면 이름, 종류)
    llm_keys = defaultdict(set)
    for x, names, groups in raw.iter_rows():
        names, groups = names or [], groups or []
        cut = n_orig.get(x, len(names)) if x in targets else len(names)
        for i, (s, g) in enumerate(zip(names, groups)):
            if s is None:
                continue
            src = "NER" if i < cut else "LLM"
            src_items[src].append((x, str(s).strip(), normalize_entity_group(g)))
            if src == "LLM":
                t = normalize_entity_text(s)
                if t:
                    llm_keys[x].add(t)

    print("\n1. 기사당 개체 수 (종류 수: 변환표 적용 뒤 / 사건 비교용: 흔한 개체 뺌)")
    t1 = {}
    for split, ids in (("Train", train_ids), ("새 기사", new_ids)):
        for g in ("원래 기사", "채운 기사"):
            mem = [x for x in ids if role(x) == g]
            all_n = [len(keys.get(x, ())) for x in mem]
            clu_n = [len(keys.get(x, set()) - high) for x in mem]
            row = {"개체 종류": stats(all_n), "사건 비교용": stats(clu_n)}
            if g == "채운 기사":
                row["LLM 이 낸 것만 (흔한 개체 포함, 표기 정리 전)"] = stats([len(llm_keys.get(x, ())) for x in mem])
                row["원래 개체 없던 기사 비율"] = float(np.mean([kind.get(x) == "no_entity" for x in mem])) if mem else float("nan")
            t1[f"{split} · {g}"] = row
            s1, s2 = row["개체 종류"], row["사건 비교용"]
            if not s1["기사"]:
                continue
            print(f"   [{split} · {g}] {s1['기사']:,}개 · 개체 종류 평균 {s1['평균']:.1f} (중앙값 {s1['중앙값']:.0f}, 90% {s1['90%']:.0f})"
                  f" · 사건 비교용 평균 {s2['평균']:.1f} (중앙값 {s2['중앙값']:.0f}) · 비교용 0개 {pct(s2['0개'])} · 2개 이하 {pct(s2['2개 이하'])}")
    res["1 기사당 개체 수"] = t1

    # ------------------------------------------------------------ 2. 이상한 모양
    print("\n2. 이상한 모양의 개체 (표면 이름 기준). 비율 = 그 출처의 전체 이름 등장 중")
    t2 = {}
    for src, items in src_items.items():
        n_all = len(items)
        arts = {x for x, _, _ in items}
        print(f"   [{src}] 이름 등장 {n_all:,} · 고유 이름 {len({s for _, s, _ in items}):,} · 기사 {len(arts):,}")
        d = {"이름 등장": n_all, "기사": len(arts)}
        for name, f in PATTERNS.items():
            hit = [(x, s) for x, s, _ in items if s and f(s)]
            top = Counter(s for _, s in hit).most_common(a.n_examples)
            d[name] = {"등장": len(hit), "비율": len(hit) / max(n_all, 1), "기사": len({x for x, _ in hit}),
                       "예": [f"{s} ({c})" for s, c in top]}
            print(f"      {name:14s} {len(hit):>7,} ({pct(len(hit) / max(n_all, 1))}) · 기사 {d[name]['기사']:,}"
                  f" · 예: {', '.join(d[name]['예'][:6])}")
        types = defaultdict(Counter)
        for _, s, g in items:
            t = normalize_entity_text(s)
            if t and g:
                types[t][g] += 1
        multi = {t: c for t, c in types.items() if len(c) > 1}
        top = sorted(multi.items(), key=lambda kv: -sum(kv[1].values()))[:a.n_examples]
        n_multi = sum(sum(c.values()) for c in multi.values())
        d["같은 이름이 여러 종류"] = {"고유 이름": len(multi), "등장": n_multi, "비율": n_multi / max(n_all, 1),
                               "예": [f"{t} {dict(c)}" for t, c in top]}
        print(f"      {'같은 이름 여러 종류':14s} {n_multi:>7,} ({pct(n_multi / max(n_all, 1))}) · 고유 이름 {len(multi):,}"
              f" · 예: {'; '.join(d['같은 이름이 여러 종류']['예'][:4])}")
        t2[src] = d
    res["2 이상한 모양"] = t2

    # ------------------------------------------------------------ 3. 사건으로 묶인 비율 (Train)
    print("\n3. Train 기사가 다른 기사와 같은 사건으로 묶인 비율 (C2 고정의 카테고리 안 사건)")
    t3 = {}
    for side, root in (("기존", a.old_c2), ("LLM 채움", a.c2)):
        ev = pl.read_parquet(root / "shared/article_events.parquet", columns=["article_id", "event_id"]) \
            .with_columns(pl.col("article_id").cast(pl.Int64))
        mem = defaultdict(list)
        for x, e in zip(ev["article_id"].to_list(), ev["event_id"].to_list()):
            mem[e].append(x)
        out = {}
        ev_of = dict(zip(ev["article_id"].to_list(), ev["event_id"].to_list()))
        for g in ("원래 기사", "채운 기사"):
            ids = [x for x in ev_of if role(x) == g]
            multi = [x for x in ids if len(mem[ev_of[x]]) > 1]
            part = Counter(role(y) for x in multi for y in mem[ev_of[x]] if y != x)
            tot = sum(part.values())
            clu = lambda xs: float(np.mean([len(keys.get(x, set()) - high) for x in xs])) if xs else float("nan")
            out[g] = {"기사": len(ids), "묶임": len(multi), "묶임 비율": len(multi) / max(len(ids), 1),
                      "짝 중 원래 기사": part["원래 기사"] / tot if tot else float("nan"),
                      "짝 중 채운 기사": part["채운 기사"] / tot if tot else float("nan"),
                      "묶인 기사 비교용 개체 평균": clu(multi),
                      "혼자인 기사 비교용 개체 평균": clu([x for x in ids if len(mem[ev_of[x]]) == 1])}
        t3[side] = out
        for g, r in out.items():
            print(f"   [{side} · {g}] {r['기사']:,}개 중 묶임 {r['묶임']:,} ({pct(r['묶임 비율'])}) · 짝 중 원래 {pct(r['짝 중 원래 기사'])}"
                  f" · 채운 {pct(r['짝 중 채운 기사'])} · 비교용 개체 평균 묶인 {r['묶인 기사 비교용 개체 평균']:.1f}"
                  f" / 혼자 {r['혼자인 기사 비교용 개체 평균']:.1f}")
    print("   (개체 평균은 모두 LLM 채움 전처리 기준. 기존 쪽의 채운 기사는 그때 개체가 없어 묶임 0이 맞다)")
    res["3 사건 묶임"] = t3

    if a.out:
        if a.out.exists():
            print(f"\n{a.out} 이 이미 있어 쓰지 않음")
        else:
            a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str))
            print(f"\n저장: {a.out}")
    print("DIAGNOSE_ENTITY_COUNTS_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
