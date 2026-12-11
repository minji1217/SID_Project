"""NER 조사 1 · 2(자동 부분): EB-NeRD 원본 개체(ner_clusters · entity_groups)를 기사 13,160개 전체에서 센다 (읽기만, 학습 없음).

    python experiments/ner_audit_v1/audit_original_ner.py \
        --raw  data/raw/articles.parquet \
        --pre  data/output/fixedcluster_v1 \
        --out  data/output/ner_audit_v1/original

  1. 개체 누락
     1-1 두 열의 상태: null / 빈 리스트 / 값 있음, 길이가 다른 기사, 원소 단위 null · 빈 문자열 · 유형 값 분포
     1-2 우리 전처리에서 사라지는지: 원본 (이름, 유형) → 정규화 키 → 전처리 개체 표(article_entities) 비교
     1-3 기사 상태: 원본부터 없음 / 원본은 있는데 전처리 뒤 없음 / 흔한 개체만 / 사건 비교용 있음
     1-4 상태 비율을 Train · 새 기사, 발행 연도, 카테고리, article_type, 본문 길이로 나눔. 실제 기사 예시
  2. 원문 대조 (자동으로 셀 수 있는 것만. 오류 "후보"이고 오류 확정이 아님 → verify_sample 로 사람 · LLM 검증)
     2-1 이름이 제목 · 부제목 · 본문에 어떻게 있나: 단어로 있음 / 다른 단어의 일부로만 있음 / 아포스트로피 옆 조각으로만 있음 / 없음
     2-2 같은 이름 여러 유형: 분모를 셋으로 (이름 등장 · 고유 이름 · 기사 안 같은 이름), 많은 유형이 아닌 등장 수
  3. 검증용 표본 (verify_sample.csv): 후보 무리마다 + 무작위 기준 표본. 문맥(앞뒤 100자) 포함

출력 (--out, 이미 있으면 멈춤): audit.json · article_status.parquet · mention_checks.parquet · verify_sample.csv
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.entity_processing import normalize_entity_group, normalize_entity_text  # noqa: E402

APOS = "'’`´"
WORD = r"[^\W_]"   # 글자 · 숫자 (유니코드)
BODY_BINS = [(0, 0, "본문 없음"), (1, 499, "1~499자"), (500, 1999, "500~1,999자"), (2000, 4999, "2,000~4,999자"),
             (5000, 10 ** 9, "5,000자 이상")]
STATUS = ["원본부터 없음", "원본은 있으나 전처리 뒤 없음", "흔한 개체만", "사건 비교용 있음"]


def pct(n, d):
    return f"{n / d:.1%}" if d else "-"


def frac(n, d):
    return {"분자": int(n), "분모": int(d), "비율": (n / d) if d else None}


def norm_text(s: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", s).split()).lower()


def where_in_text(name: str, text: str) -> str:
    """이름(정규화)이 원문(정규화)에 어떻게 있는지. 오류 판정이 아니라 위치 분류."""
    if not name:
        return "빈 이름"
    hits = [m.start() for m in re.finditer(re.escape(name), text)]
    if not hits:
        return "원문에 없음"
    word, apos_only = [], True
    for i in hits:
        j = i + len(name)
        left_ok = i == 0 or not re.match(WORD, text[i - 1])
        right_ok = j >= len(text) or not re.match(WORD, text[j])
        if left_ok and right_ok:
            word.append(i)
            nxt = text[j:j + 2]
            prv = text[max(0, i - 2):i]
            near_apos = (len(nxt) == 2 and nxt[0] in APOS and re.match(WORD, nxt[1])) or \
                        (len(prv) == 2 and prv[1] in APOS and re.match(WORD, prv[0]))
            if not near_apos:
                apos_only = False
    if not word:
        return "다른 단어의 일부로만 있음"
    if apos_only:
        return "아포스트로피 옆 조각으로만 있음"
    return "단어로 있음"


def context(text_raw: str, name: str, width: int = 100) -> str:
    t = unicodedata.normalize("NFKC", text_raw)
    i = t.lower().find(name)
    if i < 0:
        return t[:2 * width]
    return t[max(0, i - width):i] + "【" + t[i:i + len(name)] + "】" + t[i + len(name):i + len(name) + width]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True, help="원본 articles.parquet (읽기만)")
    ap.add_argument("--pre", type=Path, required=True, help="기존 전처리 결과 폴더 (fixedcluster_v1)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-examples", type=int, default=5)
    ap.add_argument("--n-verify", type=int, default=60, help="검증 표본: 후보 무리마다 이름 등장 수")
    ap.add_argument("--n-random", type=int, default=150, help="검증 표본: 무작위 기준 이름 등장 수")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.out.exists():
        print(f"[멈춤] 출력 폴더가 이미 있습니다: {a.out} (덮어쓰지 않음)")
        return 1
    rnd = random.Random(a.seed)
    rq = a.pre / "exports" / "rqvae_inputs"
    res: dict = {}

    train_ids = set(pl.read_parquet(rq / "article_master.parquet", columns=["article_id"])["article_id"].cast(pl.Int64).to_list())
    new_ids = set(pl.read_parquet(rq / "validation_article_master.parquet", columns=["article_id"])["article_id"].cast(pl.Int64).to_list())
    ids = train_ids | new_ids
    want = ["article_id", "title", "subtitle", "body", "published_time", "category_str", "article_type", "ner_clusters", "entity_groups"]
    have = pl.read_parquet_schema(a.raw)
    cols = [c for c in want if c in have]
    raw = pl.read_parquet(a.raw, columns=cols).with_columns(pl.col("article_id").cast(pl.Int64)) \
        .filter(pl.col("article_id").is_in(list(ids)))
    for c in set(want) - set(cols):
        raw = raw.with_columns(pl.lit(None).alias(c))
    print(f"대상 기사: Train {len(train_ids):,} + 새 기사 {len(new_ids):,} = {len(ids):,} · 원본에서 찾음 {raw.height:,}")
    res["대상"] = {"Train": len(train_ids), "새 기사": len(new_ids), "원본에서 찾음": raw.height}
    if raw.height != len(ids):
        print(f"   주의: 원본에 없는 기사 {len(ids) - raw.height:,}")

    # ------------------------------------------------------------ 1-1 열 상태
    def state(v):
        return "null" if v is None else ("빈 리스트" if len(v) == 0 else "값 있음")
    cross = Counter()
    mism, el = [], Counter()
    gvals = Counter()
    for aid, names, groups in raw.select("article_id", "ner_clusters", "entity_groups").iter_rows():
        cross[(state(names), state(groups))] += 1
        if names is not None and groups is not None and len(names) != len(groups):
            mism.append(aid)
        for s in names or []:
            el["이름 원소"] += 1
            if s is None:
                el["이름 null"] += 1
            elif str(s).strip() == "":
                el["이름 빈 문자열"] += 1
        for g in groups or []:
            el["유형 원소"] += 1
            gvals[g] += 1
            if g is None or str(g).strip() == "":
                el["유형 null · 빈 값"] += 1
    n = raw.height
    print("\n1-1. 두 열의 상태 (ner_clusters × entity_groups)")
    t11 = {}
    for (s1, s2), c in sorted(cross.items(), key=lambda kv: -kv[1]):
        t11[f"{s1} × {s2}"] = frac(c, n)
        print(f"   ner_clusters {s1:6s} × entity_groups {s2:6s} {c:>7,} ({pct(c, n)})")
    print(f"   두 열 길이가 다른 기사 {len(mism):,} · 원소: {dict(el)}")
    print(f"   유형 값: {dict(gvals.most_common())}")
    res["1-1 열 상태"] = {"교차": t11, "길이 다른 기사": len(mism), "길이 다른 기사 예": mism[:10], "원소": dict(el),
                       "유형 값": {str(k): v for k, v in gvals.most_common()}}

    # ------------------------------------------------------------ 1-2 · 1-3 전처리 대조와 기사 상태
    ents = pl.read_parquet(rq / "article_entities.parquet").with_columns(pl.col("article_id").cast(pl.Int64))
    kc = "canonical_entity_key" if "canonical_entity_key" in ents.columns else ents.columns[1]
    keys = defaultdict(set)
    for x, k in zip(ents["article_id"].to_list(), ents[kc].to_list()):
        if k is not None:
            keys[x].add(k)
    in_table = set(ents["article_id"].to_list())
    idf = pl.read_parquet(rq / "entity_idf.parquet")
    high = set(idf.filter(pl.col("is_high_df"))["entity"].to_list())

    rows, mentions = [], []
    lost_examples = []
    for r in raw.iter_rows(named=True):
        aid = r["article_id"]
        names, groups = r["ner_clusters"] or [], r["entity_groups"] or []
        base = set()
        for i, (s, g) in enumerate(zip(names, groups)):
            t, gg = normalize_entity_text(s), normalize_entity_group(g)
            if t and gg:
                base.add(f"{gg}::{t}")
                mentions.append((aid, i, str(s), gg, t))
        k = keys.get(aid, set())
        if not base:
            st = STATUS[0]
        elif not k:
            st = STATUS[1]
            if len(lost_examples) < 20:
                lost_examples.append({"article_id": aid, "원본 키": sorted(base)[:8], "전처리 표에 있음": aid in in_table})
        elif not (k - high):
            st = STATUS[2]
        else:
            st = STATUS[3]
        pt = r["published_time"]
        body = r["body"] or ""
        bl = len(body)
        rows.append({"article_id": aid, "split": "Train" if aid in train_ids else "새 기사", "status": st,
                     "n_raw_keys": len(base), "n_pre_keys": len(k), "n_cluster_keys": len(k - high),
                     "year": pt.year if pt is not None else None, "category_str": r["category_str"],
                     "article_type": r["article_type"], "body_len": bl,
                     "body_bin": next(lbl for lo, hi, lbl in BODY_BINS if lo <= bl <= hi),
                     "title": r["title"] or ""})
    st_df = pl.DataFrame(rows)
    raw_pairs = sum(1 for _ in mentions)
    print(f"\n1-2. 우리 전처리 대조: 원본 (이름, 유형) 유효 원소 {raw_pairs:,} → 기사 {st_df.height:,}")
    nk = st_df.filter(pl.col("n_raw_keys") > 0)
    shrink = nk.filter(pl.col("n_pre_keys") < pl.col("n_raw_keys")).height
    print(f"   원본에 개체가 있는 기사 {nk.height:,} 중 전처리 뒤 0개 {st_df.filter(pl.col('status') == STATUS[1]).height:,}"
          f" · 키 수가 줄어든 기사 {shrink:,} (정규화로 합쳐진 것 포함) · 전처리 개체 표에 없는 대상 기사 {len(ids - in_table):,}")
    res["1-2 전처리 대조"] = {"원본 유효 (이름, 유형)": raw_pairs, "원본 개체 있는 기사": nk.height,
                         "전처리 뒤 0개": st_df.filter(pl.col("status") == STATUS[1]).height,
                         "키 수가 줄어든 기사": shrink, "전처리 개체 표에 없는 기사": len(ids - in_table), "사라진 예": lost_examples}

    print("\n1-3 · 1-4. 기사 상태와 나눠 본 비율")
    def table(by):
        g = st_df.group_by(by).agg(pl.len().alias("n"), *[(pl.col("status") == s).sum().alias(s) for s in STATUS]).sort(by)
        out = {}
        for r in g.iter_rows(named=True):
            out[str(r[by])] = {"기사": r["n"], **{s: frac(r[s], r["n"]) for s in STATUS},
                               "사건 비교용 없음 (앞 셋 합)": frac(r["n"] - r[STATUS[3]], r["n"])}
        return out
    t14 = {}
    tot = {"기사": n, **{s: frac(st_df.filter(pl.col("status") == s).height, n) for s in STATUS}}
    t14["전체"] = tot
    print("   전체 " + " · ".join(f"{s} {tot[s]['분자']:,} ({pct(tot[s]['분자'], n)})" for s in STATUS))
    for by, name in (("split", "Train · 새 기사"), ("year", "발행 연도"), ("category_str", "카테고리"),
                     ("article_type", "article_type"), ("body_bin", "본문 길이")):
        t14[name] = table(by)
        print(f"   [{name}]")
        for k, v in t14[name].items():
            print(f"     {k:22s} {v['기사']:>6,} · 원본부터 없음 {pct(v[STATUS[0]]['분자'], v['기사']):>6}"
                  f" · 흔한 개체만 {pct(v[STATUS[2]]['분자'], v['기사']):>6} · 비교용 없음 {pct(v['사건 비교용 없음 (앞 셋 합)']['분자'], v['기사']):>6}")
    ex = {}
    for s in STATUS[:3]:
        d = st_df.filter(pl.col("status") == s)
        pick = rnd.sample(range(d.height), min(a.n_examples, d.height))
        ex[s] = [{k: d.row(i, named=True)[k] for k in ("article_id", "split", "year", "category_str", "article_type", "body_len", "title")}
                 for i in pick]
        for e in ex[s]:
            print(f"     예 · {s}: {e['article_id']} {e['year']} {e['category_str']} {e['article_type']} 본문 {e['body_len']:,}자 · {e['title'][:70]}")
    t14["예시"] = ex
    res["1-3·1-4 기사 상태"] = t14

    # ------------------------------------------------------------ 2-1 원문 대조
    text_of = {r["article_id"]: " ".join(x for x in (r["title"], r["subtitle"], r["body"]) if x) for r in raw.iter_rows(named=True)}
    ntext = {k: norm_text(v) for k, v in text_of.items()}
    m_rows = []
    for aid, pos, s, g, t in mentions:
        m_rows.append({"article_id": aid, "position": pos, "raw_entity": s, "entity_group": g, "name": t,
                       "where": where_in_text(t, ntext.get(aid, ""))})
    md = pl.DataFrame(m_rows)
    print(f"\n2-1. 이름이 원문(제목 · 부제목 · 본문)에 어떻게 있나 (이름 등장 {md.height:,}, 오류 확정 아님)")
    t21 = {}
    for w, c in md.group_by("where").len().sort("len", descending=True).iter_rows():
        top = Counter(md.filter(pl.col("where") == w)["name"].to_list()).most_common(10)
        t21[w] = {**frac(c, md.height), "기사": md.filter(pl.col("where") == w)["article_id"].n_unique(),
                  "많이 나온 이름": [f"{k} ({v})" for k, v in top]}
        print(f"   {w:22s} {c:>8,} ({pct(c, md.height)}) · 기사 {t21[w]['기사']:,} · 예: {', '.join(t21[w]['많이 나온 이름'][:8])}")
    res["2-1 원문 대조"] = t21

    # ------------------------------------------------------------ 2-2 같은 이름 여러 유형
    types = defaultdict(Counter)
    for t, g in zip(md["name"].to_list(), md["entity_group"].to_list()):
        types[t][g] += 1
    multi = {t for t, c in types.items() if len(c) > 1}
    major = {t: c.most_common(1)[0][0] for t, c in types.items()}
    in_multi = md.filter(pl.col("name").is_in(list(multi))).height
    minority = sum(1 for t, g in zip(md["name"].to_list(), md["entity_group"].to_list()) if t in multi and g != major[t])
    per_art = md.group_by(["article_id", "name"]).agg(pl.col("entity_group").n_unique().alias("k"))
    dup_in_art = per_art.filter(pl.col("k") > 1)
    t22 = {
        "A. 여러 유형으로 나온 이름의 등장 / 전체 이름 등장 (예전 29.9% 와 같은 방식)": frac(in_multi, md.height),
        "B. 여러 유형으로 나온 고유 이름 / 전체 고유 이름": frac(len(multi), len(types)),
        "C. 그 이름의 가장 많은 유형이 아닌 등장 / 전체 이름 등장 (유형 오류의 위쪽 한계, 정상 문맥 차이 포함)": frac(minority, md.height),
        "D. 같은 기사 안에서 같은 이름에 유형 2개 이상 / 전체 (기사, 이름)": frac(dup_in_art.height, per_art.height),
    }
    print("\n2-2. 같은 이름 여러 유형 (이름 = 정규화한 문자열)")
    for k, v in t22.items():
        print(f"   {k}: {v['분자']:,} / {v['분모']:,} = {pct(v['분자'], v['분모'])}")
    top = sorted(multi, key=lambda t: -sum(types[t].values()))[:25]
    t22["많이 나온 여러 유형 이름"] = [f"{t} {dict(types[t])}" for t in top]
    print("   많이 나온 예: " + "; ".join(t22["많이 나온 여러 유형 이름"][:12]))
    res["2-2 같은 이름 여러 유형"] = t22
    md = md.with_columns(
        pl.col("name").is_in(list(multi)).alias("multi_type_name"),
        pl.struct(["name", "entity_group"]).map_elements(lambda r: r["name"] in multi and r["entity_group"] != major[r["name"]],
                                                         return_dtype=pl.Boolean).alias("minority_type"))
    dup_keys = set(zip(dup_in_art["article_id"].to_list(), dup_in_art["name"].to_list()))
    md = md.with_columns(pl.struct(["article_id", "name"]).map_elements(lambda r: (r["article_id"], r["name"]) in dup_keys,
                                                                         return_dtype=pl.Boolean).alias("dup_type_in_article"))

    # ------------------------------------------------------------ 3. 검증용 표본
    groups = {
        "원문에 없음": md.filter(pl.col("where") == "원문에 없음"),
        "다른 단어의 일부로만 있음": md.filter(pl.col("where") == "다른 단어의 일부로만 있음"),
        "아포스트로피 옆 조각으로만 있음": md.filter(pl.col("where") == "아포스트로피 옆 조각으로만 있음"),
        "많은 유형이 아닌 등장": md.filter(pl.col("minority_type")),
        "같은 기사 안 유형 2개 이상": md.filter(pl.col("dup_type_in_article")),
        "무작위 기준": md,
    }
    sample = []
    for gname, d in groups.items():
        k = a.n_random if gname == "무작위 기준" else a.n_verify
        for i in rnd.sample(range(d.height), min(k, d.height)):
            r = d.row(i, named=True)
            sample.append({"sample_group": gname, "group_size": d.height, **{c: r[c] for c in ("article_id", "raw_entity", "entity_group", "name", "where")},
                           "major_type": major[r["name"]], "context": context(text_of.get(r["article_id"], ""), r["name"]),
                           "judge_label": "", "judge_note": ""})
    a.out.mkdir(parents=True)
    pl.DataFrame(sample).write_csv(a.out / "verify_sample.csv")
    st_df.write_parquet(a.out / "article_status.parquet")
    md.write_parquet(a.out / "mention_checks.parquet")
    (a.out / "audit.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str))
    print(f"\n3. 검증용 표본 {len(sample):,}줄 → {a.out / 'verify_sample.csv'} (judge_label 칸은 비어 있음)")
    print(f"저장: {a.out}")
    print("AUDIT_ORIGINAL_NER_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
