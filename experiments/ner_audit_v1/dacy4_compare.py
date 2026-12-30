"""품질 테스트 기사 300개: 원래 NER · LLM · DaCy 4종류 개체 비교 (API 안 씀, 프로젝트 환경).

  python experiments/ner_audit_v1/dacy4_compare.py \
      --quality-dir data/output/llm_entity_fill_v1/quality_claude-haiku-5-5_p2_ex5 \
      --dacy-dir <quality-dir>/dacy4 --input-dir ... --map ... --raw-dir data/raw

세 가지를 같은 규칙으로 정리한 뒤 비교한다.
  - 종류: 4종류로 맞춤 (PROD · EVENT → MISC). DaCy 가 4종류만 내기 때문.
  - 이름: 기본 정리(소문자 · 공백) → 소유격 표 → 하이픈 표 (이름 기준으로 적용, 세 쪽 모두 같게).
  - 사건 비교용 개체 = 개체 − 흔한 개체 (흔한 개체도 4종류로 바꿔서 뺌).
지표
  개체 일치    원래 NER 을 기준으로 정밀도 · 재현율 (종류까지 / 이름만). LLM 기준 DaCy 도 같이.
  종류 갈림    같은 이름이 300개 안에서 2종류 이상으로 붙은 경우 (쪽마다)
  짧은 조각    2글자 이하 이름 (예: 'i', 's')
  사건 연결은 재지 않는다: 상대 기사는 원래 NER 개체라 공정한 비교가 안 됨 (전체 기사를 다시 뽑아야 잴 수 있음).
출력 (<dacy-dir>, 덮어쓰지 않음): dacy4_report.md · dacy4_report.json · dacy4_per_article.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm_entity_fill_v1"))
from common import Inputs, ensure_new, log, normalize_entity_group, normalize_entity_text, write_json_new, write_parquet_new  # noqa: E402

TO4 = {"PER": "PER", "ORG": "ORG", "LOC": "LOC", "MISC": "MISC", "PROD": "MISC", "EVENT": "MISC"}
SYSTEMS = ["orig", "llm", "dacy"]
NAMES = {"orig": "원래 NER", "llm": "LLM", "dacy": "DaCy 4종류"}


def name_map(key_map: dict[str, str]) -> dict[str, str]:
    """종류::이름 표 → 이름 표. 종류마다 결과가 다르면 쓰지 않는다."""
    seen: dict[str, set[str]] = defaultdict(set)
    for v, c in key_map.items():
        seen[v.split("::", 1)[1]].add(c.split("::", 1)[1])
    return {v: next(iter(cs)) for v, cs in seen.items() if len(cs) == 1}


class Keyer:
    def __init__(self, inp: Inputs):
        self.pos, self.hyp = name_map(inp.possessive_map), name_map(inp.hyphen_map)

    def name(self, raw: str) -> str | None:
        n = normalize_entity_text(raw)
        if n is None:
            return None
        n = self.pos.get(n, n)
        return self.hyp.get(n, n)

    def key(self, etype: str, raw_name: str) -> str | None:
        t = TO4.get(normalize_entity_group(etype) or "")
        n = self.name(raw_name)
        return f"{t}::{n}" if t and n else None

    def from_key(self, key: str) -> str | None:  # 원래 개체 (이미 정리된 키)
        t, n = key.split("::", 1)
        return self.key(t, n)


def prf(pred: list[set], gold: list[set], name_only: bool = False) -> dict:
    f = (lambda s: {k.split("::", 1)[1] for k in s}) if name_only else (lambda s: s)
    tp = sum(len(f(p) & f(g)) for p, g in zip(pred, gold))
    npred, ngold = sum(len(f(p)) for p in pred), sum(len(f(g)) for g in gold)
    p = tp / npred if npred else 0.0
    r = tp / ngold if ngold else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "tp": tp, "n_pred": npred, "n_gold": ngold}


def multi_type(sets: list[set]) -> dict:
    types: dict[str, set[str]] = defaultdict(set)
    for s in sets:
        for k in s:
            t, n = k.split("::", 1)
            types[n].add(t)
    multi = {n: sorted(ts) for n, ts in types.items() if len(ts) > 1}
    return {"names": len(types), "multi": len(multi), "rate": round(len(multi) / len(types), 4) if types else 0.0,
            "examples": sorted(multi.items())[:15]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality-dir", type=Path, required=True)
    ap.add_argument("--dacy-dir", type=Path, required=True)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--map", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--n-show", type=int, default=12, help="보고서에 보여줄 기사 수 (무작위, seed 42)")
    args = ap.parse_args()
    out = args.dacy_dir
    dsts = [out / "dacy4_report.md", out / "dacy4_report.json", out / "dacy4_per_article.parquet"]
    ensure_new(*dsts)

    inp = Inputs(args.input_dir, args.map, args.raw_dir)
    kr = Keyer(inp)
    tg = pl.read_parquet(args.quality_dir / "targets.parquet").with_columns(pl.col("article_id").cast(pl.Int64))
    le = pl.read_parquet(args.quality_dir / "llm_entities.parquet").with_columns(pl.col("article_id").cast(pl.Int64))
    meta = json.loads((out / "dacy4_meta.json").read_text(encoding="utf-8"))
    de = pl.read_parquet(out / "dacy4_entities.parquet")
    if sorted(meta["article_ids"]) != sorted(tg["article_id"].to_list()):
        raise SystemExit("[멈춤] DaCy 를 돌린 기사와 품질 테스트 기사가 다릅니다")

    llm_json = {a: j for a, j in zip(le["article_id"].to_list(), le["entities_json"].to_list()) if j is not None}
    ids = [a for a in tg["article_id"].to_list() if a in llm_json]  # LLM 실패 기사는 셋 다 뺌
    dacy_raw: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for a, lab, txt in de.select("article_id", "label", "text").iter_rows():
        dacy_raw[a].append((lab, txt))

    def to_set(pairs) -> set[str]:
        return {k for k in (kr.key(t, n) for t, n in pairs) if k}

    S = {s: [] for s in SYSTEMS}
    for a in ids:
        S["orig"].append({k for k in (kr.from_key(x) for x in inp.entities.get(a, ())) if k})
        S["llm"].append(to_set((e.get("type", ""), e.get("name", "")) for e in json.loads(llm_json[a])))
        S["dacy"].append(to_set(dacy_raw.get(a, [])))
    high4 = {k for k in (kr.from_key(x) for x in inp.high_df) if k}
    C = {s: [x - high4 for x in S[s]] for s in SYSTEMS}

    n = len(ids)
    rep: dict = {"n_articles": n, "n_targets": tg.height, "dacy_meta": {k: v for k, v in meta.items() if k != "article_ids"}}
    rep["counts"] = {s: {"entities": sum(map(len, S[s])), "per_article": round(float(np.mean([len(x) for x in S[s]])), 2),
                         "clustering_entities": sum(map(len, C[s])),
                         "clustering_empty_articles": sum(1 for x in C[s] if not x),
                         "types": dict(Counter(k.split("::", 1)[0] for x in S[s] for k in x).most_common()),
                         "short_names_le2": sum(1 for x in S[s] for k in x if len(k.split("::", 1)[1]) <= 2)}
                     for s in SYSTEMS}
    rep["vs_orig"] = {s: {"type4": prf(S[s], S["orig"]), "name_only": prf(S[s], S["orig"], True),
                          "clustering": prf(C[s], C["orig"])} for s in ("llm", "dacy")}
    rep["dacy_vs_llm"] = {"type4": prf(S["dacy"], S["llm"]), "name_only": prf(S["dacy"], S["llm"], True)}
    # 이름은 같고 종류만 다른 것 (원래 → DaCy, LLM → DaCy)
    for ref in ("orig", "llm"):
        conf = Counter()
        for g, p in zip(S[ref], S["dacy"]):
            gm = defaultdict(set)
            for k in g:
                t, nm = k.split("::", 1)
                gm[nm].add(t)
            for k in p - g:
                t, nm = k.split("::", 1)
                for gt in gm.get(nm, ()):
                    conf[f"{gt}→{t}"] += 1
        rep[f"type_conf_{ref}_to_dacy"] = conf.most_common(8)
    rep["multi_type_within_300"] = {s: multi_type(S[s]) for s in SYSTEMS}
    # 한 쪽에만 있는 이름 (기사 수 기준 상위)
    only = {}
    for s, others in [("dacy", ("orig", "llm")), ("orig", ("dacy",)), ("llm", ("dacy",))]:
        c = Counter()
        for i in range(n):
            other_names = set().union(*({k.split("::", 1)[1] for k in S[o][i]} for o in others))
            for k in S[s][i]:
                if k.split("::", 1)[1] not in other_names:
                    c[k] += 1
        only[s] = c.most_common(25)
    rep["only_top"] = {"dacy_not_orig_not_llm": only["dacy"], "orig_not_dacy": only["orig"], "llm_not_dacy": only["llm"]}

    per = pl.DataFrame([{"article_id": a, **{f"n_{s}": len(S[s][i]) for s in SYSTEMS},
                         **{f"n_clu_{s}": len(C[s][i]) for s in SYSTEMS},
                         **{s: sorted(S[s][i]) for s in SYSTEMS}} for i, a in enumerate(ids)])
    write_parquet_new(per, out / "dacy4_per_article.parquet")
    write_json_new(out / "dacy4_report.json", rep)

    # ---- 사람이 읽는 보고서
    def pct(m: dict) -> str:
        return f"{m['precision']:.1%} | {m['recall']:.1%} | {m['f1']:.1%}"
    cnt = rep["counts"]
    md = [f"# 원래 NER · LLM · DaCy 4종류 비교 (품질 테스트 {n}/{tg.height}개)", "",
          f"DaCy {meta['model']} {meta.get('model_version')} · 기사 {meta['n_articles']}개 {meta['seconds']}s · 종류는 4종류로 맞춤 (PROD · EVENT → MISC)", "",
          "## 개수", "",
          "| | 개체 | 기사당 | 사건 비교용 | 비교용 0개 기사 | 2글자 이하 | 종류별 |", "|---|---|---|---|---|---|---|",
          *[f"| {NAMES[s]} | {cnt[s]['entities']:,} | {cnt[s]['per_article']} | {cnt[s]['clustering_entities']:,} | "
            f"{cnt[s]['clustering_empty_articles']} | {cnt[s]['short_names_le2']} | "
            f"{' · '.join(f'{t} {v}' for t, v in cnt[s]['types'].items())} |" for s in SYSTEMS], "",
          "## 원래 NER 기준 일치 (정밀도 | 재현율 | F1)", "",
          "| 비교 | 4종류까지 | 이름만 | 사건 비교용 |", "|---|---|---|---|",
          *[f"| {NAMES[s]} | {pct(rep['vs_orig'][s]['type4'])} | {pct(rep['vs_orig'][s]['name_only'])} | "
            f"{pct(rep['vs_orig'][s]['clustering'])} |" for s in ("llm", "dacy")],
          f"| DaCy (LLM 기준) | {pct(rep['dacy_vs_llm']['type4'])} | {pct(rep['dacy_vs_llm']['name_only'])} | – |", "",
          f"- 종류만 다른 것 (원래→DaCy): {', '.join(f'{k} {v}' for k, v in rep['type_conf_orig_to_dacy']) or '없음'}",
          f"- 종류만 다른 것 (LLM→DaCy): {', '.join(f'{k} {v}' for k, v in rep['type_conf_llm_to_dacy']) or '없음'}", "",
          "## 300개 안에서 같은 이름이 2종류 이상", "",
          *[f"- {NAMES[s]}: {m['multi']} / {m['names']} 이름 ({m['rate']:.1%}) 예: "
            f"{'; '.join(f'{nm} {ts}' for nm, ts in m['examples'][:8])}"
            for s, m in rep["multi_type_within_300"].items()], "",
          "## 한쪽에만 있는 개체 (기사 수 상위)", "",
          f"- DaCy 만 (원래 · LLM 둘 다 없음): {', '.join(f'{k} {v}' for k, v in only['dacy'])}",
          f"- 원래만 (DaCy 없음): {', '.join(f'{k} {v}' for k, v in only['orig'])}",
          f"- LLM 만 (DaCy 없음): {', '.join(f'{k} {v}' for k, v in only['llm'])}", "",
          f"## 기사 예시 (무작위 {args.n_show}개, seed 42)", ""]
    texts = inp.load_texts(ids).select("article_id", "title")
    title = dict(texts.iter_rows())
    rng = np.random.default_rng(42)
    for i in sorted(rng.choice(n, size=min(args.n_show, n), replace=False).tolist()):
        a = ids[i]
        md.append(f"### {a} · {title.get(a, '')}")
        for s in SYSTEMS:
            md.append(f"- {NAMES[s]}: {', '.join(sorted(S[s][i])) or '(없음)'}")
        md.append("")
    (out / "dacy4_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log("\n".join(md))
    log(f"보고서 → {out / 'dacy4_report.md'}")
    print("DACY4_COMPARE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
