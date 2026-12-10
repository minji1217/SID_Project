"""1단계 품질 테스트 채점: LLM 개체를 원래 개체와 비교한다 (API 안 씀).

  python experiments/llm_entity_fill_v1/eval_quality.py --out-dir data/output/llm_entity_fill_v1/quality \
      --input-dir ... --map ... --raw-dir data/raw

LLM 개체 정리는 실제 실험과 같다: 기본 정리 → 소유격 표 → 하이픈 표 (적용만).
"목록 안"은 Train 개체 목록(entity_idf)에 있는 키. 방법 2 는 이것만 쓴다.

지표
  개체 일치    정밀도(LLM 개체 중 원래 개체), 재현율(원래 개체 중 LLM 이 찾은 것). 종류까지 같아야 맞음.
               이름만 비교한 값도 같이 본다 (차이 = 종류를 다르게 붙인 것).
  목록 일치율  LLM 개체 중 Train 개체 목록에 있는 비율
  사건 연결    같은 카테고리 · 72시간 안 Train 기사와의 짝마다
               원래: sim(원래 개체, 상대 원래 개체) ≥ 0.3 / LLM: sim(LLM 개체, 상대 원래 개체) ≥ 0.3
               둘 다 흔한 개체를 뺀 집합 · Train IDF 로 계산 (사건 묶기와 같은 규칙)
  비용         실제 토큰 사용량 → 기사당 비용 → 2단계 대상 수로 늘린 어림

출력 (<out-dir>, 덮어쓰지 않음): quality_report.json, quality_report.md, per_article.parquet, link_pairs.parquet
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import polars as pl

from common import Inputs, ensure_new, llm_keys, log, similarity, write_json_new, write_parquet_new
from run_batch import price_for


def name_only(keys: set[str]) -> set[str]:
    return {k.split("::", 1)[1] for k in keys}


def prf(tp: int, n_pred: int, n_gold: int) -> dict:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "tp": tp, "n_pred": n_pred, "n_gold": n_gold}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--map", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--n-show", type=int, default=15, help="보고서에 보여줄 틀린 예 기사 수")
    args = ap.parse_args()
    out = args.out_dir
    dsts = [out / f for f in ("quality_report.json", "quality_report.md", "per_article.parquet", "link_pairs.parquet")]
    ensure_new(*dsts)

    inp = Inputs(args.input_dir, args.map, args.raw_dir)
    settings = json.loads((out / "settings.json").read_text(encoding="utf-8"))
    tg = pl.read_parquet(out / "targets.parquet")
    le = pl.read_parquet(out / "llm_entities.parquet")
    if settings["stage"] != "quality":
        raise SystemExit("[멈춤] quality 단계 폴더가 아닙니다")
    df = tg.join(le, on=["article_id", "custom_id"], how="left")
    ok = df.filter(pl.col("entities_json").is_not_null())
    log(f"대상 {df.height}개 중 채점 가능 {ok.height}개")

    # ---- 기사별 비교
    rows, tot = [], Counter()
    type_conf = Counter()
    for r in ok.iter_rows(named=True):
        a = r["article_id"]
        gold = inp.entities.get(a, set())
        ents = json.loads(r["entities_json"])
        k = llm_keys(inp, ents)
        pred, kept = k["all"], k["kept"]
        g_clu, p_clu = gold - inp.high_df, kept - inp.high_df
        p_clu_all = pred - inp.high_df
        tot["gold"] += len(gold); tot["pred"] += len(pred); tot["kept"] += len(kept)
        tot["tp"] += len(gold & pred); tot["tp_kept"] += len(gold & kept)
        tot["name_tp"] += len(name_only(gold) & name_only(pred))
        tot["name_pred"] += len(name_only(pred)); tot["name_gold"] += len(name_only(gold))
        tot["g_clu"] += len(g_clu); tot["p_clu"] += len(p_clu); tot["tp_clu"] += len(g_clu & p_clu)
        tot["map_changed"] += k["map_changed"]; tot["raw_items"] += len(ents)
        tot["p_clu_empty"] += not p_clu
        tot["p_clu_all"] += len(p_clu_all); tot["tp_clu_all"] += len(g_clu & p_clu_all)
        tot["p_clu_all_empty"] += not p_clu_all
        # 이름은 같은데 종류가 다른 것
        gmap = {}
        for key in gold:
            t, n = key.split("::", 1)
            gmap.setdefault(n, set()).add(t)
        for key in pred - gold:
            t, n = key.split("::", 1)
            for gt in gmap.get(n, ()):
                type_conf[f"{gt}→{t}"] += 1
        rows.append({"article_id": a, "model_category_id": r["model_category_id"], "n_gold": len(gold),
                     "n_pred": len(pred), "n_kept": len(kept), "tp": len(gold & pred),
                     "gold_only": sorted(gold - pred), "pred_only": sorted(pred - gold),
                     "dropped": sorted(k["dropped"]), "n_gold_clu": len(g_clu), "n_pred_clu": len(p_clu),
                     "pred_clu": sorted(p_clu), "pred_clu_all": sorted(p_clu_all)})
    per = pl.DataFrame(rows)

    # ---- 사건 연결 (같은 카테고리, 72시간 안 Train 기사)
    train = inp.train.sort("published_time")
    by_cat: dict[int, list[tuple]] = {}
    for aid, cat, t in train.select("article_id", "model_category_id", "published_time").iter_rows():
        by_cat.setdefault(cat, []).append((aid, t))
    pred_sets = {"all": {r["article_id"]: set(r["pred_clu_all"]) for r in rows},
                 "kept": {r["article_id"]: set(r["pred_clu"]) for r in rows}}
    meta = {r["article_id"]: (r["model_category_id"], r["published_time"]) for r in ok.iter_rows(named=True)}
    links = []
    for a, (cat, t) in meta.items():
        g_a = inp.clustering_set(a)
        for b, tb in by_cat.get(cat, []):
            if b == a or abs(tb - t) > inp.window:
                continue
            g_b = inp.clustering_set(b)
            sg = similarity(inp, g_a, g_b)
            s_all = similarity(inp, pred_sets["all"][a], g_b)
            s_kept = similarity(inp, pred_sets["kept"][a], g_b)
            if max(sg, s_all, s_kept) >= inp.threshold:
                links.append({"article_id": a, "other_id": b, "sim_gold": round(sg, 4), "sim_llm_all": round(s_all, 4),
                              "sim_llm_kept": round(s_kept, 4), "link_gold": sg >= inp.threshold,
                              "link_llm_all": s_all >= inp.threshold, "link_llm_kept": s_kept >= inp.threshold})
    lk = pl.DataFrame(links, schema={"article_id": pl.Int64, "other_id": pl.Int64, "sim_gold": pl.Float64,
                                     "sim_llm_all": pl.Float64, "sim_llm_kept": pl.Float64, "link_gold": pl.Boolean,
                                     "link_llm_all": pl.Boolean, "link_llm_kept": pl.Boolean})

    def link_stats(col: str) -> dict:
        both = lk.filter(pl.col("link_gold") & pl.col(col)).height
        miss = lk.filter(pl.col("link_gold") & ~pl.col(col)).height
        wrong = lk.filter(~pl.col("link_gold") & pl.col(col)).height
        had = set(lk.filter(pl.col("link_gold"))["article_id"].to_list())
        rec = set(lk.filter(pl.col("link_gold") & pl.col(col))["article_id"].to_list())
        return {"both": both, "gold_only_missed": miss, "llm_only_wrong": wrong,
                "link_precision": round(both / (both + wrong), 4) if both + wrong else None,
                "link_recall": round(both / (both + miss), 4) if both + miss else None,
                "articles_with_gold_link": len(had), "articles_recovered": len(rec)}

    # ---- 비용
    used = ok.select("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens").sum()
    pr = price_for(settings["model"])
    cost = sum(float(used[k][0]) / 1e6 * p for k, p in [("input_tokens", pr["input"]), ("output_tokens", pr["output"]),
                                                        ("cache_creation_input_tokens", pr["cache_write"]),
                                                        ("cache_read_input_tokens", pr["cache_read"])])
    c = settings["counts"]
    n_fill = c["train_no_entity"] + c["train_only_common_entity"] + c["new_no_entity"] + c["new_only_common_entity"]
    per_art = cost / max(ok.height, 1)

    report = {
        "n_targets": df.height, "n_scored": ok.height,
        "n_failed": df.height - ok.height,
        "failures": df.filter(pl.col("entities_json").is_null()).select("article_id", "parse_error").to_dicts()[:20],
        "entity_match_all": prf(tot["tp"], tot["pred"], tot["gold"]),
        "entity_match_name_only": prf(tot["name_tp"], tot["name_pred"], tot["name_gold"]),
        "entity_match_kept_only": prf(tot["tp_kept"], tot["kept"], tot["gold"]),
        "entity_match_clustering_all": prf(tot["tp_clu_all"], tot["p_clu_all"], tot["g_clu"]),
        "entity_match_clustering_kept": prf(tot["tp_clu"], tot["p_clu"], tot["g_clu"]),
        "vocab_in_rate": round(tot["kept"] / tot["pred"], 4) if tot["pred"] else 0.0,
        "map_changed_items": tot["map_changed"], "raw_items": tot["raw_items"],
        "articles_llm_clustering_empty_all": tot["p_clu_all_empty"],
        "articles_llm_clustering_empty_kept": tot["p_clu_empty"],
        "type_confusion_top": type_conf.most_common(10),
        "links_all": link_stats("link_llm_all"),
        "links_kept": link_stats("link_llm_kept"),
        "cost": {"tokens": {k: int(used[k][0]) for k in used.columns}, "usd_this_run": round(cost, 3),
                 "usd_per_article": round(per_art, 5), "fill_targets": n_fill,
                 "usd_fill_estimate": round(per_art * n_fill, 2), "price_per_mtok_batch": pr},
        "settings": {k: settings.get(k) for k in ("prompt_version", "model", "effort", "n_examples", "example_mode", "seed", "max_body_chars")},
    }
    write_json_new(out / "quality_report.json", report)
    write_parquet_new(per, out / "per_article.parquet")
    write_parquet_new(lk, out / "link_pairs.parquet")

    # ---- 사람이 읽는 보고서
    def line(name: str, m: dict) -> str:
        return f"| {name} | {m['precision']:.1%} | {m['recall']:.1%} | {m['f1']:.1%} | {m['n_pred']:,} | {m['n_gold']:,} |"
    md = [f"# LLM 개체 품질 테스트 ({ok.height}/{df.height}개 채점)", "",
          f"프롬프트 {settings.get('prompt_version', 'p1')} · 모델 {settings['model']} · effort {settings['effort']} · 예시 {settings['n_examples']}개 ({'기사마다 새로' if settings.get('example_mode', 'per_category') == 'per_article' else '카테고리마다 같음'}) · seed {settings['seed']}", "",
          "## 개체 일치 (원래 개체 = 정답)", "",
          "| 비교 | 정밀도 | 재현율 | F1 | LLM 개수 | 원래 개수 |", "|---|---|---|---|---|---|",
          line("종류까지 같아야 맞음", report["entity_match_all"]),
          line("이름만 비교", report["entity_match_name_only"]),
          line("목록 안 개체만", report["entity_match_kept_only"]),
          line("사건 비교용, LLM 개체 전부 (주 실험: 재생성)", report["entity_match_clustering_all"]),
          line("사건 비교용, 목록 안 개체만 (참고: 고정)", report["entity_match_clustering_kept"]), "",
          f"- 목록 일치율: LLM 개체 중 Train 개체 목록에 있는 비율 **{report['vocab_in_rate']:.1%}**",
          f"- 변환표로 바뀐 LLM 개체: {tot['map_changed']:,}개 / {tot['raw_items']:,}개",
          f"- LLM 개체로는 사건 비교용 개체가 하나도 없는 기사: 전부 쓰면 {tot['p_clu_all_empty']}개 · 목록 안만 쓰면 {tot['p_clu_empty']}개",
          f"- 종류가 다르게 붙은 것 (원래→LLM): {', '.join(f'{k} {v}' for k, v in report['type_confusion_top']) or '없음'}", "",
          "## 사건 연결 (같은 카테고리 · 72시간 안 Train 기사와의 짝)", "",
          "Train IDF 로 계산. 목록에 없는 새 이름은 처음 보는 개체 점수를 씀 (재생성하면 실제 점수는 조금 달라짐).", "",
          "| LLM 개체 | 둘 다 연결 | 원래만 연결(놓침) | LLM 만 연결(잘못 연결) | 연결 정밀도 | 연결 재현율 | 짝 다시 찾은 기사 |",
          "|---|---|---|---|---|---|---|",
          *[f"| {name} | {L['both']} | {L['gold_only_missed']} | **{L['llm_only_wrong']}** | {L['link_precision']} | "
            f"{L['link_recall']} | {L['articles_recovered']}/{L['articles_with_gold_link']} |"
            for name, L in [("전부 (주 실험)", report["links_all"]), ("목록 안만 (참고)", report["links_kept"])]], "",
          "## 비용 (Batch 가격 어림)", "",
          f"- 이번 {ok.height}개: ${cost:.2f} (기사당 ${per_art:.4f})",
          f"- 2단계 대상 {n_fill:,}개로 늘리면: 약 **${per_art * n_fill:.2f}**",
          f"- 토큰: {', '.join(f'{k} {v:,}' for k, v in report['cost']['tokens'].items())}", "",
          f"## 틀린 예 (처음 {args.n_show}개 기사)", ""]
    for r in sorted(rows, key=lambda r: -(len(r["gold_only"]) + len(r["pred_only"])))[:args.n_show]:
        md.append(f"- 기사 {r['article_id']}: 원래만 {r['gold_only'][:8]} / LLM만 {r['pred_only'][:8]}")
    if report["failures"]:
        md += ["", "## 실패한 요청", ""] + [f"- {f['article_id']}: {f['parse_error']}" for f in report["failures"]]
    ensure_new(out / "quality_report.md")
    (out / "quality_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log("\n".join(md[:32]))
    log(f"보고서 → {out / 'quality_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
