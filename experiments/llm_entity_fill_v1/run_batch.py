"""Batch API 로 보내고 받기. API 키는 환경 변수 ANTHROPIC_API_KEY 로만 받는다 (파일 · 채팅에 적지 않음).

  python experiments/llm_entity_fill_v1/run_batch.py estimate --out-dir <폴더>   # 입력 토큰 어림 (무료, 요청 20개 표본)
  python experiments/llm_entity_fill_v1/run_batch.py submit   --out-dir <폴더>   # 한 번만 보냄 (batch.json 있으면 멈춤)
  python experiments/llm_entity_fill_v1/run_batch.py fetch    --out-dir <폴더> [--wait]
  python experiments/llm_entity_fill_v1/run_batch.py parse    --out-dir <폴더>   # raw_results.jsonl → llm_entities.parquet

출력 (<out-dir>, 덮어쓰지 않음)
  batch.json          batch id · 보낸 시각 · 요청 파일 해시
  raw_results.jsonl   응답 원문 전체 (한 줄 = 기사 하나, API 가 준 그대로)
  llm_entities.parquet  article_id · 상태 · 개체 목록(JSON) · 토큰 사용량
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from common import article_id_of, ensure_new, log, sha256, write_json_new, write_parquet_new

# Batch 가격 (MTok 당 USD, 일반 가격의 50%). 어림용. 실제 청구는 콘솔에서 확인.
# 캐시 쓰기 = 입력의 1.25배, 캐시 읽기 = 입력의 0.1배로 어림 (Opus 5.5 캐시 읽기는 공시값).
# Haiku 5.5 는 요청 하나가 100K 토큰 이하일 때 가격 (이 실험은 모두 이하).
PRICES = {
    "claude-opus-5-5": {"input": 2.0, "output": 10.0, "cache_write": 2.5, "cache_read": 0.10},
    "claude-haiku-5-5": {"input": 0.05, "output": 0.25, "cache_write": 0.0625, "cache_read": 0.005},
}


def price_for(model: str) -> dict:
    if model not in PRICES:
        raise SystemExit(f"[멈춤] 가격표에 없는 모델: {model}. run_batch.py 의 PRICES 에 넣으세요.")
    return PRICES[model]


def model_of(out: Path) -> str:
    return json.loads((out / "settings.json").read_text(encoding="utf-8"))["model"]


def client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("[멈춤] ANTHROPIC_API_KEY 가 없습니다. export ANTHROPIC_API_KEY=... 로 넣고 다시 실행하세요.")
    import anthropic
    return anthropic.Anthropic()


def load_requests(out: Path) -> list[dict]:
    path = out / "requests.jsonl"
    if not path.exists():
        raise SystemExit(f"[멈춤] {path} 가 없습니다. make_requests.py 를 먼저 실행하세요.")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def cmd_estimate(out: Path, n_sample: int) -> int:
    reqs = load_requests(out)
    c = client()
    sample = random.Random(0).sample(reqs, min(n_sample, len(reqs)))
    toks = []
    for r in sample:
        p = r["params"]
        res = c.messages.count_tokens(model=p["model"], system=p["system"], messages=p["messages"],
                                      output_config=p["output_config"])
        toks.append(res.input_tokens)
    avg = sum(toks) / len(toks)
    total = avg * len(reqs)
    log(f"요청 {len(reqs):,}개, 표본 {len(toks)}개 평균 입력 {avg:,.0f} 토큰 → 전체 약 {total / 1e6:.2f}M 토큰")
    log(f"입력 비용 어림 (캐시 없다고 봄, {model_of(out)}): ${total / 1e6 * price_for(model_of(out))['input']:.2f}")
    log("출력(생각 포함) 토큰은 실제로 받아봐야 압니다. 품질 테스트 결과의 실제 사용량으로 전체 비용을 다시 계산하세요.")
    return 0


def cmd_submit(out: Path) -> int:
    batch_file = out / "batch.json"
    ensure_new(batch_file)
    reqs = load_requests(out)
    if len(reqs) > 100_000:
        raise SystemExit("[멈춤] 한 batch 는 요청 100,000개까지입니다")
    c = client()
    batch = c.messages.batches.create(requests=reqs)
    write_json_new(batch_file, {
        "batch_id": batch.id, "submitted_at": datetime.now(timezone.utc).isoformat(),
        "n_requests": len(reqs), "requests_sha256": sha256(out / "requests.jsonl"),
        "processing_status": batch.processing_status,
    })
    log(f"보냄: batch {batch.id} (요청 {len(reqs):,}개). 보통 1시간 안, 최대 24시간. 결과는 29일 동안 받을 수 있습니다.")
    return 0


def cmd_fetch(out: Path, wait: bool, poll_seconds: int) -> int:
    info = json.loads((out / "batch.json").read_text(encoding="utf-8"))
    raw_path = out / "raw_results.jsonl"
    ensure_new(raw_path)
    c = client()
    while True:
        b = c.messages.batches.retrieve(info["batch_id"])
        rc = b.request_counts
        log(f"상태 {b.processing_status}: 처리 중 {rc.processing}, 성공 {rc.succeeded}, 오류 {rc.errored}, "
            f"취소 {rc.canceled}, 만료 {rc.expired}")
        if b.processing_status == "ended":
            break
        if not wait:
            log("아직 안 끝났습니다. 나중에 다시 실행하거나 --wait 를 붙이세요.")
            return 2
        time.sleep(poll_seconds)
    n = 0
    tmp = raw_path.with_suffix(".jsonl.part")
    ensure_new(tmp)
    with open(tmp, "x", encoding="utf-8") as f:
        for res in c.messages.batches.results(info["batch_id"]):
            f.write(res.model_dump_json() + "\n")
            n += 1
    tmp.rename(raw_path)
    log(f"응답 원문 {n:,}개 저장 → {raw_path}")
    return cmd_parse(out)


def parse_line(obj: dict) -> dict:
    """응답 한 줄 → 기사 한 행. JSON 이 깨졌거나 잘렸으면 parse_error 에 적는다."""
    row = {"article_id": article_id_of(obj["custom_id"]), "custom_id": obj["custom_id"],
           "result_type": obj["result"]["type"], "stop_reason": None, "entities_json": None,
           "n_entities": None, "parse_error": None, "input_tokens": 0, "output_tokens": 0,
           "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    if row["result_type"] != "succeeded":
        err = obj["result"].get("error") or {}
        row["parse_error"] = json.dumps(err, ensure_ascii=False)[:500]
        return row
    msg = obj["result"]["message"]
    row["stop_reason"] = msg.get("stop_reason")
    usage = msg.get("usage") or {}
    for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
        row[k] = int(usage.get(k) or 0)
    if row["stop_reason"] in ("max_tokens", "refusal"):
        row["parse_error"] = f"stop_reason={row['stop_reason']}"
        return row
    text = next((b.get("text") for b in msg.get("content", []) if b.get("type") == "text"), None)
    try:
        data = json.loads(text)
        ents = [{"type": str(e["type"]), "name": str(e["name"])} for e in data["entities"]]
    except Exception as e:  # noqa: BLE001  (원문은 raw_results.jsonl 에 그대로 남아 있음)
        row["parse_error"] = f"{type(e).__name__}: {e}"[:500]
        return row
    row["entities_json"] = json.dumps(ents, ensure_ascii=False)
    row["n_entities"] = len(ents)
    return row


def cmd_parse(out: Path) -> int:
    dst = out / "llm_entities.parquet"
    ensure_new(dst)
    rows = []
    with open(out / "raw_results.jsonl", encoding="utf-8") as f:
        for line in f:
            rows.append(parse_line(json.loads(line)))
    df = pl.DataFrame(rows, schema_overrides={"stop_reason": pl.String, "entities_json": pl.String,
                                              "n_entities": pl.Int64, "parse_error": pl.String})
    tg = pl.read_parquet(out / "targets.parquet", columns=["article_id"])
    missing = set(tg["article_id"].to_list()) - set(df["article_id"].to_list())
    write_parquet_new(df.sort("article_id"), dst)
    ok = df.filter(pl.col("entities_json").is_not_null()).height
    pr = price_for(model_of(out))
    cost = sum(df[k].sum() / 1e6 * p for k, p in [("input_tokens", pr["input"]), ("output_tokens", pr["output"]),
                                                   ("cache_creation_input_tokens", pr["cache_write"]),
                                                   ("cache_read_input_tokens", pr["cache_read"])])
    log(f"정리: {df.height:,}개 중 개체 목록을 얻은 기사 {ok:,}, 실패 {df.height - ok:,}, 응답 없는 기사 {len(missing):,}")
    log(f"토큰: 입력 {df['input_tokens'].sum():,} · 출력 {df['output_tokens'].sum():,} · "
        f"캐시 쓰기 {df['cache_creation_input_tokens'].sum():,} · 캐시 읽기 {df['cache_read_input_tokens'].sum():,}"
        f" → 어림 ${cost:.2f}")
    log(f"저장 → {dst}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["estimate", "submit", "fetch", "parse"])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--poll-seconds", type=int, default=60)
    ap.add_argument("--n-sample", type=int, default=20)
    a = ap.parse_args()
    if a.command == "estimate":
        return cmd_estimate(a.out_dir, a.n_sample)
    if a.command == "submit":
        return cmd_submit(a.out_dir)
    if a.command == "fetch":
        return cmd_fetch(a.out_dir, a.wait, a.poll_seconds)
    return cmd_parse(a.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
