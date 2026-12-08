"""사전 확인 6: 데이터 누수 확인 (읽기만).

    python check_leakage.py --c2-root data/output/c2_fixed_v1 --input-dir <rqvae_inputs> --raw-dir data/raw

  a. 클릭 수는 Train behaviors 에서만: 원본 Train behaviors 로 다시 센 값 = train_clicks (Validation behaviors 는 안 씀)
  b. Train behaviors 기간이 Validation behaviors 보다 앞 (두 파일이 있으면)
  c. 사건 · C2 표 · 중심에 쓰인 기사 = Train 기사만 (Validation 전용 기사 없음)
  d. 개체 IDF 는 Train 기사 수로 만든 것 (entity_idf_meta.train_article_count = Train 기사 수)
  e. 새 기사가 붙은 Train 사건의 마지막 시각 ≤ 그 기사 시각 (미래 사건에 붙지 않음)
  f. 새 기사 C2 표에 클릭 열이 없음 (새 기사 C2 는 e5 · 개체 · 시각 · 고정 중심만으로 정함)
Q3 초기화가 Train 기사만 쓰는지, Validation 앞 절반 / Test 시간 순서는 smoke_verify.py · compare_candidates.py 에서 본다.
"""
import argparse
import json
import sys
from pathlib import Path

import polars as pl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c2-root", required=True)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--raw-dir", required=True)
    a = ap.parse_args()
    root, inp, raw = Path(a.c2_root), Path(a.input_dir), Path(a.raw_dir)
    fails = 0

    def chk(ok, msg):
        nonlocal fails
        print(("   통과  " if ok else "   실패  ") + msg)
        fails += 0 if ok else 1

    am = pl.read_parquet(inp / "article_master.parquet")
    vm = pl.read_parquet(inp / "validation_article_master.parquet")
    train_ids, val_ids = set(am["article_id"]), set(vm["article_id"])

    # a
    beh = pl.read_parquet(raw / "train/behaviors.parquet", columns=["impression_id", "user_id", "article_ids_clicked"])
    beh = beh.filter(pl.col("impression_id").is_not_null() & pl.col("user_id").is_not_null()
                     & pl.col("article_ids_clicked").is_not_null() & (pl.col("article_ids_clicked").list.len() > 0))
    rc = {}
    for x in beh["article_ids_clicked"].explode().drop_nulls().to_list():
        rc[int(x)] = rc.get(int(x), 0) + 1
    tc = pl.read_parquet(root / "shared/train_clicks.parquet")
    chk(set(tc["article_id"]) == train_ids, "train_clicks 기사 = Train 기사")
    chk(all(rc.get(int(x), 0) == int(c) for x, c in tc.iter_rows()), "클릭 수 = 원본 Train behaviors 로 다시 센 값 (Validation 클릭 안 씀)")

    # b
    vb = raw / "validation/behaviors.parquet"
    if vb.exists():
        t_tr = pl.read_parquet(raw / "train/behaviors.parquet", columns=["impression_time"])["impression_time"]
        t_va = pl.read_parquet(vb, columns=["impression_time"])["impression_time"]
        chk(t_tr.max() < t_va.min(), f"Train 노출 기간({t_tr.min()} ~ {t_tr.max()}) < Validation 노출 시작({t_va.min()})")
    else:
        print("   건너뜀 Validation behaviors 파일 없음 (b)")

    # c
    ae = pl.read_parquet(root / "shared/article_events.parquet")
    chk(set(ae["article_id"]) == train_ids and not (set(ae["article_id"]) & val_ids), "사건 표 = Train 기사만")
    for v in sorted(p for p in root.glob("a*_g*") if p.is_dir()):
        ac = pl.read_parquet(v / "article_c2.parquet")
        nc = pl.read_parquet(v / "new_article_c2.parquet")
        chk(set(ac["article_id"]) == train_ids and set(nc["article_id"]) == val_ids,
            f"{v.name}: C2 표(중심 계산) = Train 기사, 새 기사 표 = Validation 전용 기사")
        chk(not any("click" in c for c in nc.columns), f"{v.name}: 새 기사 C2 표에 클릭 열 없음")

    # d
    meta = json.loads((inp / "entity_idf_meta.json").read_text())
    chk(int(meta.get("train_article_count", -1)) == am.height, f"IDF 기준 기사 수 {meta.get('train_article_count')} = Train 기사 {am.height}")

    # e
    ne = pl.read_parquet(root / "shared/new_article_events.parquet")
    ev = pl.read_parquet(root / "shared/events.parquet").select("event_id", "event_last_added_time")
    vt = vm.select("article_id", "published_time")
    j = ne.filter(pl.col("how") == "train_event").join(vt, on="article_id", suffix="_v").join(ev, on="event_id")
    tcol = "published_time_v" if "published_time_v" in j.columns else "published_time"
    chk(j.height == 0 or bool((j["event_last_added_time"] <= j[tcol]).all()),
        f"Train 사건에 붙은 새 기사 {j.height}개: 사건 마지막 시각 ≤ 기사 시각")
    print(f"\n{'LEAKAGE_CHECK_PASSED' if fails == 0 else f'LEAKAGE_CHECK_FAILED ({fails})'}")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
