"""정답 기사가 얼마나 '새것'인지 진단한다. 학습 없음, 이미 있는 파일만 읽는다. 기존 파일은 고치지 않는다.

    python experiments/freshness_diag_v1/check_freshness.py            # C2 고정 a0p5_g1, RQ seed 42
    python experiments/freshness_diag_v1/check_freshness.py --window-hours 12 --out <json>

보는 것 (Train / Validation 앞 절반 / Test 1pos4neg 각각)
  1. 행 수, 노출 시각 처음 ~ 끝
  2. 정답 기사가 Train에 나온 기사인가
       (a) Train 기사 목록(article_master.parquet)에 있음  ← 예전 'test 정답 98.3% 새 기사'와 같은 기준
       (b) Train 노출 기간에 한 번이라도 클릭됨 (train behaviors)
  3. 정답 기사의 발행 시각
       이 구간(split)의 첫 노출 시각 이후 발행 = '이 기간에 새로 나온 기사'
       노출 시각 기준 발행 후 경과: 12시간 안 / 24시간 안 / 72시간 안 / 7일 안 / 7일 넘음 / 발행 시각 없음 / 노출 뒤 발행
  4. 인기도 확인: 노출 직전 N시간(기본 12) 동안 전체 사용자 클릭 수
       클릭 기록 = 공식 train + 공식 validation behaviors (우리 Validation · Test 는 공식 validation 을 나눈 것)
       정답 · 오답 각각: 클릭 0 비율, 클릭 수 중앙값
  2~4 는 오답 후보도 같이 세서 정답과 비교한다.
주의: 클릭 기록이 Train 첫 노출부터라서, Train 처음 N시간 행은 인기도가 실제보다 적게 세진다.

결과: 화면 출력 + JSON (기본 data/output/freshness_diag_v1/freshness_<variant>_s<seed>.json, 이미 있으면 멈춤)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

AGE_BINS = [("12시간 안", 12), ("24시간 안", 24), ("72시간 안", 72), ("7일 안", 168)]


def die(msg: str):
    print(f"멈춤: {msg}", file=sys.stderr)
    sys.exit(1)


def to_sec(x) -> np.ndarray:
    """시각 배열 → 초 단위 int64. 시간대 정보는 버리고 적힌 시각 그대로 쓴다."""
    s = pd.to_datetime(pd.Series(x))
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_localize(None)
    return s.to_numpy().astype("datetime64[s]").astype(np.int64)


def load_candidates(path: Path) -> pd.DataFrame:
    """1pos4neg 파일 → 후보 한 줄씩 (row, impression_time, article_id, label)."""
    t = pq.read_table(path, columns=["impression_time", "candidate_article_ids", "candidate_labels"])
    n = pc.list_value_length(t.column("candidate_article_ids")).to_numpy(zero_copy_only=False)
    nl = pc.list_value_length(t.column("candidate_labels")).to_numpy(zero_copy_only=False)
    if not np.array_equal(n, nl):
        die(f"후보 수와 정답 표시 수가 다른 행이 있습니다: {path}")
    ids = pc.list_flatten(t.column("candidate_article_ids")).to_numpy(zero_copy_only=False).astype(np.int64)
    lab = pc.list_flatten(t.column("candidate_labels")).to_numpy(zero_copy_only=False).astype(np.int64)
    imp = to_sec(t.column("impression_time").to_pandas())
    row = np.repeat(np.arange(len(n)), n)
    df = pd.DataFrame({"row": row, "t": imp[row], "article_id": ids, "label": lab})
    pos_per_row = df.groupby("row").label.sum()
    if not (pos_per_row == 1).all():
        die(f"정답이 정확히 1개가 아닌 행이 {(pos_per_row != 1).sum()}개 있습니다: {path}")
    return df


def load_clicks(raw: Path):
    """공식 train + validation behaviors 의 클릭 → (기사 id, 클릭 시각) 을 기사 · 시각 순으로 정렬."""
    parts = []
    for split in ["train", "validation"]:
        f = raw / split / "behaviors.parquet"
        if not f.exists():
            die(f"파일이 없습니다: {f}")
        b = pd.read_parquet(f, columns=["impression_time", "article_ids_clicked"])
        b = b.explode("article_ids_clicked").dropna(subset=["article_ids_clicked"])
        parts.append(pd.DataFrame({"a": b.article_ids_clicked.astype(np.int64).to_numpy(),
                                   "t": to_sec(b.impression_time), "split": split}))
    c = pd.concat(parts, ignore_index=True).sort_values(["a", "t"], kind="stable").reset_index(drop=True)
    return c


def count_recent_clicks(c: pd.DataFrame, a: np.ndarray, t: np.ndarray, window_s: int) -> np.ndarray:
    """후보마다 [노출 시각 − window, 노출 시각) 동안의 클릭 수. 노출 시각과 같은 시각 클릭은 안 센다."""
    ua = np.unique(c.a.to_numpy())
    idx = np.searchsorted(ua, a)
    found = (idx < len(ua)) & (ua[np.minimum(idx, len(ua) - 1)] == a)
    t0 = min(int(c.t.min()), int(t.min())) - window_s - 1
    span = int(max(int(c.t.max()), int(t.max())) - t0 + 1)
    ci = np.searchsorted(ua, c.a.to_numpy())
    key_c = ci.astype(np.int64) * span + (c.t.to_numpy() - t0)
    q = np.where(found, idx, 0).astype(np.int64) * span
    hi = np.searchsorted(key_c, q + (t - t0), side="left")
    lo = np.searchsorted(key_c, q + (t - window_s - t0), side="left")
    return np.where(found, hi - lo, 0)


def pct(x) -> float:
    return float(np.mean(x)) if len(x) else float("nan")


def age_table(hours: np.ndarray) -> dict:
    out = {"발행 시각 없음": pct(np.isnan(hours)), "노출 뒤 발행": pct(hours < 0)}
    ok = ~np.isnan(hours) & (hours >= 0)
    for name, h in AGE_BINS:
        out[name] = pct(ok & (hours <= h))
    out["7일 넘음"] = pct(ok & (hours > 168))
    return out


def analyze(name: str, df: pd.DataFrame, pub: pd.Series, master: set, train_clicked: set,
            clicks: pd.DataFrame, window_s: int) -> dict:
    t_first, t_last = int(df.t.min()), int(df.t.max())
    p = pub.reindex(df.article_id.to_numpy()).to_numpy(dtype="float64")
    hours = (df.t.to_numpy() - p) / 3600.0
    in_master = df.article_id.isin(master).to_numpy()
    in_train_click = df.article_id.isin(train_clicked).to_numpy()
    new_in_period = ~np.isnan(p) & (p >= t_first)
    pop = count_recent_clicks(clicks, df.article_id.to_numpy(), df.t.to_numpy(), window_s)

    out = {"rows": int(df.row.nunique()),
           "impression_first": str(np.datetime64(t_first, "s")).replace("T", " "),
           "impression_last": str(np.datetime64(t_last, "s")).replace("T", " ")}
    for lab, key in [(1, "positive"), (0, "negative")]:
        m = df.label.to_numpy() == lab
        out[key] = {
            "count": int(m.sum()),
            "in_train_article_master": pct(in_master[m]),
            "clicked_in_train_period": pct(in_train_click[m]),
            "published_in_this_period": pct(new_in_period[m]),
            "age_since_publish": age_table(hours[m]),
            "age_hours_median": float(np.nanmedian(hours[m])) if np.any(~np.isnan(hours[m])) else float("nan"),
            "recent_clicks_zero": pct(pop[m] == 0),
            "recent_clicks_median": float(np.median(pop[m])) if m.any() else float("nan"),
        }
    return out


def show(name: str, r: dict, window_h: float):
    P, N = r["positive"], r["negative"]
    f = lambda v: f"{v:6.2%}"
    print(f"\n===== {name}: {r['rows']:,}행 · 노출 {r['impression_first']} ~ {r['impression_last']} =====")
    print(f"{'':34s}{'정답':>9s}{'오답':>9s}")
    lines = [("Train 기사 목록에 있음", "in_train_article_master"),
             ("Train 기간에 클릭된 적 있음", "clicked_in_train_period"),
             ("이 구간 첫 노출 이후 발행 (새로 나옴)", "published_in_this_period")]
    for label, k in lines:
        print(f"{label:34s}{f(P[k]):>9s}{f(N[k]):>9s}")
    print("발행 후 경과 (노출 시각 기준, 누적)")
    for k in P["age_since_publish"]:
        print(f"  {k:32s}{f(P['age_since_publish'][k]):>9s}{f(N['age_since_publish'][k]):>9s}")
    print(f"{'  경과 시간 중앙값(시간)':34s}{P['age_hours_median']:9.1f}{N['age_hours_median']:9.1f}")
    print(f"{f'직전 {window_h:g}시간 클릭 0':34s}{f(P['recent_clicks_zero']):>9s}{f(N['recent_clicks_zero']):>9s}")
    print(f"{f'직전 {window_h:g}시간 클릭 수 중앙값':34s}{P['recent_clicks_median']:9.0f}{N['recent_clicks_median']:9.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", default="data/output/fixedcluster_v1")
    ap.add_argument("--c2-variant", default="a0p5_g1")
    ap.add_argument("--rq-seed", default="42")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--train", default=None, help="기본 <E>/candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet")
    ap.add_argument("--val", default=None, help="기본 <E>/split/validation_sequences_1pos4neg_half.parquet")
    ap.add_argument("--test", default=None, help="기본 <E>/split/test_sequences_1pos4neg.parquet")
    ap.add_argument("--master", default=None, help="기본 <pre>/exports/rqvae_inputs/article_master.parquet")
    ap.add_argument("--window-hours", type=float, default=12.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    pre = Path(a.pre).expanduser()
    raw = Path(a.raw).expanduser()
    e = pre / "experiments" / f"c2fixed_{a.c2_variant}_s{a.rq_seed}"
    files = {"Train": Path(a.train) if a.train else e / "candidate_1pos4neg_shuffled" / "train_sequences_1pos4neg.parquet",
             "Validation": Path(a.val) if a.val else e / "split" / "validation_sequences_1pos4neg_half.parquet",
             "Test": Path(a.test) if a.test else e / "split" / "test_sequences_1pos4neg.parquet"}
    master_f = Path(a.master) if a.master else pre / "exports" / "rqvae_inputs" / "article_master.parquet"
    out = Path(a.out) if a.out else Path("data/output/freshness_diag_v1") / f"freshness_{a.c2_variant}_s{a.rq_seed}.json"
    for f in list(files.values()) + [master_f, raw / "articles.parquet"]:
        if not f.exists():
            die(f"파일이 없습니다: {f}")
    if out.exists():
        die(f"결과 파일이 이미 있습니다 (덮어쓰지 않음): {out}")

    print("기사 · 클릭 기록 읽는 중 ...", flush=True)
    arts = pd.read_parquet(raw / "articles.parquet", columns=["article_id", "published_time"])
    pub = pd.Series(to_sec(arts.published_time).astype("float64"), index=arts.article_id.astype(np.int64).to_numpy())
    pub[arts.published_time.isna().to_numpy()] = np.nan
    pub = pub[~pub.index.duplicated()]
    master = set(pd.read_parquet(master_f, columns=["article_id"]).article_id.astype(np.int64))
    clicks = load_clicks(raw)
    train_clicked = set(clicks.loc[clicks.split == "train", "a"].to_numpy())
    print(f"클릭 기록: {len(clicks):,}개 · {str(np.datetime64(int(clicks.t.min()), 's')).replace('T', ' ')} ~ "
          f"{str(np.datetime64(int(clicks.t.max()), 's')).replace('T', ' ')} (공식 train + validation)")

    window_s = int(a.window_hours * 3600)
    report = {"window_hours": a.window_hours, "files": {k: str(v) for k, v in files.items()},
              "article_master": str(master_f),
              "click_record": {"count": int(len(clicks)),
                               "first": str(np.datetime64(int(clicks.t.min()), "s")).replace("T", " "),
                               "last": str(np.datetime64(int(clicks.t.max()), "s")).replace("T", " ")},
              "splits": {}}
    for name, f in files.items():
        df = load_candidates(f)
        r = analyze(name, df, pub, master, train_clicked, clicks, window_s)
        report["splits"][name] = r
        show(name, r, a.window_hours)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
