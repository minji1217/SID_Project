"""'읽던 사건' 신호가 train 에서도 있었나? train · validation · test 에서 같은 방법으로 비교 (학습 · 결합 없음, 읽기만)

    python experiments/v2_yeomin_rerun/history_event_signal.py            # H · R
    python experiments/v2_yeomin_rerun/history_event_signal.py --runs h

질문: Transformer 의 c2 확률은 "사용자가 그 사건을 얼마나 읽었나(매칭)" 와 거의 무관했다 (test 상관 +0.08 · −0.02).
      train 에서는 이 신호가 정답을 가리지 못해서 배울 이유가 없었던 것인가?

정의 (Transformer · seed 와 무관, 1pos4neg 파일만 읽는다)
  history      각 행의 history 마지막 50개 (Transformer 입력과 같다)
  사건 비율 s  history 중 후보와 (c1, c2) 가 같은 개수 ÷ history 개수
  매칭 M       s 가 0 보다 크면 s, 아니면 0.2 × (history 중 후보와 c1 이 같은 비율)   (ν = 0.2)
  ※ 최종 매칭과 달리 history 시각을 복원하지 않는다 (τ = ∞ 라 시각은 "찾았나" 만 영향). 그래서 값이 약간 다를 수 있다.

재는 것 (split 마다)
  (a) 정답 후보의 사건이 history 에 있던 비율      (b) 오답 후보의 사건이 history 에 있던 비율
  (c) 정답 후보의 카테고리(c1)가 history 에 있던 비율 (d) 오답 후보의 같은 비율
  정답 · 오답의 평균 사건 비율 s
  행 안 AUC: s, M  (같은 행의 정답 vs 오답 4개, 동점 0.5)
보는 법: train 의 (a) ≈ (b), AUC ≈ 0.5 이고 test 에서만 0.55 → train 에서는 신호가 약해 배울 이유가 없었다.
         train 에서도 (a) ≫ (b), AUC 0.55 이상 → 신호가 있었는데 모델이 못 배웠다 (모델 · 학습 쪽 문제).
입력: <PRE>/experiments/<prefix><run>/candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet, split/ 의 validation · test
결과: 화면 + <V2>/analysis/history_event_signal/ (이미 있으면 _2, _3 …)  result.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_test import REPO  # noqa: E402
from sid_memorization_diag import new_out_dir, row_auc  # noqa: E402

NU = 0.2
MAXH = 50
COLS = ["candidate_c1", "candidate_c2", "candidate_labels", "history_c1", "history_c2"]


def log(msg):
    print(msg, flush=True)


def flat(t, col) -> np.ndarray:
    return pc.list_flatten(t.column(col).combine_chunks()).to_numpy(zero_copy_only=False).astype(np.int64)


def analyze(path: Path) -> dict:
    t = pq.read_table(path, columns=COLS)
    n = t.num_rows
    cc1, cc2, y = flat(t, "candidate_c1"), flat(t, "candidate_c2"), flat(t, "candidate_labels")
    if len(y) != 5 * n or not np.all(y.reshape(-1, 5).sum(1) == 1):
        raise ValueError(f"{path.name}: 행마다 후보 5개 · 정답 1개가 아닙니다")
    lens = pc.list_value_length(t.column("history_c1").combine_chunks()).to_numpy(zero_copy_only=False).astype(np.int64)
    hc1, hc2 = flat(t, "history_c1"), flat(t, "history_c2")
    row = np.repeat(np.arange(n), lens)
    start = np.repeat(np.cumsum(lens) - lens, lens)
    from_end = np.repeat(lens, lens) - (np.arange(len(row)) - start)
    keep = from_end <= MAXH
    row, hc1, hc2 = row[keep], hc1[keep], hc2[keep]
    hlen = np.minimum(lens, MAXH).astype(float)

    h = pd.DataFrame({"row": row, "ev": hc1 * 100_000 + hc2, "c1": hc1})
    ev_cnt = h.groupby(["row", "ev"]).size()
    c1_cnt = h.groupby(["row", "c1"]).size()
    crow = np.repeat(np.arange(n), 5)
    ne = ev_cnt.reindex(pd.MultiIndex.from_arrays([crow, cc1 * 100_000 + cc2])).fillna(0).to_numpy()
    nc = c1_cnt.reindex(pd.MultiIndex.from_arrays([crow, cc1])).fillna(0).to_numpy()
    den = hlen[crow]
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(den > 0, ne / den, 0.0)
        sc1 = np.where(den > 0, nc / den, 0.0)
    M = np.where(s > 0, s, NU * sc1)
    pos = y == 1
    return {
        "rows": int(n), "history 0개 행": float((lens == 0).mean()), "history 개수 중앙값(최대 50)": float(np.median(hlen)),
        "(a) 정답 사건이 history 에 있음": float((ne[pos] > 0).mean()),
        "(b) 오답 사건이 history 에 있음": float((ne[~pos] > 0).mean()),
        "(c) 정답 카테고리가 history 에 있음": float((nc[pos] > 0).mean()),
        "(d) 오답 카테고리가 history 에 있음": float((nc[~pos] > 0).mean()),
        "정답 평균 사건 비율": float(s[pos].mean()), "오답 평균 사건 비율": float(s[~pos].mean()),
        "행 안 AUC 사건 비율": row_auc(s, y), "행 안 AUC 매칭(ν 0.2)": row_auc(M, y),
    }


def show(r: dict, title: str):
    log(f"\n===== {title} ({r['rows']:,}행) =====")
    for k, v in r.items():
        if k == "rows":
            continue
        log(f"  {k}: {v:.3f}" if "AUC" in k or "평균" in k or "중앙값" in k else f"  {k}: {v:.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["h", "r"])
    ap.add_argument("--pre", default=str(REPO / "data/output/fixedcluster_v1"))
    ap.add_argument("--v2", default=None, help="기본 <pre>/v2")
    ap.add_argument("--exp-prefix", default="v2_")
    a = ap.parse_args()
    pre = Path(a.pre).expanduser()
    v2 = Path(a.v2).expanduser() if a.v2 else pre / "v2"

    out, result = None, {"max_history": MAXH, "nu": NU, "runs": {}}
    for run in a.runs:
        e = pre / "experiments" / f"{a.exp_prefix}{run}"
        files = {"train": e / "candidate_1pos4neg_shuffled" / "train_sequences_1pos4neg.parquet",
                 "validation": e / "split" / "validation_sequences_1pos4neg_half.parquet",
                 "test": e / "split" / "test_sequences_1pos4neg.parquet"}
        for split, f in files.items():
            if not f.exists():
                log(f"[{run}] {split} 없음 → 건너뜀: {f}")
                continue
            r = analyze(f)
            result["runs"].setdefault(run, {})[split] = r
            out = out or new_out_dir(v2 / "analysis" / "history_event_signal")
            show(r, f"{run.upper()} · {split}")

    if out is None:
        sys.exit("돌린 실험이 없습니다 (입력 경로 확인)")
    log("\n######## 요약 (train → validation → test) ########")
    keys = ["(a) 정답 사건이 history 에 있음", "(b) 오답 사건이 history 에 있음", "행 안 AUC 사건 비율", "행 안 AUC 매칭(ν 0.2)"]
    for run, rr in result["runs"].items():
        log(f"\n{run.upper()}")
        for k in keys:
            vals = [rr[s][k] for s in ("train", "validation", "test") if s in rr]
            fmt = (lambda v: f"{v:.3f}") if "AUC" in k else (lambda v: f"{v:.1%}")
            log(f"  {k}: " + " → ".join(fmt(v) for v in vals))
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"\n저장: {out}")


if __name__ == "__main__":
    main()
