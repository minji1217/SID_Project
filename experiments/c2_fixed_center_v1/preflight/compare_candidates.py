"""사전 확인 4: 후보 파일을 기존 실험(H)과 비교한다 (읽기만).

    python compare_candidates.py --new <$PRE/experiments/c2fixed_...> --old <$PRE/experiments/v2_h>

후보 규칙(1pos4neg: 정답과 C123 이 같은 부정 제거 → 부정끼리 C123 중복 제거 → 4개 미만 행 제외 → seed 로 4개)은
SID 를 보고 후보를 고르므로 SID 가 바뀌면 후보 집합도 일부 달라진다 (같을 수 없음). 그래서 이렇게 본다.

반드시 통과 (하나라도 실패하면 멈춤)
  a. 같은 규칙 · 같은 seed (report.json: 부정 4개, seed, 기준 c1c2c3)
  b. 모든 행: 후보 5개, 정답 1개, 한 행 안 후보 5개의 (c1, c2, c3) 가 모두 다름 (C123 동점 0)
  c. 후보 순서를 섞었음: 정답 첫 자리 비율 < 0.5 (기대 약 0.2)
  d. 겹치는 (impression, 정답) 행은 사용자 · 노출 시각 · history 기사 목록이 기존과 같음 (SID 와 무관한 부분은 그대로)
     (history 는 메모리를 줄이려고 기사 목록 전체의 해시로 비교한다)
  e. 후보 기사의 SID 가 이번 SID 파일과 같음 (다른 SID 섞이지 않음)
  f. Validation 앞 절반 · Test: impression 이 겹치지 않고, 앞 절반의 마지막 시각 ≤ Test 의 첫 시각
  g. Train 파일 impression 과 Validation · Test impression 이 겹치지 않음
그냥 보고 (기준 없음)
  행 수 · impression 수, 기존과 겹치는 (impression, 정답) 비율, 겹치는 행 중 부정 4개가 같은 비율,
  Validation 앞 절반 / Test 쪽이 기존과 같은 impression 비율
"""
import argparse
import gc
import json
import sys
from pathlib import Path

import pandas as pd

FILES = {
    "train": "candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet",
    "val_half": "split/validation_sequences_1pos4neg_half.parquet",
    "test": "split/test_sequences_1pos4neg.parquet",
}
COLS = ["impression_id", "user_id", "impression_time", "history_article_ids", "candidate_article_ids",
        "candidate_c1", "candidate_c2", "candidate_c3", "candidate_labels"]


def _tup(v):
    return tuple(-1 if x is None else int(x) for x in v) if v is not None else ()


def load(e: Path, name: str) -> pd.DataFrame:
    d = pd.read_parquet(e / FILES[name], columns=COLS)
    # history 는 행마다 최대 50개라 메모리를 많이 쓴다 → 목록 대신 목록 전체의 해시(정수 하나)만 남겨 비교한다
    d["history_article_ids"] = d["history_article_ids"].map(lambda v: hash(_tup(v)))
    for c in ["candidate_article_ids", "candidate_c1", "candidate_c2", "candidate_c3", "candidate_labels"]:
        d[c] = d[c].map(_tup)
    d["pos"] = [a[l.index(1)] if 1 in l else -1 for a, l in zip(d.candidate_article_ids, d.candidate_labels)]
    d["negs"] = [frozenset(x for x, y in zip(a, l) if y == 0) for a, l in zip(d.candidate_article_ids, d.candidate_labels)]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--sid", default=None, help="이번 SID 파일 (기본: <new>/post_rqvae/article_semantic_ids.parquet)")
    a = ap.parse_args()
    new, old = Path(a.new), Path(a.old)
    fails = 0

    def chk(ok, msg):
        nonlocal fails
        print(("   통과  " if ok else "   실패  ") + msg, flush=True)
        fails += 0 if ok else 1

    # a
    rn = json.loads((new / "candidate_1pos4neg/report.json").read_text())
    ro = json.loads((old / "candidate_1pos4neg/report.json").read_text())
    rn = rn if isinstance(rn, list) else [rn]
    ro = ro if isinstance(ro, list) else [ro]
    rule = lambda rs: sorted((r.get("split_name"), r.get("level"), r.get("negative_count"), r.get("seed"),
                              r.get("semantic_ids_path")) for r in rs)
    chk(rule(rn) == rule(ro) and all(r.get("level") == "c1c2c3" and r.get("negative_count") == 4 for r in rn),
        f"규칙 · seed 같음 (split, 기준, 부정 수, seed, 외부 SID): {rule(rn)}")
    for r in rn:
        o = next((x for x in ro if x.get("split_name") == r.get("split_name")), {})
        print(f"   보고  {r.get('split_name')}: 정답 {r.get('positive_count'):,} → 행 {r.get('output_row_count'):,} "
              f"(빠진 비율 {r.get('dropped_positive_ratio', 0):.2%}; 기존 {o.get('dropped_positive_ratio', 0):.2%})")

    sid_p = Path(a.sid) if a.sid else new / "post_rqvae/article_semantic_ids.parquet"
    sid = pd.read_parquet(sid_p, columns=["article_id", "c1", "c2", "c3"])
    lut = {int(r.article_id): (int(r.c1), int(r.c2), int(r.c3)) for r in sid.itertuples()}

    D = {}   # split 마다 f · g 확인에 필요한 impression id · 시각만 남긴다 (전체 표를 다 들고 있으면 메모리 부족)
    for name in FILES:
        dn, do = load(new, name), load(old, name)
        print(f"\n[{name}] 행 {len(dn):,} (기존 {len(do):,}) · impression {dn.impression_id.nunique():,} (기존 {do.impression_id.nunique():,})")
        # b
        n5 = (dn.candidate_labels.map(len) == 5).all() and (dn.candidate_labels.map(sum) == 1).all()
        chk(bool(n5), "후보 5개 · 정답 1개")
        tri = [len(set(zip(x, y, z))) for x, y, z in zip(dn.candidate_c1, dn.candidate_c2, dn.candidate_c3)]
        ties = sum(t < 5 for t in tri)
        chk(ties == 0, f"한 행 안 C123 동점 행 {ties}")
        # c
        first = float((dn.candidate_labels.map(lambda l: l.index(1)) == 0).mean())
        chk(first < 0.5, f"정답 첫 자리 비율 {first:.3f} (기대 약 0.2)")
        # e
        bad = sum(lut.get(x) != (c1, c2, c3)
                  for ids, a1, a2, a3 in zip(dn.candidate_article_ids, dn.candidate_c1, dn.candidate_c2, dn.candidate_c3)
                  for x, c1, c2, c3 in zip(ids, a1, a2, a3))
        chk(bad == 0, f"후보 SID 가 이번 SID 파일과 다른 후보 {bad}")
        # d + 보고
        m = dn.merge(do, on=["impression_id", "pos"], suffixes=("", "_o"))
        kn = len(dn[["impression_id", "pos"]].drop_duplicates())
        ko = len(do[["impression_id", "pos"]].drop_duplicates())
        print(f"   보고  겹치는 (impression, 정답) {len(m):,} = 이번의 {len(m) / max(kn, 1):.1%} · 기존의 {len(m) / max(ko, 1):.1%}")
        if len(m):
            dif = int(((m.user_id != m.user_id_o) | (m.impression_time != m.impression_time_o)
                       | (m.history_article_ids != m.history_article_ids_o)).sum())
            chk(dif == 0, f"겹치는 행 중 사용자 · 시각 · history 가 다른 행 {dif}")
            print(f"   보고  겹치는 행 중 부정 4개가 기존과 같은 비율 {(m.negs == m.negs_o).mean():.1%}")
        keep = ["impression_id", "impression_time"]
        D[name] = (dn[keep].copy(), do[keep].copy())
        del dn, do, m
        gc.collect()

    # f
    vn, tn = D["val_half"][0], D["test"][0]
    chk(not (set(vn.impression_id) & set(tn.impression_id)), "Validation 앞 절반 · Test impression 겹침 없음")
    chk(pd.to_datetime(vn.impression_time).max() <= pd.to_datetime(tn.impression_time).min(),
        f"앞 절반 마지막 {pd.to_datetime(vn.impression_time).max()} ≤ Test 처음 {pd.to_datetime(tn.impression_time).min()}")
    vo, to = D["val_half"][1], D["test"][1]
    both = (set(vn.impression_id) | set(tn.impression_id)) & (set(vo.impression_id) | set(to.impression_id))
    side_n = {i: 0 for i in vn.impression_id} | {i: 1 for i in tn.impression_id}
    side_o = {i: 0 for i in vo.impression_id} | {i: 1 for i in to.impression_id}
    same_side = sum(side_n[i] == side_o[i] for i in both) / max(len(both), 1)
    print(f"   보고  기존과 겹치는 Validation impression {len(both):,} 중 같은 쪽(앞 절반/Test) {same_side:.2%}")
    # g
    tr = set(D["train"][0].impression_id)
    chk(not (tr & (set(vn.impression_id) | set(tn.impression_id))), "Train impression 과 Validation · Test impression 겹침 없음")

    print(f"\n{'CANDIDATES_CHECK_PASSED' if fails == 0 else f'CANDIDATES_CHECK_FAILED ({fails})'}")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
