"""3단계 SID 결과를 모델 코드 없이 numpy 로 다시 계산해 대조한다.

    cd <UNI_DIR>/RQVAE   (checkpoint 안의 modules.* 를 읽으려고)
    python tests/test_gen_sid.py --sid-dir <gen_sid 출력> --checkpoint <ckpt> --input-dir <rqvae_inputs> --c2-dir <변형 폴더>

확인
  1. c2 = 1단계 · 1b 결과 그대로, c1 = article_master 카테고리
  2. c3 = argmin ||W2 relu(W1 (e5 - 중심[c2])) - Q3[j]||² (checkpoint 가중치로 직접 계산)
  3. c4 = Train(article_master 순서) → 새 기사(process_order) 순으로 (c1, c2, c3) 별 카운터 (직접 계산)
  4. 세 parquet 이 서로 맞음, article_id 중복 없음, SID (c1..c4) 고유
  5. 재구성 = ||e5 - (중심 + W4 relu(W3 Q3[c3]))||² 평균이 sid_metrics.json 과 같음
  6. 충돌률 (keep=False) · c4>0 비율이 sid_metrics.json 과 같음
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path.cwd()))


def main():
    ap = argparse.ArgumentParser()
    for k in ["--sid-dir", "--checkpoint", "--input-dir", "--c2-dir"]:
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    sd, inp, c2d = Path(a.sid_dir), Path(a.input_dir), Path(a.c2_dir)
    tr = pd.read_parquet(sd / "train_article_semantic_ids.parquet")
    va = pd.read_parquet(sd / "validation_article_semantic_ids.parquet")
    al = pd.read_parquet(sd / "article_semantic_ids.parquet")
    met = json.loads((sd / "sid_metrics.json").read_text())

    # 1
    am = pd.read_parquet(inp / "article_master.parquet")
    vm = pd.read_parquet(inp / "validation_article_master.parquet")
    ac = pd.read_parquet(c2d / "article_c2.parquet").set_index("article_id")
    nc = pd.read_parquet(c2d / "new_article_c2.parquet").set_index("article_id")
    order = pd.read_parquet(c2d.parent / "shared/new_article_events.parquet").sort_values("process_order")
    assert (tr.article_id.to_numpy() == am.article_id.to_numpy()).all(), "Train 순서"
    assert (va.article_id.to_numpy() == order.article_id.to_numpy()).all(), "새 기사 순서 = process_order"
    assert (tr.c2.to_numpy() == ac.loc[tr.article_id, "c2"].to_numpy()).all()
    assert (va.c2.to_numpy() == nc.loc[va.article_id, "c2"].to_numpy()).all()
    assert (tr.c1.to_numpy() == am.model_category_id.to_numpy()).all()
    assert (va.c1.to_numpy() == vm.set_index("article_id").loc[va.article_id, "model_category_id"].to_numpy()).all()
    assert (va.event_id.to_numpy() == nc.loc[va.article_id, "event_id"].to_numpy()).all()
    print("1. c1 · c2 · 순서 = 입력 그대로")

    # 2
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["model"]
    W = {k: v.double().numpy() for k, v in ck.items()}
    C = np.load(c2d / "c2_centers.npy").astype(np.float64)
    emb = np.load(inp / "article_embeddings.npy", mmap_mode="r")
    relu = lambda t: np.maximum(t, 0)
    enc = lambda r: relu(r @ W["encoder.mlp.0.weight"].T) @ W["encoder.mlp.2.weight"].T
    dec = lambda q: relu(q @ W["decoder.mlp.0.weight"].T) @ W["decoder.mlp.2.weight"].T
    Q = W["quantizer_3.embedding.weight"]
    recs = {}
    for name, df in [("train", tr), ("validation", va)]:
        X = np.asarray(emb[df.embedding_row.to_numpy()], dtype=np.float64)
        cen = C[df.c2.to_numpy()]
        z = enc(X - cen)
        d = (z ** 2).sum(1, keepdims=True) - 2 * z @ Q.T + (Q ** 2).sum(1)[None]
        c3 = d.argmin(1)
        srt = np.sort(d, 1)
        mism = c3 != df.c3.to_numpy()
        near_tie = (srt[:, 1] - srt[:, 0]) < 1e-4
        assert not (mism & ~near_tie).any(), f"{name}: c3 가 다른 기사 {int((mism & ~near_tie).sum())}"
        xh = cen + dec(Q[df.c3.to_numpy()])
        recs[name] = float(((X - xh) ** 2).sum(1).mean())
        print(f"2. {name}: c3 직접 계산과 같음 (fp32 동점 근처 차이 {int(mism.sum())}개)")

    # 3
    cnt = defaultdict(int)
    c4 = {}
    for df in (tr, va):
        for r in df.itertuples(index=False):
            key = (r.c1, r.c2, r.c3)
            c4[r.article_id] = cnt[key]
            cnt[key] += 1
    assert all(c4[x] == y for x, y in zip(tr.article_id, tr.c4))
    assert all(c4[x] == y for x, y in zip(va.article_id, va.c4))
    print("3. c4 = Train → 새 기사 순서 카운터와 같음")

    # 4
    cols = ["article_id", "c1", "c2", "c3", "c4"]
    both = pd.concat([tr[cols], va[cols]], ignore_index=True)
    assert len(al) == len(both) and not al.article_id.duplicated().any()
    assert (al[cols].reset_index(drop=True) == both).all().all()
    assert not al.duplicated(["c1", "c2", "c3", "c4"]).any()
    print(f"4. 세 파일 일치, article_id {len(al)}개 중복 없음, SID 고유")

    # 5
    R = met["재구성 (||e5 - (중심 + r_hat)||² 기사 평균)"]
    for s in recs:
        assert abs(recs[s] - R[s]["x_hat=중심+r_hat"]) < 1e-4 * max(1, recs[s]), (s, recs[s], R[s])
    print(f"5. 재구성 직접 계산과 같음 {recs}")

    # 6
    for key, df in [("train", tr), ("validation(새 기사)", va), ("전체", al)]:
        s = met["충돌 (기존 정의)"][key]
        coll = float(df.duplicated(["c1", "c2", "c3"], keep=False).mean())
        assert abs(coll - s["충돌률"]) < 1e-12 and abs(float((df.c4 > 0).mean()) - s["c4>0 비율"]) < 1e-12
    print("6. 충돌률 · c4>0 비율 = 기존 정의로 다시 센 값과 같음")
    print("ALL_GEN_SID_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
