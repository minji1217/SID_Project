"""가짜 데이터로 diagnose_neighbor_overlap.py 를 확인한다 (손으로 계산한 값과 비교)."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

HERE = Path(__file__).resolve().parent.parent
SCRIPT = HERE / "diagnose_neighbor_overlap.py"
sys.path.insert(0, str(HERE))
import diagnose_neighbor_overlap as D  # noqa: E402


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  ok:", msg)


def test_small_by_hand():
    print("[1] 4개 번호 손계산")
    ref = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], dtype=float)
    nb = D.neighbors(D.cosine(ref), 1)
    check(nb[:, 0].tolist() == [1, 0, 3, 2], "기준 이웃 = 0↔1, 2↔3")
    rot = ref @ np.array([[0, -1], [1, 0]], dtype=float)          # 90도 회전: 코사인 그대로
    check(D.overlap(nb, D.neighbors(D.cosine(rot), 1)).tolist() == [1, 1, 1, 1], "회전하면 겹침 100%")
    # 학습 표: 0↔2, 1↔3 이 가깝게
    lrn = np.array([[1, 0], [0, 1], [0.9, 0.1], [0.1, 0.9]], dtype=float)
    check(D.overlap(nb, D.neighbors(D.cosine(lrn), 1)).tolist() == [0, 0, 0, 0], "이웃이 바뀌면 겹침 0%")
    # 동점: 번호 0 에서 1, 2 가 같은 코사인 → 작은 번호(1)
    tie = np.array([[1, 0], [0, 1], [0, 1], [-1, 0]], dtype=float)
    check(D.neighbors(D.cosine(tie), 1)[0, 0] == 1, "동점이면 작은 번호")
    check(abs(D.spearman(np.array([1, 2, 3]), np.array([10, 20, 30])) - 1) < 1e-12, "순위상관 1")
    check(abs(D.spearman(np.array([1, 2, 3]), np.array([3, 2, 1])) + 1) < 1e-12, "순위상관 -1")


def build(root: Path, n3=40, d3=8, n2=12, d2=6, sim_vq=False):
    rng = np.random.default_rng(0)
    exp, tf = root / "exp", root / "tf"
    (exp / "post_rqvae").mkdir(parents=True)
    (exp / "candidate_1pos4neg_shuffled").mkdir(parents=True)

    cb_raw = rng.normal(size=(n3, d3)).astype(np.float32)
    P = rng.normal(size=(d3, d3)).astype(np.float32)
    cb = cb_raw @ P.T if sim_vq else cb_raw                 # 진단이 써야 할 실제 코드북
    centers = rng.normal(size=(n2, d2)).astype(np.float32)
    sd = {"quantizer_3.embedding.weight": torch.from_numpy(cb_raw), "c2_centers": torch.from_numpy(centers)}
    if sim_vq:
        sd["quantizer_3.out_proj.0.weight"] = torch.from_numpy(P)
    cfg = {"model": "c2_fixed_center_v1", "c2_variant": "v", "c3_codebook_size": n3, "embed_dim": d3,
           "c2_codebook_size": n2, "codebook_sim_vq": sim_vq, "codebook_normalize": False}
    torch.save({"model": sd, "model_config": cfg, "epoch": 3}, root / "rq.pt")

    # 기사: c3 = 번호 i 인 기사들. Train 정답 횟수 = 번호 i 마다 i 번 (0 ~ n3-1)
    arts, pos = [], []
    aid = 0
    for i in range(n3):
        aid += 1
        arts.append((aid, i % n2, i))
        pos += [aid] * i
    sid = pd.DataFrame(arts, columns=["article_id", "c2", "c3"])
    sid["c1"] = 0
    sid.to_parquet(exp / "post_rqvae/article_semantic_ids.parquet")
    other = list(sid.article_id[:5])
    cand = [[p] + [o for o in other if o != p][:4] for p in pos]
    assert all(len(c) == 5 and len(set(c)) == 5 for c in cand)
    t = pa.table({"candidate_article_ids": cand, "candidate_labels": [[1, 0, 0, 0, 0]] * len(cand),
                  "history_article_ids": [[1]] * len(cand)})
    pq.write_table(t, exp / "candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet")

    cnt = np.zeros(n3)
    for a in pos:
        cnt[sid.set_index("article_id").loc[a, "c3"]] += 1
    cnt2 = pd.Series(sid.set_index("article_id").loc[pos, "c2"].to_numpy()).value_counts().reindex(range(n2), fill_value=0).to_numpy()

    for s in (42, 123, 2026):
        r = np.random.default_rng(s)
        Q, _ = np.linalg.qr(r.normal(size=(16, d3)))       # 열이 정규직교 → 코사인 그대로
        Q2, _ = np.linalg.qr(r.normal(size=(16, d2)))
        msd = {"c3_embedding.weight": torch.from_numpy((cb @ Q.T).astype(np.float32)),   # 코드북과 같은 이웃
               "c3_head.weight": torch.from_numpy(r.normal(size=(n3, 16)).astype(np.float32)),  # 무관
               "c3_head.bias": torch.from_numpy(np.log1p(cnt).astype(np.float32)),        # 인기 그대로
               "c2_embedding.weight": torch.from_numpy((centers @ Q2.T).astype(np.float32)),
               "c2_head.weight": torch.from_numpy(r.normal(size=(n2, 16)).astype(np.float32)),
               "c2_head.bias": torch.from_numpy((-np.log1p(cnt2)).astype(np.float32))}    # 인기 반대
        d = tf / f"v_seed{s}"
        d.mkdir(parents=True)
        torch.save({"model_state_dict": msd, "epoch": 5}, d / "checkpoint_best.pt")
    return exp, tf


def run(root, exp, tf, out, k=5):
    return subprocess.run([sys.executable, str(SCRIPT), "--rq", str(root / "rq.pt"), "--exp", str(exp), "--tf", str(tf),
                           "--variant", "v", "--k", str(k), "--out", str(out)], capture_output=True, text=True)


def test_pipeline(sim_vq):
    print(f"[2] 전체 실행 (sim_vq={sim_vq})")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        exp, tf = build(root, sim_vq=sim_vq)
        out = root / "o.json"
        p = run(root, exp, tf, out)
        if p.returncode:
            print(p.stdout, p.stderr)
        check(p.returncode == 0 and "NEIGHBOR_OVERLAP_DONE" in p.stdout, "끝까지 돎")
        r = json.loads(out.read_text(encoding="utf-8"))["단위"]
        c3, c2 = r["c3"], r["c2"]
        check(abs(c3["무작위 기준"] - 5 / 39) < 1e-12, "무작위 기준 = k/(n-1) = 5/39")
        check(abs(c3["표"]["입력 임베딩"]["코드북과 이웃 겹침"] - 1) < 1e-9, "c3 입력: 코드북을 회전한 표 → 겹침 100%")
        check(abs(c3["표"]["입력 임베딩"]["코사인 순위상관"] - 1) < 1e-9, "c3 입력: 순위상관 1")
        check(c3["표"]["출력 점수표"]["코드북과 이웃 겹침"] < 0.4, "c3 출력: 무관한 표 → 겹침 낮음")
        check(abs(c3["출력 bias 와 Train 정답 횟수 순위상관"] - 1) < 1e-9, "c3 bias = log(1+횟수) → 순위상관 1")
        check(abs(c2["표"]["입력 임베딩"]["코드북과 이웃 겹침"] - 1) < 1e-9, "c2 입력: 중심을 회전한 표 → 겹침 100%")
        check(abs(c2["출력 bias 와 Train 정답 횟수 순위상관"] + 1) < 1e-9, "c2 bias = -log(1+횟수) → 순위상관 -1")
        bins = c3["표"]["입력 임베딩"]["Train 정답 횟수 구간별 코드북과 이웃 겹침"]
        check([bins[b]["번호 수"] for b in ["0", "1–9", "10–99", "100–999", "1000+"]] == [1, 9, 30, 0, 0],
              "구간별 번호 수 = 1 · 9 · 30 · 0 · 0 (횟수 0~39)")
        p2 = run(root, exp, tf, out)
        check(p2.returncode != 0 and "덮어쓰지 않음" in (p2.stdout + p2.stderr), "출력 파일이 있으면 멈춤")


def test_wrong_variant():
    print("[3] 다른 변형의 RQ-VAE 면 멈춤")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        exp, tf = build(root)
        p = subprocess.run([sys.executable, str(SCRIPT), "--rq", str(root / "rq.pt"), "--exp", str(exp), "--tf", str(tf),
                            "--variant", "other"], capture_output=True, text=True)
        check(p.returncode != 0 and "C2 변형" in (p.stdout + p.stderr), "변형 이름이 다르면 멈춤")


def test_rqvae_code_path():
    print("[4] checkpoint 안에 RQ-VAE 코드의 객체가 있을 때 (--rqvae-code)")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        exp, tf = build(root)
        code = root / "code"
        (code / "modules").mkdir(parents=True)
        (code / "modules/__init__.py").write_text("")
        (code / "modules/quantize.py").write_text("import enum\nclass QuantizeForwardMode(enum.Enum):\n    STE = 1\n")
        save = ("import sys, torch; sys.path.insert(0, sys.argv[1]); from modules.quantize import QuantizeForwardMode as M; "
                "ck = torch.load(sys.argv[2], weights_only=False); ck['model_config']['codebook_mode'] = M.STE; torch.save(ck, sys.argv[2])")
        subprocess.run([sys.executable, "-c", save, str(code), str(root / "rq.pt")], check=True)
        base = [sys.executable, str(SCRIPT), "--rq", str(root / "rq.pt"), "--exp", str(exp), "--tf", str(tf), "--variant", "v"]
        p = subprocess.run(base + ["--rqvae-code", str(root / "none")], capture_output=True, text=True)
        check(p.returncode != 0 and "--rqvae-code" in (p.stdout + p.stderr), "코드 폴더가 없으면 알아듣게 멈춤")
        p = subprocess.run(base + ["--rqvae-code", str(code)], capture_output=True, text=True)
        check(p.returncode == 0 and "NEIGHBOR_OVERLAP_DONE" in p.stdout, "코드 폴더를 주면 끝까지 돎")


if __name__ == "__main__":
    test_small_by_hand()
    test_pipeline(sim_vq=False)
    test_pipeline(sim_vq=True)
    test_wrong_variant()
    test_rqvae_code_path()
    print("ALL_NEIGHBOR_OVERLAP_TESTS_PASSED")
