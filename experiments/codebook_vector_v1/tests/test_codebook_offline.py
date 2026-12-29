"""가짜 데이터로 코드북 벡터 Transformer 를 확인한다 (CPU). 실제 데이터 · GPU 는 쓰지 않는다.

    python experiments/codebook_vector_v1/tests/test_codebook_offline.py --ym <여민 코드의 Transformer 폴더> [--only model|train|script]

model   크기 맞추기(거리 유지) · 바뀌는 표와 안 바뀌는 표 · freeze 에서 배우는 것
train   none 이 여민 학습과 같은 checkpoint, init 과 freeze 의 출발점이 같음, 고정이 정말 고정인지
script  꺼내기 점검, run_codebook.sh 의 안전장치, 학습 → Validation 예측까지 끝까지 실행
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "soft_target_v1/tests"))
import codebook_model as C  # noqa: E402
from test_soft_target_offline import V, check, make_data, make_gin, make_rq, run  # noqa: E402

YM: Path = None
NAMES = [n for t in C.TABLES.values() for n in t]


def new_model(d=16):
    sys.path.insert(0, str(YM))
    from modules.model import NewsEncoderDecoderTransformer as M
    torch.manual_seed(0)
    return M(c1_vocab_size=5, c2_vocab_size=9, c3_vocab_size=12, c4_vocab_size=3, d_model=d, num_heads=2, d_ff=32,
             num_layers=1, dropout_rate=0.0, use_sep=False)


def dist(x):
    x = torch.as_tensor(np.asarray(x), dtype=torch.float64)
    return torch.cdist(x, x)


def test_model():
    rng = np.random.default_rng(1)
    print("1. 크기 맞추기")
    v = rng.normal(size=(9, 40)) + 5
    z, kept = C.fit_to_dim(v, 16, np.random.default_rng(0))
    check(z.shape == (9, 16) and torch.allclose(dist(z), dist(v), atol=1e-9) and abs(kept - 1) < 1e-12, "40칸 → 16칸: 번호 사이 거리가 그대로")
    z, _ = C.fit_to_dim(v[:, :4], 16, np.random.default_rng(0))
    check(torch.allclose(dist(z), dist(v[:, :4]), atol=1e-9), "4칸 → 16칸: 거리가 그대로")
    z, kept = C.fit_to_dim(rng.normal(size=(50, 40)), 16, np.random.default_rng(0))
    check(z.shape == (50, 16) and 0 < kept < 1, "다 못 담으면 남은 정보 비율이 1보다 작게 기록됨")
    for bad, why in ((np.ones((3, 4)), "모두 같은 벡터"), (np.full((3, 4), np.nan), "숫자가 아닌 값")):
        try:
            C.fit_to_dim(bad, 8, rng)
        except ValueError:
            check(True, f"{why}이면 멈춤")
        else:
            check(False, why)

    print("2. 표 바꾸기")
    books = {"c2": rng.normal(size=(9, 6)), "c3": rng.normal(size=(12, 4))}
    base = new_model().state_dict()
    torch.manual_seed(5)
    a = torch.rand(3)
    torch.manual_seed(5)
    m = new_model()
    torch.manual_seed(5)
    info = C.apply_codebooks(m, "init", books)
    check(torch.equal(a, torch.rand(3)), "전역 난수를 쓰지 않음 (데이터 순서가 기준과 같음)")
    sd = m.state_dict()
    changed = {k for k in sd if not torch.equal(sd[k], base[k])}
    check(changed == {f"{n}.weight" for n in NAMES}, "c2 · c3 표 4개만 바뀜 (c1 · c4 · bias · 본체는 그대로)")
    for level, names in C.TABLES.items():
        for n in names:
            w = sd[f"{n}.weight"].double()
            r = dist(w) / dist(books[level]).clamp_min(1e-12)
            off = r[~torch.eye(len(w), dtype=bool)]
            same_size = abs(w.pow(2).mean().sqrt() - base[f"{n}.weight"].double().pow(2).mean().sqrt()) < 1e-6
            check(float(off.max() / off.min()) < 1 + 1e-4 and same_size, f"{n}: 코드북 거리와 비례 · 크기는 랜덤 표와 같음")
    check(info["c2"]["kept_variance"] > 1 - 1e-9 and info["c3"]["kept_variance"] > 1 - 1e-9, "정보 비율 1")
    try:
        C.apply_codebooks(new_model(), "init", {**books, "c3": books["c3"][:5]})
    except ValueError:
        check(True, "코드북이 번호 수보다 작으면 멈춤")
    else:
        check(False, "작은 코드북을 받으면 안 됨")

    print("3. freeze")
    f = new_model()
    C.apply_codebooks(f, "freeze", books)
    ex = C.export_state_dict(f)
    check(set(ex) == set(base) and all(ex[k].shape == base[k].shape for k in base), "저장 모양이 기준 모델과 같음")
    check(all(torch.equal(ex[k], sd[k]) for k in ex), "학습 전에는 init 과 완전히 같은 모델")
    p = {k for k, _ in f.named_parameters()}
    check(all(f"{n}.adapter" in p and f"{n}.z" not in p and f"{n}.weight" not in p for n in NAMES), "배우는 것은 층(W)이고 코드북 벡터는 아님")
    with torch.no_grad():
        for n in NAMES:
            getattr(f, n).adapter.add_(torch.randn(16, 16) * 0.1)
    g = new_model()
    g.load_state_dict(C.export_state_dict(f))
    h = torch.randint(0, 3, (4, 6, 4)), torch.ones(4, 6, dtype=torch.bool), torch.randint(0, 5, (4, 5, 3))
    f.eval(), g.eval()
    check(torch.equal(f(*h).candidate_scores, g(*h).candidate_scores), "저장했다가 기준 모델로 읽어도 점수가 같음")


def test_train(root: Path):
    print("4. 학습 (가짜 데이터)")
    exp = make_data(root / "d", np.random.default_rng(7))
    sid = exp / "post_rqvae/article_semantic_ids.parquet"
    rng = np.random.default_rng(2)
    np.savez(root / "b.npz", c2=rng.normal(size=(V["c2"], 6)), c3=rng.normal(size=(V["c3"], 4)))
    for n in ("base", "none", "init", "freeze"):
        make_gin(root / f"{n}.gin", exp, root / f"out_{n}")
    r0 = run([sys.executable, "train_transformer.py", "--config", root / "base.gin", "--sid-path", sid], cwd=YM)
    r = {n: run([sys.executable, HERE / "train_codebook.py", "--ym", YM, "--config", root / f"{n}.gin", "--sid-path", sid,
                 "--mode", n, "--codebooks", root / "b.npz"], cwd=YM).stdout for n in ("none", "init", "freeze")}
    ld = lambda n, f: torch.load(root / f"out_{n}" / f, weights_only=False)   # noqa: E731

    def same(a, b):
        return all(torch.equal(a["model_state_dict"][k], b["model_state_dict"][k]) for k in a["model_state_dict"])
    for f in ("checkpoint_best.pt", "checkpoint_final.pt"):
        a, b = ld("base", f), ld("none", f)
        check(same(a, b) and a["epoch"] == b["epoch"] and a["validation_top1_accuracy"] == b["validation_top1_accuracy"],
              f"none {f}: 파라미터 · epoch · Validation Top-1 이 여민 학습과 같음")
    first = {n: re.search(r"Before Training\n(.*)\n(.*)", t).groups() for n, t in {**r, "base": r0.stdout}.items()}
    check(first["init"] == first["freeze"] != first["base"] == first["none"], "학습 전 점수: init = freeze, none = 기준")
    fin = {n: ld(n, "checkpoint_final.pt") for n in ("base", "init", "freeze")}
    check(not same(fin["base"], fin["init"]) and not same(fin["init"], fin["freeze"]), "학습 후에는 서로 다른 모델")
    w = {n: fin[n]["model_state_dict"] for n in fin}
    books = dict(np.load(root / "b.npz"))
    for level, names in C.TABLES.items():
        for n in names:
            # 고정: 표 = Z @ W 이므로 (평균 뺀) 코드북으로 완벽히 만들어져야 한다. init 은 그렇지 않다
            k = w["freeze"][f"{n}.weight"].shape[0]
            z = torch.tensor(books[level][:k] - books[level][:k].mean(0))
            err = [float((z @ torch.linalg.lstsq(z, w[t][f"{n}.weight"].double()).solution - w[t][f"{n}.weight"].double()).abs().max())
                   for t in ("freeze", "init")]
            check(err[0] < 1e-5 < err[1], f"{n}: freeze 는 코드북 벡터가 그대로, init 은 번호마다 바뀜")
        a, b = (w["freeze"][f"{n}.weight"] for n in names)
        check(not torch.allclose(a / a.norm(), b / b.norm(), atol=1e-3), f"{level}: 입력용 표와 점수용 표가 따로 배움")
    for n in ("init", "freeze"):
        h = json.loads((root / f"out_{n}/epoch_history.json").read_text())
        check([e["epoch"] for e in h] == [1, 2, 3] and all({"train_top1_accuracy", "val_top1_accuracy"} <= set(e) for e in h)
              and max(e["val_top1_accuracy"] for e in h) == ld(n, "checkpoint_best.pt")["validation_top1_accuracy"], f"{n}: epoch 기록이 맞음")
        check(not list((root / f"out_{n}").glob("checkpoint_epoch_*")), f"{n}: epoch 마다 저장하지 않음")
    x = subprocess.run([sys.executable, str(HERE / "train_codebook.py"), "--ym", str(YM), "--config", str(root / "init.gin"),
                        "--sid-path", str(sid), "--mode", "init"], capture_output=True, text=True, cwd=YM)
    check(x.returncode != 0, "코드북 파일을 안 주면 멈춤")


def test_script(root: Path):
    print("5. run_codebook.sh")
    work, repo = root / "w", YM.parent
    work.mkdir()

    def go(**kw):
        return subprocess.run(["bash", str(HERE / "run_codebook.sh")], cwd=work, capture_output=True, text=True,
                              env={**os.environ, "YM_DIR": str(repo), "PYTHON": sys.executable, "ALLOW_CPU": "1",
                                   "RQVAE_CODE": str(root / "none"), **{k: str(v) for k, v in kw.items()}})
    ok = dict(PHASE="select", MODE="init")
    for kw, msg in ((dict(ok, PHASE="test"), "test 는 막아 둠"), (dict(PHASE="select"), "MODE"), (dict(ok, MODE="x"), "init · freeze 만"),
                    (dict(ok, ROOT=work / "data/output/m4_margin_v1"), "기존 결과 폴더"), (ok, "없음:")):
        r = go(**kw)
        check(r.returncode != 0 and msg in r.stderr, f"멈춤: {msg}")
    check(not (work / "data").exists(), "멈추면 결과 폴더를 만들지 않음")

    exp = work / "data/output/fixedcluster_v1/experiments/c2fixed_a0p5_g1_s42"
    exp.parent.mkdir(parents=True)
    make_data(root / "d2", np.random.default_rng(3)).rename(exp)
    (exp / "compare_candidates.txt").write_text("CANDIDATES_CHECK_PASSED\n")
    bdir = work / "data/output/c2_fixed_v1/transformer/a0p5_g1_seed42"
    bdir.mkdir(parents=True)
    make_gin(bdir / "transformer.gin", exp, bdir, epochs=1)
    before = (bdir / "transformer.gin").read_bytes()
    rq = work / "data/output/rqvae/c2fixed_a0p5_g1_lu0.05_m0.5_s42/checkpoint_best_rec.pt"
    rq.parent.mkdir(parents=True)
    make_rq(rq, np.random.default_rng(4), variant="a0p5_g1")
    sdir = work / "data/output/c2_fixed_v1/sid/a0p5_g1_s42"
    sdir.mkdir(parents=True)
    sid = exp / "post_rqvae/article_semantic_ids.parquet"
    out = work / "data/output/codebook_vector_v1"

    def prov(h):
        (sdir / "provenance.json").write_text(json.dumps({"checkpoint_sha256": h}))
    h = hashlib.sha256(rq.read_bytes()).hexdigest()
    shutil.copy(sid, sdir)
    prov("0" * 64)
    r = go(**ok, ROOT=root / "r1")
    check(r.returncode != 0 and "checkpoint 와 --rq 가 다름" in r.stdout + r.stderr, "다른 RQ-VAE 의 코드북이면 멈춤")
    prov(h)
    d = pd.read_parquet(sid)
    d.loc[0, "c3"] = (d.loc[0, "c3"] + 1) % V["c3"]
    d.to_parquet(sdir / "article_semantic_ids.parquet")
    r = go(**ok, ROOT=root / "r2")
    check(r.returncode != 0 and "SID 가 다름" in r.stdout + r.stderr, "SID 번호가 하나라도 다르면 멈춤")
    shutil.copy(sid, sdir)
    for mode in ("init", "freeze"):
        r = go(**dict(ok, MODE=mode))
        check(r.returncode == 0, f"{mode}: 끝까지 실행" if r.returncode == 0 else r.stdout + r.stderr)
        o = out / f"a0p5_g1_{mode}_seed42"
        s = json.loads((o / "val_summary.json").read_text())
        p = pd.read_parquet(o / "val_pred.parquet")
        check("SID 확인: 이 checkpoint" in r.stdout and s["mode"] == mode
              and abs(p.loc[p.label == 1, "is_top1"].mean() - s["validation_top1"]) < 1e-9, f"{mode}: 예측으로 다시 센 Top-1 = 학습 때 Top-1")
        z, ck = np.load(o / "codebooks.npz"), torch.load(rq, weights_only=False)["model"]
        check(np.allclose(z["c2"], ck["c2_centers"]) and np.allclose(z["c3"], ck["quantizer_3.embedding.weight"]), f"{mode}: 꺼낸 벡터가 RQ-VAE 값과 같음")
    check((bdir / "transformer.gin").read_bytes() == before and [x.name for x in bdir.iterdir()] == ["transformer.gin"], "기준 실험 폴더는 그대로")
    r = go(**ok)
    check(r.returncode != 0 and "이미 있습니다" in r.stderr, "다시 돌리면 덮어쓰지 않고 멈춤")
    o = out / "a0p5_g1_init_seed42"
    p = pd.read_parquet(o / "val_pred.parquet")
    (o / "val_pred.parquet").rename(o / "moved.parquet")
    r = go(**dict(ok, PHASE="valpred"))
    check(r.returncode == 0 and pd.read_parquet(o / "val_pred.parquet").equals(p), "PHASE=valpred 로 예측만 다시 만들면 같은 값")


def main():
    global YM
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym", type=Path, default=Path.home() / "minji/yeomin_code_22028ba/Transformer")
    ap.add_argument("--only", choices=("model", "train", "script"))
    a = ap.parse_args()
    YM = a.ym.resolve()
    if not (YM / "train_transformer.py").exists():
        sys.exit(f"여민 Transformer 폴더가 아님: {YM}")
    with tempfile.TemporaryDirectory() as t:
        for name, fn in (("model", test_model), ("train", lambda: test_train(Path(t))), ("script", lambda: test_script(Path(t)))):
            if a.only in (None, name):
                fn()
    print("모두 통과")


if __name__ == "__main__":
    main()
