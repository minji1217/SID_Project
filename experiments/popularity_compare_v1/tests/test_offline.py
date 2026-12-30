"""가짜 데이터로 run.sh 를 처음부터 끝까지 돌려 본다 (AWS · 실제 데이터 필요 없음).   python tests/test_offline.py [--n 문제수] [--keep 폴더]"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import compare_popularity as C  # noqa: E402

N_ART, FAIL = 3000, []
T0 = np.datetime64("2023-05-25T07:00:00")


def check(ok, name):
    print(("통과  " if ok else "실패  ") + name, flush=True)
    if not ok:
        FAIL.append(name)


def make_split(rng, n, start_id, day, sid, with_empty):
    art = np.argsort(rng.random((n, 60)), 1)[:, :5] * 50 + rng.integers(0, 50, (n, 5)) + 9_000_000      # 문제 안에서 겹치지 않는 기사
    pos = rng.integers(0, 5, n)
    y = np.zeros((n, 5), int)
    y[np.arange(n), pos] = 1
    t = T0 + np.timedelta64(day * 86400, "s") + rng.integers(0, 86400 * 5, n).astype("timedelta64[s]")
    ln = rng.integers(1, 12, n)
    if with_empty:
        ln[:3] = 0                                                        # 기록이 없는 사용자 → 우리 모델 · TIGER 는 건너뜀
    h = [rng.integers(0, N_ART, k) for k in ln]
    d = {"impression_id": np.arange(n) + start_id, "user_id": rng.integers(1, 10 ** 6, n), "impression_time": t.astype("datetime64[us]"),
         "candidate_article_ids": list(art), "candidate_labels": list(y)}
    for k in range(4):
        d[f"history_c{k + 1}"] = [sid[x, k] for x in h]
        d[f"target_c{k + 1}"] = list(sid[art[np.arange(n), pos] - 9_000_000, k][:, None])
        d[f"candidate_c{k + 1}"] = list(sid[art - 9_000_000, k])
    return pd.DataFrame(d)


def preds(rng, sp, sid_model, skip, shuffle):
    """모델 점수 흉내: 정답을 조금 더 높게. 후보 순서 · 문제 순서를 섞어 맞추기도 시험한다."""
    d = sp[sp.history_c1.map(len) > 0] if skip else sp
    n = len(d)
    art, y = np.stack(d.candidate_article_ids), np.stack(d.candidate_labels)
    if shuffle:
        o = np.argsort(rng.random((n, 5)), 1)
        art, y = np.take_along_axis(art, o, 1), np.take_along_axis(y, o, 1)
    p = pd.DataFrame({"sample_index": np.repeat(np.arange(n), 5), "impression_id": np.repeat(d.impression_id.to_numpy(), 5),
                      "article_id": art.ravel(), "label": y.ravel().astype(float)})
    if sid_model:
        for k, sd in enumerate((1.0, 1.5, 3.0)):
            p[f"c{k + 1}_log_prob"] = -5 + sd * rng.normal(size=n * 5) + (0.5 if k < 2 else 0.1) * p.label
    p["candidate_score"] = 40 * (rng.normal(size=n * 5) + 0.4 * p.label)   # 단위가 전혀 다른 점수
    return p


def brute(exp, raw, pred, w, size, lam, n_rows):
    """느리지만 단순한 다른 방법으로 일부 문제를 다시 계산 → 고른 후보가 정답인지."""
    sp = pd.read_parquet(exp / "split" / C.SPLIT["test"]).set_index("impression_id")
    b = pd.concat([pd.read_parquet(raw / s / "behaviors.parquet") for s in ("train", "validation")])
    b = pd.DataFrame({"a": [x[0] for x in b.article_ids_clicked], "t": b.impression_time.to_numpy()})
    p, hit = pd.read_parquet(pred), []
    for imp, g in list(p.groupby("impression_id"))[:n_rows]:
        t = sp.loc[imp, "impression_time"]
        n = b[(b.t >= t - pd.Timedelta(hours=12)) & (b.t < t)].a.value_counts()
        most = n.max() if len(n) else 1
        hit.append(max(((r.c1_log_prob + r.c2_log_prob + w * r.c3_log_prob) / size + lam * np.log(1 + n.get(r.article_id, 0) / most), r.label) for r in g.itertuples())[1])
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--keep", type=Path)
    ap.add_argument("--no-tiger", action="store_true", help="TIGER 학습 흉내를 빼고 시간만 잴 때")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    root = a.keep or Path(tempfile.mkdtemp(prefix="popcmp_"))
    exp, raw = root / "data/output/fixedcluster_v1/experiments" / C.RUN, root / "data/raw"
    sid = np.stack([rng.integers(0, 25, N_ART), rng.integers(0, 128, N_ART), rng.integers(0, 512, N_ART), np.zeros(N_ART, int)], 1)
    small = a.n <= 5000
    sp = {"val": make_split(rng, a.n, 10 ** 8, 0, sid, small), "test": make_split(rng, a.n, 2 * 10 ** 8, 5, sid, small)}
    pure = exp.parent / C.PURE                 # 순수 TIGER 의 후보: 문제 수와 후보가 다른 파일
    sq = {"val": make_split(rng, a.n + 7, 10 ** 8, 0, sid[::-1], small), "test": make_split(rng, a.n + 7, 2 * 10 ** 8, 5, sid[::-1], small)}
    for e, x in ((exp, sp), (pure, sq)):
        (e / "split").mkdir(parents=True)
        for k, d in x.items():
            d.to_parquet(e / "split" / C.SPLIT[k])
    # 클릭: 정답 기사가 더 자주 눌린 것으로 (인기도가 도움이 되게)
    for s, k in (("train", "val"), ("validation", "test")):
        d = sp[k]
        art, y = np.stack(d.candidate_article_ids), np.stack(d.candidate_labels) == 1
        rep = 3
        t = np.tile(d.impression_time.to_numpy(), rep) - rng.integers(-3600, 86400, len(d) * rep).astype("timedelta64[s]")
        g = np.tile(np.where(rng.random(len(d)) < 0.7, art[y], art[:, 0]), rep)
        same = pd.DataFrame({"impression_time": d.impression_time.to_numpy(), "article_ids_clicked": [[x] for x in art[y]]})   # 그 노출 자신의 클릭
        (raw / s).mkdir(parents=True)
        pd.concat([pd.DataFrame({"impression_time": t, "article_ids_clicked": [[x] for x in g]}), same]).to_parquet(raw / s / "behaviors.parquet", index=False)
    for m, (is_sid, v, te) in C.MODELS.items():
        for s in C.SEEDS:
            for k, tm in (("val", v), ("test", te)):
                if m == "TIGER" and not a.no_tiger:
                    continue
                f = root / tm.format(seed=s)
                f.parent.mkdir(parents=True, exist_ok=True)
                preds(rng, (sq if m == "TIGER" else sp)[k], is_sid, small and is_sid, m in ("실험 2", "NRMS")).to_parquet(f)
    env = {**os.environ, "ROOT": str(root), "PYTHON": sys.executable}
    run = lambda **e: subprocess.run(["bash", str(HERE / "run.sh")], env={**env, **e}, capture_output=True, text=True)   # noqa: E731
    out = root / "data/output/popularity_compare_v1/result_pure_tiger"
    if a.no_tiger:
        t = time.time()
        r = run(PHASE="compare")
        print(r.stdout, r.stderr[-1500:], f"비교 단계 {time.time() - t:.0f}초")
        sys.exit(r.returncode)

    r = run(PHASE="check")
    check(r.returncode != 0 and "checkpoint_best.pt" in r.stdout and not out.exists(), "파일이 없으면 이름을 알려 주고 멈춤")
    T = HERE.parent
    tr = pure / "train.parquet"
    sq["val"].to_parquet(tr)
    procs = []
    for s in C.SEEDS:
        d = root / C.MODELS["TIGER"][2].format(seed=s)
        cmd = [sys.executable, str(T / "eventc2_tiger_reference_v1/run_reference.py"), "--train", str(tr), "--val", str(pure / "split" / C.SPLIT["val"]), "--test", str(pure / "split" / C.SPLIT["test"]),
               "--out-dir", str(d.parent), "--seed", str(s), "--epochs", "1", "--d-model", "32", "--heads", "4", "--d-kv", "8", "--d-ff", "64", "--layers", "1", "--dropout", "0", "--no-sep", "--max-history", "50", "--scheduler", "none", "--lr", "1e-3"]
        procs.append(subprocess.Popen(cmd, env={**env, "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(T / "uni_tiger_reference_v1/reference")}, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True))
    for p in procs:
        e = p.communicate()[1]
        if p.returncode:
            sys.exit("TIGER 작은 학습 실패\n" + e[-2000:])
    before = {f: f.stat().st_mtime_ns for f in root.rglob("*") if f.is_file()}
    r = run(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    print(r.stdout)
    check(r.returncode == 0 and "POPULARITY_COMPARE_DONE" in r.stdout, "전체 (확인 → TIGER → 비교) 가 끝까지 감")
    if r.returncode:
        sys.exit(r.stderr[-3000:])
    check(all(f.stat().st_mtime_ns == t for f, t in before.items()), "원래 있던 파일은 하나도 바뀌지 않음")
    df, res = pd.read_csv(out / "per_seed.csv"), json.loads((out / "result.json").read_text())
    only = res["인기도만"]
    check(only[C.RUN]["n"] == a.n - 3 and only[C.PURE]["n"] == a.n + 4 and res["n_val"] == {C.RUN: a.n - 3, C.PURE: a.n + 4}, "기록 없는 사용자 3문제를 똑같이 빼고, TIGER 는 자기 문제로 잼")
    main_t = r.stdout[r.stdout.index("== c3 비중"):r.stdout.index("== 참고")].split("TIGER  |")[1].split("\n")[0]
    tg = df[(df.model == "TIGER") & (df.w == 1)].groupby("way").test_top1.mean()
    check(f"{tg['그대로'] * 100:.2f}%" in main_t and f"{(tg['+인기도'] - only[C.PURE]['top1']) * 100:+.2f}%" in main_t, "메인 표의 TIGER 는 비중 1 이고, TIGER 문제의 인기도만 값과 비교함")
    check(len(df) == (4 * 2 + 2) * 3 * 2, "모델 · 비중 · seed · 방법 조합이 모두 있음")
    # TIGER: 저장된 모델로 다시 잰 '그대로' 가 학습 프로그램이 잰 Test 와 같음
    for s in C.SEEDS:
        old = json.loads(((root / C.MODELS["TIGER"][2].format(seed=s)).parent / "test_metrics.json").read_text())["top1_accuracy"]
        new = df[(df.model == "TIGER") & (df.w == 1) & (df.seed == s) & (df.way == "그대로")].test_top1.iloc[0]
        check(abs(old - new) < 2e-3, f"TIGER seed {s} 그대로 (w = 1) = 학습 때 Test ({old:.4f}, {new:.4f})")
    x = df[(df.model == "실험 2") & (df.w == 0.25) & (df.seed == 42) & (df.way == "+인기도")].iloc[0]
    n_b = 300
    slow = brute(exp, raw, root / C.MODELS["실험 2"][2].format(seed=42), 0.25, x["size"], x["λ"], n_b)
    c = C.load_click_log(raw)
    clicks = np.sort(c.a.to_numpy() * C.BIG + c.t.to_numpy())
    D = C.load_split(root, exp, ["실험 2"], "test", clicks)
    s = C.score(D["S"]["실험 2", 42], 0.25) / x["size"] + x["λ"] * D["pop"]
    check(x["λ"] > 0 and slow == list(D["y"][np.arange(len(s)), s.argmax(1)][:n_b]), f"GRUT 식 인기도와 합치기를 단순한 방법으로 다시 센 {n_b}문제와 같음 (자기 클릭 · 나중 클릭 제외)")
    check(D["pop"].min() == 0 and 0 < D["pop"].max() <= np.log(2) + 1e-12, "인기도 값이 0 ~ ln 2 안에 있음")
    ck, tq = np.sort(rng.integers(0, 30, 400) * C.BIG + rng.integers(0, 200000, 400)), np.r_[0, rng.integers(0, 260000, 200)]
    want = [np.bincount((ck // C.BIG)[(ck % C.BIG >= t - 43200) & (ck % C.BIG < t)], minlength=1).max() for t in tq]
    check(list(C.window_max(ck, tq, 12)) == want, "12시간 안 최다 클릭 수를 하나씩 센 값과 같음 (시각 201개)")
    full = C.metrics(pd.DataFrame({"label": D["y"].ravel()}), s)
    check(abs(full["top1"] - x.test_top1) < 1e-12 and abs(C.top1(s, D["y"] == 1) - full["top1"]) < 1e-12, "고를 때 쓰는 Top-1 = 보고하는 Top-1")
    check((df[df.way == "+인기도"].val.to_numpy() >= df[df.way == "그대로"].val.to_numpy() - 1e-12).all(), "Validation 에서는 인기도를 더해도 낮아지지 않음")
    r = run(PHASE="compare")
    check(r.returncode != 0 and "덮어쓰지 않음" in r.stderr, "다시 돌리면 덮어쓰지 않고 멈춤")
    r = run(PHASE="compare", OUT=str(root / "two"), MODELS="기준,NAML")
    check(r.returncode == 0 and set(pd.read_csv(root / "two/per_seed.csv").model) == {"기준", "NAML"}, "일부 모델만 골라 돌리기")
    # 후보가 하나 다른 점수 파일이면 멈춤
    f = root / C.MODELS["NAML"][1].format(seed=42)
    p = pd.read_parquet(f)
    p.loc[p.index[p.label == 0][0], "article_id"] = 9_999_999
    p.to_parquet(f)
    r = run(PHASE="compare", OUT=str(root / "three"), MODELS="기준,NAML")
    check(r.returncode != 0 and "다른 문제" in r.stderr and not (root / "three").exists(), "후보가 다르면 멈추고 아무것도 저장하지 않음")
    print("\n모두 통과" if not FAIL else f"\n실패 {len(FAIL)}개: {FAIL}")
    sys.exit(bool(FAIL))


if __name__ == "__main__":
    main()
