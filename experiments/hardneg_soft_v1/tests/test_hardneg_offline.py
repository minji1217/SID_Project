"""가짜 데이터로 hard-negative 방향 q 표를 확인한다 (CPU, 1분 안쪽). 실제 데이터 · GPU 는 쓰지 않는다.

    python experiments/hardneg_soft_v1/tests/test_hardneg_offline.py

1. flip: 손계산과 같은지, 가까운 코드일수록 적게 받는지 (기존 방향과 반대)
2. far : 가까운 K 개 0 · 나머지 균등, K 계산 (C3 512개 → 51개), 거리 같으면 번호 작은 코드부터 0
3. C2 : 같은 C1 안에서만, C2 1개뿐인 C1 · 0 을 주고 남는 코드가 없는 C1 은 one-hot
4. 점검 함수가 잘못된 표를 잡는지
5. 사전 계산 CLI: 결과 형식이 기존 학습 코드(soft_target_v1)가 읽는 형식과 같은지, 잘못된 입력에서 멈추는지
6. run_hardneg.sh: q 표 만들기 · 잘못된 MODE / PHASE · select 가 run_soft_target.sh 로 넘어가는지
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
SOFT = HERE.parent / "soft_target_v1"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SOFT))
sys.path.insert(0, str(SOFT / "tests"))
import hardneg_q as H  # noqa: E402
import soft_target as S  # noqa: E402
import test_soft_target_offline as OLD  # noqa: E402  (가짜 데이터 · 가짜 checkpoint 만드는 함수만 빌려 씀)

fails = []


def check(cond, msg):
    print(("  ok: " if cond else "  실패: ") + msg)
    if not cond:
        fails.append(msg)


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) < tol


def test_flip():
    print("1. flip")
    d = np.array([0.0, 1.0, 4.0, 9.0])          # 정답 0 에서 코드 1·2·3 까지 거리
    q, oh = H.q_row_mode(d, 0, 0.1, "flip", tau=4.0)
    w = np.exp(np.array([1, 4, 9]) / 4.0)
    want = 0.1 * w / w.sum()
    check(not oh and close(q[0], 0.9) and np.allclose(q[1:], want, atol=1e-12),
          f"손계산과 같음: {np.round(q, 6).tolist()}")
    check(q[1] < q[2] < q[3], "가까운 코드일수록 적게 받음")
    old = S.q_row(d, 0, 4.0, 0.1)
    check(old[1] > old[2] > old[3] and close(old[1:].sum(), q[1:].sum()), "기존(easy) 방향은 반대 순서, ε 합은 같음")


def test_far():
    print("2. far")
    d = np.arange(11, dtype=float) ** 2          # 정답 0, 나머지 10개
    q, oh = H.q_row_mode(d, 0, 0.1, "far", near_frac=0.1)
    check(H.near_k(10, 0.1) == 1 and q[1] == 0 and np.allclose(q[2:], 0.1 / 9) and close(q[0], 0.9),
          "나머지 10개 → 가까운 1개 0, 나머지 9개에 ε/9")
    check(H.near_k(511, 0.1) == 51, "C3 512개 → 정답마다 가까운 51개에 0 (나머지 460개가 ε 를 나눔)")
    check(H.near_k(3, 0.1) == 1 and H.near_k(1, 0.1) == 1, "그룹이 작아도 최소 1개는 0")
    tie = np.array([0.0, 2.0, 2.0, 5.0])
    q, _ = H.q_row_mode(tie, 0, 0.1, "far", near_frac=0.1)
    check(q[1] == 0 and close(q[2], 0.05) and close(q[3], 0.05), "거리가 같으면 번호 작은 코드부터 0")
    q, oh = H.q_row_mode(np.array([0.0, 3.0]), 0, 0.1, "far")
    check(oh and q.tolist() == [1.0, 0.0], "0 을 주고 남는 코드가 없으면 one-hot")
    rng = np.random.default_rng(0)
    cb = rng.normal(size=(40, 3))
    q3, m3 = H.build_q_c3_mode(cb, 0.1, "far", 0.1)
    d3 = S.sq_dist(cb)
    zero_is_nearest = all(set(np.flatnonzero(q3[y] == 0)) ==
                          set(sorted((k for k in range(40) if k != y), key=lambda k: (d3[y, k], k))[:m3["near_k"]])
                          for y in range(40))
    check(m3["near_k"] == 3 and zero_is_nearest, "C3 표: 각 행에서 0 인 코드 = 가장 가까운 K 개 (K=3, 40개 코드)")
    H.check_q_mode(q3, 0.1, m3["onehot_codes"])
    check(True, "C3 far 표 점검 통과")


def test_c2():
    print("3. C2 (같은 C1 안에서만)")
    centers, c2c1 = OLD.toy_c2()                 # C1 1: C2 0~4 (5개) · C1 2: 5~7 (3개) · C1 3: 8 (1개)
    for mode in H.MODES:
        q2, m2 = H.build_q_c2_mode(centers, c2c1, 0.1, mode, 0.1)
        H.check_q_mode(q2, 0.1, m2["onehot_c2"], c2c1)
        check(m2["singleton_c1"] == [3] and 8 in m2["onehot_c2"] and not q2[0, 5:].any(),
              f"{mode}: C2 1개뿐인 C1 은 one-hot, 다른 C1 에는 0")
    q2, m2 = H.build_q_c2_mode(centers, c2c1, 0.1, "flip")
    check(q2[0, 1] < q2[0, 2] < q2[0, 3] < q2[0, 4], "flip: C2 0 에서 가까운 1 < 2 < 3 < 4 순서로 많이 받음")
    q2, m2 = H.build_q_c2_mode(centers, c2c1, 0.1, "far", 0.1)
    check(q2[0, 1] == 0 and np.allclose(q2[0, 2:5], 0.1 / 3) and m2["near_k_by_c1"] == {1: 1, 2: 1},
          "far: C2 0 은 가장 가까운 1 에 0, 2·3·4 에 ε/3")
    c2 = np.array([[0, 0], [1, 0], [5, 5], [6, 5], [7, 5]], float)
    q2, m2 = H.build_q_c2_mode(c2, np.array([1, 1, 2, 2, 2]), 0.1, "far")
    check(m2["onehot_c2"] == [0, 1] and q2[0, 0] == 1 and q2[1, 1] == 1, "far: C2 2개뿐인 C1 은 남는 코드가 없어 one-hot")


def test_check():
    print("4. 점검 함수")
    q = np.full((3, 3), 0.05)
    np.fill_diagonal(q, 0.9)
    H.check_q_mode(q, 0.1, [])
    for name, bad, kw in [("행 합", q * 1.01, {}), ("대각", np.eye(3), {}),
                          ("다른 C1", q, {"c2_to_c1": np.array([1, 1, 2])})]:
        try:
            H.check_q_mode(bad, 0.1, [], **kw)
            check(False, f"{name} 잘못을 못 잡음")
        except ValueError:
            check(True, f"{name} 잘못을 잡음")


def run(cmd, env=None, ok=True):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=env)
    if ok and r.returncode != 0:
        print(r.stdout, r.stderr)
    return r


def test_cli(root: Path):
    print("5. 사전 계산 CLI")
    rng = np.random.default_rng(7)
    exp = OLD.make_data(root / "d", rng)
    rq = root / "rq.pt"
    OLD.make_rq(rq, rng)
    pre = HERE / "precompute_hardneg_q.py"
    for mode in H.MODES:
        out = root / f"q_{mode}"
        r = run([sys.executable, pre, "--mode", mode, "--rq", rq, "--exp", exp, "--variant", "v", "--eps", 0.1, "--out", out])
        check(r.returncode == 0, f"{mode}: 정상 실행")
        meta = json.loads((out / "meta.json").read_text())
        q2, q3 = np.load(out / "q_c2.npy"), np.load(out / "q_c3.npy")
        check(meta["mode"] == mode and meta["eps"] == 0.1 and "tau" in meta["c3"] and "inputs" in meta,
              f"{mode}: meta.json 에 학습 코드가 읽는 키 (eps · c3.tau · inputs)")
        check(q2.shape == (9, 9) and q3.shape == (5, 5) and np.abs(q2.sum(1) - 1).max() < 1e-6
              and np.abs(q3.sum(1) - 1).max() < 1e-6, f"{mode}: 기존 load_q 조건 (정사각, 행 합 1)")
        loss = S.SoftTargetLoss(type("B", (), {"lambda_preference": 1.0})(), q2, q3, lam=0.1)
        check(tuple(loss.q2.shape) == (9, 9) and tuple(loss.q3.shape) == (5, 5), f"{mode}: 기존 SoftTargetLoss 가 표를 받음")
        share = meta["c3_eps_share"]
        check(share["near10"] <= share["far10"], f"{mode}: C3 ε 몫 가까운 10% {share['near10']:.3f} ≤ 먼 10% {share['far10']:.3f}")
    r = run([sys.executable, pre, "--mode", "flip", "--rq", rq, "--exp", exp, "--variant", "v", "--out", root / "q_flip"], ok=False)
    check(r.returncode != 0 and "이미 있음" in (r.stdout + r.stderr), "--out 이 이미 있으면 멈춤")
    for bad in (0, 1.0):
        r = run([sys.executable, pre, "--mode", "far", "--rq", rq, "--exp", exp, "--variant", "v", "--eps", bad,
                 "--out", root / "q_e"], ok=False)
        check(r.returncode != 0 and not (root / "q_e").exists(), f"--eps {bad} 이면 멈춤")
    r = run([sys.executable, pre, "--mode", "other", "--rq", rq, "--exp", exp, "--variant", "v", "--out", root / "q_m"], ok=False)
    check(r.returncode != 0 and not (root / "q_m").exists(), "--mode 가 flip · far 가 아니면 멈춤")
    r = run([sys.executable, pre, "--mode", "flip", "--rq", rq, "--exp", exp, "--variant", "other", "--out", root / "q_x"], ok=False)
    check(r.returncode != 0 and not (root / "q_x").exists(), "C2 변형 이름이 checkpoint 와 다르면 멈춤")
    return exp, rq


def test_run_script(root: Path, exp: Path, rq: Path):
    print("6. run_hardneg.sh")
    pre = root / "pre"
    (pre / "experiments").mkdir(parents=True)
    shutil.copytree(exp, pre / "experiments" / "c2fixed_v_s42")
    sh = HERE / "run_hardneg.sh"
    base = {**os.environ, "PRE": str(pre), "RQ": str(rq), "C2_VARIANT": "v", "PYTHON": sys.executable,
            "RQVAE_CODE": str(root / "none")}
    out_root = root / "out"
    env = {**base, "PHASE": "precompute", "MODE": "far", "ROOT": str(out_root / "far")}
    r = run(["bash", sh], env=env)
    qdir = out_root / "far" / "q_v_eps0.1"
    check(r.returncode == 0 and (qdir / "meta.json").exists() and (qdir / "provenance.txt").exists(),
          "PHASE=precompute: run_soft_target.sh 가 찾는 위치(ROOT/q_<변형>_eps<ε>)에 q 표")
    r = run(["bash", sh], env=env, ok=False)
    check(r.returncode != 0 and "이미 있습니다" in r.stderr, "q 표가 이미 있으면 멈춤")
    r = run(["bash", sh], env={**base, "PHASE": "precompute", "MODE": "bad"}, ok=False)
    check(r.returncode != 0 and "MODE" in r.stderr, "MODE 가 잘못되면 멈춤")
    r = run(["bash", sh], env={**base, "PHASE": "test", "MODE": "far", "ROOT": str(out_root / "far")}, ok=False)
    check(r.returncode != 0 and "PHASE" in r.stderr, "PHASE=test 는 막혀 있음")
    r = run(["bash", sh], env={**base, "PHASE": "select", "MODE": "flip", "ROOT": str(out_root / "empty"),
                               "LAMBDA": "0.1"}, ok=False)
    check(r.returncode != 0 and "q 표가 없습니다" in r.stderr, "select: q 표가 없으면 멈춤 (precompute 먼저)")
    r = run(["bash", sh], env={**base, "PHASE": "select", "MODE": "flip", "ROOT": str(out_root / "far"),
                               "LAMBDA": "0.1"}, ok=False)
    check(r.returncode != 0 and "방식" in r.stderr, "select: 다른 방식(far)의 q 표 폴더를 flip 으로 쓰려 하면 멈춤")
    meta_path = qdir / "meta.json"
    m = json.loads(meta_path.read_text())
    r = run(["bash", sh], env={**base, "PHASE": "select", "MODE": "far", "ROOT": str(out_root / "far"),
                               "LAMBDA": "0.1", "SEED": "42"}, ok=False)
    check(r.returncode != 0 and "후보 비교" in r.stderr and not (out_root / "far" / "v_eps0.1_lam0.1_seed42").exists(),
          "select: run_soft_target.sh 로 넘어감 (가짜 데이터라 후보 비교 점검에서 멈춤, 결과 폴더 안 만듦)")
    m["mode"] = "flip"
    meta_path.write_text(json.dumps(m))
    r = run(["bash", sh], env={**base, "PHASE": "select", "MODE": "far", "ROOT": str(out_root / "far"),
                               "LAMBDA": "0.1"}, ok=False)
    check(r.returncode != 0 and "방식" in r.stderr, "select: q 표의 방식이 MODE 와 다르면 멈춤")


def main():
    test_flip()
    test_far()
    test_c2()
    test_check()
    with tempfile.TemporaryDirectory() as tmp:
        exp, rq = test_cli(Path(tmp))
        test_run_script(Path(tmp), exp, rq)
    print("모두 통과" if not fails else f"실패 {len(fails)}개: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
