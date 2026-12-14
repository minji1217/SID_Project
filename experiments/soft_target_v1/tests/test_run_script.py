"""run_soft_target.sh · choose_lambda.py 전체 흐름 점검 (가짜 데이터, CPU).

  python tests/test_run_script.py --ym-root ~/minji/yeomin_code_22028ba

--ym-root 는 여민 코드 22028ba 가 수정 없이 checkout 된 git 폴더.
사전 계산 → λ 3개 × seed 3개 select → λ 고르기 → 고른 λ 만 test → 기준과 비교, 그리고 막아야 할 경우들이 막히는지 본다.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_soft_target_offline as t  # noqa: E402

SCRIPT = HERE.parent / "run_soft_target.sh"
CHOOSE = HERE.parent / "choose_lambda.py"
SEEDS = [42, 123, 2026]


def sh(work: Path, env: dict, ok=True):
    e = {**os.environ, **env}
    r = subprocess.run(["bash", str(SCRIPT)], cwd=work, env=e, capture_output=True, text=True)
    if ok and r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise AssertionError(f"실패: {env}")
    return r


def py(work: Path, *args, ok=True):
    r = subprocess.run([sys.executable, str(CHOOSE), *map(str, args)], cwd=work, capture_output=True, text=True)
    if ok and r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise AssertionError(f"실패: {args}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym-root", type=Path, default=Path.home() / "minji/yeomin_code_22028ba")
    ym = ap.parse_args().ym_root.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "repo"
        rng = np.random.default_rng(11)
        # 저장소와 같은 폴더 구조 (C2 변형 이름 v, RQ seed 42)
        exp_parent = work / "data/output/fixedcluster_v1/experiments"
        exp_parent.mkdir(parents=True)
        exp = t.make_data(Path(tmp) / "mk", rng)
        exp = exp.rename(exp_parent / "c2fixed_v_s42")
        (exp / "compare_candidates.txt").write_text("CANDIDATES_CHECK_PASSED\n")
        rq = work / "data/output/rqvae/c2fixed_v_lu0.05_m0.5_s42/checkpoint_best_rec.pt"
        rq.parent.mkdir(parents=True)
        t.make_rq(rq, rng, variant="v")
        base = work / "data/output/c2_fixed_v1/transformer"
        for i, s in enumerate(SEEDS):
            d = base / f"v_seed{s}"
            d.mkdir(parents=True)
            t.make_gin(d / "transformer.gin", exp, d, epochs=2)
            g = (d / "transformer.gin").read_text().replace("train.seed = 42", f"train.seed = {s}")
            (d / "transformer.gin").write_text(g)
            (d / "val_summary.json").write_text(json.dumps({"validation_top1": 0.20 + 0.01 * i}))
            (d / "test_metrics.json").write_text(json.dumps({"top1_accuracy": 0.21 + 0.01 * i, "auc": 0.5, "mrr": 0.45, "ndcg@5": 0.55}))
        env = {"C2_VARIANT": "v", "YM_DIR": str(ym), "RQVAE_CODE": str(Path(tmp) / "none"), "ALLOW_CPU": "1",
               "PYTHON": sys.executable}
        root = work / "data/output/soft_target_v1"

        print("1. 사전 계산")
        sh(work, {**env, "PHASE": "precompute"})
        meta = json.loads((root / "q_v_eps0.1/meta.json").read_text())
        t.check(meta["eps"] == 0.1 and (root / "q_v_eps0.1/provenance.txt").exists(), "q 표 · meta.json · provenance")
        r = sh(work, {**env, "PHASE": "precompute"}, ok=False)
        t.check(r.returncode != 0 and "이미 있습니다" in r.stderr, "q 폴더가 있으면 멈춤")

        print("2. select (λ 3개 × seed 3개)")
        r = sh(work, {**env, "PHASE": "test", "LAMBDA": "0.1"}, ok=False)
        t.check(r.returncode != 0 and "final_choice" in r.stderr, "고르기 전에는 test 못 함")
        for lam in ("0.1", "0.3", "0.5"):
            for s in SEEDS:
                sh(work, {**env, "PHASE": "select", "LAMBDA": lam, "SEED": str(s)})
        out = root / "v_eps0.1_lam0.3_seed123"
        vs = json.loads((out / "val_summary.json").read_text())
        gin = (out / "transformer.gin").read_text()
        cfg = json.loads((out / "soft_config.json").read_text())
        t.check(vs["lam"] == 0.3 and vs["seed"] == 123 and cfg["lam"] == 0.3, "val_summary · soft_config 에 λ · seed")
        t.check(f'train.save_dir = "{out}"' in gin and "train.seed = 123" in gin
                and gin.replace(f'"{out}"', "X") == (base / "v_seed123/transformer.gin").read_text().replace(f'"{base / "v_seed123"}"', "X"),
                "gin 은 기준 실험 것과 save_dir 만 다름")
        t.check(not list(out.glob("checkpoint_epoch_*.pt")) and (out / "checkpoint_best.pt").exists(), "중간 checkpoint 지움, best 남김")
        r = sh(work, {**env, "PHASE": "select", "LAMBDA": "0.3", "SEED": "123"}, ok=False)
        t.check(r.returncode != 0 and "이미 있습니다" in r.stderr, "같은 실행 폴더가 있으면 멈춤")
        r = sh(work, {**env, "PHASE": "select", "LAMBDA": "0.3", "SEED": "7"}, ok=False)
        t.check(r.returncode != 0 and "gin 이 없습니다" in r.stderr, "기준 실험 gin 이 없는 seed 는 멈춤")

        print("3. λ 고르기 (Validation 만)")
        r = py(work, "choose", "--root", root, "--tag", "v_eps0.1")
        print("   " + r.stdout.strip().replace("\n", "\n   "))
        table = json.loads((root / "choice_table_v_eps0.1.json").read_text())
        best = max(table, key=lambda l: (round(table[l]["mean"], 12), -float(l)))
        chosen = (root / "final_choice_v_eps0.1.txt").read_text().strip()
        t.check(chosen == f"lam{best}", f"평균 최고 λ 를 기록 ({chosen})")
        r = py(work, "choose", "--root", root, "--tag", "v_eps0.1", ok=False)
        t.check(r.returncode != 0, "두 번 고르지 않음")

        lam = chosen.removeprefix("lam")
        r = sh(work, {**env, "PHASE": "test", "LAMBDA": lam}, ok=False)
        t.check(r.returncode != 0 and "final_choice_soft" in r.stderr, "λ 만 고른 상태에서는 test 못 함 (ε 을 아직 안 고름)")
        r = py(work, "choose-eps", "--root", root, "--variant", "v", ok=False)
        t.check(r.returncode != 0 and "없음" in r.stderr, "ε 0.05 · 0.2 학습 전에는 ε 을 고르지 못함")

        print(f"4. ε 추가 학습 (고른 λ {lam} 로 ε 0.05 · 0.2, seed 3개씩)")
        e = {**os.environ, **env}
        for eps in ("0.05", "0.2"):
            sh(work, {**env, "PHASE": "precompute", "EPS": eps})
            r = subprocess.run(["bash", str(HERE.parent / "run_soft_all.sh")], cwd=work, capture_output=True, text=True,
                               env={**e, "EPS": eps, "LAMS": lam})
            if r.returncode != 0:
                print(r.stdout[-2000:], r.stderr[-2000:])
            ok = (r.returncode == 0 and "λ 고르기 건너뜀" in r.stdout and not (root / f"final_choice_v_eps{eps}.txt").exists()
                  and all((root / f"v_eps{eps}_lam{lam}_seed{s}/val_summary.json").exists() for s in SEEDS))
            q = json.loads((root / f"q_v_eps{eps}/meta.json").read_text())
            t.check(ok and q["eps"] == float(eps), f"ε {eps}: q 표 따로 · select 3번 · λ 고르기 건너뜀")

        import torch
        w = [torch.load(root / f"v_eps{x}_lam{lam}_seed42/checkpoint_final.pt", weights_only=False)["model_state_dict"]["c3_head.weight"]
             for x in ("0.05", "0.2")]
        t.check(not torch.equal(w[0], w[1]), "ε 이 다르면 학습 결과(파라미터)도 다름 (가짜 데이터는 작아서 Top-1 은 같을 수 있음)")

        print("5. ε 고르기 (Validation 만)")
        r = py(work, "choose-eps", "--root", root, "--variant", "v")
        print("   " + r.stdout.strip().replace("\n", "\n   "))
        et = json.loads((root / "choice_table_soft_v.json").read_text())
        best_eps = max(et["eps"], key=lambda x: (round(et["eps"][x]["mean"], 12), x == "0.1"))
        final = (root / "final_choice_soft_v.txt").read_text().strip()
        t.check(final == f"eps{best_eps}_lam{lam}" and et["lam"] == lam, f"평균 최고 ε 과 고른 λ 를 기록 ({final})")
        r = py(work, "choose-eps", "--root", root, "--variant", "v", ok=False)
        t.check(r.returncode != 0, "두 번 고르지 않음")

        print("6. test (최종 λ · ε 만)")
        other_l = next(l for l in ("0.1", "0.3", "0.5") if l != lam)
        other_e = next(x for x in ("0.05", "0.1", "0.2") if x != best_eps)
        r = sh(work, {**env, "PHASE": "test", "EPS": best_eps, "LAMBDA": other_l}, ok=False)
        t.check(r.returncode != 0 and "test 하지 않습니다" in r.stderr, f"다른 λ {other_l} 는 test 못 함")
        r = sh(work, {**env, "PHASE": "test", "EPS": other_e, "LAMBDA": lam}, ok=False)
        t.check(r.returncode != 0 and "test 하지 않습니다" in r.stderr, f"다른 ε {other_e} 는 test 못 함")
        for s in SEEDS:
            sh(work, {**env, "PHASE": "test", "EPS": best_eps, "LAMBDA": lam, "SEED": str(s)})
        tm = json.loads((root / f"v_eps{best_eps}_lam{lam}_seed42/test_metrics.json").read_text())
        t.check(all(k in tm for k in ("top1_accuracy", "auc", "mrr", "ndcg@5")), "여민 metrics.py 지표")
        r = sh(work, {**env, "PHASE": "test", "EPS": best_eps, "LAMBDA": lam, "SEED": "42"}, ok=False)
        t.check(r.returncode != 0 and "이미 test" in r.stderr, "test 는 한 번만")
        tested = sorted(p.parent.name for p in root.glob("*/test_metrics.json"))
        t.check(set(tested) == {f"v_eps{best_eps}_lam{lam}_seed{s}" for s in SEEDS}, "test 한 폴더는 최종 3개뿐")

        print("7. 기준과 비교")
        r = py(work, "summary", "--root", root, "--variant", "v", "--baseline", base)
        print("   " + r.stdout.strip().replace("\n", "\n   "))
        sm = json.loads((root / "test_summary_soft_v.json").read_text())
        t.check(abs(sm["baseline"]["top1_accuracy"]["mean"] - 0.22) < 1e-12 and sm["lam"] == lam and sm["eps"] == best_eps,
                "기준 평균 · 최종 λ · ε")

        print("8. run_soft_all.sh (한 번에 돌리기)")
        r = subprocess.run(["bash", str(HERE.parent / "run_soft_all.sh")], cwd=work, env=e, capture_output=True, text=True)
        t.check(r.returncode != 0 and r.stdout.count("건너뜀") == 9 and "이미 골랐습니다" in r.stderr,
                "끝난 9개는 건너뛰고, 이미 고른 λ 는 다시 고르지 않음")
        root2 = work / "data/output/soft_all_check"
        sh(work, {**env, "PHASE": "precompute", "ROOT": str(root2)})
        r = subprocess.run(["bash", str(HERE.parent / "run_soft_all.sh")], cwd=work, capture_output=True, text=True,
                           env={**e, "ROOT": str(root2), "LAMS": "0.1 0.5", "SEEDS": "42"})
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:])
        t.check(r.returncode == 0 and (root2 / "final_choice_v_eps0.1.txt").exists()
                and (root2 / "v_eps0.1_lam0.5_seed42/val_summary.json").exists(), "새 폴더에서 select 2개 → λ 고르기까지")

        print("9. ε 고르기 규칙 (가짜 결과 파일)")
        r3 = Path(tmp) / "rule"
        r3.mkdir()
        (r3 / "final_choice_w_eps0.1.txt").write_text("lam0.3\n")
        for eps, vals in (("0.05", [0.30, 0.28, 0.29]), ("0.1", [0.29, 0.29, 0.29]), ("0.2", [0.28, 0.30, 0.29])):
            for s, v in zip(SEEDS, vals):
                d = r3 / f"w_eps{eps}_lam0.3_seed{s}"
                d.mkdir()
                (d / "val_summary.json").write_text(json.dumps({"validation_top1": v}))
        py(work, "choose-eps", "--root", r3, "--variant", "w")
        t.check((r3 / "final_choice_soft_w.txt").read_text().strip() == "eps0.1_lam0.3", "평균이 같으면 ε 0.1")
        (r3 / "final_choice_soft_w.txt").unlink()
        (r3 / "w_eps0.2_lam0.3_seed42/val_summary.json").write_text(json.dumps({"validation_top1": 0.31}))
        py(work, "choose-eps", "--root", r3, "--variant", "w")
        t.check((r3 / "final_choice_soft_w.txt").read_text().strip() == "eps0.2_lam0.3", "평균이 더 높은 ε 0.2 를 고름")

        print("10. 여민 코드 점검")
        r = sh(work, {**env, "PHASE": "precompute", "YM_DIR": str(Path(tmp) / "nope")}, ok=False)
        t.check(r.returncode != 0 and "여민 코드가 없습니다" in r.stderr, "여민 코드 폴더가 없으면 멈춤")
    print("모두 통과")


if __name__ == "__main__":
    main()
