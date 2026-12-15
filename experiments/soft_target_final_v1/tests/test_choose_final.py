"""choose_final.py 점검 (가짜 결과, CPU, 몇 초).

  python experiments/soft_target_final_v1/tests/test_choose_final.py --ym-root ~/minji/yeomin_code_22028ba

--ym-root 는 여민 코드 22028ba 가 수정 없이 checkout 된 git 폴더 (run_soft_target.sh 의 test 관문까지 가 보는 데 필요).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHOOSE = HERE.parent / "choose_final.py"
RUN = HERE.parent.parent / "soft_target_v1" / "run_soft_target.sh"
V = "a0p5_g1"
SEEDS = [42, 123, 2026]
OLD = "data/output/soft_target_v1"
NEW = "data/output/soft_target_diag_v1"
# 실제와 비슷한 모양의 가짜 값 (λ 0.001 이 가장 높게)
FAKE = {"0.5": [.2145, .2164, .2224], "0.3": [.2230, .2244, .2308], "0.1": [.2383, .2445, .2471],
        "0.05": [.2517, .2551, .2540], "0.01": [.2699, .2704, .2710], "0.001": [.2778, .2760, .2790]}


def write_runs(work: Path, fake: dict, skip=None, bad_seed=None):
    for lam, vals in fake.items():
        root = work / (OLD if lam in ("0.1", "0.3", "0.5") else NEW)
        for s, v in zip(SEEDS, vals):
            if skip == (lam, s):
                continue
            d = root / f"{V}_eps0.1_lam{lam}_seed{s}"
            d.mkdir(parents=True, exist_ok=True)
            seed = 7 if bad_seed == (lam, s) else s
            (d / "val_summary.json").write_text(json.dumps(
                {"lam": float(lam), "eps": 0.1, "seed": seed, "best_epoch": 1, "last_epoch": 6, "validation_top1": v}))
    for s, v in zip(SEEDS, [.2793, .2750, .2839]):
        d = work / "data/output/c2_fixed_v1/transformer" / f"{V}_seed{s}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "val_summary.json").write_text(json.dumps({"seed": s, "validation_top1": v}))


def choose(work: Path, *args):
    return subprocess.run([sys.executable, str(CHOOSE), *args], cwd=work, capture_output=True, text=True)


def choice_files(work: Path):
    return sorted(str(p.relative_to(work)) for p in work.rglob("final_choice_soft_*.txt"))


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  통과:", msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym-root", type=Path, default=Path.home() / "minji/yeomin_code_22028ba")
    ym = ap.parse_args().ym_root.resolve()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        print("1. 정상: λ 0.001 이 가장 높음 → 새 폴더에 선택 파일")
        w = tmp / "w1"; write_runs(w, FAKE)
        r = choose(w, "--dry-run")
        check(r.returncode == 0 and "선택: λ 0.001" in r.stdout and not choice_files(w), "dry-run 은 표만 내고 파일을 안 씀")
        check("기준" in r.stdout and "-0.18%" in r.stdout, "기준 평균과의 차이를 표시 (27.76 − 27.94 = −0.18%)")
        r = choose(w)
        check(r.returncode == 0, "실행 성공")
        f = w / NEW / f"final_choice_soft_{V}.txt"
        check(f.read_text() == "eps0.1_lam0.001\n", "선택 파일 내용 = eps0.1_lam0.001")
        check(choice_files(w) == [str(f.relative_to(w))], "선택 파일은 고른 λ 의 폴더에만 하나")
        t = json.loads((w / NEW / f"choice_table_final_{V}.json").read_text())
        check(t["chosen_lam"] == "0.001" and len(t["lams"]) == 6, "표 json 에 λ 6개와 선택 기록")
        r = choose(w)
        check(r.returncode != 0 and "이미 골랐습니다" in (r.stdout + r.stderr), "두 번째 실행은 멈춤 (덮어쓰지 않음)")

        print("2. 결과 하나 없음 → 멈춤, 파일 안 씀")
        w = tmp / "w2"; write_runs(w, FAKE, skip=("0.001", 2026))
        r = choose(w)
        check(r.returncode != 0 and "없음" in r.stderr and not choice_files(w), "빠진 seed 를 알려 주고 멈춤")

        print("3. val_summary 의 seed 가 폴더 이름과 다름 → 멈춤")
        w = tmp / "w3"; write_runs(w, FAKE, bad_seed=("0.01", 123))
        r = choose(w)
        check(r.returncode != 0 and "폴더 이름과 다릅니다" in r.stderr and not choice_files(w), "불일치를 잡음")

        print("4. 평균이 같으면 작은 λ")
        w = tmp / "w4"; fake = dict(FAKE); fake["0.01"] = list(FAKE["0.001"])
        write_runs(w, fake)
        r = choose(w, "--dry-run")
        check("선택: λ 0.001" in r.stdout, "0.01 과 0.001 동점 → 0.001")

        print("5. 예전 폴더의 λ 가 가장 높으면 그 폴더에 선택 파일")
        w = tmp / "w5"; fake = dict(FAKE); fake["0.1"] = [.29, .29, .29]
        write_runs(w, fake)
        r = choose(w)
        check(r.returncode == 0 and choice_files(w) == [f"{OLD}/final_choice_soft_{V}.txt"], "λ 0.1 → 예전 폴더")

        print("6. 같은 λ 가 두 폴더 목록에 → 멈춤")
        w = tmp / "w6"; write_runs(w, FAKE)
        r = choose(w, "--groups", f"{OLD}:0.1,0.3,0.5", f"{NEW}:0.05,0.1")
        check(r.returncode != 0 and "두 폴더" in r.stderr, "중복 λ 를 잡음")

        print("7. run_soft_target.sh test 관문이 이 선택 파일을 받아들이는지 (학습 · test 는 하지 않음)")
        w = tmp / "w7"; write_runs(w, FAKE)
        check(choose(w).returncode == 0, "선택")
        e = w / "data/output/fixedcluster_v1/experiments" / f"c2fixed_{V}_s42"
        for p in ["candidate_1pos4neg_shuffled/train_sequences_1pos4neg.parquet",
                  "split/validation_sequences_1pos4neg_half.parquet", "split/test_sequences_1pos4neg.parquet",
                  "post_rqvae/article_semantic_ids.parquet"]:
            (e / p).parent.mkdir(parents=True, exist_ok=True); (e / p).write_text("x")
        (e / "compare_candidates.txt").write_text("CANDIDATES_CHECK_PASSED\n")

        def gate(lam):
            env = {**os.environ, "PHASE": "test", "EPS": "0.1", "LAMBDA": lam, "SEED": "42",
                   "ROOT": str(w / NEW), "YM_DIR": str(ym), "ALLOW_CPU": "1"}
            return subprocess.run(["bash", str(RUN)], cwd=w, env=env, capture_output=True, text=True)
        r = gate("0.001")
        check(r.returncode != 0 and "select 결과가 없습니다" in r.stderr,
              "λ 0.001: 관문 통과 (그다음 체크포인트가 없어 멈춤 = 가짜 폴더라 정상)")
        r = gate("0.01")
        check(r.returncode != 0 and "최종 선택은 eps0.1_lam0.001" in r.stderr, "고르지 않은 λ 0.01 은 관문에서 막힘")
        check(not list(w.rglob("test_metrics.json")) and not list(w.rglob("test_candidate_scores.parquet")),
              "test 결과 파일은 하나도 안 생김")

    print("\n모두 통과")


if __name__ == "__main__":
    main()
