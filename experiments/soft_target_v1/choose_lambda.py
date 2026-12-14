"""λ · ε 고르기 (Validation 만) · test 결과 모으기.

  고르기:  python choose_lambda.py choose  --root data/output/soft_target_v1 --tag a0p5_g1_eps0.1
           λ 마다 seed 3개의 Validation(앞 절반) Top-1 평균이 가장 높은 λ 를 final_choice_<tag>.txt 에 적는다.
           (같으면 작은 λ). 9개 결과가 모두 있어야 하고, 선택 파일이 이미 있으면 멈춘다.
  ε 고르기: python choose_lambda.py choose-eps --root data/output/soft_target_v1 --variant a0p5_g1
           ε 0.1 에서 고른 λ 로 ε 0.05 · 0.1 · 0.2 를 seed 3개씩 학습한 뒤, Validation Top-1 평균이 가장 높은 ε 을
           final_choice_soft_<변형>.txt 에 "eps<ε>_lam<λ>" 로 적는다 (같으면 ε 0.1). test 는 이 파일에 적힌 것만 가능.
  모으기:  python choose_lambda.py summary --root data/output/soft_target_v1 --variant a0p5_g1 \
               --baseline data/output/c2_fixed_v1/transformer
           최종 (λ, ε) 의 test 지표 seed 평균 · 표준편차, 기준 실험(같은 seed 3개)과의 차이.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

LAMS = ["0.1", "0.3", "0.5"]
EPS_LIST = ["0.05", "0.1", "0.2"]
BASE_EPS = "0.1"
SEEDS = [42, 123, 2026]
KEYS = ["top1_accuracy", "auc", "mrr", "ndcg@5"]


def run_dir(root: Path, tag: str, lam: str, seed: int) -> Path:
    return root / f"{tag}_lam{lam}_seed{seed}"


def mean_sd(v):
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


def choose(a) -> None:
    choice = a.root / f"final_choice_{a.tag}.txt"
    if choice.exists():
        sys.exit(f"이미 골랐습니다: {choice} ({choice.read_text().splitlines()[0]})")
    table = {}
    for lam in a.lams:
        vals = []
        for s in a.seeds:
            f = run_dir(a.root, a.tag, lam, s) / "val_summary.json"
            if not f.exists():
                sys.exit(f"없음: {f} (λ {lam} · seed {s} 학습을 먼저)")
            vals.append(json.loads(f.read_text())["validation_top1"])
        m, sd = mean_sd(vals)
        table[lam] = {"seeds": dict(zip(map(str, a.seeds), vals)), "mean": m, "sd": sd}
        print(f"λ {lam}: Validation Top-1 " + " / ".join(f"{v:.4%}" for v in vals) + f" → 평균 {m:.4%} ± {sd:.4%}")
    best = max(a.lams, key=lambda l: (round(table[l]["mean"], 12), -float(l)))
    choice.write_text(f"lam{best}\n", encoding="utf-8")
    (a.root / f"choice_table_{a.tag}.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    print(f"선택: λ {best} → {choice}")


def val_mean(root: Path, tag: str, lam: str, seeds) -> dict:
    vals = []
    for s in seeds:
        f = run_dir(root, tag, lam, s) / "val_summary.json"
        if not f.exists():
            sys.exit(f"없음: {f} (학습을 먼저)")
        vals.append(json.loads(f.read_text())["validation_top1"])
    m, sd = mean_sd(vals)
    return {"seeds": dict(zip(map(str, seeds), vals)), "mean": m, "sd": sd}


def choose_eps(a) -> None:
    final = a.root / f"final_choice_soft_{a.variant}.txt"
    if final.exists():
        sys.exit(f"이미 골랐습니다: {final} ({final.read_text().splitlines()[0]})")
    lam_file = a.root / f"final_choice_{a.variant}_eps{a.base_eps}.txt"
    if not lam_file.exists():
        sys.exit(f"없음: {lam_file} (ε {a.base_eps} 에서 λ 를 먼저 고르세요)")
    lam = lam_file.read_text().splitlines()[0].strip().removeprefix("lam")
    if a.base_eps not in a.eps_list:
        sys.exit(f"ε 목록에 기준 ε {a.base_eps} 가 있어야 합니다")
    table = {}
    for e in a.eps_list:
        table[e] = val_mean(a.root, f"{a.variant}_eps{e}", lam, a.seeds)
        print(f"ε {e} (λ {lam}): Validation Top-1 " + " / ".join(f"{v:.4%}" for v in table[e]["seeds"].values())
              + f" → 평균 {table[e]['mean']:.4%} ± {table[e]['sd']:.4%}")
    best = max(a.eps_list, key=lambda e: (round(table[e]["mean"], 12), e == a.base_eps))
    final.write_text(f"eps{best}_lam{lam}\n", encoding="utf-8")
    (a.root / f"choice_table_soft_{a.variant}.json").write_text(json.dumps({"lam": lam, "eps": table}, indent=2), encoding="utf-8")
    print(f"최종 선택: ε {best} · λ {lam} → {final}")


def summary(a) -> None:
    choice = a.root / f"final_choice_soft_{a.variant}.txt"
    if not choice.exists():
        sys.exit(f"없음: {choice} (choose-eps 먼저)")
    eps, lam = choice.read_text().splitlines()[0].strip().removeprefix("eps").split("_lam")
    tag = f"{a.variant}_eps{eps}"
    out = {"eps": eps, "lam": lam, "soft": {}, "baseline": {}}
    for name, dirs in (("soft", [run_dir(a.root, tag, lam, s) for s in a.seeds]),
                       ("baseline", [a.baseline / f"{a.variant}_seed{s}" for s in a.seeds])):
        rows = []
        for d in dirs:
            f = d / "test_metrics.json"
            if not f.exists():
                sys.exit(f"없음: {f}")
            t = json.loads(f.read_text())
            v = json.loads((d / "val_summary.json").read_text())["validation_top1"]
            rows.append({**{k: t[k] for k in KEYS}, "validation_top1": v})
        for k in KEYS + ["validation_top1"]:
            m, sd = mean_sd([r[k] for r in rows])
            out[name][k] = {"seeds": [r[k] for r in rows], "mean": m, "sd": sd}
    print(f"ε {eps} · λ {lam} (seed {a.seeds})")
    print("지표 | 기준 (평균 ± 표준편차) | 소프트 타깃 | 차이")
    for k in ["validation_top1"] + KEYS:
        b, s = out["baseline"][k], out["soft"][k]
        if k in ("top1_accuracy", "validation_top1"):
            print(f"{k} | {b['mean'] * 100:.2f}% ± {b['sd'] * 100:.2f} | {s['mean'] * 100:.2f}% ± {s['sd'] * 100:.2f}"
                  f" | {(s['mean'] - b['mean']) * 100:+.2f}%")
        else:
            print(f"{k} | {b['mean']:.4f} | {s['mean']:.4f} | {s['mean'] - b['mean']:+.4f}")
    (a.root / f"test_summary_soft_{a.variant}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["choose", "choose-eps", "summary"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--tag", help="choose: <C2 변형>_eps<ε>, 예: a0p5_g1_eps0.1")
    ap.add_argument("--lams", nargs="+", default=LAMS)
    ap.add_argument("--eps-list", nargs="+", default=EPS_LIST)
    ap.add_argument("--base-eps", default=BASE_EPS, help="λ 를 고른 ε")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--baseline", type=Path, help="기준 실험 Transformer 폴더 (summary)")
    ap.add_argument("--variant", default="a0p5_g1")
    a = ap.parse_args()
    if a.mode == "choose":
        if not a.tag:
            sys.exit("--tag 이 필요합니다")
        choose(a)
    elif a.mode == "choose-eps":
        choose_eps(a)
    else:
        if a.baseline is None:
            sys.exit("--baseline 이 필요합니다")
        summary(a)


if __name__ == "__main__":
    main()
