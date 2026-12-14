"""λ 고르기 (Validation 만) · test 결과 모으기.

  고르기:  python choose_lambda.py choose  --root data/output/soft_target_v1 --tag a0p5_g1_eps0.1
           λ 마다 seed 3개의 Validation(앞 절반) Top-1 평균이 가장 높은 λ 를 final_choice_<tag>.txt 에 적는다.
           (같으면 작은 λ). 9개 결과가 모두 있어야 하고, 선택 파일이 이미 있으면 멈춘다.
  모으기:  python choose_lambda.py summary --root data/output/soft_target_v1 --tag a0p5_g1_eps0.1 \
               --baseline data/output/c2_fixed_v1/transformer --variant a0p5_g1
           선택한 λ 의 test 지표 seed 평균 · 표준편차, 기준 실험(같은 seed 3개)과의 차이.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

LAMS = ["0.1", "0.3", "0.5"]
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


def summary(a) -> None:
    choice = a.root / f"final_choice_{a.tag}.txt"
    if not choice.exists():
        sys.exit(f"없음: {choice}")
    lam = choice.read_text().splitlines()[0].strip().removeprefix("lam")
    out = {"lam": lam, "soft": {}, "baseline": {}}
    for name, dirs in (("soft", [run_dir(a.root, a.tag, lam, s) for s in a.seeds]),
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
    print(f"λ {lam} (seed {a.seeds})")
    print("지표 | 기준 (평균 ± 표준편차) | 소프트 타깃 | 차이")
    for k in ["validation_top1"] + KEYS:
        b, s = out["baseline"][k], out["soft"][k]
        if k in ("top1_accuracy", "validation_top1"):
            print(f"{k} | {b['mean'] * 100:.2f}% ± {b['sd'] * 100:.2f} | {s['mean'] * 100:.2f}% ± {s['sd'] * 100:.2f}"
                  f" | {(s['mean'] - b['mean']) * 100:+.2f}%")
        else:
            print(f"{k} | {b['mean']:.4f} | {s['mean']:.4f} | {s['mean'] - b['mean']:+.4f}")
    (a.root / f"test_summary_{a.tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["choose", "summary"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--tag", required=True, help="<C2 변형>_eps<ε>, 예: a0p5_g1_eps0.1")
    ap.add_argument("--lams", nargs="+", default=LAMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--baseline", type=Path, help="기준 실험 Transformer 폴더 (summary)")
    ap.add_argument("--variant", default="a0p5_g1")
    a = ap.parse_args()
    if a.mode == "choose":
        choose(a)
    else:
        if a.baseline is None:
            sys.exit("--baseline 이 필요합니다")
        summary(a)


if __name__ == "__main__":
    main()
