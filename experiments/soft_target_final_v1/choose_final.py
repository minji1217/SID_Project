"""소프트 타깃 최종 λ 고르기 (Validation 만, ε 0.1 고정). test 는 하지 않는다.

λ 0.1 · 0.3 · 0.5 결과는 data/output/soft_target_v1, λ 0.05 · 0.01 · 0.001 결과는 data/output/soft_target_diag_v1 에 있다.
두 폴더의 val_summary.json (seed 42 · 123 · 2026) 을 모두 읽어 λ 마다 Validation(앞 절반) Top-1 평균을 내고,
가장 높은 λ 하나를 고른다 (평균이 같으면 작은 λ). ε 은 고르지 않는다 (0.1 고정).

고른 λ 의 결과가 있는 폴더에 final_choice_soft_<변형>.txt 를 "eps0.1_lam<λ>" 로 쓴다.
run_soft_target.sh 의 PHASE=test 는 이 파일에 적힌 (ε, λ) 만 test 한다.

멈추는 경우: 결과 파일이 하나라도 없음 · val_summary 의 λ · ε · seed 가 폴더 이름과 다름 · 같은 λ 가 두 폴더에 있음 ·
선택 파일이 이미 어느 폴더에든 있음 (덮어쓰지 않음).

  cd ~/minji/SID_tune
  python ~/minji/<코드 폴더>/experiments/soft_target_final_v1/choose_final.py            # 고르고 선택 파일 쓰기
  python …/choose_final.py --dry-run                                                     # 표만 보기 (파일 안 씀)
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

DEFAULT_GROUPS = ["data/output/soft_target_v1:0.1,0.3,0.5", "data/output/soft_target_diag_v1:0.05,0.01,0.001"]


def parse_groups(items):
    groups, seen = [], {}
    for it in items:
        root, _, lams = it.rpartition(":")
        if not root or not lams:
            sys.exit(f"--groups 형식은 <폴더>:<λ>,<λ>… 입니다: {it}")
        for lam in lams.split(","):
            lam = lam.strip()
            if lam in seen:
                sys.exit(f"λ {lam} 이 두 폴더에 있습니다: {seen[lam]} · {root}")
            seen[lam] = root
            groups.append((Path(root), lam))
    return groups


def load(root: Path, variant: str, eps: str, lam: str, seed: int) -> float:
    f = root / f"{variant}_eps{eps}_lam{lam}_seed{seed}" / "val_summary.json"
    if not f.exists():
        sys.exit(f"없음: {f} (λ {lam} · seed {seed} 학습이 끝나야 합니다)")
    s = json.loads(f.read_text())
    if (abs(float(s["lam"]) - float(lam)) > 1e-12 or abs(float(s["eps"]) - float(eps)) > 1e-12
            or int(s["seed"]) != seed):
        sys.exit(f"{f} 의 λ · ε · seed ({s['lam']}, {s['eps']}, {s['seed']}) 가 폴더 이름과 다릅니다")
    return float(s["validation_top1"])


def mean_sd(v):
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=DEFAULT_GROUPS, help="<결과 폴더>:<λ>,<λ>…")
    ap.add_argument("--variant", default="a0p5_g1")
    ap.add_argument("--eps", default="0.1")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    ap.add_argument("--baseline", type=Path, default=Path("data/output/c2_fixed_v1/transformer"),
                    help="기준 실험 폴더 (표에 비교용으로만 표시, 없으면 생략)")
    ap.add_argument("--dry-run", action="store_true", help="표만 출력하고 선택 파일은 쓰지 않음")
    a = ap.parse_args()

    groups = parse_groups(a.groups)
    roots = sorted({r for r, _ in groups})
    name = f"final_choice_soft_{a.variant}.txt"
    for r in roots:
        if (r / name).exists():
            sys.exit(f"이미 골랐습니다: {r / name} ({(r / name).read_text().splitlines()[0]}). 덮어쓰지 않습니다")

    table = {}
    for root, lam in groups:
        vals = [load(root, a.variant, a.eps, lam, s) for s in a.seeds]
        m, sd = mean_sd(vals)
        table[lam] = {"root": str(root), "seeds": dict(zip(map(str, a.seeds), vals)), "mean": m, "sd": sd}

    base = None
    bvals = []
    for s in a.seeds:
        f = a.baseline / f"{a.variant}_seed{s}" / "val_summary.json"
        if f.exists():
            bvals.append(float(json.loads(f.read_text())["validation_top1"]))
    if len(bvals) == len(a.seeds):
        bm, bsd = mean_sd(bvals)
        base = {"seeds": dict(zip(map(str, a.seeds), bvals)), "mean": bm, "sd": bsd}

    print(f"Validation 앞 절반 Top-1 (ε {a.eps}, seed {' · '.join(map(str, a.seeds))})")
    print("λ        | " + " | ".join(f"seed {s}" for s in a.seeds) + " | 평균 ± 표준편차 | 기준과 차이")
    if base:
        print("기준     | " + " | ".join(f"{v:.2%}" for v in bvals) + f" | {base['mean']:.2%} ± {base['sd'] * 100:.2f} | -")
    for lam in sorted(table, key=float, reverse=True):
        t = table[lam]
        diff = f"{(t['mean'] - base['mean']) * 100:+.2f}%" if base else "-"
        print(f"{lam:<8} | " + " | ".join(f"{v:.2%}" for v in t["seeds"].values())
              + f" | {t['mean']:.2%} ± {t['sd'] * 100:.2f} | {diff}")

    best = max(table, key=lambda l: (round(table[l]["mean"], 12), -float(l)))
    root = Path(table[best]["root"])
    print(f"\n선택: λ {best} (평균 {table[best]['mean']:.2%}) · 결과 폴더 {root}")
    if a.dry_run:
        print("(--dry-run: 선택 파일을 쓰지 않았습니다)")
        return
    (root / name).write_text(f"eps{a.eps}_lam{best}\n", encoding="utf-8")
    (root / f"choice_table_final_{a.variant}.json").write_text(
        json.dumps({"eps": a.eps, "chosen_lam": best, "lams": table, "baseline": base}, indent=2), encoding="utf-8")
    print(f"썼습니다: {root / name}")
    print("\n다음 (test, 고른 λ 만, seed 3개):")
    print(f"  ROOT={root} EPS={a.eps} LAMBDA={best} → run_soft_target.sh PHASE=test, SEED 42 · 123 · 2026")


if __name__ == "__main__":
    main()
