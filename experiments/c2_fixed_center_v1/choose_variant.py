"""네 변형의 Transformer seed 42 Validation 앞 절반 Top-1 을 모아 표로 보이고, 가장 높은 변형을 고른다.
Test 결과는 읽지 않는다.

    python experiments/c2_fixed_center_v1/choose_variant.py                # 표만
    python experiments/c2_fixed_center_v1/choose_variant.py --write        # final_choice.txt 에 적기 (있으면 멈춤)

네 변형이 다 끝나야 고른다. 1등이 같으면(소수 넷째 자리까지) 고르지 않고 멈춘다 (사람이 정함).
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VARIANTS = ["a0p5_g0p5", "a0p5_g1", "a1_g0p5", "a1_g1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c2-root", default=str(REPO / "data/output/c2_fixed_v1"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    td = Path(a.c2_root) / "transformer"
    rows = []
    for v in VARIANTS:
        p = td / f"{v}_seed{a.seed}" / "val_summary.json"
        s = json.loads(p.read_text()) if p.exists() else None
        rows.append((v, s))
        print(f"  {v:<10} " + (f"Validation Top-1 {s['validation_top1']:.4%} · best epoch {s['best_epoch']}" if s else "아직 없음"))
    done = [(v, s) for v, s in rows if s]
    if len(done) < len(VARIANTS):
        print("네 변형이 다 끝나지 않았습니다. 고르지 않습니다.")
        return 1
    best = max(s["validation_top1"] for _, s in done)
    top = [v for v, s in done if round(s["validation_top1"], 4) == round(best, 4)]
    if len(top) > 1:
        print(f"1등이 같습니다: {top}. 고르지 않습니다.")
        return 1
    print(f"최종 변형: {top[0]} (Validation Top-1 {best:.4%})")
    if a.write:
        f = td / "final_choice.txt"
        if f.exists():
            print(f"{f} 가 이미 있습니다 (덮어쓰지 않음): {f.read_text().strip()}")
            return 1
        f.write_text(f"{top[0]}\nseed {a.seed} Validation Top-1 {best:.6f}\n" +
                     "".join(f"{v} {s['validation_top1']:.6f}\n" for v, s in done), encoding="utf-8")
        print(f"적음: {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
