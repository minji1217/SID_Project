"""C2 고정 튜닝 실험의 고르기 · 요약. Test 결과는 마지막 summary 에서만 읽는다.

    python choose_tune.py c2      --tune-root T --old-root O   # A: C2 설정 9개 (seed 42) 표 + 고르기
    python choose_tune.py grid    --tune-root T                # B: Transformer lr · dropout 12개 (seed 42) 표 + 고르기
    python choose_tune.py summary --tune-root T                # 최종 test seed 3개 요약

고르는 규칙 (미리 정함)
  c2   : seed 42 Validation Top-1 1등과 2등의 차이가 0.5%p 미만이면 두 설정 모두 seed 123 · 2026 Validation 을 더 보고
         seed 3개 평균으로 고른다 (부족하면 need_seeds 를 출력하고 고르지 않음). 0.5%p 이상이면 1등.
  grid : seed 42 Validation Top-1 1등 (NAML · NRMS 그리드와 같은 규칙).
  같은 값(소수 넷째 자리까지)이면 고르지 않고 멈춘다.
선택 파일(c2_choice.json, grid_choice.txt)은 한 번 쓰면 덮어쓰지 않는다.
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

OLD = ["a0p5_g0p5", "a0p5_g1", "a1_g0p5", "a1_g1"]
NEW = [("k128", "a0_g1"), ("k128", "a0p25_g1"), ("k256", "a0p5_g1"),
       ("k128g1p5", "a0p5_g1p5"), ("k128g1p5", "a0p25_g1p5")]
LRS = ["5e-5", "1e-4", "2e-4"]
DOS = ["0.0", "0.1", "0.2", "0.3"]   # 0.0 = 지금 설정의 dropout (lr 5e-5 · 0.0 이 지금 설정)
GAP = 0.005  # 0.5%p


def candidates(tune: Path, old: Path):
    c = [{"tag": f"base_{v}", "root": str(old), "variant": v, "exp": f"c2fixed_{v}_s42"} for v in OLD]
    c += [{"tag": f"{k}_{v}", "root": str(tune / k), "variant": v, "exp": f"c2tune_{k}_{v}_s42"} for k, v in NEW]
    return c


def val(root, variant, seed, extra=None):
    """root/transformer 를 먼저 보고, 없으면 extra (기존 설정의 추가 seed 를 튜닝 폴더에 둔 곳)."""
    for d in [Path(root) / "transformer"] + ([Path(extra)] if extra else []):
        p = d / f"{variant}_seed{seed}" / "val_summary.json"
        if p.exists():
            return json.loads(p.read_text())["validation_top1"]
    return None


def grid_cfgs():
    return [(lr, do) for lr in LRS for do in DOS]


def grid_dir(tune: Path, tag, lr, do, seed):
    return tune / "grid" / f"{tag}_lr{lr}_do{do}_seed{seed}"


def cmd_c2(a):
    tune, old = Path(a.tune_root), Path(a.old_root)
    out = tune / "c2_choice.json"
    rows = []
    for c in candidates(tune, old):
        extra = tune / "base_seeds" if c["tag"].startswith("base_") else None
        v = {s: val(c["root"], c["variant"], s, extra) for s in (42, 123, 2026)}
        rows.append({**c, "val": v})
        f = lambda x: f"{x:.4%}" if x is not None else "-"
        print(f"  {c['tag']:<20} seed42 {f(v[42]):>9} · seed123 {f(v[123]):>9} · seed2026 {f(v[2026]):>9}")
    if out.exists():
        print(f"이미 골랐습니다: {out}\n{out.read_text()}")
        return 0
    missing = [r["tag"] for r in rows if r["val"][42] is None]
    if missing:
        print(f"seed 42 가 아직 없는 설정: {missing}. 고르지 않습니다.")
        return 1
    rows.sort(key=lambda r: -r["val"][42])
    top, second = rows[0], rows[1]
    gap = top["val"][42] - second["val"][42]
    if round(gap, 4) == 0:
        print(f"seed 42 1등이 같습니다: {top['tag']}, {second['tag']}. seed 3개로 비교합니다.")
    if gap >= GAP:
        choice, rule = top, f"seed 42 1등 (2등과 {gap:.2%}p 차이 ≥ 0.5%p)"
    else:
        need = [f"{r['tag']}:{s}" for r in (top, second) for s in (123, 2026) if r["val"][s] is None]
        if need:
            print(f"1 · 2등 차이 {gap:.2%}p < 0.5%p → seed 123 · 2026 이 더 필요합니다")
            print("NEED_SEEDS " + " ".join(need))
            return 2
        m = {r["tag"]: st.mean(r["val"].values()) for r in (top, second)}
        for r in (top, second):
            print(f"  {r['tag']}: seed 3개 평균 {m[r['tag']]:.4%}")
        if round(m[top["tag"]], 4) == round(m[second["tag"]], 4):
            print("seed 3개 평균도 같습니다. 고르지 않습니다 (사람이 정함).")
            return 1
        choice = max((top, second), key=lambda r: m[r["tag"]])
        rule = f"1 · 2등 차이 {gap:.2%}p < 0.5%p → seed 3개 평균 1등"
    res = {k: choice[k] for k in ("tag", "root", "variant", "exp")}
    res.update(rule=rule, table=[{"tag": r["tag"], "val": r["val"]} for r in rows])
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"C2 설정 선택: {choice['tag']} ({rule}) → {out}")
    return 0


def cmd_grid(a):
    tune = Path(a.tune_root)
    c2 = json.loads((tune / "c2_choice.json").read_text())
    out = tune / "grid_choice.txt"
    rows = []
    for lr, do in grid_cfgs():
        p = grid_dir(tune, c2["tag"], lr, do, 42) / "val_summary.json"
        s = json.loads(p.read_text()) if p.exists() else None
        rows.append((lr, do, s))
        print(f"  lr {lr:<5} dropout {do:<4} " + (f"Validation Top-1 {s['validation_top1']:.4%} · best epoch {s['best_epoch']}" if s else "아직 없음"))
    if out.exists():
        print(f"이미 골랐습니다: {out}: {out.read_text().strip()}")
        return 0
    if any(s is None for *_, s in rows):
        print("그리드가 다 끝나지 않았습니다. 고르지 않습니다.")
        return 1
    best = max(s["validation_top1"] for *_, s in rows)
    top = [(lr, do) for lr, do, s in rows if round(s["validation_top1"], 4) == round(best, 4)]
    if len(top) > 1:
        print(f"1등이 같습니다: {top}. 고르지 않습니다 (사람이 정함).")
        return 1
    lr, do = top[0]
    out.write_text(f"{c2['tag']} {lr} {do}\n")
    print(f"Transformer 설정 선택: lr {lr} · dropout {do} (Validation Top-1 {best:.4%}) → {out}")
    return 0


def cmd_summary(a):
    tune = Path(a.tune_root)
    tag, lr, do = (tune / "grid_choice.txt").read_text().split()
    t, v = [], []
    for s in (42, 123, 2026):
        d = grid_dir(tune, tag, lr, do, s)
        tm = json.loads((d / "test_metrics.json").read_text())
        vs = json.loads((d / "val_summary.json").read_text())
        t.append(tm)
        v.append(vs["validation_top1"])
        print(f"  seed {s:<5} Validation {vs['validation_top1']:.4%} · test Top-1 {tm['top1_accuracy']:.4%} · AUC {tm['auc']:.4f}"
              f" · MRR {tm['mrr']:.4f} · nDCG@5 {tm['ndcg@5']:.4f} · 행 {tm['num_impressions']:,}")
    top1 = [x["top1_accuracy"] * 100 for x in t]
    res = {"tag": tag, "lr": lr, "dropout": do,
           "test_top1_mean": st.mean(top1), "test_top1_sd": st.stdev(top1),
           **{f"test_{k}_mean": st.mean(x[k] for x in t) for k in ("auc", "mrr", "ndcg@5")},
           "val_top1_mean": st.mean(v) * 100, "per_seed": t}
    print(f"최종: {tag} · lr {lr} · dropout {do} → test Top-1 {res['test_top1_mean']:.2f}% ± {res['test_top1_sd']:.2f}"
          f" (지금 결과 28.87% ± 0.20, 기존 SID H 27.67%, NAML 29.31%)")
    (tune / "final_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["c2", "grid", "summary", "grid-list"])
    ap.add_argument("--tune-root", required=True)
    ap.add_argument("--old-root", default=None)
    a = ap.parse_args()
    if a.cmd == "grid-list":   # 셸에서 쓰는 그리드 목록
        for lr, do in grid_cfgs():
            print(lr, do)
        return 0
    return {"c2": cmd_c2, "grid": cmd_grid, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
