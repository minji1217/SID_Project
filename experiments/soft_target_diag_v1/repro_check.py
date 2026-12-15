"""λ = 0 재현 점검: 소프트 타깃 학습 코드가 λ = 0 일 때 기준(여민 학습) 결과를 다시 내는지.

읽기만 한다 (결과 json 은 새 파일로만). 세 가지 모드:

  config  기준 폴더와 소프트 폴더의 gin · 데이터 · SID 가 같은지
          python repro_check.py config --base <기준 폴더> --run <소프트 폴더>
  init    epoch 0 번 학습(초기 가중치만 저장)을 여민 코드 · 소프트 코드로 각각 돌린 결과가 완전히 같은지,
          그리고 학습 전 Validation 값이 기준 train.log 와 같은지
          python repro_check.py init --ym-out <여민 epoch0 폴더> --soft-out <소프트 epoch0 폴더> --base <기준 폴더>
  logs    기준 train.log 와 소프트 train.log 의 epoch 별 값 비교 (λ = 0 이면 거의 같아야 함)
          python repro_check.py logs --base <기준 폴더> --run <소프트 폴더> [--tol 0.3]

판정 기준
  config : gin 은 train.save_dir (스모크면 train.num_epochs) 만 달라야 함. train · validation 경로, SID 해시 같아야 함
  init   : 두 epoch0 checkpoint 의 파라미터가 비트 단위로 같아야 함. 학습 전 Validation 줄이 기준과 같아야 함
           (GPU 가 같으면 완전히 같음. 다른 GPU 면 소수점 끝자리만 다를 수 있어 차이를 숫자로 보여 줌)
  logs   : epoch 별 Validation Top-1 차이가 --tol (%) 이하면 '가까움'. cudnn 비결정성 때문에 완전히 같지 않을 수 있음
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

GIN_LINE = re.compile(r"^([A-Za-z_][\w.]*)\s*=\s*(.*?)\s*(#.*)?$")
METRIC = {
    "loss": re.compile(r"^(Train|Validation) Loss=([-\d.einf]+) \| Preference=([-\d.einf]+)"),
    "top1": re.compile(r"^(Train|Validation) Top-1 Accuracy=([-\d.]+)% \| Correct=([\d,]+)/([\d,]+)"),
    "score": re.compile(r"^(Train|Validation) Score \| Positive=([-\d.]+) \| Negative=([-\d.]+)"),
    "prob": re.compile(r"^(Train|Validation) Probability \| Positive=([-\d.]+) \| Negative=([-\d.]+)"),
}


def read_gin(p: Path) -> dict:
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        m = GIN_LINE.match(line.strip())
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def read_prov(p: Path) -> dict:
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition(" ")
            out.setdefault(k.strip(), v.strip())
    return out


def sid_sha(prov: dict) -> str | None:
    m = re.search(r"\(([0-9a-f]{12})\)\s*$", prov.get("sid", ""))
    return m.group(1) if m else None


def parse_log(p: Path) -> dict:
    """train.log → {"before": {...}, "epochs": {1: {...}, ...}}. 값은 여민 print_metrics 형식."""
    res = {"before": {}, "epochs": {}}
    cur = None
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line == "Before Training":
            cur = res["before"]
            continue
        m = re.match(r"^Epoch (\d+)/(\d+)$", line)
        if m:
            cur = res["epochs"].setdefault(int(m.group(1)), {})
            continue
        if cur is None:
            continue
        for kind, rx in METRIC.items():
            m = rx.match(line)
            if not m:
                continue
            sp = m.group(1).lower()[:5]          # train · valid
            if kind == "loss":
                cur[f"{sp}_loss"], cur[f"{sp}_pref"] = float(m.group(2)), float(m.group(3))
            elif kind == "top1":
                cur[f"{sp}_top1"] = float(m.group(2))
                cur[f"{sp}_correct"] = int(m.group(3).replace(",", ""))
                cur[f"{sp}_n"] = int(m.group(4).replace(",", ""))
            else:
                cur[f"{sp}_{kind}_pos"], cur[f"{sp}_{kind}_neg"] = float(m.group(2)), float(m.group(3))
        if line.startswith("✓ Best checkpoint updated"):
            cur["best"] = True
    return res


def best_epoch(log: dict) -> int | None:
    b = [e for e, v in log["epochs"].items() if v.get("best")]
    return max(b) if b else None


def save_json(path: Path | None, obj: dict) -> None:
    if path is None:
        return
    if path.exists():
        sys.exit(f"이미 있음 (덮어쓰지 않음): {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {path}")


# ---------------------------------------------------------------- config
def cmd_config(a) -> int:
    gb, gr = read_gin(a.base / "transformer.gin"), read_gin(a.run / "transformer.gin")
    allowed = {"train.save_dir"} | ({"train.num_epochs"} if a.allow_epochs else set())
    diff = sorted(k for k in set(gb) | set(gr) if gb.get(k) != gr.get(k))
    bad = [k for k in diff if k not in allowed]
    print(f"gin 다른 줄: {diff or '없음'}")
    for k in bad:
        print(f"   {k}: 기준 {gb.get(k)!r} · 소프트 {gr.get(k)!r}")
    pb, pr = read_prov(a.base / "provenance.txt"), read_prov(a.run / "provenance.txt")
    sb, sr = sid_sha(pb), sid_sha(pr)
    print(f"SID 해시: 기준 {sb} · 소프트 {sr}")
    files = {}
    start = pb.get("started_utc")
    t0 = datetime.strptime(start, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) if start else None
    late = []
    for k in ("train.train_path", "train.validation_path"):
        p = Path(gb.get(k, "").strip('"'))
        if p.exists():
            mt = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)
            files[k] = {"path": str(p), "mtime_utc": mt.isoformat(timespec="seconds")}
            if t0 and mt > t0:
                late.append(k)
            print(f"{k}: 수정 시각 {mt:%Y-%m-%d %H:%M} UTC (기준 학습 시작 {start or '?'})")
        else:
            files[k] = {"path": str(p), "mtime_utc": None}
            print(f"{k}: 파일 없음 {p}")
    ok = not bad and sb is not None and sb == sr and not late and all(v["mtime_utc"] for v in files.values())
    if late:
        print(f"주의: 기준 학습 시작 뒤에 바뀐 파일 {late}")
    res = {"ok": ok, "gin_diff": diff, "gin_bad": bad, "sid_sha_base": sb, "sid_sha_run": sr, "files": files,
           "changed_after_base_start": late}
    print("CONFIG_SAME" if ok else "CONFIG_DIFFERENT")
    save_json(a.out, res)
    return 0 if ok else 1


# ---------------------------------------------------------------- init
def cmd_init(a) -> int:
    import torch
    ck = {}
    for name, d in (("여민", a.ym_out), ("소프트", a.soft_out)):
        c = torch.load(d / "checkpoint_final.pt", map_location="cpu", weights_only=False)
        if int(c["epoch"]) != 0:
            sys.exit(f"{d}: epoch {c['epoch']} (epoch 0 번 학습 결과가 아님)")
        ck[name] = c["model_state_dict"]
    A, B = ck["여민"], ck["소프트"]
    same_keys = set(A) == set(B)
    diff = [k for k in A if k in B and not torch.equal(A[k], B[k])]
    init_same = same_keys and not diff
    print(f"초기 가중치 (파라미터 {len(A)}개): {'완전히 같음' if init_same else f'다름 {diff[:5]}'}")

    logs = {"여민": parse_log(a.ym_out / "train.log"), "소프트": parse_log(a.soft_out / "train.log"),
            "기준": parse_log(a.base / "train.log")}
    keys = ["valid_loss", "valid_pref", "valid_top1", "valid_correct", "valid_n",
            "valid_score_pos", "valid_score_neg", "valid_prob_pos", "valid_prob_neg"]
    rows, ok_log, max_abs = {}, True, 0.0
    print("학습 전 Validation (여민 epoch0 · 소프트 epoch0 · 기준 학습 로그)")
    for k in keys:
        v = [logs[n]["before"].get(k) for n in ("여민", "소프트", "기준")]
        if any(x is None for x in v):
            sys.exit(f"train.log 에서 학습 전 {k} 를 못 읽음: {v}")
        rows[k] = v
        same = v[0] == v[1] == v[2]
        ok_log &= v[0] == v[1]                     # 같은 기계 · 같은 코드 경로 → 완전히 같아야 함
        d = max(abs(v[0] - v[2]), abs(v[1] - v[2]))
        if k != "valid_correct" and k != "valid_n":
            max_abs = max(max_abs, d)
        print(f"   {k:18s} {v[0]!s:>14} {v[1]!s:>14} {v[2]!s:>14}  {'같음' if same else f'기준과 차이 {d:.3g}'}")
    base_exact = all(r[0] == r[2] for r in rows.values())
    base_close = rows["valid_correct"][0] == rows["valid_correct"][2] and rows["valid_n"][0] == rows["valid_n"][2] \
        and max_abs <= a.atol
    ok = init_same and ok_log and base_close
    verdict = ("INIT_SAME_AS_BASE" if base_exact else "INIT_CLOSE_TO_BASE") if ok else "INIT_DIFFERENT"
    print(f"기준 로그와: {'완전히 같음' if base_exact else f'최대 차이 {max_abs:.3g} (허용 {a.atol})'}")
    print(verdict)
    save_json(a.out, {"ok": ok, "verdict": verdict, "init_weights_same": init_same, "param_diff": diff,
                      "before_training": {k: dict(zip(("yeomin_ep0", "soft_ep0", "base_log"), v)) for k, v in rows.items()},
                      "max_abs_diff_vs_base": max_abs})
    return 0 if ok else 1


# ---------------------------------------------------------------- logs
def cmd_logs(a) -> int:
    lb, lr = parse_log(a.base / "train.log"), parse_log(a.run / "train.log")
    if not lb["epochs"] or not lr["epochs"]:
        sys.exit("train.log 에서 epoch 를 못 읽음")
    eps = sorted(set(lb["epochs"]) & set(lr["epochs"]))
    print(f"{'epoch':>5} | {'기준 val Top-1':>13} {'소프트':>9} {'차이':>7} | {'기준 train pref':>15} {'소프트':>9} | "
          f"{'기준 val pref':>13} {'소프트':>9}")
    table, max_d = [], 0.0
    bb = lb["before"].get("valid_top1"), lr["before"].get("valid_top1")
    print(f"{'전':>5} | {bb[0]!s:>13} {bb[1]!s:>9}")
    for e in eps:
        b, r = lb["epochs"][e], lr["epochs"][e]
        d = r["valid_top1"] - b["valid_top1"]
        max_d = max(max_d, abs(d))
        table.append({"epoch": e, **{f"base_{k}": b.get(k) for k in ("valid_top1", "train_top1", "train_pref", "valid_pref")},
                      **{f"run_{k}": r.get(k) for k in ("valid_top1", "train_top1", "train_pref", "valid_pref")}})
        print(f"{e:>5} | {b['valid_top1']:>12.4f}% {r['valid_top1']:>8.4f}% {d:>+6.2f}% | {b['train_pref']:>15.6f} "
              f"{r['train_pref']:>9.6f} | {b['valid_pref']:>13.6f} {r['valid_pref']:>9.6f}")
    only = sorted(set(lb["epochs"]) ^ set(lr["epochs"]))
    be_b, be_r = best_epoch(lb), best_epoch(lr)
    top_b = lb["epochs"][be_b]["valid_top1"] if be_b else None
    top_r = lr["epochs"][be_r]["valid_top1"] if be_r else None
    exact = all(lb["epochs"][e] == lr["epochs"][e] for e in eps) and not only
    close = max_d <= a.tol
    print(f"best epoch: 기준 {be_b} ({top_b}%) · 소프트 {be_r} ({top_r}%)")
    if only:
        print(f"한쪽에만 있는 epoch: {only} (조기 종료 시점이 다름)")
    verdict = "LOGS_IDENTICAL" if exact else ("LOGS_CLOSE" if close else "LOGS_DIFFERENT")
    print(f"epoch 별 Validation Top-1 최대 차이 {max_d:.4f}% (허용 {a.tol}%) → {verdict}")
    save_json(a.out, {"verdict": verdict, "max_abs_val_top1_diff": max_d, "tol": a.tol, "best_epoch_base": be_b,
                      "best_epoch_run": be_r, "best_top1_base": top_b, "best_top1_run": top_r,
                      "epochs_only_in_one": only, "table": table})
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config")
    c.add_argument("--base", type=Path, required=True)
    c.add_argument("--run", type=Path, required=True)
    c.add_argument("--allow-epochs", action="store_true", help="스모크: train.num_epochs 차이도 허용")
    c.add_argument("--out", type=Path)
    i = sub.add_parser("init")
    i.add_argument("--ym-out", type=Path, required=True)
    i.add_argument("--soft-out", type=Path, required=True)
    i.add_argument("--base", type=Path, required=True)
    i.add_argument("--atol", type=float, default=1e-3, help="기준 로그와의 허용 차이 (다른 GPU 일 때 끝자리)")
    i.add_argument("--out", type=Path)
    g = sub.add_parser("logs")
    g.add_argument("--base", type=Path, required=True)
    g.add_argument("--run", type=Path, required=True)
    g.add_argument("--tol", type=float, default=0.3, help="Validation Top-1 허용 차이 (%)")
    g.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    return {"config": cmd_config, "init": cmd_init, "logs": cmd_logs}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
