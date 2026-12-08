#!/usr/bin/env bash
# 사건 기준(개체 유사도) 실험: 사건 기준만 바꾸고 나머지는 지금 결과와 같게 돌려 비교한다.
#   C2 α 0.5 · γ 1 · 128개, RQ-VAE seed 42, Transformer 지금 설정(lr 5e-5, dropout 0) seed 42 · 123 · 2026 → Test 3번.
# 비교할 설정이 하나뿐이라 고르는 단계가 없다 → Validation 3개를 다 돌린 뒤 Test 를 바로 돌린다.
# 지금 결과(c2_fixed_v1)는 읽지도 고치지도 않는다. 새 결과는 TH_ROOT, data/output/rqvae/c2th*, <PRE>/experiments/c2th* 에만 쓴다.
#
#   cd ~/minji/SID_Project
#   TH=0.1 nohup bash experiments/c2_fixed_tune_v1/run_threshold.sh > ~/minji/c2th.log 2>&1 &
#
# 중간에 멈춰도 다시 실행하면 끝난 단계는 건너뛴다.
# 환경변수: TH(기본 0.1) · INPUT_DIR · RAW_DIR · PRE_DIR · TH_ROOT(기본 data/output/c2_th<TH>) · RQ_BASE · LOG_DIR · PYTHON
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CENTER="$(cd "${CENTER_DIR:-$HERE/../c2_fixed_center_v1}" && pwd)"   # CENTER_DIR 은 흐름 시험용
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
TH="${TH:-0.1}"
TAGTH="th$(echo "$TH" | sed 's/\./p/')"                               # 0.1 → th0p1
INPUT="$(realpath -m "${INPUT_DIR:-$REPO_ROOT/data/output/fixedcluster_v1/exports/rqvae_inputs}")"
RAW="$(realpath -m "${RAW_DIR:-$REPO_ROOT/data/raw}")"
PRE="$(realpath -m "${PRE_DIR:-$REPO_ROOT/data/output/fixedcluster_v1}")"
ROOT="$(realpath -m "${TH_ROOT:-$REPO_ROOT/data/output/c2_$TAGTH}")"
RQ_BASE="$(realpath -m "${RQ_BASE:-$REPO_ROOT/data/output/rqvae}")"
LOGS="$(realpath -m "${LOG_DIR:-$HOME/minji/c2${TAGTH}_logs}")"
PYTHON="${PYTHON:-python}"
export PYTHON
V="a0p5_g1"
RQ="$RQ_BASE/c2${TAGTH}_${V}_lu0.05_m0.5_s42"
EXP="c2${TAGTH}_${V}_s42"
mkdir -p "$LOGS"
say() { echo "[$(date -u +%m-%d\ %H:%M) UTC] $*"; }
die() { say "멈춤: $*"; exit 1; }
ok_json() { [[ -f "$1" ]] && "$PYTHON" -c "import json,sys; sys.exit(0 if json.load(open('$1'))['ok'] else 1)" 2>/dev/null; }

say "사건 기준 $TH · 결과 $ROOT · 로그 $LOGS"

# ---------------------------------------------------------------- 1. 사건 · C2 · 새 기사 C2
if [[ -f "$ROOT/shared/new_events_summary.json" ]]; then say "C2 이미 있음 (건너뜀)"; else
    if [[ ! -d "$ROOT" ]]; then
        say "사건 · C2 만들기 (기준 $TH, α 0.5, γ 1, 128개)"
        "$PYTHON" "$CENTER/build_c2.py" --input-dir "$INPUT" --raw-dir "$RAW" --out-root "$ROOT" \
            --alphas 0.5 --gammas 1 --k-total 128 --threshold "$TH" > "$LOGS/build.log" 2>&1 || die "build_c2 실패 ($LOGS/build.log)"
    fi
    say "새 기사 사건 · C2"
    "$PYTHON" "$CENTER/assign_new_articles.py" --input-dir "$INPUT" --c2-root "$ROOT" \
        > "$LOGS/assign.log" 2>&1 || die "assign_new_articles 실패 ($LOGS/assign.log)"
fi
"$PYTHON" - "$ROOT" "$TH" <<'EOF'
import json, sys
from pathlib import Path
r, th = Path(sys.argv[1]), float(sys.argv[2])
e = json.loads((r / "shared/events_summary.json").read_text())
n = json.loads((r / "shared/new_events_summary.json").read_text())
assert float(e["rule"]["threshold"]) == th and float(n["rule"]["threshold"]) == th, "사건 기준이 다릅니다"
h = n["how"]
print(f"   Train 기사 {e['train_articles']:,} → 사건 {e['events']:,} (1개짜리 {e['singleton_events']:,}, 가장 큰 사건 {e['max_event_articles']}개)")
print(f"   새 기사 {n['new_articles']:,} → 새 사건 {h.get('new_event_first', 0):,} ({h.get('new_event_first', 0) / n['new_articles']:.1%}) · "
      f"Train 사건에 붙음 {h.get('train_event', 0):,} · 새 사건에 붙음 {h.get('new_event_joined', 0):,}")
EOF

# ---------------------------------------------------------------- 2. RQ-VAE → SID → 후보
if ok_json "$RQ/c2fixed_check.json"; then say "RQ-VAE 이미 끝남"; else
    say "RQ-VAE"
    C2_ROOT="$ROOT" C2_VARIANT="$V" SEED=42 OUT_DIR="$RQ" bash "$CENTER/run_c2fixed_rqvae.sh" \
        > "$LOGS/rq.log" 2>&1 || die "RQ-VAE 실패 ($LOGS/rq.log)"
fi
if grep -qs ALL_GEN_SID_TESTS_PASSED "$ROOT/sid/${V}_s42/test_gen_sid.txt"; then say "SID 이미 끝남"; else
    say "SID"
    C2_ROOT="$ROOT" C2_VARIANT="$V" SEED=42 RQ_DIR="$RQ" bash "$CENTER/run_c2fixed_sid.sh" \
        > "$LOGS/sid.log" 2>&1 || die "SID 실패 ($LOGS/sid.log)"
fi
if grep -qs CANDIDATES_CHECK_PASSED "$PRE/experiments/$EXP/compare_candidates.txt"; then say "후보 이미 끝남"; else
    say "후보"
    C2_ROOT="$ROOT" C2_VARIANT="$V" SEED=42 EXP="$EXP" bash "$CENTER/run_c2fixed_candidates.sh" \
        > "$LOGS/cand.log" 2>&1 || die "후보 실패 ($LOGS/cand.log)"
fi

# ---------------------------------------------------------------- 3. Transformer seed 3개 → Test 3번
CHOICE="$ROOT/transformer/final_choice.txt"
for s in 42 123 2026; do
    out="$ROOT/transformer/${V}_seed$s"
    if [[ -f "$out/val_summary.json" ]]; then say "Transformer seed $s 이미 끝남"; continue; fi
    say "Transformer seed $s"
    PHASE=select C2_ROOT="$ROOT" C2_VARIANT="$V" EXP="$EXP" SEED="$s" bash "$CENTER/run_c2fixed_transformer.sh" \
        > "$LOGS/tf_s$s.log" 2>&1 || die "Transformer seed $s 실패 ($LOGS/tf_s$s.log)"
    say "  $(grep 'Validation 앞 절반' "$LOGS/tf_s$s.log" | sed 's/^ *//')"
done
[[ -f "$CHOICE" ]] || echo "$V" > "$CHOICE"     # 고를 것이 없는 실험: 이 설정 하나로 Test
for s in 42 123 2026; do
    out="$ROOT/transformer/${V}_seed$s"
    if [[ -f "$out/test_metrics.json" ]]; then say "Test seed $s 이미 끝남"; continue; fi
    say "Test seed $s"
    PHASE=test C2_ROOT="$ROOT" C2_VARIANT="$V" EXP="$EXP" SEED="$s" bash "$CENTER/run_c2fixed_transformer.sh" \
        > "$LOGS/test_s$s.log" 2>&1 || die "Test seed $s 실패 ($LOGS/test_s$s.log)"
done

# ---------------------------------------------------------------- 4. 요약 (지금 결과와 비교)
"$PYTHON" - "$ROOT" "$V" "$TH" <<'EOF' | tee "$LOGS/summary.txt"
import json, sys
from pathlib import Path
import numpy as np
r, v, th = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
rows = []
for s in (42, 123, 2026):
    d = r / "transformer" / f"{v}_seed{s}"
    va = json.loads((d / "val_summary.json").read_text())["validation_top1"]
    te = json.loads((d / "test_metrics.json").read_text())
    rows.append((va, te["top1_accuracy"], te["auc"], te["mrr"], te["ndcg@5"]))
    print(f"  seed {s:<5} Validation {va:.4%} · test Top-1 {te['top1_accuracy']:.4%} · AUC {te['auc']:.4f} · MRR {te['mrr']:.4f} · nDCG@5 {te['ndcg@5']:.4f}")
a = np.array(rows)
m, sd = a.mean(0), a.std(0, ddof=1)
print(f"사건 기준 {th}: Validation {m[0]:.2%} ± {sd[0]:.2%} · test Top-1 {m[1]:.2%} ± {sd[1]:.2%} · AUC {m[2]:.4f} · MRR {m[3]:.4f} · nDCG@5 {m[4]:.4f}")
print(f"비교 (사건 기준 0.3, 같은 설정): Validation 27.94% ± 0.45 · test Top-1 28.87% ± 0.20 · AUC 0.6022 · MRR 0.5353 · nDCG@5 0.6502"
      f"  → test 차이 {m[1] * 100 - 28.87:+.2f}%p")
EOF
say "TH_ALL_DONE"
