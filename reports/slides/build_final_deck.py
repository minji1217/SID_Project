"""EB-NeRD v2 최종 결과 — 랏코 16:9 덱 (31장). 지난 랩미팅(11/26) 이후 실험을 돌린 순서대로.

원본: reports/v2_최종결과_정리.html (reports/analysis/build_final_results_doc.py), 11/26 랩미팅 보고자료.
실행: python reports/slides/build_final_deck.py  →  reports/slides/v2_최종결과.pptx
필요: python-pptx, Pillow, Pretendard OTF (~/.fonts/pretendard)
"""
from __future__ import annotations

import sys
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rakko import MARGIN, WARNINGS, Deck, arrow, check, chip, dot, hline, rect, table, text, text_width

OUT = Path(__file__).resolve().parent / "v2_최종결과.pptx"
TOTAL = 31
FOOT = "EB-NeRD small · test Top-1 = seed 42 · 123 · 2026 평균 · 문서 v2_최종결과_정리.html"
CH = {"00": "지난 랩미팅 (11/26)", "01": "1단계 · 인기도 창 12시간", "02": "2단계 · SID · 사건인기 · 매칭",
      "03": "3단계 · 공개 TIGER", "04": "4단계 · 매칭 넓히기", "05": "5단계 · 개선 시도",
      "06": "6단계 · 오리지널 NRMS", "07": "7단계 · 레벨 가중치", "08": "8단계 · 매칭 다시 보기", "09": "정리"}
COL = {"V1": "stone", "H": "brand-blue", "R": "brand-purple", "val": "brand-cyan", "test": "brand-blue",
       "base": "stone", "ours": "brand-blue", "other": "stone", "24h": "hairline", "12hH": "brand-blue",
       "12hR": "brand-purple", "past": "brand-cyan", "now": "brand-blue", "NRMS": "stone",
       "neg": "error", "R-ours": "brand-purple", "valR": "k-purple-line", "testR": "brand-purple", "cat": "k-amber-line"}

# ── 숫자 (test Top-1 %, seed 42 / 123 / 2026) ─────────────────
SEEDS = {
    "A": {"H": [44.77, 44.60, 44.98], "R": [44.91, 44.86, 44.80]},
    "C": {"H": [45.45, 45.33, 45.69], "R": [45.50, 45.44, 45.46]},
    "G0": {"H": [45.37, 45.36, 45.47], "R": [45.45, 45.54, 45.64]},
    "G": {"H": [45.76, 45.60, 45.76], "R": [45.61, 45.96, 45.96]},
    "E": {"H": [45.45, 45.40, 45.68], "R": [45.55, 45.41, 45.49]},
    "HALL": {"H": [45.23, 45.12, 45.41], "R": [45.04, 45.29, 45.26]},   # +매칭, 전체 history (12h)
    "F4": {"H": [45.35, 45.30, 45.68], "R": [45.48, 45.41, 45.38]},
    "TIGER": {"H": [20.09, 20.09, 20.39], "R": [21.13, 20.41, 20.35], "V1": [20.89, 20.21, 20.17]},
    "NRMS": {"H": [24.94, 25.30, 24.94]},
    "B1": {"H": [44.77, 44.60, 44.98], "R": [44.93, 44.81, 44.80]},   # +SID + 사건인기(자기 클릭 뺀 것), 12h
    "T": {"H": [27.51, 27.81, 27.70], "R": [27.67, 27.17, 27.69], "V1": [26.16, 26.79, 26.76]},
    # 8단계 (category_final.py): 카테고리 비율 = history 50개 중 후보와 c1 이 같은 비율 (시간 가중)
    "PC": {"H": [45.50, 45.50, 45.50], "R": [45.53, 45.53, 45.53]},   # 인기·나이 + 카테고리 (SID 없음, seed 무관)
    "K": {"H": [45.80, 45.81, 45.83], "R": [46.04, 46.05, 45.98]},    # +SID + 카테고리 (매칭 대신)
    "GK": {"H": [45.88, 45.89, 45.94], "R": [46.13, 46.37, 46.32]},   # 최종 = 레벨 + 카테고리
}
M = {k: {r: mean(v) for r, v in dd.items()} for k, dd in SEEDS.items()}
POPAGE = {"H": 43.88, "R": 43.91}        # 인기 + 나이만 (12시간 창)
POPAGE24 = {"H": 43.38, "R": 43.42}      # 인기 + 나이만 (24시간 창)
NRMS_PA = 44.01                          # NRMS + 인기 + 나이 (H 행)
A24 = {"H": 44.24, "R": 44.22}           # 24시간 창
B24 = {"H": 44.24, "R": 44.09}           # A + 아이디어 1 (24시간 창)
C24 = {"H": 44.93, "R": 44.76}           # A + 아이디어 2 (24시간 창)
# 지난 랩미팅 (11/26) 숫자
PAST_POP = {"V1": 42.94, "H": 42.93, "R": 42.97}      # 인기만 (24h)
PAST_FUSED = {"V1": 43.66, "H": 44.24, "R": 44.22}    # 결합 + 나이 (24h)
PAST_TIGER = {"V1": 16.69, "H": 17.30, "R": 17.77}    # 공개 TIGER, 공개 설정, seed 42
AGE_ONLY = {"V1": 18.61, "H": 18.59, "R": 18.57}      # 나이만: 가장 최근에 발행된 후보 (모델 · 인기 없음)
TIGER_AUC = {"H": 0.509, "R": 0.518, "V1": 0.511}
OTHER = {"T": {"H": (0.5845, 0.5233, 0.6409), "R": (0.5850, 0.5228, 0.6405)},
         "A": {"H": (0.7433, 0.6621, 0.7469), "R": (0.7445, 0.6629, 0.7475)},
         "C": {"H": (0.7473, 0.6667, 0.7503), "R": (0.7485, 0.6671, 0.7507)},
         "G": {"H": (0.7494, 0.6684, 0.7517), "R": (0.7502, 0.6694, 0.7524)},
         "PC": {"H": (0.7476, None, None), "R": (0.7478, None, None)},      # 8단계는 AUC만 옮겨 적음
         "GK": {"H": (0.7502, None, None), "R": (0.7523, None, None)}}
NRMS_GRID = {"5e-5": [24.09, 24.28, 24.32], "1e-4": [25.06, 25.06, 25.44], "2e-4": [25.69, 25.89, 25.72]}
WIN = [0.5, 1, 2, 3, 6, 12, 24, 48, 72]
WIN_VAL = [38.84, 40.07, 41.47, 42.43, 43.77, 44.29, 43.58, 42.28, 42.07]
WIN_TEST = [39.44, 40.77, 42.26, 43.12, 44.12, 44.78, 44.24, 43.36, 43.35]
WIN_VAL_R = [38.88, 40.05, 41.46, 42.52, 43.90, 44.41, 43.73, 42.47, 42.26]
WIN_TEST_R = [39.68, 40.98, 42.35, 43.21, 44.04, 44.86, 44.23, 43.09, 43.09]
STEP = {r: [M["A"][r] - POPAGE[r], M["C"][r] - M["A"][r], M["G"][r] - M["C"][r]] for r in ("H", "R")}
SID_GAIN = {r: M["G"][r] - POPAGE[r] for r in ("H", "R")}         # 예전: 인기·나이 위 SID 전부 (카테고리 포함)
# 8단계 몫 (%p, category_final.py · matching_nu_split.py 출력 그대로 — 반올림 값끼리 빼면 0.01 다를 수 있음)
CATG = {"H": 1.62, "R": 1.62}           # 인기·나이 + 카테고리 (SID 없음) − 인기·나이
SIDC = {"H": 0.40, "R": 0.75}           # 최종(카테고리) − 인기·나이 + 카테고리   (validation 0.63 · 0.87)
SIDK = {"H": 0.31, "R": 0.50}           # +카테고리 − 인기·나이 + 카테고리         (validation 0.29 · 0.46)
SID_NOCAT = {"H": 0.90, "R": 0.95}      # +SID − 인기·나이                           (validation 0.98 · 1.10)
MSPLIT = {"test": {"H": (0.02, 0.68), "R": (0.09, 0.52)}, "validation": {"H": (0.09, 0.77), "R": (0.12, 0.54)}}  # 매칭: 사건 몫, c1 몫
HR = M["GK"]["R"] - M["GK"]["H"]

d = Deck(TOTAL, FOOT)


# ── 그리기 도우미 ──────────────────────────────────────────────
def sub(s, name, x, y, w, t, color="brand-blue-deep", size=26):
    return text(s, name, x, y, w, 40, t, "card-title", color, size=size, one_line=True)


def bullets(s, name, x, y, w, h, items, style="body", gap=14):
    return text(s, name, x, y, w, h, items, style, "charcoal", bullets=True, gap=gap)


def legend(s, name, x, y, items, size=20):
    """items: [(색 키, 라벨)]"""
    for i, (k, lab) in enumerate(items):
        rect(s, f"{name} swatch {i}", x, y + 6, 18, 18, fill=COL[k], radius=4)
        text(s, f"{name} label {i}", x + 26, y, 600, 30, lab, "caption", "charcoal", size=size, weight=600,
             anchor="m", lh=1.0)
        x += 26 + text_width(lab, size, 600) + 36


def vbars(s, name, x, y, w, h, cats, series, ymax, ticks, ymin=0, ref=None, ref_label="", fmt="{:.2f}",
          bw_max=72, cat_size=20, cat_h=40, val_size=18):
    """세로 묶음 막대. series: [(색 키, 값 목록)], 값이 None이면 막대 없음. ymin > 0 이면 축을 자른다."""
    L = 52
    R = 120 if ref is not None else 0
    px, pw, ph = x + L, w - L - R, h - cat_h
    base = y + ph
    Y = lambda v: base - (v - ymin) / (ymax - ymin) * ph
    for t in ticks:
        hline(s, f"{name} grid {t}", px, Y(t), pw, color="hairline-soft")
        text(s, f"{name} tick {t}", x, Y(t) - 14, L - 10, 28, f"{t:g}", "footer", "muted", align="r")
    if ref is not None:
        rect(s, f"{name} ref line", px, Y(ref) - 1, pw + 8, 2, fill="steel")
        text(s, f"{name} ref label", px + pw + 14, Y(ref) - 16, R - 14, 32, ref_label, "footer", "steel",
             anchor="m", lh=1.0)
    ng, ns = len(cats), len(series)
    gw = pw / ng
    bw = min(bw_max, (gw - 36) / ns - 6)
    for gi, c in enumerate(cats):
        present = [(n, vals[gi]) for n, vals in series if vals[gi] is not None]
        gx = px + gi * gw + (gw - len(present) * (bw + 6) + 6) / 2
        for si, (n, v) in enumerate(present):
            bx = gx + si * (bw + 6)
            rect(s, f"{name} bar {gi} {n}", bx, Y(v), bw, base - Y(v), fill=COL[n],
                 line="stone" if COL[n] == "hairline" else None)
            text(s, f"{name} value {gi} {n}", bx - 30, Y(v) - 30, bw + 60, 28, fmt.format(v), "footer", "ink",
                 align="c", weight=600, size=val_size, one_line=True)
        text(s, f"{name} category {gi}", px + gi * gw, base + 8, gw, cat_h - 8, c.split("\n"), "caption", "charcoal",
             align="c", size=cat_size, weight=600, lh=1.25)
    hline(s, f"{name} axis", px, base, pw, color="steel", width_px=2)
    if ymin > 0:
        text(s, f"{name} cut note", px, y - 34, pw, 28, f"세로축은 {ymin:g}%부터", "footer", "muted", align="r")


def hbars(s, name, x, y, w, rows, xmax, row_h=60, label_w=560, val_w=150, bar_h=30, fmt="{:.2f}%"):
    """가로 막대. rows: (라벨, 값, 색 키, 굵게 여부) 또는 ('—', 소제목)."""
    bx, bwmax = x + label_w, w - label_w - val_w
    yy = y
    for i, r in enumerate(rows):
        if r[0] == "—":
            text(s, f"{name} group {i}", x, yy + 8, w, 32, r[1], "caption", "steel", weight=700, one_line=True)
            hline(s, f"{name} group rule {i}", x, yy + row_h - 6, w, color="hairline-soft")
            yy += row_h
            continue
        lab, v, col, strong = r
        text(s, f"{name} label {i}", x, yy, label_w - 24, row_h, lab, "body", "ink" if strong else "charcoal",
             anchor="m", weight=700 if strong else 400, size=22, one_line=True)
        bw = v / xmax * bwmax
        rect(s, f"{name} bar {i}", bx, yy + (row_h - bar_h) / 2, bw, bar_h, fill=COL[col], radius=4)
        text(s, f"{name} value {i}", bx + bw + 12, yy, val_w, row_h, fmt.format(v), "body",
             "ink", anchor="m", weight=700 if strong else 500, size=22, one_line=True)
        yy += row_h
    rect(s, f"{name} axis", bx - 1, y, 2, yy - y, fill="steel")
    return yy


def dbars(s, name, x, y, w, rows, lim, row_h=64, label_w=520, band=None, ticks=()):
    """0을 가운데 둔 변화량 막대. rows: (라벨, H 값, R 값, 강조). band = ±표준오차 띠."""
    px, pw = x + label_w, w - label_w
    X = lambda v: px + (v + lim) / (2 * lim) * pw
    top, bot = y, y + row_h * len(rows)
    if band:
        rect(s, f"{name} band", X(-band), top, X(band) - X(-band), bot - top, fill="surface")
        text(s, f"{name} band label", X(-band) - 80, bot + 40, X(band) - X(-band) + 160, 28,
             f"회색 띠 = ±{band:.2f}%p (Top-1 표준오차)", "footer", "steel", align="c", one_line=True)
    for t in ticks:
        text(s, f"{name} tick {t}", X(t) - 40, bot + 6, 80, 28, f"{t:+g}" if t else "0", "footer", "muted",
             align="c")
    for i, (lab, h, r, strong) in enumerate(rows):
        yy = y + i * row_h
        text(s, f"{name} label {i}", x, yy, label_w - 24, row_h, lab, "body", "ink" if strong else "charcoal",
             anchor="m", size=22, weight=700 if strong else 400, one_line=True)
        for k, (v, col) in enumerate([(h, "H"), (r, "R")]):
            by = yy + 12 + k * 22
            x0, x1 = sorted([X(0), X(v)])
            rect(s, f"{name} bar {i} {col}", x0, by, max(x1 - x0, 3), 18, fill=COL[col], radius=3)
            tx = X(v) + 10 if v >= 0 else X(v) - 110
            text(s, f"{name} value {i} {col}", tx, by - 6, 100, 30, f"{v:+.2f}", "footer", "ink",
                 align="l" if v >= 0 else "r", weight=600, one_line=True)
        hline(s, f"{name} row rule {i}", x, yy + row_h, w, color="hairline-soft")
    rect(s, f"{name} zero", X(0) - 1, top, 2, bot - top, fill="steel")
    return bot


def dotplot(s, name, x, y, w, rows, xmin, xmax, ticks, row_h=70, label_w=260):
    """seed별 점 + 평균. rows: (라벨, seed 값 목록, 색 키)."""
    px, pw = x + label_w, w - label_w - 20
    X = lambda v: px + (v - xmin) / (xmax - xmin) * pw
    bot = y + row_h * len(rows)
    for t in ticks:
        rect(s, f"{name} grid {t}", X(t), y, 1, bot - y, fill="hairline-soft")
        text(s, f"{name} tick {t}", X(t) - 40, bot + 8, 80, 28, f"{t:g}", "footer", "muted", align="c")
    for i, (lab, vals, col) in enumerate(rows):
        cy = y + i * row_h + row_h / 2
        text(s, f"{name} label {i}", x, cy - 20, label_w - 20, 40, lab, "body", "ink", anchor="m", size=22,
             weight=600, one_line=True)
        hline(s, f"{name} rule {i}", px, cy, pw, color="hairline-soft")
        for j, v in enumerate(vals):
            dot(s, f"{name} seed {i} {j}", X(v), cy, 9, fill="canvas", line=COL[col], line_w=2.5)
        m = mean(vals)
        dot(s, f"{name} mean {i}", X(m), cy, 12, fill=COL[col], line=COL[col])
        text(s, f"{name} mean label {i}", X(m) - 60, cy - 46, 120, 28, f"{m:.2f}", "footer", "ink", align="c",
             weight=700, one_line=True)
    return bot


def hbars2(s, name, x, y, w, rows, xmax, row_h=60, label_w=560, val_w=150, bar_h=20, fmt="{:.2f}%"):
    """H · R 두 줄 가로 막대. rows: (라벨, H 값, R 값, 굵게) 또는 ('—', 소제목). 값이 None 이면 '—'."""
    bx, bwmax = x + label_w, w - label_w - val_w
    yy = y
    for i, r in enumerate(rows):
        if r[0] == "—":
            text(s, f"{name} group {i}", x, yy + 8, w, 32, r[1], "caption", "steel", weight=700, one_line=True)
            hline(s, f"{name} group rule {i}", x, yy + row_h - 6, w, color="hairline-soft")
            yy += row_h
            continue
        lab, vh, vr, strong = r
        text(s, f"{name} label {i}", x, yy, label_w - 24, row_h, lab, "body", "ink" if strong else "charcoal",
             anchor="m", weight=700 if strong else 400, size=22, one_line=True)
        top = yy + (row_h - 2 * bar_h - 4) / 2
        if vr is None:   # SID를 안 쓰는 모델 (NRMS): 회색 막대 하나
            bw = vh / xmax * bwmax
            rect(s, f"{name} bar {i}", bx, top + bar_h / 2, bw, bar_h + 4, fill="stone", radius=3)
            text(s, f"{name} value {i}", bx + bw + 10, top + bar_h / 2 - 3, val_w, bar_h + 10, fmt.format(vh), "footer",
                 "ink", anchor="m", weight=700 if strong else 500, one_line=True)
            yy += row_h
            continue
        for k, (v, col) in enumerate([(vh, "H"), (vr, "R")]):
            by = top + k * (bar_h + 4)
            bw = v / xmax * bwmax
            rect(s, f"{name} bar {i} {col}", bx, by, bw, bar_h, fill=COL[col], radius=3)
            text(s, f"{name} value {i} {col}", bx + bw + 10, by - 5, val_w, bar_h + 10, fmt.format(v), "footer",
                 "ink", anchor="m", weight=700 if strong else 500, one_line=True)
        yy += row_h
    rect(s, f"{name} axis", bx - 1, y, 2, yy - y, fill="steel")
    return yy


def waterfall(s, name, x, y, w, h, steps, ymin, ymax, ticks, color):
    """steps: [(라벨, 값)] — 첫째 = 출발(회색), 가운데 = 더한 몫, 마지막 = 합계."""
    L = 60
    px, pw, ph = x + L, w - L, h - 70
    base = y + ph
    Y = lambda v: base - (v - ymin) / (ymax - ymin) * ph
    for t in ticks:
        hline(s, f"{name} grid {t}", px, Y(t), pw, color="hairline-soft")
        text(s, f"{name} tick {t}", x, Y(t) - 14, L - 10, 28, f"{t:g}", "footer", "muted", align="r")
    n = len(steps)
    gw = pw / n
    bw = min(110, gw - 40)
    cum = 0.0
    prev_top = None
    for i, (lab, v) in enumerate(steps):
        bx = px + i * gw + (gw - bw) / 2
        if i == 0:
            lo, hi, fill, lbl = ymin, v, "stone", f"{v:.2f}"
            cum = v
        elif i == n - 1:
            lo, hi, fill, lbl = ymin, v, color, f"{v:.2f}"
        else:
            lo, hi, fill, lbl = cum, cum + v, "brand-cyan" if color == "brand-blue" else "brand-lavender", f"+{v:.2f}"
            cum += v
        rect(s, f"{name} bar {i}", bx, Y(hi), bw, Y(lo) - Y(hi), fill=fill,
             line=None if i in (0, n - 1) else color, line_w=1.5)
        text(s, f"{name} value {i}", bx - 40, Y(hi) - 34, bw + 80, 30, lbl, "caption", "ink", align="c",
             weight=700 if i in (0, n - 1) else 600, one_line=True)
        if prev_top is not None:
            hline(s, f"{name} link {i}", prev_top[0], Y(prev_top[1]) - 1, bx - prev_top[0], color="steel")
        prev_top = (bx + bw, hi)
        text(s, f"{name} category {i}", px + i * gw - 6, base + 10, gw + 12, 60, lab.split("\n"), "footer", "charcoal",
             align="c", weight=600, lh=1.25)
    hline(s, f"{name} axis", px, base, pw, color="steel", width_px=2)


def lines(s, name, x, y, w, h, xs, series, ymin, ymax, ticks, hi=None, xlabel="", label_dy=None):
    """같은 간격 x 범주 꺾은선 여러 개. series: [(색 키, 값)]. hi = 강조 x 인덱스."""
    L, B = 56, 64
    px, pw, ph = x + L, w - L - 12, h - B
    X = lambda i: px + i / (len(xs) - 1) * pw
    Y = lambda v: y + ph - (v - ymin) / (ymax - ymin) * ph
    for t in ticks:
        hline(s, f"{name} grid {t}", px, Y(t), pw, color="hairline-soft")
        text(s, f"{name} tick {t}", x, Y(t) - 14, L - 10, 28, f"{t:g}", "footer", "muted", align="r")
    if hi is not None:
        rect(s, f"{name} highlight band", X(hi) - 26, y, 52, ph, fill="brand-blue-200")
    for i, lab in enumerate(xs):
        text(s, f"{name} x {lab}", X(i) - 32, y + ph + 8, 64, 28, f"{lab:g}", "footer",
             "ink" if i == hi else "steel", align="c", weight=700 if i == hi else 400)
    text(s, f"{name} x label", px, y + ph + 34, pw, 28, xlabel, "footer", "steel", align="c")
    for k, (col, ys) in enumerate(series):
        arrow(s, f"{name} line {k}", [(X(i), Y(v)) for i, v in enumerate(ys)], color=COL[col], width_pt=2.5,
              head=False)
        for i, v in enumerate(ys):
            big = i == hi
            dot(s, f"{name} point {k} {i}", X(i), Y(v), 9 if big else 5, fill=COL[col] if big else "canvas",
                line=COL[col], line_w=2)
        if hi is not None:
            dy = (label_dy or [-46] * len(series))[k]
            text(s, f"{name} highlight {k}", X(hi) - 80, Y(ys[hi]) + dy, 160, 30, f"{ys[hi]:.2f}%", "caption",
                 "ink", align="c", weight=700, one_line=True)
    hline(s, f"{name} axis", px, y + ph, pw, color="steel", width_px=2)


def stat(s, name, x, y, w, big, label, note, color="brand-blue", size=64):
    hline(s, f"{name} rule", x, y, w, color=color, width_px=3)
    text(s, f"{name} value", x, y + 24, w, 90, big, "stat-lg", color, size=size, one_line=True)
    text(s, f"{name} label", x, y + 120, w, 36, label, "card-title", "ink", size=24, weight=700, one_line=True)
    text(s, f"{name} note", x, y + 162, w, 64, note if isinstance(note, list) else note.split("\n"), "caption", "steel")


def takeaway(s, name, x, y, w, t):
    """슬라이드 아래 한 줄 결론 (파란 왼쪽 띠)."""
    rect(s, f"{name} bar", x, y, 6, 44, fill="brand-blue", radius=2)
    text(s, name, x + 22, y, w - 22, 44, t, "body", "ink", anchor="m", weight=600, one_line=True)


f2 = lambda v: f"{v:.2f}%"

# ════════ 1. 표지 ════════
s = d.new("EB-NeRD 최종 결과 보고. 지난 랩미팅(11/26) 이후 실험을 돌린 순서대로 정리했다. 숫자는 reports/v2_최종결과_정리.html 과 같다.")
text(s, "Deck label", MARGIN, 300, 1200, 32, "SID Project · EB-NeRD 최종 결과", "chapter", "brand-blue-deep")
text(s, "Cover title", MARGIN, 352, 1700, 260, ["지난 미팅 이후 실험 결과", "인기 · 최신성 결합과 NRMS · TIGER 비교"],
     "cover-title", "ink", size=100)
text(s, "Cover subtitle", MARGIN, 664, 1600, 44,
     "교수님 11/26 과제 ①~④를 돌린 순서대로 · 실험 H · R · test Top-1은 seed 3개 평균",
     "body-lg", "steel", one_line=True)
for i, (lab, val) in enumerate([("작성", "민지"), ("날짜", "2026. 11. 30"),
                                ("설정", "여민 Transformer V1 설정 · fp32 · 재학습 없는 사후 결합")]):
    x = MARGIN + [0, 220, 500][i]
    text(s, f"Meta label {i+1}", x, 880, 600, 26, lab, "footer", "muted")
    text(s, f"Meta value {i+1}", x, 910, 1100, 32, val, "table", "ink", weight=600)

# ════════ 2. 실험 흐름 ════════
s = d.new("실제 순서: 아이디어 1 · 2(24h) → TIGER → 아이디어 2 넓히기 → 창 분석 → 개선 시도 → NRMS → 레벨 가중치 → 매칭 다시 보기. 창 분석 뒤 인기·나이 · +SID · +매칭과 이후 실험을 모두 12시간 창으로 다시 돌렸으므로 창을 1단계로 놓았다.")
text(s, "Title", MARGIN, 112, 1728, 72, "실험 흐름", "title", "ink", anchor="m")
text(s, "Subtitle", MARGIN, 192, 1728, 40, "모든 결과는 인기도 창 12시간 기준 — 창을 먼저 정하고 그 위에 항을 하나씩 더했다",
     "subtitle", "steel", anchor="m", one_line=True)
hline(s, "Header rule", MARGIN, 256, 1728)
flow = [("00", "지난 랩미팅", "Transformer 단독 · 인기 결합 (24시간) · TIGER 공개 설정", "출발점 H 44.24%", "", "p.4–5"),
        ("01", "클릭 수명 분석 → 인기도 창 12시간", "기사 클릭 수명 분석, 창 0.5~72시간",
         f"24 → 12시간 · +SID 조합 +{M['A']['H'] - A24['H']:.2f}%p", "", "p.6–8"),
        ("02", "+SID · +사건인기 · +매칭", "인기·나이에 항을 하나씩 더하기 (아이디어 1 · 2)",
         f"매칭만 +{STEP['H'][1]:.2f}%p", "④ ③", "p.9–13"),
        ("03", "공개 TIGER를 우리 설정으로", "하이퍼파라미터를 우리 Transformer와 같게, seed 3개",
         f"{M['TIGER']['H']:.2f}% · 무작위 수준", "②", "p.14"),
        ("04", "매칭 넓히기", "τ · ν · c 후보 넓히기, 전체 history로 매칭", "τ = ∞ · 최근 50개 유지", "", "p.15"),
        ("05", "개선 시도", "사건인기 개선 두 가지, 매칭 history 분할", "모두 효과 없음", "", "p.16"),
        ("06", "오리지널 NRMS", "공개 코드 · fastText · 그리드 9개 · seed 3개",
         f"{M['NRMS']['H']:.2f}% · 결합 {NRMS_PA:.2f}%", "①", "p.17–18"),
        ("07", "레벨 가중치", "Transformer 점수의 c1 · c2 · c3를 다르게 섞기",
         f"+매칭 위에 {M['G']['H']:.2f} · {M['G']['R']:.2f}%", "③", "p.19"),
        ("08", "매칭 다시 보기 → 카테고리 비율", "매칭 효과 나누기 · SID 없는 기준선",
         f"최종 {M['GK']['H']:.2f} · {M['GK']['R']:.2f}%", "", "p.20–21")]
for i, (no, name, what, res, task, pg) in enumerate(flow):
    y = 278 + i * 76
    if i:
        hline(s, f"Flow rule {i}", MARGIN, y - 6, 1728, color="hairline-soft")
    text(s, f"Flow {no} number", MARGIN, y, 80, 70, no, "heading-lg", "brand-blue" if i else "stone", size=36,
         weight=800, anchor="m")
    text(s, f"Flow {no} name", MARGIN + 92, y + 4, 560, 36, name, "card-title", "ink", size=24, weight=700,
         one_line=True)
    text(s, f"Flow {no} what", MARGIN + 92, y + 40, 760, 30, f"{what} · {pg}", "footer", "steel", one_line=True)
    if task:
        chip(s, f"Flow {no} task", MARGIN + 900, y + 16, f"과제 {task}", "amber", h=38, size=18)
    text(s, f"Flow {no} result", MARGIN + 1100, y, 628, 70, res, "body", "brand-blue-deep" if i else "steel",
         anchor="m", align="r", weight=700, size=24, one_line=True)

# ════════ 3. 요약 ════════
s = d.new("최종 = 인기(12h) + 나이 + 레벨 가중치 Transformer 점수 + 카테고리 비율 (8단계에서 매칭을 카테고리 비율로 바꿈). 가중치는 모두 validation에서 골랐다. "
          "SID 몫은 SID 없이 인기 · 나이 · 카테고리 비율만 쓴 점수(H 45.50 · R 45.53%) 대비. 카테고리(c1)는 원래 데이터의 카테고리라 SID가 만든 정보가 아니다.")
d.frame(s, "★", "요약", f"지난 미팅 44.2% → 지금 {M['GK']['H']:.1f} ~ {M['GK']['R']:.1f}%",
        "오른 폭의 대부분은 인기 · 카테고리 — SID는 그 위에 작지만 꾸준히 보탠다")
stat(s, "Stat final", MARGIN, 320, 520, f"{M['GK']['H']:.2f} · {M['GK']['R']:.2f}%", "최종 test Top-1 (H · R)",
     f"지난 미팅 {PAST_FUSED['H']:.2f} · {PAST_FUSED['R']:.2f}%에서 출발")
stat(s, "Stat gain", MARGIN + 604, 320, 520, f"+{SIDC['H']:.2f} · +{SIDC['R']:.2f}", "SID가 보탠 몫 (%p)",
     f"인기 · 나이 + 카테고리 {M['PC']['H']:.2f} · {M['PC']['R']:.2f}% 위에 (SID 없음)", color="brand-purple")
stat(s, "Stat single", MARGIN + 1208, 320, 520, f"{M['T']['H']:.2f} · {M['T']['R']:.2f}%", "SID Transformer 단독 (H · R)",
     f"오리지널 NRMS {M['NRMS']['H']:.2f}% · 공개 TIGER {M['TIGER']['H']:.2f} · {M['TIGER']['R']:.2f}% · 무작위 20%", color="brand-blue-deep")
sub(s, "Points heading", MARGIN, 620, 900, "핵심", color="ink")
bullets(s, "Points", MARGIN, 670, 1728, 290,
        [f"효과 있던 것: **인기도 창 12시간 · 카테고리 비율 (SID 없이 +{CATG['H']:.2f}) · SID (그 위에 +{SIDC['H']:.2f} · +{SIDC['R']:.2f}) · 레벨 가중치**",
         "**매칭(아이디어 2)의 효과는 거의 전부 카테고리 몫** — 사건이 같아서 받은 몫은 +0.02 · +0.09%p → 카테고리 비율로 바꿈",
         f"효과 없던 것: 사건인기와 그 개선 · 전체 history · 분할 history · 학습에 인기 넣기 · R − H = {HR:+.2f}%p (확정하기엔 작다)"],
        "body", gap=16)

# ════════ 4. 지난 미팅 다시 보기 ════════
s = d.new("11/26 랩미팅 보고 내용. 인기는 직전 24시간 클릭, 결합은 λ · μ를 validation에서 고름. 함께 학습은 seed 42, 가중치 고정.")
d.frame(s, "00", CH["00"], "지난 미팅: Transformer 27%, 인기와 더하면 44.2%",
        "여기서 출발했다 — 인기 창 24시간, SID 몫은 인기만 대비 +1.3%p")
sub(s, "Past seed heading", MARGIN, 290, 800, "Transformer 단독 · seed별 test Top-1", color="ink", size=24)
dotplot(s, "Past seeds", MARGIN, 340, 820,
        [("V1 (예전 SID)", SEEDS["T"]["V1"], "V1"), ("H", SEEDS["T"]["H"], "H"), ("R", SEEDS["T"]["R"], "R")],
        25.8, 28.2, [26, 27, 28], row_h=110, label_w=220)
text(s, "Past seed note", MARGIN, 720, 820, 30, "○ seed별 값 · ● 평균", "footer", "steel", one_line=True)
x0 = MARGIN + 900
sub(s, "Past table heading", x0, 290, 828, "인기 결합 (24시간 창, 3-seed)", color="ink", size=24)
table(s, "Past table", x0, 336, [348, 160, 160, 160], 52,
      [["방식", "V1", "H", "R"],
       ["모델만", f2(M["T"]["V1"]), f2(M["T"]["H"]), f2(M["T"]["R"])],
       ["무작위", "20.00", "20.00", "20.00"],
       ["나이만 (가장 최근 기사)", f2(AGE_ONLY["V1"]), f2(AGE_ONLY["H"]), f2(AGE_ONLY["R"])],
       ["인기만", f2(PAST_POP["V1"]), f2(PAST_POP["H"]), f2(PAST_POP["R"])],
       ["결합 + 나이 (나중에 더하기)", f2(PAST_FUSED["V1"]), f"**{f2(PAST_FUSED['H'])}**", f"**{f2(PAST_FUSED['R'])}**"],
       ["TIGER 공개 설정 (seed 42)", f2(PAST_TIGER["V1"]), f2(PAST_TIGER["H"]), f2(PAST_TIGER["R"])]],
      highlight_rows=(5,), align=["l", "r", "r", "r"], bold_cols=(0,))
bullets(s, "Past points", x0, 722, 828, 200,
        ["**나이만은 무작위보다 낮고, 인기만은 43%** — 인기가 핵심",
         "인기 · 나이를 **학습에 넣으면** 나중에 더하기보다 낮음 → 사후 결합으로",
         "제안: #1 사건 인기도 · #2 후보-관심 매칭 → 이 덱의 **사건인기 · 매칭**"],
        "body", gap=10)

# ════════ 5. 과제와 데이터 ════════
s = d.new("과제 ①~④는 교수님 11/26 지시. NRMS는 교수님 답변대로 우리 데이터 · 지표, 공개 기본 설정에서 출발한 그리드.")
d.frame(s, "00", CH["00"], "미팅에서 받은 과제 ①~④",
        "모두 같은 1pos4neg 행 · 같은 지표(동점은 기대값) · 가중치는 validation에서")
table(s, "Task table", MARGIN, 290, [560, 800, 368], 74,
      [["과제", "한 것", "test Top-1"],
       ["① 오리지널 NRMS", "Microsoft Recommenders 공개 코드 · 덴마크어 fastText", f"{f2(M['NRMS']['H'])} (H 행)"],
       ["② 공개 TIGER, 하이퍼파라미터 동일", "우리 Transformer 설정 그대로 · seed 3개", f"H {f2(M['TIGER']['H'])} · R {f2(M['TIGER']['R'])}"],
       ["③ Transformer + 인기 + 최신성 + 아이디어", "창 12시간 → 매칭 → 레벨 → 카테고리 비율로 교체",
        f"**H {f2(M['GK']['H'])} · R {f2(M['GK']['R'])}**"],
       ["④ 인기 + 최신성만", "모델 없이 인기 + 나이", f"H {f2(POPAGE['H'])} · R {f2(POPAGE['R'])}"]],
      highlight_rows=(3,), align=["l", "l", "r"], bold_cols=(0,))
sub(s, "Timeline heading", MARGIN, 690, 900, "데이터 기간 (EB-NeRD small)", color="ink", size=24)
TW = 1728 / 14.0
segs = [("train 7일", "05-18 07:00 – 05-25 07:00", 7.0, "green", "Transformer · RQ-VAE 학습"),
        ("validation 3.6일", "– 05-28 21:21 · 122,560행", 3.6, "blue", "best epoch · 가중치 고르기"),
        ("test 3.4일", "– 06-01 07:00 · 122,680행", 3.4, "amber", "한 번만 평가")]
x = MARGIN
for i, (lab, rng, days, kind, use) in enumerate(segs):
    wd = days * TW
    rect(s, f"Timeline {i} bar", x, 742, wd - 6, 64, fill=f"k-{kind}-fill", line=f"k-{kind}-line", radius=8)
    text(s, f"Timeline {i} label", x + 16, 742, wd - 30, 64, lab, "body", f"k-{kind}-text", anchor="m", weight=700,
         size=22, one_line=True)
    text(s, f"Timeline {i} range", x + 4, 818, wd - 10, 30, rng, "footer", "steel", one_line=True)
    text(s, f"Timeline {i} use", x + 4, 852, wd - 10, 30, use, "footer", "charcoal", weight=600, one_line=True)
    x += wd
text(s, "Timeline split note", MARGIN, 900, 1728, 30,
     "validation · test = EB-NeRD 원래 validation 주간을 노출 시간순으로 반 나눈 앞 · 뒤", "footer", "steel", one_line=True)

# ════════ 10. 4단계: 클릭 수명 ════════
s = d.new("기사 클릭 수명 = 데이터 기간(05-18 ~ 06-01) 안에 발행돼 발행 후 72시간이 데이터 안에 다 들어 있고 클릭이 20개 이상인 기사 1,180개. train · validation behaviors의 모든 클릭으로 셈. 평생 클릭 = 발행 후 72시간 클릭. 51% · 91% = 1,180개 기사의 72시간 클릭을 모두 합쳤을 때 발행 후 3 · 12시간 안에 있는 비율. 반감기 = 기사마다 72시간 클릭의 절반을 받기까지 걸린 시간의 중앙값. 3.2시간 · 0.9분 · 98%는 test 정답 기사로 센 값.")
d.frame(s, "01", CH["01"], "기사는 발행 후 12시간에 클릭의 91%를 받는다",
        "기사 클릭 수명(데이터 전체 기사 1,180개)과 test 정답 기사 — 인기도를 몇 시간 창으로 세야 하나")
for i, (big, lab, note) in enumerate([("3.2시간", "정답 기사가 나온 지", "볼 때 기준 · 중앙값\n절반은 3.2시간 안에 나온 기사"),
                                      ("0.9분 전", "정답 기사의 직전 클릭", "다른 사람이 마지막으로 누른 때 · 중앙값\n지금 막 클릭되는 기사"),
                                      ("2.3시간", "평생 클릭의 절반까지", "전체 기사 1,180개 · 기사별 중앙값\n클릭이 빨리 식는다"),
                                      ("98%", "정답이 처음 보는 기사", "train 기간에 없던 기사 · test 정답 중")]):
    stat(s, f"Life {i}", MARGIN + i * 440, 300, 400, big, lab, note, color="brand-blue-deep", size=56)
sub(s, "Share heading", MARGIN, 600, 1200, "전체 기사 1,180개의 발행 후 72시간 클릭 중, 지난 시간별 몫", color="ink", size=24)
BX, BW = MARGIN, 1728
Xh = lambda hrs: BX + hrs / 48 * BW
rect(s, "Share track", BX, 660, BW, 56, fill="surface", radius=8)
rect(s, "Share fill 12", BX, 660, Xh(12) - BX, 56, fill="brand-cyan", radius=8)
rect(s, "Share fill 3", BX, 660, Xh(3) - BX, 56, fill="brand-blue", radius=8)
for hrs, pct in [(3, "51%"), (12, "91%")]:
    rect(s, f"Share mark {hrs}", Xh(hrs) - 1, 640, 3, 96, fill="ink")
    text(s, f"Share label {hrs}", Xh(hrs) - 120, 744, 240, 40, f"{hrs}시간 → {pct}", "card-title", "ink",
         align="c", size=24, weight=700, one_line=True)
text(s, "Share axis 0", BX, 790, 120, 28, "발행 0시간", "footer", "muted")
text(s, "Share axis 48", BX + BW - 200, 790, 200, 28, "48시간", "footer", "muted", align="r")
takeaway(s, "Life takeaway", MARGIN, 860, 1728, "24시간 창은 후보 중 오래된 기사가 예전에 받은 클릭까지 세서 그 기사를 위로 올린다 → 창 길이를 바꿔 비교")

# ════════ 11. 4단계: 창 비교 ════════
s = d.new("+SID 조합(인기 + 나이 + Transformer 점수)에서 인기도 창만 바꿨다. 창은 validation으로 골랐고, H · R 모두 12시간에서 가장 높았다. test도 같은 모양.")
d.frame(s, "01", CH["01"], "인기도는 직전 12시간 클릭이 가장 잘 맞는다 (H · R 모두)",
        "+SID 조합(인기·나이 + SID)의 Top-1 (%) · 인기도를 세는 창만 바꿈 (3-seed) · 창은 validation으로 골랐다")
for k, (r, vk, tk, vv, tv) in enumerate([("H", "val", "test", WIN_VAL, WIN_TEST),
                                         ("R", "valR", "testR", WIN_VAL_R, WIN_TEST_R)]):
    x = MARGIN + k * 884
    sub(s, f"Window {r} heading", x, 290, 800, f"실험 {r}", color=COL[r], size=26)
    lines(s, f"Window {r}", x, 350, 844, 520, WIN, [(vk, vv), (tk, tv)],
          38.5, 45.5, [39, 41, 43, 45], hi=5, xlabel="인기도 창 (시간, 노출 직전)", label_dy=[16, -46])
legend(s, "Window legend", MARGIN + 56, 920, [("test", "test (H)"), ("val", "validation (H)"),
                                             ("testR", "test (R)"), ("valR", "validation (R)")])

# ════════ 12. 4단계: 24 → 12시간 다시 ════════
s = d.new("창을 12시간으로 바꾼 뒤 인기·나이 · +SID와 이후 모든 조합을 다시 돌렸다. 가중치도 다시 골랐다. +매칭도 24 → 12시간에서 "
          f"+{M['C']['H'] - C24['H']:.2f} · +{M['C']['R'] - C24['R']:.2f}%p.")
d.frame(s, "01", CH["01"], "그래서 이후 결과는 모두 12시간 창이다",
        "같은 조합, 인기도 창만 24 → 12시간 (test Top-1 %, 3-seed)")
for k, r in enumerate(["H", "R"]):
    x = MARGIN + k * 884
    sub(s, f"Win24 {r} heading", x, 300, 800, f"실험 {r}", color=COL[r], size=26)
    vbars(s, f"Win24 {r}", x, 390, 844, 440, ["인기·나이 (SID 없음)", "+SID"],
          [("24h", [POPAGE24[r], A24[r]]), (f"12h{r}", [POPAGE[r], M["A"][r]])],
          45.2, [43, 44, 45], ymin=42.8, bw_max=110)
    text(s, f"Win24 {r} gain", x + 52, 860, 792, 32,
         f"인기·나이 +{POPAGE[r] - POPAGE24[r]:.2f}%p · +SID +{M['A'][r] - A24[r]:.2f}%p",
         "caption", "charcoal", weight=600, one_line=True, align="c")
legend(s, "Win24 legend", MARGIN + 52, 920, [("24h", "24시간 창"), ("12hH", "12시간 창 (H)"), ("12hR", "12시간 창 (R)")])

# ════════ 6. 1단계: 점수 만들기 ════════
s = d.new("아이디어 1 · 2는 지난 미팅에서 제안한 것. 모든 항은 재학습 없이 학습된 Transformer 점수에 더한다.")
d.frame(s, "02", CH["02"], "점수에 항을 하나씩 더해 본다",
        "SID를 안 쓰는 항(인기 · 나이)과 SID를 쓰는 항(SID · 사건인기 · 매칭)")
parts = [("[[λ]] ×", "인기", "amber", "노출 직전 12시간 클릭 수 n → ln(1 + n)", "SID 안 씀 · 모든 사용자 같음"),
         ("[[μ]] ×", "나이", "amber", "발행 후 지난 시간 → ln(1 + 시간)", "SID 안 씀 · 모든 사용자 같음"),
         ("1 ×", "SID 점수", "blue", "log P(c1) + [[a2]] · log P(c2|c1) + [[a3]] · log P(c3|c1,c2)  (7단계 전에는 a2 = a3 = 1)",
          "SID 사용 · 사용자마다 다름"),
         ("[[w]] ×", "사건인기 (아이디어 1)", "purple", "같은 사건 (c1, c2) 기사들의 직전 12시간 클릭 수 → ln(1 + ·)",
          "SID 사용 · 모든 사용자 같음"),
         ("[[c]] ×", "매칭 (아이디어 2)", "purple", "최근 클릭 50개를 사건별 비율표로 → 후보 사건의 비율 (없으면 [[ν]] × 같은 c1 비율)",
          "SID 사용 · 사용자마다 다름 · 클릭마다 무게 exp(−지난 시간 / [[τ]])")]
for i, (wt, nm, kind, what, who) in enumerate(parts):
    y = 284 + i * 86
    text(s, f"Part {i} weight", MARGIN, y + 10, 96, 48, wt, "body", "ink", anchor="m", align="r", size=24, weight=700,
         one_line=True)
    chip(s, f"Part {i} chip", MARGIN + 110, y + 10, nm, kind, h=48, size=22, w=300, align="l")
    text(s, f"Part {i} what", MARGIN + 430, y, 900, 34, what, "body", "charcoal", size=21, one_line=True)
    text(s, f"Part {i} who", MARGIN + 430, y + 38, 900, 30, who, "footer", "steel", one_line=True)
sub(s, "Combo heading", MARGIN + 1340, 300, 388, "조합 이름 = 순서대로 더한 것", color="ink", size=24)
for i, (k, v) in enumerate([("인기·나이", "SID 없음"), ("+SID", "인기·나이에 SID 점수"), ("+매칭", "+SID에 매칭"),
                            ("+레벨 = 최종", "+매칭에 레벨 가중치")]):
    y = 352 + i * 76
    text(s, f"Combo {i} key", MARGIN + 1340, y, 388, 38, k, "card-title", "brand-blue-deep", size=24, weight=700,
         one_line=True)
    if v:
        text(s, f"Combo {i} val", MARGIN + 1340, y + 36, 388, 30, v, "footer", "steel", one_line=True)
rect(s, "Formula box", MARGIN, 728, 1728, 196, fill="surface", radius=12)
text(s, "Formula main", MARGIN + 28, 744, 1680, 44,
     "후보 점수 = SID 점수 + [[λ]] · 인기 + [[μ]] · 나이 + [[w]] · 사건인기 + [[c]] · 매칭",
     "heading-md", "ink", anchor="m", size=28, weight=700, one_line=True)
text(s, "Formula match", MARGIN + 28, 800, 1680, 34,
     "매칭 = Σ (클릭 무게 × [후보와 같은 사건]) ÷ Σ 클릭 무게,   클릭 무게 = exp(−그 클릭부터 지난 시간 / [[τ]])   · 같은 사건이 없으면 [[ν]] × (같은 c1 칸들의 비율 합)",
     "body", "charcoal", size=20, one_line=True)
text(s, "Formula rule", MARGIN + 28, 846, 1680, 34,
     "파란 글자 = validation Top-1이 가장 높은 값으로 고른 가중치 (seed · H · R마다 따로, test는 한 번) · Transformer는 다시 학습하지 않는다",
     "body", "steel", size=20, one_line=True)
text(s, "Formula steps", MARGIN + 28, 884, 1680, 30,
     "단계마다 켜는 항: 인기·나이 = λ · μ만 · +SID = SID 점수 추가 · +사건인기 = w 추가 · +매칭 = c · τ · ν 추가 · +레벨 = a2 · a3 조정",
     "footer", "steel", one_line=True)

# ════════ 6-1. 가중치 정하는 법 ════════
s = d.new("surge_fusion.py · popularity_fusion.py. +SID: λ × μ = 130조합. +사건인기: λ × μ × w = 1,170조합. "
          "+매칭: λ 13 × μ 10 × τ 7 × ν 7 × c 12 = 76,440조합을 한꺼번에. 레벨: a2 7 × a3 7 × (λ · μ · c는 +매칭에서 고른 값의 이웃 3개씩), τ · ν는 +매칭 값 그대로. "
          "매칭 뒤 사건인기: 다른 값은 그대로 두고 w만 (0 ~ 16, 11개). 고른 값은 12시간 창, seed 3 × H · R 6번의 범위.")
d.frame(s, "02", CH["02"], "가중치는 후보 값을 다 넣어 보고 validation으로 골랐다",
        "격자 탐색 — Transformer는 다시 학습하지 않고, 항마다 곱하는 숫자만 고른다")
table(s, "Weight grid", MARGIN, 290, [300, 130, 400, 330], 70,
      [["항", "기호", "후보 값", "고른 값"],
       ["인기", "λ", "0 ~ 10 (13개)", "3"],
       ["나이", "μ", "−5 ~ 1 (10개)", "H −0.2 · R −0.5"],
       ["사건인기 (아이디어 1)", "w", "0 ~ 4 (9개)", "H 0 · R 0.05"],
       ["매칭 크기 (아이디어 2)", "c", "0 ~ 128 (12개)", "H 32 · R 16"],
       ["매칭 시간 감쇠", "τ", "24시간 ~ ∞ (7개)", "∞"],
       ["매칭 같은 카테고리", "ν", "0 ~ 1 (7개)", "0.2"],
       ["레벨 (c2 · c3)", "a2 · a3", "0 ~ 1.5 · 0 ~ 1 (7개씩)", "H 0.5 · 0.05  R 1 · 0.05"]],
      align=["l", "c", "l", "l"], bold_cols=(0,))
text(s, "Weight grid note", MARGIN, 870, 1160, 30, "고른 값 = 최종 조합에서 validation이 가장 좋았던 값 (12시간 창)", "footer", "steel",
     one_line=True)
x0 = MARGIN + 1240
sub(s, "Weight how heading", x0, 290, 488, "고르는 순서", color="ink", size=24)
for i, (t, desc) in enumerate([("모든 조합 계산", "후보 값 조합마다\nvalidation Top-1"),
                               ("가장 높은 조합", "동점이면 0에 가까운 값"),
                               ("test에 한 번", "seed마다 · H · R마다 따로")]):
    y = 346 + i * 150
    text(s, f"Weight how {i} no", x0, y, 56, 56, str(i + 1), "heading-lg", "brand-blue", size=36, weight=800,
         anchor="m")
    text(s, f"Weight how {i} title", x0 + 64, y + 4, 420, 34, t, "card-title", "ink", size=24, weight=700,
         one_line=True)
    text(s, f"Weight how {i} desc", x0 + 64, y + 42, 420, 64, desc.split("\n"), "caption", "steel")
text(s, "Weight how note", x0, 800, 488, 64, ["+매칭은 λ · μ · τ · ν · c를", "한꺼번에 약 7만 6천 조합 중에서"],
     "caption", "charcoal", weight=600)

# ════════ 7. 1단계 결과 ════════
s = d.new("효과 없던 이유 (11/26 해석): ① 사건 클릭 안에 그 기사 자신의 클릭이 들어 있어 기사 인기도와 겹친다 ② 사건인기가 도울 수 있는 건 기사 자체 클릭이 0인 후보인데, test 정답 중 직전 12시간 클릭 0인 기사는 H 1.27% · R 1.26%뿐 (24시간 창이면 0.95%, 오답은 12시간 창에서 7.6%) ③ 모두에게 같은 값(비개인화). "
          "12시간 창. +사건인기 = +SID에 사건인기(같은 사건 다른 기사들의 직전 12시간 클릭, 자기 클릭은 뺌)를 더한 것. "
          "+매칭 = +SID에 매칭을 더한 것 (사건인기는 효과가 없어 빼고). 매칭까지 더한 뒤 사건인기를 넣어도 6번 모두 가중치 0. "
          f"처음 사건인기(24시간 창, 자기 클릭 포함)도 H 0 · R {B24['R'] - A24['R']:+.2f}%p.")
d.frame(s, "02", CH["02"], "사건인기는 보탤 것이 없고, 매칭은 오른다",
        "test Top-1 (%, 인기도 창 12시간, 3-seed 평균) · 아이디어 1 → 2 순서")
vbars(s, "Step1 chart", MARGIN, 330, 1180, 560,
      ["인기·나이\n(SID 없음)", "+SID", "+사건인기\n(아이디어 1)", "+매칭\n(아이디어 2)"],
      [("H", [POPAGE["H"], M["A"]["H"], M["B1"]["H"], M["C"]["H"]]),
       ("R", [POPAGE["R"], M["A"]["R"], M["B1"]["R"], M["C"]["R"]])],
      45.9, [43, 44, 45], ymin=42.8, cat_h=76, bw_max=90)
legend(s, "Step1 legend", MARGIN + 52, 930, [("H", "H"), ("R", "R")])
text(s, "Step1 chart note", MARGIN + 300, 930, 880, 30, "+매칭은 +SID에 더한 값 (사건인기는 효과가 없어 빼고)",
     "footer", "steel", anchor="m", one_line=True)
x0 = MARGIN + 1250
sub(s, "Step1 heading", x0, 330, 480, "막대 하나 더 쌓을 때 오른 만큼", color="ink", size=24)
bullets(s, "Step1 points", x0, 380, 478, 440,
        [f"**SID**를 더하면 H **+{STEP['H'][0]:.2f}** · R **+{STEP['R'][0]:.2f}%p**",
         f"**사건인기**를 더하면 H **{M['B1']['H'] - M['A']['H']:+.2f}** · R **{M['B1']['R'] - M['A']['R']:+.2f}%p** — 이유는 다음 장",
         f"**매칭**을 더하면 H **+{STEP['H'][1]:.2f}** · R **+{STEP['R'][1]:.2f}%p** — 사용자마다 다른 값. 단, 대부분 카테고리 몫 (8단계)"],
        "body", gap=16)
rect(s, "Step1 w box", x0, 830, 478, 96, fill="surface", radius=10)
text(s, "Step1 w note", x0 + 18, 840, 446, 80,
     ["비율 w (0 ~ 4) 고른 값: H 0 · R 0.05", "자기 클릭 빼기 · ×매칭도 그대로 (5단계)"],
     "caption", "charcoal", size=19, weight=600)

# ════════ 7-1. 사건인기는 왜 ════════
s = d.new("12시간 창, test 후보 기준 (H). 클릭 0 비율은 popularity_window.py 의 h_windows.csv · r_windows.csv (정답 H 1.27% · R 1.26%, 오답 H 7.55% · R 7.52%). "
          "사건인기 = 같은 사건 다른 기사들의 직전 12시간 클릭 (자기 클릭은 기사 인기도와 겹치지 않게 뺌). 자기 클릭이 있는 후보는 자기 인기도가 이미 순서를 정하므로, "
          "사건인기가 순서를 바꿀 수 있는 건 사실상 자기 클릭 0 후보뿐. 사건인기는 모두에게 같은 값이라는 점도 매칭과 다르다. "
          "예 (설명용 숫자): 같은 사건 '총선'에서 a 결과 속보는 자기 클릭 300 · 사건인기 10, b 투표소 앞 날씨는 자기 클릭 10 · 사건인기 300 — 사건인기는 b를 올리지만 사람들이 누르는 건 a. "
          "정의: 정답 = 이 사용자가 누른 후보, 오답 = 같이 보였지만 안 누른 후보, 클릭 0 = 노출 직전 12시간 동안 전체 사용자 누구도 안 누름.")
d.frame(s, "02", CH["02"], "사건인기는 왜 도움이 안 됐나",
        "사건인기가 순서를 바꿀 수 있는 건 직전 12시간 클릭이 0인 후보뿐 — 그런 후보는 거의 다 오답")
sub(s, "Why table heading", MARGIN, 300, 900, "행 100개 = 후보 500개로 세면", color="ink", size=26)
table(s, "Why table", MARGIN, 356, [300, 260, 400], 84,
      [["후보", "전체", "직전 12시간 클릭 0"],
       ["정답", "100개", "약 1개 (1.3%)"],
       ["오답", "400개", "약 30개 (7.5%)"],
       ["합계", "500개", "**약 31개**"]],
      highlight_rows=(3,), align=["l", "r", "r"], bold_cols=(0,))
text(s, "Why basis", MARGIN, 700, 960, 30, "test 후보 기준 (H) · R도 같음 (1.3% · 7.5%)", "footer", "steel", one_line=True)
x0 = MARGIN + 1060
stat(s, "Why stat zero", x0, 356, 300, "4%", "클릭 0 후보 중 정답", "31개 중 약 1개", color="error", size=72)
stat(s, "Why stat any", x0 + 360, 356, 300, "20%", "아무 후보 중 정답", "5개 중 1개", color="stone", size=72)
takeaway(s, "Why takeaway", MARGIN, 800, 1728,
         "사건인기로 클릭 0 후보를 올리면 정답 1개당 오답 30개가 같이 올라간다 → validation이 사건인기 비율로 0을 골랐다")

# ════════ 7-2. 매칭 계산 ════════
s = d.new("매칭 = 행마다 그 사용자의 최근 클릭 50개(Transformer 입력과 같은 history)를 사건 (c1, c2)으로 묶은 비율표에서 후보 사건의 비율. "
          "클릭마다 무게 w = exp(−Δt/τ), 고른 τ = ∞라 모든 클릭 같은 무게. 후보 사건이 표에 없으면 같은 c1 칸들의 합 × ν (ν = 0.2), 그것도 없으면 0. "
          "점수 = (+SID까지의 점수) + c × 매칭, c = H 32 · R 16. 가중치는 모두 validation에서 격자로 골랐다. 표의 비율은 설명용 숫자.")
d.frame(s, "02", CH["02"], "매칭: 이 사용자가 읽던 사건인가",
        "사용자의 최근 클릭 50개를 사건 (c1, c2)으로 묶고, 후보 기사의 사건이 그 안에서 차지하는 비율을 점수에 더한다")
steps_m = [("최근 클릭 50개를 사건으로 묶기", "사건 (c1, c2)별 비율표 · 모든 클릭 같은 무게 (τ = ∞)"),
           ("후보 사건의 비율 = 매칭", "표에 없으면 같은 카테고리(c1) 비율 × 0.2 (ν)"),
           ("점수에 더하기", "+SID 점수 + c × 매칭 (c = H 32 · R 16, validation으로 고름)")]
for i, (t, desc) in enumerate(steps_m):
    y = 296 + i * 104
    text(s, f"Match step {i} no", MARGIN, y, 60, 60, str(i + 1), "heading-lg", "brand-blue", size=40, weight=800,
         anchor="m")
    text(s, f"Match step {i} title", MARGIN + 70, y + 2, 760, 36, t, "card-title", "ink", size=24, weight=700,
         one_line=True)
    text(s, f"Match step {i} desc", MARGIN + 70, y + 40, 760, 30, desc, "footer", "steel", one_line=True)
sub(s, "Match ex heading", MARGIN, 620, 840, "예: 같은 후보, 사람마다 다른 점수 (설명용 숫자)", color="ink", size=22)
table(s, "Match table", MARGIN, 666, [360, 240, 240], 58,
      [["후보 기사", "사용자 A", "사용자 B"],
       ["총선 후속 기사", "**0.7**", "0.1"],
       ["축구 이적 루머", "0.1", "**0.8**"],
       ["정치 다른 사건 (표에 없음)", "0.2 × 0.7", "0.2 × 0.1"]],
      align=["l", "r", "r"], bold_cols=(0,))
text(s, "Match table note", MARGIN, 906, 840, 30, "A의 최근 클릭: 총선 70% · 축구 10% · 날씨 20%   B: 총선 10% · 축구 80% · 날씨 10%",
     "footer", "steel", one_line=True)
x0 = MARGIN + 940
stat(s, "Match stat", x0, 300, 788, f"+{STEP['H'][1]:.2f} · +{STEP['R'][1]:.2f}%p", "+SID에 매칭을 더하면 (H · R)",
     ["6번 모두 상승 — 6번 = seed 3개 × H · R, 각각 따로 돌린 결과", "평균만이 아니라 하나하나 다 올랐다"], color="brand-purple", size=64)
sub(s, "Match why heading", x0, 580, 788, "왜 올랐나 (8단계에서 다시 봄)", color="ink", size=24)
bullets(s, "Match why", x0, 630, 788, 260,
        ["매칭은 **사용자마다 다른 값** — 인기에 없는 정보",
         "하지만 오른 몫의 **거의 전부가 \"같은 카테고리\" 부분** (사건 몫 +0.02 · +0.09%p)",
         "→ 8단계에서 매칭 대신 카테고리 비율로 바꿈"],
        "body", gap=12)

# ════════ 8. 2단계: TIGER ════════
s = d.new("EdoardoBotta/RQ-VAE-Recommender @957d32b. 공개 설정: history 20, d384 · 6 head · 4층, AdamW 1e-3, batch 640. "
          "우리 설정(CFG=v1): history 50, d256 · 8 head · 2층, lr 5e-5, batch 128, 30 epoch · patience 5.")
d.frame(s, "03", CH["03"], "공개 TIGER는 설정을 맞춰도 무작위 수준",
        "같은 SID · 같은 test 행 · 후보 5개를 log P(c1..c3)로 채점 (test Top-1 %)")
vbars(s, "Tiger chart", MARGIN, 300, 1080, 560,
      ["공개 TIGER\n공개 설정 (seed 42)", "공개 TIGER\n우리 설정 (seed 3개)", "우리 Transformer\n(seed 3개)"],
      [("V1", [PAST_TIGER["V1"], M["TIGER"]["V1"], M["T"]["V1"]]),
       ("H", [PAST_TIGER["H"], M["TIGER"]["H"], M["T"]["H"]]),
       ("R", [PAST_TIGER["R"], M["TIGER"]["R"], M["T"]["R"]])],
      32, [0, 10, 20, 30], ref=20, ref_label="무작위 20%", cat_h=76)
legend(s, "Tiger legend", MARGIN + 52, 920, [("H", "H"), ("R", "R"), ("V1", "V1 (예전 SID)")])
x0 = MARGIN + 1150
table(s, "Tiger setting", x0, 300, [200, 190, 188], 56,
      [["설정", "공개", "우리 (②)"], ["history", "20", "50"], ["모델", "d384 · 4층", "d256 · 2층"],
       ["head", "6", "8"], ["lr", "1e-3", "5e-5"], ["batch", "640", "128"]],
      align=["l", "r", "r"], bold_cols=(0,))
bullets(s, "Tiger points", x0, 660, 578, 280,
        [f"설정을 맞추면 +3%p 오르지만 **무작위 20% 근처** (AUC {TIGER_AUC['H']:.3f})",
         "TIGER는 정답 SID **생성** 학습, 우리는 후보 5개 중 **고르기** 학습",
         "best epoch 1 — 이후 validation 하락"],
        "body", gap=12)

# ════════ 9. 3단계: 매칭 넓히기 ════════
s = d.new("--wide-grid: τ에 336 · 720 · ∞, ν에 0.5 · 0.75 · 1, c에 32 · 64 · 128 추가. τ = ∞는 모든 클릭을 같은 무게로. "
          "전체 history 비교는 12시간 창 · seed 3개 · H · R (처음 24시간 창 seed 42에서도 −0.41 · −0.40).")
d.frame(s, "04", CH["04"], "매칭은 오래된 클릭도 같은 무게로, 최근 50개만",
        "가중치 후보를 넓혀 다시 고르고, 매칭에 쓰는 history 길이를 바꿔 봤다")
text(s, "Idea2 formula", MARGIN, 290, 1000, 40, "매칭 = Σ w · [같은 사건] / Σ w      w = exp(−Δt / τ)", "heading-md",
     "brand-blue-deep", size=28, one_line=True)
text(s, "Idea2 formula note", MARGIN, 340, 1000, 30, "Δt = 그 클릭에서 노출까지 지난 시간 · 같은 사건이 없으면 같은 c1 비율 × ν · 점수에 c배",
     "caption", "steel", one_line=True)
for i, (sym, add, pick, mean_) in enumerate([("τ", "336 · 720 · ∞ 추가", "∞", "최근 클릭을 더 쳐줄 필요 없음"),
                                             ("ν", "0.5 · 0.75 · 1 추가", "0.2 (모든 seed)", "같은 카테고리는 조금만"),
                                             ("c", "32 · 64 · 128 추가", "H 32 · R 16", "매칭 항의 크기")]):
    y = 410 + i * 150
    rect(s, f"Grid {i} card", MARGIN, y, 960, 130, fill="surface-soft", line="hairline", radius=14)
    text(s, f"Grid {i} sym", MARGIN + 28, y, 90, 130, sym, "stat-lg", "brand-blue", anchor="m", size=56)
    text(s, f"Grid {i} pick", MARGIN + 130, y + 18, 800, 40, f"고른 값  {pick}", "card-title", "ink", size=26,
         weight=700, one_line=True)
    text(s, f"Grid {i} add", MARGIN + 130, y + 66, 800, 30, f"후보 {add} · {mean_}", "caption", "steel",
         one_line=True)
x0 = MARGIN + 1060
sub(s, "History heading", x0, 300, 668, "매칭에 쓰는 history (12시간 창, 3-seed)", color="ink", size=24)
vbars(s, "History chart", x0, 380, 668, 440, ["최근 50개", "전체 history\n(평균 300개 이상)"],
      [("H", [M["C"]["H"], M["HALL"]["H"]]), ("R", [M["C"]["R"], M["HALL"]["R"]])], 45.7, [45, 45.5], ymin=44.8,
      cat_h=76, bw_max=90)
text(s, "History note", x0, 880, 668, 60,
     [f"전체가 H {M['HALL']['H'] - M['C']['H']:+.2f} · R {M['HALL']['R'] - M['C']['R']:+.2f}%p, 6번 모두 낮음", "validation도 낮음 → 최근 50개 유지"],
     "caption", "charcoal", weight=600)

# ════════ 13. 5단계: 개선 시도 ════════
s = d.new("모두 12시간 창, +매칭 조합 대비, seed 3개 평균. 분할 = 최근 50개와 그 이전 history를 따로 매칭. "
          "전체 history = 매칭을 최근 50개 대신 전체 history로 (가중치 다시 고름).")
d.frame(s, "05", CH["05"], "사건인기 개선 · history 바꾸기는 모두 효과 없음",
        "+매칭 조합 대비 test Top-1 변화 (%p, 3-seed) · 파랑 = H, 보라 = R")
dbars(s, "Try bars", MARGIN, 310, 1728,
      [("+ 사건인기 (자기 클릭 뺀 것)", 0.0, 0.0, False),
       ("+ 사건인기 × 매칭", M["F4"]["H"] - M["C"]["H"], M["F4"]["R"] - M["C"]["R"], False),
       ("매칭을 최근 50 + 이전으로 분할", M["E"]["H"] - M["C"]["H"], M["E"]["R"] - M["C"]["R"], False),
       ("매칭에 전체 history (최근 50개 대신)", M["HALL"]["H"] - M["C"]["H"], M["HALL"]["R"] - M["C"]["R"], False),
       ("참고: 매칭 자체 (+SID → +매칭)", STEP["H"][1], STEP["R"][1], True)],
      0.9, row_h=84, label_w=620, band=0.14, ticks=[-0.8, -0.4, 0, 0.4, 0.8])
takeaway(s, "Try takeaway", MARGIN, 880, 1728, "사건인기는 빼고, 매칭은 최근 50개 그대로 — 전체 history는 오히려 낮음 (6번 모두)")

# ════════ 14. 6단계: NRMS 설정 ════════
s = d.new("Microsoft Recommenders @cc47866, TensorFlow 2.15. 그리드는 seed 42 validation Top-1로 고르고 같은 설정으로 seed 123 · 2026을 더 돌렸다. "
          "EB-NeRD 공식 NRMS는 어텐션이 전치된 버그가 있어 쓰지 않았다.")
d.frame(s, "06", CH["06"], "오리지널 NRMS: 공개 코드 그대로, 기본값에서 그리드",
        "교수님 답변대로 — 데이터 · 지표는 우리 것, 하이퍼파라미터는 공개 기본값에서 조금씩")
sub(s, "NRMS setup heading", MARGIN, 290, 800, "설정", color="ink", size=24)
bullets(s, "NRMS setup", MARGIN, 340, 820, 420,
        ["Microsoft Recommenders NRMS · 기사 제목 단어",
         "단어 임베딩: 덴마크어 fastText (cc.da.300)",
         "기본값: head 20 × 20 · 어텐션 200 · batch 32 · 5 epoch",
         "우리 1pos4neg 행 · 우리 지표 · SID 안 씀"],
        "body", gap=28)
x0 = MARGIN + 940
sub(s, "NRMS grid heading", x0, 290, 788, "그리드 (validation Top-1 %, seed 42)", color="ink", size=24)
table(s, "NRMS grid", x0, 340, [250, 178, 178, 178], 100,
      [["lr \\ dropout", "0.1", "0.2", "0.3"]] +
      [[lr] + [f"{v:.2f}" for v in vals] for lr, vals in NRMS_GRID.items()],
      align=["l", "r", "r", "r"], bold_cols=(0,), cell_colors={(3, 2): "brand-blue-200"})
text(s, "NRMS grid note", x0, 760, 788, 30, "파란 칸 = 고른 설정 (lr 2e-4 · dropout 0.2, best epoch 2)",
     "footer", "steel", one_line=True)
takeaway(s, "NRMS takeaway", MARGIN, 870, 1728, "lr이 클수록 높고 dropout은 거의 상관없다 — 기본값(1e-4 · 0.2)보다 lr 2e-4가 +0.8%p")

# ════════ 15. 6단계: NRMS vs SID ════════
s = d.new("NRMS는 SID를 쓰지 않으므로 하나만 돌렸고 H의 1pos4neg 행으로 평가했다(R 행과 약 0.1% 다름). 인기 + 나이 결합은 같은 12시간 창 · 같은 고르기 규칙.")
d.frame(s, "06", CH["06"], f"NRMS {M['NRMS']['H']:.2f}%, 인기 · 나이와 더하면 {NRMS_PA:.2f}%",
        "같은 행 · 같은 결합 규칙에서 SID Transformer와 비교 (test Top-1 %, 3-seed)")
vbars(s, "NRMS chart", MARGIN, 310, 1000, 560, ["모델 단독", "+ 인기 + 나이 (12h)"],
      [("NRMS", [M["NRMS"]["H"], NRMS_PA]), ("H", [M["T"]["H"], M["A"]["H"]]), ("R", [M["T"]["R"], M["A"]["R"]])],
      50, [0, 10, 20, 30, 40, 50], ref=POPAGE["H"], ref_label="인기 + 나이만", bw_max=100)
legend(s, "NRMS legend", MARGIN + 52, 910, [("NRMS", "오리지널 NRMS"), ("H", "SID (H)"), ("R", "SID (R)")])
x0 = MARGIN + 1080
table(s, "NRMS metrics", x0, 320, [180, 156, 156, 156], 64,
      [["단독", "NRMS", "SID (H)", "SID (R)"],
       ["Top-1", f2(M["NRMS"]["H"]), f2(M["T"]["H"]), f2(M["T"]["R"])],
       ["AUC", "0.5611", f"{OTHER['T']['H'][0]:.4f}", f"{OTHER['T']['R'][0]:.4f}"],
       ["MRR", "0.5024", f"{OTHER['T']['H'][1]:.4f}", f"{OTHER['T']['R'][1]:.4f}"],
       ["seed 범위", "0.36", f"{max(SEEDS['T']['H']) - min(SEEDS['T']['H']):.2f}", f"{max(SEEDS['T']['R']) - min(SEEDS['T']['R']):.2f}"]],
      align=["l", "r", "r", "r"], bold_cols=(0,))
bullets(s, "NRMS points", x0, 680, 648, 260,
        [f"단독으로 SID가 H **+{M['T']['H'] - M['NRMS']['H']:.2f}** · R **+{M['T']['R'] - M['NRMS']['H']:.2f}%p**",
         f"인기 위에 NRMS **+{NRMS_PA - POPAGE['H']:.2f}** · SID H **+{STEP['H'][0]:.2f}** · R **+{STEP['R'][0]:.2f}%p**",
         "NRMS는 SID를 안 써서 하나 (H 행으로 평가)"],
        "body", gap=12)

# ════════ 16. 7단계: 레벨 가중치 ════════
s = d.new("a2 · a3는 validation에서 다른 가중치와 함께 골랐다. L1 + L2 + L3 = 원래 Transformer 점수인지 확인했다.")
d.frame(s, "07", CH["07"], "c3를 거의 빼면 더 오른다",
        "Transformer 점수 = log P(c1) + a2 · log P(c2|c1) + a3 · log P(c3|c1,c2) (원래 a2 = a3 = 1)")
vbars(s, "Level chart", MARGIN, 330, 1100, 540, ["+SID", "+레벨\n(매칭 없이)", "+매칭", "+레벨\n= 최종"],
      [("H", [M["A"]["H"], M["G0"]["H"], M["C"]["H"], M["G"]["H"]]),
       ("R", [M["A"]["R"], M["G0"]["R"], M["C"]["R"], M["G"]["R"]])],
      46.2, [44.5, 45, 45.5, 46], ymin=44.3, cat_h=76, bw_max=80)
legend(s, "Level legend", MARGIN + 52, 920, [("H", "H"), ("R", "R")])
x0 = MARGIN + 1170
sub(s, "Level heading", x0, 330, 560, "고른 값", color="ink", size=24)
bullets(s, "Level points", x0, 374, 558, 116,
        ["c3는 거의 빼기 — a3 **0.05** (H · R)", "c2는 H 절반 — a2 **0.5**", "c2는 R 그대로 — a2 **1**"],
        "caption", gap=2)
sub(s, "Level table heading", x0, 500, 560, "레벨 × 매칭 (H, test Top-1 %)", color="ink", size=24)
dH0, dH1 = M['G0']['H'] - M['A']['H'], M['G']['H'] - M['C']['H']
table(s, "Level 2x2", x0, 550, [170, 180, 208], 68,
      [["H", "레벨 없음", "레벨 있음"],
       ["매칭 없음", f"{M['A']['H']:.2f}", f"{M['G0']['H']:.2f} (+{dH0:.2f})"],
       ["매칭 있음", f"{M['C']['H']:.2f}", f"**{M['G']['H']:.2f} (+{dH1:.2f})**"]],
      highlight_rows=(2,), align=["l", "r", "r"], bold_cols=(0,))
text(s, "Level 2x2 note", x0, 766, 558, 100,
     [f"매칭만 +{STEP['H'][1]:.2f} · 레벨만 +{dH0:.2f} · 둘 다 +{M['G']['H'] - M['A']['H']:.2f}",
      "일부 겹치지만 함께 쓰면 더 오른다 · R도 같음 · 6번 모두 상승"],
     "caption", "charcoal", weight=600)

# ════════ 16-1. 8단계: 매칭 효과 나누기 ════════
s = d.new("matching_nu_split.py: 같은 격자에서 +SID, +매칭(ν도 고름), +사건만 매칭(ν = 0, 카테고리만 같은 후보는 0점)을 따로 골랐다. "
          "사건 몫 = (+사건만 매칭) − (+SID), 카테고리 몫 = (+매칭) − (+사건만 매칭). 오른쪽 숫자는 history_event_signal.py (test, Transformer와 무관). "
          "train · validation에서도 같은 모양이라 train에서도 사건 신호가 약했다.")
d.frame(s, "08", CH["08"], "매칭이 올린 건 사건이 아니라 카테고리였다",
        "매칭 효과를 \"사건이 같아서\" 받은 몫과 \"카테고리만 같아서\" 받은 몫으로 나눴다 (Top-1 %p, 3-seed) · 파랑 = H, 보라 = R")
hbars2(s, "Split bars", MARGIN, 300, 1040,
       [("—", "test"),
        ("사건 몫", MSPLIT["test"]["H"][0], MSPLIT["test"]["R"][0], False),
        ("카테고리 몫", MSPLIT["test"]["H"][1], MSPLIT["test"]["R"][1], True),
        ("—", "validation"),
        ("사건 몫", MSPLIT["validation"]["H"][0], MSPLIT["validation"]["R"][0], False),
        ("카테고리 몫", MSPLIT["validation"]["H"][1], MSPLIT["validation"]["R"][1], True)],
       1.0, row_h=88, label_w=300, val_w=150, bar_h=26, fmt="+{:.2f}%p")
x0 = MARGIN + 1120
sub(s, "Split why heading", x0, 300, 608, "왜 사건 몫이 작나 (test)", color="ink", size=24)
stat(s, "Split stat has", x0, 360, 290, "29 · 36%", "정답 사건이 history에", "오답도 25 · 30%", color="brand-blue", size=48)
stat(s, "Split stat auc", x0 + 318, 360, 290, "0.53", "사건 비율 AUC", "무작위 0.5", color="stone", size=48)
bullets(s, "Split why", x0, 620, 608, 240,
        ["정답 사건이 history에 없는 행이 약 2/3",
         "있어도 오답 사건도 비슷하게 있다",
         "카테고리는 9할 넘게 있고 **비율 차이**로 가른다"],
        "caption", gap=8)
takeaway(s, "Split takeaway", MARGIN, 880, 1728,
         f"매칭 대신 카테고리 비율만 더하면 더 높다 — test H {M['K']['H']:.2f} · R {M['K']['R']:.2f}% (매칭 {M['C']['H']:.2f} · {M['C']['R']:.2f}%)")

# ════════ 16-2. 8단계: SID 없는 기준선 ════════
s = d.new("category_final.py. 카테고리 비율 = history 마지막 50개 중 후보와 c1이 같은 항목의 무게 합 ÷ 전체 무게 합, 무게 = exp(−Δt/τ). "
          "SID 없음 = Transformer 점수 없이 λ · 인기 + μ · 나이 (+ c · 카테고리 비율), 같은 고르기 규칙(validation Top-1 최고, test 한 번). "
          "인기 · 나이만은 예전 결과(43.88 · 43.91)와 같은지 확인했다. c1은 원래 데이터의 카테고리라 SID가 만든 정보가 아니다.")
d.frame(s, "08", CH["08"], "SID 없이 인기 · 나이 + 카테고리만으로 45.5%",
        f"그 위에 SID가 보태는 몫은 H +{SIDC['H']:.2f} · R +{SIDC['R']:.2f}%p (test, 최종 기준) — 작지만 6번 모두 +")
vbars(s, "Base chart", MARGIN, 300, 1060, 580,
      ["인기·나이\n(SID 없음)", "+SID", "+카테고리\n(SID 없음)", "+카테고리\n+SID", "+레벨\n= 최종"],
      [("H", [POPAGE["H"], M["A"]["H"], M["PC"]["H"], M["K"]["H"], M["GK"]["H"]]),
       ("R", [POPAGE["R"], M["A"]["R"], M["PC"]["R"], M["K"]["R"], M["GK"]["R"]])],
      46.6, [43, 44, 45, 46], ymin=42.8, cat_h=76, bw_max=72)
legend(s, "Base legend", MARGIN + 52, 930, [("H", "H"), ("R", "R")])
x0 = MARGIN + 1130
table(s, "Base table", x0, 300, [250, 174, 174], 62,
      [["SID 몫 (%p)", "test H · R", "val H · R"],
       ["카테고리 없이", f"+{SID_NOCAT['H']:.2f} · +{SID_NOCAT['R']:.2f}", "+0.98 · +1.10"],
       ["카테고리 위에", f"+{SIDK['H']:.2f} · +{SIDK['R']:.2f}", "+0.29 · +0.46"],
       ["위에 (최종)", f"**+{SIDC['H']:.2f} · +{SIDC['R']:.2f}**", "**+0.63 · +0.87**"]],
      highlight_rows=(3,), align=["l", "r", "r"], bold_cols=(0,))
bullets(s, "Base points", x0, 600, 598, 300,
        ["SID 몫의 **절반 이상은 카테고리와 겹쳐** 있었다",
         "남은 몫은 seed 3개 · validation · test · H · R **모두 +**",
         "R이 H보다 조금 크다 (test · validation 모두)"],
        "caption", gap=10)

# ════════ 17. 정리: 전체 비교 ════════
s = d.new("3-seed 평균. NRMS는 SID를 쓰지 않아 하나만 돌렸고 H 행으로 평가했다 (R 칸은 —).")
d.frame(s, "09", CH["09"], "인기 · 나이와 더하면 순서는 그대로, 차이는 작아진다",
        "test Top-1 (3-seed 평균, 인기도 창 12시간) · 파랑 = H, 보라 = R, 회색 = SID 안 쓰는 NRMS")
hbars2(s, "All bars", MARGIN, 280, 1728,
       [("—", "모델 단독"),
        ("나이만 (가장 최근 기사)", AGE_ONLY["H"], AGE_ONLY["R"], False),
        ("무작위 (후보 5개)", 20.00, 20.00, False),
        ("공개 TIGER (우리 설정)", M["TIGER"]["H"], M["TIGER"]["R"], False),
        ("오리지널 NRMS", M["NRMS"]["H"], None, False),
        ("SID Transformer", M["T"]["H"], M["T"]["R"], True),
        ("—", "인기 · 나이와 결합"),
        ("인기·나이 (SID 없음)", POPAGE["H"], POPAGE["R"], False),
        ("+카테고리 비율 (SID 없음)", M["PC"]["H"], M["PC"]["R"], False),
        ("+NRMS (SID 대신)", NRMS_PA, None, False),
        ("+SID", M["A"]["H"], M["A"]["R"], False),
        ("+매칭 → +레벨 (예전 최종)", M["G"]["H"], M["G"]["R"], False),
        ("+카테고리 → +레벨 = 최종", M["GK"]["H"], M["GK"]["R"], True)],
       50, row_h=49, label_w=560, val_w=120, bar_h=17)

# ════════ 18. 정리: 최종 표 ════════
s = d.new("AUC · MRR · nDCG@5도 3-seed 평균. 인기 + 나이만의 다른 지표는 따로 계산하지 않았다. 8단계 두 줄은 AUC만 옮겨 적었다 (MRR · nDCG@5는 result.json에 있음). "
          "최종(카테고리) 값은 seed마다 따로 골랐고, 칸에는 seed 3개 중 가장 많이 나온 값(모두 다르면 가운데 값)을 적었다. seed 42 · 123 · 2026: "
          "H a2 0.5 · 0.75 · 0.75, a3 0.1 · 0.05 · 0, λ 5, μ −1 · −0.5 · −1, τ 336, c 8 / "
          "R a2 0.75, a3 0 · 0.25 · 0.1, λ 3, μ 0 · −0.2 · −0.5, τ 336 · 720 · 168, c 4.")
d.frame(s, "09", CH["09"], "모든 지표에서 더할수록 오른다 — 최종은 카테고리 버전",
        "test, 3-seed 평균 · 동점은 기대값으로 처리")
hdr = ["조합", "H Top-1", "H AUC", "H MRR", "H nDCG@5", "R Top-1", "R AUC", "R MRR", "R nDCG@5"]


def mrow(lab, key, top=None, bold=False):
    cells = [lab]
    for r in ("H", "R"):
        t1 = (top or M[key])[r]
        o = OTHER.get(key, {}).get(r)
        vals = [f"{t1:.2f}%"] + ([f"{v:.4f}" if v is not None else "—" for v in o] if o else ["—"] * 3)
        cells += [f"**{v}**" for v in vals] if bold else vals
    return cells


table(s, "Final table", MARGIN, 280, [432] + [162] * 8, 54,
      [hdr, mrow("SID Transformer 단독", "T"), mrow("인기·나이 (SID 없음)", "PA", top=POPAGE),
       mrow("+카테고리 (SID 없음)", "PC"), mrow("+SID", "A"), mrow("+매칭", "C"),
       mrow("+레벨 (예전 최종, 매칭)", "G"), mrow("최종 (레벨 + 카테고리)", "GK", bold=True)],
      highlight_rows=(7,), align=["l"] + ["r"] * 8, bold_cols=(0,))
text(s, "Final formula label", MARGIN, 712, 1728, 32, "최종 점수 (파란 숫자 = validation에서 가장 좋았던 조합의 값)",
     "caption", "steel", weight=700, one_line=True)
FINAL_W = {"H": ["0.75", "0.05", "5", "1", "8"], "R": ["0.75", "0.1", "3", "0.2", "4"]}
for k, r in enumerate(["H", "R"]):
    y = 758 + k * 60
    a2, a3, lam, mu, c = FINAL_W[r]
    text(s, f"Final {r} run", MARGIN, y, 50, 50, r, "heading-md", COL[r], anchor="m", size=30, weight=800)
    text(s, f"Final {r} formula", MARGIN + 60, y, 1668, 50,
         f"log P(c1) + [[{a2}]] · log P(c2|c1) + [[{a3}]] · log P(c3|c1,c2) + [[{lam}]] · 인기 − [[{mu}]] · 나이 + [[{c}]] · 카테고리 비율",
         "body", "ink", anchor="m", size=27, one_line=True)
text(s, "Final note", MARGIN, 890, 1728, 32,
     "인기 = 직전 12시간 클릭 수 · 나이 = 발행 후 시간 · 카테고리 비율 = history 50개 중 같은 c1 비율, τ = 336시간 (H) · 168 ~ 720 (R)", "footer", "steel", one_line=True)

# ════════ 19. 정리: 워터폴 ════════
s = d.new("SID를 안 쓰는 항(인기 · 나이 · 카테고리 비율)을 먼저 쌓고 SID를 마지막에 더했다 — SID에 가장 엄격한 순서. 세로축은 43%부터. "
          "예전 순서(인기·나이 → +SID → +매칭 → +레벨)로 쌓으면 SID 몫이 H +1.83 · R +1.88로 보였지만, 그 안에 카테고리 정보가 섞여 있었다.")
d.frame(s, "09", CH["09"], f"카테고리 +{CATG['H']:.2f}, 그 위에 SID +{SIDC['H']:.2f} (H) · +{SIDC['R']:.2f}%p (R)",
        "SID를 안 쓰는 항을 먼저 쌓고, 그 위에 SID를 더했다 (test Top-1 %)")
for k, (r, col) in enumerate([("H", "brand-blue"), ("R", "brand-purple")]):
    x = MARGIN + k * 884
    sub(s, f"Waterfall {r} heading", x, 290, 800, f"실험 {r}", color=col, size=26)
    waterfall(s, f"Waterfall {r}", x, 360, 844, 500,
              [("인기·나이", POPAGE[r]), ("+카테고리\n(SID 없음)", CATG[r]), ("+SID\n(레벨 포함)", SIDC[r]),
               ("최종", M["GK"][r])],
              43.0, 46.6, [43, 44, 45, 46], col)
text(s, "Waterfall note", MARGIN, 920, 1728, 32, "세로축은 43%부터 · SID 몫은 seed 3개 × H · R 6번 모두 + · c1 = 원래 카테고리 (SID가 만든 정보 아님)",
     "caption", "steel", one_line=True)

# ════════ 20. 정리: 지난 미팅 → 지금 ════════
s = d.new("지난 미팅의 SID 몫은 '결합 + 나이 − 인기만'(나이 효과 포함), 지금은 '최종 − 인기·나이·카테고리'(나이 · 카테고리 효과 제외)라 지금 쪽이 훨씬 엄격한 비교다.")
d.frame(s, "09", CH["09"], "지난 미팅보다 SID 없는 점수도, 최종도 올랐다",
        "SID 없는 점수와 SID를 넣은 최종 (test Top-1 %, 3-seed)")
for k, r in enumerate(["H", "R"]):
    x = MARGIN + k * 884
    sub(s, f"Past now {r} heading", x, 300, 800, f"실험 {r}", color=COL[r], size=26)
    vbars(s, f"Past now {r}", x, 390, 844, 440, ["SID 없음", "SID 포함 최종"],
          [("past", [PAST_POP[r], PAST_FUSED[r]]), ("now", [M["PC"][r], M["GK"][r]])],
          46.6, [42, 43, 44, 45, 46], ymin=42, bw_max=110)
    text(s, f"Past now {r} gain", x + 52, 880, 792, 32,
         f"SID 몫  지난 +{PAST_FUSED[r] - PAST_POP[r]:.2f}%p (나이 포함)  →  지금 +{SIDC[r]:.2f}%p (나이 · 카테고리 제외)",
         "caption", "charcoal", weight=600, one_line=True)
legend(s, "Past now legend", MARGIN + 52, 930, [("past", "지난 미팅: 인기만 → 결합 + 나이 (24h)"),
                                              ("now", "지금: 인기 + 나이 + 카테고리 → 최종 (12h)")])

# ════════ 21. 정리: 얼마나 큰가 ════════
s = d.new("Top-1 표준오차 = sqrt(p(1−p)/n), p ≈ 0.45, n ≈ 122,600 → 약 0.14%p.")
d.frame(s, "09", CH["09"], "SID는 NRMS보다 크게 보태지만, 카테고리 위에선 +0.4 ~ 0.75%p",
        "더했을 때 오르는 만큼 (test Top-1 %p) · 파랑 = H, 보라 = R, 회색 = NRMS")
yy = hbars2(s, "Gain bars", MARGIN, 300, 1000,
            [("—", "인기 · 나이 위에"),
             ("오리지널 NRMS (제목 단어)", NRMS_PA - POPAGE["H"], None, False),
             ("SID Transformer", STEP["H"][0], STEP["R"][0], False),
             ("카테고리 비율 (SID 없음)", CATG["H"], CATG["R"], False),
             ("—", "인기 · 나이 + 카테고리 위에"),
             ("SID (레벨 포함, 최종)", SIDC["H"], SIDC["R"], True)],
            1.8, row_h=88, label_w=440, val_w=130, bar_h=28, fmt="+{:.2f}%p")
x0 = MARGIN + 1080
sub(s, "Size heading", x0, 310, 640, "크기 읽기", color="ink")
bullets(s, "Size points", x0, 360, 648, 520,
        [f"인기 · 나이 위에서 SID +{STEP['H'][0]:.2f}, NRMS +{NRMS_PA - POPAGE['H']:.2f}%p — **약 7배**",
         "하지만 그 몫의 **절반 이상은 카테고리**와 겹친다 (c1 = 원래 카테고리)",
         f"카테고리 위 SID 몫 +{SIDC['H']:.2f} · +{SIDC['R']:.2f}%p — 표준오차 약 0.14%p의 **3 ~ 5배**",
         "seed 3개 × H · R, validation · test **모두 +**",
         "표준 텍스트 모델(NRMS)도 인기 위에 거의 못 보태는 데이터"],
        "body", gap=16)
text(s, "Gain note", MARGIN, yy + 40, 1000, 64, "NRMS는 SID를 안 써서 하나 (H 행으로 평가)", "caption", "steel")

# ════════ 22. 정리: 시도 표 ════════
s = d.new("사건인기: 기사 인기도와 겹친다. 전체 history: 평균 300개 이상, 오래된 클릭이 잡음.")
d.frame(s, "09", CH["09"], "창 12시간 · 카테고리 비율 · 레벨 가중치가 남았다",
        "단계 순서대로 정리한 test Top-1 변화 (%p, 3-seed, 표시 없으면 12시간 창) · 파란 줄 = 최종 조합에 들어간 것")
D = lambda a, b, r: M[b][r] - M[a][r]
table(s, "Try table", MARGIN, 280, [100, 520, 290, 220, 220, 378], 47,
      [["단계", "시도", "무엇과 비교", "H", "R", "판단"],
       ["1", "인기도 창 24 → 12시간", "+SID (24h)", f"+{M['A']['H'] - A24['H']:.2f}", f"+{M['A']['R'] - A24['R']:.2f}", "도움 · validation 최고"],
       ["2", "+ 사건인기 (아이디어 1)", "+SID (24h)", "0.00", f"{B24['R'] - A24['R']:+.2f}", "효과 없음"],
       ["2", "+ 매칭 (아이디어 2)", "+SID", f"+{STEP['H'][1]:.2f}", f"+{STEP['R'][1]:.2f}", "도움 · 대부분 카테고리 몫"],
       ["4", "매칭에 전체 history", "+SID +매칭(50개)", f"{M['HALL']['H'] - M['C']['H']:+.2f}", f"{M['HALL']['R'] - M['C']['R']:+.2f}", "오히려 낮음 · 6번 모두"],
       ["5", "+ 사건인기 (자기 클릭 뺀 것)", "+매칭", "0.00", "0.00", "6번 모두 가중치 0"],
       ["5", "+ 사건인기 × 매칭", "+매칭", f"{D('C', 'F4', 'H'):+.2f}", f"{D('C', 'F4', 'R'):+.2f}", "효과 없음"],
       ["5", "매칭을 최근 50 + 이전으로 분할", "+매칭", f"{D('C', 'E', 'H'):+.2f}", f"{D('C', 'E', 'R'):+.2f}", "오차 수준"],
       ["7", "+ 레벨 (매칭 없이)", "+SID", f"+{D('A', 'G0', 'H'):.2f}", f"+{D('A', 'G0', 'R'):.2f}", "도움"],
       ["7", "+ 레벨 (매칭 뒤에)", "+매칭", f"+{D('C', 'G', 'H'):.2f}", f"+{D('C', 'G', 'R'):.2f}", "도움 · 6번 모두 상승"],
       ["8", "매칭 → 카테고리 비율", "+매칭", f"+{D('C', 'K', 'H'):.2f}", f"+{D('C', 'K', 'R'):.2f}", "도움 · 6번 모두 상승"],
       ["8", "+ 레벨 (카테고리 뒤에) = 최종", "예전 최종", f"+{D('G', 'GK', 'H'):.2f}", f"+{D('G', 'GK', 'R'):.2f}", "도움"],
       ["—", "인기 · 나이를 학습에 넣기 (지난 미팅)", "사후 결합 대비", "더 낮음", "더 낮음", "사후 결합 유지"]],
      highlight_rows=(1, 10, 11), align=["c", "l", "l", "r", "r", "l"], bold_cols=(1,))
text(s, "Try note", MARGIN, 910, 1728, 32, "(24h) 표시만 24시간 창, 나머지는 12시간 창 · 모두 seed 3개 평균",
     "footer", "muted", one_line=True)

# ════════ 23. 정리: 고른 가중치 ════════
s = d.new("가중치는 seed별 · H/R별로 따로 골랐다. 값은 6번(seed 3 × H · R)의 범위.")
d.frame(s, "09", CH["09"], "고른 가중치가 데이터에 대해 말해 주는 것",
        "validation Top-1이 가장 높은 값을 골랐다 (동점이면 작은 값)")
table(s, "Weight table", MARGIN, 296, [330, 420, 978], 108,
      [["값", "뽑힌 값", "뜻"],
       ["인기도 창", "12시간", "기사는 발행 후 12시간에 평생 클릭의 91%를 받는다"],
       ["나이 가중치 μ", "H −0.5 ~ −1 · R 0 ~ −0.5\n(최종 기준)", "음수 = 새 기사 우대. 12시간 창에서는\n인기도가 그 역할을 많이 맡는다"],
       ["카테고리 비율의 τ", "336시간 (H)\n168 ~ 720 (R)", "1 ~ 4주 전 클릭까지 보되 오래된 것은 조금 덜 —\n꾸준한 분야 취향이 맞는다"],
       ["매칭의 사건 부분", "효과 +0.02 · +0.09", "같은 사건이 history에 있는 정답이 1/3뿐 —\n사건 단위 개인화는 신호가 약하다"],
       ["레벨 가중치 a2 · a3", "a2 0.75 (H · R)\na3 0 ~ 0.25", "**c3는 거의 버린다** — c3는 순위에 잡음에 가깝다\nc2도 조금 줄인다"]],
      highlight_rows=(5,), align=["l", "l", "l"], bold_cols=(0,))

# ════════ 24. 정리: H vs R ════════
s = d.new("H와 R은 1pos4neg 행이 약 0.1% 달라 짝지은 비교가 아니다 — 차이의 표준오차는 약 0.2%p. 예전 최종(매칭)에서는 R − H = +0.13%p였다. "
          "카테고리 위 SID 몫도 R이 크다 (test H +0.40 · R +0.75, validation +0.63 · +0.87).")
d.frame(s, "09", CH["09"], "R이 조금 높지만 성능만으로 고르기엔 작다",
        "조합별 seed 3개 test Top-1 (○ seed별 · ● 평균)")
dotplot(s, "HR dots", MARGIN, 300, 1100,
        [("+SID · H", SEEDS["A"]["H"], "H"), ("+SID · R", SEEDS["A"]["R"], "R"),
         ("+카테고리 · H", SEEDS["K"]["H"], "H"), ("+카테고리 · R", SEEDS["K"]["R"], "R"),
         ("최종 · H", SEEDS["GK"]["H"], "H"), ("최종 · R", SEEDS["GK"]["R"], "R")],
        44.4, 46.5, [44.5, 45, 45.5, 46], row_h=88, label_w=290)
x0 = MARGIN + 1170


def spread(v):
    return f"{max(v) - min(v):.2f} · {stdev(v):.2f}"


table(s, "HR table", x0, 300, [218, 170, 170], 64,
      [["범위 · 표준편차", "H", "R"]] +
      [[lab, spread(SEEDS[k]["H"]), spread(SEEDS[k]["R"])] for lab, k in
       [("+SID", "A"), ("+카테고리", "K"), ("최종", "GK"), ("예전 최종", "G"), ("TIGER", "TIGER")]],
      highlight_rows=(3,), align=["l", "r", "r"], bold_cols=(0,))
bullets(s, "HR points", x0, 720, 558, 240,
        [f"최종 R − H = **{HR:+.2f}%p** (validation +0.23)",
         "차이 표준오차 약 0.2%p의 2배 안팎",
         "**성능만으로 확정하긴 작다** → 해석 · 사건 일관성도 함께"],
        "body", gap=12)

# ════════ 25. 결론 ════════
s = d.new()
d.frame(s, "09", CH["09"], "SID는 인기 · 카테고리 위에서 작지만 꾸준히 보탠다",
        "결론 세 가지와 다음 단계")
cols = [("1. 단독으로 가장 높다", [f"SID Transformer H **{M['T']['H']:.2f}** · R **{M['T']['R']:.2f}%**",
                                 f"NRMS {M['NRMS']['H']:.2f}% · TIGER {M['TIGER']['H']:.2f} · {M['TIGER']['R']:.2f}%",
                                 "후보 고르기 학습이 핵심"]),
        ("2. 카테고리 위 +0.4 ~ 0.75%p", [f"H {M['PC']['H']:.2f} → **{M['GK']['H']:.2f}%**",
                                       f"R {M['PC']['R']:.2f} → **{M['GK']['R']:.2f}%**",
                                       f"카테고리 비율만 +{CATG['H']:.2f}%p (SID 없음)",
                                       "매칭 효과도 대부분 카테고리"]),
        ("3. 무엇을 쓸지 정리됨", ["인기도 창 **12시간**",
                               "매칭 대신 **카테고리 비율**",
                               "**c3는 거의 0** · 사건인기 빼기"])]
for i, (h, items) in enumerate(cols):
    x = MARGIN + i * 592
    hline(s, f"Takeaway rule {i+1}", x, 300, 544, color="brand-blue" if i == 0 else "hairline", width_px=3)
    text(s, f"Takeaway heading {i+1}", x, 322, 544, 40, h, "heading-md", "brand-blue-deep", size=30, one_line=True)
    bullets(s, f"Takeaway list {i+1}", x, 380, 544, 200, items, "body", gap=10)
sub(s, "Next heading", MARGIN, 630, 900, "다음 단계", color="ink", size=26)
for i, (t, st) in enumerate([("MIND에서 H · R부터 같은 순서로 재현 (NRMS · TIGER · 인기 · 매칭 · 레벨)", "가이드 전달함"),
                             ("인기 · 매칭 · 레벨 가중치 코드를 여민 저장소로 통합", "안내 전달함"),
                             ("H와 R 중 하나로 결정 (성능 외 기준)", "논의 필요"),
                             ("SID가 카테고리 이상을 담는지: c3를 뺀 SID · c2 개선", "제안")]):
    y = 684 + i * 62
    rect(s, f"Next {i+1} box", MARGIN, y + 11, 22, 22, fill="canvas", line="k-amber-line", radius=4, line_w=2)
    text(s, f"Next {i+1}", MARGIN + 38, y, 1360, 44, t, "body", "charcoal", anchor="m", one_line=True)
    text(s, f"Next {i+1} status", 1500, y, 324, 44, st, "caption", "steel", anchor="m", align="r", one_line=True)

# ════════ 26. 감사 ════════
s = d.new()
text(s, "Thanks title", MARGIN, 420, 1728, 130, "들어주셔서 감사합니다", "section-title", "ink")
text(s, "Thanks subtitle", MARGIN, 570, 1728, 44,
     "EB-NeRD 최종 결과 — 지난 미팅 이후 여덟 단계 · 인기 · 최신성 결합 · NRMS · TIGER 비교",
     "body-lg", "steel", one_line=True)
d.footer(s, "코드: github.com/minji1217/SID_Project (claude/preprocess-fixed-cluster) · 문서 reports/v2_최종결과_정리.html")

# ════════ 저장·점검 ════════
d.save(OUT)
probs = check(OUT)
print(f"저장: {OUT}  ({d.n}장)")
for w_ in WARNINGS + probs:
    print("  !", w_)
if d.n != TOTAL:
    print(f"  ! 장 수 {d.n} ≠ TOTAL {TOTAL}")
