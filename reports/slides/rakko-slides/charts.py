"""랏코 도표 · 블록 헬퍼 (rakko.py 위에서 동작).

좌표 · 크기는 모두 1920×1080 캔버스의 px. 색은 rakko 토큰 이름("brand-blue")이나
아래 SERIES 의 계열 키("a", "b", …)를 쓴다. 계열 색은 덱 전체에서 한 번 정하면 바꾸지 않는다.

    from rakko import Deck, MARGIN, check, WARNINGS
    from charts import vbars, hbars, hbars_pair, dbars, dotplot, waterfall, lines, stat, takeaway, legend
"""
from __future__ import annotations

from statistics import mean

from rakko import arrow, chip, dot, hline, rect, text, text_width

# 계열 색 (실험 · 모델마다 한 색). 덱마다 바꿔 쓰려면 SERIES.update({...}).
SERIES = {"a": "brand-blue", "b": "brand-purple", "c": "stone", "light": "brand-cyan", "soft": "hairline",
          "warn": "error"}


def col(k: str) -> str:
    """계열 키 → 색 토큰. 토큰 이름을 그대로 넘겨도 된다."""
    return SERIES.get(k, k)


# ── 글 블록 ────────────────────────────────────────────────────
def sub(s, name, x, y, w, t, color="brand-blue-deep", size=26):
    """작은 소제목 한 줄."""
    return text(s, name, x, y, w, 40, t, "card-title", color, size=size, one_line=True)


def bullets(s, name, x, y, w, h, items, style="body", gap=14):
    """글머리 목록. **굵게** · [[굵게 파랑]] 표시를 쓸 수 있다."""
    return text(s, name, x, y, w, h, items, style, "charcoal", bullets=True, gap=gap)


def stat(s, name, x, y, w, big, label, note, color="brand-blue", size=64):
    """큰 숫자 카드: 위 선 + 숫자 + 라벨 + 설명(문자열, '\\n' 줄바꿈, 또는 목록)."""
    hline(s, f"{name} rule", x, y, w, color=color, width_px=3)
    text(s, f"{name} value", x, y + 24, w, 90, big, "stat-lg", color, size=size, one_line=True)
    text(s, f"{name} label", x, y + 120, w, 36, label, "card-title", "ink", size=24, weight=700, one_line=True)
    text(s, f"{name} note", x, y + 162, w, 64, note if isinstance(note, list) else note.split("\n"), "caption", "steel")


def takeaway(s, name, x, y, w, t):
    """슬라이드 아래 한 줄 결론 (파란 왼쪽 띠)."""
    rect(s, f"{name} bar", x, y, 6, 44, fill="brand-blue", radius=2)
    text(s, name, x + 22, y, w - 22, 44, t, "body", "ink", anchor="m", weight=600, one_line=True)


def legend(s, name, x, y, items, size=20):
    """범례 한 줄. items: [(계열 키 또는 색 토큰, 라벨)]"""
    for i, (k, lab) in enumerate(items):
        rect(s, f"{name} swatch {i}", x, y + 6, 18, 18, fill=col(k), radius=4)
        text(s, f"{name} label {i}", x + 26, y, 600, 30, lab, "caption", "charcoal", size=size, weight=600,
             anchor="m", lh=1.0)
        x += 26 + text_width(lab, size, 600) + 36


# ── 도표 ──────────────────────────────────────────────────────
def vbars(s, name, x, y, w, h, cats, series, ymax, ticks, ymin=0, ref=None, ref_label="", fmt="{:.2f}",
          bw_max=72, cat_size=20, cat_h=40, val_size=18):
    """세로 묶음 막대. series: [(계열 키, 값 목록)] — 값이 None 이면 그 막대만 뺀다.
    범주 이름에 '\\n'을 넣으면 두 줄. ymin > 0 이면 축을 자르고 '세로축은 …부터'를 적는다."""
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
            rect(s, f"{name} bar {gi} {n}", bx, Y(v), bw, base - Y(v), fill=col(n),
                 line="stone" if col(n) == "hairline" else None)
            text(s, f"{name} value {gi} {n}", bx - 30, Y(v) - 30, bw + 60, 28, fmt.format(v), "footer", "ink",
                 align="c", weight=600, size=val_size, one_line=True)
        text(s, f"{name} category {gi}", px + gi * gw, base + 8, gw, cat_h - 8, c.split("\n"), "caption", "charcoal",
             align="c", size=cat_size, weight=600, lh=1.25)
    hline(s, f"{name} axis", px, base, pw, color="steel", width_px=2)
    if ymin > 0:
        text(s, f"{name} cut note", px, y - 34, pw, 28, f"세로축은 {ymin:g}부터", "footer", "muted", align="r")


def hbars(s, name, x, y, w, rows, xmax, row_h=60, label_w=560, val_w=150, bar_h=30, fmt="{:.2f}%"):
    """가로 막대. rows: (라벨, 값, 계열 키, 굵게) 또는 ('—', 소제목). 반환: 끝 y."""
    bx, bwmax = x + label_w, w - label_w - val_w
    yy = y
    for i, r in enumerate(rows):
        if r[0] == "—":
            text(s, f"{name} group {i}", x, yy + 8, w, 32, r[1], "caption", "steel", weight=700, one_line=True)
            hline(s, f"{name} group rule {i}", x, yy + row_h - 6, w, color="hairline-soft")
            yy += row_h
            continue
        lab, v, k, strong = r
        text(s, f"{name} label {i}", x, yy, label_w - 24, row_h, lab, "body", "ink" if strong else "charcoal",
             anchor="m", weight=700 if strong else 400, size=22, one_line=True)
        bw = v / xmax * bwmax
        rect(s, f"{name} bar {i}", bx, yy + (row_h - bar_h) / 2, bw, bar_h, fill=col(k), radius=4)
        text(s, f"{name} value {i}", bx + bw + 12, yy, val_w, row_h, fmt.format(v), "body",
             "ink", anchor="m", weight=700 if strong else 500, size=22, one_line=True)
        yy += row_h
    rect(s, f"{name} axis", bx - 1, y, 2, yy - y, fill="steel")
    return yy


def hbars_pair(s, name, x, y, w, rows, xmax, keys=("a", "b"), single="c", row_h=60, label_w=560, val_w=150,
               bar_h=20, fmt="{:.2f}%"):
    """항목마다 두 계열(예: 실험 A · B)을 위아래 두 줄 막대로. rows: (라벨, 값1, 값2, 굵게) 또는 ('—', 소제목).
    값2 가 None 이면 계열과 무관한 항목으로 보고 single 색 막대 하나만 그린다. 반환: 끝 y."""
    bx, bwmax = x + label_w, w - label_w - val_w
    yy = y
    for i, r in enumerate(rows):
        if r[0] == "—":
            text(s, f"{name} group {i}", x, yy + 8, w, 32, r[1], "caption", "steel", weight=700, one_line=True)
            hline(s, f"{name} group rule {i}", x, yy + row_h - 6, w, color="hairline-soft")
            yy += row_h
            continue
        lab, v1, v2, strong = r
        text(s, f"{name} label {i}", x, yy, label_w - 24, row_h, lab, "body", "ink" if strong else "charcoal",
             anchor="m", weight=700 if strong else 400, size=22, one_line=True)
        top = yy + (row_h - 2 * bar_h - 4) / 2
        bars = [(v1, single)] if v2 is None else [(v1, keys[0]), (v2, keys[1])]
        for k, (v, kk) in enumerate(bars):
            by = top + bar_h / 2 if v2 is None else top + k * (bar_h + 4)
            bh = bar_h + 4 if v2 is None else bar_h
            bw = v / xmax * bwmax
            rect(s, f"{name} bar {i} {k}", bx, by, bw, bh, fill=col(kk), radius=3)
            text(s, f"{name} value {i} {k}", bx + bw + 10, by - 5, val_w, bh + 10, fmt.format(v), "footer",
                 "ink", anchor="m", weight=700 if strong else 500, one_line=True)
        yy += row_h
    rect(s, f"{name} axis", bx - 1, y, 2, yy - y, fill="steel")
    return yy


def dbars(s, name, x, y, w, rows, lim, keys=("a", "b"), row_h=64, label_w=520, band=None, ticks=()):
    """0을 가운데 둔 변화량 막대(두 계열). rows: (라벨, 값1, 값2, 굵게). band = ±오차 띠 폭. 반환: 끝 y."""
    px, pw = x + label_w, w - label_w
    X = lambda v: px + (v + lim) / (2 * lim) * pw
    top, bot = y, y + row_h * len(rows)
    if band:
        rect(s, f"{name} band", X(-band), top, X(band) - X(-band), bot - top, fill="surface")
        text(s, f"{name} band label", X(-band) - 80, bot + 40, X(band) - X(-band) + 160, 28,
             f"회색 띠 = ±{band:g} (오차)", "footer", "steel", align="c", one_line=True)
    for t in ticks:
        text(s, f"{name} tick {t}", X(t) - 40, bot + 6, 80, 28, f"{t:+g}" if t else "0", "footer", "muted",
             align="c")
    for i, (lab, v1, v2, strong) in enumerate(rows):
        yy = y + i * row_h
        text(s, f"{name} label {i}", x, yy, label_w - 24, row_h, lab, "body", "ink" if strong else "charcoal",
             anchor="m", size=22, weight=700 if strong else 400, one_line=True)
        for k, (v, kk) in enumerate([(v1, keys[0]), (v2, keys[1])]):
            by = yy + 12 + k * 22
            x0, x1 = sorted([X(0), X(v)])
            rect(s, f"{name} bar {i} {k}", x0, by, max(x1 - x0, 3), 18, fill=col(kk), radius=3)
            tx = X(v) + 10 if v >= 0 else X(v) - 110
            text(s, f"{name} value {i} {k}", tx, by - 6, 100, 30, f"{v:+.2f}", "footer", "ink",
                 align="l" if v >= 0 else "r", weight=600, one_line=True)
        hline(s, f"{name} row rule {i}", x, yy + row_h, w, color="hairline-soft")
    rect(s, f"{name} zero", X(0) - 1, top, 2, bot - top, fill="steel")
    return bot


def dotplot(s, name, x, y, w, rows, xmin, xmax, ticks, row_h=70, label_w=260):
    """반복 실행(seed 등)별 점 + 평균. rows: (라벨, 값 목록, 계열 키). 반환: 끝 y."""
    px, pw = x + label_w, w - label_w - 20
    X = lambda v: px + (v - xmin) / (xmax - xmin) * pw
    bot = y + row_h * len(rows)
    for t in ticks:
        rect(s, f"{name} grid {t}", X(t), y, 1, bot - y, fill="hairline-soft")
        text(s, f"{name} tick {t}", X(t) - 40, bot + 8, 80, 28, f"{t:g}", "footer", "muted", align="c")
    for i, (lab, vals, k) in enumerate(rows):
        cy = y + i * row_h + row_h / 2
        text(s, f"{name} label {i}", x, cy - 20, label_w - 20, 40, lab, "body", "ink", anchor="m", size=22,
             weight=600, one_line=True)
        hline(s, f"{name} rule {i}", px, cy, pw, color="hairline-soft")
        for j, v in enumerate(vals):
            dot(s, f"{name} seed {i} {j}", X(v), cy, 9, fill="canvas", line=col(k), line_w=2.5)
        m = mean(vals)
        dot(s, f"{name} mean {i}", X(m), cy, 12, fill=col(k), line=col(k))
        text(s, f"{name} mean label {i}", X(m) - 60, cy - 46, 120, 28, f"{m:.2f}", "footer", "ink", align="c",
             weight=700, one_line=True)
    return bot


def waterfall(s, name, x, y, w, h, steps, ymin, ymax, ticks, color="brand-blue", step_fill="brand-cyan"):
    """출발값 → 더한 몫들 → 합계. steps: [(라벨, 값)] — 첫째 = 출발, 가운데 = 더한 몫, 마지막 = 합계."""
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
    cum, prev = 0.0, None
    for i, (lab, v) in enumerate(steps):
        bx = px + i * gw + (gw - bw) / 2
        if i == 0:
            lo, hi, fill, lbl = ymin, v, "stone", f"{v:.2f}"
            cum = v
        elif i == n - 1:
            lo, hi, fill, lbl = ymin, v, col(color), f"{v:.2f}"
        else:
            lo, hi, fill, lbl = cum, cum + v, col(step_fill), f"+{v:.2f}"
            cum += v
        rect(s, f"{name} bar {i}", bx, Y(hi), bw, Y(lo) - Y(hi), fill=fill,
             line=None if i in (0, n - 1) else col(color), line_w=1.5)
        text(s, f"{name} value {i}", bx - 40, Y(hi) - 34, bw + 80, 30, lbl, "caption", "ink", align="c",
             weight=700 if i in (0, n - 1) else 600, one_line=True)
        if prev is not None:
            hline(s, f"{name} link {i}", prev[0], Y(prev[1]) - 1, bx - prev[0], color="steel")
        prev = (bx + bw, hi)
        text(s, f"{name} category {i}", px + i * gw - 6, base + 10, gw + 12, 60, lab.split("\n"), "footer",
             "charcoal", align="c", weight=600, lh=1.25)
    hline(s, f"{name} axis", px, base, pw, color="steel", width_px=2)


def lines(s, name, x, y, w, h, xs, series, ymin, ymax, ticks, hi=None, xlabel="", label_dy=None, fmt="{:.2f}"):
    """같은 간격 x 범주 꺾은선 여러 개. series: [(계열 키, 값 목록)]. hi = 강조할 x 인덱스(띠 + 값 표시)."""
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
        text(s, f"{name} x {i}", X(i) - 32, y + ph + 8, 64, 28, f"{lab:g}" if isinstance(lab, (int, float)) else str(lab),
             "footer", "ink" if i == hi else "steel", align="c", weight=700 if i == hi else 400)
    text(s, f"{name} x label", px, y + ph + 34, pw, 28, xlabel, "footer", "steel", align="c")
    for k, (kk, ys) in enumerate(series):
        arrow(s, f"{name} line {k}", [(X(i), Y(v)) for i, v in enumerate(ys)], color=col(kk), width_pt=2.5,
              head=False)
        for i, v in enumerate(ys):
            big = i == hi
            dot(s, f"{name} point {k} {i}", X(i), Y(v), 9 if big else 5, fill=col(kk) if big else "canvas",
                line=col(kk), line_w=2)
        if hi is not None:
            dy = (label_dy or [-46] * len(series))[k]
            text(s, f"{name} highlight {k}", X(hi) - 80, Y(ys[hi]) + dy, 160, 30, fmt.format(ys[hi]), "caption",
                 "ink", align="c", weight=700, one_line=True)
    hline(s, f"{name} axis", px, y + ph, pw, color="steel", width_px=2)


def stepcard(s, name, x, y, w, h, no, title, desc, tags=()):
    """번호 단계 카드 (흰 카드 + 꼬리표). tags: [(글자, chip 종류: gray·blue·green·amber·purple·red)]"""
    rect(s, f"{name} card", x, y, w, h, fill="canvas", line="hairline", radius=16)
    text(s, f"{name} title", x + 24, y + 20, w - 48, 36, f"{no}. {title}", "card-title", "brand-blue-deep",
         size=24, weight=700, one_line=True)
    text(s, f"{name} desc", x + 24, y + 62, w - 48, h - 120, desc, "footer", "slate", size=19)
    tx = x + 24
    for t, kind in tags:
        _, tw = chip(s, f"{name} tag {t}", tx, y + h - 50, t, kind, h=32, size=18, padx=14, radius=16)
        tx += tw + 8
