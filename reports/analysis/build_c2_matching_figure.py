"""c2 확률 vs 매칭 진단 요약 그림 (HTML + PNG). 숫자는 AWS 진단 출력에서 옮겨 적은 값 (test, seed 3개 평균).

    python reports/analysis/build_c2_matching_figure.py
→ reports/c2_매칭_진단.html, reports/c2_매칭_진단.png
"""
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
H, R = "#4C7BF4", "#6E56CF"
INK, CHAR, STEEL, MUTED, HAIR = "#14181F", "#2E3440", "#5B6577", "#8A93A3", "#D5DAE1"
GOOD, SAME, BAD = "#2E9E6B", "#C9CED6", "#E06C5A"

# ---- 숫자 (test, seed 3개 평균, H · R)
CORR = [("c2 확률 vs 매칭", 0.079, -0.019), ("c2 확률 vs train 정답 수(사건별)", 0.301, 0.205), ("c1+c2 확률 vs 매칭", 0.324, 0.323)]
AUC = [("매칭", 0.550, 0.549), ("c2 확률", 0.546, 0.547)]
# test Top-1 (%), seed 3개 평균. 인기 창 12시간
TOP1 = [("Transformer만", 27.67, 27.51), ("인기 · 나이만", 43.88, 43.91), ("인기 · 나이 + SID", 44.78, 44.86)]
FIX = {"H": (44.4, 15.5, 40.1), "R": (48.8, 15.5, 35.8)}   # c2 가 틀린 쌍에서 매칭이 정답 쪽 · 같음 · 오답 쪽 (%)
# ⑤ 매칭 효과 나누기 (matching_nu_split.py, seed 평균, %p): (사건 몫, c1 몫) — 합 = 전체
SPLIT = {"test": {"H": (0.02, 0.68, 0.71), "R": (0.09, 0.52, 0.61)}, "validation": {"H": (0.09, 0.77, 0.86), "R": (0.12, 0.54, 0.66)}}   # 사건, c1, 전체 (출력값 그대로)
# 정답 · 오답 후보의 사건이 history 에 있던 비율 (%), 사건 비율 행 안 AUC (history_event_signal.py, test)
EVH = {"H": (29.4, 24.8, 0.525), "R": (36.0, 30.4, 0.530)}
# ⑥ SID 없는 기준선 (category_final.py, seed 평균 Top-1 %): 인기·나이만, 인기·나이+카테고리(SID 없음), +SID, +카테고리, 최종
BASE = {"test": {"H": (43.88, 45.50, 44.78, 45.81, 45.90), "R": (43.91, 45.53, 44.86, 46.02, 46.27)},
        "validation": {"H": (43.32, 45.33, 44.29, 45.61, 45.95), "R": (43.31, 45.31, 44.41, 45.77, 46.18)}}
SIDG = {"H": 0.40, "R": 0.75}        # 최종 − 인기·나이+카테고리 (test, 출력값 그대로; 반올림 값끼리 빼면 0.01 차이 날 수 있음)
CAT = "#F2A93B"


def t(x, y, s, size=18, w=500, c=CHAR, a="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'


def corr_svg():
    W, x0, x1, vmin, vmax = 700, 270, 660, -0.1, 0.4
    X = lambda v: x0 + (v - vmin) / (vmax - vmin) * (x1 - x0)
    g = []
    for v in (-0.1, 0, 0.1, 0.2, 0.3, 0.4):
        g.append(f'<line x1="{X(v):.1f}" y1="20" x2="{X(v):.1f}" y2="300" stroke="{HAIR if v else STEEL}" stroke-width="{1 if v else 1.5}"/>')
        g.append(t(X(v), 322, f"{v:+.1f}" if v else "0", 15, 500, MUTED, "middle"))
    for i, (name, h, r) in enumerate(CORR):
        y = 30 + i * 92
        g.append(t(x0 - 14, y + 36, name, 17, 600, INK, "end"))
        for j, (v, col) in enumerate(((h, H), (r, R))):
            yy = y + j * 34
            xa, xb = sorted((X(0), X(v)))
            g.append(f'<rect x="{xa:.1f}" y="{yy}" width="{max(xb - xa, 2):.1f}" height="26" rx="4" fill="{col}"/>')
            g.append(t(xb + 8, yy + 19, f"{round(v + 1e-9, 2):+.2f}", 16, 700, col))
    return f'<svg viewBox="0 0 {W} 335" width="100%">{"".join(g)}</svg>'


def auc_svg():
    W, y0, y1, vmin, vmax = 560, 250, 30, 0.50, 0.56
    Y = lambda v: y0 - (v - vmin) / (vmax - vmin) * (y0 - y1)
    g = []
    for v in (0.50, 0.52, 0.54, 0.56):
        g.append(f'<line x1="70" y1="{Y(v):.1f}" x2="540" y2="{Y(v):.1f}" stroke="{HAIR}"/>')
        g.append(t(60, Y(v) + 5, f"{v:.2f}", 15, 500, MUTED, "end"))
    for i, (name, h, r) in enumerate(AUC):
        cx = 190 + i * 230
        for j, (v, col) in enumerate(((h, H), (r, R))):
            x = cx - 62 + j * 66
            g.append(f'<rect x="{x}" y="{Y(v):.1f}" width="58" height="{y0 - Y(v):.1f}" rx="4" fill="{col}"/>')
            g.append(t(x + 29, Y(v) - 8, f"{v:.3f}", 15, 700, col, "middle"))
        g.append(t(cx, y0 + 30, name, 17, 600, INK, "middle"))
    g.append(t(70, 18, "세로축은 0.50(무작위)부터", 14, 500, MUTED))
    return f'<svg viewBox="0 0 {W} 290" width="100%">{"".join(g)}</svg>'


def top1_svg():
    W, y0, y1, vmax = 700, 260, 40, 50
    Y = lambda v: y0 - v / vmax * (y0 - y1)
    g = []
    for v in (0, 10, 20, 30, 40, 50):
        g.append(f'<line x1="70" y1="{Y(v):.1f}" x2="690" y2="{Y(v):.1f}" stroke="{HAIR if v else STEEL}"/>')
        g.append(t(60, Y(v) + 5, f"{v}", 15, 500, MUTED, "end"))
    g.append(f'<line x1="70" y1="{Y(20):.1f}" x2="690" y2="{Y(20):.1f}" stroke="{BAD}" stroke-dasharray="6 5" stroke-width="1.5"/>')
    g.append(t(690, Y(20) - 7, "무작위 20", 14, 600, BAD, "end"))
    for i, (name, h, r) in enumerate(TOP1):
        cx = 165 + i * 185
        for j, (v, col) in enumerate(((h, H), (r, R))):
            x = cx - 56 + j * 58
            g.append(f'<rect x="{x}" y="{Y(v):.1f}" width="52" height="{y0 - Y(v):.1f}" rx="4" fill="{col}"/>')
            g.append(t(x + 26, Y(v) - 8, f"{v:.1f}", 15, 700, col, "middle"))
        g.append(t(cx, y0 + 28, name, 16, 600, INK, "middle"))
    return f'<svg viewBox="0 0 {W} 300" width="100%">{"".join(g)}</svg>'


def fix_svg():
    W, x0, x1 = 700, 60, 680
    g = []
    for i, (name, col) in enumerate((("H", H), ("R", R))):
        y = 20 + i * 64
        g.append(t(x0 - 14, y + 30, name, 19, 800, col, "end"))
        x = x0
        for v, c, lab in zip(FIX[name], (GOOD, SAME, BAD), ("정답 쪽", "같음", "오답 쪽")):
            w = v / 100 * (x1 - x0)
            g.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="44" fill="{c}"/>')
            tc = "#FFFFFF" if c != SAME else CHAR
            g.append(t(x + w / 2, y + 28, f"{lab} {v:.0f}%" if w > 120 else f"{v:.0f}%", 16, 700, tc, "middle"))
            x += w
    return f'<svg viewBox="0 0 {W} 150" width="100%">{"".join(g)}</svg>'


def split_svg():
    """매칭 효과 = 사건 몫 + c1 몫 (가로 누적 막대)."""
    W, x0, x1, vmax = 760, 190, 700, 1.0
    X = lambda v: x0 + v / vmax * (x1 - x0)
    g = []
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        g.append(f'<line x1="{X(v):.1f}" y1="12" x2="{X(v):.1f}" y2="292" stroke="{HAIR if v else STEEL}"/>')
        g.append(t(X(v), 314, f"+{v:.2f}" if v else "0", 14, 500, MUTED, "middle"))
    y = 18
    for sp in ("test", "validation"):
        g.append(t(14, y + 20, sp, 17, 800, INK))
        for run, col in (("H", H), ("R", R)):
            ev, c1, tot = SPLIT[sp][run]
            g.append(t(x0 - 12, y + 26, run, 18, 800, col, "end"))
            g.append(f'<rect x="{X(0):.1f}" y="{y + 6}" width="{X(ev) - X(0):.1f}" height="30" fill="{col}"/>')
            g.append(f'<rect x="{X(ev):.1f}" y="{y + 6}" width="{X(ev + c1) - X(ev):.1f}" height="30" fill="{CAT}"/>')
            g.append(t(X(ev + c1) + 8, y + 27, f"+{tot:.2f}", 16, 800, INK))
            g.append(t(X(ev) + 10, y + 27, f"c1 몫 +{c1:.2f}", 15, 700, "#FFFFFF"))
            g.append(t(X(0) + 2, y + 56, f"사건 몫 +{ev:.2f}", 14, 700, col))
            y += 66
        y += 6
    return f'<svg viewBox="0 0 {W} 325" width="100%">{"".join(g)}</svg>'


def base_svg():
    """인기·나이 → +카테고리(SID 없음) → +SID = 최종 (가로 누적, 세로축 43부터)."""
    W, x0, x1, vmin, vmax = 1480, 150, 1300, 43.0, 46.5
    X = lambda v: x0 + (v - vmin) / (vmax - vmin) * (x1 - x0)
    g = []
    for v in (43.0, 43.5, 44.0, 44.5, 45.0, 45.5, 46.0, 46.5):
        g.append(f'<line x1="{X(v):.1f}" y1="14" x2="{X(v):.1f}" y2="208" stroke="{HAIR}"/>')
        g.append(t(X(v), 230, f"{v:.1f}", 14, 500, MUTED, "middle"))
    for i, (run, col) in enumerate((("H", H), ("R", R))):
        pa, pc_, _, _, fin = BASE["test"][run]
        y = 24 + i * 96
        g.append(t(x0 - 16, y + 34, run, 22, 800, col, "end"))
        g.append(f'<rect x="{X(vmin):.1f}" y="{y}" width="{X(pa) - X(vmin):.1f}" height="50" fill="#D5DAE1"/>')
        g.append(f'<rect x="{X(pa):.1f}" y="{y}" width="{X(pc_) - X(pa):.1f}" height="50" fill="{CAT}"/>')
        g.append(f'<rect x="{X(pc_):.1f}" y="{y}" width="{X(fin) - X(pc_):.1f}" height="50" fill="{col}"/>')
        g.append(t(X(vmin) + 12, y + 32, f"인기 · 나이 {pa:.2f}", 17, 700, INK))
        g.append(t((X(pa) + X(pc_)) / 2, y + 32, f"카테고리 +{pc_ - pa:.2f}", 17, 800, "#FFFFFF", "middle"))
        g.append(t(X(fin) + 10, y + 22, f"SID +{SIDG[run]:.2f}", 17, 800, col))
        g.append(t(X(fin) + 10, y + 44, f"= 최종 {fin:.2f}", 16, 700, INK))
    g.append(t(x0, 252, "가로축은 43부터 (차이를 보이게 하려고 잘라 그림)", 14, 500, MUTED))
    return f'<svg viewBox="0 0 {W} 262" width="100%">{"".join(g)}</svg>'


def data_svg():
    # 기간 비율: train 7일 · validation 약 3.6일 · test 약 3.4일
    segs = [("train", "05-18 07:00 ~ 05-25 07:00", 7.0, "#E3E6EB", INK,
             ["Transformer 학습 (정답 1 · 오답 4)", "'train 정답 횟수' · 'train 정답 수(사건별)'를 여기서 셈",
              "정답 H 233,304 · R 232,486개"]),
            ("validation", "05-25 07:00 ~ 05-28 21:21", 3.6, "#DCE6FD", "#1F3F99",
             ["best epoch · 결합 가중치 고르기", "모양 확인용 (test와 같은 결론)", "행 H 122,560 · R 122,454"]),
            ("test", "05-28 21:21 ~ 06-01 07:00", 3.4, "#4C7BF4", "#FFFFFF",
             ["이 그림의 숫자", "한 번만 평가", "행 H 122,680 · R 122,573"])]
    x, x_end, tot = 40, 1440, sum(z[2] for z in segs)
    g = []
    for name, period, d, fill, tc, lines in segs:
        w = d / tot * 1400
        g.append(f'<rect x="{x:.1f}" y="10" width="{w - 6:.1f}" height="56" rx="10" fill="{fill}"/>')
        g.append(t(x + 18, 45, name, 22, 800, tc))
        g.append(t(x + w - 22, 45, period, 15, 600, tc if fill != "#E3E6EB" else STEEL, "end"))
        for k, ln in enumerate(lines):
            g.append(t(x + 4, 96 + k * 26, ln, 16, 700 if k == 0 else 500, INK if k == 0 else STEEL))
        x += w
    return f'<svg viewBox="0 0 1480 170" width="100%">{"".join(g)}</svg>'


def flow_svg():
    g = []
    # history 50칸 (설명용): 총선 30 · 스포츠 12 · 기타 8
    cols = ["#4C7BF4"] * 30 + ["#F2A93B"] * 12 + ["#B8C0CC"] * 8
    order = [0] * 0
    import random
    random.Random(3).shuffle(cols)
    for k, c in enumerate(cols):
        r, q = divmod(k, 10)
        g.append(f'<rect x="{40 + q * 26}" y="{110 + r * 26}" width="22" height="22" rx="4" fill="{c}"/>')
    g.append(t(40, 92, "history 50개 (같은 입력)", 20, 800, INK))
    for i, (c, lab) in enumerate((("#4C7BF4", "총선 30"), ("#F2A93B", "스포츠 12"), ("#B8C0CC", "기타 8"))):
        g.append(f'<rect x="{40 + i * 98}" y="252" width="14" height="14" rx="3" fill="{c}"/>')
        g.append(t(60 + i * 98, 265, lab, 14, 600, STEEL))
    g.append(t(40, 292, "설명용 숫자", 14, 500, MUTED))
    # 화살표
    def arrow(x1, y1, x2, y2):
        return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{STEEL}" stroke-width="2.5"/>'
                f'<polygon points="{x2},{y2} {x2 - 12},{y2 - 7} {x2 - 12},{y2 + 7}" fill="{STEEL}" transform="rotate({__import__("math").degrees(__import__("math").atan2(y2 - y1, x2 - x1)):.1f} {x2} {y2})"/>')
    g.append(arrow(310, 150, 400, 95)); g.append(arrow(310, 215, 400, 255))
    # Transformer 상자
    g.append(f'<rect x="405" y="20" width="560" height="150" rx="14" fill="#F4F6F9" stroke="{HAIR}"/>')
    g.append(t(428, 54, "Transformer", 21, 800, INK))
    g.append(t(428, 90, "✓ c1 카테고리 취향은 반영", 18, 600, GOOD))
    g.append(t(428, 122, "✗ c2 사건은 이 사람의 사건 비율과 거의 무관", 18, 600, BAD))
    g.append(t(428, 152, "→ 대신 train에서 정답이 많던 사건을 따름", 18, 700, INK))
    # 매칭 상자
    g.append(f'<rect x="405" y="195" width="560" height="110" rx="14" fill="#EEF2FE" stroke="#A9C8FB"/>')
    g.append(t(428, 229, "매칭", 21, 800, "#1F3F99"))
    g.append(t(428, 263, "같은 사건 비율, 없으면 0.2 × 같은 카테고리 비율", 18, 600, CHAR))
    g.append(t(428, 291, "효과는 거의 전부 카테고리 쪽에서 나옴 (⑤)", 18, 700, BAD))
    # 합치기
    g.append(arrow(965, 95, 1040, 150)); g.append(arrow(965, 250, 1040, 190))
    g.append(f'<rect x="1045" y="105" width="410" height="125" rx="14" fill="#FFFFFF" stroke="{INK}" stroke-width="2"/>')
    g.append(t(1068, 140, "둘을 더하면 (test Top-1)", 19, 800, INK))
    g.append(t(1068, 180, "H +0.71 · R +0.61", 26, 800, H))
    g.append(t(1068, 212, "그중 사건 몫 H +0.02 · R +0.09", 16, 700, BAD))
    return f'<svg viewBox="0 0 1480 320" width="100%">{"".join(g)}</svg>'


HTML = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>c2 확률과 매칭</title>
<style>
@font-face {{ font-family: Pretendard; src: local("Pretendard"); }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: #FFFFFF; font-family: Pretendard, sans-serif; color: {CHAR}; }}
.page {{ width: 1600px; padding: 48px 56px 40px; }}
h1 {{ font-size: 38px; font-weight: 800; color: {INK}; margin: 0 0 10px; letter-spacing: -0.5px; }}
.sub {{ font-size: 19px; color: {STEEL}; margin: 0 0 26px; }}
.sub b {{ color: {INK}; }}
.legend {{ display: inline-flex; gap: 18px; margin-left: 16px; }}
.legend span {{ display: inline-flex; align-items: center; gap: 6px; font-weight: 700; }}
.legend i {{ width: 14px; height: 14px; border-radius: 3px; display: inline-block; }}
.card {{ border: 1px solid {HAIR}; border-radius: 18px; padding: 22px 26px 18px; background: #FFFFFF; }}
.card h2 {{ font-size: 22px; font-weight: 800; color: {INK}; margin: 0 0 4px; }}
.card .q {{ font-size: 16px; color: {STEEL}; margin: 0 0 10px; }}
.grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 22px; margin-top: 22px; }}
.row3 {{ display: grid; grid-template-columns: 0.8fr 1.2fr; gap: 22px; margin-top: 22px; }}
.stats {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 8px; }}
.stat {{ background: #F4F6F9; border-radius: 14px; padding: 16px 18px; }}
.stat .n {{ font-size: 40px; font-weight: 800; color: {INK}; line-height: 1.1; }}
.stat .l {{ font-size: 17px; font-weight: 700; color: {CHAR}; margin-top: 6px; }}
.stat .d {{ font-size: 15px; color: {STEEL}; margin-top: 4px; }}
.read {{ font-size: 17px; color: {CHAR}; margin-top: 8px; line-height: 1.5; }}
.read b {{ color: {INK}; }}
.take {{ margin-top: 22px; background: {INK}; color: #FFFFFF; border-radius: 16px; padding: 20px 28px; font-size: 22px; font-weight: 700; line-height: 1.5; }}
.take em {{ font-style: normal; color: #A9C8FB; }}
.pop {{ display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 26px; align-items: center; }}
.cmp {{ width: 100%; border-collapse: collapse; font-size: 17px; }}
.cmp th {{ text-align: left; font-weight: 800; color: {INK}; background: #F4F6F9; padding: 10px 12px; border-bottom: 1px solid {HAIR}; }}
.cmp td {{ padding: 10px 12px; border-bottom: 1px solid #E3E6EB; vertical-align: top; line-height: 1.45; }}
.cmp td:first-child {{ font-weight: 700; color: {STEEL}; width: 22%; }}
.cmp td.good {{ color: {GOOD}; font-weight: 700; }}
.cmp td.bad {{ color: {BAD}; font-weight: 700; }}
.ex {{ margin-top: 14px; background: #F8F9FB; border-left: 4px solid #A9C8FB; padding: 12px 16px; font-size: 17px; line-height: 1.55; border-radius: 6px; }}
.how td {{ font-size: 16px; }}
.how td:first-child {{ width: 7%; }}
.how td:nth-child(2) {{ width: 16%; color: {INK}; }}
.how td:nth-child(3) {{ width: 27%; }}
.hw {{ margin-top: 14px; background: #F8F9FB; border-radius: 12px; padding: 14px 18px; }}
.hw .ht {{ font-size: 17px; font-weight: 800; color: {INK}; margin-bottom: 4px; }}
.hw ol {{ margin: 0 0 10px; padding-left: 22px; font-size: 15.5px; line-height: 1.55; color: {CHAR}; }}
.hw .hn {{ font-size: 15px; color: {STEEL}; line-height: 1.5; margin-top: 8px; }}
.st {{ width: 100%; border-collapse: collapse; font-size: 15.5px; background: #FFFFFF; }}
.st th {{ text-align: left; font-weight: 700; color: {STEEL}; padding: 6px 10px; border-bottom: 1px solid {HAIR}; }}
.st td {{ padding: 6px 10px; border-bottom: 1px solid #E3E6EB; }}
.st td:first-child {{ font-weight: 700; color: {INK}; }}
.st td:last-child {{ font-weight: 800; color: {INK}; }}
.st td.h {{ color: {H}; font-weight: 800; width: 30px; }}
.st td.r {{ color: {R}; font-weight: 800; width: 30px; }}
.ex1 td, .ex1 th {{ text-align: center; }}
.ex1 td:first-child, .ex1 th:first-child {{ text-align: left; }}
.ex1 td.sc {{ color: {STEEL}; font-weight: 600; }}
.ex1 td:last-child {{ color: {H}; }}
.ex2 td, .ex2 th {{ text-align: center; }}
.ex2 td.p {{ color: {GOOD}; font-weight: 800; }}
.ex2 td.m {{ color: {BAD}; font-weight: 800; }}
.note {{ font-size: 15px; color: {MUTED}; margin-top: 14px; line-height: 1.55; }}
</style></head><body><div class="page">
<h1>같은 history 50개, 다른 정보: 매칭이 올린 건 사건이 아니라 카테고리</h1>
<p class="sub">숫자는 모두 <b>test</b>, seed 3개 평균 (validation도 같은 모양) · "train 정답 횟수", "train 정답 수(사건별)"는 <b>train</b>에서 셈
  <span class="legend"><span><i style="background:{H}"></i>H</span><span><i style="background:{R}"></i>R</span></span></p>

<div class="card"><h2>어떤 데이터로 쟀나</h2>
  <p class="q">EB-NeRD small. 원래 validation 주간을 노출 시각 순으로 반씩 나눠 앞쪽 = validation, 뒤쪽 = test. 각 행 = 노출 하나, 후보 5개 (정답 1 · 오답 4)</p>
  {data_svg()}
  <div class="read" style="font-size:16px">Transformer 예측 = seed 42 · 123 · 2026 (train으로 학습). <b>매칭</b> = 각 행 history 마지막 50개.
  <b>인기</b> = train · validation 전체 클릭 중 노출 직전 12시간 클릭 수. 계산 방법은 맨 아래 부록.</div></div>

<div class="card" style="margin-top:22px"><h2>한눈에 보기</h2>{flow_svg()}</div>

<div class="grid">
  <div class="card"><h2>① c2 확률은 무엇과 같이 움직이나</h2>
    <p class="q">test 후보 전체 (H 613,400 · R 612,865개), Spearman 상관</p>{corr_svg()}
    <div class="read">c2는 <b>개인 사건 비율(매칭)과 거의 0</b>, <b>train 정답 수(사건별)와 +0.21 ~ +0.30</b>.<br>c1까지 합치면 매칭과 +0.32 → 카테고리 취향은 잡고 있음.</div><div class="hw"><div class="ht">어떻게 쟀나</div>
<ol><li>test 후보 하나하나에 숫자를 붙인다: <b>c2 확률</b> = log P(c2|c1), <b>c1+c2 확률</b> = log P(c1) + log P(c2|c1),
<b>매칭</b> = 그 사용자 history 50개 중 같은 (c1, c2) 비율, <b>train 정답 수(사건별)</b> = log(1 + train 정답 중 같은 (c1, c2) 수)</li>
<li>막대 하나 = 두 숫자로 61만 후보에 각각 순위를 매기고, 두 순위가 같이 움직이는 정도 (+1 순서 같음, 0 무관)</li></ol><div class="hn" style="margin:0 0 6px;color:#2E3440"><b>예 (설명용, 후보 6개)</b> 순위는 작은 값 = 1등, 같은 값은 순위를 나눠 가짐 (매칭 0인 B · D · F는 1 ~ 3등 → 모두 2).
<b>평균</b> = 순위의 평균 = 줄의 한가운데 = (1 + … + 6) ÷ 6 = 3.5 (실제 61만 개면 약 30만 등). 가운데보다 위 = 큰 편, 아래 = 작은 편.</div>
<table class="st ex2"><tr><th>후보</th><th>c2 log 확률</th><th>c2 순위</th><th>매칭</th><th>매칭 순위</th><th>가운데(3.5)와 비교</th><th>곱</th></tr><tr><td>A</td><td>−3.0</td><td>5</td><td>0.40</td><td>6</td><td>위 · 위</td><td class="p">+3.75</td></tr><tr><td>B</td><td>−4.5</td><td>2</td><td>0</td><td>2</td><td>아래 · 아래</td><td class="p">+2.25</td></tr><tr><td>C</td><td>−3.8</td><td>4</td><td>0.10</td><td>4</td><td>위 · 위</td><td class="p">+0.25</td></tr><tr><td>D</td><td>−2.5</td><td>6</td><td>0</td><td>2</td><td>위 · 아래</td><td class="m">−3.75</td></tr><tr><td>E</td><td>−5.0</td><td>1</td><td>0.20</td><td>5</td><td>아래 · 위</td><td class="m">−3.75</td></tr><tr><td>F</td><td>−4.0</td><td>3</td><td>0</td><td>2</td><td>아래 · 아래</td><td class="p">+0.75</td></tr></table>
<div class="hn" style="margin:6px 0 10px">곱 = (c2 순위 − 3.5) × (매칭 순위 − 3.5). 같은 방향이면 +, 엇갈리면 −. 합 −0.5 ÷ √(17.5 × 15.5) = <b>−0.03</b> → 거의 무관.
같은 방향이 많으면 +1, 엇갈림이 많으면 −1에 가깝다.</div>
<table class="st"><tr><th>막대</th><th></th><th>seed 42 · 123 · 2026</th><th>평균</th></tr>
<tr><td rowspan="2">c2 확률 vs 매칭</td><td class="h">H</td><td>0.09 · 0.05 · 0.09</td><td>+0.08</td></tr><tr><td class="r">R</td><td>−0.03 · −0.01 · −0.01</td><td>−0.02</td></tr>
<tr><td rowspan="2">c2 확률 vs train 정답 수(사건별)</td><td class="h">H</td><td>0.26 · 0.32 · 0.33</td><td>+0.30</td></tr><tr><td class="r">R</td><td>0.23 · 0.17 · 0.21</td><td>+0.21</td></tr>
<tr><td rowspan="2">c1+c2 확률 vs 매칭</td><td class="h">H</td><td>0.33 · 0.32 · 0.32</td><td>+0.32</td></tr><tr><td class="r">R</td><td>0.32 · 0.32 · 0.33</td><td>+0.32</td></tr></table>
<div class="hn">읽는 법: c2 vs train 정답 수(사건별) +0.30 = train에서 정답으로 많이 나온 사건일수록 c2 확률을 높게 주는 경향이 중간 정도 있다 (+1이면 train 정답 수 순서 그대로). 예 (설명용): 총선 사건이 train 정답 5,000번, 지역 축제가 30번이면 test에서도 총선 후보에 c2 확률을 더 준다.<br>c1을 넣으면 오르는 이유 (해석): 매칭이 크려면 먼저 그 사람이 읽던 카테고리여야 하고, P(c1)도 그 카테고리 취향을 잡는다. 카테고리 안에서 어느 사건이냐(c2)만 보면 매칭과 거의 무관.</div></div></div>
  <div class="card"><h2>② 혼자서 정답을 가리는 힘은 비슷</h2>
    <p class="q">test, 같은 화면 안 정답 vs 오답 (행 안 AUC)</p>{auc_svg()}
    <div class="read">힘은 비슷한데 서로 거의 겹치지 않음 → <b>더하면 오름</b>.</div><div class="hw"><div class="ht">어떻게 쟀나</div>
<ol><li>막대마다 숫자 하나만 쓴다: <b>매칭</b> 막대 = 후보의 매칭 값, <b>c2 확률</b> 막대 = 후보의 log P(c2|c1)</li>
<li>test 행마다 정답을 오답 4개와 하나씩 비교: 정답 숫자가 더 크면 1, 같으면 0.5, 작으면 0</li>
<li>모든 행의 비교 (H 490,720번)를 평균 = "정답 · 오답을 하나씩 뽑았을 때 정답 숫자가 더 클 확률". 0.5 = 무작위</li></ol>
<table class="st ex1"><tr><th>한 행 (설명용)</th><th>정답</th><th>오답1</th><th>오답2</th><th>오답3</th><th>오답4</th><th>점수</th></tr>
<tr><td>매칭 값</td><td>0.30</td><td>0.10</td><td>0.30</td><td>0</td><td>0.05</td><td></td></tr>
<tr><td class="sc">→ 비교</td><td></td><td>1</td><td>0.5</td><td>1</td><td>1</td><td>3.5 ÷ 4 = 0.875</td></tr>
<tr><td>c2 log 확률</td><td>−4.0</td><td>−3.5</td><td>−4.5</td><td>−5.0</td><td>−4.2</td><td></td></tr>
<tr><td class="sc">→ 비교</td><td></td><td>0</td><td>1</td><td>1</td><td>1</td><td>3 ÷ 4 = 0.75</td></tr></table>
<div class="hn" style="margin:6px 0 10px">이렇게 test 모든 행을 모아 평균하면 아래 값이 된다.</div>
<table class="st"><tr><th>막대</th><th></th><th>seed 42 · 123 · 2026</th><th>평균</th></tr>
<tr><td rowspan="2">매칭</td><td class="h">H</td><td>0.550 · 0.550 · 0.550</td><td>0.550</td></tr><tr><td class="r">R</td><td>0.549 · 0.549 · 0.549</td><td>0.549</td></tr>
<tr><td rowspan="2">c2 확률</td><td class="h">H</td><td>0.548 · 0.542 · 0.547</td><td>0.546</td></tr><tr><td class="r">R</td><td>0.549 · 0.542 · 0.549</td><td>0.547</td></tr></table>
<div class="hn">매칭은 Transformer와 무관해서 seed마다 같다. 둘 다 무작위보다 약 0.05 높은 수준.
같은 화면 안에서 둘의 순서가 일치하는 비율도 H 0.53 · R 0.49 (무작위 0.5) → 서로 다른 후보를 맞힌다.</div></div></div>
</div>

<div class="card" style="margin-top:22px"><h2>①과 ②는 무엇이 다른가</h2>
  <p class="q">①은 숫자 두 개끼리 비교 (정답 안 씀), ②는 숫자 하나를 정답과 비교. 둘을 같이 봐야 "더하면 오른다"가 나온다</p>
  <div class="pop">
    <table class="cmp">
      <tr><th></th><th>① 상관 (왼쪽)</th><th>② 행 안 AUC (오른쪽)</th></tr>
      <tr><td>묻는 것</td><td>c2 확률과 매칭이 <b>같은 후보를 높게 주나?</b></td><td>이 숫자 하나로 <b>정답을 맞히나?</b></td></tr>
      <tr><td>정답 정보</td><td>안 씀</td><td>씀</td></tr>
      <tr><td>비교 대상</td><td>숫자 A ↔ 숫자 B</td><td>숫자 하나 ↔ 정답 / 오답</td></tr>
      <tr><td>결과 (test)</td><td><b>c2 vs 매칭 H +0.08 · R −0.02</b><br>(거의 안 겹침)</td><td><b>매칭 0.550 · 0.549, c2 0.546 · 0.547</b><br>(비슷하게 맞힘)</td></tr>
    </table>
    <div class="ex" style="margin-top:0"><b>비유 (설명용)</b> 시험 채점자 두 명.<br>
      ② = 각자 진짜 잘한 학생을 얼마나 잘 골라내나 → <b>둘 다 55%로 비슷</b><br>
      ① = 두 채점자가 같은 학생을 높게 주나 → <b>거의 안 겹침</b><br>
      → 실력은 비슷한데 서로 다른 학생을 맞히므로 <b>점수를 합치면 더 잘 맞힌다</b> (test H +0.71 · R +0.61).<br>
      <span style="color:#E06C5A;font-weight:700">단, 이 +0.71 · +0.61은 거의 전부 매칭 안의 "카테고리" 부분 덕분 (⑤).</span><br>
      <span style="color:#5B6577">만약 ①이 +0.9처럼 높았다면 같은 정보라 더해도 거의 안 올랐을 것.</span></div>
  </div>
</div>

<div class="row3">
  <div class="card"><h2>왜 c2가 train에서 정답이 많던 사건을 따르나</h2>
    <div class="stats">
      <div class="stat"><div class="n">95.7%</div><div class="l">train 정답 중</div><div class="d">train에서 100번 넘게 정답이던 인기 기사 (train 데이터)</div></div>
      <div class="stat"><div class="n">98.3%</div><div class="l">test 정답 중</div><div class="d">train 정답에 없던 새 기사 (validation은 92.2%)</div></div>
    </div>
    <div class="read">train에선 "인기 사건이면 높게"가 쉽게 맞음 → 그걸 배움.<br>test에선 그 인기 사건이 이미 지나감<br>(test에서 train 정답 수(사건별)만으로 가리면 행 안 AUC H 0.51 · R 0.52).</div></div>
  <div class="card"><h2>③ c2가 틀린 쌍에서 매칭은?</h2>
    <p class="q">test, 같은 화면에서 c2가 오답을 더 높게 준 (정답, 오답) 쌍 (전체 쌍의 약 46%)</p>{fix_svg()}
    <div class="read">매칭이 <b>정답 쪽을 더 많이</b> 골라 c2의 실수를 고침 (H +4%p · R +13%p 차이).<br><span style="color:#5B6577">해석: ⑤로 보면 이 고침도 주로 "같은 카테고리" 쪽에서 나왔을 것 (사건만 따로 재진 않음).</span></div></div>
</div>

<div class="card" style="margin-top:22px"><h2>④ 같은 "인기"인데 왜 인기를 더하면 크게 오르나</h2>
  <p class="q">Transformer가 따르는 인기와 우리가 더한 인기는 가리키는 시점이 다르다</p>
  <div class="pop">
    <table class="cmp">
      <tr><th></th><th>Transformer 안의 인기</th><th>우리가 더한 인기</th></tr>
      <tr><td>언제 기준</td><td>train 주간 (05-18 ~ 05-25)<br>학습 때 가중치에 굳음</td><td><b>노출 직전 12시간</b><br>매번 새로 셈</td></tr>
      <tr><td>무엇을 세나</td><td>사건(c1, c2)에 train 정답이 몰린 정도</td><td>그 <b>기사 하나</b>의 전체 사용자 클릭 수</td></tr>
      <tr><td>지금 뜨는 기사를 아나</td><td class="bad">모름 (입력은 이 사람 history뿐)</td><td class="good">앎</td></tr>
      <tr><td>test에서 정답 가리는 힘</td><td class="bad">test 행 안 AUC 0.51 · 0.52</td><td class="good">인기 · 나이만으로 test Top-1 43.9%</td></tr>
    </table>
    <div>{top1_svg()}<div class="read" style="margin-top:2px">test Top-1 (%) · 인기 창 12시간. 정보가 겹치지 않아 합치면 더 오름.</div></div>
  </div>
  <div class="ex"><b>예시 (설명용)</b> train 주간엔 <b>총선</b>이 뜨거웠다 → Transformer는 "총선이면 높게"를 배움.
  test 주간엔 <b>폭우</b> 기사가 직전 12시간에 3,000번 클릭됨 → Transformer는 이를 볼 수 없어 계속 총선 쪽으로 기울고, 인기 항은 바로 잡는다.</div>
</div>

<div class="row3" style="grid-template-columns:1.05fr 0.95fr">
  <div class="card"><h2>⑤ 매칭 효과 나누기: 사건 몫 vs 카테고리(c1) 몫</h2>
    <p class="q">Top-1 오른 폭 (%p), seed 3개 평균. 가중치는 validation에서 고르고 test는 한 번</p>{split_svg()}
    <div class="read"><b>사건 몫</b> = (매칭에서 "카테고리만 같은" 후보의 점수를 0으로 둔 것) − (+SID)<br>
    <b>c1 몫</b> = (매칭 전체) − (위의 사건만 매칭). 즉 "사건은 달라도 카테고리만 같아서" 받은 점수의 효과<br>
    → 매칭 효과의 <b>거의 전부가 카테고리</b>. 사건 몫은 0에 가깝다.</div></div>
  <div class="card"><h2>왜 사건 몫이 작나</h2>
    <p class="q">test, Transformer와 무관 (1pos4neg 파일만 읽음)</p>
    <div class="stats">
      <div class="stat"><div class="n" style="font-size:34px"><span style="color:{H}">29%</span> · <span style="color:{R}">36%</span></div><div class="l">정답 후보의 사건이 history에 있음</div><div class="d">오답 후보도 25% · 30% → 차이가 작다</div></div>
      <div class="stat"><div class="n" style="font-size:34px"><span style="color:{H}">0.525</span> · <span style="color:{R}">0.530</span></div><div class="l">사건 비율만으로 행 안 AUC</div><div class="d">무작위 0.5와 거의 같다</div></div>
    </div>
    <div class="read">① 정답 사건이 history에 아예 없는 행이 약 2/3 (H 71% · R 64%) → 사건으로 줄 점수가 없다.<br>
    ② 있어도 오답 사건도 비슷하게 있다 → 가르는 힘이 약하다.<br>
    반면 카테고리는 정답 · 오답 모두 9할 넘게 history에 있고, <b>비율의 차이</b>로 가른다.<br>
    train · validation에서도 같은 모양 (train에서도 신호가 약했다).</div></div>
</div>

<div class="card" style="margin-top:22px"><h2>⑥ 그럼 SID는 카테고리 말고 무엇을 보태나: SID 없는 기준선과 비교</h2>
  <p class="q">test Top-1 (%), seed 3개 평균. 카테고리 비율 = history 50개 중 후보와 카테고리(c1)가 같은 비율 (시간 가중). c1은 원래 카테고리라 SID가 만든 정보가 아니다</p>
  {base_svg()}
  <div class="pop" style="grid-template-columns:1.1fr 0.9fr;margin-top:6px">
    <table class="cmp">
      <tr><th>점수 (Top-1 %)</th><th>test H · R</th><th>validation H · R</th></tr>
      <tr><td>인기 · 나이만</td><td>43.88 · 43.91</td><td>43.32 · 43.31</td></tr>
      <tr><td>인기 · 나이 + SID</td><td>44.78 · 44.86</td><td>44.29 · 44.41</td></tr>
      <tr><td>인기 · 나이 + 카테고리 (SID 없음)</td><td><b>45.50 · 45.53</b></td><td>45.33 · 45.31</td></tr>
      <tr><td>+ 카테고리 + SID</td><td>45.81 · 46.02</td><td>45.61 · 45.77</td></tr>
      <tr><td>최종 (레벨 + 카테고리 + SID)</td><td><b>45.90 · 46.27</b></td><td>45.95 · 46.18</td></tr>
    </table>
    <table class="cmp">
      <tr><th>SID 몫 (%p)</th><th>test H · R</th><th>validation H · R</th></tr>
      <tr><td>카테고리 없이</td><td>+0.90 · +0.95</td><td>+0.98 · +1.10</td></tr>
      <tr><td>카테고리 위에 (+카테고리)</td><td class="good">+0.31 · +0.50</td><td class="good">+0.29 · +0.46</td></tr>
      <tr><td>카테고리 위에 (최종)</td><td class="good">+0.40 · +0.75</td><td class="good">+0.63 · +0.87</td></tr>
      <tr><td colspan="3" style="font-weight:500;color:#2E3440;width:auto">SID 몫의 절반 이상은 카테고리와 겹쳐 있었다. 남은 몫은 작지만 seed 3개 · validation · test · H · R 모두 +.</td></tr>
    </table>
  </div>
</div>

<div class="take">Transformer는 같은 50개로 <em>카테고리 취향</em>은 잡지만, 사건은 <em>train에서 정답이 많던 사건</em>을 따른다.<br>매칭을 더해 오른 것은 <em>이 사람의 사건</em>이 아니라 <em>카테고리 비율</em> 덕분이었다. 인기 · 나이 + 카테고리만으로 test 45.5%.<br>SID가 그 위에 보태는 몫은 <em>H +0.40 · R +0.75%p</em> (test, 최종 기준): 작지만 일관된 +.</div>

<div class="card" style="margin-top:22px"><h2>부록: 각 숫자를 어떤 데이터로 어떻게 계산했나</h2>
  <p class="q">재료 4개를 먼저 만들고, ① ~ ⑥은 그 재료를 test에서 비교한 것. seed 42 · 123 · 2026 각각 계산해 평균</p>
  <table class="cmp how"><tr><th></th><th>무엇</th><th>데이터</th><th>계산</th></tr><tr><td class="k">재료</td><td><b>c2 확률 · c1+c2 확률</b></td><td>test 행의 후보 5개 (Transformer 예측)</td><td>Transformer가 그 후보에 준 log P(c2|c1), 그리고 log P(c1) + log P(c2|c1)</td></tr><tr><td class="k">재료</td><td><b>매칭</b></td><td>test 행마다 그 사용자의 history 마지막 50개</td><td>history 중 후보와 (c1, c2)가 같은 개수 ÷ history 개수(최대 50, 시각을 못 찾은 항목은 뺌). 없으면 0.2 × (c1만 같은 비율), 그것도 없으면 0</td></tr><tr><td class="k">재료</td><td><b>train 정답 수(사건별)</b></td><td>train 1pos4neg 정답 (H 233,304 · R 232,486개)</td><td>후보와 (c1, c2)가 같은 train 정답 수를 세고 log(1 + 수)</td></tr><tr><td class="k">재료</td><td><b>인기 · 나이</b></td><td>train · validation behaviors 전체 클릭 (인기), 기사 발행 시각 (나이)</td><td>인기 = 노출 직전 12시간 동안 그 기사가 클릭된 수 → log(1 + 수). 나이 = log(1 + 발행 후 시간)</td></tr><tr><td class="k">①</td><td><b>상관</b></td><td>test 후보 전체 (H 613,400 · R 612,865개)</td><td>두 값을 각각 순위로 바꾼 뒤 상관 (Spearman). +1 = 순서가 같음, 0 = 무관</td></tr><tr><td class="k">②</td><td><b>행 안 AUC</b></td><td>test 행마다 (정답, 오답) 쌍 4개</td><td>값이 정답 &gt; 오답이면 1, 같으면 0.5, 작으면 0. 모든 행의 쌍을 모아 평균. 0.5 = 무작위</td></tr><tr><td class="k">③</td><td><b>c2가 틀린 쌍에서 매칭</b></td><td>test (정답, 오답) 쌍 중 c2 확률이 오답 ≥ 정답인 쌍</td><td>그 쌍에서 매칭이 정답 &gt; 오답 / 같음 / 정답 &lt; 오답인 비율</td></tr><tr><td class="k">부가</td><td><b>95.7% · 98.3%</b></td><td>train 정답 / test 정답</td><td>95.7% = train 정답 중 '그 기사가 train에서 100번 이상 정답'인 비율. 98.3% = test 정답 기사 중 train 정답에 한 번도 없던 비율</td></tr><tr><td class="k">부가</td><td><b>설명력 R²</b></td><td>test 후보 전체</td><td>c2 확률 순위를 매칭 순위와 train 정답 수(사건별) 순위로 직선 회귀했을 때 맞춘 비율</td></tr><tr><td class="k">④ · 결과</td><td><b>Top-1 · 오른 폭</b></td><td>test 행 (가중치는 validation에서 고름)</td><td>점수 = SID 점수 + λ·인기 + μ·나이 (+ c·매칭). 행마다 1등이 정답이면 1 (동점 k개면 1/k), 평균. 매칭 효과 = +매칭 Top-1 − +SID Top-1</td></tr><tr><td class="k">⑤</td><td><b>사건 몫 · c1 몫</b></td><td>validation (가중치 고르기) · test (한 번)</td><td>같은 격자에서 세 가지를 따로 고름: +SID, +매칭, +사건만 매칭 (카테고리만 같은 후보는 0점). 사건 몫 = (+사건만 매칭) − (+SID), c1 몫 = (+매칭) − (+사건만 매칭)</td></tr><tr><td class="k">⑤ 옆</td><td><b>history에 사건 있음 · 사건 비율 AUC</b></td><td>train · validation · test 1pos4neg (Transformer 없음)</td><td>후보의 (c1, c2)가 그 행 history 마지막 50개에 한 번이라도 있으면 "있음". 사건 비율 = 같은 (c1, c2) 개수 ÷ history 개수, 행 안 AUC는 ②와 같은 방법</td></tr><tr><td class="k">⑥</td><td><b>SID 없는 기준선</b></td><td>validation (가중치 고르기) · test (한 번)</td><td>점수 = λ·인기 + μ·나이 (+ c·카테고리 비율), Transformer 점수 없음. 카테고리 비율 = history 중 후보와 c1이 같은 항목의 무게 합 ÷ 전체 무게 합, 무게 = exp(−(노출 시각 − 읽은 시각)/τ). SID 몫 = (같은 항 + SID 점수) − (SID 없음)</td></tr></table>
</div>
<p class="note">사실: Transformer 입력은 그 사용자의 history SID뿐이라 다른 사용자의 지금 클릭은 볼 수 없다(구조상).
해석: c2가 train에서 정답이 많던 사건을 따르는 이유는 train 정답이 인기 기사에 몰려 있기 때문으로 보인다(직접 증명한 것은 아님).
c2 확률 순위 중 매칭과 train 인기로 설명되는 부분은 R² H 0.09 · R 0.05뿐이고, 나머지는 이 둘로 설명되지 않는다.
매칭 = history 마지막 50개, τ = ∞, ν = 0.2 (예전 최종 설정). 지금 최종은 매칭 대신 카테고리 비율을 쓴다(⑥).
해석: SID 몫 +0.3 ~ +0.75%p가 우연이 아닌지 신뢰구간은 따로 내지 않았다. seed 3개 · validation · test · H · R에서 모두 + 방향인 것이 근거.</p>
</div></body></html>"""


def main():
    html = OUT / "c2_매칭_진단.html"
    html.write_text(HTML, encoding="utf-8")
    import subprocess
    js = (f"const {{chromium}} = require('playwright'); (async () => {{ const b = await chromium.launch();"
          f" const p = await b.newPage({{viewport: {{width: 1600, height: 900}}, deviceScaleFactor: 2}});"
          f" await p.goto({html.as_uri()!r}); await p.waitForTimeout(300);"
          f" await p.locator('.page').screenshot({{path: {str(OUT / 'c2_매칭_진단.png')!r}}}); await b.close(); }})();")
    subprocess.run(["node", "-e", js], check=True, env={**__import__("os").environ, "NODE_PATH": subprocess.check_output(["npm", "root", "-g"], text=True).strip()})
    print(html, OUT / "c2_매칭_진단.png")


if __name__ == "__main__":
    main()
