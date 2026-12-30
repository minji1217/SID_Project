"""개별연구 최종 보고서용 그림(SVG → PNG).

python reports/analysis/final_report_figures.py <출력폴더>
  → <출력폴더>/figN.html 을 만들고, 같은 폴더의 render_figs.js 로 PNG를 뜬다.
숫자는 reports/EBNeRD_실험방법_상세정리.html, reports/HANDOFF_보고서작성.md 의 값.
"""
import sys
from pathlib import Path

FONT = "'Pretendard','Malgun Gothic','Apple SD Gothic Neo','WenQuanYi Zen Hei',sans-serif"
INK = "#1f2937"
SUB = "#6b7280"
LINE = "#d1d5db"
H_C = "#257de0"   # 실험 H
R_C = "#f47230"   # 실험 R
GRAY = "#9ca3af"
MJ_FILL, MJ_STROKE = "#e8f1fc", "#257de0"   # 데이터 구성
YM_FILL, YM_STROKE = "#f3f4f6", "#6b7280"   # 모델

W = 960  # 모든 그림 가로 (px, 화면 배율 2로 뜸)


def page(svg, w=W):
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;background:#fff}} svg{{display:block;font-family:{FONT}}}
</style></head><body><div id="fig" style="width:{w}px">{svg}</div></body></html>"""


def t(x, y, s, size=15, color=INK, weight=400, anchor="start", extra=""):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}" {extra}>{s}</text>')


def box(x, y, w, h, fill, stroke, r=10, sw=1.5, dash=""):
    d = f'stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {d}/>'


def arrow(x1, y1, x2, y2, color=SUB, sw=1.6):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}" marker-end="url(#ah)"/>'


DEFS = f'''<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
<path d="M0,0 L10,5 L0,10 z" fill="{SUB}"/></marker></defs>'''


# ---------------------------------------------------------------- 그림 1 파이프라인
def fig_pipeline():
    steps = [
        ("①", "원본", "EB-NeRD small", "mj"),
        ("②", "전처리", "기사·개체·사건", "mj"),
        ("③", "RQ-VAE", "코드북 학습", "ym"),
        ("④", "SID 생성", "(c1, c2, c3, c4)", "ym"),
        ("⑤", "시퀀스", "running history", "mj"),
        ("⑥", "1pos4neg", "정답 1 + 오답 4", "mj"),
        ("⑦", "나누기", "val · test", "mj"),
        ("⑧", "Transformer", "후보 SID 점수", "ym"),
        ("⑨", "예측·평가", "Top-1 · AUC 등", "ym"),
    ]
    bw, bh, gap = 96, 78, 10
    x0, y0 = 7, 58
    out = [DEFS]
    out.append(t(14, 26, "파이프라인 아홉 단계", 15, SUB, 600))
    # 범례
    out.append(box(214, 12, 18, 18, MJ_FILL, MJ_STROKE, 4))
    out.append(t(238, 26, "데이터 구성", 14, INK))
    out.append(box(350, 12, 18, 18, YM_FILL, YM_STROKE, 4))
    out.append(t(374, 26, "SID · 추천 모델", 14, INK))
    for i, (n, a, b, who) in enumerate(steps):
        x = x0 + i * (bw + gap)
        f, s = (MJ_FILL, MJ_STROKE) if who == "mj" else (YM_FILL, YM_STROKE)
        out.append(box(x, y0, bw, bh, f, s))
        out.append(t(x + bw / 2, y0 + 22, n, 13, SUB, 600, "middle"))
        out.append(t(x + bw / 2, y0 + 44, a, 14.5, INK, 700, "middle"))
        out.append(t(x + bw / 2, y0 + 65, b, 11.5, SUB, 400, "middle"))
        if i < len(steps) - 1:
            out.append(arrow(x + bw + 1, y0 + bh / 2, x + bw + gap - 1, y0 + bh / 2))
    # 아래 띠: v2 재실험 · 결합 실험
    yb = y0 + bh + 26
    out.append(box(x0, yb, 9 * bw + 8 * gap, 56, "#fff", MJ_STROKE, 10, 1.5, "6 4"))
    out.append(t(x0 + 16, yb + 23, "실험: SID 설계 비교(H · R · C2 고정), 재학습 없는 점수 결합, NRMS · NAML · TIGER 비교", 14.5, INK, 600))
    out.append(t(x0 + 16, yb + 44, "모든 실험은 Transformer seed 3개로 반복하고, 설정은 validation으로만 고름", 13.5, SUB))
    h = yb + 56 + 10
    return f'<svg width="{W}" height="{h}" viewBox="0 0 {W} {h}">{"".join(out)}</svg>'


# ---------------------------------------------------------------- 그림 2 데이터 기간
def fig_timeline():
    out = [DEFS]
    # 날짜 → x (4/27 ~ 6/1)
    import datetime as dt
    # history는 고정 폭(축 생략), train 이후는 실제 시간 비례
    HL, HR = 30, 180
    t0 = dt.datetime(2023, 5, 18, 7)
    t1 = dt.datetime(2023, 6, 1, 7)
    L, R_ = 186, W - 20
    def X(m, d, hh=0, mm=0):
        v = dt.datetime(2023, m, d, hh, mm)
        if v <= t0:
            return HL if v < t0 else L
        return L + (v - t0).total_seconds() / (t1 - t0).total_seconds() * (R_ - L)
    segs = [
        (HL, HR + 4, "history (3주)", "과거 클릭 기록", "#f3f4f6", "#9ca3af"),
        (X(5, 18, 7), X(5, 25, 7), "train (7일)", "Transformer · RQ-VAE 학습, 사건 만들기", "#dbeafe", H_C),
        (X(5, 25, 7), X(5, 28, 21, 21), "validation", "가중치 · epoch 고르기", "#fef3c7", "#d97706"),
        (X(5, 28, 21, 21), X(6, 1, 7), "test", "한 번만 평가", "#dcfce7", "#16a34a"),
    ]
    y = 60
    for a, b, name, desc, f, s in segs:
        out.append(box(a, y, b - a - 2, 54, f, s, 8))
        out.append(t((a + b) / 2, y + 23, name, 15, INK, 700, "middle"))
        out.append(t((a + b) / 2, y + 43, desc, 12.5, SUB, 400, "middle"))
    ticks = [(HL, "4/27", "start"), (L, "5/18 07:00", "middle"), (X(5, 25, 7), "5/25 07:00", "middle"),
             (X(5, 28, 21, 21), "5/28 21:21", "middle"), (R_, "6/1 07:00", "end")]
    for x, lab, anc in ticks:
        out.append(f'<line x1="{x}" y1="{y + 58}" x2="{x}" y2="{y + 68}" stroke="{SUB}" stroke-width="1.2"/>')
        out.append(t(x, y + 86, lab, 12.5, SUB, 400, anc))
    xa = X(5, 25, 7)
    out.append(t(L, 30, "원래 train 주간", 14, SUB, 600))
    out.append(f'<line x1="{L}" y1="38" x2="{xa - 4}" y2="38" stroke="{SUB}" stroke-width="1"/>')
    out.append(t(xa, 30, "원래 validation 주간 (노출 시간순으로 반씩)", 14, SUB, 600))
    out.append(f'<line x1="{xa}" y1="38" x2="{R_}" y2="38" stroke="{SUB}" stroke-width="1"/>')
    out.append(t((xa + X(5, 28, 21, 21)) / 2, y + 112, "H 122,560행", 12.5, INK, 400, "middle"))
    out.append(t((X(5, 28, 21, 21) + R_) / 2, y + 112, "H 122,680행", 12.5, INK, 400, "middle"))
    out.append(t((X(5, 28, 21, 21) + R_) / 2, y + 130, "R 122,573행", 12.5, INK, 400, "middle"))
    h = y + 140
    return f'<svg width="{W}" height="{h}" viewBox="0 0 {W} {h}">{"".join(out)}</svg>'


# ---------------------------------------------------------------- 그림 3 1pos4neg
def fig_1pos4neg():
    out = [DEFS]
    y = 20
    # 왼쪽: 노출 화면
    out.append(box(14, y, 250, 250, "#fff", LINE))
    out.append(t(30, y + 28, "노출 한 번 (같은 화면)", 15, INK, 700))
    items = [("기사 a", "클릭 → 정답", "#dcfce7", "#16a34a"),
             ("기사 b", "", "#f9fafb", LINE), ("기사 c", "정답과 SID 같음", "#fee2e2", "#dc2626"),
             ("기사 d", "", "#f9fafb", LINE), ("기사 e", "", "#f9fafb", LINE),
             ("기사 f", "", "#f9fafb", LINE), ("기사 g", "", "#f9fafb", LINE)]
    for i, (a, b, f, s) in enumerate(items):
        yy = y + 42 + i * 29
        out.append(box(30, yy, 218, 24, f, s, 5, 1.2))
        out.append(t(40, yy + 17, a, 13, INK, 600))
        if b:
            out.append(t(238, yy + 17, b, 12, s if s != LINE else SUB, 600, "end"))
    # 가운데 단계
    steps = ["① 정답 = 누른 기사 (여러 개면 정답마다 한 행)",
             "② 오답 = 같은 화면에서 누르지 않은 기사",
             "③ 정답과 SID(c1, c2, c3)가 같은 오답 빼기",
             "④ 오답끼리 SID가 같으면 하나만 남기기",
             "⑤ 4개 미만이면 행 제외, 아니면 seed 42로 4개",
             "⑥ 후보 5개의 순서 섞기 (동점 문제 방지)"]
    out.append(arrow(268, y + 125, 300, y + 125))
    for i, s in enumerate(steps):
        out.append(t(306, y + 42 + i * 34, s, 13.5, INK))
    # 오른쪽: 한 행
    x = 670
    out.append(arrow(640, y + 125, x - 4, y + 125))
    out.append(box(x, y, 276, 250, "#fff", H_C, 10, 1.6))
    out.append(t(x + 16, y + 28, "학습 · 평가 한 행", 15, INK, 700))
    out.append(box(x + 16, y + 44, 244, 46, "#f3f4f6", LINE, 6, 1))
    out.append(t(x + 28, y + 64, "history: 직전까지 읽은 기사", 13, INK, 600))
    out.append(t(x + 28, y + 82, "마지막 50개 (이번 클릭은 제외)", 12, SUB))
    cands = [("기사 e", False), ("기사 a", True), ("기사 g", False), ("기사 b", False), ("기사 f", False)]
    for i, (a, ok) in enumerate(cands):
        yy = y + 104 + i * 27
        f, s = ("#dcfce7", "#16a34a") if ok else ("#f9fafb", LINE)
        out.append(box(x + 16, yy, 244, 22, f, s, 5, 1.2))
        out.append(t(x + 26, yy + 16, a, 12.5, INK, 600))
        out.append(t(x + 250, yy + 16, "정답 1" if ok else "오답", 12, "#16a34a" if ok else SUB, 600, "end"))
    h = y + 262
    return f'<svg width="{W}" height="{h}" viewBox="0 0 {W} {h}">{"".join(out)}</svg>'


# ---------------------------------------------------------------- 그림 4 SID 구조
def fig_sid():
    out = [DEFS]
    y = 30
    nodes = [(14, "기사 임베딩 h", "E5 768차원"), (236, "c1 카테고리", "Q1 = 카테고리 벡터"),
             (458, "c2 사건 코드", "Q2 (128개)"), (680, "c3 남은 차이", "Q3 (512개)")]
    for i, (x, a, b) in enumerate(nodes):
        f, s = ("#f3f4f6", SUB) if i == 0 else ("#e8f1fc", H_C)
        out.append(box(x, y, 196, 62, f, s))
        out.append(t(x + 98, y + 27, a, 15.5, INK, 700, "middle"))
        out.append(t(x + 98, y + 48, b, 12.5, SUB, 400, "middle"))
    labs = ["r1 = h − Q1[c1]", "r2 = r1 − Q2[c2]", "r2에서 최근접"]
    for i, lab in enumerate(labs):
        x = 14 + (i + 1) * 222
        out.append(arrow(x - 24, y + 31, x - 2, y + 31))
        out.append(t(x - 13, y + 82, lab, 12.5, SUB, 400, "middle"))
    out.append(box(902, y, 50, 62, "#fff", LINE))
    out.append(t(927, y + 27, "c4", 15.5, INK, 700, "middle"))
    out.append(t(927, y + 48, "순번", 12.5, SUB, 400, "middle"))
    out.append(t(927, y + 82, "충돌 구분", 12.5, SUB, 400, "middle"))
    # 아래: H vs R, 새 기사
    yb = y + 108
    out.append(box(14, yb, 450, 128, "#fff", LINE))
    out.append(t(30, yb + 26, "Q2 초기화 (학습 전, Train 사건별 평균으로 KMeans)", 14, INK, 700))
    out.append(box(30, yb + 42, 200, 70, "#eff6ff", H_C, 8))
    out.append(t(130, yb + 68, "실험 H", 15, H_C, 700, "middle"))
    out.append(t(130, yb + 92, "사건별 h 평균", 13.5, INK, 400, "middle"))
    out.append(box(248, yb + 42, 200, 70, "#fff7ed", R_C, 8))
    out.append(t(348, yb + 68, "실험 R", 15, R_C, 700, "middle"))
    out.append(t(348, yb + 92, "사건별 r1 평균", 13.5, INK, 400, "middle"))
    out.append(box(480, yb, 472, 128, "#fff", LINE))
    out.append(t(496, yb + 26, "새 기사 (Train에 없는 기사)의 c2", 14, INK, 700))
    rows = ["1) 개체 IDF 가중 Jaccard ≥ 0.3인 Train 사건",
            "2) 없으면 72시간 안 사건 중 h 코사인 최대",
            "3) 그래도 없으면 전체 사건 중 코사인 최대",
            "→ 붙은 사건의 c2를 물려받음 (Train 기사는 r1 최근접)"]
    for i, s in enumerate(rows):
        out.append(t(496, yb + 52 + i * 22, s, 13, INK if i < 3 else H_C, 400 if i < 3 else 600))
    h = yb + 140
    return f'<svg width="{W}" height="{h}" viewBox="0 0 {W} {h}">{"".join(out)}</svg>'


# ---------------------------------------------------------------- 그림 5 점수 결합
def fig_fusion():
    out = [DEFS]
    y = 16
    terms = [
        ("SID 점수 (레벨)", "log P(c1) + a2·log P(c2|c1)", "+ a3·log P(c3|c1,c2)", "Transformer", "#e8f1fc", H_C),
        ("λ · 인기", "ln(1 + 직전 12시간", "전체 사용자 클릭 수)", "SID 안 씀", "#f3f4f6", SUB),
        ("μ · 나이", "ln(1 + 발행 후 시간)", "", "SID 안 씀", "#f3f4f6", SUB),
        ("c · 카테고리 비율", "history 50개 중 후보와", "같은 카테고리(c1) 비율, 시간 가중", "SID 안 씀 · 사용자별", "#f3f4f6", SUB),
    ]
    bw, gap = 210, 28
    for i, (a, b, c, tag, f, s) in enumerate(terms):
        x = 14 + i * (bw + gap)
        out.append(box(x, y, bw, 112, f, s))
        out.append(t(x + 14, y + 26, a, 15.5, INK, 700))
        out.append(t(x + 14, y + 52, b, 12.5, INK))
        if c:
            out.append(t(x + 14, y + 71, c, 12.5, INK))
        out.append(t(x + 14, y + 100, tag, 12, s, 600))
        if i < 3:
            out.append(t(x + bw + gap / 2, y + 62, "+", 24, SUB, 700, "middle"))
    yb = y + 136
    out.append(t(14, yb + 4, "고른 값 (seed 3개 중 많이 나온 값, * 셋이 모두 달라 중앙값)", 14, SUB, 600))
    rows = [("실험 H", H_C, "a2 0.75 · a3 0.05* · λ 5 · μ −1 · τ 336시간 · c 8"),
            ("실험 R", R_C, "a2 0.75 · a3 0.1* · λ 3 · μ −0.2* · τ 336시간* · c 4")]
    for i, (n, col, v) in enumerate(rows):
        yy = yb + 16 + i * 30
        out.append(box(14, yy, 74, 24, "#fff", col, 6, 1.4))
        out.append(t(51, yy + 17, n, 13, col, 700, "middle"))
        out.append(t(100, yy + 17, v, 13.5, INK))
    out.append(t(14, yb + 92, "모든 값은 validation Top-1로 고르고 test에는 한 번만 적용 (재학습 없음).  사건인기는 validation이 0을 골라 빠졌고, 매칭은 카테고리 비율로 바꿈.", 13, SUB))
    h = yb + 104
    return f'<svg width="{W}" height="{h}" viewBox="0 0 {W} {h}">{"".join(out)}</svg>'


# ---------------------------------------------------------------- 그림 6 인기도 창 (선 그래프)
def fig_window():
    wins = ["0.5", "1", "2", "3", "6", "12", "24", "48", "72"]
    Hv = [38.84, 40.07, 41.47, 42.43, 43.77, 44.29, 43.58, 42.28, 42.07]
    Ht = [39.44, 40.77, 42.26, 43.12, 44.12, 44.78, 44.24, 43.36, 43.35]
    Rv = [38.88, 40.05, 41.46, 42.52, 43.90, 44.41, 43.73, 42.47, 42.26]
    Rt = [39.68, 40.98, 42.35, 43.21, 44.04, 44.86, 44.23, 43.09, 43.09]
    L, Rr, T, B = 70, W - 30, 50, 330
    ymin, ymax = 38, 46
    def X(i): return L + i * (Rr - L) / (len(wins) - 1)
    def Y(v): return B - (v - ymin) / (ymax - ymin) * (B - T)
    out = []
    for v in range(38, 47, 2):
        out.append(f'<line x1="{L}" y1="{Y(v)}" x2="{Rr}" y2="{Y(v)}" stroke="#eef0f3" stroke-width="1"/>')
        out.append(t(L - 10, Y(v) + 5, f"{v}", 13, SUB, 400, "end"))
    out.append(f'<line x1="{L}" y1="{B}" x2="{Rr}" y2="{B}" stroke="{LINE}" stroke-width="1"/>')
    for i, w in enumerate(wins):
        out.append(t(X(i), B + 22, w, 13, INK if w == "12" else SUB, 700 if w == "12" else 400, "middle"))
    out.append(t((L + Rr) / 2, B + 46, "인기도 창 (직전 몇 시간의 클릭을 세나, 시간)", 13.5, SUB, 400, "middle"))
    out.append(t(L - 52, T - 22, "Top-1 (%)", 13.5, SUB, 600))
    # 12h 강조 띠
    out.append(f'<rect x="{X(5) - 22}" y="{T}" width="44" height="{B - T}" fill="#f3f4f6"/>')
    def line(vals, col, dash):
        pts = " ".join(f"{X(i)},{Y(v)}" for i, v in enumerate(vals))
        d = f'stroke-dasharray="{dash}"' if dash else ""
        s = f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2" {d}/>'
        for i, v in enumerate(vals):
            s += f'<circle cx="{X(i)}" cy="{Y(v)}" r="4" fill="{col if not dash else "#fff"}" stroke="{col}" stroke-width="2"/>'
        return s
    out += [line(Hv, H_C, "5 4"), line(Rv, R_C, "5 4"), line(Ht, H_C, ""), line(Rt, R_C, "")]
    # 12h 값 라벨
    out.append(t(X(5), Y(44.86) - 14, "test H 44.78 · R 44.86", 13, INK, 600, "middle"))
    # 범례 (위쪽)
    lg = [(H_C, "", "H · test"), (R_C, "", "R · test"), (H_C, "5 4", "H · validation"), (R_C, "5 4", "R · validation")]
    x = L + 120
    for col, dash, lab in lg:
        d = f'stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<line x1="{x}" y1="20" x2="{x + 26}" y2="20" stroke="{col}" stroke-width="2" {d}/>')
        out.append(f'<circle cx="{x + 13}" cy="20" r="4" fill="{col if not dash else "#fff"}" stroke="{col}" stroke-width="2"/>')
        out.append(t(x + 32, 25, lab, 13, INK))
        x += 52 + len(lab) * 9.5
    h = B + 58
    return f'<svg width="{W}" height="{h}" viewBox="0 0 {W} {h}">{"".join(out)}</svg>'


# ---------------------------------------------------------------- 그림 7 단계별 결과 (막대)
def fig_steps():
    groups = [("SID Transformer 단독", 27.67, 27.51), ("인기·나이 (SID 없음)", 43.88, 43.91),
              ("인기·나이 + 카테고리 (SID 없음)", 45.50, 45.53, "light"),
              ("+SID", 44.78, 44.86), ("+카테고리", 45.81, 46.02), ("+레벨 = 최종", 45.90, 46.27)]
    others = [("공개 TIGER (우리 설정)", 20.19, 20.63, "pair"), ("NRMS 단독 (제목)", 25.06, None, "one"),
              ("NAML 단독", 29.31, None, "one"), ("NRMS + 인기·나이", 44.01, None, "one")]
    L, Rr, T, B = 70, W - 20, 40, 320
    ymax = 50
    def Y(v): return B - v / ymax * (B - T)
    out = []
    for v in range(0, 51, 10):
        out.append(f'<line x1="{L}" y1="{Y(v)}" x2="{Rr}" y2="{Y(v)}" stroke="#eef0f3" stroke-width="1"/>')
        out.append(t(L - 10, Y(v) + 5, f"{v}", 13, SUB, 400, "end"))
    out.append(f'<line x1="{L}" y1="{Y(20)}" x2="{Rr}" y2="{Y(20)}" stroke="{SUB}" stroke-width="1" stroke-dasharray="3 3"/>')
    out.append(t(L - 52, T - 18, "test Top-1 (%)", 13.5, SUB, 600))
    n = len(groups) + len(others)
    gw = (Rr - L) / n
    bw = 30
    def bar(x, v, col):
        y = Y(v)
        return (f'<path d="M{x},{B} L{x},{y + 4} Q{x},{y} {x + 4},{y} L{x + bw - 4},{y} Q{x + bw},{y} {x + bw},{y + 4} L{x + bw},{B} Z" fill="{col}"/>')
    for i, g in enumerate(groups):
        lab, h, r = g[:3]
        light = len(g) > 3
        cx = L + gw * (i + 0.5)
        out.append(bar(cx - bw - 1, h, "#9fc5f0" if light else H_C))
        out.append(bar(cx + 1, r, "#f8b48f" if light else R_C))
        out.append(t(cx - bw / 2 - 1, Y(h) - 6, f"{h:.2f}", 11, INK, 600, "middle"))
        out.append(t(cx + bw / 2 + 1, Y(r) - 6, f"{r:.2f}", 11, INK, 600, "middle"))
        parts = lab.replace(" + 카테고리", "\n+ 카테고리").replace(" (", "\n(").split("\n")
        for k, part in enumerate(parts):
            out.append(t(cx, B + 20 + k * 16, part, 12, INK if k == 0 else SUB, 600 if k == 0 else 400, "middle"))
    # 구분선
    xs = L + gw * len(groups)
    out.append(f'<line x1="{xs}" y1="{T}" x2="{xs}" y2="{B + 40}" stroke="{LINE}" stroke-width="1"/>')
    out.append(t(xs + 8, T + 4, "비교 모델", 12.5, SUB, 600))
    for j, (lab, a, b, kind) in enumerate(others):
        i = len(groups) + j
        cx = L + gw * (i + 0.5)
        if kind == "pair":
            out.append(bar(cx - bw - 1, a, "#9fc5f0"))
            out.append(bar(cx + 1, b, "#f8b48f"))
            out.append(t(cx - bw / 2 - 1, Y(a) - 6, f"{a:.2f}", 11, INK, 600, "middle"))
            out.append(t(cx + bw / 2 + 1, Y(b) - 6, f"{b:.2f}", 11, INK, 600, "middle"))
        else:
            out.append(bar(cx - bw / 2, a, GRAY))
            out.append(t(cx, Y(a) - 6, f"{a:.2f}", 11.5, INK, 600, "middle"))
        parts = lab.replace(" (", "\n(").replace(" + ", "\n+ ").split("\n")
        for k, part in enumerate(parts):
            out.append(t(cx, B + 20 + k * 17, part, 12.5, INK if k == 0 else SUB, 600 if k == 0 else 400, "middle"))
    out.append(f'<line x1="{L}" y1="{B}" x2="{Rr}" y2="{B}" stroke="{LINE}" stroke-width="1"/>')
    # 범례
    lg = [(H_C, "실험 H"), (R_C, "실험 R"), ("#9fc5f0", "SID 안 쓴 기준선 · TIGER"), (GRAY, "NRMS · NAML")]
    out.append(f'<line x1="{Rr - 150}" y1="15" x2="{Rr - 124}" y2="15" stroke="{SUB}" stroke-width="1" stroke-dasharray="3 3"/>')
    out.append(t(Rr - 118, 20, "무작위 20%", 13, INK))
    x = L + 120
    for col, lab in lg:
        out.append(f'<rect x="{x}" y="8" width="14" height="14" rx="3" fill="{col}"/>')
        out.append(t(x + 20, 20, lab, 13, INK))
        x += 40 + len(lab) * 10
    h = B + 72
    return f'<svg width="{W}" height="{h}" viewBox="0 0 {W} {h}">{"".join(out)}</svg>'


FIGS = {
    "fig1_pipeline": fig_pipeline,
    "fig2_timeline": fig_timeline,
    "fig3_1pos4neg": fig_1pos4neg,
    "fig4_sid": fig_sid,
    "fig5_fusion": fig_fusion,
    "fig6_window": fig_window,
    "fig7_steps": fig_steps,
}

RENDER_JS = """
const { chromium } = require('playwright');
const path = require('path');
(async () => {
  const dir = process.argv[2];
  const names = process.argv.slice(3);
  const b = await chromium.launch();
  const p = await b.newPage({ deviceScaleFactor: 2 });
  for (const n of names) {
    await p.goto('file://' + path.resolve(dir, n + '.html'));
    await p.locator('#fig').screenshot({ path: path.resolve(dir, n + '.png') });
  }
  await b.close();
})();
"""

if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGS.items():
        (out / f"{name}.html").write_text(page(fn()), encoding="utf-8")
    (out / "render_figs.js").write_text(RENDER_JS, encoding="utf-8")
    print(" ".join(FIGS))
