"""개별연구 학기말 최종 발표 — 랏코 16:9 덱 (15장, 약 15분).

원본: 개별연구 최종보고서(reports/analysis/build_final_report_docx.py)와 같은 숫자 (12/16 기준).
실행: python reports/slides/build_semester_deck.py  →  reports/slides/개별연구_최종발표.pptx
필요: python-pptx, Pillow, Pretendard OTF (~/.fonts/pretendard)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rakko import MARGIN, WARNINGS, Deck, arrow, box, chain, check, chip, dot, hline, rect, table, text, text_width

OUT = Path(__file__).resolve().parent / "개별연구_최종발표.pptx"
TOTAL = 15
FOOT = "EB-NeRD small · 후보 5개(정답 1 + 오답 4) 중 Top-1 · seed 3개 평균 · 12/17 기준 중간 결과"
COL = {"H": "brand-blue", "R": "brand-purple", "one": "brand-blue", "other": "stone", "base": "stone",
       "cat": "brand-cyan", "sid": "brand-blue", "val": "brand-cyan", "test": "brand-blue"}
d = Deck(TOTAL, FOOT)
CW = 1920 - 2 * MARGIN   # 본문 폭 1728


def sub(s, name, x, y, w, t, color="brand-blue-deep", size=26):
    return text(s, name, x, y, w, 40, t, "card-title", color, size=size, one_line=True)


def bullets(s, name, x, y, w, h, items, style="body", gap=14, size=None):
    return text(s, name, x, y, w, h, items, style, "charcoal", bullets=True, gap=gap, size=size)


def takeaway(s, name, y, t, x=MARGIN, w=CW):
    rect(s, f"{name} bar", x, y, 6, 44, fill="brand-blue", radius=2)
    text(s, name, x + 22, y, w - 22, 44, t, "body", "ink", anchor="m", weight=600, one_line=True)


def hbars(s, name, x, y, w, rows, xmax, row_h=58, label_w=520, val_w=170, bar_h=30, fmt="{:.2f}%", xmin=0.0):
    """rows: (라벨, 값, 색 키, 굵게). 가로축을 xmin부터 그린다."""
    bx, bwmax = x + label_w, w - label_w - val_w
    for i, (lab, v, col, strong) in enumerate(rows):
        yy = y + i * row_h
        text(s, f"{name} label {i}", x, yy, label_w - 24, row_h, lab, "body", "ink" if strong else "charcoal",
             anchor="m", weight=700 if strong else 400, size=22, one_line=True)
        bw = (v - xmin) / (xmax - xmin) * bwmax
        rect(s, f"{name} bar {i}", bx, yy + (row_h - bar_h) / 2, bw, bar_h, fill=COL.get(col, col), radius=4)
        text(s, f"{name} value {i}", bx + bw + 12, yy, val_w, row_h, fmt.format(v), "body", "ink", anchor="m",
             weight=700 if strong else 500, size=22, one_line=True)
    rect(s, f"{name} axis", bx - 1, y, 2, row_h * len(rows), fill="steel")
    if xmin:
        text(s, f"{name} cut", bx, y + row_h * len(rows) + 6, 400, 28, f"가로축은 {xmin:g}%부터", "footer", "muted")
    return y + row_h * len(rows)


def hbars2(s, name, x, y, w, rows, xmax, row_h=62, label_w=520, val_w=150, bar_h=20, xmin=0.0):
    """H · R 두 줄. rows: (라벨, H, R, 굵게). R이 None이면 SID 없는 모델 = 회색 막대 하나."""
    bx, bwmax = x + label_w, w - label_w - val_w
    W_ = lambda v: (v - xmin) / (xmax - xmin) * bwmax
    for i, (lab, vh, vr, strong) in enumerate(rows):
        yy = y + i * row_h
        text(s, f"{name} label {i}", x, yy, label_w - 24, row_h, lab, "body", "ink" if strong else "charcoal",
             anchor="m", weight=700 if strong else 400, size=22, one_line=True)
        top = yy + (row_h - 2 * bar_h - 4) / 2
        if vr is None:
            rect(s, f"{name} bar {i}", bx, top + bar_h / 2, W_(vh), bar_h + 4, fill="stone", radius=3)
            text(s, f"{name} value {i}", bx + W_(vh) + 10, top + bar_h / 2 - 3, val_w, bar_h + 10, f"{vh:.2f}%",
                 "footer", "ink", anchor="m", weight=600, one_line=True)
            continue
        for k, (v, c) in enumerate([(vh, "H"), (vr, "R")]):
            by = top + k * (bar_h + 4)
            rect(s, f"{name} bar {i} {c}", bx, by, W_(v), bar_h, fill=COL[c], radius=3)
            text(s, f"{name} value {i} {c}", bx + W_(v) + 10, by - 5, val_w, bar_h + 10, f"{v:.2f}%", "footer",
                 "ink", anchor="m", weight=700 if strong else 500, one_line=True)
    rect(s, f"{name} axis", bx - 1, y, 2, row_h * len(rows), fill="steel")
    if xmin:
        text(s, f"{name} cut", bx, y + row_h * len(rows) + 6, 400, 28, f"가로축은 {xmin:g}%부터", "footer", "muted")
    return y + row_h * len(rows)


def legend(s, name, x, y, items, size=20):
    for i, (k, lab) in enumerate(items):
        rect(s, f"{name} swatch {i}", x, y + 6, 18, 18, fill=COL.get(k, k), radius=4)
        text(s, f"{name} label {i}", x + 26, y, 600, 30, lab, "caption", "charcoal", size=size, weight=600,
             anchor="m", lh=1.0)
        x += 26 + text_width(lab, size, 600) + 36


def delta_rows(s, name, x, y, w, rows, lim, band, row_h=60, label_w=560):
    """기준 대비 변화 막대(가운데 0). rows: (라벨, 값, 굵게). band = ± 흔들림 띠."""
    px, pw = x + label_w, w - label_w - 40
    X = lambda v: px + (v + lim) / (2 * lim) * pw
    bot = y + row_h * len(rows)
    rect(s, f"{name} band", X(-band), y, X(band) - X(-band), bot - y, fill="brand-blue-200")
    for i, (lab, v, strong) in enumerate(rows):
        yy = y + i * row_h
        text(s, f"{name} label {i}", x, yy, label_w - 24, row_h, lab, "body", "ink" if strong else "charcoal",
             anchor="m", size=22, weight=700 if strong else 400, one_line=True)
        x0, x1 = sorted([X(0), X(v)])
        rect(s, f"{name} bar {i}", x0, yy + 18, max(x1 - x0, 3), row_h - 36,
             fill="brand-blue" if v >= 0 else "stone", radius=3)
        tx = X(v) + 10 if v >= 0 else X(v) - 110
        text(s, f"{name} value {i}", tx, yy, 100, row_h, f"{v:+.2f}", "footer", "ink",
             align="l" if v >= 0 else "r", anchor="m", weight=600, one_line=True)
        hline(s, f"{name} rule {i}", x, yy + row_h, w, color="hairline-soft")
    rect(s, f"{name} zero", X(0) - 1, y, 2, bot - y, fill="steel")
    for t in (-lim, -lim / 2, 0, lim / 2, lim):
        text(s, f"{name} tick {t}", X(t) - 40, bot + 6, 80, 28, f"{t:+g}" if t else "0", "footer", "muted",
             align="c")
    return bot


# ════════ 1. 표지 ════════
s = d.new("개별연구 학기말 최종 발표. 실험이 아직 진행 중이라 12/16까지의 중간 결과로 발표한다.")
text(s, "Deck label", MARGIN, 300, 1200, 32, "2026학년도 2학기 개별연구 · 최종 발표", "chapter", "brand-blue-deep")
text(s, "Cover title", MARGIN, 352, 1728, 260, ["뉴스의 사건 구조를 담은", "Semantic ID로 다음 클릭 맞히기"],
     "cover-title", "ink", size=100)
text(s, "Cover subtitle", MARGIN, 664, 1700, 44,
     "EB-NeRD small · 카테고리 · 사건 · 세부 내용을 SID 자리에 넣고 Transformer로 후보를 고른다",
     "body-lg", "steel", one_line=True)
for i, (lab, val) in enumerate([("발표", "정민지"), ("일시", "2026. 12. 17.(목) 랩세미나"),
                                ("기준", "12/17까지 결과 · 실험 진행 중 (결론 아님)")]):
    x = MARGIN + [0, 220, 680][i]
    text(s, f"Meta label {i+1}", x, 880, 600, 26, lab, "footer", "muted")
    text(s, f"Meta value {i+1}", x, 908, 700, 32, val, "body", "ink", weight=600, one_line=True)

# ════════ 2. 연구 목표와 질문 ════════
s = d.new("무엇을 왜 했는지. 연구 질문 RQ1~RQ6을 한 장으로.")
d.frame(s, "01", "연구 개요", "기사마다 의미 있는 번호(SID)를 붙여 다음 클릭을 맞힌다",
        "SID = 기사를 짧은 번호 4자리로 나타낸 것. 비슷한 기사는 앞자리가 같게 만든다")
sub(s, "Why heading", MARGIN, 300, 800, "왜", color="ink")
bullets(s, "Why list", MARGIN, 350, 780, 400, [
    "뉴스는 **새 기사**가 계속 나와 기사 번호(ID)만으로는 학습이 어렵다",
    "그래서 기사 내용으로 **번호 4자리(SID)**를 만들어, 처음 보는 기사도 비슷한 기사와 앞자리를 공유하게 한다",
    "뉴스에는 **카테고리 · 사건**이라는 구조가 있으니, 그걸 SID 자리에 직접 넣어 보자",
], gap=18)
rows = [["", "연구 질문"],
        ["RQ1", "카테고리 · 사건 · 세부 내용 구조의 SID를 만들 수 있나"],
        ["RQ2", "사건을 어떻게 묶을까 (개체 정규화 vs Entity Linking)"],
        ["RQ3", "Q2 초기화 공간: h 평균(H) vs 잔차 평균(R)"],
        ["RQ4", "SID 모델 단독 성능은 다른 모델 대비 어디쯤인가"],
        ["RQ5", "인기 · 최신성이 강한 데이터에서 SID가 보태는 몫은"],
        ["RQ6", "다른 데이터(MIND)에서도 같은가"]]
table(s, "RQ table", 960, 300, [110, 754], 62, rows, align=["c", "l"], bold_cols=(0,))

# ════════ 3. 데이터와 과제 ════════
s = d.new("과제 정의와 데이터의 두 특징. 숫자는 보고서 2.3.5절.")
d.frame(s, "01", "연구 개요", "과제: 한 화면의 후보 5개 중 사용자가 누른 기사 맞히기",
        "EB-NeRD small (덴마크 Ekstra Bladet) · 지표는 Top-1 (AUC · MRR · nDCG@5 함께)")
chain(s, "Task chain", MARGIN, 320, [("사용자가 읽은 기사 50개", "gray"), ("후보 5개 (정답 1 + 오답 4)", "gray"),
                                     ("Transformer 점수", "blue"), ("1등이 정답이면 맞힘", "green")], h=56, size=24, gap=56)
text(s, "Split note", MARGIN, 400, CW, 36,
     "Train 기간으로 학습 · 원래 validation 주간의 앞 절반 = validation(설정 고르기) · 뒤 절반 = test(마지막에 한 번)",
     "caption", "steel", one_line=True)
for i, (big, lab, note) in enumerate([
        ("98%", "test 정답이 처음 보는 기사", "train 기간에 한 번도 클릭되지 않은 새 기사"),
        ("91%", "발행 후 12시간 안에 받는 클릭", "기사 평생 클릭 중 (전체 기사 기준)"),
        ("43.9%", "인기 · 나이만으로 Top-1", "모델 없이 직전 12시간 클릭 수 + 발행 후 경과")]):
    x = MARGIN + i * 592
    hline(s, f"Stat {i} rule", x, 500, 544, color="brand-blue", width_px=3)
    text(s, f"Stat {i} value", x, 524, 544, 100, big, "stat-lg", "brand-blue", size=80, one_line=True)
    text(s, f"Stat {i} label", x, 640, 544, 36, lab, "card-title", "ink", size=26, weight=700, one_line=True)
    text(s, f"Stat {i} note", x, 684, 544, 64, note, "caption", "steel")
takeaway(s, "Task takeaway", 840, "무작위는 20%. 인기 · 최신성이 매우 강해, SID가 그 위에 무엇을 보태는지 따로 재야 한다")

# ════════ 4. 파이프라인과 역할 ════════
s = d.new("아홉 단계와 역할 분담. 민지 = 전처리, 시퀀스, 1pos4neg 코드 + 11월부터 실험 전체.")
d.frame(s, "02", "방법", "파이프라인 아홉 단계와 내 역할",
        "보라 = 내가 코드를 쓴 단계 · 파랑 = 팀원(여민) 코드, 11월부터 설정 · 실행 · 분석은 내가 맡음")
steps = [("① 원본", "gray"), ("② 전처리 · 사건", "purple"), ("③ RQ-VAE", "blue"), ("④ SID 생성", "blue"),
         ("⑤ 시퀀스", "purple"), ("⑥ 후보 5개", "purple"), ("⑦ 나누기", "gray"), ("⑧ Transformer", "blue"),
         ("⑨ 평가", "blue")]
chain(s, "Pipe row 1", MARGIN, 330, steps[:5], h=60, size=24, gap=60)
chain(s, "Pipe row 2", MARGIN + 200, 450, steps[5:], h=60, size=24, gap=60)
sub(s, "Mine heading", MARGIN, 580, 800, "내가 한 것", color="ink")
bullets(s, "Mine list", MARGIN, 630, 820, 300, [
    "원본 검사 · 전처리 · **사건 묶기**(개체 IDF 가중 Jaccard ≥ 0.3, 72시간)",
    "시퀀스 · 후보 5개 행 만들기 (미래 정보 없이)",
    "RQ-VAE 설정 탐색, v2 재실험, **재학습 없는 결합**, 비교 모델, 진단 전체",
], gap=12)
sub(s, "Rule heading", 1000, 580, 800, "지킨 원칙", color="ink")
bullets(s, "Rule list", 1000, 630, 824, 300, [
    "매핑 · IDF · 사건 · RQ-VAE 학습은 **Train 기사로만** 계산",
    "설정은 **validation으로만** 고르고 test는 마지막에 한 번",
    "Transformer seed 3개(42 · 123 · 2026) 평균",
], gap=12)

# ════════ 5. SID 구조 ════════
s = d.new("SID 네 자리. c2를 어떻게 정하느냐가 12월 실험의 핵심.")
d.frame(s, "02", "방법", "SID 네 자리: 카테고리 → 사건 → 세부 내용 → 구분 번호",
        "기사 제목 + 부제목의 E5 임베딩을 RQ-VAE로 단계별로 나눠 번호를 붙인다")
for i, (k, title, desc, kind) in enumerate([
        ("c1", "카테고리", "sport, nyheder 같은 분야 (25개)", "blue"),
        ("c2", "사건", "같은 이야기를 다룬 기사 묶음 (128개)", "purple"),
        ("c3", "세부 내용", "남은 차이를 RQ-VAE가 묶음 (512개)", "blue"),
        ("c4", "구분 번호", "앞 세 자리가 같은 기사끼리", "gray")]):
    x = MARGIN + i * 440
    box(s, f"SID card {k}", x, 310, 400, 220, [(k, {"size": 56, "weight": 800}), (title, {"size": 28, "weight": 700}),
                                               (desc, {"size": 20, "one_line": False})],
        fill=f"k-{kind}-fill", line=f"k-{kind}-line", radius=16, color=f"k-{kind}-text", gap=6)
sub(s, "HR heading", MARGIN, 580, 900, "11월 v2: c2를 RQ-VAE가 학습 (실험 H · R)", color="ink")
bullets(s, "HR list", MARGIN, 630, 820, 300, [
    "Q2 시작점 = Train 사건 평균 — **H**: 임베딩 h 평균 · **R**: 잔차 r1 평균",
    "같은 사건 기사도 c2가 갈릴 수 있음 (10/8 제기)",
], gap=12)
sub(s, "C2F heading", 1000, 580, 900, "12월: C2를 사건 묶음으로 고정 (12/5 제안)", color="brand-blue-deep")
bullets(s, "C2F list", 1000, 630, 824, 300, [
    "카테고리 안에서 사건을 묶고, 클릭 가중 KMeans로 **C2 번호를 미리 정함**",
    "RQ-VAE는 C3만 학습 · Transformer는 그대로",
], gap=12)

# ════════ 6. 사건 구성 (RQ2) ════════
s = d.new("8월 학기 전 비교. 같은 사건 알고리즘, 개체 키만 바꿈. 정답 라벨이 없어 그래프 지표와 사례로 판단.")
d.frame(s, "03", "결과 · 사건 구성 (RQ2)", "사건 묶기: 개체 정규화(v2)를 주조건으로 두었다",
        "같은 사건 알고리즘에 개체 표현만 바꾼 세 조건 · edge = 같은 사건으로 이어진 기사 쌍")
table(s, "EL table", MARGIN, 310, [520, 260, 300, 648], 70, [
    ["조건", "edge", "혼자 사건", "관찰"],
    ["A. 개체 정규화 v2 (주조건)", "843", "8,839", "표현 일관 · 재현 쉬움"],
    ["B. Wikidata 엄격 연결", "883", "8,797", "늘어난 일부가 잘못된 전역 QID (Denmark, BBC 등)"],
    ["C. GPT 기사별 연결", "816", "8,875", "같은 개체가 기사마다 갈려 오히려 줄어듦"]],
    highlight_rows=(1,), align=["l", "c", "c", "l"])
bullets(s, "EL notes", MARGIN, 640, CW, 260, [
    "혼자 사건의 상당수는 연결 방식이 아니라 **개체 자체가 없는 문제** (개체 없음 23.7%)",
    "제목 · 본문이 똑같은 72시간 안 기사 97쌍 중 95쌍이 다른 사건 → 원인 대부분이 개체 없음",
], gap=14)
takeaway(s, "EL takeaway", 860, "Entity Linking보다 ‘개체가 없는 기사’가 더 큰 문제 → 12월 LLM 개체 채우기로 이어짐")

# ════════ 7. 단독 모델 비교 (RQ4) ════════
s = d.new("v2 SID, history 50. NAML · NRMS는 SID를 안 쓰므로 회색.")
d.frame(s, "03", "결과 · 단독 모델 (RQ4)", "SID Transformer 단독: NRMS · TIGER보다 높고 NAML보다 낮다",
        "test Top-1 · 같은 후보 행 · 회색 = SID를 쓰지 않는 모델 (기사 글자를 직접 읽음)")
legend(s, "Solo legend", MARGIN, 290, [("H", "실험 H"), ("R", "실험 R"), ("other", "SID 없는 모델")])
hbars2(s, "Solo bars", MARGIN, 340, 1180, [
    ("NAML (제목 · 본문 · 카테고리)", 29.31, 28.95, False),
    ("Ours: SID Transformer", 27.67, 27.51, True),
    ("NRMS 제목 + 부제목", 26.40, None, False),
    ("NRMS 제목", 25.06, None, False),
    ("공개 TIGER (생성 학습)", 20.19, 20.63, False)], 32, xmin=15, row_h=78)
sub(s, "Solo side heading", 1340, 340, 480, "읽는 법", color="ink")
bullets(s, "Solo side", 1340, 390, 484, 500, [
    "NRMS(R 행)는 H 행과 같은 설정. 위 회색 막대는 H 행 값",
    "NAML은 본문 · 카테고리를 직접 읽음 (우리 SID는 제목 + 부제목)",
    "TIGER는 정답 98%가 새 기사라 **생성 학습이 무작위(20%) 근처**",
    "H · R 차이는 seed 흔들림 안",
], gap=14, size=22)

# ════════ 8. 재학습 없는 결합 (RQ5) ════════
s = d.new("학습된 Transformer는 그대로, 점수에 인기 · 나이 · 카테고리 비율 · 레벨 가중치를 더함. validation으로 비율을 고름.")
d.frame(s, "03", "결과 · 결합 (RQ5)", "인기 · 나이 위에서 SID가 보탠 몫은 +0.40 ~ +0.75%p",
        "재학습 없이 점수를 더함 · 카테고리 비율 = 사용자가 읽은 기사 중 후보와 같은 카테고리 비율")
legend(s, "Fuse legend", MARGIN, 290, [("H", "실험 H"), ("R", "실험 R")])
hbars2(s, "Fuse bars", MARGIN, 340, 1180, [
    ("인기 · 나이", 43.88, 43.91, False),
    ("인기 · 나이 + SID", 44.78, 44.86, False),
    ("인기 · 나이 + 카테고리 (SID 없음)", 45.50, 45.53, False),
    ("+SID + 카테고리 + 레벨 = 최종", 45.90, 46.27, True)], 47, xmin=42, row_h=86)
for i, (big, lab, col) in enumerate([("+1.62%p", "카테고리 몫 (SID 없음)", "brand-cyan"),
                                     ("+0.40 · +0.75%p", "그 위 SID 몫 (H · R)", "brand-blue")]):
    y = 360 + i * 250
    hline(s, f"Fuse stat {i} rule", 1340, y, 484, color=col, width_px=3)
    text(s, f"Fuse stat {i} value", 1340, y + 20, 484, 80, big, "stat-lg", "brand-blue-deep", size=56, one_line=True)
    text(s, f"Fuse stat {i} label", 1340, y + 110, 484, 36, lab, "card-title", "ink", size=24, weight=700,
         one_line=True)
takeaway(s, "Fuse takeaway", 860, "12/1에 본 ‘SID 몫 +1.8%p’의 절반 이상은 카테고리 정보였다 (정정) · SID 몫은 작지만 6번 모두 양수")

# ════════ 9. 진단: 사건 신호 ════════
s = d.new("12/2~3 진단. 매칭 효과 쪼개기, c2가 무엇을 따르는지.")
d.frame(s, "03", "결과 · 진단", "c2는 사용자의 사건이 아니라 Train에서 인기였던 사건을 따랐다",
        "사건 매칭(후보 사건이 사용자 기록에 있으면 점수)의 오른 몫을 사건 몫과 카테고리 몫으로 나눔")
table(s, "Diag table", MARGIN, 310, [640, 260, 260], 68, [
    ["매칭이 보탠 몫 (test, %p)", "H", "R"],
    ["같은 사건이라서 받은 몫", "+0.02", "+0.09"],
    ["카테고리만 같아서 받은 몫", "+0.68", "+0.52"]], highlight_rows=(2,), align=["l", "c", "c"])
table(s, "Corr table", MARGIN, 560, [640, 260, 260], 68, [
    ["c2 점수와의 상관", "H", "R"],
    ["Train에서 인기였던 사건", "+0.30", "+0.21"],
    ["사용자가 읽은 사건", "+0.08", "−0.02"]], highlight_rows=(1,), align=["l", "c", "c"])
sub(s, "Diag side heading", 1340, 310, 480, "왜 그런가 (해석)", color="ink")
bullets(s, "Diag side", 1340, 360, 484, 520, [
    "정답 후보의 사건이 사용자 기록 50개 안에 있는 행이 test H 29% · R 36%뿐",
    "오답도 25% · 30%로 비슷해 사건으로 정답 · 오답이 잘 안 갈림",
    "→ 매칭 대신 **카테고리 비율**로 바꿈",
    "→ 12/5 지도교수 제안: **C2를 사건 묶음으로 고정**",
], gap=14, size=22)

# ════════ 10. C2 고정 ════════
s = d.new("12/8 실행. α 0.5 · γ 1 · 128칸. 같은 후보 122,524행에서 다른 모델도 다시 돌림.")
d.frame(s, "04", "C2 고정 (12/8 ~)", "C2를 사건 묶음으로 고정하자 단독 성능이 +1.20%p 올랐다",
        "같은 Transformer에 SID만 바꿈 · 같은 test 122,524행에서 다른 모델도 다시 돌림")
chain(s, "C2F chain", MARGIN, 300, [("기사 E5", "gray"), ("카테고리 안 사건 묶기", "purple"),
                                    ("클릭 가중 KMeans → C2 고정", "purple"), ("RQ-VAE: C3만", "blue"),
                                    ("Transformer 그대로", "blue")], h=52, size=22, gap=48)
COL["c2f"] = "brand-blue"
hbars(s, "C2F bars", MARGIN, 400, 1180, [
    ("NAML", 29.37, "other", False),
    ("Ours: C2 고정 SID", 28.87, "c2f", True),
    ("Ours: 이전 SID (H)", 27.67, "cat", False),
    ("NRMS 제목 + 부제목", 26.24, "other", False),
    ("NRMS 제목", 24.71, "other", False),
    ("TIGER (C2 고정 SID)", 21.53, "other", False)], 31, xmin=15, row_h=66)
sub(s, "C2F side heading", 1340, 400, 480, "읽는 법", color="ink")
bullets(s, "C2F side", 1340, 450, 484, 460, [
    "NAML과 차이 1.64 → **0.50%p**",
    "validation에서는 NAML = Ours = 27.94%",
    "NAML seed 흔들림 ± 0.40이라 아직 차이 단정 어려움",
    "SID 겹침 8.5% → 62.7%인데도 올랐다",
], gap=14, size=22)

# ════════ 11. C2 고정 이후 변형 ════════
s = d.new("12/8~12/14. 기준 28.87% 대비. 파란 띠 ±0.25 = SID를 seed만 바꿔 다시 만들어도 생기는 흔들림.")
d.frame(s, "04", "C2 고정 (12/8 ~)", "그 뒤 바꿔 본 것들은 다시 만들 때의 흔들림과 구분되지 않았다",
        "C2 고정 기준(28.87%) 대비 test Top-1 변화 %p · 파란 띠 = SID를 seed만 바꿔 다시 만든 차이(±0.25)")
delta_rows(s, "Var bars", MARGIN, 300, 1180, [
    ("설정 넓혀 다시 튜닝", -0.04, False),
    ("SID seed만 바꿔 다시 만들기", -0.25, False),
    ("새 기사 배정 기준 0.3 → 0.1", -0.99, False),
    ("LLM으로 빈 개체 채우기 (12/10 TODO1)", -0.61, False),
    ("카테고리마다 C2 K = 3", -0.78, False),
    ("카테고리마다 C2 K = 5", 0.62, False),
    ("카테고리마다 C2 K = 7", 0.07, False),
    ("카테고리마다 C2 K = 9", -0.97, False)], 1.2, 0.25, row_h=64, label_w=520)
sub(s, "Var side heading", 1340, 300, 480, "읽는 법", color="ink")
bullets(s, "Var side", 1340, 350, 484, 560, [
    "K = 5는 test 1등이지만 validation은 3등",
    "LLM 채움 버전에선 K 효과 방향이 반대",
    "LLM이 개체를 채워도 실제 사건이 된 기사는 **208개뿐** (72시간 안 짝 없음)",
    "새 기사 96%는 여전히 혼자 사건",
], gap=14, size=22)

# ════════ 12. Transformer SID 번호 진단 ════════
s = d.new("12/14. 재학습 없이 저장된 후보 점수만 분석. 0.25 비중은 test를 보고 고른 값이라 진단일 뿐.")
d.frame(s, "05", "진단 · 보조 로스 (12/14 ~)", "모델은 Train에서 흔했던 c3 번호 쪽으로 쏠린다",
        "정답 기사의 c3 번호가 Train에서 정답이었던 횟수별 test Top-1 (C2 고정 모델, 재학습 없음)")
bins = [("0회", 11.5, "4.7%"), ("1–9회", 8.9, "8.6%"), ("10–99회", 14.3, "12.1%"), ("100–999회", 31.9, "53.8%"),
        ("1000회+", 41.7, "20.8%")]
bx0, by0, bh, bw_ = MARGIN + 60, 330, 420, 120
base = by0 + bh
Y = lambda v: base - v / 45 * bh
for t in (0, 20, 40):
    hline(s, f"Bin grid {t}", bx0, Y(t), 5 * 180, color="hairline-soft")
    text(s, f"Bin tick {t}", bx0 - 60, Y(t) - 14, 50, 28, f"{t}", "footer", "muted", align="r")
rect(s, "Bin random", bx0, Y(20) - 1, 5 * 180, 2, fill="error")
text(s, "Bin random label", bx0 + 5 * 180 + 8, Y(20) - 16, 160, 32, "무작위 20%", "footer", "error", anchor="m")
for i, (lab, v, share) in enumerate(bins):
    x = bx0 + 30 + i * 180
    rect(s, f"Bin bar {i}", x, Y(v), bw_, base - Y(v), fill="stone" if v < 20 else "brand-blue", radius=3)
    text(s, f"Bin value {i}", x - 20, Y(v) - 34, bw_ + 40, 30, f"{v:.1f}%", "caption", "ink", align="c", weight=700,
         one_line=True)
    text(s, f"Bin label {i}", x - 30, base + 8, bw_ + 60, 30, lab, "caption", "charcoal", align="c", weight=600,
         one_line=True)
    text(s, f"Bin share {i}", x - 30, base + 40, bw_ + 60, 28, f"행 {share}", "footer", "muted", align="c")
hline(s, "Bin axis", bx0, base, 5 * 180, color="steel", width_px=2)
table(s, "Parts table", 1180, 320, [400, 240], 58, [
    ["후보 점수 조합", "test Top-1"],
    ["원래 c1 + c2 + c3", "28.87%"],
    ["c3 × 0.5", "30.18%"],
    ["c3 × 0.25", "30.48%"],
    ["c3 뺌 (c1 + c2)", "29.37%"],
    ["c2 뺌 (c1 + c3)", "27.06%"]], highlight_rows=(4,), align=["l", "c"])
text(s, "Parts note", 1180, 680, 644, 90, ["c3 비중은 test를 보고 고른 값이라", "성능 주장이 아니라 진단이다"],
     "caption", "steel")
takeaway(s, "Rare takeaway", 860, "흔한 c3 후보를 실제(22.5%)보다 많이(34.8%) 고름 → 쏠림은 c3 점수에서 나온다 (c2는 쏠림 없음)")

# ════════ 13. 보조 로스 ════════
s = d.new("12/14~16. 12/3 랩미팅의 'SID 번호 자체를 최적화' 제안을 가장 단순한 형태로 시험. 하드 네거티브 두 방식은 seed 42 validation만.")
d.frame(s, "05", "진단 · 보조 로스 (12/14 ~)", "정답 SID 번호를 맞히는 보조 로스: 효과 없음",
        "기존 로스 + λ × (정답 후보의 c1 · c2 · c3 번호 맞히기) · 정답 0.9, 나머지 0.1은 가까운 번호에 더 (소프트 타깃)")
# λ 꺾은선 (validation)
lams = ["0.5", "0.3", "0.1", "0.05", "0.01", "0.001"]
vals = [21.78, 22.61, 24.33, 25.54, 27.20, 27.87]
lx, ly, lw, lh_ = MARGIN + 60, 330, 900, 400
X = lambda i: lx + i / 5 * lw
Yl = lambda v: ly + lh_ - (v - 21) / 8 * lh_
for t in (21, 23, 25, 27, 29):
    hline(s, f"Lam grid {t}", lx, Yl(t), lw, color="hairline-soft")
    text(s, f"Lam tick {t}", lx - 60, Yl(t) - 14, 50, 28, f"{t}", "footer", "muted", align="r")
rect(s, "Lam base", lx, Yl(27.94) - 1, lw, 2, fill="steel")
text(s, "Lam base label", lx + lw + 10, Yl(27.94) - 16, 200, 32, "기준 27.94%", "footer", "steel", anchor="m")
arrow(s, "Lam line", [(X(i), Yl(v)) for i, v in enumerate(vals)], color="brand-blue", width_pt=2.5, head=False)
for i, (l, v) in enumerate(zip(lams, vals)):
    dot(s, f"Lam point {i}", X(i), Yl(v), 8, fill="brand-blue", line="brand-blue")
    text(s, f"Lam value {i}", X(i) - 60, Yl(v) + (16 if i == 5 else -40), 120, 28, f"{v:.2f}", "footer", "ink",
         align="c", weight=600, one_line=True)
    text(s, f"Lam x {i}", X(i) - 50, ly + lh_ + 10, 100, 28, l, "footer", "steel", align="c")
text(s, "Lam x label", lx, ly + lh_ + 40, lw, 28, "λ (validation Top-1, seed 3개 평균)", "footer", "steel", align="c")
sub(s, "Aux side heading", 1180, 330, 640, "결과", color="ink")
bullets(s, "Aux side", 1180, 380, 644, 500, [
    "λ가 클수록 낮음 · 거의 끈 **λ 0.001만 기준과 같음**",
    "그 λ의 test 28.99% ± 0.28 (기준 +0.12%p, 흔들림 안)",
    "하드 네거티브 방향(flip · far)으로 바꿔도 23.78 · 23.84% vs 23.83%",
    "흔한 c3 쏠림도 그대로 (37.45 → 37.2%), (c1, c2)는 17.1 → 35%",
], gap=14, size=22)
takeaway(s, "Aux takeaway", 860, "쏠림은 ε 모양이 아니라 ‘정답 번호 맞히기’ 자체에서 커지는 것으로 보인다 (해석)")

# ════════ 14. 정리 ════════
s = d.new("현재까지의 답과 다음 단계. 12/17 랩미팅에서 정한 방향은 확인 후 채우기.")
d.frame(s, "06", "정리", "현재까지의 답 (12/17 기준, 결론 아님)",
        "실험이 진행 중이라 아래는 지금까지 확인한 결과다")
cols = [("확인한 것", [
            "C2를 **사건 묶음으로 고정**하면 단독 +1.20%p (NAML과 0.50%p)",
            "인기 · 나이 위 SID 몫은 **+0.40 ~ +0.75%p**, 대부분은 카테고리",
            "Transformer는 **흔한 c3 쪽으로 쏠림**"]),
        ("효과가 불확실한 것", [
            "LLM 개체 채우기 · K 고정 · 보조 로스",
            "모두 다시 만들 때의 흔들림(±0.25) 수준",
            "H vs R: 결합에선 R이 +0.37%p, SID는 seed 1개"]),
        ("다음 단계", [
            "**M3** 흔한 정답 번호일수록 보조 로스 약하게",
            "**M4** 최고 점수 오답과의 간격 벌점",
            "C2 고정 SID에 인기 · 나이 · 카테고리 결합",
            "M3 · M4 시험 · MIND 재현"])]
for i, (h, items) in enumerate(cols):
    x = MARGIN + i * 592
    hline(s, f"Sum rule {i}", x, 300, 544, color="brand-blue" if i == 0 else "hairline", width_px=3)
    text(s, f"Sum heading {i}", x, 322, 544, 40, h, "heading-md", "brand-blue-deep", size=30, one_line=True)
    bullets(s, f"Sum list {i}", x, 386, 544, 420, items, "body", gap=14)
takeaway(s, "Sum takeaway", 860, "다음 아이디어: 하드 네거티브 = ‘SID가 닮은 오답’이 아니라 ‘모델 점수가 높은 오답’ (M3 · M4)")

# ════════ 15. 감사 ════════
s = d.new()
text(s, "Thanks title", MARGIN, 420, 1728, 130, "들어주셔서 감사합니다", "section-title", "ink")
text(s, "Thanks subtitle", MARGIN, 570, 1728, 44,
     "질문 받겠습니다 · 자세한 숫자는 최종 보고서와 부록(랩미팅 발표 자료)에 있습니다", "body-lg", "steel", one_line=True)
d.footer(s, "코드: github.com/minji1217/SID_Project")

d.save(OUT)
probs = check(OUT)
print(f"저장: {OUT}  ({d.n}장)")
for w_ in WARNINGS + probs:
    print("  !", w_)
if d.n != TOTAL:
    print(f"  ! 장 수 {d.n} ≠ TOTAL {TOTAL}")
