"""랏코 덱 예제 (6장). 새 덱은 이 파일을 복사해서 고친다.

    python example_deck.py            → example_deck.pptx (같은 폴더)
    python example_deck.py out.pptx   → 원하는 경로
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from charts import SERIES, bullets, dotplot, legend, lines, stat, sub, takeaway, vbars  # noqa: E402
from rakko import MARGIN, WARNINGS, Deck, check, hline, table, text  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "example_deck.pptx"
TOTAL = 6
d = Deck(TOTAL, "꼬리말 왼쪽 — 데이터 · 기준 한 줄")
SERIES.update({"A": "brand-blue", "B": "brand-purple", "base": "stone"})   # 계열 색은 덱 전체에서 고정
CH = {"01": "결과", "02": "정리"}

# 1. 표지
s = d.new("발표자 노트: 숫자 출처와 계산 기준을 여기에 적는다.")
text(s, "Deck label", MARGIN, 300, 1200, 32, "프로젝트 · 보고 이름", "chapter", "brand-blue-deep")
text(s, "Cover title", MARGIN, 352, 1700, 260, ["표지 제목 첫 줄", "둘째 줄"], "cover-title", "ink")
text(s, "Cover subtitle", MARGIN, 664, 1600, 44, "한 줄 부제", "body-lg", "steel", one_line=True)
for i, (lab, val) in enumerate([("작성", "이름"), ("날짜", "2026. 12. 01")]):
    text(s, f"Meta label {i}", MARGIN + i * 220, 880, 600, 26, lab, "footer", "muted")
    text(s, f"Meta value {i}", MARGIN + i * 220, 910, 600, 32, val, "table", "ink", weight=600)

# 2. 목차
s = d.new()
text(s, "Title", MARGIN, 112, 1728, 72, "목차", "title", "ink", anchor="m")
text(s, "Subtitle", MARGIN, 192, 1728, 40, "두 부분", "subtitle", "steel", anchor="m")
hline(s, "Header rule", MARGIN, 256, 1728)
for i, (no, name, q) in enumerate([("01", "결과", "막대 · 꺾은선 · 표"), ("02", "정리", "결론")]):
    y = 340 + i * 160
    text(s, f"Agenda {no} number", 132, y, 110, 70, no, "stat-lg", "brand-blue", size=56, weight=800)
    text(s, f"Agenda {no} name", 252, y + 2, 600, 40, name, "heading-md", "ink", one_line=True)
    text(s, f"Agenda {no} q", 252, y + 46, 600, 32, q, "caption", "steel", one_line=True)
d.footer(s)

# 3. 막대 + 설명
s = d.new()
d.frame(s, "01", CH["01"], "제목은 결론 한 문장", "부제는 무엇을 쟀는지 (단위 · 기준)")
vbars(s, "Bars", MARGIN, 330, 1100, 540, ["기준", "+항목 1", "+항목 2\n(두 줄 이름)"],
      [("A", [43.9, 44.8, 45.7]), ("B", [43.9, 44.9, 45.8])], 46.2, [44, 45, 46], ymin=43.5, cat_h=76)
legend(s, "Bars legend", MARGIN + 52, 920, [("A", "실험 A"), ("B", "실험 B")])
sub(s, "Points heading", MARGIN + 1170, 330, 558, "읽는 법", color="ink", size=24)
bullets(s, "Points", MARGIN + 1170, 380, 558, 400, ["**굵게**와 [[파란 굵게]] 표시", "한 줄에 한 가지"], "body")

# 4. 꺾은선 + 점 그림
s = d.new()
d.frame(s, "01", CH["01"], "꺾은선과 반복 실행 점 그림", "x는 같은 간격 범주 · 강조 위치에 띠와 값")
lines(s, "Line", MARGIN, 300, 840, 520, [1, 3, 6, 12, 24], [("light", [40, 42, 43.5, 44.3, 43.6]), ("A", [41, 43, 44, 44.8, 44.2])],
      39, 46, [40, 42, 44, 46], hi=3, xlabel="창 (시간)", label_dy=[16, -46])
dotplot(s, "Dots", MARGIN + 900, 320, 828, [("A", [44.6, 44.8, 45.0], "A"), ("B", [44.8, 44.9, 44.9], "B")],
        44.4, 45.2, [44.5, 45], row_h=110, label_w=120)
takeaway(s, "Takeaway", MARGIN, 880, 1728, "결론 한 줄 — 파란 띠")

# 5. 표 + 큰 숫자
s = d.new()
d.frame(s, "02", CH["02"], "표와 큰 숫자", "표 첫 행은 머리글, 강조 행은 파스텔 블루")
table(s, "Table", MARGIN, 300, [400, 220, 220], 72,
      [["조합", "A", "B"], ["기준", "43.88%", "43.91%"], ["최종", "**45.71%**", "**45.84%**"]],
      highlight_rows=(2,), align=["l", "r", "r"], bold_cols=(0,))
stat(s, "Stat", MARGIN + 1000, 300, 600, "+1.83 · +1.93", "큰 숫자 라벨", "설명 첫 줄\n둘째 줄", color="brand-purple")

# 6. 감사
s = d.new()
text(s, "Thanks title", MARGIN, 420, 1728, 130, "들어주셔서 감사합니다", "section-title", "ink")
d.footer(s, "출처 · 저장소 한 줄")

d.save(OUT)
probs = check(OUT)
print(f"저장: {OUT}  ({d.n}장)")
for w_ in WARNINGS + probs:
    print("  !", w_)
if d.n != TOTAL:
    print(f"  ! 장 수 {d.n} ≠ TOTAL {TOTAL}")
