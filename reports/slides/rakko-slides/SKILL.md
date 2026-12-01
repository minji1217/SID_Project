---
name: rakko-slides
description: 랏코(Rakko) 디자인의 16:9 PowerPoint 덱을 python-pptx로 만든다. "랏코 디자인으로", "랏코 덱", "pptx 슬라이드 만들어줘"처럼 랏코 스타일 발표 자료(실험 결과 보고, 랩미팅, 논문 리뷰 등)를 요청받으면 사용한다.
---

# 랏코 슬라이드 키트

흰 바탕 · 검정 제목 · 파랑/보라 강조 · Pretendard 한 글꼴의 16:9 덱을 **편집 가능한 pptx 도형**으로 만든다.

| 파일 | 역할 |
|---|---|
| `DESIGN.md` | 디자인 규칙 전체 (색 토큰, 글자 크기, 틀, 여백, 도식). 처음 쓸 때 한 번 읽는다 |
| `rakko.py` | 기본 부품: `Deck`, `text`, `rect`, `box`, `chip`, `chain`, `pill`, `arrow`, `hline`, `dot`, `table`, `formula`, `check` |
| `charts.py` | 도표 · 블록: `vbars`, `hbars`, `hbars_pair`, `dbars`, `dotplot`, `waterfall`, `lines`, `stat`, `takeaway`, `legend`, `sub`, `bullets`, `stepcard` |
| `example_deck.py` | 6장짜리 예제. **새 덱은 이 파일을 복사해서 시작한다** |

## 준비 (한 번)

```bash
pip install python-pptx Pillow lxml
```

- **Pretendard 글꼴 (필수):** OTF 파일을 `~/.fonts/pretendard/` 에 둔다. 다른 곳에 두면 `RAKKO_FONT_DIR` 환경변수로 알려 준다.
  - 필요한 파일: `Pretendard-{Regular,Medium,SemiBold,Bold,ExtraBold,Black}.otf`
  - 받는 곳: https://github.com/orioncactus/pretendard 릴리스(static OTF) 또는 npm `pretendard` 패키지. OFL 라이선스.
  - 발표하는 컴퓨터에도 Pretendard가 설치돼 있어야 글꼴이 바뀌지 않는다.
- **수식(`formula`)을 쓸 때만:** `pdflatex`, `pdftocairo` (TeX Live, poppler-utils)
- **렌더 확인용 (권장):** LibreOffice `soffice`, `pdftoppm`

## 만드는 순서

1. `example_deck.py`를 복사하고 `OUT`, `TOTAL`, 꼬리말, `CH`(장 이름)를 바꾼다.
2. 내용 슬라이드는 항상 `s = d.new(노트); d.frame(s, "01", 장 이름, 제목, 부제)`로 틀을 깐다.
3. 본문은 y 280 ~ 950, x `MARGIN`(96) ~ 1824 안에 놓는다. 머리말 선 y 256, 꼬리말 선 y 984.
4. 실행하면 저장 뒤 `check()`가 글꼴 · 18px 미만 글자 · 자동 맞춤을 검사해 문제를 출력한다.
5. **눈으로 확인한다.** 이 단계를 건너뛰지 않는다.

   ```bash
   soffice --headless --convert-to pdf deck.pptx && pdftoppm -r 60 -png deck.pdf p
   ```

   PNG를 열어 글자 겹침 · 넘침 · 잘림을 찾아 좌표나 문구를 고친다. 고친 장만 다시 렌더해 확인한다.

## 규칙 (사용자 선호, 지금까지의 수정에서 나온 것)

- **제목 = 결론 한 문장**, 부제 = 무엇을 어떤 단위 · 기준으로 쟀는지.
- 숫자의 출처와 계산 기준은 **발표자 노트**(`d.new("...")`)에 적는다. 슬라이드에서 뺀 설명도 노트로 옮긴다.
- **계열 색은 덱 전체에서 하나로 고정**한다 (`SERIES.update({...})`). 비교하는 실험이 둘이면 둘 다 모든 도표에 넣는다. 한쪽만 있는 항목(예: 다른 모델)은 회색으로 따로 표시한다.
- 축을 0이 아닌 곳에서 시작하면 `vbars(..., ymin=…)`처럼 자르고, 자동으로 붙는 "세로축은 …부터"를 지우지 않는다.
- 설명용으로 만든 예시 숫자는 "설명용 숫자"라고 적는다. 데이터로 재지 않은 해석은 해석이라고 노트에 남긴다.
- 이름 · 기호는 처음 나올 때 뜻을 적는다. 글자 기호(A, B, C …)보다 무엇을 더했는지 보이는 이름(예: `+항목`)을 쓴다.
- 고른 값 · 파라미터는 식 안에서 `[[값]]`(굵은 파랑)으로만 구분하고, 칩을 늘어놓지 않는다.
- 글자는 18px 미만 금지, 한 장에 핵심 메시지 하나. 빈 공간이 크면 도표를 키우거나 장을 합친다.
- 표 · 도표 안에 파일명 · 줄번호 같은 잔글씨를 넣지 않는다.

## 자주 쓰는 호출

```python
from rakko import Deck, MARGIN, check, WARNINGS, text, table, chip, rect, hline, formula
from charts import SERIES, vbars, hbars, hbars_pair, dbars, dotplot, waterfall, lines, stat, takeaway, legend, sub, bullets

d = Deck(TOTAL, "꼬리말")
s = d.new("노트"); d.frame(s, "01", "장 이름", "제목", "부제")
text(s, "이름", x, y, w, h, "글 **굵게** [[파랑]]", "body", "charcoal", one_line=True)   # 목록이면 문단 여러 개
table(s, "표", x, y, [열 폭...], 행 높이, [[머리글...], [행...]], highlight_rows=(2,), align=["l", "r"], bold_cols=(0,))
vbars(s, "막대", x, y, w, h, ["범주", "두 줄\n이름"], [("A", [..]), ("B", [..])], ymax, [눈금], ymin=..)
stat(s, "숫자", x, y, w, "45.7%", "라벨", "설명\n둘째 줄", color="brand-purple")
takeaway(s, "결론", MARGIN, 880, 1728, "한 줄 결론")
d.save(OUT); print(check(OUT), WARNINGS)
```

글자 스타일 이름: `cover-title`, `section-title`, `stat-lg`, `title`, `subtitle`, `chapter`, `heading-lg`, `heading-md`, `card-title`, `body-lg`, `body`, `table`, `caption`, `footer`, `badge`.
색 토큰: `ink`, `charcoal`, `steel`, `stone`, `muted`, `brand-blue`, `brand-blue-deep`, `brand-blue-200`, `brand-cyan`, `brand-purple`, `brand-lavender`, `surface`, `hairline`, `error`, `k-{gray,blue,green,amber,purple,red}-{fill,line,text}`.
