"""개별연구 최종 연구보고서(.docx)를 학교 양식에 채운다.

python reports/analysis/build_final_report_docx.py <양식.docx> <그림폴더> <출력.docx> [개인정보.json]
  - 양식: 「최종 연구보고서 및 지도교수 검토·확인서」 (merge_runs.py로 run을 합친 것)
  - 그림폴더: final_report_figures.py 로 만든 PNG + 부록 덱 썸네일(appx_deck.png)
숫자 출처: reports/EBNeRD_실험방법_상세정리.html, reports/HANDOFF_보고서작성.md,
          reports/EBNeRD_전처리_산출물_정리.html, reports/v2_재실험_결과_3seed.html
"""
import re
import sys
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

TPL, FIG, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

# 개인정보(이름 · 학번 · 이메일 · 연락처)는 저장소에 두지 않는다.
# 4번째 인자로 JSON 파일을 주면 그 값을, 없으면 양식의 "입력" 칸을 그대로 쓴다.
#   {"name": "...", "student_id": "...", "advisor": "...", "email": "...", "phone": "..."}
import json
PERSONAL = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8")) if len(sys.argv) > 4 else {}
def pv(key):
    return PERSONAL.get(key, "입력").replace(" 교수님", "")
d = docx.Document(TPL)

FONT = "Malgun Gothic"
NAVY = RGBColor(0x1B, 0x36, 0x5D)
BODY = RGBColor(0x23, 0x28, 0x32)
GRAYT = RGBColor(0x8C, 0x91, 0x9B)
SUBT = RGBColor(0x5F, 0x64, 0x6E)
CONTENT_DXA = 9749

counter = {"표": 0, "그림": 0}


# ------------------------------------------------------------------ 기본 도우미
def set_font(run, size=9.5, color=BODY, bold=False, italic=False):
    run.font.name = FONT
    rpr = run._r.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.insert(0, rf)
    for k in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(k), FONT)
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.bold = bold
    run.italic = italic


TOKEN = re.compile(r"(\*\*.+?\*\*|\[확인 필요[^\]]*\]|[☒☐])")  # 체크 상자는 따로 run (글꼴 대체 문제)


def add_rich(p, text, size=9.5, color=BODY, bold=False):
    """**굵게**, [확인 필요 …] (노란 형광) 을 지원."""
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = p.add_run(part[2:-2])
            set_font(r, size, color, True)
        elif part.startswith("[확인 필요"):
            r = p.add_run(part)
            set_font(r, size, RGBColor(0x9A, 0x34, 0x12), True)
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        else:
            r = p.add_run(part)
            set_font(r, size, color, bold)
    return p


def fmt(p, before=0, after=4, line=1.3, indent=None, hanging=None, align=None, keep_next=False):
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line
    if indent is not None:
        pf.left_indent = Cm(indent)
    if hanging is not None:
        pf.first_line_indent = Cm(-hanging)
    if align:
        p.alignment = align
    if keep_next:
        pf.keep_with_next = True


def new_par():
    p = d.add_paragraph()
    p._p.getparent().remove(p._p)
    return p


def shade(cell, hex_fill):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcpr.append(shd)


def set_borders(tbl, color="C8CDD5", sz=4):
    tblpr = tbl._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), str(sz))
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), color)
        b.append(e)
    tblpr.append(b)


def cell_margins(tbl, top=50, bottom=50, left=90, right=90):
    tblpr = tbl._tbl.tblPr
    m = OxmlElement("w:tblCellMar")
    for k, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        e = OxmlElement(f"w:{k}")
        e.set(qn("w:w"), str(v))
        e.set(qn("w:type"), "dxa")
        m.append(e)
    tblpr.append(m)


def set_widths(tbl, widths):
    grid = tbl._tbl.tblGrid
    for g, w in zip(grid.findall(qn("w:gridCol")), widths):
        g.set(qn("w:w"), str(w))
    for row in tbl.rows:
        for c, w in zip(row.cells, widths):
            tcpr = c._tc.get_or_add_tcPr()
            tcw = tcpr.find(qn("w:tcW"))
            if tcw is None:
                tcw = OxmlElement("w:tcW")
                tcpr.insert(0, tcw)
            tcw.set(qn("w:w"), str(w))
            tcw.set(qn("w:type"), "dxa")


def no_split(row):
    trpr = row._tr.get_or_add_trPr()
    e = OxmlElement("w:cantSplit")
    trpr.append(e)


# ------------------------------------------------------------------ 본문 블록
def caption(kind, text):
    counter[kind] += 1
    p = new_par()
    r = p.add_run(f"{kind} {counter[kind]}. ")
    set_font(r, 8.5, NAVY, True)
    add_rich(p, text, 8.5, SUBT)
    fmt(p, before=2 if kind == "그림" else 6, after=6 if kind == "그림" else 3,
        line=1.2, keep_next=(kind == "표"))
    return p


def make_table(header, rows, widths, gray_rows=(), bold_rows=(), size=8.5, align_num=True):
    tbl = d.add_table(rows=1 + len(rows), cols=len(header))
    tbl._tbl.getparent().remove(tbl._tbl)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_borders(tbl)
    cell_margins(tbl)
    set_widths(tbl, widths)
    for j, h in enumerate(header):
        c = tbl.rows[0].cells[j]
        shade(c, "1B365D")
        p = c.paragraphs[0]
        add_rich(p, h, size, RGBColor(0xFF, 0xFF, 0xFF), True)
        fmt(p, after=0, line=1.15, align=WD_ALIGN_PARAGRAPH.CENTER)
    # 머리행 반복
    trpr = tbl.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    trpr.append(th)
    # 정렬 규칙(열 단위로 통일): 첫 열은 왼쪽, 나머지 열은 모든 칸이 짧으면(22자 이하) 가운데, 하나라도 길면 왼쪽
    def _plain(v):
        return re.sub(r"\*\*", "", str(v))
    center_col = [j > 0 and all(len(_plain(r[j]).split("\n")[0]) <= 22 and "\n" not in str(r[j]) for r in rows)
                  for j in range(len(header))]
    for i, row in enumerate(rows):
        col = GRAYT if i in gray_rows else BODY
        for j, v in enumerate(row):
            c = tbl.rows[i + 1].cells[j]
            lines = str(v).split("\n")
            for k, line in enumerate(lines):
                p = c.paragraphs[0] if k == 0 else c.add_paragraph()
                add_rich(p, line, size, col, i in bold_rows)
                fmt(p, after=0, line=1.15,
                    align=WD_ALIGN_PARAGRAPH.CENTER if center_col[j] else WD_ALIGN_PARAGRAPH.LEFT)
        if i in bold_rows:
            for c in tbl.rows[i + 1].cells:
                shade(c, "EEF3FA")
        no_split(tbl.rows[i + 1])
    return tbl


def figure(name, text, width_cm=16.6):
    p = new_par()
    p.add_run().add_picture(str(FIG / f"{name}.png"), width=Cm(width_cm))
    fmt(p, before=6, after=0, line=1.0, align=WD_ALIGN_PARAGRAPH.CENTER, keep_next=True)
    return [p, caption("그림", text)]


def H3(text):
    p = new_par()
    add_rich(p, text, 9.5, NAVY, True)
    fmt(p, before=8, after=3, line=1.2, keep_next=True)
    return [p]


def P(text):
    p = new_par()
    add_rich(p, text)
    fmt(p, after=4)
    return [p]


def B(text, level=0):
    p = new_par()
    add_rich(p, ("•  " if level == 0 else "–  ") + text)
    fmt(p, after=2, indent=0.45 + 0.45 * level, hanging=0.4)
    return [p]


def NOTE(text):
    """계획 대비 변경 한 줄 안내 (본문 안)."""
    p = new_par()
    r = p.add_run("계획 대비 변경  ")
    set_font(r, 8.5, RGBColor(0x9A, 0x34, 0x12), True)
    add_rich(p, text, 8.5, SUBT)
    fmt(p, before=1, after=5, line=1.2, indent=0.2)
    return [p]


def keep_table_together(t):
    """작은 표가 두 쪽으로 갈리지 않게: 모든 행 안 나누기 + 마지막 행 전까지 다음 행과 붙이기."""
    n = len(t.rows)
    for i, row in enumerate(t.rows):
        no_split(row)
        if i < n - 1:
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.keep_with_next = True


def TABLE(cap, header, rows, widths, **kw):
    t = make_table(header, rows, widths, **kw)
    if len(rows) <= 12:          # 긴 표(seed별 결과 · 수행 기록)는 쪽을 넘겨도 된다
        keep_table_together(t)
    return [caption("표", cap), t, spacer()]


def spacer(after=4):
    p = new_par()
    fmt(p, after=after, line=1.0)
    return p


def insert_before(anchor_el, blocks):
    for b in blocks:
        el = b._tbl if hasattr(b, "_tbl") else b._p
        anchor_el.addprevious(el)


def flat(*groups):
    out = []
    for g in groups:
        out.extend(g if isinstance(g, list) else [g])
    return out


def remove(el):
    el.getparent().remove(el)


# ------------------------------------------------------------------ 양식 칸 도우미
def put_cell(cell, lines, size=None, color=BODY, bold=False, keep_fmt=True):
    """셀 내용을 lines(문자열 목록)로 바꾼다. 첫 run의 크기를 따른다."""
    first = cell.paragraphs[0]
    if size is None:
        size = first.runs[0].font.size.pt if first.runs and first.runs[0].font.size else 8.5
    pf = first.paragraph_format
    for p in cell.paragraphs[1:]:
        remove(p._p)
    for r in list(first.runs):
        remove(r._r)
    for k, line in enumerate(lines):
        p = first if k == 0 else cell.add_paragraph()
        if k > 0:
            p.paragraph_format.line_spacing = pf.line_spacing
            p.paragraph_format.alignment = pf.alignment      # 둘째 줄부터도 첫 줄 정렬을 따른다
        if line.startswith("• ") or line.startswith("– "):
            add_rich(p, line, size, color, bold)
            p.paragraph_format.left_indent = Cm(0.35)
            p.paragraph_format.first_line_indent = Cm(-0.35)
        else:
            add_rich(p, line, size, color, bold)
        p.paragraph_format.space_after = Pt(2)


def vcenter(cell):
    """셀 세로 가운데 정렬."""
    tcpr = cell._tc.get_or_add_tcPr()
    for e in tcpr.findall(qn("w:vAlign")):
        tcpr.remove(e)
    v = OxmlElement("w:vAlign")
    v.set(qn("w:val"), "center")
    tcpr.append(v)


def tick(cell, label):
    for p in cell.paragraphs:
        for r in p.runs:
            if label in r.text:
                r.text = r.text.replace("☐ " + label, "☒ " + label).replace("☐  " + label, "☒  " + label)


# ================================================================== 표지 · 기본 정보
T = d.tables
info = T[1]
put_cell(info.cell(1, 1), [pv("name")], color=BODY)
put_cell(info.cell(1, 3), [pv("student_id")], color=BODY)
put_cell(info.cell(2, 1), ["AI•SW대학원 / 석사과정"], color=BODY)
put_cell(info.cell(2, 3), ["AI•SW전공 / PRecS 연구실"], color=BODY)
put_cell(info.cell(3, 1), [pv("advisor")], color=BODY)
put_cell(info.cell(3, 3), [pv("email")], color=BODY)
put_cell(info.cell(4, 1), [pv("phone")], color=BODY)
put_cell(info.cell(4, 3), ["2026년 12월 19일"], color=BODY)
put_cell(info.cell(5, 1), [
    "국문: 뉴스 추천을 위한 이벤트 인지형 의미 ID 학습: RQ-VAE 기반 접근",
    "영문: Event-aware Semantic ID Learning for News Recommendation: An RQ-VAE-based Approach",
    "(수행계획서 과제명과 같음)",
], color=BODY)

# ================================================================== 1. 연구 개요 및 최종 요약
summ = T[3]
def add_page_break_before(par):
    """문단 앞 쪽 나누기 (pPr 스키마 순서: pStyle · keepNext · keepLines 뒤)."""
    ppr = par._p.get_or_add_pPr()
    if ppr.find(qn("w:pageBreakBefore")) is not None:
        return
    e = OxmlElement("w:pageBreakBefore")
    after = [c for c in ppr if c.tag in (qn("w:pStyle"), qn("w:keepNext"), qn("w:keepLines"))]
    if after:
        after[-1].addnext(e)
    else:
        ppr.insert(0, e)


for _p in d.paragraphs:
    if _p.text.startswith("5. 지도교수 최종 검토 및 이수 승인"):
        add_page_break_before(_p)                      # 5장(평가 · 판정 · 서명)은 양식처럼 한 쪽에
        break
for _p in d.paragraphs:
    if _p.text.startswith("1. 연구 개요 및 최종 요약"):
        _ppr = _p._p.get_or_add_pPr()
        _e = OxmlElement("w:pageBreakBefore")   # 1장은 2쪽 한 장에 (스키마 순서: pStyle · keepNext · keepLines 뒤)
        _after = [c for c in _ppr if c.tag in (qn("w:pStyle"), qn("w:keepNext"), qn("w:keepLines"))]
        if _after:
            _after[-1].addnext(_e)
        else:
            _ppr.insert(0, _e)
        break
set_widths(summ, [2300, CONTENT_DXA - 2300])
put_cell(summ.cell(0, 1), [
    "**[국문 초록]** 기존 Semantic ID는 각 자리의 의미가 보장되지 않는다는 한계가 있다. 본 연구는 뉴스 기사가 사건에 대한 서술이라는 점에 착안해, 기사마다 카테고리(c1) · 사건 코드(c2) · 남은 차이(c3) · 충돌 순번(c4)으로 된 Semantic ID(SID)를 RQ-VAE로 만들고, 사용자 클릭 이력으로 노출 후보의 SID 확률을 계산하는 Transformer로 다음 클릭을 예측했다. 후보 5개 중 클릭 기사를 맞히는 test Top-1에서 SID Transformer 단독은 27.67%로 NRMS(26.40%)와 공개 TIGER(20.19%)보다 높았고 NAML(29.31%)보다 낮았다. c2를 카테고리 안 사건 묶음으로 미리 고정하자 28.87%로 올라, 같은 후보에서 NAML(29.37%)과의 차이가 0.50%p로 줄었다. 이 데이터는 인기 · 최신성만으로 43.9%가 나올 만큼 인기 편향이 강하다. 재학습 없이 인기 · 나이 · 사용자 카테고리 비율과 SID 점수를 결합하면 45.90%(실험 H) · 46.27%(실험 R)이고, SID 없는 기준선 대비 SID의 기여는 +0.40 · +0.75%p였다. 본 연구는 의미 구조를 담은 SID 설계와 SID 기여를 분리해 측정하는 실험 틀을 제시했다. 연구는 진행 중이며, 본 보고서는 2026년 12월 17일까지의 중간 결과다.",
    "**[Abstract]** Treating a news article as a description of an event, we build a hierarchical Semantic ID (category, event, residual, collision index) with an RQ-VAE and score candidate articles with a Transformer over a user’s click history. On EB-NeRD small, the SID Transformer reaches 27.67% Top-1 among five candidates, above NRMS (26.40%) and TIGER (20.19%) and below NAML (29.31%). Fixing the event code as click-weighted event clusters raises it to 28.87%, 0.50 points below NAML. Combined with popularity, recency and category preference without retraining, it reaches 45.90% / 46.27%, a SID gain of +0.40 / +0.75 points. These are interim results as of 17 December 2026.",
])
put_cell(summ.cell(1, 1), [
    "• 국문 키워드: 뉴스 추천, 의미 ID(Semantic ID), 사건 클러스터링, RQ-VAE, 인기도·최신성 결합",
    "• 영문 Keywords: News recommendation, Semantic ID, Event clustering, RQ-VAE, Popularity and recency",
])
put_cell(summ.cell(2, 1), [
    "모든 변경은 주간 랩미팅에서 지도교수와 협의해 정했다. 항목별 계획 · 실제 · 사유는 맨 뒤 **[별첨]**에 정리했다.",
    "① 추천 방식: SID 생성 → 노출 후보 5개의 SID 점수 비교",
    "② 실험 추가: 인기 · 최신성 · 카테고리 비율의 재학습 없는 결합, NRMS · NAML 비교",
    "③ 주 지표: AUC · MAP · NDCG → Top-1 중심 (AUC · MRR · nDCG@5 병기)",
    "④ c2 학습: 사건 표현 학습 → 사건 평균 초기화(H · R 비교), 이후 사건 묶음으로 고정",
    "⑤ 범위: MIND는 경향이 반대라 EB-NeRD를 주 데이터셋으로 / 미수행: C2 고정 결합, 논문 초안",
])

# ================================================================== 2. 본문
paras = d.paragraphs
anchor = {i: paras[i] for i in range(len(paras))}
# 본문 작성 안내 상자 · 회색 안내 문구 삭제
remove(T[4]._tbl)

# ---------------- 2.1 ~ 2.4
S21 = flat(
    H3("2.1.1 배경"),
    P("최근 추천 연구는 아이템을 고정된 번호 대신 내용의 의미를 담은 짧은 코드열, 즉 Semantic ID(SID)로 나타내고 다음 아이템의 SID를 예측하는 생성형 추천으로 옮겨 가고 있다. 대표적인 TIGER[1]는 RQ-VAE[2]로 비슷한 아이템이 앞자리 코드를 공유하게 만들지만, 각 자리가 무엇을 뜻하는지는 보장하지 않는다."),
    P("뉴스 기사는 사건에 대한 서술이므로 카테고리 → 사건 → 기사별 차이로 나눌 수 있다. 본 연구는 이 구조를 SID 자리에 직접 넣어 c1 = 편집 카테고리, c2 = 같은 사건 기사들이 공유하는 사건 코드, c3 = 사건 안의 기사별 차이, c4 = 앞 세 자리가 같은 기사끼리의 순번으로 설계했다."),
    H3("2.1.2 관련 연구와 한계"),
    P("생성형 추천의 SID는 TIGER[1]처럼 아이템 임베딩을 RQ-VAE[2]로 단계별 양자화해 만든다. 앞자리는 큰 의미 묶음, 뒷자리는 세부 차이를 나타내도록 학습되지만, 어떤 자리가 카테고리나 사건 같은 도메인 구조에 대응하는지는 정해져 있지 않다. 또 TIGER는 다음 아이템의 SID를 생성하도록 학습하므로, 학습 때 본 아이템이 다시 등장하는 상황을 전제로 한다."),
    P("뉴스 추천에서는 NRMS[4], NAML[9]처럼 기사 제목 · 본문 · 카테고리를 직접 읽어 사용자 이력과 후보를 비교하는 텍스트 기반 모델이 표준 기준선으로 쓰인다. EB-NeRD[3]처럼 새 기사가 대부분이고 인기 · 최신성이 강한 데이터에서는 두 접근 모두 한계가 있다. 본 연구는 사건 구조를 SID 자리에 넣고 후보 비교 방식으로 학습해 두 한계를 함께 다루고자 했다."),
    H3("2.1.3 문제 정의와 연구 질문"),
    P("데이터는 덴마크 뉴스 서비스 Ekstra Bladet의 EB-NeRD small[3]이다. 과제는 한 노출 화면에 보인 기사 5개(정답 1, 오답 4) 중 사용자가 클릭한 기사를 맞히는 것이다. test 정답 기사의 98%는 train 기간에 한 번도 클릭되지 않은 새 기사이고, 기사는 발행 후 12시간 안에 전체 클릭의 91%를 받는다. 연구 질문은 다음과 같다."),
    B("**RQ1** 카테고리 · 사건 · 남은 차이 구조의 SID를 재구성 품질과 구분력을 유지하며 만들 수 있는가?"),
    B("**RQ2** 사건을 만들 때 개체 표기를 문자열 정규화, Wikidata 전역 매핑, 문맥 기반 연결 중 어떻게 다뤄야 하는가?"),
    B("**RQ3** c2 코드북을 사건 평균으로 초기화할 때 기사 임베딩 h(실험 H)와 카테고리 잔차 r1(실험 R) 중 어느 공간이 나은가?"),
    B("**RQ4** SID Transformer는 NRMS[4], NAML[9], 공개 TIGER에 비해 어느 수준인가?"),
    B("**RQ5** 인기 · 최신성이 강한 데이터에서 SID는 얼마나 기여하는가?"),
    NOTE("RQ5는 11월 중간 점검 이후 추가했다. RQ2는 계획서 RQ3에 해당한다. → 별첨 3번"),
)

S22 = flat(
    H3("2.2.1 전체 구성"),
    P("데이터 전처리부터 SID 생성, 모델 학습, 비교 실험과 분석까지 전 과정을 직접 설계하고 수행했다. 전체 파이프라인은 그림 1의 아홉 단계로 구성된다. 전처리에서 기사 · 개체 · 사건을 정의하고, RQ-VAE로 SID를 만든 뒤, 사용자별 이력과 후보 행을 구성해 Transformer를 학습 · 평가한다."),
    figure("fig1_pipeline", "전체 파이프라인"),
    H3("2.2.2 데이터와 기간 분할"),
    P("train 주간(7일)으로 학습하고, 원래 validation 주간의 노출을 시간순으로 나눠 앞 50%를 validation(설정 선택), 뒤 50%를 test(최종 평가)로 사용했다(그림 2). 같은 노출은 양쪽에 동시에 들어가지 않는다. 전처리 결과 규모는 표 1과 같다."),
    figure("fig2_timeline", "기간 분할. history는 train 시작 전 3주간의 클릭 기록이다."),
    TABLE("전처리 결과 규모",
          ["항목", "값", "설명"],
          [["Train 기사", "10,419", "train history · 현재 기사 · 클릭 · 노출 목록의 합집합"],
           ["Validation-only 기사", "2,741", "학습 후 SID를 새로 받는 기사"],
           ["train 노출 행 / 사용자", "232,887 / 15,143", "클릭이 1개 이상인 노출"],
           ["카테고리 (c1)", "25", "Train 기사에 나온 24개 + 미등록"],
           ["Train 사건", "9,794", "기사 1개 사건 9,470 · 2개 이상 324 · 최대 39개"]],
          [2800, 1900, 5049]),
    H3("2.2.3 전처리와 사건 정의"),
    P("미래 정보가 섞이지 않도록 카테고리 매핑, 개체 정규화, IDF, 흔한 개체 제외, 사건 정의, RQ-VAE 학습은 모두 Train 기사로만 계산했다."),
    B("**원본 검사**: 기사 · 이력 · 노출 파일의 컬럼 형식과 참조 무결성(노출 기록의 기사가 기사 파일에 있는지)을 먼저 검사했다."),
    B("**Train 기사 범위**: train 이력 · 현재 기사 · 클릭 기사에 더해 노출만 된 기사까지 포함했다. 이 수정으로 SID가 없어 버려지던 train 노출 595개가 0개가 되었다."),
    B("**기사 표현**: 제목과 부제목을 multilingual-e5-base[5]로 768차원 임베딩하고 길이 1로 정규화했다."),
    B("**개체 정규화**: 데이터에 포함된 NER 결과를 ‘유형::표기’ 키로 바꾸고, 소유격 · 하이픈 · 공백 차이를 통합하는 규칙 697개를 적용했다. Train 기사의 1% 이상에 나오는 흔한 개체 48개는 제외했다."),
    B("**사건**: 발행 72시간 안의 기사 쌍에서 개체 IDF 가중 Jaccard 유사도가 0.3 이상이면 연결하고, 연결된 묶음을 하나의 사건으로 정했다. IDF = log((N+1)/(df+1)) + 1이다."),
    H3("2.2.4 SID 생성 (RQ-VAE)"),
    P("RQ-VAE는 기사 임베딩 h에서 카테고리 벡터 Q1[c1]을 빼 잔차 r1을 만들고, r1을 c2 코드북(128개), 남은 잔차를 c3 코드북(512개)으로 양자화한다(그림 3). 학습 전에 Train 사건별 평균을 KMeans로 묶어 c2 코드북을 초기화하며, 이 평균을 h로 구하면 실험 H, r1로 구하면 실험 R이다. Train 기사의 c2는 r1에 가장 가까운 코드이고, 새 기사는 새 사건을 만들지 않고 Train 사건에 붙어 그 사건의 c2를 물려받는다. 붙일 사건은 ① 개체 유사도 0.3 이상인 사건, ② 없으면 72시간 안 사건 중 임베딩 코사인이 가장 높은 사건, ③ 그래도 없으면 전체 사건 중 코사인이 가장 높은 사건 순으로 정했다."),
    P("설정은 코드북 크기, 잠재 차원, 양자화 방식, 손실 계수를 바꿔 탐색했다. 복원 손실뿐 아니라 SID 충돌률, 사건 안 c2 일관성, 코드 사용 수를 함께 보고 uniqueness 손실을 추가한 설정을 선택했다(표 2)."),
    TABLE("RQ-VAE 설정 선택",
          ["구분", "내용"],
          [["탐색 범위", "c2 코드북 64 ~ 512, c3 코드북 128 ~ 1024, 잠재 64 ~ 512, 양자화 STE · Gumbel · Rotation, 손실 계수"],
           ["판단 기준", "복원 손실, (c1, c2, c3) 충돌률, 사건 안 c2 일관성, 코드북 사용 수"],
           ["선택 결과", "충돌률 31.56% → 24.39%, 복원 손실 0.1499 → 0.1525, 사건 c2 일관성 75.07% → 74.15%"],
           ["최종 설정", "768 → 잠재 128, 코드북 25·128·512, 손실 계수 재구성 1.0 · codebook 0.25 · commitment 0.1 · uniqueness 0.05"]],
          [2000, 7749], align_num=False),
    figure("fig4_sid", "SID 구조. 위: c1 → c2 → c3 잔차 양자화. 아래 왼쪽: 실험 H와 R의 차이. 아래 오른쪽: 새 기사의 사건 코드 부여 순서."),
    NOTE("계획서는 사건 표현으로 c2 코드북을 학습하는 방식이었으나, 지도교수와 논의해 Train 기사는 기사별 최근접 코드, 새 기사는 Train 사건의 c2를 상속하도록 바꿨다. 초기화 공간은 두 가지를 모두 실험했다. → 별첨 4번"),
    H3("2.2.5 학습 행 구성"),
    P("사용자 이력은 노출을 시간순으로 처리하며 이전 클릭을 누적한 것이고, 마지막 50개를 사용한다. 이번 노출에서 클릭한 기사는 이력에 넣지 않았다. 후보는 정답 1개와 같은 노출 목록의 오답 4개로 구성하며, 정답과 SID가 같은 오답은 제외했다(그림 4). 이 규칙으로 train 노출 232,292개 중 99.91%에서 행을 만들 수 있었다. 원본 파일은 정답이 항상 첫 자리여서 후보 순서를 섞었다."),
    figure("fig3_1pos4neg", "노출 한 번에서 학습 · 평가 행을 만드는 규칙"),
    H3("2.2.6 SID Transformer"),
    P("Transformer는 이력의 SID 열을 읽고 후보마다 SID 점수 log P(c1) + log P(c2 | c1) + log P(c3 | c1, c2)를 계산한다. 후보 5개의 점수에 softmax를 적용해 정답의 cross entropy를 줄이도록 학습한다. 설정은 6단계 그리드 탐색으로 정했다(표 3)."),
    TABLE("SID Transformer 설정",
          ["항목", "값"],
          [["입력", "이력 마지막 50개의 SID"],
           ["모델", "d_model 256 · head 8 · 2층 · d_ff 1024 · dropout 0"],
           ["학습", "AdamW lr 5e-5 · batch 128 · 최대 30 epoch · patience 5"],
           ["seed", "42 · 123 · 2026 (결과는 세 seed 평균)"]],
          [2400, 7349], align_num=False),
    NOTE("계획서는 다음 기사의 SID를 생성하는 방식이었으나, 노출 후보끼리 점수를 비교하는 방식으로 학습 · 평가했다. 생성 방식은 공개 TIGER로 따로 비교했다. → 별첨 1번"),
    H3("2.2.7 재학습 없는 점수 결합"),
    P("학습된 Transformer는 그대로 두고 후보 점수에 인기, 나이, 사용자 카테고리 비율을 가중합했다(그림 5). 인기는 노출 직전 12시간 동안의 전체 클릭 수, 나이는 발행 후 경과 시간이다. 카테고리 비율은 사용자 이력 중 후보와 카테고리가 같은 비율로, SID가 아닌 원본 카테고리에서 계산하므로 SID 없는 기준선(인기 · 나이 + 카테고리)을 따로 두어 SID 기여를 분리했다. 가중치는 인기 창 · 인기 · 나이 · 카테고리 비율 · 레벨 비중의 후보 값 조합 중 validation Top-1이 가장 높은 것을 seed와 실험마다 따로 고르고, test에는 한 번만 적용했다."),
    figure("fig5_fusion", "재학습 없는 점수 결합. 파란 상자는 SID를 사용하는 항이다. 가중치는 seed 3개에서 가장 많이 선택된 값이다(*는 중앙값)."),
    NOTE("인기 · 최신성 결합은 계획서에 없던 실험으로, 중간 점검에서 받은 과제에 따라 추가했다. → 별첨 3번"),
    H3("2.2.8 비교 모델과 평가 지표"),
    B("**공개 TIGER**[6]: 정답 SID를 생성하도록 학습하고, 채점은 후보 5개의 SID 확률로 했다. 하이퍼파라미터는 우리 Transformer와 같게 맞췄다."),
    B("**NRMS**[4] · **NAML**[9]: Microsoft Recommenders[7]의 공개 구현을 같은 행 · 지표로 실행했다. NRMS는 제목(또는 제목 + 부제목)을 multi-head self-attention으로 읽고, NAML은 제목 + 부제목(30단어) · 본문(앞 50단어) · 카테고리 · 서브카테고리를 따로 읽어 관점별 중요도로 합친다. 단어 임베딩은 덴마크어 fastText[8]를 사용했다. lr {5e-5, 1e-4, 2e-4} × dropout {0.1, 0.2, 0.3} 9개 조합을 validation으로 골랐다."),
    B("**평가 지표**: Top-1(주 지표), AUC, MRR, nDCG@5를 test 행마다 계산해 평균했다. 무작위 선택은 Top-1 20%, AUC 0.5이고, test 약 12만 행에서 Top-1 표준오차는 약 0.14%p다."),
    NOTE("계획서의 주 지표는 AUC · MAP · NDCG였다. 행마다 정답이 1개라 MAP는 MRR과 같으므로 MRR로 보고했다. → 별첨 2번"),
    H3("2.2.9 재현 절차"),
    P("전처리(python -m src.main preprocess, 내보내기 직전 자동 검사) → RQ-VAE 학습과 SID 생성(gin 설정) → Transformer 입력 생성(python -m src.main post-rqvae) → seed 42 · 123 · 2026 학습 → validation으로 결합 가중치 선택 → test 1회 평가 순서로 재현한다. 실험마다 새 출력 폴더를 쓰며, 저장소 구조와 명령은 부록 3에 정리했다."),
    H3("2.2.10 실험 환경과 연구윤리"),
    B("**데이터**: 공개 데이터셋 EB-NeRD small을 제공처의 연구 목적 이용 조건에 따라 내려받아 사용했다. 정제 절차(유효 기사 선별, 개체 정규화, 사건 정의)는 2.2.3절과 같다."),
    B("**장비 · 소프트웨어**: 연구실 GPU 서버(AWS)에서 Python, PyTorch, polars, Hugging Face transformers, gin-config를 사용했고, NRMS · NAML은 TensorFlow 2.15 기반 공개 구현을 사용했다. 코드는 GitHub 저장소에서 관리했다(부록 3)."),
    B("**연구윤리 · 보안**: 사용자 ID는 데이터셋이 제공한 익명 값만 사용하고 다른 정보와 결합하지 않았다. 사람을 대상으로 한 실험이 없어 IRB 승인은 해당하지 않으며, 계산 실험만 수행해 실험실 안전 수칙 관련 사항도 해당하지 않는다. 데이터와 결과 파일은 서버에만 두고 저장소에는 코드와 설정만 올렸다. 모든 설정은 validation으로만 골랐고 test 결과를 보고 고른 값은 없다."),
)

S23 = flat(
    H3("2.3.1 사건 구성 방식 비교 (RQ2)"),
    P("사건 알고리즘은 고정하고 개체 키 표현만 바꾼 세 조건을 비교했다(표 4). 사건에는 정답 라벨이 없어 그래프 지표와 사례로 판단했다. Wikidata 전역 매핑(B)은 연결(edge)이 4.7% 늘어 수치상 가장 좋았지만, 증가분 일부가 잘못된 전역 ID에서 나왔다. 예를 들어 ‘danmark’가 국가가 아닌 동명 항목으로, ‘FCK’가 다른 축구팀으로 연결되었고, 이런 오류는 해당 개체가 나오는 모든 기사로 퍼진다(표 5). B에서 새로 생긴 edge 72개 중 34개는 서로 다른 표기가 같은 ID로 묶여 생겼지만, 38개는 개체 통합으로 IDF가 바뀌어 경계값 0.3을 넘은 것이었다. 기사별 문맥 연결(C)은 같은 개체 키의 7.3%가 기사마다 다른 ID나 원래 키로 갈렸고, 이 파편화 때문에 edge 171개를 잃어(그중 69.6%가 파편화 원인) 전체 edge가 오히려 줄었다. 반면 좋은 통합 사례도 있었다. 같은 사건을 다룬 두 기사에서 ‘OUH’와 ‘Odense Universitetshospital’이 같은 ID로 묶여 유사도가 0.249에서 0.380으로 올라 하나의 사건이 되었다. 그러나 개선 폭이 edge +4.7%, 기사 1개 사건 −0.48%로 작고 오류가 데이터 전체로 퍼질 수 있어, 오류 위험 · 표현 일관성 · 재현성을 기준으로 문자열 정규화(A)를 주조건으로 정했다."),
    TABLE("개체 처리 방식별 사건 그래프 (Train 기사 기준)",
          ["지표", "A. 문자열 정규화", "B. Wikidata 전역", "C. 문맥 기반 연결"],
          [["edge (유사도 ≥ 0.3)", "843", "883", "816"],
           ["Train 사건 / 기사 1개 사건", "9,145 / 8,839", "9,113 / 8,797", "9,164 / 8,875"],
           ["새 기사: 기존 사건에 연결 / 새 사건", "121 / 3,001", "129 / 2,993", "110 / 3,012"]],
          [3700, 2000, 2000, 2049]),
    TABLE("Wikidata 전역 매핑이 잘못 연결한 대표 개체",
          ["개체 키 (등장 수)", "전역 매핑 결과", "기사 문맥상 맞는 대상"],
          [["LOC::danmark (2,185)", "동명 항목 (국가 아님)", "덴마크 (국가)"],
           ["ORG::fck (218)", "1. FC Kaiserslautern", "FC København"],
           ["ORG::bbc (168)", "Brown, Boveri & Cie", "BBC (방송사)"]],
          [3200, 3200, 3349], align_num=False),
    P("기사 1개 사건이 많은 주된 원인은 연결 방식이 아니라 개체 부재였다. 72시간 안에 제목이나 본문이 같은 기사 97쌍 중 95쌍이 다른 사건이었고, 그중 78쌍은 한쪽 이상에 개체가 없었다."),
    H3("2.3.2 SID 품질 (RQ1 · RQ3)"),
    P("학습에 쓰지 않은 새 기사 2,741개로 평가했다(표 6). 실험 H는 예전 전처리(V1)보다 재구성 손실이 조금 낮고 코드 사용이 비슷했다. 실험 R은 c2 코드를 128개 중 59개만 사용했고 충돌률이 높았다. R은 학습 전에 r1 = h − Q1[카테고리]의 사건 평균으로 c2 코드북을 초기화하는데, 이때 카테고리 벡터는 무작위이고 크기가 h보다 약 2.5배 커서(평균 노름 0.26 대 0.10) 초기 중심이 카테고리 쪽으로 몰리고 많은 코드가 끝까지 쓰이지 않은 것으로 보인다. SID로 압축했다가 복원한 벡터와 원본의 코사인은 평균 0.93이었다. 13,160개 기사 모두에 중복 없는 SID가 부여되었다(표 7). 새 기사의 89%는 개체가 아니라 72시간 안 사건과의 임베딩 코사인으로 사건에 붙었다."),
    TABLE("RQ-VAE 평가 (새 기사 2,741개)",
          ["지표", "V1", "실험 H", "실험 R"],
          [["재구성 손실 (↓)", "0.1525", "0.1508", "0.1522"],
           ["충돌률 (↓)", "12.22%", "13.39%", "19.30%"],
           ["c2 코드 사용 (128개 중)", "128", "128", "59"],
           ["c3 코드 사용 (512개 중)", "496", "485", "481"]],
          [4000, 1900, 1900, 1949]),
    TABLE("SID 생성 결과 (Train 10,419 + 새 기사 2,741 = 13,160개)",
          ["항목", "실험 H", "실험 R"],
          [["SID 중복 (c4 포함)", "0", "0"],
           ["Train 기사의 c2 종류 / (c1, c2) 조합 수", "128 / 1,048", "59 / 659"],
           ["다른 기사와 앞 세 자리가 겹치는 기사", "15.1%", "24.4%"],
           ["새 기사: 개체 유사도로 연결", "34", "35"],
           ["새 기사: 72시간 안 임베딩 코사인으로 연결", "2,439", "2,434"],
           ["새 기사: 전체 사건 코사인으로 연결", "268", "272"]],
          [5200, 2274, 2275]),
    P("SID가 내용의 유사성을 반영하는지도 확인했다. SID 앞자리를 더 많이 공유하는 기사 쌍일수록 본문 TF-IDF 유사도가 높아졌고(SID 다름 0.029 → (c1, c2) 같음 0.080 → (c1, c2, c3) 같음 0.248), NRMS의 기사 입력을 원본 임베딩에서 SID로 바꿔도 성능의 96.5%가 유지되었다(표 8)."),
    TABLE("SID 앞자리 공유 정도와 내용 유사도 (예전 전처리 SID)",
          ["평가", "SID 다름", "(c1, c2) 같음", "(c1, c2, c3) 같음"],
          [["본문 TF-IDF 코사인 (평균)", "0.029", "0.080", "0.248"],
           ["원본 임베딩 코사인 (평균)", "0.799", "0.847", "0.907"],
           ["사람 평가: 내용이 매우 비슷한 비율", "0 / 30쌍", "4 / 15그룹", "23 / 30그룹"]],
          [3700, 1900, 2000, 2149]),
    H3("2.3.3 단독 모델 비교 (RQ4)"),
    P("SID Transformer 단독은 H 27.67% · R 27.51%로 NRMS와 공개 TIGER보다 높았지만, 본문과 카테고리를 함께 읽는 NAML보다는 1.64%p 낮았다(표 9). 네 지표의 순서는 모두 같았다. TIGER는 공개 설정에서 17%대였고 하이퍼파라미터를 우리 모델과 맞추면 약 3%p 올랐지만 무작위 수준이었으며, 세 seed 모두 첫 epoch 이후 validation이 떨어졌다. 정답의 98%가 처음 보는 기사여서 다음 SID를 생성하는 학습이 일반화되지 않는 것으로 보인다. 이력을 5개로 줄이면 모든 모델이 0.7 ~ 2.4%p 떨어졌고 순서는 같았다(표 10)."),
    TABLE("단독 모델 비교 (test, seed 3개 평균). 회색은 SID를 쓰지 않는 모델",
          ["모델", "Top-1 (%)", "AUC", "MRR", "nDCG@5"],
          [["SID Transformer (H)", "27.67 ± 0.15", "0.5845", "0.5233", "0.6409"],
           ["SID Transformer (R)", "27.51 ± 0.30", "0.5850", "0.5227", "0.6405"],
           ["공개 TIGER (H / R)", "20.19 / 20.63", "0.509 / 0.518", "—", "—"],
           ["NAML", "29.31 ± 0.49", "0.6047", "0.5384", "0.6525"],
           ["NRMS (제목 + 부제목)", "26.40 ± 0.49", "0.5728", "0.5129", "0.6330"],
           ["NRMS (제목)", "25.06 ± 0.21", "0.5611", "0.5024", "0.6249"]],
          [3400, 1900, 1500, 1400, 1549], gray_rows=(3, 4, 5)),
    TABLE("이력 길이에 따른 단독 모델 (test Top-1 %, seed 3개 평균). 회색은 SID를 쓰지 않는 모델",
          ["모델", "이력 50개", "이력 5개", "차이"],
          [["SID Transformer (H / R)", "27.67 / 27.51", "25.53 / 25.40", "−2.15 / −2.11"],
           ["NAML", "29.31", "26.98", "−2.34"],
           ["NRMS (제목 + 부제목)", "26.40", "24.04", "−2.36"],
           ["NRMS (제목)", "25.06", "23.90", "−1.16"]],
          [3700, 2000, 2000, 2049], gray_rows=(1, 2, 3)),
    H3("2.3.4 C2 고정: 사건 묶음으로 c2를 미리 정하기"),
    P("2.3.7절의 진단에서 학습된 c2가 사용자의 사건을 반영하지 못하는 것으로 나타나, c2를 학습에 맡기지 않고 전처리에서 고정했다. 같은 카테고리 안에서만 사건을 묶고, 사건마다 클릭 수에 따른 무게를 주어 KMeans로 c2 번호와 중심을 정했다. 카테고리별 c2 개수는 클릭 수요에 비례해 총 128개를 배분했다. 사건 무게와 배분 강도는 validation으로 골랐다(표 11). RQ-VAE는 임베딩에서 c2 중심을 뺀 잔차로 c3만 학습하고, Transformer는 그대로 두었다. 새 기사는 같은 카테고리 · 72시간 안 사건과 개체 유사도가 0.3 이상이면 그 사건의 c2를, 아니면 자기 카테고리 안에서 임베딩이 가장 가까운 c2 중심을 받는다."),
    TABLE("C2 고정 설정 선택 (validation Top-1 %, seed 42)",
          ["사건 무게 지수 α · 배분 지수 γ · c2 개수", "validation Top-1", "1등과 차이"],
          [["α 0.5 · γ 1 · 128 (선택)", "27.93", "—"],
           ["α 0.5 · γ 0.5 · 128", "27.33", "−0.60"],
           ["α 0 · γ 1 · 128", "27.14", "−0.79"],
           ["α 1 · γ 1 · 128", "26.26", "−1.67"],
           ["α 0.5 · γ 1 · 256", "25.66", "−2.27"]],
          [4800, 2600, 2349], bold_rows=(0,)),
    P("이 SID로 test Top-1은 28.87% ± 0.20이 되어 기존 H보다 1.20%p 올랐다. 같은 후보에서 다른 모델을 다시 실행하면 NAML과의 차이는 0.50%p로 줄었고, validation에서는 두 모델이 27.94%로 같았다(표 12). 기사 간 SID 충돌은 8.5%에서 62.7%로 늘었지만 성능은 올랐다."),
    P("새 기사는 대부분 사건에 붙지 못했다. 새 기사 2,741개 중 96.1%가 기존 사건과 연결되지 않아 자기 카테고리 안에서 임베딩이 가장 가까운 c2를 받았다. 원인은 개체 유사도 0.3 미만 65.3%, 개체 없음 29.8%, 72시간 안 같은 카테고리 사건 없음 5.0%였고, 기준을 0.1로 낮춰도 85.1%가 연결되지 않았다. Train에서도 개체가 없는 기사 2,266개(21.7%)는 모두 혼자 사건이었다."),
    TABLE("C2 고정 SID와 같은 후보에서의 비교 (test 122,524행, seed 3개). 회색은 SID를 쓰지 않는 모델",
          ["모델", "test Top-1 (%)", "validation", "기존 후보 대비"],
          [["NAML", "29.37 ± 0.40", "27.94", "+0.06"],
           ["SID Transformer (C2 고정)", "28.87 ± 0.20", "27.94", "+1.20"],
           ["NRMS (제목 + 부제목)", "26.24 ± 0.27", "25.74", "−0.16"],
           ["NRMS (제목)", "24.71 ± 0.42", "25.40", "−0.35"],
           ["공개 TIGER", "21.53 ± 0.29", "20.22", "+1.34"]],
          [3900, 2000, 1800, 2049], gray_rows=(0, 2, 3), bold_rows=(1,)),
    P("이후 몇 가지 변형을 시험했다(표 13). SID를 seed만 바꿔 다시 만들어도 0.25%p가 움직였기 때문에, 이보다 작은 차이는 같은 수준으로 보았다. 개체가 없는 기사 3,050개에 LLM으로 개체를 채웠다. 먼저 개체가 있는 기사 300개로 시험했을 때 원래 개체의 69.7%를 찾았고, 원래에 없던 개체 51개를 직접 확인한 결과 65%는 원래 NER이 놓친 실제 개체였으며 지어낸 개체는 없었다. 전체를 채우면 97.9%가 개체를 얻었지만 실제로 사건에 묶인 기사는 208개뿐이었고 성능은 0.61%p 낮았다. 카테고리마다 c2 개수를 같게 고정한 실험은 K = 5가 test에서 가장 높았지만 validation에서는 낮았고, LLM 개체 버전에서는 방향이 반대여서 일관된 효과로 보기 어렵다. 공개 TIGER를 RQ-VAE부터 그대로 쓰면 20.27%로 무작위 수준이었다."),
    TABLE("C2 고정 이후 변형 실험 (test Top-1 %, seed 3개)",
          ["변형", "test Top-1", "기준 대비"],
          [["기준: C2 고정 (클릭 수요 비례 128개)", "28.87", "—"],
           ["설정 범위를 넓혀 다시 튜닝", "28.83", "−0.04"],
           ["SID를 seed만 바꿔 다시 생성", "28.62", "−0.25"],
           ["새 기사 사건 연결 기준 0.3 → 0.1", "27.88", "−0.99"],
           ["LLM으로 빈 개체 채우기", "28.26", "−0.61"],
           ["카테고리마다 c2 3 / 5 / 7 / 9개", "28.09 / 29.49 / 28.94 / 27.90", "−0.78 / +0.62 / +0.07 / −0.97"]],
          [4400, 2900, 2449], bold_rows=(0,)),
    P("카테고리별 c2 개수 고정 실험(표 14)에서 validation은 K가 커질수록 꾸준히 낮아졌고, test 1등인 K = 5는 validation에서 3등이었다. AUC는 수요 비례 배분이 가장 높아, 주 결과는 수요 비례 배분으로 유지했다."),
    TABLE("카테고리별 c2 개수 고정 (원래 개체, seed 3개 평균)",
          ["c2 배분", "c2 개수", "validation Top-1", "test Top-1", "test AUC"],
          [["클릭 수요 비례 (주 결과)", "128", "27.94", "28.87 ± 0.20", "0.6022"],
           ["카테고리마다 3개", "70", "27.96", "28.09 ± 0.55", "0.5905"],
           ["카테고리마다 5개", "109", "27.39", "29.49 ± 0.13", "0.5963"],
           ["카테고리마다 7개", "147", "26.71", "28.94 ± 0.30", "0.5991"],
           ["카테고리마다 9개", "181", "26.62", "27.90 ± 0.38", "0.5888"]],
          [3300, 1400, 1800, 1900, 1349], bold_rows=(0,)),
    H3("2.3.5 Transformer의 SID 코드 편향 진단"),
    P("C2 고정 모델의 후보별 c1 · c2 · c3 점수를 나눠 분석했다. 정답 기사의 c3 코드가 Train에서 정답이었던 횟수가 100회 미만인 test 행(25.4%)은 Top-1이 8.9 ~ 14.3%로 무작위보다 낮았고, 1,000회 이상인 행은 41.7%였다(표 15). 후보 중 Train에서 가장 흔했던 c3를 가진 후보는 실제로 22.5%만 정답이지만 모델은 34.8%를 1등으로 골랐다. c2에서는 이런 편향이 없었다. c3 점수의 비중만 줄여 다시 순위를 매기면 Top-1이 오르는 것으로 보아(표 16), 편향은 c3 점수에서 나온다. 다만 표 16의 비중은 test를 보고 정한 값이므로 성능 개선이 아니라 진단 결과로만 해석한다."),
    TABLE("정답 기사의 c3 코드가 Train에서 정답이었던 횟수별 test Top-1 (C2 고정, seed 3개 평균)",
          ["Train 정답 횟수", "test 행 비율", "Top-1 (%)"],
          [["0회", "4.7%", "11.5"],
           ["1 ~ 9회", "8.6%", "8.9"],
           ["10 ~ 99회", "12.1%", "14.3"],
           ["100 ~ 999회", "53.8%", "31.9"],
           ["1,000회 이상", "20.8%", "41.7"]],
          [3800, 2900, 3049]),
    TABLE("c3 점수 비중에 따른 test Top-1 (재학습 없음, 진단용)",
          ["후보 점수", "test Top-1 (%)", "차이"],
          [["c1 + c2 + c3 (원래)", "28.87", "—"],
           ["c1 + c2 + 0.5 × c3", "30.18", "+1.31"],
           ["c1 + c2 (c3 제외)", "29.37", "+0.50"],
           ["c1 + c3 (c2 제외)", "27.06", "−1.81"]],
          [4800, 2600, 2349], bold_rows=(0,)),
    P("편향을 줄이기 위해 정답 후보의 c1 · c2 · c3 코드를 직접 맞히는 보조 손실을 추가했다. 정답 코드에 0.9, 나머지 0.1을 코드북 거리에 따라 나눈 소프트 타깃을 사용했다. 보조 손실 비중을 키울수록 성능이 낮아졌고, 가장 작은 비중(0.001)에서만 기준과 같았다(test 28.99%, +0.12%p, 표 17). 보조 손실을 쓰면 흔한 c3 후보를 고르는 비율이 오히려 33.5%에서 37.5%로 늘었다. 0.1을 먼 코드에 더 주거나 가까운 코드를 제외하는 하드 네거티브 방식으로 바꿔도 validation 차이는 0.1%p 안이었고 편향도 그대로였다. 정답 코드에 주는 0.9가 Train에서 자주 정답이던 코드의 점수를 높이기 때문으로 보인다."),
    TABLE("보조 손실 비중 λ에 따른 결과 (C2 고정, seed 3개 평균)",
          ["설정", "validation Top-1", "기준과 차이", "test Top-1"],
          [["기준 (보조 손실 없음)", "27.94", "—", "28.87 ± 0.20"],
           ["λ 0.5", "21.78", "−6.16", "—"],
           ["λ 0.1", "24.33", "−3.61", "—"],
           ["λ 0.01", "27.20", "−0.73", "—"],
           ["λ 0.001 (validation 1등)", "27.87", "−0.06", "28.99 ± 0.28"]],
          [3700, 2000, 1900, 2149], bold_rows=(0,)),
    H3("2.3.6 인기 · 최신성과 점수 결합 (RQ5)"),
    P("test 정답 기사는 노출 시점에 발행 후 중앙값 3.2시간이고, 마지막 클릭이 중앙값 0.9분 전이었다. 기사 일반의 수명도 짧아, 클릭이 20개 이상인 기사 1,180개는 발행 후 3시간에 72시간 클릭의 51%, 12시간에 91%를 받았고 반감기 중앙값은 2.3시간이었다. 그래서 학습 없이 직전 클릭이 가장 많은 후보만 골라도 Top-1이 42.9%, 나이를 더하면 43.9%다. 반대로 가장 최근에 발행된 후보만 고르면 18.6%로 무작위보다 낮아, 나이는 인기와 함께 쓸 때만 오래된 기사의 예전 클릭을 깎는 역할을 한다. 인기를 세는 창을 0.5 ~ 72시간으로 바꿔 보면 validation과 test 모두 12시간이 가장 높았다(그림 6)."),
    figure("fig6_window", "인기 창 길이에 따른 Top-1 (seed 3개 평균). 실선은 test, 점선은 validation."),
    P("인기 · 나이 위에 SID 점수를 더하면 +0.90 · +0.95%p였고, 같은 위치에서 NRMS는 +0.13%p였다. 그러나 사용자 카테고리 비율은 SID 없이도 +1.62%p를 더했다. 카테고리 기준선 위에 SID 점수와 레벨 가중치를 더한 최종 결과는 H 45.90% · R 46.27%이고, SID의 기여는 +0.40 · +0.75%p로 작지만 seed 3개 × H · R 모두 양수였다(그림 7, 표 18, 표 19). AUC는 단독 0.58에서 최종 0.75로 올라 추천 모델로 쓸 수 있는 수준이 되었다. 카테고리 기준선 없이 본 SID 기여(+1.8 ~ 1.9%p)의 절반 이상이 카테고리 정보였음을 기준선을 추가해 확인했다."),
    figure("fig7_steps", "단계별 test Top-1 (seed 3개 평균). 연한 막대는 SID를 쓰지 않는 기준선, 회색은 NRMS · NAML이다."),
    TABLE("결합 단계별 결과 (seed 3개 평균, 인기 창 12시간)",
          ["조합", "test Top-1 H", "test Top-1 R", "test AUC H / R"],
          [["SID Transformer 단독", "27.67", "27.51", ".5845 / .5850"],
           ["인기 · 나이 (SID 없음)", "43.88", "43.91", ".7370 / .7372"],
           ["인기 · 나이 + SID", "44.78", "44.86", ".7433 / .7445"],
           ["인기 · 나이 + 카테고리 (SID 없음)", "45.50", "45.53", ".7476 / .7478"],
           ["인기 · 나이 + 카테고리 + SID", "45.81", "46.02", ".7493 / .7513"],
           ["+ 레벨 가중치 = 최종", "45.90", "46.27", ".7502 / .7523"],
           ["NRMS + 인기 · 나이", "44.01", "—", "—"]],
          [4200, 1700, 1700, 2149], gray_rows=(6,), bold_rows=(5,)),
    TABLE("SID 기여 (Top-1 %p, seed 3개 평균)",
          ["비교", "test H · R", "validation H · R"],
          [["카테고리 없이: (인기 · 나이 + SID) − 인기 · 나이", "+0.90 · +0.95", "+0.98 · +1.10"],
           ["카테고리 위에서: 최종 − (인기 · 나이 + 카테고리)", "+0.40 · +0.75", "+0.63 · +0.87"]],
          [5200, 2274, 2275], bold_rows=(1,)),
    H3("2.3.7 사건 정보 분석"),
    P("사건 정보를 점수에 직접 더하는 두 방식은 효과가 거의 없었다. 같은 사건 기사들의 클릭 합(사건 인기)은 validation에서 가중치 0이 선택되었다. 자기 클릭이 있는 후보는 기사 인기가 이미 순서를 정하므로 사건 인기가 순서를 바꿀 수 있는 후보는 직전 클릭이 0인 후보뿐인데, 이런 후보는 정답의 1.27%, 오답의 7.55%여서 올리면 오답이 더 많이 올라간다. 사용자 이력의 사건 비율(사건 매칭)은 +0.71 · +0.61%p를 올렸지만, 이를 나눠 보면 같은 사건이어서 얻은 몫은 +0.02 · +0.09%p이고 같은 카테고리여서 얻은 몫이 +0.68 · +0.52%p였다(표 20). 정답 후보의 사건이 사용자 이력에 있는 행은 test H 29% · R 36%이고 오답도 25% · 30%로 비슷해, 사건으로는 정답과 오답이 잘 갈리지 않았다. 이 결과로 매칭을 카테고리 비율로 바꿨다."),
    TABLE("사건 매칭이 보탠 몫의 분해 (Top-1 %p, seed 3개 평균)",
          ["구분", "test H · R", "validation H · R"],
          [["같은 사건이어서 얻은 몫", "+0.02 · +0.09", "+0.09 · +0.12"],
           ["같은 카테고리여서 얻은 몫", "+0.68 · +0.52", "+0.77 · +0.54"]],
          [4600, 2574, 2575], bold_rows=(1,)),
    P("Transformer의 c2 확률은 사용자의 사건 비율과 거의 무관했고(순위 상관 +0.08 · −0.02), Train에서 그 사건이 정답이었던 횟수와 함께 움직였다(+0.30 · +0.21). train 정답 대부분은 자주 정답이던 기사지만 test 정답의 98.3%는 처음 보는 기사라, train에서 배운 ‘인기 사건이면 높게’가 test에서는 맞지 않는다. 다만 Train에서도 사건 비율만으로 정답을 가르는 AUC가 0.52 수준이어서, 데이터 자체에 사건 단위 취향 신호가 약하다. 레벨 가중치에서도 c3 비중은 0 ~ 0.25가 선택되어 c3는 거의 쓰이지 않았다."),
    H3("2.3.8 H와 R 비교, seed 안정성, 함께 학습"),
    P("단독 성능은 H가 조금 높았고(+0.16%p), 결합 최종은 R이 +0.37%p 높았다. 둘 다 seed 편차 수준이고 SID는 seed 하나로만 만들었으며, R은 c2 코드를 절반 이하만 쓰므로 아직 결정하지 않았다. 최종 결합 결과의 seed 간 범위는 H 0.06 · R 0.24%p로 작았다. 인기 · 나이를 Transformer 학습 안에 함께 넣으면 H 42.92% · R 43.07%로, 학습 후 더한 44.21% · 44.23%보다 낮았다(seed 42, 24시간 창)."),
    H3("2.3.9 오류 및 한계"),
    B("SID 생성 학습(TIGER 방식)은 새 기사가 대부분인 test에서 무작위 수준이었다. 본 연구의 후보 비교 방식은 노출 후보가 주어지는 평가에 맞춘 것으로, 전체 기사에서 찾는 검색형 추천 성능은 측정하지 않았다."),
    B("사건 정보를 직접 활용한 방식은 효과가 없었고, c2를 사건으로 고정했을 때만 성능이 올랐다. 새 기사의 96%가 기존 사건에 연결되지 못해, test에서는 대부분 임베딩이 가장 가까운 c2를 받는다."),
    B("c3 점수가 Train의 흔한 코드 쪽으로 편향되어 있고, 보조 손실로는 해결되지 않았다. 재학습 없이 c3 비중을 줄인 진단에서는 Top-1이 올랐지만, 이 비중을 validation으로 고른 설정에서도 개선이 남는지는 아직 확인하지 않았다."),
    B("C2 고정 SID로는 인기 · 나이 · 카테고리 결합을 아직 하지 않아, 결합 최종 결과(45.90 · 46.27%)는 이전 SID 기준이다. NAML · NRMS에도 같은 결합을 적용한 비교는 하지 않았다."),
    B("자원 제약으로 RQ-VAE와 SID는 seed 하나로 만들고 Transformer만 seed 3개로 반복해, SID 자체의 편차는 일부만 측정했다. 데이터와 결과가 GPU 서버에만 있어 결과 숫자는 서버에서 만든 요약 파일에서 옮겼다."),
    B("사건에는 정답 라벨이 없어 사건 품질은 그래프 지표와 사례로만 판단했다."),
)

S24 = flat(
    H3("2.4.1 연구 질문에 대한 현재까지의 답"),
    P("실험이 진행 중이므로 아래는 최종 결론이 아니라 12월 17일까지 확인한 결과다. 주요 수치는 표 21에 모았다."),
    TABLE("주요 결과 요약 (test Top-1, seed 3개 평균)",
          ["구분", "결과", "근거"],
          [["SID 단독 (H / R)", "27.67% / 27.51%", "2.3.3절, 표 9"],
           ["C2 고정 SID 단독", "28.87% (+1.20%p)", "2.3.4절, 표 12"],
           ["NAML (같은 후보)", "29.37% (차이 0.50%p)", "2.3.4절, 표 12"],
           ["인기 · 나이 (모델 없음)", "43.88% / 43.91%", "2.3.6절, 표 18"],
           ["결합 최종 (H / R)", "45.90% / 46.27%", "2.3.6절, 표 18"],
           ["카테고리 위 SID 기여 (H / R)", "+0.40 / +0.75%p", "2.3.6절, 표 19"]],
          [3600, 3300, 2849], align_num=False),
    B("**RQ1**: 카테고리 · 사건 · 남은 차이 구조의 SID를 13,160개 기사에 중복 없이 부여했고, SID 앞자리 공유 정도가 내용 유사도와 일치했다. c2를 사건 묶음으로 고정한 SID가 단독 성능이 가장 높았다(28.87%)."),
    B("**RQ2**: Wikidata 전역 매핑은 연결 수가 많았지만 잘못된 전역 ID 위험이 있어 문자열 정규화를 주조건으로 두었다. 개체 보강(LLM)은 성능을 높이지 못했다."),
    B("**RQ3**: H와 R의 차이는 seed 편차 수준이며 아직 결정하지 않았다."),
    B("**RQ4**: SID Transformer는 NRMS와 TIGER보다 높고, C2 고정 후 NAML과의 차이가 0.50%p로 줄었다."),
    B("**RQ5**: 인기 · 최신성과 카테고리 위에서 SID의 기여는 +0.40 ~ +0.75%p로 작지만 일관되게 양수였다."),
    H3("2.4.2 기여"),
    B("뉴스의 카테고리 · 사건 구조를 SID 자리에 넣는 전처리 · 사건 정의 · 새 기사 코드 부여 절차를 미래 정보 없이 구현했다."),
    B("인기 · 최신성이 강한 데이터에서 SID의 기여를 분리해 측정하는 실험 틀(재학습 없는 결합, SID 없는 기준선, validation 기반 선택)을 만들었다."),
    B("진단을 통해 사건 매칭의 효과가 카테고리에서 왔고 Transformer의 c3가 흔한 코드 쪽으로 편향된다는 것을 확인해, SID의 효과를 과대평가하지 않도록 했다."),
    H3("2.4.3 향후 계획"),
    B("c3 편향 완화: 흔한 정답 코드일수록 보조 손실을 약하게 하는 가중치, 점수가 가장 높은 오답과의 간격에 벌점을 주는 margin 손실을 시험한다."),
    B("C2 고정 SID에 인기 · 나이 · 카테고리를 결합하고, NAML · NRMS에도 같은 결합을 적용해 결합 상태에서의 차이를 비교한다."),
    B("새 기사의 96%가 사건에 연결되지 못하는 문제를 줄이기 위해, 개체 추출 방식(덴마크어 공개 NER 모델 또는 정의를 명시한 LLM 추출)을 전체 기사에 다시 적용하는 방안을 비교한다."),
    B("학습 중 비슷한 사건이 구분되도록 기사 임베딩을 함께 학습하는 방식을 검토한다."),
    B("실험이 정리되면 논문화 여부를 지도교수와 논의하고, 코드와 재현 가이드를 정리해 공개한다."),
)

# ---------------- 2.5
REFS = [
    "[1] S. Rajput et al., “Recommender Systems with Generative Retrieval,” in Proc. NeurIPS, 2023.",
    "[2] D. Lee, C. Kim, S. Kim, M. Cho, and W.-S. Han, “Autoregressive Image Generation using Residual Quantization,” in Proc. CVPR, 2022.",
    "[3] J. Kruse et al., “EB-NeRD: A Large-Scale Dataset for News Recommendation,” in Proc. RecSys Challenge Workshop (RecSys ’24), 2024.",
    "[4] C. Wu, F. Wu, S. Ge, T. Qi, Y. Huang, and X. Xie, “Neural News Recommendation with Multi-Head Self-Attention,” in Proc. EMNLP-IJCNLP, 2019.",
    "[5] L. Wang et al., “Multilingual E5 Text Embeddings: A Technical Report,” arXiv:2402.05672, 2024.",
    "[6] E. Botta, “RQ-VAE-Recommender,” GitHub repository (commit 957d32b). [Online]. Available: https://github.com/EdoardoBotta/RQ-VAE-Recommender",
    "[7] A. Argyriou, M. González-Fierro, and L. Zhang, “Microsoft Recommenders: Best Practices for Production-Ready Recommendation Systems,” in Companion Proc. Web Conf., 2020.",
    "[8] E. Grave, P. Bojanowski, P. Gupta, A. Joulin, and T. Mikolov, “Learning Word Vectors for 157 Languages,” in Proc. LREC, 2018.",
    "[9] C. Wu, F. Wu, M. An, J. Huang, Y. Huang, and X. Xie, “Neural News Recommendation with Attentive Multi-View Learning,” in Proc. IJCAI, 2019.",
]
S25 = []
for r in REFS:
    p = new_par()
    add_rich(p, r, 9)
    fmt(p, after=2, indent=0.7, hanging=0.7, line=1.2)
    S25.append(p)

# 문단 번호: 2.1 heading=5, guide 6, placeholder 7 ; 2.2 = 8, guide 9-11, ph 12 ; 2.3 = 13, guide 14-15, ph 16 ;
# 2.4 = 17, guide 18, ph 19 ; 2.5 = 20, guide 21, sample 22
plan = [(7, [6], S21), (12, [9, 10, 11], S22), (16, [14, 15], S23), (19, [18], S24), (22, [21], S25)]
for ph, guides, blocks in plan:
    insert_before(anchor[ph]._p, blocks)
    remove(anchor[ph]._p)
    for g in guides:
        remove(anchor[g]._p)

# ================================================================== 3. 주차별 실적
wk = T[5]
set_widths(wk, [1150, 2050, 5249, 1300])
acts = {
    1: ("완료", ["원본 검사, 전처리(기사 · 개체 · 사건), 개체 처리 방식 비교(문자열 정규화로 결정)",
                 "9월: RQ-VAE 설정 탐색, 사건 평균 기반 코드북 초기화, 학습 행(1pos4neg) 구성 규칙 구현(행 생성 99.88%)",
                 "산출물: 전처리 데이터, RQ-VAE 입력 폴더, 설정 탐색 결과"]),
    2: ("완료", ["10/1: Transformer 그리드 탐색으로 설정 확정, 레벨 가중치 확인",
                 "10/8: SID 품질 평가(정성 · 정량), NRMS 입력을 SID로 교체해 96.5% 유지 확인",
                 "산출물: 그리드 결과표, SID 품질 평가표"]),
    3: ("완료", ["10월 중하순은 중간고사로 랩미팅을 쉬었다.",
                 "11/5: RQ-VAE · Transformer 설정 선택 근거 보고, 새 기사 c2 부여 방식 결정",
                 "산출물: 설정 선택 근거 자료"]),
    4: ("계획변경", ["11월: 전처리 수정 후 SID 재생성, 실험 H · R 비교, 공개 TIGER · NRMS 비교, 인기 · 최신성 결합과 SID 없는 기준선",
                     "12월: NAML 비교, C2 고정 SID(28.87%), 개체 보강 · c2 개수 변형, SID 코드 편향 진단과 보조 손실 실험, 12/17 학기 총정리 발표",
                     "산출물: 결과 문서 · 발표 자료, 본 보고서"]),
}
for r, (state, lines) in acts.items():
    put_cell(wk.cell(r, 2), lines, size=8.0)
    tick(wk.cell(r, 3), state)

coop = T[6]
set_widths(coop, [2600, CONTENT_DXA - 2600])
# 3.2 위 세 줄: 민지가 한 줄에 들어가게 띄어쓰기를 맞춘 문구 그대로
put_cell(coop.cell(0, 1), ["☒ 주 1회 ☐ 격주 1회 ☐ 월 1회 ☐ 기타: ( 매주수요일 오후 5시 → 매주 목요일 오후 3시 랩미팅)"], color=BODY)
put_cell(coop.cell(1, 1), ["☒ 대면     ☐ 화상회의     ☒ 이메일·메신저     ☐ 연구노트·협업도구     ☐ 기타: (    )"], color=BODY)
put_cell(coop.cell(2, 1), ["학기 중 총 ( 12 )회 수행   [ 정기·수시 면담 ( 12 )회  /  서면·온라인 피드백: 수시로 진행"], color=BODY)
put_cell(coop.cell(3, 1), [
    "• 9/10: 충돌만 줄이면 닮은 기사가 억지로 갈릴 수 있음 → 복원 · 충돌 · 사건 일관성을 함께 보고 RQ-VAE 설정 선택(2.2.4절). 생성 대신 후보 점수 비교로 평가(2.2.6절)",
    "• 9/17: 정답과 SID가 같은 오답 제외, test도 같은 규칙 → 학습 행 구성(2.2.5절)",
    "• 10/1: 성능이 낮으면 SID 부여부터 확인 → SID 품질 평가(2.3.2절)",
    "• 11/5: Train 기사는 기사별 최근접 c2, 새 기사는 Train 사건의 c2 상속 → SID 생성(2.2.4절)",
    "• 11/26: 인기 · 나이만 쓴 결과를 따로 보고, TIGER 설정 맞추기, NRMS 비교 → 2.3.3 · 2.3.6절",
    "• 12/3 · 12/5: NAML 비교로 객관적 위치 파악, 사건 묶음 기반 c2 고정 제안 → 2.3.3 · 2.3.4절",
    "• 12/10: 개체가 없는 기사 보강, RQ-VAE부터 공개 TIGER 실행 → 2.3.4절",
])

# ================================================================== 4. 산출물 · 기대성과
outs = T[7]
put_cell(outs.cell(1, 3), ["본 보고서 2장 본문 (총 15쪽, 3 ~ 17쪽, 표 21개, 그림 7개)"])
put_cell(outs.cell(2, 3), ["[부록 1] p. 24 참조 — 12/17 랩세미나 학기 총정리 발표(15분)"])
put_cell(outs.cell(3, 3), ["미제출 — 계획서에서 선택했으나 실험이 진행 중이라 논문 초안은 작성하지 못함. 지도교수와 협의 (별첨 8번)"])
put_cell(outs.cell(4, 3), ["[부록 3] p. 25 참조 — GitHub 저장소, 재현 명령, 데이터 명세"])
put_cell(outs.cell(5, 3), ["[부록 4] p. 26 ~ 27 참조 — seed별 결과표, 고른 가중치 (계획서 미선택, 추가 제출)"])
put_cell(outs.cell(6, 3), ["[부록 5] p. 28 ~ 29 참조 — 날짜별 수행 기록 (계획서 미선택, 추가 제출)"])
put_cell(outs.cell(7, 3), ["미해당"])

goal = T[8]
set_widths(goal, [2300, CONTENT_DXA - 2300])
put_cell(goal.cell(0, 1), [
    "• ① Category-Event-Article SID 구현: EB-NeRD **달성**(H·R 두 방식, 13,160개 기사, SID 중복 0), MIND는 EB-NeRD를 주 데이터셋으로 두기로 범위를 조정(별첨 7번) → **일부 달성**",
    "• ② Validation 사건 안 c2 일치성 100%와 SID 무결성: **달성**. 새 기사는 붙은 Train 사건의 c2를 그대로 물려받아 설계상 같은 사건이면 같은 c2이고, (c1, c2, c3, c4) 중복 0을 확인했다. 단 기사 2개 이상인 Train 사건 안 c2 일치성은 측정하지 못했다",
    "• ③ 3-seed 결과와 NDCG 비교: **달성**. RQ-VAE 설정 탐색으로 UNI 선택, ver1·ver2 3 seed 비교, Transformer와 결합 조합 3 seed, nDCG@5·AUC·MRR·Top-1 보고",
    "• ④ 오류·한계를 포함한 보고서와 재현 코드: **달성**, MIND 일반화는 범위 조정으로 제외(별첨 7번) → **일부 달성**",
])
put_cell(goal.cell(1, 1), [
    "• 실험 결과를 정리해 논문화 여부와 시기를 지도교수와 논의한다.",
    "• H·R 결정, c3를 뺀 SID 재학습, Train 사건 c2 일치성 측정을 학위 연구의 예비 연구로 이어 간다.",
    "• 라이선스 범위에서 코드·설정·재현 가이드를 정리해 공개한다.",
])

# 서명란 (학생 이름만)
put_cell(T[11].cell(0, 1), [pv("name")], color=BODY)
put_cell(T[11].cell(1, 1), [pv("advisor")], color=BODY)
# 5.2 종합 의견 칸의 빈 줄 5개 중 1개를 줄여 서명 줄이 커진 만큼 보정 (5장 한 쪽 유지)
for _t in d.tables:
    _cells = _t._cells
    if len(_cells) > 1 and _cells[1].text.startswith("지도교수 종합 검토 의견"):
        _blank = [p for p in _cells[1].paragraphs if not p.text.strip()]
        if len(_blank) >= 5:
            remove(_blank[-1]._p)
        break
# 서명 표가 두 쪽으로 갈리지 않게: 행 안 나누기 + 첫 행을 다음 행과 붙이기
for _row in T[11].rows:
    no_split(_row)
for _p in d.paragraphs:
    if _p.text.strip() == "최종 확인 및 서명":
        _p.paragraph_format.keep_with_next = True
# 학생 서명 · 날짜: 수행계획서 서명란처럼 "(서명)  2026. 12. 18." 한 줄에, 서명 그림은 글자 위에 떠 있게(줄 높이 그대로)
# personal.json에 서명 이미지 경로가 있을 때만 넣는다 (이미지는 저장소에 두지 않는다)
SIGN_DATE = "2026. 12. 18."


def float_picture(run, cm_x, cm_y):
    """run 안의 인라인 그림을 글자 앞에 떠 있는 그림(줄 높이에 영향 없음)으로 바꾼다."""
    inline = run._r.find(".//" + qn("wp:inline"))
    ext = inline.find(qn("wp:extent"))
    cx, cy = ext.get("cx"), ext.get("cy")
    docpr = inline.find(qn("wp:docPr"))
    graphic = inline.find(qn("a:graphic"))
    anchor = OxmlElement("wp:anchor")
    for k, v in (("distT", "0"), ("distB", "0"), ("distL", "0"), ("distR", "0"), ("simplePos", "0"),
                 ("relativeHeight", "251659264"), ("behindDoc", "0"), ("locked", "0"),
                 ("layoutInCell", "1"), ("allowOverlap", "1")):
        anchor.set(k, v)
    sp_ = OxmlElement("wp:simplePos"); sp_.set("x", "0"); sp_.set("y", "0"); anchor.append(sp_)
    ph = OxmlElement("wp:positionH"); ph.set("relativeFrom", "character")
    po = OxmlElement("wp:posOffset"); po.text = str(int(cm_x * 360000)); ph.append(po); anchor.append(ph)
    pv_ = OxmlElement("wp:positionV"); pv_.set("relativeFrom", "line")
    po2 = OxmlElement("wp:posOffset"); po2.text = str(int(cm_y * 360000)); pv_.append(po2); anchor.append(pv_)
    ex = OxmlElement("wp:extent"); ex.set("cx", cx); ex.set("cy", cy); anchor.append(ex)
    ee = OxmlElement("wp:effectExtent")
    for k in ("l", "t", "r", "b"):
        ee.set(k, "0")
    anchor.append(ee)
    anchor.append(OxmlElement("wp:wrapNone"))
    anchor.append(docpr)
    anchor.append(OxmlElement("wp:cNvGraphicFramePr"))
    anchor.append(graphic)
    inline.getparent().replace(inline, anchor)


if PERSONAL.get("signature") and Path(PERSONAL["signature"]).exists():
    sc = T[11].cell(0, 3)
    put_cell(sc, ["(서명)          " + SIGN_DATE], color=BODY)
    sp = sc.paragraphs[0]
    pic = sp.add_run()
    pic.add_picture(PERSONAL["signature"], height=Cm(1.0))
    sp._p.remove(pic._r)
    sp.runs[0]._r.addprevious(pic._r)                  # 줄 맨 앞에 고정
    float_picture(pic, 0.1, -0.45)                    # "(서명)" 글자 위에 겹치게

# ================================================================== 부록
idx = T[13]
appx = {
    1: ("제출", "12/17 랩세미나 발표 일시 · 형태, 학기 총정리 발표자료(15장)와 최신 결과(5장) 요약"),
    2: ("미제출", "계획서 선택 산출물이나 실험이 진행 중이라 논문 초안 미작성 (별첨 8번)"),
    3: ("제출", "GitHub 저장소(github.com/minji1217/SID_Project), 저장소 구조, 재현 명령"),
    4: ("제출", "seed별 test Top-1, 최종 결합에서 고른 가중치, 결과 문서 목록"),
    5: ("제출", "날짜별 수행 기록과 지도 내용"),
    6: ("미해당", "—"),
}
APPX_PAGES = {1: "p. 24", 3: "p. 25", 4: "pp. 26–27", 5: "pp. 28–29"}   # 한글(Hancom) 기준
for r, (state, text) in appx.items():
    marks = {"제출": ["☒ 제출", "☐ 미해당"], "미해당": ["☐ 제출", "☒ 미해당"], "미제출": ["☐ 제출", "☐ 미해당"]}[state]
    put_cell(idx.cell(r, 2), marks, size=8.0)
    put_cell(idx.cell(r, 3), [text])
    put_cell(idx.cell(r, 4), [APPX_PAGES.get(r, "—") if state == "제출" else "—"])
    for c in range(5):
        vcenter(idx.cell(r, c))


def fill_box(tbl, blocks_fn):
    """부록 상자의 내용 줄을 지우고, 내용은 상자(제목 줄) 바로 뒤에 일반 문단으로 넣는다.
    내용을 표 칸 안에 넣으면 Word · 한컴에서 제목 줄만 앞쪽에 홀로 남는 일이 생긴다."""
    tbl._tbl.remove(tbl.rows[1]._tr)
    anchor = tbl._tbl
    for b in fn_blocks(blocks_fn):
        el = b._tbl if hasattr(b, "_tbl") else b._p
        anchor.addnext(el)
        anchor = el


def fn_blocks(blocks_fn):
    return blocks_fn()


def appx1():
    return flat(
        B("**발표 일시 및 형태**: 2026. 12. 17.(목) 오후 3시, 연구실 랩세미나(지도교수 · 연구실 구성원 대상, 약 15분 발표와 질의응답). 발표 후 별도 질의나 수정 요청은 없었다. 학기 중에는 매주 랩미팅에서 진행 상황을 발표했다(12회)."),
        B("**발표 성격**: 연구를 마친 결과 발표가 아니라, 학기 동안 수행한 연구를 현재까지의 결과로 총정리한 중간 보고 형식으로 발표했다. 연구 배경과 질문, 방법, 단계별 결과, 진단, 한계와 다음 계획 순으로 구성했고, 결론이 아닌 12/17 기준 결과임을 발표자료 첫 장과 정리 장에 밝혔다."),
        B("**발표자료 제작**: 학기 총정리 발표자료 15장(그림 8)과 최신 실험 결과 5장(그림 9)을 직접 만들었다. 숫자와 표는 본 보고서와 같은 결과를 사용했다."),
        figure("appx_semester", width_cm=13.5, text="학기 총정리 발표자료의 주요 장 (표지 · 과제 · SID 구조 · 결합 결과 · C2 고정 · 변형 실험 · SID 코드 진단 · 보조 손실 · 현재까지의 답)"),
        figure("appx_1217", width_cm=13.5, text="최신 실험 결과 발표 장 (하드 네거티브 아이디어 · 실험 설정 · 결과 · 정리 · 다음 아이디어)"),
    )


def appx3():
    return flat(
        B("**저장소**: https://github.com/minji1217/SID_Project, 작업 브랜치 claude/preprocess-fixed-cluster · claude/c2-fixed-tune.   공개 범위: ☒ 공개  ☐ 연구실 내부 공개  ☐ 비공개 (지도교수 접근 가능)"),
        B("**데이터**: 원본·중간 산출물·체크포인트는 Git에 넣지 않고 연구실 AWS 서버에만 둔다(개인정보·용량)."),
        TABLE("저장소 구조와 재현 명령",
              ["위치", "내용"],
              [["src/", "원본 검사, 전처리, 시퀀스·1pos4neg, RQ-VAE 입력 내보내기. 진입점: python -m src.main preprocess / post-rqvae"],
               ["RQVAE/", "RQ-VAE 학습·SID 생성 코드. python train_rqvae.py <설정.gin>"],
               ["experiments/ (v2 재실험)", "v2 재실험 스크립트 0 ~ 9 (RQ-VAE → SID → 후보 → Transformer → 결합 · TIGER · NRMS)"],
               ["experiments/nrms_recommenders_v1/", "오리지널 NRMS 입력 변환 · 그리드 · 실행"],
               ["event_entity_linking/, event_parameter_sweep/", "Entity Linking(GPT 연결 · strict 매핑) 사건 실험, 사건 파라미터 sweep. 비교 전수 분석은 Excel 2건(edge 획득·손실, 파편화 키, QID 충돌 목록)으로 보존"],
               ["reports/", "결과 문서(HTML), 발표 덱(pptx)과 만드는 코드"]],
              [3300, 6449], align_num=False),
        B("**설정 바꾸기**: 출력 폴더 SID_OUTPUT_DIR(실험마다 새 폴더), 사건 파라미터 SID_EVENT_SIMILARITY_THRESHOLD(0.3)·SID_EVENT_TIME_WINDOW_HOURS(72)·SID_EVENT_MAX_ENTITY_DF_RATIO(0.01). seed는 42 · 123 · 2026."),
    )


def appx4():
    return flat(
        TABLE("seed별 test Top-1 (seed 42 / 123 / 2026)",
              ["조합", "H", "R"],
              [["SID Transformer 단독", "27.51 · 27.81 · 27.70", "27.67 · 27.17 · 27.69"],
               ["+SID (12시간)", "44.77 · 44.60 · 44.98", "44.91 · 44.86 · 44.80"],
               ["+SID +사건인기 (자기 클릭 뺌)", "44.77 · 44.60 · 44.98", "44.93 · 44.81 · 44.80"],
               ["+매칭", "45.45 · 45.33 · 45.69", "45.50 · 45.44 · 45.46"],
               ["+매칭 +사건인기 × 매칭", "45.35 · 45.30 · 45.68", "45.48 · 45.41 · 45.38"],
               ["+매칭 history 나누기", "45.45 · 45.40 · 45.68", "45.55 · 45.41 · 45.49"],
               ["+매칭 전체 history", "45.23 · 45.12 · 45.41", "45.04 · 45.29 · 45.26"],
               ["+레벨 (매칭 없이)", "45.37 · 45.36 · 45.47", "45.45 · 45.54 · 45.64"],
               ["예전 최종: 레벨 + 매칭", "45.76 · 45.60 · 45.76", "45.61 · 45.96 · 45.96"],
               ["인기·나이 + 카테고리 (SID 없음)", "45.50 · 45.50 · 45.50", "45.53 · 45.53 · 45.53"],
               ["+SID + 카테고리", "45.80 · 45.81 · 45.83", "46.04 · 46.05 · 45.98"],
               ["+레벨 = 최종 (레벨 + 카테고리)", "45.88 · 45.89 · 45.94", "46.13 · 46.37 · 46.32"],
               ["공개 TIGER (우리 설정)", "20.09 · 20.09 · 20.39", "21.13 · 20.41 · 20.35"],
               ["오리지널 NRMS (제목)", "24.94 · 25.30 · 24.94", "24.79 · 25.20 · 24.22"],
               ["NRMS 제목+부제목", "26.26 · 26.00 · 26.95", "26.34 · 26.56 · 25.76"],
               ["NAML", "29.00 · 29.88 · 29.06", "28.44 · 29.50 · 28.92"],
               ["C2 고정 SID Transformer (V1 설정)", "28.65 · 29.04 · 28.93", "—"],
               ["C2 고정, Transformer 튜닝 (5e-5 · 0.2)", "28.87 · 28.83 · 28.79", "—"],
               ["C2 고정 + LLM 개체 채움", "28.26 (평균, ± 0.54)", "—"],
               ["공개 TIGER 원본 (RQ-VAE부터)", "20.43 · 19.95 · 20.41", "—"]],
              [3600, 3075, 3074], gray_rows=(13, 14, 15)),
        B("C2 고정 · 공개 TIGER 원본 줄은 H · R과 다른 SID라 편의상 H 칸에 적었다."),
        TABLE("현재 최종(레벨 + 카테고리)에서 seed마다 고른 값",
              ["실험 · seed", "a2", "a3", "λ", "μ", "τ (시간)", "c"],
              [["H · 42", "0.5", "0.1", "5", "−1", "336", "8"],
               ["H · 123", "0.75", "0.05", "5", "−0.5", "336", "8"],
               ["H · 2026", "0.75", "0", "5", "−1", "336", "8"],
               ["R · 42", "0.75", "0", "3", "0", "336", "4"],
               ["R · 123", "0.75", "0.25", "3", "−0.2", "720", "4"],
               ["R · 2026", "0.75", "0.1", "3", "−0.5", "168", "4"]],
              [2050, 1300, 1300, 1300, 1300, 1300, 1199]),
        B("SID 없는 기준선(인기·나이 + 카테고리)에서 고른 값은 H·R 모두 λ 0.05 · μ 0 · τ 720 · c 0.1이다. Transformer 점수가 없어 숫자의 크기보다 비율(c가 λ의 2배)만 의미가 있다."),
        TABLE("예전 최종(레벨 + 매칭)에서 seed마다 고른 값",
              ["실험 · seed", "a2", "a3", "λ", "μ", "τ", "ν", "c"],
              [["H · 42", "0.25", "0.1", "3", "0", "∞", "0.2", "32"],
               ["H · 123", "0.5", "0.05", "3", "−0.2", "∞", "0.2", "32"],
               ["H · 2026", "0.5", "0.05", "3", "−0.2", "∞", "0.2", "32"],
               ["R · 42", "1", "0.05", "3", "−0.5", "∞", "0.2", "16"],
               ["R · 123", "0.5", "0.05", "3", "−0.5", "∞", "0.2", "16"],
               ["R · 2026", "1", "0.1", "3", "−0.5", "∞", "0.2", "16"]],
              [2050, 1100, 1100, 1100, 1100, 1100, 1100, 1099]),
        B("**결과 문서 (reports/)**: 실험 방법 상세 정리, v2 최종 결과 정리, v2 재실험 결과(seed 42 / 3 seed), TIGER 동일 설정 비교, NRMS 동작 방식·적용 계획, 인기도 창 아이디어 정리, test 기사 클릭 수명 분석, RQ-VAE ver1 vs ver2 비교, 전처리 산출물 정리, 데이터 분석·해설, SURGE 논문 해설·예시·적용 아이디어."),
    )


def appx5():
    rows = [
        ["9월 초", "RQ-VAE 모듈 통합, Q2 KMeans 사건 초기화, Transformer 후보 전달"],
        ["9/10 · 9/17", "랩미팅: RQ-VAE 설정 탐색(uniqueness 손실) 보고 → 후보 점수 방식 평가, 1pos4neg 오답 규칙 지도"],
        ["9/24", "랩미팅: 1pos4neg 후보 구성 구현과 데이터 통계 보고 (train 정답 기준 99.88% 행 생성)"],
        ["10/1", "랩미팅: Transformer 6단계 그리드 탐색(V1 설정 확정), 레벨 가중치 첫 확인, 점수 방식 교체(P2) 시도 → SID 품질부터 확인하라는 지도"],
        ["10/8", "랩미팅: SID 의미 품질 평가(정성 · TF-IDF · 임베딩 코사인 · KNN · NRMS 입력 교체)"],
        ["11/5 · 11/12", "랩미팅: RQ-VAE · Transformer 설정 선택 근거와 SID 품질 평가 보고, 고정 클러스터 결정"],
        ["11/17", "전처리 수정(inview), RQ-VAE UNI 재학습, ver1 vs ver2 비교 (3 seed)"],
        ["11/18", "전체 코드 검토 · 수정, 개체 출처 결정, 파이프라인 덱·설명 그림"],
        ["11/19", "랩미팅: 파이프라인 총정리 보고, H/R 둘 다 실험·SURGE 도입 요소 찾기 지도"],
        ["11/19 ~ 25", "SURGE 논문 해설·예시·우리 연구 적용 아이디어 (사건인기 · 매칭)"],
        ["11/23", "갱신 정책 B 결정, 실험 R 추가, v2 재실험(V1·H·R × seed 3), test 진단, 함께 학습, 공개 TIGER"],
        ["11/26", "랩미팅 보고 → 과제 ①~④"],
        ["11/26 ~ 27", "인기도 창 12시간, 사건인기·매칭, TIGER 우리 설정, 매칭 넓히기, 개선 시도, NRMS 그리드, 레벨 가중치"],
        ["11/27 ~ 30", "최종 결과 정리, 결과 발표 자료 29장"],
        ["12/1", "실험 방법 상세 정리, 본 보고서 초안, 매칭 전체 history 재실행(12시간 창 · seed 3개)"],
        ["12/2 ~ 12/3", "SID 외우기 · c2와 매칭 상관 진단, 매칭 효과를 사건 몫 · 카테고리 몫으로 나누기, 카테고리 비율 최종, SID 없는 기준선"],
        ["12/3", "랩미팅: 최종 결과 보고 → 과제(NRMS 제목+부제목, NAML 공개 코드), 방법론 제안(SURGE식 임베딩 학습)"],
        ["12/4", "NAML 입력 결정(제목 칸 = 제목+부제목, 본문 칸 = 본문), NRMS · NAML 설정 고정 옵션, Loss 계산 방식 정리, 랩미팅 미발표 진단 정리"],
        ["12/5", "사건 클러스터링 기반 C2 제안 설명 (지도교수 제안)"],
        ["12/7", "NAML · NRMS(제목+부제목) 결과 비교, 히스토리 5 실험 시작, 새 C2 구조 확정과 전처리 1단계 코드, 데이터 규모 집계"],
        ["12/8", "C2 고정 전처리 · 새 기사 배정 · RQ-VAE(C3만) · 후보 · Transformer 실행, α 0.5 · γ 1 선택 → test 28.87%"],
        ["12/8 ~ 12/9", "튜닝: C2 설정 9개(약 10시간 40분), Transformer lr × dropout 12개 → 28.83%"],
        ["12/10", "같은 C2 고정 후보에서 NAML · NRMS · TIGER seed 3개, 새 기사 진단, 연구일지 정리. 랩미팅 → 개체 보강 과제 · 공개 TIGER 과제(RQ-VAE부터 공개 TIGER, 당일 RQ-VAE · SID · 후보 완료)"],
        ["12/10", "공개 TIGER(RQ-VAE부터) seed 3개 → test 20.27%. 히스토리 5 결과 정리(모든 모델 0.7 ~ 2.4%p 하락). LLM 개체 채우기 품질 시험(300개)"],
        ["12/11", "LLM 개체 채우기 전체(3,050개) → 전처리부터 다시 → test 28.26%. 재실행 잡음 확인(seed 7, −0.25%p), 실패 원인 진단, 결과 보고서. 원래 NER 점검 스크립트(보류)"],
        ["12/12 ~ 12/13", "카테고리별 C2 개수 고정(K = 3 · 5) × 개체 두 버전 → 방향이 엇갈림, 결과 보고서. 연구일지와 팀 미팅용 총정리"],
        ["12/14", "K = 7 · 9 추가(validation은 K가 클수록 하락). Transformer SID 번호 진단: 드문 c3가 정답이면 Top-1이 무작위보다 낮고, 쏠림은 c3 점수에서 나옴"],
        ["12/14 ~ 12/15", "정답 SID 번호 보조 로스(소프트 타깃) λ 6개 × seed 3개 → λ 0.001 test 28.99%(+0.12%p, 흔들림 안)"],
        ["12/16", "하드 네거티브 방향 소프트 타깃(flip · far) → 차이 0.1%p 안. 하드 네거티브 순위 로스 · 정답 새로움 진단 코드"],
        ["12/17", "랩세미나: 학기 연구를 현재까지의 결과로 총정리해 발표(15분), 최신 실험(하드 네거티브)과 다음 아이디어 M3 · M4 포함. 학기 총정리 발표자료 15장 제작"],
    ]
    return flat(
        B("**기록 매체 및 건수**: 주간 연구 로그 총 ( 30 )회  /  지도교수 면담 요약 기록 총 ( 12 )회. 기록은 Git 커밋(220건), 결과 문서, 랩미팅 발표자료, 연구일지로 남겼다."),
        TABLE("날짜별 수행 기록", ["시기", "한 일"], rows, [1500, 8249], align_num=False),
        B("10월 중하순 중간고사 기간에는 랩미팅을 쉬었다."),
    )


fill_box(T[14], appx1)
fill_box(T[16], appx3)
fill_box(T[17], appx4)
fill_box(T[18], appx5)
# 부록 4 제목: 실험결과로
for p in T[17].cell(0, 0).paragraphs:
    for r in p.runs:
        r.text = r.text.replace("시제품·데모·실험결과 증빙 (선택 산출물 — 미해당 시 삭제)", "실험결과 증빙")
for ti, name in ((14, "최종 발표자료·발표 증빙"), (16, "코드·모델·데이터 증빙"), (18, "연구 수행 기록 증빙")):
    for p in T[ti].cell(0, 0).paragraphs:
        for r in p.runs:
            r.text = re.sub(r"\(선택 산출물 — 미해당 시 삭제\)", "", r.text).rstrip()
# 부록 상자: 상자마다 새 쪽에서 시작하고, 제목 줄은 내용과 붙이되 내용 줄은 쪽을 넘겨 이어지게 한다
# (내용 줄을 안 나누면 Word에서 제목 줄만 앞쪽에 홀로 남는다)
for ti in (14, 16, 17, 18):
    for p in T[ti].cell(0, 0).paragraphs:
        p.paragraph_format.keep_with_next = True
    T[ti].cell(0, 0).paragraphs[0].paragraph_format.page_break_before = True
# 서명표 뒤 쪽 나누기 문단 → 부록 표 첫 문단의 '앞에서 쪽 나누기'로 (빈 쪽 방지)
brk = T[11]._tbl.getnext()
if brk is not None and brk.tag == qn("w:p") and brk.xpath('.//w:br[@w:type="page"]'):
    remove(brk)
    T[12].cell(0, 0).paragraphs[0].paragraph_format.page_break_before = True
# 미해당 부록 상자(2, 6)와 작성 안내 문단 삭제
remove(T[15]._tbl)
remove(T[19]._tbl)
for p in d.paragraphs:
    if p.text.startswith("※ 작성 안내: 먼저 아래 [증빙 부록 목차]"):
        remove(p._p)

# ================================================================== 별첨: 계획 대비 변경
body = d.element.body
sectPr = body.find(qn("w:sectPr"))
# 끝의 빈 문단 정리
for p in list(d.paragraphs)[::-1]:
    if p.text.strip() == "" and not p._p.xpath(".//w:drawing") and p._p.getnext() is not None and p._p.getnext().tag == qn("w:sectPr"):
        remove(p._p)
    else:
        break


def page_break_par():
    p = new_par()
    r = p.add_run()
    br = OxmlElement("w:br")
    br.set(qn("w:type"), "page")
    r._r.append(br)
    return p


title = new_par()
add_rich(title, "[별첨] 수행계획 대비 변경 내용과 사유", 12, NAVY, True)
fmt(title, after=4, line=1.2, keep_next=True)
intro = new_par()
add_rich(intro, "본문은 실제 수행한 방식으로 썼다. 아래 표는 수행계획서(2026. 9. 3.)와 달라진 항목을 계획 → 실제 → 사유 순으로 정리한 것이다. 사유 가운데 데이터로 확인한 것은 숫자를 함께 적었다.", 9.5)
fmt(intro, after=6)
CH = [
    ["1", "추천 모델 학습·추론",
     "다음 기사의 SID 토큰을 Transformer decoder가 자기회귀로 생성 (12주차)",
     "같은 자기회귀 확률 log P(c1) + log P(c2|c1) + log P(c3|c1,c2)로 노출 후보 5개의 점수를 매기고, 후보 5개 softmax CE로 학습 (2.2.6절)",
     "9/10 지도교수 지도: TIGER식 생성 추론은 정확도가 매우 낮을 것이니, 학습처럼 후보마다 점수를 계산해 정답이 가장 높은지 평가(기존 관행). 실제로 생성 방식은 공개 TIGER를 같은 설정으로 돌려 확인했는데 20.19·20.63%로 무작위(20%) 수준이고 best epoch 1에서 멈췄다. test 정답의 98%가 train에서 클릭된 적 없는 기사라 생성 학습이 일반화되지 않는다."],
    ["2", "평가 지표",
     "AUC, MAP, NDCG",
     "Top-1 주 지표, AUC · MRR · nDCG@5 함께 보고. 동점은 기대값으로 처리",
     "계획의 지표는 연구 설계 단계에서 정한 것이다. 행마다 정답이 1개라 MAP = MRR이다. 랩미팅 보고 기준을 Top-1로 맞췄다. 정답이 늘 첫 자리라 동점이 정답으로 세지던 문제를 후보 순서 섞기와 동점 기대값으로 바로잡았다(V1 27.07 → 26.16%)."],
    ["3", "인기·최신성 결합, NRMS 비교",
     "계획에 없음",
     "인기(직전 12시간 클릭)·나이·사건인기·매칭(→ 12/3 카테고리 비율로 바꿈)·레벨 가중치를 재학습 없이 결합, SID 없는 기준선. 오리지널 NRMS 비교, NRMS 제목+부제목 · NAML 비교(12/3 과제, 12/7 결과) (2.2.7 · 2.2.8절)",
     "11/26 랩미팅 지도교수 과제 ①~④(인기·나이의 개인화 여부 지적 포함). 모델 없이 인기·나이만 43.9%라, SID가 그 위에 보태는 몫을 따로 재야 SID의 효과를 말할 수 있다."],
    ["4", "사건 코드(c2) 학습",
     "사건별 기사 표현을 모아 c2 코드북 학습, 새 사건은 초기 사건 표현에서 최근접 탐색 (11주차)",
     "Train 기사 c2 = 기사별 r1 최근접. Q2는 학습 전 Train 사건 평균으로 KMeans 초기화(h 평균 H / r1 평균 R). 새 기사는 Train 사건에 붙어 그 사건의 c2를 물려받음 (2.2.4절). 12/7에는 C2를 전처리에서 고정하고 RQ-VAE는 C3만 학습하는 새 구조로 확정해 구현 중 (2.4.3절)",
     "10/8에 ‘같은 사건 기사도 c2가 갈릴 수 있다’는 문제가 제기되었고, 11/5 지도교수와 논의해 Train 기사는 잔차 기준 최근접을 유지하고, 새 기사는 새 사건 없이 가장 가까운 Train 사건에 붙이기로 했다(동적 클러스터는 후속). 초기화 공간(h / r1)은 연구 초기부터 논의되었으나 정해지지 않아 11/19에 둘 다 실험하기로 했고, 예전 최종의 차이는 표준오차 수준이었다(+0.14%p). 이후 진단에서 c2가 사용자의 사건을 잡지 못하는 것으로 나와, 12/5 지도교수가 사건 클러스터링 기반 C2를 제안했다."],
    ["5", "Entity Linking 비교 (6주차)",
     "Normalize v2와 Wikidata strict-only 사건을 비교해 주 실험 조건 선정",
     "계획대로 수행. 기사 문맥을 보는 Wikidata + GPT 조건을 더해 세 조건을 같은 사건 알고리즘으로 비교하고, v2를 주조건으로 고정 (2.3.1절)",
     "Wikidata 검색 1위 자동 선택은 수동 검수에서 53/87(60.9%)만 맞아 문맥 판단 조건을 추가했다. strict는 edge +40이었지만 잘못된 전역 QID 사례가 확인되어 주조건에서 뺐다."],
    ["6", "SID 방식별 단계 비교 (13주차)",
     "기존 TIGER SID, 카테고리만 반영, 사건 추가, Entity 조건별 SID를 단계적으로 비교",
     "V1(예전 전처리) · H · R SID 비교, 공개 TIGER 구현을 같은 SID·같은 하이퍼파라미터로 비교",
     "카테고리만 반영한 SID와 순수 데이터 주도 SID 기준선은 기간 안에 만들지 못했다. 향후 과제로 남긴다."],
    ["7", "MIND 일반화 (14주차)",
     "같은 파이프라인을 MIND에 적용해 방향성 비교",
     "EB-NeRD를 주 데이터셋으로 두고 MIND는 이후로 미룸",
     "초기 예비 실험에서 MIND는 EB-NeRD와 데이터 경향이 반대로 나타났다(예: 인기만으로 맞히는 비율이 EB-NeRD 42.9%, MIND 27.5%로 인기 · 최신성의 영향이 크게 다름). 두 데이터셋을 함께 다루면 결과 해석이 엇갈려, 지도교수와 협의해 EB-NeRD를 주 데이터셋으로 두고 결과를 먼저 확정하기로 했다."],
    ["8", "논문 초안 (선택 산출물)",
     "학회용 논문 초안 1부",
     "미작성",
     "실험이 아직 진행 중이라(H·R 미결정) 논문으로 정리할 단계가 아니다. 논문화 여부는 결과가 나온 뒤 지도교수와 논의한다."],
]
cap_blocks = [title, intro, make_table(["#", "항목", "수행계획서", "실제 수행", "바꾼 이유"], CH,
                                        [380, 1450, 2350, 2700, 2869], align_num=False)]
title.paragraph_format.page_break_before = True   # 쪽 나누기 문단 대신 (빈 쪽 방지)
for b in cap_blocks:
    el = b._tbl if hasattr(b, "_tbl") else b._p
    sectPr.addprevious(el)
tail = new_par()
fmt(tail, after=0)
sectPr.addprevious(tail._p)

d.save(OUT)
print("saved", OUT, "표", counter["표"], "그림", counter["그림"])
