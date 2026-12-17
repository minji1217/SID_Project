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
    return PERSONAL.get(key, "입력")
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
    for i, row in enumerate(rows):
        col = GRAYT if i in gray_rows else BODY
        for j, v in enumerate(row):
            c = tbl.rows[i + 1].cells[j]
            lines = str(v).split("\n")
            for k, line in enumerate(lines):
                p = c.paragraphs[0] if k == 0 else c.add_paragraph()
                add_rich(p, line, size, col, i in bold_rows)
                is_num = align_num and j > 0 and re.fullmatch(r"[−\-+0-9.,·%() /=]+|—|-", line.strip() or "x")
                fmt(p, after=0, line=1.15,
                    align=WD_ALIGN_PARAGRAPH.CENTER if is_num else None)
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


def TABLE(cap, header, rows, widths, **kw):
    return [caption("표", cap), make_table(header, rows, widths, **kw), spacer()]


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
        if line.startswith("• ") or line.startswith("– "):
            add_rich(p, line, size, color, bold)
            p.paragraph_format.left_indent = Cm(0.35)
            p.paragraph_format.first_line_indent = Cm(-0.35)
        else:
            add_rich(p, line, size, color, bold)
        p.paragraph_format.space_after = Pt(2)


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
put_cell(info.cell(4, 3), ["2026년 12월 [확인 필요: 제출일]"], color=BODY)
put_cell(info.cell(5, 1), [
    "국문: 뉴스 추천을 위한 이벤트 인지형 의미 ID 학습: RQ-VAE 기반 접근",
    "영문: Event-aware Semantic ID Learning for News Recommendation: An RQ-VAE-based Approach",
    "(수행계획서 과제명과 같음)",
], color=BODY)

# ================================================================== 1. 연구 개요 및 최종 요약
summ = T[3]
set_widths(summ, [2300, CONTENT_DXA - 2300])
put_cell(summ.cell(0, 1), [
    "**[국문 초록]** 뉴스 기사는 ‘사건에 대한 서술’이라는 점에 착안해, 기사마다 카테고리(c1)·사건 코드(c2)·남은 차이(c3)·충돌 순번(c4)으로 된 Semantic ID(SID)를 RQ-VAE로 만들고, 사용자 클릭 이력으로 노출 후보의 SID 확률을 매기는 Transformer로 다음 클릭을 예측했다. EB-NeRD small에서 Train 기사만으로 개체 정규화·IDF·사건(72시간 안 IDF 가중 Jaccard ≥ 0.3)을 정의하고, c2 코드북을 사건별 평균으로 초기화하는 두 방식(h 평균 = 실험 H, r1 평균 = 실험 R)을 비교했다. 후보 5개 중 클릭 기사를 맞히는 test Top-1에서 SID Transformer 단독은 H 27.67%·R 27.51%로 공개 TIGER(20.19·20.63%)와 NRMS(제목 25.06%, 제목+부제목 26.40%)보다 높았지만, 제목·본문·카테고리를 함께 읽는 NAML(29.31%)보다는 1.64%p 낮았다. 이후 C2를 카테고리 안 사건 묶음(클릭 무게를 준 KMeans)으로 전처리에서 고정하고 RQ-VAE는 C3만 학습하게 하자, 같은 Transformer가 28.87%로 1.20%p 올라 같은 후보에서 NAML(29.37%)과의 차이가 0.50%p로 줄었다. 그 위에서 LLM으로 개체를 보강하거나 카테고리별 C2 개수를 바꾼 실험은 일관된 효과가 없었고, RQ-VAE부터 공개 TIGER를 쓰면 20.27%로 무작위 수준이었다. EB-NeRD는 인기·최신성이 매우 강해 인기·나이만으로 43.9%였다. 그 위에 SID 점수를 더하면 +0.9%p(NRMS는 +0.13%p)였지만, 사용자가 읽던 카테고리 비율을 SID 없이 더해도 45.5%가 되어 SID 몫의 절반 이상이 카테고리 정보와 겹쳤다. 재학습 없이 SID 점수·카테고리 비율·레벨 가중치를 더한 현재 최종은 H 45.90%·R 46.27%이고, 카테고리 위에 SID가 보탠 몫은 +0.40·+0.75%p로 작지만 모두 양수였다. 사건 정보를 점수에 직접 더하는 방식(사건 단위 인기, 사건 매칭)은 효과가 거의 없었다. 사건 구성에는 Wikidata 전역 매핑이 연결 수는 더 많았지만 잘못된 전역 QID 위험 때문에 안전한 정규화(v2)를 주조건으로 두었다. 연구는 진행 중이며 이 결과는 2026-12-13 기준 중간 결과이고, MIND 재현도 진행 중이다.",
    "**[Abstract]** Treating a news article as a description of an event, we build a hierarchical Semantic ID (category c1, event code c2, residual c3, collision index c4) with an RQ-VAE and score candidate articles with a Transformer that models the SID probabilities from a user’s click history. On EB-NeRD small, entity normalization, IDF and events (IDF-weighted Jaccard ≥ 0.3 within 72 hours) are computed from training articles only, and the event codebook is initialized from per-event means of either the article embedding h (H) or the category residual r1 (R). In picking the clicked article among five shown candidates, the SID Transformer alone reaches 27.67% / 27.51% test Top-1 (H / R), above a public TIGER implementation under the same settings (20.19 / 20.63%) and NRMS (25.06%; 26.40% with subtitles), but 1.64 points below NAML (29.31%), which also reads body text and categories. Fixing the second code as click-weighted event clusters within each category before training, with the RQ-VAE learning only the third code, lifts the same Transformer to 28.87% (+1.20), 0.50 points below NAML on identical candidates; LLM-based entity filling and fixed per-category code counts gave no consistent further gain, and the fully public TIGER pipeline stays at chance level (20.27%). Popularity and recency dominate this dataset (43.9% without any model). Adding SID scores gives +0.9 points (NRMS: +0.13), but a SID-free user category-preference ratio alone reaches 45.5%, so more than half of that gain overlaps with category information. The current best combination of SID scores, category ratio and level weights, without retraining, reaches 45.90% / 46.27%, a small but consistently positive SID gain of +0.40 / +0.75 points over the category baseline. Adding event information directly (event popularity, event matching) gave almost no gain. These are interim results as of 13 December 2026; experiments, including the MIND replication, are ongoing.",
])
put_cell(summ.cell(1, 1), [
    "• 국문 키워드: 뉴스 추천, 의미 ID(Semantic ID), 사건 클러스터링, RQ-VAE, 인기도·최신성 결합",
    "• 영문 Keywords: News recommendation, Semantic ID, Event clustering, RQ-VAE, Popularity and recency",
])
put_cell(summ.cell(2, 1), [
    "본문은 실제 수행한 방식으로 작성했다. 달라진 점은 아래와 같고, 항목별 계획·실제·사유는 보고서 맨 뒤 **[별첨] 수행계획 대비 변경 내용과 사유**에 정리했다.",
    "① 추천 모델: SID를 생성해 전체 기사에서 찾는 방식 → 노출 후보 5개의 SID 점수를 비교해 고르는 학습·평가",
    "② 실험 추가: 인기·최신성·사용자 카테고리 비율(매칭에서 바꿈)의 재학습 없는 결합, 오리지널 NRMS 비교 (11/26 랩미팅 지도교수 과제 ①~④)",
    "③ 주 지표: AUC·MAP·NDCG → Top-1 중심 (AUC·MRR·nDCG@5 함께 보고)",
    "④ c2 학습: 사건 표현으로 c2 학습 → Train 기사는 r1 최근접 코드, Q2는 사건 평균으로 초기화(H·R 두 공간 비교), 새 기사는 붙은 사건의 c2 상속",
    "⑤ 진행 중·미수행: C2 고정 SID의 결합 실험, 개체 추출 방향 결정(DaCy · NorNE 지침 LLM · 유지), MIND 일반화(진행 중), 논문 초안(실험 진행 중이라 이번 학기에는 작성하지 않음)",
    "※ 연구는 진행 중이며(랩미팅 12/17까지) 본 보고서는 12/17 랩미팅까지의 결과다.",
])

# ================================================================== 2. 본문
paras = d.paragraphs
anchor = {i: paras[i] for i in range(len(paras))}
# 본문 작성 안내 상자 · 회색 안내 문구 삭제
remove(T[4]._tbl)

# ---------------- 2.1
S21 = flat(
    H3("2.1.1 배경"),
    P("최근 추천 연구는 아이템을 고정된 번호 대신 내용의 의미를 담은 짧은 코드열, 즉 **Semantic ID(SID)**로 나타내고, 사용자의 과거 상호작용으로부터 다음 아이템의 SID를 예측하는 생성형 검색 기반 추천으로 옮겨 가고 있다. 대표적인 TIGER[1]는 RQ-VAE[2]로 비슷한 아이템이 앞자리 코드를 공유하게 만든다. 그러나 TIGER의 코드 계층은 잔차 양자화가 만들어 낸 결과일 뿐이라, 각 자리가 무엇을 뜻하는지는 학습 뒤에 해석할 수 있을 뿐 보장되지 않는다."),
    P("뉴스 기사는 ‘바깥 세계에서 일어난 사건에 대한 서술’이다. 그래서 기사의 정체성은 **어떤 분야의 사건인가(카테고리) → 어떤 사건인가(사건) → 그 사건을 어떻게 썼는가(기사별 차이)**로 나눌 수 있다. 본 연구는 이 구조를 SID 자리에 직접 넣어, c1 = 편집 카테고리, c2 = 같은 사건 기사들이 공유하는 사건 코드, c3 = 같은 사건 안의 기사별 남은 차이, c4 = 앞 세 자리가 같은 기사끼리의 순번으로 설계했다. c2는 사건 하나마다 붙는 번호가 아니라, 여러 사건을 128개 코드로 양자화한 ‘사건 의미 영역’이다."),
    H3("2.1.2 문제 정의"),
    P("데이터는 덴마크 뉴스 서비스 Ekstra Bladet의 공개 데이터 **EB-NeRD small**[3]이다. 사용자가 화면을 열 때(노출, impression) 여러 기사가 보이고 그중 일부를 누른다. 본 연구의 과제는 **한 노출 화면에서 보인 기사 5개(정답 1 + 오답 4) 중 사용자가 누른 기사를 맞히는 것**이다(2.2.5절). 이 데이터는 두 가지 특징이 강하다. 첫째, test에서 맞혀야 할 정답 기사의 **98%가 train 기간에 한 번도 클릭되지 않은 새 기사**다. 둘째, 기사는 대체로 발행 후 12시간 안에 평생 클릭의 91%를 받을 만큼(전체 기사 기준) **인기·최신성**이 강하다(2.3.5절)."),
    H3("2.1.3 연구 질문"),
    P("수행계획서의 연구 질문을 실제 수행한 실험에 맞게 다음과 같이 정리했다. 연구는 진행 중이며, 이 보고서는 2026-12-13까지의 결과를 담는다."),
    B("**RQ1 (SID 설계)** 카테고리·사건·남은 차이 구조의 SID를 만들면서 재구성 품질과 구분력(충돌률, 코드 사용 수)을 유지할 수 있는가?"),
    B("**RQ2 (사건 구성 방식)** 사건(c2의 재료)을 만들 때 개체 표기를 어떻게 다뤄야 하는가? 안전한 문자열 정규화, Wikidata ID 전역 매핑, 기사 문맥을 본 GPT 연결 중 어느 쪽을 주조건으로 삼을 것인가?"),
    B("**RQ3 (사건 코드 공간)** c2 코드북(Q2)을 Train 사건별 평균으로 초기화할 때, 기사 임베딩 h의 평균(실험 H)과 카테고리를 뺀 잔차 r1의 평균(실험 R) 중 어느 쪽이 나은가?"),
    B("**RQ4 (단독 성능)** SID로 후보를 고르는 Transformer는 공개 TIGER 구현과 텍스트 기반 뉴스 추천 모델(NRMS[5], NAML[11])에 비해 어디쯤인가?"),
    B("**RQ5 (인기·최신성 위의 몫)** 인기·최신성이 매우 강한 EB-NeRD에서 SID는 그 위에, 그리고 SID 없이도 쓸 수 있는 사용자의 카테고리 취향 위에 얼마나 보태는가?"),
    B("**RQ6 (일반화)** 같은 순서를 MIND[4]에 적용해도 같은 방향의 결과가 나오는가? (진행 중)"),
    NOTE("‘인기·최신성 위의 몫’(RQ5)은 11/26 랩미팅 이후 추가된 질문이다. 사건 구성 방식(RQ2)은 계획서 RQ3에 해당한다. → 별첨 3번"),
)

# ---------------- 2.2
S22 = flat(
    H3("2.2.1 전체 구성과 역할"),
    P("전체 파이프라인은 그림 1의 아홉 단계다. 본인은 원본 검사·전처리(②)와 시퀀스·후보 행 만들기(⑤⑥)의 코드를 작성했고, RQ-VAE·SID 생성·Transformer 코드(③④⑦⑧⑨)는 팀원 여민이 작성했다. 11월 v2 재실험부터는 여민의 코드를 그대로 쓰되, 설정·실행·결과 분석과 결합·비교 실험 전체를 본인이 수행했다."),
    figure("fig1_pipeline", "전체 파이프라인과 단계별 코드 작성 담당. 점선 상자는 본인이 전 과정을 실행한 실험 범위다."),
    H3("2.2.2 데이터와 기간 나누기"),
    P("EB-NeRD small의 train 주간(7일)으로 학습하고, 원래 validation 주간의 노출을 시간순으로 세워 **앞 50%를 validation(가중치·epoch 고르기), 뒤 50%를 test(한 번만 평가)**로 썼다. 이하 ‘validation’은 이 앞쪽 절반을 가리킨다(그림 2). 같은 노출이 양쪽에 들어가지 않으며, 학습 → 고르기 → 평가가 시간순으로 이어진다."),
    figure("fig2_timeline", "기간 나누기. history는 train 시작 전 3주간의 클릭 기록이다(축 생략). 행 수는 1pos4neg 행 기준이다."),
    TABLE("전처리 산출물 규모 (11/17 수정 전처리 기준)",
          ["항목", "값", "설명"],
          [["유효 기사", "20,719", "원본 기사 중 쓸 수 있는 기사. 모두 E5 768차원 임베딩"],
           ["Train 기사", "10,419", "train history ∪ 현재 기사 ∪ 클릭 ∪ 노출 목록(inview)"],
           ["Validation-only 기사", "2,741", "validation에만 나오는 기사 = 학습 뒤 SID를 새로 받는 기사"],
           ["train behaviors 행 / 사용자", "232,887 / 15,143", "impression·사용자·시각이 있고 클릭이 1개 이상인 행 (validation 폴더 244,647행 · 15,342명)"],
           ["카테고리 (c1) / 서브카테고리", "25 / 151", "카테고리 26종 중 Train 기사에 나온 24개 + <UNK>. 서브카테고리는 Train 151개 · validation 146개 (c1에는 안 씀)"],
           ["개체 언급 / IDF 개체", "146,813 / 30,943", "IDF는 Train 기사 N = 10,419로 계산"],
           ["흔한 개체 (제외)", "48", "Train 기사의 1% 이상에 나오는 개체 (예: ekstra bladet, danmark)"],
           ["Train 사건", "9,794", "기사 1개 사건 9,470 · 2개 이상 324 · 최대 39개"]],
          [2600, 1900, 5249]),
    H3("2.2.3 전처리: Train 기준 고정 원칙"),
    P("카테고리 매핑, 개체 정규화, IDF, 흔한 개체 제외, 사건, RQ-VAE 학습은 **모두 Train 기사로만 계산**하고 validation으로 다시 계산하지 않는다. 미래 정보가 학습에 섞이지 않게 하기 위해서다."),
    B("**원본 검사**: article·history·behavior 파일의 컬럼·형식과 참조 무결성(행동 기록의 기사가 기사 파일에 있는지)을 검사하는 함수를 먼저 만들었다."),
    B("**Train 기사**: train history·현재 기사·클릭 기사에 더해 **노출만 된 기사(inview)**까지 넣었다(11/17 수정). 이 수정으로 Train 기사가 9,738 → 10,419개가 되었고, 이전에 SID가 없어 버려지던 train 노출 595개(0.26%)가 0개가 되었다."),
    B("**기사 표현**: ‘query: 제목 부제목’ 문장(본문은 쓰지 않음, 둘 다 빈 기사는 제외)을 multilingual-e5-base[6](최대 256토큰)로 768차원 임베딩하고 길이 1로 정규화했다. 반면 사건을 만드는 개체(ner_clusters)는 데이터가 준 컬럼으로, 개체의 82%가 본문에만 보여 본문까지 포함한 글 전체에서 뽑힌 것으로 추정된다(공식 문서로는 확인하지 못함)."),
    B("**개체 정규화 (v2)**: 원본 NER 결과를 `유형::표기` 키(예: PER::mette frederiksen)로 바꾸고, 소유격 -s 제거·하이픈/공백 통일 규칙 697개를 Train 기사에서 학습해 적용했다."),
    B("**개체 처리 방식 비교 (8월)**: 주조건을 정하기 위해 사건 알고리즘은 그대로 두고 기사별 개체 키의 표현만 바꾼 세 조건을 비교했다(표 2, 결과는 2.3.1절)."),
    B("**Train 사건**: 흔한 개체를 뺀 개체 집합으로, 발행 72시간 안의 기사 쌍만 비교해 IDF 가중 Jaccard ≥ 0.3이면 잇고, 이어진 묶음(union-find)을 사건 하나로 정했다. IDF = log((N+1)/(df+1)) + 1."),
    B("**Validation 사건 배정**: validation-only 기사를 발행 시각 순으로 처리해 Jaccard 최고 사건에 붙이거나 새 사건을 만든다. 이 번호는 **평가 라벨 전용**이며 SID 생성 입력이 아니다."),
    B("**RQ-VAE 입력 폴더**: 전처리와 RQ-VAE 사이의 계약으로 파일 8개를 한 폴더에 내보내고, 내보내기 직전에 행 수·겹침·개체 키 형식·IDF 재계산 일치 등을 자동 검사한다(manifest 기록)."),
    TABLE("개체 처리 방식 비교 실험의 조건 (2026-08-24 당시, 예전 전처리 Train 9,738 · Validation-only 3,122)",
          ["조건", "개체 키를 만드는 법", "외부 자원"],
          [["A. Safe Normalization v2", "NFKC·공백·소문자 정리 후, 소유격 -s와 안전한 하이픈/공백 차이만 통합 (후보 51개 검수: 안전 27 · 애매 22 · 거절 2)", "없음 (결정론적)"],
           ["B. Wikidata-only strict", "A의 키마다 이미 모은 Wikidata 후보(da/en)에서, 유일 후보 · 유일 TYPE 일치 · 유일 표기 일치일 때만 QID로 바꾸고 아니면 A의 키 유지. 같은 키는 모든 기사에서 같은 QID (전역 매핑)", "Wikidata 후보 캐시 (재실행 시 API 호출 없음)"],
           ["C. Wikidata + GPT (기사별)", "(기사, 개체)마다 기사 문맥과 Wikidata 후보를 GPT에 주고 후보 안의 QID만 허용. 애매하거나 후보가 없으면 A의 키 유지", "Wikidata 후보 + OpenAI 판단 (캐시)"],
           ["고정한 것 (세 조건 공통)", "Train DF → 흔한 개체(1%) 제외 → IDF → 72시간 안 쌍 → IDF 가중 Jaccard ≥ 0.3 → edge → 연결 묶음 = 사건. Validation은 시간순 배정. 조건마다 DF·IDF는 다시 계산", "—"]],
          [2300, 5649, 1800], align_num=False),
    H3("2.2.4 SID 만들기 (RQ-VAE)"),
    P("RQ-VAE는 기사 임베딩 h에서 카테고리 벡터 Q1[c1]을 빼 잔차 r1을 만들고, r1을 c2 코드북(Q2, 128개)으로, 남은 r2를 c3 코드북(Q3, 512개)으로 양자화한다(그림 3). c4는 (c1, c2, c3)가 같은 기사끼리의 순번이다. c1의 번호는 카테고리로 정하되 카테고리별 벡터는 학습한다(8/19 지도교수 지시)."),
    P("**RQ-VAE 설정 탐색 (9 ~ 11월)**: 코드북 크기, 잠재·은닉 차원, 양자화 방식, 손실 계수를 바꿔 가며 탐색하고, 복원 정확도만이 아니라 SID 충돌·사건 일관성·코드북 사용까지 함께 보고 설정을 골랐다(표 3). 9/10 랩미팅에서 ‘uniqueness 손실은 원래 닮은 기사를 억지로 떼어 놓아 정확도를 떨어뜨릴 수 있다’는 지적을 받아, 충돌을 줄이는 만큼 복원과 사건 일관성이 얼마나 나빠지는지를 함께 비교했다. 그 결과 uniqueness 손실을 더한 **UNI 설정**(재구성 1.0, codebook 0.25, commitment 0.1, uniqueness 0.05, margin 0.5)을 골랐다. 이후 실험은 모두 이 설정을 고정해 다시 학습했다."),
    TABLE("RQ-VAE 설정 탐색과 선택 (11/5 랩미팅 보고)",
          ["구분", "내용"],
          [["바꾼 설정", "코드북 Q2 64 · 128 · 256 · 512 / Q3 128 · 256 · 512 · 1024, 잠재 64 ~ 512 · 은닉 구조 3종, 양자화 STE · Gumbel · Rotation · 정규화 여부, 손실 계수 λcb · λcom · λrec, lr · batch · weight decay"],
           ["판단 기준", "validation 복원 손실(↓), (c1, c2, c3) 충돌률(↓), 사건 안 c2 일관성(↑), Q2 · Q3 사용 코드 수(↑), 긴 SID 앞자리가 의미적 가까움을 반영하는 정도(↑)"],
           ["선택: 기본(WD-001) → UNI", "충돌률 31.56% → **24.39%** (−7.17%p), 복원 손실 0.1499 → 0.1525, 사건 c2 일관성 75.07% → 74.15%, Q3 사용 512 / 512 유지"],
           ["UNI 설정", "E5 768 → 잠재 128 (768 → 512 → 128 → 512 → 768), 코드북 C1 25 · C2 128 · C3 512, STE · L2 · 정규화 없음, uniqueness 0.05 · margin 0.5"]],
          [2300, 7449], align_num=False),
    B("**Train 기사의 c2**는 기사마다 r1에 가장 가까운 코드다. 10/8에 ‘같은 사건 기사도 c2가 갈릴 수 있다’는 문제가 제기되었으나, 11/5 지도교수 결정으로 이 방식을 유지하고 학습 중 사건이 바뀌는 동적 클러스터는 후속 과제로 미뤘다."),
    B("**Q2 초기화**: 학습 전에 Train 사건별 평균을 KMeans로 묶어 Q2를 초기화한다. 이 평균을 **h로 구하면 실험 H, r1로 구하면 실험 R**이다. 이것이 H와 R의 유일한 차이다. 8/12 랩미팅에서 ‘사건 평균은 h가 아니라 r1로 구해야 하지 않는가’라는 질문이 나왔고, 결론이 나지 않아 11/19에 두 방식을 모두 실험하기로 했다."),
    B("**새 기사의 c2**: 새 사건을 만들지 않고(11/5 결정, 고정 클러스터) Train 사건에 붙여 그 사건의 c2를 물려받는다. ① 개체 IDF 가중 Jaccard ≥ 0.3인 사건 → ② 없으면 72시간 안 사건 중 h 코사인 최대 → ③ 그래도 없으면 전체 사건 중 코사인 최대. Jaccard로 붙으면 사건의 개체·시각을, 코사인으로 붙으면 시각만 갱신한다(11/23 결정)."),
    B("**V1**은 예전(inview 수정 전) 전처리로 만든 SID로, 비교 기준으로만 쓴다. RQ-VAE·SID는 seed 42 모델 하나로 만들고 Transformer만 seed를 바꿨다."),
    figure("fig4_sid", "SID의 구조. 위: c1 → c2 → c3 순서의 잔차 양자화. 아래 왼쪽: 실험 H와 R의 차이. 아래 오른쪽: 새 기사가 사건 코드를 받는 순서."),
    NOTE("계획서는 ‘사건 표현으로 c2 코드북을 학습하고 새 사건은 최근접 탐색’이었으나, 지도교수 결정에 따라 Train 기사는 기사별 최근접, 새 기사는 Train 사건에 붙어 c2를 물려받도록 했다. 초기화 공간(h / r1)은 정해지지 않아 둘 다 실험했다. → 별첨 4번"),
    H3("2.2.5 학습 행 만들기 (시퀀스 · 1pos4neg)"),
    P("**history**는 사용자마다 history 파일의 기록으로 시작해, 노출을 시간순으로 처리하며 그 노출의 현재 기사와 (행을 만든 뒤에) 클릭한 기사를 이어 붙인 running history다. 이번 노출에서 누른 기사는 이번 행의 history에 넣지 않아 정답 누출을 막았고, 마지막 50개를 쓴다. **후보**는 그림 4의 규칙으로 정답 1개와 오답 4개를 뽑는다. 정답이 여러 개인 노출을 살려 정답마다 행을 만드는 것(8/12), 정답과 SID가 같은 오답을 빼고 오답끼리도 SID가 겹치지 않게 노출 목록에서 4개를 뽑아 test도 같게 구성하는 것(9/17)은 지도교수 지시를 따른 것이다. 이 규칙을 처음 구현한 9/24(V1 SID) 기준으로 train 노출 232,292개 중 232,084개(99.91%), 정답 기준 233,161개 중 232,874개(99.88%)에서 행을 만들 수 있었다. 정답과 SID가 같아 빠진 오답은 106개, 오답끼리 SID가 겹쳐 빠진 후보는 2,090개였고, 오답이 4개가 안 되어 빠진 노출은 208개(처음부터 부족 79, SID 걸러내기 후 부족 129)였다. validation도 정답 기준 99.84%가 남았다. 즉 이 규칙은 데이터를 거의 잃지 않는다. 원래 파일은 정답이 늘 첫 자리여서 동점일 때 앞자리를 고르면 정답으로 잘못 세지는 문제가 있어, 후보 5개의 순서를 섞었다."),
    figure("fig3_1pos4neg", "노출 한 번에서 학습·평가 행 하나를 만드는 규칙(1pos4neg). train · validation · test 모두 같은 규칙이다."),
    H3("2.2.6 SID Transformer"),
    P("Transformer는 history의 SID 열을 읽고 후보 기사마다 **SID 점수 = log P(c1) + log P(c2 | c1) + log P(c3 | c1, c2)**를 낸다. 학습은 후보 5개의 SID 점수에 softmax를 씌워 정답 자리의 cross entropy를 줄이는 **후보 중 고르기** 방식이다. 9/10 랩미팅에서 ‘TIGER식 생성 추론은 정확도가 매우 낮을 것이니, 학습 때처럼 후보마다 점수를 계산해 정답이 가장 높은지 평가하라(기존 관행)’는 지도를 받아 이 방식으로 정했다. epoch마다 validation Top-1을 재서 가장 높은 epoch를 쓰고, 5 epoch 동안 오르지 않으면 멈춘다. 설정(표 4)은 10월에 6단계 그리드 탐색(history 길이 × SEP → d_model × head → 층 수 → d_ff → lr × batch → dropout × weight decay)으로 정했다. 단계마다 Top-1 최고값에서 일정 오차 안의 후보를 남기고 MRR → nDCG@5 → AUC 순으로 좁혔으며, test는 쓰지 않았다(10/1 랩미팅, V1 validation Top-1 27.06%)."),
    TABLE("SID Transformer 설정 (여민 코드, 10월 그리드 탐색으로 정한 V1 설정)",
          ["항목", "값"],
          [["입력", "history 마지막 50개의 SID, SEP 토큰 없음"],
           ["모델", "d 256 · head 8 · 2층 · d_ff 1024 · dropout 0 · fp32"],
           ["학습", "AdamW lr 5e-5 · weight decay 0 · batch 128 · gradient clip 1.0 · 최대 30 epoch · patience 5"],
           ["손실", "후보 5개 SID 점수의 softmax → 정답 자리 cross entropy"],
           ["seed", "42 · 123 · 2026 (결과는 세 seed의 평균)"]],
          [2400, 7349], align_num=False),
    NOTE("계획서는 ‘다음 기사의 SID 토큰을 생성하는 decoder’였다. 점수는 같은 자기회귀 확률이지만, 전체 기사 중에서 생성하는 대신 노출 후보끼리 비교하도록 학습·평가했다. 생성 학습은 공개 TIGER로 따로 확인했다(2.3.3절). → 별첨 1번"),
    H3("2.2.7 재학습 없는 점수 결합"),
    P("학습이 끝난 Transformer는 그대로 두고, 후보 점수에 인기·나이, 사용자의 카테고리 비율, 사건 정보 항(사건인기·매칭)을 비율을 곱해 더했다(그림 5). 조합 이름은 단계를 쌓아 가는 순서로 **인기·나이 → +SID → +카테고리 → +레벨 = 최종**이라 부르고, SID 없는 기준선은 **인기·나이 + 카테고리**다. 12/1까지는 카테고리 자리에 매칭을 썼다(예전 최종 = 레벨 + 매칭). 매칭 효과가 거의 전부 카테고리 몫으로 드러나(2.3.7절) 12/3에 바꿨다."),
    B("**인기** = ln(1 + 노출 시각 T 직전 창 [T − 창, T) 동안 전체 사용자의 클릭 수). 클릭 기록은 train·validation behaviors이고 T 이후는 세지 않는다. 창은 12시간(2.3.5절)."),
    B("**나이** = ln(1 + 발행 후 지난 시간)."),
    B("**사건인기 (아이디어 1)** = 후보와 (c1, c2)가 같은 기사들이 같은 창에서 받은 클릭 수. **매칭 (아이디어 2)** = history 마지막 50개를 사건 (c1, c2)별로 묶은 비율표에서 후보 사건의 비율. 없으면 같은 c1 칸들의 합 × ν, 클릭마다 무게 exp(−Δt/τ)."),
    B("**카테고리 비율 K(τ)** = history 마지막 50개 중 후보와 카테고리(c1)가 같은 항목의 무게 합 ÷ 전체 무게 합, 무게 = exp(−Δt/τ). c1은 원래 데이터의 카테고리라 **SID가 만든 정보가 아니다**. 그래서 SID 없는 기준선(인기·나이 + 카테고리)을 함께 두고 SID 몫을 그 위에서 잰다."),
    B("**레벨 가중치** = SID 점수의 c2·c3 부분에 곱하는 a2·a3."),
    P("두 아이디어는 SURGE[7] 논문 검토에서 나온 것이다. **가중치 고르기 규칙**: 후보 값의 모든 조합을 validation에 넣어 Top-1이 가장 높은 조합을 고르고(동점이면 0에 가까운 값), test에는 한 번만 적용한다. seed·H·R마다 따로 고른다. +매칭은 λ·μ·τ·ν·c를 한꺼번에 76,440조합에서, +카테고리는 λ·μ·τ·c를 13,440조합에서 골랐다. 최종은 a2·a3 7 × 7에 λ·μ·c를 +카테고리에서 고른 값과 그 양옆으로 두고 τ는 고정했다."),
    figure("fig5_fusion", "재학습 없는 점수 결합 (현재 최종). 파란 상자는 SID를 쓰는 항이다. 값은 최종에서 고른 대표값(seed 3개 중 많이 나온 값, 셋이 모두 다르면 중앙값 *)이며 seed별 값은 부록 4에 있다."),
    TABLE("결합 가중치의 후보 값",
          ["가중치", "뜻", "후보 값"],
          [["창", "인기를 셀 직전 시간", "0.5 · 1 · 2 · 3 · 6 · 12 · 24 · 48 · 72시간"],
           ["λ / μ", "인기 / 나이", "0 ~ 10 (13개, 카테고리 단계는 0 ~ 30 16개) / −5 ~ 1 (10개)"],
           ["w", "사건인기", "0 ~ 4 (9개), 개선 시도에서 0 ~ 16 (11개)"],
           ["c / τ / ν", "매칭 또는 카테고리 비율의 크기 / 시간 감쇠 / (매칭만) 같은 c1 비율", "0 ~ 128 (12개) / 24시간 ~ ∞ (7개) / 0 ~ 1 (7개)"],
           ["a2 / a3", "c2 / c3 비율", "0 ~ 1.5 (7개) / 0 ~ 1 (7개)"]],
          [1700, 3300, 4749], align_num=False),
    NOTE("인기·최신성 결합과 아이디어 1·2는 계획서에 없던 실험으로, 11/26 랩미팅 지도교수 과제(③ Transformer + 인기 + 최신성 + 아이디어, ④ 인기 + 최신성만)에 따라 추가했다. → 별첨 3번"),
    H3("2.2.8 비교 모델"),
    B("**공개 TIGER (과제 ②)**: 공개 재현 구현(RQ-VAE-Recommender)[8]의 모델을 수정 없이, 하이퍼파라미터만 우리 Transformer와 같게 맞췄다. 정답 기사의 SID를 **생성**하도록 학습하고(오답은 학습에 안 씀), 채점은 우리와 같이 후보 5개의 SID 확률로 했다. SID는 각 실험(V1·H·R) 것을 그대로 썼다."),
    B("**NAML · NRMS 제목+부제목 (12/3 TODO)**: 우리의 객관적인 위치를 보려고 같은 공개 코드(Microsoft Recommenders)의 NAML[11]을 같은 행·지표·고르기 규칙으로 돌렸다. NAML은 기사를 제목 · 본문 · 카테고리 · 서브카테고리 네 관점으로 따로 읽고(제목·본문은 CNN) 기사마다 관점의 중요도를 정해 합친다. 입력은 12/4 지도교수 결정대로 제목 칸 = 제목 + 부제목(30단어), 본문 칸 = 본문(앞 50단어), 서브카테고리 = 목록의 마지막(가장 좁은 분류)이다. NRMS도 제목 칸에 제목 + 부제목을 넣어 다시 돌렸다. 두 모델 모두 H 행에서 lr {5e-5, 1e-4, 2e-4} × dropout {0.1, 0.2, 0.3} 9개를 seed 42로 골랐고(NAML 2e-4 · 0.3, NRMS 제목+부제목 2e-4 · 0.1), R 행에는 그 설정을 그대로 썼다."),
    B("**오리지널 NRMS (과제 ①)**: Microsoft Recommenders[9]의 NRMS를 수정 없이 썼다. 우리 1pos4neg 행을 MIND 형식으로 바꾸고, 단어 임베딩은 덴마크어 fastText[10]를 썼다. lr {5e-5, 1e-4, 2e-4} × dropout {0.1, 0.2, 0.3} 9개를 validation으로 골랐다(lr 2e-4, dropout 0.2). NRMS는 SID를 쓰지 않아 H·R 구분이 없다."),
    B("**함께 학습**: 인기·나이를 Transformer 학습 안에 넣는 방식도 비교했다(가중치를 같이 학습하거나 고정)."),
    H3("2.2.9 평가 지표"),
    P("모두 test에서 행마다 계산해 평균한다. **Top-1**(1등이 정답이면 1, 1등이 k개 동점이고 정답이 그 안에 있으면 1/k), **AUC**(정답 점수가 오답보다 높은 비율, 동점은 0.5), **MRR**(1 / 정답 순위), **nDCG@5**. 무작위로 고르면 Top-1 20%, AUC 0.5다. test 약 12만 행에서 Top-1의 표준오차는 약 0.14%p다."),
    NOTE("계획서의 주 지표는 AUC·MAP·NDCG였다. 행마다 정답이 1개라 MAP는 MRR과 같아 MRR로 보고했고, 랩미팅 보고 기준인 Top-1을 주 지표로 썼다. → 별첨 2번"),
    H3("2.2.10 데이터·도구·환경, 연구윤리·보안"),
    B("**도구**: Python, polars, NumPy, PyTorch, Hugging Face transformers(E5), gin-config(RQ-VAE 설정), TensorFlow 2.15(NRMS). 실험은 연구실 AWS GPU 서버에서 돌렸고, 코드는 GitHub 저장소에서 브랜치로 관리했다(부록 3)."),
    B("**개인정보·데이터**: 사용자 ID는 데이터셋이 준 익명 값만 쓰고 다른 정보와 결합하지 않았다. 원본·중간 데이터·결과 파일은 AWS 서버에만 두고 Git 저장소에는 올리지 않았으며, 저장소에는 코드·설정·문서만 둔다. API 키는 코드에 넣지 않았다."),
    B("**정보 누출 방지**: Train 기준 고정 원칙(2.2.3절), 노출 시각 이후 클릭 제외(인기), 이번 클릭을 history에서 제외, 모든 선택(창·가중치·epoch·NRMS 설정)을 validation으로만 했다. test를 보고 고른 값은 없다."),
)

# ---------------- 2.3
S23 = flat(
    H3("2.3.1 사건 구성 방식: 개체 정규화 vs Entity Linking (RQ2)"),
    P("**배경**: 문자열 정규화(v2)만으로는 ‘OUH’와 ‘Odense Universitetshospital’처럼 표기가 아예 다른 같은 대상을 묶을 수 없다. 이를 넘어서려고 더 공격적인 규칙(v3)을 점검했으나 ‘. dk → dk’, ‘a / s → as’처럼 다른 대상을 합치는 위험이 보여 적용하지 않았고, Wikidata 검색 1위를 그대로 쓰는 방식은 수동 검수 90건 중 애매한 3건을 빼고 53/87(60.9%)만 맞아 자동 확정하지 않았다. 그래서 후보를 엄격한 규칙으로 고르는 B와 기사 문맥으로 고르는 C를 A와 비교했다."),
    P("**정량 비교**: 표 6은 세 조건을 실제로 실행한 결과다. 사건 정답 라벨이 없으므로 이 숫자는 그래프 구조 지표일 뿐, 사건 정확도나 추천 성능이 아니다. B는 edge가 40개(+4.7%) 늘고 혼자 사건(singleton)이 42개(−0.48%) 줄어 숫자로는 가장 좋아 보였다. C는 edge가 27개 줄고 singleton이 36개 늘었다."),
    TABLE("개체 처리 방식별 사건 그래프 (Train 9,738개, 실제 실행 결과)",
          ["지표", "A. Normalize v2", "B. Wikidata strict", "C. Wikidata + GPT", "B − A", "C − A"],
          [["개체 어휘 (IDF 행)", "28,808", "27,920", "28,868", "−888", "+60"],
           ["흔한 개체 (제외)", "48", "50", "47", "+2", "−1"],
           ["edge (유사도 ≥ 0.3)", "843", "883", "816", "+40", "−27"],
           ["Train 사건 / singleton", "9,145 / 8,839", "9,113 / 8,797", "9,164 / 8,875", "−32 / −42", "+19 / +36"],
           ["가장 큰 사건 (기사 수)", "39", "40", "40", "+1", "+1"],
           ["Validation: 기존 사건에 붙음 / 새 사건", "121 / 3,001", "129 / 2,993", "110 / 3,012", "+8 / −8", "−11 / +11"]],
          [2700, 1400, 1400, 1450, 1400, 1399]),
    P("**B의 숫자가 좋아진 이유 분해**: 새 edge 72개 중 34개는 서로 다른 A 키가 같은 QID가 되어 생겼고(GPT도 양쪽 같은 QID를 고른 것 27, 일부 지지 4, **GPT가 다른 QID를 고른 것 3**), 38개는 QID 공통성보다 DF·IDF가 바뀌어 0.3을 넘은 것이다. 이 38개 중 27개는 A에서 이미 0.28 이상, 37개는 0.25 이상인 경계 사례였다. 사라진 edge 32개 중 28개는 통합 뒤 흔한 개체가 되어 빠진 것(예: Superligaen, Berlingske)이고, 최종 사건 분리로 이어진 것은 6개뿐이다."),
    P("**정성 분석 — 좋은 통합**: 기사 9772768 / 9773307(쇼핑센터 칼부림 사건, 같은 사건의 두 기사)은 ORG::ouh와 ORG::odense universitetshospital이 같은 QID(Q2496415)로 묶여 유사도가 0.249 → 0.380이 되었다. 9731024 / 9734666(메테 프레데릭센 국제직 하마평 · NATO 루머 부인)은 PER::fogh와 PER::anders fogh rasmussen이 Q46052로 묶여 0.253 → 0.326이 되었다. 두 쌍 모두 GPT도 같은 QID를 골랐다."),
    P("**정성 분석 — 위험한 전역 QID**: B는 같은 키를 모든 기사에서 같은 QID로 바꾸므로, 규칙이 잘못 고르면 그 오류가 데이터 전체에 퍼진다. 실제로 B가 고른 QID 중 GPT LINKED 근거가 있는 키 10,907개에서 1,376개(12.6%)가 GPT와 어긋났다. 이 12.6%는 오류율이 아니라 문맥 판단과의 교차 점검 값이지만, 어긋난 키 중에는 다음처럼 명백한 사례가 있었다(표 7)."),
    TABLE("B(strict)가 고른 QID와 기사 문맥 판단(GPT)이 어긋난 대표 키",
          ["A의 키 (등장 수)", "B가 고른 QID", "GPT가 고른 QID (GPT LINKED 건 중 건수)"],
          [["LOC::danmark (2,185)", "Q5273924 (‘Danmark’ 레이블, 국가 Q35 아님)", "Q35 Denmark (1,510 / 1,510)"],
           ["ORG::fck (218)", "Q8466 1. FC Kaiserslautern", "Q188430 FC København (138 / 138)"],
           ["ORG::bbc (168)", "Q664420 Brown, Boveri & Cie", "Q9531 BBC (125 / 125)"],
           ["LOC::spanien (236)", "Q80702 스페인 제국", "Q29 Spain (162 / 162)"],
           ["LOC::finland (122)", "Q62633 핀란드 대공국", "Q33 Finland (85 / 85)"],
           ["LOC::sverige (321)", "Q99282565", "Q34 Sweden (208 / 208)"]],
          [2700, 3300, 3749], align_num=False),
    P("잘못 고른 QID가 실제로 새 edge를 만든 경우도 있었다. FCK 관련 두 기사(9760033 / 9763596)는 Valdemar Lund의 QID가 GPT 판단과 달랐는데(QID_CONTRADICTED) 유사도가 0.286 → 0.366으로 올라 기존의 서로 다른 사건을 이었고, 본문 TF-IDF 유사도는 0.046에 불과했다. 아이스하키 기사 9762004 / 9763809도 NHL의 QID가 어긋난 채 0.290 → 0.369로 연결되었고 본문 유사도는 0.009였다. QID 오류가 확인되었다고 해서 이 edge가 모두 정답상 잘못 합쳐진 것(false merge)이라고 단정할 수는 없지만, **edge 증가분의 일부가 잘못된 identity에서 왔다**는 것은 실제 사례로 확인되었다."),
    P("**C의 실패 원인 — 기사별 파편화**: C는 Denmark(Q35), København/KBH/CPH(Q1748), FCK(Q188430)처럼 표기가 다른 같은 대상을 잘 묶었지만, 판단을 기사마다 하다 보니 **같은 A 키가 어떤 기사에서는 QID, 어떤 기사에서는 원래 키(fallback)나 다른 QID**가 되었다. Train 고유 키의 7.30%(2,104개)가 이렇게 갈렸고, 그 키들이 등장한 (기사, 개체) 건은 전체의 41.74%(30,890건)였다(예: LOC::danmark → Q35 1,147건 / fallback 15건, ORG::twitter → Q918 311 / fallback 106 / 기타 16). 그 결과 edge 144개를 새로 얻는 동안 171개를 잃었고, 잃은 edge의 69.6%(119개)가 파편화 때문이었다. 예를 들어 같은 사건으로 묶여 있던 9498398 / 9498893은 PER::julie stage가 한쪽만 QID가 되어 유사도가 0.331 → 0.203으로, 0.006시간 차이로 나온 두 기사 9683564 / 9683765는 LOC::hårlev · LOC::køge가 한쪽만 연결되어 0.353 → 0.180으로 떨어졌다."),
    P("**주조건 선정 (8/24)**: 사건 정답 라벨이 없는 상황에서 연결 수가 늘었다는 것은 사건이 더 정확해졌다는 뜻이 아니다. B의 개선 폭은 edge +4.7%, singleton −0.48%로 작은 반면, 그 일부는 잘못된 전역 QID나 경계 유사도의 IDF 변화에서 나왔고, 오류가 생기면 해당 키가 나오는 모든 기사로 퍼진다. C는 같은 대상의 표현 일관성이 깨져 오히려 연결을 잃었다. A(v2)는 alias를 묶지 못하는 한계가 있지만, 같은 키는 항상 같게 표현되고 외부 판단 없이 재현된다. 그래서 **의미 오류 위험 · 표현 일관성 · 재현성**을 기준으로 v2를 주조건으로 고정(freeze)하고, B와 C의 결과는 보존해 이후 ablation 후보로 남겼다. 이 결정은 사건 그래프 단계의 판단이며, 개체 처리 조건이 최종 추천 성능에 주는 영향은 아직 재지 않았다."),
    P("**진단 시뮬레이션 (정식 실행 아님)**: ① C의 개체를 고정하고 임계값만 낮추면 singleton은 줄지만 0.25에서 가장 큰 사건이 40 → 83개, 0.15에서 174개로 커져 과병합 위험이 보였다(최적 임계값을 입증한 것은 아님). ② C의 판단을 키 단위로 모아 합의된 QID만 전역으로 쓰는 경우(만장일치 / 80% 이상 / 80% 이상·최소 2회)를 Train에서만 계산하면 edge 980 / 996 / 944, singleton 8,720 / 8,704 / 8,763이었다. Validation과 추천 성능은 확인하지 않았다. ③ 정답 대신 ‘72시간 안에 제목이나 본문이 완전히 같은 기사 쌍’을 고신뢰 대리 지표로 보면 97쌍 중 95쌍이 C에서 다른 사건이었고, 그 원인은 양쪽 개체 없음 59, 한쪽 없음 19, 공통 개체 없음 9, 유사도 < 0.3이 7쌍이었다. 즉 singleton의 상당 부분은 Entity Linking으로 풀 수 없는 개체 부재 문제다(C의 singleton 8,875개 중 개체 없음 23.7%, 72시간 이웃과 공통 개체 없음 26.9%, 공통 개체는 있으나 유사도 < 0.3이 49.1%)."),
    H3("2.3.2 SID 품질 (RQ1 · RQ3)"),
    P("세 모델을 학습에 쓰지 않은 같은 새 기사 2,741개로 평가했다(표 8). 여기서 SID는 기사마다 가장 가까운 코드로 정한 것이라, 모델 자체의 복원 능력과 코드 분포를 비교하는 숫자다. H는 V1보다 재구성 손실이 조금 낮고 코드 사용은 비슷하다. **R은 Q2 코드를 128개 중 59개만 쓰고** 충돌률도 19.30%로 높다."),
    TABLE("RQ-VAE 평가 (seed 42, 학습에 쓰지 않은 새 기사 2,741개)",
          ["지표", "V1 (예전)", "실험 H", "실험 R", "좋은 방향"],
          [["재구성 손실", "0.1525", "0.1508", "0.1522", "낮을수록"],
           ["충돌률 ((c1, c2, c3)가 겹치는 기사)", "12.22%", "13.39%", "19.30%", "낮을수록"],
           ["고유 SID 수", "2,543", "2,522", "2,409", "높을수록"],
           ["Q2 사용 (128개 중)", "128", "128", "59", "높을수록"],
           ["Q3 사용 (512개 중)", "496", "485", "481", "높을수록"]],
          [3700, 1400, 1400, 1400, 1849]),
    P("R에서 Q2를 덜 쓰는 원인으로 보이는 것은 초기화 시점이다. R은 학습 전에 r1 = h − Q1[카테고리]의 사건 평균으로 Q2를 초기화하는데, 그때 Q1은 무작위이고 크기가 h보다 약 2.5배 커서(평균 노름 0.26 vs 0.10) 초기 중심이 카테고리 쪽으로 몰리고 많은 코드가 끝까지 쓰이지 않는다(해석이며 따로 검증하지 않음). SID를 실제로 붙인 결과는 표 9와 같다. 새 기사의 89%가 72시간 안 사건에 h 코사인으로 붙었고, 개체 Jaccard로 붙은 기사는 1%뿐이었다."),
    TABLE("SID 생성 결과 (Train 10,419 + 새 기사 2,741 = 13,160개)",
          ["항목", "실험 H", "실험 R"],
          [["SID 중복 (c4 포함)", "0", "0"],
           ["Train 기사의 c2 종류 / (c1, c2) 조합 수", "128 / 1,048", "59 / 659"],
           ["SID가 다른 기사와 겹치는 기사 (c4 > 0)", "15.1%", "24.4%"],
           ["새 기사: Jaccard ≥ 0.3으로 붙음", "34", "35"],
           ["새 기사: 72시간 안 h 코사인으로 붙음", "2,439 (89%)", "2,434"],
           ["새 기사: 전체 사건 코사인으로 붙음", "268", "272"]],
          [5000, 2374, 2375]),
    P("**SID가 실제 내용의 비슷함을 담는가 (10/8 평가, V1 SID)**: 10/1 랩미팅에서 ‘Transformer AUC가 0.5 근처라면 SID가 제대로 매겨졌는지부터 확인하라’는 지도를 받아 정성·정량 평가를 했다. SID 앞자리를 더 많이 공유하는 기사 쌍일수록 본문 TF-IDF 유사도와 원본 임베딩 코사인이 단계적으로 높아졌고, 원본 E5에서 가장 가까운 기사 10개가 같은 SID 앞자리를 가질 확률은 무작위보다 c1 4.5배, (c1, c2) 94배 높았다(표 10). 사람이 직접 본 정성 평가에서도 (c1, c2, c3)가 같은 30개 그룹 중 23개가 내용이 ‘높음’ 수준으로 비슷했고, 서로 다른 SID 30쌍은 모두 ‘낮음’이었다. 같은 NRMS에서 기사 입력만 원본 E5 임베딩 → SID로 바꾸면 test Top-1이 29.24 → 28.20%로, 원본 성능의 96.5%를 유지했다. 이 평가는 예전 전처리의 V1 SID(Train 9,738개)로 했다."),
    TABLE("SID 의미 품질 평가 (V1 SID, 10/8 랩미팅)",
          ["평가", "SID 다름", "(c1, c2) 같음", "(c1, c2, c3) 같음", "비고"],
          [["본문 TF-IDF 코사인 (평균)", "0.0291", "0.0799", "0.2484", "쌍 50,000 / 50,000 / 1,534개"],
           ["원본 E5 코사인 (평균)", "0.7986", "0.8470", "0.9070", "c1만 같음 0.8180"],
           ["복원 벡터 코사인 (평균)", "0.9294", "0.9810", "1.0000", "c1만 같음 0.9522"],
           ["E5 최근접 10개 중 같은 앞자리", "—", "28.20% (무작위 0.30%)", "2.76% (무작위 0.004%)", "c1: 70.85% (무작위 15.75%)"],
           ["정성 평가: 내용 ‘높음’ 비율", "0 / 30쌍", "4 / 15그룹", "23 / 30그룹", "높음 · 중간 · 낮음으로 판정"]],
          [2700, 1300, 1950, 1950, 1849]),
    P("기사 하나를 SID로 압축했다가 복원한 벡터와 원본의 코사인은 평균 0.9275(Train 0.9297, validation 0.9205)였다. Train 기사의 고유 (c1, c2, c3) 8,537개 중 90.2%는 기사 1개짜리라, 최근접 기사가 c3까지 같은 비율이 낮은 것은 자연스럽다."),
    H3("2.3.3 단독 모델 비교 (RQ4)"),
    P("SID Transformer 단독은 H 27.67%·R 27.51%로, 예전 전처리 V1(26.57%), NRMS(제목 25.06%, 제목+부제목 26.40%), 공개 TIGER(20.19·20.63%)보다 높다. 그러나 **NAML은 29.31%로 우리보다 1.64%p 높다**(표 11). 네 지표(Top-1 · AUC · MRR · nDCG@5)의 순서는 모두 NAML > Ours > NRMS 제목+부제목 > NRMS 제목으로 같았다. NAML은 본문과 카테고리 · 서브카테고리를 직접 읽고, 우리 SID는 제목 + 부제목 임베딩에서 만든다는 차이가 있다(해석이며 따로 검증하지 않음). 단독 모델에서는 네 모델 모두 H가 R보다 조금 높았지만(+0.16 ~ +0.36%p) 각 모델의 seed 편차 안이다. NAML · NRMS에 인기 · 나이 · 카테고리를 더한 결합은 아직 하지 않았다. 세 seed 모두 H·R이 V1보다 높았다. TIGER는 설정을 우리와 맞추면 공개 설정(seed 42 기준 17%대)보다 약 3%p 오르지만 무작위(20%) 근처다. 생성 학습은 best epoch 1에서 멈추고 이후 validation이 떨어졌다. **정답의 98%가 처음 보는 기사라, ‘다음에 누를 SID를 생성’하는 학습이 일반화되지 않는 것**으로 본다."),
    TABLE("단독 모델 (test, seed 3개 평균, 히스토리 50). 회색은 SID를 쓰지 않는 모델",
          ["모델", "행", "Top-1 (%) ± 표준편차", "AUC", "MRR", "nDCG@5"],
          [["SID Transformer (Ours)", "H", "27.67 ± 0.15", "0.5845", "0.5233", "0.6409"],
           ["SID Transformer (Ours)", "R", "27.51 ± 0.30", "0.5850", "0.5227", "0.6405"],
           ["SID Transformer (Ours)", "V1", "26.57 ± 0.35", "0.5769", "0.5152", "0.6347"],
           ["공개 TIGER (우리 설정)", "H / R / V1", "20.19 / 20.63 / 20.42", "0.509 / 0.518 / 0.511", "—", "—"],
           ["NAML (제목+부제목 · 본문 · 카테고리)", "H", "29.31 ± 0.49", "0.6047", "0.5384", "0.6525"],
           ["NAML (제목+부제목 · 본문 · 카테고리)", "R", "28.95 ± 0.53", "0.6023", "0.5358", "0.6506"],
           ["NRMS 제목+부제목", "H", "26.40 ± 0.49", "0.5728", "0.5129", "0.6330"],
           ["NRMS 제목+부제목", "R", "26.22 ± 0.41", "0.5718", "0.5118", "0.6321"],
           ["오리지널 NRMS (제목)", "H", "25.06 ± 0.21", "0.5611", "0.5024", "0.6249"],
           ["오리지널 NRMS (제목)", "R", "24.74 ± 0.49", "0.5581", "0.4999", "0.6230"]],
          [3100, 900, 1900, 1500, 1100, 1249], gray_rows=(4, 5, 6, 7, 8, 9)),
    P("**히스토리 5 (12/7 ~ 12/10)**: 같은 lr · dropout을 그대로 두고 history만 최근 5개로 줄이면 모든 모델이 0.7 ~ 2.4%p 내려갔고 순서(NAML > Ours > NRMS)는 그대로였다(표 12). history 50개 이상인 사용자가 Train 67% · validation 63%라, 사용자 기록이 길수록 도움이 된다. NAML H는 history 5에서 seed별 25.17 / 28.36 / 27.40으로 흔들림이 컸다."),
    TABLE("히스토리 길이에 따른 단독 모델 (test Top-1 %, seed 3개 평균). 회색은 SID를 쓰지 않는 모델",
          ["모델", "history 50", "history 5", "차이"],
          [["Ours V1", "26.57", "24.64", "−1.93"],
           ["Ours H", "27.67", "25.53", "−2.15"],
           ["Ours R", "27.51", "25.40", "−2.11"],
           ["NAML H / R", "29.31 / 28.95", "26.98 / 26.90", "−2.34 / −2.06"],
           ["NRMS 제목+부제목 H / R", "26.40 / 26.22", "24.04 / 24.07", "−2.36 / −2.15"],
           ["NRMS 제목 H / R", "25.06 / 24.74", "23.90 / 24.06", "−1.16 / −0.68"]],
          [3700, 2000, 2000, 2049], gray_rows=(3, 4, 5)),
    H3("2.3.4 C2 고정: 사건 묶음으로 C2를 미리 정하기 (12/8 ~ 12/17)"),
    P("진단(2.3.7절)에서 c2가 사용자의 사건을 잡지 못하는 것으로 나와, 12/5 지도교수 제안과 12/7 확정에 따라 **C2를 학습에 맡기지 않고 전처리에서 고정**했다. ① 사건은 같은 카테고리 기사끼리만 묶는다(개체 IDF 가중 Jaccard ≥ 0.3, 72시간, 흔한 개체 제외는 그대로). ② 사건 벡터 = 소속 기사 E5의 평균, 사건 무게 W = Σ(1 + Train 클릭)^α. ③ 카테고리마다 C2 칸 수를 수요(W의 합)^γ 비율로 나눠 128칸을 배분한다. ④ 카테고리마다 W를 넣은 KMeans로 C2 번호와 중심을 정해 고정한다(같은 사건 기사는 모두 같은 C2). ⑤ RQ-VAE는 E5에서 C2 중심을 뺀 잔차로 C3만 학습한다(Q1 · Q2 없음, 나머지 설정은 V1과 같음). ⑥ 새 기사는 같은 카테고리 · 72시간 안 사건과 개체 유사도 ≥ 0.3이면 그 사건의 C2를, 아니면 자기 카테고리 번호대 안에서 E5가 가장 가까운 C2 중심을 받는다. Transformer는 코드와 설정 모두 V1 그대로다. 돌리기 전에 설정 대조 · C2 배분 · 새 기사 규칙 · 후보 · 1 epoch 시험 · 누수 · 설정 파일의 7가지 점검을 통과시켰다."),
    P("α · γ는 seed 42 validation으로 골랐다. 처음 4개(α {0.5, 1} × γ {0.5, 1})에서 **α 0.5 · γ 1**이 1등이었고, 1등 값이 후보 범위 끝이라 범위를 넓힌 9개에서도 같은 설정이 1등이었다(표 13). 이 설정으로 seed 3개를 돌린 test Top-1은 **28.87% ± 0.20**으로, 같은 Transformer에서 SID만 H에서 바꿨을 때 +1.20% 올랐다. Transformer의 lr × dropout 12개를 다시 골라도(lr 5e-5 · dropout 0.2) test는 28.83% ± 0.04로 거의 같았다. 주 비교에는 다른 모델과 똑같이 설정을 다시 고르지 않은 28.87%를 쓴다."),
    TABLE("C2 고정 설정 9개 (validation Top-1, seed 42, Transformer는 V1 설정)",
          ["C2 설정 (α · γ · C2 칸 수)", "구분", "validation Top-1", "1등과 차이"],
          [["α 0.5 · γ 1 · 128", "처음 4개", "27.93", "—"],
           ["α 0.5 · γ 0.5 · 128", "처음 4개", "27.33", "−0.60"],
           ["α 0 · γ 1 · 128", "추가", "27.14", "−0.79"],
           ["α 0.25 · γ 1.5 · 128", "추가", "26.97", "−0.96"],
           ["α 0.5 · γ 1.5 · 128", "추가", "26.80", "−1.13"],
           ["α 0.25 · γ 1 · 128", "추가", "26.67", "−1.26"],
           ["α 1 · γ 1 · 128", "처음 4개", "26.26", "−1.67"],
           ["α 1 · γ 0.5 · 128", "처음 4개", "26.05", "−1.89"],
           ["α 0.5 · γ 1 · 256", "추가", "25.66", "−2.27"]],
          [3600, 1700, 2200, 2249], bold_rows=(0,)),
    P("**같은 행 비교**: C2 고정 SID로 만든 후보 파일(test 122,524행)에서 NAML · NRMS · TIGER도 H에서 고른 설정 그대로 seed 3개를 다시 돌렸다(표 14). NAML은 거의 그대로(29.31 → 29.37%)이고 우리는 1.20% 올라, **차이가 1.64%에서 0.50%로 줄었다**. validation에서는 NAML과 우리가 27.94%로 같았다. 다만 NAML 자체의 seed 흔들림(± 0.40)을 생각하면 0.50%는 아직 의미 있는 차이로 단정하기 어렵다. TIGER도 21.53%로 올랐지만 무작위(20%) 근처이고, 세 seed 모두 epoch 1이 가장 좋았다."),
    TABLE("같은 C2 고정 후보(test 122,524행)에서 다섯 모델 (test Top-1, seed 3개). 회색은 SID를 쓰지 않는 모델",
          ["모델", "설정", "test Top-1 (%)", "validation", "H 후보 대비"],
          [["NAML", "H에서 고른 2e-4 · 0.3", "29.37 ± 0.40", "27.94", "+0.06"],
           ["Ours (C2 고정 SID Transformer)", "V1 그대로", "28.87 ± 0.20", "27.94", "+1.20"],
           ["NRMS 제목+부제목", "H에서 고른 2e-4 · 0.1", "26.24 ± 0.27", "25.74", "−0.16"],
           ["NRMS 제목", "H에서 고른 2e-4 · 0.2", "24.71 ± 0.42", "25.40", "−0.35"],
           ["공개 TIGER (우리 설정)", "V1 그대로", "21.53 ± 0.29", "20.22", "+1.34"],
           ["공개 TIGER 원본: RQ-VAE부터 공개 코드 (TODO2)*", "V1 값에 맞춤", "20.27 ± 0.27", "18.64", "—"]],
          [3300, 2300, 1700, 1250, 1199], gray_rows=(0, 2, 3), bold_rows=(1,)),
    P("* TODO2는 SID가 달라 같은 규칙 · 같은 seed로 후보를 새로 만들었다(test 122,741행). 그래서 위 다섯 줄과의 비교는 참고용이다. 공개 RQ-VAE는 c1 코드 25개 중 6개만 썼고(c1과 카테고리 일치 50.5%), 세 seed 모두 epoch 1이 가장 좋았다. 같은 TIGER 추천 모델에서 SID만 공개 RQ-VAE → C2 고정으로 바꾸면 20.27 → 21.53%였다. 즉 생성 학습 방식에서는 SID가 무엇이든 무작위 근처에 머문다."),
    P("**새 기사는 사건에 거의 붙지 못했다**: 새 기사 2,741개 중 2,635개(96.1%)가 Train 사건에 붙지 못하고 새 사건이 되었다. 그 이유는 개체 유사도 0.3 미만 65.3%(그중 80%는 가장 비슷한 사건과도 0.1 미만), 개체가 아예 없음 29.8%, 72시간 안 같은 카테고리 사건 없음 5.0%였다. 유사도 기준을 0.1까지 낮춰도 새 사건 비율은 85.1%였다. 즉 test의 새 기사는 대부분 사건이 아니라 ‘카테고리 안에서 E5가 가장 가까운 C2 중심’으로 C2를 받는다. Train에서도 개체가 없는 기사 2,266개(21.7%)는 모두 혼자 사건이다. 한편 (c1, c2, c3)가 다른 기사와 겹치는 Train 기사 비율은 H 약 8.5%에서 62.7%로 크게 늘었는데도 성능은 올랐다. 성능이 오른 이유가 C2 묶음 때문인지 겹침 때문인지는 아직 나눠 보지 않았다. 인기 · 나이 · 카테고리 결합(2.3.6절)도 C2 고정 SID로는 아직 하지 않았다."),
    P("**후속 실험 ① 새 기사 배정 기준 0.1**: 새 기사가 사건에 붙는 개체 유사도 기준을 0.3에서 0.1로 낮추면 test 27.88%로 0.99%p 낮아졌다(12/8, seed 3개)."),
    P("**후속 실험 ② LLM 개체 채우기 (12/10 TODO1, 12/10 ~ 12/11)**: 흔한 개체를 빼면 비교할 개체가 없는 기사 3,050개(Train 2,266 · 새 기사 784)에, 같은 카테고리의 다른 기사와 기존 NER 답 5개를 예시로 준 LLM(Haiku)으로 개체를 채웠다. 먼저 개체가 있는 Train 기사 300개로 시험했더니 원래 NER 개체의 69.7%를 찾고 16% 더 많이 뽑았다. 원래 NER에 없던 개체(정밀도 57.9%) 51개를 직접 분류해 보니 65%는 원래 NER이 놓친 진짜 개체, 33%는 종류 · 표기 차이였고, 지어낸 개체는 없었다. 전체를 채우자 대상의 97.9%가 비교용 개체를 얻었지만 다른 기사와 실제로 같은 사건이 된 것은 208개뿐이었고, 새 기사가 혼자 새 사건이 되는 비율도 96.1 → 94.7%로 조금만 줄었다. 개체를 얻은 기사 대부분이 72시간 안에 같은 개체를 가진 짝이 없었기 때문이다. 같은 C2 고정 설정으로 다시 학습한 test Top-1은 28.26% ± 0.54로 0.61%p 낮았다. 다만 LLM 없이 C2 · RQ-VAE seed만 바꿔도 test가 0.25%p 움직였다."),
    P("**후속 실험 ③ 카테고리별 C2 개수 고정 (12/12 ~ 12/14)**: 클릭 수요에 비례해 128칸을 나누는 대신 모든 카테고리에 같은 개수 K(사건이 적으면 사건 수만큼)를 주었다(표 15). 원래 NER 개체에서는 K = 5가 29.49%로 가장 높았지만 LLM 채움 개체에서는 K = 5가 가장 낮아 **두 버전에서 방향이 반대**였다. 원래 NER의 K = 5도 validation(27.39%)과 AUC는 비례 배분보다 낮았다. 그래서 0.4 ~ 0.8%p 차이는 C2 · RQ-VAE · Transformer를 새로 학습할 때 생기는 변동으로 보고, 비례 배분(28.87%)을 그대로 주 결과로 둔다(해석). 원래 NER 개체에서 K를 7 · 9까지 늘리면 validation이 K = 3 · 5 · 7 · 9 순으로 27.96 → 27.39 → 26.71 → 26.62%로 꾸준히 내려갔다. validation에서 비례 배분(27.94%)과 같은 것은 K = 3뿐이고, test 1등인 K = 5는 validation 3등이라 두 순위가 엇갈렸다. C2를 70칸으로 줄여 SID가 거칠어져도(충돌률 0.67 → 0.83) 성능은 함께 움직이지 않았다. 같은 C2 설정끼리 개체 버전을 비교한 평균 차이도 −0.62%p라, 지금 구조에서는 개체 품질을 높여도 성능이 크게 오를 가능성은 낮아 보인다."),
    TABLE("C2 개수 배분과 개체 버전 (C2 고정 튜닝 전 설정, test Top-1 %, seed 3개)",
          ["C2 배분", "C2 칸 수", "원래 NER 개체", "LLM 개체 채움", "차이 (LLM − 원래)"],
          [["클릭 수요에 비례 (주 결과)", "128", "28.87 ± 0.20", "28.26 ± 0.54", "−0.61"],
           ["카테고리마다 K = 3", "70", "28.09 ± 0.55", "28.67 ± 0.19", "+0.58"],
           ["카테고리마다 K = 5", "109", "29.49 ± 0.13", "27.65 ± 0.12", "−1.84"],
           ["카테고리마다 K = 7", "147", "28.94 ± 0.30", "—", "—"],
           ["카테고리마다 K = 9", "181", "27.90 ± 0.38", "—", "—"]],
          [3200, 1300, 1800, 1800, 1649], bold_rows=(0,)),
    P("**후속 실험 ④ Transformer의 SID 번호 진단 (12/14)**: 새로 학습하지 않고, C2 고정 모델(seed 3개)이 저장해 둔 후보별 c1 · c2 · c3 점수를 나눠 보았다. 정답 기사의 c3 번호가 Train에서 정답이었던 횟수가 100회 미만인 test 행(25.4%)은 Top-1이 8.9 ~ 14.3%로 무작위(20%)보다 낮았고, 1000회 이상인 행은 41.7%였다. 후보 중 Train에서 가장 흔했던 c3를 가진 후보는 실제로 22.5%만 정답인데, 모델은 34.8%를 1등으로 골랐다. c2에서는 이런 쏠림이 없었다(실제 21.7%, 모델 16.6%). 후보 점수 c1 + c2 + c3에서 c3 비중만 바꿔 다시 고르면, c3를 빼도 29.37%(+0.50%p), c3에 0.25를 곱하면 30.48%(+1.60%p)였다(표 16). 즉 **흔한 c3 쪽 쏠림은 c3 점수에서 나온다**. 다만 0.25 같은 비중은 test를 보고 고른 값이라 성능 주장이 아니라 진단이다. 재학습 없는 결합(2.3.6절)에서 c3 비율이 0 ~ 0.25로 골라진 것과 같은 방향이다(해석)."),
    TABLE("후보 점수에서 c3 비중을 바꿔 다시 고른 결과 (C2 고정, 재학습 없음, test Top-1 %, seed 3개 평균, 진단용)",
          ["점수 조합", "test Top-1", "원래와 차이"],
          [["원래 (c1 + c2 + c3)", "28.87", "—"],
           ["c1 + c2 + 0.5 × c3", "30.18", "+1.31"],
           ["c1 + c2 + 0.25 × c3", "30.48", "+1.60"],
           ["c1 + c2 (c3 뺌)", "29.37", "+0.50"],
           ["c1 + c3 (c2 뺌)", "27.06", "−1.81"],
           ["c2 + c3 (c1 뺌)", "24.95", "−3.93"]],
          [5200, 2200, 2349], bold_rows=(0,)),
    P("**후속 실험 ⑤ 정답 SID 번호를 맞히는 보조 로스 (12/14 ~ 12/15)**: 12/3 랩미팅에서 제안된 ‘pointwise · pairwise 대신 SID 번호 자체가 최적화 대상이 되는 순위 목적함수’를 가장 단순한 형태로 시험했다. 기존 로스(후보 5개 중 정답 고르기)에 λ × (정답 후보의 c1 · c2 · c3 번호를 그 단계의 전체 번호 중에서 맞히는 교차 엔트로피)를 더했다. 목표 분포는 정답 번호에 0.9를 주고, 나머지 0.1(ε)을 C2 중심 · C3 코드북 거리가 가까운 번호일수록 더 많이 나눈 소프트 타깃이다(c1은 one-hot). RQ-VAE · SID는 그대로 두었다. λ 6개를 validation으로 골랐더니 λ가 클수록 낮았고(λ 0.5에서 −6.16%p), 거의 끈 λ 0.001만 기준과 같은 수준이었다(−0.06%p). 그 λ 하나로 본 test는 28.99% ± 0.28로 기준보다 +0.12%p였고, 이는 seed 흔들림(± 0.20) 안이다(표 17)."),
    TABLE("정답 SID 번호 보조 로스의 λ (C2 고정, Top-1 %, seed 3개 평균)",
          ["설정", "validation", "기준과 차이", "test", "test AUC"],
          [["기준 (보조 로스 없음)", "27.94", "—", "28.87 ± 0.20", "0.6022"],
           ["λ 0.5", "21.78", "−6.16", "—", "—"],
           ["λ 0.1", "24.33", "−3.61", "—", "—"],
           ["λ 0.01", "27.20", "−0.73", "—", "—"],
           ["λ 0.001 (validation 1등)", "27.87", "−0.06", "28.99 ± 0.28", "0.6035"]],
          [3400, 1500, 1500, 1900, 1449], bold_rows=(0,)),
    P("**후속 실험 ⑥ 하드 네거티브 방향 (12/16)**: ⑤의 소프트 타깃은 정답과 가까운 번호에 확률을 더 주므로, 결과적으로 정답과 먼 오답을 더 벌한다. 반대로 먼 번호에 더 주는 방식(flip)과 가장 가까운 10%를 0으로 두는 방식(far)을 λ 0.1 · seed 42 · validation에서만 비교했다. 기존 23.83%, flip 23.78%, far 23.84%로 차이가 0.1%p 안이었다. 흔한 c3 후보를 1등으로 고르는 비율도 37.45 → 37.19 · 37.24%로 그대로였다(실제 정답 비율 21.40%, 보조 로스 없는 기준 33.45%). (c1, c2) 기준으로 보면 쏠림이 더 컸다. 보조 로스가 없을 때 17.12%였던 것이 소프트 타깃에서 34.83%, flip 35.23%, far 35.10%였다(실제 정답 비율 22.19%). 쏠림은 ε를 나누는 모양보다, 정답 번호를 맞히게 하는 보조 로스 자체에서 커지는 것으로 보인다(해석). 보조 로스는 Train 행마다 정답 번호에 0.9를 주므로, Train에서 자주 정답이던 번호일수록 점수가 크게 오른다. flip · far는 나머지 0.1의 몫만 바꿨기 때문에 쏠림이 그대로였던 것으로 본다(해석). 이 결과는 12/17 랩미팅에서 발표했다. SID 앞자리를 정답과 더 많이 공유하는 오답에 로스 가중치를 더 주는 순위 로스와, split별 정답 기사가 얼마나 새것인지 보는 진단은 코드를 만들었고 결과는 아직 정리하지 않았다."),
    H3("2.3.5 진단: 인기·최신성이 매우 강하다"),
    P("test 정답 기사는 노출 시점에 발행 후 중앙값 **3.2시간**, 마지막 클릭이 중앙값 **0.9분 전**이고, 98%가 train에서 클릭된 적 없는 기사다. 기사 일반의 수명도 짧다. 데이터 기간 안에 발행되어 발행 후 72시간이 데이터 안에 다 들어 있고 클릭이 20개 이상인 기사 1,180개를 train·validation 클릭 기록으로 세면, 발행 후 3시간에 평생(72시간) 클릭의 51%, 12시간에 91%를 받고 기사별 반감기 중앙값은 2.3시간이다(클릭 기록에는 눌린 기사만 있다). 그래서 학습 없이 직전 24시간 클릭이 가장 많은 후보만 골라도 Top-1이 42.93%(H 행)·42.97%(R 행)이고, 인기·나이를 더하면 43.88%·43.91%다(12시간 창). 반대로 가장 최근에 발행된 후보만 고르면 18.59%·18.57%로 무작위(20%)보다 낮다(V1 행 18.61%). 나이는 혼자서는 쓸모없지만, 인기와 함께 쓰면 오래된 기사의 예전 클릭을 깎아 주는 역할을 한다(24시간 창에서 인기만 → 인기·나이 +0.45%p, 이때 나이 가중치 μ는 음수)."),
    P("인기를 셀 창을 0.5 ~ 72시간으로 바꾸고 창마다 λ·μ를 다시 골랐더니, validation·test와 H·R 모두 **12시간**이 가장 높았다(그림 6). 창은 validation Top-1로 골랐고, 앞의 91%는 12시간이 맞는 이유를 설명하는 근거다. 창이 짧으면 클릭이 0인 후보가 많아 동점이 늘고(0.5시간: 오답의 20.9%), 길면 이미 클릭이 끝난 오래된 후보의 예전 클릭까지 세서 그 기사를 위로 올린다. 12시간으로 줄이자 나이 가중치 μ가 −1 ~ −2에서 0 근처로 바뀌었다. 창이 예전 클릭을 빼 주니 나이 항이 할 일이 줄어든 것이다."),
    figure("fig6_window", "인기도 창 길이에 따른 Top-1 (+SID 조합, seed 3개 평균). 실선은 test, 점선은 고르는 데 쓴 validation."),
    H3("2.3.6 재학습 없는 결합 결과 (RQ5)"),
    P("인기·나이(43.88·43.91%) 위에 SID 점수를 더하면 H +0.90·R +0.95%p(44.78·44.86%)이고, 같은 자리에서 NRMS는 +0.13%p(44.01%)만 보탰다. 그런데 **사용자가 읽던 카테고리 비율은 SID 없이도 큰 몫을 보탠다.** 인기·나이 + 카테고리(SID 없음)가 45.50·45.53%이고, 그 위에 SID 점수를 더하면 45.81·46.02%, 레벨 가중치까지 더한 **현재 최종은 H 45.90%·R 46.27%**다(그림 7, 표 18). 인기·나이 위 전체 오른 폭 +2.02·+2.36%p 중 카테고리가 +1.62%p, **SID가 +0.40·+0.75%p**다(표 19). 즉 12/1에 ‘SID 몫 +1.8 ~ 1.9%p’로 본 것의 절반 이상은 카테고리 정보였다(정정). 남은 SID 몫은 작지만 seed 3개 × H·R 6번과 validation에서 모두 양수였다."),
    P("AUC는 단독 0.58에서 최종 H 0.7502·R 0.7523이 되어, 10/1에 지도교수가 제시한 ‘추천 모델로 기능하려면 0.6 후반 ~ 0.7’ 기준을 넘었다. 다만 11/26에 ‘인기·나이를 더하는 것이 개인화 추천인가’라는 지적이 있었다. 그래서 인기·나이만 쓴 결과(과제 ④)와 SID 없는 카테고리 기준선을 따로 두고, SID가 보탠 몫을 그 위에서 분리해 보고한다."),
    figure("fig7_steps", "단계별 test Top-1 (seed 3개 평균). 연한 막대는 SID를 쓰지 않는 기준선(인기·나이 + 카테고리)과 공개 TIGER, 회색은 NRMS · NAML(H 행)이다."),
    TABLE("결합 조합별 결과 (seed 3개 평균, 인기도 창 12시간). test Top-1 · AUC, 고르는 데 쓴 validation Top-1",
          ["조합", "test Top-1 H", "test Top-1 R", "test AUC H / R", "validation H / R"],
          [["무작위 (학습 없음)", "20.00", "20.00", ".5 / .5", "—"],
           ["나이만: 가장 최근 발행 후보 (학습 없음)", "18.59", "18.57", "—", "—"],
           ["인기만: 직전 24시간 클릭 최다 (학습 없음)", "42.93", "42.97", "—", "—"],
           ["SID Transformer 단독", "27.67", "27.51", ".5845 / .5850", "—"],
           ["인기·나이 (SID 없음, 과제 ④)", "43.88", "43.91", ".7370 / .7372", "43.32 / 43.31"],
           ["인기·나이 + 카테고리 (SID 없음)", "45.50", "45.53", ".7476 / .7478", "45.33 / 45.31"],
           ["+SID", "44.78", "44.86", ".7433 / .7445", "44.29 / 44.41"],
           ["+매칭 (12/1까지)", "45.49", "45.47", ".7473 / .7485", "—"],
           ["예전 최종: 레벨 + 매칭 (12/1까지)", "45.71", "45.84", ".7494 / .7502", "—"],
           ["+카테고리", "45.81", "46.02", ".7493 / .7513", "45.61 / 45.77"],
           ["+레벨 = 최종 (12/3)", "45.90", "46.27", ".7502 / .7523", "45.95 / 46.18"],
           ["NRMS + 인기·나이", "44.01", "—", "—", "—"]],
          [3500, 1250, 1250, 1900, 1849], gray_rows=(11,), bold_rows=(10,)),
    TABLE("SID가 보탠 몫 (Top-1 %p, seed 3개 평균)",
          ["비교", "test H · R", "validation H · R"],
          [["카테고리 없이: +SID − 인기·나이", "+0.90 · +0.95", "+0.98 · +1.10"],
           ["카테고리 위에: +카테고리 − (인기·나이 + 카테고리)", "+0.31 · +0.50", "+0.29 · +0.46"],
           ["카테고리 위에, 최종: 최종 − (인기·나이 + 카테고리)", "+0.40 · +0.75", "+0.63 · +0.87"]],
          [5000, 2374, 2375], bold_rows=(2,)),
    H3("2.3.7 아이디어별 분석"),
    P("**사건인기(아이디어 1)는 효과가 없었다.** H에서는 세 seed 모두 w = 0이 골라졌고, R은 작은 값이 골라졌지만 test는 −0.01%p였다. 자기 클릭이 있는 후보는 자기 인기도가 이미 순서를 정하므로, 사건인기가 순서를 바꿀 수 있는 것은 사실상 직전 12시간 클릭이 0인 후보뿐이다. 그런 후보는 정답의 1.27%, 오답의 7.55%다. 행 100개(후보 500개)로 치면 클릭 0 후보는 정답 약 1개·오답 약 30개라, 사건인기로 올리면 정답 1개당 오답 30개가 같이 올라가서 validation이 0을 골랐다. 자기 클릭을 뺀 변형도 결과가 같아 ‘기사 인기와 숫자가 겹쳐서’가 주된 이유는 아니다. 12/1에는 자기 클릭이 적은 후보, 그리고 갓 발행되어 클릭이 적은 후보만 골라서 같은 행 안의 정답·오답을 사건인기로 비교하는 진단(결합 실험 아님)을 했다. validation에서 이 비교의 AUC는 0.49 ~ 0.51로 정답을 가려내지 못했고, 정답의 약 80%는 직전 12시간 클릭이 50번 이상이었다(클릭 중앙값 정답 약 139 vs 오답 44). [확인 필요: 진단 결과 파일과 수치 대조]"),
    P("**매칭(아이디어 2)은 올랐지만, 오른 몫은 사건이 아니라 카테고리였다 (12/2 ~ 12/3 진단).** 매칭(+0.71·+0.61%p)을 ‘같은 사건이라서 받은 몫’(카테고리만 같은 후보는 0점으로 두고 다시 고름)과 ‘카테고리만 같아서 받은 몫’으로 나누면, test에서 사건 몫은 H +0.02·R +0.09%p, 카테고리 몫은 +0.68·+0.52%p였다(validation도 같은 모양). 정답 후보의 사건이 history 50개 안에 있는 행은 test H 29%·R 36%뿐이고, 오답도 25%·30%로 비슷하다. 그래서 사건 비율만으로 같은 행의 정답·오답을 가르는 AUC는 0.525·0.530에 그쳤다. 반면 카테고리는 정답의 약 95%, 오답의 약 91%가 history에 있고, 있느냐보다 비율 차이로 정답을 가른다. 그래서 매칭을 카테고리 비율로 바꿨고, 카테고리 비율이 더 높았다(+SID + 카테고리 45.81·46.02% vs +매칭 45.49·45.47%). 매칭 단계에서는 τ = ∞가 골라지고 history 전체보다 마지막 50개가 나았다(6번 모두, 표 20). 카테고리 비율에서는 τ = 336시간(2주) 안팎이 골라져 최근 몇 주를 조금 더 쳐 주는 쪽이 나았다."),
    P("**Transformer의 c2는 무엇을 따르나**: 같은 history 50개를 보는데도 Transformer의 c2 확률 log P(c2|c1)은 그 사용자의 사건 비율(매칭)과 거의 무관했다(순위 상관 H +0.08·R −0.02). 반면 train에서 그 사건이 정답이었던 횟수와는 +0.30·+0.21로 같이 움직였다. c1까지 합친 확률은 매칭과 +0.32라, 카테고리 취향은 잡고 있다. train 정답의 95.7%는 train에서 100번 넘게 정답이던 기사이고, test 정답의 98.3%는 train 정답에 없던 기사다. 그래서 train에서는 ‘인기 사건이면 높게’가 잘 맞지만 test에서는 그 사건이 이미 지나가, train 정답 수(사건별)만으로 가르면 행 안 AUC 0.51·0.52다. 11/26의 보류 의견(‘Transformer가 잘 학습되었다면 맞는 사건에 높은 점수를 줄 것’)과 달리, 현재 Transformer는 사용자의 사건 취향을 잡지 못하고 있다. 다만 train에서도 사건 비율만으로 정답을 가르는 AUC가 0.520 · 0.524(seed 42)로 낮아, 모델이 못 배웠다기보다 데이터에 이 신호가 약하다."),
    TABLE("개선 시도 (test Top-1, seed 3개 평균, 기준 대비 변화)",
          ["시도", "기준", "H", "R"],
          [["사건인기 (자기 클릭 뺌)", "+매칭", "0.00 (6번 모두 w = 0)", "0.00"],
           ["사건인기 × 매칭", "+매칭", "−0.05", "−0.04"],
           ["매칭 history를 최근 50개 / 그 이전으로 나눔", "+매칭", "+0.02", "+0.02"],
           ["매칭에 전체 history 사용", "마지막 50개", "−0.24 (45.25)", "−0.27 (45.20)"]],
          [4400, 1400, 2200, 1749]),
    P("**레벨 가중치**: 10/1 랩미팅에서 V1의 저장된 점수로 먼저 확인했다(L1+L2만 28.46%, [1, 0.5, 0.1]이면 validation 29.31% vs 원래 27.06%). 예전 최종(레벨 + 매칭)에서 c3 비율은 0.05 ~ 0.1, 현재 최종(레벨 + 카테고리)에서도 0 ~ 0.25가 골라져 **c3는 사실상 버렸다**. c2 비율은 예전 최종에서 H 주로 0.5·R 주로 1, 현재 최종에서는 H·R 모두 주로 0.75였다. 매칭과 함께 썼을 때도 레벨 가중치는 일부 겹치지만 더 올랐다(표 21)."),
    TABLE("레벨 가중치와 매칭, 예전 최종 단계 (test Top-1, H / R)",
          ["", "레벨 없음", "레벨 있음"],
          [["매칭 없음", "44.78 / 44.86", "45.40 / 45.54"],
           ["매칭 있음", "45.49 / 45.47", "45.71 / 45.84"]],
          [3000, 3374, 3375]),
    H3("2.3.8 H와 R, seed 안정성, 함께 학습"),
    B("**H vs R**: 예전 최종에서는 차이가 +0.14%p(표준오차 수준)였는데, 현재 최종에서는 R이 +0.37%p 높고 seed 3개 모두 R이 높았다(카테고리 위 SID 몫도 R +0.75 vs H +0.40). 다만 RQ-VAE·SID는 seed 하나로 만들어 SID 자체의 편차는 재지 않았다. R은 Q2를 59개만 쓰고 충돌률이 높다는 점(2.3.2절)도 있어, 아직 결정하지 않았다."),
    B("**seed 안정성**: 현재 최종의 seed 간 범위는 H 0.06·R 0.24%p다(예전 최종 H 0.16·R 0.35%p). seed마다 달라진 가중치는 주로 a3·μ·τ다."),
    B("**함께 학습 vs 나중에 더하기**: 인기·나이를 학습 안에 넣으면 H 42.92·R 43.07%로, 나중에 더한 44.21·44.23%보다 낮았다(seed 42, 24시간 창). train 정답은 대부분 이미 본 기사라 SID로 외워 맞히고 인기를 덜 쓰지만, test 정답은 98%가 새 기사이기 때문으로 본다."),
    H3("2.3.9 MIND 예비 결과 (RQ6)"),
    P("MIND 적용은 팀원 민교가 EB-NeRD와 같은 순서(H·R부터)로 다시 진행 중이다. 11/26 랩미팅에서 보고된 예비 결과(Top-1)는 무작위 20.00%, 인기만 27.54%, 나이만 23.04%, Transformer 32.11%, +인기 32.80%, +인기 +나이 33.23%로, **Transformer 위에 인기·최신성이 보태는 방향은 같지만 EB-NeRD보다 인기의 힘이 훨씬 약하다**. 이 숫자는 이번 EB-NeRD 최종 설정(12시간 창, 매칭, 레벨) 이전의 것이다. SID 품질도 10/8에 같은 방식으로 확인했다. MIND에서 같은 NRMS의 기사 입력을 SID로 바꾸면 Top-1이 38.9 → 38.1%(97.9% 유지, EB-NeRD 96.5%)였고, SID 앞자리를 더 공유할수록 코사인이 0.779(무작위) → 0.790(c1) → 0.845(c1, c2) → 0.920(전체)으로 올라 EB-NeRD와 같은 방향이었다."),
    H3("2.3.10 오류 및 한계"),
    B("**생성형 학습의 실패**: TIGER 방식의 생성 학습은 새 기사가 대부분인 test에서 무작위 수준이었다. 본 연구의 후보 고르기 방식은 노출 후보가 주어지는 평가에 맞춘 것이라, 전체 기사에서 찾는 검색형 추천의 성능은 재지 않았다."),
    B("**사건 정보(c2)의 효과는 아직 확인되지 않았다**: 사건을 점수에 직접 더한 두 방식(사건인기, 사건 매칭) 모두 효과가 거의 없었고, Transformer의 c2는 사용자의 사건보다 train에서 정답이 많던 사건을 따른다. 사건은 본문 중심 개체로 묶고 SID는 제목 + 부제목으로 만들어 두 정보원이 다른 것이 사건 신호가 약한 이유와 관련 있을 수 있다(가설, 검증하지 않음)."),
    B("**SID 몫의 크기**: SID 없는 카테고리 기준선 위에서 SID가 보탠 몫은 +0.40·+0.75%p로 작다. 12/1에 보고한 +1.8 ~ 1.9%p는 카테고리 정보가 섞인 값이었다."),
    B("**c3는 거의 쓰이지 않았고**, R은 Q2의 절반 이상이 쓰이지 않았다. C2 고정 모델에서도 c3 점수가 Train에서 흔했던 번호 쪽으로 쏠려, 드문 번호가 정답인 행(test의 25%)은 무작위보다 낮았다. 정답 번호를 맞히는 보조 로스로는 풀리지 않았다(2.3.4절 ④ ~ ⑥). c3 비중을 줄이거나 c3를 뺀 SID로 처음부터 다시 학습해 보는 것이 남은 실험이다."),
    B("**측정하지 못한 것**: 기사 2개 이상인 Train 사건(324개) 안의 c2 일치성, 개체 처리 조건(A · B · C)이 최종 추천 성능에 주는 영향, 사건 안 클릭 집중도와 사건인기·기사 인기의 상관은 재지 않았다. 사건에는 정답 라벨이 없어 사건 품질은 그래프 지표와 사례로만 판단했다."),
    B("**자원·환경 제약**: 데이터와 결과가 AWS 서버에만 있어, 결과 숫자는 서버에서 만든 요약 파일과 보고 문서에서 옮겼다. RQ-VAE는 seed 42 모델 하나로 H·R을 비교했다(Transformer만 3 seed)."),
)

# ---------------- 2.4
S24 = flat(
    H3("2.4.1 연구 질문에 대한 현재까지의 답 (12/17 기준)"),
    P("실험은 12월에도 계속되고 있어(랩미팅 12/17까지), 아래는 최종 결론이 아니라 현재까지 확인한 결과다. 마지막 랩미팅(12/17)에서는 하드 네거티브 결과와 다음 아이디어(M3 · M4)를 발표했고, 따로 받은 피드백은 없었다."),
    B("**RQ1**: 카테고리·사건·남은 차이 구조의 SID를 13,160개 기사에 중복 없이 붙였고, 실험 H는 예전 SID보다 재구성 손실이 낮고 코드 사용이 비슷했다. SID 앞자리를 더 공유할수록 본문·임베딩 유사도가 단계적으로 높았고, NRMS 입력을 SID로 바꿔도 원본 성능의 96.5%가 남았다. 다만 c3는 추천에서 거의 쓰이지 않았다. C2를 사건 묶음으로 고정한 SID에서는 (c1, c2, c3) 겹침이 62.7%로 늘었는데도 단독 성능이 28.87%로 가장 높았다. 그 모델도 c3 점수에서는 Train에 흔했던 번호 쪽으로 쏠렸다."),
    B("**RQ2**: 세 방식 중 Wikidata 전역 매핑이 edge +40 · singleton −42로 연결 수는 가장 많았지만, 증가분 일부가 잘못된 전역 QID(Denmark, FCK, BBC 등)와 경계 유사도의 IDF 변화에서 나왔고, 기사별 GPT 연결은 파편화로 edge를 잃었다. 의미 오류 위험·표현 일관성·재현성을 기준으로 현재는 v2를 주조건으로 두었다. C2 고정 뒤 개체가 없는 기사를 LLM으로 채운 실험(12/11)에서는 같은 사건이 된 기사가 208개 늘었지만 test는 −0.61%p였고, C2 개수를 바꾼 실험과 함께 보면 일관된 효과가 없었다."),
    B("**RQ3**: 예전 최종에서는 차이가 표준오차 수준(+0.14%p)이었다. R은 Q2를 59개만 쓰고 충돌률이 높다. 현재 최종(카테고리)에서는 R이 +0.37%p 높고 seed 3개 모두 R이 높았지만, SID는 seed 하나라 아직 결정하지 않았다."),
    B("**RQ4**: SID Transformer 단독(27.5 ~ 27.7%)은 NRMS(제목 25.1%, 제목+부제목 26.4%)와 같은 설정의 공개 TIGER(20.2 ~ 20.6%)보다 높지만, 본문과 카테고리까지 읽는 NAML(29.3%)보다 1.6%p 낮다. C2 고정 SID로는 28.87%가 되어, 같은 후보에서 NAML(29.37%)과의 차이가 0.50%p로 줄었다. history를 5개로 줄여도 순서는 같았고, RQ-VAE부터 공개 TIGER를 쓰면 20.27%였다. 결합한 상태에서의 비교는 아직 하지 않았다."),
    B("**RQ5**: 인기·나이만 43.9%인 데이터에서 SID 점수는 +0.9%p를 보탰다(NRMS +0.13%p). 그러나 사용자 카테고리 비율이 SID 없이 +1.6%p를 보태고, 그 위에서 SID 몫은 +0.40·+0.75%p로 작지만 일관되게 양수였다. 사건 정보를 직접 더하는 방식은 효과가 거의 없었다. 인기 창은 12시간이 맞았다."),
    B("**RQ6**: 예비 결과에서는 같은 방향이지만, 같은 설정으로 다시 돌리는 중이다."),
    H3("2.4.2 현재까지의 기여"),
    B("뉴스의 카테고리·사건 구조를 SID 자리에 직접 넣는 전처리·사건 정의·새 기사 c2 상속 절차를 미래 정보 없이 구현했다."),
    B("인기·최신성이 매우 강한 데이터에서 **SID가 보태는 몫을 따로 떼어 재는 실험 틀**(재학습 없는 결합, validation으로만 고르기, H·R × seed 3개)을 만들었다."),
    B("효과를 나눠 재는 진단으로, 매칭의 효과가 사건이 아니라 카테고리에서 왔고 Transformer의 c2가 사용자의 사건보다 train 인기 사건을 따른다는 것을 밝혀 SID 몫을 과대평가하지 않게 했다."),
    H3("2.4.3 향후 계획"),
    B("**개체 추출 방향 결정 (12/11 정리)**: LLM으로 일부 기사만 채운 방식은 낮았으므로(−0.61%p), ① 덴마크어 공개 NER 모델(DaCy)로 전체 기사 13,160개의 개체를 다시 뽑기, ② LLM에 NorNE 지침의 개체 정의를 넣어 전체 기사를 다시 뽑기, ③ 원래 NER 개체를 유지하고 다음 단계로 가기 중 하나를 정한다. 다만 K 고정 실험에서 개체 버전에 따른 차이가 일관되지 않아, 개체 품질만으로 성능이 크게 오를 가능성은 낮아 보인다. 셋 중 어느 쪽으로 갈지는 아직 정하지 않았다."),
    B("**c3 쏠림 다루기**: c3 비중을 줄이거나 c3를 뺀 SID로 처음부터 학습해, 진단에서 본 개선(재학습 없이 +0.50 ~ +1.60%p)이 validation으로 고른 설정에서도 남는지 본다. 하드 네거티브 순위 로스와 정답 기사 새로움 진단의 결과를 정리한다."),
    B("**12/17 발표한 다음 아이디어**: 하드 네거티브를 ‘정답과 SID가 닮은 오답’이 아니라 ‘모델 점수가 높은 오답’으로 본다. **M3**는 보조 로스에 정답 번호의 Train 정답 횟수로 가중치 w = 1 / (횟수)^α를 곱해, 흔한 번호일수록 보조 로스를 약하게 한다(행마다 하나 또는 c1 · c2 · c3 단계마다 따로). **M4**는 학습 행마다 점수가 가장 높은 오답과 정답의 간격 g가 기준 m보다 작으면 벌점 μ · (m − g)를 더한다. 둘 다 아직 돌리지 않았다."),
    B("C2 고정 SID에 인기 · 나이 · 카테고리를 결합하고, 정답 기사가 Train 사건에 붙은 경우 · 새 사건 · 개체 없음일 때 Top-1을 나눠 본다."),
    B("NAML · NRMS에도 인기 · 나이 · 카테고리를 같은 방식으로 결합해, 결합한 상태에서 Ours와의 차이가 줄어드는지 본다."),
    B("**12/3 지도교수 제안: SURGE식 임베딩 학습**: SURGE[7]처럼 학습 중에 비슷한 사건끼리 나뉘도록 기사 임베딩을 학습한다. 현재는 E5 임베딩을 고정하고 사건을 전처리에서만 정한다."),
    B("MIND에서 H·R부터 같은 순서로 재현을 마치고, 두 데이터셋을 같은 표로 비교한다."),
    B("H와 R 중 하나를 성능 외 기준(Train 사건 안 c2 일치성 등)으로 정하고, c3를 뺀 SID로 다시 학습해 본다."),
    B("지도교수가 후속 과제로 제안한 것: 학습 중 사건이 바뀌는 동적 클러스터(11/5), 억지로 붙인 사건을 E′로 구분(11/19), 기사 임베딩 미세조정(8/19), c1·c2의 tag prediction 손실(8/12)."),
    B("본인 저장소의 코드를 팀 저장소(여민)로 통합하고 재현 가이드를 정리한다."),
    B("실험을 이어 가며 결과를 정리하고, 논문화 여부와 시기는 결과가 나온 뒤 지도교수와 논의한다."),
)

# ---------------- 2.5
REFS = [
    "[1] S. Rajput et al., “Recommender Systems with Generative Retrieval,” in Proc. NeurIPS, 2023.",
    "[2] D. Lee, C. Kim, S. Kim, M. Cho, and W.-S. Han, “Autoregressive Image Generation using Residual Quantization,” in Proc. CVPR, 2022.",
    "[3] J. Kruse et al., “EB-NeRD: A Large-Scale Dataset for News Recommendation,” in Proc. RecSys Challenge Workshop (RecSys ’24), 2024.",
    "[4] F. Wu et al., “MIND: A Large-scale Dataset for News Recommendation,” in Proc. ACL, 2020.",
    "[5] C. Wu, F. Wu, S. Ge, T. Qi, Y. Huang, and X. Xie, “Neural News Recommendation with Multi-Head Self-Attention,” in Proc. EMNLP-IJCNLP, 2019.",
    "[6] L. Wang et al., “Multilingual E5 Text Embeddings: A Technical Report,” arXiv:2402.05672, 2024.",
    "[7] J. Chang et al., “Sequential Recommendation with Graph Neural Networks,” in Proc. SIGIR, 2021.",
    "[8] E. Botta, “RQ-VAE-Recommender,” GitHub repository (commit 957d32b). [Online]. Available: https://github.com/EdoardoBotta/RQ-VAE-Recommender",
    "[9] A. Argyriou, M. González-Fierro, and L. Zhang, “Microsoft Recommenders: Best Practices for Production-Ready Recommendation Systems,” in Companion Proc. Web Conf., 2020.",
    "[10] E. Grave, P. Bojanowski, P. Gupta, A. Joulin, and T. Mikolov, “Learning Word Vectors for 157 Languages,” in Proc. LREC, 2018.",
    "[11] C. Wu, F. Wu, M. An, J. Huang, Y. Huang, and X. Xie, “Neural News Recommendation with Attentive Multi-View Learning,” in Proc. IJCAI, 2019.",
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
    1: ("완료", ["**[학기 전 7 ~ 8월]** 원본 검사 함수, 전처리(유효 기사, Train 기사, 카테고리, E5 임베딩, 개체 정규화 v1·v2, IDF, Train·Validation 사건, Entity Linking 3조건 비교 → 8/24 v2 주조건 고정, running history). 랩미팅 7/30 · 8/12 · 8/19 · 8/26",
                 "9/1 RQ-VAE 모듈 통합, 9/3 Q2 KMeans 사건 초기화, 9/7 Transformer 후보 전달, 9/10 RQ-VAE 설정 탐색(uniqueness 손실) 보고, 9/17 후보 구성 규칙 지도, 9/24 1pos4neg 구성 구현·통계 보고(행 생성 99.88%)",
                 "산출물: 원본 검사 결과, 전처리 parquet, RQ-VAE 입력 폴더, RQ-VAE 탐색 결과"]),
    2: ("완료", ["10/1: Transformer 6단계 그리드 탐색으로 V1 설정 확정(validation Top-1 27.06%), 레벨 가중치 첫 확인(29.31%), 점수 방식 교체(P2) 시도 → 실패",
                 "10/8: SID 의미 품질 평가 — 정성(그룹 75개 직접 판정), 정량(TF-IDF·임베딩 코사인·KNN), NRMS 입력 E5 → SID 교체(96.5% 유지)",
                 "산출물: 랩미팅 발표자료 2건, 그리드 결과표, SID 품질 평가표"]),
    3: ("완료", ["10월 중하순 중간고사 기간에는 랩미팅을 쉬었다.",
                 "11/5: RQ-VAE 설정 탐색·선택 기준(UNI: 충돌 31.56 → 24.39%)과 Transformer 선택 기준, SID 품질 평가를 정리해 보고. 고정 클러스터·Train c2 방식 결정. 11/12: MIND 분할·시간 창 지도",
                 "산출물: RQ-VAE · Transformer 선택 근거 자료"]),
    4: ("계획변경", ["11/17 전처리 수정(inview) + RQ-VAE 재학습(ver2) 3 seed 비교, 11/18 코드 검토·수정요청서 v2, 11/19 파이프라인 총정리 보고 · H/R 실험 결정, 11/19~25 SURGE 검토와 아이디어 1·2, 11/23 v2 재실험(V1·H·R × seed 3)·TIGER·함께 학습, 11/26 랩미팅 → 과제 ①~④, 11/26~30 인기도 창·매칭·NRMS·레벨 가중치, 12/1 실험 방법 정리, 12/2~3 매칭 효과 나누기 · c2 진단 · 카테고리 비율 최종 · SID 없는 기준선, 12/3 랩미팅 → TODO(NRMS 제목+부제목, NAML), 12/4 NAML 입력 결정, 12/5 ~ 12/7 새 C2 구조 확정 · 전처리 1단계 코드, 12/7 NAML · NRMS 결과 비교, 히스토리 5 실험 시작, 12/8 ~ 12/10 C2 고정 실행 · 튜닝 · 같은 행 비교(28.87%, NAML과 0.50%) · 새 기사 진단, 12/10 랩미팅 → TODO1(LLM 개체 보강), TODO2(RQ-VAE부터 TIGER), 12/10 TODO2 결과 20.27%, 히스토리 5 결과, 12/10 ~ 12/11 LLM 개체 채우기(28.26%), 12/12 ~ 12/14 C2 개수 고정 실험(K = 3 · 5 · 7 · 9), 12/14 Transformer SID 번호 진단, 12/14 ~ 12/15 정답 SID 번호 보조 로스(소프트 타깃), 12/16 하드 네거티브 방향, 12/17 랩미팅(하드 네거티브 결과, 다음 아이디어 M3 · M4 발표, 피드백 없음). MIND는 진행 중.",
                     "산출물: 결과 문서·덱(29장), 본 보고서"]),
}
for r, (state, lines) in acts.items():
    put_cell(wk.cell(r, 2), lines, size=8.0)
    tick(wk.cell(r, 3), state)

coop = T[6]
set_widths(coop, [2600, CONTENT_DXA - 2600])
tick(coop.cell(0, 1), "주 1회")
for p in coop.cell(0, 1).paragraphs:
    for r in p.runs:
        r.text = re.sub(r"기타: \(\s*\)", "기타: ( 매주 목요일 오후 3시 랩미팅 )", r.text)
tick(coop.cell(1, 1), "대면")
tick(coop.cell(1, 1), "이메일·메신저")
put_cell(coop.cell(2, 1), ["학기 중 총 ( 12 )회 수행   [ 정기 랩미팅: 매주 목요일 오후 3시, 중간고사 기간 제외 (9/10 · 9/17 · 9/24 · 10/1 · 10/8 · 11/5 · 11/12 · 11/19 · 11/26 · 12/3 · 12/10 · 12/17)  /  서면·메신저 피드백: 수시 ]", "학기 전 랩미팅: 7/30 · 8/12 · 8/19 · 8/26 (4회)"])
put_cell(coop.cell(3, 1), [
    "• 9/10: uniqueness 손실이 닮은 기사를 억지로 떼어 정확도를 낮출 수 있음 → 충돌·복원·사건 일관성을 함께 보고 RQ-VAE 설정 선택(2.2.4절). TIGER식 생성 추론 대신 후보마다 점수 매겨 평가 → 후보 고르기 학습·평가(2.2.6절)",
    "• 9/17: 정답과 SID 같은 오답 제외, 오답끼리 SID 중복 금지, 노출 목록에서 4개, test도 같게 → 1pos4neg 규칙(2.2.5절)",
    "• 10/1: AUC가 0.5 근처면 SID 매핑부터 확인 → 10/8 SID 정성·정량 평가, NRMS 입력 교체 실험(2.3.2절)",
    "• 11/5: Train c2는 잔차 기준 최근접 유지, 새 기사는 새 사건 없이 가장 가까운 Train 사건에(고정 클러스터), 동적 클러스터는 후속 → SID 생성(2.2.4절)",
    "• 11/18 · 11/23: 개체는 article_entities에서, 사건 갱신 정책 B → SID 생성에 반영",
    "• 11/19: h 평균 / r1 평균 둘 다 실험, SURGE에서 도입할 요소 찾기 → 실험 H·R, 아이디어 1·2",
    "• 11/26: 인기·나이가 개인화인가 → 인기·나이만(④) 분리 보고, TIGER 하이퍼파라미터 맞추기(②), 오리지널 NRMS 비교(①), 아이디어 1 구현(③) → 2.3절에서 모두 수행",
    "• 12/3: 우리의 객관적 위치 파악을 위해 NRMS 제목+부제목, NAML 공개 코드 실행 → 12/7 실행 완료(2.3.3절). 방법론 제안: SURGE식 임베딩 학습 → 2.4.3절, SID 번호 자체를 최적화하는 순위 목적함수 → 12/14 ~ 12/16 보조 로스 실험(2.3.4절)",
    "• 12/4 · 12/5 · 12/7 (문서 · 메신저): NAML 입력은 제목 칸 = 제목+부제목, 본문 칸 = 본문 → 2.2.8절. 사건 클러스터링 기반 새 C2 구조 제안(12/5)과 답변 · 구조 확정(12/7, Transformer는 변경 없이) → 2.4.3절. 새 C2는 히스토리 50에서 먼저, 히스토리 5는 기존 방식으로 모든 모델 같은 lr · dropout → 진행 중",
    "• 12/10: 개체가 없는 기사가 많다 → LLM으로 개체 보강(TODO1, C2 고정 튜닝 전 설정에서, 유사도 0.1 실험은 나중에). TIGER는 RQ-VAE까지 공개 구현으로, 설정은 우리 것으로(TODO2) → 2.4.3절",
])

# ================================================================== 4. 산출물 · 기대성과
outs = T[7]
put_cell(outs.cell(1, 3), ["본 보고서 2장 본문 (총 [확인 필요]쪽, 표 21개, 그림 7개)"])
put_cell(outs.cell(2, 3), ["[부록 1] 학기 중 랩미팅 발표 12회(9/10 ~ 12/17)와 최종 결과 덱"])
put_cell(outs.cell(3, 3), ["미해당 — 실험 진행 중이라 이번 학기에는 작성하지 않음 (별첨 8번)"])
put_cell(outs.cell(4, 3), ["[부록 3] GitHub 저장소, 재현 명령, 데이터 명세"])
put_cell(outs.cell(5, 3), ["[부록 4] seed별 결과표, 고른 가중치, 결과 문서 목록 (계획서 미선택, 추가 제출)"])
put_cell(outs.cell(6, 3), ["[부록 5] 날짜별 수행 기록 (계획서 미선택, 추가 제출)"])
put_cell(outs.cell(7, 3), ["미해당"])

goal = T[8]
set_widths(goal, [2300, CONTENT_DXA - 2300])
put_cell(goal.cell(0, 1), [
    "• ① Category-Event-Article SID 구현: **EB-NeRD 달성**(H·R 두 방식, 13,160개 기사, SID 중복 0). MIND는 진행 중 → 일부 달성",
    "• ② Validation 사건 안 c2 일치성 100%와 SID 무결성: **달성**. 새 기사는 붙은 Train 사건의 c2를 그대로 물려받아 설계상 같은 사건이면 같은 c2이고, (c1, c2, c3, c4) 중복 0을 확인했다. 단 기사 2개 이상인 Train 사건 안 c2 일치성은 측정하지 못했다",
    "• ③ 3-seed 결과와 NDCG 비교: **달성**. RQ-VAE 설정 탐색으로 UNI 선택, ver1·ver2 3 seed 비교, Transformer와 결합 조합 3 seed, nDCG@5·AUC·MRR·Top-1 보고",
    "• (12/1 기준, 실험 진행 중) ④ MIND 일반화·오류·한계를 포함한 보고서와 재현 코드: 보고서·코드 **달성**, MIND는 예비 결과만 포함 → 일부 달성",
])
put_cell(goal.cell(1, 1), [
    "• MIND 재현을 마치고 EB-NeRD와 같은 표로 정리한다. 논문화 여부와 시기는 결과가 나온 뒤 지도교수와 논의한다.",
    "• H·R 결정, c3를 뺀 SID 재학습, Train 사건 c2 일치성 측정을 학위 연구의 예비 연구로 이어 간다.",
    "• 팀 저장소로 코드를 통합하고, 라이선스 범위에서 코드·설정·재현 가이드를 공개한다.",
])

# 서명란 (학생 이름만)
put_cell(T[11].cell(0, 1), [pv("name")], color=BODY)

# ================================================================== 부록
idx = T[13]
appx = {
    1: ("제출", "학기 중 랩미팅 발표 12회(9/10 ~ 12/17), 최종 결과 덱, 파이프라인 덱 9장"),
    2: ("미해당", "실험 진행 중이라 이번 학기에는 미작성"),
    3: ("제출", "github.com/minji1217/SID_Project (브랜치 claude/preprocess-fixed-cluster), 재현 명령, 데이터 명세"),
    4: ("제출", "seed별 test Top-1, 최종 조합에서 고른 가중치, 결과 문서 목록"),
    5: ("제출", "날짜별 수행 기록과 지도 내용"),
    6: ("미해당", "—"),
}
for r, (state, text) in appx.items():
    put_cell(idx.cell(r, 2), ["☒ 제출", "☐ 미해당"] if state == "제출" else ["☐ 제출", "☒ 미해당"], size=8.0)
    put_cell(idx.cell(r, 3), [text])
    put_cell(idx.cell(r, 4), ["p. [확인 필요]" if state == "제출" else "—"])


def fill_box(tbl, blocks_fn):
    """부록 상자 두 번째 칸을 비우고 블록을 채운다."""
    cell = tbl.cell(1, 0)
    for p in cell.paragraphs[1:]:
        remove(p._p)
    first = cell.paragraphs[0]
    for r in list(first.runs):
        remove(r._r)
    blocks = blocks_fn()
    anchor_p = first._p
    for b in blocks:
        el = b._tbl if hasattr(b, "_tbl") else b._p
        anchor_p.addprevious(el)
    # 셀은 문단으로 끝나야 하므로 마지막 빈 문단(first)은 남긴다.
    fmt(first, after=0, line=1.0)


def appx1():
    return flat(
        B("**최종 발표 일시 및 형태**: 2026. 12. 17.(목) 오후 3시 연구실 랩세미나에서 최종 발표를 했다(지도교수 · 팀 대상, 발표자료 「에이전트팀 SID 프로젝트 진행상황 공유」 5장, 별도 피드백 없음). 학기 중에는 매주 목요일 오후 3시 랩미팅에서 진행 상황을 발표했다. 주요 발표: 2026. 9. 24.(1pos4neg 후보 구성), 10. 1.(Transformer 그리드 탐색·레벨 가중치), 10. 8.(SID 의미 품질 평가), 11. 5.(RQ-VAE · Transformer 설정 선택 근거), 11. 19.(파이프라인 총정리), 11. 26.(v2 재실험 결과 → 과제 ①~④), 12. 3.(최종 결과, 매칭 효과 나누기와 카테고리 비율 → TODO), 12. 10.(C2 고정 결과와 같은 행 비교 → TODO1 · TODO2), 12. 17.(최종 발표: 하드 네거티브 결과와 다음 아이디어 M3 · M4). 12/3까지의 결과는 최종 결과 덱(29장)으로, 학기 전체는 학기말 정리 덱(15장)으로 정리했다."),
        B("**발표자료**: 12/17 랩세미나 발표자료(5장), 학기말 정리 덱(15장), 최종 결과 덱(지난 미팅 이후 실험 일곱 단계, 29장), 파이프라인 전체 흐름 덱(9장), SURGE 논문 전체 흐름 덱. 모두 랏코 디자인으로 작성했다."),
        figure("appx_deck", "최종 결과 덱의 주요 장 (실험 흐름 · 요약 · 인기도 창 · 가중치 고르기 · 레벨 가중치 · 정리)"),
    )


def appx3():
    return flat(
        B("**저장소**: https://github.com/minji1217/SID_Project, 작업 브랜치 claude/preprocess-fixed-cluster (main에는 올리지 않음). 공개 범위: [확인 필요] / 모델 코드는 팀원 저장소(baekyeomin/SID_Project)."),
        B("**데이터**: 원본·중간 산출물·체크포인트는 Git에 넣지 않고 연구실 AWS 서버에만 둔다(개인정보·용량)."),
        TABLE("저장소 구조와 재현 명령",
              ["위치", "내용"],
              [["src/", "원본 검사, 전처리, 시퀀스·1pos4neg, RQ-VAE 입력 내보내기. 진입점: python -m src.main preprocess / post-rqvae"],
               ["RQVAE/", "RQ-VAE 학습·SID 생성 코드(팀원 코드 사본). python train_rqvae.py <설정.gin>"],
               ["experiments/v2_yeomin_rerun/", "v2 재실험 스크립트 0 ~ 9 (RQ-VAE → SID → 후보 → Transformer → 결합 · TIGER · NRMS)"],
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
               ["공개 TIGER 원본 (TODO2)", "20.43 · 19.95 · 20.41", "—"]],
              [3600, 3075, 3074], gray_rows=(12, 13, 14)),
        B("C2 고정 · TODO2 줄은 H · R과 다른 SID라 편의상 H 칸에 적었다."),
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
        ["7/30", "랩미팅: MIND·EB-NeRD 설계 지도 (발행 시각, 살아 있는 클러스터 72시간, c2 최근접 양자화, 평가 지표 NDCG · AUC · MAP)"],
        ["8월 초", "원본 데이터 검사 함수 (기사·history·behavior, 참조 무결성)"],
        ["8/12 · 8/19 · 8/26", "랩미팅: 정답 여러 개 행 살리기, 사건 평균 h vs r1 질문, c1 카테고리 벡터 학습, 후보 0/1 평가 설계 논의"],
        ["8월", "전처리: Train 기사, 카테고리, E5 임베딩, 개체 정규화 v1·v2, IDF·흔한 개체, Train 사건, Validation 사건, 시퀀스"],
        ["8/16 ~ 8/24", "개체 정규화 v2 확정, Wikidata 후보 수집 · GPT 기사별 연결, strict 전역 매핑 비교 → 8/24 팀 공유 문서로 v2 주조건 고정, 사건 파라미터 sweep"],
        ["9월 초", "RQ-VAE 모듈 통합, Q2 KMeans 사건 초기화, Transformer 후보 전달"],
        ["9/10 · 9/17", "랩미팅: RQ-VAE 설정 탐색(uniqueness 손실) 보고 → 후보 점수 방식 평가, 1pos4neg 오답 규칙 지도"],
        ["9/24", "랩미팅: 1pos4neg 후보 구성 구현과 데이터 통계 보고 (train 정답 기준 99.88% 행 생성)"],
        ["10/1", "랩미팅: Transformer 6단계 그리드 탐색(V1 설정 확정), 레벨 가중치 첫 확인, 점수 방식 교체(P2) 시도 → SID 품질부터 확인하라는 지도"],
        ["10/8", "랩미팅: SID 의미 품질 평가(정성 · TF-IDF · 임베딩 코사인 · KNN · NRMS 입력 교체)"],
        ["11/5 · 11/12", "랩미팅: RQ-VAE · Transformer 설정 선택 근거와 SID 품질 평가 보고, 고정 클러스터 결정 / MIND 분할 지도"],
        ["11/17", "전처리 수정(inview), RQ-VAE UNI 재학습, ver1 vs ver2 비교 (3 seed)"],
        ["11/18", "여민 코드 검토, 수정요청서 v2, 팀미팅(개체 출처 결정), 파이프라인 덱·설명 그림"],
        ["11/19", "랩미팅: 파이프라인 총정리 보고, H/R 둘 다 실험·SURGE 도입 요소 찾기 지도"],
        ["11/19 ~ 25", "SURGE 논문 해설·예시·우리 연구 적용 아이디어 (사건인기 · 매칭)"],
        ["11/23", "갱신 정책 B 결정, 실험 R 추가, v2 재실험(V1·H·R × seed 3), test 진단, 함께 학습, 공개 TIGER"],
        ["11/26", "랩미팅 보고 → 과제 ①~④"],
        ["11/26 ~ 27", "인기도 창 12시간, 사건인기·매칭, TIGER 우리 설정, 매칭 넓히기, 개선 시도, NRMS 그리드, 레벨 가중치"],
        ["11/27 ~ 30", "최종 결과 정리, 최종 덱 29장, MIND 재현 가이드·코드 통합 안내"],
        ["12/1", "실험 방법 상세 정리, 본 보고서 초안, 매칭 전체 history 재실행(12시간 창 · seed 3개)"],
        ["12/2 ~ 12/3", "SID 외우기 · c2와 매칭 상관 진단, 매칭 효과를 사건 몫 · 카테고리 몫으로 나누기, 카테고리 비율 최종, SID 없는 기준선"],
        ["12/3", "랩미팅: 최종 결과 보고 → TODO(NRMS 제목+부제목, NAML 공개 코드), 방법론 제안(SURGE식 임베딩 학습)"],
        ["12/4", "NAML 입력 결정(제목 칸 = 제목+부제목, 본문 칸 = 본문), NRMS · NAML 설정 고정 옵션, Loss 계산 방식 정리, 랩미팅 미발표 진단 정리"],
        ["12/5", "사건 클러스터링 기반 C2 제안 설명 (지도교수 제안)"],
        ["12/7", "NAML · NRMS(제목+부제목) 결과 비교, 히스토리 5 실험 시작, 새 C2 구조 확정과 전처리 1단계 코드, 데이터 규모 집계"],
        ["12/8", "C2 고정 전처리 · 새 기사 배정 · RQ-VAE(C3만) · 후보 · Transformer 실행, α 0.5 · γ 1 선택 → test 28.87%"],
        ["12/8 ~ 12/9", "튜닝: C2 설정 9개(약 10시간 40분), Transformer lr × dropout 12개 → 28.83%"],
        ["12/10", "같은 C2 고정 후보에서 NAML · NRMS · TIGER seed 3개, 새 기사 진단, 연구일지 정리. 랩미팅 → TODO1(LLM 개체 보강) · TODO2(RQ-VAE부터 공개 TIGER, 당일 RQ-VAE · SID · 후보 완료)"],
        ["12/10 (저녁)", "TODO2 공개 TIGER(RQ-VAE부터) seed 3개 → test 20.27%. 히스토리 5 결과 정리(모든 모델 0.7 ~ 2.4%p 하락). TODO1 LLM 개체 채우기 품질 시험(300개)"],
        ["12/11", "LLM 개체 채우기 전체(3,050개) → 전처리부터 다시 → test 28.26%. 재실행 잡음 확인(seed 7, −0.25%p), 실패 원인 진단, 결과 보고서. 원래 NER 점검 스크립트(보류)"],
        ["12/12 ~ 12/13", "카테고리별 C2 개수 고정(K = 3 · 5) × 개체 두 버전 → 방향이 엇갈림, 결과 보고서. 연구일지와 팀 미팅용 총정리"],
        ["12/14", "K = 7 · 9 추가(validation은 K가 클수록 하락). Transformer SID 번호 진단: 드문 c3가 정답이면 Top-1이 무작위보다 낮고, 쏠림은 c3 점수에서 나옴"],
        ["12/14 ~ 12/15", "정답 SID 번호 보조 로스(소프트 타깃) λ 6개 × seed 3개 → λ 0.001 test 28.99%(+0.12%p, 흔들림 안)"],
        ["12/16", "하드 네거티브 방향 소프트 타깃(flip · far) → 차이 0.1%p 안. 하드 네거티브 순위 로스 · 정답 새로움 진단 코드"],
        ["12/17", "랩미팅: 하드 네거티브 결과((c1, c2) 쏠림 포함)와 다음 아이디어 M3(흔한 정답 번호의 보조 로스 약하게) · M4(최고 점수 오답과의 간격 벌점) 발표. 별도 피드백 없음"],
    ]
    return flat(
        B("**기록 매체 및 건수**: Git 커밋 기록(이 저장소 103건), 결과 문서(reports/), 학기 중 랩미팅 발표자료 12건(학기 전 4회 별도)과 연구일지(8월 ~ 12/13)로 남겼다."),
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
# 부록 상자: 제목 줄과 내용 줄을 한 쪽에 (내용 줄 안 나누기)
for ti in (16, 17, 18):
    for p in T[ti].cell(0, 0).paragraphs:
        p.paragraph_format.keep_with_next = True
    no_split(T[ti].rows[0])
    no_split(T[ti].rows[1])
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
     "계획의 지표는 7/30 랩미팅에서 정한 것이다. 행마다 정답이 1개라 MAP = MRR이다. 랩미팅 보고 기준을 Top-1로 맞췄다. 정답이 늘 첫 자리라 동점이 정답으로 세지던 문제를 후보 순서 섞기와 동점 기대값으로 바로잡았다(V1 27.07 → 26.16%)."],
    ["3", "인기·최신성 결합, NRMS 비교",
     "계획에 없음",
     "인기(직전 12시간 클릭)·나이·사건인기·매칭(→ 12/3 카테고리 비율로 바꿈)·레벨 가중치를 재학습 없이 결합, SID 없는 기준선. 오리지널 NRMS 비교, NRMS 제목+부제목 · NAML 비교(12/3 TODO, 12/7 결과) (2.2.7 · 2.2.8절)",
     "11/26 랩미팅 지도교수 과제 ①~④(인기·나이의 개인화 여부 지적 포함). 모델 없이 인기·나이만 43.9%라, SID가 그 위에 보태는 몫을 따로 재야 SID의 효과를 말할 수 있다."],
    ["4", "사건 코드(c2) 학습",
     "사건별 기사 표현을 모아 c2 코드북 학습, 새 사건은 초기 사건 표현에서 최근접 탐색 (11주차)",
     "Train 기사 c2 = 기사별 r1 최근접. Q2는 학습 전 Train 사건 평균으로 KMeans 초기화(h 평균 H / r1 평균 R). 새 기사는 Train 사건에 붙어 그 사건의 c2를 물려받음 (2.2.4절). 12/7에는 C2를 전처리에서 고정하고 RQ-VAE는 C3만 학습하는 새 구조로 확정해 구현 중 (2.4.3절)",
     "10/8에 ‘같은 사건 기사도 c2가 갈릴 수 있다’는 문제가 제기되었고, 11/5 지도교수 결정으로 Train 기사는 잔차 기준 최근접을 유지하고, 새 기사는 새 사건 없이 가장 가까운 Train 사건에 붙이기로 했다(동적 클러스터는 후속). 초기화 공간(h / r1)은 8/12부터 논의되었으나 정해지지 않아 11/19에 둘 다 실험하기로 했고, 예전 최종의 차이는 표준오차 수준이었다(+0.14%p). 이후 진단에서 c2가 사용자의 사건을 잡지 못하는 것으로 나와, 12/5 지도교수가 사건 클러스터링 기반 C2를 제안했다."],
    ["5", "Entity Linking 비교 (6주차)",
     "Normalize v2와 Wikidata strict-only 사건을 비교해 주 실험 조건 선정",
     "계획대로 수행(8월, 학기 전). 기사 문맥을 보는 Wikidata + GPT 조건을 더해 세 조건을 같은 사건 알고리즘으로 비교하고, 8/24에 v2를 주조건으로 고정 (2.3.1절)",
     "Wikidata 검색 1위 자동 선택은 수동 검수에서 53/87(60.9%)만 맞아 문맥 판단 조건을 추가했다. strict는 edge +40이었지만 잘못된 전역 QID 사례가 확인되어 주조건에서 뺐다."],
    ["6", "SID 방식별 단계 비교 (13주차)",
     "기존 TIGER SID, 카테고리만 반영, 사건 추가, Entity 조건별 SID를 단계적으로 비교",
     "V1(예전 전처리) · H · R SID 비교, 공개 TIGER 구현을 같은 SID·같은 하이퍼파라미터로 비교",
     "카테고리만 반영한 SID와 순수 데이터 주도 SID 기준선은 기간 안에 만들지 못했다. 향후 과제로 남긴다."],
    ["7", "MIND 일반화 (14주차)",
     "같은 파이프라인을 MIND에 적용해 방향성 비교",
     "진행 중 (팀원 민교가 H·R부터 같은 순서로 재현). 본문에는 11/26 예비 결과만 수록",
     "EB-NeRD 최종 설정(12시간 창·매칭·레벨)이 11월 말에 정해져, 그 설정으로 다시 돌리고 있다."],
    ["8", "논문 초안 (선택 산출물)",
     "학회용 논문 초안 1부",
     "미작성",
     "실험이 아직 진행 중이라(H·R 미결정, MIND 진행 중) 논문으로 정리할 단계가 아니다. 논문화 여부는 결과가 나온 뒤 지도교수와 논의한다."],
]
cap_blocks = [title, intro, make_table(["#", "항목", "수행계획서", "실제 수행", "바꾼 이유"], CH,
                                        [380, 1450, 2350, 2700, 2869], align_num=False)]
first_el = page_break_par()
sectPr.addprevious(first_el._p)
for b in cap_blocks:
    el = b._tbl if hasattr(b, "_tbl") else b._p
    sectPr.addprevious(el)
tail = new_par()
fmt(tail, after=0)
sectPr.addprevious(tail._p)

d.save(OUT)
print("saved", OUT, "표", counter["표"], "그림", counter["그림"])
