"""C2 고정 구조 튜닝 결과 + 같은 C2 고정 후보(122,524행) 비교 — 랏코 16:9 덱.

원본: reports/EBNERD_History_50_C2Fixed_Tuning_Ours_NRMS_NAML.html (튜닝 보고서, 2026-12-10)
실행: python reports/slides/build_c2fixed_tune_deck.py  →  reports/slides/C2고정_튜닝결과_랏코.pptx
필요: python-pptx, Pillow, Pretendard OTF (~/.fonts/pretendard)
"""
from __future__ import annotations

import sys
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "rakko-slides"))
from charts import SERIES, bullets, dotplot, legend, stat, stepcard, sub, takeaway, vbars  # noqa: E402
from rakko import MARGIN, WARNINGS, Deck, check, hline, rect, table, text  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "C2고정_튜닝결과_랏코.pptx"
TOTAL = 16
FOOT = "EB-NeRD · 히스토리 50 · test Top-1 = seed 42 · 123 · 2026 평균 · 2026-12-10"
CH = {"01": "튜닝 결과", "02": "같은 C2 고정 후보로 비교", "03": "실험 설정", "04": "정리"}
SERIES.update({"before": "brand-blue", "after": "brand-purple", "H": "hairline", "C2": "brand-blue",
               "old": "brand-blue", "new": "brand-cyan", "other": "stone"})

# ── 숫자 ─────────────────────────────────────────────────────
SEEDS = [42, 123, 2026]
# seed → (Validation, test Top-1, AUC, MRR, nDCG@5)
BEFORE = {42: (27.9313, 28.6515, 0.60116, 0.53392, 0.64914), 123: (27.4950, 29.0425, 0.60419, 0.53683, 0.65135),
          2026: (28.3880, 28.9266, 0.60124, 0.53516, 0.65004)}
AFTER = {42: (28.6935, 28.8662, 0.6012, 0.5352, 0.6501), 123: (27.6314, 28.8319, 0.5997, 0.5344, 0.6494),
         2026: (28.4076, 28.7878, 0.6020, 0.5350, 0.6500)}
mcol = lambda dd, k: mean(dd[s][k] for s in SEEDS)
scol = lambda dd, k: stdev(dd[s][k] for s in SEEDS)
BT, BTSD, AT, ATSD = mcol(BEFORE, 1), scol(BEFORE, 1), mcol(AFTER, 1), scol(AFTER, 1)
BV, AV = mcol(BEFORE, 0), mcol(AFTER, 0)
# C2 설정 9개 (Validation Top-1, seed 42): (라벨, 값, 기존 4개인지)
C2ROWS = [("α 0.5\nγ 1 · 128", 27.93, True), ("α 0.5\nγ 0.5 · 128", 27.33, True), ("α 0\nγ 1 · 128", 27.14, False),
          ("α 0.25\nγ 1.5 · 128", 26.97, False), ("α 0.5\nγ 1.5 · 128", 26.80, False), ("α 0.25\nγ 1 · 128", 26.67, False),
          ("α 1\nγ 1 · 128", 26.26, True), ("α 1\nγ 0.5 · 128", 26.05, True), ("α 0.5\nγ 1 · 256", 25.66, False)]
LRS, DOS = ["5e-5", "1e-4", "2e-4"], ["0", "0.1", "0.2", "0.3"]
GRID = {"5e-5": [27.95, 28.52, 28.69, 28.40], "1e-4": [27.80, 28.10, 28.21, 27.99], "2e-4": [27.49, 27.86, 28.12, 27.85]}
# H · R 후보 기존 결과: (이름, seed별 test, 평균, ±, AUC, MRR, nDCG@5, 행 수)
BASE = [("NAML · H 후보", [29.00, 29.88, 29.06], 29.31, 0.49, 0.6047, 0.5384, 0.6525, "122,680"),
        ("NAML · R 후보", [28.44, 29.50, 28.92], 28.95, 0.53, 0.6023, 0.5358, 0.6506, "122,573"),
        ("기존 SID · H 후보", [27.51, 27.81, 27.70], 27.67, 0.15, 0.5845, 0.5233, 0.6409, "122,680"),
        ("기존 SID · R 후보", [27.67, 27.17, 27.69], 27.51, 0.30, 0.5850, 0.5227, 0.6405, "122,573"),
        ("NRMS 제목+부제목 · H", [26.26, 26.00, 26.95], 26.40, 0.49, 0.5728, 0.5129, 0.6330, "122,680"),
        ("NRMS 제목+부제목 · R", [26.34, 26.56, 25.76], 26.22, 0.41, 0.5718, 0.5118, 0.6321, "122,573"),
        ("NRMS 제목 · H", [24.94, 25.30, 24.94], 25.06, 0.21, 0.5611, 0.5024, 0.6249, "122,680"),
        ("NRMS 제목 · R", [24.79, 25.20, 24.22], 24.74, 0.49, 0.5581, 0.4999, 0.6230, "122,573")]
# 같은 C2 고정 후보 (12/10): (이름, H 후보, R 후보, seed → (Val, test, AUC, MRR, nDCG@5))
C2BASE = [("NAML", 29.31, 28.95, {42: (27.96, 29.45, 0.6087, 0.5403, 0.6540), 123: (27.97, 29.73, 0.6072, 0.5413, 0.6547),
                                   2026: (27.89, 28.94, 0.6016, 0.5357, 0.6504)}),
          ("NRMS 제목+부제목", 26.40, 26.22, {42: (25.54, 26.00, 0.5681, 0.5092, 0.6301), 123: (25.87, 26.19, 0.5682, 0.5103, 0.6309),
                                         2026: (25.82, 26.53, 0.5764, 0.5147, 0.6344)}),
          ("NRMS 제목", 25.06, 24.74, {42: (25.56, 24.84, 0.5577, 0.5001, 0.6231), 123: (25.22, 24.24, 0.5534, 0.4957, 0.6198),
                                   2026: (25.42, 25.06, 0.5604, 0.5022, 0.6247)})]
NAML_C2 = C2BASE[0][3]
NM, NSD, NVM = mcol(NAML_C2, 1), scol(NAML_C2, 1), mcol(NAML_C2, 0)
H_OURS, R_OURS = 27.67, 27.51
TIGER = {"H": 20.19, "R": 20.63, "V1": 20.42}
f2 = lambda v: f"{v:.2f}%"

d = Deck(TOTAL, FOOT)

# 1. 표지 ───────────────────────────────────────────────────
s = d.new("오늘 보고: ① C2 고정 구조 튜닝 결과(C2 설정 9개 · Transformer 12개) ② 같은 C2 고정 후보(122,524행)로 "
          "NAML · NRMS · TIGER를 다시 돌린 결과. 숫자는 모두 test Top-1, seed 42 · 123 · 2026 평균.")
text(s, "Deck label", MARGIN, 300, 1400, 32, "EB-NeRD · SID 추천 · 랩미팅", "chapter", "brand-blue-deep")
text(s, "Cover title", MARGIN, 352, 1728, 260, ["C2 고정 구조 튜닝 결과", "같은 행으로 다시 비교"], "cover-title", "ink")
text(s, "Cover subtitle", MARGIN, 664, 1728, 44, "히스토리 50 · test Top-1 · seed 3개 평균 · 설정은 seed 42 Validation으로 고름",
     "body-lg", "steel", one_line=True)
for i, (lab, val) in enumerate([("작성", "정민지"), ("날짜", "2026. 12. 10")]):
    text(s, f"Meta label {i}", MARGIN + i * 220, 880, 600, 26, lab, "footer", "muted")
    text(s, f"Meta value {i}", MARGIN + i * 220, 910, 600, 32, val, "table", "ink", weight=600)

# 2. 목차 ───────────────────────────────────────────────────
s = d.new()
text(s, "Title", MARGIN, 112, 1728, 72, "목차", "title", "ink", anchor="m")
text(s, "Subtitle", MARGIN, 192, 1728, 40, "보고서 ①~⑨ 순서", "subtitle", "steel", anchor="m")
hline(s, "Header rule", MARGIN, 256, 1728)
for i, (no, name, q) in enumerate([("01", CH["01"], "두 설정 · 튜닝 방법 · C2 9개 · Transformer 12개 · 전후 비교 · 다른 모델"),
                                    ("02", CH["02"], "NAML · NRMS를 C2 고정 후보(122,524행)로 다시 학습"),
                                    ("03", CH["03"], "RQ-VAE · 추천 모델 설정"),
                                    ("04", CH["04"], "결론 · 다음 할 일")]):
    y = 310 + i * 150
    text(s, f"Agenda {no} number", 132, y, 110, 70, no, "stat-lg", "brand-blue", size=56, weight=800)
    text(s, f"Agenda {no} name", 252, y + 2, 1400, 40, name, "heading-md", "ink", one_line=True)
    text(s, f"Agenda {no} q", 252, y + 46, 1500, 32, q, "caption", "steel", one_line=True)
d.footer(s)

# 3. 한눈에 ─────────────────────────────────────────────────
s = d.new(f"튜닝 전 {BT:.2f} ± {BTSD:.2f}, 튜닝 후 {AT:.2f} ± {ATSD:.2f}. 같은 C2 고정 후보에서 NAML {NM:.2f} ± {NSD:.2f}. "
          f"Validation 평균은 우리 {BV:.2f} · NAML {NVM:.2f}로 같다.")
d.frame(s, "00", "한눈에", "튜닝해도 그대로, 같은 행에서 NAML과 0.5% 차이", "test Top-1 · seed 42 · 123 · 2026 평균")
cards = [(f2(BT), "우리 · 튜닝 전", f"α 0.5 · γ 1 · C2 128개\nlr 5e-5 · dropout 0 (± {BTSD:.2f})", "brand-blue"),
         (f2(AT), "우리 · 튜닝 후", f"같은 C2 · dropout 0.2\n(± {ATSD:.2f}) → 차이 {AT-BT:+.2f}%", "brand-purple"),
         (f2(NM), "NAML · 같은 122,524행", f"H에서 고른 lr · dropout 그대로\n(± {NSD:.2f})", "ink"),
         (f"{BT-NM:+.2f}%", "우리(튜닝 전) − NAML", f"NAML seed 흔들림(± {NSD:.2f})과\n비슷한 크기", "error")]
for i, (big, lab, note, c) in enumerate(cards):
    stat(s, f"Stat {i}", MARGIN + i * 444, 320, 400, big, lab, note, color=c, size=64)
bullets(s, "Summary", MARGIN, 620, 1728, 230, [
    f"**튜닝:** C2 설정 9개 · Transformer 12개를 골랐지만 test는 {BT:.2f}% → {AT:.2f}%로 거의 같다. seed 흔들림만 ± {BTSD:.2f} → ± {ATSD:.2f}로 줄었다.",
    f"**같은 행 비교:** NAML {NM:.2f}% > 우리 {BT:.2f}% > NRMS. Validation 평균은 우리 · NAML 둘 다 {BV:.2f}%.",
    f"**후보 파일 효과 아님:** H → C2 고정 후보로 바꾸면 우리만 +{BT-H_OURS:.2f}%, NAML {NM-29.31:+.2f}%, NRMS는 조금 내려갔다."], "body")
takeaway(s, "Takeaway", MARGIN, 890, 1728, "남은 차이는 하이퍼파라미터보다 입력 정보(본문 · 하위 카테고리)나 모델 구조 쪽")

# 4. ① 두 설정 ──────────────────────────────────────────────
s = d.new("C2 설정은 튜닝 전후 같다. 달라진 것은 Transformer dropout 하나. "
          "α: 사건 무게 W = Σ(1 + 클릭)^α (사건 안 기사마다 더함). γ: 카테고리별 C2 개수 ∝ (카테고리 무게 합)^γ.")
d.frame(s, "01", CH["01"], "C2는 그대로, 달라진 건 dropout 하나", "① 두 설정 · 둘 다 Validation으로 고름")
table(s, "Settings", MARGIN, 300, [220, 440, 480, 588], 76,
      [["", "C2 설정", "Transformer 설정", "어떻게 정했나"],
       ["**튜닝 전**", "α 0.5 · γ 1 · C2 128개", "lr 5e-5 · dropout 0 (처음 설정 V1)", "C2 4개 중 Validation 1등, Transformer는 그대로"],
       ["**튜닝 후**", "α 0.5 · γ 1 · C2 128개 (그대로)", "**lr 5e-5 · dropout 0.2**", "C2 9개 → Transformer 12개, 각각 Validation 1등"]],
      highlight_rows=(2,), align=["l", "l", "l", "l"])
sub(s, "Alpha gamma head", MARGIN, 580, 1728, "α · γ · C2 개수 뜻", color="ink", size=24)
bullets(s, "Alpha gamma", MARGIN, 628, 1728, 300, [
    "**α** = 사건 무게에 클릭 수를 얼마나 반영할지. W = Σ(1 + 클릭)^α. 0이면 기사 수만 세고, 클수록 클릭 많은 사건이 KMeans 중심을 더 끌어당긴다.",
    "**γ** = 카테고리마다 C2를 몇 개 줄지. C2 개수 ∝ (카테고리 무게 합)^γ. 0이면 모두 같은 개수, 1이면 무게에 비례, 1보다 크면 큰 카테고리에 몰아준다.",
    "**C2 개수** = 모든 카테고리를 합친 C2 코드 수 (128 또는 256)."], "body")

# 5. ② 어떻게 튜닝했나 ─────────────────────────────────────
s = d.new("기존 C2 실험에서 가장 좋았던 값(α 0.5, γ 1)이 후보 범위의 끝이라 범위를 넓혔고, NAML · NRMS처럼 Transformer의 lr · dropout도 튜닝했다.")
d.frame(s, "01", CH["01"], "설정은 모두 seed 42 Validation으로 골랐다", "② 어떻게 튜닝했나 · Test는 고르는 데 쓰지 않음")
steps = [("C2 설정 9개", "α · γ · C2 개수\nTransformer는 튜닝 전 설정"), ("Transformer 12개", "lr 3개 × dropout 4개\n1에서 고른 C2로"),
         ("고른 설정 seed 3개", "42 · 123 · 2026\n고른 설정 하나만"), ("Test 한 번", "고른 설정만\n마지막에 한 번")]
for i, (t_, dsc) in enumerate(steps):
    stepcard(s, f"Step {i}", MARGIN + i * 440, 300, 408, 200, i + 1, t_, dsc.split("\n"))
rect(s, "Rule box", MARGIN, 548, 1728, 300, fill="surface", radius=16)
sub(s, "Rule head", MARGIN + 32, 572, 1600, "공통 규칙 (모든 실험 같음)", size=26)
bullets(s, "Rule", MARGIN + 32, 624, 1664, 220, [
    "설정 후보는 모두 [[seed 42]] 하나로 학습하고 [[Validation Top-1 1등]]을 고른다.",
    "고른 설정 하나만 seed 123 · 2026을 더 돌려 seed 3개 평균을 낸다. 이 덱의 test 값은 모두 이 평균이다.",
    "C2 설정 · 우리 Transformer · NAML · NRMS 그리드 모두 같은 규칙. seed는 모델 학습 seed이고 후보 파일은 그대로."], "body")
text(s, "Rule note", MARGIN, 870, 1728, 60, "C2 설정만 \"1 · 2등 차이가 0.5% 미만이면 seed 3개 평균으로 다시 비교\"를 미리 정했지만, 차이가 0.60%라 쓰이지 않았다.",
     "caption", "steel")

# 6. ③ C2 설정 9개 ──────────────────────────────────────────
s = d.new("설정마다 C2 · RQ-VAE · SID · Transformer를 처음부터 다시 만들었다. Transformer는 튜닝 전 설정(lr 5e-5 · dropout 0). "
          "튜닝 전(첫 실험)은 C2 개수 128로 두고 α {0.5, 1} × γ {0.5, 1} 4개, 튜닝 후는 α 0 · 0.25, γ 1.5, C2 256을 더해 9개.")
d.frame(s, "01", CH["01"], "범위를 넓혀도 α 0.5 · γ 1 · 128개가 1등", "③ C2 설정 9개 · Validation Top-1 (%) · seed 42")
vbars(s, "C2 bars", MARGIN, 330, 1728, 470, [r[0] for r in C2ROWS],
      [("old", [v if old else None for _, v, old in C2ROWS]), ("new", [None if old else v for _, v, old in C2ROWS])],
      28.3, [25, 26, 27, 28], ymin=25, cat_h=76, cat_size=19)
legend(s, "C2 legend", MARGIN + 52, 830, [("old", "튜닝 전 4개 (C2 128 고정)"), ("new", "튜닝 후 추가 5개")])
takeaway(s, "Takeaway", MARGIN, 890, 1728, "α는 0.5, γ는 1, C2 개수는 128이 가장 좋았다 · 2등(α 0.5 · γ 0.5)과 0.60% 차이")

# 7. ④ Transformer 12개 ──────────────────────────────────────
s = d.new("③에서 고른 C2로, NRMS 그리드와 같은 범위(lr 3개 × dropout 0.1 · 0.2 · 0.3)에 dropout 0(튜닝 전 값)을 더했다. "
          "튜닝 전 설정을 다시 돌린 값 27.95%는 처음 결과 27.93%와 거의 같다(재현됨).")
d.frame(s, "01", CH["01"], "dropout을 넣으면 Validation이 올랐다", "④ Transformer 12개 · Validation Top-1 (%) · seed 42")
rows = [["learning rate"] + [f"dropout {x}" for x in DOS]]
cc = {}
for i, lr in enumerate(LRS):
    r = [f"**lr {lr}**"]
    for j, v in enumerate(GRID[lr]):
        lab = f"{v:.2f}%"
        if lr == "5e-5" and j == 2:
            lab = f"**{v:.2f}% · 1등**"
        elif lr == "5e-5" and j == 0:
            lab = f"{v:.2f}% · 튜닝 전"
        r.append(lab)
        cc[(i + 1, j + 1)] = "brand-cyan" if v >= 28.5 else ("brand-blue-200" if v >= 28.0 else None)
    rows.append(r)
table(s, "Grid", MARGIN, 310, [300, 357, 357, 357, 357], 96, rows, align=["l", "c", "c", "c", "c"], cell_colors=cc)
legend(s, "Grid legend", MARGIN, 720, [("brand-cyan", "28.5% 이상"), ("brand-blue-200", "28.0 ~ 28.5%")])
bullets(s, "Grid notes", MARGIN, 770, 1728, 100, ["lr은 작을수록, dropout은 0.2가 가장 좋았다. 1등 = [[lr 5e-5 · dropout 0.2]] (28.69%)."], "body")
takeaway(s, "Takeaway", MARGIN, 890, 1728, "그리드 범위는 NAML · NRMS와 같은 lr 3개 × dropout 3개 + dropout 0")

# 8. ⑤ 튜닝 전 vs 튜닝 후 ───────────────────────────────────
s = d.new("Validation은 seed 42만 크게 올랐다(+0.76%, 다른 seed는 +0.14% · +0.02%). 12개 중 1등을 seed 42로 고르면서 운이 섞인 것으로 보인다(해석).")
d.frame(s, "01", CH["01"], "Validation은 올랐지만 test는 거의 같다", "⑤ 튜닝 전 vs 튜닝 후 · seed 3개 · test Top-1 (%)")
dotplot(s, "Dots", MARGIN, 330, 820, [("튜닝 전", [BEFORE[x][1] for x in SEEDS], "before"),
                                       ("튜닝 후", [AFTER[x][1] for x in SEEDS], "after")],
        28.5, 29.2, [28.6, 28.8, 29.0, 29.2], row_h=130, label_w=160)
text(s, "Dots note", MARGIN, 640, 820, 60, "빈 원 = seed 하나, 채운 원 = 평균", "caption", "steel")
rows = [["seed", "Val 전", "Val 후", "Test 전", "Test 후"]]
for x in SEEDS:
    rows.append([str(x), f2(BEFORE[x][0]), f2(AFTER[x][0]), f2(BEFORE[x][1]), f2(AFTER[x][1])])
rows.append(["**평균**", f"**{BV:.2f}%**", f"**{AV:.2f}%**", f"**{BT:.2f}%**", f"**{AT:.2f}%**"])
rows.append(["± 표준편차", "", "", f"± {BTSD:.2f}", f"± {ATSD:.2f}"])
table(s, "Seeds", MARGIN + 900, 310, [160, 160, 160, 174, 174], 64, rows, highlight_rows=(4,), align=["l", "r", "r", "r", "r"])
takeaway(s, "Takeaway", MARGIN, 890, 1728, f"test 차이 {AT-BT:+.2f}%는 seed 흔들림 안 · 흔들림만 ± {BTSD:.2f} → ± {ATSD:.2f}로 줄었다")

# 9. ⑥ 다른 모델과 비교 (H · R 후보) ─────────────────────────
s = d.new("H 후보 122,680행 · R 후보 122,573행 · C2 고정 후보 122,524행. 후보는 정답 1 + 오답 4의 SID(c1, c2, c3)가 모두 달라야 해서 "
          "SID에 따라 남는 행이 조금 다르다. NAML · NRMS는 SID를 쓰지 않지만 같은 조건으로 비교하려고 H · R 후보로 학습 · 평가했다.")
d.frame(s, "01", CH["01"], "NAML > C2 고정 > 기존 SID > NRMS", "⑥ 다른 모델과 비교 · test · seed 3개 평균 · 후보 파일(행 수)은 조금 다름")
rows = [["모델", "Top-1", "± 표준편차", "AUC", "MRR", "nDCG@5", "test 행"],
        ["**C2 고정 · 튜닝 후**", f"**{AT:.2f}%**", f"± {ATSD:.2f}", f"{mcol(AFTER, 2):.4f}", f"{mcol(AFTER, 3):.4f}", f"{mcol(AFTER, 4):.4f}", "122,524"],
        ["**C2 고정 · 튜닝 전**", f"**{BT:.2f}%**", f"± {BTSD:.2f}", f"{mcol(BEFORE, 2):.4f}", f"{mcol(BEFORE, 3):.4f}", f"{mcol(BEFORE, 4):.4f}", "122,524"]]
for n, sd3, m, sd, auc, mrr, nd, nr in BASE:
    rows.append([n, f2(m), f"± {sd:.2f}", f"{auc:.4f}", f"{mrr:.4f}", f"{nd:.4f}", nr])
table(s, "Compare", MARGIN, 290, [470, 200, 200, 210, 210, 210, 228], 54, rows, highlight_rows=(1, 2), align=["l"] + ["r"] * 6)
takeaway(s, "Takeaway", MARGIN, 890, 1728, f"NAML H와의 차이({AT-29.31:+.2f}%)는 NAML 자체 seed 흔들림(± 0.49) 안 · 같은 NAML도 H · R 후보에서 0.36% 차이")

# 10. ⑦ 같은 C2 고정 후보 — 막대 ─────────────────────────────
s = d.new("요청: 고정 C2와 같은 122,524개 test 행으로 NAML · NRMS · TIGER 결과 확인. Train · Validation · test 모두 C2 고정 후보 파일. "
          "NAML · NRMS 설정은 R 때와 같이 H에서 고른 lr · dropout 그대로, seed 3개. 짝이 되는 우리 모델도 튜닝 전.")
d.frame(s, "02", CH["02"], "같은 122,524행에서도 NAML이 0.5% 높다", "⑦ test Top-1 (%) · seed 3개 평균 · H 후보 값과 나란히")
cats = ["NAML", "우리 · 튜닝 전", "NRMS\n제목+부제목", "NRMS 제목"]
c2m = [NM, BT] + [mcol(dd, 1) for _, _, _, dd in C2BASE[1:]]
hv = [29.31, H_OURS, 26.40, 25.06]
vbars(s, "Same rows", MARGIN, 330, 1100, 500, cats, [("H", hv), ("C2", c2m)], 30.2, [24, 26, 28, 30], ymin=24, cat_h=76)
legend(s, "Same legend", MARGIN + 52, 860, [("H", "H 후보 (122,680행)"), ("C2", "C2 고정 후보 (122,524행)")])
sub(s, "Change head", MARGIN + 1180, 330, 548, "H → C2 고정 후보로 바꾸면", color="ink", size=24)
bullets(s, "Change", MARGIN + 1180, 380, 548, 460, [
    f"**우리** [[+{BT-H_OURS:.2f}%]]", f"**NAML** {NM-29.31:+.2f}%",
    f"**NRMS 제목+부제목** {c2m[2]-26.40:+.2f}%", f"**NRMS 제목** {c2m[3]-25.06:+.2f}%",
    "후보 파일만 바뀐 효과는 모델마다 다르다. 우리만 크게 올랐다."], "body")

# 11. ⑦ 같은 C2 고정 후보 — 표 ──────────────────────────────
s = d.new("TIGER(정답 SID를 생성하도록 학습)도 같은 C2 고정 후보 · 우리 Transformer와 똑같은 설정 · seed 3개로 21.53% ± 0.29. "
          "Validation은 epoch 1이 가장 좋고 계속 내려감. c1까지만 점수를 내면 약 25.7%, c3를 더하면 21.5% (c3 맞힘 약 1%).")
d.frame(s, "02", CH["02"], f"같은 행: 우리 {BT:.2f}% vs NAML {NM:.2f}%", "⑦ 모델별 결과 · test Top-1 · Validation은 둘 다 같음")
rows = [["모델", "H 후보", "R 후보", "C2 고정 후보", "seed별 (42 / 123 / 2026)", "C2 Val", "C2 − H"],
        ["**우리 · 튜닝 전**", f2(H_OURS), f2(R_OURS), f"**{BT:.2f}%** ± {BTSD:.2f}", " / ".join(f"{BEFORE[x][1]:.2f}" for x in SEEDS), f2(BV), f"**+{BT-H_OURS:.2f}%**"]]
for n, h, r, dd in C2BASE:
    m = mcol(dd, 1)
    rows.append([n, f2(h), f2(r), f"{m:.2f}% ± {scol(dd, 1):.2f}", " / ".join(f"{dd[x][1]:.2f}" for x in SEEDS), f2(mcol(dd, 0)), f"{m-h:+.2f}%"])
rows.append(["TIGER (우리 설정)", f2(TIGER["H"]), f2(TIGER["R"]), "21.53% ± 0.29", "21.50 / 21.83 / 21.26", "20.22%", f"{21.53-TIGER['H']:+.2f}%"])
table(s, "Same table", MARGIN, 300, [330, 190, 190, 290, 340, 180, 208], 72, rows, highlight_rows=(1,), align=["l"] + ["r"] * 6)
takeaway(s, "Takeaway", MARGIN, 890, 1728, f"차이 {BT-NM:+.2f}%는 NAML seed 흔들림(± {NSD:.2f})과 비슷 · Validation 평균은 우리 {BV:.2f}% = NAML {NVM:.2f}%")

# 12. ⑨ RQ-VAE 설정 ─────────────────────────────────────────
s = d.new("V1 RQ-VAE 설정: lr 2e-4 · weight decay 0 · batch 256 · AdamW · fp16 · 10 epoch마다 평가(최소 200 · patience 20) · "
          "인코더 768 → 512 → 128 · 손실 가중치 복원 1.0 · codebook 0.25 · commitment 0.1 · uniq 0.05 (margin 0.5) · checkpoint best_rec · seed 42.")
d.frame(s, "03", CH["03"], "RQ-VAE 숫자 설정은 모두 V1과 같다", "SID 만들기 · 기사 임베딩 = e5 768차원, 제목 + 부제목 (최대 256 토큰)")
table(s, "RQ table", MARGIN, 290, [200, 420, 900, 208], 80,
      [["실험", "그대로 가져온 것", "새로 바꾼 것 · 고른 것", "test 행"],
       ["**V1**", "— (기준)", "이때 설정을 정함 · C1 / C2 / C3 = 25 / 128 / 512", "122,668"],
       ["**H**", "V1 RQ-VAE 설정 전부", "C2 코드북 시작점 = Train 사건별 평균(인코더 출력 h), 그 뒤 학습", "122,680"],
       ["**R**", "V1 RQ-VAE 설정 전부", "H와 같고, C2 시작점만 카테고리를 뺀 잔차(r1) 평균", "122,573"],
       ["**C2 고정**", "V1 숫자 설정 전부", "C2를 학습 전에 고정(카테고리별 클릭 가중 KMeans), C3만 학습", "122,524"]],
      highlight_rows=(4,), align=["l", "l", "l", "r"])
bullets(s, "RQ notes", MARGIN, 720, 1728, 160, [
    "**C2 고정 · 튜닝 전:** C2 개수 128로 두고 α {0.5, 1} × γ {0.5, 1} 4개 → α 0.5 · γ 1",
    "**C2 고정 · 튜닝 후:** α 0 · 0.25, γ 1.5, C2 개수 256을 더한 9개 → 같은 α 0.5 · γ 1 · 128 (2등과 0.60%)"], "body")

# 13. ⑨ 추천 모델 설정 ──────────────────────────────────────
s = d.new("NAML · NRMS: Microsoft Recommenders 공개 MIND 예제 설정(batch 32 · 5 epoch · Adam · history 50 · 오답 4). "
          "TIGER ref(공개 구현 설정 4+4층 · d384 · AdamW 1e-3 · batch 640 · history 20)는 H · R · V1에서 seed 42로만 참고.")
d.frame(s, "03", CH["03"], "한 번 골라 두고 모든 후보 파일에 그대로", "추천 모델 · 기사 입력 · 주요 설정 · lr · dropout 고른 법")
table(s, "Model table", MARGIN, 290, [300, 520, 520, 388], 104,
      [["모델", "기사 입력", "주요 설정", "lr · dropout"],
       ["**우리 Transformer**", "SID (c1 · c2 · c3 · c4)만", "2층 · d256 · head 8 · history 50 · batch 128 · 후보 5개 중 고르기", "V1 탐색 → 5e-5 · 0\n튜닝 후 5e-5 · 0.2"],
       ["**NAML**", "fastText 단어 · 제목+부제목 30단어 · 본문 50단어 · 카테고리 · 하위 카테고리", "CNN 400 · window 3 · 공개 예제 설정", "H 9개 그리드\n→ 2e-4 · 0.3"],
       ["**NRMS**", "fastText 단어 · 제목+부제목 30단어 / 제목 30단어", "head 20 × 20 · 공개 예제 설정", "H 9개 그리드\n→ 2e-4 · 0.1 / 0.2"],
       ["**TIGER**", "우리와 같은 SID (c1 · c2 · c3)", "정답 SID 생성 학습 · 우리 Transformer V1 설정과 똑같이", "새로 고르지 않음\nV1 · H · R · C2 seed 3개"]],
      highlight_rows=(1,), align=["l", "l", "l", "l"])

# 14. ⑧ 정리 ───────────────────────────────────────────────
s = d.new("어느 값을 쓸지: 미리 정한 규칙(Validation으로 고름)대로면 튜닝 후. 튜닝 전과 차이가 seed 흔들림 안이라 어느 쪽을 써도 결론은 같다.")
d.frame(s, "04", CH["04"], "튜닝은 test를 올리지 못했다", "⑧ 정리")
bullets(s, "Wrap", MARGIN, 300, 1728, 560, [
    f"**어느 값을 쓸지:** 규칙대로면 튜닝 후({AT:.2f}% ± {ATSD:.2f}). 튜닝 전({BT:.2f}% ± {BTSD:.2f})과 차이가 seed 흔들림 안이라 결론은 같다.",
    "**설정 탓이 아님:** C2 범위를 넓히고 Transformer를 NAML · NRMS와 같은 범위로 튜닝해도 약 28.8 ~ 28.9%에 머물렀다.",
    f"**같은 행 비교:** C2 고정 후보에서 NAML {NM:.2f}% vs 우리 {BT:.2f}% ({BT-NM:+.2f}%). H 후보 NAML과의 차이({BT-29.31:+.2f}%)와 비슷하다.",
    "**TIGER:** 같은 SID · 같은 행 · 같은 설정으로 21.53%. 우리보다 7.3% 낮다. 오답과 비교하며 배우는 방식이 훨씬 유리하다."], "body-lg", gap=22)
takeaway(s, "Takeaway", MARGIN, 890, 1728, "남은 차이는 하이퍼파라미터보다 입력 정보나 모델 구조에서 온다고 볼 수 있다")

# 15. 다음 할 일 ────────────────────────────────────────────
s = d.new("NAML은 본문 앞 50단어와 하위 카테고리까지 본다. 우리 SID는 e5에 제목 + 부제목만 넣어 만든다. 본문을 넣으면 임베딩 → C2 → RQ-VAE → SID → 후보 → Transformer를 모두 다시 해야 한다.")
d.frame(s, "04", CH["04"], "다음: 본문까지 넣은 임베딩으로 SID 만들기", "제안 · 의견 부탁드립니다")
bullets(s, "Next", MARGIN, 300, 1728, 560, [
    "**이유:** NAML만 본문 앞 50단어 · 하위 카테고리를 더 본다. 우리 SID는 제목 + 부제목만 쓴다.",
    "**방법:** e5 입력을 제목 + 부제목 + 본문 앞부분으로 바꾸고(256 토큰 안), 같은 파이프라인을 다시 돌린다.",
    "**먼저:** seed 42 하나로 Validation이 오르는지 확인 → 오르면 seed 3개와 비교 모델까지.",
    "**주의:** SID가 바뀌면 후보 파일 행 수도 바뀐다. 같은 행 비교를 하려면 NAML · NRMS도 다시 돌려야 한다."], "body-lg", gap=22)

# 16. 감사 ─────────────────────────────────────────────────
s = d.new()
text(s, "Thanks title", MARGIN, 420, 1728, 130, "들어주셔서 감사합니다", "section-title", "ink")
d.footer(s, "원본: C2 고정 튜닝 보고서 (2026-12-10) · 실험설정 정리표")

d.save(OUT)
probs = check(OUT)
print(f"저장: {OUT}  ({d.n}장)")
for w_ in WARNINGS + probs:
    print("  !", w_)
if d.n != TOTAL:
    print(f"  ! 장 수 {d.n} ≠ TOTAL {TOTAL}")
