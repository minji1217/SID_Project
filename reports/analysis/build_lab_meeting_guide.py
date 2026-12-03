"""랩미팅 준비용: EB-NeRD 실험을 하나하나 어떻게 했는지 → reports/EBNeRD_실험방법_상세정리.html

    python reports/analysis/build_lab_meeting_guide.py

숫자는 AWS 결과(11/23 ~ 11/27)와 v2_최종결과_정리.html 과 같다. 방법은 코드에서 확인한 것:
  후보 만들기 src/build_1pos4neg_sequences.py · src/shuffle_candidate_order.py · src/build_sequences.py
  split 여민 Transformer/split_validation.py, 학습 여민 Transformer (modules/loss.py) + experiments/transformer_v1_config
  결합 experiments/v2_yeomin_rerun/{popularity_fusion,popularity_window,surge_fusion}.py
  NRMS experiments/nrms_recommenders_v1, TIGER experiments/v2_yeomin_rerun/7_tiger_reference.sh
  8단계 experiments/v2_yeomin_rerun/{matching_nu_split,history_event_signal,category_final}.py (12/2 ~ 12/3)
"""
from pathlib import Path
from statistics import mean, stdev

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "reports/EBNeRD_실험방법_상세정리.html"

# ── 숫자 (test Top-1 %, seed 42 / 123 / 2026) ─────────────────
S = {
    "T": {"H": [27.51, 27.81, 27.70], "R": [27.67, 27.17, 27.69], "V1": [26.16, 26.79, 26.76]},
    "A": {"H": [44.77, 44.60, 44.98], "R": [44.91, 44.86, 44.80]},
    "B1": {"H": [44.77, 44.60, 44.98], "R": [44.93, 44.81, 44.80]},
    "C": {"H": [45.45, 45.33, 45.69], "R": [45.50, 45.44, 45.46]},
    "F4": {"H": [45.35, 45.30, 45.68], "R": [45.48, 45.41, 45.38]},
    "E": {"H": [45.45, 45.40, 45.68], "R": [45.55, 45.41, 45.49]},
    "HALL": {"H": [45.23, 45.12, 45.41], "R": [45.04, 45.29, 45.26]},   # +매칭, 전체 history (12h)
    "G0": {"H": [45.37, 45.36, 45.47], "R": [45.45, 45.54, 45.64]},
    "G": {"H": [45.76, 45.60, 45.76], "R": [45.61, 45.96, 45.96]},
    "TIGER": {"H": [20.09, 20.09, 20.39], "R": [21.13, 20.41, 20.35], "V1": [20.89, 20.21, 20.17]},
    "NRMS": {"H": [24.94, 25.30, 24.94]},
    # 8단계 (category_final.py)
    "PC": {"H": [45.50, 45.50, 45.50], "R": [45.53, 45.53, 45.53]},   # 인기·나이 + 카테고리 비율 (SID 없음, seed 무관)
    "K": {"H": [45.80, 45.81, 45.83], "R": [46.04, 46.05, 45.98]},    # +SID + 카테고리 비율
    "GK": {"H": [45.88, 45.89, 45.94], "R": [46.13, 46.37, 46.32]},   # 최종 = 레벨 + 카테고리 비율
}
M = {k: {r: mean(v) for r, v in d.items()} for k, d in S.items()}
POPAGE = {"H": 43.88, "R": 43.91}
POPAGE24 = {"H": 43.38, "R": 43.42}
A24, B24, C24 = {"H": 44.24, "R": 44.22}, {"H": 44.24, "R": 44.09}, {"H": 44.93, "R": 44.76}
NRMS_PA = 44.01
WIN = [0.5, 1, 2, 3, 6, 12, 24, 48, 72]
WIN_VAL = {"H": [38.84, 40.07, 41.47, 42.43, 43.77, 44.29, 43.58, 42.28, 42.07],
           "R": [38.88, 40.05, 41.46, 42.52, 43.90, 44.41, 43.73, 42.47, 42.26]}
WIN_TEST = {"H": [39.44, 40.77, 42.26, 43.12, 44.12, 44.78, 44.24, 43.36, 43.35],
            "R": [39.68, 40.98, 42.35, 43.21, 44.04, 44.86, 44.23, 43.09, 43.09]}
ZERO_POS = {"H": [4.74, 3.53, 2.66, 2.22, 1.72, 1.27, 0.95, 0.75, 0.68], "R": [4.72, 3.51, 2.65, 2.20, 1.70, 1.26, 0.94, 0.74, 0.67]}
ZERO_NEG = {"H": [20.91, 17.31, 13.99, 12.33, 9.81, 7.55, 5.70, 4.41, 3.74], "R": [20.88, 17.28, 13.96, 12.29, 9.78, 7.52, 5.68, 4.39, 3.73]}
OTHER = {"T": {"H": (0.5845, 0.5233, 0.6409), "R": (0.5850, 0.5228, 0.6405)},
         "A": {"H": (0.7433, 0.6621, 0.7469), "R": (0.7445, 0.6629, 0.7475)},
         "C": {"H": (0.7473, 0.6667, 0.7503), "R": (0.7485, 0.6671, 0.7507)},
         "G": {"H": (0.7494, 0.6684, 0.7517), "R": (0.7502, 0.6694, 0.7524)}}
GBEST = {  # 최종 조합에서 고른 값 (a2, a3, λ, μ, τ, ν, c) — 결과 파일 best["G"]
    ("H", 42): (0.25, 0.1, 3, 0, "∞", 0.2, 32), ("H", 123): (0.5, 0.05, 3, -0.2, "∞", 0.2, 32),
    ("H", 2026): (0.5, 0.05, 3, -0.2, "∞", 0.2, 32), ("R", 42): (1, 0.05, 3, -0.5, "∞", 0.2, 16),
    ("R", 123): (0.5, 0.05, 3, -0.5, "∞", 0.2, 16), ("R", 2026): (1, 0.1, 3, -0.5, "∞", 0.2, 16)}

# 8단계 몫 (%p, 출력값 그대로). 매칭: (사건 몫, 카테고리 몫, 전체)
MSPLIT = {"test": {"H": (0.02, 0.68, 0.71), "R": (0.09, 0.52, 0.61)}, "validation": {"H": (0.09, 0.77, 0.86), "R": (0.12, 0.54, 0.66)}}
SIDM = {"test": {"없이": (0.90, 0.95), "위에": (0.31, 0.50), "최종": (0.40, 0.75)},
        "validation": {"없이": (0.98, 1.10), "위에": (0.29, 0.46), "최종": (0.63, 0.87)}}
VAL8 = {"PA": (43.32, 43.31), "PC": (45.33, 45.31), "A": (44.29, 44.41), "K": (45.61, 45.77), "GK": (45.95, 46.18)}
AUC8 = {"PC": (0.7476, 0.7478), "GK": (0.7502, 0.7523)}
GKBEST = {  # 최종(카테고리)에서 고른 값 (a2, a3, λ, μ, τ, c)
    ("H", 42): (0.5, 0.1, 5, -1, 336, 8), ("H", 123): (0.75, 0.05, 5, -0.5, 336, 8), ("H", 2026): (0.75, 0, 5, -1, 336, 8),
    ("R", 42): (0.75, 0, 3, 0, 336, 4), ("R", 123): (0.75, 0.25, 3, -0.2, 720, 4), ("R", 2026): (0.75, 0.1, 3, -0.5, 168, 4)}

f2 = lambda v: f"{v:.2f}"
pp = lambda v: f"{v:+.2f}"


def seedrow(label, key, runs=("H", "R")):
    cells = []
    for r in runs:
        v = S[key].get(r)
        cells.append(" · ".join(f2(x) for x in v) if v else "—")
        cells.append(f"<b>{f2(mean(v))}</b>" if v else "—")
    return f"<tr><td>{label}</td>" + "".join(f'<td class="n">{c}</td>' for c in cells) + "</tr>"


def tbl(head, rows, num_from=1, hl=()):
    h = "".join(f'<th{" class=n" if i >= num_from else ""}>{x}</th>' for i, x in enumerate(head))
    body = ""
    for ri, row in enumerate(rows):
        cls = ' class="hl"' if ri in hl else ""
        body += f"<tr{cls}>" + "".join(f'<td{" class=n" if i >= num_from else ""}>{x}</td>' for i, x in enumerate(row)) + "</tr>"
    return f'<div class="tbl"><table><tr>{h}</tr>{body}</table></div>'


# ── 그림 ──────────────────────────────────────────────────────
FIG_TIME = """
<svg class="chart" viewBox="0 0 860 200" role="img" aria-label="데이터 기간">
<text x="10" y="22" class="head">EB-NeRD small · 시간 순서</text>
<rect x="10" y="40" width="420" height="54" rx="8" class="pos"/>
<rect x="434" y="40" width="216" height="54" rx="8" class="shared"/>
<rect x="654" y="40" width="196" height="54" rx="8" class="user"/>
<text x="220" y="64" text-anchor="middle" class="lbl b">train · 7일</text>
<text x="220" y="84" text-anchor="middle" class="sm m">05-18 07:00 – 05-25 07:00</text>
<text x="542" y="64" text-anchor="middle" class="lbl b">validation · 3.6일</text>
<text x="542" y="84" text-anchor="middle" class="sm m">– 05-28 21:21 · 122,560행</text>
<text x="752" y="64" text-anchor="middle" class="lbl b">test · 3.4일</text>
<text x="752" y="84" text-anchor="middle" class="sm m">– 06-01 07:00 · 122,680행</text>
<line x1="434" y1="104" x2="850" y2="104" class="arr"/>
<text x="642" y="124" text-anchor="middle" class="sm m">원래 validation 주간 → 노출(impression)을 시간순으로 줄 세워 앞 50% / 뒤 50%</text>
<text x="220" y="150" text-anchor="middle" class="lbl">RQ-VAE · Transformer · NRMS · TIGER 학습</text>
<text x="542" y="150" text-anchor="middle" class="lbl">best epoch · 모든 가중치 고르기</text>
<text x="752" y="150" text-anchor="middle" class="lbl">고른 것으로 한 번만 평가</text>
<text x="220" y="174" text-anchor="middle" class="sm m">정답을 보고 학습</text>
<text x="542" y="174" text-anchor="middle" class="sm m">test는 보지 않음</text>
<text x="752" y="174" text-anchor="middle" class="sm m">여기 숫자를 보고 함</text>
</svg>"""

FIG_ROW = """
<svg class="chart" viewBox="0 0 860 330" role="img" aria-label="1pos4neg 한 행 만들기">
<text x="10" y="22" class="head">노출 하나 → 1pos4neg 행</text>
<text x="10" y="52" class="lbl b">① 노출 화면 (inview)</text>
<g font-size="13">
<rect x="10" y="62" width="70" height="40" rx="6" class="pos"/><text x="45" y="87" text-anchor="middle" class="lbl">a ✔</text>
<rect x="86" y="62" width="70" height="40" rx="6" class="neg"/><text x="121" y="87" text-anchor="middle" class="lbl">b</text>
<rect x="162" y="62" width="70" height="40" rx="6" class="neg"/><text x="197" y="87" text-anchor="middle" class="lbl">c</text>
<rect x="238" y="62" width="70" height="40" rx="6" class="neg"/><text x="273" y="87" text-anchor="middle" class="lbl">d</text>
<rect x="314" y="62" width="70" height="40" rx="6" class="neg"/><text x="349" y="87" text-anchor="middle" class="lbl">e</text>
<rect x="390" y="62" width="70" height="40" rx="6" class="neg"/><text x="425" y="87" text-anchor="middle" class="lbl">f</text>
<rect x="466" y="62" width="70" height="40" rx="6" class="neg"/><text x="501" y="87" text-anchor="middle" class="lbl">g</text>
</g>
<text x="550" y="80" class="sm m">✔ = 이 사용자가 누른 기사 (정답)</text>
<text x="550" y="98" class="sm m">나머지 = 같이 보였지만 안 누른 기사</text>
<text x="10" y="138" class="lbl b">② 오답 후보 걸러내기</text>
<text x="20" y="160" class="sm">· 정답과 SID (c1, c2, c3)가 같은 오답은 뺀다 (구분 불가능한 후보)</text>
<text x="20" y="180" class="sm">· 오답끼리 SID가 같으면 하나만 남긴다</text>
<text x="20" y="200" class="sm">· 남은 오답이 4개 미만이면 이 행을 만들지 않는다 · 정답이 2개면 정답마다 행을 따로 만든다</text>
<text x="20" y="220" class="sm">· 남은 오답 중 4개를 고정 seed(42) 해시로 뽑는다</text>
<text x="10" y="256" class="lbl b">③ 행 = 후보 5개 (순서를 섞음)</text>
<rect x="10" y="266" width="70" height="40" rx="6" class="neg"/><text x="45" y="291" text-anchor="middle" class="lbl">d</text>
<rect x="86" y="266" width="70" height="40" rx="6" class="pos"/><text x="121" y="291" text-anchor="middle" class="lbl">a ✔</text>
<rect x="162" y="266" width="70" height="40" rx="6" class="neg"/><text x="197" y="291" text-anchor="middle" class="lbl">b</text>
<rect x="238" y="266" width="70" height="40" rx="6" class="neg"/><text x="273" y="291" text-anchor="middle" class="lbl">g</text>
<rect x="314" y="266" width="70" height="40" rx="6" class="neg"/><text x="349" y="291" text-anchor="middle" class="lbl">e</text>
<text x="400" y="282" class="sm">+ 이 사용자의 history (직전까지 읽은 기사, 마지막 50개)</text>
<text x="400" y="300" class="sm m">정답 자리가 늘 첫째면 동점 처리가 정답 쪽으로 쏠려서 섞는다</text>
</svg>"""

FIG_PICK = """
<svg class="chart" viewBox="0 0 860 190" role="img" aria-label="가중치 고르는 순서">
<text x="10" y="22" class="head">가중치 고르기 (모든 결합 실험 공통)</text>
<rect x="10" y="40" width="190" height="96" rx="10" class="box"/>
<text x="105" y="66" text-anchor="middle" class="lbl b">① 후보 값 정하기</text>
<text x="105" y="88" text-anchor="middle" class="sm m">예: λ 0 ~ 10 (13개)</text>
<text x="105" y="106" text-anchor="middle" class="sm m">μ −5 ~ 1 (10개)</text>
<text x="105" y="124" text-anchor="middle" class="sm m">조합 = 13 × 10</text>
<line x1="204" y1="88" x2="236" y2="88" class="arr"/>
<rect x="240" y="40" width="200" height="96" rx="10" class="shared"/>
<text x="340" y="66" text-anchor="middle" class="lbl b">② validation</text>
<text x="340" y="88" text-anchor="middle" class="sm m">조합마다 점수를 만들어</text>
<text x="340" y="106" text-anchor="middle" class="sm m">Top-1 계산</text>
<line x1="444" y1="88" x2="476" y2="88" class="arr"/>
<rect x="480" y="40" width="170" height="96" rx="10" class="ours"/>
<text x="565" y="66" text-anchor="middle" class="lbl b">③ 1등 조합</text>
<text x="565" y="88" text-anchor="middle" class="sm m">동점이면</text>
<text x="565" y="106" text-anchor="middle" class="sm m">0에 가까운 값</text>
<line x1="654" y1="88" x2="686" y2="88" class="arr"/>
<rect x="690" y="40" width="160" height="96" rx="10" class="user"/>
<text x="770" y="66" text-anchor="middle" class="lbl b">④ test 한 번</text>
<text x="770" y="88" text-anchor="middle" class="sm m">고른 조합 그대로</text>
<text x="770" y="106" text-anchor="middle" class="sm m">지표 4개 계산</text>
<text x="430" y="166" text-anchor="middle" class="sm m">seed(42 · 123 · 2026)마다, H · R마다 따로 고른다 → 6번 · Transformer는 다시 학습하지 않는다</text>
</svg>"""

FIG_SCORE = """
<svg class="chart" viewBox="0 0 860 170" role="img" aria-label="점수 만들기">
<text x="10" y="22" class="head">후보 하나의 점수 = 항을 더한 것</text>
<rect x="10" y="40" width="150" height="60" rx="10" class="user"/><text x="85" y="66" text-anchor="middle" class="lbl b">λ · 인기</text><text x="85" y="86" text-anchor="middle" class="sm m">모두에게 같음</text>
<text x="170" y="76" class="head">+</text>
<rect x="188" y="40" width="150" height="60" rx="10" class="user"/><text x="263" y="66" text-anchor="middle" class="lbl b">μ · 나이</text><text x="263" y="86" text-anchor="middle" class="sm m">모두에게 같음</text>
<text x="348" y="76" class="head">+</text>
<rect x="366" y="40" width="170" height="60" rx="10" class="shared"/><text x="451" y="66" text-anchor="middle" class="lbl b">SID 점수</text><text x="451" y="86" text-anchor="middle" class="sm m">사용자마다 다름</text>
<text x="546" y="76" class="head">+</text>
<rect x="564" y="40" width="130" height="60" rx="10" class="ours"/><text x="629" y="66" text-anchor="middle" class="lbl b">w · 사건인기</text><text x="629" y="86" text-anchor="middle" class="sm m">모두에게 같음</text>
<text x="704" y="76" class="head">+</text>
<rect x="722" y="40" width="130" height="60" rx="10" class="ours"/><text x="787" y="66" text-anchor="middle" class="lbl b">c · 매칭</text><text x="787" y="86" text-anchor="middle" class="sm m">사용자마다 다름</text>
<text x="10" y="132" class="sm">SID 점수 = log P(c1) + a2 · log P(c2 | c1) + a3 · log P(c3 | c1, c2)   (원래 a2 = a3 = 1, 레벨 가중치 실험에서만 바꿈)</text>
<text x="10" y="154" class="sm m">후보 5개 중 점수가 가장 높은 것을 고른다 · 주황 = SID 안 씀, 파랑 · 보라 = SID 씀</text>
</svg>"""


def wintable(run):
    rows = [[f"{w:g}시간", f2(v), f2(t), f"{zp:.2f}%", f"{zn:.2f}%"]
            for w, v, t, zp, zn in zip(WIN, WIN_VAL[run], WIN_TEST[run], ZERO_POS[run], ZERO_NEG[run])]
    return tbl(["창", "validation Top-1", "test Top-1", "정답 중 클릭 0", "오답 중 클릭 0"], rows, hl=(5,))


head = (REPO / "reports/NRMS_동작방식_적용계획.html").read_text(encoding="utf-8")
head = head[: head.index("<main>")].replace("<title>NRMS 동작 방식</title>", "<title>EB-NeRD 실험 방법</title>")
head = head.replace("</style>", ".step { display:inline-block; background:#14181f; color:#fff; border-radius:999px; padding:0 10px; "
                    "font-size:13px; margin-right:6px; } dl.qa { display:grid; grid-template-columns:120px 1fr; gap:4px 12px; margin:10px 0; } "
                    "dl.qa dt { color:var(--muted); font-weight:600; } dl.qa dd { margin:0; }\n</style>")


def qa(items):
    return '<dl class="qa">' + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in items) + "</dl>"


gsel = tbl(["실험 · seed", "a2", "a3", "λ", "μ", "τ", "ν", "c"],
           [[f"{r} · {sd}", *[f"{x:g}" if not isinstance(x, str) else x for x in GBEST[(r, sd)]]]
            for r in ("H", "R") for sd in (42, 123, 2026)], num_from=1)

gksel = tbl(["실험 · seed", "a2", "a3", "λ", "μ", "τ (시간)", "c"],
            [[f"{r} · {sd}", *[f"{x:g}" for x in GKBEST[(r, sd)]]] for r in ("H", "R") for sd in (42, 123, 2026)], num_from=1)

body = f"""<main>
<h1>EB-NeRD 실험 방법 상세 정리</h1>
<p class="sub">랩미팅 준비용 · 무엇을 어떤 데이터로, 어떤 후보 값으로, 어떤 기준으로 했는지 · 실험 H · R · test 숫자는 seed 42 · 123 · 2026 평균 · 2026-12-03 (8단계 추가)</p>

<div class="box1"><b>한 문단 요약</b><br>
사용자에게 보인 기사 5개(정답 1 + 오답 4) 중 무엇을 누를지 맞히는 문제다. SID Transformer 점수에 <b>인기(직전 12시간 클릭) · 나이 · 카테고리 비율(이 사용자가 읽던 분야인가)</b>을 더하고, SID 점수의 c2 · c3 비율(레벨 가중치)을 조정했다. 더하는 비율은 모두 <b>validation</b>에서 후보 값을 다 넣어 보고 Top-1이 가장 높은 것으로 골랐고, <b>test에는 한 번만</b> 적용했다. 최종 test Top-1은 <b>H {f2(M['GK']['H'])}% · R {f2(M['GK']['R'])}%</b>다.<br>
<b>정정 (8단계):</b> 예전 최종에 쓴 매칭(아이디어 2)의 효과는 거의 전부 "같은 카테고리" 부분에서 나왔다(사건 몫 test H +0.02 · R +0.09%p). 그래서 매칭을 카테고리 비율로 바꿨다. SID 없이 인기 · 나이 + 카테고리 비율만 써도 {f2(M['PC']['H'])}% · {f2(M['PC']['R'])}%이고, SID가 그 위에 보태는 몫은 <b>H +0.40 · R +0.75%p</b>(test)다.
</div>

<h2>0. 실험 흐름</h2>
{tbl(["단계", "질문", "한 것", "결과 (test Top-1, H · R)"], [
 ["지난 미팅", "출발점", "Transformer 단독, 인기 결합(24시간 창), 함께 학습, TIGER 공개 설정", f"+SID 24h {f2(A24['H'])} · {f2(A24['R'])}"],
 ["1. 인기도 창", "인기를 몇 시간 동안의 클릭으로 셀까?", "창 0.5 ~ 72시간, 창마다 λ · μ 다시 고르기", f"12시간 · +SID {f2(M['A']['H'])} · {f2(M['A']['R'])}"],
 ["2. 사건인기 · 매칭", "SID의 사건 정보를 점수에 더하면?", "사건인기(아이디어 1), 매칭(아이디어 2)", f"+매칭 {f2(M['C']['H'])} · {f2(M['C']['R'])}, 사건인기 효과 없음"],
 ["3. 공개 TIGER (과제 ②)", "공개 생성형 모델은?", "우리 Transformer 설정 그대로, seed 3개", f"{f2(M['TIGER']['H'])} · {f2(M['TIGER']['R'])}"],
 ["4. 매칭 넓히기", "매칭 가중치 후보가 좁았나? history는 몇 개?", "τ · ν · c 후보 추가, 전체 history 비교", "τ = ∞, 최근 50개 유지"],
 ["5. 개선 시도", "사건인기를 고치면? history를 나누면?", "사건인기 2가지 변형, history 분할", "모두 오차 안"],
 ["6. 오리지널 NRMS (과제 ①)", "표준 텍스트 모델은?", "Microsoft Recommenders 공개 코드, 그리드 9개", f"단독 {f2(M['NRMS']['H'])}, 결합 {f2(NRMS_PA)}"],
 ["7. 레벨 가중치", "c1 · c2 · c3를 다르게 섞으면?", "a2 · a3 후보 7 × 7", f"+매칭 위에 {f2(M['G']['H'])} · {f2(M['G']['R'])} (예전 최종)"],
 ["8. 매칭 다시 보기", "매칭 효과는 사건 덕분인가? SID 몫은 카테고리 이상인가?", "매칭 효과 나누기, 매칭 → 카테고리 비율, SID 없는 기준선", f"최종 {f2(M['GK']['H'])} · {f2(M['GK']['R'])}"],
], num_from=9)}
<p>실제로 돌린 순서는 2 → 3 → 4 → 1 → 5 → 6 → 7 → 8이다. 창 분석(1)을 한 뒤 ④ · +SID · +매칭을 12시간 창으로 다시 돌렸으므로 이 문서와 덱에서는 창을 1단계로 둔다. 교수님 과제 ④(인기 + 최신성만)는 1 · 2단계의 "인기 · 나이" 줄이다.</p>

<h2>1. 공통 준비 — 모든 실험이 같은 것을 쓴다</h2>

<h3>1-1. 데이터 기간과 쓰는 곳</h3>
<div class="fig">{FIG_TIME}
<p class="cap"><b>그림 1.</b> train으로 학습하고, validation으로 고르고, test로 한 번 평가한다. validation / test는 원래 validation 주간의 <b>노출(impression)</b>을 시간순으로 세워 앞 50% · 뒤 50%로 나눴다(같은 노출이 양쪽에 들어가지 않음). 행 수는 H 기준이고 R은 test 122,573행으로 약 0.1% 다르다(SID가 달라서 아래 오답 걸러내기에서 빠지는 행이 조금 다름).</p></div>

<h3>1-2. 행 하나 = 후보 5개 (1pos4neg)</h3>
<div class="fig">{FIG_ROW}
<p class="cap"><b>그림 2.</b> 정답 = 이 사용자가 그 노출에서 실제로 누른 기사. 오답 = 같은 화면에 보였지만 누르지 않은 기사 중 4개. train · validation · test 모두 같은 규칙이다.</p></div>
<ul>
<li><b>history:</b> 사용자마다 history 파일의 기록으로 시작해, 노출을 시간순으로 처리하며 그 노출의 현재 기사와 (행을 만든 뒤에) 클릭한 기사를 이어 붙인 "running history". 이번 노출에서 누른 기사는 이번 행의 history에 넣지 않는다(정답 누출 방지). Transformer · 매칭 모두 <b>마지막 50개</b>를 쓴다.</li>
<li><b>후보 순서 섞기:</b> 원래 파일은 정답이 항상 첫 자리라, 동점일 때 앞자리를 고르면 정답으로 잘못 세진다. 그래서 후보 5개와 라벨의 순서만 섞었다(오답 재추출 아님).</li>
<li>test 정답의 <b>98%</b>는 train 기간에 한 번도 클릭되지 않은 기사다. 거의 모두 처음 보는 기사를 맞혀야 한다.</li>
</ul>

<h3>1-3. SID와 실험 H · R</h3>
<ul>
<li>기사마다 SID = (c1, c2, c3, c4). <b>c1</b> = 카테고리, <b>c2</b> = 사건 코드(RQ-VAE 둘째 코드북), <b>c3</b> = 남은 차이(셋째 코드북), c4 = 앞 세 자리가 같은 기사끼리의 순번.</li>
<li>RQ-VAE: 기사 임베딩 h → r1 = h − (c1 카테고리 벡터) → c2 → r2 → c3. 학습 · 사건 정의는 모두 train 기사로만 한다.</li>
<li><b>H와 R의 차이는 하나</b>: c2 코드북(Q2)을 학습 전에 train 사건별 평균으로 초기화할 때, <b>H는 h 평균</b>, <b>R은 r1 평균</b>을 쓴다. validation에만 있는 새 기사는 train 사건에 붙여(개체 Jaccard ≥ 0.3 → 없으면 72시간 안 h 코사인 최대 → 없으면 전체 사건 코사인) 그 사건의 c2를 받는다.</li>
<li>V1 = 예전 전처리로 만든 SID(비교 기준). 이번 정리에서는 Transformer 단독과 TIGER에만 나온다.</li>
</ul>

<h3>1-4. 지표 (모두 test, 행마다 계산해 평균)</h3>
{tbl(["지표", "계산", "동점일 때"], [
 ["Top-1", "점수 1등이 정답이면 1", "1등이 k개 동점이고 정답이 그 안에 있으면 1/k"],
 ["AUC", "정답 점수가 오답 4개보다 높은 비율", "동점 오답은 0.5개로 셈"],
 ["MRR", "1 / 정답 순위", "동점 안에서 정답 순위를 균등하게 놓은 평균"],
 ["nDCG@5", "1 / log2(정답 순위 + 1)", "같음"],
], num_from=9)}
<p>무작위로 고르면 Top-1 20%, AUC 0.5다. test 약 12만 행에서 Top-1 표준오차는 약 0.14%p(√(p(1−p)/n), p ≈ 0.45)다.</p>

<h3>1-5. 가중치 고르는 규칙</h3>
<div class="fig">{FIG_PICK}
<p class="cap"><b>그림 3.</b> 결합 실험의 모든 가중치(λ, μ, w, c, τ, ν, a2, a3, 창 길이)를 이렇게 골랐다. 고른 값은 seed · H · R마다 다를 수 있다. 결과 숫자는 seed마다 자기가 고른 값으로 낸 test Top-1의 평균이다.</p></div>

<h3>1-6. 점수 만들기 (재학습 없음)</h3>
<div class="fig">{FIG_SCORE}
<p class="cap"><b>그림 4.</b> 학습된 Transformer가 내는 후보 점수에, SID를 쓰지 않는 항(인기 · 나이)과 SID를 쓰는 항(사건인기 · 매칭)을 비율을 곱해 더한다. 각 실험은 이 중 일부만 켠다.</p></div>
{tbl(["항", "정확한 정의"], [
 ["인기", "ln(1 + n). n = 노출 시각 T 직전 창 [T − 창, T) 동안 <b>전체 사용자</b>가 그 기사를 클릭한 횟수. 클릭 기록 = train · validation behaviors의 클릭 기사 전부, 클릭 시각 = 그 노출의 시각. T와 같은 시각 · 이후는 세지 않음(미래 정보 없음)"],
 ["나이", "ln(1 + max(0, T − 발행 시각) 시간)"],
 ["SID 점수", "Transformer가 그 사용자의 history로 낸 log P(c1) + log P(c2 | c1) + log P(c3 | c1, c2)"],
 ["사건인기", "후보와 (c1, c2)가 같은 기사들이 같은 창에서 받은 클릭 수의 ln(1 + ·). 변형 ①은 후보 자신의 클릭을 뺌"],
 ["매칭", "history 마지막 50개를 사건 (c1, c2)별로 묶은 비율표에서 후보 사건의 비율. 없으면 같은 c1 칸들의 합 × ν, 그것도 없으면 0. 클릭마다 무게 exp(−Δt / τ), Δt = 그 클릭부터 T까지 시간"],
], num_from=9)}

<h3>1-7. SID Transformer (모든 결합의 바탕)</h3>
{qa([("학습 데이터", "train 1pos4neg 행 (후보 순서 섞은 것)"),
     ("모델", "여민 Transformer · 우리 V1 설정: history 50, d 256, head 8, 2층, d_ff 1024, dropout 0, SEP 없음, fp32"),
     ("손실", "후보 5개의 SID 점수에 softmax → 정답 자리 cross entropy (후보 중 고르기 학습)"),
     ("학습", "AdamW lr 5e-5, weight decay 0, batch 128, gradient clip 1.0, 최대 30 epoch"),
     ("best epoch", "epoch마다 validation Top-1 → 가장 높은 epoch의 가중치 저장, 5 epoch 동안 안 오르면 멈춤"),
     ("seed", "42 · 123 · 2026 (RQ-VAE · SID는 seed 42 하나, Transformer만 seed를 바꿈)"),
     ("test 단독", f"H {f2(M['T']['H'])} · R {f2(M['T']['R'])} · V1 {f2(M['T']['V1'])}% (AUC H {OTHER['T']['H'][0]:.4f} · R {OTHER['T']['R'][0]:.4f})")])}

<h2>2. 지난 랩미팅 (11/26)까지</h2>
{tbl(["방식 (24시간 창, 3-seed)", "V1", "H", "R"], [
 ["모델만 (Transformer)", f2(M['T']['V1']), f2(M['T']['H']), f2(M['T']['R'])],
 ["무작위", "20.00", "20.00", "20.00"],
 ["나이만 (가장 최근에 발행된 후보, 모델 · 인기 없음)", "18.61", "18.59", "18.57"],
 ["인기만 (직전 클릭이 가장 많은 후보, 모델 · 나이 없음)", "42.94", "42.93", "42.97"],
 ["결합 + 나이 (나중에 더하기)", "43.66", f2(A24['H']), f2(A24['R'])],
 ["공개 TIGER, 공개 설정 (seed 42)", "16.69", "17.30", "17.77"],
], hl=(4,))}
<ul>
<li><b>나이만은 무작위(20%)보다도 낮다</b>(AUC 0.505). 후보 5개가 대부분 비슷하게 최근 기사라 나이만으로는 구분이 안 된다. 그런데 인기와 함께 쓰면 오래된 기사의 예전 클릭을 깎아 주어 도움이 된다(24시간 창에서 인기만 42.93 → 인기 · 나이 43.38, μ = −1). MIND에서는 나이만 23.04%로 무작위보다 높았다.</li>
<li>인기 · 나이를 Transformer <b>학습 안에 넣어 보기</b>(가중치 같이 학습, 또는 5 · −1로 고정)는 나중에 더하기보다 낮았다(seed 42: H 42.92 · R 43.07 vs 나중에 더하기 44.21 · 44.23). 그래서 이후 모든 실험은 <b>학습 뒤에 더하기</b>다.</li>
<li>이때 제안한 아이디어: #1 사건 단위 인기도(→ 사건인기), #2 후보-관심 매칭(→ 매칭). 과제 ①~④를 받았다.</li>
</ul>

<h2><span class="step">1단계</span>인기도 창 — 12시간</h2>
{qa([("질문", "인기를 직전 몇 시간의 클릭으로 세야 하나? (지난 미팅은 24시간, 비교 없이 정한 값)"),
     ("조합", "+SID = SID 점수 + λ · 인기 + μ · 나이. 창만 바꾼다"),
     ("후보", "창 0.5 · 1 · 2 · 3 · 6 · 12 · 24 · 48 · 72시간. 창마다 λ (0 ~ 10, 13개) × μ (−5 ~ 1, 10개) = 130조합을 다시 고름"),
     ("기준", "창마다 validation Top-1 (seed 3개 평균으로 비교) → 가장 높은 창"),
     ("결과", "validation · test 모두 12시간이 최고 (H · R 둘 다)")])}
<h3>실험 H</h3>{wintable("H")}
<h3>실험 R</h3>{wintable("R")}
<p>클릭 0 비율 = test 후보 중 그 창 동안 아무도 누르지 않은 비율(정답 약 12만, 오답 약 49만 개). 창이 짧으면 클릭 0인 후보가 많아 동점이 늘고, 길면 이미 클릭이 끝난 오래된 후보의 예전 클릭까지 센다.</p>
<ul>
<li><b>기사 클릭 수명 (데이터 전체 기사):</b> 데이터 기간(05-18 ~ 06-01) 안에 발행돼 발행 후 72시간이 데이터 안에 다 들어 있고 클릭이 20개 이상인 기사 <b>1,180개</b>를 train · validation behaviors의 모든 클릭으로 셌다. 이 기사들의 발행 후 72시간 클릭을 모두 합치면 <b>3시간 안에 51%, 12시간 안에 91%</b>가 있다. 기사마다 72시간 클릭의 절반을 받기까지는 중앙값 <b>2.3시간</b>(반감기). train · validation · test 기간을 가리지 않은 일반적인 기사 수명이다.</li>
<li><b>test 정답 기사:</b> 노출 시점에 발행 후 <b>중앙값 3.2시간</b>, 그 기사의 마지막 클릭이 <b>중앙값 0.9분 전</b>. 지금 클릭이 몰리는 갓 나온 기사를 누른다.</li>
<li>12시간으로 바꾼 뒤 다시 돌린 것: 인기 · 나이만 {f2(POPAGE24['H'])} → <b>{f2(POPAGE['H'])}</b> (R {f2(POPAGE24['R'])} → {f2(POPAGE['R'])}), +SID {f2(A24['H'])} → <b>{f2(M['A']['H'])}</b> (R {f2(A24['R'])} → {f2(M['A']['R'])}), +매칭 {f2(C24['H'])} → <b>{f2(M['C']['H'])}</b> (R {f2(C24['R'])} → {f2(M['C']['R'])}).</li>
<li>나이 가중치 μ는 24시간 창에서 −1 ~ −2(오래된 기사를 깎음)였는데 12시간 창에서는 0 근처가 됐다. 창이 예전 클릭을 빼 주니 나이 항이 할 일이 줄었다.</li>
</ul>

<h2><span class="step">2단계</span>SID · 사건인기 · 매칭 (과제 ③ ④)</h2>
{qa([("질문", "인기 · 나이 위에 SID 점수, 사건인기(아이디어 1), 매칭(아이디어 2)을 더하면 얼마나 오르나"),
     ("조합", "인기·나이 → +SID → +사건인기 → +매칭 (+매칭은 +SID에 매칭만 더함)"),
     ("후보 · 기준", "인기·나이: λ × μ 130조합 · +SID: 같은 130조합(SID 점수 비율은 1로 고정) · "
                    "+사건인기: λ × μ × w (0 ~ 4, 9개) = 1,170조합 · +매칭: λ 13 × μ 10 × τ 7 × ν 7 × c 12 = 76,440조합을 한꺼번에. 모두 validation Top-1"),
     ("데이터", "12시간 창. 매칭은 history 마지막 50개. history 기사의 클릭 시각은 history 파일과 behaviors에서 (사용자, 기사)마다 노출 직전의 가장 최근 시각으로 복원 (못 찾으면 무게 0, test에서 0%)")])}
{tbl(["조합 (12시간 창)", "H seed별", "H", "R seed별", "R"], [
 ["인기·나이 (SID 없음, 과제 ④)", "—", f2(POPAGE['H']), "—", f2(POPAGE['R'])],
 ["+SID", " · ".join(map(f2, S['A']['H'])), f2(M['A']['H']), " · ".join(map(f2, S['A']['R'])), f2(M['A']['R'])],
 ["+SID +사건인기 (자기 클릭 뺀 것)", " · ".join(map(f2, S['B1']['H'])), f2(M['B1']['H']), " · ".join(map(f2, S['B1']['R'])), f2(M['B1']['R'])],
 ["+SID +매칭", " · ".join(map(f2, S['C']['H'])), f2(M['C']['H']), " · ".join(map(f2, S['C']['R'])), f2(M['C']['R'])],
], hl=(3,))}
<ul>
<li><b>SID</b>를 더하면 H {pp(M['A']['H'] - POPAGE['H'])} · R {pp(M['A']['R'] - POPAGE['R'])}%p. <b>매칭</b>을 더하면 H {pp(M['C']['H'] - M['A']['H'])} · R {pp(M['C']['R'] - M['A']['R'])}%p, seed 3개 × H · R 6번 모두 올랐다.</li>
<li><b>사건인기</b>는 H에서 3번 모두 w = 0이 뽑혔고(+SID와 같음), R은 0.05 · 0.05 · 0.1이 뽑혔지만 test는 {pp(M['B1']['R'] - M['A']['R'])}%p. 처음 버전(자기 클릭 포함, 24시간 창)도 H 0 · R {pp(B24['R'] - A24['R'])}%p였다.</li>
</ul>
<h3>사건인기가 효과 없던 이유</h3>
<ul>
<li>자기 클릭이 있는 후보는 얼마나 뜨는지를 <b>자기 인기도가 이미 말해 준다</b>. 사건인기가 순서를 바꿀 수 있는 건 사실상 직전 12시간 클릭이 0인 후보뿐이다.</li>
<li>그런 후보는 정답의 <b>1.27%</b>, 오답의 <b>7.55%</b>다. 행 100개(후보 500개)로 치면 클릭 0 후보는 정답 약 1개 · 오답 약 30개라, 클릭 0 후보 중 정답은 약 4%뿐이다(아무 후보는 20%). 사건인기로 올리면 정답 1개당 오답 30개가 같이 올라가서 validation이 0을 골랐다.</li>
<li>자기 클릭을 뺀 변형으로도 그대로였으므로 "기사 인기와 숫자가 겹쳐서"가 주된 이유는 아니다. 사건인기도 모든 사용자에게 같은 값이다.</li>
</ul>
<h3>매칭이 오른 이유</h3>
<p>인기 · 나이 · 사건인기는 누구에게 보여 주든 같은 값이지만, 매칭은 사용자마다 다르다. <b>다만 8단계에서 나눠 보니 오른 몫의 거의 전부가 "같은 사건"이 아니라 "같은 카테고리"(ν × c1 비율) 부분이었다.</b> 처음에 쓴 "이 사용자가 읽던 사건이라서"라는 해석은 맞지 않았다.</p>

<h2><span class="step">3단계</span>공개 TIGER, 우리 설정 (과제 ②)</h2>
{qa([("질문", "공개 생성형 추천 모델(TIGER 재현 구현)을 우리와 같은 하이퍼파라미터로 돌리면?"),
     ("코드", "EdoardoBotta/RQ-VAE-Recommender @957d32b 모델 그대로 (수정 없음)"),
     ("설정", "공개: history 20, d 384, 4층, head 6, lr 1e-3, batch 640 → 우리(②): history 50, d 256, 2층, head 8, d_kv 32, dropout 0, lr 5e-5, wd 0, batch 128, clip 1.0, 30 epoch · patience 5"),
     ("학습", "train 1pos4neg의 <b>정답 기사 SID를 생성</b>하도록 (자리별 cross entropy). 오답은 학습에 안 씀"),
     ("채점", "후보 5개를 log P(c1) + log P(c2 | ·) + log P(c3 | ·)로 매겨 우리 지표로. best epoch = validation Top-1"),
     ("SID", "각 실험(H · R · V1)의 SID 그대로")])}
{tbl(["", "seed 42", "seed 123", "seed 2026", "평균", "AUC", "우리 Transformer"], [
 [r] + [f2(x) for x in S['TIGER'][r]] + [f"<b>{f2(M['TIGER'][r])}</b>", a, f2(M['T'][r])]
 for r, a in [("H", "0.509"), ("R", "0.518"), ("V1", "0.511")]])}
<p>설정을 맞추면 공개 설정(17%대)보다 3%p 오르지만 무작위(20%) 근처다. 생성 학습은 best epoch 1에서 멈추고 이후 validation이 떨어졌다. 정답의 98%가 처음 보는 기사라 "다음에 누를 SID 생성"이 일반화되지 않는 것으로 본다.</p>

<h2><span class="step">4단계</span>매칭 넓히기</h2>
{qa([("질문", "매칭 가중치가 후보 끝 값(τ 168h, ν 0.3, c 16)에서 뽑혀서 후보를 넓혀야 하나? history를 전부 쓰면?"),
     ("후보 추가", "τ에 336 · 720 · ∞, ν에 0.5 · 0.75 · 1, c에 32 · 64 · 128 → τ 7 × ν 7 × c 12"),
     ("history 비교", "마지막 50개 vs 전체 history(평균 300개 이상). 12시간 창 · seed 3개 · H · R, 가중치(λ · μ · τ · ν · c)는 다시 고름. 처음 24시간 창 · seed 42에서도 −0.41 · −0.40"),
     ("결과", "τ = ∞(모든 클릭 같은 무게)가 뽑힘 → 최근 클릭을 더 쳐줄 필요 없음. ν 0.2, c는 최종 조합에서 H 32 · R 16")])}
{tbl(["매칭 history (12시간 창)", "H seed별", "H", "R seed별", "R"], [
 ["마지막 50개 (최종)", " · ".join(map(f2, S['C']['H'])), f"<b>{f2(M['C']['H'])}</b>", " · ".join(map(f2, S['C']['R'])), f"<b>{f2(M['C']['R'])}</b>"],
 ["전체 history", " · ".join(map(f2, S['HALL']['H'])), f"{f2(M['HALL']['H'])} ({pp(M['HALL']['H'] - M['C']['H'])})", " · ".join(map(f2, S['HALL']['R'])), f"{f2(M['HALL']['R'])} ({pp(M['HALL']['R'] - M['C']['R'])})"]], hl=(0,))}
<p>전체 history는 6번(seed 3 × H · R) 모두 낮았고 validation에서도 낮았다. 오래된 클릭이 섞이면 지금 관심과 멀어진다 → 마지막 50개(Transformer 입력과 같은 범위)를 유지했다. MIND에는 클릭 시각이 없어 τ = ∞이면 두 데이터셋에 같은 정의를 쓸 수 있다.</p>

<h2><span class="step">5단계</span>개선 시도 (12시간 창)</h2>
{qa([("기준 조합", "+매칭. 거기서 고른 λ · μ · τ · ν · c는 그대로 두고 새 항의 비율만 고름"),
     ("사건인기 ①", "자기 클릭 뺀 사건인기를 더함. w 후보 0 ~ 16 (11개)"),
     ("사건인기 × 매칭", "사건인기 × 매칭 값을 더함 (\"이 사람이 좋아하는 사건 중 지금 뜨는 것\"). w 후보 11개"),
     ("history 분할", "매칭을 최근 50개용(c1)과 그 이전 history용(c2) 두 항으로. λ · μ 고정, τ · ν · c1 · c2를 다시 고름"),
     ("기준", "validation Top-1")])}
{tbl(["시도", "H seed별", "H 변화", "R seed별", "R 변화"], [
 ["+사건인기 ① (매칭 뒤)", "= +매칭 (6번 모두 w = 0)", "0.00", "=", "0.00"],
 ["+사건인기 × 매칭", " · ".join(map(f2, S['F4']['H'])), pp(M['F4']['H'] - M['C']['H']), " · ".join(map(f2, S['F4']['R'])), pp(M['F4']['R'] - M['C']['R'])],
 ["history 분할", " · ".join(map(f2, S['E']['H'])), pp(M['E']['H'] - M['C']['H']), " · ".join(map(f2, S['E']['R'])), pp(M['E']['R'] - M['C']['R'])],
])}
<p>모두 표준오차(약 0.14%p) 안이라 효과 없음으로 판단했다.</p>

<h2><span class="step">6단계</span>오리지널 NRMS (과제 ①)</h2>
{qa([("교수님 결정", "데이터 · 지표는 우리 것, 단어 임베딩은 EB-NeRD는 fastText. 하이퍼파라미터는 공개 기본값에서 시작해 조금씩 바꾸는 그리드. 인기 · 나이를 더한 정확도도 확보"),
     ("코드", "Microsoft Recommenders NRMS @cc47866 (TensorFlow 2.15), 모델 수정 없음. EB-NeRD 공식 NRMS는 어텐션이 전치된 버그가 있어 쓰지 않음"),
     ("입력 변환", "우리 1pos4neg 행을 MIND 형식으로: 기사 = 제목 단어(최대 30), history 50, 정답 1 + 오답 4 (npratio 4). 단어 임베딩 = 덴마크어 fastText cc.da.300"),
     ("기본값", "head 20 × 20, 어텐션 200, dropout 0.2, lr 1e-4, batch 32, 5 epoch"),
     ("그리드", "lr {5e-5, 1e-4, 2e-4} × dropout {0.1, 0.2, 0.3} = 9개, seed 42. 각 설정은 epoch마다 validation Top-1 → best epoch"),
     ("고르기", "9개 중 validation Top-1 최고 = lr 2e-4 · dropout 0.2 (best epoch 2) → 같은 설정으로 seed 123 · 2026을 더 돌림"),
     ("평가", "H의 1pos4neg 행으로 (NRMS는 SID를 안 써서 하나만). 우리 지표")])}
{tbl(["lr \\ dropout", "0.1", "0.2", "0.3"], [["5e-5", "24.09", "24.28", "24.32"], ["1e-4 (기본)", "25.06", "25.06", "25.44"], ["2e-4", "25.69", "<b>25.89</b>", "25.72"]])}
<p class="cap">validation Top-1 (%), seed 42. 25.89는 고르는 데만 쓰는 숫자다.</p>
{tbl(["", "seed 42 · 123 · 2026", "평균", "AUC", "MRR"], [
 ["NRMS 단독 (test)", " · ".join(map(f2, S['NRMS']['H'])), f"<b>{f2(M['NRMS']['H'])}</b>", "0.5611", "0.5024"],
 ["NRMS + 인기 + 나이 (12h)", "—", f"<b>{f2(NRMS_PA)}</b>", "", ""],
])}
<p>NRMS + 인기 + 나이는 우리와 똑같이 NRMS 점수에 λ · 인기 + μ · 나이를 validation으로 골라 더한 것이다(학습에는 안 넣음). 인기 · 나이 {f2(POPAGE['H'])}% 위에 NRMS는 {pp(NRMS_PA - POPAGE['H'])}%p, SID는 같은 자리에서 {pp(M['A']['H'] - POPAGE['H'])}%p를 보탠다.</p>

<h2><span class="step">7단계</span>레벨 가중치</h2>
{qa([("질문", "SID 점수의 세 부분을 다르게 섞으면? log P(c1) + a2 · log P(c2 | c1) + a3 · log P(c3 | c1, c2)"),
     ("확인", "세 부분의 합이 원래 Transformer 점수와 같은지 먼저 검사 (다르면 멈춤)"),
     ("후보", "a2 {0, 0.1, 0.25, 0.5, 0.75, 1, 1.5} × a3 {0, 0.05, 0.1, 0.25, 0.5, 0.75, 1}"),
     ("매칭 없이", "a2 × a3 × (λ · μ는 +SID에서 고른 값과 그 양옆 값, 3 × 3)"),
     ("매칭과 함께 = 최종", "a2 × a3 × (λ · μ · c는 +매칭에서 고른 값과 양옆 값) · τ · ν는 +매칭 값 그대로"),
     ("기준", "validation Top-1")])}
{tbl(["H (test Top-1)", "레벨 없음", "레벨 있음"], [
 ["매칭 없음", f2(M['A']['H']), f"{f2(M['G0']['H'])} ({pp(M['G0']['H'] - M['A']['H'])})"],
 ["매칭 있음", f2(M['C']['H']), f"<b>{f2(M['G']['H'])}</b> ({pp(M['G']['H'] - M['C']['H'])})"]], hl=(1,))}
{tbl(["R (test Top-1)", "레벨 없음", "레벨 있음"], [
 ["매칭 없음", f2(M['A']['R']), f"{f2(M['G0']['R'])} ({pp(M['G0']['R'] - M['A']['R'])})"],
 ["매칭 있음", f2(M['C']['R']), f"<b>{f2(M['G']['R'])}</b> ({pp(M['G']['R'] - M['C']['R'])})"]], hl=(1,))}
<p>최종(레벨 + 매칭)은 6번 모두 +매칭보다 높다. 매칭만 +{M['C']['H'] - M['A']['H']:.2f}, 레벨만 +{M['G0']['H'] - M['A']['H']:.2f}, 둘 다 +{M['G']['H'] - M['A']['H']:.2f}%p(H)로 일부 겹치지만 함께 쓰면 더 오른다.</p>
<h3>최종 조합에서 고른 값 (seed별)</h3>
{gsel}
<p><b>c3는 사실상 버린다</b>(a3 0.05 ~ 0.1). c2는 H에서 줄이고(주로 0.5) R에서는 거의 그대로(주로 1). λ 3 · τ ∞ · ν 0.2 · c(H 32 · R 16)는 seed와 상관없이 같았다. 덱의 대표값은 seed 3개 중 많이 나온 값이다.</p>

<h2><span class="step">8단계</span>매칭 다시 보기 → 카테고리 비율 (12/2 ~ 12/3)</h2>
{qa([("질문 1", "매칭 효과는 \"같은 사건\" 덕분인가, \"같은 카테고리\" 덕분인가?"),
     ("방법 1", "같은 격자(λ 13 × μ 10 × τ 7 × ν 7 × c 12)에서 세 가지를 따로 고름: +SID, +매칭(ν도 고름), +사건만 매칭(ν = 0: 카테고리만 같은 후보는 0점). 사건 몫 = (+사건만 매칭) − (+SID), 카테고리 몫 = (+매칭) − (+사건만 매칭). +SID · +매칭은 예전 숫자와 6번 모두 같은지 확인"),
     ("질문 2", "SID 몫은 카테고리 이상인가? (c1은 원래 데이터의 카테고리라 SID가 만든 정보가 아니다)"),
     ("방법 2", "카테고리 비율 K(τ) = history 마지막 50개 중 후보와 c1이 같은 항목의 무게 합 ÷ 전체 무게 합, 무게 = exp(−Δt/τ). SID 없는 기준선 = λ · 인기 + μ · 나이 (+ c · K), Transformer 점수 없음. 같은 고르기 규칙. 인기 · 나이만은 예전 43.88 · 43.91과 같은지 확인"),
     ("최종", "L1 + a2 · L2 + a3 · L3 + λ · 인기 + μ · 나이 + c · K(τ). a2 · a3 7 × 7, λ · μ · c는 +카테고리에서 고른 값의 양옆, τ 고정 (예전 최종과 같은 방식). λ 후보는 15 · 20 · 30을 더해 넓힘")])}
<h3>매칭 효과 나누기 (Top-1 오른 폭, %p, 3-seed)</h3>
{tbl(["", "전체 H · R", "사건 몫 H · R", "카테고리 몫 H · R"], [
 [sp, " · ".join(f"+{MSPLIT[sp][r][2]:.2f}" for r in "HR"), " · ".join(f"+{MSPLIT[sp][r][0]:.2f}" for r in "HR"),
  "<b>" + " · ".join(f"+{MSPLIT[sp][r][1]:.2f}" for r in "HR") + "</b>"] for sp in ("test", "validation")])}
<p>사건 몫이 작은 이유 (Transformer와 무관, 1pos4neg 파일만 읽음): test에서 정답 후보의 사건이 history 50개에 있는 비율은 H 29% · R 36%뿐이고, 오답도 25% · 30%로 비슷하다. 사건 비율만으로 행 안 AUC는 0.525 · 0.530(무작위 0.5). train · validation에서도 같은 모양이다. 반면 카테고리는 정답 · 오답 모두 9할 넘게 history에 있고 비율 차이로 가른다.</p>
<h3>SID 없는 기준선과 카테고리 버전 (Top-1 %, 3-seed)</h3>
{tbl(["조합", "test H", "test R", "validation H", "validation R"], [
 ["인기 · 나이만 (SID 없음)", f2(POPAGE['H']), f2(POPAGE['R']), *map(f2, VAL8['PA'])],
 ["인기 · 나이 + 카테고리 (SID 없음)", f"<b>{f2(M['PC']['H'])}</b>", f"<b>{f2(M['PC']['R'])}</b>", *map(f2, VAL8['PC'])],
 ["+SID", f2(M['A']['H']), f2(M['A']['R']), *map(f2, VAL8['A'])],
 ["+SID + 카테고리", f2(M['K']['H']), f2(M['K']['R']), *map(f2, VAL8['K'])],
 ["최종 (레벨 + 카테고리)", f"<b>{f2(M['GK']['H'])}</b>", f"<b>{f2(M['GK']['R'])}</b>", *map(f2, VAL8['GK'])],
], hl=(4,))}
{tbl(["SID 몫 (%p)", "test H · R", "validation H · R"], [
 [lab, " · ".join(f"+{v:.2f}" for v in SIDM['test'][k]), " · ".join(f"+{v:.2f}" for v in SIDM['validation'][k])]
 for lab, k in [("카테고리 없이 (+SID − 인기·나이)", "없이"), ("카테고리 위에 (+SID+카테고리 − 인기·나이+카테고리)", "위에"),
                ("카테고리 위에, 최종 (최종 − 인기·나이+카테고리)", "최종")]], hl=(2,))}
<ul>
<li>인기 · 나이 위 전체 오른 폭 test H +2.02 · R +2.36%p 중 <b>카테고리가 +1.62</b>, <b>SID가 +0.40 · +0.75</b>.</li>
<li>예전에 "SID 몫 +1.8 ~ 1.9%p"로 본 것의 절반 이상은 카테고리 정보였다. 남은 SID 몫은 작지만 seed 3개 · validation · test · H · R에서 모두 +다.</li>
<li>카테고리 비율만 더한 쪽(+SID + 카테고리)이 매칭보다 높다: test H {f2(M['K']['H'])} · R {f2(M['K']['R'])} vs 매칭 {f2(M['C']['H'])} · {f2(M['C']['R'])}.</li>
</ul>
<h3>최종(카테고리)에서 고른 값 (seed별)</h3>
{gksel}
<p>a2는 거의 0.75, a3는 0 ~ 0.25로 여전히 c3를 거의 버린다. τ는 H에서 336시간(2주)으로 고정, R은 168 ~ 720시간.</p>

<h2>9. 최종 결과</h2>
{tbl(["조합 (test, 3-seed)", "H Top-1", "H AUC", "H MRR", "H nDCG@5", "R Top-1", "R AUC", "R MRR", "R nDCG@5"], [
 ["SID Transformer 단독", f2(M['T']['H']), *[f"{x:.4f}" for x in OTHER['T']['H']], f2(M['T']['R']), *[f"{x:.4f}" for x in OTHER['T']['R']]],
 ["인기·나이 (SID 없음)", f2(POPAGE['H']), "—", "—", "—", f2(POPAGE['R']), "—", "—", "—"],
 ["+SID", f2(M['A']['H']), *[f"{x:.4f}" for x in OTHER['A']['H']], f2(M['A']['R']), *[f"{x:.4f}" for x in OTHER['A']['R']]],
 ["+매칭", f2(M['C']['H']), *[f"{x:.4f}" for x in OTHER['C']['H']], f2(M['C']['R']), *[f"{x:.4f}" for x in OTHER['C']['R']]],
 ["+레벨 (예전 최종, 매칭)", f2(M['G']['H']), *[f"{x:.4f}" for x in OTHER['G']['H']], f2(M['G']['R']), *[f"{x:.4f}" for x in OTHER['G']['R']]],
 ["인기·나이 + 카테고리 (SID 없음)", f2(M['PC']['H']), f"{AUC8['PC'][0]:.4f}", "—", "—", f2(M['PC']['R']), f"{AUC8['PC'][1]:.4f}", "—", "—"],
 ["최종 (레벨 + 카테고리)", f"<b>{f2(M['GK']['H'])}</b>", f"{AUC8['GK'][0]:.4f}", "—", "—", f"<b>{f2(M['GK']['R'])}</b>", f"{AUC8['GK'][1]:.4f}", "—", "—"],
], hl=(6,))}
<ul>
<li>8단계 두 줄은 AUC만 옮겨 적었다 (MRR · nDCG@5는 category_final 의 result.json에 있음).</li>
<li>인기 · 나이 위 전체 오른 폭: H +{M['GK']['H'] - POPAGE['H']:.2f} · R +{M['GK']['R'] - POPAGE['R']:.2f}%p. 그중 <b>카테고리 +1.62</b>(SID 없이), <b>SID +0.40 · +0.75</b>(카테고리 위, 레벨 포함). 같은 인기 · 나이 위에서 SID Transformer는 +{M['A']['H'] - POPAGE['H']:.2f}, NRMS는 +{NRMS_PA - POPAGE['H']:.2f}%p.</li>
<li>H와 R의 최종 차이는 {M['GK']['R'] - M['GK']['H']:+.2f}%p (validation +0.23). H · R은 행이 약 0.1% 달라 짝지은 비교가 아니고 차이의 표준오차는 약 0.2%p라, 성능만으로 확정하기엔 작다.</li>
</ul>

<h2>부록 A. seed별 test Top-1 (42 / 123 / 2026)</h2>
<div class="tbl"><table><tr><th></th><th class="n">H</th><th class="n">H 평균</th><th class="n">R</th><th class="n">R 평균</th></tr>
{seedrow("SID Transformer 단독", "T")}
{seedrow("+SID (12h)", "A")}
{seedrow("+SID +사건인기 ①", "B1")}
{seedrow("+매칭", "C")}
{seedrow("+매칭 +사건인기 × 매칭", "F4")}
{seedrow("+매칭 history 분할", "E")}
{seedrow("+매칭, 전체 history", "HALL")}
{seedrow("+레벨 (매칭 없이)", "G0")}
{seedrow("+레벨 (예전 최종, 매칭)", "G")}
{seedrow("인기·나이 + 카테고리 (SID 없음)", "PC")}
{seedrow("+SID + 카테고리", "K")}
{seedrow("최종 (레벨 + 카테고리)", "GK")}
{seedrow("공개 TIGER (우리 설정)", "TIGER")}
{seedrow("오리지널 NRMS (H 행)", "NRMS", ("H",))}
</table></div>

<h2>부록 B. 질문 나올 만한 것</h2>
<ul>
<li><b>validation과 test는 어디서 왔나?</b> EB-NeRD의 원래 validation 주간을 노출 시간순으로 반 나눠 앞쪽을 validation, 뒤쪽을 test로 썼다. 학습 · 고르기 · 평가가 시간순으로 이어진다.</li>
<li><b>test를 보고 고른 값은?</b> 없다. 창 · λ · μ · w · c · τ · ν · a2 · a3 · NRMS lr · dropout · best epoch 모두 validation으로 골랐다.</li>
<li><b>카테고리를 쓰면 SID 기여가 아니지 않나?</b> 맞다. 그래서 SID 없이 인기 · 나이 + 카테고리 비율만 쓴 기준선(45.50 · 45.53%)과 비교해 SID 몫을 따로 냈다(H +0.40 · R +0.75%p).</li>
<li><b>SID 몫 +0.4 ~ 0.75%p는 우연이 아닌가?</b> 신뢰구간은 따로 내지 않았다. seed 3개 · validation · test · H · R에서 모두 + 방향인 것이 근거다.</li>
<li><b>왜 인기 · 나이를 학습에 넣지 않았나?</b> 넣어 봤더니 나중에 더하기보다 낮았다(지난 미팅). train 정답은 대부분 본 기사라 SID로 외워 맞히고 인기를 덜 쓰는데, test 정답은 98%가 새 기사다.</li>
<li><b>동점은 어떻게?</b> 1등 동점이 k개면 1/k점(무작위로 고르는 것과 같은 기대값). 예전 V1 27.07% → 26.16%가 이 처리와 후보 섞기를 바로잡은 결과다.</li>
<li><b>NRMS를 R로는 왜 안 돌렸나?</b> NRMS는 SID를 쓰지 않는 텍스트 모델이라 실험 H · R 구분이 없다. H의 행으로 평가했고 R의 행과는 약 0.1% 다르다.</li>
<li><b>seed마다 고른 값이 다른데?</b> seed마다 따로 학습된 모델이라 따로 골랐다. 결과 숫자는 각자 고른 값으로 낸 3번의 평균이다. 크게 흔들린 건 a2(c2 비율)와 μ뿐이고, 최종 결과의 seed 표준편차는 0.1 ~ 0.2%p다.</li>
</ul>

<h2>부록 C. 실행한 코드</h2>
{tbl(["무엇", "코드 (저장소 claude/preprocess-fixed-cluster)"], [
 ["후보 만들기 · 섞기 · 나누기", "<code>3_build_candidates.sh</code> (src/build_1pos4neg_sequences.py, shuffle_candidate_order.py, 여민 split_validation.py)"],
 ["Transformer", "<code>4_transformer.sh</code> · validation 점수 <code>5_predict_val.sh</code>"],
 ["인기 · 나이 결합, 창 분석", "<code>popularity_fusion.py</code>, <code>popularity_window.py</code>"],
 ["사건인기 · 매칭 · 개선 · 레벨", "<code>surge_fusion.py --max-history 50 --wide-grid --window-hours 12</code> + <code>--idea1-variants</code> · <code>--split-history</code> · <code>--level-weights</code>"],
 ["8단계", "<code>matching_nu_split.py</code> (매칭 나누기) · <code>history_event_signal.py</code> (사건 신호) · <code>category_final.py</code> (카테고리 버전 · SID 없는 기준선)"],
 ["TIGER", "<code>7_tiger_reference.sh CFG=v1</code>"],
 ["NRMS", "<code>9_nrms.sh</code> (experiments/nrms_recommenders_v1), 결합은 <code>popularity_window.py --pred-template</code>"],
], num_from=9)}
</main></body></html>
"""
OUT.write_text(head + body, encoding="utf-8")
print("저장:", OUT)
