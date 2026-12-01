"""EB-NeRD v2 최종 결과 정리 → reports/v2_최종결과_정리.html

    python reports/analysis/build_final_results_doc.py

숫자는 AWS 실행 로그 · 결과 파일에서 옮겨 적은 것이다 (11/26 ~ 11/27). 출처는 문서 맨 아래 표.
"""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "reports/v2_최종결과_정리.html"
BLUE, BLUE_L, ORANGE, GRAY, MUTED, GRID = "#2a78d6", "#9fbdec", "#d9792b", "#b8bfca", "#5b6577", "#e3e6eb"
mean = lambda xs: sum(xs) / len(xs)

# ---------------------------------------------------------------- 숫자 (test Top-1 %, seed 42 / 123 / 2026)
SEEDS = {
    "A": {"H": [44.77, 44.60, 44.98], "R": [44.91, 44.86, 44.80]},    # Transformer + 인기 + 나이 (12h)
    "C": {"H": [45.45, 45.33, 45.69], "R": [45.50, 45.44, 45.46]},    # A + 아이디어 2
    "G0": {"H": [45.37, 45.36, 45.47], "R": [45.45, 45.54, 45.64]},   # 레벨 가중치 + 인기 + 나이
    "G": {"H": [45.76, 45.60, 45.76], "R": [45.61, 45.96, 45.96]},    # 레벨 가중치 + 인기 + 나이 + 아이디어 2
    "E": {"H": [45.45, 45.40, 45.68], "R": [45.55, 45.41, 45.49]},    # 최근 50 + 이전 history 매칭
    "F4": {"H": [45.35, 45.30, 45.68], "R": [45.48, 45.41, 45.38]},   # C + 사건 인기 × 매칭
    "TIGER": {"H": [20.09, 20.09, 20.39], "R": [21.13, 20.41, 20.35], "V1": [20.89, 20.21, 20.17]},
    "NRMS": {"H": [24.94, 25.30, 24.94]},
}
M = {k: {r: mean(v) for r, v in d.items()} for k, d in SEEDS.items()}
POPAGE12 = {"H": 43.88, "R": 43.91}
POPAGE24 = {"H": 43.38, "R": 43.42}
TRANS = {"H": 27.67, "R": 27.51, "V1": 26.57}
NRMS_PA = 44.01
A24 = {"H": 44.24, "R": 44.22}
C24 = {"H": 44.93, "R": 44.76}
OTHER = {"G": {"H": (0.7494, 0.6684, 0.7517), "R": (0.7502, 0.6694, 0.7524)},
         "C": {"H": (0.7473, 0.6667, 0.7503), "R": (0.7485, 0.6671, 0.7507)},
         "A": {"H": (0.7433, 0.6621, 0.7469), "R": (0.7445, 0.6629, 0.7475)}}


def hbars(rows, w=780, x_max=50, hl=()):
    """가로 막대 (값 %). rows = [(이름, 값, 메모)]"""
    L, R, rh = 330, 70, 30
    h = 20 + rh * len(rows) + 30
    X = lambda v: L + v / x_max * (w - L - R)
    g = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img">']
    for v in range(0, x_max + 1, 10):
        g.append(f'<line x1="{X(v):.1f}" y1="12" x2="{X(v):.1f}" y2="{h - 26}" stroke="{GRID}"/>')
        g.append(f'<text x="{X(v):.1f}" y="{h - 10}" class="lbl sm m" text-anchor="middle">{v}%</text>')
    for i, (name, v, note) in enumerate(rows):
        y = 18 + i * rh
        col = BLUE if name in hl else (GRAY if "무작위" in name else BLUE_L)
        g.append(f'<text x="{L - 8}" y="{y + 15}" class="lbl sm{" b" if name in hl else ""}" text-anchor="end">{name}</text>')
        g.append(f'<rect x="{L}" y="{y + 2}" width="{X(v) - L:.1f}" height="18" rx="3" fill="{col}"><title>{name}: {v:.2f}% {note}</title></rect>')
        g.append(f'<text x="{X(v) + 6:.1f}" y="{y + 15}" class="lbl sm{" b" if name in hl else ""}">{v:.2f}%</text>')
    g.append("</svg>")
    return "\n".join(g)


def waterfall(run):
    """인기 + 나이 → + Transformer → + 아이디어 2 → + 레벨 가중치"""
    base = POPAGE12[run]
    steps = [("인기 + 나이|(SID 없음)", base, base), ("+ SID Transformer|점수 (= A)", base, M["A"][run]),
             ("+ 사건 매칭|아이디어 2 (= C)", M["A"][run], M["C"][run]),
             ("+ 레벨 가중치|c2×0.5 · c3×0.05 (= G)", M["C"][run], M["G"][run])]
    w, h, L, B, T = 780, 270, 46, 66, 30
    lo, hi = 43.5, 46.0
    pw = w - L - 10
    Y = lambda v: T + (hi - v) / (hi - lo) * (h - T - B)
    bw = pw / len(steps) * 0.6
    g = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{run}: SID 효과 분해">',
         f'<text x="{L}" y="16" class="lbl b">{run}</text>']
    for v in [43.5, 44.0, 44.5, 45.0, 45.5, 46.0]:
        g.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{w - 10}" y2="{Y(v):.1f}" stroke="{GRID}"/>')
        g.append(f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" class="lbl sm m" text-anchor="end">{v:.1f}</text>')
    for i, (name, a, b) in enumerate(steps):
        cx = L + pw / len(steps) * (i + 0.5)
        if i == 0:
            y0, y1, col = Y(lo), Y(b), GRAY
            lab = f"{b:.2f}%"
        else:
            y0, y1, col = Y(a), Y(b), BLUE
            lab = f"+{b - a:.2f}"
        g.append(f'<rect x="{cx - bw / 2:.1f}" y="{min(y0, y1):.1f}" width="{bw:.1f}" height="{abs(y0 - y1):.1f}" rx="3" fill="{col}"><title>{name.replace("|", " ")}: {lab} → {b:.2f}%</title></rect>')
        g.append(f'<text x="{cx:.1f}" y="{min(y0, y1) - 6:.1f}" class="lbl sm b" text-anchor="middle">{lab}</text>')
        l1, l2 = name.split("|")
        g.append(f'<text x="{cx:.1f}" y="{h - 46}" class="lbl sm" text-anchor="middle" style="font-size:13px">{l1}</text>')
        g.append(f'<text x="{cx:.1f}" y="{h - 32}" class="lbl sm m" text-anchor="middle" style="font-size:12px">{l2}</text>')
        if i < len(steps) - 1:
            nx = L + pw / len(steps) * (i + 1.5)
            g.append(f'<line x1="{cx + bw / 2:.1f}" y1="{Y(b):.1f}" x2="{nx - bw / 2:.1f}" y2="{Y(b):.1f}" stroke="{MUTED}" stroke-dasharray="3 3"/>')
    g.append(f'<text x="{L + pw / 2:.1f}" y="{h - 10}" class="lbl sm" text-anchor="middle">최종 {M["G"][run]:.2f}% (SID 합계 +{M["G"][run] - base:.2f}%p)</text>')
    g.append("</svg>")
    return "\n".join(g)


def seedrow(name, key, runs=("H", "R")):
    cells = []
    for r in runs:
        v = SEEDS[key].get(r)
        cells.append(f'<td class="n">{" / ".join(f"{x:.2f}" for x in v)}</td><td class="n"><b>{mean(v):.2f}</b></td>' if v else '<td></td><td></td>')
    return f"<tr><td>{name}</td>{''.join(cells)}</tr>"


single = hbars([("무작위 (후보 5개 중 아무거나)", 20.00, ""),
                ("공개 TIGER 단독 (우리 설정)", M["TIGER"]["H"], "AUC 0.509"),
                ("오리지널 NRMS 단독 (제목 단어)", M["NRMS"]["H"], "AUC 0.561"),
                ("SID Transformer 단독", TRANS["H"], ""),
                ("인기 + 나이만 (모델 없음)", POPAGE12["H"], "12시간 창"),
                ("NRMS + 인기 + 나이", NRMS_PA, ""),
                ("A: SID Transformer + 인기 + 나이", M["A"]["H"], ""),
                ("C: A + 사건 매칭(아이디어 2)", M["C"]["H"], ""),
                ("G (최종): C의 Transformer 점수에 레벨 가중치", M["G"]["H"], "")],
               hl=("SID Transformer 단독", "G (최종): C의 Transformer 점수에 레벨 가중치"))

head = (REPO / "reports/NRMS_동작방식_적용계획.html").read_text(encoding="utf-8")
head = head[: head.index("<main>")].replace("<title>NRMS 동작 방식</title>", "<title>v2 최종 결과</title>")
dH, dR = M["G"]["H"] - POPAGE12["H"], M["G"]["R"] - POPAGE12["R"]
body = f"""<main>
<h1>EB-NeRD v2 최종 결과 정리</h1>
<p class="sub">SID 추천 (H · R) · 교수님 11/26 과제 ①~④와 추가 실험 · test Top-1은 seed 42 · 123 · 2026 평균 · 2026-11-27</p>

<div class="box1"><b>한눈에</b>
<ul style="margin:6px 0 0 0">
<li><b>최종 조합</b> = SID 레벨 가중치(c1 + 0.5·c2 + 약 0.05·c3) + 인기도(직전 12시간) + 나이 + 아이디어 2(사건 매칭) → <b>test Top-1 H {M["G"]["H"]:.2f}% · R {M["G"]["R"]:.2f}%</b>.</li>
<li><b>단독 모델</b>로는 우리 SID Transformer({TRANS["H"]:.2f}%)가 오리지널 NRMS({M["NRMS"]["H"]:.2f}%)보다 +2.6%p, 공개 TIGER({M["TIGER"]["H"]:.2f}%)보다 +7.5%p 높다.</li>
<li>EB-NeRD는 <b>인기도 · 최신성만으로 {POPAGE12["H"]:.2f}%</b>가 나올 만큼 강하다. 그 위에 <b>SID는 +{dH:.2f}%p(H) · +{dR:.2f}%p(R)</b>를 더하고, 같은 자리에서 <b>NRMS는 +{NRMS_PA - POPAGE12["H"]:.2f}%p</b>만 더한다.</li>
<li>효과 있던 것: 인기도 창 12시간, 아이디어 2, 레벨 가중치. 효과 없던 것: 아이디어 1과 그 개선(①·④), 전체 history, 오래된 history 분할 매칭.</li>
</ul></div>

<h2>0. 용어와 기호</h2>
<div class="tbl"><table>
<tr><th>이름</th><th>뜻</th></tr>
<tr><td>인기 (인기도)</td><td>후보 기사가 노출 직전 <b>12시간</b> 동안 받은 클릭 수 (ln(1 + 클릭 수)). 모든 사용자에게 같은 값</td></tr>
<tr><td>나이 (최신성)</td><td>후보 기사가 발행된 뒤 지난 시간 (ln(1 + 시간)). 모든 사용자에게 같은 값</td></tr>
<tr><td>SID Transformer 점수</td><td>우리 Transformer가 후보의 SID를 생성할 확률: log P(c1) + log P(c2 | c1) + log P(c3 | c1, c2)</td></tr>
<tr><td>사건 매칭 (아이디어 2)</td><td>사용자의 최근 클릭 50개에서 사건 (c1, c2)별 비율을 세고, 후보 기사의 사건이 그 안에서 차지하는 비율을 점수로 더함. 같은 사건이 없으면 같은 카테고리 비율 × 0.2</td></tr>
<tr><td>레벨 가중치</td><td>Transformer 점수의 세 부분을 다르게 섞음: log P(c1) + <b>a2</b> · log P(c2 | c1) + <b>a3</b> · log P(c3 | c1, c2). 고른 값 a2 ≈ 0.5, a3 ≈ 0.05 (원래는 둘 다 1)</td></tr>
<tr><td>사건 인기도 (아이디어 1)</td><td>후보와 같은 사건 (c1, c2)의 기사들이 직전 12시간에 받은 클릭 수</td></tr>
</table></div>
<div class="tbl"><table>
<tr><th>기호</th><th>점수 구성</th></tr>
<tr><td>A</td><td>SID Transformer 점수 + 인기 + 나이</td></tr>
<tr><td>C</td><td>A + 사건 매칭 (아이디어 2)</td></tr>
<tr><td>G0</td><td>레벨 가중치를 준 Transformer 점수 + 인기 + 나이 (사건 매칭 없음)</td></tr>
<tr class="hl"><td><b>G (최종)</b></td><td><b>레벨 가중치를 준 Transformer 점수 + 인기 + 나이 + 사건 매칭</b></td></tr>
<tr><td>B · F1 · F4</td><td>아이디어 1과 그 개선을 더한 것 (효과 없음, 3절)</td></tr>
<tr><td>E</td><td>C의 사건 매칭을 최근 50개 + 그 이전 history로 나눈 것 (효과 없음, 3절)</td></tr>
</table></div>
<p>모든 가중치(인기 λ, 나이 μ, 매칭 c, a2, a3 등)는 validation 앞 절반에서 고르고 test에는 한 번만 적용했다. 재학습은 없다.</p>

<h2>1. 모델 비교</h2>
<div class="fig">{single}
<p class="cap"><b>그림 1.</b> test Top-1 (H, 3-seed 평균, 인기도 창 12시간). 위 네 줄은 <b>모델 단독</b>, 아래 다섯 줄은 <b>인기 · 나이와 더한 것</b>(기호는 0절). NRMS는 H의 1pos4neg 행으로 평가했다(R과 약 0.1% 다름). 막대에 마우스를 올리면 값이 보인다.</p></div>

<div class="tbl"><table>
<tr><th>모델</th><th class="n">H</th><th class="n">R</th><th class="n">V1</th><th>비고</th></tr>
<tr><td>무작위</td><td class="n">20.00%</td><td class="n">20.00%</td><td class="n">20.00%</td><td>후보 5개</td></tr>
<tr><td>공개 TIGER (우리 Transformer 설정 그대로)</td><td class="n">{M["TIGER"]["H"]:.2f}%</td><td class="n">{M["TIGER"]["R"]:.2f}%</td><td class="n">{M["TIGER"]["V1"]:.2f}%</td><td>정답 SID 생성 학습, best epoch 1</td></tr>
<tr><td>오리지널 NRMS (Microsoft Recommenders, fastText)</td><td class="n" colspan="2" style="text-align:center">{M["NRMS"]["H"]:.2f}% (H 행)</td><td></td><td>lr 2e-4 · dropout 0.2 (그리드 9개 중 선택), AUC 0.561</td></tr>
<tr class="hl"><td>우리 SID Transformer</td><td class="n">{TRANS["H"]:.2f}%</td><td class="n">{TRANS["R"]:.2f}%</td><td class="n">{TRANS["V1"]:.2f}%</td><td>후보 5개 중 고르기(listwise) 학습</td></tr>
<tr><td>인기 + 나이만 (12시간 창)</td><td class="n">{POPAGE12["H"]:.2f}%</td><td class="n">{POPAGE12["R"]:.2f}%</td><td></td><td>모델 없음</td></tr>
<tr><td>NRMS + 인기 + 나이</td><td class="n" colspan="2" style="text-align:center">{NRMS_PA:.2f}% (H 행)</td><td></td><td></td></tr>
<tr><td>A. SID Transformer + 인기 + 나이</td><td class="n">{M["A"]["H"]:.2f}%</td><td class="n">{M["A"]["R"]:.2f}%</td><td></td><td></td></tr>
<tr><td>C. A + 아이디어 2</td><td class="n">{M["C"]["H"]:.2f}%</td><td class="n">{M["C"]["R"]:.2f}%</td><td></td><td></td></tr>
<tr class="hl"><td><b>G. 최종 (레벨 가중치 + 인기 + 나이 + 아이디어 2)</b></td><td class="n"><b>{M["G"]["H"]:.2f}%</b></td><td class="n"><b>{M["G"]["R"]:.2f}%</b></td><td></td><td>AUC H {OTHER["G"]["H"][0]:.4f} · R {OTHER["G"]["R"][0]:.4f}</td></tr>
</table></div>

<h3>다른 지표 (3-seed)</h3>
<div class="tbl"><table>
<tr><th></th><th class="n">H AUC</th><th class="n">H MRR</th><th class="n">H nDCG@5</th><th class="n">R AUC</th><th class="n">R MRR</th><th class="n">R nDCG@5</th></tr>
""" + "".join(f'<tr><td>{n}</td>' + "".join(f'<td class="n">{x:.4f}</td>' for x in OTHER[k]["H"] + OTHER[k]["R"]) + "</tr>"
              for n, k in [("A", "A"), ("C", "C"), ("G (최종)", "G")]) + f"""
</table></div>

<h2>2. SID가 보태는 몫</h2>
<p>같은 test 행, 같은 인기도 창(12시간)에서 <b>SID를 전혀 안 쓴 점수(인기 + 나이)</b>와 비교한다. 인기도와 나이는 SID를 쓰지 않는다.</p>
<div class="fig">
{waterfall("H")}
<div style="height:10px"></div>
{waterfall("R")}
<p class="cap"><b>그림 2.</b> SID를 안 쓰는 "인기 + 나이"(회색)에서 시작해, SID를 쓰는 부분을 하나씩 더할 때 오르는 만큼(파랑)을 쌓았다(test Top-1 %, 3-seed). ① Transformer 점수를 더하면 A, ② 사건 매칭을 더하면 C, ③ Transformer 점수를 레벨 가중치로 다시 섞으면 G. 더하는 순서에 따라 각 몫은 조금 달라질 수 있고 합계는 같다.</p></div>
<div class="tbl"><table>
<tr><th>인기 + 나이 위에 더한 것 (12시간 창)</th><th class="n">H</th><th class="n">R</th></tr>
<tr><td>오리지널 NRMS (제목 단어)</td><td class="n">+{NRMS_PA - POPAGE12["H"]:.2f}%p</td><td class="n">(NRMS는 하나, H 행)</td></tr>
<tr><td>SID Transformer</td><td class="n">+{M["A"]["H"] - POPAGE12["H"]:.2f}%p</td><td class="n">+{M["A"]["R"] - POPAGE12["R"]:.2f}%p</td></tr>
<tr class="hl"><td><b>SID 전부 (Transformer + 아이디어 2 + 레벨 가중치)</b></td><td class="n"><b>+{dH:.2f}%p</b></td><td class="n"><b>+{dR:.2f}%p</b></td></tr>
</table></div>
<ul>
<li>상대적으로 약 4% 향상(43.9% → 45.7 ~ 45.8%). test 약 12만 행의 Top-1 표준오차는 약 0.14%p라 +1.8%p는 그 13배이고, seed 3개 · H · R 모두에서 올랐다.</li>
<li><b>같은 자리에 NRMS를 넣으면 +0.13%p</b>뿐이다. 이 데이터에서는 표준 텍스트 모델도 인기도 위에 거의 보태지 못하는데, SID는 Transformer만으로 약 7배, 전체로 약 14배를 보탠다.</li>
<li>c1은 기사 카테고리 그대로이므로 SID의 몫 일부는 카테고리 정보에서 온다.</li>
</ul>

<h2>3. 무엇이 도움이 되었고 무엇이 아니었나</h2>
<div class="tbl"><table>
<tr><th>시도</th><th>비교</th><th class="n">H</th><th class="n">R</th><th>판단</th></tr>
<tr class="hl"><td>인기도 창 24 → 12시간</td><td>A (24h → 12h)</td><td class="n">{A24["H"]:.2f} → {M["A"]["H"]:.2f} (+{M["A"]["H"] - A24["H"]:.2f})</td><td class="n">{A24["R"]:.2f} → {M["A"]["R"]:.2f} (+{M["A"]["R"] - A24["R"]:.2f})</td><td>도움 · validation 최고</td></tr>
<tr class="hl"><td>아이디어 2 (history 사건 매칭)</td><td>A → C</td><td class="n">+{M["C"]["H"] - M["A"]["H"]:.2f}</td><td class="n">+{M["C"]["R"] - M["A"]["R"]:.2f}</td><td>도움 · seed 6번 모두 상승</td></tr>
<tr class="hl"><td>레벨 가중치 (c1 · c2 · c3)</td><td>C → G</td><td class="n">+{M["G"]["H"] - M["C"]["H"]:.2f}</td><td class="n">+{M["G"]["R"] - M["C"]["R"]:.2f}</td><td>도움 · 6번 모두 상승</td></tr>
<tr><td>레벨 가중치만 (아이디어 2 없이)</td><td>A → G0</td><td class="n">+{M["G0"]["H"] - M["A"]["H"]:.2f}</td><td class="n">+{M["G0"]["R"] - M["A"]["R"]:.2f}</td><td>아이디어 2와 비슷한 크기, 둘을 합치면 더 오름</td></tr>
<tr><td>아이디어 1 (사건 인기도)</td><td>A → B (24h)</td><td class="n">0</td><td class="n">−0.13</td><td>효과 없음 (기사 인기도와 겹침)</td></tr>
<tr><td>아이디어 1 개선 ① 자기 클릭 뺀 사건 인기</td><td>C → F1</td><td class="n">0</td><td class="n">0</td><td>6번 모두 가중치 0 선택</td></tr>
<tr><td>아이디어 1 개선 ④ 사건 인기 × 매칭</td><td>C → F4</td><td class="n">{M["F4"]["H"] - M["C"]["H"]:+.2f}</td><td class="n">{M["F4"]["R"] - M["C"]["R"]:+.2f}</td><td>효과 없음</td></tr>
<tr><td>매칭에 전체 history (평균 300개 이상)</td><td>최근 50개 대비 (seed 42, 24h)</td><td class="n">−0.41</td><td class="n">−0.40</td><td>오히려 낮음 (validation도 낮음)</td></tr>
<tr><td>최근 50개 + 이전 history 분할 매칭</td><td>C → E</td><td class="n">{M["E"]["H"] - M["C"]["H"]:+.2f}</td><td class="n">{M["E"]["R"] - M["C"]["R"]:+.2f}</td><td>오차 수준</td></tr>
<tr><td>인기 · 나이를 학습에 넣기 (joint)</td><td>사후 결합 대비</td><td class="n" colspan="2" style="text-align:center">더 낮음</td><td>사후 결합 유지</td></tr>
</table></div>

<h2>4. 고른 가중치가 말해 주는 것</h2>
<div class="tbl"><table>
<tr><th>값 (validation으로 선택)</th><th>뽑힌 값</th><th>뜻</th></tr>
<tr><td>인기도 창</td><td>12시간</td><td>기사는 발행 후 12시간에 평생 클릭의 91%를 받는다. 3시간은 너무 짧아 0 · 동점이 많고, 24시간 이상은 이미 식은 기사까지 센다.</td></tr>
<tr><td>나이 가중치 μ</td><td>12시간 창의 A에서 −0.2 ~ 0.2 (24시간 창에서는 −1 ~ −2)</td><td>창을 줄이자 "새 기사 우대"를 인기도 항이 맡아 나이 항의 역할이 거의 없어졌다.</td></tr>
<tr><td>아이디어 2의 τ</td><td>∞ 또는 720시간</td><td>최근 클릭에 더 큰 가중치를 줄 필요가 없다. 사용자의 꾸준한 취향이 맞는다. (MIND에는 클릭 시각이 없으므로 τ = ∞이면 두 데이터셋에 같은 정의를 쓸 수 있다.)</td></tr>
<tr><td>아이디어 2의 ν</td><td>0.2 (모든 seed)</td><td>같은 사건이 없을 때 같은 카테고리를 조금 쳐준다.</td></tr>
<tr><td>레벨 가중치 a2 · a3</td><td>a2 0.25 ~ 1 (주로 0.5), a3 0.05 ~ 0.1</td><td>c2는 절반만, <b>c3는 사실상 버린다</b>. c3는 순위를 매기는 데 잡음에 가깝다.</td></tr>
</table></div>

<h2>5. H와 R</h2>
<p>최종 조합 기준 H {M["G"]["H"]:.2f}% · R {M["G"]["R"]:.2f}%로 차이가 0.13%p이다. 아이디어 2만 넣었을 때(24시간 창)는 H가 seed 3개 모두 조금 높았고(c2 코드 사용 H 128개 vs R 59개), 12시간 창과 레벨 가중치를 넣은 뒤에는 R이 조금 높다. <b>두 초기화 방식의 성능 차이는 오차 수준</b>이라 성능만으로는 고르기 어렵다.</p>
<div class="tbl"><table>
<tr><th>seed 3개 사이 편차</th><th class="n">H 범위 · 표준편차</th><th class="n">R 범위 · 표준편차</th></tr>
<tr><td>A</td><td class="n">0.38 · 0.19</td><td class="n">0.11 · 0.06</td></tr>
<tr><td>C</td><td class="n">0.36 · 0.18</td><td class="n">0.06 · 0.03</td></tr>
<tr><td>G0</td><td class="n">0.11 · 0.06</td><td class="n">0.19 · 0.10</td></tr>
<tr class="hl"><td>G (최종)</td><td class="n">0.16 · 0.09</td><td class="n">0.35 · 0.20</td></tr>
<tr><td>공개 TIGER</td><td class="n">0.30</td><td class="n">0.78</td></tr>
</table></div>
<p>범위 = 최대 − 최소(%p). A · C에서는 R이 더 안정적이고, G에서는 R의 seed 42만 낮다(45.61%, 그 seed에서 a2 = 1 선택, 나머지는 0.5). 편차는 모두 표준편차 0.2%p 이하로 test 크기에서 오는 오차(약 0.14%p)와 비슷하다.</p>

<h2>6. 왜 인기도가 이렇게 강한가 (데이터)</h2>
<ul>
<li>test 정답 기사는 노출 시점에 나온 지 <b>중앙값 3.2시간</b>이고, 마지막 클릭이 <b>중앙값 0.9분 전</b>이다. 지금 막 클릭이 몰리는 기사이다.</li>
<li>기사는 발행 후 3시간에 평생 클릭의 51%, 12시간에 91%를 받는다(반감기 중앙값 2.3시간).</li>
<li>test 클릭의 98%는 train 기간에 한 번도 클릭되지 않은 기사를 향한다.</li>
<li>자세한 분석: <a href="test기사_클릭수명_분석.html">test 기사 클릭 수명 분석</a>, 과정: <a href="인기도창_아이디어_정리.html">인기도 창과 아이디어 정리</a>, NRMS 설명: <a href="NRMS_동작방식_적용계획.html">NRMS 동작 방식</a></li>
</ul>

<h2>부록 A. seed별 test Top-1 (42 / 123 / 2026)</h2>
<div class="tbl"><table>
<tr><th></th><th class="n">H</th><th class="n">H 평균</th><th class="n">R</th><th class="n">R 평균</th></tr>
{seedrow("A. Transformer + 인기 + 나이 (12h)", "A")}
{seedrow("C. A + 아이디어 2", "C")}
{seedrow("G0. 레벨 가중치 + 인기 + 나이", "G0")}
{seedrow("G. 최종", "G")}
{seedrow("E. 분할 매칭", "E")}
{seedrow("F4. C + 사건 인기 × 매칭", "F4")}
{seedrow("공개 TIGER (우리 설정)", "TIGER")}
{seedrow("오리지널 NRMS (H 행)", "NRMS", ("H",))}
</table></div>

<h2>부록 B. 설정과 출처</h2>
<div class="tbl"><table>
<tr><th>항목</th><th>내용</th></tr>
<tr><td>가중치 고르는 규칙</td><td>모든 결합 가중치(λ, μ, τ, ν, c, a2, a3, 창)는 validation 앞 절반 Top-1로 고르고 test에는 한 번만 적용. seed별 · H/R별로 따로 고름. 재학습 없음.</td></tr>
<tr><td>지표</td><td>후보 5개 중 정답 1개, 동점은 기대값 (popularity_fusion.metrics)</td></tr>
<tr><td>최종 조합 실행</td><td><code>surge_fusion.py --runs h r --seed S --max-history 50 --wide-grid --window-hours 12 --level-weights</code> (결과 surge_fusion_seed*_wide_w12_lvl.json)</td></tr>
<tr><td>아이디어 1 개선 · 분할 매칭</td><td><code>--idea1-variants</code> (…_w12_i1v.json), <code>--split-history</code> (…_w12_split.json)</td></tr>
<tr><td>창 비교 · NRMS + 인기 + 나이</td><td><code>popularity_window.py</code> (analysis/popularity_window.json, analysis/nrms_window/)</td></tr>
<tr><td>NRMS</td><td><code>9_nrms.sh</code> → nrms/h/summary.csv (Microsoft Recommenders @cc47866, 그리드 lr × dropout 9개)</td></tr>
<tr><td>TIGER</td><td><code>7_tiger_reference.sh CFG=v1</code> → tiger/*_v1cfg</td></tr>
</table></div>
</main></body></html>
"""
OUT.write_text(head + body, encoding="utf-8")
print("저장:", OUT)
print({k: {r: round(v, 2) for r, v in d.items()} for k, d in M.items()})
