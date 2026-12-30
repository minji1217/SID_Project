import numpy as np, html, sys, os

OUT = sys.argv[1]
rng = np.random.default_rng(int(os.environ.get("SEED", 7)))
WS = float(os.environ.get("WS", 1)); WVS = float(os.environ.get("WVS", 1))
def W(*shape):
    return np.round(rng.uniform(-WS, WS, size=shape), 1)

# ---------------- example data (설명용) ----------------
AX = ["사고", "장소", "스포츠"]
WV = {
    "brand": [1.0, 0.0, 0.0], "i": [0.1, 0.1, 0.1], "aarhus": [0.0, 1.0, 0.0], "havn": [0.3, 0.8, 0.0],
    "storm": [0.8, 0.1, 0.0], "rammer": [0.6, 0.0, 0.1],
    "fodbold": [0.0, 0.0, 1.0], "sejr": [0.1, 0.0, 0.8],
    "eksplosion": [0.9, 0.1, 0.0], "ved": [0.1, 0.1, 0.0],
    "finale": [0.0, 0.1, 0.9], "restaurant": [0.0, 0.4, 0.0], "åbner": [0.1, 0.1, 0.1],
    "vejret": [0.2, 0.2, 0.0], "valg": [0.1, 0.3, 0.1],
    "brandvæsen": [0.9, 0.2, 0.0], "rykkede": [0.3, 0.0, 0.1], "ud": [0.1, 0.0, 0.0],
    "skibe": [0.2, 0.6, 0.0], "ramt": [0.6, 0.0, 0.0], "spillerne": [0.0, 0.0, 0.9],
    "jublede": [0.0, 0.0, 0.6], "kokken": [0.0, 0.3, 0.0], "politi": [0.7, 0.2, 0.0],
    "regn": [0.2, 0.2, 0.0], "stemmer": [0.1, 0.2, 0.2],
}
KO = {"brand": "화재", "i": "~에서", "aarhus": "오르후스", "havn": "항구", "storm": "폭풍", "rammer": "강타",
      "fodbold": "축구", "sejr": "승리", "eksplosion": "폭발", "ved": "~옆", "finale": "결승", "restaurant": "식당",
      "åbner": "개업", "vejret": "날씨", "valg": "선거"}
ARTS = {
    # id: (title, body, category, subcategory, 설명)
    "H1": ("brand i aarhus havn", "brandvæsen rykkede ud til havn", "nyheder", "krimi", "오르후스 항구 화재"),
    "H2": ("storm rammer havn", "skibe ramt i havn", "nyheder", "vejr", "폭풍이 항구 강타"),
    "H3": ("fodbold sejr i aarhus", "spillerne jublede", "sport", "fodbold", "오르후스 축구 승리"),
    "C1": ("eksplosion ved havn", "politi rykkede ud til havn", "nyheder", "krimi", "항구 옆 폭발 (정답)"),
    "C2": ("fodbold finale", "spillerne jublede", "sport", "fodbold", "축구 결승"),
    "C3": ("restaurant åbner i aarhus", "kokken åbner", "underholdning", "mad", "오르후스 식당 개업"),
    "C4": ("vejret i aarhus", "regn i aarhus", "nyheder", "vejr", "오르후스 날씨"),
    "C5": ("valg i aarhus", "stemmer i aarhus", "nyheder", "politik", "오르후스 선거"),
}
WV["til"] = [0.05, 0.05, 0.05]
HIST, CAND = ["H1", "H2", "H3"], ["C1", "C2", "C3", "C4", "C5"]
def emb(text): return WVS * np.array([WV[w] for w in text.split()])

def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True)); return e / e.sum(axis=axis, keepdims=True)
def relu(x): return np.maximum(x, 0)

# ---------------- NRMS ----------------
H, D = 2, 2  # head 2개 x 2차원 -> 4
nWQ, nWK, nWV = [W(3, D) for _ in range(H)], [W(3, D) for _ in range(H)], [W(3, D) for _ in range(H)]
aW, ab, aq = W(4, 3), W(3), W(3)        # 단어 additive attention (hidden 3)
uWQ, uWK, uWV = [W(4, D) for _ in range(H)], [W(4, D) for _ in range(H)], [W(4, D) for _ in range(H)]
uaW, uab, uaq = W(4, 3), W(3), W(3)

def mhsa(X, WQ, WK, WV):
    outs, det = [], []
    for h in range(H):
        Q, K, V = X @ WQ[h], X @ WK[h], X @ WV[h]
        S = Q @ K.T; Ss = S / np.sqrt(D); A = softmax(Ss, 1); O = A @ V
        outs.append(O); det.append(dict(Q=Q, K=K, V=V, S=S, Ss=Ss, A=A, O=O))
    return np.concatenate(outs, 1), det
def addatt(X, Wm, b, q):
    T = np.tanh(X @ Wm + b); a = T @ q; al = softmax(a); return al @ X, dict(T=T, a=a, al=al)

def nrms_news(title):
    X = emb(title); Hc, det = mhsa(X, nWQ, nWK, nWV); r, at = addatt(Hc, aW, ab, aq)
    return r, dict(X=X, Hc=Hc, det=det, at=at)
nr = {k: nrms_news(ARTS[k][0]) for k in ARTS}
R = np.array([nr[k][0] for k in HIST])
Ru, udet = mhsa(R, uWQ, uWK, uWV)
u_n, uat = addatt(Ru, uaW, uab, uaq)
sc_n = np.array([u_n @ nr[k][0] for k in CAND]); p_n = softmax(sc_n)

# ---------------- NAML ----------------
F = 4  # 필터 4개 -> 4차원
tF, tb = W(F, 3, 3), W(F)    # 제목 CNN: 필터 x (왼,가운데,오른) x 3차원
bF, bb = W(F, 3, 3), W(F)    # 본문 CNN
twW, twb, twq = W(F, 3), W(3), W(3)
bwW, bwb, bwq = W(F, 3), W(3), W(3)
CATS = ["nyheder", "sport", "underholdning"]; SUBS = ["krimi", "vejr", "fodbold", "mad", "politik"]
catE = {c: W(2) for c in CATS}; subE = {s: W(2) for s in SUBS}
cW, cb, sW, sb = W(2, F), W(F), W(2, F), W(F)
vW, vb, vq = W(F, 3), W(3), W(3)
nuW, nub, nuq = W(F, 3), W(3), W(3)

def cnn(X, Fw, b):
    P = np.vstack([np.zeros(3), X, np.zeros(3)])
    out = np.array([[relu((Fw[f] * P[i:i + 3]).sum() + b[f]) for f in range(F)] for i in range(len(X))])
    raw = np.array([[(Fw[f] * P[i:i + 3]).sum() + b[f] for f in range(F)] for i in range(len(X))])
    return out, raw, P
def naml_news(k):
    t, bd, c, s, _ = ARTS[k]
    Xt, Xb = emb(t), emb(bd)
    Ct, Ct_raw, Pt = cnn(Xt, tF, tb); rt, ta = addatt(Ct, twW, twb, twq)
    Cb, Cb_raw, Pb = cnn(Xb, bF, bb); rb, ba = addatt(Cb, bwW, bwb, bwq)
    rc_raw = catE[c] @ cW + cb; rc = relu(rc_raw)
    rs_raw = subE[s] @ sW + sb; rs = relu(rs_raw)
    Vw = np.vstack([rt, rb, rc, rs]); r, va = addatt(Vw, vW, vb, vq)
    return r, dict(Xt=Xt, Xb=Xb, Ct=Ct, Ct_raw=Ct_raw, Pt=Pt, rt=rt, ta=ta, Cb=Cb, rb=rb, ba=ba,
                   rc_raw=rc_raw, rc=rc, rs_raw=rs_raw, rs=rs, Vw=Vw, va=va)
na = {k: naml_news(k) for k in ARTS}
RA = np.array([na[k][0] for k in HIST])
u_a, nuat = addatt(RA, nuW, nub, nuq)
sc_a = np.array([u_a @ na[k][0] for k in CAND]); p_a = softmax(sc_a)

# ---------------- rendering helpers ----------------
def f(x, d=2):
    s = f"{x:.{d}f}"
    return "0.00" if s in ("-0.00", "-0.0") else s
def cell(v, vmax):
    a = min(abs(v) / vmax, 1) if vmax else 0
    col = f"rgba(42,120,214,{0.08 + 0.55 * a:.2f})" if v >= 0 else f"rgba(217,121,43,{0.08 + 0.55 * a:.2f})"
    return f'<td class="n" style="background:{col}">{f(v)}</td>'
def mat(M, rows, cols, title=None, d=2, hl_row=None):
    M = np.atleast_2d(M); vmax = np.abs(M).max() or 1
    h = '<div class="mat">' + (f'<div class="mt">{title}</div>' if title else '') + '<table><tr><th></th>'
    h += ''.join(f'<th>{html.escape(c)}</th>' for c in cols) + '</tr>'
    for i, r in enumerate(rows):
        cls = ' class="hl"' if hl_row == i else ''
        h += f'<tr{cls}><th>{html.escape(r)}</th>' + ''.join(cell(M[i, j], vmax) for j in range(M.shape[1])) + '</tr>'
    return h + '</table></div>'
def vec(v, cols, title):
    return mat(np.atleast_2d(v), [""], cols, title)
def bars(vals, labels, title, colors=None, fmt=3):
    w = 520; h = 30 * len(vals) + 34; mx = max(vals)
    s = f'<svg class="bars" viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}"><text x="0" y="16" class="bt">{html.escape(title)}</text>'
    for i, (v, l) in enumerate(zip(vals, labels)):
        y = 28 + i * 30; bw = 300 * v / mx if mx else 0
        c = (colors[i] if colors else "#7d5cc7")
        s += f'<text x="0" y="{y + 15}" class="bl">{html.escape(l)}</text><rect x="150" y="{y}" width="{bw:.1f}" height="20" rx="4" fill="{c}"/><text x="{156 + bw:.1f}" y="{y + 15}" class="bv">{v:.{fmt}f}</text>'
    return s + '</svg>'
D2 = ["d1", "d2"]; D4 = ["1", "2", "3", "4"]

def words(t): return t.split()
def section(sid, num, color, title, summ, flow, body):
    chips = ''.join(f'<li>{x}</li>' for x in flow)
    return f'''<section class="band" id="{sid}" style="--k:{color}"><div class="wrap">
<div class="head"><div class="num">{num}</div><div><h2>{title}</h2><p class="sum">{summ}</p><ul class="flow">{chips}</ul></div></div>
{body}</div></section>'''
def fig(inner, cap):
    return f'<figure><div class="figin">{inner}</div><figcaption>{cap}</figcaption></figure>'

parts = []
# ---------- section 0: data ----------
rows0 = ''.join(f'<tr><td><b>{k}</b></td><td>{"읽은 기사" if k in HIST else ("후보 · 정답" if k == "C1" else "후보 · 오답")}</td><td><code>{ARTS[k][0]}</code></td><td><code>{ARTS[k][1]}</code></td><td>{ARTS[k][2]} · {ARTS[k][3]}</td><td>{ARTS[k][4]}</td></tr>' for k in ARTS)
wv_rows = list(WV.keys())
wv_tbl = mat(WVS * np.array([WV[w] for w in wv_rows]), [w + (f" ({KO[w]})" if w in KO else "") for w in wv_rows], AX, "단어 벡터 표 (3차원)")
parts.append(section("s0", "0", "#5b6577", "예시: 읽은 기사 3개, 후보 5개, 단어 벡터 3차원",
    "실제는 읽은 기사 50개 · 단어 300차원 · 기사 벡터 400차원이지만, 손으로 따라갈 수 있게 모두 줄였다. 계산 방법은 공개 코드와 같다. 단어 벡터의 세 칸에 '사고 · 장소 · 스포츠'라는 이름을 붙였지만, 실제 300칸에는 이름이 없다.",
    ["읽은 기사 50 → 3", "단어 300차원 → 3", "기사 · 사용자 400차원 → 4", "head 20×20 → 2×2", "필터 400 → 4"],
    f'<div class="tbl"><table class="plain"><tr><th>기사</th><th>역할</th><th>제목</th><th>본문 (NAML만)</th><th>카테고리 · 하위</th><th>뜻</th></tr>{rows0}</table></div>'
    + fig(wv_tbl, "<b>단어 벡터 표.</b> 실제로는 덴마크어 fastText 300차원으로 시작해 학습 중 바뀐다. 파란 칸은 양수, 주황 칸은 음수이고, 진할수록 크다.")))

# ---------- NRMS ----------
k0 = "H1"; r0, d0 = nr[k0]; wl = words(ARTS[k0][0])
det = d0["det"]
w_tbl = ''.join(mat(nWQ[h], AX, D2, f"head {h+1} · W<sub>Q</sub> (3×2)") + mat(nWK[h], AX, D2, f"head {h+1} · W<sub>K</sub>") + mat(nWV[h], AX, D2, f"head {h+1} · W<sub>V</sub>") for h in range(H))
parts.append(section("n1", "N1", "var(--c1)", "NRMS ① 제목 단어 → 숫자 표",
    f"H1 제목 <code>{ARTS[k0][0]}</code>을 단어 4개로 자르고, 단어마다 단어 벡터 표에서 한 줄씩 꺼낸다. 결과는 4 × 3 표(실제는 30 × 300).",
    ["자르기", "사전 번호", "표에서 한 줄씩"],
    fig(mat(d0["X"], wl, AX, "X: 제목 단어 4개 × 3차원"), "<b>입력 X.</b> 실제는 빈칸까지 30줄이고, 빈칸 줄도 학습되는 0번 단어 벡터다.")))
hd = det[0]
detail_i = 2  # aarhus row
calc = (f"Q<sub>aarhus</sub> = ({f(hd['Q'][2,0])}, {f(hd['Q'][2,1])}), "
        + " · ".join(f"K<sub>{w}</sub> = ({f(hd['K'][j,0])}, {f(hd['K'][j,1])})" for j, w in enumerate(wl)))
parts.append(section("n2", "N2", "var(--c1)", "NRMS ② 단어끼리 서로 참고 (multi-head self-attention)",
    "head마다 W<sub>Q</sub> · W<sub>K</sub> · W<sub>V</sub>(3×2)로 단어를 질문 · 열쇠 · 내용(각 2차원)으로 바꾼다. 질문 · 열쇠 내적 ÷ √2 → 줄마다 softmax → 비율 표(4×4). 비율대로 내용을 섞고, head 2개의 결과(각 2차원)를 이어 붙여 단어마다 4차원이 된다.",
    ["Q = X W<sub>Q</sub>", "Q K<sup>T</sup> ÷ √2", "softmax(줄마다)", "비율 × V", "head 이어 붙이기"],
    fig(f'<div class="row">{w_tbl}</div>', "<b>바꾸는 표 6개.</b> 학습되는 가중치이고, 모든 기사에 똑같이 쓴다. head마다 따로다 (실제는 300×20 표가 head 20개분).")
    + fig(f'<div class="row">{mat(hd["Q"], wl, D2, "head 1 · Q = X W<sub>Q</sub>")}{mat(hd["K"], wl, D2, "head 1 · K")}{mat(hd["V"], wl, D2, "head 1 · V")}</div>',
          f"<b>head 1의 질문 · 열쇠 · 내용.</b> 예: Q<sub>aarhus</sub> = X<sub>aarhus</sub> × W<sub>Q</sub> = (0, 2, 0) × W<sub>Q</sub> = 2 × (W<sub>Q</sub>의 둘째 줄) = ({f(hd['Q'][2,0])}, {f(hd['Q'][2,1])}).")
    + fig(f'<div class="row">{mat(hd["S"], wl, wl, "궁합 점수 Q K<sup>T</sup>", hl_row=2)}{mat(hd["Ss"], wl, wl, "÷ √2", hl_row=2)}{mat(hd["A"], wl, wl, "비율 표 = softmax(줄마다)", hl_row=2)}</div>',
          f"<b>head 1 비율 표.</b> 강조한 aarhus 줄: {calc}. 내적 → ÷ √2 → softmax 하면 aarhus가 brand · i · aarhus · havn을 {', '.join(f(x) for x in hd['A'][2])} 비율로 참고한다(합 1).")
    + fig(f'<div class="row">{mat(det[0]["O"], wl, D2, "head 1 결과 = 비율 × V")}{mat(det[1]["A"], wl, wl, "head 2 비율 표")}{mat(det[1]["O"], wl, D2, "head 2 결과")}{mat(d0["Hc"], wl, ["h1-1","h1-2","h2-1","h2-2"], "이어 붙임 (4×4)")}</div>',
          f"<b>head 2개 이어 붙이기.</b> aarhus의 head 1 결과 = {f(hd['A'][2,0])}×V<sub>brand</sub> + {f(hd['A'][2,1])}×V<sub>i</sub> + {f(hd['A'][2,2])}×V<sub>aarhus</sub> + {f(hd['A'][2,3])}×V<sub>havn</sub> = ({f(hd['O'][2,0])}, {f(hd['O'][2,1])}). head 2는 다른 표로 다른 비율을 만든다. 실제는 20개 × 20차원 = 400.")))
at = d0["at"]
parts.append(section("n3", "N3", "var(--c1)", "NRMS ③ 중요한 단어에 비중 → 기사 벡터 (additive attention)",
    "단어마다 점수 a = q · tanh(W h + b)를 매기고(W 4×3, b, q 3차원 · 실제는 400×200, 200), softmax로 비중 α를 만든 뒤 가중 평균한다.",
    ["tanh(W h + b)", "a = q · …", "α = softmax(a)", "r = Σ α h"],
    fig(f'<div class="row">{mat(aW, D4, ["1","2","3"], "W (4×3)")}{vec(ab, ["1","2","3"], "b")}{vec(aq, ["1","2","3"], "q")}{mat(at["T"], wl, ["1","2","3"], "tanh(W h + b)")}</div>',
        "<b>점수 계산 재료.</b> W · b · q는 학습되는 가중치이고 모든 기사에 같다.")
    + fig(f'<div class="row">{mat(np.c_[at["a"], at["al"]], wl, ["점수 a", "비중 α"], "단어 점수와 비중")}{bars(list(at["al"]), wl, "단어 비중 α (합 1)")}{vec(r0, D4, "H1 기사 벡터 r = Σ α h")}</div>',
        f"<b>기사 벡터.</b> r = " + " + ".join(f"{f(at['al'][i])}×h<sub>{w}</sub>" for i, w in enumerate(wl)) + f" = ({', '.join(f(x) for x in r0)}).")))
allr = np.array([nr[k][0] for k in ARTS])
parts.append(section("n4", "N4", "var(--c1)", "NRMS ④ 다른 기사도 같은 기계로",
    "읽은 기사 3개와 후보 5개를 모두 N1 – N3과 같은 가중치로 계산한다. 기사 인코더는 하나뿐이다.",
    ["같은 W<sub>Q</sub> · W<sub>K</sub> · W<sub>V</sub>", "같은 W · b · q"],
    fig(mat(allr, [f"{k} {ARTS[k][4]}" for k in ARTS], D4, "기사 벡터 8개 (각 4차원)"), "<b>기사 벡터.</b> H1은 N3에서 계산한 값과 같다.")))
ud = udet[0]
parts.append(section("n5", "N5", "var(--c1)", "NRMS ⑤ 읽은 기사끼리 서로 참고 (사용자 쪽 self-attention)",
    "N2와 똑같은 계산을 단어 대신 <b>읽은 기사 벡터</b>로 한다. 바꾸는 표는 4×2(실제 400×20)이고 따로 학습된다. 비율 표는 기사 × 기사(3×3, 실제 50×50).",
    ["R (3×4)", "Q K<sup>T</sup> ÷ √2", "softmax", "비율 × V", "head 이어 붙이기"],
    fig(f'<div class="row">{mat(R, HIST, D4, "R: 읽은 기사 3개")}{mat(uWQ[0], D4, D2, "head 1 · W<sub>Q</sub> (4×2)")}{mat(ud["Q"], HIST, D2, "head 1 · Q")}{mat(ud["K"], HIST, D2, "head 1 · K")}{mat(ud["V"], HIST, D2, "head 1 · V")}</div>',
        "<b>기사를 질문 · 열쇠 · 내용으로.</b> 계산 모양은 N2와 같다.")
    + fig(f'<div class="row">{mat(ud["Ss"], HIST, HIST, "head 1 · Q K<sup>T</sup> ÷ √2")}{mat(ud["A"], HIST, HIST, "head 1 비율 표")}{mat(udet[1]["A"], HIST, HIST, "head 2 비율 표")}{mat(Ru, HIST, ["h1-1","h1-2","h2-1","h2-2"], "이어 붙임 (3×4)")}</div>',
        f"<b>기사끼리 비율 표.</b> H1(화재)이 H1 · H2 · H3을 {', '.join(f(x) for x in ud['A'][0])} 비율로 참고한다(head 1). 순서 정보는 쓰지 않으므로 H1 – H3를 어떤 순서로 넣어도 기사마다의 결과와 최종 u가 같다.")))
parts.append(section("n6", "N6", "var(--c1)", "NRMS ⑥ 중요한 기사에 비중 → 사용자 벡터 u",
    "N3과 같은 additive attention을 기사 3개에 한다(가중치는 따로).",
    ["a = q · tanh(W h + b)", "α = softmax(a)", "u = Σ α h"],
    fig(f'<div class="row">{mat(np.c_[uat["a"], uat["al"]], HIST, ["점수 a", "비중 α"], "기사 점수와 비중")}{bars(list(uat["al"]), [f"{k} {ARTS[k][4]}" for k in HIST], "기사 비중 α", ["#e7b17f"]*3)}{vec(u_n, D4, "사용자 벡터 u")}</div>',
        "<b>사용자 벡터.</b> u = " + " + ".join(f"{f(uat['al'][i])}×h<sub>{k}</sub>" for i, k in enumerate(HIST)) + f" = ({', '.join(f(x) for x in u_n)}).")))
def score_sec(sid, num, color, name, u, rs, sc, p):
    rowsS = [f"{k} {ARTS[k][4]}" for k in CAND]
    calc1 = " + ".join(f"{f(u[i])}×{f(rs[0][i])}" for i in range(4))
    loss = -np.log(p[0])
    rank = int((sc > sc[0]).sum()) + 1
    return section(sid, num, color, f"{name} 점수 · 확률 · 손실",
        "후보 벡터와 u를 내적해 점수 5개를 만들고, softmax로 확률(합 100%)을 만든다. 손실은 −log(정답 확률)이다.",
        ["점수 = u · r", "softmax", "손실 = −log p<sub>정답</sub>"],
        fig(f'<div class="row">{mat(np.array(rs), rowsS, D4, "후보 벡터 5개")}{mat(np.c_[sc, p], rowsS, ["점수", "확률"], "내적과 softmax")}{bars(list(p), rowsS, "확률 (합 1)", ["#2a78d6"] + ["#9fb8ec"]*4)}</div>',
            f"<b>계산.</b> C1 점수 = {calc1} = {f(sc[0],3)}. 정답 C1의 확률 {f(p[0]*100,1)}% (5개 중 {rank}등), 손실 = −log {f(p[0],3)} = <b>{f(loss,3)}</b>. 학습은 이 손실이 작아지도록 위의 모든 가중치를 조금씩 고친다(32행마다 한 번)."))
parts.append(score_sec("n7", "N7", "var(--c1)", "NRMS ⑦", u_n, [nr[k][0] for k in CAND], sc_n, p_n))

# ---------- NAML ----------
k0 = "H1"; ra, dA = na[k0]; wl = words(ARTS[k0][0]); pl = ["(덧댄 0)"] + wl + ["(덧댄 0)"]
fw = "".join(mat(tF[ff], ["왼", "가운데", "오른"], AX, f"필터 {ff+1} (3×3) · b = {f(tb[ff],1)}") for ff in range(F))
i = 2; P = dA["Pt"]
terms = []
for j, pos in enumerate(["왼", "가운데", "오른"]):
    terms.append(f"({', '.join(f(x,1) for x in tF[0][j])})·({', '.join(f(x,1) for x in P[i + j])})")
c_detail = " + ".join(terms) + f" + ({f(tb[0],1)}) = {f(dA['Ct_raw'][i,0])}"
parts.append(section("a1", "A1", "var(--c3)", "NAML ① 제목 CNN: 창 3칸을 밀며 섞기",
    "같은 단어 벡터 표로 제목 X(4×3)를 만들고, 양 끝에 0 벡터를 한 칸씩 덧댄다. 필터마다 (왼 · 가운데 · 오른) 가중치 3줄 + 바이어스를 창 안의 세 단어에 곱해 더하고 ReLU. 필터 4개 → 자리마다 4차원(실제 400).",
    ["양 끝 0 덧대기", "필터 · 창 3칸", "+ b", "ReLU"],
    fig(f'<div class="row">{mat(P, pl, AX, "덧댄 입력 (6×3)")}{fw}</div>', "<b>필터 4개.</b> 학습되는 가중치이고, 모든 기사 · 모든 자리에 같다. 덧댄 0 칸은 학습되지 않는다.")
    + fig(f'<div class="row">{mat(dA["Ct_raw"], wl, ["f1","f2","f3","f4"], "ReLU 전", hl_row=2)}{mat(dA["Ct"], wl, ["f1","f2","f3","f4"], "CNN 출력 (ReLU 후)", hl_row=2)}</div>',
        f"<b>aarhus 자리 · 필터 1.</b> 창 = i · aarhus · havn. {c_detail} → ReLU → {f(dA['Ct'][i,0])}. 음수는 0이 된다.")))
ta = dA["ta"]
parts.append(section("a2", "A2", "var(--c3)", "NAML ② 제목 단어 비중 → r제목",
    "NRMS ③과 같은 additive attention(가중치는 따로)을 CNN 출력에 쓴다.",
    ["a = q · tanh(W c + b)", "α = softmax(a)", "r제목 = Σ α c"],
    fig(f'<div class="row">{mat(np.c_[ta["a"], ta["al"]], wl, ["점수 a", "비중 α"], "단어 점수와 비중")}{bars(list(ta["al"]), wl, "제목 단어 비중 α")}{vec(dA["rt"], D4, "r제목")}</div>',
        "<b>r제목.</b> = " + " + ".join(f"{f(ta['al'][j])}×c<sub>{w}</sub>" for j, w in enumerate(wl)) + ".")))
bl = words(ARTS[k0][1]); ba = dA["ba"]
parts.append(section("a3", "A3", "var(--c3)", "NAML ③ 본문도 같은 구조, 가중치는 따로 → r본문",
    f"본문 <code>{ARTS[k0][1]}</code>(5단어, 실제는 50칸)에 본문용 CNN 필터 4개와 본문용 단어 비중을 쓴다. 단어 벡터 표는 제목과 같이 쓴다.",
    ["단어 벡터 (같은 표)", "본문 CNN", "본문 단어 비중"],
    fig(f'<div class="row">{mat(dA["Xb"], bl, AX, "본문 X (5×3)")}{mat(dA["Cb"], bl, ["f1","f2","f3","f4"], "본문 CNN 출력")}{bars(list(ba["al"]), bl, "본문 단어 비중 α")}{vec(dA["rb"], D4, "r본문")}</div>',
        "<b>r본문.</b> 계산 방법은 A1 · A2와 같다.")))
c, s = ARTS[k0][2], ARTS[k0][3]
parts.append(section("a4", "A4", "var(--c3)", "NAML ④ 카테고리 · 하위 카테고리: 번호 → 벡터 → Dense",
    "번호로 카테고리 표에서 한 줄(2차원, 실제 100)을 꺼내고, Dense(2→4, ReLU)로 4차원(실제 400)으로 늘린다. 하위 카테고리도 같은 모양, 표와 Dense는 따로.",
    ["표에서 한 줄", "× W + b", "ReLU"],
    fig(f'<div class="row">{mat(np.array([catE[x] for x in CATS]), CATS, D2, "카테고리 표")}{mat(cW, D2, D4, "Dense W (2×4)")}{vec(cb, D4, "b")}{vec(dA["rc_raw"], D4, f"{c} → W·e+b")}{vec(dA["rc"], D4, "r카테 (ReLU)")}</div>',
        f"<b>r카테.</b> {c}의 줄 ({f(catE[c][0],1)}, {f(catE[c][1],1)})에 W를 곱하고 b를 더한 뒤 음수를 0으로. 같은 카테고리 기사는 모두 같은 r카테를 가진다.")
    + fig(f'<div class="row">{mat(np.array([subE[x] for x in SUBS]), SUBS, D2, "하위 카테고리 표")}{mat(sW, D2, D4, "Dense W")}{vec(sb, D4, "b")}{vec(dA["rs"], D4, f"r하위 ({s})")}</div>',
        "<b>r하위.</b> 우리 실행은 EB-NeRD 하위 카테고리 목록의 마지막 값을 쓴다.")))
va = dA["va"]; VL = ["제목", "본문", "카테고리", "하위 카테고리"]
parts.append(section("a5", "A5", "var(--c3)", "NAML ⑤ 네 관점에 비중 → 기사 벡터",
    "관점 벡터 4개(각 4차원)에 같은 작은 MLP(W 4×3, tanh, q)로 점수를 하나씩 매기고 softmax → 관점 비중. 가중 평균이 기사 벡터다.",
    ["점수 = q · tanh(W r + b)", "α = softmax (4개)", "r = Σ α r관점"],
    fig(f'<div class="row">{mat(dA["Vw"], VL, D4, "관점 벡터 4개")}{mat(np.c_[va["a"], va["al"]], VL, ["점수 a", "비중 α"], "관점 점수와 비중")}{bars(list(va["al"]), VL, "관점 비중 α (합 1)", ["#2a78d6", "#7fa8e6", "#56b886", "#8fd1ad"])}{vec(ra, D4, "H1 기사 벡터")}</div>',
        "<b>기사 벡터.</b> = " + " + ".join(f"{f(va['al'][j])}×r<sub>{VL[j]}</sub>" for j in range(4)) + f" = ({', '.join(f(x) for x in ra)}). 비중은 기사마다 새로 계산된다.")))
allA = np.array([na[k][0] for k in ARTS]); allV = np.array([na[k][1]["va"]["al"] for k in ARTS])
parts.append(section("a6", "A6", "var(--c3)", "NAML ⑥ 다른 기사도 같은 기계로 → 사용자 벡터 u",
    "기사 8개 모두 A1 – A5와 같은 가중치로 계산한다. 사용자 쪽은 기사끼리 참고하는 단계 없이 additive attention 한 번이다.",
    ["기사 인코더 (같은 것)", "a = q · tanh(W r + b)", "u = Σ α r"],
    fig(f'<div class="row">{mat(allV, [f"{k} {ARTS[k][4]}" for k in ARTS], VL, "기사별 관점 비중")}{mat(allA, list(ARTS), D4, "기사 벡터 8개")}</div>',
        "<b>관점 비중이 기사마다 다르다.</b> 같은 MLP인데 들어오는 관점 벡터가 달라서다.")
    + fig(f'<div class="row">{mat(np.c_[nuat["a"], nuat["al"]], HIST, ["점수 a", "비중 α"], "읽은 기사 점수와 비중")}{bars(list(nuat["al"]), [f"{k} {ARTS[k][4]}" for k in HIST], "기사 비중 α", ["#e7b17f"]*3)}{vec(u_a, D4, "사용자 벡터 u")}</div>',
        "<b>사용자 벡터.</b> u = " + " + ".join(f"{f(nuat['al'][j])}×r<sub>{k}</sub>" for j, k in enumerate(HIST)) + ".")))
parts.append(score_sec("a7", "A7", "var(--c3)", "NAML ⑦", u_a, [na[k][0] for k in CAND], sc_a, p_a))

# ---------- page ----------
route = ''.join(f'<a class="stop" href="#{sid}" style="--k:{c}"><i class="dot">{n}</i><b>{t}</b><span>{s}</span></a>' for sid, c, n, t, s in [
    ("n1", "var(--c1)", "N1", "단어 → 표", "제목 4×3"), ("n2", "var(--c1)", "N2", "단어끼리 참고", "head 2×2"),
    ("n3", "var(--c1)", "N3", "단어 비중", "→ 기사 벡터"), ("n5", "var(--c1)", "N5", "기사끼리 참고", "3×3 비율 표"),
    ("n7", "var(--c1)", "N7", "점수 · 손실", "내적 → softmax")])
route2 = ''.join(f'<a class="stop" href="#{sid}" style="--k:{c}"><i class="dot">{n}</i><b>{t}</b><span>{s}</span></a>' for sid, c, n, t, s in [
    ("a1", "var(--c3)", "A1", "제목 CNN", "창 3칸 · 필터 4"), ("a3", "var(--c3)", "A3", "본문 CNN", "따로 학습"),
    ("a4", "var(--c3)", "A4", "카테고리", "번호 → Dense"), ("a5", "var(--c3)", "A5", "관점 비중", "→ 기사 벡터"),
    ("a7", "var(--c3)", "A7", "점수 · 손실", "내적 → softmax")])
end = f'''<section class="band end"><div class="wrap"><h2>한 줄로 이으면</h2>
<p><b>NRMS</b>: 제목 단어 → (단어끼리 비율 표로 섞기) → 단어 비중 → 기사 벡터 → (읽은 기사끼리 비율 표로 섞기) → 기사 비중 → u → 후보와 내적 → softmax. 이 예시에서 정답 C1 확률 {f(p_n[0]*100,1)}%.</p>
<p><b>NAML</b>: 제목 · 본문 단어 → (CNN 창 3칸) → 단어 비중 → r제목 · r본문, 카테고리 · 하위 → Dense → r카테 · r하위 → 관점 비중 → 기사 벡터 → 기사 비중 → u → 내적 → softmax. 이 예시에서 정답 C1 확률 {f(p_a[0]*100,1)}%.</p>
<p class="note">가중치는 설명용으로 고른 값이라 확률 숫자 자체에는 뜻이 없다(두 모델의 우열과도 무관). 학습은 이 손실을 줄이도록 모든 가중치를 32행마다 조금씩 고친다. 학습 후에는 가중치가 고정되고, 비율 표 · 비중은 기사마다 새로 계산된다.</p>
<div class="tbl"><table class="plain"><tr><th></th><th>이 예시</th><th>공개 코드 실제</th></tr>
<tr><td>단어 벡터</td><td>3</td><td>300 (fastText)</td></tr><tr><td>제목 칸 · 본문 칸</td><td>4단어 · 5단어</td><td>30 · 50 (NAML 제목 칸 = 제목 + 부제목)</td></tr>
<tr><td>NRMS head</td><td>2 × 2 = 4</td><td>20 × 20 = 400</td></tr><tr><td>NAML CNN 필터 · 창</td><td>4 · 3</td><td>400 · 3</td></tr>
<tr><td>카테고리 벡터 → Dense</td><td>2 → 4</td><td>100 → 400</td></tr><tr><td>additive attention 은닉</td><td>3</td><td>200</td></tr>
<tr><td>읽은 기사 · 후보</td><td>3 · 5</td><td>50 · 5</td></tr></table></div>
</div></section>'''

CSS = """
:root{--bg:#fff;--ink:#14181f;--mute:#5b6577;--line:#e3e6eb;--deep:#1f3f99;--card:#f4f6f9;--c1:#2a78d6;--c3:#2f9e66}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 system-ui,-apple-system,"Apple SD Gothic Neo","Malgun Gothic","Pretendard",sans-serif;overflow-x:clip;word-break:keep-all}
.band{padding:clamp(22px,4vw,44px) max(4vw,16px)}
.wrap{max-width:1200px;margin:0 auto}
h1{font-size:clamp(28px,4vw,42px);line-height:1.15;font-weight:800;margin:0 0 12px}
.lead{font-size:17px;max-width:62em;margin:0}
.note{font-size:14px;color:var(--mute);margin-top:10px}
.rl{font-weight:700;margin:26px 0 4px;color:var(--k)}
.route{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));margin-top:10px;position:relative}
.route::before{content:"";position:absolute;left:10%;right:10%;top:22px;height:8px;border-radius:4px;background:var(--k)}
.stop{position:relative;text-align:center;text-decoration:none;color:var(--ink);padding:0 6px}
.dot{display:block;width:52px;height:52px;margin:0 auto 8px;border-radius:50%;background:var(--bg);border:8px solid var(--k);font-weight:800;line-height:36px;font-size:14px;font-style:normal;color:var(--k)}
.stop b{display:block;font-size:16px}.stop span{display:block;font-size:13px;color:var(--mute)}
section{border-top:1px solid var(--line)}
.head{display:grid;grid-template-columns:auto minmax(0,1fr);gap:18px;align-items:start;margin-bottom:18px}
.num{width:56px;height:56px;border-radius:50%;background:var(--k);color:#fff;font-weight:800;font-size:17px;display:grid;place-items:center}
h2{font-size:clamp(21px,2.4vw,28px);line-height:1.25;margin:4px 0 8px}
.sum{margin:0;max-width:64em}
.flow{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0 0;padding:0;list-style:none}
.flow li{font-size:14px;background:var(--card);border:1px solid var(--line);border-radius:999px;padding:3px 12px}
figure{margin:0 0 24px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}
.figin{background:#fff;border-radius:8px;padding:12px;overflow-x:auto}
.row{display:flex;flex-wrap:wrap;gap:18px;align-items:flex-start}
figcaption{font-size:15px;color:var(--mute);margin-top:10px;line-height:1.6}
figcaption b{color:var(--ink)}
.mat .mt{font-size:13px;font-weight:700;margin-bottom:4px}
.mat table{border-collapse:collapse;font-size:13px}
.mat th{font-weight:600;color:var(--mute);padding:3px 8px;text-align:left;white-space:nowrap;font-size:12.5px}
.mat td.n{padding:3px 9px;text-align:right;font-variant-numeric:tabular-nums;border:1px solid #fff;min-width:48px}
.mat tr.hl th{color:#d9792b}.mat tr.hl td{outline:2px solid #d9792b;outline-offset:-2px}
.bars{width:min(520px,100%);height:auto}.bars .bt{font-size:13px;font-weight:700;fill:#14181f}.bars .bl{font-size:12.5px;fill:#14181f}.bars .bv{font-size:12px;fill:#5b6577}
.tbl{overflow-x:auto;border:1px solid var(--line);border-radius:10px;margin:10px 0 20px;background:#fff}
table.plain{width:100%;border-collapse:collapse;font-size:14.5px}
table.plain th,table.plain td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
table.plain th{background:#f3f4f7;color:var(--mute);font-weight:600}
code{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13.5px;background:#eef0f3;padding:1px 5px;border-radius:4px}
.end{background:var(--card)}.end p{max-width:64em}
@media(max-width:640px){.route{grid-template-columns:repeat(3,minmax(0,1fr));row-gap:16px}.route::before{display:none}.head{grid-template-columns:minmax(0,1fr)}.num{width:44px;height:44px;font-size:14px}figure{padding:8px}}
@media print{.band{padding:14px 10px}figure,.tbl{break-inside:avoid}h2{break-after:avoid}}
"""
page = f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NRMS · NAML 계산 예시</title><style>{CSS}</style></head><body>
<header class="band"><div class="wrap">
<h1>NRMS · NAML 실제 계산 예시</h1>
<p class="lead">같은 사용자(읽은 기사 3개)와 같은 후보 5개를 두 모델에 넣고, 제목 단어가 점수가 되기까지의 <b>모든 숫자</b>를 단계마다 표로 보인다. 크기만 줄였고 계산 순서와 식은 공개 코드(Microsoft Recommenders)와 같다.</p>
<p class="note">모든 숫자는 설명용이다. 가중치는 계산이 잘 보이도록 고른 설명용 값(−1.5 ~ 1.5, 소수 첫째 자리)이고 <b>학습된 값이 아니다</b>. 표의 나머지 숫자는 그 가중치로 실제 계산한 값이다(반올림 표시). 파란 칸은 양수, 주황 칸은 음수, 진할수록 크다. dropout은 평가 때처럼 껐다.</p>
<div class="rl" style="--k:var(--c1)">NRMS</div><nav class="route" style="--k:var(--c1)">{route}</nav>
<div class="rl" style="--k:var(--c3)">NAML (A 방식)</div><nav class="route" style="--k:var(--c3)">{route2}</nav>
</div></header>
{''.join(parts)}
{end}
</body></html>'''
open(OUT, "w", encoding="utf-8").write(page)
0 and print(os.environ.get("SEED"), round(p_n[0],3), int(p_n.argmax()), round(p_a[0],3), int(p_a.argmax()), round(det[0]["A"][2].max(),3), round(ud["A"].max(),3), round(nr["H1"][1]["at"]["al"].max(),3), round(na["H1"][1]["va"]["al"].max(),3))
