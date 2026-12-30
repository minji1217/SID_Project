#!/usr/bin/env python3
"""doc.md (Claude Docs markdown 내보내기) -> report.html (Noto Sans KR, KaTeX 수식, 쏠림 그래프 SVG)."""
import html, json, re, subprocess, sys, os

D = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(D, 'doc.md'), encoding='utf-8').read().split('\n')

# ---------- 수식: KaTeX로 미리 렌더 ----------
latex = []
i = 0
while i < len(src):
    if src[i].strip() == '```latex':
        j = i + 1
        buf = []
        while src[j].strip() != '```':
            buf.append(src[j]); j += 1
        latex.append('\n'.join(buf)); i = j
    i += 1
js = ("const k=require('katex');const a=JSON.parse(require('fs').readFileSync(0,'utf8'));"
      "console.log(JSON.stringify(a.map(t=>k.renderToString(t,{displayMode:true,throwOnError:true,strict:'ignore'}))));")
rendered = json.loads(subprocess.run(['node', '-e', js], input=json.dumps(latex), capture_output=True,
                                     text=True, cwd=D, check=True).stdout)

# ---------- 쏠림 그래프 (문서의 그래프와 같은 숫자) ----------
def chart_bias():
    rows = {'C3 기준': ([('기준', 33.45), ('기존 소프트 타깃', 37.45), ('M1 flip', 37.19), ('M2 far', 37.24)], 21.40),
            '(C1, C2) 기준': ([('기준', 17.12), ('기존 소프트 타깃', 34.83), ('M1 flip', 35.23), ('M2 far', 35.10)], 22.19)}
    W, H, y0, lab, bw, rh, mx = 760, 262, 92, 112, 210, 34, 45
    sx = lambda v: v / mx * bw
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-size="12.5" font-family="Noto Sans KR">',
         '<text x="20" y="26" font-size="16" font-weight="700" fill="#14181f">보조 로스 세 방식 모두 흔한 후보를 기준보다 많이 골랐다</text>',
         '<text x="20" y="48" fill="#5b6577">흔한 후보를 1등으로 고른 비율 · Validation · seed 42 · 점선 = 그 후보가 실제 정답인 비율</text>']
    for pi, (name, (pr, truth)) in enumerate(rows.items()):
        px = 20 + pi * 380; bx = px + lab
        o.append(f'<text x="{px}" y="{y0-16}" font-size="13.5" font-weight="700" fill="#14181f">{name}</text>')
        for k, (m, v) in enumerate(pr):
            y = y0 + k * rh
            col = '#c4c6bb' if m == '기준' else '#2f6fd6'
            o.append(f'<text x="{bx-8}" y="{y+17}" text-anchor="end" fill="#14181f">{m}</text>')
            o.append(f'<rect x="{bx}" y="{y+4}" width="{sx(v):.1f}" height="{rh-12}" rx="2" fill="{col}"/>')
            lx = bx + sx(truth) + 6 if (v < truth and sx(truth) - sx(v) < 50) else bx + sx(v) + 6
            o.append(f'<text x="{lx:.1f}" y="{y+17}" fill="#14181f">{v:.2f}%</text>')
        tx = bx + sx(truth)
        o.append(f'<line x1="{tx:.1f}" x2="{tx:.1f}" y1="{y0-4}" y2="{y0+len(pr)*rh}" stroke="#6b7280" stroke-dasharray="4 3" stroke-width="1.5"/>')
        o.append(f'<text x="{tx:.1f}" y="{y0+len(pr)*rh+17}" text-anchor="middle" fill="#5b6577">실제 정답 {truth:.2f}%</text>')
    o.append('</svg>')
    return '\n'.join(o)

GREY, BLUE, INK, SUB, AX = '#c4c6bb', '#2f6fd6', '#14181f', '#5b6577', '#9aa0aa'

def chart_example(kind):
    soft = [0.043, 0.026, 0.016, 0.010, 0.006]
    if kind == 'flip':
        new = soft[::-1]; title = 'M1은 가까운 코드에 적게, 먼 코드에 많이 준다'
        sub = '설명용 예시 · 정답 외 코드 5개가 나눠 받는 몫(합 0.1) · 정답 코드는 두 방식 모두 0.9'
    else:
        new = [0, 0.025, 0.025, 0.025, 0.025]; title = 'M2는 가장 가까운 코드에 0을 주고, 나머지에 똑같이 나눈다'
        sub = '설명용 예시 · 정답 외 코드 5개 중 가장 가까운 1개(A) 제외 · 정답 코드는 두 방식 모두 0.9'
    W, H, base, top_ = 760, 262, 200, 96
    sy = lambda v: v / 0.043 * (base - top_)
    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-size="12.5" font-family="Noto Sans KR">',
         f'<text x="20" y="26" font-size="16" font-weight="700" fill="{INK}">{title}</text>',
         f'<text x="20" y="48" fill="{SUB}">{sub}</text>',
         f'<rect x="60" y="64" width="11" height="11" rx="2" fill="{GREY}"/><text x="77" y="74" fill="{INK}">기존 소프트 타깃</text>',
         f'<rect x="200" y="64" width="11" height="11" rx="2" fill="{BLUE}"/><text x="217" y="74" fill="{INK}">{"M1 (flip)" if kind == "flip" else "M2 (far)"}</text>']
    band, x0, bw = 136, 60, 34
    for i, n in enumerate('ABCDE'):
        cx = x0 + i * band + band / 2
        for j, (v, col) in enumerate([(soft[i], GREY), (new[i], BLUE)]):
            x = cx - bw - 2 + j * (bw + 4); h = sy(v)
            if h > 0:
                o.append(f'<rect x="{x:.1f}" y="{base-h:.1f}" width="{bw}" height="{h:.1f}" rx="2" fill="{col}"/>')
            lab = '0' if v == 0 else f'{v:.3f}'
            o.append(f'<text x="{x+bw/2:.1f}" y="{base-h-6:.1f}" text-anchor="middle" fill="{INK}">{lab}</text>')
        o.append(f'<text x="{cx:.1f}" y="{base+18}" text-anchor="middle" fill="{INK}">{n} (d={i+1})</text>')
    o.append(f'<line x1="{x0}" x2="{x0+5*band}" y1="{base}" y2="{base}" stroke="{AX}"/>')
    o.append(f'<text x="{x0}" y="{base+44}" fill="{SUB}">← 정답과 가까운 코드</text>')
    o.append(f'<text x="{x0+5*band}" y="{base+44}" text-anchor="end" fill="{SUB}">정답과 먼 코드 →</text>')
    o.append('</svg>')
    return '\n'.join(o)

def chart_top1():
    rows = [('기준 (보조 로스 없음)', 27.93, False), ('one-hot (ε 0)', 23.51, False), ('기존 소프트 타깃', 23.83, False),
            ('M1 flip', 23.78, True), ('M2 far', 23.84, True)]
    x0, y0, rh, bw, mx = 180, 72, 34, 470, 30
    o = ['<svg viewBox="0 0 760 268" xmlns="http://www.w3.org/2000/svg" font-size="12.5" font-family="Noto Sans KR">',
         f'<text x="20" y="26" font-size="16" font-weight="700" fill="{INK}">M1과 M2의 Top-1은 기존 소프트 타깃과 같았다</text>',
         f'<text x="20" y="48" fill="{SUB}">Validation Top-1 · seed 42 · λ = 0.1, ε = 0.1</text>']
    for i, (m, v, hi) in enumerate(rows):
        y = y0 + i * rh; w = v / mx * bw
        o.append(f'<text x="{x0-10}" y="{y+17}" text-anchor="end" fill="{INK}">{m}</text>')
        o.append(f'<rect x="{x0}" y="{y+4}" width="{w:.1f}" height="{rh-12}" rx="2" fill="{BLUE if hi else GREY}"/>')
        o.append(f'<text x="{x0+w+6:.1f}" y="{y+17}" fill="{INK}">{v:.2f}%</text>')
    o.append(f'<line x1="{x0}" x2="{x0}" y1="{y0}" y2="{y0+len(rows)*rh-8}" stroke="{AX}"/>')
    o.append(f'<text x="{x0}" y="258" fill="{SUB}">막대는 0%부터 그렸다</text></svg>')
    return '\n'.join(o)

def chart(title):
    if title.startswith('M1은'): return chart_example('flip')
    if title.startswith('M2는'): return chart_example('far')
    if title.startswith('M1과 M2의 Top-1'): return chart_top1()
    if title.startswith('보조 로스 세 방식'): return chart_bias()
    raise SystemExit('unknown chart: ' + title)

# ---------- 인라인 ----------
def inline(t):
    t = re.sub(r'\\([~_*\[\]()#+\-.!|`>])', r'\1', t)
    t = html.escape(t, quote=False)
    t = re.sub(r'\b([A-Za-z])_\{([a-z0-9,]+)\}', r'<i>\1</i><sub>\2</sub>', t)   # n_{l,i}
    t = re.sub(r'(?<![A-Za-z0-9])([A-Za-z])_([a-z]+|\d)(?![A-Za-z0-9])', r'<i>\1</i><sub>\2</sub>', t)      # w_i, L_rank
    t = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', t)
    t = re.sub(r'(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])', r'<em>\1</em>', t)
    return t

NUM = re.compile(r'^[−+\-]?[\d.,]+%?$')

def table(lines):
    cells = [[c.strip() for c in l.strip().strip('|').split('|')] for l in lines]
    head, body = cells[0], cells[2:]
    o = ['<div class="tw"><table><thead><tr>' + ''.join(f'<th>{inline(c)}</th>' for c in head) + '</tr></thead><tbody>']
    numcol = [all(NUM.match(r[k]) for r in body if k < len(r)) for k in range(len(head))]
    for r in body:
        o.append('<tr>' + ''.join(f'<td class="{"num" if numcol[k] else ""}">{inline(c)}</td>' for k, c in enumerate(r)) + '</tr>')
    o.append('</tbody></table></div>')
    return '\n'.join(o)

def lst(lines):
    """bullet / ordered list with one nesting level (4 spaces)."""
    out = []; stack = []
    def tag(l): return 'ol' if re.match(r'\s*\d+\.', l) else 'ul'
    for l in lines:
        ind = 1 if (len(l) - len(l.lstrip())) >= 2 else 0
        body = re.sub(r'^\s*(?:[-*]|\d+\.)\s+', '', l)
        while len(stack) > ind + 1:
            out.append(f'</li></{stack.pop()}>')
        if len(stack) == ind + 1:
            out.append('</li>')
        else:
            t = tag(l); stack.append(t); out.append(f'<{t}>')
        out.append(f'<li>{inline(body)}')
    while stack:
        out.append(f'</li></{stack.pop()}>')
    return ''.join(out)

# ---------- 블록 ----------
out = []; i = 0; li = 0
while i < len(src):
    l = src[i]; s = l.strip()
    if not s:
        i += 1; continue
    if s.startswith('```latex'):
        out.append(f'<div class="eq">{rendered[li]}</div>'); li += 1
        while src[i + 1].strip() != '```':
            i += 1
        i += 2; continue
    if s.startswith('# '):
        out.append(f'<h1>{inline(s[2:])}</h1>'); i += 1; continue
    if s.startswith('### '):
        out.append(f'<h3>{inline(s[4:])}</h3>'); i += 1; continue
    if s.startswith('## '):
        out.append(f'<h2>{inline(s[3:])}</h2>'); i += 1; continue
    if s.startswith('Dec 17, 2026'):
        out.append('<p class="by">2026.12.17 · 에이전트팀</p>'); i += 1; continue
    if s.startswith('*Chart:'):
        m_ = re.match(r'^\*Chart: (.+?) \((.*)\)\*$', s)
        out.append(f'<figure>{chart(m_.group(1))}<figcaption>{inline(m_.group(2))}</figcaption></figure>'); i += 1; continue
    if s.startswith('|'):
        j = i
        while j < len(src) and src[j].strip().startswith('|'):
            j += 1
        out.append(table(src[i:j])); i = j; continue
    if re.match(r'^(?:[-*]|\d+\.)\s', s):
        j = i
        while j < len(src) and src[j].strip() and (re.match(r'^\s*(?:[-*]|\d+\.)\s', src[j])):
            j += 1
        out.append(lst(src[i:j])); i = j; continue
    out.append(f'<p>{inline(s)}</p>'); i += 1

# ---------- 제목이 쪽 끝에 홀로 남지 않게: 제목 ~ 첫 수식/그림/표/목록까지 한 덩어리 ----------
def _big(b): return b.startswith(('<div class="eq"', '<figure', '<div class="tw"', '<ul', '<ol'))
_g = []; i = 0
while i < len(out):
    b = out[i]
    if b.startswith(('<h2', '<h3')):
        j = i
        while j < len(out) and not _big(out[j]):
            j += 1
        j = min(j, len(out) - 1)
        # 소제목은 수식 바로 뒤 그림과 그 설명 한 문단까지 같은 쪽에 둔다
        if b.startswith('<h3') and j + 1 < len(out) and out[j + 1].startswith('<figure'):
            j += 1
            if j + 1 < len(out) and out[j + 1].startswith('<p'):
                j += 1
        _g.append('<div class="keep">' + ''.join(out[i:j + 1]) + '</div>'); i = j + 1; continue
    _g.append(b); i += 1
out = _g

CSS = """
@page{size:A4;margin:13mm 12mm 13mm 12mm}
:root{--ink:#14181f;--muted:#5b6577;--line:#e3e7ee;--head:#f4f6fa}
body{font-family:'Noto Sans KR',sans-serif;color:var(--ink);background:#fff;font-size:10pt;line-height:1.6;margin:0;word-break:keep-all}
main{margin:0}
h1{font-size:20pt;font-weight:700;margin:0 0 2px;letter-spacing:-.01em}
.by{color:var(--muted);margin:0 0 14px;font-size:9.5pt}
h2{font-size:14pt;font-weight:700;margin:22px 0 6px;padding-top:10px;border-top:1px solid var(--line);break-after:avoid}
h3{font-size:12pt;font-weight:700;margin:16px 0 4px;break-after:avoid}
p{margin:6px 0}
ul,ol{margin:4px 0 8px;padding-left:22px}
li{margin:2px 0}
li>ul,li>ol{margin:2px 0}
strong{font-weight:700}
.eq{margin:6px 0 10px;padding:4px 12px;background:var(--head);border:1px solid var(--line);border-radius:6px;break-inside:avoid;overflow-x:auto}
.eq .katex-display{margin:6px 0}
.eq .katex{font-size:1.08em}
.tw{overflow-x:auto;margin:8px 0 10px;break-inside:avoid}
table{border-collapse:collapse;font-size:9.5pt;width:auto}
th,td{border:1px solid var(--line);padding:4px 10px;text-align:left;vertical-align:top}
th{background:var(--head);font-weight:700}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
/* 수식 안 한글 */
.katex .text,.katex .mathnormal,.katex .mord{font-family:KaTeX_Main,'Noto Sans KR',sans-serif}
.katex .mathnormal{font-family:KaTeX_Math,'Noto Sans KR',sans-serif}
p:has(+.tw),p:has(+.eq),p:has(+figure){break-after:avoid}
figure{margin:10px 0 12px;break-inside:avoid}
.keep{break-inside:avoid}
figure svg{width:100%;height:auto;display:block}
figcaption{color:var(--muted);font-size:9pt;margin-top:2px}
"""
fontcss = ''.join(open(os.path.join(D, f'node_modules/@fontsource/noto-sans-kr/{w}.css')).read()
                  .replace('url(./files/', f'url(file://{D}/node_modules/@fontsource/noto-sans-kr/files/') for w in (400, 700))
katexcss = open(os.path.join(D, 'node_modules/katex/dist/katex.min.css')).read() \
    .replace('url(fonts/', f'url(file://{D}/node_modules/katex/dist/fonts/')
page = (f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>SID 프로젝트 진행상황 보고 (12/17)</title>'
        f'<style>{fontcss}{katexcss}{CSS}</style></head><body><main>{"".join(out)}</main></body></html>')
open(os.path.join(D, sys.argv[1] if len(sys.argv) > 1 else 'report.html'), 'w', encoding='utf-8').write(page)
print('ok', len(latex), 'formulas')
