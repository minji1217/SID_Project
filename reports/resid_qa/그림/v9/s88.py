from pathlib import Path
W,H=900,214
b=''
def t(x,y,s,z,w,c):
    global b;b+=f'<text x="{x}" y="{y}" font-size="{z}" font-weight="{w}" fill="{c}" text-anchor="middle">{s}</text>'
cw=272;g=40
for i,(a,d) in enumerate([("SID 구성","아이템에 SID 부여"),("디코딩","SID 토큰 생성"),("매칭","SID로 아이템 검색")]):
    x=2+i*(cw+g);b+=f'<rect x="{x}" y="2" width="{cw}" height="78" rx="9" fill="#e9eef3"/>'
    t(x+cw/2,34,a,20,700,'#2f4d6b');t(x+cw/2,62,d,16,400,'#555')
    if i<2:
        m=x+cw+g/2;b+=f'<path d="M{m-8} 41H{m+7}M{m+1} 35L{m+7} 41L{m+1} 47" fill="none" stroke="#6b6b6b" stroke-width="1.8"/>'
b+='<path d="M4 92V104H896V92M450 104V122M444 116L450 122L456 116" fill="none" stroke="#8a949e" stroke-width="1.8"/>'
b+='<rect x="2" y="134" width="896" height="76" rx="9" fill="#f3f3f3"/>'
t(450,179,"각 단계가 Tail 아이템의 도달 가능성(reachability)에 어떤 영향을 미치는가?",20,700,'#1a1a1a')
import re
Path('chars46.txt').write_text(''.join(sorted(set(re.sub('<[^>]*>','',b)))))
Path('s88.html').write_text(f'''<!doctype html><meta charset=utf-8><style>@font-face{{font-family:K;font-weight:400;src:url(q14.woff2)}}@font-face{{font-family:K;font-weight:700;src:url(q17.woff2)}}body{{margin:0;background:#fff}}svg{{display:block;font-family:K}}</style><svg width="{W}" height="{H}" viewBox="0 0 {W} {H}">{b}</svg>''')
