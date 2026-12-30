import re
from pathlib import Path
K='#1a1a1a';G='#6b6b6b';NAVY='#2f4d6b';BD='#c9d0d8';AR='#8a939c';TS='#b4553b';SUB='#8ea6cf'
def T(x,y,s,sz=14,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=6):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.4"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
W,H=1280,720;b=''
b+=T(22,52,'Proposed Method:',34,700)+T(338,52,'Reachability-Aware Guided Beam Search',26,700)
b+=T(30,86,'3.2. User-Semantic Alignment',19,400,SUB)
b+=T(30,130,'Test 사용자마다 prefix별 관련도 Φ를 미리 계산',21,700)
b+=f'<text x="30" y="158" font-size="15.5" fill="{G}">prefix 아래 아이템들의 유사도를 <tspan font-weight="700" fill="{TS}">평균</tspan>해 표로 저장 → Beam 중에는 꺼내 쓰기만 함</text>'
y=180;bh=34;x=30;i=0
for t,w in [('① 사용자 벡터 qᵤ',160),('+',0),('② 아이템 벡터 tᵢ',160),('→',0),('③ prefix 관심 점수 Φ',170),('→',0),('④ Beam 점수 보정',160)]:
    if w==0:
        if t=='+':b+=T(x+13,y+bh/2+7,'+',20,700,AR,'middle');x+=26
        else:b+=Rt(x+6,x+34,y+bh/2);x+=40
        continue
    o=i==2
    b+=R(x,y,w,bh,NAVY if o else '#fff',NAVY if o else BD,1.2)+T(x+w/2,y+22,t,13.5,700,'#fff' if o else G,'middle');x+=w;i+=1
inner=re.search(r'<svg[^>]*>(.*)</svg>',Path('s67.html').read_text(),re.S).group(1)
sc=0.9;fw,fh=1030,510
b+=f'<svg x="30" y="232" width="{fw*sc:.0f}" height="{fh*sc:.0f}" viewBox="0 0 {fw} {fh}">{inner}</svg>'
Path('s68.html').write_text(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(n4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(n7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
Path('chars28.txt').write_text(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
