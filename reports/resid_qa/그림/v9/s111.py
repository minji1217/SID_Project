import re
from pathlib import Path
K='#1a1a1a';G='#6b6b6b';NV='#2f4d6b';TC='#b4553b';LB='#e9eef3';MB='#d6e0ea';LT='#f4dcd4';AR='#7388a0'
def T(x,y,s,sz=17,w=400,c=K,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def B(x,y,w,h,f,s,c=NV,st='none',sz=17):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{f}" stroke="{st}" stroke-width="1.3"/>'+T(x+w/2,y+h/2+sz*.36,s,sz,700,c)
def D(x,y1,y2,c=AR):return f'<path d="M{x},{y1} V{y2} M{x-5},{y2-6} L{x},{y2} L{x+5},{y2-6}" fill="none" stroke="{c}" stroke-width="1.6"/>'
def BA(x,y):return f'<path d="M{x},{y-7} h18 v-9 l18,16 l-18,16 v-9 h-18 z" fill="#b9c3cf"/>'
def H(x,n,t,e,d):return f'<text x="{x}" y="34" font-size="25" font-weight="700" fill="{K}">{n} {t} <tspan font-size="17" fill="{NV}">{e}</tspan></text>'+T(x,66,d,18,400,G,'start')
W,HH=1330,292;b=''
x=4;b+=H(x,'①','SID 구성','Long Parallel SID','자리마다 독립적으로 양자화')
for i,l in enumerate(['1','2',None,'6']):
    cx=x+i*92 if i<2 else (x+184 if i==2 else x+240)
    if l is None:
        for y in(122,186,250):b+=T(cx+28,y,'…',20,700,AR)
        continue
    b+=B(cx,98,82,36,LB,'z'+l)+D(cx+41,137,158)+B(cx,162,82,36,'#fff','Q'+l,NV,'#7388a0')+D(cx+41,201,222)+B(cx,226,82,36,LB,'c'+l)
b+=BA(362,180)
x=436;b+=H(x,'②','디코딩','Guided Beam Search','복구 가능한 경로를 더 많이 유지')
b+=B(x,98,180,38,LB,'인기도 보정')+B(x+196,98,180,38,LB,'사용자 관심 점수')+D(x+90,139,160)+D(x+286,139,160)
b+=B(x+30,164,316,40,MB,'경로 점수 조정')+D(x+188,207,228,TC)+B(x+30,232,316,40,LT,'Tail 경로 탈락 감소',TC)
b+=BA(846,180)
x=918;b+=H(x,'③','매칭','Partial SID Matching','일부 코드가 달라도 아이템 검색')
for r,(l,v) in enumerate([('생성한 SID',[3,7,1,4,5,9]),('아이템 SID',[3,7,1,12,5,9])]):
    y=98+r*46;b+=T(x,y+25,l,16,700,G,'start')
    for i,n in enumerate(v):
        d=i==3;b+=B(x+96+i*51,y,46,38,LT if d else LB,str(n),TC if d else NV)
b+=D(x+96+3*51+23,186,228,TC)+B(x+96,232,301,40,LT,'3자리까지 달라도 후보에 포함',TC)
Path('s111.html').write_text(f'<!doctype html><html><head><meta charset="utf-8"><style>@font-face{{font-family:N;src:url(p84.woff2);font-weight:400}}@font-face{{font-family:N;src:url(p87.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{HH}"><rect width="{W}" height="{HH}" fill="#fff"/>{b}</svg></body></html>')
Path('chars50.txt').write_text(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
