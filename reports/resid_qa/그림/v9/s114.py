import re
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';AR='#8a939c';ROW='#f5f6f8';BOX='#eef0f7';SUB='#8ea6cf'
def T(x,y,s,sz=13,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=4):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.4"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
def Badge(x,y,n):return f'<circle cx="{x}" cy="{y}" r="11" fill="{NAVY}"/>'+T(x,y+4.5,n,12,700,'#fff','middle')
W,H=1280,720;b=''
b+=T(22,52,'Proposed Method:',34,700)+T(338,52,'Reachability-Aware Guided Beam Search',26,700)
b+=T(30,86,'3.1. Popularity Calibration',19,400,SUB)
b+=T(30,130,'Train 빈도로 구한 사전확률만큼 logit을 보정해 인기 토큰의 우위를 줄임',21,700)
b+=f'<text x="30" y="160" font-size="15.5" fill="{G}">모델 점수 = "이 사용자에게 맞아서" + <tspan font-weight="700" fill="{TS}">"원래 흔해서"</tspan> 받은 점수 → 두 번째 몫을 덜어 냄</text>'
# flow box
b+=R(22,176,1236,248,BOX,'none',1,14)
y=208
# col1
x1=44
b+=T(x1,y,'STEP1. 빈도 세기',16,700)
b+=T(x1,y+24,'Train 정답 SID가 "2"로 시작하는 행만 모음',13,400,G)
rows=[('잉크','2','0','✓'),('볼펜1',None,'','제외'),('닙','1','0','✓'),('잉크병','2','1','✓'),('잉크','2','0','✓')]
oth={'볼펜1':'0-1-0'}
for i,(n,v,e,m) in enumerate(rows):
    yy=y+36+i*27;h=v is not None
    b+=R(x1,yy,330,24,TBG if h else '#fff','none',1,4)
    b+=T(x1+10,yy+17,n,13,700 if h else 400,K if h else '#9aa0a6')
    if h:b+=f'<text x="{x1+150}" y="{yy+17}" font-size="13"><tspan font-weight="700" fill="{TS}">2-</tspan><tspan font-weight="700" fill="{NAVY}">{v}</tspan><tspan fill="{K}">-{e}</tspan></text>'
    else:b+=T(x1+150,yy+17,oth[n],13,400,'#9aa0a6')
    b+=T(x1+320,yy+17,m,12.5,700 if h else 400,TS if h else '#9aa0a6','end')
b+=T(x1,y+36+5*27+18,'⋮  해당 행 60개',13,700)
b+=Rt(388,420,y+110)
# col2
x2=432
b+=T(x2,y,'→ 2번째 자리 v별로 합산',16,700,G)
b+=T(x2,y+24,'아이템 수가 아니라 정답으로 나온 횟수',13,400,G)
cnt=[('v=0','0','아이템 없음'),('v=1','18','닙'),('v=2','42','잉크, 잉크병'),('그 외 13칸','0','')]
for i,(v,c,n) in enumerate(cnt):
    yy=y+36+i*27
    b+=R(x2,yy,300,24,'#fff','none',1,4)
    b+=T(x2+10,yy+17,v,13,700,NAVY)+T(x2+120,yy+17,c,13,700)+T(x2+290,yy+17,n,12.5,400,G,'end')
yy=y+36+4*27
b+=R(x2,yy,300,24,LB,'none',1,4)+T(x2+10,yy+17,'합계',13,700)+T(x2+120,yy+17,'60',13,700,NAVY)
b+=Rt(746,778,y+110)
# col3
x3=790
b+=T(x3,y,'STEP2. 사전확률 π (+1 스무딩)',16,700)
b+=T(x3,y+24,'π(v | 2) = (v 횟수 + 1) / (60 + 16)',13.5,700,NAVY)
pis=[('v=0','1/76','0.013',0),('v=1','19/76','0.25',0),('v=2','43/76','0.57',1),('그 외 (각 칸)','1/76','0.013',0)]
for i,(v,f,p,h) in enumerate(pis):
    yy=y+36+i*27
    b+=R(x3,yy,446,24,TBG if h else '#fff','none',1,4)
    b+=T(x3+10,yy+17,v,13,700,TS if h else NAVY)+T(x3+150,yy+17,f,13,400,TS if h else K)+T(x3+436,yy+17,p,13,700,TS if h else K,'end')
yy=y+36+4*27
b+=R(x3,yy,446,24,LB,'none',1,4)+T(x3+10,yy+17,'합계',13,700)+T(x3+436,yy+17,'76/76 = 1',13,700,NAVY,'end')
b+=T(x3,y+36+5*27+18,'→ 이 16개 값이 아래 표 2의 "2" 줄',13,700,TS)
# bottom: table 3
ty=462
b+=T(30,ty,'표 2 · c2 고를 때',16,700,NAVY)+T(170,ty,'가로 = 다음 코드 16칸 · 세로 = 이미 정한 c1 (최대 16줄) · 자리마다 표 1개 (실제 6자리 → 6개)',13,400,G)
cols=['v=0','v=1','v=2','v=3','…','v=15'];rw=80;cw=78;rh=33
y0=ty+14
b+=T(30,y0+22,'지금 경로 ↓',12,700,G)
for j,c in enumerate(cols):b+=R(30+rw+j*cw,y0,cw-3,rh,LB,'none',1,4)+T(30+rw+j*cw+cw/2-1,y0+22,c,12.5,700,NAVY,'middle')
labs=['0','1','2','⋮']
vals=[['0.01','0.62','0.24','0.01','…','0.01'],['0.85','0.01','0.01','0.01','…','0.01'],['0.013','0.25','0.57','0.013','…','0.013'],['⋮','⋮','⋮','⋮','','⋮']]
for i,(lab,row) in enumerate(zip(labs,vals)):
    yy=y0+(i+1)*(rh+3);h=i==2;dot=lab=='⋮'
    rr=rh-6 if dot else rh
    b+=R(30,yy,rw-6,rr,TBG if h else ROW,TS if h else 'none',1.2,4)+T(40,yy+(18 if dot else 22),lab,13,700,TS if h else K)
    for j,v in enumerate(row):
        b+=R(30+rw+j*cw,yy,cw-3,rr,TBG if h else '#fff',TS if h else BD,1,4)+T(30+rw+j*cw+cw/2-1,yy+(18 if dot else 22),v,12.5,700 if h else 400,TS if h else K,'middle')
# STEP3 callout
cx=640;cy=ty+30
b+=Rt(588,628,y0+3*(rh+3)+17)
b+=R(cx,cy,618,200,'#fff',TS,1.3,10)
b+=T(cx+20,cy+31,'STEP3. 디코딩 시 logit 보정',16,700)
b+=T(cx+20,cy+62,'지금까지 만든 경로가 "2"이면 → 표 2의 "2" 줄 16칸을 꺼냄',13.5,400)
b+=T(cx+20,cy+94,'보정 logit = logit − λ · log π(v | 2)    (λ = 0.5 · 보정 강도)',16,700,NAVY)
b+=T(cx+20,cy+124,'v=2 (잉크, 잉크병): π 0.57 (흔함) → logit에 +0.28',13.5,400,K)
b+=T(cx+20,cy+148,'v=1 (닙): π 0.25 (덜 흔함) → logit에 +0.69 → 격차 0.41 감소',13.5,700,TS)
b+=T(cx+20,cy+182,'→ softmax → log P̃  ·  Beam 점수식(3.3)의 인기도 보정 항',13.5,700,NAVY)
open('s114.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(p84.woff2);font-weight:400}}@font-face{{font-family:N;src:url(p87.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="1240" height="522" viewBox="20 174 1240 522"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
open('chars50.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
