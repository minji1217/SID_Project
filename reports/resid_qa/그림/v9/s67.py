import re
K='#1a1a1a';G='#6b6b6b';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';AR='#8a939c';BOX='#eef0f7';FT='#e3e7ee';LB='#dfe7f0'
GC={'0':('#e4ebf3',NAVY),'1':('#ececec','#555'),'2':(TBG,TS)}
def T(x,y,s,sz=13,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,rx=5,st='none'):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}"/>'
def Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.4"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
I=[('볼펜1','0-1-0','17.4'),('볼펜2','0-1-1','23.2'),('샤프','0-2-0','8.5'),('노트','1-0-0','35.6'),('수첩','1-0-1','13.1'),('닙','2-1-0','619.3'),('잉크','2-2-0','2584.1'),('잉크병','2-2-1','1265.0')]
W,H=1030,510;b=R(0,0,W,H,BOX,14)+T(24,34,'③ prefix 관심 점수 Φ 계산',17,700,NAVY)+T(242,34,'Test 행마다 · Beam 시작 전에 한 번',13,400,G)+'<g transform="translate(0,38)">'
RH=25;P=29
# STEP1
x=24;w=250
b+=T(x,32,'STEP1. 아이템마다 exp 한 번',16,700)+T(x,54,'유사도 ÷ 0.07 → exp (이 사용자 전용)',12.5,400,G)
for c,dx,a in [('아이템',10,'start'),('SID',120,'start'),('exp',w-10,'end')]:b+=T(x+dx,82,c,11.5,700,G,a)
for i,(n,s,e) in enumerate(I):
    y=90+i*P;f,c=GC[s[0]]
    b+=R(x,y,w,RH,'#fff')+R(x+112,y+4,58,RH-8,f,4)
    b+=T(x+10,y+17,n,12.5,400,K)+T(x+141,y+17,s,12,700,c,'middle')+T(x+w-10,y+17,e,12.5,400,K,'end')
b+=R(x,334,w,116,'#fff')+T(x+12,360,'Φ의 의미',13,700,NAVY)
b+=T(x+12,388,'이 prefix로 가면 만날 아이템들이',12.5,400,K)+T(x+12,410,'사용자 관심과 얼마나 맞는지',12.5,700,K)
b+=T(x+12,436,'Φ(2) = 닙·잉크·잉크병 → 7.31',12.5,700,TS)
b+=Rt(x+w+14,x+w+42,200)
# STEP2
x=330;w=330
b+=T(x,32,'STEP2. 같은 prefix끼리 더하기',16,700)+T(x,54,'한 번 훑으며 자기 prefix 행에 +',12.5,400,G)
b+=T(x,84,'표 1 (첫 자리 c1 기준)',13,700,NAVY)
grp=[('0','17.4 + 23.2 + 8.5','49.1','3'),('1','35.6 + 13.1','48.7','2'),('2','619.3 + 2584.1 + 1265.0','4468.5','3')]
for i,(g,expr,sm,n) in enumerate(grp):
    y=94+i*44;f,c=GC[g]
    b+=R(x,y,w,36,'#fff')+R(x+8,y+7,36,22,f,4)+T(x+26,y+23,g,13,700,c,'middle')
    b+=T(x+56,y+23,expr,12.5,400,K)+T(x+w-10,y+23,f'합 {sm} · {n}개',12.5,700,c if g!='1' else K,'end')
b+=T(x,248,'표 2 (앞 두 자리 c1-c2 기준)',13,700,NAVY)+T(x+w-10,248,'결과까지 · ÷ 개수 → Φ',11.5,400,G,'end')
grp2=[('0-1','17.4 + 23.2','2','3.01'),('0-2','8.5','1','2.14'),('1-0','35.6 + 13.1','2','3.19'),('2-1','619.3','1','6.43'),('2-2','2584.1 + 1265.0','2','7.56')]
for i,(g,expr,n,ph) in enumerate(grp2):
    y=258+i*39;f,c=GC[g[0]]
    b+=R(x,y,w,31,'#fff')+R(x+8,y+6,40,19,f,4)+T(x+28,y+20,g,11.5,700,c,'middle')+T(x+60,y+20,expr,12.5,400,K)+T(x+w-62,y+20,f'÷ {n}',12,400,G,'end')+T(x+w-10,y+20,f'Φ {ph}',12.5,700,TS if g[0]=='2' else K,'end')
b+=Rt(x+w+14,x+w+42,200)
# STEP3
x=716;w=290
b+=T(x,32,'STEP3. ÷ 개수 → log = Φ',16,700)+T(x,54,'prefix(행)마다 평균 → log',12.5,400,G)
def row(y,g,e,p):
    f,c=GC.get(g,('#fff',K));h=g=='2'
    return R(x,y,w,RH,TBG if h else '#fff')+T(x+10,y+17,g,12.5,700,c)+T(x+190,y+17,e,12.5,400,K,'end')+T(x+w-14,y+17,p,12.5,700 if h else 400,TS if h else K,'end')
b+=T(x,84,'표 0 결과 · 앞자리 없음',13,700,NAVY)
b+=row(92,'시작','4566.2 ÷ 8 = 570.8','6.35')
b+=T(x,146,'표 1 결과 · 앞자리 c1',13,700,NAVY)
for i,(g,e,p) in enumerate([('0','49.1 ÷ 3 = 16.4','2.80'),('1','48.7 ÷ 2 = 24.3','3.19'),('2','4468.5 ÷ 3 = 1489.5','7.31')]):b+=row(154+i*P,g,e,p)
b+=T(x,262,'관심 점수 변화량 = Φ(자식) − Φ(부모)',13,700,NAVY)
b+=R(x,272,w,RH,FT)+T(x+10,272+17,'부모 시작 (아이템 8개 전부)',12.5,700,K)+T(x+w-10,272+17,'Φ 6.35',12.5,700,K,'end')
for k,(a,p,d,lab,h) in enumerate([('→ 0','2.80 − 6.35','−3.55','감소',0),('→ 1','3.19 − 6.35','−3.16','감소',0),('→ 2','7.31 − 6.35','+0.96','증가',1)]):
    yy=272+(k+1)*P
    b+=R(x,yy,w,RH,TBG if h else '#fff')+T(x+10,yy+17,a,12.5,400,TS if h else K)+T(x+60,yy+17,p,12.5,400,K)+T(x+w-10,yy+17,f'= {d} {lab}',12.5,700,TS if h else K,'end')
yb=272+4*P+16
b+=T(x,yb,'양수 = 좁히면 사용자와 더 맞는 쪽 → 가점',12,700,TS)
b+=T(x,yb+19,'음수 = 좁히면 사용자와 멀어지는 쪽 → 감점',12,700,K)
b+=T(x,yb+38,'Beam 보정 = 0.4 × 변화량',12,400,G)
b+='</g>'
open('s67.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(m4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(m7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">{b}</svg></body></html>')
open('chars27.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
