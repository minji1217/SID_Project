import re
K='#1a1a1a';G='#6b6b6b';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';AR='#8a939c';BOX='#eef0f7';FT='#e3e7ee'
GC={'0':('#e4ebf3',NAVY),'1':('#ececec','#555'),'2':(TBG,TS)}
def T(x,y,s,sz=13,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,rx=5):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}"/>'
def Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.4"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
I=[('볼펜1','0-1-0','17.4'),('볼펜2','0-1-1','23.2'),('샤프','0-2-0','8.5'),('노트','1-0-0','35.6'),('수첩','1-0-1','13.1'),('닙','2-1-0','619.3'),('잉크','2-2-0','2584.1'),('잉크병','2-2-1','1265.0')]
W,H=1100,372;b=R(0,0,W,H,BOX,14)
RH=25;P=29
b+=T(24,34,'Φ 표 0 · 표 1 채우기',17,700,NAVY)+T(212,34,'Test 사용자 A 기준 · 같은 prefix로 시작하는 아이템끼리 exp 평균 → log',13,400,G)
# items
x=24;w=230;y0=96
b+=T(x,68,'아이템 exp',15,700)+T(x+w,68,'유사도 ÷ 0.07 → exp',11.5,400,G,'end')
for c,dx,a in [('아이템',10,'start'),('SID',112,'start'),('exp',w-10,'end')]:b+=T(x+dx,y0-6,c,11.5,700,G,a)
for i,(n,s,e) in enumerate(I):
    y=y0+i*P;f,c=GC[s[0]]
    b+=R(x,y,w,RH,'#fff')+R(x+104,y+4,58,RH-8,f,4)
    b+=T(x+10,y+17,n,12.5)+T(x+133,y+17,s,12,700,c,'middle')+T(x+w-10,y+17,e,12.5,400,K,'end')
b+=Rt(x+w+14,x+w+42,190)
# table 0
x=296;w=300
b+=T(x,68,'Φ 표 0 · 앞자리 없음 (1줄)',15,700)
b+=T(x,y0-6,'모은 아이템: 8개 전부 (조건 없음)',11.5,700,G)
b+=R(x,y0,w,118,'#fff')
b+=T(x+12,y0+24,'17.4 + 23.2 + 8.5 + 35.6',12.5)+T(x+12,y0+46,'+ 13.1 + 619.3 + 2584.1 + 1265.0',12.5)
b+=T(x+12,y0+72,'= 4566.2 ÷ 8 = 570.8',12.5)
b+=T(x+12,y0+100,'log → Φ(시작) = 6.35',14,700,NAVY)
b+=T(x,y0+142,'카탈로그 전체와 맞는 정도',12.5,700,K)+T(x,y0+162,'→ 1번째 자리 가점의 기준선',12.5,400,G)
b+=Rt(x+w+14,x+w+42,190)
# table 1
x=652;w=424
b+=T(x,68,'Φ 표 1 · 앞자리 c1 (최대 16줄)',15,700)
b+=T(x,y0-6,'모은 아이템: SID 첫 자리가 같은 것끼리',11.5,700,G)
rows=[('0','볼펜1, 볼펜2, 샤프','(17.4 + 23.2 + 8.5) ÷ 3 = 16.4','2.80'),('1','노트, 수첩','(35.6 + 13.1) ÷ 2 = 24.3','3.19'),('2','닙, 잉크, 잉크병','(619.3 + 2584.1 + 1265.0) ÷ 3 = 1489.5','7.31')]
for i,(g,its,calc,phi) in enumerate(rows):
    y=y0+i*52;f,c=GC[g];h=g=='2'
    b+=R(x,y,w,46,TBG if h else '#fff')+R(x+8,y+8,30,30,f,5)+T(x+23,y+28,g,14,700,c,'middle')
    b+=T(x+50,y+19,its,12,700,c if g!='1' else K)+T(x+50,y+37,calc,12,400,K)
    b+=T(x+w-12,y+29,f'Φ {phi}',14,700,TS if h else K,'end')
b+=T(x,y0+3*52+18,'변화량 = Φ(표 1) − Φ(표 0) · 가점 = 0.4 × 변화량',12.5,700,NAVY)
for k,(l,c,ww) in enumerate([('0: 2.80 − 6.35 = −3.55 감소',K,400),('1: 3.19 − 6.35 = −3.16 감소',K,400),('2: 7.31 − 6.35 = +0.96 증가',TS,700)]):b+=T(x,y0+3*52+42+k*22,l,12.5,ww,c)
b+=T(W-24,356,'숫자는 설명용',11.5,400,G,'end')
open('s69.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(k4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(k7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">{b}</svg></body></html>')
open('chars29.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
