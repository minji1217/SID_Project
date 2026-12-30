import re
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';AR='#8a939c';ROW='#f5f6f8'
def T(x,y,s,sz=12,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=4):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.3"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.3"/>'
def Badge(x,y,n):return f'<circle cx="{x}" cy="{y}" r="10" fill="{NAVY}"/>'+T(x,y+4,n,11.5,700,'#fff','middle')
W=1000;b=''
b+=T(16,26,'표 3의 "2-1" 줄 채우기 (설명용 예시)',15,700,NAVY)
# panel1 train rows
x1=16;y=50
b+=Badge(x1+10,y,'1')+T(x1+26,y+5,'Train 행의 정답 SID 보기',13,700)
b+=T(x1,y+26,'정답',11,700,G)+T(x1+120,y+26,'정답 SID',11,700,G)
rows=[('잉크 카트리지','2-1-2-…',1),('볼펜','0-3-1-…',0),('만년필 닙','2-1-0-…',1),('잉크 카트리지','2-1-2-…',1),('노트','1-0-4-…',0),('컨버터','2-1-3-…',1)]
for i,(n,s,h) in enumerate(rows):
    yy=y+34+i*24
    b+=R(x1,yy,290,21,TBG if h else ROW,'none',1,4)
    b+=T(x1+8,yy+15,n,11.5,700 if h else 400,K if h else '#9aa0a6')
    if h:b+=f'<text x="{x1+120}" y="{yy+15}" font-size="11.5"><tspan font-weight="700" fill="{TS}">2-1-</tspan><tspan font-weight="700" fill="{NAVY}">{s[4]}</tspan><tspan fill="{K}">{s[5:]}</tspan></text>'
    else:b+=T(x1+120,yy+15,s,11.5,400,'#9aa0a6')
    b+=T(x1+282,yy+15,'✓' if h else '제외',11,700 if h else 400,TS if h else '#9aa0a6','end')
b+=T(x1,y+34+6*24+14,'⋮  2-1로 시작하는 행 = 60개',11.5,700,K)
b+=Rt(318,346,y+100)
# panel2 counts
x2=356
b+=Badge(x2+10,y,'2')+T(x2+26,y+5,'3번째 자리(v)별로 세기',13,700)
cnt=[('v=0','12','만년필 닙'),('v=2','40','잉크 카트리지'),('v=3','8','컨버터'),('그 외 13칸','0','')]
b+=T(x2,y+26,'v',11,700,G)+T(x2+96,y+26,'행 수',11,700,G)
for i,(v,c,n) in enumerate(cnt):
    yy=y+34+i*24
    b+=R(x2,yy,270,21,ROW if i%2==0 else '#fff','none',1,4)
    b+=T(x2+8,yy+15,v,11.5,700,NAVY)+T(x2+96,yy+15,c,11.5,700)+T(x2+262,yy+15,n,11,400,G,'end')
b+=R(x2,y+34+4*24,270,22,LB,'none',1,4)+T(x2+8,y+34+4*24+15,'합계',11.5,700)+T(x2+96,y+34+4*24+15,'60',11.5,700,NAVY)
b+=Rt(634,662,y+100)
# panel3 pi
x3=672
b+=Badge(x3+10,y,'3')+T(x3+26,y+5,'+1 해서 비율 π',13,700)
b+=T(x3,y+26,'π(v | 2-1) = (행 수 + 1) / (60 + 16)',11.5,700,NAVY)
pis=[('v=0','13/76','0.17',0),('v=2','41/76','0.54',1),('v=3','9/76','0.12',0),('그 외 (각 칸)','1/76','0.013',0)]
for i,(v,f,p,h) in enumerate(pis):
    yy=y+34+i*24
    b+=R(x3,yy,312,21,TBG if h else (ROW if i%2==0 else '#fff'),'none',1,4)
    b+=T(x3+8,yy+15,v,11.5,700,TS if h else NAVY)+T(x3+110,yy+15,f,11.5,400,TS if h else K)+T(x3+302,yy+15,p,11.5,700,TS if h else K,'end')
b+=R(x3,y+34+4*24,312,22,LB,'none',1,4)+T(x3+8,y+34+4*24+15,'합계',11.5,700)+T(x3+302,y+34+4*24+15,'76/76 = 1',11.5,700,NAVY,'end')
b+=T(x3,y+34+5*24+14,'이 값들이 표 3 "2-1" 줄의 16칸',11.5,700,TS)
# general
gy=y+34+6*24+30
b+=R(16,gy,968,64,ROW,'none',1,6)
b+=T(30,gy+26,'일반화:  π(v | p) = ( N(p‖v) + 1 ) / ( N(p) + 16 )',14,700,NAVY)
b+=T(30,gy+50,'N(p) = Train 정답 SID가 p로 시작하는 행 수 · N(p‖v) = 그중 다음 자리가 v인 행 수 · 상품 개수가 아니라 정답으로 나온 횟수',12,400,K)
H=gy+76
open('s51.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(n4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(n7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
open('chars11.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
