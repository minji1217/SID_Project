import re
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';AR='#8a939c';ROW='#f5f6f8'
def T(x,y,s,sz=12,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=5):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def L(x1,y1,x2,y2,c=BD):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="1.3"/>'
def Rt(x1,x2,y):return L(x1,y,x2-1,y,AR)+f'<path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.3"/>'
def Badge(x,y,n):return f'<circle cx="{x}" cy="{y}" r="10" fill="{NAVY}"/>'+T(x,y+4,n,11.5,700,'#fff','middle')
def node(x,y,s,f='#fff',st=BD,c=K,w=34):return R(x-w/2,y-12,w,24,f,st,1.2,5)+T(x,y+4,s,12,700,c,'middle')
W,H=1000,330;b=''
# panel 1: tree
b+=Badge(20,22,'1')+T(36,27,'Train 정답 횟수를 SID 길에 더하기',13,700)
rx,ry=150,62
b+=node(rx,ry,'시작',LB,NAVY,NAVY,44)
l1={0:(62,'50'),1:(150,'30'),2:(238,'8')}
leaf=[(0,40,'볼펜1','0-1',30),(0,84,'볼펜2','0-2',20),(1,150,'노트','1-0',30),(2,216,'닙','2-1',3),(2,260,'잉크','2-2',5)]
for v,(x,c) in l1.items():
    b+=L(rx,ry+12,x,128-12)
    b+=T((rx+x)/2+(10 if x>rx else -10 if x<rx else 8),100,c,11.5,700,TS,'middle')
    b+=node(x,128,str(v))
for v,x,n,s,c in leaf:
    px=l1[v][0];b+=L(px,140,x,184)
    b+=node(x,196,s.split('-')[1]);b+=T(x,226,n,11,400,K,'middle')+T(x,242,f'{c}회',11,700,G,'middle')
b+=T(20,276,'상품 횟수를 그 상품이 지나는',11.5,400,G)
b+=T(20,293,'모든 갈림길에 더함 (예: 2 → 3+5 = 8)',11.5,400,G)
b+=Rt(298,326,150)
# panel 2: tables
x2=340
b+=Badge(x2+10,22,'2')+T(x2+26,27,'갈림길마다 표 한 줄 → 자리마다 표 1개',13,700)
def tbl(x,y,title,rows,hl=None):
    s=T(x,y,title,12,700,NAVY)
    cw=[70,62,62,62];cols=['prefix','v=0','v=1','v=2']
    cx=[x];[cx.append(cx[-1]+w) for w in cw]
    for k,c in enumerate(cols):s+=T(cx[k]+6,y+20,c,10.5,700,G)
    for i,r in enumerate(rows):
        yy=y+26+i*24
        s+=R(x,yy,sum(cw),22,TBG if hl==i else (ROW if i%2==0 else '#fff'),'none',1,4)
        for k,v in enumerate(r):s+=T(cx[k]+6,yy+15,v,11.5,700 if k==0 else 400,TS if hl==i and k>0 else K)
    return s
b+=tbl(x2,58,'표 1 · c1 고르기',[['시작','50','30','8']],hl=0)
b+=tbl(x2,128,'표 2 · c2 고르기',[['0','0','30','20'],['1','30','0','0'],['2','0','3','5']])
b+=T(x2,252,'⋮  표 6 · c6 고르기 (줄 = c1~c5)',12,700,G)
b+=T(x2,276,'줄 = 이미 정한 앞자리 (실제 있는 것만)',11.5,400,G)
b+=T(x2,293,'칸 = 다음 코드 v (실제 16칸)',11.5,400,G)
b+=Rt(612,640,150)
# panel 3: formula
x3=654
b+=Badge(x3+10,22,'3')+T(x3+26,27,'줄마다 비율 π → 디코딩에서 빼기',13,700)
b+=R(x3,46,330,58,LB,'none',1,8)
b+=T(x3+14,70,'π(v | p) = (횟수 + 1) / (줄 합 + 16)',14,700,NAVY)
b+=T(x3+14,92,'+1: 0회 칸도 log 계산되게 (스무딩)',11,400,G)
b+=T(x3,132,'예: 표 1 "시작" 줄 (코드 3개라 +3)',12,700)
rows=[('v=0','51/91 = 0.56','흔함'),('v=1','31/91 = 0.34',''),('v=2','9/91 = 0.10','드묾')]
for i,(a,bv,c) in enumerate(rows):
    yy=142+i*24;hl=i==2
    b+=R(x3,yy,330,22,TBG if hl else (ROW if i%2==0 else '#fff'),'none',1,4)
    b+=T(x3+8,yy+15,a,11.5,700)+T(x3+70,yy+15,bv,11.5,400,TS if hl else K)+T(x3+320,yy+15,c,11,400,TS if hl else G,'end')
b+=R(x3,226,330,52,'#fff',NAVY,1.2,8)
b+=T(x3+14,248,'보정 logit = logit − 0.5 · log π',13.5,700,NAVY)
b+=T(x3+14,268,'드문 코드일수록 점수가 더 많이 오름',11.5,400,K)
b+=T(x3,300,'Train으로 한 번만 계산 · 모든 사용자 공통 · 숫자는 설명용',11,400,G)
open('s48.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(h4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(h7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
open('chars8.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
