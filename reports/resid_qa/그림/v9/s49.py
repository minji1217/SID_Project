import re
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';AR='#8a939c';ROW='#f5f6f8';BOX='#eef0f7';SUB='#8ea6cf'
def T(x,y,s,sz=12,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=5):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def L(x1,y1,x2,y2,c=BD):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="1.3"/>'
def Dn(x,y1,y2):return L(x,y1,x,y2-1,AR)+f'<path d="M{x-5},{y2-7} L{x},{y2} L{x+5},{y2-7}" fill="none" stroke="{AR}" stroke-width="1.3"/>'
def Badge(x,y,n):return f'<circle cx="{x}" cy="{y}" r="10" fill="{NAVY}"/>'+T(x,y+4,n,11.5,700,'#fff','middle')
def node(x,y,s,f='#fff',st=BD,c=K,w=30):return R(x-w/2,y-11,w,22,f,st,1.2,5)+T(x,y+4,s,11.5,700,c,'middle')
W,H=1280,720;b=''
b+=T(22,52,'Proposed Method',34,700)
b+=T(30,86,'3-1. Popularity Calibration (논문 4.2)',19,400,SUB)
b+=T(30,136,'Train 빈도로 구한 사전확률만큼 logit을 낮춰 인기 토큰의 우위를 줄임',21,700)
b+=T(40,184,'문제',18,700)
b+=T(40,212,'모델 확률 = "이 사용자에게 맞아서" + "원래 흔해서" 받은 점수',15.5)
b+=T(40,238,'→ 흔해서 받은 점수 때문에 Head prefix가 Beam을 먼저 차지',15.5)
b+=R(28,266,672,350,BOX,'none',1,14)
bx=50
b+=T(bx,300,'계산 과정',18,700)+T(bx+86,300,'Train으로 한 번만 계산 · 모든 사용자 공통',13,400,G)
st=[('STEP1. 빈도 세기',['Train에서 상품마다 정답(다음 클릭)으로 나온 횟수','→ 그 상품 SID가 지나는 prefix마다 합산']),
    ('STEP2. 사전확률 π(v | p)',['prefix p 다음에 코드 v가 오는 비율 · 자리마다 표 1개 (c1 ~ c6)','π(v | p) = (횟수 + 1) / (합계 + 16)   +1: 0회 코드 보정']),
    ('STEP3. 디코딩 시 logit 보정',['보정 logit = logit − λ · log π(v | p)   (λ = 0.5)','흔한 코드는 조금, 드문 코드는 많이 오름 → 상대적 우위 감소'])]
y=340
for h,ls in st:
    b+=T(bx,y,h,16.5,700)
    for i,l in enumerate(ls):b+=T(bx,y+26+i*24,l,14.5,700 if ('=' in l and 'logit' in l) else 400,NAVY if ('=' in l and 'logit' in l) else K)
    y+=92
b+=T(30,640,'세부 계산(정답 칸만 셈, +1 스무딩, prefix별 표): 공개 코드 기준',12,400,G)
b+=f'<path d="M24,664 h22 v-8 l14,14 l-14,14 v-8 h-22 z" fill="#a9a9a9"/>'
b+=T(72,678,'흔해서 받은 점수 제거 → Tail prefix가 Beam에 들어갈 자리 확보',18)
# right figure
rx=736
b+=T(rx,176,'예시 (설명용 · SID 2자리, 코드 3개)',14,700)
b+=R(rx,188,520,452,'#fff',BD,1,10)
# step1 tree
b+=Badge(rx+20,212,'1')+T(rx+36,217,'정답 횟수를 SID 길에 더하기',13,700)
tx=rx+150;ty=242
b+=node(tx,ty,'시작',LB,NAVY,NAVY,42)
l1={0:(rx+62,'50'),1:(rx+150,'30'),2:(rx+238,'8')}
leaf=[(0,rx+38,'볼펜1',30,'1'),(0,rx+86,'볼펜2',20,'2'),(1,rx+150,'노트',30,'0'),(2,rx+214,'닙',3,'1'),(2,rx+262,'잉크',5,'2')]
for v,(x,c) in l1.items():
    b+=L(tx,ty+11,x,286);b+=T((tx+x)/2+(10 if x>tx else -10 if x<tx else 8),273,c,11.5,700,TS,'middle');b+=node(x,297,str(v))
for v,x,n,c,s in leaf:
    b+=L(l1[v][0],308,x,336);b+=node(x,347,s);b+=T(x,374,n,11,400,K,'middle')+T(x,389,f'{c}회',10.5,700,G,'middle')
b+=T(rx+300,262,'상품 횟수를 그 상품이',11.5,400,G)+T(rx+300,279,'지나는 갈림길에 모두 더함',11.5,400,G)
b+=T(rx+300,303,'예: 2 → 닙 3 + 잉크 5 = 8',11.5,700,TS)
b+=L(rx+14,404,rx+506,404,'#e3e6ea')
# step2 table
b+=Badge(rx+20,428,'2')+T(rx+36,433,'갈림길마다 비율 π (표 1 · c1 고르기)',13,700)
cw=[90,96,150,150];cols=['v','횟수','π = (횟수+1)/(88+3)','']
cx=[rx+14];[cx.append(cx[-1]+w) for w in cw]
rows=[('0','50','0.56','흔함'),('1','30','0.34',''),('2','8','0.10','드묾')]
for k,c in enumerate(cols):b+=T(cx[k]+6,456,c,10.5,700,G)
for i,r in enumerate(rows):
    yy=462+i*23;hl=i==2
    b+=R(rx+14,yy,492,21,TBG if hl else (ROW if i%2==0 else '#fff'),'none',1,4)
    for k,v in enumerate(r):b+=T(cx[k]+6 if k<3 else rx+498,yy+15,v,11.5,700 if k==0 else 400,TS if hl and k>0 else (G if k==3 else K),'start' if k<3 else 'end')
b+=L(rx+14,540,rx+506,540,'#e3e6ea')
# step3
b+=Badge(rx+20,564,'3')+T(rx+36,569,'logit − 0.5 · log π',13,700)
b+=T(rx+40,596,'v=0: −0.5 × log 0.56 = +0.29',12.5,400)
b+=T(rx+40,620,'v=2: −0.5 × log 0.10 = +1.16',12.5,700,TS)
b+=T(rx+290,596,'흔한 코드: 조금 오름',12,400,G)+T(rx+290,620,'드문 코드: 많이 오름',12,700,TS)
b+=T(rx,660,'실제는 6자리 · 코드 16개 → 표 6개, 분모 +16',11.5,400,G)
open('s49.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(k4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(k7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
open('chars9.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
