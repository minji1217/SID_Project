import re
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';AR='#8a939c';ROW='#f5f6f8';BOX='#eef0f7';SUB='#8ea6cf'
def T(x,y,s,sz=13,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=4):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def L(x1,y1,x2,y2,c=BD):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="1.3"/>'
def Rt(x1,x2,y):return L(x1,y,x2-1,y,AR)+f'<path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
W,H=1280,720;b=''
b+=T(22,52,'Proposed Method:',34,700)+T(338,52,'Reachability-Aware Guided Beam Search',26,700)
b+=T(30,86,'3.2. User-Semantic Alignment',19,400,SUB)
b+=T(30,130,'prefix 아래 상품들이 사용자와 얼마나 비슷한지로, 관련 있는 prefix에 가점',21,700)
b+=f'<text x="30" y="160" font-size="15.5" fill="{G}">인기도 보정만 하면 <tspan font-weight="700" fill="{TS}">"드물기만 한" 무관한 Tail</tspan>도 함께 올라옴 → 사용자 관심으로 걸러 냄</text>'
b+=R(22,176,1236,262,BOX,'none',1,14)
y=208
# STEP1
x1=44
b+=T(x1,y,'STEP1. 사용자·상품 벡터',16,700)
b+=T(x1,y+24,'둘 다 길이 1로 맞춤 → 내적 = 코사인 유사도',13,400,G)
b+=R(x1,y+36,330,62,'#fff','none',1,6)
b+=T(x1+12,y+58,'사용자 qᵤ',13.5,700,NAVY)+T(x1+12,y+80,'128차원',11.5,400,G)+T(x1+92,y+58,'이력 → GR Encoder(고정) → Pooling(평균)',12.5,400)
b+=T(x1+92,y+82,'→ Linear Layer(새로 학습) → 정규화',12.5,400)
b+=R(x1,y+104,330,38,'#fff','none',1,6)
b+=T(x1+12,y+128,'상품 tᵢ',13.5,700,NAVY)+T(x1+92,y+128,'텍스트 임베딩(2560) → PCA(128) → 정규화',12.5,400)
b+=T(x1,y+164,'[학습] 학습 완료된 GR은 고정, Linear Layer만 Train으로 학습',13,700,NAVY)
b+=T(x1,y+184,'qᵤ가 정답 상품의 tᵢ에 가장 가깝도록 (cross-entropy)',12.5,400,K)
b+=T(x1,y+212,'[추론] Test 요청마다 qᵤ 계산 → 유사도 qᵤ · tᵢ',13,700,TS)
b+=Rt(388,420,y+110)
# STEP2
x2=432
b+=T(x2,y,'STEP2. prefix 관련성 Φᵤ(p)',16,700)
b+=T(x2,y+24,'prefix p 아래 모든 상품과의 유사도를 모음',13,400,G)
b+=R(x2,y+36,330,44,'#fff',NAVY,1.2,6)
b+=T(x2+14,y+64,'Φᵤ(p) = log 평균 exp(qᵤ · tᵢ / τ)',14.5,700,NAVY)
b+=T(x2,y+104,'예: prefix "2" 아래 = 닙 0.45, 잉크 0.55',13,400,K)
b+=T(x2,y+126,'÷ τ(0.07) → 6.43, 7.86',13,400,K)
b+=T(x2,y+148,'→ exp → 평균 → log = 7.38',13,700,TS)
b+=T(x2,y+176,'가장 비슷한 상품이 값을 좌우',13,400,G)
b+=T(x2,y+198,'(7.38 ≈ 잉크 7.86)',13,400,G)
b+=Rt(776,808,y+110)
# STEP3
x3=820
b+=T(x3,y,'STEP3. 관련성 변화만큼 가점',16,700)
b+=T(x3,y+24,'v를 붙였을 때 관련성이 좋아진 만큼',13,400,G)
b+=R(x3,y+36,416,44,'#fff',NAVY,1.2,6)
b+=T(x3+14,y+64,'가점 = β · ( Φᵤ(p‖v) − Φᵤ(p) )    (β = 0.4)',14.5,700,NAVY)
rows=[('시작 → 0 (볼펜 쪽)','3.01 − 6.31','−1.32',0),('시작 → 1 (노트 쪽)','3.19 − 6.31','−1.25',0),('시작 → 2 (잉크 쪽)','7.38 − 6.31','+0.43',1)]
for i,(a,d,g,h) in enumerate(rows):
    yy=y+92+i*28
    b+=R(x3,yy,416,25,TBG if h else '#fff','none',1,4)
    b+=T(x3+10,yy+18,a,13,700 if h else 400,TS if h else K)+T(x3+210,yy+18,d,13,400,TS if h else K)+T(x3+406,yy+18,g,13.5,700,TS if h else K,'end')
b+=T(x3,y+196,'관련 있는 가지는 +, 무관한 가지는 −',13,700,TS)
b+=T(x3,y+218,'차이를 쓰므로 경로 길이와 무관 (최종 상품 관련성만 남음)',12.5,400,G)
# bottom tree
ty=470
b+=T(30,ty,'예시 · 1번째 자리 (사용자 이력: 만년필 → 잉크·닙과 유사도 높음)',16,700,NAVY)
tx=330;tyy=ty+40
nodes={'시작':(tx,tyy,'6.31')}
b+=R(tx-44,tyy-14,88,28,LB,NAVY,1.2,6)+T(tx,tyy+5,'시작 Φ 6.31',12.5,700,NAVY,'middle')
c1=[(110,'0','3.01',[('볼펜1',0.20),('볼펜2',0.22)],0),(330,'1','3.19',[('노트',0.25),('수첩',0.18)],0),(550,'2','7.38',[('닙',0.45),('잉크',0.55)],1)]
for x,n,phi,items,h in c1:
    b+=L(tx,tyy+14,x,tyy+52-14)
    b+=R(x-50,tyy+38,100,28,TBG if h else '#fff',TS if h else BD,1.2,6)+T(x,tyy+57,f'{n}  Φ {phi}',12.5,700,TS if h else K,'middle')
    for k,(it,s) in enumerate(items):
        ix=x-48+k*96
        b+=L(x,tyy+66,ix+0,tyy+96)
        b+=R(ix-44,tyy+96,88,44,'#fff',BD,1,5)+T(ix,tyy+114,it,12,700,K,'middle')+T(ix,tyy+132,f'유사도 {s:.2f}',11.5,400,TS if s>0.4 else G,'middle')
# right: phi table
cx=720;cy=ty-14
b+=T(cx,ty,'prefix별 Φ 계산 (÷τ → exp → 평균 → log)',16,700,NAVY)
cols=[('prefix',0),('아래 상품 (유사도)',90),('exp 평균',330),('Φ',470)]
for c,dx in cols:b+=T(cx+10+dx,ty+30,c,12.5,700,G)
rows=[('시작','6개 전부','549','6.31',0),('0','볼펜1 0.20, 볼펜2 0.22','20.3','3.01',0),('1','노트 0.25, 수첩 0.18','24.3','3.19',0),('2','닙 0.45, 잉크 0.55','1,602','7.38',1)]
for k,(p,it,m,ph,h) in enumerate(rows):
    yy=ty+40+k*32
    b+=R(cx,yy,538,28,TBG if h else (ROW if k%2==0 else '#fff'),'none',1,4)
    for (v,dx),wt in zip([(p,0),(it,90),(m,330),(ph,470)],[700,400,400,700]):
        b+=T(cx+10+dx,yy+19,v,13,wt,TS if h else K)
b+=T(cx,ty+186,'τ = 0.07로 나눠서 유사도 차이가 크게 벌어짐 → 가장 비슷한 상품이 Φ를 좌우',12.5,400,G)
b+=T(cx,ty+208,'(prefix 2의 7.38 ≈ 잉크 혼자일 때 7.86)',12.5,400,G)
b+=T(30,708,'숫자는 설명용 · Φ는 사용자마다 디코딩 전에 한 번 계산해 재사용 · 세부(PCA 128차원, τ = 0.07)는 공개 코드 기준',12,400,G)
open('s53.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(q4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(q7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
open('chars13.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
