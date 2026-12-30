import re
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';AR='#8a939c';BOX='#eef0f7';SUB='#8ea6cf';ROW='#f5f6f8'
def T(x,y,s,sz=14,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=6):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.4"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
W,H=1280,720;b=''
b+=T(22,52,'Proposed Method:',34,700)+T(338,52,'Reachability-Aware Guided Beam Search',26,700)
b+=T(30,86,'3.2. User-Semantic Alignment · ① 사용자 벡터 qᵤ',19,400,SUB)
b+=T(30,132,'GR은 고정하고 Linear Layer만 학습해, 사용자 벡터를 상품 텍스트 공간에 맞춤',21,700)
b+=f'<text x="30" y="160" font-size="15.5" fill="{G}">GR 출력과 상품 텍스트 벡터는 서로 다른 공간 → <tspan font-weight="700" fill="{TS}">이어 주는 변환 W</tspan>를 학습</text>'
# pipeline
y=200
b+=T(30,y,'구조',16,700)
items=[('이력 SID','최근 10개','#fff',BD,K),('GR Encoder','고정',LB,NAVY,NAVY),('Pooling','평균 · 128','#fff',BD,K),('Linear W','128×128 · 학습',TBG,TS,TS),('정규화','qᵤ (128)','#fff',NAVY,NAVY)]
x=30;w=150
for i,(t,d,f,s,c) in enumerate(items):
    b+=R(x,y+18,w,50,f,s,1.3,6)+T(x+w/2,y+39,t,14,700,c,'middle')+T(x+w/2,y+58,d,12,400,G,'middle')
    if i<4:b+=Rt(x+w+6,x+w+34,y+43)
    x+=w+40
b+=T(30,y+96,'상품 벡터 tᵢ (텍스트 → PCA, 128)는 고정 · 유사도 = qᵤ · tᵢ',13,400,G)
# training card
cy=330
b+=R(30,cy,560,300,BOX,'none',1,12)
b+=T(54,cy+36,'학습 (추론 전에 한 번)',17,700)
b+=T(54,cy+62,'Train 한 줄: 이력 → 정답 상품',13.5,400,G)
st=[('①','이력으로 qᵤ 계산',K,400),('②','모든 상품과 유사도 → ÷ τ(0.07) → softmax',K,400),('③','loss = −log(정답 상품 확률)',K,400),('④','loss가 줄도록 W만 수정',TS,700)]
for i,(n,s,c,ww) in enumerate(st):b+=T(54,cy+106+i*34,f'{n}  {s}',15,ww,c)
b+=T(54,cy+262,'Train 전체 반복 → qᵤ가 정답 상품 쪽을 가리킴',14,700,NAVY)
# example card
ex=620
b+=R(ex,cy,500,300,'#fff',BD,1,12)
b+=T(ex+24,cy+36,'예: 정답이 잉크인 한 줄',17,700)
for c,dx in [('',0),('학습 전',220),('학습 후',360)]:b+=T(ex+24+dx,cy+76,c,13,700,G)
rows=[('잉크 (정답) 확률','0.06','0.79',1),('닙 확률','0.12','0.19',0),('노트 확률','0.38','0.01',0),('loss','2.82','0.23',1)]
for i,(a,p,q,h) in enumerate(rows):
    yy=cy+90+i*36
    b+=R(ex+16,yy,468,30,TBG if (h and i==0) else ROW,'none',1,5)
    b+=T(ex+24,yy+20,a,14,700 if h else 400,TS if i==0 else K)+T(ex+244,yy+20,p,14,400)+T(ex+384,yy+20,q,14,700 if h else 400,TS if h else K)
b+=T(ex+24,cy+262,'닙(잉크와 텍스트 비슷)도 같이 오름',14,700,TS)
b+=T(30,700,'숫자는 설명용 · τ, 이력 길이, 차원, PCA는 공개 코드 기준',12,400,G)
open('s59.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(x4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(x7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
open('chars19.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
