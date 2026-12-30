import re
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';AR='#8a939c';BOX='#eef0f7';SUB='#8ea6cf'
def T(x,y,s,sz=14,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=6):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.4"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
W,H=1280,720;b=''
b+=T(22,52,'Proposed Method:',34,700)+T(338,52,'Reachability-Aware Guided Beam Search',26,700)
b+=T(30,86,'3.2. User-Semantic Alignment',19,400,SUB)
b+=T(30,132,'prefix 아래에 사용자와 비슷한 상품이 있으면 가점',21,700)
b+=f'<text x="30" y="160" font-size="15.5" fill="{G}">인기도 보정만 하면 <tspan font-weight="700" fill="{TS}">"드물기만 한" 무관한 Tail</tspan>도 올라옴 → 사용자 관심으로 걸러 냄</text>'
# flow
fy=196
names=['① 사용자 벡터 qᵤ','② 상품 벡터 tᵢ','③ prefix 관련성 Φ','④ 가점 → Beam']
x=30
for i,n in enumerate(names):
    w=178
    b+=R(x,fy,w,38,'#fff',NAVY,1.2,6)+T(x+w/2,fy+24,n,14,700,NAVY,'middle')
    if i<3:b+=Rt(x+w+8,x+w+36,fy+19)
    x+=w+44
b+=T(30,fy+62,'학습하는 건 ①의 Linear Layer 하나 · ②~④는 계산만',13,400,G)
# cards 2x2
cw=540;ch=152;gx=34;gy=20;cx0=30;cy0=292
cards=[
 ('① 사용자 벡터 qᵤ','128차원',[('이력 → GR Encoder(고정) → 평균 → Linear → 정규화',K,400),('Linear만 Train으로 학습: qᵤ가 정답 상품 tᵢ에 가깝도록',K,400),('→ "이 사용자가 다음에 살 상품의 텍스트 방향"',NAVY,700)]),
 ('② 상품 벡터 tᵢ','128차원',[('텍스트 임베딩(2560) → PCA(128) → 정규화, 고정',K,400),('유사도 = qᵤ · tᵢ (코사인)',K,400),('→ 인기도와 무관, Tail도 텍스트만 비슷하면 높음',NAVY,700)]),
 ('③ prefix 관련성 Φᵤ(p)','',[('Φᵤ(p) = log 평균 exp( qᵤ · tᵢ / τ ),  τ = 0.07',NAVY,700),('예: prefix 2 아래 닙 0.45, 잉크 0.55 → Φ = 7.38',K,400),('→ 가장 비슷한 상품이 값을 좌우',G,400)]),
 ('④ 가점','',[('가점 = β · ( Φᵤ(p‖v) − Φᵤ(p) ),  β = 0.4',NAVY,700),('예: 잉크 쪽 가지 +0.43, 볼펜 쪽 가지 −1.32',K,400),('→ 관련 있는 가지는 +, 무관한 가지는 −',TS,700)])]
for k,(t,d,ls) in enumerate(cards):
    x=cx0+(k%2)*(cw+gx);y=cy0+(k//2)*(ch+gy)
    b+=R(x,y,cw,ch,BOX,'none',1,12)
    b+=T(x+24,y+36,t,17,700)+(T(x+cw-24,y+36,d,13,400,G,'end') if d else '')
    for i,(l,c,w) in enumerate(ls):b+=T(x+24,y+70+i*28,l,14,w,c)
b+=T(30,704,'숫자는 설명용 · τ = 0.07, PCA, 차원은 공개 코드 기준',12,400,G)
open('s58.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(w4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(w7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
open('chars18.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
