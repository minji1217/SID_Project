import re
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';LN='#9db1c6';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';BOX='#eef0f7';SUB='#8ea6cf'
def T(x,y,s,sz=16,w=400,c=K,a='start',it=False):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}"{" font-style=\"italic\"" if it else ""}>{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=6):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
W,H=1280,720;b=''
b+=T(22,52,'Proposed Method',34,700)
b+=T(30,86,'3. Reachability-Aware Guided Beam Search (논문 4.2)',19,400,SUB)
b+=T(30,132,'Beam에 사용자 관련 Tail prefix가 남도록 점수 보정',23,700)
# left box
b+=R(24,152,800,470,BOX,'none',1,16)
x=50;y=190
b+=T(x,y,'기존 Beam Search의 한계 (Observation 3)',18,700)
b+=T(x,y+28,'작은 Beam(B=20) → 확률 높은 Head prefix가 Beam 채움 → Tail prefix 초기 탈락',15.5)
b+=T(x,y+52,'→ 정답 근처 SID가 안 남음 → 부분 매칭으로도 복구 불가',15.5)
y=300
b+=T(x,y,'STEP1. 인기도 보정 (Popularity Calibration)',18,700)
b+=T(x,y+28,'학습 빈도로 전이 사전확률 π(v|p) 추정 → logit에서 λ·log π(v|p) 빼기',15.5)
b+=T(x,y+52,'→ "흔해서 받은 점수" 제거 → Tail prefix 자리 확보',15.5)
y=410
b+=T(x,y,'STEP2. 사용자 관심 점수 (User-Semantic Alignment)',18,700)
b+=T(x,y+28,'Φᵤ(p): prefix p 아래 상품들과 사용자 벡터의 유사도',15.5)
b+=T(x,y+52,'→ 인기도 보정만 하면 무관한 Tail도 남음 → 사용자와 관련 있는 가지에 가점',15.5)
y=520
b+=T(x,y,'STEP3. 두 신호 합친 점수로 상위 B개 prefix 유지',18,700)
b+=T(x+8,y+32,'S(p‖v) = S(p) + log P̃(v | Hᵤ, p) + β · ( Φᵤ(p‖v) − Φᵤ(p) )',17,400,K,'start',True)
b+=T(x+8,y+56,'P̃: 인기도 보정 확률 · Φ 변화: 이 코드를 붙였을 때 사용자 관련성 변화',13,400,G)
b+=T(48,648,'추천 모델은 고정, 사용자 벡터용 선형층만 학습 · λ = 0.5, β = 0.4',13,400,G)
# bottom arrow
b+=f'<path d="M30,672 h22 v-8 l14,14 l-14,14 v-8 h-22 z" fill="#a9a9a9"/>'
b+=T(80,686,'관련 Tail prefix가 Beam에 남음 → 부분 매칭이 쓸 재료 확보',19,400)
# right example
rx=852;ry=160;rw=404
b+=T(rx,ry+8,'예시: 1단계 후보 4개, B = 2 (설명용)',15,700)
b+=T(rx,ry+30,'사용자 이력: 만년필, 잉크 → 정답은 만년필 용품(C) 아래',12.5,400,G)
cols=['표준','+인기도 보정','+사용자 관심']
vals=[[-0.69,-1.20,-2.30,-2.30],[-0.39,-0.60,-0.89,-0.34],[-0.59,-0.80,-0.29,-0.74]]
rows=[('A 볼펜류','Head'),('B 노트류','Head'),('C 만년필 용품','Tail · 관련'),('D 측정 공구','Tail · 무관')]
c0=rx+150;cw=84;ty=ry+52
for j,c in enumerate(cols):b+=T(c0+j*cw+cw/2,ty+14,c,12.5,700,NAVY,'middle')
for i,(n,g) in enumerate(rows):
    yy=ty+26+i*50
    b+=R(rx,yy,rw,44,'#fff',BD,1,6)
    b+=T(rx+12,yy+19,n,14,700,K)+T(rx+12,yy+36,g,11.5,400,TS if 'Tail' in g else G)
for j in range(3):
    top=sorted(range(4),key=lambda i:-vals[j][i])[:2]
    for i in range(4):
        yy=ty+26+i*50;keep=i in top
        good=(j==2 and i==2)
        b+=R(c0+j*cw+6,yy+7,cw-12,30,TBG if good else (LB if keep else '#f5f6f7'),TS if good else (NAVY if keep else 'none'),1.2,5)
        b+=T(c0+j*cw+cw/2,yy+27,f'{vals[j][i]:+.2f}'.replace('-','−'),13.5,700,TS if good else (NAVY if keep else '#9aa0a6'),'middle')
yy=ty+26+4*50+8
res=['C 탈락','D(무관) 통과','C(관련) 통과']
for j,r in enumerate(res):b+=T(c0+j*cw+cw/2,yy+12,r,11.5,700,TS if j==2 else G,'middle')
b+=T(rx,yy+44,'테두리 = 점수 상위 2개 = Beam 통과',12,400,G)
b+=R(rx,yy+60,rw,104,'#fafbfc',BD,1,8)
b+=T(rx+14,yy+84,'① 표준: 확률 높은 Head(A, B)가 Beam 차지',13,400,K)
b+=T(rx+14,yy+108,'② 인기도 보정: 아주 드문 D가 올라옴 (무관)',13,400,K)
b+=T(rx+14,yy+132,'③ 사용자 관심: 관련 있는 C가 Beam에 남음',13,700,TS)
b+=T(rx+14,yy+152,'λ = 0.5, β = 0.4 적용 · 숫자는 가상 값',11,400,G)
open('s44.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(d4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(d7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
open('chars4.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
