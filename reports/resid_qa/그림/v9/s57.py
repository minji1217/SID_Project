import re
from strip32 import strip
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';AR='#8a939c';ROW='#f5f6f8';BOX='#eef0f7';SUB='#8ea6cf'
def T(x,y,s,sz=13,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=4):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def L(x1,y1,x2,y2,c=BD):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="1.3"/>'
W,H=1280,720;b=''
b+=T(22,52,'Proposed Method:',34,700)+T(338,52,'Reachability-Aware Guided Beam Search',26,700)
b+=T(30,86,'3.2. User-Semantic Alignment (2/2) · ③④ prefix 관련성과 가점',19,400,SUB)
b+=T(30,128,'prefix 아래에 사용자와 비슷한 상품이 있으면 가점, 없으면 감점',20,700)
b+=strip(148,[2,3])
# module 3
y=262
b+=R(22,y,612,406,BOX,'none',1,14)
b+=T(40,y+30,'③ prefix 관련성 Φᵤ(p)',16,700)
b+=T(40,y+52,'추론 때 사용자마다 한 번 계산해 표로 저장 → 디코딩 중 꺼내 씀',12.5,400,G)
b+=R(40,y+64,576,42,'#fff',NAVY,1.2,6)
b+=T(56,y+91,'Φᵤ(p) = log 평균 exp( qᵤ · tᵢ / τ )   (τ = 0.07)',15,700,NAVY)
b+=T(40,y+130,'순서: 유사도 → ÷ τ → exp → 평균 → log',13,700)
# tree
tx=328;ty=y+162
b+=R(tx-50,ty-14,100,28,LB,NAVY,1.2,6)+T(tx,ty+5,'시작 Φ 6.31',12.5,700,NAVY,'middle')
c1=[(130,'0','3.01',[('볼펜1',0.20),('볼펜2',0.22)],0),(328,'1','3.19',[('노트',0.25),('수첩',0.18)],0),(526,'2','7.38',[('닙',0.45),('잉크',0.55)],1)]
for x,n,phi,items,h in c1:
    b+=L(tx,ty+14,x,ty+42)
    b+=R(x-50,ty+42,100,28,TBG if h else '#fff',TS if h else BD,1.2,6)+T(x,ty+61,f'{n}  Φ {phi}',12.5,700,TS if h else K,'middle')
    for k,(it,s) in enumerate(items):
        ix=x-46+k*92
        b+=L(x,ty+70,ix,ty+92)
        b+=R(ix-42,ty+92,84,42,'#fff',BD,1,5)+T(ix,ty+109,it,12,700,K,'middle')+T(ix,ty+127,f'유사도 {s:.2f}',11.5,400,TS if s>0.4 else G,'middle')
b+=T(40,y+330,'예: prefix 2 = 닙 0.45, 잉크 0.55',13,400)
b+=T(40,y+352,'÷ 0.07 → 6.43, 7.86 → exp → 평균 → log = 7.38',13,700,TS)
b+=T(40,y+382,'τ가 작아 차이가 크게 벌어짐 → 가장 비슷한 상품이 Φ를 좌우 (7.38 ≈ 7.86)',12.5,400,G)
# module 4
x4=652
b+=R(x4,y,606,406,BOX,'none',1,14)
b+=T(x4+18,y+30,'④ 관련성 변화만큼 가점',16,700)
b+=T(x4+18,y+52,'Beam의 매 단계, 후보(p에 v를 붙인 것)마다 계산',12.5,400,G)
b+=R(x4+18,y+64,570,42,'#fff',NAVY,1.2,6)
b+=T(x4+34,y+91,'가점 = β · ( Φᵤ(p‖v) − Φᵤ(p) )   (β = 0.4)',15,700,NAVY)
b+=T(x4+18,y+130,'1번째 자리 예 (p = 시작, Φ = 6.31)',13,700)
cols=[('후보',0),('Φ(p‖v) − Φ(p)',210),('가점',480)]
for c,dx in cols:b+=T(x4+28+dx,y+156,c,12,700,G)
rows=[('시작 → 0 (볼펜 쪽)','3.01 − 6.31 = −3.30','−1.32',0),('시작 → 1 (노트 쪽)','3.19 − 6.31 = −3.12','−1.25',0),('시작 → 2 (잉크 쪽)','7.38 − 6.31 = +1.07','+0.43',1)]
for i,(a,d,g,h) in enumerate(rows):
    yy=y+164+i*30
    b+=R(x4+18,yy,570,26,TBG if h else ('#fff' if i%2 else ROW),'none',1,4)
    b+=T(x4+28,yy+18,a,13,700 if h else 400,TS if h else K)+T(x4+238,yy+18,d,13,400,TS if h else K)+T(x4+578,yy+18,g,13.5,700,TS if h else K,'end')
b+=T(x4+18,y+282,'관련 있는 가지는 +, 무관한 가지는 −',13.5,700,TS)
b+=T(x4+18,y+310,'왜 Φ 자체가 아니라 "변화량"인가',13,700)
b+=T(x4+18,y+332,'단계마다 더하면 중간이 지워지고 Φ(최종 SID) − Φ(시작)만 남음',12.5,400,K)
b+=T(x4+18,y+352,'예: 잉크 = (7.38 − 6.31) + (7.86 − 7.38) = 7.86 − 6.31',12.5,400,K)
b+=T(x4+18,y+382,'→ 이 가점이 인기도 보정 점수(3.1)와 합쳐짐 (3.3)',13,700,NAVY)
b+=T(30,700,'숫자는 설명용 · 논문: Φ 식, β = 0.4 · τ = 0.07은 공개 코드 기준 · "변화량" 해석은 발표자 해석',12,400,G)
open('s57.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(v4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(v7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
open('chars17.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
