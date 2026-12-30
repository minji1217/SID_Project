import re
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';BOX='#eef0f7';SUB='#8ea6cf';AR='#8a939c'
def T(x,y,s,sz=16,w=400,c=K,a='start',it=False):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}"{" font-style=\"italic\"" if it else ""}>{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=6):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Dn(x,y1,y2):return f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2-1}" stroke="{AR}" stroke-width="1.3"/><path d="M{x-5},{y2-7} L{x},{y2} L{x+5},{y2-7}" fill="none" stroke="{AR}" stroke-width="1.3"/>'
W,H=1280,720;b=''
b+=T(22,52,'Proposed Method',34,700)
b+=T(30,86,'3. Reachability-Aware Guided Beam Search (논문 4.2)',19,400,SUB)
x=30;y=128
b+=T(x,y,'기존 Beam Search',18,700)
b+=T(x,y+26,'매 단계 점수 상위 B개 prefix(지금까지 생성한 앞자리)만 유지',15)
b+=T(x,y+50,'→ 인기 상품은 학습 데이터에 많음 → Head prefix 확률 높음 → 좁은 Beam을 먼저 차지',15)
y=218
b+=T(x,y,'Observation 3: Tail prefix는 초기 단계에서 이미 Beam에서 탈락',18,700)
b+=T(x,y+26,'(병렬 SID 기준) 4번째 단계에서 Tail 정답의 50.4%가 부분 매칭으로도 복구 불가 (Fig. 4(b))',15)
# box
b+=R(20,272,700,352,BOX,'none',1,14)
bx=40;by=306
b+=T(bx,by,'사용자 관심 Tail 상품으로 이어지는 prefix가 Beam에 남도록 점수 보정',18,700)
b+=T(bx+2,by+24,'추천 모델은 고정, 디코딩 점수만 변경',13,400,G)
steps=[('STEP1. 인기도 보정 (Popularity Calibration)','logit에서 λ·log π(v|p) 빼기 → 흔해서 받은 점수 제거 → Tail prefix 자리 확보'),
       ('STEP2. 사용자 관심 점수 (User-Semantic Alignment)','Φᵤ(p): prefix 아래 상품들과 사용자 벡터 유사도 → 사용자와 관련 있는 가지에 가점'),
       ('STEP3. 두 점수 합쳐 상위 B개 prefix 유지','')]
for i,(h,d) in enumerate(steps):
    yy=by+64+i*80
    b+=T(bx,yy,h,16.5,700)
    if d:b+=T(bx,yy+26,d,14.5)
b+=T(bx+6,by+64+2*80+30,'S(p‖v) = S(p) + log P̃(v | Hᵤ, p) + β · ( Φᵤ(p‖v) − Φᵤ(p) )',16,400,K,'start',True)
b+=T(26,648,'λ = 0.5, β = 0.4 · 사용자 벡터용 선형층만 새로 학습',12.5,400,G)
b+=f'<path d="M24,668 h22 v-8 l14,14 l-14,14 v-8 h-22 z" fill="#a9a9a9"/>'
b+=T(72,682,'사용자 관심 Tail prefix가 Beam에 남음 → 부분 매칭으로 복구할 후보 확보',18)
# right figure: 3 stacked panels
rx=748;rw=510
b+=T(rx,128,'예시: 1단계 후보 4개, Beam B = 2 (설명용)',15,700)
b+=T(rx,148,'사용자 이력: 만년필, 잉크 → 정답은 만년필 용품(C) 아래',12.5,400,G)
names=['A 볼펜류','B 노트류','C 만년필 용품','D 측정 공구']
tags=['Head','Head','Tail·관련','Tail·무관']
panels=[('STEP1 인기도 보정','log P − λ log π',[-0.69,-1.20,-2.30,-2.30],[-0.39,-0.60,-0.89,-0.34],'D(무관) 통과, C 탈락'),
        ('STEP2 사용자 관심','β · ΔΦ',None,[-0.20,-0.20,0.60,-0.40],'C 가점, D 감점'),
        ('STEP3 합산 → 상위 2개','최종 점수',None,[-0.59,-0.80,-0.29,-0.74],'C(관련 Tail) 통과')]
py=164;ph=156
cw=118;c0=rx+10
for k,(title,sub,before,vals,res) in enumerate(panels):
    y0=py+k*(ph+14)
    b+=R(rx,y0,rw,ph,'#fff',BD,1,8)
    b+=T(rx+12,y0+22,title,14,700,NAVY)+T(rx+rw-12,y0+22,sub,12,400,G,'end')
    top=sorted(range(4),key=lambda i:-vals[i])[:2] if k!=1 else []
    for i in range(4):
        cx=c0+i*(cw+6);cy=y0+36
        if k==1:
            pos=vals[i]>0
            f,st,col=(TBG,TS,TS) if pos else ('#f5f6f7','none','#7d8590')
        else:
            keep=i in top;good=(k==2 and i==2)
            f,st,col=(TBG,TS,TS) if good else ((LB,NAVY,NAVY) if keep else ('#f5f6f7','none','#9aa0a6'))
        b+=R(cx,cy,cw,74,f,st,1.2,6)
        b+=T(cx+8,cy+18,names[i],12.5,700,K)+T(cx+8,cy+34,tags[i],10.5,400,TS if 'Tail' in tags[i] else G)
        v=f'{vals[i]:+.2f}'.replace('-','−')
        b+=T(cx+cw-8,cy+62,v,17,700,col,'end')
        if before:b+=T(cx+8,cy+62,f'{before[i]:.2f}'.replace('-','−')+' →',11,400,'#9aa0a6')
    b+=T(rx+12,y0+ph-14,res,13,700,TS if k==2 else K)
    if k<2:b+=Dn(rx+rw/2,y0+ph+1,y0+ph+13)
b+=T(rx,py+3*(ph+14)+4,'테두리 = 점수 상위 2개 = Beam 통과 · 숫자는 가상 값',11.5,400,G)
open('s46.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(f4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(f7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
open('chars6.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
