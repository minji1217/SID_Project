import re
K='#111111';G='#666666';L='#9db1c6';LB='#e8eef4';TS='#b4553b';TBG='#f6e3dc';NAVY='#2f4d6b';AX='#333333';GR='#bbbbbb'
def T(x,y,s,sz=13,w=400,c=K,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f='#fff',st=AX,sw=1):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Ln(x1,y1,x2,y2,c=AX,w=1):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>'
def Ar(x1,y1,x2,y2,c=AX):return Ln(x1,y1,x2,y2,c)+f'<path d="M{x2},{y2} l-4,-7 l8,0 z" fill="{c}"/>' if x1==x2 else Ln(x1,y1,x2,y2,c)+f'<path d="M{x2},{y2} l-7,-4 l0,8 z" fill="{c}"/>'
W,H=1000,236;b=''
# dividers
for x in (333,666):b+=Ln(x,10,x,H-12,'#dddddd')
# (a)
ox=14
b+=T(ox,22,'① 긴 병렬 SID',14,700,K,'start')+T(ox+112,22,'← Observation 1',11,400,G,'start')
cw=48;x0=ox+16;
b+=T(x0+3*cw,48,'아이템 벡터 z → 6개 조각',11,400,G)
for i in range(6):
    x=x0+i*cw
    b+=R(x,56,cw,22,LB)+T(x+cw/2,72,f'조각{i+1}',10,400,NAVY)
    b+=Ar(x+cw/2,78,x+cw/2,96)
    b+=R(x+6,96,cw-12,22,'#fff')+T(x+cw/2,112,f'Q{i+1}',11,400,K)
    b+=Ar(x+cw/2,118,x+cw/2,136)
    b+=R(x+10,136,cw-20,24,'#fff',NAVY)+T(x+cw/2,153,[2,8,1,3,4,7][i],13,700,NAVY)
b+=T(x0+3*cw,182,'조각마다 독립 코드북 · 자리 사이 잔차 전달 없음',11.5,400,K)
b+=T(x0+3*cw,200,'→ 한 자리 오차가 다른 자리로 번지지 않음',11.5,700,K)
# (b)
ox=347
b+=T(ox,22,'② 도달 가능성 기반 Beam Search',14,700,K,'start')+T(ox+222,22,'← Observation 3',11,400,G,'start')
b+=T(ox+152,48,'다음 자리 후보 점수 = 모델 확률 − 인기도 + 사용자 관심',11,400,G)
rows=[('Head 경로','사용자와 무관',['인기도 보정 ↓','사용자 관심 ↓'],'탈락',G),
      ('Tail 경로','사용자 관심과 일치',['인기도 보정 ≈','사용자 관심 ↑'],'유지',TS)]
for i,(nm,sub,eff,res,c) in enumerate(rows):
    y=62+i*56
    b+=R(ox+6,y,92,40,'#fff',c,1.2 if c==TS else 1)+T(ox+52,y+17,nm,12,700,c)+T(ox+52,y+32,sub,9.5,400,G)
    b+=Ar(ox+98,y+20,ox+120,y+20)
    b+=T(ox+126,y+15,eff[0],11,400,K,'start')+T(ox+126,y+32,eff[1],11,400,K,'start')
    b+=Ar(ox+218,y+20,ox+240,y+20)
    b+=R(ox+244,y+6,60,28,TBG if res=='유지' else '#f2f2f2','#fff' if True else AX,0)+T(ox+274,y+25,res,12,700,TS if res=='유지' else G)
b+=T(ox+152,200,'→ 상위 B개 안에 관련 있는 Tail 경로가 남음',11.5,700,K)
b+=T(ox+152,182,'기존 추천 모델은 고정, 디코딩 점수만 변경',11.5,400,K)
# (c)
ox=680
b+=T(ox,22,'③ 부분 SID 매칭',14,700,K,'start')+T(ox+116,22,'← Observation 2',11,400,G,'start')
beam=[2,8,1,3,4,7];cw2=28;sx=ox+78
rows=[('생성 SID',beam,None),('상품 B',[2,5,1,9,4,7],'2자리 다름 → 회수'),('상품 C',[6,5,0,3,4,0],'4자리 다름 → 제외')]
b+=T(sx+3*cw2,48,'허용 범위 r = 3',11,400,G)
for i,(nm,cs,txt) in enumerate(rows):
    y=58+i*36+(8 if i else 0)
    b+=T(sx-8,y+17,nm,11.5,700 if txt is None else 400,NAVY if txt is None else K,'end')
    for j,v in enumerate(cs):
        miss=txt is not None and v!=beam[j]
        b+=R(sx+j*cw2,y,cw2,24,TBG if miss else '#fff')+T(sx+j*cw2+cw2/2,y+17,v,12,700 if (miss or txt is None) else 400,TS if miss else (NAVY if txt is None else K))
    if i==0:b+=Ln(ox+10,y+31,sx+6*cw2+6,y+31,L)
    if txt:
        a,bb=txt.split(' → ');hit='회수' in txt
        b+=T(sx+6*cw2+10,y+10,a,10.5,400,G,'start')+T(sx+6*cw2+10,y+24,'→ '+bb,11.5,700,TS if hit else G,'start')
b+=T(ox+152,182,'Exact Matching이면 B도 놓침',11.5,400,K)
b+=T(ox+152,200,'→ 다른 자리 적은 순 · Beam 점수 순으로 정렬',11.5,700,K)
b+=T(500,226,'예시 숫자는 설명용 · 구조는 논문 Fig. 5 기반',10,400,G)
open('method.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(p400.woff2);font-weight:400}}@font-face{{font-family:N;src:url(p700.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>''')
open('chars.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
