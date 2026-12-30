from chartlib import *
from pathlib import Path
W=1030;X=2;TW=W-4;b=''
c1=16;gx=212;gw=280;tx=668;vm=70
HH=50;RH=74;y0=2
rows=[('부분 매칭 제거','완전 일치만 허용',31.52,21.13,33.0,20.54,6.97,66.1),
('인기도 보정 제거','λ = 0',31.52,31.30,0.7,20.54,18.76,8.7),
('사용자 관심 점수 제거','β = 0',31.52,30.05,4.7,20.54,19.26,6.2),
('sequential SID로 교체','같은 길이',31.52,29.47,6.5,20.54,16.99,17.3)]
H=y0+HH+RH*4+30
b+=R(X,y0,TW,HH,LN,8)
b+=T(X+c1,y0+31,'변형',13,700,NAVY)
b+=T(gx,y0+31,'R@200 감소율 (%)',13,700,NAVY)
b+=R(gx+128,y0+21,10,10,NAVY,2)+T(gx+143,y0+31,'All',12,400,G)+R(gx+180,y0+21,10,10,TS,2)+T(gx+195,y0+31,'Tail',12,400,G)
b+=T(tx,y0+31,'논문의 관찰',13,700,NAVY)
ty=y0+HH
b+=L(gx,ty+6,gx,ty+4*RH-6,'#c9cfd8')
def bar(x,y,w,h,c):
    r=min(4,w/2);return f'<path d="M{x},{y} H{x+w-r} Q{x+w},{y} {x+w},{y+r} V{y+h-r} Q{x+w},{y+h} {x+w-r},{y+h} H{x} Z" fill="{c}"/>'
for i,(n,s,a0,a1,ad,t0,t1,td) in enumerate(rows):
    y=ty+i*RH
    b+=T(X+c1,y+33,n,13.5,700)+T(X+c1,y+53,s,12,400,G)
    for j,(d,v0,v1,c) in enumerate([(ad,a0,a1,NAVY),(td,t0,t1,TS)]):
        yy=y+14+j*24;w=gw*d/vm
        assert abs((v0-v1)/v0*100-d)<0.06,(n,d)
        b+=bar(gx,yy,w,21,c)
        b+=f'<text x="{gx+w+8}" y="{yy+15.5}" font-size="12.5" fill="{K}"><tspan font-weight="700">−{d:.1f}%</tspan><tspan dx="7" font-size="11" fill="{G}">{v0:.2f} → {v1:.2f}</tspan></text>'
    if i in (0,2):b+=L(X,y+RH,X+TW,y+RH,SEP)
    if i==1:b+=L(X,y+RH,tx-24,y+RH)
def obs(cy,t,ls,c=NAVY):
    n=len(ls);y=cy-(n*20)/2+3
    return T(tx,y,t,14,700,c)+''.join(T(tx,y+22+k*20,l,12.5) for k,l in enumerate(ls))
b+=obs(ty+RH/2,'(1) 부분 매칭이 성능 향상의 주요 원인',['Tail ExpCov@200도 99.31% → 63.73%로 하락','완전 일치는 유용한 SID 증거를 많이 버림'],TS)
b+=obs(ty+2*RH,'(2) Beam Search의 두 신호 모두 유익',['둘 다 빼면 All R@200 · EffCov@200도 하락','→ Tail 후보를 보존해도 전체 품질은 유지'.replace('둘 다','')])
b+=obs(ty+3.5*RH,'(3) parallel SID가 Tail 검색을 개선',['EffCov@200 감소: Tail 3.64%p · All 2.45%p','All R@50 · NDCG는 비슷하게 유지'])
b=b.replace('둘 다 빼면','어느 쪽을 빼도')
b+=f'<rect x="{X}" y="{y0}" width="{TW}" height="{HH+4*RH}" rx="8" fill="none" stroke="{SEP}"/>'
b+=T(X+2,H-8,'Table 2 (Office) · 회색 숫자 = R@200 (%), ReSID → 변형',11.5,400,G)
Path('chars40.txt').write_text(page('s81',b,W,H,'q7'));print(W,H)
