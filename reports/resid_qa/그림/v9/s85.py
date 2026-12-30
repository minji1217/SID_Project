from chartlib import *
from pathlib import Path
W=1030;H=392;b='';y0=2;CH=332;LW=560;gap=14;RW=W-4-LW-gap
x=2;b+=card(x,y0,LW,CH)
b+=T(x+18,y0+31,'λ, β: R@200 기준 둔감',15,700,NAVY)
b+=T(x+LW-18,y0+31,'All 36.52~37.16 · Tail 19.79~20.67',12.5,400,G,'end')
def block(y,sym,name,lo,hi,msg,rows):
    s=R(x+12,y,LW-24,32,LN,5)+T(x+24,y+21,f'{sym} · {name}',13,700,NAVY)
    s+=T(x+338,y+21,f'{sym} = {lo}',12.5,700,NAVY,'middle')+T(x+468,y+21,f'{sym} = {hi}',12.5,700,NAVY,'middle')
    for i,(m,a,c) in enumerate(rows):
        yy=y+32+i*32
        s+=T(x+24,yy+22,m,13)+T(x+338,yy+22,a,13,400,K,'middle')+T(x+403,yy+22,'→',13,400,G,'middle')+T(x+468,yy+22,c,13,700,K,'middle')
        s+=L(x+12,yy+32,x+LW-12,yy+32)
    return s+T(x+24,y+32+len(rows)*32+23,msg,13,700,TS)
b+=block(y0+46,'λ','인기도 보정 세기','0.3','0.7','→ 키울수록 Tail 쪽으로 이동, All은 소폭 감소',[('Tail N@200','0.0451','0.0477'),('Tail EffCov@200','24.13','25.29'),('All R@200','37.16','36.52')])
b+=block(y0+218,'β','관심 점수 세기','0.2','0.6','',[('All / Tail R@50','27.60 / 8.55','28.46 / 9.11')])
b+=T(x+24,y0+305,'→ 키울수록 주로 R@50이 상승',13,700,TS)
x=2+LW+gap;b+=card(x,y0,RW,CH)
b+=T(x+18,y0+31,'r: 가장 큰 영향',15,700,TS)+T(x+RW-18,y0+31,'허용 불일치 자리 수',12.5,400,G,'end')
b+=T(x+18,y0+58,'Tail R@200 (%)',12,400,G)
v=[7.28,10.85,18.45,20.35,20.35];gx=x+18;gw=RW-36;gy=y0+82;gh=194;slot=gw/5;bw=46
b+=L(gx,gy+gh,gx+gw,gy+gh,'#c9cfd8')
for i,a in enumerate(v):
    cx=gx+slot*i+slot/2;h=gh*a/21.5;y=gy+gh-h;c=TS if i==3 else LG
    b+=f'<path d="M{cx-bw/2},{gy+gh} V{y+4} Q{cx-bw/2},{y} {cx-bw/2+4},{y} H{cx+bw/2-4} Q{cx+bw/2},{y} {cx+bw/2},{y+4} V{gy+gh} Z" fill="{c}"/>'
    b+=T(cx,y-7,f'{a:.2f}',13,700,TS if i==3 else K,'middle')+T(cx,gy+gh+20,f'r = {i}',12.5,700 if i==3 else 400,TS if i==3 else K,'middle')
b+=T(gx+slot*3.5,gy+gh+38,'기본값',11.5,700,TS,'middle')+T(gx+slot*4.5,gy+gh+38,'포화',11.5,400,G,'middle')
yb=y0+CH+12;b+=R(2,yb,W-4,42,TBG,8)+T(W/2,yb+27,'⇒ 세심한 튜닝에 의존하지 않아, 모든 데이터셋에 같은 값 사용 (λ = 0.5 · β = 0.4 · r = 3)',14,700,TS,'middle')
Path('chars44.txt').write_text(page('s85',b,W,H,'q3'))
