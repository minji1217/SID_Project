from chartlib import *
from pathlib import Path
W=1030;H=456;b='';y0=2;CH=396;LW=560;gap=14;RW=W-4-LW-gap
x=2;b+=card(x,y0,LW,CH)
b+=T(x+18,y0+31,'λ, β: R@200 기준 둔감',15,700,NAVY)
b+=T(x+LW-18,y0+31,'All 36.52~37.16 · Tail 19.79~20.67',12.5,400,G,'end')
import json
D=json.load(open('../../resid_code/references/office-parameters-validation.json'))['results']
def val(l,be,g,m):
    r=D[f'lambda{l}-beta{be}-mask3']
    if m=='EffCov@200':return f"{100*r['coverage'][g]['200']['effective_hit_coverage']:.2f}"
    k=m.replace('N@','NDCG@').replace('R@','Recall@') if m[0]=='N' else m.replace('R@','Recall@')
    v=r['metrics'][g][k];return f'{v:.4f}' if m[0]=='N' else f'{100*v:.2f}'
def block(y,sym,name,xs,df,msg,rows):
    cx=[x+212+i*75 for i in range(5)];RH=27
    s=R(x+12,y,LW-24,30,LN,5)+R(cx[df]-35,y,70,30+RH*len(rows),TBG,5)+T(x+24,y+20,f'{sym} · {name}',13,700,NAVY)
    for i,v in enumerate(xs):s+=T(cx[i],y+20,v,13,700,TS if i==df else NAVY,'middle')
    for j,(g,m) in enumerate(rows):
        yy=y+30+j*RH;s+=T(x+24,yy+19,('All ' if g=='all' else 'Tail ')+m,12.5)
        for i,v in enumerate(xs):
            t=val(v,'0.4',g,m) if sym=='λ' else val('0.5',v,g,m)
            s+=T(cx[i],yy+19,t,12.5,700 if i==df else 400,K,'middle')
        s+=L(x+12,yy+RH,x+LW-12,yy+RH)
    return s+T(x+24,y+30+len(rows)*RH+21,msg,13,700,TS)
b+=block(y0+46,'λ','인기도 보정 세기',['0.3','0.4','0.5','0.6','0.7'],2,'→ 키울수록 Tail 쪽으로 이동, All은 소폭 감소',[('all','R@200'),('tail','R@200'),('tail','N@200'),('tail','EffCov@200')])
b+=block(y0+226,'β','관심 점수 세기',['0.2','0.3','0.4','0.5','0.6'],2,'→ 키울수록 주로 R@50이 상승',[('all','R@200'),('tail','R@200'),('all','R@50'),('tail','R@50')])
x=2+LW+gap;b+=card(x,y0,RW,CH)
b+=T(x+18,y0+31,'r: 가장 큰 영향',15,700,TS)+T(x+RW-18,y0+31,'허용 불일치 자리 수',12.5,400,G,'end')
b+=T(x+18,y0+58,'Tail R@200 (%)',12,400,G)
v=[7.28,10.85,18.45,20.35,20.35];gx=x+18;gw=RW-36;gy=y0+82;gh=252;slot=gw/5;bw=46
b+=L(gx,gy+gh,gx+gw,gy+gh,'#c9cfd8')
for i,a in enumerate(v):
    cx=gx+slot*i+slot/2;h=gh*a/21.5;y=gy+gh-h;c=TS if i==3 else LG
    b+=f'<path d="M{cx-bw/2},{gy+gh} V{y+4} Q{cx-bw/2},{y} {cx-bw/2+4},{y} H{cx+bw/2-4} Q{cx+bw/2},{y} {cx+bw/2},{y+4} V{gy+gh} Z" fill="{c}"/>'
    b+=T(cx,y-7,f'{a:.2f}',13,700,TS if i==3 else K,'middle')+T(cx,gy+gh+20,f'r = {i}',12.5,700 if i==3 else 400,TS if i==3 else K,'middle')
b+=T(gx+slot*3.5,gy+gh+38,'기본값',11.5,700,TS,'middle')+T(gx+slot*4.5,gy+gh+38,'포화',11.5,400,G,'middle')
yb=y0+CH+12;b+=R(2,yb,W-4,42,TBG,8)+T(W/2,yb+27,'⇒ 세심한 튜닝에 의존하지 않아, 모든 데이터셋에 같은 값 사용 (λ = 0.5 · β = 0.4 · r = 3)',14,700,TS,'middle')
Path('chars44.txt').write_text(page('s86',b,W,H,'q3'))
