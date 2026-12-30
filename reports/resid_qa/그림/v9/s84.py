from chartlib import *
from pathlib import Path
W=1030;H=462;b='';gap=13;PW=(W-4-2*gap)/3;y0=2;CH=402
P=[('λ · 인기도 보정 세기',['0.3','0.4','0.5','0.6','0.7'],2,[37.16,37.14,36.68,36.60,36.52],[19.79,20.19,20.35,20.67,20.43],'거의 변화 없음',NAVY,['λ를 키우면 Tail 쪽으로 이동','Tail N@200 0.0451 → 0.0477','Tail EffCov 24.13 → 25.29','All R@200 37.16 → 36.52 (소폭 감소)']),
('β · 관심 점수 세기',['0.2','0.3','0.4','0.5','0.6'],2,[36.87,36.91,36.68,36.85,36.68],[20.51,20.27,20.35,20.59,20.51],'거의 변화 없음',NAVY,['β를 키우면 주로 R@50이 상승','All R@50 27.60 → 28.46','Tail R@50 8.55 → 9.11','R@200은 거의 그대로']),
('r · 허용 불일치 자리 수',['0','1','2','3','4'],3,[27.33,29.68,35.20,36.68,36.68],[7.28,10.85,18.45,20.35,20.35],'가장 큰 영향',TS,['r을 키우면 Tail 크게 상승','Tail R@200 7.28 → 18.45 → 20.35','(r = 0 → 2 → 3)','r = 4는 r = 3과 같음 (포화)'])]
for k,(t,xs,df,al,ta,tag,tc,ls) in enumerate(P):
    x=2+k*(PW+gap);b+=card(x,y0,PW,CH)
    b+=T(x+16,y0+30,t,14.5,700,NAVY)+T(x+PW-16,y0+30,tag,13,700,tc,'end')
    gx=x+40;gw=PW-56;gy=y0+66;gh=190;vm=40
    px=lambda i:gx+18+i*(gw-36)/4
    py=lambda v:gy+gh-gh*v/vm
    b+=R(px(df)-16,gy,32,gh,LN)+T(px(df),gy-8,'기본값',11,700,G,'middle')
    b+=T(x+16,gy-8,'R@200 (%)',11,400,G)
    for v in (0,10,20,30,40):b+=L(gx,py(v),gx+gw,py(v))+T(gx-7,py(v)+4,str(v),11,400,G,'end')
    for ser,c,n in ((al,NAVY,'All'),(ta,TS,'Tail')):
        b+='<polyline points="'+' '.join(f'{px(i):.1f},{py(v):.1f}' for i,v in enumerate(ser))+f'" fill="none" stroke="{c}" stroke-width="2"/>'
        for i,v in enumerate(ser):b+=f'<circle cx="{px(i):.1f}" cy="{py(v):.1f}" r="4.5" fill="{c}" stroke="#fff" stroke-width="2"/>'
        for i in ((0,df,4) if k<2 else (0,2,3,4)):b+=T(px(i),py(ser[i])+20,f'{ser[i]:.2f}',11.5,700 if i==df else 400,K,'middle')
        b+=T(px(1),py(ser[1])-11,n,12,700,c,'middle')
    for i,s in enumerate(xs):b+=T(px(i),gy+gh+18,s,12,700 if i==df else 400,K if i==df else G,'middle')
    yy=gy+gh+34;b+=L(x+16,yy,x+PW-16,yy,SEP)
    for i,s in enumerate(ls):b+=T(x+16,yy+26+i*22,s,13,700 if i==0 else 400)
yb=y0+CH+12;b+=R(2,yb,W-4,42,TBG,8)+T(18,yb+27,'λ, β를 바꿔도 R@200은 All 36.52~37.16 · Tail 19.79~20.67',13.5,700)+T(W-18,yb+27,'⇒ 세심한 튜닝에 의존하지 않아 모든 데이터셋에 같은 값 사용',13.5,700,TS,'end')
Path('chars43.txt').write_text(page('s84',b,W,H,'q4'))
