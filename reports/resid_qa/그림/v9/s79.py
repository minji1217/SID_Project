from chartlib import *
from pathlib import Path
W=1030;H=400;b=''
PW=(W-4-16)/2
# ---------- left: 5.4 mechanism
x0=2;y0=2;b+=card(x0,y0,PW,H-4)
b+=T(x0+18,y0+30,'메커니즘 분석',15,700,NAVY)+T(x0+132,y0+30,'5.4 · K = 200',12,400,G)
# chart A: partial share stacked bars
b+=T(x0+18,y0+62,'Tail 적중 중 부분 매칭으로 찾은 비율',13,700)
bx=x0+96;bw=PW-96-24;by=y0+76
for i,(ds,ex,pa,n) in enumerate([('Industrial',48.74,51.26,357),('Office',33.91,66.09,289)]):
    yy=by+i*36
    b+=T(x0+18,yy+17,ds,12,700,K)
    we=bw*ex/100;wp=bw*pa/100
    b+=R(bx,yy,we-1,24,LG,4)+R(bx+we+1,yy,wp-1,24,TS,4)
    b+=T(bx+8,yy+17,f'완전 일치 {ex:.1f}%',11.5,700,K)
    b+=T(bx+we+wp-8,yy+17,f'부분 매칭 {pa:.1f}%',11.5,700,'#fff','end')
b+=T(x0+18,by+2*36+12,'부분 매칭으로 찾은 Tail 적중: 183 / 357개 · 191 / 289개',11,400,G)
# chart B: swap vs true
cy=y0+218
b+=T(x0+18,cy,'다른 사용자 벡터로 바꾸면 (swap)',13,700)
b+=R(x0+PW-170,cy-10,10,10,LG,2)+T(x0+PW-155,cy,'swap',11,400,G)+R(x0+PW-110,cy-10,10,10,NAVY,2)+T(x0+PW-95,cy,'원래 사용자',11,400,G)
ax=x0+96;aw=PW-96-24;ay=cy+16;vmax=24
for i,(ds,s,t) in enumerate([('Industrial',20.63,21.22),('Office',18.41,20.54)]):
    yy=ay+i*62
    b+=T(x0+18,yy+30,ds,12,700,K)
    for j,(v,c) in enumerate([(s,LG),(t,NAVY)]):
        ww=aw*v/vmax;b+=R(ax,yy+j*26,ww,22,c,4)+T(ax+ww+6,yy+j*26+16,f'{v:.2f}',11.5,700 if j else 400,K)
b+=T(x0+18,ay+2*62+10,'Tail R@200 (%) · Tail 노출(ExpCov)은 둘 다 약 99%로 같음',11,400,G)
# ---------- right: 5.5 r chart
x1=x0+PW+16;b+=card(x1,y0,PW,H-4)
b+=T(x1+18,y0+30,'하이퍼파라미터 분석',15,700,NAVY)+T(x1+172,y0+30,'5.5 · Office validation',12,400,G)
b+=T(x1+18,y0+62,'허용 불일치 r에 따른 R@200',13,700)
b+=R(x1+PW-170,y0+52,10,10,NAVY,2)+T(x1+PW-155,y0+62,'All',11,400,G)+R(x1+PW-115,y0+52,10,10,TS,2)+T(x1+PW-100,y0+62,'Tail',11,400,G)
gx=x1+58;gw=PW-58-40;gy=y0+92;gh=236;vm=40
for v in [0,10,20,30,40]:
    yy=gy+gh-gh*v/vm;b+=L(gx,yy,gx+gw,yy)+T(gx-8,yy+4,str(v),11,400,G,'end')
rs=[0,1,2,3,4];allv=[27.33,29.68,35.20,36.68,36.68];tail=[7.28,10.85,18.45,20.35,20.35]
px=lambda i:gx+20+i*(gw-40)/4;py=lambda v:gy+gh-gh*v/vm
b+=f'<rect x="{px(3)-16}" y="{gy}" width="32" height="{gh}" fill="{TBG}" opacity="0.6"/>'+T(px(3),gy-6,'기본값',11,700,TS,'middle')
for ser,c in [(allv,NAVY),(tail,TS)]:
    pts=' '.join(f'{px(i)},{py(v)}' for i,v in enumerate(ser))
    b+=f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2"/>'
    for i,v in enumerate(ser):b+=f'<circle cx="{px(i)}" cy="{py(v)}" r="4.5" fill="{c}" stroke="#fff" stroke-width="2"/>'
for i in [0,3]:b+=T(px(i),py(tail[i])+20,f'{tail[i]:.2f}',11.5,700,TS,'middle')
b+=T(px(2),py(tail[2])+20,f'{tail[2]:.2f}',11.5,400,TS,'middle')
for i in rs:b+=T(px(i),gy+gh+18,f'r = {i}',11.5,400,G,'middle')
b+=T(x1+18,gy+gh+48,'r = 4도 r = 3과 같음 · λ, β는 바꿔도 Tail R@200 19.79~20.67',11,400,G)
chars=page('s79',b,W,H,'q9')
Path('chars38.txt').write_text(chars)
