from chartlib import *
from pathlib import Path
W=1030;H=400;b=''
PW=(W-4-16)/2;x0=2;y0=2
# ---------- left: 5.6 efficiency
b+=card(x0,y0,PW,H-4)
b+=T(x0+18,y0+30,'효율 분석',15,700,NAVY)+T(x0+104,y0+30,'5.6 · 공개 데이터 2개 평균',12,400,G)
b+=T(x0+18,y0+62,'Latency (ReSID = 1배, 낮을수록 좋음)',13,700)
b+=R(x0+PW-232,y0+52,10,10,LG,2)+T(x0+PW-217,y0+62,'baseline (Beam 200)',11,400,G)+R(x0+PW-92,y0+52,10,10,TS,2)+T(x0+PW-77,y0+62,'ReSID (20)',11,400,G)
M=[('RQ-VAE',2.1),('TIGER',3.0),('OneRec',2.0),('CRAB',2.9),('Ghost',8.2),('SA²CRQ',3.8),('ReSID',1.0)]
gx=x0+40;gw=PW-40-24;gy=y0+92;gh=220;vm=9
for v in [0,2,4,6,8]:
    yy=gy+gh-gh*v/vm;b+=L(gx,yy,gx+gw,yy)+T(gx-8,yy+4,str(v),11,400,G,'end')
n=len(M);slot=gw/n;bw=slot*0.5
for i,(m,v) in enumerate(M):
    cx=gx+slot*i+slot/2;hh=gh*v/vm;c=TS if m=='ReSID' else LG
    b+=f'<path d="M{cx-bw/2},{gy+gh} V{gy+gh-hh+4} Q{cx-bw/2},{gy+gh-hh} {cx-bw/2+4},{gy+gh-hh} H{cx+bw/2-4} Q{cx+bw/2},{gy+gh-hh} {cx+bw/2},{gy+gh-hh+4} V{gy+gh} Z" fill="{c}"/>'
    b+=T(cx,gy+gh-hh-7,f'{v:.1f}×',11.5,700,TS if m=='ReSID' else K,'middle')
    b+=T(cx,gy+gh+18,m,11.5,700 if m=='ReSID' else 400,TS if m=='ReSID' else G,'middle')
b+=T(x0+18,gy+gh+48,'Throughput는 baseline이 ReSID의 0.06~0.27배 · 추가 파라미터는 Linear Layer 하나',11,400,G)
# ---------- right: 5.7 A/B
x1=x0+PW+16;b+=card(x1,y0,PW,H-4)
b+=T(x1+18,y0+30,'온라인 A/B 테스트',15,700,NAVY)+T(x1+160,y0+30,'5.7 · 이커머스 광고 플랫폼',12,400,G)
b+=T(x1+18,y0+62,'TIGER 방식 대비 상승률 (모두 p &lt; 0.05)',13,700)
A=[('광고 매출',1.3),('CTR',1.1),('GMV',0.8),('Tail 노출 비중',4.0)]
ax=x1+130;aw=PW-130-70;ay=y0+92;vm=4.5
for v in [0,1,2,3,4]:
    xx=ax+aw*v/vm;b+=L(xx,ay-6,xx,ay+4*48-12)+T(xx,ay+4*48+6,f'{v}%',11,400,G,'middle')
for i,(m,v) in enumerate(A):
    yy=ay+i*48;ww=aw*v/vm;c=TS if i==3 else NAVY
    b+=T(x1+18,yy+20,m,12.5,700,K)
    b+=f'<path d="M{ax},{yy} H{ax+ww-4} Q{ax+ww},{yy} {ax+ww},{yy+4} V{yy+24} Q{ax+ww},{yy+28} {ax+ww-4},{yy+28} H{ax} Z" fill="{c}"/>'
    b+=T(ax+ww+8,yy+19,f'+{v:.1f}%',12.5,700,TS if i==3 else K)
b+=T(x1+18,ay+4*48+34,'2026.7.1~12 · 트래픽 15%씩 · 응답 시간 10.3 ms',11,400,G)
b+=T(x1+18,ay+4*48+54,'2026년 7월부터 실서비스 전면 배포',11,400,G)
Path('chars39.txt').write_text(page('s80',b,W,H,'q8'))
