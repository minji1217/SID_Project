from pathlib import Path
import re
src=open('s89.py').read();exec(src[:src.index('# CRAB 909')].replace('q04.woff2','p84.woff2').replace('q07.woff2','p87.woff2'))
GB='#b9c3cf';BG='#e9eef3';K='#1a1a1a'
M=['ReSID','OneRec','RQ-VAE','CRAB','TIGER','SA²CRQ','Ghost']
c=C()
for i,(a,b) in enumerate([('같은 요청 64개','사용자 클릭 기록'),('학습이 끝난 모델 7개','ReSID + baseline 6개'),('추천 200개','나올 때까지의 시간 측정')]):
    x=i*320;c.r(x,0,280,64,BG,8);c.t(x+140,28,a,18,700,N);c.t(x+140,51,b,14,400,'#444')
    if i<2:c.l(f'M{x+290} 32H{x+309}M{x+303} 26L{x+309} 32L{x+303} 38',G,1.8)
def panel(x0,name,how,sub,v,mx,fmt,n):
    c.t(x0,104,name,20,700,K,'start');c.t(x0,128,how,14.5,400,'#333','start');c.t(x0,149,sub,14.5,700,TC,'start')
    # request batches
    s=9;g=3
    if n==1:
        c.r(x0+420,96,s+4,s+4,N,2)
    else:
        for r in range(2):
            for k in range(8):c.r(x0+338+k*(s+g),92+r*(s+g),s,s,N,2)
    c.l(f'M{x0+(412 if n==1 else 446-0)} 104h0',N,1)
    b=316
    for i,(m,y) in enumerate(zip(M,v)):
        X=x0+6+i*62;h=y/mx*128;on=i==0
        c.b+=f'<path d="M{X} {b}V{b-h+min(4,h)}q0 -4 4 -4H{X+36}q4 0 4 4V{b}Z" fill="{TC if on else GB}"/>'
        c.t(X+20,b-h-7,fmt(y),14.5,700,TC if on else K);c.t(X+20,b+19,m,13,700 if on else 400,TC if on else '#333')
    c.l(f'M{x0} {b}H{x0+436}','#8a949e',1)
panel(0,'Latency','요청을 1개씩 넣고, 1개를 처리하는 데 걸린 시간','낮을수록 좋음 · baseline은 ReSID의 2.0~8.2배',[1,2.0,2.1,2.9,3.0,3.8,8.2],8.2,lambda x:f'{x:.1f}×',1)
panel(484,'Throughput','요청을 16개씩 묶어 넣고, 1초에 처리한 요청 수','높을수록 좋음 · baseline은 ReSID의 0.06~0.27배',[1,.26,.27,.17,.17,.14,.06],1,lambda x:'1.00×' if x==1 else f'{x:.2f}×',16)
c.l('M460 88V336','#dfe3ea',1)
c.r(0,354,920,58,'#f3f3f3',8)
for y,a,co,t in((378,'baseline',K,'완전 일치만 사용 → 추천 200개를 채우려면 SID를 많이 생성해야 함 (Beam 200)'),(401,'ReSID',TC,'부분 매칭 사용 → SID 20개만으로 200개를 채움 (Beam 20) → 추가 계산이 있어도 더 빠름')):
    c.t(142,y,a,15.5,700,co,'start');c.t(222,y,t,15,400,'#222','start')
c.save('eff2',920,414)
Path('chars49.txt').write_text(''.join(sorted(set(allc))))
