from pathlib import Path
src=open('s91.py').read();exec(src[:src.index("for i,(a,b) in enumerate([('같은")].replace('p84.woff2','p74.woff2').replace('p87.woff2','p77.woff2'))
c.r(0,0,920,34,BG,8)
c.b+=f'<text x="460" y="23" font-size="15.5" text-anchor="middle" fill="{K}"><tspan font-weight="700" fill="{N}">요청 1개</tspan> = 사용자 클릭 기록 → 추천 200개 생성　|　<tspan font-weight="700" fill="{N}">요청 64개</tspan>를 학습이 끝난 <tspan font-weight="700" fill="{N}">모델 7개</tspan>에 똑같이 넣고, 실험을 두 번 진행</text>'
M=['RQ-VAE','TIGER','OneRec','CRAB','Ghost','SA²CRQ','ReSID']
def ar(x,y):c.l(f'M{x} {y}H{x+13}M{x+8} {y-4}L{x+13} {y}L{x+8} {y+4}',G,1.5)
D=-7
def panel(x0,name,what,rows,hint,v,mx,fmt,one):
    c.r(x0,56,58,24,N,5);c.t(x0+29,73,'실험 1' if one else '실험 2',14,700,'#fff');c.t(x0+68,75,name,20,700,K,'start');c.t(x0+(156 if one else 194),74,what,15,400,'#333','start')
    if one:
        for k in range(5):
            X=x0+2+k*34;c.r(X,94,13,13,N,2);ar(X+17,100.5)
        c.t(x0+184,105,'…',15,400,G);c.r(x0+200,94,13,13,N,2);c.t(x0+228,106,'1개씩 64번 입력',14.5,700,N,'start')
    else:
        for g in range(4):
            X=x0+2+g*72
            for r in range(2):
                for k in range(8):c.r(X+k*6,95+r*7,5,5,N,1)
            if g<3:ar(X+52,100.5)
        c.t(x0+284,106,'16개씩 4번 입력',14.5,700,N,'start')
    c.r(x0,118,436,104,'#f6f7f9',6)
    for k,(p,q) in enumerate(rows[:4]):
        y=137+k*18.5;c.t(x0+12,y,'①②③④'[k],14.5,700,N,'start');c.t(x0+34,y,p,14.5,400,K,'start')
        if q:c.t(x0+424,y,q,14.5,700,TC,'end')
    c.t(x0+12,212,rows[4][0],13.5,400,'#555','start');c.t(x0+424,212,rows[4][1],13.5,700,'#444','end')
    c.t(x0,244,hint,14,700,TC,'start')
    b=344
    for i,(m,y) in enumerate(zip(M,v)):
        X=x0+8+i*62;h=y/mx*72;on=i==6;f=TC if on else GB if i<3 else '#7388a0'
        c.b+=f'<path d="M{X} {b}V{b-h+min(4,h)}q0 -4 4 -4H{X+36}q4 0 4 4V{b}Z" fill="{f}"/>'
        c.t(X+20,b-h-6,fmt(y),14,700,TC if on else K);c.t(X+20,b+17,m,13,700 if on else 400,TC if on else '#333')
    c.l(f'M{x0} {b}H{x0+436}','#8a949e',1)
    for i,t,co in((0,'GR (일반 추천)','#66737f'),(3,'Long-tail GR (Tail 개선)','#465b72')):
        X=x0+6+i*62;c.r(X,b+24,168,3,GB if i==0 else '#7388a0',1);c.t(X+84,b+41,t,13,700,co)
panel(0,'Latency','요청 1개를 끝내는 데 걸린 시간',[('요청 64개를 1개씩 넣음',''),('1번이 끝나면 2번, 3번, … 64번까지 차례로 넣음',''),('64개가 모두 끝나는 데 0.49초',''),('0.49초 ÷ 64개','→ 요청 1개에 약 7.7 ms'),('같은 방법으로 OneRec: 0.98초','→ 약 15.3 ms (2.0×)')],'낮을수록 좋음 · GR 2.0~3.0배 · Long-tail GR 2.9~8.2배',[2.1,3.0,2.0,2.9,8.2,3.8,1],8.2,lambda x:f'{x:.1f}×',1)
panel(484,'Throughput','1초에 끝내는 요청 수',[('요청 64개를 16개씩 4묶음으로 나눔',''),('1묶음이 끝나면 2묶음, 3묶음, 4묶음을 차례로 넣음',''),('4묶음이 모두 끝나는 데 0.26초',''),('64개 ÷ 0.26초','→ 1초에 요청 약 249개'),('같은 방법으로 OneRec: 0.97초','→ 약 66개 (0.26×)')],'높을수록 좋음 · GR 0.17~0.27배 · Long-tail GR 0.06~0.17배',[.27,.17,.26,.17,.06,.14,1],1,lambda x:'1.00×' if x==1 else f'{x:.2f}×',0)
c.l('M460 58V386','#dfe3ea',1)
c.r(0,394,920,50,'#f3f3f3',8)
for y,a,co,t in((414,'baseline',K,'완전 일치만 사용 → 추천 200개를 채우려면 SID를 많이 생성해야 함 (Beam 200)'),(435,'ReSID',TC,'부분 매칭 사용 → SID 20개만으로 200개를 채움 (Beam 20) → 추가 계산이 있어도 더 빠름')):
    c.t(142,y,a,15.5,700,co,'start');c.t(222,y,t,15,400,'#222','start')
c.save('eff6',920,446)
Path('chars50.txt').write_text(''.join(sorted(set(allc))))
