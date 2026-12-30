from pathlib import Path
import re
src=open('s89.py').read();exec(src[:src.index('# CRAB 909')].replace('q04.woff2','p94.woff2').replace('q07.woff2','p97.woff2'))
GB='#b9c3cf'
M=['ReSID','OneRec','RQ-VAE','CRAB','TIGER','SA²CRQ','Ghost']
def chart(n,v,mx,fmt):
    c=C();b=176
    for i,(m,x) in enumerate(zip(M,v)):
        X=8+i*62;h=x/mx*140;on=i==0
        c.b+=f'<path d="M{X} {b}V{b-h+min(4,h)}q0 -4 4 -4H{X+36}q4 0 4 4V{b}Z" fill="{TC if on else GB}"/>'
        c.t(X+20,b-h-8,fmt(x),15,700,TC if on else '#1a1a1a');c.t(X+20,b+21,m,13,700 if on else 400,TC if on else '#333')
    c.l(f'M2 {b}H438','#8a949e',1);c.save(n,440,206)
chart('e_latency',[1,2.0,2.1,2.9,3.0,3.8,8.2],8.2,lambda x:f'{x:.1f}×')
chart('e_throughput',[1,.26,.27,.17,.17,.14,.06],1,lambda x:'1.00×' if x==1 else f'{x:.2f}×')
c=C();k=48
c.r(98,3,12,12,N,2);c.t(116,14,'디코딩 (Beam Search)',13,400,'#333','start');c.r(262,3,12,12,'#d9a08f',2);c.t(280,14,'매칭 · 정렬',13,400,'#333','start')
for y,m,g,s,t,co in((26,'ReSID',6.4,1.3,'7.7 ms',TC),(62,'OneRec',14.3,1.0,'15.3 ms','#1a1a1a')):
    c.t(2,y+20,m,15,700,co,'start');c.r(98,y,g*k,28,N,0);c.r(98+g*k+2,y,s*k,28,'#d9a08f',0)
    c.t(98+g*k/2,y+20,f'{g:.1f}',14,700,'#fff');c.t(100+g*k+s*k/2,y+20,f'{s:.1f}',14,700,'#1a1a1a');c.t(110+(g+s)*k,y+20,t,16,700,co,'start')
c.save('e_break',920,94)
Path('chars48.txt').write_text(''.join(sorted(set(allc))))
