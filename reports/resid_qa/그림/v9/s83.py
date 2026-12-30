from chartlib import *
from pathlib import Path
src=open('s82.py').read().split('# ---- card 1')[0]
exec(src.split('def arrow')[1].join(['def arrow','']) if False else src)
b=''
def result(x,t1,t2):
    y=H-76;return R(x+12,y,PW-24,60,TBG,8)+T(x+PW/2,y+25,t1,13.5,700,TS,'middle')+T(x+PW/2,y+46,t2,12.5,400,K,'middle')
# ---- card 2
x=2;b+=card(x,y0,PW,H-4)
b+=T(x+18,y0+30,'② 새로 건진 Tail은 무엇으로 찾았나',15,700,NAVY)
b+=T(x+18,y0+54,'일반 Beam Search로는 못 찾고 ReSID로는 찾은 Tail만 모음',12.5,400,G)
ans='2-3-1-5-0-1'
b+=T(x+18,y0+84,'정답 컨버터',13,700)+T(x+190,y0+84,ans,13,700)
def lane(y,name,g,ok,c):
    d=sum(p!=q for p,q in zip(ans.split('-'),g.split('-')))
    s='-'.join(q if p==q else f'<tspan fill="{TS}" font-weight="700">{q}</tspan>' for p,q in zip(ans.split('-'),g.split('-')))
    return R(x+12,y,PW-24,44,'#f7f8fa',7)+T(x+24,y+28,name,13,700,NAVY)+T(x+190,y+28,s,13)+T(x+330,y+28,f'{d}개 다름',13,700,K,'middle')+T(x+PW-24,y+28,ok,13,700,c,'end')
b+=lane(y0+98,'일반 Beam Search','0-1-7-5-2-4','3개 초과 → 못 찾음',TS)
b+=lane(y0+148,'ReSID','2-3-7-5-0-4','부분 매칭으로 찾음',NAVY)
yy=y0+222
b+=T(x+18,yy,'이런 Tail을 모두 모아 찾은 방법으로 나누면',13,700)
b+=R(x+PW-160,yy-10,10,10,TS,2)+T(x+PW-146,yy,'부분 매칭',11.5,400,G)+R(x+PW-84,yy-10,10,10,LG,2)+T(x+PW-70,yy,'완전 일치',11.5,400,G)
for r,(n,p,e) in enumerate([('Industrial',9,1),('Office',8,1)]):
    y=yy+18+r*42;b+=T(x+18,y+20,n,13,700)
    for k in range(p+e):b+=R(x+100+k*28,y,24,28,TS if k<p else LG,4)
    b+=T(x+PW-18,y+20,f'{p} ÷ {p+e} = {p/(p+e)*100:.0f}%',13,700,K,'end')
b+=result(x,'논문 결과: Industrial 90.0% · Office 88.9%','Beam에 살려 둔 prefix를 부분 매칭이 정답으로 연결')
# ---- card 4
x=2+PW+16;b+=card(x,y0,PW,H-4)
b+=T(x+18,y0+30,'④ Tail은 정말 인기에 밀렸나',15,700,NAVY)
b+=T(x+18,y0+54,'정답 쪽 Tail prefix가 모두 탈락한 순간, Beam에 남은 경쟁자와 1:1 비교',12.5,400,G)
ty=y0+70;c=[x+24,x+146,x+232,x+342,x+440]
b+=R(x+12,ty,PW-24,30,LN,5)
b+=T(c[0],ty+20,'prefix',12,700,NAVY)
for cc,h in zip(c[1:],['인기도 π','Tail보다 인기?','보정 후 점수','Tail이 역전?']):b+=T(cc,ty+20,h,12,700,NAVY,'middle')
tp,ts=0.05,-2.5
y=ty+30;b+=R(x+12,y,PW-24,36,TBG)+T(c[0],y+24,'탈락한 Tail',13,700,TS)+T(c[1],y+24,'0.05',13,700,TS,'middle')+T(c[2],y+24,'기준',12.5,400,G,'middle')+T(c[3],y+24,'−2.5',13,700,TS,'middle')+T(c[4],y+24,'기준',12.5,400,G,'middle')
hi=ov=0
for i,(n,p,s) in enumerate([('경쟁자 A',.50,-2.2),('경쟁자 B',.40,-2.4),('경쟁자 C',.45,-2.8),('경쟁자 D',.03,-1.9)]):
    y=ty+66+i*36;h=p>tp;o=ts>s;hi+=h;ov+=o
    b+=T(c[0],y+24,n,13)+T(c[1],y+24,f'{p:.2f}',13,400,K,'middle')+T(c[2],y+24,'예' if h else '아니요',13,700 if h else 400,TS if h else G,'middle')+T(c[3],y+24,f'{s:.1f}'.replace('-','−'),13,400,K,'middle')+T(c[4],y+24,'예' if o else '아니요',13,700 if o else 400,NAVY if o else G,'middle')
    b+=L(x+12,y+36,x+PW-12,y+36)
y=ty+66+4*36
b+=T(x+18,y+32,f'Tail보다 인기 있는 경쟁자 = {hi} ÷ 4 = {hi*25}%',14,700)
b+=T(x+18,y+56,f'보정 한 번으로 역전한 경쟁자 = {ov} ÷ 4 = {ov*25}%',14,700)
b+=result(x,'논문 결과: 더 인기 83.5~95.5% · 역전 1.3~3.9%','경쟁자 대부분이 더 인기 있음 · 한 번에 역전하는 비율은 작음')
Path('chars42.txt').write_text(page('s83',b,W,H,'q5'))
