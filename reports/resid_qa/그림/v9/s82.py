from chartlib import *
from pathlib import Path
W=1030;H=430;b='';PW=505;y0=2
def arrow(x,y1,y2,c=G):return L(x,y1,x,y2-6,c,1.5)+f'<path d="M{x-5},{y2-7} L{x+5},{y2-7} L{x},{y2} Z" fill="{c}"/>'
def harrow(x1,x2,y,c=G):return L(x1,y,x2-6,y,c,1.5)+f'<path d="M{x2-7},{y-5} L{x2-7},{y+5} L{x2},{y} Z" fill="{c}"/>'
# ---- card 1
x=2;b+=card(x,y0,PW,H-4)
b+=T(x+18,y0+30,'① 맞힌 Tail을 무엇으로 찾았나',15,700,NAVY)
b+=T(x+18,y0+54,'맞힌 Tail마다 정답 SID와 가장 가까운 생성 SID를 비교',12.5,400,G)
ty=y0+70;cx=[x+18,x+92,x+212,x+345,x+408]
b+=R(x+12,ty,PW-24,30,LN,5)
for c,h in zip(cx,['정답','정답 SID','생성된 SID','다른 자리','찾은 방법']):b+=T(c,ty+20,h,12,700,NAVY)
rows=[('잉크병','2-2-1-0-3-5','2-2-1-0-3-5'),('닙','2-1-4-0-2-6','2-1-4-0-2-3'),('컨버터','2-3-1-5-0-1','2-3-7-5-0-4')]
for i,(n,a,g) in enumerate(rows):
    y=ty+30+i*42;d=sum(p!=q for p,q in zip(a.split('-'),g.split('-')))
    b+=T(cx[0],y+27,n,13,700)+T(cx[1],y+27,a,13)
    s='-'.join(q if p==q else f'<tspan fill="{TS}" font-weight="700">{q}</tspan>' for p,q in zip(a.split('-'),g.split('-')))
    b+=T(cx[2],y+27,s,13)+T(cx[3]+22,y+27,f'{d}개',13,700,TS if d else K,'middle')
    b+=R(cx[4]-4,y+9,78,26,TS if d else LG,5)+T(cx[4]+35,y+27,'부분 매칭' if d else '완전 일치',12,700,'#fff' if d else K,'middle')
    b+=L(x+12,y+42,x+PW-12,y+42)
ye=ty+30+126
b+=arrow(x+PW/2,ye+10,ye+34)
b+=T(x+PW/2,ye+58,'부분 매칭 비율 = 2개 ÷ 3개 = 67%',15,700,K,'middle')
def result(x,t1,t2):
    y=H-76;return R(x+12,y,PW-24,60,TBG,8)+T(x+PW/2,y+25,t1,13.5,700,TS,'middle')+T(x+PW/2,y+46,t2,12.5,400,K,'middle')
b+=result(x,'논문 결과: Office 191 ÷ 289 = 66.1% · Industrial 183 ÷ 357 = 51.3%','맞힌 Tail의 절반 이상은 부분 매칭 덕분')
# ---- card 2
x=2+PW+16;b+=card(x,y0,PW,H-4)
b+=T(x+18,y0+30,'③ 관심 점수가 정말 그 사용자에게 맞추나 (swap)',15,700,NAVY)
b+=T(x+18,y0+54,'사용자 A(필기구를 좋아함)의 추천 · 정답은 잉크병',12.5,400,G)
def lane(y,title,vec,c,bg,win,lose,ok):
    s=T(x+18,y+16,title,13,700,c)
    s+=R(x+18,y+26,128,60,bg,7)+T(x+82,y+51,vec,13,700,c,'middle')+T(x+82,y+71,'관심 벡터로 채점',11.5,400,G,'middle')
    s+=harrow(x+150,x+174,y+56)
    s+=R(x+178,y+26,166,60,'#f7f8fa',7)+T(x+190,y+51,win[0],12.5)+T(x+332,y+51,win[1],12.5,700,NAVY,'end')+T(x+190,y+73,lose[0],12.5)+T(x+332,y+73,lose[1],12.5,700,TS,'end')
    s+=harrow(x+348,x+372,y+56)
    s+=R(x+376,y+26,PW-376-14,60,'#fff',7)+f'<rect x="{x+376}" y="{y+26}" width="{PW-390}" height="60" rx="7" fill="none" stroke="{SEP}"/>'
    s+=T(x+376+(PW-390)/2,y+51,ok[0],12.5,700,ok[2],'middle')+T(x+376+(PW-390)/2,y+71,ok[1],11.5,400,G,'middle')
    return s
b+=lane(y0+72,'원래대로','사용자 A',NAVY,LN,('잉크병 길','가점 ▲'),('텐트 길','감점 ▼'),('잉크병 남음','정답 맞힘',NAVY))
b+=lane(y0+176,'swap: 관심 벡터만 다른 사람 것으로','사용자 B (캠핑)',TS,TBG,('텐트 길','가점 ▲'),('잉크병 길','감점 ▼'),('잉크병 탈락','정답 놓침',TS))
b+=T(x+18,y0+292,'클릭 기록과 인기도 보정은 그대로 두고, 전체 요청을 다시 돌려 비교',12.5,400,G)
b+=result(x,'논문 결과: Tail R@200 Office 20.54 → 18.41 · Industrial 21.22 → 20.63','남의 관심 벡터를 쓰면 정답 Tail을 덜 맞힘')
b+=''
Path('chars41.txt').write_text(page('s82',b,W,H,'q6'))
