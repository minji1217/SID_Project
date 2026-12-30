from pathlib import Path
import re
N,L,TC,TL,G='#2f4d6b','#d6e0ea','#b4553b','#f4dcd4','#6b6b6b'
allc=''
class C:
    def __init__(s):s.b=''
    def t(s,x,y,m,z=16,w=400,c='#1a1a1a',a='middle'):s.b+=f'<text x="{x}" y="{y}" font-size="{z}" font-weight="{w}" fill="{c}" text-anchor="{a}">{m}</text>'
    def r(s,x,y,w,h,f,rx=4):s.b+=f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}"/>'
    def l(s,d,c='#9aa3ad',w=1.5,e=''):s.b+=f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}" {e}/>'
    def save(s,n,W,H):
        global allc;allc+=re.sub('<[^>]*>','',s.b)
        Path(n+'.html').write_text(f'<!doctype html><meta charset=utf-8><style>@font-face{{font-family:K;font-weight:400;src:url(q04.woff2)}}@font-face{{font-family:K;font-weight:700;src:url(q07.woff2)}}body{{margin:0;background:#fff}}svg{{display:block;font-family:K}}</style><svg width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>{s.b}</svg>')
# CRAB 909x402
c=C();c.t(8,37,'① CRAB',30,700,N,'start');c.t(143,36,'인기가 몰린 코드를 쪼개 빈도를 고르게',21,400,'#1a1a1a','start')
for x0,h in((33,'쪼개기 전'),(495,'CRAB으로 쪼갠 후')):
    c.t(x0+190,88,h,19,700);c.l(f'M{x0} 101H{x0+380}','#333',1)
c.l('M454 82V398','#d5d9de',1)
def box(x,y,w,s,k):
    f,co={'g':('#ecedf1','#1a1a1a'),'h':(L,N),'m':(L,N),'t':(TL,TC)}[k];c.r(x,y,w,46,f);c.t(x+w/2,y+31,s,21,700,co)
box(148,125,150,'A 300','g');c.l('M223 171V197M90 197H356M90 197V221M223 197V221M356 197V221')
box(33,221,114,'B1 150','h');box(166,221,114,'B2 140','h');box(299,221,114,'B3 10','t')
box(495,125,114,'A1 150','g');box(686,125,132,'A2 150','g')
c.l('M552 171V221M752 171V197M685 197H818M685 197V221M818 197V221')
box(495,221,114,'B1 150','h');box(628,221,114,'B2 140','h');box(761,221,114,'B3 10','t')
for x in(90,223,552,685):c.t(x,290,'head 코드',16,700,N)
for x in(356,818):c.t(x,290,'tail 코드',16,700,TC)
for x0,l,a,b in((33,'A 안에서 B3의 비율','10 ÷ 300 = ','3%'),(495,'A2 안에서 B3의 비율','10 ÷ 150 = ','7%')):
    c.l(f'M{x0} 321H{x0+380}','#d5d9de',1);c.t(x0+190,350,l,16,400,G)
    c.b+=f'<text x="{x0+190}" y="385" font-size="24" text-anchor="middle" fill="#1a1a1a">{a}<tspan font-weight="700" fill="{TC}">{b}</tspan></text>'
c.save('i_crab',909,402)
# distribution 899x378
d=C();hh=[249,191,154,129,112,100,87,79,70,62,54];mm=[46,44,42,42,39,37,35,33,31,30,29];tt=[25]*3+[21]*3+[17]*4+[12]*5+[8]*5+[4]*6
x=12;base=325;st=18
for i,h in enumerate(hh+mm+tt):
    d.r(x+i*st,base-h,15,h,N if i<11 else '#cfd5dc' if i<22 else TC,0)
d.l(f'M11 {base}H876','#8a949e',1)
def cx(a,b):return x+(a+b)/2*st-1.5
d.t(94,42,'Head',28,700,N,'start');d.t(94,69,'12번 이상 · 자주 학습된 인기 아이템',15,400,N,'start')
d.t(cx(11,22),240,'중간',20,700,G);d.t(cx(11,22),262,'7~11번',15,400,G)
d.t(cx(22,48),190,'Tail',28,700,TC);d.t(cx(22,48),217,'1~6번 · 드물게 학습된 아이템',15,400,TC)
for a,b,co,p,q in((0,11,N,23,63),(11,22,G,23,17),(22,48,TC,54,20)):
    d.b+=f'<text x="{cx(a,b)}" y="357" font-size="18" text-anchor="middle" fill="{co}">아이템 {p}% · <tspan font-weight="700">학습 {q}%</tspan></text>'
d.t(876,20,'Office 기준',15,400,G,'end')
d.save('i_dist',899,378)
Path('chars47.txt').write_text(''.join(sorted(set(allc))))
