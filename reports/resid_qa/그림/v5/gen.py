import re
NAVY='#2f4d6b';HEADBG='#d5e0eb';HEADTX='#26425f';TAILBG='#f3ddd4';TAILTX='#a24a32';TS='#a9553f'
NODE='#eceef1';INK='#1f2a37';GR='#6b7280';LN='#9aa3ae';SEP='#d9dde2'
def page(w,h,b):return f'<html><head><meta charset="utf-8"><style>@font-face{{font-family:N;font-weight:400;src:url(r.woff2)}}@font-face{{font-family:N;font-weight:700;src:url(b.woff2)}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><rect width="{w}" height="{h}" fill="#fff"/>{b}</svg></body></html>'
def T(x,y,s,sz=18,w=400,c=INK,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def box(cx,cy,w,h,s,bg,fg,sz=22,st=''):return f'<rect x="{cx-w/2}" y="{cy-h/2}" width="{w}" height="{h}" rx="3" fill="{bg}" {st}/>'+T(cx,cy+sz*0.36,s,sz,700,fg)
def P(d,c=LN,w=1.5):return f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}"/>'
def Ln(x1,y1,x2,y2,c=SEP,w=1):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>'
def header(name,desc,dx):return T(24,44,name,30,700,NAVY,'start')+T(24+dx,44,desc,22,400,INK,'start')
def sec(cx,y,s,w=400):return T(cx,y,s,19,700,INK)+Ln(cx-w/2,y+12,cx+w/2,y+12,INK,1)
def result(cx,y,lab,expr,val,ex=''):
    return (Ln(cx-200,y,cx+200,y,SEP,1)+T(cx,y+30,lab,15,400,GR)
      +f'<text x="{cx}" y="{y+66}" text-anchor="middle" fill="{TAILTX}"><tspan font-size="22" font-weight="400" fill="{INK}">{expr}</tspan><tspan font-size="26" font-weight="700">{val}</tspan><tspan font-size="20" font-weight="700">{ex}</tspan></text>')
# ---------- CRAB
def crab():
    b=header('① CRAB','인기가 몰린 코드를 쪼개 빈도를 고르게',140)
    b+=sec(250,98,'쪼개기 전')+sec(750,98,'CRAB으로 쪼갠 후')+Ln(500,90,500,440,SEP,1)
    b+=box(250,160,140,48,'A  .30',NODE,INK)
    b+=P('M250 184V210M150 210H350M150 210V236M350 210V236')+T(260,203,'경쟁',14,400,GR,'start')
    b+=box(150,260,140,48,'B1  .83',HEADBG,HEADTX)+box(350,260,140,48,'B3  .013',TAILBG,TAILTX)
    b+=T(150,306,'head 코드',15,700,HEADTX)+T(350,306,'tail 코드',15,700,TAILTX)
    b+=box(650,160,140,48,'A1  .15',NODE,INK)+box(850,160,140,48,'A2  .15',NODE,INK)
    b+=P('M650 184V236')+P('M850 184V236')+T(750,214,'따로 경쟁',14,400,GR)
    b+=box(650,260,140,48,'B1  1.0',HEADBG,HEADTX)+box(850,260,140,48,'B3  .08',TAILBG,TAILTX)
    b+=T(650,306,'head 코드',15,700,HEADTX)+T(850,306,'tail 코드',15,700,TAILTX)
    b+=result(250,340,'A · B3 경로 확률','.30 × .013 = ','.004')
    b+=result(750,340,'A2 · B3 경로 확률','.15 × .08 = ','.012',' (3배)')
    b+=T(980,440,'설명용 예시',12,400,'#9ca3af','end')
    return page(1000,450,b)
# ---------- Ghost
def ghost():
    b=header('② Ghost','head SID 물려주기 + 다른 길 head 낮추기',150)
    b+=sec(250,98,'① head SID 물려받기')+sec(750,98,'② 다른 길 head 낮추기')+Ln(500,90,500,440,SEP,1)
    X0=110;W=60
    def tk(x,y,s,bg,fg):return f'<rect x="{x}" y="{y}" width="54" height="44" rx="3" fill="{bg}"/>'+T(x+27,y+29,s,19,700,fg)
    b+=T(X0-14,166,'head',16,700,HEADTX,'end')
    for i,s in enumerate(['255','211','133']):b+=tk(X0+i*W,144,s,HEADBG,HEADTX)
    b+=T(X0-14,236,'tail',16,700,TAILTX,'end')
    for i,s in enumerate(['255','211','133']):b+=tk(X0+i*W,214,s,HEADBG,HEADTX)
    for i,s in enumerate(['7','2']):b+=tk(X0+(3+i)*W,214,s,TAILBG,TAILTX)
    b+=P(f'M{X0} 268v7H{X0+3*W-6}v-7',HEADTX,1.5)+T(X0+(3*W-6)/2,296,'물려받음',15,700,HEADTX)
    b+=P(f'M{X0+3*W} 268v7H{X0+5*W-6}v-7',TS,1.5)+T(X0+3*W+(2*W-6)/2,296,'차이만 추가',15,700,TAILTX)
    b+=Ln(50,340,450,340)+T(250,370,'결과',15,400,GR)+f'<text x="250" y="406" text-anchor="middle" font-size="22" fill="{INK}"><tspan font-weight="400">head와 </tspan><tspan font-weight="700" fill="{TAILTX}">끝에서 한 번만 갈라짐</tspan></text>'
    def row(y,name,sid,up,bg,fg):
        r=f'<rect x="545" y="{y}" width="410" height="42" rx="3" fill="{bg}"/>'+T(562,y+28,name,18,700,fg,'start')+T(650,y+28,sid,16,400,fg,'start')
        ax=930;ay=y+21
        d=f'M{ax} {ay+10}V{ay-10}M{ax-7} {ay-3}L{ax} {ay-10}L{ax+7} {ay-3}' if up else f'M{ax} {ay-10}V{ay+10}M{ax-7} {ay+3}L{ax} {ay+10}L{ax+7} {ay+3}'
        return r+P(d,fg,2.5)
    b+=T(750,138,'정답 tail',14,400,GR)+row(146,'형광펜','255·211·133·7·2',True,TAILBG,TAILTX)
    b+=T(750,218,'의미는 비슷, SID는 다른 head',14,400,GR)+row(226,'연필','80·12·5',False,HEADBG,HEADTX)+row(276,'마커','255·40·8',False,HEADBG,HEADTX)
    b+=Ln(550,340,950,340)+T(750,370,'학습 손실',15,400,GR)+f'<text x="750" y="406" text-anchor="middle" font-size="22" fill="{INK}"><tspan font-weight="400">head 경로 확률 P에 벌점 </tspan><tspan font-weight="700" fill="{TAILTX}">−log(1−P)</tspan></text>'
    b+=T(980,440,'설명용 예시',12,400,'#9ca3af','end')
    return page(1000,450,b)
# ---------- head/tail
def headtail():
    b=''
    v=[60,46,37,31,27,24,21,19,17,15,14,13,11,10,10,9,9,8,8,7,6,6,6,5,5,5,4,4,4,4,3,3,3,3,3,2,2,2,2,2,2,1,1,1,1,1,1,1]
    g=['h' if x>=12 else 'm' if x>=7 else 't' for x in v]
    Lx,R,B,H=50,950,360,260;bw=(R-Lx)/len(v);gap=3
    y=lambda x:max(x/60*H,3)
    col={'h':NAVY,'m':'#d7dbe1','t':TS}
    for i,x in enumerate(v):b+=f'<rect x="{Lx+i*bw+gap/2}" y="{B-y(x)}" width="{bw-gap}" height="{y(x)}" fill="{col[g[i]]}"/>'
    for n,t,c in [(12,'12번 이상',NAVY),(6,'1~6번',TS)]:
        yy=B-y(n);b+=f'<line x1="{Lx}" x2="{R}" y1="{yy}" y2="{yy}" stroke="{c}" stroke-width="1.2" stroke-dasharray="6 5"/>'+T(R,yy-6,t,14,700,c,'end')
    b+=Ln(Lx,B,R,B,'#9aa3ae',1)
    t0=g.index('t');tc=Lx+(t0+len(v))/2*bw
    b+=T(Lx+3*bw+30,70,'Head',30,700,NAVY,'start')+T(Lx+3*bw+30,96,'자주 학습된 인기 상품',15,400,HEADTX,'start')
    b+=T(tc,170,'Tail',30,700,TS)+T(tc,196,'거의 학습되지 않은 드문 상품',15,400,TAILTX)
    h1=g.index('m')
    for cx,s1,s2,fg in [(Lx+h1*bw/2+40,'상품 23%','학습 63%',HEADTX),(tc,'상품 54%','학습 20%',TAILTX)]:
        b+=f'<text x="{cx}" y="{B+42}" text-anchor="middle" font-size="20" fill="{fg}"><tspan font-weight="400">{s1}</tspan><tspan fill="{SEP}">   |   </tspan><tspan font-weight="700">{s2}</tspan></text>'
    b+=T(500,B+80,'상품을 학습 횟수 순으로 정렬 · Office 데이터 (ReSID 표 4) · 막대 높이는 설명용',13,400,'#9ca3af')
    return page(1000,B+92,b)
pages={'crab_min':crab(),'ghost_min':ghost(),'headtail_min':headtail()}
for k,v in pages.items():open(k+'.html','w').write(v)
open('chars.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',''.join(re.findall(r'<svg.*</svg>',x,re.S)[0] for x in pages.values()))))))
