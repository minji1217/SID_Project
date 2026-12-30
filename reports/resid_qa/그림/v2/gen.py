import sys
NAVY='#2f4d6b'; HEADBG='#d5e0eb'; HEADTX='#26425f'; TAILBG='#f3ddd4'; TAILTX='#a24a32'; TAILSOLID='#a9553f'
NODEBG='#dde1e7'; INK='#1f2a37'; GR='#6b7280'; RESBG='#f7e6df'; LINE='#2f4d6b'
CSS='''@font-face{font-family:NSK;font-weight:500;src:url(f500.woff2)}
@font-face{font-family:NSK;font-weight:700;src:url(f700.woff2)}
@font-face{font-family:NSK;font-weight:900;src:url(f900.woff2)}
body{margin:0;background:#fff} text{font-family:NSK}'''
def page(w,h,body,title): return f'<!doctype html><html><head><meta charset="utf-8"><title>{title}</title><style>{CSS}</style></head><body><svg width="{w}" height="{h}" viewBox="0 0 {w} {h}"><rect width="{w}" height="{h}" fill="#fff"/>{body}</svg></body></html>'
def T(x,y,s,size,w=900,fill=INK,anchor='middle',extra=''): return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{anchor}" {extra}>{s}</text>'
def pill(cx,y,w,h,s,bg,fg=' #fff',size=30):
    return f'<rect x="{cx-w/2}" y="{y}" width="{w}" height="{h}" rx="{h/2}" fill="{bg}"/>'+T(cx,y+h/2+size*0.36,s,size,900,fg.strip())
def box(cx,cy,w,h,s,bg,fg,size=34,r=18):
    return f'<rect x="{cx-w/2}" y="{cy-h/2}" width="{w}" height="{h}" rx="{r}" fill="{bg}"/>'+T(cx,cy+size*0.36,s,size,900,fg)
def L(d,col=LINE,w=4): return f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linejoin="round"/>'
# ---------------- CRAB ----------------
def crab():
    b=''
    b+=pill(250,14,440,64,'쪼개기 전',NAVY,size=32)+pill(750,14,440,64,'CRAB으로 쪼갠 후',NAVY,size=32)
    b+=f'<line x1="500" x2="500" y1="20" y2="500" stroke="#d6dbe1" stroke-width="2"/>'
    # before
    b+=box(250,140,170,70,'A  .30',NODEBG,INK)
    b+=L('M250 175V205M140 205H360M140 205V243M360 205V243')
    b+=T(250,232,'경쟁',22,900,GR)
    b+=box(140,278,170,70,'B1  .83',HEADBG,HEADTX)+box(360,278,170,70,'B3  .013',TAILBG,TAILTX)
    b+=L('M140 313V335',HEADTX,3)+L('M360 313V335',TAILSOLID,3)
    b+=pill(140,335,150,40,'head 코드',NAVY,size=20)+pill(360,335,150,40,'tail 코드',TAILSOLID,size=20)
    # after
    b+=box(640,140,170,70,'A1  .15',NODEBG,INK)+box(860,140,170,70,'A2  .15',NODEBG,INK)
    b+=L('M640 175V243')+L('M860 175V243')
    b+=T(750,232,'따로 경쟁',22,900,GR)
    b+=box(640,278,170,70,'B1  1.0',HEADBG,HEADTX)+box(860,278,170,70,'B3  .08',TAILBG,TAILTX)
    b+=L('M640 313V335',HEADTX,3)+L('M860 313V335',TAILSOLID,3)
    b+=pill(640,335,150,40,'head 코드',NAVY,size=20)+pill(860,335,150,40,'tail 코드',TAILSOLID,size=20)
    # results
    for cx,lab,expr,val,ex in [(250,'A · B3 경로','.30 × .013 = ','.004',''),(750,'A2 · B3 경로','.15 × .08 = ','.012',' (3배)')]:
        b+=f'<rect x="{cx-235}" y="400" width="470" height="104" rx="22" fill="{RESBG}"/>'
        b+=T(cx,440,lab,24,900,INK)
        b+=f'<text x="{cx}" y="486" text-anchor="middle" fill="{TAILTX}"><tspan font-size="30" font-weight="500">{expr}</tspan><tspan font-size="36" font-weight="900">{val}</tspan><tspan font-size="30" font-weight="900">{ex}</tspan></text>'
    b+=T(992,520,'설명용 예시',13,500,'#9ca3af','end')
    return page(1000,528,b,'CRAB 전후')
# ---------------- Ghost ----------------
def tok(x,y,s,bg,fg,w=64,h=58,size=24):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{bg}"/>'+T(x+w/2,y+h/2+size*0.36,s,size,900,fg)
def ghost():
    b=''
    b+=pill(250,14,450,64,'① SID: head를 뼈대로',NAVY,size=28)+pill(750,14,450,64,'② 학습: 다른 길 head 낮추기',NAVY,size=28)
    b+=f'<line x1="500" x2="500" y1="20" y2="500" stroke="#d6dbe1" stroke-width="2"/>'
    X0=112;W=72
    b+=pill(58,128,84,40,'head',NAVY,size=20)
    for i,s in enumerate(['255','211','133']): b+=tok(X0+i*W,118,s,HEADBG,HEADTX)
    b+=pill(58,228,84,40,'tail',TAILSOLID,size=20)
    for i,s in enumerate(['255','211','133']): b+=tok(X0+i*W,218,s,HEADBG,HEADTX)
    for i,s in enumerate(['7','2']): b+=tok(X0+(3+i)*W,218,s,TAILBG,TAILTX)
    b+=L(f'M{X0} 290v10H{X0+3*W-6}v-10',HEADTX,3)+T(X0+(3*W-6)/2,332,'비슷한 head에게서 물려받음',18,700,HEADTX)
    b+=L(f'M{X0+3*W} 290v10H{X0+5*W-6}v-10',TAILSOLID,3)+T(X0+3*W+(2*W-6)/2,332,'차이만 추가',18,700,TAILTX)
    b+=f'<rect x="20" y="400" width="460" height="104" rx="22" fill="{RESBG}"/>'
    b+=T(250,442,'head와 갈라지는 자리',24,900,INK)+T(250,486,'한 곳으로 고정',30,900,TAILTX)
    # right
    def row(y,name,sid,up,bg,fg):
        b2=f'<rect x="530" y="{y}" width="440" height="50" rx="14" fill="{bg}"/>'
        b2+=T(550,y+33,name,22,900,fg,'start')+T(660,y+33,sid,20,700,fg,'start')
        ax=940;ay=y+25
        d=f'M{ax} {ay+12}V{ay-12}M{ax-9} {ay-3}L{ax} {ay-13}L{ax+9} {ay-3}' if up else f'M{ax} {ay-12}V{ay+12}M{ax-9} {ay+3}L{ax} {ay+13}L{ax+9} {ay+3}'
        return b2+L(d,fg,4)
    b+=T(750,112,'정답 tail',20,700,GR)
    b+=row(122,'형광펜','255·211·133·7·2',True,TAILBG,TAILTX)
    b+=T(750,218,'의미는 비슷하지만 다른 길의 head',20,700,GR)
    b+=row(228,'연필','80·12·5',False,HEADBG,HEADTX)
    b+=row(286,'지우개','91·3·40',False,HEADBG,HEADTX)
    b+=row(344,'마커','255·40·8',False,HEADBG,HEADTX)
    b+=f'<rect x="520" y="420" width="460" height="84" rx="22" fill="{RESBG}"/>'
    b+=f'<text x="750" y="472" text-anchor="middle" fill="{INK}"><tspan font-size="22" font-weight="700">head 경로 확률 P에 벌점  </tspan><tspan font-size="28" font-weight="900" fill="{TAILTX}">−log(1−P)</tspan></text>'
    b+=T(992,520,'설명용 예시',13,500,'#9ca3af','end')
    return page(1000,528,b,'Ghost')
# ---------------- AUO table ----------------
def table():
    b=''
    b+=pill(500,10,560,60,'정답이 tail 형광펜일 때, 다른 길 head에 벌점',NAVY,size=24)
    cols=[150,370,560,750,900]; heads=['오답 head','1자리','2자리','3자리','벌점 합']
    b+=f'<rect x="828" y="92" width="144" height="300" rx="18" fill="{RESBG}"/>'
    for c,h in zip(cols,heads): b+=T(c,126,h,22,900,TAILTX if h=='벌점 합' else GR)
    for c in cols[1:4]: b+=T(c,150,'P → 벌점',16,700,GR)
    b+=f'<line x1="30" x2="970" y1="166" y2="166" stroke="#d6dbe1" stroke-width="2"/>'
    rows=[('연필','80·12·5',['.30','.36'],['.60','.92'],['.50','.69'],'1.97'),('지우개','91·3·40',['.10','.11'],['.20','.22'],['.30','.36'],'0.69'),('마커','255·40·8',['.40','.51'],['.10','.11'],['.20','.22'],'0.84')]
    for i,(n,sid,a,c,d,s) in enumerate(rows):
        y=214+i*68
        b+=f'<rect x="40" y="{y-28}" width="220" height="50" rx="14" fill="{HEADBG}"/>'
        b+=T(60,y+7,n,22,900,HEADTX,'start')+T(150+92,y+7,sid,17,700,HEADTX,'end')
        for col,(p,q) in zip(cols[1:4],[a,c,d]):
            b+=f'<text x="{col}" y="{y+8}" text-anchor="middle"><tspan font-size="22" font-weight="500" fill="{GR}">{p} → </tspan><tspan font-size="26" font-weight="900" fill="{TAILTX}">{q}</tspan></text>'
        b+=T(900,y+9,s,28,900,TAILTX)
        if i<2: b+=f'<line x1="30" x2="820" y1="{y+34}" y2="{y+34}" stroke="#eef0f3" stroke-width="2"/>'
    b+=T(992,412,'설명용 예시',13,500,'#9ca3af','end')
    return page(1000,420,b,'AUO 표')
# ---------------- head/tail ----------------
def headtail():
    b=''
    v=[60,46,37,31,27,24,21,19,17,15,14,13, 11,10,10,9,9,8,8,7, 6,6,6,5,5,5,4,4,4,4,3,3,3,3,3,2,2,2,2,2,2,1,1,1,1,1,1,1]
    g=['h' if x>=12 else 'm' if x>=7 else 't' for x in v]
    Lx,R,B,H=60,940,380,280; bw=(R-Lx)/len(v); gap=4
    y=lambda x: max(x/60*H,5)
    col={'h':NAVY,'m':'#d7dbe1','t':TAILSOLID}
    for i,x in enumerate(v):
        X=Lx+i*bw+gap/2;w=bw-gap;h=y(x);r=min(5,w/2,h)
        b+=f'<path d="M{X} {B}V{B-h+r}Q{X} {B-h} {X+r} {B-h}H{X+w-r}Q{X+w} {B-h} {X+w} {B-h+r}V{B}Z" fill="{col[g[i]]}"/>'
    for n,t,c in [(12,'12번 이상',NAVY),(6,'1~6번',TAILSOLID)]:
        yy=B-y(n); b+=f'<line x1="{Lx-6}" x2="{R+6}" y1="{yy}" y2="{yy}" stroke="{c}" stroke-width="2.5" stroke-dasharray="8 6"/>'
        b+=T(R+6,yy-8,t,18,900,c,'end')
    b+=f'<line x1="{Lx-6}" x2="{R+6}" y1="{B+1}" y2="{B+1}" stroke="#b9c0c9" stroke-width="2"/>'
    h1=g.index('m'); t0=g.index('t')
    b+=pill(Lx+3*bw+120,110,180,58,'Head',NAVY,size=32)
    b+=T(Lx+3*bw+120,196,'자주 학습된 인기 상품',20,700,HEADTX)
    tc=Lx+(t0+len(v))/2*bw
    b+=pill(tc,200,180,58,'Tail',TAILSOLID,size=32)
    b+=T(tc,286,'거의 학습되지 않은 드문 상품',20,700,TAILTX)
    for cx,s1,s2,bg,fg in [(Lx+h1*bw/2+70,'상품 23%','학습 63%',HEADBG,HEADTX),(tc,'상품 54%','학습 20%',TAILBG,TAILTX)]:
        b+=f'<rect x="{cx-170}" y="410" width="340" height="66" rx="33" fill="{bg}"/>'
        b+=T(cx-80,453,s1,26,900,fg)+f'<line x1="{cx}" x2="{cx}" y1="426" y2="460" stroke="{fg}" stroke-opacity=".35" stroke-width="2"/>'+T(cx+80,453,s2,26,900,fg)
    b+=T(500,510,'상품을 학습 횟수 순으로 정렬 · Office 데이터 (ReSID 표 4) · 막대 높이는 설명용',15,500,'#9ca3af')
    return page(1000,525,b,'Head와 Tail')
def labeled(html,name,desc):
    m=re.search(r'viewBox="0 0 (\d+) (\d+)"',html); W,H=int(m.group(1)),int(m.group(2))
    top=58
    cw=len(name)*15+36
    hdr=(f'<rect x="20" y="12" width="{cw}" height="36" rx="18" fill="#eef1f5"/>'
         +T(20+cw/2,37,name,19,700,NAVY))
    html=html.replace(f'width="{W}" height="{H}" viewBox="0 0 {W} {H}"',f'width="{W}" height="{H+top}" viewBox="0 0 {W} {H+top}"')
    html=html.replace(f'<rect width="{W}" height="{H}" fill="#fff"/>',f'<rect width="{W}" height="{H+top}" fill="#fff"/>{hdr}<g transform="translate(0,{top})">',1)
    return html.replace('</svg>','</g></svg>')
import re
pages={'crab_label':labeled(crab(),'CRAB','인기가 몰린 코드를 쪼개 코드 빈도를 고르게'),'ghost_label':labeled(ghost(),'Ghost','head의 SID를 tail에게 물려주고, 다른 길 head는 낮춤'),'crab':crab(),'ghost':ghost(),'auo':table(),'headtail':headtail()}
for k,v in pages.items(): open(k+'.html','w').write(v)
print(''.join(sorted(set(''.join(pages.values())))))
