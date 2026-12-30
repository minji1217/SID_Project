import re
NAVY='#111111';HEADC='#c4c4c4';TS='#111111';TAILBG='#ededed';TAILTX='#111111';INK='#111111';GRAY='#666666';LG='#999999';GRID='#eeeeee';CARD='#f6f6f6'
def T(x,y,s,sz=18,w=700,c=INK,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,rx=0,st=''):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" {st}/>'
head=[793,70,62,222,459,306,7];tail=[164,85,136,314,585,385,13]
hp=[v/sum(head)*100 for v in head];tp=[v/sum(tail)*100 for v in tail]
W,HH=1000,560
b=''
b+=T(36,54,'생성은 틀려도, 정답과 거의 같은 SID는 남아 있다',30,900,INK,'start')
b+=T(36,86,'beam이 만든 SID 20개 중 정답과 가장 가까운 것이 몇 자리 다른지 · 병렬 SID 6×16, beam 20, Industrial',16,700,GRAY,'start')
# ---------- left card
lx,ly,lw,lh=36,118,404,350
b+=R(lx,ly,lw,lh,CARD,18)
b+=T(lx+24,ly+40,'측정 방법',19,900,INK,'start')+T(lx+116,ly+40,'예시',14,700,LG,'start')
cw,g=30,5;cx0=lx+80
tgt=[3,7,1,12,5,9]
rows=[('정답',tgt,None),('생성 1',[3,7,1,4,5,9],1),('생성 2',[3,2,1,12,8,9],2),('생성 3',[0,0,1,12,5,1],3)]
for i,(nm,cs,d) in enumerate(rows):
    y=ly+66+i*54
    if d==1:b+=R(lx+12,y-7,lw-24,50,'#ffffff',12,'stroke="#111111" stroke-width="2"')
    b+=T(lx+70,y+24,nm,15,800,NAVY if d is None else GRAY,'end')
    for j,c in enumerate(cs):
        x=cx0+j*(cw+g);miss=d is not None and c!=tgt[j]
        if d is None:b+=R(x,y,cw,36,'#5f5f5f',7);col='#fff'
        elif miss:b+=R(x,y,cw,36,TS,7);col='#fff'
        else:b+=R(x,y,cw,36,'#ffffff',7,f'stroke="#dfe3e8" stroke-width="1.5"');col=INK
        b+=T(x+cw/2,y+24,c,15,800,col)
    if d is not None:
        bx=cx0+6*(cw+g)+10
        b+=R(bx,y+4,82,28,'#111111' if d==1 else '#ffffff',14,'' if d==1 else 'stroke="#cccccc" stroke-width="1.5"')+T(bx+41,y+23,f'{d}자리 다름',13,800,'#ffffff' if d==1 else GRAY)
b+=T(lx+lw/2,ly+300,'20개 중 가장 가까운 것 = 1자리 다름',16,900,TAILTX)
b+=T(lx+lw/2,ly+326,'→ 이 사용자를 "1" 칸에 셈',14,700,GRAY)
# ---------- right chart
X0,Y0,H,Wc,top=516,440,250,64,50
def yv(v):return Y0-v/top*H
for v in [0,10,20,30,40,50]:
    y=yv(v);b+=f'<line x1="{X0}" y1="{y}" x2="{X0+Wc*7}" y2="{y}" stroke="{GRID}" stroke-width="1.5"/>'+T(X0-10,y+5,f'{v}%',12,700,LG,'end')
# shaded region and bracket
b+=R(X0+2,Y0-H-56,Wc*4-4,H+56,'#f3f3f3',8)
bw=22
for k in range(7):
    cx=X0+k*Wc+Wc/2
    for v,col,off in [(hp[k],HEADC,-bw-2),(tp[k],TS,2)]:
        h=v/top*H;x=cx+off
        if h>5:b+=f'<path d="M{x},{Y0} v-{h-4} a4,4 0 0 1 4,-4 h{bw-8} a4,4 0 0 1 4,4 v{h-4} z" fill="{col}"/>'
        elif h>0:b+=R(x,Y0-max(h,2),bw,max(h,2),col)
    b+=T(cx,Y0+24,k,15,800,INK if k<=3 else GRAY)
b+=f'<line x1="{X0}" y1="{Y0}" x2="{X0+Wc*7}" y2="{Y0}" stroke="#c4c9d0" stroke-width="2"/>'
b+=T(X0+Wc*3.5,Y0+50,'정답과 다른 자리 수',14,700,GRAY)
c0=X0+Wc/2
b+=T(c0-bw/2-2,yv(hp[0])-8,f'{hp[0]:.2f}',13,900,NAVY)
b+=T(c0+bw/2+2,yv(tp[0])-8,f'{tp[0]:.2f}',13,900,TAILTX)
# region label
b+=T(X0+Wc*2,Y0-H-34,'0~3자리 = 부분 매칭 허용 범위',14,800,TAILTX)+T(X0+Wc*2,Y0-H-14,'(최대 3자리 차이)',13,700,TAILTX)
# legend
lgx=X0+Wc*4.55;lgy=Y0-H+8
b+=R(lgx,lgy,14,14,HEADC,3)+T(lgx+20,lgy+13,'head',14,800,GRAY,'start')
b+=R(lgx+80,lgy,14,14,TS,3)+T(lgx+100,lgy+13,'tail',14,800,INK,'start')
# ---------- takeaway strip
ty=496
b+=R(36,ty,928,50,TAILBG,25)
b+=T(64,ty+32,'tail',17,900,TAILTX,'start')
b+=T(110,ty+32,'완전 일치',16,700,GRAY,'start')+T(192,ty+32,'9.75%',20,900,INK,'start')
b+=T(275,ty+32,'→',20,900,TAILTX,'start')
b+=T(308,ty+32,'3자리 차이까지',16,700,GRAY,'start')+T(428,ty+32,'41.56%',22,900,TAILTX,'start')
b+=T(940,ty+32,'4배 이상 ↑',20,900,TAILTX,'end')
open('match_bw.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(f2.woff2)}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{HH}" viewBox="0 0 {W} {HH}"><rect width="{W}" height="{HH}" fill="#fff"/>{b}</svg></body></html>''')
open('chars2.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)+'0123456789%.'))))
