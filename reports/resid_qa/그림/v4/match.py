import re,sys
NAVY='#2f4d6b';HEADBG='#d5e0eb';TS='#a9553f';TAILBG='#f3ddd4';TAILTX='#a24a32';INK='#1f2a37';GRAY='#6b7280';GRID='#e5e7eb';SHADE='#f6f7f9'
def T(x,y,s,sz=18,w=700,c=INK,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,rx=0,st=''):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" {st}/>'
head=[793,70,62,222,459,306,7];tail=[164,85,136,314,585,385,13]
hp=[v/sum(head)*100 for v in head];tp=[v/sum(tail)*100 for v in tail]
b=''
b+=T(30,50,'생성된 SID 중 정답과 가장 가까운 것은 몇 자리 다른가',30,900,INK,'start')
b+=T(30,84,'테스트 사용자마다 beam SID 20개를 정답 SID와 비교 · 병렬 SID 6×16, beam 20, Industrial',17,700,GRAY,'start')
# ---- left: measurement example
lx=30;ly=120
b+=R(lx,ly,370,330,'#fafbfc',16,f'stroke="{GRID}" stroke-width="2"')
b+=T(lx+20,ly+36,'측정 방법 (예시)',20,900,INK,'start')
cw=30;cx0=lx+78
target=[3,7,1,12,5,9]
rows=[('정답',target,None),('생성 1',[3,7,1,4,5,9],1),('생성 2',[3,2,1,12,8,9],2),('생성 3',[0,0,1,12,5,1],3)]
for i,(nm,codes,d) in enumerate(rows):
    y=ly+62+i*52
    b+=T(lx+68,y+26,nm,16,800,NAVY if d is None else INK,'end')
    for j,c in enumerate(codes):
        miss=d is not None and c!=target[j]
        fill=NAVY if d is None else (TAILBG if miss else '#ffffff')
        tc='#fff' if d is None else (TAILTX if miss else INK)
        b+=R(cx0+j*(cw+3),y,cw,38,fill,6,'' if d is None else f'stroke="{TS if miss else GRID}" stroke-width="2"')
        b+=T(cx0+j*(cw+3)+cw/2,y+26,c,16,900 if miss or d is None else 700,tc)
    if d is not None:
        b+=T(lx+352,y+26,f'{d}자리',16,900,TAILTX if d==1 else GRAY,'end')
    if i==0:
        b+=T(lx+352,y+26,'다름',14,700,GRAY,'end')
b+=f'<line x1="{lx+20}" y1="{ly+272}" x2="{lx+350}" y2="{ly+272}" stroke="{GRID}" stroke-width="2"/>'
b+=T(lx+185,ly+300,'가장 작은 값 = 1',18,900,TAILTX)
b+=T(lx+185,ly+322,"→ 이 사용자는 '1자리 다름'",15,700,INK)
# ---- right: grouped bars
X0=480;Y0=410;H=270;Wc=70;top=50
def yv(v):return Y0-v/top*H
# shade 0..3
b+=R(X0-6,Y0-H-24,Wc*4+12,H+24,SHADE,10)
b+=T(X0+Wc*2,Y0-H-6,'3자리까지 다름 = 부분 매칭으로 회수 가능 범위',14,800,GRAY)
for v in [0,10,20,30,40,50]:
    y=yv(v);b+=f'<line x1="{X0-10}" y1="{y}" x2="{X0+Wc*7}" y2="{y}" stroke="{GRID}" stroke-width="1.5"/>'+T(X0-16,y+5,f'{v}%',13,700,GRAY,'end')
bw=24
for k in range(7):
    cx=X0+k*Wc+Wc/2
    for v,col,off in [(hp[k],NAVY,-bw-1),(tp[k],TS,1)]:
        h=v/top*H;x=cx+off
        if h>4:b+=f'<path d="M{x},{Y0} v-{h-4} a4,4 0 0 1 4,-4 h{bw-8} a4,4 0 0 1 4,4 v{h-4} z" fill="{col}"/>'
        else:b+=R(x,Y0-h,bw,h,col)
    b+=T(cx,Y0+24,k,16,800,INK)
b+=T(X0+Wc*3.5,Y0+50,'정답과 다른 자리 수 (6자리 중)',15,700,GRAY)
b+=f'<line x1="{X0-10}" y1="{Y0}" x2="{X0+Wc*7}" y2="{Y0}" stroke="#9ca3af" stroke-width="2"/>'
# labels for 0
c0=X0+Wc/2
b+=T(c0-bw/2-1,yv(hp[0])-8,f'{hp[0]:.2f}',14,900,NAVY)
b+=T(c0+bw/2+1,yv(tp[0])-8,f'{tp[0]:.2f}',14,900,TAILTX)
# legend
b+=R(X0+Wc*4.6,Y0-H+8,18,18,NAVY,4)+T(X0+Wc*4.6+26,Y0-H+23,'head',16,800,INK,'start')
b+=R(X0+Wc*5.8,Y0-H+8,18,18,TS,4)+T(X0+Wc*5.8+26,Y0-H+23,'tail',16,800,INK,'start')
# ---- takeaway
ty=490
b+=R(30,ty,940,96,TAILBG,16)
b+=T(55,ty+38,'0자리 (완전 일치)',18,800,GRAY,'start')+T(55,ty+74,'0~3자리 (합계)',18,800,GRAY,'start')
b+=T(330,ty+38,f'head {hp[0]:.2f}%',20,900,NAVY,'start')+T(560,ty+38,f'tail {tp[0]:.2f}%',20,900,TAILTX,'start')
b+=T(330,ty+74,f'head {sum(hp[:4]):.2f}%',20,900,NAVY,'start')+T(560,ty+74,f'tail {sum(tp[:4]):.2f}%',22,900,TAILTX,'start')
b+=T(945,ty+58,'tail 4배 이상 ↑',22,900,TAILTX,'end')
b+=T(970,612,'출처: ReSID Fig. 1(b) / 3(a), 공개 코드 결과',13,700,GRAY,'end')
W,Hh=1000,625
open('match.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(f.woff2)}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{Hh}" viewBox="0 0 {W} {Hh}"><rect width="{W}" height="{Hh}" fill="#fff"/>{b}</svg></body></html>''')
open('chars.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)+'0123456789%.'))))
print([round(x,2) for x in hp],[round(x,2) for x in tp],sum(hp[:4]),sum(tp[:4]))
