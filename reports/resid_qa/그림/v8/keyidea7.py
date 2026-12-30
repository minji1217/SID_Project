import re
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#b9c2cc';AR='#7d8792'
def T(x,y,s,sz=13,w=400,c=K,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=4):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Ln(x1,y1,x2,y2,c=K,w=1):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>'
def Dn(x,y1,y2,c=AR):return Ln(x,y1,x2:=x,y2=y2-1,c=c,w=1.2)+f'<path d="M{x-4},{y2-6} L{x},{y2} L{x+4},{y2-6}" fill="none" stroke="{c}" stroke-width="1.2"/>'
W,H=1000,330;b=''
cw=300;gap=50;xs=[10,10+cw+gap,10+2*(cw+gap)]
heads=[('SID 생성','Parallel SID'),('디코딩','Reachability-aware Beam Search'),('매칭','Partial SID Matching')]
caps=[('자리마다 따로 양자화','앞자리 결과에 영향 안 받음'),('Tail 경로가 안 잘리게','인기도는 낮추고 사용자 관심은 반영'),('3자리까지 달라도 검색','아깝게 틀린 SID에서 정답 회수')]
for i,x in enumerate(xs):
    b+=Ln(x,10,x+cw,10,NAVY,2.5)
    b+=T(x,42,heads[i][0],20,700,K,'start')+T(x,68,heads[i][1],13.5,700,NAVY,'start')
    b+=T(x,290,caps[i][0],14.5,700,K,'start')+T(x,314,caps[i][1],12.5,400,G,'start')
    if i<2:
        ax=x+cw+gap/2;b+=Ln(ax-10,42,ax+6,42,AR,1.2)+f'<path d="M{ax+1},{38} L{ax+7},{42} L{ax+1},{46}" fill="none" stroke="{AR}" stroke-width="1.2"/>'
        b+=Ln(x+cw+gap/2,60,x+cw+gap/2,320,'#e3e3e3',1)
# col1 diagram
x=xs[0];bw=74;g=(cw-3*bw)/2
for k in range(3):
    bx=x+k*(bw+g);cx=bx+bw/2
    b+=R(bx,96,bw,30,LB)+T(cx,116,f'z{k+1}',13,700,NAVY)
    b+=Dn(cx,128,146)
    b+=R(bx,148,bw,30,'#fff',BD)+T(cx,168,f'Q{k+1}',13,700,K)
    b+=Dn(cx,180,198)
    b+=R(bx,200,bw,30,LB)+T(cx,220,f'c{k+1}',13,700,NAVY)
b+=T(x+cw/2,256,'조각마다 코드북이 따로 있음',11.5,400,G)
# col2 diagram
x=xs[1]
b+=R(x+6,96,136,30,LB)+T(x+74,116,'인기도 보정',12.5,700,NAVY)
b+=R(x+158,96,136,30,LB)+T(x+226,116,'사용자 관심',12.5,700,NAVY)
b+=Dn(x+74,128,148)+Dn(x+226,128,148)
b+=R(x+40,150,220,32,'#fff',BD)+T(x+150,171,'Beam 후보 점수 조정',13,700,K)
b+=Dn(x+150,184,204,TS)
b+=R(x+40,206,220,30,TBG)+T(x+150,226,'Tail 경로 유지',13,700,TS)
# col3 diagram
x=xs[2];cl=33;sx=x+46
tg=[3,7,1,12,5,9];gn=[3,7,1,4,5,9]
for r,(nm,cs) in enumerate([('정답',tg),('생성',gn)]):
    y=96+r*40
    b+=T(x,y+20,nm,12.5,400,G,'start')
    for j,v in enumerate(cs):
        miss=r==1 and v!=tg[j]
        b+=R(sx+j*(cl+4),y,cl,30,TBG if miss else LB,'none',1,3)+T(sx+j*(cl+4)+cl/2,y+20,v,13,700,TS if miss else NAVY)
b+=Dn(sx+3*(cl+4)+cl/2,168,198,TS)
b+=R(x+40,200,240,30,TBG)+T(x+160,220,'1자리 차이 → 후보로 회수',12.5,700,TS)
b+=T(x+cw/2,256,'예시 SID는 설명용',11.5,400,G)
open('keyidea7.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(k7_400.woff2);font-weight:400}}@font-face{{font-family:N;src:url(k7_700.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>''')
open('k7chars.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
