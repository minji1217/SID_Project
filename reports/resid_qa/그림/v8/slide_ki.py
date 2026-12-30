import re
K='#1a1a1a';G='#6b6b6b';G2='#8f8f8f';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#b9c2cc';AR='#7d8792';GB='#f1f1f1'
def T(x,y,s,sz=13,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=4):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Ln(x1,y1,x2,y2,c=K,w=1):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>'
def Dn(x,y1,y2,c=AR):return Ln(x,y1,x,y2-1,c,1.2)+f'<path d="M{x-4},{y2-6} L{x},{y2} L{x+4},{y2-6}" fill="none" stroke="{c}" stroke-width="1.2"/>'
def Rt(x1,x2,y,c='#a9b1ba',w=2.5):return Ln(x1,y,x2-2,y,c,w)+f'<path d="M{x2-9},{y-7} L{x2},{y} L{x2-9},{y+7}" fill="none" stroke="{c}" stroke-width="{w}"/>'
W,H=1280,720;b=''
b+=T(36,62,'Key Idea',34,700)
# top boxes
b+=R(36,96,470,112,GB,'none',1,12)
b+=T(62,132,'기존 연구',17,700)+T(62,162,'SID 생성·학습 단계에서만 Tail을 보정',15)+T(62,188,'→ 디코딩·매칭은 고려 X',15,400,G)
b+=Rt(520,566,152)
b+=R(580,96,664,112,'#eef2f7',NAVY,1.4,12)
b+=T(606,132,'제안',17,700,NAVY)+T(606,162,'세 단계 전체에서 Tail 아이템의 Reachability 고려하자',15)
b+=T(606,188,'→ ReSID',15,700,NAVY)+T(672,188,'(Rethinking Long-Tail Retrieval through item Reachability)',14,400,G)
# columns
cw=360;gap=62;xs=[36,36+cw+gap,36+2*(cw+gap)];y0=272
cols=[('①','SID 생성','Long Parallel SID','Obs 1 · 앞자리가 틀어지면 뒷자리도 틀어짐','기존 기법 채택',False,'각 자리를 독립적으로 양자화'),
      ('②','디코딩','Guided Beam Search','Obs 3 · Tail 경로가 초반에 잘림','새로 제안',True,'복구 가능한 경로를 더 많이 유지'),
      ('③','매칭','Partial SID Matching','Obs 2 · 한 자리만 달라도 정답 놓침','새로 제안',True,'일부 자리가 달라도 상품 검색')]
for i,(n,t,en,obs,tag,new,cap) in enumerate(cols):
    x=xs[i]
    b+=T(x,y0+16,obs,12.5,400,G2)
    b+=T(x,y0+48,f'{n} {t}',22,700)+T(x+122 if i==0 else x+100,y0+48,en,14,700,NAVY)
    tw=78 if new else 92
    b+=R(x+cw-tw,y0+31,tw,22,TBG if new else '#efefef','none',1,11)+T(x+cw-tw/2,y0+47,tag,11.5,700,TS if new else G,'middle')
    b+=T(x,y0+78,cap,15,400,G)
    if i<2:b+=Rt(x+cw+16,x+cw+gap-16,y0+190)
# col1 diagram
x=xs[0];bw=96;g=(cw-3*bw)/2;dy=y0+104
for k in range(3):
    bx=x+k*(bw+g);cx=bx+bw/2
    b+=R(bx,dy,bw,32,LB)+T(cx,dy+22,f'z{k+1}',14,700,NAVY,'middle')
    b+=Dn(cx,dy+34,dy+52)
    b+=R(bx,dy+54,bw,32,'#fff',BD)+T(cx,dy+76,f'Q{k+1}',14,700,K,'middle')
    b+=Dn(cx,dy+88,dy+106)
    b+=R(bx,dy+108,bw,32,LB)+T(cx,dy+130,f'c{k+1}',14,700,NAVY,'middle')
# col2
x=xs[1]
b+=R(x+10,dy,160,32,LB)+T(x+90,dy+22,'인기도 보정',14,700,NAVY,'middle')
b+=R(x+190,dy,160,32,LB)+T(x+270,dy+22,'사용자 관심',14,700,NAVY,'middle')
b+=Dn(x+90,dy+34,dy+52)+Dn(x+270,dy+34,dy+52)
b+=R(x+50,dy+54,260,34,'#fff',BD)+T(x+180,dy+77,'Beam 후보 점수 조정',14.5,700,K,'middle')
b+=Dn(x+180,dy+90,dy+106,TS)
b+=R(x+50,dy+108,260,32,TBG)+T(x+180,dy+130,'Tail 경로 보존',14.5,700,TS,'middle')
# col3
x=xs[2];cl=40;sx=x+58
tg=[3,7,1,12,5,9];gn=[3,7,1,4,5,9]
for r,(nm,cs) in enumerate([('정답',tg),('생성',gn)]):
    y=dy+r*44
    b+=T(x,y+22,nm,14,400,G)
    for j,v in enumerate(cs):
        miss=r==1 and v!=tg[j]
        b+=R(sx+j*(cl+5),y,cl,32,TBG if miss else LB,'none',1,3)+T(sx+j*(cl+5)+cl/2,y+22,v,14,700,TS if miss else NAVY,'middle')
mx=sx+3*(cl+5)+cl/2
b+=Dn(mx,dy+78,dy+106,TS)
b+=R(x+50,dy+108,270,32,TBG)+T(x+185,dy+130,'부분 일치로 후보 복구',14.5,700,TS,'middle')
# bottom
b+=R(36,600,1208,52,'#e6e6e6','none',1,6)
b+=T(640,633,'병렬 SID로 자리별 정보 살리고  →  Beam에서 Tail 안 잘리게  →  부분 매칭으로 회수',18,700,K,'middle')
open('slide_ki.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(s4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(s7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>''')
open('schars.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
