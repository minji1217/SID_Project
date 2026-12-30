import re
K='#111111';G='#666666';L='#9db1c6';TS='#b4553b';TBG='#f6e3dc';NAVY='#2f4d6b';GR='#e6e6e6';AX='#333333'
def T(x,y,s,sz=15,w=400,c=K,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st=''):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{f}" {st}/>'
def Ln(x1,y1,x2,y2,c=AX,w=1,d=''):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}" {d}/>'
head=[793,70,62,222,459,306,7];tail=[164,85,136,314,585,385,13]
hp=[v/sum(head)*100 for v in head];tp=[v/sum(tail)*100 for v in tail]
W,H=1000,500;b=''
# (a)
b+=T(20,30,'(a) 측정 예시',16,700,K,'start')
tgt=[3,7,1,12,5,9]
rows=[('정답',tgt,None),('생성 1',[3,7,1,4,5,9],1),('생성 2',[3,2,1,12,8,9],2),('생성 3',[0,0,1,12,5,1],3)]
cw,ch=38,34;x0=92;y0=70
b+=T(x0+3*cw,y0-12,'SID (6자리)',13,400,G)+T(x0+6*cw+46,y0-12,'다른 자리',13,400,G)
for i,(nm,cs,d) in enumerate(rows):
    y=y0+i*(ch+10)+(8 if i>0 else 0)
    b+=T(x0-12,y+22,nm,14,700 if d is None else 400,NAVY if d is None else K,'end')
    for j,c in enumerate(cs):
        miss=d is not None and c!=tgt[j]
        b+=R(x0+j*cw,y,cw,ch,TBG if miss else '#ffffff',f'stroke="{AX}" stroke-width="1"')
        b+=T(x0+j*cw+cw/2,y+22,c,14,700 if (miss or d is None) else 400,TS if miss else (NAVY if d is None else K))
    if d is not None:
        b+=T(x0+6*cw+46,y+22,d,15,700 if d==1 else 400,K)
        if d==1:b+=T(x0+6*cw+70,y+22,'← 최소',13,700,K,'start')
    if i==0:b+=Ln(x0-60,y+ch+9,x0+6*cw+110,y+ch+9,L,1)
b+=T(20,290,'· Target마다 beam SID 20개 중 최솟값을 기록',13,400,G,'start')
b+=T(20,312,'· 이 Target은 "1자리 다름"으로 집계',13,400,G,'start')
b+=T(20,334,'· 색칠한 칸 = 정답과 다른 자리',13,400,G,'start')
# (b)
bx=440
b+=T(bx,30,'(b) 정답과 가장 가까운 생성 SID의 다른 자리 수',16,700,K,'start')
X0,Y0,PH,Wc,top=bx+50,330,240,66,50
def yv(v):return Y0-v/top*PH
for v in [0,10,20,30,40,50]:
    b+=Ln(X0-5,yv(v),X0,yv(v),AX,1)+T(X0-9,yv(v)+5,v,12,400,G,'end')
    if v:b+=Ln(X0,yv(v),X0+Wc*7,yv(v),GR,1)
b+=Ln(X0,Y0-PH,X0,Y0,AX,1)+Ln(X0,Y0,X0+Wc*7,Y0,AX,1)
b+=f'<text x="{X0-36}" y="{Y0-PH/2}" font-size="12" fill="{G}" text-anchor="middle" transform="rotate(-90 {X0-36} {Y0-PH/2})">Target 비율 (%)</text>'
bw=20
for k in range(7):
    cx=X0+k*Wc+Wc/2
    b+=R(cx-bw-1,yv(hp[k]),bw,hp[k]/top*PH,L)+R(cx+1,yv(tp[k]),bw,tp[k]/top*PH,TS)
    b+=T(cx,Y0+20,k,13,400,K)
b+=T(X0+Wc*3.5,Y0+44,'다른 자리 수 (6자리 중)',13,400,G)
# threshold line
tx=X0+Wc*4
b+=Ln(tx,Y0-PH-6,tx,Y0,K,1.2,'stroke-dasharray="5 4"')
b+=T(tx-8,Y0-PH-10,'← 부분 매칭 허용 범위 (최대 3자리 차이)',13,700,K,'end')
b+=T(X0+Wc/2-bw/2-1,yv(hp[0])-6,f'{hp[0]:.2f}',12,700,NAVY)+T(X0+Wc/2+bw/2+1,yv(tp[0])-6,f'{tp[0]:.2f}',12,700,TS)
# legend
lx=X0+Wc*5.1;ly=Y0-PH+2
b+=R(lx,ly-10,12,12,L)+T(lx+18,ly+1,'head',13,400,K,'start')+R(lx+70,ly-10,12,12,TS)+T(lx+88,ly+1,'tail',13,400,K,'start')
# summary
b+=T(bx,Y0+80,'0자리(완전 일치):  head 41.32%  /  tail 9.75%',14,400,K,'start')
b+=T(bx,Y0+102,'0~3자리 합계:       head 59.77%  /  tail 41.56%',14,700,K,'start')
b+=T(bx,Y0+134,'병렬 SID 6×16, 일반 Beam Search (B=20), Industrial',12,400,G,'start')+T(bx,Y0+154,'0자리·0~3자리 누적: 논문 Fig. 1(b)/3(a)  ·  자리 수별 분포: ReSID 공개 코드 결과 파일',12,400,G,'start')
open('match_min_c.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(m400.woff2);font-weight:400}}@font-face{{font-family:N;src:url(m700.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>''')
open('chars3.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)+'0123456789%.사용자비율()'))))
