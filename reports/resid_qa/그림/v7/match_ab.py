import re
K='#111111';G='#666666';L='#9db1c6';TS='#b4553b';TBG='#f6e3dc';NAVY='#2f4d6b';GR='#e6e6e6';AX='#333333'
def T(x,y,s,sz=15,w=400,c=K,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st=''):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{f}" {st}/>'
def Ln(x1,y1,x2,y2,c=AX,w=1,d=''):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}" {d}/>'
def page(name,W,H,b):
    open(name+'.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(m400.woff2);font-weight:400}}@font-face{{font-family:N;src:url(m700.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>''')
    return re.sub(r'<[^>]+>','',b)
# (a) example
tgt=[3,7,1,12,5,9]
rows=[('정답',tgt,None),('생성 1',[3,7,1,4,5,9],1),('생성 2',[3,2,1,12,8,9],2),('생성 3',[0,0,1,12,5,1],3)]
cw,ch=38,32;x0=72;y0=30;b=''
b+=T(x0+3*cw,y0-10,'SID (6자리)',12,400,G)+T(x0+6*cw+40,y0-10,'다른 자리',12,400,G)
for i,(nm,cs,d) in enumerate(rows):
    y=y0+i*(ch+8)+(8 if i>0 else 0)
    b+=T(x0-10,y+21,nm,13,700 if d is None else 400,NAVY if d is None else K,'end')
    for j,c in enumerate(cs):
        miss=d is not None and c!=tgt[j]
        b+=R(x0+j*cw,y,cw,ch,TBG if miss else '#ffffff',f'stroke="{AX}" stroke-width="1"')
        b+=T(x0+j*cw+cw/2,y+21,c,13,700 if (miss or d is None) else 400,TS if miss else (NAVY if d is None else K))
    if d is not None:
        b+=T(x0+6*cw+40,y+21,d,14,700 if d==1 else 400,K)
        if d==1:b+=T(x0+6*cw+62,y+21,'← 최소',12,700,K,'start')
    if i==0:b+=Ln(10,y+ch+8,x0+6*cw+110,y+ch+8,L,1)
b+=T(10,222,'· Target마다 beam SID 20개 중 최솟값을 기록',12,400,G,'start')
b+=T(10,242,'· 이 Target은 "1자리 다름"으로 집계',12,400,G,'start')
b+=T(10,262,'· 색칠한 칸 = 정답과 다른 자리',12,400,G,'start')
ca=page('match_a',420,272,b)
# (b) histogram
head=[793,70,62,222,459,306,7];tail=[164,85,136,314,585,385,13]
hp=[v/sum(head)*100 for v in head];tp=[v/sum(tail)*100 for v in tail]
b='';X0,Y0,PH,Wc,top=52,250,215,64,50
yv=lambda v:Y0-v/top*PH
for v in [0,10,20,30,40,50]:
    b+=Ln(X0-5,yv(v),X0,yv(v))+T(X0-9,yv(v)+4,v,11,400,G,'end')
    if v:b+=Ln(X0,yv(v),X0+Wc*7,yv(v),GR)
b+=Ln(X0,Y0-PH,X0,Y0)+Ln(X0,Y0,X0+Wc*7,Y0)
b+=f'<text x="16" y="{Y0-PH/2}" font-size="12" fill="{G}" text-anchor="middle" transform="rotate(-90 16 {Y0-PH/2})">Target 비율 (%)</text>'
bw=20
for k in range(7):
    cx=X0+k*Wc+Wc/2
    b+=R(cx-bw-1,yv(hp[k]),bw,hp[k]/top*PH,L)+R(cx+1,yv(tp[k]),bw,tp[k]/top*PH,TS)+T(cx,Y0+18,k,12,400,K)
b+=T(X0+Wc*3.5,Y0+38,'다른 자리 수 (6자리 중)',12,400,G)
tx=X0+Wc*4
b+=Ln(tx,Y0-PH,tx,Y0,K,1.2,'stroke-dasharray="5 4"')
b+=T(X0+Wc/2-bw/2-1,yv(hp[0])-6,f'{hp[0]:.2f}',11,700,NAVY)+T(X0+Wc/2+bw/2+1,yv(tp[0])-6,f'{tp[0]:.2f}',11,700,TS)
lx=tx+14;ly=Y0-PH+8
b+=R(lx,ly-9,11,11,L)+T(lx+16,ly+1,'Head',12,400,K,'start')+R(lx+62,ly-9,11,11,TS)+T(lx+78,ly+1,'Tail',12,400,K,'start')
b+=T(lx,ly+24,'0자리(완전 일치): Head 41.32% / Tail 9.75%',11.5,400,K,'start')
b+=T(lx,ly+42,'0~3자리 합계: Head 59.77% / Tail 41.56%',11.5,700,K,'start')
b+=T(tx-6,Y0-PH+12,'← 부분 매칭 허용 범위',11,400,G,'end')
b+=T(X0,Y0+62,'병렬 SID 6×16, 일반 Beam Search (B=20), Industrial',11,400,G,'start')
b+=T(X0,Y0+79,'0자리·0~3자리 누적: 논문 Fig. 1(b)/3(a) · 자리 수별 분포: ReSID 공개 코드 결과 파일',11,400,G,'start')
cb=page('match_b',580,340,b)
open('mchars.txt','w').write(''.join(sorted(set(ca+cb))))
