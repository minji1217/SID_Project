import re
K='#111111';G='#666666';GR='#e6e6e6';AX='#333333';NAVY='#2f4d6b';SER='#b9c0c9'
def T(x,y,s,sz=15,w=400,c=K,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{f}"/>'
def Ln(x1,y1,x2,y2,c=AX,w=1):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>'
# tail metrics @200 (Industrial, beam 20, exact)
data={'(a) Tail Recall@200 (%)':{'3×256':(8.62,13.02),'6×16':(6.78,9.75)},
      '(b) Tail Effective Coverage@200 (%)':{'3×256':(7.45,10.54),'6×16':(4.70,9.16)}}
W,H=1000,250;b=''
for p,(title,dd) in enumerate(data.items()):
    ox=30+p*490;X0=ox+34;Y0=178;PH=120;top=15;pw=420
    b+=T(ox,24,title,14,700,K,'start')
    yv=lambda v:Y0-v/top*PH
    for v in [0,5,10,15]:
        b+=Ln(X0-5,yv(v),X0,yv(v))+T(X0-7,yv(v)+4,v,10,400,G,'end')
        if v:b+=Ln(X0,yv(v),X0+pw,yv(v),GR)
    b+=Ln(X0,Y0-PH,X0,Y0)+Ln(X0,Y0,X0+pw,Y0)
    bw=44
    for i,(cfg,(s,pv)) in enumerate(dd.items()):
        cx=X0+pw*(i*2+1)/4
        b+=R(cx-bw-3,yv(s),bw,s/top*PH,SER)+R(cx+3,yv(pv),bw,pv/top*PH,NAVY)
        b+=T(cx-bw/2-3,yv(s)-5,f'{s:.2f}',11,400,G)+T(cx+bw/2+3,yv(pv)-5,f'{pv:.2f}',12,700,NAVY)
        b+=T(cx,Y0+17,cfg,12,700,K)
    if p==0:
        lx=ox+250;ly=24
        b+=R(lx,ly-9,10,10,SER)+T(lx+15,ly+1,'순차 SID',12,400,K,'start')+R(lx+80,ly-9,10,10,NAVY)+T(lx+95,ly+1,'병렬 SID',12,400,K,'start')
b+=f'<text x="500" y="218" font-size="11" fill="{G}" text-anchor="middle">가능한 SID 수가 같은 조건(256<tspan dy="-5" font-size="8">3</tspan><tspan dy="5"> = 16</tspan><tspan dy="-5" font-size="8">6</tspan><tspan dy="5">)에서 비교 · 자리 수 × 자리당 코드 수</tspan></text>'
b+=T(500,238,'Industrial, 일반 Beam Search (B=20), Exact Matching · 논문 Fig. 2 (수치: ReSID 공개 코드 결과 파일)',10,400,G)
open('fig2_s.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(q400.woff2);font-weight:400}}@font-face{{font-family:N;src:url(q700.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>''')
open('chars4.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
