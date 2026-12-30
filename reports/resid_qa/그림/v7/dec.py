import re
K='#111111';G='#666666';GR='#e6e6e6';AX='#333333';HEAD='#8fa6be';TAIL='#b4553b'
def T(x,y,s,sz=15,w=400,c=K,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def Ln(x1,y1,x2,y2,c=AX,w=1,d=''):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}" {d}/>'
D={'(a) 정답 경로가 Beam에 남아 있는 비율 (%)':
     {'Head':[100,60.3,49.6,45.3,42.5,41.3],'Tail':[100,37.5,23.2,15.9,10.8,9.75]},
   '(b) 복구 가능 경로(3자리 이내)가 남아 있는 비율 (%)':
     {'Head':[100,91.4,74.4,65.2,61.2,59.8],'Tail':[100,90.2,64.6,49.6,43.5,41.6]}}
LAB={0:{'Tail':[1,3,5],'Head':[1,3,5]},1:{'Tail':[3,5],'Head':[3,5]}}
W,H=1000,264;b=''
for p,(title,dd) in enumerate(D.items()):
    ox=30+p*490;X0=ox+34;Y0=192;PH=150;pw=410
    b+=T(ox,22,title,14,700,K,'start')
    yv=lambda v:Y0-v/100*PH; xv=lambda i:X0+18+i*(pw-36)/5
    for v in [0,25,50,75,100]:
        b+=Ln(X0-5,yv(v),X0,yv(v))+T(X0-7,yv(v)+4,v,10,400,G,'end')
        if v:b+=Ln(X0,yv(v),X0+pw,yv(v),GR)
    b+=Ln(X0,Y0-PH,X0,Y0)+Ln(X0,Y0,X0+pw,Y0)
    for i in range(6):b+=Ln(xv(i),Y0,xv(i),Y0+4)+T(xv(i),Y0+17,i+1,11,400,K)
    b+=T(X0+pw,Y0+17,'',1)
    for g,c in (('Head',HEAD),('Tail',TAIL)):
        v=dd[g];pts=' '.join(f'{xv(i):.1f},{yv(x):.1f}' for i,x in enumerate(v))
        b+=f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2"/>'
        for i,x in enumerate(v):b+=f'<circle cx="{xv(i):.1f}" cy="{yv(x):.1f}" r="3.5" fill="{c}" stroke="#fff" stroke-width="1.5"/>'
        for i in LAB[p][g]:
            dy=-8 if (g=='Head' or (p==0 and i==5)) else 15
            b+=T(xv(i),yv(v[i])+dy,f'{v[i]:g}',11,700 if g=='Tail' else 400,TAIL if g=='Tail' else G)
    if p==0:
        lx=ox+300;ly=48
        b+=Ln(lx,ly,lx+18,ly,HEAD,2)+T(lx+23,ly+4,'Head',12,400,K,'start')+Ln(lx+68,ly,lx+86,ly,TAIL,2)+T(lx+91,ly+4,'Tail',12,400,K,'start')
b+=T(500,232,'가로축: SID 생성 단계(몇 번째 자리까지 생성했는가) · 1단계는 코드 16개가 모두 Beam(20개)에 들어가 항상 100%',11,400,G)
b+=T(500,251,'병렬 SID 6×16, 일반 Beam Search (B=20), Industrial · 논문 Fig. 4 (단계별 수치: ReSID 공개 코드 결과 파일)',10,400,G)
open('dec.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(d400.woff2);font-weight:400}}@font-face{{font-family:N;src:url(d700.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>''')
open('chars.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
