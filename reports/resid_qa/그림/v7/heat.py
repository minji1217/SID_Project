import re
K='#111111';G='#666666'
def T(x,y,s,sz=15,w=400,c=K,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def mix(t):
    a=(255,255,255);b=(0xb4,0x55,0x3b);return '#%02x%02x%02x'%tuple(round(a[i]+(b[i]-a[i])*t) for i in range(3))
D={'(a) 정답 경로 탈락률 (%)':{'Head':[0,39.7,50.4,54.7,57.5,58.7],'Tail':[0,62.5,76.8,84.1,89.2,90.2]},
   '(b) 부분 매칭으로도 복구 불가능한 Target 비율 (%)':{'Head':[0,8.6,25.6,34.8,38.8,40.2],'Tail':[0,9.8,35.4,50.4,56.5,58.4]}}
W,H=1000,196;b=''
for p,(title,dd) in enumerate(D.items()):
    ox=30+p*490;X0=ox+46;cw=68;ch=34;Y0=36
    b+=T(ox,22,title,14,700,K,'start')
    for r,(g,v) in enumerate(dd.items()):
        y=Y0+r*(ch+2)
        b+=T(X0-8,y+ch/2+5,g,13,400,'#4a6580' if g=='Head' else '#b4553b','end')
        for i,x in enumerate(v):
            t=x/100;b+=f'<rect x="{X0+i*(cw+2)}" y="{y}" width="{cw}" height="{ch}" fill="{mix(t)}" stroke="#d9d9d9" stroke-width="{1 if t==0 else 0}"/>'
            b+=T(X0+i*(cw+2)+cw/2,y+ch/2+5,f'{x:.1f}',13,700 if g=='Tail' else 400,'#fff' if t>0.6 else K)
    for i in range(6):b+=T(X0+i*(cw+2)+cw/2,Y0+2*(ch+2)+14,i+1,11,400,G)
    b+=T(X0+3*(cw+2),Y0+2*(ch+2)+30,'생성 단계 (자리)',11,400,G)
b+=T(500,168,'탈락률 = Beam에 남은 경로 중 해당 경로가 하나도 없는 Target 비율 · 복구 가능 경로 = 정답과 3자리 이내로 다른 실제 상품으로 이어지는 경로',10.5,400,G)
b+=T(500,186,'병렬 SID 6×16, 일반 Beam Search (B=20), Industrial · 논문 Fig. 4',10,400,G)
open('heat.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(h400.woff2);font-weight:400}}@font-face{{font-family:N;src:url(h700.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>''')
open('hchars.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
