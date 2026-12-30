import re
K='#111111';G='#666666';L='#9db1c6';LB='#eef2f6';NAVY='#2f4d6b';AX='#333333'
def T(x,y,s,sz=13,w=400,c=K,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f='#fff',st=AX,sw=1):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Ln(x1,y1,x2,y2,c=AX,w=1):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>'
def Ar(x1,y,x2,c=AX):return Ln(x1,y,x2,y,c)+f'<path d="M{x2},{y} l-7,-4 l0,8 z" fill="{c}"/>'
W,H=1000,206;b=''
lx=14;px=118;pw=430;ix=598;iw=388;bh=46;y0=28;gap=14
b+=T(px+pw/2,18,'관찰한 문제',12,700,G)+T(ix+iw/2,18,'아이디어',12,700,G)
rows=[('1. SID 생성','순차 SID는 앞자리 편향이 뒷자리로 누적','병렬 SID','자리마다 독립적으로 양자화'),
      ('2. 매칭','한 자리만 달라도 정답을 놓침','부분 매칭','최대 3자리 불일치까지 허용해 회수'),
      ('3. 디코딩','복구 가능한 Tail 경로마저 Beam에서 조기 탈락','Beam Search 개선','유망한 Tail 경로를 끝까지 유지')]
for i,(st,pb,idn,idd) in enumerate(rows):
    y=y0+i*(bh+gap);cy=y+bh/2
    b+=T(lx,cy+5,st,13.5,700,K,'start')
    b+=R(px,y,pw,bh,'#fff',AX,1)+T(px+pw/2,cy+5,pb,13,400,K)
    b+=Ar(px+pw+8,cy,ix-8)
    b+=R(ix,y,iw,bh,LB,NAVY,1)+T(ix+iw/2,cy-3,idn,13.5,700,NAVY)+T(ix+iw/2,cy+15,idd,11,400,G)
open('keyidea3.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(k3_400.woff2);font-weight:400}}@font-face{{font-family:N;src:url(k3_700.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>''')
open('k3chars.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
