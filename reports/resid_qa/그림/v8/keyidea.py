import re
K='#111111';G='#666666';L='#9db1c6';LB='#eef2f6';TS='#b4553b';TBG='#f8e9e4';NAVY='#2f4d6b';AX='#333333'
def T(x,y,s,sz=14,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f='#fff',st=AX,sw=1):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Ln(x1,y1,x2,y2,c=AX,w=1):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>'
W,H=1000,214;b=''
c0,c1,c2,c3=10,150,560,598   # col starts: stage | problem | arrow | idea
xe=990;hy=10;hh=32;rh=56
b+=R(c0,hy,xe-c0,hh,LB,LB,0)
b+=T(c1+12,hy+21,'관찰한 문제',13,700,NAVY)+T(c3+12,hy+21,'아이디어',13,700,NAVY)
b+=Ln(c0,hy,xe,hy,AX,1.2)+Ln(c0,hy+hh,xe,hy+hh,AX,1)
rows=[('1. SID 생성','순차 SID는 앞자리 편향이 뒷자리로 누적','병렬 SID','자리마다 독립적으로 양자화'),
      ('2. 매칭','한 자리만 달라도 정답을 놓침','부분 매칭','최대 3자리 불일치까지 허용해 회수'),
      ('3. 디코딩','복구 가능한 Tail 경로마저 Beam에서 조기 탈락','Beam Search 개선','유망한 Tail 경로를 끝까지 유지')]
for i,(st,pb,idn,idd) in enumerate(rows):
    y=hy+hh+i*rh
    b+=T(c0+12,y+rh/2+5,st,14,700,K)
    b+=T(c1+12,y+rh/2+5,pb,13.5,400,K)
    ax=c2+8;ay=y+rh/2
    b+=Ln(ax,ay,ax+22,ay,G,1.2)+f'<path d="M{ax+26},{ay} l-7,-4 l0,8 z" fill="{G}"/>'
    b+=T(c3+12,y+rh/2-3,idn,14,700,TS)+T(c3+12,y+rh/2+15,idd,12.5,400,G)
    b+=Ln(c0,y+rh,xe,y+rh,'#cccccc' if i<2 else AX,1 if i<2 else 1.2)
open('keyidea.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(k400.woff2);font-weight:400}}@font-face{{font-family:N;src:url(k700.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>''')
open('kchars.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
