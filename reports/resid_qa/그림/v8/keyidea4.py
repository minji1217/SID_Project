import re
K='#1a1a1a';G='#6b6b6b';G2='#8a8a8a';LB='#edf1f5';NAVY='#2f4d6b';BD='#c9ced4'
def T(x,y,s,sz=13,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st,sw=1):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Ar(x1,y,x2,c='#9aa3ad'):return f'<line x1="{x1}" y1="{y}" x2="{x2-2}" y2="{y}" stroke="{c}" stroke-width="1.2"/><path d="M{x2-6},{y-4} L{x2},{y} L{x2-6},{y+4}" fill="none" stroke="{c}" stroke-width="1.2"/>'
W,H=1000,200;b=''
lx=6;px=112;pw=440;ix=590;iw=404;bh=48;y0=26;gap=12
b+=T(px+2,15,'관찰한 문제',11.5,400,G2)+T(ix+2,15,'아이디어',11.5,400,G2)
rows=[('SID 생성','순차 SID는 앞자리 편향이 뒷자리로 누적','병렬 SID','자리마다 독립적으로 양자화'),
      ('매칭','한 자리만 달라도 정답을 놓침','부분 매칭','최대 3자리 불일치까지 허용해 회수'),
      ('디코딩','복구 가능한 Tail 경로마저 Beam에서 조기 탈락','Beam Search 개선','유망한 Tail 경로를 끝까지 유지')]
for i,(st,pb,idn,idd) in enumerate(rows):
    y=y0+i*(bh+gap);cy=y+bh/2
    b+=T(lx,cy+5,f'{i+1}',13,700,NAVY)+T(lx+16,cy+5,st,13.5,700,K)
    b+=R(px,y,pw,bh,'#fff',BD)+T(px+16,cy+5,pb,13,400,K)
    b+=Ar(px+pw+10,cy,ix-10)
    b+=R(ix,y,iw,bh,LB,LB,0)
    b+=T(ix+16,cy-3,idn,13.5,700,NAVY)+T(ix+16,cy+14,idd,11.5,400,G)
open('keyidea4.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(k4_400.woff2);font-weight:400}}@font-face{{font-family:N;src:url(k4_700.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>''')
open('k4chars.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
