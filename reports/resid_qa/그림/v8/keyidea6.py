import re
K='#1a1a1a';G='#6b6b6b';G2='#8a8a8a';LB='#edf1f5';NAVY='#2f4d6b';BD='#c9ced4'
def T(x,y,s,sz=13,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st,sw=1):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Ar(x1,y,x2,c='#9aa3ad'):return f'<line x1="{x1}" y1="{y}" x2="{x2-2}" y2="{y}" stroke="{c}" stroke-width="1.2"/><path d="M{x2-6},{y-4} L{x2},{y} L{x2-6},{y+4}" fill="none" stroke="{c}" stroke-width="1.2"/>'
W,H=700,170;b=''
lx=6;px=100;pw=290;ix=428;iw=266;bh=40;y0=24;gap=10
b+=T(px+2,15,'문제',11.5,400,G2)+T(ix+2,15,'해결',11.5,400,G2)
rows=[('SID 생성','순차 SID는 앞자리 편향이 뒷자리로 이어짐','병렬 SID','자리마다 따로 양자화'),
      ('매칭','한 자리만 달라도 정답 놓침','부분 매칭','3자리까지 달라도 검색'),
      ('디코딩','살릴 수 있는 Tail 경로도 초반에 잘림','Beam Search 수정','Tail 경로가 안 잘리게')]
for i,(st,pb,idn,idd) in enumerate(rows):
    y=y0+i*(bh+gap);cy=y+bh/2
    b+=T(lx,cy+5,f'{i+1}',13,700,NAVY)+T(lx+16,cy+5,st,13.5,700,K)
    b+=R(px,y,pw,bh,'#fff',BD)+T(px+14,cy+5,pb,13,400,K)
    b+=Ar(px+pw+8,cy,ix-8)
    b+=R(ix,y,iw,bh,LB,LB,0)
    b+=T(ix+14,cy+5,idn,13.5,700,NAVY)+T(ix+14+len(idn)*0+{'병렬 SID':62,'부분 매칭':66,'Beam Search 수정':122}[idn],cy+5,idd,12,400,G)
open('keyidea6.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(k5_400.woff2);font-weight:400}}@font-face{{font-family:N;src:url(k5_700.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>''')
open('k6chars.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
