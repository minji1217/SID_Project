import re
K='#111111';G='#6b6b6b';G2='#9a9a9a';NAVY='#2f4d6b';LINE='#d6d6d6'
def T(x,y,s,sz=14,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def Ln(x1,y1,x2,y2,c=K,w=1):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>'
W,H=1000,206;b=''
cols=[('01','SID 생성',['순차 SID는 앞자리 편향이','뒷자리로 누적'],'병렬 SID','자리마다 독립적으로 양자화'),
      ('02','매칭',['한 자리만 달라도','정답을 놓침'],'부분 매칭','최대 3자리 불일치까지 허용'),
      ('03','디코딩',['복구 가능한 Tail 경로마저','Beam에서 조기 탈락'],'Beam Search 개선','유망한 Tail 경로를 끝까지 유지')]
cw=300;gap=40;x0=10
for i,(n,st,pb,idn,idd) in enumerate(cols):
    x=x0+i*(cw+gap)
    b+=Ln(x,12,x+cw,12,NAVY,2)
    b+=T(x,40,n,13,700,NAVY)+T(x+28,40,st,13,700,K)
    b+=T(x,66,'문제',11,400,G2)
    b+=T(x,88,pb[0],14,400,G)+T(x,108,pb[1],14,400,G)
    b+=Ln(x,126,x+cw,126,LINE,1)
    b+=T(x,150,'아이디어',11,400,G2)
    b+=T(x,174,idn,17,700,NAVY)+T(x,194,idd,13,400,K)
open('keyidea2.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(k2_400.woff2);font-weight:400}}@font-face{{font-family:N;src:url(k2_700.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>''')
open('k2chars.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
