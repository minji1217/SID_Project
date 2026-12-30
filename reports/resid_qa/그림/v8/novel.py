import re
K='#111111';G='#666666';L='#9db1c6';LB='#eef2f6';TS='#b4553b';TBG='#f8e9e4';NAVY='#2f4d6b';AX='#333333'
def T(x,y,s,sz=13,w=400,c=K,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f='#fff',st=AX,sw=1):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Ln(x1,y1,x2,y2,c=AX,w=1):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>'
def Ar(x1,y,x2,c=AX):return Ln(x1,y,x2,y,c)+f'<path d="M{x2},{y} l-7,-4 l0,8 z" fill="{c}"/>'
W,H=1000,214;b=''
cols=[('SID 생성',222),('디코딩',418),('매칭',614),('결과',850)];bw=170;bh=46
for nm,cx in cols:b+=T(cx,20,nm,12,700,G)
rows=[('기존 Tail 연구','(CRAB, Ghost)',[('SID·학습 방식 수정','(Tail 코드 분할 등)','e'),('일반 Beam Search','추론은 그대로','k'),('Exact Matching','추론은 그대로','k')],
        ['Beam에서 Tail 탈락','전체 성능 하락 가능 (Ghost)'],G),
      ('ReSID','',[('병렬 SID','기존 기법 채택 [7, 10]','a'),('인기도 보정 + 사용자 관심','Tail 경로를 Beam에 남김','n'),('부분 매칭 (r = 3)','틀린 SID에서 정답 회수','n')],
        ['Tail이 후보 목록에 도달','전체 성능 유지 (논문 주장)'],NAVY)]
for i,(nm,sub,boxes,res,c) in enumerate(rows):
    y=32+i*66
    b+=T(14,y+bh/2+(0 if sub else 5),nm,13,700,c,'start')
    if sub:b+=T(14,y+bh/2+16,sub,10.5,400,G,'start')
    for j,(t1,t2,kind) in enumerate(boxes):
        cx=cols[j][1];x=cx-bw/2
        if kind=='n':b+=R(x,y,bw,bh,TBG,TS,1.6)
        elif kind=='a':b+=R(x,y,bw,bh,LB,L,1)
        elif kind=='k':b+=R(x,y,bw,bh,'#f4f4f4','#c8c8c8',1)
        else:b+=R(x,y,bw,bh,'#fff',AX,1)
        tc=TS if kind=='n' else (G if kind=='k' else K)
        b+=T(cx,y+20,t1,12.5,700,tc)+T(cx,y+37,t2,10.5,400,G)
        if j<2:b+=Ar(x+bw,y+bh/2,cols[j+1][1]-bw/2)
    b+=Ar(cols[2][1]+bw/2,y+bh/2,cols[3][1]-118)
    b+=T(cols[3][1]-112,y+19,res[0],12,700,TS if i else K,'start')+T(cols[3][1]-112,y+36,res[1],10.5,400,G,'start')
# legend
ly=176
b+=R(137,ly-10,14,12,TBG,TS,1.6)+T(157,ly+1,'ReSID가 새로 바꾼 부분',11,400,K,'start')
b+=R(320,ly-10,14,12,LB,L,1)+T(340,ly+1,'기존 기법 채택',11,400,K,'start')
b+=R(440,ly-10,14,12,'#f4f4f4','#c8c8c8',1)+T(460,ly+1,'바꾸지 않음',11,400,K,'start')
b+=T(500,202,'핵심: 학습이 아니라 추론(디코딩·매칭)을 바꿔, 정답을 정확히 못 맞혀도 Tail을 끝까지 살려 회수 (Reachability)',12,700,NAVY)
open('novel.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(n400.woff2);font-weight:400}}@font-face{{font-family:N;src:url(n700.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>''')
open('nchars.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
