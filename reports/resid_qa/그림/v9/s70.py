import re
from pathlib import Path
K='#1a1a1a';G='#6b6b6b';NAVY='#2f4d6b';BD='#c9d0d8';AR='#8a939c';TS='#b4553b';TBG='#f6e6e0';SUB='#8ea6cf';BOX='#eef0f7';LN='#e9eef3';FT='#e3e7ee'
def T(x,y,s,sz=14,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=6):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.4"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
W,H=1280,720;b=''
b+=T(22,52,'Proposed Method:',34,700)+T(338,52,'Reachability-Aware Guided Beam Search',26,700)
b+=T(30,86,'3.2. User-Semantic Alignment',19,400,SUB)
b+=T(30,130,'Beam 각 단계에서 관련성 변화량만큼 점수 보정',21,700)
b+=f'<text x="30" y="158" font-size="15.5" fill="{G}">인기도 보정만으로는 탈락할 <tspan font-weight="700" fill="{TS}">Tail 가지</tspan>도 사용자와 맞으면 살아남음</text>'
y=180;bh=34;x=30;i=0
for t,w in [('① 사용자 벡터 qᵤ',160),('+',0),('② 아이템 벡터 tᵢ',160),('→',0),('③ prefix 관련성 Φ',170),('→',0),('④ Beam 점수 보정',160)]:
    if w==0:
        if t=='+':b+=T(x+13,y+bh/2+7,'+',20,700,AR,'middle');x+=26
        else:b+=Rt(x+6,x+34,y+bh/2);x+=40
        continue
    o=i==3
    b+=R(x,y,w,bh,NAVY if o else '#fff',NAVY if o else BD,1.2)+T(x+w/2,y+22,t,13.5,700,'#fff' if o else G,'middle');x+=w;i+=1
# body
X0,Y0,BW,BH=30,232,1112,444
b+=R(X0,Y0,BW,BH,BOX,rx=14)
b+=T(X0+24,Y0+34,'④ Beam 점수 보정',17,700,NAVY)+T(X0+180,Y0+34,'자리마다 반복 · Φ는 표에서 꺼내 쓰기만 함',13,400,G)
# formula
fy=Y0+56;fh=52;fx=X0+24
parts=[('새 점수',None,96,'#fff',K),('=',0,0,0,0),('이전 점수',None,110,'#fff',K),('+',0,0,0,0),('log P̃','GR 확률 · 인기도 보정 (3.1)',200,'#fff',K),('+',0,0,0,0),('0.4 × (Φ(자식) − Φ(부모))','관련성 가점 (3.2)',250,TBG,TS),('→',0,0,0,0),('상위 B개만 남김',None,150,LN,NAVY)]
for t,s,w,f,c in parts:
    if w==0:
        if t=='→':b+=Rt(fx+6,fx+34,fy+fh/2);fx+=40
        else:b+=T(fx+14,fy+fh/2+7,t,19,700,AR,'middle');fx+=28
        continue
    b+=R(fx,fy,w,fh,f)
    if s:b+=T(fx+w/2,fy+23,t,14,700,c,'middle')+T(fx+w/2,fy+42,s,11.5,400,G,'middle')
    else:b+=T(fx+w/2,fy+32,t,14,700,c,'middle')
    fx+=w
# tables
def table(x,y,title,sub,cols,rows,hl):
    s=T(x,y,title,15,700)+T(x,y+20,sub,12,400,G)
    hy=y+46;cx=x
    for name,w,a in cols:
        tx=cx+10 if a=='start' else cx+w-10
        s+=T(tx,hy,name,11.5,700,G,a);cx+=w
    tw=sum(c[1] for c in cols)
    for r,row in enumerate(rows):
        ry=hy+10+r*34;h=hl[r]
        s+=R(x,ry,tw,28,TBG if h=='on' else '#fff',rx=5)
        cx=x
        for j,(v,(name,w,a)) in enumerate(zip(row,cols)):
            tx=cx+10 if a=='start' else cx+w-10
            bold=700 if j in(0,len(row)-1) or (j==len(row)-2) else 400
            col=TS if h=='on' and j in(0,len(row)-2,len(row)-1) else (G if h=='off' and j==len(row)-1 else K)
            s+=T(tx,ry+19,v,12.5,bold,col,a);cx+=w
    return s,hy+10+len(rows)*34
cols1=[('후보',56,'start'),('log P̃',72,'end'),('Φ 변화량',140,'end'),('가점',64,'end'),('합계',70,'end'),('결과',66,'end')]
rows1=[('0','−0.84','2.80 − 6.35 = −3.55','−1.42','−2.26','2위'),('1','−1.09','3.19 − 6.35 = −3.16','−1.26','−2.35','탈락'),('2','−1.47','7.31 − 6.35 = +0.96','+0.38','−1.09','1위')]
tx1=X0+24;ty=Y0+150
s,end1=table(tx1,ty,'STEP1. c1 고르기','이전 점수 0 · 부모 = 시작',cols1,rows1,['','off','on'])
b+=s
ny=end1+22
b+=R(tx1,ny,468,74,'#fff',rx=8)
b+=T(tx1+14,ny+26,'가점 없으면',12.5,700,G)+T(tx1+104,ny+26,'0, 1 남음 → 2 탈락 (닙·잉크·잉크병 도달 불가)',12.5,400,K)
b+=T(tx1+14,ny+54,'가점 있으면',12.5,700,TS)+T(tx1+104,ny+54,'2, 0 남음 → 2 아래로 계속 탐색',12.5,700,TS)
b+=Rt(tx1+488,tx1+522,ty+110)
cols2=[('후보',56,'start'),('이전',64,'end'),('log P̃',68,'end'),('Φ 변화량',140,'end'),('가점',62,'end'),('합계',70,'end'),('결과',62,'end')]
rows2=[('2-2','−1.09','−0.80','7.56 − 7.31 = +0.25','+0.10','−1.79','1위'),('2-1','−1.09','−0.60','6.43 − 7.31 = −0.88','−0.35','−2.04','2위'),('0-1','−2.26','−0.40','3.01 − 2.80 = +0.21','+0.08','−2.58','탈락'),('0-2','−2.26','−1.20','2.14 − 2.80 = −0.66','−0.26','−3.72','탈락')]
tx2=tx1+540
s,end2=table(tx2,ty,'STEP2. c2 고르기','남은 0, 2 아래 후보 · 부모 = 0 또는 2',cols2,rows2,['on','on','off','off'])
b+=s
b+=T(tx2,end2+26,'c3도 같은 방식 → 마지막에 남은 B개 SID = 추천 결과',13,700,NAVY)
b+=T(X0+24,Y0+BH-18,'숫자는 설명용 · B = 2로 줄인 예시 · Φ는 앞 장 표의 값',11.5,400,G)
Path('s70.html').write_text(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(p4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(p7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
Path('chars30.txt').write_text(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
