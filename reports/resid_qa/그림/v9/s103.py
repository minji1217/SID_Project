import re
from pathlib import Path
K='#1a1a1a';G='#6b6b6b';NAVY='#2f4d6b';AR='#8a939c';TS='#b4553b';TBG='#f6e6e0';BOX='#eef0f7';LN='#e9eef3'
def T(x,y,s,sz=14,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,rx=6):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}"/>'
def Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.4"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
W,H=1030,448;b=R(0,0,W,H,BOX,14)
b+=T(24,34,'Beam Score 계산',17,700,NAVY)+T(182,34,'자리마다 반복 · Φ는 3.2에서 만든 표에서 꺼내 쓰기만 함',13,400,G)
# formula
fy=54;fh=52;fx=24
parts=[('다음 경로 점수','S(p‖v)',112,'#fff',K),('=',0),('지금 경로 점수','S(p) · 지금까지 누적',126,'#fff',K),('+',0),('log softmax(logit − 0.5 · log π)','= log P̃ · 인기도 보정 (3.1)',250,'#fff',K),('+',0),('0.4 × (Φ(다음 경로) − Φ(지금 경로))','관심 점수 반영 (3.2)',256,TBG,TS),('→',0),('상위 B개 유지',None,110,'#fff',NAVY)]
for p in parts:
    if p[1]==0:
        if p[0]=='→':b+=Rt(fx+8,fx+36,fy+fh/2);fx+=44
        else:b+=T(fx+14,fy+fh/2+7,p[0],19,700,AR,'middle');fx+=28
        continue
    t,s,w,f,c=p
    b+=R(fx,fy,w,fh,f)
    b+=(T(fx+w/2,fy+23,t,14,700,c,'middle')+T(fx+w/2,fy+42,s,11.5,400,G,'middle')) if s else T(fx+w/2,fy+32,t,14,700,c,'middle')
    fx+=w
def table(x,y,title,sub,cols,rows,hl):
    s=T(x,y,title,16,700)+T(x,y+22,sub,12.5,400,G)
    hy=y+50;cx=x
    for name,w,a in cols:
        s+=T(cx+10 if a=='start' else cx+w-10,hy,name,11.5,700,G,a);cx+=w
    tw=sum(c[1] for c in cols);n=len(cols)
    for r,row in enumerate(rows):
        ry=hy+10+r*36;h=hl[r]
        s+=R(x,ry,tw,30,TBG if h=='on' else '#fff',5);cx=x
        for j,(v,(name,w,a)) in enumerate(zip(row,cols)):
            bold=700 if j in(0,n-2,n-1) else 400
            col=TS if h=='on' and j in(0,n-2,n-1) else (G if h=='off' and j==n-1 else K)
            s+=T(cx+10 if a=='start' else cx+w-10,ry+20,v,12.5,bold,col,a);cx+=w
    return s,hy+10+len(rows)*36
ty=148
cols1=[('후보',50,'start'),('log P̃',68,'end'),('Φ 변화량',136,'end'),('× 0.4',60,'end'),('합계',66,'end'),('결과',60,'end')]
rows1=[('0','−0.84','2.80 − 6.35 = −3.55','−1.42','−2.26','2위'),('1','−1.09','3.19 − 6.35 = −3.16','−1.26','−2.35','탈락'),('2','−1.47','7.31 − 6.35 = +0.96','+0.38','−1.09','1위')]
x1=24;s,e1=table(x1,ty,'STEP1. c1 고르기','지금 경로 = 시작 · B = 2 (상위 2개 남김)',cols1,rows1,['','off','on']);b+=s
tw1=sum(c[1] for c in cols1)
by=e1+16;bh=H-24-by
b+=R(x1,by,tw1,bh,'#fff',8)
b+=T(x1+14,by+28,'관심 점수 없으면',12.5,700,G)+T(x1+128,by+28,'0, 1 남음 → 2 탈락',12.5,400,K)
b+=T(x1+128,by+48,'닙 · 잉크 · 잉크병에 도달 불가',12,400,G)
b+=T(x1+14,by+74,'관심 점수 있으면',12.5,700,TS)+T(x1+128,by+74,'2, 0 남음 → 2에서 계속 이어감',12.5,700,TS)
b+=Rt(x1+tw1+12,x1+tw1+44,ty+112)
cols2=[('후보',50,'start'),('지금 점수',60,'end'),('log P̃',64,'end'),('Φ 변화량',136,'end'),('× 0.4',58,'end'),('합계',64,'end'),('결과',54,'end')]
rows2=[('2-2','−1.09','−0.80','7.56 − 7.31 = +0.25','+0.10','−1.79','1위'),('2-1','−1.09','−0.60','6.43 − 7.31 = −0.88','−0.35','−2.04','2위'),('0-1','−2.26','−0.40','3.01 − 2.80 = +0.21','+0.08','−2.58','탈락'),('0-2','−2.26','−1.20','2.14 − 2.80 = −0.66','−0.26','−3.72','탈락')]
tw2=sum(c[1] for c in cols2);x2=W-24-tw2
s,e2=table(x2,ty,'STEP2. c2 고르기','남은 0, 2에서 이어지는 경로만 후보 · 실제 아이템이 있는 경로만 (2-0은 없음)',cols2,rows2,['on','on','off','off']);b+=s
b+=T(x2,e2+30,'c3도 같은 방식 → 마지막에 남은 B개 SID로 부분 매칭 (4.3)',13,700,NAVY)
b+=T(x2,e2+54,'탈락한 경로(1, 0-1, 0-2)는 더 이상 늘리지 않음',12.5,400,G)
Path('s103.html').write_text(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(p84.woff2);font-weight:400}}@font-face{{font-family:N;src:url(p87.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">{b}</svg></body></html>')
Path('chars50.txt').write_text(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
print(e1,e2,by,bh)
