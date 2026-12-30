import re
K='#1a1a1a';G='#6b6b6b';G2='#8f8f8f';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#b9c2cc';AR='#7d8792'
PC=['#dbe8f0','#f3ead2','#f2dcdc','#dfe3e8','#e7e0f0','#dcebd9']  # piece colors (soft, like Fig.5)
def T(x,y,s,sz=12,w=400,c=K,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=4):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Ln(x1,y1,x2,y2,c=AR,w=1.2,d=''):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}" {d}/>'
def Rt(x1,x2,y,c=AR):return Ln(x1,y,x2-1,y,c)+f'<path d="M{x2-6},{y-4} L{x2},{y} L{x2-6},{y+4}" fill="none" stroke="{c}" stroke-width="1.2"/>'
def Dn(x,y1,y2,c=AR):return Ln(x,y1,x,y2-1,c)+f'<path d="M{x-4},{y2-6} L{x},{y2} L{x+4},{y2-6}" fill="none" stroke="{c}" stroke-width="1.2"/>'
def Badge(x,y,n):return f'<circle cx="{x}" cy="{y}" r="9" fill="{NAVY}"/>'+T(x,y+4,n,11,700,'#fff')
W,H=1000,420;b=''
# ---------- Part A: tokenizer ----------
b+=T(10,20,'A. SID 만들기 (토크나이저 학습, 상품마다 1번씩)',14,700,K,'start')
y=50
b+=Badge(22,y+26,'1')+R(38,y,120,52,LB)+T(98,y+22,'텍스트 임베딩 x',12,700,NAVY)+T(98,y+40,'2560차원',11,400,G)
b+=Rt(162,186,y+26)
b+=Badge(200,y+26,'2')+f'<path d="M216,{y} L316,{y+10} L316,{y+42} L216,{y+52} Z" fill="#dff0f2"/>'+T(266,y+24,'MLP 인코더',12,700,K)+T(266,y+40,'(같이 학습)',10.5,400,G)
b+=Rt(320,344,y+26)
b+=Badge(358,y+26,'3')
px=374;pw=46
for k in range(6):b+=R(px+k*(pw+2),y+10,pw,32,PC[k],'none',1,3)+T(px+k*(pw+2)+pw/2,y+31,f'조각{k+1}',10.5,700,K)
b+=T(px+3*(pw+2),y+2,'z (96차원) → 16차원씩 6조각',11,400,G)
b+=Rt(px+6*(pw+2)+6,px+6*(pw+2)+30,y+26)
qx=px+6*(pw+2)+44
b+=Badge(qx-14+0,y+26,'4')
# codebook inset
cx0=qx+6;b+=R(cx0,y-4,214,98,'#fff',BD)
b+=T(cx0+107,y+12,'조각 1의 코드북 (대표 벡터 16개)',10.5,700,K)
import math
pts=[(20,30),(45,22),(70,40),(100,28),(130,45),(160,25),(185,38),(30,60),(60,70),(95,62),(120,72),(150,66),(180,70),(110,50),(80,52),(170,52)]
for i,(a,c) in enumerate(pts):
    sel=i==2
    b+=f'<circle cx="{cx0+a}" cy="{y+c}" r="{4.5 if sel else 3.2}" fill="{TS if sel else "#aab4bf"}"/>'
star=(cx0+78,y+48)
b+=f'<path d="M{star[0]},{star[1]-6} L{star[0]+5},{star[1]+4} L{star[0]-5},{star[1]+4} Z" fill="{NAVY}"/>'+T(cx0+70,y+33,'2',10.5,700,TS)
b+=Ln(star[0],star[1],cx0+70,y+40,TS,1.2,'stroke-dasharray="3 2"')
b+=T(cx0+107,y+90,'▲ 조각 1 값 → 가장 가까운 2번 = 코드 2',10.5,400,G)
# codes row
y2=y+118
b+=T(10,y2+20,'결과 SID',12,700,K,'start')
codes=[2,5,1,9,4,7]
for k in range(6):b+=R(px+k*(pw+2),y2,pw,30,PC[k],'none',1,3)+T(px+k*(pw+2)+pw/2,y2+20,codes[k],13,700,K)
for k in range(6):
    cxk=px+k*(pw+2)+pw/2
    b+=Dn(cxk,y+44,y+64,'#c3cad2')+R(cxk-17,y+65,34,22,'#fff',BD,1,3)+T(cxk,y+80,f'Q{k+1}',10.5,700,K)+Dn(cxk,y+88,y2-2,'#c3cad2')
b+=T(px+6*(pw+2)+12,y2+20,'자리마다 자기 조각만 보고 정함 → 앞자리 결과와 무관',11.5,700,NAVY,'start')
# training loss line
y3=y2+46
b+=Badge(22,y3+14,'5')+T(38,y3+19,'고른 대표 벡터를 이어 붙여 ẑ → 디코더로 x를 다시 만들어 봄 → 재구성 손실 + 커밋 손실로 인코더·코드북 학습',11.5,400,K,'start')
# ---------- Part B: GR ----------
yb=y3+50
b+=Ln(10,yb-14,990,yb-14,'#dddddd',1)
b+=T(10,yb+8,'B. 추천 모델 학습 (사용자 클릭 데이터)',14,700,K,'start')
yy=yb+28
b+=Badge(22,yy+24,'6')+R(38,yy,170,48,LB)+T(123,yy+20,'사용자 이력 Hᵤ',12,700,NAVY)+T(123,yy+37,'최근 10개 상품의 SID',11,400,G)
b+=Rt(212,236,yy+24)
b+=R(240,yy,140,48,'#fff',BD)+T(310,yy+29,'Transformer',13,700,K)
b+=Rt(384,408,yy+24)
gx=412
seq=[2,5,1,9,4,7]
for k in range(6):
    b+=R(gx+k*58,yy+9,40,30,PC[k],'none',1,3)+T(gx+k*58+20,yy+29,seq[k],13,700,K)
    if k<5:b+=Rt(gx+k*58+42,gx+k*58+56,yy+24,'#c3cad2')
b+=T(gx,yy+66,'P(다음 자리 | 사용자 이력, 앞자리들) → 한 자리씩 생성, 정답 SID를 따라 하도록 교차 엔트로피 학습',11.5,400,K,'start')
b+=R(gx-4,yy+78,574,26,TBG,'none',1,3)+T(gx+6,yy+96,'주의: SID는 병렬로 만들어도, 생성은 여전히 앞자리를 보고 한 자리씩 (순차)',11.5,700,TS,'start')
open('s41.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(a4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(a7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>''')
open('chars.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
