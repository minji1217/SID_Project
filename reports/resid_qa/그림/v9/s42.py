import re
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';LN='#9db1c6';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';AR='#8a939c';GR='#bfc5cc'
def T(x,y,s,sz=12,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=5,d=''):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}" {d}/>'
def L(x1,y1,x2,y2,c=AR,w=1.2,d=''):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}" {d}/>'
allt=''
def page(name,W,H,b):
    global allt;allt+=b
    open(name+'.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(b4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(b7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
# ---------- Fig 1: early pruning ----------
b=T(14,22,'Beam이 작으면 Tail prefix가 초기에 잘린다 (B = 2, 설명용 예시)',14,700)
b+=T(14,42,'사용자 이력: 만년필, 잉크 → 정답: 만년필 잉크 카트리지 (Tail, SID = C-7-…)',11.5,400,G)
rx=60;ry=154
b+=R(rx-40,ry-14,80,28,LB)+T(rx,ry+5,'시작',12,700,NAVY,'middle')
nodes=[('A','볼펜류','Head',0.50,True),('B','노트류','Head',0.30,True),('C','만년필 용품','Tail',0.10,False),('D','측정 공구','Tail',0.10,False)]
nx=260
for k,(c,n,g,p,keep) in enumerate(nodes):
    y=82+k*48
    col=NAVY if keep else GR
    b+=L(rx+40,ry,nx-2,y+16,LN if keep else GR,1.2,'' if keep else 'stroke-dasharray="4 3"')
    b+=R(nx,y,170,32,LB if keep else '#f4f5f6',NAVY if keep else GR,1.2 if keep else 1,5,'' if keep else 'stroke-dasharray="4 3"')
    b+=T(nx+10,y+21,f'{c} · {n}',12,700,NAVY if keep else '#9aa1a8')
    b+=T(nx+160,y+21,f'P = {p:.2f}',11,400,G if keep else '#9aa1a8','end')
b+=T(nx,72,'1단계 후보',11,700,G)
b+=R(nx-6,77,182,90,'none',NAVY,1.4,7)+T(nx+184,126,'← Beam 통과',10.5,700,NAVY)+T(nx+184,141,'(상위 2개)',10.5,400,NAVY)
# children of C
cx=520;cy=178
b+=L(nx+170,194,cx-2,cy+40,GR,1.2,'stroke-dasharray="4 3"')
b+=R(cx,cy,300,84,'#f4f5f6',GR,1,6,'stroke-dasharray="4 3"')
b+=T(cx+12,cy+20,'C 아래 상품들 (2단계 이후)',11.5,700,'#9aa1a8')
ch=['C-1','C-2','C-7','C-9','…']
for k,s in enumerate(ch):
    t=s=='C-7'
    b+=R(cx+12+k*56,cy+32,48,26,TBG if t else '#fff',TS if t else GR,1.2 if t else 1,4)+T(cx+36+k*56,cy+50,s,11.5,700,TS if t else '#9aa1a8','middle')
b+=T(cx+12+2*56+24,cy+76,'정답',10.5,700,TS,'middle')
b+=R(cx,cy-104,300,90,'#fff',BD,1,6)
b+=T(cx+12,cy-82,'의미',12,700,K)
b+=T(cx+12,cy-62,'· 1단계에서 C가 잘리면',11.5,400,K)
b+=T(cx+12,cy-44,'  C로 시작하는 상품은 다음 단계에서 아예 안 봄'.replace(' ','&#160;',2),11.5,400,K)
b+=T(cx+12,cy-26,'· 정답이 C 아래 있으면 끝까지 도달 불가',11.5,700,TS)
b+=R(14,272,806,30,'#f3f4f5','none',1,5)
b+=T(26,292,'Tail은 학습 데이터에 적게 나옴 → 1단계 확률부터 낮음 → Beam 20칸이 Head prefix로 먼저 참 (Fig. 4: Tail 62.5%가 2단계에서 이미 탈락)',11.5,400,K)
page('s42a',834,314,b)
# ---------- Fig 2: three scores ----------
b=T(14,22,'같은 1단계 후보를 세 가지 점수로 비교 (B = 2, 설명용 예시)',14,700)
rows=[('A','볼펜류','Head'),('B','노트류','Head'),('C','만년필 용품','Tail · 관련'),('D','측정 공구','Tail · 무관')]
cols=[('① 표준 Beam','log P',[-0.69,-1.20,-2.30,-2.30],None),
      ('② + 인기도 보정','log P − λ·log π',[-0.39,-0.60,-0.89,-0.34],['π .55 → +0.30','π .30 → +0.60','π .06 → +1.41','π .02 → +1.96']),
      ('③ + 사용자 관심','② + β·ΔΦ',[-0.59,-0.80,-0.29,-0.74],['ΔΦ −0.5 → −0.20','ΔΦ −0.5 → −0.20','ΔΦ +1.5 → +0.60','ΔΦ −1.0 → −0.40'])]
res=['A, B 통과 → C 탈락','D(무관한 Tail) 통과 → C 탈락','C(관련 Tail) 통과']
x0=14;cw=262;gap=14;y0=44
for j,(h,sub,vals,notes) in enumerate(cols):
    x=x0+j*(cw+gap)
    b+=R(x,y0,cw,250,'#fff',BD,1,7)
    b+=T(x+12,y0+22,h,13,700,NAVY)+T(x+cw-12,y0+22,sub,10.5,400,G,'end')
    top=sorted(range(4),key=lambda i:-vals[i])[:2]
    for i,(c,n,g) in enumerate(rows):
        y=y0+36+i*44
        keep=i in top
        b+=R(x+8,y,cw-16,38,LB if keep else '#f6f7f8',NAVY if keep else 'none',1.2,5)
        b+=T(x+18,y+16,f'{c} · {n}',11.5,700,NAVY if keep else '#8a9097')
        b+=T(x+18,y+31,g,10,400,TS if 'Tail' in g else G)
        b+=T(x+cw-18,y+17,f'{vals[i]:+.2f}'.replace('-','−'),13,700,K if keep else '#8a9097','end')
        if notes:b+=T(x+cw-18,y+32,notes[i],9.5,400,G,'end')
    ok=j==2
    b+=R(x+8,y0+216,cw-16,26,TBG if ok else '#f3f4f5','none',1,5)+T(x+18,y0+233,res[j],11.5,700,TS if ok else K)
    if j<2:b+=f'<path d="M{x+cw+3},{y0+125} L{x+cw+11},{y0+130} L{x+cw+3},{y0+135}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
b+=T(14,y0+272,'λ = 0.5, β = 0.4 (논문 값). 진한 테두리 = 점수 상위 2개 = Beam 통과. 숫자는 이해를 위한 가상 값',10.5,400,G)
page('s42b',834,330,b)
# ---------- Fig 3: Phi meaning ----------
b=T(14,22,'Φ(p): 이 prefix 아래 상품들이 사용자와 얼마나 닮았나',14,700)
b+=R(14,40,170,92,LB)+T(26,62,'사용자 벡터 qᵤ',12,700,NAVY)+T(26,82,'이력(만년필, 잉크)을',11,400,K)+T(26,98,'인코더 → 평균 → 선형층',11,400,K)+T(26,118,'(새로 학습하는 유일한 부분)',10,400,G)
px=210
for k,(p,items,sims,phi) in enumerate([('C',['잉크 카트리지','만년필 닙','잉크병'],[0.62,0.55,0.48],'높음'),('D',['버니어 캘리퍼스','줄자','수평계'],[0.05,0.02,0.04],'낮음')]):
    x=px+k*310
    hi=k==0
    b+=R(x,40,296,92,'#fff',BD,1,6)
    b+=T(x+12,60,f'prefix {p} 아래 상품 I({p})',12,700,K)+T(x+284,60,'유사도 qᵤ·tᵢ',10,400,G,'end')
    for i,(it,s) in enumerate(zip(items,sims)):
        b+=T(x+12,80+i*17,'· '+it,11,400,K)+T(x+284,80+i*17,f'{s:.2f}',11,700,TS if hi else G,'end')
    b+=R(x,138,296,26,TBG if hi else '#f3f4f5','none',1,5)+T(x+12,155,f'Φ({p}) {phi} → 이 사용자에게 관련 있는 가지',11.5,700,TS if hi else G) if hi else R(x,138,296,26,'#f3f4f5','none',1,5)+T(x+12,155,f'Φ({p}) {phi} → 관련 없는 가지',11.5,700,G)
b+=T(14,190,'ΔΦ = Φ(p‖v) − Φ(p): 코드 v를 붙였더니 사용자 관련성이 좋아졌나(+) 나빠졌나(−)',11.5,400,K)
page('s42c',834,204,b)
open('chars.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',allt)))))
