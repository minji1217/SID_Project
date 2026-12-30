import os
D=os.path.dirname(os.path.abspath(__file__))
INK,SUB,LINE,GREY,BLUE,ORG,PALE,PO='#14181f','#5b6577','#d5dae3','#a9adb5','#2f6fd6','#d9730d','#eaf1fc','#fdf0e3'
def T(x,y,s,sz=14,c=INK,w=400,a='start'): return f'<text x="{x}" y="{y}" font-size="{sz}" fill="{c}" font-weight="{w}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',r=5,sw=1.5,d=''): return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{f}" stroke="{st}" stroke-width="{sw}" {d}/>'
def AR(x1,y1,x2,y2,c=SUB,w=2,d=''): return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}" marker-end="url(#{"b" if c==BLUE else "o" if c==ORG else "g"})" {d}/>'
DEF='<defs>'+''.join(f'<marker id="{i}" markerWidth="8" markerHeight="8" refX="6" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 z" fill="{c}"/></marker>' for i,c in(('g',SUB),('b',BLUE),('o',ORG)))+'</defs>'
def svg(h,b): return f'<svg viewBox="0 0 960 {h}" xmlns="http://www.w3.org/2000/svg" font-family="Noto Sans KR">{DEF}{"".join(b)}</svg>'

# 그림 1: 무엇에서 시작하나
b=[]
X=[140,418,696]; W=250
for x,t,s in zip(X,['기준','실험 1: 시작만','실험 2: 고정'],['지금 모델','코드북에서 시작, 벡터 학습','코드북 고정, 변환만 학습']):
    b+=[T(x+W/2,24,t,17,INK,700,'middle'),T(x+W/2,45,s,13,SUB,400,'middle')]
rows=[('c1','카테고리',[('r','랜덤에서 시작','벡터를 학습')]*3),
      ('c2','주제 묶음 (128개)',[('r','랜덤에서 시작','벡터를 학습'),('c','C2 중심에서 시작','벡터를 학습'),('f','C2 중심 그대로 고정','변환 W(c2)만 학습')]),
      ('c3','세부 번호 (512개)',[('r','랜덤에서 시작','벡터를 학습'),('c','C3 코드북에서 시작','벡터를 학습'),('f','C3 코드북 그대로 고정','변환 W(c3)만 학습')])]
for i,(c,s,cs) in enumerate(rows):
    y=62+i*82
    b+=[T(8,y+33,c,20,INK,700),T(8,y+54,s,12.5,SUB)]
    for x,(k,t1,t2) in zip(X,cs):
        f,st={'r':('#f2f3f5',GREY),'c':(PALE,BLUE),'f':(PO,ORG)}[k]
        b+=[R(x,y,W,68,f,st),T(x+W/2,y+29,t1,15,INK,700,'middle'),T(x+W/2,y+51,t2,13.5,SUB,400,'middle')]
F1=svg(310,b)
def ab():
    o=[]
    o+=[R(20,20,270,104,'#fff',INK),T(155,46,'벡터 A: 넣을 때',15.5,INK,700,'middle'),T(155,72,'읽은 기사의 c1, c2, c3, c4를',13.5,INK,400,'middle'),T(155,93,'벡터로 바꿔 모델에 넣음',13.5,INK,400,'middle')]
    o+=[AR(294,72,372,72),R(376,36,208,72,'#f1f2f4',SUB),T(480,78,'Transformer',16,INK,700,'middle'),AR(588,72,666,72)]
    o+=[R(670,20,270,104,'#fff',INK),T(805,46,'벡터 B: 점수 줄 때',15.5,INK,700,'middle'),T(805,72,'후보 기사의 c1, c2, c3 점수를',13.5,INK,400,'middle'),T(805,93,'계산해서 후보끼리 비교',13.5,INK,400,'middle')]
    o+=[R(330,184,300,62,PALE,BLUE),T(480,210,'C2 중심, C3 코드북',15.5,INK,700,'middle'),T(480,232,'(256칸으로 맞춘 것)',13,SUB,400,'middle')]
    o+=[AR(326,206,158,130,BLUE),AR(634,206,802,130,BLUE),T(150,196,'A의 c2, c3로',13.5,BLUE,700,'middle'),T(812,196,'B의 c2, c3로',13.5,BLUE,700,'middle')]
    return svg(256,o)
FAB=ab()
def flow(y,nm,sub,boxes,col):
    """왼쪽 이름 + 상자들을 화살표로"""
    o=[T(8,y+34,nm,16,INK,700),T(8,y+55,sub,12.5,SUB)]
    x=176
    for i,(w,t,l,k) in enumerate(boxes):
        f,st={'f':(PO,ORG),'l':(PALE,BLUE),'n':('#fff',LINE)}[k]
        if i==1 and nm=='DECOR': o.append(T(x-14,y+46,'+',22,INK,700,'middle'))
        elif i: o.append(AR(x-24,y+38,x-3,y+38))
        o+=[R(x,y,w,76,f,st),T(x+w/2,y+32,t,14,INK,700,'middle'),T(x+w/2,y+55,l,12.5,SUB,400,'middle')]; x+=w+28
    return o
FP=svg(392,flow(6,'DECOR','2026, SIGIR',[(222,'코드북 벡터','고정'  ,'f'),(222,'새로 배우는 벡터','랜덤에서 시작, 학습','l'),(228,'둘을 이어 붙여 섞음','선형층, 학습','l')],0)
 +flow(104,'MME-SID','2025, CIKM',[(222,'코드북 벡터에서 시작','SID 벡터의 처음 값','l'),(222,'원래 임베딩과 이어 붙임','글, 이미지, 클릭 정보','n'),(228,'MLP로 크기 맞춤','큰 언어 모델(Llama3)에 넣음','l')],0)
 +flow(202,'우리 실험 1','시작만',[(222,'코드북 벡터에서 시작','c2, c3','l'),(222,'번호마다 벡터를 학습','추가한 층 없음','l')],0)
 +flow(300,'우리 실험 2','고정',[(222,'코드북 벡터','고정','f'),(222,'변환 W','선형층, 학습','l')],0))
def comb():
    o=[R(10,10,190,92,PO,ORG),T(105,38,'코드북 벡터',15,INK,700,'middle'),T(105,60,'고정',13,ORG,700,'middle'),T(105,84,'실험 2에서 가져옴',12.5,SUB,400,'middle')]
    o+=[T(222,64,'×',24,INK,700,'middle'),R(244,10,180,92,PALE,BLUE),T(334,38,'변환 W',15,INK,700,'middle'),T(334,60,'모든 번호가 같이 씀',13,BLUE,700,'middle'),T(334,84,'실험 2에서 가져옴',12.5,SUB,400,'middle')]
    o+=[T(448,64,'+',26,INK,700,'middle'),R(472,10,214,92,PALE,BLUE),T(579,38,'번호별 벡터 D',15,INK,700,'middle'),T(579,60,'번호마다 따로, 0에서 시작',13,BLUE,700,'middle'),T(579,84,'실험 1의 장점을 가져옴',12.5,SUB,400,'middle')]
    o+=[T(710,64,'=',24,INK,700,'middle'),R(734,10,216,92,'#fff',INK),T(842,50,'모델이 쓰는 벡터',15,INK,700,'middle'),T(842,74,'c2와 c3, A와 B 각각',12.5,SUB,400,'middle')]
    return svg(112,o)
FC=comb()


m=lambda v:f'{v:g}'.replace('-','−')
vec=lambda p:'('+', '.join(m(v) for v in p)+')'
# 그림 2: 칸 맞추기, 숫자 예시까지
def box(x,y,w,h,t,lines,f='#fff',st=LINE,tc=INK):
    o=[R(x,y,w,h,f,st),T(x+w/2,y+23,t,14,tc,700,'middle')]
    return o+[T(x+w/2,y+48+i*21,l,13.5,INK,400,'middle') for i,l in enumerate(lines)]
def steps(y,nm,sub,bs,col):
    o=[T(8,y+48,nm,20,INK,700),T(8,y+70,sub,12.5,SUB)]
    xs=[100,318,536,754]
    for i,(x,(t,l)) in enumerate(zip(xs,bs)):
        o+=box(x,y,194,112,t,l,PALE if i==3 else '#fff',BLUE if i==3 else LINE)
        if i: o.append(AR(x-22,y+56,x-3,y+56))
    return o
def mat(title,cols,rows,note,hl=False):
    """cols: (이름, 0칸인지). rows: (번호, 값들)"""
    h='<tr><th></th>'+''.join(f'<th class="{"z" if z else ""}">{c}</th>' for c,z in cols)+'</tr>'
    b=''.join(f'<tr><th>{n}</th>'+''.join(f'<td class="{"z" if z else ""}">{v}</td>' for v,(_,z) in zip(vs,cols))+'</tr>' for n,vs in rows)
    return f'<div class="card{" hl" if hl else ""}"><b>{title}</b><div class="tw"><table class="mx">{h}{b}</table></div><p>{note}</p></div>'
D5=['…']*5
def z(n,vs,k): return (n,vs+['0','…','0'] if k else vs)
c2c=[('1칸',0),('2칸',0),('…',0),('127칸',0)]
c2v=[('1번',['0.82','−0.35','…','0.01']),('2번',['−0.44','0.61','…','−0.02']),('…',['…']*4),('128번',['0.13','0.27','…','0.03'])]
C2=[mat('원래 C2 중심 (768칸)',[('1칸',0),('2칸',0),('3칸',0),('…',0),('768칸',0)],[('1번',['0.31','−0.12','0.05','…','0.22']),('2번',['0.28','0.40','−0.17','…','0.09']),('…',D5),('128번',['−0.15','0.07','0.33','…','−0.41'])],'번호 128개가 각각 숫자 768개를 갖고 있어요.'),
 mat('① PCA 계산 (아직 768칸)',c2c+[('128칸',1),('…',1),('768칸',1)],[z(n,v,1) for n,v in c2v],'평균을 빼고, 번호들이 퍼져 있는 방향부터 차례로 재요. 번호가 128개뿐이라 뒤쪽 칸은 <b>모든 번호가 0</b>이 돼요.'),
 mat('① PCA로 줄이기 완료 (256칸)',c2c+[('128칸',1),('…',1),('256칸',1)],[z(n,v,1) for n,v in c2v],'뒤의 257~768칸을 버려요. 전부 0이라서 <b>잃는 정보가 없어요.</b>'),
 mat('②③ 회전하고 크기 맞추기 (256칸)',[('1칸',0),('2칸',0),('…',0),('255칸',0),('256칸',0)],[('1번',['0.11','−0.07','…','0.09','−0.13']),('2번',['−0.05','0.12','…','−0.10','0.04']),('…',D5),('128번',['0.08','0.03','…','−0.06','0.02'])],'숫자가 모든 칸에 골고루 퍼져요. 누가 누구와 더 가까운지는 그대로예요.',True)]
c3c=[('1칸',0),('2칸',0),('…',0),('128칸',0)]
c3v=[('1번',['0.35','0.13','…','−0.28']),('7번',['0.02','−0.40','…','0.28']),('…',['…']*4),('512번',['−0.31','0.38','…','0.12'])]
C3=[mat('원래 C3 코드북 (128칸)',c3c,[('1번',['0.45','0.08','…','−0.26']),('7번',['0.12','−0.45','…','0.30']),('…',['…']*4),('512번',['−0.21','0.33','…','0.14'])],'번호 512개가 각각 숫자 128개를 갖고 있어요.'),
 mat('① 0을 채워 늘리기 (256칸)',c3c+[('129칸',1),('…',1),('256칸',1)],[z(n,v,1) for n,v in c3v],'평균을 빼고, 모자란 <b>128칸을 0으로</b> 채워요.'),
 mat('②③ 회전하고 크기 맞추기 (256칸)',[('1칸',0),('2칸',0),('…',0),('255칸',0),('256칸',0)],[('1번',['0.06','0.10','…','−0.04','0.07']),('7번',['−0.09','0.05','…','0.12','−0.03']),('…',D5),('512번',['0.04','−0.11','…','0.02','0.08'])],'c2와 같은 방법이에요. 계산은 c2와 c3를 따로 해요.',True)]

# 재는 방향 바꾸기 예시: (1,1),(2,2),(3,3) → 대각선 자
def axes():
    b=[]; pts=[(1,1),(2,2),(3,3)]
    ox,oy,u=70,190,46
    b+=[AR(ox,oy,ox+190,oy),AR(ox,oy,ox,oy-170),T(ox+196,oy+5,'1칸',13,SUB),T(ox-12,oy-178,'2칸',13,SUB)]
    b+=[f'<line x1="{ox+20}" y1="{oy-20}" x2="{ox+165}" y2="{oy-165}" stroke="{ORG}" stroke-width="1.5" stroke-dasharray="5 4"/>']
    for i,(p,q) in enumerate(pts): b+=[f'<circle cx="{ox+p*u}" cy="{oy-q*u}" r="7" fill="{BLUE}"/>',T(ox+p*u+13,oy-q*u+16,f'{i+1}번 ({p}, {q})',13.5,INK,700)]
    b+=[T(ox+95,222,'원래: 가로, 세로로 잼',14,INK,700,'middle'),T(430,92,'점은 그대로 두고',14,INK,700,'middle'),T(430,113,'재는 방향만 바꿈',14,INK,700,'middle'),AR(365,130,495,130)]
    x0,y0=590,120; g=65
    b+=[AR(x0-20,y0,x0+300,y0,ORG),T(x0+306,y0+5,'새 1칸',13,ORG,700),AR(x0-20,y0,x0-20,y0-80,SUB),T(x0-34,y0-90,'새 2칸',13,SUB)]
    for i in range(3):
        x=x0+20+i*88+14; v=(i+1)*2**.5
        b+=[f'<circle cx="{x}" cy="{y0}" r="7" fill="{BLUE}"/>',T(x,y0+28,f'{i+1}번',13.5,INK,700,'middle'),T(x,y0+48,f'({v:.1f}, 0)',13.5,INK,700,'middle')]
    b+=[T(x0+130,222,'바꾼 뒤: 새 2칸이 모두 0',14,INK,700,'middle')]
    return svg(232,b)
F2A=axes()

# 데이터: 흔한 번호(채움)와 드문 번호(빈 점), 비슷한 짝
def mul(p,W): return tuple(round(p[0]*W[0][j]+p[1]*W[1][j],3) for j in(0,1))
W2=[[0.9,0.5],[-0.4,1.1]]; W3=[[1.2,-0.8],[0.6,0.9]]
Z2={5:(0.5,0.2),9:(0.7,0.0),21:(-0.5,-0.3),33:(-0.65,-0.1)}
Z3={7:(0.4,0.3),12:(0.6,0.1),30:(-0.45,0.4),45:(-0.65,0.2)}
G2=[('기준',{5:(-0.6,0.4),9:(-0.2,-0.6),21:(0.6,-0.3),33:(0.3,0.65)},{5:(0.65,0.2),9:(-0.17,-0.57),21:(-0.45,-0.5),33:(0.28,0.61)}),
    ('실험 1: 시작만',Z2,{5:(0.3,0.65),9:(0.69,0.04),21:(-0.2,-0.7),33:(-0.64,-0.13)}),
    ('실험 2: 고정',Z2,{k:mul(p,W2) for k,p in Z2.items()})]
G3=[('기준',{7:(-0.3,0.65),12:(0.1,-0.65),30:(0.6,0.5),45:(-0.7,-0.5)},{7:(0.8,-0.05),12:(0.12,-0.62),30:(-0.45,0.45),45:(-0.68,-0.47)}),
    ('실험 1: 시작만',Z3,{7:(0.8,-0.4),12:(0.61,0.12),30:(-0.2,0.7),45:(-0.64,0.22)}),
    ('실험 2: 고정',Z3,{k:mul(p,W3) for k,p in Z3.items()})]
r2=lambda p:vec(tuple(round(v,2) for v in p))

# 그림 3: 실험 2의 변환 W
def wrow(y,nm,code,z,W,zname):
    o=[T(8,y+62,nm,20,INK,700)]
    o+=[R(60,y,215,118,PO,ORG),T(167,y+25,zname,14.5,INK,700,'middle'),T(167,y+47,'고정: 안 바뀜',13,ORG,700,'middle'),T(167,y+77,f'{code}번 = {vec(z)}',14,INK,400,'middle'),T(167,y+103,'번호마다 하나씩',12.5,SUB,400,'middle')]
    o+=[T(297,y+68,'×',24,INK,700,'middle')]
    o+=[R(320,y,300,118,PALE,BLUE),T(470,y+25,f'변환 W({nm})',14.5,INK,700,'middle'),T(470,y+47,'학습: 이것만 바뀜',13,BLUE,700,'middle')]
    for x,t,M in((395,'처음',[[1,0],[0,1]]),(545,'학습 후',W)):
        o+=[T(x,y+66,t,12.5,SUB,400,'middle')]+[T(x,y+86+i*20,'['+',  '.join(m(v) for v in rw)+']',14,INK,400,'middle') for i,rw in enumerate(M)]
    o+=[AR(442,y+90,482,y+90),T(641,y+68,'=',24,INK,700,'middle')]
    o+=[R(664,y,288,118,'#fff',INK),T(808,y+25,f'모델이 실제로 쓰는 {nm} 벡터',14.5,INK,700,'middle'),T(808,y+60,f'처음: {vec(z)}  (코드북 그대로)',14,INK,400,'middle'),T(808,y+88,f'학습 후: {r2(mul(z,W))}',14,INK,700,'middle')]
    return o
F3=svg(262,wrow(4,'c2',5,Z2[5],W2,'C2 중심 벡터')+wrow(138,'c3',7,Z3[7],W3,'C3 코드북 벡터'))

# 그림 4, 5: 움직임 (학습 후 그림에 출발점과 점선)
PW,PH,SC=290,196,122
def move(G,freq,colr,left):
    b=[]
    for j,(t,s0,s1) in enumerate(G):
        x,y=25+j*310,36; cx,cy=x+PW/2,y+PH/2; P=lambda p:(cx+p[0]*SC,cy-p[1]*SC)
        b+=[T(cx,22,t,16,INK,700,'middle'),R(x,y,PW,PH,'#fff',LINE),f'<line x1="{x}" x2="{x+PW}" y1="{cy}" y2="{cy}" stroke="#eef0f4"/><line y1="{y}" y2="{y+PH}" x1="{cx}" x2="{cx}" stroke="#eef0f4"/>']
        for k in s0:
            (u,v),(a,c)=P(s0[k]),P(s1[k]); L=((a-u)**2+(c-v)**2)**.5; q=colr[k]
            if L>14: b+=[AR(u,v,a-(a-u)/L*11,c-(c-v)/L*11,q,1.6,'stroke-dasharray="4 3" opacity=".75"')]
            if L>9: b.append(f'<circle cx="{u:.1f}" cy="{v:.1f}" r="4" fill="#fff" stroke="{q}"/>')
        for k in s0:
            a,c=P(s1[k]); q=colr[k]; lf=k in left[j]
            b+=[f'<circle cx="{a:.1f}" cy="{c:.1f}" r="8" fill="{q if k in freq else "#fff"}" stroke="{q}" stroke-width="2.5"/>',T(round(a+(-13 if lf else 13),1),round(c+5,1),f'{k}번',13,INK,700,'end' if lf else 'start')]
    return svg(238,b)
F4=move(G2,{5,21},{5:BLUE,9:BLUE,21:ORG,33:ORG},[{21,33},{33},{33}])
F5=move(G3,{7,30},{7:BLUE,12:BLUE,30:ORG,45:ORG},[{30,45},{45},{45}])
LEG=f'<svg viewBox="0 0 960 26" xmlns="http://www.w3.org/2000/svg" font-family="Noto Sans KR"><circle cx="34" cy="13" r="7" fill="{SUB}"/>{T(48,18,"Train에 자주 나온 번호",13.5)}<circle cx="230" cy="13" r="7" fill="#fff" stroke="{SUB}" stroke-width="2.5"/>{T(244,18,"드문 번호",13.5)}<circle cx="345" cy="13" r="4" fill="#fff" stroke="{SUB}"/>{T(356,18,"작은 점: 학습 전 자리",13.5)}<line x1="530" x2="560" y1="13" y2="13" stroke="{SUB}" stroke-width="1.6" stroke-dasharray="4 3"/>{T(568,18,"움직인 길",13.5)}{T(670,18,"같은 색: 내용이 비슷한 번호",13.5)}</svg>'
def tb(G,a,b_): return ''.join(f'<tr><td>{n}</td><td>{r2(s0[a])} → {r2(s1[a])}</td><td>{r2(s0[b_])} → {r2(s1[b_])}</td></tr>' for n,s0,s1 in G)
css_=''.join(open(f'{D}/node_modules/@fontsource/noto-sans-kr/{w}.css').read().replace('url(./files/',f'url(file://{D}/node_modules/@fontsource/noto-sans-kr/files/') for w in(400,700))
css='@@FONT@@'
oB=[]
for gi,(w,vs) in enumerate([('1',(34.75,34.47,27.36)),('0.25',(28.53,28.74,25.22))]):
    x0=90+gi*470; X=lambda v:x0+v*8.6
    oB+=[T(x0,18,f'c3 점수 비중 {w}',14.5,INK,700)]
    for i,(n,v,c) in enumerate(zip(('기준','실험 1','실험 2'),vs,(GREY,BLUE,ORG))):
        y=52+i*42; oB+=[T(x0-10,y+21,n,14,INK,700,'end'),R(x0,y,v*8.6,30,c,'none',3),T(X(v)+8,y+21,f'{v:.1f}%',14.5,INK,700)]
    oB+=[f'<line x1="{X(22.47):.0f}" x2="{X(22.47):.0f}" y1="44" y2="176" stroke="{INK}" stroke-width="2" stroke-dasharray="5 4"/>',T(X(22.47),38,'실제 정답 22.5%',12.5,INK,700,'middle')]
FB=svg(182,oB)
RT=[('1',[('기준',[12.58,12.39,12.69,30.62,38.86,12.53,32.73]),('실험 1',[16.70,10.00,15.23,32.26,38.52,12.77,33.87]),('실험 2',[25.32,24.04,22.64,28.62,36.14,23.68,30.54])]),
    ('0.25',[('기준',[21.97,24.23,17.65,32.17,32.62,21.51,32.29]),('실험 1',[24.04,21.62,19.63,33.07,33.87,21.18,33.28]),('실험 2',[28.31,29.24,23.26,30.71,32.53,26.90,31.17])])]
html=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SID 실험 상황과 코드북 실험</title><style>{css}@@C1@@
@page{{size:A4;margin:11mm 12mm}}body{{font-family:'Noto Sans KR';color:{INK};font-size:10.5pt;line-height:1.55;margin:0;word-break:keep-all}}
h1{{font-size:19pt;margin:0 0 4px}}h2{{font-size:13.5pt;margin:18px 0 4px}}p{{margin:4px 0 7px}}ul{{margin:4px 0;padding-left:20px}}svg{{width:100%;display:block}}section{{break-inside:avoid}}
table{{border-collapse:collapse;font-size:9.5pt;margin:6px 0}}th,td{{border:1px solid {LINE};padding:3px 12px;text-align:left}}th{{background:#f4f6fa}}.s{{color:{SUB};font-size:9.5pt}}.pb{{break-before:page}}h3{{font-size:11.5pt;margin:10px 0 5px}}.f{{overflow-x:auto}}
.g{{display:grid;grid-template-columns:1fr 1fr;gap:9px}}.card{{border:1px solid {LINE};border-radius:7px;padding:7px 10px;min-width:0;break-inside:avoid}}.card.hl{{background:{PALE};border-color:{BLUE}}}.card p{{margin:2px 0 0;font-size:9pt;color:{SUB}}}.card p b{{color:{INK}}}
.tw{{overflow-x:auto}}.mx{{font-size:8.5pt;margin:4px 0;background:#fff}}.mx th,.mx td{{padding:2px 6px;text-align:center;white-space:nowrap}}.mx .z{{background:#dfe2e8;color:{INK};font-weight:700}}
@media screen{{body{{max-width:940px;margin:0 auto;padding:28px max(16px,3vw) 60px;font-size:16px;background:#fff}}section{{margin-bottom:34px}}.card p{{font-size:13.5px}}.mx{{font-size:13px}}table{{font-size:14.5px}}td,th{{vertical-align:top}}.s{{font-size:14px}}.sv{{overflow-x:auto}}.sv svg{{min-width:680px}}.t{{overflow-x:auto}}}}
@media screen and (max-width:760px){{.g{{grid-template-columns:1fr}}}}</style>
@@P1@@
<p>Transformer는 번호(c1, c2, c3)마다 256칸짜리 벡터를 하나씩 갖고 있어요. 이 실험은 <b>c2와 c3의 벡터</b>를 바꿔요. 벡터의 숫자는 모두 <b>설명용 예시</b>이고, 결과 표만 실제 값이에요.</p>
<section><h2>왜 코드북 벡터를 쓰나: 선례 연구 2편</h2>
<p>SID를 만들 때 RQ-VAE는 번호마다 <b>내용이 담긴 벡터(코드북)</b>를 배워요. 그런데 보통은 <b>번호만 남기고 이 벡터를 버린 뒤</b>, 추천 모델이 랜덤 벡터에서 새로 배워요. 우리 기준 모델도 이 방식이에요.</p>
<h3>TIGER는 왜 코드북 벡터를 그대로 안 썼나</h3>
<p>TIGER는 SID로 다음 상품을 맞히는 방식을 제안한 논문이에요. 논문에는 번호 1,024개(256 × 4)를 <b>추천 모델의 새 단어로 넣었다</b>고만 나와요. 코드북 벡터를 왜 안 썼는지는 <b>적혀 있지 않아요.</b> 아래 이유는 우리의 해석이에요.</p>
<div class="t"><table><tr><th>짐작되는 이유</th><th>설명</th></tr>
<tr><th>번호를 단어처럼 봄</th><td>언어 모델은 단어마다 벡터를 하나씩 새로 배워요. SID 번호도 단어로 넣었으니 같은 방식으로 배우게 한 것으로 보여요.</td></tr>
<tr><th>칸 수가 다름</th><td>TIGER의 코드북 벡터는 32칸, 추천 모델의 입력은 128칸이라 그대로 넣을 수 없어요.</td></tr>
<tr><th>목적이 다름</th><td>코드북은 <b>글 내용</b>을 되살리려고 배운 벡터이고, 추천에는 <b>누가 무엇을 이어서 읽는지</b>가 필요해요. 새로 배우면 클릭에 자유롭게 맞출 수 있어요.</td></tr></table></div>
<ul><li><b>좋은 점:</b> 자주 나오는 번호는 클릭을 많이 보니까, 랜덤에서 시작해도 잘 배워요.</li><li><b>아쉬운 점:</b> 드문 번호는 배울 기회가 적어서 랜덤 근처에 남아요. 코드북을 버렸으니 "내용이 비슷한 번호"라는 힌트도 없어요.</li></ul>
<h3>이것을 문제로 본 논문 2편</h3>
<div class="t"><table><tr><th></th><th>DECOR</th><th>MME-SID</th></tr>
<tr><th>코드북 벡터를<br>쓴 이유</th><td>랜덤에서 시작해 클릭만으로 배우면 <b>내용 정보가 버려지고</b>, 자주 나온 쓰임만 남아 드문 상품의 추천이 틀어짐</td><td>랜덤에서 시작하면 <b>비슷한 상품끼리 가깝다는 정보를 잊음</b> (거리 순서 정보의 94.5%를 잃었다고 측정)</td></tr>
<tr><th>쓴 방법</th><td>코드북은 <b>고정</b>하고, 새로 배우는 벡터와 섞음</td><td>코드북을 <b>시작 값</b>으로 쓰고, 원래 임베딩과 함께 넣음</td></tr>
<tr><th>칸 수 맞추기</th><td>처음부터 추천 모델과 <b>같은 칸 수로</b> RQ-VAE를 학습</td><td><b>MLP</b>로 언어 모델의 칸 수에 맞춤</td></tr>
<tr><th>논문의 결과</th><td>이 방법만 넣었을 때 nDCG@10이 4.9~6.5% 상승 (상대 비율, 데이터 3개)</td><td>코드북에서 시작하면 랜덤 시작보다 nDCG@10이 약 10% 상승 (상대 비율, 그래프에서 읽은 어림값)</td></tr></table></div>
<div class="sv">{FP}</div><p class="s">주황: 고정, 파랑: 학습.</p>
@@PP@@<h3>우리 모델과 다른 점</h3>
<div class="t"><table><tr><th></th><th>DECOR</th><th>MME-SID</th><th>우리 실험</th></tr>
<tr><th>데이터</th><td>상품, 게임</td><td>상품</td><td><b>뉴스</b> (Test 정답의 98.3%가 새 기사)</td></tr>
<tr><th>모델</th><td>T5</td><td>Llama3-8B</td><td>작은 T5 (2+2층, 256칸)</td></tr>
<tr><th>푸는 문제</th><td>다음 상품의 번호를 생성</td><td>상품마다 점수를 매겨 순위</td><td>후보 5개의 순위</td></tr>
<tr><th>코드북의 출처</th><td>모든 단계가 RQ-VAE</td><td>모든 단계가 RQ-VAE (글, 이미지, 클릭)</td><td>c2는 <b>미리 정한 중심</b>, c3만 RQ-VAE. c1(카테고리)은 코드북이 없음</td></tr>
<tr><th>후보 점수 쪽에도<br>코드북을 쓰나</th><td><b>씀</b>. 섞은 벡터를 점수 계산에도 그대로 씀</td><td>코드북 대신 원래 임베딩과 새 벡터를 씀</td><td><b>씀</b> (벡터 B의 c2, c3)</td></tr>
<tr><th>그 밖에 더한 것</th><td>문맥에 따라 번호 벡터를 섞는 장치 등</td><td>글, 이미지 임베딩과 빈도에 따른 점수 조절</td><td><b>없음</b>. 코드북의 효과만 따로 봄</td></tr></table></div>
<ul><li><b>실험 1</b>은 MME-SID처럼 코드북을 시작 값으로 써요.</li><li><b>실험 2</b>는 DECOR처럼 코드북을 고정해요. 다만 DECOR의 "새로 배우는 벡터"는 넣지 않았어요.</li><li>두 논문의 방법을 그대로 옮긴 것이 아니라, <b>아이디어를 참고해 단순하게 만든 실험</b>이에요.</li></ul></section>
<section><h2>그림 1. 무엇에서 시작하고, 무엇을 학습하나</h2><div class="sv">{F1}</div></section>
<section><h3>읽은 기사 쪽과 후보 쪽, 둘 다 똑같이 해요</h3><p>모델은 번호 벡터를 <b>두 벌</b> 갖고 있어요. 그림 1은 두 벌 모두에 해당해요.</p><div class="sv">{FAB}</div>
<div class="t"><table><tr><th></th><th>기준</th><th>실험 1: 시작만</th><th>실험 2: 고정</th></tr>
<tr><td>벡터 A의 c2, c3<br>(읽은 기사 쪽)</td><td>랜덤 → 학습</td><td>코드북 → 학습</td><td>코드북 고정, A의 W만 학습</td></tr>
<tr><td><b>벡터 B의 c2, c3<br>(후보 점수 쪽)</b></td><td>랜덤 → 학습</td><td><b>코드북 → 학습</b></td><td><b>코드북 고정, B의 W만 학습</b></td></tr>
<tr><td>A의 c1, c4와 B의 c1</td><td>랜덤 → 학습</td><td>랜덤 → 학습</td><td>랜덤 → 학습</td></tr></table></div>
<ul><li>A와 B는 같은 코드북에서 시작하지만 <b>따로 학습</b>해서, 학습 후에는 서로 달라져요.</li><li>후보의 c2, c3 점수를 계산할 때 앞 번호(c1, c2)를 모델에 넣는데, 이때는 벡터 A를 써요.</li><li>c4는 후보 점수에 쓰지 않아서 벡터 B가 없어요.</li></ul></section>
<section class="pb"><h2>그림 2. 학습 전: 256칸으로 맞추기 (실험 1, 2 공통)</h2><p>학습이 아니라 계산으로 한 번만 해요. 가로가 칸, 세로가 번호이고, 회색 칸이 <b>모두 0인 칸</b>이에요.</p>
<div class="t"><table><tr><th></th><th>① 256칸으로 맞추기</th><th>② 회전</th><th>③ 크기 맞추기</th></tr><tr><th>c2</th><td><b>PCA로 줄이기</b> (768 → 256칸)</td><td>함</td><td>함</td></tr><tr><th>c3</th><td><b>0을 채워 늘리기</b> (128 → 256칸)</td><td>함</td><td>함</td></tr></table></div><p>c2와 c3는 <b>①만 다르고</b> ②와 ③은 같아요.</p></section><section><h3>c2: PCA로 줄이기 (768 → 256칸)</h3><div class="g">{"".join(C2)}</div></section><section><h3>c3: 0을 채워 늘리기 (128 → 256칸)</h3><div class="g">{"".join(C3)}</div></section>
<section><h3>① PCA란: 점은 그대로 두고 재는 방향만 바꿔서 칸을 줄이는 계산</h3><div class="sv">{F2A}</div><p>번호의 순서와 점 사이의 거리(1.4)는 그대로예요. 점들이 늘어선 방향으로 재면 <b>남는 칸이 모두 0</b>이 되고, 그 칸은 버려도 돼요. (평균 빼기는 그림에서 생략했어요.)</p></section>
<section><h3>② 회전과 ③ 크기 맞추기란 (4칸으로 줄인 예시)</h3><div class="t"><table><tr><th>단계</th><th>벡터</th><th>무엇이 달라졌나</th></tr><tr><td>① 다음</td><td>(3, 4, <b>0, 0</b>)</td><td>0이 뒤쪽에 몰려 있음</td></tr><tr><td>② 회전</td><td>(3.5, −0.5, 3.5, −0.5)</td><td>숫자가 골고루 퍼짐. 벡터 길이는 5로 그대로</td></tr><tr><td>③ 크기 맞추기</td><td>(0.35, −0.05, 0.35, −0.05)</td><td>모든 번호에 같은 수를 곱함 (예: 0.1)</td></tr></table></div><p>모든 번호를 똑같이 회전하고 똑같은 수를 곱해서, 누가 누구와 더 가까운지는 안 바뀌어요. Transformer가 원래 쓰던 랜덤 벡터와 비슷하게 맞추는 마무리예요.</p></section>
<section class="pb"><h2>그림 3. 실험 2의 변환 W: c2와 c3에 하나씩</h2>
<p>실험 2는 코드북 벡터를 고정하는 대신, 그 뒤에 <b>변환 W(선형층)</b>를 붙여 W만 학습해요. 여기부터는 256칸을 2칸으로 줄여서 그렸어요. A와 B 중 <b>한 벌만</b> 그렸고, 다른 한 벌도 방식은 똑같아요.</p><div class="sv">{F3}</div>
<ul><li>W는 처음에 "아무것도 안 바꾸는 값"이라, 출발할 때는 실험 1과 똑같아요.</li>
<li>W(c2) 하나를 c2 번호 128개가 모두 같이 쓰고, W(c3) 하나를 c3 번호 512개가 모두 같이 써요. 실제 크기는 각각 256×256이에요.</li>
<li>계산 예시, c2 5번: (0.5×0.9 + 0.2×(−0.4), 0.5×0.5 + 0.2×1.1) = {r2(mul(Z2[5],W2))}</li>
<li>벡터 A와 벡터 B의 W도 따로예요. 그래서 W는 모두 4개예요: A의 W(c2), A의 W(c3), B의 W(c2), B의 W(c3).</li></ul></section>
<section><h2>표. 단계별로 무엇이 바뀌나 (벡터 A, B 공통)</h2><div class="t"><table><tr><th></th><th>기준</th><th>실험 1: 시작만</th><th>실험 2: 고정</th></tr>
<tr><td>학습 전 c1</td><td>랜덤</td><td>랜덤</td><td>랜덤</td></tr><tr><td>학습 전 c2</td><td>랜덤</td><td>C2 중심 (PCA, 768 → 256칸)</td><td>C2 중심 (PCA, 768 → 256칸)</td></tr><tr><td>학습 전 c3</td><td>랜덤</td><td>C3 코드북 (0 채움, 128 → 256칸)</td><td>C3 코드북 (0 채움, 128 → 256칸)</td></tr>
<tr><td>학습 중 c1</td><td>번호마다 벡터가 바뀜</td><td>번호마다 벡터가 바뀜</td><td>번호마다 벡터가 바뀜</td></tr><tr><td>학습 중 c2</td><td>번호마다 벡터가 바뀜</td><td>번호마다 벡터가 바뀜</td><td>벡터는 그대로, W(c2)만 바뀜</td></tr><tr><td>학습 중 c3</td><td>번호마다 벡터가 바뀜</td><td>번호마다 벡터가 바뀜</td><td>벡터는 그대로, W(c3)만 바뀜</td></tr></table></div></section>
<section class="pb"><h2>학습하면서 어떻게 움직이나</h2><p>점 하나가 번호 하나예요. 두 점이 가까우면 모델이 두 번호를 비슷하게 봐요. 여기도 A와 B 중 한 벌만 그렸어요.</p><div class="sv">{LEG}</div></section>
<section><h2>그림 4. c2</h2><div class="sv">{F4}</div><table><tr><th>c2</th><th>5번 (흔함): 학습 전 → 후</th><th>9번 (드묾): 학습 전 → 후</th></tr>{tb(G2,5,9)}</table></section>
<section><h2>그림 5. c3</h2><div class="sv">{F5}</div><table><tr><th>c3</th><th>7번 (흔함): 학습 전 → 후</th><th>12번 (드묾): 학습 전 → 후</th></tr>{tb(G3,7,12)}</table></section>
<section><ul><li><b>기준:</b> 드문 번호는 배울 기회가 적어 랜덤 자리 근처에 남아요.</li><li><b>실험 1:</b> 비슷한 번호끼리 가까이서 시작하지만, 흔한 번호만 많이 움직이면 멀어질 수 있어요.</li><li><b>실험 2:</b> W가 모든 번호를 한꺼번에 옮겨서, 드문 번호도 비슷한 번호와 같이 움직여요.</li></ul>
<p class="s">그림의 움직임은 예상을 그린 것이고, 실제 벡터의 움직임은 재지 않았어요.</p></section>
@@CB@@<section class="pb"><h2>실험 1, 2의 실제 결과 (Validation)</h2>
@@VS@@<h3>정답 c3가 Train에서 정답이었던 횟수별로 나누면</h3><div class="t"><table><tr><th>Top-1 (%)</th><th>0번</th><th>1~9번</th><th>10~99번</th><th>100~999번</th><th>1000번 이상</th><th>드묾 (100번 미만)</th><th>흔함 (100번 이상)</th></tr><tr><td>차지하는 비율</td><td>2.9</td><td>12.0</td><td>8.8</td><td>56.7</td><td>19.5</td><td>23.7</td><td>76.3</td></tr>'''+''.join(f'<tr><th colspan="8">c3 점수 비중 {w}</th></tr>'+''.join('<tr><td>'+n+'</td>'+''.join('<td>'+('<b>%.2f</b>' if v==max(r[i] for _,r in rs) else '%.2f')%v+'</td>' for i,v in enumerate(vs))+'</tr>' for n,vs in rs) for w,rs in RT)+f'''</table></div><p class="s">굵은 글씨: 그 구간에서 가장 높은 값.</p>
<ul><li>두 실험 모두 seed 3개에서 전부 기준보다 높아요.</li><li><b>실험 2</b>는 드문 번호에서 크게 좋아졌지만, 흔한 번호에서는 조금 잃었어요.</li><li><b>실험 1</b>은 드문 번호에서는 거의 그대로이고, 흔한 번호에서 좋아졌어요.</li><li>비중 0.25도 같은 Validation에서 고른 값이에요.</li></ul></section>
<section><h2>실험 1, 2의 Test 결과</h2><div class="t"><table><tr><th></th><th>seed 42</th><th>123</th><th>2026</th><th>Top-1 평균</th><th>AUC</th><th>MRR</th><th>nDCG@5</th><th>드묾</th><th>흔함</th></tr><tr><th colspan="10">c3 점수 비중 1</th></tr><tr><td>기준</td><td>28.65</td><td>29.04</td><td>28.93</td><td>28.87</td><td>0.6022</td><td>0.5353</td><td>0.6502</td><td>11.95</td><td>34.64</td></tr><tr><td>실험 1</td><td>30.33</td><td>30.17</td><td>29.89</td><td>30.13</td><td>0.6116</td><td>0.5449</td><td>0.6575</td><td>13.27</td><td><b>35.87</b></td></tr><tr><td>실험 2</td><td><b>31.19</b></td><td><b>31.10</b></td><td><b>30.18</b></td><td><b>30.82</b></td><td><b>0.6173</b></td><td><b>0.5501</b></td><td><b>0.6614</b></td><td><b>23.14</b></td><td>33.44</td></tr><tr><th colspan="10">c3 점수 비중 0.25</th></tr><tr><td>기준</td><td>30.24</td><td>30.74</td><td>30.45</td><td>30.48</td><td>0.6134</td><td>0.5470</td><td>0.6591</td><td>20.52</td><td>33.87</td></tr><tr><td>실험 1</td><td>31.13</td><td>31.59</td><td>31.08</td><td>31.27</td><td>0.6203</td><td>0.5534</td><td>0.6639</td><td>21.09</td><td><b>34.73</b></td></tr><tr><td>실험 2</td><td><b>31.42</b></td><td><b>31.94</b></td><td><b>31.47</b></td><td><b>31.61</b></td><td><b>0.6228</b></td><td><b>0.5558</b></td><td><b>0.6657</b></td><td><b>26.04</b></td><td>33.50</td></tr></table></div>
<p class="s">Top-1, 드묾, 흔함은 %. AUC부터는 seed 3개 평균. 드묾은 정답 c3가 Train에서 100번 미만으로 정답이었던 문제로, Test의 25.4%예요. 굵은 글씨: 그 칸에서 가장 높은 값.</p>
<ul><li>Top-1뿐 아니라 <b>AUC, MRR, nDCG도 모두</b> 기준보다 높아요.</li><li><b>Validation에서 본 모양이 Test에서도 그대로 나왔어요.</b> 실험 2는 드문 번호, 실험 1은 흔한 번호에서 올랐어요.</li><li><b>1등은 바뀌었어요.</b> 비중 0.25에서 Validation은 실험 1(30.41%)이, Test는 실험 2(31.61%)가 더 높아요. 두 실험의 차이는 0.3%쯤으로 작아서, 어느 쪽이 더 좋다고 확실히 말하기는 어려워요.</li></ul>
<h3>흔한 번호로 쏠리는 것이 줄었나: 실험 2에서 크게 줄었다</h3><p>후보 5개 중 <b>가장 흔한 c3를 가진 후보</b>를 1등으로 고른 비율이에요. 점선(실제로 그 후보가 정답인 비율)에 가까울수록 쏠림이 적어요.</p><div class="sv">{FB}</div><p class="s">Test, seed 3개 평균. 가장 흔한 후보가 하나뿐인 98.8%의 문제에서 셌어요.</p>
<div class="t"><table><tr><th rowspan="2">실제보다 더 고른 정도 (%)</th><th colspan="2">Validation</th><th colspan="2">Test</th></tr><tr><th>비중 1</th><th>비중 0.25</th><th>비중 1</th><th>비중 0.25</th></tr><tr><td>기준</td><td>+12.9</td><td>+5.7</td><td>+12.3</td><td>+6.1</td></tr><tr><td>실험 1</td><td>+11.3</td><td>+5.6</td><td>+12.0</td><td>+6.3</td></tr><tr><td>실험 2</td><td><b>+6.6</b></td><td><b>+3.2</b></td><td><b>+4.9</b></td><td><b>+2.8</b></td></tr></table></div>
<ul><li><b>실험 2:</b> Validation과 Test에서 모두 <b>절반쯤 줄었어요.</b> Validation에서는 seed 3개 모두 기준보다 낮아요.</li><li><b>실험 1:</b> 거의 그대로예요. 코드북에서 시작해도 벡터를 자유롭게 고치게 두면 쏠림이 다시 생기는 것으로 보여요(해석).</li></ul>
@@R2@@<h3>실험 1과 2는 서로 다른 문제를 맞히나: 조금 그렇다</h3><p>두 모델 중 <b>하나라도 맞힌 비율</b>이에요. 같은 실험도 seed가 다르면 맞히는 문제가 달라서, 같은 실험끼리 짝지은 값과 비교해야 해요.</p>
<div class="t"><table><tr><th>짝지은 두 모델 (서로 다른 seed)</th><th>비중 1</th><th>비중 0.25</th><th>비중 0.25, 드묾</th><th>비중 0.25, 흔함</th></tr><tr><td>실험 1 + 실험 1</td><td>37.81</td><td>38.66</td><td>27.63</td><td>42.41</td></tr><tr><td>실험 2 + 실험 2</td><td>39.45</td><td>39.43</td><td><b>33.57</b></td><td>41.43</td></tr><tr><td>실험 1 + 실험 2</td><td><b>41.33</b></td><td><b>40.06</b></td><td>31.83</td><td><b>42.86</b></td></tr></table></div>
<ul><li>비중 1에서는 섞어 짝지은 쪽이 1.9% 높아서, 서로 다른 문제를 맞히는 것이 뚜렷해요.</li><li>우리가 쓰는 <b>비중 0.25에서는 0.6%만 높아요.</b> 둘을 합쳐도 더 오를 여지가 크지 않을 수 있어요.</li></ul>
<h3>코드북은 글 내용으로 만든 벡터인데, 왜 추천에 도움이 됐을까</h3><p>코드북 벡터를 넣은 뒤에도 클릭으로 똑같이 학습해요. 그래서 <b>내용을 먼저 알고 시작하고, "무엇을 이어서 보는지"는 그 위에 배워요.</b></p>
<div class="t"><table><tr><th>설명용 예시</th><th>시작할 때 아는 것</th><th>드문 8번(축구 부상)은?</th></tr><tr><td>기준: 랜덤</td><td>없음</td><td>거의 못 배워서 엉뚱한 점수가 나옴</td></tr><tr><td>코드북</td><td>7번(축구 이적)과 8번은 내용이 비슷함</td><td>7번에서 배운 것을 <b>8번도 같이 씀</b></td></tr></table></div>
<ul><li><b>실험 2</b>의 드문 번호가 크게 오르고 흔한 번호 쏠림이 줄어든 것은 이 설명과 맞아요.</li><li><b>실험 1</b>은 흔한 번호에서 올라서 이 예시만으로는 설명되지 않아요. 시작점이 좋아 클릭 관계를 더 잘 배운 것으로 짐작하지만, 확인한 이유는 아니에요.</li></ul></section>
<section><h2>참고: 하지 않기로 한 실험 3 (실험 1과 2를 합치기)</h2><p>고정한 코드북에 번호마다 따로 배우는 벡터 D를 더해서, 드문 번호와 흔한 번호를 둘 다 올리려던 실험이에요. <b>결과는 없어요.</b></p><div class="sv">{FC}</div>
<div class="t"><table><tr><th>c3 예시 (설명용)</th><th>코드북 × W</th><th>번호별 벡터 D</th><th>모델이 쓰는 벡터</th></tr><tr><td>7번 (흔함)</td><td>(0.66, −0.05)</td><td>(0.10, −0.20): 많이 배움</td><td><b>(0.76, −0.25)</b></td></tr><tr><td>12번 (드묾)</td><td>(0.78, −0.39)</td><td>(0.01, 0.00): 거의 0</td><td><b>(0.79, −0.39)</b></td></tr></table></div>
<ul><li><b>하지 않기로 한 이유 1:</b> 비중 0.25에서는 실험 1과 2가 맞히는 문제가 많이 겹쳐서, 합쳐도 크게 오르지 않을 수 있어요.</li><li><b>이유 2:</b> 흔한 번호는 D를 많이 배우니, 실험 2가 줄인 쏠림이 다시 생길 수 있어요.</li><li><b>이유 3:</b> 코드북 벡터가 효과 있다는 것은 실험 1, 2로 이미 확인했어요.</li></ul></section></html>'''
import re,base64,part1
c1_,b1_=part1.build(globals()); html=html.replace('@@C1@@',c1_).replace('@@P1@@',b1_).replace('@@CB@@',part1.D2.CBSET).replace('@@VS@@',part1.D2.VALSEED).replace('@@R2@@',part1.D2.RARE2).replace('@@PP@@',part1.D2.PAPERS)
import toc; html=toc.add(html)
used={ord(c) for c in html}; faces=[]
for blk in re.findall(r'@font-face\s*\{.*?\}',css_,flags=re.S):
    ur=re.search(r'unicode-range:\s*([^;}]+)',blk); f=re.search(r'url\(file://([^)]+\.woff2)\)',blk)
    if not f: continue
    ok=ur is None
    for t in (ur.group(1).split(',') if ur else []):
        p=t.strip()[2:].split('-'); lo=int(p[0].replace('?','0'),16); hi=int(p[-1].replace('?','F'),16)
        ok=ok or any(lo<=c<=hi for c in used)
    if ok:
        w=re.search(r'font-weight:\s*(\d+)',blk).group(1); d=base64.b64encode(open(f.group(1),'rb').read()).decode()
        faces.append(f"@font-face{{font-family:'Noto Sans KR';font-weight:{w};src:url(data:font/woff2;base64,{d}) format('woff2')"+(f";unicode-range:{ur.group(1)}" if ur else '')+'}')
html=html.replace('@@FONT@@',''.join(faces))
open(f'{D}/코드북실험_그림설명.html','w',encoding='utf-8').write(html); print(len(faces),len(html)//1024,'KB')
