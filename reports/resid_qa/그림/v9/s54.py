import re
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';AR='#8a939c';ROW='#f5f6f8';BOX='#eef0f7'
def T(x,y,s,sz=13,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=6,dash=False):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"{" stroke-dasharray=\"5 4\"" if dash else ""}/>'
def Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.4"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
def Dn(x,y1,y2):return f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2-1}" stroke="{AR}" stroke-width="1.4"/><path d="M{x-5},{y2-7} L{x},{y2} L{x+5},{y2-7}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
def blk(x,y,w,title,dim,fill='#fff',st=BD,tc=K,dash=False,h=52):
    return R(x,y,w,h,fill,st,1.3,6,dash)+T(x+w/2,y+22,title,13,700,tc,'middle')+T(x+w/2,y+41,dim,11.5,400,G,'middle')
W=1000;b=''
b+=T(16,26,'사용자 벡터 qᵤ와 상품 벡터 tᵢ: 차원과 학습 과정 (설명용 예시)',15,700,NAVY)
# pipeline user
y=50
b+=T(16,y+30,'사용자',13,700,NAVY)
xs=[70,210,360,500,650,800];ws=[118,128,118,128,118,150]
items=[('이력 SID','최근 10개 × 6자리','#fff',BD,K,False),('GR Encoder','학습 완료 · 고정',LB,NAVY,NAVY,False),('상품별 출력','최대 10 × 128','#fff',BD,K,False),('Pooling','평균 → 128','#fff',BD,K,False),('Linear Layer','128 × 128 · 학습',TBG,TS,TS,False),('정규화 → qᵤ','128, 길이 1','#fff',NAVY,NAVY,False)]
for i,(t,d,f,s,c,ds) in enumerate(items):
    b+=blk(xs[i],y+4,ws[i],t,d,f,s,c,ds)
    if i<5:b+=Rt(xs[i]+ws[i]+4,xs[i+1]-4,y+30)
# item pipeline
y2=y+74
b+=T(16,y2+30,'상품',13,700,NAVY)
it=[(70,'텍스트 임베딩','2560','#fff',BD,K),(360,'PCA','2560 → 128 · 고정',LB,NAVY,NAVY),(650,'정규화 → tᵢ','128, 길이 1','#fff',NAVY,NAVY)]
for k,(x,t,d,f,s,c) in enumerate(it):
    b+=blk(x,y2+4,118 if k!=1 else 128,t,d,f,s,c)
b+=Rt(192,356,y2+30)+Rt(492,646,y2+30)
b+=Dn(875,y+60,y2+4)
b+=R(800,y2+4,150,52,'#fff',TS,1.3,6)+T(875,y2+26,'유사도 qᵤ · tᵢ',13,700,TS,'middle')+T(875,y2+45,'코사인 (−1 ~ 1)',11.5,400,G,'middle')
b+=Rt(772,796,y2+30)
b+=T(70,y2+80,'학습하는 건 Linear Layer(128 × 128) 하나뿐 · GR과 상품 벡터는 고정',12.5,700,TS)
# training section
ty=y2+108
b+=R(16,ty,968,240,BOX,'none',1,12)
b+=T(32,ty+28,'[학습] Train 한 줄로 W를 한 번 고치기',15,700)
b+=T(32,ty+50,'Train 한 줄: 이력 (만년필, 잉크병, 노트) → 정답: 잉크',13,400,G)
steps=['① 이력 → GR Encoder(고정) → Pooling → W → 정규화 → qᵤ','② 카탈로그 전체 상품과 qᵤ · tᵢ → ÷ τ(0.07) → softmax','③ loss = −log(정답 상품 확률)  (cross-entropy)','④ loss가 줄도록 W만 수정 (GR, tᵢ는 그대로)','⑤ Train 전체 반복: batch 256 · 8 epoch · Adam 1e-3']
for i,st in enumerate(steps):b+=T(32,ty+82+i*26,st,13,700 if i==3 else 400,TS if i==3 else K)
b+=T(32,ty+82+5*26+8,'2차원 · 상품 4개로 줄인 예시',11.5,400,G)
# table before/after
tx=410
def tbl(x,y,title,q,rows,loss,hl):
    s=T(x,y,title,13,700,NAVY)+T(x+270,y,f'qᵤ = {q}',12.5,400,G,'end')
    cols=[('상품',0),('qᵤ·tᵢ',92),('÷τ',152),('확률',208)]
    for c,dx in cols:s+=T(x+8+dx,y+20,c,11.5,700,G)
    for i,(n,a,z,p) in enumerate(rows):
        yy=y+26+i*22;h=(i==0)
        s+=R(x,yy,270,20,TBG if h else ('#fff' if i%2 else ROW),'none',1,4)
        for v,dx in [(n,0),(a,92),(z,152),(p,208)]:s+=T(x+8+dx,yy+15,v,12,700 if (h and dx==230) else 400,TS if h else K)
    s+=T(x,y+26+4*22+16,f'loss = −log {rows[0][3]} = {loss}',12.5,700,hl)
    return s
b+=tbl(tx,ty+30,'학습 전','(0, 1)',[('잉크 (정답)','0.84','12.0','0.06'),('닙','0.89','12.7','0.12'),('노트','0.97','13.9','0.38'),('볼펜1','0.98','14.0','0.44')],'2.82',K)
b+=tbl(tx+290,ty+30,'학습 후','(1, 0)',[('잉크 (정답)','0.55','7.86','0.79'),('닙','0.45','6.43','0.19'),('노트','0.25','3.57','0.01'),('볼펜1','0.20','2.86','0.005')],'0.23',TS)
b+=T(tx+290,ty+184,'닙도 같이 오름 (텍스트가 잉크와 비슷)',12,700,TS)
# inference strip
iy=ty+256
b+=R(16,iy,968,50,'#fff',TS,1.3,8)
b+=T(32,iy+21,'[추론] Test 요청마다: 이력 → GR Encoder → Pooling → 학습된 W → 정규화 → qᵤ',13,700,TS)
b+=T(32,iy+41,'→ 모든 상품과 유사도 → prefix별 Φ 표 (디코딩 전에 한 번) → Guided Beam Search에서 꺼내 씀',12.5,400,K)
H=iy+64
b+=T(16,H+12,'차원·학습 설정(평균 Pooling, PCA 128, τ, batch, epoch)은 공개 코드 기준 · 숫자는 설명용',11.5,400,G)
H+=22
open('s54.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(r4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(r7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
open('chars14.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
