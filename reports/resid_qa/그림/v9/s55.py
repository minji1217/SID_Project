import re
from strip32 import strip
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';AR='#8a939c';ROW='#f5f6f8';BOX='#eef0f7';SUB='#8ea6cf'
def T(x,y,s,sz=13,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=6):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.4"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
def Dn(x,y1,y2):return f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2-1}" stroke="{AR}" stroke-width="1.4"/><path d="M{x-5},{y2-7} L{x},{y2} L{x+5},{y2-7}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
def blk(x,y,w,title,dim,fill='#fff',st=BD,tc=K,h=50):
    return R(x,y,w,h,fill,st,1.3,6)+T(x+w/2,y+21,title,13,700,tc,'middle')+T(x+w/2,y+40,dim,11.5,400,G,'middle')
W,H=1280,720;b=''
b+=T(22,52,'Proposed Method:',34,700)+T(338,52,'Reachability-Aware Guided Beam Search',26,700)
b+=T(30,86,'3.2. User-Semantic Alignment (1/2) · ①② 사용자·상품 벡터',19,400,SUB)
b+=T(30,128,'학습된 GR은 고정하고, Linear Layer 하나만 학습해 사용자 벡터를 상품 텍스트 공간에 맞춤',20,700)
b+=strip(148,[0,1])
# pipeline
y=262
b+=T(30,y,'①② 구조와 차원',16,700)
y+=14
b+=T(30,y+30,'사용자',13,700,NAVY)
xs=[90,240,390,540,690,860];ws=[128,128,128,128,148,150]
items=[('이력 SID','최근 10개 × 6자리','#fff',BD,K),('GR Encoder','학습 완료 · 고정',LB,NAVY,NAVY),('상품별 출력','최대 10 × 128','#fff',BD,K),('Pooling','평균 → 128','#fff',BD,K),('Linear Layer W','128 × 128 · 학습',TBG,TS,TS),('정규화 → qᵤ','128, 길이 1','#fff',NAVY,NAVY)]
for i,(t,d,f,s,c) in enumerate(items):
    b+=blk(xs[i],y+4,ws[i],t,d,f,s,c)
    if i<5:b+=Rt(xs[i]+ws[i]+3,xs[i+1]-3,y+29)
y2=y+64
b+=T(30,y2+30,'상품',13,700,NAVY)
b+=blk(90,y2+4,128,'텍스트 임베딩','2560')+Rt(221,387,y2+29)
b+=blk(390,y2+4,128,'PCA','2560 → 128 · 고정',LB,NAVY,NAVY)+Rt(521,857,y2+29)
b+=blk(860,y2+4,150,'정규화 → tᵢ','128, 길이 1','#fff',NAVY,NAVY)
b+=Dn(935,y+54,y2+4) if False else ''
b+=R(1040,y+4,218,114,'#fff',TS,1.3,8)
b+=T(1149,y+40,'유사도 = qᵤ · tᵢ',14,700,TS,'middle')+T(1149,y+62,'코사인 (−1 ~ 1)',12,400,G,'middle')
b+=T(1149,y+92,'모든 상품과 계산',12.5,400,K,'middle')
b+=Rt(1012,1037,y+29)+Rt(1012,1037,y2+29)
# training box
ty=410
b+=R(22,ty,1236,258,BOX,'none',1,14)
b+=T(40,ty+30,'① Linear Layer 학습: Train 한 줄로 W를 한 번 고치기 (추론 전에 한 번)',16,700)
b+=T(40,ty+54,'Train 한 줄: 이력 (만년필, 잉크병, 노트) → 정답: 잉크',13,400,G)
steps=[('①','이력 → GR Encoder(고정) → Pooling → W → 정규화 → qᵤ',K,400),('②','카탈로그 전체 상품과 qᵤ · tᵢ → ÷ τ(0.07) → softmax',K,400),('③','loss = −log(정답 상품 확률)   (cross-entropy)',K,400),('④','loss가 줄도록 W만 수정 (GR, tᵢ는 그대로)',TS,700),('⑤','Train 전체 반복: batch 256 · 8 epoch · Adam 1e-3',K,400)]
for i,(n,s,c,w) in enumerate(steps):b+=T(40,ty+88+i*28,f'{n} {s}',14,w,c)
b+=T(40,ty+240,'→ qᵤ가 "다음에 살 상품의 텍스트 방향"을 가리키게 됨',14,700,NAVY)
tx=620
def tbl(x,y,title,q,rows,loss,hl):
    s=T(x,y,title,14,700,NAVY)+T(x+300,y,f'qᵤ = {q}',12.5,400,G,'end')
    cols=[('상품',0),('qᵤ·tᵢ',104),('÷τ',170),('확률',232)]
    for c,dx in cols:s+=T(x+8+dx,y+22,c,12,700,G)
    for i,(n,a,z,p) in enumerate(rows):
        yy=y+30+i*25;h=(i==0)
        s+=R(x,yy,300,22,TBG if h else ('#fff' if i%2 else ROW),'none',1,4)
        for v,dx in [(n,0),(a,104),(z,170),(p,232)]:s+=T(x+8+dx,yy+16,v,12.5,700 if (h and dx==232) else 400,TS if h else K)
    s+=T(x,y+30+4*25+20,f'loss = −log {rows[0][3]} = {loss}',13,700,hl)
    return s
b+=tbl(tx,ty+30,'학습 전','(0, 1)',[('잉크 (정답)','0.84','12.0','0.06'),('닙','0.89','12.7','0.12'),('노트','0.97','13.9','0.38'),('볼펜1','0.98','14.0','0.44')],'2.82',K)
b+=tbl(tx+320,ty+30,'학습 후','(1, 0)',[('잉크 (정답)','0.55','7.86','0.79'),('닙','0.45','6.43','0.19'),('노트','0.25','3.57','0.01'),('볼펜1','0.20','2.86','0.005')],'0.23',TS)
b+=Rt(924,936,ty+95)
b+=T(tx,ty+200,'2차원 · 상품 4개로 줄인 예시',12,400,G)
b+=T(tx+320,ty+200,'닙도 같이 오름 (텍스트가 잉크와 비슷)',12.5,700,TS)
b+=T(tx+320,ty+222,'→ Train에 적게 나온 Tail도 관련성이 잡힘',12.5,400,K)
b+=T(30,700,'숫자는 설명용 · 논문: "linear layer + pooled encoder output + cross-entropy" · 차원·τ·학습 설정은 공개 코드 기준',12,400,G)
open('s55.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(u4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(u7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
open('chars15.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
