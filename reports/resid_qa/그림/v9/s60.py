import re
K='#1a1a1a';G='#6b6b6b';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';AR='#8a939c';BOX='#eef0f7';ROW='#f5f6f8';FT='#e3e7ee'
def T(x,y,s,sz=13,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,rx=4):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}"/>'
def Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.4"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
W,H=1240,296;b=R(0,0,W,H,BOX,14)
RH=27;GAP=5
def rows(x,y,w,data,cols,hl=()):
    s=''
    for i,r in enumerate(data):
        yy=y+i*(RH+GAP);h=i in hl;last=r[0] in('평균','× W','정규화 → qᵤ','합계')
        s+=R(x,yy,w,RH,TBG if h else (FT if last else '#fff'))
        for j,(dx,a) in enumerate(cols):
            v=r[j]
            if v=='':continue
            bold=(j==0 and (h or last)) or (h and j==len(cols)-1)
            s+=T(x+dx,yy+18,v,12.5,700 if bold else 400,TS if h else (NAVY if (j==0 and not last) else K),a)
    return s
# STEP1
x=20
b+=T(x,30,'STEP1. 사용자 벡터 qᵤ 만들기',16,700)+T(x,52,'Train 한 줄: 이력 (만년필, 잉크병, 노트) → 정답 잉크',12.5,400,G)
d=[('만년필','Encoder 출력','(0.9, 0.1)'),('잉크병','Encoder 출력','(0.8, 0.3)'),('노트','Encoder 출력','(0.4, 0.5)'),('평균','Pooling','(0.7, 0.3)'),('× W','학습 대상','(0, 0.80)'),('정규화 → qᵤ','길이 1','(0, 1)')]
b+=rows(x,66,340,d,[(10,'start'),(150,'start'),(330,'end')])
b+=T(x,66+6*32+14,'2차원으로 줄인 예시 (실제 128차원)',12,400,G)
b+=Rt(372,404,180)
# STEP2
x=414
b+=T(x,30,'STEP2. 모든 상품과 비교 → 확률',16,700)+T(x,52,'tᵢ = 상품 텍스트 벡터 (텍스트 임베딩 → PCA → 정규화, 고정)',12.5,400,G)
hd=[('상품',10,'start'),('tᵢ',178,'end'),('qᵤ·tᵢ',234,'end'),('÷ τ',294,'end'),('확률',350,'end')]
for c,dx,a in hd:b+=T(x+dx,82,c,12,700,G,a)
d=[('잉크 (정답)','(0.55, 0.84)','0.84','12.0','0.06'),('닙','(0.45, 0.89)','0.89','12.7','0.12'),('노트','(0.25, 0.97)','0.97','13.9','0.38'),('볼펜1','(0.20, 0.98)','0.98','14.0','0.44'),('합계','','','','1')]
b+=rows(x,90,360,d,[(10,'start'),(178,'end'),(234,'end'),(294,'end'),(350,'end')],hl=(0,))
b+=T(x,90+5*32+16,'τ = 0.07 · 지금 qᵤ는 정답 아닌 볼펜1 쪽을 가리킴',12.5,700,TS)
b+=Rt(786,818,180)
# STEP3
x=828
b+=T(x,30,'STEP3. loss 계산 → W 업데이트',16,700)+T(x,52,'loss = −log(정답 확률) · 정답 확률이 높아지도록 W 업데이트',12.5,400,G)
d=[('loss','−log 0.06','2.82'),('업데이트','qᵤ를 잉크 쪽으로',''),('','볼펜1·노트에서 멀게',''),('반복 후 qᵤ','','(1, 0)'),('잉크 확률','','0.79'),('loss','','0.23')]
s=''
for i,r in enumerate(d):
    yy=66+i*32;h=i>=3
    b+=R(x,yy,290,RH,TBG if h else '#fff')
    b+=T(x+10,yy+18,r[0],12.5,700,TS if h else NAVY)+T(x+100,yy+18,r[1],12.5,400,K)+T(x+280,yy+18,r[2],12.5,700 if r[2] else 400,TS if h else K,'end')
b+=T(x,66+6*32+14,'→ 닙(잉크와 텍스트 비슷)도 0.12 → 0.19로 같이 오름',12.5,700,TS)
open('s60.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(y4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(y7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">{b}</svg></body></html>')
open('chars20.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
