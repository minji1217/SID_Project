import re
K='#1a1a1a';G='#6b6b6b';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';AR='#8a939c';BOX='#eef0f7';FT='#e3e7ee'
def T(x,y,s,sz=13,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,rx=5):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}"/>'
def Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.4"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
RH=25;P=29
def table(x,y,w,cols,data,style):
    s=''
    for i,r in enumerate(data):
        yy=y+i*P;st=style[i]
        f={'n':'#fff','h':TBG,'s':FT}[st]
        s+=R(x,yy,w,RH,f)
        for j,(dx,a) in enumerate(cols):
            v=r[j]
            if not v:continue
            c=TS if st=='h' else (NAVY if j==0 and st=='n' else K)
            bw=700 if (j==0 and st!='n') or (st=='h' and j==len(cols)-1) else 400
            s+=T(x+dx,yy+17,v,12.5,bw,c,a)
    return s
def hdr(x,y,cols,names):return ''.join(T(x+dx,y,n,11.5,700,G,a) for (dx,a),n in zip(cols,names))
W,H=980,350;b=R(0,0,W,H,BOX,14)+T(24,34,'① 사용자 벡터 학습 과정',17,700,NAVY)+T(232,34,'추론 전에 한 번 · Train 모든 줄에 반복 (256줄씩 · 8바퀴)',13,400,G)+'<g transform="translate(0,38)">'
# STEP1
x=24;w=240
b+=T(x,32,'STEP1. 사용자 벡터 qᵤ',16,700)+T(x,54,'이력 (만년필, 잉크병, 노트) → 정답 잉크',12.5,400,G)
c=[(10,'start'),(84,'start'),(w-10,'end')]
b+=hdr(x,84,c,['','',''])
b+=table(x,74,w,c,[('만년필','Encoder 출력','(0.9, 0.1)'),('잉크병','Encoder 출력','(0.8, 0.3)'),('노트','Encoder 출력','(0.4, 0.5)'),('평균','Pooling','(0.7, 0.3)'),('× W','학습 대상','(0, 0.80)'),('정규화','qᵤ','(0, 1)')],'nnnsss')
b+=T(x,74+6*P+16,'2차원 예시 (실제 128차원)',11.5,400,G)
b+=Rt(x+w+14,x+w+42,170)
# STEP2
x=324;w=310
b+=T(x,32,'STEP2. 전체 아이템과 유사도 계산 → Softmax',16,700)+T(x,54,'tᵢ = 아이템 텍스트 벡터 (PCA 후 정규화, 고정)',12.5,400,G)
c=[(10,'start'),(158,'end'),(206,'end'),(252,'end'),(w-10,'end')]
b+=hdr(x,82,c,['아이템','tᵢ','qᵤ·tᵢ','÷ τ','확률'])
b+=table(x,90,w,c,[('잉크 (정답)','(0.55, 0.84)','0.84','12.0','0.06'),('닙','(0.45, 0.89)','0.89','12.7','0.12'),('노트','(0.25, 0.97)','0.97','13.9','0.38'),('볼펜1','(0.20, 0.98)','0.98','14.0','0.44'),('합계','','','','1')],'hnnns')
b+=T(x,90+5*P+16,'τ = 0.07 · 지금은 볼펜1 확률이 가장 높음',12,400,G)
b+=Rt(x+w+14,x+w+42,170)
# STEP3
x=694;w=260
b+=T(x,32,'STEP3. loss 계산 → W 업데이트',16,700)+T(x,54,'정답이 다른 아이템보다 높은 점수를 받도록',12.5,400,G)
b+=R(x,72,w,34,'#fff')+T(x+12,94,'loss = −log 0.06 = 2.82',14.5,700,NAVY)
px=x
for a,f,cc,pw in [('학습 · W',TBG,TS,58),('Freeze · GR Encoder',FT,K,126),('고정 · tᵢ',FT,K,58)]:
    b+=R(px,118,pw,24,f,12)+T(px+pw/2,134.5,a,11,700,cc,'middle');px+=pw+8
c=[(10,'start'),(170,'end'),(w-10,'end')]
b+=hdr(x,166,c,['잉크 (정답)','학습 전','학습 후'])
b+=table(x,174,w,c,[('순위','4위','1위'),('확률','0.06','0.79'),('loss','2.82','0.23')],'nhn')
b+='</g>'
open('s61.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(z4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(z7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">{b}</svg></body></html>')
open('chars21.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
