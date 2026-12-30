import re
from pathlib import Path
K='#1a1a1a';G='#6b6b6b';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BOX='#eef0f7';LN='#e9eef3';SEP='#dfe3ea'
def T(x,y,s,sz=14,w=400,c=K,a='start',u=False):
    d=' text-decoration="underline"' if u else ''
    return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}"{d}>{s}</text>'
def R(x,y,w,h,f,rx=0):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}"/>'
def L(x1,x2,y,c=SEP):return f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{c}" stroke-width="1"/>'
# R@200 All, R@200 Tail, EffCov Tail, ExpCov Tail
D={'Industrial':{'RQ-VAE':(34.24,7.79,6.99,74.52),'TIGER':(33.09,4.58,5.50,78.71),'OneRec':(36.66,14.68,14.43,75.93),'CRAB':(32.03,4.70,6.30,80.58),'Ghost':(31.63,16.11,21.42,92.84),'SA²CRQ':(35.54,7.31,6.07,29.97),'ReSID':(33.77,21.22,25.20,99.09)},
'Office':{'RQ-VAE':(34.18,4.34,6.17,81.81),'TIGER':(34.03,4.48,5.84,84.85),'OneRec':(36.42,8.32,10.25,79.73),'CRAB':(32.41,4.83,6.28,86.99),'Ghost':(30.44,13.50,17.75,94.83),'SA²CRQ':(35.12,3.41,4.19,26.88),'ReSID':(31.52,20.54,25.03,99.31)},
'In-house':{'RQ-VAE':(37.59,11.32,11.47,43.89),'TIGER':(37.65,9.72,9.84,42.21),'OneRec':(37.38,11.27,11.41,42.09),'CRAB':(32.39,7.17,7.27,33.40),'Ghost':(32.07,18.94,19.23,49.08),'SA²CRQ':(35.56,14.30,14.51,24.56),'ReSID':(48.28,36.62,38.80,73.11)}}
M=['RQ-VAE','TIGER','OneRec','CRAB','Ghost','SA²CRQ','ReSID']
grp={'RQ-VAE':'GR','CRAB':'Long-tail GR'}
mets=[('All','R@200'),('Tail','R@200'),('Tail','EffCov'),('Tail','ExpCov')]
X=24;GW=88;MW=72;CW=67;DW=CW*4;TW=GW+MW+3*DW+2*8
W=TW+48
y0=4;b=''
# header
hy=y0;HH=66
b+=R(X,hy,TW,HH,LN,6)
b+=T(X+12,hy+39,'그룹',12,700,NAVY)+T(X+GW+10,hy+31,'모델',12,700,NAVY)
for di,ds in enumerate(D):
    dx=X+GW+MW+di*(DW+8)
    b+=T(dx+DW/2,hy+20,ds,12.5,700,NAVY,'middle')
    b+=T(dx+CW,hy+39,'R@200',11.5,700,G,'middle')+T(dx+2.5*CW,hy+39,'EffCov',11.5,700,G,'middle')+T(dx+3.5*CW,hy+39,'ExpCov',11.5,700,G,'middle')
    for j,(a,m) in enumerate(mets):
        b+=T(dx+j*CW+CW/2,hy+57,a,11.5,700,TS if a=='Tail' else G,'middle')
RH=28;ty=hy+HH
b+=R(X,ty,TW,RH*7,'#fff')
for i,m in enumerate(M):
    ry=ty+i*RH;res=m=='ReSID'
    if res:b+=R(X,ry,TW,RH,TBG)
    if m in grp:b+=T(X+12,ry+19,grp[m],12,700,G)
    if res:b+=T(X+12,ry+19,'Ours',12,700,TS)
    b+=T(X+GW+10,ry+19,m,12.5,700,TS if res else K)
    for di,ds in enumerate(D):
        dx=X+GW+MW+di*(DW+8)
        for j in range(4):
            col=sorted([D[ds][mm][j] for mm in M],reverse=True)
            v=D[ds][m][j];best=v==col[0];sec=v==col[1]
            b+=T(dx+j*CW+CW/2,ry+19,f'{v:.2f}',12,700 if best else 400,TS if res else K,'middle',u=sec)
    if i in(2,5):b+=L(X,X+TW,ry+RH)
    elif i<6:b+=L(X+GW,X+TW,ry+RH,'#f0f1f4')
te=ty+7*RH
b+=f'<rect x="{X}" y="{hy}" width="{TW}" height="{te-hy}" rx="6" fill="none" stroke="{SEP}"/>'
b+=T(X,te+20,'Table 1 일부 · 단위 % · 굵게 = 1위 · 밑줄 = 2위',11.5,400,G)
# findings
fy=te+36;fh=126;gap=12;fw=(TW-2*gap)/3
F=[('Tail: 세 데이터셋 모든 Tail 지표 1위',TS,['가장 강한 baseline Ghost 대비 (공개 2개 · K 3개 평균)','Tail Recall +41.2% · Tail NDCG +36.6%','In-house Tail R@200  18.94 → 36.62','Tail ExpCov@200 공개 99% 이상 · In-house 73.11%']),
   ('All: 가장 강한 baseline과 경쟁',NAVY,['공개 데이터 All R@50 2위','지표별 1위와 평균 차이 Recall 6.7% · NDCG 6.2%','In-house 모든 지표 1위 · R@200 37.65 → 48.28','OneRec (Office) All 36.42 / Tail 8.32']),
   ('Beam 20 vs 200',NAVY,['In-house 100 vs 300','더 큰 탐색 예산이 아니라','관련 후보를 보존 · 복구해서 얻은 성능'])]
for i,(t,c,ls) in enumerate(F):
    fx=X+i*(fw+gap);b+=R(fx,fy,fw,fh,'#fff',8)+f'<rect x="{fx}" y="{fy}" width="{fw}" height="{fh}" rx="8" fill="none" stroke="{SEP}"/>'
    b+=T(fx+14,fy+26,t,13.5,700,c)
    st={0:['g','b','b','n'],1:['b','n','b','g'],2:['g','n','b']}[i]
    for k,l in enumerate(ls):b+=T(fx+14,fy+50+k*19,l,12,700 if st[k]=='b' else 400,G if st[k]=='g' else K)
H=fy+fh+4
b=R(0,0,W,H,'#fff')+b
Path('s74.html').write_text(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(v4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(v7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">{b}</svg></body></html>')
Path('chars33.txt').write_text(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
print(W,H)
