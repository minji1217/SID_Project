import re
from pathlib import Path
K='#1a1a1a';G='#6b6b6b';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';LN='#e9eef3';SEP='#dfe3ea'
def T(x,y,s,sz=14,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,rx=0):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}"/>'
def L(x1,x2,y,c=SEP):return f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{c}" stroke-width="1"/>'
V=[('ReSID','',(21.80,31.52,None,0.1306,36.28,99.54),(8.10,20.54,None,0.0421,25.03,99.31)),
   ('w/o 인기도 보정','λ = 0',(21.19,31.30,-0.7,0.1287,34.19,98.64),(6.47,18.76,-8.7,0.0378,22.71,97.81)),
   ('w/o 사용자 관심 점수','β = 0',(20.16,30.05,-4.7,0.1259,34.54,99.77),(7.46,19.26,-6.2,0.0390,23.81,99.63)),
   ('w/o 부분 매칭','완전 일치만',(20.80,21.13,-33.0,0.1147,20.42,77.74),(6.82,6.97,-66.1,0.0213,8.60,63.73)),
   ('w/ sequential SID','같은 길이',(22.13,29.47,-6.5,0.1306,33.83,99.86),(7.68,16.99,-17.3,0.0338,21.39,99.79))]
cols=['R@50','R@200','Δ(%)','N@200','EffCov','ExpCov']
X=2;VW=200;CW=66;GW=CW*6;GAP=10;TW=VW+2*GW+GAP;W=TW+4
HH=52;RH=34;y0=2;b=''
b+=R(X,y0,TW,HH,LN,6)
b+=T(X+12,y0+34,'변형',12,700,NAVY)
for gi,g in enumerate(['All 요청','Tail 요청']):
    gx=X+VW+gi*(GW+GAP)
    b+=T(gx+GW/2,y0+20,g,12.5,700,TS if gi else NAVY,'middle')
    for j,c in enumerate(cols):b+=T(gx+j*CW+CW/2,y0+41,c,11.5,700,TS if c=='Δ(%)' else G,'middle')
ty=y0+HH;b+=R(X,ty,TW,RH*len(V),'#fff')
for i,(n,s,a,t) in enumerate(V):
    ry=ty+i*RH;res=i==0;big=i==3
    if res:b+=R(X,ry,TW,RH,TBG)
    b+=T(X+12,ry+22,n,12.5,700,TS if res else K)
    if s:b+=T(X+VW-10,ry+22,s,11,400,G,'end')
    for gi,vals in enumerate([a,t]):
        gx=X+VW+gi*(GW+GAP)
        for j,v in enumerate(vals):
            if v is None:txt='–'
            elif j==3:txt=f'{v:.4f}'
            elif j==2:txt=f'{v:+.1f}'.replace('-','−')
            else:txt=f'{v:.2f}'
            col=TS if res else (TS if j==2 else K)
            b+=T(gx+j*CW+CW/2,ry+22,txt,12,700 if (res or (j==2)) else 400,col,'middle')
    if i<len(V)-1:b+=L(X,X+TW,ry+RH,'#eef0f4')
te=ty+RH*len(V)
b+=f'<rect x="{X}" y="{y0}" width="{TW}" height="{te-y0}" rx="6" fill="none" stroke="{SEP}"/>'
b+=T(X,te+20,'Table 2 · Office · Coverage는 @200 · Δ = ReSID 대비 R@200 상대 변화',11.5,400,G)
fy=te+36;fh=112;gap=12;fw=(TW-2*gap)/3
F=[('① 부분 매칭이 가장 큰 기여',TS,[('b','Tail R@200 −66.1% · All −33.0%'),('n','Tail ExpCov 99.31 → 63.73%'),('g','완전 일치는 유용한 SID 증거를 버림')]),
   ('② Beam 보정 두 가지 모두 유익',NAVY,[('b','Tail R@200 인기도 −8.7% · 관심 −6.2%'),('n','All R@200 · EffCov도 함께 하락'),('g','Tail 보존이 전체 품질을 해치지 않음')]),
   ('③ parallel SID',NAVY,[('b','sequential이면 Tail R@200 −17.3%'),('n','All R@200 −6.5% · R@50 · NDCG 비슷'),('g','전체 성능 손해 없이 Tail 개선')])]
for i,(tt,c,ls) in enumerate(F):
    fx=X+i*(fw+gap);b+=R(fx,fy,fw,fh,'#fff',8)+f'<rect x="{fx}" y="{fy}" width="{fw}" height="{fh}" rx="8" fill="none" stroke="{SEP}"/>'
    b+=T(fx+14,fy+28,tt,13.5,700,c)
    for k,(st,l) in enumerate(ls):b+=T(fx+14,fy+54+k*21,l,12,700 if st=='b' else 400,G if st=='g' else K)
H=fy+fh+4
b=R(0,0,W,H,'#fff')+b
Path('s78.html').write_text(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(z4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(z7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">{b}</svg></body></html>')
Path('chars37.txt').write_text(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
print(W,H)
