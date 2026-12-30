import re
from pathlib import Path
K='#1a1a1a';G='#6b6b6b';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BOX='#eef0f7';LN='#e9eef3';SEP='#dfe3ea'
def T(x,y,s,sz=14,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,rx=0):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}"/>'
def L(x1,x2,y,c=SEP):return f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{c}" stroke-width="1"/>'
groups=[('데이터셋',[('Industrial · Office · In-house','Amazon 공개 2개 + 이커머스 광고 1개',0)]),
 ('Tail 정의',[('Train 정답 1~6회 (In-house: 클릭 상위 80% 밖)','아이템의 절반 이상, 학습 상호작용은 20~22%',0)]),
 ('평가 지표',[('Recall · NDCG @50 / 100 / 200','All / Tail 요청 따로 보고',0),('EffCov@200','정답 아이템 중 맞힌 비율',0),('ExpCov@200','전체 아이템 중 추천에 나온 비율',0)]),
 ('비교 모델',[('GR: RQ-VAE · TIGER · OneRec','일반 SID 생성 방식',0),('Long-tail GR: CRAB · Ghost · SA²CRQ','SID 구조나 학습을 바꿔 Tail 개선',0)]),
 ('구현 설정',[('SID 6자리 × 16코드','In-house 8 × 300',0),('Beam 폭: ReSID 20 vs baseline 200','In-house 100 vs 300',1),('λ · β · r = 0.5 · 0.4 · 3','모든 데이터 같은 값',0)])]
X=24;C1=130;C2=420;C3=432;TW=C1+C2+C3;RH=32;HH=34
n=sum(len(g[1]) for g in groups)
W=TW+48;H=52+HH+n*RH+24
b=R(0,0,W,H,BOX,14)+T(24,34,'Experimental Setup',17,700,NAVY)
y=52
b+=R(X,y,TW,HH,LN,6)
for t,x in [('항목',X+14),('내용',X+C1+14),('설명',X+C1+C2+14)]:b+=T(x,y+22,t,12.5,700,NAVY)
y+=HH;b+=R(X,y,TW,n*RH,'#fff',0)
for gi,(g,rows) in enumerate(groups):
    gy=y
    for i,(c,d,hl) in enumerate(rows):
        if hl:b+=R(X+C1,y,C2+C3,RH,TBG)
        b+=T(X+C1+14,y+21,c,13,700 if hl else 400,TS if hl else K)+T(X+C1+C2+14,y+21,d,12.5,400,TS if hl else G)
        if i<len(rows)-1:b+=L(X+C1,X+TW,y+RH,'#eef0f4')
        y+=RH
    b+=T(X+14,gy+(y-gy)/2+5,g,13,700,NAVY)
    if gi<len(groups)-1:b+=L(X,X+TW,y)
b+=f'<rect x="{X}" y="{52}" width="{TW}" height="{y-52}" rx="6" fill="none" stroke="{SEP}"/>'
Path('s72.html').write_text(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(u4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(u7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">{b}</svg></body></html>')
Path('chars32.txt').write_text(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
print(W,H)
