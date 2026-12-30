import re
from pathlib import Path
K='#1a1a1a';G='#6b6b6b';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BOX='#eef0f7';LN='#e9eef3';SEP='#dfe3ea'
def T(x,y,s,sz=14,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,rx=0):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}"/>'
def L(x1,x2,y,c=SEP):return f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{c}" stroke-width="1"/>'
def card(X,Y,title,cols,rows,note,hl=(),RH=30,boldc1=False):
    TW=sum(c[1] for c in cols);HH=30
    b=T(X,Y+18,title,16,700,NAVY)
    y=Y+30;top=y;b+=R(X,y,TW,HH,LN,6);cx=X
    for h,w,a in cols:b+=T(cx+12 if a=='start' else cx+w/2,y+20,h,12,700,NAVY,a);cx+=w
    y+=HH;b+=R(X,y,TW,RH*len(rows),'#fff');gstart=y
    for i,r in enumerate(rows):
        h=i in hl
        if h:b+=R(X+cols[0][1],y,TW-cols[0][1],RH,TBG)
        if r[0]!='':gstart=y
        cx=X+cols[0][1]
        for j,(v,(hd,w,a)) in enumerate(zip(r[1:],cols[1:])):
            b+=T(cx+12 if a=='start' else cx+w/2,y+RH/2+5,v,12.5,700 if h or (boldc1 and j==0) else 400,TS if h else K,a);cx+=w
        nxt=rows[i+1][0] if i+1<len(rows) else None
        if nxt!='':
            lab=[rows[k][0] for k in range(i+1) if rows[k][0]!=''][-1]
            b+=T(X+12,gstart+(y+RH-gstart)/2+5,lab,12.5,700,NAVY)
            if nxt is not None:b+=L(X,X+TW,y+RH)
        else:b+=L(X+cols[0][1],X+TW,y+RH,'#eef0f4')
        y+=RH
    b+=f'<rect x="{X}" y="{top}" width="{TW}" height="{y-top}" rx="6" fill="none" stroke="{SEP}"/>'
    b+=T(X,y+20,note,11.5,400,G)
    return b,y+20

C=500;X=6
b,e=card(X,0,'',[('지표',96,'start'),('의미',212,'start'),('예시',C-308,'start')],
[('Recall@K','정답을 맞힌 요청의 비율','2행 ÷ 3행 = 67%'),('NDCG@K','정답이 얼마나 위에 있는지','(1 + 0.63 + 0) ÷ 3 = 0.54'),
('EffCov@200','한 번이라도 맞힌 정답 아이템 비율','볼펜 1종 ÷ 정답 2종 = 50%'),('ExpCov@200','한 번이라도 추천된 아이템 비율','추천 3종 ÷ 전체 8종 = 38%')],'',RH=30)
y=e-20+14
b+=T(X,y+12,'예시: Test 3행 · 추천 2개씩 · 전체 아이템 8종 (중복은 아이템 ID 기준으로 제거)',11.5,400,G)
y+=22;w=(C-16)/3
for i,(a,l,ok) in enumerate([('볼펜',['볼펜','샤프'],1),('볼펜',['노트','볼펜'],1),('잉크',['샤프','노트'],0)]):
    x=X+i*(w+8)
    b+=R(x,y,w,50,'#f6f7f9',6)
    b+=T(x+10,y+20,f'정답 {a}',12,700,NAVY)+T(x+w-10,y+20,'맞힘' if ok else '못 맞힘',11.5,700,TS if ok else G,'end')
    r=' · '.join(f'<tspan font-weight="700" fill="{TS}">{k+1}위 {v}</tspan>' if v==a else f'{k+1}위 {v}' for k,v in enumerate(l))
    b+=T(x+10,y+40,r,12)
top=24;W=C+12;H=y+56-top
Path('i_metric_ex.html').write_text(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(p94.woff2);font-weight:400}}@font-face{{font-family:N;src:url(p97.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 {top} {W} {H}"><rect x="0" y="{top}" width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
Path('chars50.txt').write_text(''.join(sorted(set(re.sub(r'<[^>]+>','',b)+open('chars50.txt').read()))))
