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

allc=''
def out(name,cols,rows,note,hl=()):
    global allc
    b,e=card(6,0,'',cols,rows,note,hl,RH=30)
    W=sum(c[1] for c in cols)+12;top=24;H=(e+8 if note else e-14)-top
    allc+=b
    Path(name+'.html').write_text(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(p94.woff2);font-weight:400}}@font-face{{font-family:N;src:url(p97.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 {top} {W} {H}"><rect x="0" y="{top}" width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
C=485
out('i_metric',[('지표',110,'start'),('의미',C-110,'start')],[('Recall@K','상위 K개 안에 정답이 있는 요청(test 행)의 비율'),('NDCG@K','정답이 얼마나 위에 있는지'),('EffCov@200','정답 아이템 종류 중 한 번이라도 맞힌 비율'),('ExpCov@200','전체 아이템 종류 중 추천에 한 번이라도 나온 비율')],'')
out('i_impl',[('설정',140,'start'),('Industrial · Office',(C-140)/2,'middle'),('In-house',(C-140)/2,'middle')],[('parallel SID','6자리 × 16코드','8자리 × 300코드'),('Beam 폭 baseline','200','300'),('Beam 폭 ReSID','20','100'),('λ · β · r','0.5 · 0.4 · 3','0.5 · 0.4 · 3')],'λ 인기도 보정 · β 관심 점수 · r 허용 불일치 · 데이터셋별 튜닝 없음',(2,))
Path('chars50.txt').write_text(''.join(sorted(set(re.sub(r'<[^>]+>','',allc)))))
