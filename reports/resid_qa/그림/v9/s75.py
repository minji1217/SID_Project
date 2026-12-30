import re
from pathlib import Path
K='#1a1a1a';G='#6b6b6b';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BOX='#eef0f7';LN='#e9eef3';SEP='#dfe3ea'
def T(x,y,s,sz=14,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,rx=0):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}"/>'
def L(x1,x2,y,c=SEP):return f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{c}" stroke-width="1"/>'
allc=''
def card(name,title,cols,rows,note,hl=()):
    """cols: [(header,width,align)], rows: list of tuples; '' in first col = same group"""
    global allc
    X=20;TW=sum(c[1] for c in cols);W=TW+40;RH=32;HH=32
    b=T(X,32,title,17,700,NAVY)
    y=48;b+=R(X,y,TW,HH,LN,6);cx=X
    for h,w,a in cols:b+=T(cx+12 if a=='start' else cx+w/2,y+21,h,12.5,700,NAVY,a);cx+=w
    y+=HH;b+=R(X,y,TW,RH*len(rows),'#fff')
    gstart=y
    for i,r in enumerate(rows):
        h=i in hl
        if h:b+=R(X+cols[0][1],y,TW-cols[0][1],RH,TBG)
        cx=X
        for j,(v,(hd,w,a)) in enumerate(zip(r,cols)):
            if j==0:
                cx+=w;continue
            b+=T(cx+12 if a=='start' else cx+w/2,y+21,v,12.5,700 if (h or (j==1 and len(cols)>2 and cols[1][2]=='start' and name=='base')) else 400,TS if h else K,a);cx+=w
        nxt=rows[i+1][0] if i+1<len(rows) else None
        if r[0]!='':gstart=y
        if nxt!='' :
            lab=rows[[k for k in range(i+1) if rows[k][0]!=''][-1]][0]
            b+=T(X+12,gstart+(y+RH-gstart)/2+5,lab,12.5,700,NAVY)
            if nxt is not None:b+=L(X,X+TW,y+RH)
        else:b+=L(X+cols[0][1],X+TW,y+RH,'#eef0f4')
        y+=RH
    b+=f'<rect x="{X}" y="48" width="{TW}" height="{y-48}" rx="6" fill="none" stroke="{SEP}"/>'
    b+=T(X,y+22,note,12,400,G)
    H=y+38
    b=R(0,0,W,H,BOX,14)+b
    allc+=b
    Path(f'{name}.html').write_text(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(w4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(w7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">{b}</svg></body></html>')
card('e_data','Datasets',[('구분',90,'start'),('Industrial · Office',176,'middle'),('In-house',204,'middle')],
 [('데이터','Amazon Reviews','이커머스 광고 플랫폼'),('Head','Train 정답 12회 이상','클릭 80%를 차지하는 상위 아이템'),('Tail','Train 정답 1~6회','나머지 아이템'),('Tail 비중','아이템 54% · 학습량 20~22%','아이템 88.5%')],
 'Train 빈도로 나누고 평가 때 고정',hl=(3,))
card('e_base','Baselines',[('그룹',116,'start'),('모델',96,'start'),('특징',258,'start')],
 [('GR','RQ-VAE','잔차 양자화 3자리 SID'),('','TIGER','RQ-VAE SID + 충돌 코드'),('','OneRec','코드별 아이템 수 균형'),('Long-tail GR','CRAB','인기 코드 쪼개기'),('','Ghost','Head prefix + Tail 전용 코드'),('','SA²CRQ','Tail 아이템 코드 길이 늘리기')],
 '모두 같은 GR backbone · SID 방식이나 Tail 장치만 다름')
card('e_metric','Evaluation Metrics',[('지표',120,'start'),('의미',350,'start')],
 [('Recall@K','상위 K개 안에 정답이 있는 비율'),('NDCG@K','정답이 얼마나 위에 있는지'),('EffCov@200','정답 아이템 중 한 번이라도 맞힌 비율'),('ExpCov@200','전체 아이템 중 추천에 한 번이라도 나온 비율')],
 'K = 50 / 100 / 200 · All 요청과 Tail 요청을 따로 평가')
card('e_impl','Implementation Details',[('설정',150,'start'),('Industrial · Office',160,'middle'),('In-house',160,'middle')],
 [('parallel SID','6자리 × 16코드','8자리 × 300코드'),('Beam 폭 baseline','200','300'),('Beam 폭 ReSID','20','100'),('λ · β · r','0.5 · 0.4 · 3','0.5 · 0.4 · 3')],
 'λ 인기도 보정 · β 관심 점수 · r 허용 불일치 · 데이터별 튜닝 없음',hl=(2,))
Path('chars34.txt').write_text(''.join(sorted(set(re.sub(r'<[^>]+>','',allc)))))
