src=open('ed.py').read(); exec(src[:src.index("# 2 separate")])
n=10
def flow(L):
    return '<div class="fl">'+'<i>→</i>'.join(f'<div class="{c}"><b>{t}</b><span>{s}</span></div>' for t,s,c in L)+'</div>'
def tb(h,rows,hl=()):
    return '<div class="sc"><table><tr>'+''.join(f'<th>{x}</th>' for x in h)+'</tr>'+''.join(f'<tr{" class=hl" if i in hl else ""}>'+''.join(f'<td>{x}</td>' for x in r)+'</tr>' for i,r in enumerate(rows))+'</table></div>'
def key(a,b):
    f=lambda x,c:f'<div class="kb {c}"><b>{x[0]}</b><em>{x[1]}</em><span>{x[2]}</span></div>'
    return '<div class="ks">'+f(a,'a')+f(b,'b')+'</div>'
def card(id,t,k,q,body,eff,more,col): return f'<section class="card {col}" id="{id}"><div class="hd"><h2>{t}</h2><span>{k}</span></div><p class="q">{q}</p>{body}<div class="ef">{eff}</div><p class="more">더 보기: {more}</p></section>'
# overall picture
b=B(10,10,740,40,'레고 경찰서를 14일 전에 산 사용자 · inference timestamp 2013-12-15',LG,G,z=16)
b+=A(130,50,130,78)+A(380,50,380,78)
b+=B(10,80,240,74,'Cu','%s'%LB,b=1,z=20,sub='이 사용자가 언제 무엇을 샀나')+B(265,80,240,74,'Cv',LB,b=1,z=20,sub='다음에 많이 산 상품은 무엇인가')
b+=A(130,154,220,186)+A(385,154,295,186)
b+=B(90,188,335,66,'Context-integrated ID Generation',Y,'#C9B65A',b=1,z=17,sub='encoder가 읽고 decoder가 item ID를 만든다')
b+=A(257,254,257,286)+B(90,288,335,56,'후보 item ID + beam score','#fff',b=1,z=17)
b+=B(530,188,220,66,'최근 30일에 팔린 횟수',LG,G,z=16)+A(640,254,640,286,R)+B(530,288,220,56,'trend score',LR,R,b=1,z=18)
b+=A(257,344,340,378)+A(640,344,460,378,R)
b+=B(250,380,300,60,'final score → 추천',R,R,c='#fff',b=1,z=19)+T(565,415,'레고 소방차가 1위',16,R,1,'start')
b+=T(640,120,'Time-aware',16,N,1)+T(640,142,'Prompting',16,N,1)+T(640,365,'',14)
b+=T(20,410,'Trend-aware Inference',16,R,1,'start')
F0=S(450,b,'파란색은 입력에 넣는 것(Cu, Cv), 붉은색은 모델 밖에서 더하는 것(trend score)이다')
exec(src[src.index("# 7 repeat"):src.index("css='''")])
bar=''.join(T(200,24+i*40,t,16,'#1f2328',b_,'end')+f'<rect x="212" y="{8+i*40}" width="{v*16:.0f}" height="24" rx="4" fill="{c}"/>'+T(222+v*16,25+i*40,f'−{v}%',16,c if c!='#B5C1CF' else G,1,'start') for i,(t,v,c,b_) in enumerate([('Cu',20.8,R,1),('ε',8.0,'#B5C1CF',0),('Cv',3.6,N,1),('trend score',1.9,N,1)]))
F2=S(170,bar,'하나씩 뺐을 때 Recall@5가 떨어지는 정도 (Beauty, 상대값)')
D='<a href="GRUT_논문설명_최종.html%s">논문설명 %s</a>';E_='<a href="GRUT_실제예시_최종.html#%s">실제예시 %s</a>'
css='''*{box-sizing:border-box}body{margin:0;background:#fff;color:#1f2328;font:17px/1.7 -apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif;word-break:keep-all}main{max-width:880px;margin:auto;padding:34px 20px 60px}h1{font-size:28px;margin:0 0 4px}h2{font-size:22px;margin:0;color:#2F4B6B}main>h2{margin:44px 0 8px}h3{font-size:17px;margin:18px 0 4px}p{margin:8px 0}.g{color:#5d6875;font-size:15px}.q{color:#B8503A;font-size:18px;font-weight:700;margin:4px 0 10px}figure{margin:16px 0}.sc{overflow-x:auto}figure svg{width:100%;min-width:600px;height:auto;display:block}figcaption{text-align:center;color:#5d6875;font-size:15px;margin-top:6px}.so{background:#FCF6CF;border-radius:10px;padding:12px 16px;margin:16px 0}.card{border:1px solid #d5dce5;border-top:6px solid #2F4B6B;border-radius:12px;padding:18px 20px 12px;margin:22px 0}.card.r{border-top-color:#B8503A}.card.y{border-top-color:#C9B65A}.card.k{border-top-color:#5d6875}.hd{display:flex;flex-wrap:wrap;gap:4px 12px;align-items:baseline}.hd span{color:#5d6875;font-size:15px}.pr{background:#F3F6FA;border-radius:8px;padding:10px 14px;margin:10px 0}.ef{background:#F8EFEC;border-radius:8px;padding:8px 14px;margin:12px 0 6px}.more{font-size:14px;color:#5d6875}a{color:#2F4B6B}table{border-collapse:collapse;width:100%;margin:10px 0}th{color:#2F4B6B;border-bottom:2px solid #2F4B6B}td,th{padding:7px 8px;text-align:left;font-size:16px}td{border-bottom:1px solid #dde2e9}tr.hl td{background:#FBEEEA;font-weight:700}.ks{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0}.kb{border-radius:10px;padding:12px 14px;text-align:center;line-height:1.45}.kb.a{background:#DFE8F3;border:2px solid #2F4B6B}.kb.b{background:#F6DDD5;border:2px solid #B8503A}.kb b{display:block;font-size:20px;color:#2F4B6B}.kb.b b,.cb{color:#A8442F}.ca{color:#2F4B6B}.kb em{display:block;font-style:normal;font-weight:700;font-size:18px;margin:3px 0}.kb span{font-size:15px;color:#48525e}@media(max-width:560px){.ks{grid-template-columns:1fr}}.fl{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:12px 0}.fl div{flex:1 1 120px;border:1.5px solid #2F4B6B;border-radius:8px;padding:8px;text-align:center;line-height:1.4}.fl div.o{background:#F6DDD5;border-color:#B8503A}.fl b{display:block}.fl span{font-size:14px;color:#5d6875}.fl i{font-style:normal;color:#5d6875}@media(max-width:560px){.fl{flex-direction:column;align-items:stretch}.fl div{flex:none}.fl i{transform:rotate(90deg);text-align:center}}@media print{main{padding:0;max-width:none}.ks{grid-template-columns:1fr 1fr}.card{margin:14px 0}table{break-inside:avoid}figure svg{min-width:0}.card,figure,.so,tr,.pr,.ef{break-inside:avoid}h2,h3,.q{break-after:avoid}}'''
H=f'''<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GRUT 핵심 정리</title><style>{css}</style></head><body><main>
<h1>GRUT 핵심 정리</h1><p class="g">Enhancing Time Awareness in Generative Recommendation · EMNLP 2025 Findings<br>레고 예시의 숫자는 지어낸 값이고, 성능 숫자는 논문의 실험 결과다.</p>
<div class="so"><b>한 줄 요약.</b> generative recommendation은 산 <b>순서</b>만 봤다. GRUT는 <b>언제 샀는지</b>를 글로 적어 넣고, 추론할 때 <b>요즘 많이 팔리는지</b>를 점수로 더한다.</div>
<h2>왜 시간이 필요한가</h2>
{tb(['','곰인형','인형 옷','레고 경찰서','추천'],[['순서만 보면','1번째','2번째','3번째','인형이 2번이니 인형?'],['시간까지 보면','1 year ago','12 months ago','<b>14 days ago</b>','요즘 관심인 <b>레고</b>']],[1])}
<ul><li><b>관찰 1.</b> 두 구매 사이의 간격이 길수록 서로 다른 물건을 산다.</li><li><b>관찰 2.</b> 오랜만에 온 사용자일수록 기존 모델이 잘 못 맞힌다.</li></ul>
<h2>전체 흐름</h2>{F0}
<h2>모듈별 핵심</h2>
{card('id','item ID','학습 전에 한 번','상품을 어떤 토큰으로 부르나?',key(('hierarchical k-means','비슷한 상품끼리 묶기','큰 묶음에서 작은 묶음으로 계속 나눈다'),('TF-IDF','묶음마다 대표 토큰 1개','그 묶음에 유난히 자주 나오는 단어를 고른다'))+flow([('상품 글','제목 · 브랜드',''),('hierarchical k-means','비슷한 상품끼리 묶음',''),('TF-IDF','묶음마다 대표 토큰 1개',''),('item ID','토큰 5개','o')])+'<p>실제 예: 고무줄 팔찌 = <b>loom-bracelet-band-rainbow-step</b>. 5개가 모두 겹치는 상품에는 뒤에 숫자를 하나 붙인다.</p>','<b>핵심:</b> 번호가 아니라 <b>단어</b>라서, 사전학습된 T5가 뜻을 이미 어느 정도 안다. 만드는 방법은 앞선 논문 GRAM의 것이다.',E_%('s2a','2A'),'k')}
{card('cu','Cu · User-level Temporal Context','입력에 넣음','이 사용자는 언제 무엇을 샀나?',key(('absolute timestamp','Dec 1, 2013','산 날짜. 연말 · 계절 같은 때를 안다'),('target-relative interval','14 days ago','추천하는 날 − 산 날. 얼마나 최근인지 안다'))+'<p>산 상품마다 이 두 가지를 붙여 글로 적는다.</p><div class="pr">레고 경찰서 (<b class="ca">Dec 1, 2013</b>, <b class="cb">14 days ago</b>), 인형 옷 (<b class="ca">Dec 20, 2012</b>, <b class="cb">12 months ago</b>), 곰인형 (<b class="ca">Dec 10, 2012</b>, <b class="cb">1 year ago</b>)</div><h3>왜 “아이템 사이의 간격”이 아니라 “추천하는 날까지의 간격”인가</h3>'+tb(['Cu에 적는 방법','레고를 산 다음 날 추천','1년 뒤 추천','구별'],[['relative interval<br>(아이템 사이)','인형 옷 → 346일 → 레고','인형 옷 → 346일 → 레고','안 됨'],['target-relative interval<br>(추천하는 날까지)','레고 1일 전','레고 365일 전','<b>됨</b>']],[1]),'<b>빼면</b> Recall@5가 Beauty −20.8%, Toys −24.2%. <b>가장 중요한 모듈이다.</b>',D%('#method','5.1')+' · '+E_%('s1','1~2번'),'')}
{card('cv','Cv · Item-level Transition Context','입력에 넣음','다른 사람들은 이 상품 다음에 무엇을 샀나?',key(('time-decaying weight','5일 0.995 · 400일 0.8','두 상품을 산 간격이 짧을수록 크게 센다'),('top-k neighboring items','레고 소방차','weight의 합이 가장 큰 상품 1개만 쓴다'))+'<div class="pr">After 레고 경찰서, users often buy: <b>레고 소방차</b></div>'+'<h3>만드는 순서</h3>'+flow([('쌍 모으기','모든 사용자의 Train에서<br>먼저 산 것 → 나중 산 것',''),('weight 주기','간격이 짧을수록 크게',''),('더해서 비교','소방차 2.70<br>기차 1.96',''),('1위만 글로','최근 산 상품 2개에<br>1개씩','o')])+'<p>모든 상품의 표를 <b>학습 전에 미리</b> 만들어 두고, 여기서 찾아 쓴다. 간격은 순위를 정할 때만 쓰고 글에는 적지 않는다.</p>','<b>빼면</b> Beauty −3.6%, Toys −1.8%. 도움은 되지만 작다.',D%('#method','5.2')+' · '+E_%('s3','3번'),'')}
{card('gen','Context-integrated ID Generation','모델 계산','Cu와 Cv를 함께 보고 item ID를 어떻게 만드나?',key(('ε = 0.01','Cv를 작게 만들어 합침','다른 사람들의 기록이 이 사용자의 기록을 덮지 않게 한다'),('cross-attention','decoder가 합친 것을 봄','토큰을 만들 때마다 필요한 곳을 본다'))+flow([('encoder','Cu와 Cv를 따로 읽음',''),('context-type embedding','어느 쪽인지 표시',''),('Cv × 0.01 (ε)','이 사용자의 기록을<br>덮지 않게',''),('decoder','한 토큰씩 만듦','o')])+f7,'<b>핵심:</b> encoder는 한 번 읽고, decoder는 그것을 보며 여러 번 쓴다. <b>ε을 쓰지 않으면</b> Beauty −8.0%, Toys −4.8%.',D%('#encoder-decoder','5.3 그림')+' · '+E_%('s4','4번'),'y')}
{card('trend','Trend-aware Inference','모델 밖 · 추론할 때만','요즘 많이 팔리는 상품인가?',key(('trend score','최근 30일에 팔린 횟수','많이 팔린 상품일수록 크다'),('final score','beam score + λ × trend score','이 점수로 순위를 다시 정한다'))+'<div class="pr">trend score = log(팔린 횟수 ÷ 가장 많이 팔린 상품의 횟수 + 1) &nbsp;(Toys: λ = 0.4)</div>'+tb(['후보','beam score','최근 30일','trend score','final score','순위'],[['레고 보관함','−1.10','5번','0.05','−1.08','1위 → 2위'],['레고 소방차','−1.25','60번','0.47','−1.06','2위 → 1위']],[1])+'<p class="g">가장 많이 팔린 상품은 100번이라고 하자.</p><p>item trend는 학습이 끝난 뒤에도 바뀐다. 밖에서 더하면 <b>다시 학습하지 않고</b> 횟수만 새로 세면 된다. beam search가 만들지 않은 상품은 추가할 수 없다.</p>','<b>빼면</b> Beauty −1.9%, Toys −1.4%. 가장 작다.',D%('#method','5.4')+' · '+E_%('s6','6~7번'),'r')}
<h2>세 가지 시간 정보 비교</h2>
{tb(['','Cu','Cv','trend score'],[['누구의 기록','이 사용자','모든 사용자','모든 사용자'],['보는 시간','산 날 ~ 추천하는 날','먼저 산 날 ~ 나중 산 날','최근 N일'],['알려 주는 것','지금의 관심','다음에 살 만한 상품','지금의 item trend'],['넣는 곳','encoder 입력','encoder 입력','beam score에 더함'],['모델이 학습하나','쓰는 법을 학습','쓰는 법을 학습','학습하지 않음']])}
<h2>결과</h2>
{tb(['Recall@5','Beauty','Toys','Sports','Yelp'],[['TIGER','0.0352','0.0274','0.0176','0.0164'],['GRAM','0.0641','0.0705','0.0375','0.0476'],['GRUT','0.0740','0.0769','0.0427','0.0488'],['가장 좋은 기존 모델보다','+15.4%','+9.1%','+12.7%','+2.6%']],[2])}
<p class="g">향상은 상대값이다. Yelp의 +2.6%는 통계적으로 뚜렷하지 않다. Sports에서 가장 좋은 기존 모델은 HORAE(0.0379)다.</p>{F2}
<p class="g">나머지가 모두 있을 때 하나만 뺀 결과라서, 서로 더하면 안 된다.</p>
<h3>실제 사용자 한 명 (논문 표 13)</h3><p>레고 정리함을 막 산 사용자의 정답은 고무줄 팔찌였다. trend score를 더하자 순위가 <b>5위 → 1위</b>로 올랐다. (이 표만 λ = 0.5)</p>
<h2>한계와 우리 연구</h2>
<ul><li><b>λ가 모두에게 같다.</b> trend를 따르는 사람과 아닌 사람을 구분하지 않는다. (저자가 밝힌 한계)</li><li><b>Cv의 표에 미래 기록이 섞일 수 있다.</b> 날짜로 자르지 않는다. (코드에서 확인)</li><li><b>새 상품이 계속 나오는 상황은 다루지 않는다.</b> 뉴스에서는 큰 차이다. (해석)</li></ul>
{tb(['GRUT','우리 모델의 지금 상태'],[['Cu','<b>없음.</b> 읽은 순서만 본다 → 가장 먼저 해 볼 만한 것'],['Cv','없음. 정답이 거의 새 기사라 기사끼리는 세기 어렵다'],['trend score','<b>이미 비슷한 것이 있음</b> (직전 12시간 클릭 수)']],[0])}
</main></body></html>'''
open('/home/user/SID_Project/reports/GRUT_핵심정리.html','w',encoding='utf8').write(H)
