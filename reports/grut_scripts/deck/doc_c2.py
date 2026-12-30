import sys
out=sys.argv[1]; sys.argv=["x","/dev/null"]
exec(open("build.py").read())
B=[]
from datetime import date as DT,timedelta as TD
D0=[DT(2012,3,1),DT(2012,1,10),DT(2011,6,1),DT(2012,5,2),DT(2012,7,1),DT(2011,9,5)]
def sec(id,t,q,body): B.append((id,t,f'<section id="{id}"><h2>{t}</h2><p class="q1">{q}</p>{body}</section>'))
def flow(*x):
    o=[]
    for i,(a,b,c) in enumerate(x):
        if i:o.append('<div class="ar">→</div>')
        o.append(f'<div class="box {c}"><b>{a}</b><span>{b}</span></div>')
    return '<div class="flow">'+"".join(o)+'</div>'
def t(*a,**k): return '<div class="sc">'+tb(*a,**k)+'</div>'
def fig(x,c): return f'<figure>{x}<figcaption>{c}</figcaption></figure>'
so=lambda x:f'<div class="so">{x}</div>'
note=lambda x:f'<div class="note">{x}</div>'

sec("intro","1. Introduction","생성형 추천은 무엇이고, 무엇을 놓치고 있나?",'''
<h3>생성형 추천 (GR, Generative Recommendation)</h3>
<p><span class=tgt1>논문</span> 기존 추천은 아이템마다 점수를 매겨 순위를 정한다. 생성형 추천은 사용자가 산 아이템을 문장처럼 읽고, <b>다음 아이템의 ID를 한 토큰씩 만들어 낸다.</b></p>
<h4>“텍스트-투-텍스트 생성 문제”란?</h4>
<p><span class=tgt1>논문</span> 논문은 생성형 추천을 텍스트-투-텍스트 생성 문제라고 소개한다. <b>글을 넣으면 글이 나온다</b>는 뜻이다. 번역과 비슷하다.</p>'''+
t(["","넣는 글","나오는 글"],[["번역","나는 학교에 간다","I go to school"],["GRUT의 추천","레고 경찰서, 인형 옷을 산 사람이 다음에 살 것은?","레고-소방-차 (상품의 단어 ID)"]])+
f'''<p><span class=tgt4>해석</span> 모든 생성형 추천이 글을 쓰는 것은 아니다. TIGER와 우리 모델은 SID 번호를 넣고 SID 번호를 만든다. 넓게 말하면 <b>토큰을 넣고 다음 아이템의 ID를 토큰으로 만드는 문제</b>이고, 토큰은 단어일 수도 번호일 수도 있다.</p>
<h4>GRUT와 우리 모델의 차이 <span class=tgt6>우리 모델</span></h4>'''+
t(["","GRUT","우리 모델"],[["입력","“레고 경찰서 (14 days ago) …” 같은 <b>단어</b>","(12, 305, 41) 같은 <b>SID 번호</b>"],["출력","단어로 된 ID","SID (c1 → c2 → c3)"],["시작 상태","글로 사전학습된 T5-small","T5와 구조만 같고 무작위 값"],["학습","구매 기록으로 이어서 학습 (<b>파인튜닝</b>)","클릭 기록으로 <b>처음부터 학습</b>"],["토큰의 뜻","단어의 쓰임을 미리 앎","모름. 번호의 뜻도 학습하며 배움"]])+
f'''<p class="g">SID 숫자는 예시. 우리도 기사 글을 쓰지만 SID를 만들 때만 쓴다: 기사 글 → 벡터 → RQ-VAE → SID → Transformer(SID만 봄)</p>
<h3>놓치는 것: 시간</h3>
<p><span class=tgt1>논문</span> 생성형 추천의 입력에는 산 <b>순서</b>만 있다. 그래서 어제 산 것과 1년 전에 산 것이 똑같이 보인다. 이 글에서는 다음 사용자를 끝까지 따라간다.</p>
<div class="ex"><div class="tl"><span class="chip">곰인형</span><i>2012-12-10</i><span class="chip">인형 옷</span><i>2012-12-20</i><span class="chip r">레고 경찰서</span><i>2013-12-01</i><span class="chip k">오늘 2013-12-15 → ?</span></div>
<p><b>순서만 보면</b> 인형이 2번, 레고가 1번이다 → 인형을 추천하기 쉽다.<br><b class="red">시간까지 보면</b> 인형은 1년 전이고 레고는 2주 전이다 → 레고를 추천한다. 정답은 <b>레고 소방차</b>다.</p><p class="g"><span class=tgt5>예시</span> 설명용으로 지어낸 사용자. 뒤에 나오는 이 사용자의 숫자도 모두 예시다.</p></div>
<h3>기존 연구들</h3>'''+t(["","예","시간을 보나","ID를 생성하나"],[["시간을 쓰는 추천","TiSASRec · HM4SR · HORAE","O","X"],["생성형 추천","TIGER · LC-Rec · GRAM","X","O"],["<b>GRUT (이 논문)</b>","","O","O"]],(2,))+
'''<h3>논문이 말하는 기여 네 가지</h3>'''+
t(["기여 <span class=tgt1>논문</span>","쉽게 말하면","확인해 보면 <span class=tgt4>해석</span>"],[
["<b>(i) 시간을 생성형 추천에 처음 넣음</b>","산 순서뿐 아니라 언제 샀는지도 보게 했다","시간이 중요하다는 근거는 충분하다. “최초”는 저자도 “우리가 아는 한”이라고 했고, 따로 확인하지 않았다"],
["<b>(ii) Time-aware Prompting</b>","시간을 글로 적어 넣는다<br>사용자: “레고 경찰서 (14일 전)”<br>아이템: “레고 경찰서 다음에는 레고 소방차”","사용자 쪽을 빼면 21~24%, 아이템 쪽을 빼면 2~4% 떨어진다"],
["<b>(iii) Trend-aware Inference</b>","재학습 없이, 추천할 때 최근 유행을 점수로 더한다","빼면 1~2% 떨어진다. 유행 점수는 날짜마다 새로 계산하지만 λ는 모든 사용자에게 같다"],
["<b>(iv) 네 데이터에서 모두 1위</b>","Recall@5 최대 15.4%, NDCG@5 최대 14.3% 향상","가장 좋은 데이터의 상대값이다. Yelp는 2.6%이고 통계적으로 뚜렷하지 않다"]],left=3)+
'''<p class="g">떨어지는 비율은 Beauty와 Toys의 Recall@5 상대값이다(6.3).</p>
<p><span class=tgt2>실험 결과</span> 15.4%는 Beauty의 값이다. (0.0740 − 0.0641) ÷ 0.0641 = 15.4%. 100명 중 6.4명을 맞히던 것이 7.4명이 된 것이라, 실제 차이는 약 1%다.</p>''')

sec("moti","2. Motivation","시간을 그냥 넣으면 되지 않나? 왜 어려운가?",'''
<p><span class=tgt1>논문</span></p><ol><li><b>시간 정보의 종류가 여러 가지다.</b> “12월 1일”은 계절을 알려 주고, “14일 전”은 얼마나 최근인지 알려 준다.</li>
<li><b>범위도 여러 가지다.</b> 한 사용자의 기록, 여러 사용자가 함께 보이는 구매 흐름, 지금의 유행이 모두 시간 정보다.</li>
<li><b>GRUT가 쓰는 T5는 글을 읽는다.</b> 기존처럼 시간을 벡터로 넣는 대신 글로 바꿔 줄 방법이 필요하다.</li></ol>'''+
so("<b>핵심 연구 질문</b><br>여러 종류의 시간 정보를 생성형 추천에 넣으면 다음 아이템을 더 잘 맞히는가?"))

sec("obs","3. Observation","시간이 정말 중요한가? 데이터에서 먼저 확인한다.",'''
<h3>관찰 1. 오래 지날수록 다른 물건을 산다</h3><p><span class=tgt1>논문</span> 한 사용자가 연달아 산 두 아이템이 의미로 얼마나 비슷한지 쟀다.</p>
<ol><li>상품의 제목 · 브랜드 · 카테고리 글을 NVEmbed(글을 벡터로 바꾸는 언어 모델)에 넣어 벡터로 만든다. Yelp는 이름 · 도시 · 카테고리를 쓴다.</li><li>연달아 산 두 아이템의 벡터가 얼마나 비슷한지 계산한다.</li><li>두 구매 사이의 간격(일)별로 묶어 비교한다.</li></ol>'''+
fig(line(),"연달아 산 두 아이템의 의미 유사도 (Beauty). 논문 그림 6을 눈으로 읽은 어림값")+
'''<p><span class=tgt2>실험 결과</span> 네 데이터 모두 간격이 길수록 덜 비슷하다.</p>
<p><span class=tgt4>해석</span> 시간이 지나면 <b>관심사가 바뀔 수 있다는 것을 뒷받침한다.</b> 다만 관심사를 직접 잰 것은 아니므로 증명은 아니다. 필요한 물건을 이미 사서 다른 종류를 샀을 수도 있다.</p>
<h3>관찰 2. 오랜만에 온 사용자일수록 맞히기 어렵다</h3>
<p><span class=tgt1>논문</span> 정답을 사기 <b>바로 전 구매로부터 며칠이 지났는지</b>에 따라, 모델이 얼마나 잘 맞히는지 비교했다.</p>
<h4>STEP 1. 사용자마다 간격을 구한다 <span class=tgt1>논문</span></h4>
<p>사용자가 실제로 마지막에 산 것을 가려 두고 모델이 맞히게 한다. 가려 둔 것이 정답이다.</p>'''+
t(["산 것","날짜","역할"],[["곰인형","2012-12-10","모델이 보는 기록"],["인형 옷","2012-12-20","모델이 보는 기록"],["레고 경찰서","2013-12-01","모델이 보는 기록 중 가장 최근 것"],["레고 소방차","2013-12-15","정답 (가려 둠)"]],(2,3))+
'''<p>간격 = 정답을 산 날(12월 15일) − 바로 전에 산 날(12월 1일) = <b>14일</b></p>
<h4>STEP 2. 간격에 따라 사용자를 세 그룹으로 나누고, 따로 채점한다</h4>'''+
t(["그룹","간격 예시","사용자 수","TiSASRec","HM4SR"],[["짧음","3일 만에 또 삼","9,719명","0.091","0.079"],["중간","한 달 만에 삼","5,052명","0.051","0.050"],["긺","반년 만에 삼","7,592명","0.014","0.028"]],(2,))+
'''<p class="g">Beauty Recall@5 (추천 5개 안에 정답이 있는 사용자의 비율). 점수는 논문 그림 3을 눈으로 읽은 어림값이다. 간격은 지어낸 예시이며, 그룹을 나눈 실제 날짜 기준은 논문에 없다.</p>
<p><span class=tgt2>실험 결과</span> TiSASRec은 짧은 그룹에서 100명 중 약 9명을 맞히지만, 긴 그룹에서는 <b>약 1명</b>만 맞힌다. TiSASRec과 HM4SR은 이미 시간 정보를 쓰는 모델인데도 크게 떨어진다.</p>
<p><span class=tgt4>해석</span> 3일 전에 레고를 샀다면 지금도 레고에 관심이 있을 가능성이 크다. 반년 전이라면 그사이 관심이 바뀌었을 수 있다. 논문도 관심사 변화로 설명하지만, 다른 원인과 나누어 확인하지는 않았다.</p>'''+
so("산 순서만으로는 부족하다. <b>얼마나 지났는지</b>를 모델이 알아야 한다."))

sec("key","4. Key Idea","그래서 GRUT는 무엇을 하나?",'''
<p><span class=tgt1>논문</span> 핵심은 <b>“언제”에 대한 힌트 세 가지</b>를 모델에 주는 것이다. 힌트마다 답하는 질문이 다르다.</p>'''+
t(["","답하는 질문","누구의 기록","예시 사용자에게는"],[["<b>① 사용자 시간</b>","<b>추천하는 시점</b>에 어떤 관심을 볼까?","이 사용자 한 명","인형은 1년 전, 레고는 14일 전 → 지금은 레고"],["<b>② 아이템 이동</b>","레고 경찰서 <b>다음에는</b> 보통 무엇을 사나?","모든 사용자","레고 소방차를 가장 많이 삼"],["<b>③ 유행</b>","<b>요즘</b> 무엇이 많이 팔리나?","모든 사용자의 최근 30일","레고 소방차가 60번 팔림"]])+
'''<h3>왜 세 가지가 모두 필요한가</h3>
<p><span class=tgt4>해석</span> 세 정보가 서로 무엇을 채워 주는지 예시로 풀면 이렇다.</p>
<h4>①만 있으면: 다음에 살 만한 것의 힌트가 부족하다</h4>
<p>“레고 경찰서(14일 전), 인형 옷(12달 전), 곰인형(1년 전)”을 보면 <b>지금은 레고에 관심이 있다</b>는 것을 안다. 하지만 소방차일지, 기차일지, 보관함일지는 알기 어렵다. 이때 ②가 “레고 경찰서 다음에는 <b>소방차</b>를 많이 산다”고 알려 준다.</p>
<h4>②만 있으면: 그 구매가 얼마나 오래된 것인지 모른다</h4>
<p>②의 글에는 날짜가 없다. 그래서 아래 두 사람에게 똑같은 글이 나온다.</p>'''+
t(["","레고 경찰서를 산 때","②가 주는 글","소방차 추천은?"],[["사용자 A","14일 전","레고 경찰서 다음에는 소방차","좋은 추천"],["사용자 B","2년 전","레고 경찰서 다음에는 소방차","관심이 바뀌었을 수 있음"]])+
'''<p>이때 ①이 “14일 전”인지 “2년 전”인지 알려 준다.</p>
<h4>①과 ②만 있으면: 학습 뒤에 바뀐 인기를 모른다</h4>
<p>레고 소방차는 원래 있던 상품인데, 학습이 끝난 뒤 갑자기 많이 팔리기 시작했다고 하자. 모델은 이 변화를 모른다. 그래서 ③이 <b>기존 상품의 최근 인기</b>를 알려 준다. 처음 나온 상품을 추천하게 해 주는 방법은 아니다.</p>'''+
so("①은 <b>이 시점에 어떤 관심을 볼지</b>, ②는 <b>그 뒤에 많이 산 것</b>, ③은 <b>요즘 많이 팔리는 것</b>을 알려 준다.")+
'''<p class="g">①만으로 전혀 못 맞힌다는 뜻은 아니다. 모델은 학습하면서 다른 사람의 구매도 보기 때문이다. 실제로 ②를 뺀 모델도 성능이 조금만 낮다(6.3).</p>
<h3>넣는 자리가 다르다 <span class=tgt1>논문</span></h3>'''+
t(["","어디에","어떤 모양으로","언제"],[["① ②","모델이 읽는 <b>글</b>","“레고 경찰서(14일 전) …”<br>“레고 경찰서 다음에는 레고 소방차를 많이 산다”","학습 + 추론"],["③","모델이 낸 <b>점수</b>","모델 점수 + 0.4 × 유행 점수","추론만"]])+
flow(("① + ② 글","입력",""),("T5 encoder","두 글을 따로 읽음","w"),("T5 decoder","후보와 점수","w"),("③ 유행 점수","후보 점수에 더함","o"),("최종 순위","상위 K개 추천","w"))+
'''<h3>예시 사용자로 따라가면 <span class=tgt5>예시</span></h3>
<ol><li>①과 ②를 글로 만든다.</li><li>encoder가 두 글을 <b>따로</b> 읽는다. ②는 0.01배로 줄여서, 남들의 흐름이 이 사람의 기록을 덮지 않게 한다.</li><li>decoder가 후보를 만들고 점수를 매긴다. 이때는 레고 보관함이 1위다.</li><li>유행 점수를 더하면 레고 소방차가 1위가 된다.</li></ol>'''+
t(["후보","모델 점수","+ 0.4 × 유행 점수","최종 점수","순위"],[["레고 보관함","−1.10","+ 0.4 × 0.05","−1.08","1위 → 2위"],["레고 소방차","−1.25","+ 0.4 × 0.47","−1.06","2위 → <b>1위</b>"]],(1,))+
'''<p class="g">점수는 설명용 예시. 유행 점수를 구하는 방법은 5.4에서 설명한다.</p>'''+
note("<span class=tgt1>논문</span> <b>왜 ③만 따로 더하나?</b> 유행은 계속 바뀐다. 모델에 넣고 배우게 하면 유행이 바뀔 때마다 다시 학습해야 한다. 밖에서 더하면 최근 등장 횟수만 새로 세면 된다."))

sec("method","5. Proposed Method","각 단계가 예시 사용자에게 어떻게 계산되나?",'''
<h3 class="m">5.1. 사용자 시간 정보 <small>User-level Temporal Context</small></h3>
<p><span class=tgt1>논문</span> 산 아이템마다 <b>날짜</b>와 <b>추천 시점부터 며칠 전</b>인지를 글로 붙인다. 어떤 구매를 더 중요하게 볼지는 모델이 학습한다.</p>
<h4>“추천 시점”은 언제인가</h4>
<p><span class=tgt3>코드 확인</span> 진짜 실시간이 아니다. 과거 기록으로 문제를 만들고, <b>문제마다 정답을 산 날짜를 “지금”으로 둔다.</b> 한 사람의 기록에서 문제가 여러 개 나오고, 문제마다 “지금”이 다르다.</p>'''+
t(["학습 문제","정답","“지금”","모델이 보는 기록"],[["문제 1","인형 옷","2012-12-20","곰인형 (<b>10일 전</b>)"],["문제 2","레고 경찰서","2013-12-01","인형 옷 (346일 전) · 곰인형 (<b>356일 전</b>)"]])+
'''<p>같은 곰인형이 문제 1에서는 10일 전, 문제 2에서는 356일 전이 된다. 단계마다 “지금”은 이렇게 다르다.</p>'''+
t(["단계","GRUT의 “지금”","우리 뉴스라면 <span class=tgt6>우리 모델</span>"],[["학습","문제마다 정답을 산 날짜 (과거)","문제마다 그 노출의 시각 (과거)"],["평가","가려 둔 마지막 구매의 날짜 (과거)","평가할 노출의 시각 (과거)"],["실제 서비스","진짜 지금 이 순간","기사 목록을 보여 주는 순간"]])+
'''<h4>STEP 1. “지금”에서 산 날짜를 빼고, 글로 바꾼다</h4>
<p>아래는 마지막 구매(레고 소방차)를 맞히는 문제다. “지금”은 2013-12-15이다.</p>'''+
t(["아이템","산 날짜","간격","글"],[["곰인형","2012-12-10","370일","1 year ago"],["인형 옷","2012-12-20","360일","12 months ago"],["레고 경찰서","2013-12-01","14일","14 days ago"]],(2,))+
'''<p class="g"><span class=tgt3>코드 확인</span> 30일부터는 달, 365일부터는 해로 적는다.</p>
<h4>STEP 2. 한 문장으로 잇는다 <span class=tgt1>논문</span></h4><div class="pr"><b class="nv">The current date is Dec 15, 2013.</b> What would the user purchase after <b class="red">레고 경찰서 (Dec 1, 2013, 14 days ago)</b>, 인형 옷 (Dec 20, 2012, 12 months ago), 곰인형 (Dec 10, 2012, 1 year ago) ?</div>
<p>최근 것을 앞에 두는 이유는, 글이 너무 길어 잘릴 때 옛 기록이 잘리게 하려는 것이다.</p>
<h4>핵심: 최근 것에 무조건 큰 점수를 주는 방법이 아니다</h4>
<p><span class=tgt1>논문</span> “최근일수록 크게”라는 규칙은 정해 두지 않는다. 시간을 글로 알려 주고, <b>추천 시점에 따라 단기 관심과 장기 관심 중 무엇을 더 볼지 모델이 배우게 한다.</b></p>'''+
t(["묻는 시점","마지막 구매로부터","더 보는 관심","추천"],[["소피아 인형을 산 날","0일","단기: 방금 산 것","소피아 인형들"],["6개월 뒤","약 6개월","장기: 전에 여러 번 산 것","RC 헬기 · 배터리"]])+
f'''<p class="g"><span class=tgt2>실험 결과</span> 논문의 실제 사례(Toys, 표 12). RC 헬기 부품을 여러 번 사고 마지막에 소피아 인형을 산 사용자다. <br><span class=tgt4>해석</span> 최근 것에 고정된 점수를 주는 방법이라면 6개월 뒤에도 소피아 인형을 가장 크게 봤을 것이다.</p>
<h4>단기와 장기는 어떻게 구분하나</h4>
<p><span class=tgt1>논문</span> <span class=tgt3>코드 확인</span> <b>따로 나누지 않는다.</b> “30일 안이면 단기” 같은 기준도, 단기용 · 장기용 모델도 없다. 모든 기록을 시간과 함께 한 글로 넣는다.</p>
<p><span class=tgt4>해석</span> 단어를 만들 때마다 decoder가 어떤 기록을 얼마나 볼지 비율을 정한다(attention). 이 비율이 “며칠 전”이라는 글에 따라 달라지도록 학습된다. 비율이 최근 기록에 몰리면 단기 관심을, 예전에 여러 번 산 것에 퍼지면 장기 관심을 본 셈이다.</p>'''+
t(["묻는 시점","소피아 인형","RC 헬기 용품들","결과"],[["방금 샀을 때","less than an hour ago → <b>70%</b>","10 months ago → 30%","소피아 추천"],["6개월 뒤","6 months ago → 30%","1 year ago, 여러 개 → <b>70%</b>","RC 헬기 추천"]])+
f'''<p class="g"><span class=tgt5>예시</span> 비율은 지어낸 값이다. 논문은 추천 결과가 달라지는 것만 보여 주고, 이 비율을 재지는 않았다.</p>
<ul><li><b>묻는 시점</b>은 “언제 추천하나”이다. 산 물건은 똑같고 “지금” 날짜만 다르다. “6개월 뒤”는 소피아 인형을 산 뒤 아무것도 안 사다가 6개월 뒤에 다시 왔다는 뜻이다.</li>
<li><b>RC가 더 오래됐는데 왜 더 보나.</b> <span class=tgt4>해석</span> RC가 오래돼서가 아니다. 6개월이 지나면 소피아 인형도 “방금 산 것”이 아니게 된다. 그러면 1번 산 소피아보다 여러 번 산 RC가 더 큰 힌트가 된다.</li>
<li><b>6개월은 정해진 기준이 아니다.</b> 논문이 보여 준 사용자 한 명의 사례다. 며칠 전에, 무엇을, 몇 번 샀는지에 따라 사람마다 다를 수 있다.</li></ul>
<h4>상품이 다 다른데, 같은 종류인지 어떻게 아나</h4>
<p><span class=tgt3>코드 확인</span> 상품마다 ID는 다르지만 <b>비슷한 상품은 앞 단어가 같은 경우가 많다.</b> 아래는 이 사용자가 산 것의 실제 ID다(공개 데이터).</p>'''+
t(["산 것","산 날","단어 ID"],[["헬기 부품","2013-01-16","<b>helicopter</b>-blade-spare-main-balance"],["배터리 보호 가방","2013-02-18","<b>helicopter</b>-lip-guard-silver-size"],["RC 헬기","2013-02-18","<b>helicopter</b>-2.4-propel-ler-resistance"],["전압 측정기","2013-02-18","<b>helicopter</b>-voltage-alarm-cell-0."],["배터리 5개 묶음","2013-02-18","<b>helicopter</b>-91-upgraded-version-battery"],["RC 헬기 (다른 것)","2013-05-03","<b>helicopter</b>-91-zone-channel-rot"],["소피아 인형","2013-12-30","ney-so-talking-kindness-am"]],(6,))+
f'''<p><span class=tgt4>해석</span> 7개 중 6개가 helicopter로 시작한다. 그래서 상품이 달라도 “헬기 종류를 6번 샀다”고 볼 수 있다. 의미 없는 번호를 하나씩 붙였다면 알기 훨씬 어렵다. 우리 SID도 같은 원리다. 다른 기사라도 c1(카테고리)이나 c2(사건)가 같으면 비슷한 기사로 볼 수 있다.</p>
<h4>T5는 “14 days ago”와 “1 year ago”의 차이를 이미 아나?</h4>
<p><span class=tgt4>해석</span> days, year 같은 단어의 쓰임은 사전학습에서 미리 배웠다. 그 시간을 <b>추천에 어떻게 쓸지는 파인튜닝하며 배운다.</b> 14와 365를 계산해 비교하는 것이 아니라, 많은 구매 기록에서 패턴을 익힌다. 두 단계가 각각 얼마나 도움이 됐는지는 논문에서 따로 재지 않았다.</p>
<h4>왜 “아이템 사이 간격”만으로는 부족한가</h4>
<p><span class=tgt4>해석</span> 아이템 사이 간격만 적으면 “인형 옷을 사고 346일 뒤에 레고를 샀다”까지만 안다. 추천 시점이 그 레고를 산 다음 날인지 1년 뒤인지는 모른다. “추천 시점부터 며칠 전”으로 적으면 알 수 있다.</p>'''+
note('<span class=tgt1>논문</span> <span class=tgt3>코드 확인</span> <b>평가할 때 “오늘”은 정답을 산 날짜다.</b> 예시의 12월 15일도 레고 소방차를 실제로 산 날이다. 무엇을 샀는지는 알려 주지 않지만, <b>언제 샀는지는 알려 준 상태</b>에서 맞히는 것이다.<br><span class=tgt4>해석</span> 실제 서비스에서는 사용자가 접속한 시각을 쓰게 되는데, 그날 살지는 알 수 없다. 그래서 실제 성능은 이 평가와 다를 수 있다.')+
'''<h3 class="m">5.2. 아이템 이동 정보 <small>Item-level Transition Context</small></h3>
<p><span class=tgt1>논문</span> 한 사람의 기록만으로는 레고 경찰서 다음에 무엇이 어울리는지 알기 어렵다. 그래서 모든 사용자의 Train 기록에서 <b>“이것 다음에 많이 산 것”</b>을 찾는다.</p>
<h4>STEP 1. 순서가 있는 모든 쌍을 모은다</h4>
<p><span class=tgt1>논문</span> <span class=tgt3>코드 확인</span> 바로 다음에 산 것만 쓰지 않는다. 한 사용자의 Train 기록에서 <b>먼저 산 것 → 나중에 산 것</b>을 모두 짝짓는다.</p>'''+
t(["한 사용자의 기록","만들어지는 쌍"],[["곰인형 → 인형 옷 → 레고 경찰서","곰인형 → 인형 옷<br><b>곰인형 → 레고 경찰서</b> (바로 다음이 아니어도 포함)<br>인형 옷 → 레고 경찰서"]])+
'''<h4>STEP 2. 쌍마다 간격에 따라 무게를 준다</h4>
<p>이제 <b>레고 경찰서</b>를 기준으로 본다. 여러 사용자가 레고 경찰서를 산 <b>뒤에</b> 무엇을 샀는지 모은다. 아래 표의 “나중에 산 것”이 그것이다.</p>
<div class="pr"><b>간격 = 나중 것을 산 날 − 레고 경찰서를 산 날</b><br>사용자 A: 레고 경찰서(3월 1일) → 레고 소방차(3월 6일), 간격 <b>5일</b></div>
<p>한 사용자가 산 <b>두 상품 사이의 간격</b>이다. 5.1의 “지금부터 며칠 전”과는 다르다.</p>
<p>무게 w = max(exp(−간격 / τ), c). 간격이 짧을수록 1에 가깝고, 아무리 길어도 c보다 작아지지 않는다. Toys의 값은 τ = 1024, c = 0.8이다.</p>'''+
t(["간격","exp(−간격 / 1024)","무게 w"],[[f"{d:,}일"+x,f"{exp(-d/1024):.3f}",f"<b>{max(exp(-d/1024),.8):.3f}</b>"+y] for d,x,y in ((0," (같은 날)"," (가장 큼)"),(5,"",""),(100,"",""),(200,"",""),(400,""," (0.8로 올림)"),(1000,""," (0.8로 올림)"))])+
'''<p>정확히 1인 것은 <b>같은 날(0일)</b>뿐이다. 1일부터 228일까지 조금씩 줄고, 229일부터는 모두 0.8이다.</p>
<p>이 식을 여섯 사용자에게 쓰면 이렇게 된다.</p>'''+
t(["사용자","레고 경찰서를 산 날","나중에 산 것","나중 것을 산 날","간격","무게 w"],[[c,B0.isoformat(),n,(B0+TD(days=d)).isoformat(),f"{d}일",(f"{W(d):.3f}" if exp(-d/1024)>.8 else f"{exp(-d/1024):.3f} → 0.800")] for c,(n,d),B0 in zip("ABCDEF",pairs,D0)],(0,1,2))+
'''<p>A는 5일 만에 사서 0.995를 주고, B는 100일 뒤에 사서 0.907을 준다. C는 400일이라 0.677이지만 가장 작은 값 0.8로 올린다. 사이가 짧을수록 두 상품이 관련 있을 가능성이 크다고 보는 것이다.</p>'''+
'<h4>STEP 3. 같은 아이템끼리 더해 비율로 만든다</h4>'+
t(["나중에 산 것","w 합","비율 p"],[[n,f"{v:.3f}",f"{v:.3f} / {T:.3f} = {v/T:.3f}"] for n,v in sm.items()],(0,))+
'''<h4>STEP 4. 가장 높은 것을 글로 적는다</h4><div class="pr">After 인형 옷, users often buy: 유모차.<br>After <b>레고 경찰서</b>, users often buy: <b class="red">레고 소방차</b>.</div>
<p class="g">최근 L = 2개 아이템마다 상위 k = 1개씩</p>'''+
'''<h4>많이 산 것과 빨리 산 것, 무엇이 이기나</h4>
<p><span class=tgt4>해석</span> 한 번 산 것의 무게는 <b>0.8에서 1 사이</b>다. 빨리 사서 얻는 이득은 많아야 0.2인데, 한 명이 더 사면 0.8 이상 늘어난다. 그래서 2명 이상이 산 상품이 있으면 많이 산 것이, 모두 1명씩이면 빨리 산 것이 뽑힌다.</p>'''+
t(["경우","레고 소방차","레고 기차","1위"],[["소방차를 2명이 삼","2명, 둘 다 1년 넘게 뒤<br>0.8 + 0.8 = <b>1.6</b>","1명, 같은 날<br><b>1.0</b>","소방차 (많이 산 것)"],["모두 1명씩 삼","1명, 100일 뒤<br><b>0.907</b>","1명, 5일 뒤<br><b>0.995</b>","기차 (빨리 산 것)"]])+
'''<p><span class=tgt3>코드 확인</span> Toys 데이터를 직접 세어 보니, 상품 100개 중 약 52개는 <b>1위로 뽑힌 상품도 딱 한 번</b> 나왔다. 글에는 “많이 산다”고 적히지만 실제로는 한 명이 산 것일 수 있다(「GRUT 실제 예시」 3번).</p>'''+
'''<h3 class="m">5.3. 두 글을 합쳐 ID 생성 <small>Context-integrated ID Generation</small></h3>
<p><span class=tgt4>해석</span> 모델에 <b>메모 두 장</b>을 주고, 그것을 보고 다음 상품의 ID를 쓰게 한다고 생각하면 쉽다.</p>
<div class="pr"><b class="nv">메모 ① 이 사람의 기록</b> (5.1)<br>레고 경찰서(14일 전), 인형 옷(12달 전), 곰인형(1년 전)<br><b class="red">메모 ② 남들의 기록</b> (5.2)<br>레고 경찰서 다음에는 레고 소방차를 많이 산다</div>
<p><span class=tgt1>논문</span> ①이 더 중요하다. ②를 똑같이 크게 들려주면, 남들의 흐름이 이 사람의 기록을 덮어 버릴 수 있다. 그래서 두 메모를 따로 읽고, ②는 작게 줄여서 합친다.</p>
<h4>STEP 1. 메모를 숫자로 바꾸고, ②만 줄인다</h4>'''+
flow(("메모 ①","이 사람의 기록",""),("encoder","벡터로 바꿈","w"),("+ Pu","①번이라는 이름표","w"),("그대로","","w"))+flow(("메모 ②","남들의 기록",""),("encoder","①과 같은 것","w"),("+ Pv","②번이라는 이름표","w"),("× ε (0.01)","100분의 1로 줄임","o"))+
t(["하는 일","왜","메모 ①","메모 ②"],[["encoder가 읽음","글을 숫자(벡터)로 바꾸려고","(0.80, 0.20)","(0.60, 0.50)"],["이름표 P를 더함","어느 메모에서 왔는지 알려 주려고","+ (0.02, 0.01)<br>= (0.82, 0.21)","+ (−0.01, 0.03)<br>= (0.59, 0.53)"],["②에만 0.01을 곱함","남들 이야기의 볼륨을 낮추려고","그대로<br><b>(0.82, 0.21)</b>","× 0.01<br><b>(0.0059, 0.0053)</b>"]],(2,))+
'''<p class="g"><span class=tgt5>예시</span> 벡터 숫자는 지어낸 값이다. 실제로는 단어마다 훨씬 긴 벡터가 있고, 메모 ②는 최근 상품 L개마다 한 장씩이다.</p>
<p><span class=tgt2>실험 결과</span> ②를 줄이지 않으면 Beauty의 Recall@5가 0.0740에서 0.0681로 떨어진다(6.3).</p>
<h4>STEP 2. 나란히 놓고, ID를 한 단어씩 쓴다</h4>
<p><span class=tgt1>논문</span> 두 메모를 더하지 않고 <b>나란히 이어 붙인다.</b> decoder가 두 메모를 함께 보면서 “레고 → 소방 → 차”를 한 단어씩 만든다.</p>
<h4>ID를 왜 숫자가 아니라 단어로 만드나</h4>'''+
t(["","피아노 장난감의 ID","T5가 처음에 아는 것"],[["숫자 코드","(12, 305, 41)","모름. 305의 뜻을 처음부터 배워야 한다 (우리 SID가 이쪽)"],["<b>GRUT</b>","musical-piano-concert-keyboard-displays","piano, musical을 이미 봐서 악기 종류라는 것을 어느 정도 안다"]])+
'''<p class="g"><span class=tgt1>논문</span> GRUT의 ID는 상품 설명에서 그 상품을 잘 나타내는 단어를 뽑아 만든다. 숫자 코드는 지어낸 예시다.</p>
<h4>학습: 정답 토큰의 확률을 높인다</h4>'''+
t(["정답 토큰","레고","소방","차","합 (loss)"],[["모델이 준 확률","0.5","0.4","0.8",""],["−log 확률","0.69","0.92","0.22","<b>1.83</b>"]])+
'''<h3 class="m">5.4. 유행 더하기 <small>Trend-aware Inference</small></h3>
<p><span class=tgt1>논문</span> 학습이 끝난 뒤에도 상품의 인기는 계속 바뀐다. 이 변화를 추론할 때 점수로 더한다. <b>재학습은 없다.</b></p>
<h4>STEP 1. 모델 점수 s_beam <span class=tgt1>논문</span></h4><p>모델이 후보 ID를 만들며 매긴 점수(토큰 로그 확률의 합)다. 실제로 있는 ID만 만들도록 막아 둔다.</p>
<h4>STEP 2. 유행 점수 s_trend = log(r / 최댓값 + 1)</h4><p>r은 최근 N = 30일 동안 등장한 횟수다. 추천하는 당일은 뺀다. 여기서는 가장 많이 팔린 상품이 100번이라고 하자.</p>
<h4>STEP 3. 더해서 순위를 다시 매긴다: s_final = s_beam + λ × s_trend (λ = 0.4)</h4>'''+
t(["후보","s_beam","r","s_trend","s_final","순위"],[[n,f"{b:.2f}".replace("-","−"),r,f"{st[n]:.2f}",f"{f4[n]:.2f}".replace("-","−"),f"{i+1}위 → <b>{r4[n]}위</b>"] for i,(n,b,r) in enumerate(cand)],(1,))+
'''<p>레고 소방차: −1.25 + 0.4 × 0.47 = <b>−1.06</b>으로 1위가 된다. 가장 유행하는 고무줄 팔찌는 3위까지만 오른다. 더할 수 있는 값이 최대 0.4 × 0.69 = 0.28이라, <b>모델 점수가 비슷한 후보끼리만 순서가 바뀐다.</b></p>
<p class="g"><span class=tgt3>코드 확인</span> 공개 코드의 기본 설정은 s_beam으로 합을 ID 길이로 나눈 값을 쓴다.</p>'''+
note('<span class=tgt1>논문</span> <b>할 수 없는 것.</b> beam search가 이미 만든 후보의 순서만 바꾼다. 후보에 없는 상품은 아무리 유행해도 새로 들어오지 못한다.<br><span class=tgt4>해석</span> 그래서 <b>신규 아이템 문제를 푸는 방법으로 보면 안 된다.</b>'))

rows2=[[r[0],r[1],"0"+r[2],"0"+r[4],"0"+r[6],"0"+r[8]] for r in R]+[["1등 baseline 대비","상대값","+15.4%","+9.1%","+12.7%","+2.6%"]]
sec("exp","6. Experiments","정말 좋아졌나? 무엇 덕분인가?",'''
<h3>6.1. 실험 설정 <span class=tgt1>논문</span></h3><ul><li><b>데이터:</b> Amazon 상품 리뷰 3개(Beauty · Toys · Sports)와 Yelp 가게 리뷰</li><li><b>나누기:</b> 사용자마다 마지막 = Test, 그 앞 = Validation, 나머지 = Train</li><li><b>평가:</b> 전체 아이템에서 찾는다. Recall@5는 상위 5개 안에 정답이 있는 비율</li><li><b>비교:</b> 일반 6개, 시간 사용 4개, 생성형 9개 모델</li></ul>
<h3>6.2. 전체 성능: 네 데이터 모두 1위 <span class=tgt2>실험 결과</span></h3>'''+t(["Recall@5","종류","Beauty","Toys","Sports","Yelp"],rows2,(7,),left=2)+
'''<p class="g">대표 모델만 옮김. NDCG@5도 네 데이터 모두 1위(+4.2 ~ 14.3%)</p>
<p><span class=tgt2>실험 결과</span> Yelp의 +2.6%는 통계적으로 뚜렷하지 않다.</p><p><span class=tgt4>해석</span> Yelp는 평균 구매 간격이 18.6일로 짧아서(나머지는 약 70일 이상) 시간 정보가 덜 필요했던 것으로 보인다.</p>
<h3>6.3. 하나씩 빼 보기: ①을 뺄 때 가장 크게 떨어진다 <span class=tgt2>실험 결과</span></h3>'''+
t(["Recall@5","Beauty","전체보다 낮은 비율","Toys","전체보다 낮은 비율"],[["GRUT 전체","0.0740","","0.0769",""],["① 사용자 시간 빼기","0.0586","−20.8%","0.0583","−24.2%"],["② 이동 정보 빼기","0.0713","−3.6%","0.0755","−1.8%"],["③ 유행 빼기","0.0726","−1.9%","0.0758","−1.4%"],["②를 줄이지 않기 (ε = 1)","0.0681","−8.0%","0.0732","−4.8%"]],(1,))+
'''<p>②를 줄이지 않으면(ε = 1) ②를 아예 뺀 것(0.0713)보다도 낮다. 5.3에서 ②를 줄이는 이유와 맞는다.</p>'''+note('<span class=tgt4>해석</span> <b>이 비율은 “기여도”가 아니다.</b> 나머지가 모두 있을 때 하나를 뺀 결과다. 세 정보는 서로 겹치거나 도울 수 있다. 그래서 20.8% + 3.6% + 1.9%처럼 더하거나, “성능의 20.8%는 ① 덕분”이라고 읽으면 안 된다.')+'''
<h3>6.4. 시간을 적는 방법: “지금부터”와 날짜를 함께 적을 때 가장 좋다 <span class=tgt2>실험 결과</span></h3>'''+
fig(bars([("지금부터 + 날짜 (GRUT)",.0740),("지금부터 며칠 전",.0686),("사이 간격 + 날짜",.0618),("아이템 사이 간격",.0606),("날짜만",.0605),("없음",.0586)],("지금부터 + 날짜 (GRUT)",),w=700,lw=225),"Beauty Recall@5")+
'''<p>하나만 적을 때는 “지금부터 며칠 전”이 가장 좋고, 날짜를 함께 적으면 더 오른다.</p>
<h3>6.5. 오랜만에 온 사용자: 관찰 2가 나아졌나? <span class=tgt2>실험 결과</span></h3><p>정답 바로 전 구매로부터 오래 지난 그룹에서, 가장 좋은 기존 모델(HM4SR)보다 Recall@5가 <b>32.6 ~ 46.0%</b>(상대값) 높다. 다만 GRUT도 간격이 길수록 떨어지므로, 문제가 완전히 풀린 것은 아니다.</p>
<h3>6.6. 설정값과 속도 <span class=tgt2>실험 결과</span></h3><ul><li><b>유행 기간 N:</b> Beauty 7일, Toys 30일이 가장 좋다. 다만 이 그림은 설정 설명에 모순이 있다(덧붙임의 한계).</li><li><b>이동 정보 개수 k:</b> 1개가 가장 좋다. 저자는 더 넣으면 잡음이 될 수 있다고 본다.</li><li><b>다른 모델에 유행만 더하기:</b> IDGenRec · LETTER · LC-Rec에서 평균 Recall@5 +4.0%(상대값)</li><li><b>속도:</b> 한 명당 생성에 0.1 ~ 0.3초, 유행을 더하는 데 약 0.002초</li></ul>''')

sec("con","7. Conclusion","한 번에 정리하면?",'''
<p><span class=tgt1>논문</span> <b>Contribution.</b> 생성형 추천이 산 순서만 보던 것을, 사용자의 시간 · 아이템의 이동 · 지금의 유행까지 보게 했다.</p>
<p><b>Method.</b> ① 날짜와 며칠 전을 글로 입력 ② 이것 다음에 많이 산 것을 글로 입력 ③ 추론할 때 기존 후보에 유행 점수를 더해 순위를 바꿈</p>
<p><b>Result.</b> Recall@5가 1등 baseline보다 최대 15.4%(상대값) 높다. 하나씩 뺐을 때는 ①을 뺀 경우가 가장 크게 떨어진다.</p>'''+so("생성형 추천에 <b>“무엇을 샀나”와 함께 “언제 샀나”를 알려 주면 더 잘 맞힌다.</b>"))

sec("add","덧붙임. 장점 · 한계 · 우리 연구","리뷰어의 눈으로 보면? 우리는 무엇을 가져올 수 있나?",'''
<h3>장점 <span class=tgt4>해석</span></h3><ul><li>모델을 크게 바꾸지 않고, 입력 글에 시간을 적는 것만으로 크게 올랐다.</li><li>부분마다 빼 보고 시간 표현을 여섯 가지로 비교해서, 어떤 정보가 필요한지 알기 쉽다.</li></ul>
<h3>한계</h3><ul>
<li><span class=tgt1>논문</span> <b>λ가 모두에게 같다.</b> 유행을 따르는 사람과 아닌 사람을 구분하지 않는다. 저자가 밝힌 한계다.</li>
<li><b>이동 정보에 미래 기록이 섞인다.</b><br><span class=tgt3>코드 확인</span> 사용자마다 마지막 2개만 빼고, 이동 통계를 만들 때 날짜로는 자르지 않는다. 그래서 추천 시점보다 나중에 다른 사용자가 산 기록이 들어갈 수 있는 구조다.<br><span class=tgt4>해석</span> 공개 데이터로 논문 표 13의 사용자를 확인해 보니 실제로 섞여 있었다(레고 정리함 뒤의 9쌍 중 2쌍). 전체에서 얼마나 섞였는지, 성능에 영향을 줬는지는 확인하지 않았다.</li>
<li><b>표 13의 유행 점수는 논문 설명과 다르게 계산된 것으로 보인다.</b><br><span class=tgt1>논문</span> 추천하는 당일을 빼고 센다고 했다. <span class=tgt3>코드 확인</span> 공개 코드도 당일과 Test 기록을 뺀다.<br><span class=tgt4>해석</span> 공개 데이터로 세어 보니, 표 13의 값은 당일과 Test 구매까지 셀 때만 나온다. 정답 구매도 들어 있다. 확인한 것은 이 사례 하나이고, 전체 성능도 이렇게 계산했는지는 알 수 없다(「GRUT 실제 예시」 6번).</li>
<li><b>그림 5와 부록 B.3.1의 설정이 서로 맞지 않는다.</b><br><span class=tgt1>논문</span> 그림 5는 유행 기간 N을 바꾼 결과인데, 부록은 그림 4 · 5 · 7을 λ = 0으로 쟀다고 적었다. <br><span class=tgt4>해석</span> λ = 0이면 N은 결과에 영향이 없어야 하는데 그림에서는 변한다. 글을 잘못 적은 것인지 실험이 잘못된 것인지는 알 수 없다.</li>
<li><span class=tgt1>논문</span> <b>평가할 때 정답을 산 날짜를 알려 준다</b>(5.1). <br><span class=tgt4>해석</span> 실제 서비스와 조건이 다르다.</li>
<li><span class=tgt4>해석</span> <b>뉴스에서는 확인되지 않았다.</b> 새 아이템이 계속 나오는 상황을 다루지 않는다.</li></ul>
<h3>우리 연구에 접목할 아이디어 <span class=tgt6>우리 아이디어</span></h3>
<p>모두 실험 전이고, <b>GRUT의 원래 구조가 아니라 우리가 넓혀 본 생각</b>이다.</p>
<h4>아이디어 1. SID embedding에 상대적 시간 정보 더하기 (고려 중인 실험)</h4>
<p>먼저 두 방식을 구분해야 한다. 이름은 비슷해도 다른 방법이다.</p>'''+
t(["","고정된 가중치","시간을 입력으로 주기"],[["방법","최근 클릭일수록 크게 세는 식을 미리 정함","“몇 시간 전”을 알려 주고 중요도는 모델이 학습"],["예","w = exp(−경과 시간 / τ)","3시간 전 → [1~6시간] 벡터를 SID 벡터에 더함"],["사용자 · 상황에 따라","모두 같은 식","달라질 수 있음"],["우리 상태","사건 매칭에서 해 봄","<b>아직 안 해 봄</b>"]],(3,))+
'''<p>GRUT는 시간을 글로 넣지만 우리 모델은 글을 읽지 않는다. “14 days ago”를 넣어도 뜻을 모른다. 그래서 시간 구간마다 학습되는 벡터를 두고 기사의 SID 벡터에 더하는 방법을 생각할 수 있다. 이 벡터의 뜻은 모두 우리 클릭 데이터로 배워야 한다.</p>
<div class="pr">기사 입력 = SID 벡터(c1, c2, c3) + <b class="red">“몇 시간 전” 구간 벡터</b><br><span class="g">예: 스포츠 기사(3시간 전), 정치 기사(5일 전) → 서로 다른 구간 벡터를 더함</span></div>
<p>사건 매칭에서는 시간에 따라 거의 줄이지 않는 쪽(τ = 720시간 · 무한대)이 뽑혔다. 하지만 이것은 고정된 가중치의 결과라서, 시간을 입력으로 주는 방식도 효과가 없을 것이라는 근거가 되지는 않는다.</p>
<h4>아이디어 2 · 3</h4>'''+
t(["아이디어","왜","걸리는 점"],[["<b>2. 이동 정보를 c2로 세기</b><br>“이 사건 뒤에 많이 읽은 사건”","test 정답의 98.3%가 새 기사라 기사끼리는 셀 수 없음","GRUT에서 ②를 뺐을 때 차이가 작았고, 우리 c2 신호도 약했음"],["<b>3. 인기도 가중치를 사용자마다</b><br>인기 기사를 주로 읽는 사용자만 λ를 크게","우리 λ도 모두에게 같음","인기도의 힘이 이미 커서 조금만 오를 수 있음"]],left=3)+
'<p>③ 유행 더하기는 우리의 인기도 결합(직전 12시간 클릭 수)과 거의 같은 방식이다.</p>')

css2='''*{box-sizing:border-box}body{margin:0;background:#fff;color:#1f2328;font:17px/1.75 "Noto Sans KR","Pretendard","Apple SD Gothic Neo","Malgun Gothic",sans-serif;word-break:keep-all;overflow-wrap:break-word}
main{max-width:860px;margin:0 auto;padding:40px 20px 90px}h1{font-size:31px;line-height:1.35;margin:0}.meta{color:#6b7280;margin:6px 0 22px}
nav{display:flex;flex-wrap:wrap;gap:6px 16px;border-block:1px solid #dde2e9;padding:12px 0;font-size:15.5px}nav a{color:#2F4B6B;text-decoration:none}
h2{font-size:26px;margin:58px 0 2px;line-height:1.35}.q1{color:#B5523B;font-weight:500;font-size:18px;margin:0 0 14px}h3{font-size:20px;margin:30px 0 6px}h3.m{color:#2F4B6B;margin-top:46px;padding-top:18px;border-top:1px solid #dde2e9}h3 small{font-weight:400;color:#6b7280;font-size:15.5px}h4{font-size:17px;margin:22px 0 4px}p{margin:8px 0}li{margin:5px 0}ul,ol{padding-left:22px}
[class^=tgt]{display:inline-block;font-size:13px;font-weight:700;line-height:1.5;border-radius:5px;padding:0 7px;vertical-align:2px;white-space:nowrap}.tgt1{background:#DFE7F0;color:#2F4B6B}.tgt2{background:#DDEFE3;color:#22633B}.tgt3{background:#E9E3F5;color:#5B3E91}.tgt4{background:#FBE9D2;color:#8A5210}.tgt5{background:#ECEEF1;color:#4b5563}.tgt6{background:#F5E1D9;color:#A34430}.lg{font-size:15px;color:#4b5563;margin:12px 0;line-height:2}.g{color:#6b7280;font-size:15px;font-weight:400}.red{color:#B5523B}.nv{color:#2F4B6B}
.sc{overflow-x:auto;margin:10px 0}table{border-collapse:collapse;width:100%;font-size:16px}th{border-bottom:2px solid #2F4B6B;color:#2F4B6B;padding:7px 9px;text-align:center}td{border-bottom:1px solid #e3e7ec;padding:7px 9px;text-align:center;vertical-align:top}.l{text-align:left}tr.hl td{background:#FBF0EB;font-weight:700}
.ex,.pr{background:#F3F6FA;border-radius:10px;padding:14px 18px;margin:12px 0}.so{background:#FCF6CF;border-radius:10px;padding:14px 18px;margin:18px 0;font-size:18px}.note{border-left:4px solid #9DB0C6;padding:4px 0 4px 14px;margin:14px 0;font-size:16px}
.tl{display:flex;flex-wrap:wrap;align-items:center;gap:8px}.tl i{font-style:normal;color:#6b7280;font-size:15px}.chip{background:#DFE7F0;color:#2F4B6B;border-radius:7px;padding:3px 10px;font-weight:700}.chip.r{background:#F5E1D9;color:#B5523B}.chip.k{background:#2F4B6B;color:#fff}
.flow{display:flex;gap:8px;align-items:stretch;margin:12px 0}.box{flex:1;min-width:0;background:#DFE7F0;border-radius:8px;padding:9px 6px;text-align:center;line-height:1.45;border:1.5px solid transparent}.box b{display:block;color:#2F4B6B;font-size:16px}.box span{font-size:14.5px;color:#555}.w{background:#fff;border-color:#9DB0C6}.o{background:#F5E1D9}.o b{color:#B5523B}.ar{align-self:center;color:#8a94a0;font-size:20px}
figure{margin:14px 0}figure svg{display:block;max-width:100%;height:auto;margin:auto}figcaption{color:#6b7280;font-size:15px;text-align:center}
@media(max-width:600px){.flow{flex-direction:column}.ar{transform:rotate(90deg)}td,th{white-space:nowrap}#add td{white-space:normal;min-width:180px}}
@page{size:A4;margin:14mm 12mm}@media print{main{padding:0;max-width:none}body{font-size:15px}h2{margin-top:34px}h2,h3,h4,.q1{break-after:avoid}.sc,.ex,.pr,.so,.note,figure,.flow,li{break-inside:avoid}nav{display:none}}'''
nav="".join(f'<a href="#{i}">{x}</a>' for i,x,_ in B)
open(out,"w").write(f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GRUT 논문 설명</title><style>{css2}</style></head><body><main><h1>GRUT는 어떻게 동작하나</h1><p class="meta">Enhancing Time Awareness in Generative Recommendation · Sunkyung Lee et al. · EMNLP 2025 Findings</p><nav>{nav}</nav><div class="lg"><span class=tgt1>논문</span> 논문에 적힌 내용 &nbsp; <span class=tgt2>실험 결과</span> 논문의 실험 숫자 &nbsp; <span class=tgt3>코드 확인</span> 공개 코드에서 본 것 &nbsp; <span class=tgt4>해석</span> 이 문서의 해석 &nbsp; <span class=tgt5>예시</span> 지어낸 예시 &nbsp; <span class=tgt6>우리 아이디어</span> 우리 연구의 확장 &nbsp; <span class=tgt6>우리 모델</span> 우리 모델 설명<br>표시는 다음 표시가 나올 때까지 이어진다. 곰인형 · 레고가 나오는 표의 숫자는 모두 예시다.</div>{"".join(b for *_,b in B)}</main></body></html>')
