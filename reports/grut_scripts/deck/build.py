from math import exp,log
import sys
S=[]
Z={1:1.2,2:1.25,3:1.17,4:1.3,5:1.27,6:1.06,7:1.2,8:1.14,9:1.05,11:1.06,12:1.02,13:1.08,15:1.05,16:1.15,17:1.2,18:1.3}
def slide(title,body,sub="",kick=""):
    n=len(S)+1
    S.append(f'<section class="s">{f"<div class=kick>{kick}</div>" if kick else ""}<h1>{title}</h1>{f"<p class=sub>{sub}</p>" if sub else ""}<div class="body" style="zoom:{Z.get(n,1)}">{body}</div><div class="pg">{n}</div></section>')
def tb(head,rows,hl=(),cls="",left=1):
    h="".join(f'<th class="{"l" if i<left else ""}">{x}</th>' for i,x in enumerate(head))
    r="".join(f'<tr class="{"hl" if k in hl else ""}">'+"".join(f'<td class="{"l" if i<left else ""}">{x}</td>' for i,x in enumerate(row))+'</tr>' for k,row in enumerate(rows))
    return f'<table class="{cls}"><tr>{h}</tr>{r}</table>'
def step(t,sub,c,w=1): return f'<div style="flex:{w};min-width:0"><h3>{t}</h3><p class="g">{sub}</p>{c}</div>'
AR='<div class="ar">→</div>'
def panel(*c,st=""): return f'<div class="panel row" style="{st}">{"".join(c)}</div>'
key=lambda t:f'<p class="c"><mark>{t}</mark></p>'
P="Proposed Method"; E="Experiments"

# 1
slide("Introduction",'''
<div class="row" style="gap:40px"><div style="flex:1.05">
<h2>생성형 추천(GR, Generative Recommendation)</h2>
<p>기존: 아이템마다 점수를 매겨 순위를 정함<br>→ GR: 다음 아이템의 ID를 한 토큰씩 생성</p>
<h2>시간 정보가 빠지는 문제</h2>
<p>· GR의 입력은 산 아이템을 <b>순서대로 나열한 문장</b>뿐<br>· 어제 산 것과 1년 전에 산 것이 똑같이 보임<br>· 지금이 언제인지도 모름 → 언제 물어도 같은 추천</p></div>
<div style="flex:1"><div class="card"><b>같은 순서, 다른 상황</b> <span class="g">설명용 예시</span>
<div class="tl"><span class="chip">곰인형</span><i>10일</i><span class="chip">인형 옷</span><i>346일</i><span class="chip r">레고 경찰서</span><i>14일</i><span class="chip k">?</span></div>
<p style="margin:14px 0 4px"><b>시간을 모르면</b> 인형이 2번으로 더 많음 → 인형 추천</p>
<p style="margin:0" class="red"><b>시간을 알면</b> 인형은 1년 전, 최근은 레고 → 레고 추천</p></div></div></div>
<h2 style="margin-top:26px">기존 연구들</h2>
<div class="row"><div class="card f"><b class="nv">① 시간을 쓰는 추천</b><br>TiSASRec · HM4SR · HORAE 등<br><span class="g">시간을 벡터로 넣음. 하지만 아이템마다 점수를 매기는 방식</span></div>
<div class="card f"><b class="nv">② 생성형 추천</b><br>TIGER · LC-Rec · GRAM 등<br><span class="g">ID를 생성함. 하지만 아이템의 순서만 봄</span></div>
<div class="card f p"><b class="red">③ 둘 다 하는 연구가 없었음</b><br>GRUT<br><span class="g">생성형 추천에 시간을 넣음</span></div></div>''')

# 2
slide("Motivation",'''
<h2>생성형 추천에 시간을 넣기 어려운 이유</h2>
<p>· 시간 정보의 <b>종류</b>가 여러 가지: 날짜(12월 1일)와 간격(14일 전)은 알려 주는 것이 다름<br>
· 시간 정보의 <b>범위</b>가 여러 가지: 한 사용자의 기록 / 모든 사용자의 구매 흐름 / 지금 유행<br>
· 생성형 모델은 <b>글</b>을 읽으므로, 시간도 글로 바꿔 주어야 함</p>
<div class="row" style="margin-top:26px"><div class="box"><b>사용자 한 명의 시간</b><span>언제, 며칠 전에 샀나</span></div><div class="box"><b>아이템 사이의 이동</b><span>이것 다음에 무엇을 많이 샀나</span></div><div class="box"><b>지금의 유행</b><span>요즘 무엇이 많이 팔리나</span></div></div>
<div class="brace"></div>
<div class="q">핵심 연구 질문<br><b>생성형 추천에 여러 종류의 시간 정보를 넣으면 다음 아이템을 더 잘 맞히는가?</b></div>''')

# 3 observation
def line():
    v=[.478,.434,.429,.419,.408,.407]; lab=["0~7일","8~14일","15~30일","31~90일","91~180일","180일 초과"]
    pts=[(70+i*92,250-(x-.40)/.08*200) for i,x in enumerate(v)]
    s='<svg viewBox="0 0 600 300" style="width:560px;display:block">'+''.join(f'<line x1="50" x2="560" y1="{y}" y2="{y}" stroke="#e3e7ec"/>' for y in(50,150))+'<line x1="50" x2="560" y1="250" y2="250" stroke="#8a94a0"/>'
    s+='<polyline fill="none" stroke="#2F4B6B" stroke-width="3" points="'+' '.join(f'{a},{b:.0f}' for a,b in pts)+'"/>'
    for i,((a,b),x,l) in enumerate(zip(pts,v,lab)): s+=f'<circle cx="{a}" cy="{b:.0f}" r="6" fill="#2F4B6B"/><text x="{a+(14 if i==1 else 0)}" y="{b-14:.0f}" text-anchor="middle" font-size="16" font-weight="700" fill="#2F4B6B">{x:.2f}</text><text x="{a}" y="276" text-anchor="middle" font-size="15" fill="#555">{l}</text>'
    return s+'</svg>'
slide("Observation",f'''
<h2>시간이 많이 지날수록 다음에 사는 물건이 달라진다</h2>
<div class="row" style="align-items:center;gap:30px"><div><b>연달아 산 두 아이템의 글 유사도 (Beauty)</b><div>{line()}</div><p class="g" style="margin:0">가로: 두 구매 사이의 간격 · 논문 그림 6의 점을 눈으로 읽은 어림값</p></div>
<div style="flex:1"><h3>어떻게 쟀나</h3><p>1. 한 사용자가 연달아 산 두 아이템을 짝지음<br>2. 상품 설명을 벡터로 바꿔 유사도를 계산<br>3. 구매 간격별로 평균</p>
<h3>결과</h3><p>· 7일 안에 산 것끼리 가장 비슷<br>· 간격이 길수록 덜 비슷해짐<br>· Toys · Sports · Yelp도 같은 방향<br><span class="g">(Yelp는 14일까지는 거의 그대로)</span></p></div></div>
{key("같은 “바로 앞 아이템”이라도 어제인지 반년 전인지에 따라 믿을 만한 정도가 다름")}''')

# 4 key idea
slide("Key Idea",'''
<div class="row"><div class="panel f" style="margin:0"><h3>기존 생성형 추천</h3>아이템의 순서만 문장으로 넣음<br>→ 시간은 보지 않음</div><div class="ar">→</div>
<div class="panel" style="flex:1.7;margin:0"><h3>제안: GRUT</h3>세 가지 시간 정보를 넣음. 앞의 둘은 <b>글로 바꿔 입력</b>, 마지막은 <b>추론 때 점수로 더함</b><br>→ Generative Recommender Using Time awareness</div></div>
<div class="row" style="margin-top:34px;gap:22px">
<div class="f"><h2>① 사용자 시간 정보</h2><p class="g">User-level Temporal Context</p><div class="card">“오늘은 12월 15일.<br>레고 경찰서 <b class="red">(12월 1일, 14일 전)</b><br>인형 옷 <b class="red">(작년 12월, 12달 전)</b> …”</div></div>
<div class="f"><h2>② 아이템 이동 정보</h2><p class="g">Item-level Transition Context</p><div class="card">“레고 경찰서를 산 다음<br>많이 사는 것은<br><b class="red">레고 소방차</b>”</div></div>
<div class="f"><h2>③ 유행 더하기</h2><p class="g">Trend-aware Inference</p><div class="card">모델 점수<br>+ λ × <b class="red">최근 유행 점수</b><br>→ 순위 다시 매김</div></div></div>
<div class="row" style="margin-top:14px"><div class="bar nv2" style="flex:2.05">학습할 때도, 추론할 때도 입력에 들어감</div><div class="bar rd2" style="flex:1">추론 때만 · 재학습 없음</div></div>''')

# 5 flow
slide("전체 흐름",'''
<div class="lane"><b>준비<br><span class="g">한 번</span></b><div class="box w"><b>아이템 ID 만들기</b><span>상품 설명의 핵심 단어를 이음</span></div><div class="box w"><b>이동 통계 만들기</b><span>모든 사용자의 Train 기록</span></div></div>
<div class="lane"><b>학습</b><div class="box"><b>문맥 Cu</b><span>날짜 + 며칠 전</span></div><div class="pl">+</div><div class="box"><b>문맥 Cv</b><span>이것 다음에 많이 산 것</span></div><div class="ar">→</div><div class="box w"><b>T5 encoder</b><span>따로 읽고 이어 붙임</span></div><div class="ar">→</div><div class="box w"><b>T5 decoder</b><span>정답 ID를 맞히도록 학습</span></div></div>
<div class="lane"><b>추론</b><div class="box"><b>Cu + Cv</b><span>학습 때와 같은 방식</span></div><div class="ar">→</div><div class="box w"><b>Beam search</b><span>아이템 후보 B개 + 점수</span></div><div class="ar">→</div><div class="box o"><b>유행 점수 더하기</b><span>최근 N일 등장 횟수</span></div><div class="ar">→</div><div class="box w"><b>최종 순위</b><span>상위 K개 추천</span></div></div>
<div class="panel" style="margin-top:22px"><h3>끝까지 따라갈 예시 <span class="g">설명용으로 지어낸 사용자와 숫자 · 설정값은 논문의 Toys 값</span></h3>
<div class="tl"><span class="chip">곰인형</span><i>2012-12-10</i><span class="chip">인형 옷</span><i>2012-12-20</i><span class="chip r">레고 경찰서</span><i>2013-12-01</i><span class="chip k">오늘 2013-12-15 → ?</span></div>
<p style="margin:8px 0 0">정답: <b class="red">레고 소방차</b> &nbsp;·&nbsp; k = 1, L = 2, τ = 1024, c = 0.8, ε = 0.01, N = 30, λ = 0.4</p></div>''')

# 6 item id
slide("0. 아이템 ID: 숫자 코드가 아니라 단어",'''
<p class="lead">SID(12-7-3)처럼 숫자 코드를 쓰지 않고, 상품 설명에서 뽑은 단어를 이어 ID로 쓴다</p>'''+
panel(step("STEP1. 상품 글 모으기","제목 + 브랜드 + 카테고리 + 설명",'<div class="card">Lego City fire truck building set with ladder and firefighters …</div>'),AR,
step("STEP2. 단어마다 TF-IDF","이 상품에는 자주, 다른 상품에는 드문 단어일수록 큼",tb(["단어","점수"],[["fire","0.62"],["truck","0.55"],["lego","0.48"],["ladder","0.40"],["set","0.05"]],(0,1,2,3))),AR,
step("STEP3. 높은 단어를 이음","T5가 이미 아는 단어라 뜻을 알고 시작",'<div class="card big">fire-truck-lego-ladder</div><p class="g">논문의 실제 예<br>musical-piano-concert-keyboard-displays</p>'))+
'''<div class="row"><div class="card f"><b class="nv">왜 단어로?</b><br>GRUT는 언어 모델(T5-small)이 글을 읽는 방식이다. 시간도 글, 아이템도 글이면 한 문장으로 같이 읽을 수 있다.</div>
<div class="card f"><b class="nv">다른 ID에도 되나?</b><br>다른 방식의 단어 ID나 상품 제목으로 바꿔도 시간 정보의 효과는 비슷했다(부록 C.2). 숫자 코드 SID에는 ③ 유행 더하기만 시험했다.</div></div>
<p class="g">단어 점수는 설명용 예시. 뒤에서는 읽기 쉽게 한국어 이름으로 적음</p>''',kick=P)

# 7 Cu
slide("1. User-level Temporal Context (Cu)",
'<p class="lead">산 아이템마다 <b>날짜</b>와 <b>지금부터 며칠 전</b>을 글로 붙인다</p>'+
panel(step("STEP1. 간격 계산","오늘(2013-12-15) − 산 날짜",tb(["아이템","산 날짜","간격"],[["곰인형","2012-12-10","370일"],["인형 옷","2012-12-20","360일"],["레고 경찰서","2013-12-01","14일"]],(2,)),1.1),AR,
step("STEP2. 글로 바꾸기","30일부터는 달, 365일부터는 해",tb(["간격","글"],[["370일","1 year ago"],["360일","12 months ago"],["14일","14 days ago"]],(2,)),.9),AR,
step("STEP3. 문장으로 잇기","최근 아이템을 앞에 둠",'<div class="card" style="font-size:17px"><b class="nv">The current date is Dec 15, 2013.</b><br>What would the user purchase after<br><b class="red">레고 경찰서 (Dec 1, 2013, 14 days ago)</b>,<br>인형 옷 (Dec 20, 2012, 12 months ago),<br>곰인형 (Dec 10, 2012, 1 year ago) ?</div>',1.5))+
'''<div class="row"><div class="card f"><b class="nv">며칠 전 (target-relative)</b><br>최근 관심과 옛 관심을 구분<br><span class="g">14일 전 레고 &gt; 1년 전 인형</span></div>
<div class="card f"><b class="nv">날짜 (absolute)</b><br>계절 · 명절을 알려 줌<br><span class="g">12월 → 크리스마스 선물</span></div>
<div class="card f"><b class="nv">왜 최근 것을 앞에?</b><br>글이 128토큰을 넘으면 뒤가 잘림<br><span class="g">잘려도 옛 기록이 잘리게</span></div></div>''',kick=P)

# 8 variants
slide("1.1. 왜 “지금부터 며칠 전”인가",
'<p class="lead">시간을 적는 방법 다섯 가지를 같은 사용자로 비교</p>'+
tb(["방법","곰인형","인형 옷","레고 경찰서","모델이 알 수 있는 것"],[
["없음","–","–","–","순서만"],
["날짜만","2012-12-10","2012-12-20","2013-12-01","계절. 며칠 전인지는 직접 빼야 앎"],
["아이템 사이 간격","10일 뒤 다음","346일 뒤 다음","–","중간에 오래 쉬었음. <b>지금과의 거리는 모름</b>"],
["지금부터 며칠 전","370일 전","360일 전","14일 전","무엇이 최근이고 무엇이 옛것인지 바로 앎"],
["<b>지금부터 + 날짜 (GRUT)</b>","370일 전 + 날짜","360일 전 + 날짜","14일 전 + 날짜","최근인지 + 계절"]],(4,),"mid")+
'''<div class="row" style="margin-top:22px"><div class="panel f" style="margin:0"><h3>한 가지 더: 묻는 날짜에 따라 추천이 바뀐다</h3>
기록이 같아도 “오늘”을 바꾸면 “며칠 전”이 모두 바뀐다. 기존 GR은 입력이 같아서 추천도 같다.</div>
<div class="card f"><b class="nv">논문의 실제 사례 (Toys)</b><br>예전에 RC 헬기 부품을 여러 번 사고, 마지막에 소피아 인형을 산 사용자<br>· 인형 구매 당일에 물으면 → <b>소피아 인형들</b><br>· 6개월 뒤에 물으면 → <b class="red">RC 헬기 · 배터리</b></div></div>''',kick=P)

# 9 Cv
W=lambda d:max(exp(-d/1024),.8)
pairs=[("레고 소방차",5),("레고 소방차",100),("레고 소방차",400),("레고 기차",10),("레고 기차",30),("곰인형",300)]
sm={}
for n,d in pairs: sm[n]=sm.get(n,0)+W(d)
T=sum(sm.values())
slide("2. Item-level Transition Context (Cv)",
'<p class="lead">모든 사용자의 기록에서 <b>“이것 다음에 많이 산 것”</b>을 찾는다. 간격이 짧을수록 크게 센다</p>'+
panel(step("STEP1. 짝 모으기 → 무게 w","레고 경찰서를 산 뒤에 산 것 전부",tb(["사용자","나중에 산 것","간격","w"],[[c,n,f"{d}일",(f"{W(d):.2f}" if exp(-d/1024)>.8 else f"{exp(-d/1024):.2f} → <b class=red>0.80</b>")] for c,(n,d) in zip("ABCDEF",pairs)],(0,1,2)),1.35),AR,
step("STEP2. 확률 p","같은 아이템끼리 w를 더해 전체로 나눔",tb(["나중에 산 것","w 합","p"],[[n,f"{v:.2f}",f"{v/T:.2f}"] for n,v in sm.items()]+[["합계",f"{T:.2f}","1"]],(0,)),1.05),AR,
step("STEP3. 상위 k개를 글로","최근 L개 아이템마다 한 줄",'<div class="card" style="font-size:17px">After <b>인형 옷</b>, users often buy: 유모차.<br><br>After <b>레고 경찰서</b>, users often buy: <b class="red">레고 소방차</b>.</div><p class="g">k = 1, L = 2</p>',1.05))+
'''<div class="row"><div class="card" style="flex:1.1"><b class="nv">무게 식</b> &nbsp; w = max( exp(−간격 / τ), c ) &nbsp; <span class="g">τ = 1024일, c = 0.8</span><br>τ: 얼마나 천천히 줄어드나 · c: 아무리 오래돼도 남기는 최소 무게</div>
<div class="card p f"><b class="red">읽을 때 주의</b> &nbsp; w는 항상 0.8 ~ 1이다. 시간에 따른 차이가 최대 20%라서, 사실상 <b>“몇 번 같이 샀나”</b>가 거의 정한다. <span class="g">(식에서 나온 해석)</span></div></div>
<p class="g">바로 다음에 산 것뿐 아니라, 그 뒤에 산 것을 모두 짝으로 센다</p>''',kick=P)

# 10 generation
L=[.5,.4,.8]
slide("3. Context-integrated ID Generation",
'<p class="lead">두 글을 따로 읽어 이어 붙이고, decoder가 정답 ID를 한 토큰씩 만든다</p>'+
'''<div class="panel" style="padding:18px 22px"><div class="row" style="align-items:center"><div style="flex:1.5">
<div class="row" style="align-items:center;margin-bottom:12px"><div class="box"><b>Cu</b><span>사용자 시간</span></div><div class="ar">→</div><div class="box w"><b>encoder</b><span>Hu</span></div><div class="ar">→</div><div class="box w"><b>+ Pu</b><span>“사용자 글” 표시</span></div><div class="ar">→</div><div class="box w"><b>× 1</b><span>Xu 그대로</span></div></div>
<div class="row" style="align-items:center"><div class="box"><b>Cv</b><span>이동 정보</span></div><div class="ar">→</div><div class="box w"><b>encoder</b><span>같은 encoder</span></div><div class="ar">→</div><div class="box w"><b>+ Pv</b><span>“이동 글” 표시</span></div><div class="ar">→</div><div class="box o"><b>× ε (0.01)</b><span>작게 줄임</span></div></div></div>
<div class="ar">→</div><div class="box" style="flex:.4"><b>X</b><span>이어 붙임</span></div><div class="ar">→</div><div class="box w" style="flex:.45"><b>decoder</b><span>ID 생성</span></div></div></div>'''+
'<div class="row">'+f'''<div class="card f"><h3>P: 글 종류 표시</h3>같은 encoder를 쓰므로 어느 글에서 나온 벡터인지 구분이 필요함. 종류마다 학습되는 벡터 하나를 더함.<br><span class="g">빼면 R@5 0.0740 → 0.0711 (Beauty)</span></div>
<div class="card f"><h3>ε: 이동 정보를 작게</h3><table class="n"><tr><td class="l">Cu 벡터</td><td>(0.80, 0.30)</td><td>그대로</td></tr><tr><td class="l">Cv 벡터</td><td>(0.60, 0.90)</td><td class="red">(0.006, 0.009)</td></tr></table>모두의 흐름이 이 사용자의 기록을 덮지 않게 함.<br><span class="g">줄이지 않으면(ε = 1) 0.0740 → 0.0681</span></div>
<div class="card f"><h3>학습: 정답 토큰 확률 높이기</h3><table class="n"><tr><td class="l">정답 토큰</td><td>레고</td><td>소방</td><td>차</td></tr><tr><td class="l">확률</td><td>0.5</td><td>0.4</td><td>0.8</td></tr><tr><td class="l">−log</td><td>{-log(.5):.2f}</td><td>{-log(.4):.2f}</td><td>{-log(.8):.2f}</td></tr></table><b>loss = {sum(-log(x) for x in L):.2f}</b> → 줄이도록 T5 전체를 학습</div></div>
<p class="g">벡터(2차원)와 확률은 설명용 예시. 실제는 T5-small의 512차원</p>''',kick=P)

# 11 trend
cand=[("레고 보관함",-1.10,5),("레고 소방차",-1.25,60),("레고 기차",-1.40,10),("고무줄 팔찌",-1.60,100)]
st={n:log(r/100+1) for n,_,r in cand}
def rank(lam):
    f={n:b+lam*st[n] for n,b,_ in cand}; o=sorted(f,key=lambda x:-f[x]); return f,{n:o.index(n)+1 for n in o}
f4,r4=rank(.4); f10,r10=rank(1)
slide("4. Trend-aware Inference",
'<p class="lead">모델이 뽑은 후보에 <b>최근 유행 점수</b>를 더해 순위를 다시 매긴다. 재학습 없음</p>'+
panel(step("STEP1. 모델 점수 s_beam","ID 토큰 로그 확률의 합 · 실제 있는 ID만 생성",tb(["후보","s_beam","순위"],[[n,f"{b:.2f}".replace("-","−"),f"{i+1}위"] for i,(n,b,_) in enumerate(cand)],(1,)),1),AR,
step("STEP2. 유행 점수 s_trend","최근 30일 등장 횟수 r (오늘은 뺌) · 최댓값 100",tb(["후보","r","log(r/100 + 1)"],[[n,r,f"{st[n]:.2f}"] for n,_,r in cand],(1,)),1.05),AR,
step("STEP3. 더해서 다시 순위","s_final = s_beam + 0.4 × s_trend",tb(["후보","더한 값","s_final","순위"],[[n,f"+{.4*st[n]:.2f}",f"{f4[n]:.2f}".replace("-","−"),f"<b>{r4[n]}위</b>"] for n,_,_ in cand],(1,)),1.2))+
f'''<div class="row"><div class="card f"><b class="nv">왜 최댓값으로 나누고 log?</b><br>s_trend가 항상 0 ~ 0.69 사이가 됨. 제일 유행하는 것도 λ = 0.4면 최대 <b>+0.28</b>만 받음</div>
<div class="card f"><b class="nv">그래서 무엇이 바뀌나?</b><br>모델 점수가 <b>비슷한 후보끼리만</b> 순서가 바뀜. 가장 유행하는 고무줄 팔찌는 {r4["고무줄 팔찌"]}위까지만 오름</div>
<div class="card f"><b class="nv">λ를 1로 키우면?</b><br>소방차 {f10["레고 소방차"]:.2f}, 팔찌 {f10["고무줄 팔찌"]:.2f}, 보관함 {f10["레고 보관함"]:.2f} → 팔찌가 {r10["고무줄 팔찌"]}위로 오름. 유행을 더 믿는 설정</div></div>
<p class="g">후보에 없던 아이템은 아무리 유행해도 새로 들어오지 못함 · 점수와 횟수는 설명용 예시 · 공개 코드의 기본 설정은 합을 ID 길이로 나눈 값을 씀</p>'''.replace("-0.","−0.").replace("-1.","−1."),kick=P)

# 12 setup
slide("Experiments",'''<div class="row" style="gap:36px"><div class="f"><h2>1. Datasets</h2>'''+
tb(["","Beauty","Toys","Sports","Yelp"],[["사용자","22,363","19,412","35,598","30,431"],["아이템","12,101","11,924","18,357","20,033"],["평균 길이","8.9","8.6","8.3","10.4"],["평균 간격","69.6일","86.0일","74.1일","18.6일"]])+
'''<p class="g">Amazon 상품 리뷰 3개와 Yelp 가게 리뷰</p></div><div class="f"><h2>2. Baselines (19개)</h2>'''+
tb(["종류","모델"],[["일반","GRU4Rec · SASRec · BERT4Rec · FDSA 등 6개"],["시간 사용","TiSASRec · TiCoSeRec · HM4SR · HORAE"],["생성형","TIGER · LC-Rec · LETTER · GRAM 등 9개"]],left=2)+
'''</div></div><div class="row" style="gap:36px;margin-top:10px"><div class="f"><h2>3. 평가 방법</h2>
<p>· 사용자마다 마지막 = Test, 그 앞 = Validation, 나머지 = Train<br>· 전체 아이템에서 정답 찾기 (후보를 줄이지 않음)<br>· <b>Recall@K</b>: 상위 K개 안에 정답이 있는 비율<br>· <b>NDCG@K</b>: 정답이 위에 있을수록 높은 점수</p></div><div class="f"><h2>4. 고른 설정값</h2>'''+
tb(["","Beauty","Toys","Sports","Yelp"],[["N · 유행 기간","7일","30일","30일","30일"],["λ · 유행 세기","0.3","0.4","0.1","0.2"],["τ · 이동 감쇠","128","1024","128","256"],["L · 최근 아이템","5","2","3","3"]])+
'''<p class="g">T5-small · 최근 20개 기록 · k = 1 · 모두 Validation에서 고름</p></div></div>''',sub="Experimental Setup")

# 13 overall
R=[("FDSA","일반",".0570",".0412",".0619",".0455",".0283",".0201",".0331",".0218"),
("TiSASRec","시간",".0564",".0359",".0665",".0410",".0312",".0178",".0427",".0323"),
("HM4SR","시간",".0566",".0409",".0647",".0480",".0288",".0204",".0273",".0185"),
("HORAE","시간",".0508",".0310",".0555",".0331",".0379",".0235",".0419",".0279"),
("TIGER","생성형",".0352",".0236",".0274",".0174",".0176",".0111",".0164",".0103"),
("LC-Rec","생성형",".0503",".0352",".0543",".0385",".0259",".0175",".0341",".0235"),
("GRAM","생성형",".0641",".0451",".0705",".0510",".0375",".0256",".0476",".0326"),
("GRUT","시간 + 생성형",".0740",".0511",".0769",".0531",".0427",".0293",".0488",".0346")]
rows=[[r[0],r[1]]+["0"+x for x in r[2:]] for r in R]+[["1등 baseline 대비","상대 개선율","+15.4%","+13.4%","+9.1%","+4.2%","+12.7%","+14.3%","+2.6%","+6.3%"]]
slide("Experiments",tb(["모델","종류","Beauty R@5","N@5","Toys R@5","N@5","Sports R@5","N@5","Yelp R@5","N@5"],rows,(7,),"mid",2)+
'''<p class="g">논문 표 2에서 대표 모델만 옮김 · 개선율은 19개 baseline 전체의 1등과 비교한 논문 값</p>
<p>· <b>네 데이터 모두 1위.</b> 표의 8개 지표 중 Yelp R@5(+2.6%)만 통계적으로 뚜렷하지 않음<br>
· <b>Yelp에서 이득이 작음.</b> 평균 구매 간격이 18.6일로 짧아서(나머지는 약 70일 이상) 시간 정보가 덜 필요한 것으로 보임 <span class="g">(해석)</span><br>
· 가장 강한 baseline인 GRAM은 같은 연구팀의 앞선 모델이며, 시간 정보를 쓰지 않음</p>''',sub="Overall Performance")

# 14 ablation
def bars(v,hi,mx=.08,w=600,lw=205):
    s=f'<svg viewBox="0 0 {w} {len(v)*44}" style="width:100%">'
    for i,(n,x) in enumerate(v):
        c="#B5523B" if n in hi else "#B8C3CF"; y=i*44; bw=(w-lw-75)*x/mx
        s+=f'<text x="{lw-10}" y="{y+27}" text-anchor="end" font-size="17" fill="#222">{n}</text><rect x="{lw}" y="{y+8}" width="{bw:.0f}" height="28" rx="3" fill="{c}"/><text x="{lw+bw+8:.0f}" y="{y+28}" font-size="17" font-weight="700" fill="{"#B5523B" if n in hi else "#333"}">{x:.4f}</text>'
    return s+'</svg>'
slide("Experiments",'<div class="row" style="gap:40px"><div class="f"><h2>1. 하나씩 빼 보기</h2><p class="g">Beauty Recall@5</p>'+
bars([("GRUT 전체",.0740),("① 사용자 시간 빼기",.0586),("② 이동 정보 빼기",.0713),("③ 유행 빼기 (λ = 0)",.0726),("글 종류 표시 P 빼기",.0711),("ε 안 쓰기 (ε = 1)",.0681)],("GRUT 전체",))+
'</div><div class="f"><h2>2. 시간을 적는 방법</h2><p class="g">Beauty Recall@5</p>'+
bars([("지금부터 + 날짜",.0740),("지금부터 며칠 전",.0686),("사이 간격 + 날짜",.0618),("아이템 사이 간격",.0606),("날짜만",.0605),("없음",.0586)],("지금부터 + 날짜",))+
'''</div></div><div class="row" style="margin-top:8px">'''+tb(["뺀 것","Beauty","Toys","뜻"],[["① 사용자 시간","−20.8%","−24.2%","성능 향상의 대부분"],["② 이동 정보","−3.6%","−1.8%","조금 도움"],["③ 유행","−1.9%","−1.4%","조금 도움. 대신 재학습 없이 붙일 수 있음"]],(0,),"mid")+'</div>'+
'<p class="g">감소율은 GRUT 전체 대비 상대값(R@5, 표 3·4에서 계산)</p>'+key("효과의 대부분은 “지금부터 며칠 전”을 글로 적어 준 것에서 나옴"),sub="Ablation Study")

# 15 interval + N
def gb():
    d=[("짧음",.101,.079,.091),("중간",.083,.050,.051),("긺",.041,.028,.014)]; s='<svg viewBox="0 0 560 290" style="width:100%"><line x1="20" x2="540" y1="240" y2="240" stroke="#8a94a0"/>'
    for i,(n,*v) in enumerate(d):
        for j,(x,c) in enumerate(zip(v,("#B5523B","#73889F","#B8C3CF"))):
            a=45+i*175+j*46; h=x/.105*195
            s+=f'<rect x="{a}" y="{240-h:.0f}" width="40" height="{h:.0f}" rx="3" fill="{c}"/><text x="{a+20}" y="{233-h:.0f}" text-anchor="middle" font-size="15" font-weight="700" fill="#333">{x:.3f}</text>'
        s+=f'<text x="{45+i*175+66}" y="264" text-anchor="middle" font-size="17" fill="#333">{n}</text>'
    return s+'</svg><p class="g c" style="margin:0"><b style="color:#B5523B">■</b> GRUT &nbsp; <b style="color:#73889F">■</b> HM4SR &nbsp; <b style="color:#B8C3CF">■</b> TiSASRec</p>'
slide("Experiments",'<div class="row" style="gap:40px"><div class="f"><h2>1. 마지막 구매 뒤 오래 지난 사용자</h2><p class="g">Beauty Recall@5 · 그림 3을 눈으로 읽은 어림값</p>'+gb()+
'''<p>· 오래 지날수록 모든 모델이 못 맞힘<br>· <b>긺</b> 그룹에서 HM4SR보다 R@5 <b class="red">+32.6 ~ 46.0%</b> (상대값, 논문)</p></div>
<div class="f"><h2>2. 유행 점수를 다른 모델에 붙이기</h2><p class="g">Recall@5 · 재학습 없음</p>'''+
tb(["모델","Beauty","Toys"],[["IDGenRec","0.0463 → 0.0480","0.0462 → 0.0480"],["LETTER","0.0364 → 0.0373","0.0309 → 0.0324"],["LC-Rec","0.0503 → 0.0521","0.0543 → 0.0574"]])+
'''<p>· 평균 R@5 <b>+4.0%</b>, N@5 <b>+2.9%</b> (상대값)</p>
<h2>3. 걸리는 시간</h2><p>· 사용자 한 명당 beam search 0.1 ~ 0.3초<br>· 유행 점수를 더하는 데는 <b>0.002초</b> 정도</p>
<h2>4. 유행 기간 N</h2><p>· Beauty 7일, Toys 30일이 가장 좋음<br>· 데이터마다 유행이 바뀌는 속도가 다름</p></div></div>''',sub="추가 분석")

# 16 critique
slide("장점과 한계",'''<div class="row" style="gap:26px"><div class="f"><h2>장점</h2><div class="card"><b class="nv">간단함</b><br>모델 구조를 크게 바꾸지 않고 입력 글에 시간을 적는 것만으로 크게 오름</div>
<div class="card"><b class="nv">나눠서 확인함</b><br>세 부분을 하나씩 빼고, 시간을 적는 방법도 여섯 가지를 비교해 무엇이 효과인지 보임</div>
<div class="card"><b class="nv">③은 어디에나 붙음</b><br>재학습 없이 다른 생성형 모델 3개에서도 오름</div></div>
<div style="flex:1.35"><h2>한계</h2><div class="card p"><b class="red">λ가 모든 사용자에게 같음</b> <span class="g">저자가 밝힌 한계</span><br>유행을 따르는 사람과 아닌 사람을 구분하지 않음</div>
<div class="card p"><b class="red">이동 정보에 나중 기록이 섞일 수 있음</b> <span class="g">공개 코드로 확인</span><br>사용자마다 마지막 2개는 빼지만 날짜로는 자르지 않음. 다른 사용자가 더 나중에 산 기록이 들어갈 수 있음.<br>유행 점수는 추천 전날까지만 세므로 괜찮음</div>
<div class="card p"><b class="red">그림 5의 설명이 맞지 않음</b><br>유행 기간 N을 바꾼 그림인데 부록에는 λ = 0으로 쟀다고 함. λ = 0이면 N을 바꿔도 결과가 같아야 하는데 그림은 변함</div>
<div class="card p"><b class="red">뉴스로는 확인되지 않음</b><br>쇼핑과 가게 리뷰뿐임. 새 아이템이 계속 나오는 상황은 다루지 않음</div></div></div>''')

# 17 ideas
slide("우리 연구에 접목할 아이디어",'''<p class="lead">EB-NeRD 뉴스 · SID Transformer 기준 &nbsp;<span class="g">모두 실험 전 아이디어</span></p>
<div class="row" style="align-items:stretch">
<div class="card f"><h3>① 읽은 시각을 입력에 넣기</h3>“몇 시간 전에 읽었나”를 구간으로 나누고, 구간마다 벡터를 하나씩 두어 기사의 SID 벡터에 더함<br><br>예: 1시간 안 / 1일 안 / 3일 안 / 그 이상<br><br><b class="nv">왜</b> GRUT에서 가장 크게 오른 부분이고, 우리에게 없는 정보<br><br><b class="red">걸리는 점</b> 우리 사건 매칭에서는 최근 클릭을 더 크게 세지 않는 쪽이 뽑혔음</div>
<div class="card f"><h3>② 이동 정보를 SID로 세기</h3>“이 기사 다음에 읽은 기사” 대신 “이 c2 다음에 많이 읽은 c2”를 셈<br><br>예: 축구 이적 사건 → 축구 경기 사건<br><br><b class="nv">왜</b> test 정답의 98.3%가 새 기사라 기사끼리는 셀 수 없지만, c2는 새 기사에도 있음<br><br><b class="red">걸리는 점</b> GRUT에서도 효과가 작았고, 우리 c2 신호도 약했음</div>
<div class="card f"><h3>③ 인기도 가중치를 사용자마다</h3>인기 기사를 주로 읽는 사용자는 λ를 크게, 아니면 작게<br><br>예: 최근 읽은 50개의 평균 인기도로 λ를 정함<br><br><b class="nv">왜</b> 우리 λ도 모두에게 같고, GRUT 저자도 다음 할 일로 남겼음<br><br><b class="red">걸리는 점</b> 인기도의 힘이 이미 커서, 바꿔도 조금만 오를 수 있음</div></div>
<div class="panel" style="margin-top:18px">논문의 유행 더하기는 우리의 인기도 결합(직전 12시간 클릭 수)과 거의 같은 방식이다. 그래서 <b>새로 배울 것은 사용자 시간 정보</b>다.</div>''')

# 18 conclusion
slide("Conclusion",'''<h2>Contribution</h2><p>기존 생성형 추천이 아이템의 순서만 봤다면, GRUT는 <b>사용자의 시간 · 아이템의 이동 · 지금의 유행</b>을 함께 본다</p>
<h2>Method</h2><p>① 사용자 시간 정보: 날짜 + 지금부터 며칠 전을 글로 입력<br>② 아이템 이동 정보: 이것 다음에 많이 산 것을 글로 입력<br>③ 유행 더하기: 추론 때 s_beam + λ × s_trend, 재학습 없음</p>
<h2>Result</h2><p>정확도: 1등 baseline 대비 R@5 최대 +15.4%, N@5 최대 +14.3% (상대값)<br>가장 큰 몫: ① 사용자 시간 정보 (빼면 R@5가 21 ~ 24% 줄어듦)</p>
<h2>의미</h2><p>생성형 추천에서 <b>“무엇을 봤나”만큼 “언제 봤나”도 중요하다</b>는 것을 보임. 특히 오랜만에 돌아온 사용자에게 효과가 큼</p>''')

css='''*{box-sizing:border-box}body{margin:0;background:#e9ecf0;color:#111;font-family:"Noto Sans KR","Pretendard","Apple SD Gothic Neo","Malgun Gothic",sans-serif;word-break:keep-all}
.s{position:relative;width:1280px;height:720px;background:#fff;margin:18px auto;padding:22px 34px;overflow:hidden;font-size:18px;line-height:1.5}
h1{font-size:33px;font-weight:900;margin:0;line-height:1.25}.kick{color:#7F9BD1;font-weight:700;font-size:17px}.sub{color:#7F9BD1;font-size:18px;margin:0;font-weight:500}
.body{margin-top:12px}h2{font-size:23px;margin:10px 0 6px}h3{font-size:19px;margin:0 0 2px}p{margin:6px 0}.lead{font-size:20px;margin:0 0 10px}
.g{color:#6b7280;font-size:16px;font-weight:400}.red{color:#B5523B}.nv{color:#2F4B6B}.c{text-align:center}
.row{display:flex;gap:14px}.f{flex:1;min-width:0}.panel{background:#ECF0F8;border-radius:16px;padding:16px 20px;margin:0 0 14px}
.card{border:1px solid #D9DEE6;border-radius:9px;background:#fff;padding:11px 15px;margin-bottom:10px;font-size:17px}.p{background:#FBF3EF;border-color:#EBD3CA}.big{font-size:20px;font-weight:700;color:#B5523B;text-align:center}
.ar{align-self:center;color:#8a94a0;font-size:26px;flex:none}.pl{align-self:center;font-size:24px;color:#8a94a0}
.box{flex:1;background:#DFE7F0;border-radius:8px;padding:10px 8px;text-align:center}.box b{display:block;color:#2F4B6B;font-size:18px}.box span{font-size:15.5px;color:#555}.w{background:#fff;border:1.5px solid #9DB0C6}.o{background:#F5E1D9}.o b{color:#B5523B}
table{border-collapse:separate;border-spacing:0;width:100%;font-size:16.5px;background:#fff;border-radius:8px;overflow:hidden;border:1px solid #DDE2E9}th{background:#E6ECF2;color:#2F4B6B;font-weight:700;padding:6px 9px;text-align:center}td{padding:6px 9px;text-align:center;border-top:1px solid #EBEEF2}.l{text-align:left}tr.hl td{background:#F7E6DF;color:#A34430;font-weight:700}.mid td,.mid th{padding:7px 9px}
table.n{border:0;font-size:16px;margin:4px 0}table.n td{padding:3px 6px}
.tl{display:flex;align-items:center;gap:8px;margin-top:10px;flex-wrap:nowrap}.tl i{font-style:normal;color:#6b7280;font-size:15px;white-space:nowrap}.chip{background:#DFE7F0;color:#2F4B6B;border-radius:7px;padding:5px 11px;font-weight:700;white-space:nowrap}.chip.r{background:#F5E1D9;color:#B5523B}.chip.k{background:#2F4B6B;color:#fff}
.brace{height:16px;border:2px solid #9aa5b1;border-top:0;margin:12px 4px 22px}.q{background:#F2F2F2;border-radius:10px;padding:22px;text-align:center;font-size:21px}
mark{background:#F9F0A6;font-weight:700;padding:2px 8px;font-size:20px}.bar{text-align:center;border-radius:8px;padding:7px;font-weight:700;color:#fff}.nv2{background:#2F4B6B}.rd2{background:#B5523B}
.lane{display:flex;gap:10px;align-items:center;margin-bottom:16px}.lane>b{width:70px;font-size:20px;line-height:1.3}
.pg{position:absolute;right:26px;bottom:12px;color:#9aa0a8;font-size:15px}
.t{display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center}.t h1{font-size:44px}.t p{font-size:27px}
@page{size:1280px 720px;margin:0}@media print{body{background:#fff}.s{margin:0;break-after:page}}'''
title='<section class="s t"><h1>GRUT: Enhancing Time Awareness<br>in Generative Recommendation</h1><p style="margin-top:36px">Sunkyung Lee et al. | EMNLP 2025 Findings</p><p class="g" style="font-size:20px">논문이 어떻게 동작하는지, 한 사용자의 예시로 따라가는 정리</p></section>'
open(sys.argv[1],"w").write(f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=1280"><title>GRUT 논문 정리</title><style>{css}</style></head><body>{title}{"".join(S)}</body></html>')
print(sm,T,f4,r4,f10,r10)
