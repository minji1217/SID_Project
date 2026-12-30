import re
s=open('doc_c2.py').read()
g=lambda n,x:f'<span class=tgt{n}>{x}</span>'
P,K,C,H,X=g(1,'논문'),g(2,'실험 결과'),g(3,'코드 확인'),g(4,'해석'),g(5,'예시')
def tg(x):
    for a,b in (('[P]',P),('[K]',K),('[C]',C),('[H]',H),('[X]',X)): x=x.replace(a,b)
    return x
def r(a,b,n=1):
    global s
    a,b=tg(a),tg(b)
    assert s.count(a)==n,(s.count(a),a[:70]); s=s.replace(a,b)
def cut(a,b,new):
    global s
    a,b=tg(a),tg(b)
    assert s.count(a)==1,(s.count(a),a); i=s.index(a); j=s.index(b,i); s=s[:i]+tg(new)+s[j:]

# ---- 1
r('사용자: “레고 경찰서 (14일 전)”<br>아이템: “레고 경찰서 다음에는 레고 소방차”','user-level: “레고 경찰서 (14 days ago)”<br>item-level: “After 레고 경찰서, users often buy: 레고 소방차”')
r('사용자 쪽을 빼면 21~24%, 아이템 쪽을 빼면 2~4% 떨어진다','w/o user-level은 21~24%, w/o item-level은 2~4% 떨어진다')
r('재학습 없이, 추천할 때 최근 유행을 점수로 더한다','재학습 없이, 추론할 때 trend score를 beam score에 더한다')
r('빼면 1~2% 떨어진다. 유행 점수는','w/o trend score는 1~2% 떨어진다. trend score는')
# ---- 2
r('한 사용자의 기록, 여러 사용자가 함께 보이는 구매 흐름, 지금의 유행이 모두 시간 정보다.','한 사용자의 행동(individual user behavior), 모든 사용자의 transition pattern, item-level trend가 모두 시간 정보다.')
r('“12월 1일”은 계절을 알려 주고, “14일 전”은 얼마나 최근인지 알려 준다.','“12월 1일” 같은 absolute timestamp와 “14일” 같은 relative time interval은 서로 다른 신호를 준다.')
# ---- 3 
r('<h4>STEP 1. 사용자마다 간격을 구한다','<h4>STEP 1. 사용자마다 time interval을 구한다')
r('<p>간격 = 정답을 산 날','<p>time interval = target item(정답)을 산 날')
r('<h4>STEP 2. 간격에 따라 사용자를 세 그룹으로 나누고, 따로 채점한다</h4>','<h4>STEP 2. time interval에 따라 사용자를 Short · Middle · Long으로 나누고, 따로 채점한다</h4>')
r('["그룹","간격 예시",','["그룹","time interval 예시",'); r('["짧음","3일','["Short","3일'); r('["중간","한 달','["Middle","한 달'); r('["긺","반년','["Long","반년')
r('TiSASRec은 짧은 그룹에서','TiSASRec은 Short 그룹에서'); r('긴 그룹에서는 <b>약 1명','Long 그룹에서는 <b>약 1명')
# ---- 4
cut('<p>[P] 핵심은 <b>“언제”에','</section>' if 0 else 'sec("method"','''<p>[P] GRUT는 시간 정보를 세 가지로 나누어 쓴다. 아래 용어는 모두 논문의 용어이고, 이 뒤로 그대로 쓴다.</p>\'\'\'+
t(["논문 용어","뜻","누구의 기록","예시 사용자에게는"],[["<b>User-level Temporal Context</b> (Cu)","산 상품마다 absolute timestamp와 target-relative interval을 적은 글","이 사용자","레고 경찰서 (Dec 1, 2013, 14 days ago)"],["<b>Item-level Transition Context</b> (Cv)","각 상품 다음에 사용자들이 자주 산 상품을 적은 글","모든 사용자","After 레고 경찰서, users often buy: 레고 소방차"],["<b>Trend Score</b> (s_trend)","최근 N일 동안의 number of appearances로 구한 점수","모든 사용자의 최근 N일","레고 소방차가 최근 30일에 60번 팔림"]])+
\'\'\'<p>[P] Cu와 Cv를 입력에 넣는 것이 <b>Time-aware Prompting</b>이고, trend score를 추론할 때 더하는 것이 <b>Trend-aware Inference</b>다.</p>
<h3>왜 세 가지가 모두 필요한가</h3>
<p>[H] 세 정보가 서로 무엇을 채워 주는지 예시로 풀면 이렇다.</p>
<h4>Cu만 있으면: collective transition pattern이 없다</h4>
<p>“레고 경찰서(14 days ago), 인형 옷(12 months ago), 곰인형(1 year ago)”을 보면 <b>지금은 레고에 관심이 있다</b>는 것을 안다. 하지만 소방차일지, 기차일지, 보관함일지는 알기 어렵다. 이때 Cv가 “레고 경찰서 다음에는 <b>소방차</b>를 자주 산다”고 알려 준다.</p>
<h4>Cv만 있으면: target-relative interval이 없다</h4>
<p>Cv의 글에는 날짜가 없다. 그래서 아래 두 사람에게 똑같은 글이 나온다.</p>\'\'\'+
t(["","레고 경찰서를 산 때","Cv","소방차 추천은?"],[["사용자 A","14일 전","After 레고 경찰서: 레고 소방차","좋은 추천"],["사용자 B","2년 전","After 레고 경찰서: 레고 소방차","관심이 바뀌었을 수 있음"]])+
\'\'\'<p>이때 Cu가 “14 days ago”인지 “2 years ago”인지 알려 준다.</p>
<h4>Cu와 Cv만 있으면: 학습 뒤에 바뀐 item trend를 모른다</h4>
<p>레고 소방차는 원래 있던 상품인데, 학습이 끝난 뒤 갑자기 많이 팔리기 시작했다고 하자. 모델은 이 변화를 모른다. 그래서 trend score가 <b>기존 상품의 최근 trend</b>를 반영한다. 처음 나온 상품을 추천하게 해 주는 방법은 아니다.</p>
<p class="g">Cu만으로 전혀 못 맞힌다는 뜻은 아니다. 모델은 학습하면서 다른 사용자의 구매도 보기 때문이다. 실제로 w/o item-level도 성능이 조금만 낮다(6.3).</p>
<h3>넣는 자리가 다르다 [P]</h3>\'\'\'+
t(["","어디에","언제"],[["Cu · Cv","encoder의 <b>입력</b> (prompt)","학습 + 추론"],["trend score","decoder가 낸 <b>beam score</b>에 더함","추론만"]])+
flow(("Cu · Cv","prompt",""),("Encoder","Cu와 Cv를 따로 인코딩","w"),("Decoder","item ID와 beam score","w"),("Trend score","beam score에 더함","o"),("Final score","최종 순위","w"))+
\'\'\'<h3>예시 사용자로 따라가면 [X]</h3>
<ol><li>Cu와 Cv를 만든다.</li><li>encoder가 Cu와 Cv를 <b>따로</b> 인코딩한다. Cv에는 ε = 0.01을 곱해서 user-specific signal을 덮지 않게 한다.</li><li>decoder가 beam search로 후보 item ID를 만든다. beam score는 레고 보관함이 1위다.</li><li>trend score를 더한 final score는 레고 소방차가 1위다.</li></ol>\'\'\'+
t(["후보","beam score","+ λ × trend score","final score","순위"],[["레고 보관함","−1.10","+ 0.4 × 0.05","−1.08","1위 → 2위"],["레고 소방차","−1.25","+ 0.4 × 0.47","−1.06","2위 → <b>1위</b>"]],(1,))+
\'\'\'<p class="g">점수는 설명용 예시. trend score를 구하는 방법은 5.4에서 설명한다.</p>\'\'\'+
note("[H] <b>왜 trend score만 따로 더하나?</b> trend는 계속 바뀐다. 모델에 넣고 배우게 하면 바뀔 때마다 다시 학습해야 한다. 추론할 때 더하면 number of appearances만 새로 세면 된다."))

''')
# ---- 5.1
r('5.1. 사용자 시간 정보 <small>User-level Temporal Context</small>','5.1. User-level Temporal Context (Cu)')
r('산 아이템마다 <b>날짜</b>와 <b>추천 시점부터 며칠 전</b>인지를 글로 붙인다.','산 아이템마다 <b>absolute timestamp</b>(산 날짜)와 <b>target-relative interval</b>(inference timestamp에서 산 날짜를 뺀 값)을 글로 붙인다.')
r('<h4>“추천 시점”은 언제인가</h4>','<h4>Inference timestamp는 언제인가</h4>')
r('<b>문제마다 정답을 산 날짜를 “지금”으로 둔다.</b> 한 사람의 기록에서 문제가 여러 개 나오고, 문제마다 “지금”이 다르다.','<b>문제마다 target item(정답)을 산 날짜를 inference timestamp로 둔다.</b> 한 사람의 기록에서 문제가 여러 개 나오고, 문제마다 inference timestamp가 다르다.')
r('["학습 문제","정답","“지금”","모델이 보는 기록"]','["학습 문제","target item","inference timestamp","모델이 보는 기록"]')
r('곰인형 (<b>10일 전</b>)','곰인형 (<b>10 days ago</b>)'); r('인형 옷 (346일 전) · 곰인형 (<b>356일 전</b>)','인형 옷 (346일) · 곰인형 (<b>356일</b>)')
r('같은 곰인형이 문제 1에서는 10일 전, 문제 2에서는 356일 전이 된다. 단계마다 “지금”은 이렇게 다르다.','같은 곰인형의 target-relative interval이 문제 1에서는 10일, 문제 2에서는 356일이다. 단계마다 inference timestamp는 이렇게 다르다.')
r('["단계","GRUT의 “지금”",','["단계","GRUT의 inference timestamp",')
r('<h4>STEP 1. “지금”에서 산 날짜를 빼고, 글로 바꾼다</h4>','<h4>STEP 1. Target-relative interval을 구하고, 글로 바꾼다</h4>')
r('“지금”은 2013-12-15이다.','inference timestamp는 2013-12-15이다.')
r('["아이템","산 날짜","간격","글"]','["아이템","absolute timestamp","target-relative interval","글"]')
r('<h4>STEP 2. 한 문장으로 잇는다','<h4>STEP 2. Cu를 만든다')
r('<b>추천 시점에 따라 단기 관심과 장기 관심 중 무엇을 더 볼지 모델이 배우게 한다.</b>','<b>inference timestamp에 따라 short-term interest와 long-term interest 중 무엇을 더 볼지 모델이 배우게 한다.</b>')
r('["묻는 시점","마지막 구매로부터","더 보는 관심","추천"]','["inference timestamp","마지막 구매로부터","더 보는 관심","추천"]')
r('"단기: 방금 산 것"','"short-term interest: 방금 산 것"'); r('"장기: 전에 여러 번 산 것"','"long-term interest: 전에 자주 산 것"')
r('<h4>단기와 장기는 어떻게 구분하나</h4>','<h4>Short-term과 long-term interest는 어떻게 구분하나</h4>')
r('“30일 안이면 단기” 같은 기준도, 단기용 · 장기용 모델도 없다.','“30일 안이면 short-term” 같은 기준도, 각각을 위한 모델도 없다.')
r('어떤 기록을 얼마나 볼지 비율을 정한다(attention). 이 비율이 “며칠 전”이라는 글에','어떤 기록을 얼마나 볼지 정한다(cross-attention). 이 비율이 target-relative interval에')
r('비율이 최근 기록에 몰리면 단기 관심을, 예전에 여러 번 산 것에 퍼지면 장기 관심을 본 셈이다.','비율이 최근 기록에 몰리면 short-term interest를, 예전에 자주 산 것에 퍼지면 long-term interest를 본 셈이다.')
r('t(["묻는 시점","소피아 인형"','t(["inference timestamp","소피아 인형"')
r('<b>묻는 시점</b>은 “언제 추천하나”이다. 산 물건은 똑같고 “지금” 날짜만 다르다.','<b>Inference timestamp</b>는 “언제 추천하나”이다. 산 물건은 똑같고 추천하는 날짜만 다르다.')
r('<h4>왜 “아이템 사이 간격”만으로는 부족한가</h4>','<h4>왜 relative interval만으로는 부족한가</h4>')
r('아이템 사이 간격만 적으면','relative interval(연달아 산 두 아이템 사이의 간격)만 적으면')
r('추천 시점이 그 레고를','inference timestamp가 그 레고를'); r('“추천 시점부터 며칠 전”으로 적으면 알 수 있다.','target-relative interval로 적으면 알 수 있다.')
r('<b>평가할 때 “오늘”은 정답을 산 날짜다.</b>','<b>평가할 때 inference timestamp는 target item을 산 날짜다.</b>')
r('"산 날","단어 ID"]','"산 날","item ID"]')
# ---- 5.2
r('5.2. 아이템 이동 정보 <small>Item-level Transition Context</small>','5.2. Item-level Transition Context (Cv)')
r('<b>“이것 다음에 많이 산 것”</b>을 찾는다.','<b>item transition pattern</b>(특정 상품 다음에 보통 무엇을 사는지)을 찾는다.')
r('<h4>STEP 1. 순서가 있는 모든 쌍을 모은다</h4>','<h4>STEP 1. Global item transition graph: 모든 item pair를 모은다</h4>')
r('"만들어지는 쌍"]','"만들어지는 item pair"]')
r('<h4>STEP 2. 쌍마다 간격에 따라 무게를 준다</h4>','<h4>STEP 2. Time-weighted transition graph: pair마다 time-decaying weight를 준다</h4>')
r('<div class="pr"><b>간격 = 나중 것을 산 날 − 레고 경찰서를 산 날</b><br>사용자 A: 레고 경찰서(3월 1일) → 레고 소방차(3월 6일), 간격 <b>5일</b></div>','<div class="pr"><b>time interval Δt = 나중 것을 산 날 − 레고 경찰서를 산 날</b><br>사용자 A: 레고 경찰서(3월 1일) → 레고 소방차(3월 6일), Δt = <b>5일</b></div>')
r('5.1의 “지금부터 며칠 전”과는 다르다.','5.1의 target-relative interval과는 다르다.')
r('무게 w = max(exp(−간격 / τ), c). 간격이 짧을수록 1에 가깝고, 아무리 길어도 c보다 작아지지 않는다.','<b>w(Δt) = max(exp(−Δt / τ), c)</b>. time interval이 짧을수록 1에 가깝다. τ는 decay speed(줄어드는 속도), c는 minimum weight(가장 작은 값)를 정한다.')
r('["간격","exp(−간격 / 1024)","무게 w"]','["time interval Δt","exp(−Δt / 1024)","weight w"]')
r('"나중 것을 산 날","간격","무게 w"]','"나중 것을 산 날","Δt","weight w"]')
r('<h4>STEP 3. 같은 아이템끼리 더해 비율로 만든다</h4>','<h4>STEP 3. Transition probability p를 구한다</h4><p>같은 상품의 weight를 더하고, 전체 합으로 나눈다.</p>')
r('["나중에 산 것","w 합","비율 p"]','["나중에 산 것","weight의 합","transition probability p"]')
r('<h4>STEP 4. 가장 높은 것을 글로 적는다</h4>','<h4>STEP 4. Prompt transformation: top-k neighboring item을 글로 바꾼다</h4>')
r('최근 L = 2개 아이템마다 상위 k = 1개씩','last L = 2개 item마다 top-k = 1개씩')
r('한 번 산 것의 무게는','한 번 산 것의 weight는')
r('상품 100개 중 약 52개는 <b>1위로 뽑힌 상품도 딱 한 번</b> 나왔다.','상품 100개 중 약 52개는 <b>1위 neighboring item도 딱 한 번</b> 나왔다.')
r('글에는 “많이 산다”고 적히지만','글에는 “users often buy”라고 적히지만')
# ---- 5.3
cut('<h3 class="m">5.3. 두 글을','<h4>학습: 정답 토큰의','''<h3 class="m">5.3. Context-integrated ID Generation</h3>
<p>[P] Cu와 Cv를 합쳐서(context aggregation) target item의 ID를 만든다.</p>
<div class="pr"><b class="nv">Cu</b> (5.1, 이 사용자의 기록)<br>레고 경찰서(14 days ago), 인형 옷(12 months ago), 곰인형(1 year ago)<br><b class="red">Cv</b> (5.2, 모든 사용자의 transition pattern)<br>After 레고 경찰서, users often buy: 레고 소방차</div>
<p>[P] Cv의 영향이 너무 크면 <b>user-specific signal</b>(이 사용자의 신호)을 덮어 버릴 수 있다. 그래서 두 context를 따로 인코딩하고, Cv에는 작은 값 ε을 곱해서 합친다.</p>
<h4>STEP 1. Parallel encoding: Cu와 Cv를 따로 인코딩한다</h4>\'\'\'+
flow(("Cu","user-level",""),("Shared encoder","Hu","w"),("+ Pu","context-type embedding","w"),("Xu","그대로","w"))+flow(("Cv","item-level",""),("Shared encoder","Hv","w"),("+ Pv","context-type embedding","w"),("ε · Xv","ε = 0.01을 곱함","o"))+
t(["하는 일","왜","Cu","Cv"],[["shared encoder로 인코딩 (H)","글을 벡터로 바꾸려고","(0.80, 0.20)","(0.60, 0.50)"],["context-type embedding P를 더함 (X = H + P)","어느 context인지 구분하려고","+ (0.02, 0.01)<br>= (0.82, 0.21)","+ (−0.01, 0.03)<br>= (0.59, 0.53)"],["Xv에만 ε을 곱함","transition pattern의 영향을 줄이려고","그대로<br><b>(0.82, 0.21)</b>","× 0.01<br><b>(0.0059, 0.0053)</b>"]],(2,))+
\'\'\'<p class="g">[X] 벡터 숫자는 지어낸 값이다. 실제로는 토큰마다 훨씬 긴 벡터가 있다.</p>
<p>[K] w/o epsilon(ε = 1)은 Beauty의 Recall@5가 0.0740에서 0.0681로 떨어진다(6.3).</p>
<h4>STEP 2. Decoder가 cross-attention으로 item ID를 만든다</h4>
<p>[P] Xu와 ε · Xv를 더하지 않고 <b>이어 붙여</b> unified embedding matrix X = [Xu ; ε · Xv]를 만든다. decoder가 cross-attention으로 X를 보면서 “레고 → 소방 → 차”를 한 토큰씩 만든다.</p>
<h4>Item ID를 왜 keyword로 만드나</h4>\'\'\'+
t(["","피아노 장난감의 ID","T5가 처음에 아는 것"],[["숫자 코드","(12, 305, 41)","모름. 305의 뜻을 처음부터 배워야 한다 (우리 SID가 이쪽)"],["<b>GRUT</b>","musical-piano-concert-keyboard-displays","piano, musical을 이미 봐서 악기 종류라는 것을 어느 정도 안다"]])+
\'\'\'<p class="g">[P] 상품 설명에서 TF-IDF 점수가 높은 keyword를 뽑아 item ID로 쓴다. [H] T5가 처음에 아는 것을 비교한 칸은 해석이다. 숫자 코드는 지어낸 예시다.</p>
''')
r('<h4>학습: 정답 토큰의 확률을 높인다</h4>','<h4>Training objective: 정답 토큰의 확률을 높인다 (cross-entropy loss)</h4>')
# ---- 5.4
cut('<h3 class="m">5.4. 유행 더하기','<h4>STEP 3. 더해서 순위를','''<h3 class="m">5.4. Trend-aware Inference</h3>
<p>[P] 학습이 끝난 뒤에도 item trend는 계속 바뀐다. 이 변화를 추론할 때 점수로 더한다. <b>재학습은 없다.</b></p>
<h4>STEP 1. Beam score s_beam [P]</h4><p>beam search로 후보 item ID를 만들며 매긴 점수(토큰 로그 확률의 합)다. prefix tree(Trie)를 써서 실제로 있는 ID만 만든다.</p>
<h4>STEP 2. Trend score를 구한다 [P]</h4>
<div class="pr"><b>s_trend(i) = log( r_i / max_j r_j + 1 )</b><br>r_i = 상품 i의 number of appearances<br>max_j r_j = 모든 상품의 r 중 가장 큰 값 (maximum frequency)</div>
<h4>r_i: 최근 N일 동안 팔린 횟수</h4>
<p>논문은 “number of appearances”라고 쓴다. 모든 사용자의 구매 기록에서 <b>그 상품이 팔린 횟수</b>다. 정답으로 나온 횟수가 아니다. window size N = 30일(Toys)만 세고, recommendation day(추천하는 당일)는 뺀다.</p>
<p>recommendation day가 12월 15일일 때, 레고 소방차의 r은 이렇게 센다.</p>\'\'\'+
t(["누가","산 날","산 것","레고 소방차의 r에 세나"],[["사용자 A","12월 3일","레고 소방차","<b>+1</b>"],["사용자 B","12월 10일","레고 소방차","<b>+1</b>"],["사용자 C","12월 10일","곰인형","안 셈 (다른 상품)"],["사용자 D","9월 1일","레고 소방차","안 셈 (30일이 지남)"],["사용자 E","12월 15일","레고 소방차","안 셈 (당일)"]],(0,1))+
\'\'\'<p class="g">[X] 지어낸 기록이다. 이 다섯 줄만 보면 r = 2이고, 아래에서는 전체를 세었더니 60이었다고 하자.<br>[C] 공개 코드는 Validation을 평가할 때 Train만, Test를 평가할 때 Train + Validation을 센다. Test의 정답 구매는 세지 않는다.</p>
<h4>max_j r_j: 가장 많이 팔린 상품의 횟수</h4>
<p>같은 30일 동안 <b>모든 상품</b>의 r을 센 뒤, 그중 가장 큰 값을 고른다. 아래에서는 고무줄 팔찌의 100이다. 모든 상품을 이 값으로 나눈다.</p>\'\'\'+
t(["상품","r_i","r_i ÷ max_j r_j","trend score"],[[n,(f"<b>{r}</b> (가장 큼)" if r==100 else r),f"{r} ÷ 100 = {r/100:.2f}",f"log({r/100:.2f} + 1) = <b>{log(r/100+1):.2f}</b>"] for n,b,r in sorted(cand,key=lambda x:-x[2])],(0,))+
\'\'\'<p>[H] 60번이 많은 것인지는 60만 봐서는 모른다. 1등이 100번이면 많은 편이고, 1등이 10,000번이면 아주 적은 편이다. 그래서 1등에 비해 얼마나 팔렸는지로 바꾼다. 1등은 항상 log 2 = 0.69, 한 번도 안 팔린 상품은 log 1 = 0이다.</p>
<p>[P] 이렇게 나누면(normalization) 상품 사이의 relative importance가 유지되고, log를 쓰면 아주 큰 값이 점수를 지배하지 않는다.</p>
''')
r('<h4>STEP 3. 더해서 순위를 다시 매긴다: s_final','<h4>STEP 3. Score aggregation: s_final')
r('가장 유행하는 고무줄 팔찌는','trend score가 가장 높은 고무줄 팔찌는'); r('<b>모델 점수가 비슷한 후보끼리만','<b>beam score가 비슷한 후보끼리만')
r('후보에 없는 상품은 아무리 유행해도','후보에 없는 상품은 trend score가 아무리 높아도')
# ---- 6
r('6.3. 하나씩 빼 보기: ①을 뺄 때 가장 크게 떨어진다','6.3. Ablation study: w/o user-level이 가장 크게 떨어진다')
r('"GRUT 전체"','"GRUT"'); r('"① 사용자 시간 빼기"','"w/o user-level (Cu 없음)"'); r('"② 이동 정보 빼기"','"w/o item-level (Cv 없음)"'); r('"③ 유행 빼기"','"w/o trend score (λ = 0)"'); r('"②를 줄이지 않기 (ε = 1)"','"w/o epsilon (ε = 1)"')
r('<p>②를 줄이지 않으면(ε = 1) ②를 아예 뺀 것(0.0713)보다도 낮다. 5.3에서 ②를 줄이는 이유와 맞는다.</p>','<p>w/o epsilon은 w/o item-level(0.0713)보다도 낮다. 5.3에서 Cv에 ε을 곱하는 이유와 맞는다.</p>')
r('“성능의 20.8%는 ① 덕분”','“성능의 20.8%는 Cu 덕분”')
r('6.4. 시간을 적는 방법: “지금부터”와 날짜를 함께 적을 때 가장 좋다','6.4. Time information type: Target-relative + Absolute가 가장 좋다')
r('("지금부터 + 날짜 (GRUT)",.0740),("지금부터 며칠 전",.0686),("사이 간격 + 날짜",.0618),("아이템 사이 간격",.0606),("날짜만",.0605),("없음",.0586)],("지금부터 + 날짜 (GRUT)",)','("Target-relative + Absolute",.0740),("Target-relative intervals",.0686),("Relative + Absolute",.0618),("Relative intervals",.0606),("Absolute timestamps",.0605),("None",.0586)],("Target-relative + Absolute",)')
r('하나만 적을 때는 “지금부터 며칠 전”이 가장 좋고, 날짜를 함께 적으면 더 오른다.','하나만 쓸 때는 target-relative interval이 가장 좋고, absolute timestamp를 함께 쓰면 더 오른다.')
r('6.5. 오랜만에 온 사용자: 관찰 2가 나아졌나?','6.5. Time interval group: 관찰 2가 나아졌나?')
r('정답 바로 전 구매로부터 오래 지난 그룹에서,','정답 바로 전 구매로부터 오래 지난 Long 그룹에서,')
r('<b>유행 기간 N:</b>','<b>window size N:</b>'); r('<b>이동 정보 개수 k:</b>','<b>neighboring item 개수 k:</b>'); r('<b>다른 모델에 유행만 더하기:</b>','<b>다른 모델에 trend-aware inference만 적용:</b>'); r('유행을 더하는 데 약','trend score를 더하는 데 약')
# ---- 7, add
r('사용자의 시간 · 아이템의 이동 · 지금의 유행까지 보게 했다.','user-level temporal pattern · item transition pattern · item trend까지 보게 했다.')
r('① 날짜와 며칠 전을 글로 입력 ② 이것 다음에 많이 산 것을 글로 입력 ③ 추론할 때 기존 후보에 유행 점수를 더해 순위를 바꿈','Time-aware Prompting(Cu와 Cv를 입력)과 Trend-aware Inference(추론할 때 beam score에 trend score를 더함)')
r('하나씩 뺐을 때는 ①을 뺀 경우가 가장 크게 떨어진다.','ablation study에서는 w/o user-level이 가장 크게 떨어진다.')
r('유행을 따르는 사람과 아닌 사람을','trend를 따르는 사람과 아닌 사람을')
r('<b>이동 정보에 미래 기록이 섞인다.</b>','<b>item transition graph에 미래 기록이 섞인다.</b>'); r('이동 통계를 만들 때 날짜로는','transition graph를 만들 때 날짜로는'); r('그래서 추천 시점보다 나중에','그래서 inference timestamp보다 나중에')
r('<b>표 13의 유행 점수는','<b>표 13의 trend score는'); r('유행 기간 N을 바꾼','window size N을 바꾼')
r('<b>2. 이동 정보를 c2로 세기</b>','<b>2. transition pattern을 c2로 세기</b>'); r('GRUT에서 ②를 뺐을 때 차이가','GRUT에서 w/o item-level의 차이가')
r('③ 유행 더하기는 우리의','trend-aware inference는 우리의')
open('doc.py','w').write(s)
