s=open('ex_c1.py').read()
def r(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a[:70]); s=s.replace(a,b)
# 0,1
r('마지막에 산 것을 가려 두고 맞히게 한다.','마지막에 산 것(target item)을 가려 두고 맞히게 한다.')
r('"정답 (가려 둠)"]],(5,)','"target item (정답, 가려 둠)"]],(5,)')
r('"오늘(2014-01-01)에서 본','"inference timestamp(2014-01-01)에서 본'); r("0:'오늘'}","0:'당일'}")
r('st("1","지난 날짜를 글로 바꾸기","며칠 전에 샀는지 어떻게 적나?"','st("1","Target-relative interval 구하기","산 지 며칠 됐는지 어떻게 적나?"')
r('<p>오늘(2014-01-01)에서 산 날을 뺀다.','<p>inference timestamp(추천하는 날, 여기서는 2014-01-01)에서 absolute timestamp(산 날)를 뺀 값이 <b>target-relative interval</b>이다.')
r('t(["산 것","산 날","지난 날","글"]','t(["산 것","absolute timestamp","target-relative interval","글"]')
# 2
r('st("2","사용자 글 만들기 (첫 번째 글)"','st("2","User-level Temporal Context (Cu) 만들기"')
r('상품 이름이 아니라 <b>단어 ID</b>를 쓴다. 최근 것부터 적고, 뒤에 날짜와 지난 시간을 붙인다.','상품 이름이 아니라 keyword로 만든 <b>item ID</b>를 쓴다. 최근 것부터 적고, 뒤에 absolute timestamp와 target-relative interval을 붙인다.')
r('"단어 ID (공개 데이터)"','"item ID (공개 데이터)"')
r('“오늘 날짜”로 정답을 산 날짜를 넣는다.','inference timestamp로 target item을 산 날짜를 넣는다.')
# 3
r('st("3","이것 다음에 많이 산 것 찾기"','st("3","Item-level Transition Context (Cv) 만들기"')
r('<h4>3-1. 쌍 모으기</h4>','<h4>3-1. Global item transition graph: item pair 모으기</h4>')
r('"나중에 산 것 (며칠 뒤)"','"나중에 산 것 (time interval)"')
r('<h4>3-2. 무게와 비율 구하기</h4>','<h4>3-2. Time-decaying weight와 transition probability 구하기</h4><p>time interval Δt는 레고 정리함을 산 날부터 나중 것을 산 날까지의 날 수다.</p>')
r('w = max( exp(−며칠 ÷ 1024), 0.8 )','w(Δt) = max( exp(−Δt ÷ τ), c )  (τ = 1024, c = 0.8)')
r('["나중에 산 것","며칠","exp(−며칠 ÷ 1024)","w","비율 p = w ÷ 합"]','["나중에 산 것","Δt (일)","exp(−Δt ÷ 1024)","weight w","transition probability p"]')
r('간격이 짧은 순서가 곧 순위다','time interval이 짧은 순서가 곧 순위다')
r('상위 k = 1개만 쓴다.','top-k = 1개만 쓴다.')
r('<h4>3-3. 최근 L = 2개 상품에 대해 글로 적기</h4>','<h4>3-3. Prompt transformation: last L = 2개 item을 글로 바꾸기</h4>')
r('29쌍이 나온다. 주방 놀이를 포함한 3개가 모두 0일이라 w = 1로','29쌍이 나온다. 주방 놀이를 포함한 3개가 모두 Δt = 0일이라 w = 1로')
r('1위로 뽑힌 상품도 한 번만 나온 것이다. “많이 산 것”이라기보다','1위 neighboring item도 한 번만 나온 것이다. “users often buy”라기보다')
r('오늘은 2014-01-01이므로','inference timestamp는 2014-01-01이므로'); r('6쌍이 오늘 뒤의 구매다','6쌍이 inference timestamp 뒤의 구매다')
# 4
r('st("4","세 글을 읽고 합치기","글 세 개를 어떻게 한꺼번에 쓰나?"','st("4","Context aggregation: Cu와 Cv 합치기","두 context를 어떻게 한꺼번에 쓰나?"')
r('②의 글 1개와 ③의 글 2개를 encoder가 <b>따로</b> 읽는다. 그다음 종류를 알리는 벡터 P를 더하고, ③에서 온 것은 ε = 0.01을 곱한다.','shared encoder가 Cu와 Cv를 <b>따로</b> 인코딩한다(parallel encoding). 그다음 context-type embedding P를 더하고, Cv에서 온 것에는 ε = 0.01을 곱한다. 공개 코드는 Cv를 상품마다 나누어 인코딩하므로 여기서는 Cv가 2개다.')
r('("사용자 글","② 1개",""),("encoder","단어마다 벡터","w"),("+ P0","첫 번째 글이라는 표시","w"),("그대로","","w")','("Cu","1개",""),("Shared encoder","토큰마다 벡터","w"),("+ P0","context-type embedding","w"),("Xu","그대로","w")')
r('("이동 글","③ 2개",""),("encoder","②와 같은 것","w"),("+ P1, P2","몇 번째 글인지 표시","w"),("× 0.01","작게 줄임","o")','("Cv","2개",""),("Shared encoder","토큰마다 벡터","w"),("+ P1, P2","context-type embedding","w"),("ε · Xv","ε = 0.01을 곱함","o")')
r('["글","encoder가 낸 벡터","P","더한 값","곱하기","decoder가 받는 값"]','["context","encoder output H","P","X = H + P","ε","decoder가 받는 값"]')
r('["사용자 글","(0.80','["Cu","(0.80'); r('["이동 글 1"','["Cv (레고 정리함)"'); r('["이동 글 2"','["Cv (소화전)"')
i=s.index('st("4"'); j=s.index('# 5\n'); import re
b=re.sub(r'\((−?\d[\d.]*), (−?\d[\d.]*)\)',r'(\1,&nbsp;\2)',s[i:j]); s=s[:i]+b+s[j:]
r('실제로는 단어마다 512차원','실제로는 토큰마다 512차원')
r('평소에는 사용자 글이 크게 들리고, 이동 글은 작게 들리는 셈이다. 다만 decoder가 얼마나 참고할지는 학습으로 정해진다.','ε은 transition pattern이 user-specific signal을 덮지 않게 한다. 다만 decoder가 cross-attention으로 얼마나 참고할지는 학습으로 정해진다.')
# 5
r('st("5","정답 ID를 한 토큰씩 만들기"','st("5","Item ID generation과 beam score"')
r('다음 단어의 확률은 앞 단어를','다음 토큰의 확률은 앞 토큰을')
r('손해(loss) = −(합)','cross-entropy loss = −(합)'); r('정답 단어의 확률을','정답 토큰의 확률을')
r('이것이 ⑦의 <b>s_beam</b>이다. 높은 것부터 50개를 남긴다.','이것이 <b>beam score s_beam</b>이다. beam search로 높은 것부터 50개를 남긴다. 논문 식에는 길이로 나누는 부분이 없고, 공개 코드의 기본 설정에 있다.')
r('확률이다. 정답의 단어 ID는','확률이다. target item의 ID는')
r('추천할 때는 실제로 있는 상품의 ID만 만들 수 있게 막는다. 예를','추천할 때는 prefix tree(Trie)를 써서 실제로 있는 상품의 ID만 만든다. 예를')
r('상품이 있는 단어만 고를','상품이 있는 토큰만 고를')
# 6
r('st("6","최근 유행 점수 구하기"','st("6","Trend score 구하기"')
r('최근 30일 동안 팔린 횟수 r을 세고, 가장 많이 팔린 상품으로 나눈다.','window size N = 30일 동안 <b>팔린 횟수 r_i</b>(number of appearances)를 세고, 모든 상품 중 <b>가장 많이 팔린 횟수 max_j r_j</b>(maximum frequency)로 나눈다. 여기서는 고무줄 팔찌의 48번이다.')
r('s_trend = log( r ÷ 가장 많이 팔린 횟수 + 1 )','s_trend = log( r_i ÷ max_j r_j + 1 )')
r('["후보","r","r ÷ 48","s_trend"','["후보","r_i","r_i ÷ 48","trend score"')
r('논문은 추천하는 당일을 뺀다고 했고','논문은 recommendation day(추천하는 당일)를 뺀다고 했고')
r('이 사용자가 오늘 산 <b>','이 사용자가 당일 산 <b>')
# 7
r("'모델 점수만 (λ = 0)'","'beam score만 (λ = 0)'"); r("'유행을 더한 뒤 (λ = 0.5)'","'final score (λ = 0.5)'")
r('st("7","모델 점수에 유행 더하기"','st("7","Score aggregation: beam score + λ × trend score"')
r('t(["후보","s_beam","0.5 × s_trend","s_final","순위"]','t(["후보","beam score","0.5 × trend score","final score","순위"]')
r('fake("s_beam이다.','fake("beam score다.'); r('−0.80은 ⑤에서','−0.80은 5번에서')
# 8
r('"유행을 더하기 전","5위"','"beam score만 (λ = 0)","5위"'); r('"유행을 더한 뒤","1위"','"final score (λ = 0.5)","1위"')
r('유행을 뺀 모델은 0.0758','w/o trend score는 0.0758')
# 9
r('st("9","묻는 날짜를 바꾸면"','st("9","Inference timestamp shift"')
r('<b>오늘 날짜만</b> 바꾼다','<b>inference timestamp만</b> 바꾼다')
r('"2013-12-30에 물으면","2014-06-30에 물으면"','"inference timestamp<br>2013-12-30","inference timestamp<br>2014-06-30"')
r('바로 물으면 방금 산 <b>소피아</b>, 반년 뒤에 물으면 여러 번 샀던 <b>RC 헬기</b>를 추천한다.','산 직후에는 방금 산 <b>소피아</b>(short-term interest), 반년 뒤에는 자주 샀던 <b>RC 헬기</b>(long-term interest)를 추천한다.')
# map
i=s.index('mp=['); j=s.index('\nM=',i)
s=s[:i]+'mp=[("0","예시 사용자","장난감 5개"),("1","Target-relative interval","43일 → 1 month ago"),("2","Cu","item ID + 시간"),("3","Cv","정리함 → 레고 비행기"),("4","Context aggregation","Cv에 ε = 0.01"),("5","Beam score","loom-bracelet-…"),("6","Trend score","48번 → 0.6931"),("7","Final score","5위 → 1위"),("8","채점","NDCG 0.39 → 1"),("9","Inference timestamp","소피아 → RC 헬기")]'+s[j:]
r('<b>구매 기록 → 글 → ID 생성 → 유행 더하기 → 채점</b>','<b>구매 기록 → Cu · Cv → item ID generation → trend-aware inference → 채점</b>')
open('ex.py','w').write(s)
