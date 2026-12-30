import re
R='/home/user/SID_Project/reports/'
def run(src,dst,edits):
    s=open(src,encoding='utf8').read()
    for a,b,n in edits:
        c=s.count(a)
        if c!=n: print('!!',c,n,a[:70])
        s=s.replace(a,b)
    open(R+dst,'w',encoding='utf8').write(s); return s
def linefix(src,start,new):
    L=open(src,encoding='utf8').read().split('\n'); k=[i for i,l in enumerate(L) if l.startswith(start)]
    assert len(k)==1,(len(k),start); L[k[0]]=new; open(src,'w',encoding='utf8').write('\n'.join(L))
E='e2.html'; open(E,'w',encoding='utf8').write(open('e.html',encoding='utf8').read())
# --- 2A: 구성 요소와 T5 토큰
linefix(E,'<p>여기까지 말한 5개·6개는','<p>T5는 글을 토큰으로 나누고, 토큰마다 정해진 번호(token ID)로 바꾼다. item ID도 같은 방법으로 바꾼다. 공개 ID 파일을 T5 tokenizer에 직접 넣어 보니 <b>상품 11,924개 모두 구성 요소 1개가 T5 토큰 1개</b>였다. 그래서 5개짜리 item ID는 토큰 5개, 6개짜리는 토큰 6개다. 여기에 끝을 알리는 EOS 토큰이 하나 더 붙는다.</p>')
linefix(E,'<div class="sc"><table><tr><th class="l">구분</th><th class="l">예시</th><th class="l">의미</th>','''<div class="sc"><table><tr><th class="l">파란 카메라의 item ID</th><th>baby</th><th>camera</th><th>font</th><th>digital</th><th>tough</th><th>0</th><th>EOS</th></tr><tr><td class="l">T5 token ID</td><td>1871</td><td>1861</td><td>4088</td><td>1125</td><td>3429</td><td>632</td><td>1</td></tr></table></div>
<div class="sc"><table><tr><th class="l">고무줄 팔찌의 item ID</th><th>loom</th><th>bracelet</th><th>band</th><th>rainbow</th><th>step</th><th>EOS</th></tr><tr><td class="l">T5 token ID</td><td>14351</td><td>15073</td><td>1928</td><td>21567</td><td>1147</td><td>1</td></tr></table></div>''')
linefix(E,'<div class="fake"><b>지어낸 값</b> 원리 설명을 위해 6개 구성 요소 중','<div class="real"><b>실제 값</b> T5 tokenizer로 직접 바꾼 번호다. target item이 파란 카메라라면 모델이 맞혀야 하는 정답(label)은 EOS까지 7개, 고무줄 팔찌라면 6개다.</div>')
linefix(E,'<p>GRUT은 T5 tokenizer 기반으로 만들어진','<p><b>왜 다르게 나뉘지 않나.</b> 파일에는 구성 요소 사이에 구분자 “|”가 들어 있다. 그래서 앞뒤 단어가 붙어 다른 토큰이 되는 일이 없다. 공개 코드는 토큰으로 나눈 뒤 구분자(token ID 1820, 9175)를 지운다. 이 문서의 “-”는 보기 쉽게 적은 것이고, 모델이 만드는 토큰이 아니다.</p>')
linefix(E,'<p class="note"><b>주의.</b> T5에서','<p class="note"><b>주의.</b> item ID 끝의 글자 0은 token ID가 632이고, 글자 1은 536이다. token ID 0(시작·빈칸 채우기)이나 token ID 1(EOS)과는 다른 것이다. 또 band와 bands, lego와 LEGO는 서로 다른 토큰이다.</p>')
linefix(E,'<p>고무줄 팔찌는 클러스터에서','<p>비슷한 상품은 5개 토큰이 모두 같을 수 있다. 그러면 어느 상품인지 구별할 수 없으므로 <b>뒤에 숫자를 하나 붙인다.</b></p>')
# --- 5A-2A
linefix(E,'<p>2A의 두 item ID를 서로','<p>2A의 두 item ID를 서로 다른 Train 샘플의 target item이라고 하자. 모델이 맞혀야 하는 토큰은 아래와 같다. 겹쳐서 숫자가 붙은 ID는 <b>그 숫자도 맞혀야 하는 토큰</b>이다.</p>')
linefix(E,'<div class="fake"><b>지어낸 값</b> 이해를 위해 각 구성 요소가','<div class="real"><b>실제 값</b> 두 item ID와 토큰 순서는 공개 데이터와 T5 tokenizer로 확인한 것이다. <b>지어낸 것</b>은 두 상품이 같은 batch에 들어왔다는 상황이다.</div>')
linefix(E,'<p>예측할 정답이 카메라의','<p>파란 카메라의 6번째에서는 decoder가 앞의 정답 <code>baby-camera-font-digital-tough</code>를 받고 <b>0</b>을 맞힌다. 분홍 카메라라면 같은 것을 받고 <b>1</b>을 맞힌다. EOS도 맞혀야 하는 토큰이다.</p>')
linefix(E,'<div class="pr"><b>실제 계산:</b>','<div class="pr"><b>파란 카메라의 경우</b><br>decoder 입력 = [시작, baby, camera, font, digital, tough, 0]<br>정답(label) = [baby, camera, font, digital, tough, 0, EOS]</div>')
linefix(E,'<p>즉 5개 구성 요소의 item ID에','<p>길이가 짧은 고무줄 팔찌의 7번째 자리는 빈칸(padding)이고, loss를 구할 때 뺀다. 논문 식은 토큰마다 구한 −log 확률을 <b>더하고</b>, 공개 코드는 그것을 <b>평균</b>한다.</p>')
# --- 5-2
linefix(E,'<p>이 그림은 구성 요소 수준의','<p>공개된 11,924개 ID 전체에서도 <code>baby-camera-font-digital-tough</code> 다음에 올 수 있는 것은 0과 1뿐이다. 실제 Trie는 단어 대신 T5 token ID로 만든다.</p>')
linefix(E,'<div class="note"><b>학습과 추론의 차이.</b>','<div class="note"><b>학습과 추론의 차이.</b> 학습할 때는 앞의 <b>정답</b> 토큰을 받고 다음 토큰을 맞힌다. 추론할 때는 <b>모델이 앞에서 만든</b> 토큰을 받고, Trie가 허용한 토큰만 이어 간다. trend score를 더해도 순위만 바뀌고 item ID는 바뀌지 않는다.</div>')
s=open(E,encoding='utf8').read()
# k-means 단계 번호
i=s.index('<div class="km-step">'); 
s=re.sub(r'(<div class="km-step"><div class="hd"><span class="no">)(\d)<',r'\1K\2<',s)
print('K badges',len(re.findall(r'class="no">K\d<',s)))
open(E,'w',encoding='utf8').write(s)
ed=[
('GRUT 실제 예시 · T5 학습 통합본</title>','GRUT 실제 예시</title>',1),
('실제 사용자 사례 + T5 내부 계산·학습 과정 통합본','실제 사용자 사례로 보는 전처리 · 학습 · 추론',1),
('문맥 결합 → Decoder·학습 → Beam Search → trend-aware inference','context aggregation → decoder·학습 → beam search → Trend-aware Inference',1),
('<div class="map"><a href="#s0">','''<div class="sc"><table><tr><th class="l">언제</th><th class="l">하는 일</th><th>번호</th></tr><tr><td class="l"><b>전처리</b> (학습 전)</td><td class="l">target-relative interval, item ID, global item transition graph를 구하고 Cu와 Cv를 글로 만든다</td><td>1 · 2 · 2A · 3</td></tr><tr><td class="l"><b>모델 계산</b> (학습과 추론 모두)</td><td class="l">encoder → context aggregation → decoder</td><td>3A · 4 · 4A</td></tr><tr><td class="l"><b>학습</b></td><td class="l">정답 토큰의 확률이 높아지도록 파라미터를 바꾼다</td><td>5A</td></tr><tr><td class="l"><b>추론</b></td><td class="l">beam score에 trend score를 더해 순위를 정하고 채점한다</td><td>5 · 6 · 7 · 8</td></tr></table></div><p class="g">9번은 다른 사용자의 사례, 10번은 정리다. 처음 읽을 때는 3A와 5A-3의 미분 계산을 건너뛰어도 흐름을 따라갈 수 있다.</p><div class="map"><a href="#s0">''',1),
('사용자·날짜·ID·전이 표·횟수는','사용자·날짜·item ID·transition 표·횟수는',1),
('GRAM은 상품을 큰 묶음에서 작은 묶음으로 나누면서,','GRAM은 상품을 큰 묶음(cluster)에서 작은 묶음으로 나누면서,',1),
('(위의 3~5단계)','(위의 K3~K5)',1),('(이 6단계)','(이 K6)',1),('2~5단계를 다시','K2~K5를 다시',1),
('실제 item ID 생성 코드는 공개되지 않았다.','실제 item ID 생성 코드는 공개되지 않았다. 공개 ID 11,924개를 세어 보니 한 ID 안에서 같은 토큰이 반복된 경우는 없었다. 이 추정과 맞는다.',1),
('을 전부 모은다. 바로 다음이 아니어도 넣는다.</p>','''을 전부 모은다. 바로 다음이 아니어도 넣는다.</p>
<div class="note"><b>레고 정리함만 계산하는 것이 아니다.</b> 학습 전에 <b>모든 사용자의 Train 기록에서 모든 상품의 쌍</b>을 한 번에 구해 표로 저장해 둔다. 한 사용자가 A → B → C 순서로 샀다면 A → B, A → C, B → C가 모두 들어간다. Cv를 만들 때는 이 표에서 최근에 산 상품을 찾아 1위를 적기만 한다. 아래는 그 표에서 레고 정리함 부분만 꺼내 본 것이다.</div>''',1),
('3-2. Time-decaying weight와 transition probability 구하기','3-2. Time-weighted transition graph: time-decaying weight와 transition probability 구하기',1),
('이후 토큰 확률은 5번 자료처럼 가정값을 사용한다.','두 번째 토큰부터의 확률은 5번에 나오는 지어낸 값을 쓴다.',1),
('Encoder에는 사용자 문맥과 전이 문맥만 넣으며 가려진 정답 ID를 같이 넣지 않는다.','Encoder에는 Cu와 Cv만 넣고, target item의 item ID는 넣지 않는다.',1),
('encoder는 주로 Cu를 잘 읽는 방향으로 학습된다고 볼 수 있다. 논문에서 확인한 내용은 아니다.','이 예시에서는 Cv에서 온 gradient가 훨씬 작다. 다만 실제 gradient의 크기는 ε만으로 정해지지 않으므로, 실제 학습에서도 이만큼 차이가 나는지는 알 수 없다.',1),
('아래에서는 설명용으로 ID의 5개 어휘 조각을 5개 토큰으로 가정하고 EOS와 실제 tokenizer 세부 처리를 생략한다.','이 item ID는 토큰 5개와 EOS로 되어 있다. 아래에서는 계산을 줄이려고 EOS를 뺐다.',1),
('이후 유행으로 순위를 바꾸더라도','이후 trend score로 순위를 바꾸더라도',1),
('item ID 구성 요소 단위의 Trie 설명 그림','세 item ID로 그린 Trie',1),
('다음 허용 구성 요소 (이 세 ID만 놓고 본 경우)','다음에 올 수 있는 토큰',1),
('문자 0에 대응하는 토큰</td>','0</td>',1),
('고무줄 팔찌 (5개 구성 요소)','고무줄 팔찌 (토큰 5개)',1),('파란 카메라 (6개 구성 요소)','파란 카메라 (토큰 6개)',1),
('item ID 구성 요소 수</th>','토큰 수</th>',1) ,
('item ID 구성 요소와 T5 토큰은 무엇이 다른가?','item ID는 T5 토큰으로 몇 개인가?',1),
('<th class="l">고무줄 팔찌 (토큰 5개)','<th>고무줄 팔찌 (토큰 5개)',1),('<th class="l">파란 카메라 (토큰 6개)','<th>파란 카메라 (토큰 6개)',1),
('메타데이터 → 텍스트 ID','메타데이터 → item ID',1),
('<td class="l">전이 그래프</td>','<td class="l">global item transition graph</td>',1),
('기존 실제 예시 값 유지','공개 데이터로 계산한 실제 값',1),
('<td class="l">전이</td>','<td class="l">Cv</td>',1),
('<td class="l">유행</td>','<td class="l">Trend-aware Inference</td>',1),
('추론에서는 후보 생성 이후 유행 정보를 별도로 더한다','추론에서는 후보를 만든 뒤 trend score를 더한다',1),
('학습, Beam Search, 유행 점수</a>','학습, beam search, trend score</a>',1),
('추천 시점에 상대적인 시간 정보를 자연어 prompt로 제공한다는 점','target-relative interval을 글(prompt)로 넣는다는 점',1),
]
e=run(E,'GRUT_실제예시_최종.html',ed)
D=[
('STEP 2. global item transition graph: pair마다','STEP 2. Time-weighted transition graph: pair마다',1),
('3일 전에 레고를 샀다면 inference timestamp에도 레고에 관심이 있을 가능성이 크다','3일 전에 레고를 샀다면 추천하는 시점에도 여전히 레고에 관심이 있을 가능성이 크다',1),
('<b>inference timestamp에는 레고에 관심이 있다</b>','<b>추천하는 시점에 레고에 관심이 있다</b>',1),
('inference timestamp 당일는 뺀다','inference timestamp 당일은 뺀다',1),
('<span>final score 순위</span>','<span>이 점수로 순위를 정함</span>',1),
('및 Figure 2</a> · </p>','및 Figure 2</a></p>',1),
('모두 짝짓는다.</p>','모두 짝짓는다. 이 계산은 <b>학습 전에 모든 상품에 대해 한 번만</b> 해 두고, Cv를 만들 때는 찾아 쓰기만 한다.</p>',1),
('여기서 5개·6개는 공개 ID의 구성 요소 수이며 특수 토큰을 포함한 모델 입력 길이와 구분한다.','T5 tokenizer로 직접 바꿔 보니 11,924개 모두 구성 요소 1개가 T5 토큰 1개였다. 정답(label)에는 여기에 EOS가 하나 더 붙어 6개 또는 7개가 된다.',1),
('band와 bands, lego와 LEGO는 서로 다른 문자열이며 토큰 또는 토큰 시퀀스가 달라질 수 있다.','band와 bands, lego와 LEGO는 서로 다른 토큰이다.',1),
('본문의 개념과 구현에서 달라지는 세부 사항을 구분한다.</p>','본문의 개념과 구현에서 달라지는 세부 사항을 구분한다.</p><div class="so">처음 읽을 때는 건너뛰어도 된다. 논문의 흐름은 7절까지로 충분하다.</div>',1),
]
d=open('d.html',encoding='utf8').read()
d=re.sub(r'<a href="https://chatgpt\.com[^"]*"([^>]*)>',r'<a href="GRUT_실제예시_최종.html">',d)
open('d2.html','w',encoding='utf8').write(d)
d=run('d2.html','GRUT_논문설명_최종.html',D)
for n,x in(('d',d),('e',e)):
    ids=re.findall(r'\sid="([^"]+)"',x); print(n,'dup',[i for i in set(ids) if ids.count(i)>1],'broken',[h for h in re.findall(r'href="#([^"]+)"',x) if h not in ids],'chatgpt' in x, [w for w in('유행','통합본','무게','힌트') if w in x])
    o=e if n=='d' else d
    for h in re.findall(r'href="GRUT_[^"#]*#([^"]+)"',x): print('cross',h,('id="%s"'%h) in o)
