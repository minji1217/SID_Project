import sys,math
OUT=sys.argv[1]; sys.argv=["x","/dev/null"]
src=open("doc.py").read(); exec(src[:src.index('sec("intro"')])
css=src[src.index("css2='''")+8:]; css=css[:css.index("'''")]
E=math.exp; ln=math.log
w=lambda d:max(E(-d/1024),.8)
NV,RD,GY,GN,OR='#2F4B6B','#B5523B','#8a94a0','#22633B','#C98A2B'
def svg(wd,h,b): return f'<svg viewBox="0 0 {wd} {h}" width="{wd}" role="img" font-family="inherit">{b}</svg>'
def tx(x,y,s,sz=15,c='#1f2328',a='start',b=400): return f'<text x="{x}" y="{y}" font-size="{sz}" fill="{c}" text-anchor="{a}" font-weight="{b}">{s}</text>'
def rc(x,y,w_,h,c,r=4,s='none'): return f'<rect x="{x:.1f}" y="{y}" width="{w_:.1f}" height="{h}" rx="{r}" fill="{c}" stroke="{s}"/>'
def ln_(x,y,x2,y2,c=GY,s=1.5,d=''): return f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{s}" {f"stroke-dasharray={chr(34)}{d}{chr(34)}" if d else ""}/>'
B=[]
def st(n,t_,q,tag,body): B.append((n,t_,f'<section id="s{n}"><div class="hd"><span class="no">{n}</span><div><h2>{t_} <span class="k k{tag[0]}">{tag[1:]}</span></h2><p class="q1">{q}</p></div></div>{body}</section>'))
real=lambda x:f'<div class="real"><b>실제 값</b> {x}</div>'
fake=lambda x:f'<div class="fake"><b>지어낸 값</b> {x}</div>'
res=lambda x:f'<div class="so"><b>결과</b> {x}</div>'
FM='<p class="fm">{}</p>'

# 0
days=[2984,2708,2708,43,0]
def axis(d): return 640-560*ln(d+1)/ln(3200)
pts=[("공구 놀이대",2984,0),("기린 블록 · 촉감 공",2708,1),("소화전 물놀이",43,0),("레고 정리함",0,0)]
b=ln_(60,95,690,95,NV,2)
for n,d,up in pts:
    x=axis(d); c=RD if d==0 else NV
    b+=f'<circle cx="{x:.0f}" cy="95" r="7" fill="{c}"/>'+tx(x,130 if up else 72,n,15,c,'middle',700)+tx(x,150 if up else 52,{2984:'8년 전',2708:'7년 전',43:'43일 전',0:'당일'}[d],14,GY,'middle')
b=svg(740,170,b+tx(690,100,'→ ?',18,RD,'start',700))
st("0","예시 사용자: 장난감 5개를 산 사람","누구에게 무엇을 추천하나?","r실제",'''
<p>논문 부록 표 13에 나오는 실제 사용자다. 마지막에 산 것(target item)을 가려 두고 맞히게 한다.</p>'''+
t(["산 것","산 날","역할"],[["공구 놀이대","2005-10-31","모델이 보는 기록"],["기린 블록","2006-08-03","모델이 보는 기록"],["촉감 공","2006-08-03","모델이 보는 기록"],["소화전 물놀이 호스","2013-11-19","모델이 보는 기록"],["레고 정리함","2014-01-01","모델이 보는 기록 중 가장 최근 것"],["고무줄 팔찌 만들기 (Rainbow Loom)","2014-01-01","target item (정답, 가려 둠)"]],(5,))+
fig(b,"inference timestamp(2014-01-01)에서 본 구매 시점. 최근 쪽을 넓게 그렸다")+
real("Toys 데이터 전체는 사용자 19,412명, 상품 11,924개, 구매 기록 167,597개다. 상품 이름은 쉽게 줄여 옮겼다.")+
note("7년 넘게 쉬었다가 최근에 두 개를 산 사용자다. 오래된 아기 장난감과 최근의 레고 정리함 중 무엇을 볼지가 중요하다."))

# 1
rows=[["레고 정리함","2014-01-01","0일","less than an hour ago"],["소화전 물놀이 호스","2013-11-19","43일","43 ÷ 30 = 1.4 → <b>1 month ago</b>"],["촉감 공","2006-08-03","2,708일","2708 ÷ 365 = 7.4 → <b>7 years ago</b>"],["기린 블록","2006-08-03","2,708일","<b>7 years ago</b>"],["공구 놀이대","2005-10-31","2,984일","2984 ÷ 365 = 8.2 → <b>8 years ago</b>"]]
st("1","Target-relative interval 구하기","산 지 며칠 됐는지 어떻게 적나?","r실제",'''
<p>inference timestamp(추천하는 날, 여기서는 2014-01-01)에서 absolute timestamp(산 날)를 뺀 값이 <b>target-relative interval</b>이다. 30일 미만은 일, 365일 미만은 달, 그 이상은 해로 적고 소수점은 버린다.</p>'''+t(["산 것","absolute timestamp","target-relative interval","글"],rows,(0,))+
note("데이터에는 날짜만 있고 시각이 없다. 그래서 같은 날 산 것은 모두 “less than an hour ago”가 된다. 정말 한 시간 안에 샀다는 뜻은 아니다."))

# 2
st("2","User-level Temporal Context (Cu) 만들기","모델은 실제로 무엇을 읽나?","r실제",'''
<p>상품 이름이 아니라 keyword로 만든 <b>item ID</b>를 쓴다. 최근 것부터 적고, 뒤에 absolute timestamp와 target-relative interval을 붙인다.</p>'''+t(["산 것","item ID (공개 데이터)"],[["레고 정리함","building-bin-plate-divider-drawer"],["소화전 물놀이 호스","water-bath-sprinkle-hydr-spray"],["촉감 공","baby-balls-tick-rounds-bump"],["기린 블록","baby-stack-block-ffe-gir"],["공구 놀이대","cars-ar-reel-pi-2005"],["정답: 고무줄 팔찌","loom-bracelet-band-rainbow-step"]],(5,))+
'''<div class="pr"><b class="nv">The current date is Jan 1, 2014.</b> What would user purchase after <b class="red">building-bin-plate-divider-drawer (Jan 1, 2014, less than an hour ago)</b>, water-bath-sprinkle-hydr-spray (Nov 19, 2013, 1 month ago), baby-balls-tick-rounds-bump (Aug 3, 2006, 7 years ago), baby-stack-block-ffe-gir (Aug 3, 2006, 7 years ago), cars-ar-reel-pi-2005 (Oct 31, 2005, 8 years ago) ?</div>'''+
real("공개 코드의 규칙대로 만든 글이다. 보기 쉽게 ID의 단어를 “-”로 이었다. hydr, ffe처럼 잘린 말은 T5가 단어를 조각으로 나누기 때문이다.")+
note("inference timestamp로 target item을 산 날짜를 넣는다. 무엇을 샀는지는 모르지만 언제 샀는지는 알려 준 상태다."))

# 3
P=[("레고 비행기",0),("공주 왕관",16),("공주 블록 성",16),("자석 블록",16),("요리 놀이",58),("소풍 놀이",73),("과일 바구니",88),("너구리 게임",118),("쿠키 놀이",133)]
tot=sum(w(d) for _,d in P); W2=lambda d:f"{w(d):.4f}"
b=''
for i,(n,d) in enumerate(P):
    y=14+i*31; L=(w(d)-.8)/.2*330+6
    b+=tx(165,y+16,n,15,RD if i==0 else '#1f2328','end',700 if i==0 else 400)+rc(178,y,L,22,RD if i==0 else '#B8C2CE')+tx(188+L,y+16,f"{w(d):.3f} ({d}일)",14,RD if i==0 else '#4b5563')
st("3","Item-level Transition Context (Cv) 만들기","레고 정리함 다음에 사람들은 무엇을 샀나?","r실제",'''
<p>모든 사용자의 Train 기록에서 <b>레고 정리함 → 나중에 산 것</b>을 전부 모은다. 바로 다음이 아니어도 넣는다.</p>
<h4>3-1. Global item transition graph: item pair 모으기</h4>
<p>레고 정리함이 Train 기록에 있는 사용자는 7명이다. 그중 4명은 그 뒤에 산 것이 Train에 없어서, 3명에게서 9쌍이 나온다.</p>'''+
t(["사용자","레고 정리함을 산 날","나중에 산 것 (time interval)"],[["가","2013-04-29","레고 비행기 (0일)"],["나","2013-08-16","자석 블록 (16일) · 요리 놀이 (58일) · 소풍 놀이 (73일) · 과일 바구니 (88일) · 너구리 게임 (118일) · 쿠키 놀이 (133일)"],["다","2014-04-07","공주 왕관 (16일) · 공주 블록 성 (16일)"]],(),left=1)+
'''<h4>3-2. Time-decaying weight와 transition probability 구하기</h4><p>time interval Δt는 레고 정리함을 산 날부터 나중 것을 산 날까지의 날 수다.</p>'''+FM.format("w(Δt) = max( exp(−Δt ÷ τ), c )  (τ = 1024, c = 0.8)")+
t(["나중에 산 것","Δt (일)","exp(−Δt ÷ 1024)","weight w","transition probability p"],[[n,d,f"{E(-d/1024):.4f}",W2(d),f"{w(d):.4f} ÷ {tot:.4f} = <b>{w(d)/tot:.4f}</b>" if i==0 else f"{w(d)/tot:.4f}"] for i,(n,d) in enumerate(P)]+[["합","","",f"{tot:.4f}","1"]],(0,))+
fig(svg(660,300,b),"막대는 0.8부터 그렸다. 모두 한 번씩만 나와서, time interval이 짧은 순서가 곧 순위다")+
res("1위는 <b>레고 비행기</b>다. top-k = 1개만 쓴다.")+
'''<h4>3-3. Prompt transformation: last L = 2개 item을 글로 바꾸기</h4>
<div class="pr">after building-bin-plate-divider-drawer, users often buy: <b class="red">building-creator-lons-tail-scor</b> (레고 비행기)<br>after water-bath-sprinkle-hydr-spray, users often buy: <b class="red">pretend-kitchen-cabinets-upscale-faucet</b> (주방 놀이)</div>
<p class="g">소화전 물놀이 호스는 29쌍이 나온다. 주방 놀이를 포함한 3개가 모두 Δt = 0일이라 w = 1로 동점이고, 코드에서는 먼저 센 것이 뽑힌다.</p>'''+
real("Toys 전체에서 쌍은 1,065,189개이고, 서로 다른 “A → B”는 961,579개다. 그중 92.5%가 <b>딱 한 번</b> 나왔다. 상품의 52.5%는 1위 neighboring item도 한 번만 나온 것이다. “users often buy”라기보다 “한 번이라도 산 것”인 경우가 많다.")+
note("<b>미래 기록이 섞여 있다.</b> 사용자 다의 구매는 2014년 4월이다. inference timestamp는 2014-01-01이므로 아직 일어나지 않은 일이다. 레고 정리함은 9쌍 중 2쌍, 소화전 물놀이 호스는 29쌍 중 6쌍이 inference timestamp 뒤의 구매다. 이 사용자에게서는 1위가 바뀌지 않는다."))

# 4
st("4","Context aggregation: Cu와 Cv 합치기","두 context를 어떻게 한꺼번에 쓰나?","f지어낸 값",'''
<p>shared encoder가 Cu와 Cv를 <b>따로</b> 인코딩한다(parallel encoding). 그다음 context-type embedding P를 더하고, Cv에서 온 것에는 ε = 0.01을 곱한다. 공개 코드는 Cv를 상품마다 나누어 인코딩하므로 여기서는 Cv가 2개다.</p>'''+
flow(("Cu","1개",""),("Shared encoder","토큰마다 벡터","w"),("+ P0","context-type embedding","w"),("Xu","그대로","w"))+flow(("Cv","2개",""),("Shared encoder","토큰마다 벡터","w"),("+ P1, P2","context-type embedding","w"),("ε · Xv","ε = 0.01을 곱함","o"))+
t(["context","encoder output H","P","X = H + P","ε","decoder가 받는 값"],[["Cu","(0.80,&nbsp;0.20)","(0.02,&nbsp;0.01)","(0.82,&nbsp;0.21)","—","<b>(0.82,&nbsp;0.21)</b>"],["Cv (레고 정리함)","(0.60,&nbsp;0.50)","(−0.01,&nbsp;0.03)","(0.59,&nbsp;0.53)","0.01","<b>(0.0059,&nbsp;0.0053)</b>"],["Cv (소화전)","(0.10,&nbsp;0.90)","(0.03,&nbsp;−0.02)","(0.13,&nbsp;0.88)","0.01","<b>(0.0013,&nbsp;0.0088)</b>"]])+
fake("벡터 숫자다. 실제로는 토큰마다 512차원 벡터가 있고, 공개 저장소에 학습된 모델이 없어서 진짜 값을 구할 수 없다. ε = 0.01과 계산 순서는 실제와 같다.")+
note("ε은 transition pattern이 user-specific signal을 덮지 않게 한다. 다만 decoder가 cross-attention으로 얼마나 참고할지는 학습으로 정해진다."))

# 5
pr=[("loom",.10),("bracelet",.50),("band",.80),("rainbow",.55),("step",.83)]
m0='−4.00 ÷ 5 = <b>−0.80</b>'
S_=sum(-ln(p) for _,p in pr)
st("5","Item ID generation과 beam score","어떻게 배우고, 점수는 어떻게 나오나?","f지어낸 값",'''
<p>decoder가 <b>loom → bracelet → band → rainbow → step</b>을 순서대로 만든다. 다음 토큰의 확률은 앞 토큰을 본 뒤에 정해진다.</p>'''+
t(["토큰"]+[a for a,_ in pr]+["합"],[["모델이 준 확률"]+[f"{p:.2f}" for _,p in pr]+[""],["log 확률"]+[f"{ln(p):.2f}".replace('-','−') for _,p in pr]+[f"<b>{-S_:.2f}</b>".replace('-','−')]])+
f'''<ul><li><b>학습할 때:</b> cross-entropy loss = −(합) = <b>{S_:.2f}</b>. 정답 토큰의 확률을 높여 이 값을 줄인다.</li><li><b>추천할 때:</b> 후보마다 같은 방법으로 log 확률을 더하고, ID 길이로 나눈다. {m0}. 이것이 <b>beam score s_beam</b>이다. beam search로 높은 것부터 50개를 남긴다. 논문 식에는 길이로 나누는 부분이 없고, 공개 코드의 기본 설정에 있다.</li></ul>'''+
fake("확률이다. target item의 ID는 실제 값이다.")+
note("추천할 때는 prefix tree(Trie)를 써서 실제로 있는 상품의 ID만 만든다. 예를 들어 loom-bracelet 다음에는 그렇게 이어지는 상품이 있는 토큰만 고를 수 있다."))

# 6
c=[("레고 6칸 보관함",7),("스타워즈 상자",1),("레고 시티 상자",0),("스타워즈 다리 상자",1),("고무줄 팔찌 (정답)",48)]
tr=lambda r,m=48:ln(r/m+1)
c2=[3,1,0,1,31]
st("6","Trend score 구하기","요즘 무엇이 많이 팔렸나?","r실제",'''
<p>논문의 실제 후보 5개다. window size N = 30일 동안 <b>팔린 횟수 r_i</b>(number of appearances)를 세고, 모든 상품 중 <b>가장 많이 팔린 횟수 max_j r_j</b>(maximum frequency)로 나눈다. 여기서는 고무줄 팔찌의 48번이다.</p>'''+FM.format("s_trend = log( r_i ÷ max_j r_j + 1 )")+
t(["후보","r_i","r_i ÷ 48","trend score","논문 표 13의 값"],[[n,r,f"{r/48:.4f}",f"log({r/48+1:.4f}) = <b>{tr(r):.4f}</b>",f"{tr(r):.4f}"] for n,r in c],(4,))+
real("다섯 값이 논문 표 13과 소수점 넷째 자리까지 같다. 데이터에서 횟수를 직접 세어 확인했다. 레고 시티 상자는 비슷한 상품이 둘인데 둘 다 0번이다.")+
'''<h4>그런데 세는 범위가 논문 설명과 다르다</h4>
<p>논문은 recommendation day(추천하는 당일)를 뺀다고 했고, 공개 코드는 Test 기록을 빼고 센다. 그대로 세면 표 13과 다른 값이 나온다. 표 13의 값은 <b>당일과 모든 사용자의 Test 구매까지 셀 때만</b> 나온다.</p>'''+
t(["후보","표 13과 맞는 방법<br>(당일 · Test 포함)","논문 · 공개 코드의 방법<br>(당일 · Test 제외)"],[[n,f"{r}번 → {tr(r):.4f}",f"{r2}번 → {tr(r2,31):.4f}"] for (n,r),r2 in zip(c,c2)],(4,))+
note("<b>왜 문제인가.</b> 고무줄 팔찌 48번에는 이 사용자가 당일 산 <b>정답 구매 1번</b>도 들어 있다. 맞혀야 할 답을 세는 데 쓴 셈이다. 다만 이 상품은 어느 방법으로 세어도 가장 많이 팔려서 점수가 0.6931로 같다.")+
note("<b>조심할 점.</b> 확인한 것은 표 13의 사례 하나다. 논문의 전체 성능(Recall@5 등)도 이렇게 계산했는지는 알 수 없다. 공개 코드는 Test를 빼고 센다."))

# 7
sb=[-.60,-.66,-.70,-.74,-.80]; fi=[s+.5*tr(r) for s,(n,r) in zip(sb,c)]
o=sorted(range(5),key=lambda i:-fi[i]); rk={i:o.index(i) for i in range(5)}
assert o==[4,0,1,2,3]
m=lambda v,k=2:f"{v:.{k}f}".replace('-','−')
b=tx(190,20,'beam score만 (λ = 0)',14,GY,'end',700)+tx(500,20,'final score (λ = 0.5)',14,GY,'start',700)
for i,(n,r) in enumerate(c):
    y=50+i*34; y2=50+rk[i]*34; cl=RD if i==4 else NV
    b+=tx(190,y+5,f"{i+1}위 {n}",15,cl,'end',700 if i==4 else 400)+ln_(205,y,485,y2,cl if i==4 else '#B8C2CE',3 if i==4 else 1.8)+f'<circle cx="205" cy="{y}" r="4" fill="{cl}"/><circle cx="485" cy="{y2}" r="4" fill="{cl}"/>'+tx(500,y2+5,f"{rk[i]+1}위 {n}",15,cl,'start',700 if i==4 else 400)
st("7","Score aggregation: beam score + λ × trend score","정답이 몇 위로 올라가나?","m순위는 실제",FM.format("s_final = s_beam + λ × s_trend  (λ = 0.5)")+
t(["후보","beam score","0.5 × trend score","final score","순위"],[[n,m(sb[i]),f"0.5 × {tr(r):.4f} = {.5*tr(r):.3f}",f"<b>{m(fi[i],3)}</b>",f"{i+1}위 → <b>{rk[i]+1}위</b>"] for i,(n,r) in enumerate(c)],(4,))+
fig(svg(690,205,b),"논문 표 13의 실제 순위 변화")+
real("λ = 0일 때와 λ = 0.5일 때의 순위는 논문 표 13에 나온 그대로다.")+
fake("beam score다. 논문에 없어서, 실제 순위와 어긋나지 않게 정했다. 정답의 −0.80은 5번에서 계산한 값이다. 실제로 알 수 있는 것은 이것뿐이다: 정답이 1위로 올라갔으니, 원래 1위와의 점수 차는 0.5 × (0.6931 − 0.1361) = <b>0.279보다 작았다.</b>")+
res("정답인 고무줄 팔찌가 <b>5위에서 1위</b>로 올라갔다.")+
'<p class="g">표 8의 Toys 최종 설정은 λ = 0.4인데, 표 13은 λ = 0.5의 결과를 보여 준다.</p>')

# 8
st("8","채점하기","좋아진 것이 지표에 보이나?","r실제",
t(["","정답 순위","Recall@5","NDCG@5 = 1 ÷ log₂(순위 + 1)"],[["beam score만 (λ = 0)","5위","1 (5위 안)",f"1 ÷ log₂(6) = <b>{1/math.log2(6):.4f}</b>"],["final score (λ = 0.5)","1위","1 (5위 안)","1 ÷ log₂(2) = <b>1</b>"]],(1,))+
'''<p>이 사용자만 보면 <b>Recall@5는 그대로</b>다. 5위 안에만 있으면 1점이기 때문이다. 순위가 오른 것은 NDCG@5에만 보인다.</p>'''+
real("모든 사용자의 점수를 평균하면 논문의 표가 된다. Toys에서 GRUT의 Recall@5는 0.0769다. w/o trend score는 0.0758이라, 전체에서는 이 예시만큼 크게 달라지지 않는다."))

# 9
st("9","Inference timestamp shift","같은 사람도 추천이 달라지나?","r실제",'''
<p>이번에는 논문 표 12의 다른 사용자다. RC 헬기 용품을 여러 번 사고, 마지막에 소피아 목걸이 장난감을 샀다. 산 것은 그대로 두고 <b>inference timestamp만</b> 바꾼다.</p>'''+
t(["산 것","산 날","inference timestamp<br>2013-12-30","inference timestamp<br>2014-06-30"],[["RC 헬기 · 배터리 용품","2013-02-18","315일 → 10 months ago","497일 → 1 year ago"],["RC 헬기","2013-05-03","241일 → 8 months ago","423일 → 1 year ago"],["소피아 목걸이","2013‑12‑30","0일 → less than an hour ago","182일 → 6 months ago"]],(2,))+
t(["추천 순위","2013-12-30","2014-06-30"],[["1위","소피아 동물 친구","전압 측정기"],["2위","소피아 왕실 가족","RC 헬기 (Double Horse)"],["3위","소피아 침대","RC 헬기 (WL V911)"],["4위","마법의 성 친구들","RC 헬기 (WL V912)"],["5위","마법의 성 선물 세트","드론 (Syma)"]])+
real("추천 결과는 논문 표 12, 날짜 계산은 데이터에서 한 것이다. 상품 이름은 줄여 옮겼다.")+
res("산 직후에는 방금 산 <b>소피아</b>(short-term interest), 반년 뒤에는 자주 샀던 <b>RC 헬기</b>(long-term interest)를 추천한다. 순서만 보는 모델은 두 날의 입력이 같아서 추천도 같다."))

css+='''.hd{display:flex;gap:16px;align-items:flex-start;margin-top:64px;border-top:1px solid #dde2e9;padding-top:30px}.hd h2{margin:2px 0}.no{flex:none;width:46px;height:46px;border-radius:50%;background:#2F4B6B;color:#fff;font-weight:700;font-size:21px;display:grid;place-items:center}
.k{font-size:13px;font-weight:700;border-radius:5px;padding:2px 8px;vertical-align:4px;white-space:nowrap}.kr{background:#DDEFE3;color:#22633B}.kf{background:#FBE9D2;color:#8A5210}.km{background:#DFE7F0;color:#2F4B6B}
.real,.fake{border-radius:10px;padding:12px 16px;margin:14px 0;font-size:16px}.real{background:#EAF6EF}.real>b:first-child{color:#22633B;margin-right:6px}.fake{background:#FDF2E2}.fake>b:first-child{color:#8A5210;margin-right:6px}.so>b:first-child{margin-right:6px}.fm{background:#F3F6FA;border-radius:8px;padding:9px 14px;text-align:center;font-weight:700;color:#2F4B6B}
.map{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin:18px 0}.map a{display:block;text-decoration:none;color:#1f2328;background:#F3F6FA;border-radius:9px;padding:10px;font-size:14.5px;line-height:1.45}.map b{display:block;color:#2F4B6B;font-size:16px}
@media(max-width:600px){.map{grid-template-columns:1fr 1fr}.sc td.l:not(:first-child){white-space:normal;min-width:230px}}@media print{.hd{margin-top:26px;padding-top:18px;break-after:avoid}.real,.fake,.fm{break-inside:avoid}.fm{break-after:avoid}tr{break-inside:avoid}}'''
mp=[("0","예시 사용자","장난감 5개"),("1","Target-relative interval","43일 → 1 month ago"),("2","Cu","item ID + 시간"),("3","Cv","정리함 → 레고 비행기"),("4","Context aggregation","Cv에 ε = 0.01"),("5","Beam score","loom-bracelet-…"),("6","Trend score","48번 → 0.6931"),("7","Final score","5위 → 1위"),("8","채점","NDCG 0.39 → 1"),("9","Inference timestamp","소피아 → RC 헬기")]
M='<div class="map">'+"".join(f'<a href="#s{a}"><b>{a}. {x}</b>{y}</a>' for a,x,y in mp)+'</div>'
open(OUT,"w").write(f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GRUT 실제 예시</title><style>{css}</style></head><body><main><h1>GRUT 실제 예시, 숫자로 끝까지</h1><p>실제 사용자 한 명이 <b>구매 기록 → Cu · Cv → item ID generation → trend-aware inference → 채점</b>을 거치는 과정을 한 단계씩 계산한다. Toys 데이터의 최종 설정(τ = 1024, c = 0.8, k = 1, L = 2, ε = 0.01, N = 30일)을 쓴다.</p>{M}<p><span class="k kr">실제</span> 공개 데이터로 직접 계산했거나 논문에 나온 값 &nbsp; <span class="k kf">지어낸 값</span> 학습된 모델이 있어야 알 수 있어서 설명용으로 정한 값</p>{"".join(b for *_,b in B)}</main></body></html>')
