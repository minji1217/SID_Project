from lib import *
# 1
s=new(L1); T(s,20,170,920,'GRUT: Enhancing Time Awareness\nin Generative Recommendation',32,b=True,al='c',f='Noto Sans KR Black')
T(s,20,290,920,'Sunkyung Lee et al. | EMNLP 2025 Findings',26,al='c'); T(s,474,482,470,'261229\n',18,al='r')
N(s,'''GRUT = Generative Recommender Using Time awareness

생성형 추천이 지금까지 "산 순서"만 봤는데, "언제 샀는지"와 "요즘 무엇이 많이 팔리는지"까지 보게 한 연구

*날짜는 발표일에 맞게 고치기''')
# 2 intro
s=new(); H(s,'Introduction')
T(s,27,62,520,'생성형 추천(GR, Generative Recommendation)',20,b=True)
T(s,27,94,540,'기존: 아이템마다 점수를 매겨 순위를 정함\n→ GR: 구매 이력을 글로 넣으면, 다음 아이템의 ID를 토큰 하나씩 생성',15)
T(s,27,156,520,'시간 정보 문제',20,b=True)
T(s,27,188,520,'- 기존 GR은 아이템의 **순서**만 봄\n- 2일 만에 샀든 1년 만에 샀든 똑같이 취급\n→ 취향이 인형에서 {r:레고}로 바뀌어도, 많이 산 {n:인형}을 추천',15)
I(s,'f1',578,62,364,'논문 그림 1: 시간 정보가 없으면 인형, 있으면 레고를 추천'); T(s,578,242,364,'Fig 1. Illustration of our motivation',11,c=GR,al='c')
T(s,27,280,520,'기존 연구들',20,b=True)
TB(s,40,316,[150,350,370],[['','Discriminative (아이템마다 점수)','Generative (ID를 생성)'],['Sequential\n(순서만)','GRU4Rec, HGN, SASRec,\nBERT4Rec, FDSA, S³Rec','P5, TIGER, LC-Rec, LETTER,\nIDGenRec, TransRec, ELMRec, GRAM'],['Temporal\n(시간 정보)','TiSASRec, TGSRec, TCPSRec, TiCoSeRec,\nTGCL4SR, HM4SR, HORAE','GRUT (Ours)']],rh=48,z=13,al='ccc')
B(s,540,412,370,48,'GRUT (Ours) : 시간 정보를 쓰는 생성형 추천',fl=PK,ln=TE,z=15,b=True,c=TE,r=0)
T(s,40,466,870,'Table 1. Category of existing sequential recommendation models',11,c=GR,al='c')
N(s,'''생성형 추천: 추천을 "글을 넣으면 글이 나오는 문제(text-to-text)"로 바꾼 것. LLM이 배운 언어 지식을 그대로 쓸 수 있다는 것이 장점

그림 1 예시
2024-05-15 오리 인형 → 2일 뒤 기린 인형 → 1년 뒤 레고 → 3일 뒤 추천
(a) 기존: 인형을 많이 샀으니 사자 인형 추천
(b) GRUT: 인형은 1년 전, 레고는 3일 전이니 레고 추천
+ 크리스마스 같은 계절성도 순서만으로는 알 수 없음

표 1
시간을 쓰는 연구는 이미 많지만 모두 아이템마다 점수를 매기는 방식
생성형 추천은 모두 순서만 봄
→ 둘이 만나는 칸이 비어 있었고, 그 자리가 GRUT''')
# 3 motivation
s=new(); H(s,'Motivation')
T(s,27,72,600,'시간 정보를 생성형 추천에 넣기 어려운 이유',20,b=True)
X=[(27,'① 형태가 다름','absolute timestamp  vs  time interval','“2025년 5월 17일” → 계절, 기념일\n“3일 전” → 얼마나 최근인지\n\n서로 다른 신호라\n둘 다 살리면서 합치기 어려움'),(334,'② 범위가 다름','개인  vs  모든 사용자','개인: 이 사람이 언제 무엇을 샀나\n전체: A 다음에 무엇을 사나,\n요즘 무엇이 팔리나\n\n전체는 모든 사용자의\n기록을 분석해야 함'),(641,'③ 넣는 방법이 다름','embedding  vs  natural language','기존: 시간 embedding, 대조 학습\nGR: 입력이 글\n\n시간을 글로 바꾸면서도\n정확한 item ID를\n생성할 수 있어야 함')]
for x,a,b_,t in X:
    B(s,x,116,292,226,'',fl=HD); T(s,x+16,128,262,a,18,b=True,c=NV); T(s,x+16,157,266,b_,12.5,b=True,c=TE); T(s,x+16,188,264,t,14.5,sp=1.1)
BA(s,466,352,28,26,'d')
B(s,140,390,680,62,'언제 샀는지, 다음에 무엇을 사는지, 요즘 무엇이 팔리는지를\n어떻게 생성형 추천에 넣을 것인가?',fl='F2F2F2',z=18,b=True)
N(s,'''논문이 말하는 세 가지 어려움 (Introduction)

(i) 시간 신호의 형태가 여러 가지: absolute timestamp(날짜), relative time interval(간격)
(ii) 범위가 여러 가지: 개인의 행동 ~ 여러 사용자의 전이 패턴과 유행
   그래프로 푼 연구는 있었지만, 그것을 글로 바꿔 GR에 넣은 연구는 없었음
(iii) GR에 맞는 방법이 필요: 기존 모델은 시간 embedding이나 contrastive learning을 씀. GR은 입력이 글이라 시간도 글로 바꿔야 하고, 그러면서 item ID도 정확히 생성해야 함''')
# 4 observation
s=new(); H(s,'Observation')
T(s,20,56,460,'1. 간격이 길수록 다른 종류의 아이템을 삼',18,b=True); T(s,490,56,460,'2. 간격이 길수록 맞히기 어려움',18,b=True)
T(s,32,86,440,'· 연달아 산 두 아이템의 텍스트 유사도를\n  구매 간격별로 비교',14); T(s,502,86,440,'· 마지막 구매 ~ target item의 간격으로\n  사용자를 나눠 비교',14)
I(s,'f6',52,136,370,'논문 그림 6: 구매 간격별 아이템 유사도'); T(s,52,434,370,'Fig 6. Similarity of item pairs by time interval',11,c=GR,al='c')
I(s,'f3',508,150,400,'논문 그림 3: 간격 그룹별 성능'); T(s,508,436,400,'Fig 3. Performance across time interval groups',11,c=GR,al='c')
T(s,32,458,420,'==네 데이터 모두 간격이 길수록 유사도 감소==\n→ 시간이 지나면 취향이 바뀜',14,al='c'); T(s,494,458,430,'==모든 모델이 Long 그룹에서 크게 하락==\n→ GRUT는 Long에서 HM4SR 대비 R@5 {r:+32.6~46.0%}',14,al='c')
N(s,'''관찰 1 (Fig 6, 부록 C.1)
아이템의 제목·브랜드·카테고리를 NVEmbed로 벡터화 → 한 사용자가 연달아 산 두 아이템의 유사도 → 두 구매 사이의 일수로 묶음
Beauty: 7일 이내 약 0.48 → 180일 초과 약 0.41 (그림을 눈으로 읽은 어림값)
한계) 유사도가 낮아진 것이 취향 변화 때문인지, 필요한 것을 이미 사서인지는 구분하지 않음

관찰 2 (Fig 3)
사용자 수: Beauty Short 9,719 / Middle 5,052 / Long 7,592, Toys 9,518 / 3,323 / 6,571
시간 정보를 이미 쓰는 TiSASRec, HM4SR도 Long에서 크게 떨어짐
그룹을 나눈 날짜 기준은 논문에 없음
GRUT도 Long에서 떨어지긴 함 → 완전히 해결한 것은 아님''')
# 5 key idea
s=new(); H(s,'Key Idea')
B(s,28,72,290,96,'',fl=LB); T(s,44,84,264,'기존 GR',18,b=True); T(s,44,112,264,'아이템의 순서만 입력\n→ 시간, 전체 사용자의 흐름 없음',15)
BA(s,326,109); B(s,358,72,574,96,'',fl=LB); T(s,376,84,540,'제안',18,b=True); T(s,376,112,550,'시간 정보를 **글로 써서** 입력에 넣고, 유행은 **추론할 때** 점수로 더함\n→ GRUT (Generative Recommender Using Time awareness)',15)
BA(s,467,180,26,24,'d')
C=[(28,'① Cu','User-level Temporal Context','이 사용자가 언제 샀나','이 사용자의 기록','입력 (글)'),(340,'② Cv','Item-level Transition Context','이 아이템 다음에 많이 사는 것은','모든 사용자의 기록','입력 (글)'),(652,'③ trend score','Trend-aware Inference','요즘 많이 팔리는 것은','모든 사용자의 최근 N일','추론 때 점수에 더함')]
for i,(x,a,e,q,w,h) in enumerate(C):
    a=a.replace('Cu','C_{u}').replace('Cv','C_{v}')
    T(s,x,216,290,f'{a}  ',20,b=True); T(s,x,246,290,e,13,b=True,c=NV); T(s,x,268,290,q,15)
    if i==0:
        B(s,x,300,280,70,'레고 정리함 ({r:Jan 1, 2014, less than an hour ago})\n물놀이 호스 ({r:Nov 19, 2013, 1 month ago})',fl=HD,z=11.5,al='l')
    if i==1: B(s,x,300,280,70,'after {n:레고 정리함},\nusers often buy: {r:레고 비행기}',fl=HD,z=14)
    if i==2:
        for k,(n,v) in enumerate((('고무줄 팔찌',150),('레고 보관함',30))):
            T(s,x,306+k*32,84,n,13,b=True); B(s,x+90,306+k*32,v,20,'',fl=TE if k==0 else 'B8C2CF',r=0)
    A(s,x+140,374,x+140,392); B(s,x,396,280,34,w,fl='FFFFFF',ln=NV,z=14); B(s,x,438,280,34,h,fl=PK if i==2 else 'D9E3F0',z=14,b=True,c=TE if i==2 else NV)
N(s,'''세 가지가 각각 앞의 "범위가 다름"에 대응
- Cu: 개인의 시간 패턴 (absolute timestamp + target-relative interval)
- Cv: 여러 사용자의 전이 패턴
- trend score: 최근 유행. 학습이 끝난 뒤에도 계속 바뀌므로 모델에 넣지 않고 추론할 때만 더함 → 재학습 불필요(training-free)

앞으로 나오는 예시는 논문 표 13에 나오는 실제 사용자 (Toys 데이터, 2014-01-01에 추천)
아이템 이름은 쉽게 줄여 옮긴 것. 실제로는 item ID가 들어감 (예: building-bin-plate-divider-drawer)
막대 길이는 모양만 보여 주는 것''')
# 6 overview
s=new(); M(s,'Overall Architecture','item ID를 글로 만들고, 시간 정보를 글로 붙여 T5가 다음 item ID를 생성')
I(s,'f2',40,100,880,'논문 그림 2: GRUT 전체 구조'); T(s,40,396,880,'Fig 2. Overall architecture of GRUT',11,c=GR,al='c')
for x,a,b_ in ((40,'(a) Time-aware Prompting','C_{u}, C_{v} 두 글을 만듦'),(340,'(b) Context-integrated ID Generation','두 글을 합쳐 item ID를 생성'),(640,'(c) Trend-aware Inference','추론 때 최근 유행을 더함')):
    B(s,x,424,280,62,f'**{{n:{a}}}**\n{b_}',fl=LB,z=14)
N(s,'''item ID: GRUT는 SID 번호(c1, c2, …)가 아니라 단어로 된 ID를 씀
예) 고무줄 팔찌 = loom-bracelet-band-rainbow-step
아이템 설명에서 TF-IDF가 높은 단어를 골라 만들고, 학습 전에 고정
(공개된 ID 파일은 같은 저자들의 이전 논문 GRAM 방식: 비슷한 아이템을 hierarchical k-means로 묶고, 묶음마다 대표 단어를 하나씩. ID 생성 코드는 공개되지 않음)

왜 단어로? 사전학습된 T5가 이미 아는 단어라서 언어 지식을 그대로 활용할 수 있음

T5-small에서 시작해 파인튜닝''')
# 7 Cu
s=new(); M(s,'1. Time-aware Prompting – User-level Temporal Context (C_{u})')
B(s,22,76,540,398,'',fl=LB); T(s,38,88,510,'구매 이력에 두 가지 시간 정보를 글로 붙임',18,b=True)
T(s,38,122,510,'**STEP1. 추천하는 날을 맨 앞에 씀** (inference timestamp)\n“The current date is Jan 1, 2014.”\n\n**STEP2. Absolute timestamp** : 산 날짜\n→ 계절, 기념일 같은 시기를 알 수 있음\n\n**STEP3. Target-relative interval** : 추천하는 날 − 산 날\nΔt_{j} = t_{|su|+1} − t_{j}\n→ 지금으로부터 얼마나 최근인지 알 수 있음\n\n**STEP4. 아이템마다 괄호로 붙임**\n“item ID (산 날짜, 며칠 전)”',15.5,sp=1.17)
T(s,590,84,350,'왜 “추천하는 날”을 기준으로?',18,b=True)
T(s,590,116,350,'**Relative interval** (두 구매 사이의 간격)',13); 
def tl(y,hi):
    for i,(n,d) in enumerate((('A','11/19'),('B','1/1'),('추천','1/11'))):
        x=606+i*130; B(s,x,y,62,40,f'**{n}**\n{d}',fl=PK if i==2 else HD,z=11.5)
tl(140,0); A(s,668,160,734,160); A(s,798,160,864,160); T(s,668,140,66,'43일',12,c=NV,al='c',b=True); T(s,798,140,66,'?',14,c=TE,al='c',b=True)
T(s,590,184,360,'→ B가 지금부터 며칠 전인지 알 수 없음',13,c=GR)
T(s,590,218,350,'**Target-relative interval** (GRUT)',13); tl(276,1)
A(s,637,274,637,252); A(s,767,274,767,262)
T(s,640,240,260,'53일 전 = 1 month ago',12,c=TE,b=True); T(s,772,258,170,'10일 전 = 10 days ago',12,c=TE,b=True)
T(s,590,322,360,'→ 아이템마다 얼마나 최근인지 바로 보임',13,c=GR)
T(s,590,356,350,'R@5 (Beauty / Toys)',13,b=True)
TB(s,590,378,[190,72,72],[['Cu의 시간 정보','Beauty','Toys'],['Relative + Abs.','0.0618','0.0631'],['Target-relative + Abs.','0.0740','0.0769']],rh=24,z=12,hl=(2,))
T(s,590,456,350,'Relative interval은 비교 실험용이며 GRUT에는 쓰지 않음',11,c=GR)
N(s,'''Cu = User-level Temporal Context

t_|su|+1 = 추천하는 시점(inference timestamp), t_j = j번째 아이템을 산 시점

Relative interval = 다음 아이템을 살 때까지의 간격(t_{j+1} − t_j). 언제 추천하든 값이 같음
Target-relative interval = 추천하는 날에서 뺀 값. 같은 이력이라도 추천하는 날이 달라지면 값이 바뀜

논문 표 12 사례 (추천하는 날만 바꿈)
RC 헬기 용품을 여러 번 사고, 마지막에 소피아 목걸이를 산 사용자
- 2013-12-30에 추천(바로 뒤) → 소피아 장난감 (short-term interest)
- 2014-06-30에 추천(6개월 뒤) → RC 헬기 (long-term interest)

오른쪽 A, B 날짜는 설명용 예시

주의) 실험에서는 정답을 산 날짜를 추천하는 날로 넣음. 무엇을 샀는지는 안 알려 주지만 언제 샀는지는 알려 준 상태''')
# 8 Cu 예시
s=new(); M(s,'1. Time-aware Prompting – C_{u} 만들기','실제 사용자의 구매 이력으로 C_{u}를 만드는 과정','Toys 데이터 · 논문 Table 13의 사용자 · 추천하는 날 2014-01-01 · 정답은 고무줄 팔찌(Rainbow Loom)')
B(s,22,112,916,216,'',fl=LB); T(s,38,120,600,'STEP1. 산 날짜를 “며칠 전”으로 바꾸기',15,b=True,c=NV)
TB(s,38,146,[130,250,120,170,214],[['아이템','item ID','산 날짜','추천하는 날 − 산 날','target-relative interval'],['레고 정리함','building-bin-plate-divider-drawer','2014-01-01','0일','less than an hour ago'],['물놀이 호스','water-bath-sprinkle-hydr-spray','2013-11-19','43일 ÷ 30 = 1.4','1 month ago'],['촉감 공','baby-balls-tick-rounds-bump','2006-08-03','2,708일 ÷ 365 = 7.4','7 years ago'],['기린 블록','baby-stack-block-ffe-gir','2006-08-03','2,708일 ÷ 365 = 7.4','7 years ago'],['공구 놀이대','cars-ar-reel-pi-2005','2005-10-31','2,984일 ÷ 365 = 8.2','8 years ago']],rh=28,z=12,hc=(4,),al='llccc')
BA(s,467,334,26,22,'d')
T(s,38,358,600,'STEP2. 최근 것부터 글로 적기 (C_{u})',15,b=True,c=NV)
B(s,38,384,884,104,'{n:The current date is Jan 1, 2014.} What would user purchase after building-bin-plate-divider-drawer ({r:Jan 1, 2014, less than an hour ago}), water-bath-sprinkle-hydr-spray ({r:Nov 19, 2013, 1 month ago}), baby-balls-tick-rounds-bump ({r:Aug 3, 2006, 7 years ago}), baby-stack-block-ffe-gir ({r:Aug 3, 2006, 7 years ago}), cars-ar-reel-pi-2005 ({r:Oct 31, 2005, 8 years ago}) ?',fl='FFFFFF',ln='B9C3CF',z=13,al='l',r=.06)
N(s,'''공개 코드의 규칙대로 직접 만든 글
- 30일 미만은 일, 365일 미만은 달, 그 이상은 해. 소수점은 버림
- 데이터에 시각이 없고 날짜만 있어서, 같은 날 산 것은 모두 "less than an hour ago"가 됨 (정말 한 시간 안에 샀다는 뜻이 아님)
- 논문 식에는 오래된 것부터 적혀 있는데, 공개 코드는 최근 것부터 적음
- hydr, ffe처럼 잘린 말은 T5가 단어를 조각으로 나누기 때문

이 사용자는 7년 쉬었다가 최근에 두 개를 삼 → 순서만 보면 아기 장난감 3개가 더 많지만, 시간을 보면 최근 두 개가 중요''')
# 9 Cv
s=new(); M(s,'1. Time-aware Prompting – Item-level Transition Context (C_{v})')
B(s,22,76,520,398,'',fl=LB); T(s,38,88,490,'모든 사용자의 “A 다음에 B” 패턴을 글로 바꿈',18,b=True)
T(s,38,122,490,'**STEP1. Global item transition graph**\n모든 사용자의 Train 기록에서 A → B 쌍을 모음\n(바로 다음이 아니어도 포함)\n\n**STEP2. Time-decaying weight**\n{n:w(Δt) = max( exp(−Δt / τ), c )}\n간격이 짧을수록 큰 weight. 길어도 c 아래로는 안 내려감\n\n**STEP3. 상위 k개만 고름** (top-k neighboring items)\nA → B의 weight를 모두 더해 큰 순서로 k개\n\n**STEP4. 최근 L개 아이템만 글로 바꿈**\n“after A, users often buy: B”',15.5,sp=1.15)
T(s,570,84,370,'Weight w(Δt)의 모양 (Toys: τ = 1024, c = 0.8)',14,b=True)
from pptx.chart.data import XyChartData
from pptx.enum.chart import XL_CHART_TYPE
import math
cd=XyChartData(); q=cd.add_series('w(Δt)')
for d in range(0,601,20): q.add_data_point(d,max(math.exp(-d/1024),.8))
ch=s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS,Pt(562),Pt(106),Pt(376),Pt(176),cd).chart
ch.has_legend=False; ch.has_title=False; ch.font.size=Pt(11); ch.font.name='Noto Sans KR'
va,ca=ch.value_axis,ch.category_axis; va.minimum_scale=.7; va.maximum_scale=1; va.major_unit=.1; ca.minimum_scale=0; ca.maximum_scale=600; ca.major_unit=100
va.major_gridlines.format.line.color.rgb=RGBColor.from_string('E3E7EC'); va.tick_labels.number_format='0.0'; va.tick_labels.number_format_is_linked=False; ca.has_major_gridlines=False
l=ch.plots[0].series[0]; l.format.line.color.rgb=RGBColor.from_string(TE); l.format.line.width=Pt(2.5); l.smooth=False
T(s,740,134,190,'약 228일부터 c = 0.8로 고정',12,b=True,c=TE); T(s,562,282,376,'A를 산 뒤 B를 살 때까지 걸린 날 수 (Δt)',11,c=GR,al='c')
TB(s,572,308,[60,306],[['','의미'],['τ','크면 천천히 줄고, 작으면 빨리 줄어듦'],['c','weight의 최솟값. 오래 걸린 쌍도 최소 c만큼 셈'],['k','아이템마다 적는 이웃 수 (모든 데이터에서 1)'],['L','C_{v}를 만드는 최근 아이템 수 (Toys 2)']],rh=25,z=12.5,al='cl')
B(s,572,442,366,32,'많이 나온 쌍을 우선하되, 빨리 산 쌍에 조금 더 큰 점수',fl=PK,z=13,b=True,c=TE)
N(s,'''Cv = Item-level Transition Context. 모델이 학습하면서도 어느 정도 배우는 패턴이지만, 계산해서 입력에 명시적으로 넣어 줌

- 학습 전에 모든 아이템에 대해 한 번만 계산해 표로 저장 → 입력을 만들 때는 꺼내 쓰기만 함
- 한 사용자가 A → B → C로 샀으면 A→B, A→C, B→C 모두 셈
- 논문은 weight를 전체 합으로 나눠 전이 확률을 만듦. 분모가 같아 순위는 같음

c = 0.8의 의미: 한 번 나온 쌍의 weight는 0.8~1 사이. 즉 "얼마나 빨리"의 차이는 최대 0.2이고, "몇 번 나왔나"가 더 크게 작용
228일: exp(−Δt/1024) = 0.8 → Δt = 1024 × ln(1.25) ≈ 228.5

튜닝 범위: τ 2^7~2^11, c 0.8~1''')
# 10 Cv 예시
s=new(); M(s,'1. Time-aware Prompting – C_{v} 만들기','“레고 정리함” 다음에 사람들은 무엇을 샀나?','Toys의 Train 기록을 직접 집계 · 레고 정리함 뒤에 다른 것을 산 사용자 3명 → 9쌍')
B(s,22,112,916,262,'',fl=LB)
T(s,38,120,280,'STEP1. 쌍 모으기',15,b=True,c=NV)
TB(s,38,146,[62,210],[['사용자','나중에 산 것 (간격)'],['가','레고 비행기 (0일)'],['나','자석 블록 (16일)\n요리 놀이 (58일)\n소풍 놀이 (73일)\n과일 바구니 (88일)\n너구리 게임 (118일)\n쿠키 놀이 (133일)'],['다','공주 왕관 (16일)\n공주 블록 성 (16일)']],rhs=[25,25,116,42],z=12,al='cl')
A(s,318,240,342,240)
T(s,352,120,330,'STEP2. Weight 계산 (τ = 1024, c = 0.8)',15,b=True,c=NV)
TB(s,352,146,[110,54,166],[['A → B','Δt','w(Δt)'],['레고 비행기','0','1.0000'],['공주 왕관','16','0.9845'],['공주 블록 성','16','0.9845'],['자석 블록','16','0.9845'],['요리 놀이','58','0.9449'],['⋮','⋮','⋮'],['쿠키 놀이','133','0.8782']],rh=26,z=12,hl=(1,))
A(s,688,240,710,240)
T(s,718,120,210,'STEP3. 1위만 고름 (k = 1)',15,b=True,c=NV)
B(s,718,150,206,70,'{r:**레고 비행기**}\nweight 1.0000',fl='FFFFFF',ln=TE,z=15)
T(s,718,234,208,'모두 한 번씩만 나와서,\n간격이 가장 짧은 쌍이 1위',13)
T(s,718,284,208,'같은 쌍이 여러 번 나오면\nweight를 모두 더함',13,c=GR)
BA(s,467,380,26,20,'d'); T(s,38,392,420,'STEP4. 최근 L = 2개를 글로 바꾸기 (C_{v})',15,b=True,c=NV)
B(s,38,418,884,66,'after {n:building-bin-plate-divider-drawer}, users often buy: {r:building-creator-lons-tail-scor}  (레고 정리함 → 레고 비행기)\nafter {n:water-bath-sprinkle-hydr-spray}, users often buy: {r:pretend-kitchen-cabinets-upscale-faucet}  (물놀이 호스 → 주방 놀이)',fl='FFFFFF',ln='B9C3CF',z=12.5,al='l',r=.06,sp=1.15)
N(s,'''공개 데이터와 공개 코드의 방법으로 직접 계산한 값

나머지 weight: 소풍 놀이 73일 0.9312, 과일 바구니 88일 0.9177, 너구리 게임 118일 0.8912
물놀이 호스는 29쌍이 나오고, 0일인 쌍 3개가 동점(1.0) → 코드에서는 먼저 센 주방 놀이가 뽑힘

한계 (직접 집계)
- Toys의 "A → B" 조합 961,579개 중 92.5%가 딱 한 번 나옴 → "users often buy"라기보다 "한 번이라도 산 것"인 경우가 많음
- 그래프를 날짜로 자르지 않음: 사용자 "다"의 구매는 2014년 4월로, 추천하는 날(2014-01-01)보다 뒤 → 미래 기록이 섞일 수 있는 구조''')
# 11 context
s=new(); M(s,'2. Context-integrated ID Generation','C_{u}를 중심으로, C_{v}는 약하게 참고하도록 합침','C_{v}가 그대로 들어가면 다른 사람들의 패턴이 이 사용자의 취향을 덮을 수 있음')
B(s,22,112,916,226,'',fl=LB)
for y,n,sb,tk,col,e in ((132,'C_{u}','u','94개',NV,None),(222,'C_{v}','v','17개 × 2',TE,'× ε')):
    B(s,40,y,92,64,f'**{n}**\n{tk}',fl='FFFFFF',ln=col,z=14); A(s,134,y+32,162,y+32)
    B(s,166,y,96,64,'**Encoder**\n(T5, 공유)',fl=HD,z=13); A(s,264,y+32,290,y+32)
    B(s,294,y,84,64,f'**H_{{{sb}}}**\n토큰 벡터',fl='FFFFFF',ln='B9C3CF',z=13); T(s,380,y+20,24,'+',18,b=True,al='c')
    B(s,406,y,96,64,f'**P_{{{sb}}}**\n종류 표시',fl=PK if e else 'D9E3F0',z=13)
    if e: T(s,504,y+20,34,'→',16,al='c'); B(s,540,y,82,64,'**{r:× ε}**\n0.01',fl='FFFFFF',ln=TE,z=14); A(s,624,y+32,656,y+2)
    else: A(s,504,y+32,656,y+58)
B(s,660,166,104,88,'**X**\n[X_{u} ; ε·X_{v}]\n128 × 512',fl='FFFFFF',ln=NV,z=13); A(s,766,210,790,210)
B(s,794,166,128,88,'**Decoder**\nitem ID를\n토큰 하나씩 생성',fl=NV,c='FFFFFF',z=13)
T(s,40,300,880,'토큰 수는 앞의 예시 사용자 기준 (94 + 17 + 17 = 128개)',12,c=GR,al='c')
for x,a,t in ((22,'Context-type embedding P','C_{u}에서 온 토큰인지, C_{v}에서 온 토큰인지\n구분하는 벡터. 학습으로 정해짐\n\n빼면 R@5  Beauty −3.9%, Toys −5.3%'),(334,'ε (epsilon)','C_{v} 벡터를 작게 만드는 고정된 값\n(Beauty·Toys·Yelp 0.01, Sports 0.001)\n\n빼면(ε = 1) R@5  Beauty −8.0%, Toys −4.8%'),(646,'학습','정답 item ID의 토큰 확률이 높아지도록\ncross-entropy loss로 T5를 파인튜닝\n\n정답: loom → bracelet → band → rainbow → step')):
    T(s,x+6,350,290,a,16,b=True); T(s,x+6,378,296,t,13)
N(s,'''H = encoder가 낸 토큰마다의 hidden state, P = context-type embedding, X = decoder가 cross-attention으로 보는 것
Xu = Hu + Pu, Xv = Hv + Pv, X = [Xu ; ε·Xv]

- 같은 encoder를 공유하고, Cu와 Cv의 글을 각각 따로 넣음 (FiD 방식). 공개 코드에서는 Cv 문장마다 P를 따로 둠(P1, P2)
- P는 토큰마다 똑같이 더함. 모든 사용자에게 공통
- ε은 attention 확률이 아니라 벡터의 크기를 줄이는 것. "1%만 본다"는 뜻이 아님
- ε = 1(그대로 넣기)은 Cv를 아예 빼는 것보다 나쁨 (Beauty 0.0681 < 0.0713) → 줄이는 것이 필요
- 계산: 0.0711/0.0740 = −3.9%, 0.0728/0.0769 = −5.3%

공개 코드에서는 길이를 맞추려고 글마다 128개로 채워 최대 384 × 512, 빈칸은 attention mask로 가림''')
# 12 trend
s=new(); M(s,'3. Trend-aware Inference')
T(s,32,68,640,'왜 추론할 때 더하나?',18,b=True)
T(s,32,98,900,'유행은 학습이 끝난 뒤에도 계속 바뀜 → 모델에 넣으면 바뀔 때마다 다시 학습해야 함\n→ 추론할 때 최근 N일의 판매 횟수만 새로 세어 더함 ({r:training-free})',15)
I(s,'f2c',90,156,780,'논문 그림 2(c): Trend-aware Inference'); T(s,90,258,780,'Fig 2(c). Trend-aware Inference',11,c=GR,al='c')
B(s,22,284,916,196,'',fl=LB); T(s,38,294,860,'item ID 생성이 끝난 후보들의 점수를 다시 매김',17,b=True)
for x,a,f,t in ((38,'1. Beam Score','s_{beam}(i) = Σ log P(토큰)','item ID의 토큰 확률을 log로 더한 값\n→ 이 사용자에게 얼마나 맞나'),(338,'2. Trend Score','s_{trend}(i) = log( r_{i} / max_{j} r_{j} + 1 )','r_{i} : 최근 N일 동안 팔린 횟수\n→ 요즘 얼마나 많이 팔리나'),(638,'3. Final Score','s_{final} = s_{beam} + λ · s_{trend}','λ : 유행을 반영하는 정도\n→ 이 점수로 순위를 다시 정함')):
    T(s,x,328,280,a,15,b=True,c=NV); B(s,x,354,284,38,f,fl='FFFFFF',ln='B9C3CF',z=14.5,b=True,c=TE if x>600 else BK); T(s,x,402,284,t,14)
N(s,'''Beam search로 후보를 다 만든 뒤에 한 번만 더함. 토큰을 만들 때마다 더하는 것이 아님
(ReSID는 매 자리에서 점수를 보정했고, GRUT는 끝난 뒤에 보정한다는 점이 다름)

- Beam search는 Trie(실제로 있는 ID만 허용)로 제한 → 없는 아이템은 생성되지 않음
- 학습할 때는 trend score를 전혀 쓰지 않음
- log를 쓰므로 0(안 팔림) ~ log2 = 0.693(가장 많이 팔림)
- 다른 생성형 추천 모델에도 그대로 붙일 수 있음 (뒤의 Table 10)
- 한계: λ가 모든 사용자에게 같음. 유행을 따르는 사람과 아닌 사람을 구분하지 않음 (저자가 밝힌 한계)''')
# 13 trend 세기
s=new(); T(s,17,13,700,'3.1. Trend Score 계산',20,f='Noto Sans KR Black'); T(s,32,46,900,'추천하는 날 직전 N일 동안, 모든 사용자가 산 횟수를 셈',14,b=True); T(s,32,68,900,'고무줄 팔찌(정답)를 산 기록 184번을 모두 그림 · 점 하나 = 구매 한 번 · 추천하는 날 2014-01-01 · N = 30 (Toys)',12,c=GR)
X=[(142,176),(326,176),(510,76),(594,176)]; D=[('Train','그 앞의 구매 전부','D9E3F0',[33,21,0,38]),('Validation','끝에서 두 번째','FBF3CF',[6,10,0,22]),('Test','마지막 구매',PK,[6,15,2,31])]
GN='2E7D4F'
for (x,w),a,b_,c in zip(X,('기간 전','세는 기간','당일','추천한 뒤'),('~ 12/2','12/3 ~ 12/31','1/1','1/2 ~'),(GR,GN,GR,GR)):
    T(s,x,96,w,f'**{a}**\n{b_}',13,c=c,al='c')
for r,(a,b_,f,V) in enumerate(D):
    y=140+r*98; B(s,32,y,102,90,f'**{a}**\n{b_}',fl=f,z=12)
    for ci,((x,w),v) in enumerate(zip(X,V)):
        ok=ci==1 and r<2; B(s,x,y,w,90,'',fl='E3F1E8' if ok else 'F7F8F9',ln=GN if ok else 'D5DBE2',lw=2 if ok else .75,r=.06)
        n=min(v,10) if w>100 else v; x0=x+(w-((10 if w>100 else max(n,1))*15.4))/2+2.5
        for k in range(v): B(s,x0+(k%10)*15.4,y+8+(k//10)*14.5,10.4,10.4,'',fl=GN if ok else 'C4CBD3',sh=MSO_SHAPE.OVAL)
        T(s,x,y+67,w,(f'+{v}번' if ok else f'{v}번')+(' (Test라 제외)' if (r,ci)==(2,1) else ''),15 if ok else 12,b=ok or (r,ci)==(2,1),c=GN if ok else TE if (r,ci)==(2,1) else GR,al='c')
B(s,790,96,150,240,'',fl=LB); T(s,802,106,130,'세는 규칙',15,b=True,c=NV)
T(s,802,134,130,'**① 정답 제외**\nTest 평가:\nTrain + Validation\nValidation 평가:\nTrain만\n\n**② 미래 제외**\n당일과 그 뒤는\n세지 않음',12.5)
T(s,790,350,150,'사용자마다 나뉘는\n날짜가 달라서,\nTrain에도 추천한 뒤의\n구매가 있음 (38번)',12,c=GR)
B(s,32,442,738,44,'r = 21 + 10 = **{r:31번}** (전체 아이템 중 1위)   →   s_{trend} = log(31 / 31 + 1) = **{r:0.693}**',fl='FFFFFF',ln=TE,z=16)
N(s,'''공개 데이터를 공개 코드의 방법으로 직접 센 값

- 원래 구매 목록에서 셈. 구매 한 번은 딱 한 번만 세어짐
- 공개 코드는 실제로 29일(12/3~12/31)을 셈. 12/2에는 판매가 없어 30일로 세어도 31번으로 같음

예상 질문) 논문 표 13의 점수와 맞나?
표 13의 점수에 맞는 횟수는 48번. 31 + Test 15 + 당일 2 = 48. 즉 표 13은 Test와 당일까지 센 것으로 보임(직접 집계한 결과의 해석)
이 아이템은 어느 쪽이든 1위라 점수가 0.6931로 같지만, 다른 후보는 다름 (예: 레고 보관함 0.1361 vs 0.0924)
논문 전체 실험도 그렇게 계산했는지는 알 수 없음

예상 질문) Validation 평가 때 왜 Train만?
논문이나 코드에 이유는 안 적혀 있음. 맞히려는 묶음은 통째로 쓰지 않는 보수적인 방법으로 보임''')
# 14 final
s=new(); T(s,17,13,700,'3.2. Final Score 계산',20,f='Noto Sans KR Black'); T(s,32,46,900,'Beam score에 trend score를 더해 후보의 순위를 다시 정함',14,b=True); T(s,32,68,900,'논문 Table 13의 후보 5개 · λ = 0.5 · beam score는 논문에 없어 순위에 맞게 정한 설명용 값',12,c=GR)
B(s,40,102,880,270,'',fl=LB)
for x,w,t,f in ((60,190,'**Final Score**\n최종 점수','FFFFFF'),(290,190,'**Beam Score**\n이 사용자에게 맞나','FFFFFF'),(520,190,'**{r:λ × Trend Score}**\n요즘 많이 팔리나',PK)): B(s,x,114,w,50,t,fl=f,z=13)
T(s,252,126,36,'=',20,b=True,al='c'); T(s,482,126,36,'+',20,b=True,al='c'); A(s,716,139,744,139); B(s,750,114,150,50,'**순위 다시 정함**',fl='FFFFFF',z=14)
TB(s,60,178,[210,130,220,130,150],[['후보','Beam Score','0.5 × Trend Score','Final Score','순위'],['레고 6칸 보관함','−0.60','0.5 × 0.1361 = 0.068','−0.532','1위 → 2위'],['스타워즈 상자','−0.66','0.5 × 0.0206 = 0.010','−0.650','2위 → 3위'],['레고 시티 상자','−0.70','0.5 × 0.0000 = 0.000','−0.700','3위 → 4위'],['스타워즈 다리 상자','−0.74','0.5 × 0.0206 = 0.010','−0.730','4위 → 5위'],['고무줄 팔찌 (정답)','−0.80','0.5 × 0.6931 = 0.347','−0.453','5위 → 1위']],rh=30,z=13.5,hl=(5,))
T(s,60,392,840,'==최근에 많이 팔린 고무줄 팔찌가 5위에서 1위로 올라감==',17,al='c')
T(s,60,426,840,'Recall@5 : 1 → 1  (5위 안에만 있으면 같음)      NDCG@5 : 0.387 → {r:**1**}  (순위가 오른 만큼 커짐)',14,al='c')
N(s,'''실제 값: trend score와 순위 변화 (논문 표 13)
설명용 값: beam score (논문에 없음). 확실히 알 수 있는 것은 정답과 원래 1위의 차이가 0.5 × (0.6931 − 0.1361) = 0.279보다 작았다는 것

trend score는 비슷비슷한 후보들 사이에서 순위를 바꾸는 역할. beam score 차이가 크면 뒤집히지 않음

표 13은 λ = 0.5의 결과이고, Toys의 최종 설정은 λ = 0.4
NDCG@5 = 1 / log2(순위 + 1): 5위 1/log2(6) = 0.387, 1위 1''')
# 15 setup
s=new(); H(s,'Experiments','Experimental Setup')
T(s,28,76,430,'1. Datasets',17,b=True); T(s,500,76,430,'2. Baselines (19개)',17,b=True); T(s,28,290,430,'3. Evaluation',17,b=True); T(s,500,290,430,'4. Implementation Details',17,b=True)
TB(s,28,104,[110,82,82,82,82],[['','Beauty','Toys','Sports','Yelp'],['사용자','22,363','19,412','35,598','30,431'],['아이템','12,101','11,924','18,357','20,033'],['구매(방문) 수','198,502','167,597','296,337','316,354'],['평균 이력 길이','8.9','8.6','8.3','10.4'],['평균 간격','69.6일','86.0일','74.1일','18.6일']],rh=27,z=12)
for i,(a,b_) in enumerate((('Traditional (6)','GRU4Rec · HGN · SASRec · BERT4Rec\nFDSA · S³Rec'),('Temporal (4)','TiSASRec · TiCoSeRec · HM4SR · HORAE'),('Generative (9)','P5-SID · P5-CID · P5-SemID · TIGER · IDGenRec\nELMRec · LETTER · LC-Rec · GRAM'))):
    B(s,500,104+i*56,432,50,'',fl='FFFFFF',ln='D5DBE2',lw=1); T(s,512,104+i*56,110,a,13,b=True,c=NV,h=50,an='m'); T(s,626,104+i*56,304,b_,12,h=50,an='m')
TB(s,28,318,[104,334],[['','내용'],['나누기','마지막 = Test, 그 앞 = Validation, 나머지 = Train'],['후보','전체 아이템 (샘플링 없음, full-ranking)'],['Recall@K','상위 K개 안에 정답이 있는 비율'],['NDCG@K','정답이 위에 있을수록 높은 점수']],rh=30,z=12,al='cl')
TB(s,500,318,[120,78,78,78,78],[['','Beauty','Toys','Sports','Yelp'],['λ (유행)','0.3','0.4','0.1','0.2'],['N (일)','7','30','30','30'],['ε','0.01','0.01','0.001','0.01'],['k · L','1 · 5','1 · 2','1 · 3','1 · 3'],['τ · c','128 · 0.8','1024 · 0.8','128 · 0.9','256 · 0.8']],rh=25,z=12)
T(s,500,472,432,'T5-small · 이력 최대 20개 · Adam (lr 0.001) · Validation NDCG@10으로 튜닝',11,c=GR)
N(s,'''데이터: Amazon 리뷰 3개 카테고리 + Yelp. 5번 미만 나온 사용자·아이템 제거(5-core)
우리처럼 후보 5개 중 고르는 것이 아니라 전체 아이템에서 찾음(리트리벌)

사용자마다 마지막을 Test로 나눔(leave-one-out) → 사용자마다 날짜가 달라서 Train과 Test의 기간이 겹침

λ: 유행 반영 정도, N: 유행을 세는 기간, ε: Cv를 줄이는 값, k: 이웃 수, L: Cv를 만드는 최근 아이템 수, τ·c: time-decaying weight''')
# 16 overall
s=new(); H(s,'Experiments','Overall Performance')
I(s,'t2',208,66,544,'논문 표 2: 전체 성능 비교'); T(s,208,428,544,'Table 2. Overall performance comparison',11,c=GR,al='c')
T(s,40,446,890,'· 네 데이터, 모든 지표에서 1위 : 가장 좋은 baseline 대비 {r:**R@5 최대 +15.4%**} (Beauty), {r:**N@5 최대 +14.3%**} (Sports)\n· Yelp는 향상이 작음 (R@5 +2.6%, 통계적으로 유의하지 않음) → 평균 구매 간격이 18.6일로 짧아 시간 정보의 효과가 작은 것으로 해석',13.5,sp=1.05)
N(s,'''향상률은 상대값. Beauty R@5: (0.0740 − 0.0641) / 0.0641 = +15.4%
→ 100명 중 6.4명 맞히던 것이 7.4명이 됨. 실제 차이는 약 1%

- 가장 좋은 baseline은 대부분 GRAM (같은 저자들의 이전 논문, 같은 item ID 방식). 즉 GRUT가 GRAM보다 좋아진 부분이 시간 정보의 효과에 가까움
- Sports R@5·R@10의 가장 좋은 baseline은 시간 모델인 HORAE
- 가장 좋은 시간 모델 대비로는 R@5 최대 +30.8%
- *는 통계적으로 유의(p < 0.05). Sports R@10 +1.1%, Yelp R@5 +2.6%, R@10 +0.6%는 유의하지 않음

Yelp 해석은 내 생각이며 논문에 적힌 설명은 아님''')
# 17 ablation
s=new(); H(s,'Experiments','Ablation Study')
R=[('GRUT','0.0740','–','0.0769','–','0.0511','0.0531'),('w/o user-level','0.0586','−20.8%','0.0583','−24.2%','0.0408','0.0410'),('w/o item-level','0.0713','−3.6%','0.0755','−1.8%','0.0492','0.0518'),('w/o trend score (λ = 0)','0.0726','−1.9%','0.0758','−1.4%','0.0506','0.0526'),('w/o context embedding','0.0711','−3.9%','0.0728','−5.3%','0.0500','0.0524'),('w/o epsilon (ε = 1)','0.0681','−8.0%','0.0732','−4.8%','0.0486','0.0529')]
TB(s,90,76,[210,100,80,100,80,105,105],[['Variant','Beauty R@5','Δ','Toys R@5','Δ','Beauty N@5','Toys N@5']]+[list(r) for r in R],rh=26,z=13.5,hl=(2,))
T(s,90,262,780,'Table 4. Ablation study of GRUT · Δ는 GRUT 대비 R@5의 상대값',11,c=GR,al='c')
T(s,40,290,890,'**· w/o user-level** (C_{u}에서 시간 정보를 뺌)\n    R@5 Beauty {r:−20.8%} · Toys {r:−24.2%} → 성능 향상의 주요 원인. “이 사용자가 언제 샀나”가 가장 중요\n**· w/o item-level** (C_{v}를 뺌)\n    R@5 −3.6% · −1.8% → 다른 사용자들의 패턴이 보조 정보로 도움\n**· w/o trend score**\n    R@5 −1.9% · −1.4% → 재학습 없이 얻는 추가 향상\n**· w/o epsilon**\n    R@5 −8.0% · −4.8% → C_{v}를 그대로 넣으면 C_{v}가 아예 없을 때보다 나쁨. 줄여서 넣어야 함',14.5,sp=1.1)
N(s,'''w/o user-level의 값(0.0586 / 0.0583)은 다음 장 Table 3의 None과 같음 → Cu를 통째로 뺀 것이 아니라, 구매 이력은 남기고 시간 정보만 뺀 것
논문 본문은 반대 방향으로 적음: "temporal information in Cu enhances R@5 by up to 31.9%" (0.0769 / 0.0583)

Δ는 하나씩 뺐을 때의 감소. 서로 겹치거나 도울 수 있어서 더해서 "기여도"로 읽으면 안 됨

w/o epsilon 0.0681 < w/o item-level 0.0713 (Beauty), 0.0732 < 0.0755 (Toys)''')
# 18 time type
s=new(); H(s,'Experiments','Time Information Types · Time Interval Groups')
T(s,24,76,440,'1. C_{u}에 어떤 시간 정보를 넣나?',17,b=True)
from pptx.chart.data import CategoryChartData
cd=CategoryChartData(); cats=['None','Absolute','Relative','Relative + Abs.','Target-relative','Target-relative + Abs.']; cd.categories=cats
cd.add_series('Beauty',(.0586,.0605,.0606,.0618,.0686,.0740)); cd.add_series('Toys',(.0583,.0625,.0588,.0631,.0692,.0769))
ch=s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED,Pt(20),Pt(104),Pt(456),Pt(268),cd).chart
ch.font.size=Pt(12); ch.font.name='Noto Sans KR'; ch.has_title=False; ch.has_legend=True; ch.legend.include_in_layout=False
from pptx.enum.chart import XL_LEGEND_POSITION
ch.legend.position=XL_LEGEND_POSITION.TOP; ch.category_axis.reverse_order=True; ch.value_axis.visible=False; ch.value_axis.has_major_gridlines=False; ch.value_axis.minimum_scale=0; ch.value_axis.maximum_scale=.085
ch.category_axis.format.line.color.rgb=RGBColor.from_string('B9C3CF'); p=ch.plots[0]; p.gap_width=45; p.overlap=-5; p.has_data_labels=True; p.data_labels.number_format='0.0000'; p.data_labels.number_format_is_linked=False; p.data_labels.font.size=Pt(11)
for q,c in zip(p.series,('B8C2CF','2F4B6E')): q.format.fill.solid(); q.format.fill.fore_color.rgb=RGBColor.from_string(c)
for q in p.series: f=q.points[5].format.fill; f.solid(); f.fore_color.rgb=RGBColor.from_string('D98C78' if q.name=='Beauty' else TE)
T(s,24,374,452,'Table 3. Recall@5 by time information type',11,c=GR,al='c')
T(s,32,398,450,'· 하나만 쓸 때는 {r:**target-relative interval**}이 가장 좋음\n· 날짜를 함께 쓰면 더 오름 → 두 정보가 서로 보완\n· 두 구매 사이의 간격(relative)은 효과가 작음',14)
T(s,500,76,440,'2. 오랜만에 온 사용자도 잘 맞히나?',17,b=True); I(s,'f3',516,106,372,'논문 그림 3'); T(s,516,374,372,'Fig 3. Performance across time interval groups',11,c=GR,al='c')
T(s,508,398,440,'· Long 그룹에서 HM4SR 대비 R@5 {r:**+32.6~46.0%**}\n· 오래된 이력과 최근 이력을 구분한 효과로 해석\n· 단, GRUT도 간격이 길수록 성능이 낮아짐',14)
N(s,'''Table 3
None = 시간 정보 없음. Relative = 두 구매 사이의 간격, Target-relative = 추천하는 날 기준
날짜와 간격을 함께 쓰면 하나만 쓸 때보다 R@5 2.0~11.1% 향상 (논문)
Toys에서 Relative(0.0588)는 None(0.0583)과 거의 같음

Fig 3
Short / Middle / Long = 마지막 구매와 target item 사이의 간격
Long에서 가장 좋은 baseline은 HM4SR. 논문은 텍스트 정보를 쓰는 모델(HM4SR, HORAE, GRUT)이 긴 간격에서 상대적으로 낫다고 봄
"구분한 효과"는 해석''')
# 19 hyper
s=new(); H(s,'Experiments','Hyper-parameter Analysis')
def hp(x,y,t,im,iw,d,cap): T(s,x,y,440,t,15,b=True); T(s,x+12,y+25,440,d,12.5); I(s,im,x+20,y+46,iw,cap)
hp(24,78,'1. k: 이웃 아이템 수 {1, 3, 5, 10}','f4',390,'k = 1이 가장 좋음 → 이웃을 많이 넣으면 노이즈가 될 수 있음','논문 그림 4')
T(s,44,256,390,'Fig 4. Varying the number of neighboring items k',11,c=GR,al='c')
hp(24,284,'2. N: 유행을 세는 기간 {7, 30, 90, 180, 360일}','f5',390,'Beauty 7일, Toys 30일 → 유행이 바뀌는 속도가 데이터마다 다름','논문 그림 5')
T(s,44,462,390,'Fig 5. Varying the window size N',11,c=GR,al='c')
T(s,500,78,440,'3. ε: C_{v}의 크기  ·  4. L: C_{v}를 만드는 최근 아이템 수',15,b=True); T(s,512,103,430,'ε이 커지면 성능 하락 → C_{v}가 이 사용자의 신호를 덮음\nL은 Beauty 1, Toys 2에서 가장 좋음',12.5)
I(s,'f7',512,146,412,'논문 그림 7'); T(s,512,410,412,'Fig 7. Varying ε (위) and L (아래)',11,c=GR,al='c')
B(s,500,432,440,46,'공통점: 다른 사용자들의 정보는 **적게, 약하게** 넣을 때 가장 좋음',fl=PK,z=14,c=TE)
N(s,'''세로축: 왼쪽 Recall@5, 오른쪽 NDCG@5. 축이 0부터 시작하지 않아 차이가 커 보임

확인해 둘 점 (논문 안에서 서로 맞지 않는 부분)
- Fig 7 본문은 Beauty의 최적값이 ε = 0.001, L = 1이라고 하는데, 최종 설정(Table 8)은 ε = 0.01, L = 5
- 부록은 Fig 4·5·7을 λ = 0으로 쟀다고 하는데, λ = 0이면 N은 결과에 영향이 없어야 함. 그런데 Fig 5에서는 값이 변함
→ 글을 잘못 적은 것인지, 실험이 다른 것인지는 알 수 없음''')
# 20 efficiency
s=new(); H(s,'Experiments','Generalizability · Efficiency of Trend-aware Inference')
T(s,24,80,440,'1. 다른 생성형 추천에도 붙일 수 있나?',17,b=True); T(s,36,108,430,'trend score만 더했을 때의 Recall@5',13,c=GR)
TB(s,28,134,[100,60,62,62,62,62,62][:1]+[84,84,84,84],[['','Beauty\n기존','Beauty\n+ trend','Toys\n기존','Toys\n+ trend'],['IDGenRec','0.0463','0.0480','0.0462','0.0480'],['LETTER','0.0364','0.0373','0.0309','0.0324'],['LC-Rec','0.0503','0.0521','0.0543','0.0574']],rh=38,z=13.5,hc=(2,4))
T(s,28,296,436,'Table 10. Trend-aware inference on existing models',11,c=GR,al='c')
T(s,36,320,430,'세 모델 모두 향상 (평균 R@5 {r:**+4.0%**}, N@5 {r:**+2.9%**})\n→ 모델 구조와 상관없이 적용 가능',14.5)
T(s,500,80,440,'2. 얼마나 느려지나?',17,b=True); T(s,512,108,430,'사용자 1명당 추가 시간 (ms)',13,c=GR)
TB(s,504,134,[150,69,69,69,69],[['','Beauty','Toys','Sports','Yelp'],['Offline (미리 계산)','2.5','2.6','3.2','3.6'],['Online (더하기)','1.7','1.6','2.1','2.2'],['합계','4.2','4.1','5.3','5.8']],rh=38,z=13,hl=(2,))
T(s,504,296,426,'Table 11. Latency of trend-aware inference',11,c=GR,al='c')
T(s,512,320,430,'추천할 때 늘어나는 시간은 **1.6~2.2ms**\n→ Beam search(100~300ms)에 비하면 매우 작음',14.5)
B(s,120,396,470,74,'',fl='D9E3F5'); T(s,140,406,440,'결과',15,b=True); T(s,140,430,440,'재학습 없이, 거의 느려지지 않고, 다른 모델도 개선',16)
BA(s,598,418,40,30); B(s,646,406,230,54,'최근 판매 횟수는\n추천 전에 미리 세어 둘 수 있음',fl='FFFFFF',ln=BK,lw=.75,z=13,r=0)
N(s,'''Table 10: 기존 모델의 점수에 trend score만 더한 결과. 모델은 다시 학습하지 않음
개선은 작지만(약 +2.5~5.7%) 여섯 경우 모두 오름

Table 11: Offline = trend score를 미리 계산, Online = 추천할 때 더하고 다시 정렬
논문이 비교한 beam search 시간은 사용자당 0.1~0.3초

item ID를 다른 방식으로 바꿔도(IDGenRec ID, 제목 ID) 시간 정보를 넣으면 R@5 27.1~39.2% 향상 (Table 9) → ID 방식과 상관없이 효과가 있음
※ 여기서 비교한 것은 모두 글로 된 ID. SID 번호로는 실험하지 않음''')
# 21 conclusion
s=new(); T(s,17,15,600,'Conclusion',28,f='Noto Sans KR Black')
for y,a,t in ((84,'Contribution','아이템의 순서만 보던 생성형 추천에\n개인의 시간 패턴, 다른 사용자들의 전이 패턴, 최근 유행을 반영'),(208,'Method','① C_{u}: 산 날짜 + 추천하는 날 기준 며칠 전  (입력)\n② C_{v}: 이 아이템 다음에 많이 산 것  (입력, ε으로 약하게)\n③ Trend score: 최근 N일의 판매 횟수  (추론 때 더함)'),(362,'Result','정확도: 가장 좋은 baseline 대비 R@5 최대 +15.4%, N@5 최대 +14.3%\n가장 중요한 요소: C_{u}의 시간 정보 (빼면 R@5 −20.8 ~ −24.2%)')):
    T(s,40,y,600,a,24,f='Noto Sans KR Black'); T(s,40,y+38,880,t,18.5)
N(s,'''한 줄 정리: 생성형 추천에 "무엇을 샀나"와 함께 "언제 샀나"를 글로 알려 주면 더 잘 맞힌다

한계
- λ가 모든 사용자에게 같음 (저자가 밝힌 한계)
- 실험에서 정답을 산 날짜를 추천하는 날로 알려 줌
- Cv의 그래프를 날짜로 자르지 않아 미래 기록이 섞일 수 있음 (공개 코드에서 확인)
- 뉴스처럼 새 아이템이 계속 나오는 상황은 다루지 않음

우리 연구와의 연결 (아이디어, 실험하지 않음)
1. 읽은 기사의 SID에 "추천 시점 기준 몇 시간 전"을 함께 넣기
2. 같은 사건(c2) 다음에 많이 읽는 사건을 Cv처럼 약하게 넣기
3. 최근 몇 시간의 클릭 수를 후보 점수에 더하기 (추천 시각보다 앞의 클릭만)''')
P.save('GRUT.pptx'); print(len(P.slides))
