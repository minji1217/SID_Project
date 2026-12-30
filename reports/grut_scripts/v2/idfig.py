src=open('../ed/ed.py').read(); g={}; exec(src[:src.index("# 1 overview")],g)
T,B,A,S,N,R,G,LB,LR,LG,Y=[g[k] for k in 'T B A S N R G LB LR LG Y'.split()]
g['n']=140; fe=lambda f:f.replace('<figure>','<figure class="edf">')
# whole
b=f'<rect x="4" y="4" width="752" height="150" rx="12" fill="{LG}"/>'+T(20,30,'① 학습 전: 모든 상품에 item ID를 붙인다 (T5 학습 아님)',17,N,1,'start')
X=[16,166,316,466,616]
for k,(a,c) in enumerate([('상품 글','lego police …'),('벡터','지도 위의 점'),('k-means','비슷한 것끼리'),('TF-IDF','묶음 이름 짓기'),('item ID','이제 안 바뀜')]):
    b+=B(X[k],50,124,82,a,Y if k==4 else '#fff','#C9B65A' if k==4 else N,b=1,z=18,sub=c)
    if k<4: b+=A(X[k]+124,91,X[k]+148,91)
b+=A(678,132,678,200,R)+f'<rect x="4" y="176" width="752" height="142" rx="12" fill="#FBF1ED"/>'+T(20,202,'② T5 학습: 붙여 둔 ID를 읽고 맞히는 연습',17,R,1,'start')+A(678,154,678,218,R)
for x,w,a,c in ((500,240,'Cu · Cv','산 상품의 ID + 시간을 글로'),(270,190,'T5','파라미터가 바뀐다'),(20,210,'다음 상품의 ID','맞히기')): b+=B(x,220,w,78,a,'#fff',R,b=1,z=18,sub=c)
b+=A(500,259,462,259,R)+A(270,259,232,259,R)
F1=fe(S(324,b,'k-means는 ①에서만 쓴다. ②가 시작될 때 모든 상품의 ID는 이미 정해져 있다'))
# kmeans panels
P=[('경찰서',8,2),('소방차',9,1),('기차',7,1),('보관함',6,3),('곰인형',2,8),('인형 옷',1,9),('토끼 인형',3,9),('인형의 집',4,7)]
OFF={'경찰서':(12,-4,'start'),'소방차':(0,21,'middle'),'기차':(0,21,'middle'),'보관함':(-10,5,'end'),'곰인형':(-2,22,'middle'),'인형 옷':(0,-10,'middle'),'토끼 인형':(8,-10,'start'),'인형의 집':(12,5,'start')}
def pan(ox,oy,t,col,cs=(),mv=(),ov=0,lab=1):
    fx=lambda x:ox+22+x*31; fy=lambda y:oy+252-y*19.5
    o=f'<rect x="{ox}" y="{oy}" width="370" height="272" rx="10" fill="#fff" stroke="#c5ced8"/>'+T(ox+185,oy+27,t,17,'#1f2328',1)
    if ov: o+=f'<ellipse cx="{fx(2.6)}" cy="{fy(8.2)}" rx="92" ry="48" fill="{LR}"/><ellipse cx="{fx(7.6)}" cy="{fy(1.75)}" rx="104" ry="46" fill="{LB}"/>'
    for (a,x,y),c in zip(P,col):
        o+=f'<circle cx="{fx(x)}" cy="{fy(y)}" r="7" fill="{c}"/>'
        if lab: dx,dy,an=OFF[a]; o+=T(fx(x)+dx,fy(y)+dy,a,14,'#1f2328',0,an)
    for (x0,y0,x1,y1),c in mv: o+=f'<rect x="{fx(x0)-10}" y="{fy(y0)-10}" width="20" height="20" rx="4" fill="none" stroke="{c}" stroke-dasharray="3 3"/>'+A(fx(x0),fy(y0),fx(x1),fy(y1)+(12 if y1>y0 else 0),c)
    for n,x,y,c in cs: o+=f'<rect x="{fx(x)-12}" y="{fy(y)-12}" width="24" height="24" rx="5" fill="#fff" stroke="{c}" stroke-width="3"/>'+T(fx(x),fy(y)+6,n,15,c,1)
    return o
g8='#8a94a0'; r1=[N,N,N,R,R,R,R,R]; r2=[N]*4+[R]*4
b=pan(4,4,'1. 상품을 점으로 찍는다',[g8]*8)
b+=pan(386,4,'2. 가까운 중심점 쪽에 넣는다',r1,[('A',6,3,R),('B',8,2,N)],lab=0)
b+=pan(4,288,'3. 중심점을 평균 자리로 옮긴다',r1,[('A',3.2,7.2,R),('B',8,1.33,N)],[((6,3,3.2,7.2),R)],lab=0)
b+=pan(386,288,'4. 2와 3을 안 바뀔 때까지 반복',r2,[],ov=1)
F2=fe(S(566,b,'지어낸 좌표다. A와 B는 중심점(centroid)이고, 처음에는 아무 상품 자리(여기서는 보관함과 경찰서)에 놓는다. 끝나면 레고 묶음과 인형 묶음으로 나뉜다'))
# narrowing
rows=[('전체 상품','11,924개','',740),('비슷한 묶음','1,209개','building',620),('그 안의 묶음','21개','police',480),('이 상품','1개','prison',340)]
b=''
for k,(a,c,t,w) in enumerate(rows):
    y=6+k*78; x=5; W=[470,390,310,230][k]
    b+=f'<rect x="{240-W/2}" y="{y}" width="{W}" height="50" rx="8" fill="{LG if k==0 else LB}" stroke="{N}" stroke-width="1.5"/>'+T(240,y+32,f'{a} {c}',18,'#1f2328',1)
    if k<3: b+=A(240,y+50,240,y+76)+T(252,y+69,'k-means' if k<2 else '더 못 나눔',14,G,0,'start')
    if k: b+=A(240+W/2,y+25,518,y+25,R)+B(520,y+3,220,44,t,LR,R,b=1,z=19)
b+=T(630,40,'이름 (TF-IDF 1등)',16,R,1)+B(520,300,220,44,'van',LR,R,b=1,z=19)+B(520,354,220,44,'prisoners',LR,R,b=1,z=19)
b+=T(500,328,'남은 자리는 이 상품 글의',15,G,0,'end')+T(500,349,'TF-IDF가 높은 단어로 채운다',15,G,0,'end')+A(505,322,518,322,R)
b+=f'<path d="M744 84H752V376H744" fill="none" stroke="{R}" stroke-width="2"/>'+B(130,418,500,48,'building-police-prison-van-prisoners',Y,'#C9B65A',b=1,z=19)+A(630,398,560,416,R)
F3=fe(S(472,b,'공개 데이터의 실제 상품(lego police station 7498)이다. 개수는 앞쪽 단어가 같은 상품을 센 값이고, 묶음을 나눈 과정은 그 ID를 보고 풀이한 것이다'))
# use
b=T(380,22,'Cu에 들어갈 때',17,N,1)+B(5,34,750,46,'building-police-prison-van-prisoners (Dec 1, 2013, 14 days ago)',LB,N,b=1,z=17)+A(380,80,380,106)+T(394,99,'T5 단어장에서 번호를 찾는다',14,G,0,'start')
for k,(w,i) in enumerate([('building',740),('police',2095),('prison',5714),('van',4049),('prisoners',22040),('…','')]):
    b+=B(5+k*126,108,120,58,w,'#fff',N,b=1,z=16,sub=str(i) if i else '시간도 같은 방법')
b+=A(380,166,380,192)+T(394,185,'번호마다 벡터를 꺼낸다',14,G,0,'start')+B(230,194,300,48,'encoder',LR,R,b=1,z=19)
F4=fe(S(248,b,'item ID는 처음부터 T5 단어장에 있는 단어로 만들었다. 그래서 T5가 모르는 토큰이 나오지 않는다'))
ID='<div class="mod mk" id="item-id-start"><h3 class="m">먼저 알기. item ID는 어디서 오나</h3><p class="mq">“레고 경찰서”가 T5에 들어가기까지</p>'+F1+'<h4>k-means: 비슷한 상품끼리 묶는다</h4>'+F2+'<h4>묶음마다 이름을 붙이면 item ID가 된다</h4>'+F3+'<h4>그 ID가 T5에 들어간다</h4>'+F4+'<p class="g">이 문서의 “레고 경찰서”, “레고-소방-차”는 읽기 쉽게 바꿔 쓴 이름이다. 실제로는 위와 같은 영어 단어 5개(겹치면 숫자 하나 추가)가 들어간다. 거리 계산까지 보려면 <a href="GRUT_실제예시_최종.html#s2a">실제예시 2A</a>를 본다.</p></div>'
