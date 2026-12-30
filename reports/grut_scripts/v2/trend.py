src=open('../ed/ed.py').read(); g={}; exec(src[:src.index("# 1 overview")],g)
T,B,A,S,N,R,G,LB,LR,LG,Y=[g[k] for k in 'T B A S N R G LB LR LG Y'.split()]
g['n']=30
b=T(105,22,'정보',16,G,1)+T(330,22,'학습만으로 배우나',16,G,1)+T(555,22,'GRUT가 하는 일',16,G,1)+T(712,22,'빼면',16,G,1)
rows=[('Cu','이 사용자가 언제 샀나',LB,N,'✕ 못 배움','입력에 날짜가 없다','#fff','#8a94a0','입력에 새로 넣음','14 days ago','−20.8%'),
('Cv','다음에 많이 산 상품',LB,N,'△ 어느 정도 배움','여러 사용자로 학습하므로',Y,'#C9B65A','입력에 직접 적음','users often buy: …','−3.6%'),
('trend score','추천일 직전에 많이 팔렸나',LR,R,'△ Train 전체 인기만','추천일 직전만 따로는 모른다',Y,'#C9B65A','모델 밖에서 더함','직전 N일 횟수 (Toys 30일)','−1.9%')]
for i,(a,a2,f,s,m,m2,mf,ms,c,c2,e) in enumerate(rows):
    y=38+i*84
    b+=B(5,y,200,66,a,f,s,b=1,z=19,sub=a2)+A(205,y+33,232,y+33)+B(234,y,196,66,m,mf,ms,b=1,z=17,sub=m2)+A(430,y+33,457,y+33)+B(459,y,192,66,c,f,s,b=1,z=17,sub=c2)+T(712,y+40,e,20,R if i==0 else N,1)
FA=S(292,b,'“빼면”은 Beauty의 Recall@5가 떨어지는 정도(논문의 실험 결과, 상대값). “학습만으로 배우나”는 해석이다')
def bar(x,y,w,t,v,c): return T(x-8,y+17,t,15,'#1f2328',0,'end')+f'<rect x="{x}" y="{y}" width="{w}" height="24" rx="4" fill="{c}"/>'+T(x+w+8,y+17,v,15,c if c!='#9DB0C6' else G,1,'start')
b=f'<rect x="5" y="5" width="345" height="196" rx="10" fill="{LG}"/><rect x="410" y="5" width="345" height="196" rx="10" fill="#FBF1ED"/>'
b+=T(177,34,'학습 기간 (예: 2년 전)',17,N,1)+T(582,34,'추천하기 직전 30일',17,R,1)
b+=bar(90,54,190,'레고 기차','500번',N)+bar(90,90,10,'소방차','20번','#9DB0C6')
b+=bar(495,54,28,'레고 기차','10번','#9DB0C6')+bar(495,90,170,'소방차','60번',R)
b+=T(177,152,'모델은 여기까지만 배운다',15,G)+T(177,180,'“기차가 인기 있다”',18,N,1)
b+=T(582,152,'trend score는 여기를 센다',15,G)+T(582,180,'“요즘은 소방차가 인기다”',18,R,1)
b+=f'<line x1="380" y1="5" x2="380" y2="201" stroke="{G}" stroke-width="2" stroke-dasharray="6 5"/>'+f'<rect x="350" y="84" width="60" height="42" fill="#fff"/>'+T(380,101,'학습',14,G,1)+T(380,119,'끝',14,G,1)
b+=A(177,201,300,236)+A(582,201,460,236,R)+B(200,238,360,48,'final score = beam score + λ × trend score','#fff',N,b=1,z=16)
FB=S(298,b,'지어낸 예시. 두 그림의 막대는 길이 기준이 서로 다르다')
fix=lambda f:f.replace('<figure>','<figure class="edf">')
HT=('<p>세 가지 시간 정보는 <b>모델이 학습만으로 배울 수 있는 정도</b>가 서로 다르다.</p>'+fix(FA)+'<h4>item trend는 왜 학습만으로 부족한가</h4>'+fix(FB)+'<p>학습이 끝나면 파라미터는 그대로인데 trend는 계속 바뀐다. 그래서 trend score는 <b>최근 횟수만 새로 세어</b> 밖에서 더한다.</p><div class="note"><b>그림은 실제 서비스의 모습이다.</b> <span class=tgt7>공개 데이터</span> 논문의 실험은 날짜가 아니라 사용자마다 마지막 구매를 Test로 나눈다. 그래서 Train과 Test의 기간이 겹친다(Toys에서 Test 사용자의 inference timestamp보다 뒤에 일어난 Train 구매가 평균 25%). 이때 모델은 최근 구매도 학습하지만, 어느 것이 “최근 30일”인지 따로 세지는 않는다.</div>')
