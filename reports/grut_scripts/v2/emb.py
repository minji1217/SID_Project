src=open('../ed/ed.py').read(); g={}; exec(src[:src.index("# 1 overview")],g)
T,B,A,S,N,R,G,LB,LR,LG,Y=[g[k] for k in 'T B A S N R G LB LR LG Y'.split()]
g['n']=220; C9='#C9B65A'; fe=lambda f:f.replace('<figure>','<figure class="edf">')
def model(x,y,w,t,sub,c,fill,dash=0):
    b=f'<rect x="{x}" y="{y}" width="{w}" height="128" rx="11" fill="{fill}" stroke="{c}" stroke-width="1.8"/>'+T(x+w/2,y+27,t,18,c,1)
    cw=(w-40)/3
    for k,(a,a2) in enumerate((('token','embedding 표'),('encoder','파라미터'),('decoder','파라미터'))):
        X=x+10+k*(cw+10); b+=f'<rect x="{X:.0f}" y="{y+40}" width="{cw:.0f}" height="50" rx="7" fill="#fff" stroke="{c}"/>'+T(X+cw/2,y+61,a,15,'#1f2328',1)+T(X+cw/2,y+80,a2,13,G)
    return b+T(x+w/2,y+115,sub,15,G,1)
b=T(8,20,'GRUT',18,N,1,'start')
b+=model(5,32,315,'T5-small','구글이 많은 글로 사전학습',N,LB)+A(320,96,438,96)+T(379,82,'값을 그대로',15,N,1)+T(379,120,'가져와 시작',15,N,1)+model(440,32,315,'GRUT의 T5','구매 기록으로 조금씩 고친다',N,LB)
b+=T(8,196,'우리 모델',18,R,1,'start')
b+=f'<rect x="5" y="208" width="315" height="128" rx="11" fill="#fff" stroke="{R}" stroke-width="1.8" stroke-dasharray="7 5"/>'+T(162,262,'가져올 값이 없다',18,R,1)+T(162,290,'SID 번호는 T5가 배운 적이 없다',15,G)
b+=A(320,272,438,272,R)+T(379,258,'무작위 값',15,R,1)+T(379,296,'으로 시작',15,R,1)+model(440,208,315,'우리 T5 구조 모델','클릭 기록으로 처음부터 배운다',R,'#FBF1ED')
F1=fe(S(342,b,'세 가지는 사전학습 때 함께 배운 한 세트라서 같이 가져온다. 가져온 뒤에도 셋 다 학습하며 바뀐다'))
b=B(8,98,112,58,'building','#fff',N,b=1,z=17,sub='740번')+A(120,127,146,127)
b+=T(228,22,'token embedding 표',16,N,1)
for k,(n,v) in enumerate([('1번','…'),('…','…'),('739번','…'),('740번','(1.00, 0.00)'),('741번','…'),('…','…')]):
    y=34+k*32; h=k==3
    b+=f'<rect x="148" y="{y}" width="160" height="30" rx="4" fill="{Y if h else "#fff"}" stroke="{C9 if h else "#c5ced8"}" stroke-width="{2 if h else 1}"/>'+T(158,y+21,n,14,'#1f2328' if h else G,h,'start')+T(300,y+21,v,14,'#1f2328' if h else G,h,'end')
b=b.replace('M120','M120')
b+=A(308,145,346,75)+A(308,145,346,203)
for y,t,nb,h,c,f in ((36,'Cu 안의 building','','(0.80, 0.20)',N,LB),(164,'Cv 1 안의 building','','(0.70, 0.30)',R,LR)):
    b+=T(348,y-8 if y<100 else y+86,t,16,c,1,'start')
    b+=B(348,y+14,112,48,'(1.00, 0.00)',Y,C9,b=1,z=15)+A(460,y+38,486,y+38)+B(488,y+6,118,64,'encoder','#fff',G,b=1,z=17,sub='주변을 본다')+A(606,y+38,632,y+38)+B(634,y+14,118,48,h,f,c,b=1,z=16)
b+=T(404,128,'같다',18,'#8a7520',1)+T(693,128,'다르다',18,R,1)+f'<path d="M404 104V112M404 136V174M693 104V112M693 136V174" stroke="{G}" stroke-width="1.6" stroke-dasharray="3 3"/>'
b+=T(693,28,'H',17,G,1)
F2=fe(S(270,b,'벡터는 지어낸 값이다. 표에서는 찾기만 하고, encoder에서 주변 토큰을 보며 계산한다'))
A1=F1+'<p><b>별도의 T5로 벡터를 만들어 넣는 것이 아니다.</b> 추천 모델 자체가 T5이고, 처음 값만 사전학습된 것을 쓴다. 학습할 때는 표에서 꺼낸 벡터도 encoder, decoder와 함께 고친다(5A번).</p><div class="sc"><table><tr><th class="l">표의 한 줄 (지어낸 값)</th><th>학습을 시작할 때</th><th>학습이 끝난 뒤</th></tr><tr><td class="l">GRUT의 building</td><td>(1.00, 0.00) 글로 배워 둔 값</td><td>(0.96, 0.07) 조금 바뀜</td></tr><tr><td class="l">우리의 c2 = 57</td><td>(0.01, −0.03) 무작위 값</td><td>(0.62, 0.15) 새로 배움</td></tr></table></div><p class="g">바뀌는 것은 번호에 연결된 벡터다. item ID와 SID의 번호 자체는 바뀌지 않는다.</p>'
A3='<h4>3A-3. 표에서 꺼낸 벡터와 encoder가 낸 벡터는 다르다</h4>'+F2+'<div class="sc"><table><tr><th class="l"></th><th>표에서 꺼낸 벡터</th><th>encoder가 낸 벡터 H</th></tr><tr><td class="l">같은 단어면</td><td>항상 같다</td><td>문장마다 다르다</td></tr><tr><td class="l">어디에 있나</td><td>모델에 저장돼 있다 (파라미터)</td><td>그때그때 계산한다</td></tr></table></div>'
