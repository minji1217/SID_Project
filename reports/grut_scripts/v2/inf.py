src=open('../ed/ed.py').read(); g={}; exec(src[:src.index("# 1 overview")],g)
T,B,A,S,N,R,G,LB,LR,LG,Y=[g[k] for k in 'T B A S N R G LB LR LG Y'.split()]
g['n']=160; fe=lambda f:f.replace('<figure>','<figure class="edf">')
C9='#C9B65A'
def no(x,y,t,c=N): return f'<circle cx="{x}" cy="{y}" r="13" fill="{c}"/>'+T(x,y+6,t,15,'#fff',1)
b=B(180,6,400,50,'추천할 사용자의 구매 이력',LG,G,b=1,z=18,sub='장난감 5개 · 추천하는 날 2014-01-01')
b+=A(300,56,200,84)+A(460,56,560,84)
b+=B(20,86,350,72,'Cu를 글로 적는다',LB,N,b=1,z=18,sub='날짜를 빼서 “1 month ago”')+B(390,86,350,72,'Cv를 글로 적는다',LB,N,b=1,z=18,sub='최근 2개를 미리 만든 표에서 찾는다')+no(24,90,'1')+no(394,90,'2')
b+=T(347,189,'여기까지는 모델을 안 쓴다',15,G,1)
b+=A(195,158,195,208)+A(500,158,500,208)+A(630,158,630,208)+T(120,200,'글 1개',14,G)+T(690,200,'글 2개',14,G)
b+=B(20,210,720,58,'encoder (하나를 같이 쓴다)',Y,C9,b=1,z=19,sub='글 3개를 각각 읽어 벡터로 바꾼다. 딱 1번')+no(24,214,'3')
b+=A(195,268,195,296)+A(565,268,565,296)
b+=B(20,298,350,50,'+ P₀',LB,N,b=1,z=18)+B(390,298,350,50,'+ P₁, P₂ 그리고 × 0.01',LR,R,b=1,z=18)+no(24,302,'4')
b+=A(195,348,300,376)+A(565,348,460,376)+B(180,378,400,46,'이어 붙인 X',Y,C9,b=1,z=19)+A(380,424,380,452)
b+=B(180,454,400,58,'decoder',Y,C9,b=1,z=19,sub='loom → bracelet → band → …')+no(184,458,'5')
b+=f'<path d="M580 470H650V398H584" fill="none" stroke="{R}" stroke-width="2"/>'+A(600,398,582,398,R)+T(660,430,'토큰마다',15,R,1,'start')+T(660,450,'X를 다시 본다',15,R,1,'start')
b+=A(380,512,380,540)+B(180,542,400,58,'beam score + λ × trend score',LR,R,b=1,z=18,sub='고무줄 팔찌 1위')+no(184,546,'6',R)
F1=fe(S(606,b,'P₀, P₁, P₂는 공개 코드에서 쓰는 context-type embedding이다. 학습이 끝난 값을 그대로 쓴다'))
def tb(h,rows,hl=-1): return '<div class="sc"><table><tr>'+''.join(f'<th{" class=l" if i==0 else ""}>{x}</th>' for i,x in enumerate(h))+'</tr>'+''.join(f'<tr{" class=hl" if k==hl else ""}>'+''.join(f'<td{" class=l" if i==0 else ""}>{x}</td>' for i,x in enumerate(r))+'</tr>' for k,r in enumerate(rows))+'</table></div>'
SEC='''<style>.edf{margin:14px 0;break-inside:avoid}.edf .sc{overflow-x:auto}.edf svg{width:100%;min-width:600px;height:auto;display:block}.edf figcaption{text-align:center;color:#5d6875;font-size:15px;margin-top:6px}@media print{.edf svg{min-width:0}}</style><section id="infer" class="mod mr"><div class="hd"><span class="no">5B</span><div><h2>추론: 한 사용자를 처음부터 끝까지 <span class="k kr">실제</span> <span class="k kf">벡터는 지어낸 값</span></h2><p class="q1">추천할 때 Cu와 Cv는 어떻게 만들고, encoder는 언제 쓰나?</p></div></div><div class="ks n3"><div class="kb a"><b>Cu · Cv</b><em>글이다</em><span>encoder가 만드는 것이 아니라 읽는 것</span></div><div class="kb c"><b>encoder</b><em>추천 한 번에 1번</em><span>글 3개를 각각 읽는다</span></div><div class="kb b"><b>decoder</b><em>토큰마다 1번씩</em><span>같은 X를 계속 본다</span></div></div>'''+F1
SEC+='<h4>① Cu: 날짜를 빼서 글로 적는다</h4>'+tb(['산 것 (최근 순)','추천하는 날 − 산 날','Cu에 적는 글'],[['레고 정리함','0일','(Jan 1, 2014, less than an hour ago)'],['소화전 물놀이 호스','43일','(Nov 19, 2013, 1 month ago)'],['촉감 공 · 기린 블록','2,708일','(Aug 3, 2006, 7 years ago)'],['공구 놀이대','2,984일','(Oct 31, 2005, 8 years ago)']])
SEC+='<h4>② Cv: 최근 2개만 표에서 찾는다</h4>'+tb(['찾는 상품','표에 적힌 1위','Cv에 적는 글'],[['레고 정리함','레고 비행기 (1.0000)','after 레고 정리함, users often buy: 레고 비행기'],['소화전 물놀이 호스','주방 놀이 (1.0000, 동점)','after 물놀이 호스, users often buy: 주방 놀이'],['나머지 3개','안 찾음','없음 (L = 2)']])+'<p class="g">표는 학습 전에 Train으로 한 번 만들어 둔 것이다. 추론할 때 다시 세지 않는다.</p>'
SEC+='<h4>③ ④ 글을 벡터로 바꾸고 합친다</h4>'+tb(['글','encoder가 낸 H','+ P','× ε','X에 들어가는 값'],[['Cu','(0.80, 0.20)','(0.82, 0.21)','안 함','<b>(0.82, 0.21)</b>'],['Cv 레고 정리함','(0.60, 0.50)','(0.59, 0.53)','× 0.01','<b>(0.0059, 0.0053)</b>'],['Cv 물놀이 호스','(0.10, 0.90)','(0.13, 0.88)','× 0.01','<b>(0.0013, 0.0088)</b>']])+'<p class="g">4번과 같은 숫자를 다시 썼다. 실제로는 토큰마다 512개짜리 벡터다.</p>'
SEC+='<h4>⑤ ⑥ 후보를 만들고 순위를 정한다</h4>'+tb(['후보','beam score','+ 0.5 × trend score','final score','순위'],[['레고 6칸 보관함','−0.60','+ 0.068','−0.532','1위 → 2위'],['고무줄 팔찌 (정답)','−0.80','+ 0.347','−0.453','5위 → <b>1위</b>']],1)+'<p class="g">논문 표 13처럼 λ = 0.5를 썼다. 계산 과정은 5번(beam score), 6번(trend score), 7번(final score)에 있다.</p>'
SEC+='<h4>추론할 때 새로 하는 것과 그대로 쓰는 것</h4>'+tb(['그대로 쓴다','추천할 때마다 새로 한다'],[['item ID','Cu와 Cv를 글로 적기'],['Cv의 표 (global item transition graph)','encoder와 decoder 계산'],['T5의 파라미터, P₀ · P₁ · P₂, ε, λ','추천하는 날 직전 30일의 판매 횟수 세기']])+'</section>'
