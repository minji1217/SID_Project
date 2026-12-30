src=open('../ed/ed.py').read(); g={}; exec(src[:src.index("# 1 overview")],g)
T,B,A,S,N,R,G,LB,LR,LG,Y=[g[k] for k in 'T B A S N R G LB LR LG Y'.split()]
g['n']=60
rows=[('relative interval','인형 옷 → 346일 → 레고','#fff','#8a94a0','✕ 산 지 얼마나 됐는지 모름','다음 날 추천해도, 1년 뒤에 해도 똑같다','0.0606',G),
('target-relative interval','레고 14 days ago',LR,R,'○ 산 지 얼마나 됐는지 앎','✕ 몇 월에 샀는지는 안 적혀 있음','0.0686',N),
('+ absolute timestamp','레고 Dec 1, 2013, 14 days ago',LB,N,'○ 산 지 얼마나 됐는지 앎','○ 12월(연말)에 산 것도 앎','0.0740',R)]
add=['더 필요한 것 ①  추천하는 날 (inference timestamp)','더 필요한 것 ②  산 날짜 (absolute timestamp)']
b=T(140,22,'Cu에 적는 것',16,G,1)+T(465,22,'모델이 아는 것',16,G,1)+T(700,22,'Recall@5',16,G,1)
for k,(a,a2,f,s,m,m2,v,c) in enumerate(rows):
    y=36+k*132
    b+=B(5,y,270,72,a,f,s,b=1,z=18,sub=a2)+A(275,y+36,303,y+36)+B(305,y,325,72,m,'#fff','#c5ced8',b=1,z=16,sub=m2)+T(700,y+43,v,21,c,1)
    if k<2: b+=A(140,y+72,140,y+130,R)+f'<rect x="160" y="{y+84}" width="470" height="34" rx="17" fill="{Y}"/>'+T(395,y+107,add[k],16,R,1)
F=S(378,b,'맨 아래가 GRUT의 Cu다. Recall@5는 논문의 Beauty 실험 결과, “모델이 아는 것”은 설명을 위한 정리다')
NEED='<h4>relative interval만으로는 부족하다. 무엇이 더 필요한가</h4><div class="res"><b>답.</b> ① <b>추천하는 날</b>을 기준으로 다시 재고(target-relative interval), ② <b>산 날짜</b>도 함께 적는다(absolute timestamp).</div>'+F.replace('<figure>','<figure class="edf">')+'<h4>① 추천하는 날이 왜 필요한가</h4>'
NEED=NEED.replace('class="res"','style="background:#FBF6D0;border-radius:9px;padding:11px 16px;margin:10px 0"')
ABS='<h4>② 산 날짜가 왜 필요한가</h4><p><span class=tgt5>예시</span> 추천하는 날은 2013-12-15다. 언제 샀는지가 달라도 “1 year ago”로 똑같이 적힐 수 있다.</p><div class="sc"><table><tr><th class="l">Cu에 적는 방법</th><th>2012년 3월에 산 것</th><th>2012년 12월에 산 것</th><th>구별</th></tr><tr><td class="l">target-relative interval만</td><td>1 year ago</td><td>1 year ago</td><td>안 됨</td></tr><tr class="hl"><td class="l">+ absolute timestamp</td><td>Mar 1, 2012, 1 year ago</td><td>Dec 10, 2012, 1 year ago</td><td>됨</td></tr></table></div><p class="g"><span class=tgt1>논문</span> absolute timestamp가 있으면 연말 선물처럼 <b>해마다 되풀이되는 구매</b>(seasonal pattern)를 알 수 있다.</p>'
g['n']=80
b=T(380,24,'Cu에 적는 시간 정보는 이 두 가지다',18,N,1)
b+=f'<rect x="5" y="38" width="750" height="150" rx="12" fill="{LG}"/>'
b+=B(25,54,345,76,'absolute timestamp',LB,N,b=1,z=20,sub='산 날짜')+B(390,54,345,76,'target-relative interval',LR,R,b=1,z=20,sub='추천하는 날에서 며칠 전에 샀나')
b+=T(197,165,'Dec 1, 2013',20,N,1)+T(562,165,'14 days ago',20,R,1)
b+=A(197,188,300,222)+A(562,188,460,222,R)+B(150,224,460,46,'레고 경찰서 (Dec 1, 2013, 14 days ago)','#fff',N,b=1,z=18)
F=S(282,b,'맨 앞에는 추천하는 날도 한 번 적는다: The current date is Dec 15, 2013')
b=T(150,22,'Cu에 적는 시간',16,G,1)+T(480,22,'무엇을 모르나',16,G,1)+T(705,22,'Recall@5',16,G,1)
for k,(a,m,v,f,s,c) in enumerate([('relative interval만','산 지 얼마나 됐는지 모름','0.0606','#fff','#8a94a0',G),('absolute timestamp만','며칠 전인지 바로 적혀 있지 않음','0.0605','#fff','#8a94a0',G),('target-relative interval만','몇 월에 샀는지 적혀 있지 않음','0.0686','#fff','#8a94a0',G),('둘 다 (GRUT의 Cu)','absolute + target-relative','0.0740',LB,N,R)]):
    y=34+k*54; b+=B(5,y,290,44,a,f,s,b=1,z=17)+T(480,y+28,m,16,'#1f2328',k==3)+T(705,y+29,v,20,c,1)
F_=S(252,b,'relative interval은 비교하려고 실험한 것이고 GRUT의 Cu에는 쓰지 않는다. 숫자는 논문의 Beauty 실험 결과, 가운데 설명은 해석이다')
fe=lambda f:f.replace('<figure>','<figure class="edf">')
NEED='<h4>Cu에 실제로 적는 시간은 두 가지다</h4>'+fe(F)+'<h4>하나만 적으면 왜 부족한가</h4>'+fe(F_)+'<h4>왜 relative interval이 아니라 target-relative interval인가</h4>'
ABS=ABS.replace('② 산 날짜가 왜 필요한가','왜 absolute timestamp도 함께 적나')
