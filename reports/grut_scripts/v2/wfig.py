import math
src=open('../ed/ed.py').read(); g={}; exec(src[:src.index("# 1 overview")],g)
T,B,A,S,N,R,G,LB,LR,LG,Y=[g[k] for k in 'T B A S N R G LB LR LG Y'.split()]
g['n']=100; E=lambda d,t:math.exp(-d/t)
fe=lambda f:f.replace('<figure>','<figure class="edf">')
# 1 meaning
b=T(110,22,'레고 경찰서를 산 뒤',16,G,1)+T(400,22,'소방차 구매를 몇 번으로 치나 (w)',16,G,1)
for k,(d,w,t) in enumerate([('5일 만에','0.995','거의 한 번'),('100일 뒤','0.907',''),('400일 뒤','0.800','조금 깎아서')]):
    y=36+k*46; L=360*float(w)
    b+=T(200,y+23,d,17,'#1f2328',1,'end')+f'<rect x="220" y="{y}" width="360" height="32" rx="5" fill="{LG}"/><rect x="220" y="{y}" width="{L:.0f}" height="32" rx="5" fill="{N if k<2 else "#6F8BAA"}"/>'+T(236,y+22,w+'번',17,'#fff',1,'start')+T(594,y+22,t,15,G,0,'start')
b+=f'<line x1="580" y1="30" x2="580" y2="166" stroke="{G}" stroke-dasharray="4 4"/>'+T(580,184,'1번',14,G,1)
b+=B(140,200,480,44,'소방차 합계 = 0.995 + 0.907 + 0.800 = 2.702번',Y,'#C9B65A',b=1,z=17)
F1=fe(S(250,b,'3명이 샀지만 3번이 아니라 2.702번으로 센다. 횟수와 간격을 한 숫자에 담은 것이다'))
# chart frame
X0,X1,Y0,Y1=70,560,20,230
px=lambda d:X0+(X1-X0)*d/1000; py=lambda w:Y1-(Y1-Y0)*w
def frame():
    b=''
    for w in (0,.5,1): b+=f'<line x1="{X0}" y1="{py(w)}" x2="{X1}" y2="{py(w)}" stroke="#dfe5ec"/>'+T(X0-10,py(w)+5,str(w),14,G,0,'end')
    for d in (0,200,400,600,800,1000): b+=T(px(d),Y1+20,f'{d}일',14,G)
    return b+T((X0+X1)/2,Y1+42,'두 상품을 산 간격 Δt',15,G,1)+T(X0-46,14,'w',16,G,1)
def curve(f,c,w=3,x='',a=0,z=1000): return '<path d="M'+'L'.join(f'{px(d):.1f} {py(f(d)):.1f}' for d in range(a,z+1,8))+f'" fill="none" stroke="{c}" stroke-width="{w}" {x}/>'
b=frame()
for t,c,n,m in ((128,'#8a94a0','τ = 128','금방 잊는다'),(1024,R,'τ = 1024 (Toys)','천천히 잊는다'),(2048,N,'τ = 2048','더 오래 기억한다')):
    y=py(E(1000,t)); b+=curve(lambda d:E(d,t),c)+T(572,y+ (0 if t!=128 else -16),n,16,c if t!=128 else G,1,'start')+T(572,y+20+(0 if t!=128 else -16),m,14,G,0,'start')
b+=f'<line x1="{px(400)}" y1="{Y0}" x2="{px(400)}" y2="{Y1}" stroke="{G}" stroke-dasharray="4 4"/>'
for t,c,dy in ((128,G,-12),(1024,R,24),(2048,N,-12)): b+=f'<circle cx="{px(400)}" cy="{py(E(400,t)):.1f}" r="5" fill="{c}"/>'+T(px(400)+10,py(E(400,t))+dy,f'{E(400,t):.2f}',15,c,1,'start')
F2=fe(S(280,b,'c를 빼고 그렸다. 점은 400일 뒤에 산 것의 값이다. τ가 작으면 0.04번, 크면 0.82번으로 친다'))
b=frame(); k=1024; d0=-k*math.log(.8)
area='M'+'L'.join(f'{px(d):.1f} {py(E(d,k)):.1f}' for d in range(232,1001,8))+f'L{px(1000)} {py(.8)}L{px(d0):.1f} {py(.8):.1f}Z'
b+=f'<path d="{area}" fill="{LR}"/>'+curve(lambda d:E(d,k),'#8a94a0',2.5,'stroke-dasharray="7 5"',228)+curve(lambda d:max(E(d,k),.8),R,4)
b+=f'<circle cx="{px(d0):.1f}" cy="{py(.8):.1f}" r="5" fill="{R}"/>'+T(px(d0),py(.8)+26,'229일부터',14,R,1)+T(px(760),py(.66)+4,'c가 끌어올린 만큼',15,R,1)
b+=T(572,py(.8)+5,'c = 0.8 (바닥)',16,R,1,'start')+T(572,py(.8)+25,'이 아래로 안 내려간다',14,G,0,'start')+T(572,py(E(1000,k))+5,'c가 없으면 0.38',15,G,1,'start')
F3=fe(S(280,b,'τ = 1024일 때다. 아무리 오래된 뒤에 샀어도 0.8번으로는 쳐 준다'))
tb='<div class="sc"><table><tr><th class="l">값을 바꾸면</th><th>작을수록</th><th>클수록</th></tr><tr><td class="l"><b>τ</b> 얼마나 천천히 줄이나</td><td>가까운 구매만 중요하다</td><td>오래 뒤의 구매도 비슷하게 센다</td></tr><tr><td class="l"><b>c</b> 아무리 줄어도 이만큼은 센다</td><td>오래 뒤의 구매는 거의 안 센다</td><td>차이가 줄어든다. <b>c = 1이면 모두 1번</b>(간격을 안 봄)</td></tr></table></div>'
W='<h4>w는 “이 구매를 몇 번으로 칠까”다</h4>'+F1+'<h4>τ: 얼마나 천천히 줄어드나</h4>'+F2+'<h4>c: 아무리 오래돼도 남겨 두는 바닥</h4>'+F3+tb+'<p class="g"><span class=tgt4>해석</span> Toys는 c = 0.8이라 w가 0.8~1 사이에만 있다. 그래서 <b>대체로 많이 산 것이 앞서고</b>, 산 횟수가 비슷할 때 간격이 순위를 가른다. <span class=tgt1>논문</span> τ는 128~2048, c는 0.8~1에서 골랐다.</p><h4>Toys의 실제 값으로 계산하면</h4>'
g['n']=120
b=T(380,22,'Toys의 “A 다음에 B” 조합 961,579가지',17,N,1)
b+=f'<rect x="20" y="36" width="666" height="46" rx="6" fill="{N}"/><rect x="688" y="36" width="52" height="46" rx="6" fill="{R}"/>'
b+=T(353,66,'딱 한 번만 나옴 92.5%',19,'#fff',1)+T(714,65,'7.5%',16,'#fff',1)+T(740,102,'두 번 이상',15,R,1,'end')
b+=A(190,82,190,126)+A(700,110,620,126,R)
b+=B(20,128,340,62,'횟수가 같다 → 시간이 정한다',LB,N,b=1,z=18,sub='5일 만에 0.995 > 100일 뒤 0.907')
b+=B(400,128,340,62,'횟수가 다르다 → 대체로 횟수가 정한다',LR,R,b=1,z=17,sub='0.8 + 0.8 = 1.6 > 1.0')
G1=fe(S(200,b,'c = 0.8이어도 시간 순서는 그대로다. 단, 229일이 넘은 것끼리는 모두 0.8이라 구별하지 못한다'))
def pan(x,t,v,a,s,win,bg,col):
    U=130; X=x+92; b=f'<rect x="{x}" y="5" width="365" height="190" rx="10" fill="{bg}"/>'+T(x+182,34,t,18,col,1)
    b+=T(X-10,73,'소방차',16,'#1f2328',1,'end')+T(X-10,127,'물총',16,'#1f2328',1,'end')
    for k in (0,1): b+=f'<rect x="{X+k*(a*U+2):.0f}" y="52" width="{a*U:.0f}" height="32" rx="4" fill="{R if win==0 else "#C9A79E"}"/>'+T(X+k*(a*U+2)+a*U/2,74,f'{a:.2f}'.rstrip('0') if a==.8 else f'{a:.2f}',15,'#fff' if win==0 else '#1f2328',1)
    b+=T(X+2*a*U+12,74,s,17,R if win==0 else G,1,'start')
    b+=f'<rect x="{X}" y="106" width="{U}" height="32" rx="4" fill="{N if win else "#9DB0C6"}"/>'+T(X+U/2,128,'1',15,'#fff' if win else '#1f2328',1)+T(X+U+12,128,'1.0',17,N if win else G,1,'start')
    return b+T(x+182,176,'1위: '+('물총 (한 번뿐)' if win else '소방차 (두 번)'),18,N if win else R,1)
w0=E(1000,1024)
G2=fe(S(206,pan(5,'c가 없으면',0,w0,f'{2*w0:.2f}',1,LG,N)+pan(390,'c = 0.8',0,.8,'1.6',0,'#FBF1ED',R),'소방차는 2명이 1,000일 뒤에, 물총은 1명이 같은 날 샀다(지어낸 예시). 막대 하나가 구매 한 번이다'))
C='<h4>대부분 한 번뿐인데 왜 c = 0.8을 두나</h4><p><span class=tgt7>공개 데이터</span> 한 번뿐인 조합끼리는 <b>시간</b>이 순위를 정한다.</p>'+G1+'<p><span class=tgt4>해석</span> c는 <b>여러 번 나온 조합</b>이 오래됐다는 이유로 밀리지 않게 지킨다.</p>'+G2+'<p class="g"><span class=tgt1>논문</span> c는 long-term transition에도 minimum weight를 보장한다고만 적었다. 왜 0.8부터 찾았는지는 설명을 찾지 못했다. 더 낮은 c의 결과도 없다.</p>'
W=W.replace('<h4>Toys의 실제 값으로',C+'<h4>Toys의 실제 값으로')
