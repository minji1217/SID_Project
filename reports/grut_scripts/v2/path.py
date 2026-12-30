src=open('../ed/ed.py').read(); g={}; exec(src[:src.index("# 1 overview")],g)
T,B,A,S,N,R,G,LB,LR,LG,Y=[g[k] for k in 'T B A S N R G LB LR LG Y'.split()]
g['n']=180; fe=lambda f:f.replace('<figure>','<figure class="edf">'); C9='#C9B65A'
CS='''<style>.edf{margin:14px 0;break-inside:avoid}.edf .sc{overflow-x:auto}.edf svg{width:100%;min-width:600px;height:auto;display:block}.edf figcaption{text-align:center;color:#5d6875;font-size:15px;margin-top:6px}
.tx{border-radius:11px;padding:13px 16px;margin:10px 0;line-height:2.05;font-size:16px;break-inside:avoid;border:1.6px solid}.tx>b:first-child{display:inline-block;color:#fff;border-radius:7px;padding:0 11px;margin-right:9px;line-height:1.75}
.tu{background:#F1F5FA;border-color:#2F4B6B}.tu>b:first-child{background:#2F4B6B}.tv{background:#FDF5F2;border-color:#B8503A}.tv>b:first-child{background:#B8503A}
.pi,.pt,.pn{border-radius:6px;padding:2px 7px;font-weight:600}.pi{background:#CFDDED;color:#23405f}.pt{background:#FFF;color:#B8503A;border:1.3px solid #B8503A}.pn{background:#F6E58D;color:#54480f}
.go{font-size:14px;font-weight:600;color:#2F4B6B;background:#EDF1F5;border-radius:7px;padding:2px 9px;text-decoration:none;margin-left:4px;white-space:nowrap}
.lg{display:flex;flex-wrap:wrap;gap:8px 18px;font-size:15px;color:#5d6875;margin:8px 2px}
.tk{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0;break-inside:avoid}.tk span{border:1.4px solid #9DB0C6;border-radius:8px;background:#fff;text-align:center;padding:4px 9px;font-size:15px;line-height:1.35;min-width:46px}.tk i{display:block;font-style:normal;font-size:13px;color:#5d6875}.tk .a{background:#DFE8F3;border-color:#2F4B6B}.tk .n{background:#FBF6D0;border-color:#C9B65A}.tk .e{background:#EDF0F3}
@media print{.edf svg{min-width:0}}</style>'''
ID=['building bin plate divider drawer','water bath sprinkle hydr spray','baby balls tick rounds bump','baby stack block ffe gir','cars ar reel pi 2005']
TM=['Jan 1, 2014, less than an hour ago','Nov 19, 2013, 1 month ago','Aug 3, 2006, 7 years ago','Aug 3, 2006, 7 years ago','Oct 31, 2005, 8 years ago']
NB=['building creator lons tail scor','pretend kitchen cabinets upscale faucet']
i=lambda s:f'<span class="pi">{s}</span>'; tt=lambda s:f'<span class="pt">({s})</span>'; nn=lambda s:f'<span class="pn">{s}</span>'
TX='<div class="lg"><span><span class="pi">item ID</span> 산 상품</span><span><span class="pt">시간</span> 산 날짜와 며칠 전인지</span><span><span class="pn">item ID</span> 다음에 많이 산 상품</span></div>'
TX+='<div class="tx tu"><b>Cu</b>The current date is <span class="pt">Jan 1, 2014</span>. What would user purchase after '+', '.join(i(a)+' '+tt(b) for a,b in zip(ID,TM))+' ?</div>'
for k in (0,1): TX+=f'<div class="tx tv"><b>Cv {k+1}</b>after {i(ID[k])}, users often buy: {nn(NB[k])}</div>'
tok=[('after',227,''),('building',740,'a'),('bin',4517,'a'),('plate',17628,'a'),('divider',31107,'a'),('drawer',10326,'a'),(',',6,''),('users',1105,''),('often',557,''),('buy',805,''),(':',10,''),('building',740,'n'),('creator',9931,'n'),('lons',14061,'n'),('tail',9891,'n'),('scor',14056,'n'),('EOS',1,'e')]
TK='<div class="tk">'+''.join(f'<span class="{c}">{w}<i>{n}</i></span>' for w,n,c in tok)+'</div>'
# encoder strips
W=4.7; st=5.5
def strip(x,y,n,c,h=26,o=1): return ''.join(f'<rect x="{x+k*st:.1f}" y="{y}" width="{W}" height="{h}" rx="1.2" fill="{c}" opacity="{o}"/>' for k in range(n))
V2='#D98A78'; L=[(94,N,'Cu'),(17,R,'Cv 1'),(17,V2,'Cv 2')]; GAP=14; xs=[]; x=14
for n,c,t in L: xs.append(x); x+=n*st+GAP
b=''
mid=[xs[k]+L[k][0]*st/2 for k in range(3)]
for (n,c,t),x,m in zip(L,xs,mid):
    b+=T(m,20,t,17,c if c!=V2 else R,1)+T(m,40,f'{n}개',15,G)+strip(x,48,n,c)+A(m,76,m,100)
b+=B(8,102,744,52,'encoder',Y,C9,b=1,z=20,sub='글마다 따로 읽는다. 개수는 그대로, 내용만 바뀐다')
for k,((n,c,t),x,m) in enumerate(zip(L,xs,mid)):
    b+=A(m,154,m,178)+strip(x,180,n,c)+A(m,208,m,232)
b+=B(xs[0],234,94*st,40,'+ P₀  (94개에 모두 똑같이)',LB,N,b=1,z=17)+B(xs[1],234,34*st+GAP,40,'+ P₁ · P₂,  × 0.01',LR,R,b=1,z=16)
b+=A(mid[0],274,mid[0]+4,302)+A((mid[1]+mid[2])/2,274,(mid[1]+mid[2])/2-14,302)
X0=28; b+=f'<rect x="{X0-10}" y="304" width="{128*st+20:.0f}" height="46" rx="9" fill="{LG}" stroke="{G}"/>'+strip(X0,314,94,N)+strip(X0+94*st,314,17,R,o=.45)+strip(X0+111*st,314,17,V2,o=.45)
b+=T(380,376,'X = 94 + 17 + 17 = 벡터 128개',19,'#1f2328',1)
F1=fe(S(386,b,'작은 막대 하나가 토큰 하나의 벡터(숫자 512개)다. P는 토큰마다 똑같이 더한다. 흐린 색은 0.01을 곱해 작아졌다는 뜻이다'))
# decoder
out=[('loom',14351),('bracelet',15073),('band',1928),('rainbow',21567),('step',1147),('EOS',1)]
inp=['시작','loom','bracelet','band','rainbow','step']
cx=[70+k*124 for k in range(6)]
def dec(mode):
    b=''; col=N if mode else R
    b+=T(8,20,'나오는 것',15,G,1,'start')
    for k,(w,n) in enumerate(out):
        b+=B(cx[k]-46,30,92,54,w,Y,C9,b=1,z=16,sub=str(n))+A(cx[k],120,cx[k],86)
    b+=B(8,122,744,46,'',LB if mode else LR,col)+T(cx[2],152,'decoder',19,'#1f2328',1)
    for k,w in enumerate(inp):
        c='#fff' if mode or k==0 else Y
        b+=A(cx[k],206,cx[k],170)+B(cx[k]-46,208,92,42,w,c,col if mode or k==0 else C9,b=1,z=16)
        if not mode and k<5: b+=f'<path d="M{cx[k]+46} 57H{cx[k]+59}V229H{cx[k]+68}" fill="none" stroke="{R}" stroke-width="2"/>'+A(cx[k]+60,229,cx[k+1]-47,229,R)
    b+=T(8,272,'넣는 것',15,G,1,'start')
    b+=f'<rect x="190" y="262" width="380" height="36" rx="8" fill="{LG}" stroke="{G}"/>'+T(380,286,'X (벡터 128개)를 매번 함께 본다',16,'#1f2328',1)
    return b
F2=fe(S(304,dec(1),'정답을 미리 넣어 두고 여섯 자리를 한 번에 계산한다. 나온 확률을 정답과 비교해 파라미터를 고친다'))
F3=fe(S(304,dec(0),'방금 나온 토큰을 다음 자리에 넣으며 한 자리씩 계산한다. 후보 하나만 그렸고, 실제로는 beam search로 여러 개를 함께 만든다'))
SEC=CS+'<section id="path" class="mod mk"><div class="hd"><span class="no" style="font-size:16px">3A~5</span><div><h2>3A~5번 한눈에 보기: 텍스트 → item ID <span class="k kr">실제</span></h2><p class="q1">앞에서 만든 Cu와 Cv가 모델을 지나면 어떻게 되나?</p></div></div><div class="ks n3"><div class="kb a"><b>들어가는 것</b><em>텍스트 3개</em><span>Cu 1개 + Cv 2개</span></div><div class="kb c"><b>encoder를 지나면</b><em>벡터 128개 (X)</em><span>토큰마다 벡터 하나</span></div><div class="kb b"><b>decoder가 내는 것</b><em>토큰 5개 + EOS</em><span>고무줄 팔찌의 item ID</span></div></div>'
SEC+='<h4>① 텍스트 3개가 들어간다 <a class="go" href="#s2">자세히: 2번</a> <a class="go" href="#s3">자세히: 3번</a></h4>'+TX+'<h4>② 텍스트를 토큰으로 나누고 번호를 붙인다 (Cv 1) <a class="go" href="#s3a">자세히: 3A번</a></h4>'+TK+'<p class="g">아래 숫자는 T5 단어장의 번호다. Cv 1은 토큰 17개, Cu는 94개가 된다. 번호마다 벡터를 하나씩 꺼내 encoder에 넣는다.</p><h4>③ encoder: 벡터 128개를 만든다 <a class="go" href="#s3a">자세히: 3A번</a> <a class="go" href="#s4">자세히: 4번</a></h4>'+F1+'<h4>④ decoder: 학습할 때 <a class="go" href="#s4a">자세히: 4A번</a> <a class="go" href="#s5a">자세히: 5A번</a></h4>'+F2+'<h4>④ decoder: 추론할 때 <a class="go" href="#s4a">자세히: 4A번</a> <a class="go" href="#s5">자세히: 5번</a></h4>'+F3+'<p class="g">텍스트, 번호, 개수는 공개 데이터와 공개 코드의 형식으로 직접 구한 값이다. 길이를 맞추는 빈칸(PAD)은 뺐다. 고무줄 팔찌는 Test 정답이라 이 사용자에게는 실제로 추론에만 쓴다. 학습 그림은 같은 상품으로 모양을 비교하려고 그렸다.</p></section>'
