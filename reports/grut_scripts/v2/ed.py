N='#2F4B6B';R='#B8503A';G='#5d6875';LB='#DFE8F3';LR='#F6DDD5';LG='#EDF1F5';Y='#FCF6CF'
def T(x,y,s,z=17,c='#1f2328',b=0,a='middle'): return f'<text x="{x}" y="{y}" font-size="{z}" fill="{c}" text-anchor="{a}"{" font-weight=\'700\'" if b else ""}>{s}</text>'
def B(x,y,w,h,s,f='#fff',st=N,c='#1f2328',b=0,z=17,sub=None):
    o=f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{f}" stroke="{st}" stroke-width="1.6"/>'
    if sub: return o+T(x+w/2,y+h/2-3,s,z,c,b)+T(x+w/2,y+h/2+18,sub,14,G if c!='#fff' else '#fff')
    return o+T(x+w/2,y+h/2+6,s,z,c,b)
def A(x1,y1,x2,y2,c=N,w=2,d=''): return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}" marker-end="url(#MK{"r" if c==R else "n"})" {d}/>'
n=0
def S(h,body,cap):
    global n;n+=1
    m=''.join(f'<marker id="MK{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="11" markerHeight="11" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L10 5L0 10z" fill="{c}"/></marker>' for k,c in(('n',N),('r',R)))
    body=body.replace('#MK',f'#ed{n}');m=m.replace('"MK',f'"ed{n}')
    return f'<figure><div class="sc"><svg viewBox="0 0 760 {h}" role="img" aria-label="{cap}"><defs>{m}</defs>{body}</svg></div><figcaption>{cap}</figcaption></figure>'
def bars(x,y,L,mx=170,hl=0):
    o=''
    for i,(t,p) in enumerate(L):
        c=R if i==hl else '#B5C1CF'
        o+=T(x,y+i*32+15,t,16,'#1f2328',i==hl,'end')+f'<rect x="{x+10}" y="{y+i*32}" width="{p*mx:.0f}" height="20" rx="3" fill="{c}"/>'+T(x+16+p*mx,y+i*32+15,f'{p:.2f}',15,R if i==hl else G,i==hl,'start')
    return o
# 1 overview
f1=S(300,B(10,30,190,54,'Cu',LB,b=1,sub='이 사용자의 기록')+B(10,104,190,54,'Cv',LR,R,b=1,sub='다음에 자주 산 상품')
 +A(200,57,248,85)+A(200,131,248,105)+B(250,55,140,80,'encoder',N,c='#fff',b=1,z=20,sub='읽는다 (1번)')
 +A(390,95,428,95)+B(430,55,110,80,'X',Y,'#C9B65A',b=1,z=20,sub='벡터들')
 +A(540,95,578,95)+B(580,55,160,80,'decoder',R,R,c='#fff',b=1,z=20,sub='쓴다 (4번 반복)')
 +A(660,135,660,193,R)
 +''.join(B(440+i*76,195,68,42,t,LR if i<3 else LG,R if i<3 else G,b=1) for i,t in enumerate(['레고','소방','차','EOS']))
 +T(590,266,'item ID를 한 토큰씩 쓴다',16,G),'encoder는 한 번 읽고, decoder는 그것을 보면서 한 토큰씩 쓴다')
# 2 separate encoding
b=''
rows=[('Cu','레고 경찰서 (14 days ago), 인형 옷 …',LB,N,8),('Cv','After 레고 경찰서: 레고 소방차',LR,R,4),('Cv','After 인형 옷: 유모차',LR,R,4)]
for i,(k,t,f,s,q) in enumerate(rows):
    y=20+i*78
    b+=B(10,y,320,54,t,f,s,z=16)+T(24,y-5,k,14,s,1,'start')+A(330,y+27,378,y+27)
    b+=A(520,y+27,563,y+27)
    b+=''.join(f'<rect x="{568+j*22}" y="{y+7}" width="16" height="40" rx="3" fill="{f}" stroke="{s}"/>' for j in range(q))
b+=f'<rect x="380" y="12" width="140" height="226" rx="10" fill="{N}"/>'+T(450,118,'같은',18,'#fff',1)+T(450,144,'encoder',20,'#fff',1)+T(655,262,'토큰마다 벡터 1개',16,G)
f2=S(280,b,'글 3개를 따로따로, 하지만 같은 encoder에 넣는다. 막대 하나가 토큰 하나의 벡터다')
# 3 self-attention
b=T(20,40,'들어갈 때',15,G,0,'start')+T(20,222,'나올 때',15,G,0,'start')
b+=B(130,16,230,54,'레고 경찰서',LB,b=1,sub='(1, 0)')+B(460,16,230,54,'14 days ago',LB,b=1,sub='(0, 1)')
b+=A(245,70,245,192,N,8)+A(560,70,300,192,N,2.5)
b+=T(180,136,'0.8만큼 봄',16,N,1)+T(500,136,'0.2만큼 봄',16,N,1)
b+=B(110,195,270,58,'레고 경찰서',Y,'#C9B65A',b=1,sub='(0.8, 0.2) = 14일 전에 산 레고 경찰서')
f3=S(275,b,'encoder 안의 self-attention: 같은 글 안의 다른 토큰을 보고 자기 벡터를 고친다')
# 4 combine
b=''
for i,(t,v,m,o,f,s) in enumerate([('Cu의 벡터','(0.80, 0.20)','+ Pu','(0.82, 0.21)',LB,N),('Cv의 벡터 (소방차)','(0.60, 0.50)','+ Pv, × 0.01','(0.0059, 0.0053)',LR,R),('Cv의 벡터 (유모차)','(0.10, 0.90)','+ Pv, × 0.01','(0.0013, 0.0088)',LR,R)]):
    y=14+i*72
    b+=B(10,y,220,54,t,f,s,b=1,z=16,sub=v)+A(230,y+27,288,y+27)+B(290,y,110,54,m,'#fff',s,b=1)+A(400,y+27,478,y+27)+B(480,y,190,54,o,f,s,z=16)
b+=f'<rect x="470" y="5" width="210" height="216" rx="12" fill="none" stroke="#C9B65A" stroke-width="3"/>'+T(718,120,'X',30,'#8a7625',1)
f4=S(232,b,'합치기: 더하는 것이 아니라 위아래로 쌓는다. 쌓은 것 전체가 X다')
# 5 decoder step
def dec(prev,looks,pr,hl,cap):
    b=T(10,24,'1. 지금까지 쓴 토큰을 본다',16,R,1,'start')
    for i,t in enumerate(prev): b+=B(10+i*88,36,80,42,t,LG if i==0 else LR,G if i==0 else R,b=1,z=16)
    b+=T(10,120,'2. X에서 필요한 곳을 본다',16,R,1,'start')
    for i,(t,w,f,s) in enumerate(looks):
        y=134+i*46; b+=B(10,y,190,38,'',f,s)+T(22,y+25,t,16,'#1f2328',0,'start')+A(200,y+19,316,205,s,1+w*14)+T(192,y+25,f'{w:.1f}',15,s,1,'end')
    x=10+88*len(prev); b+=f'<line x1="{x}" y1="57" x2="385" y2="57" stroke="{R}" stroke-width="2"/>'+A(384,57,384,160,R)
    b+=B(318,162,132,88,'decoder',R,R,c='#fff',b=1,z=20)
    b+=A(450,206,498,206,R)+T(500,120,'3. 다음 토큰의 확률',16,R,1,'start')+bars(560,146,pr,130,0)
    return S(330,b,cap)
L=lambda a:[('레고 경찰서',a[0],LB,N),('인형 옷',a[1],LB,N),('곰인형',a[2],LB,N),('레고 소방차 (Cv)',a[3],LR,R)]
f5=dec(['시작'],L((.6,.1,.1,.2)),[('레고',.5),('인형',.2),('공룡',.1),('기타',.2)],0,'첫 번째 토큰: 확률이 가장 높은 것은 “레고”')
f6=dec(['시작','레고'],L((.4,.1,.1,.4)),[('소방',.4),('기차',.3),('보관',.2),('기타',.1)],0,'두 번째 토큰: 앞에서 쓴 “레고”까지 보고 “소방”을 고른다')
# 7 repeat
b=''
st=[(['시작'],'레고','0.5'),(['시작','레고'],'소방','0.4'),(['시작','레고','소방'],'차','0.8'),(['시작','레고','소방','차'],'EOS','0.9')]
for i,(p,o,q) in enumerate(st):
    y=10+i*62; b+=T(28,y+28,f'{i+1}번째',15,G)
    for j,t in enumerate(p): b+=B(64+j*74,y,68,42,t,LG if j==0 else LR,G if j==0 else R,b=1,z=16)
    b+=A(64+len(p)*74,y+21,398,y+21,R)+B(400,y,112,42,'decoder',R,R,c='#fff',b=1)+A(512,y+21,558,y+21,R)+B(560,y,80,42,o,Y,'#C9B65A',b=1)+T(655,y+27,f'확률 {q}',16,G,0,'start')
f7=S(262,b,'방금 쓴 토큰이 다음번 입력에 붙는다. EOS가 나오면 끝난다')
css='''*{box-sizing:border-box}body{margin:0;background:#fff;color:#1f2328;font:17px/1.75 -apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif;word-break:keep-all}main{max-width:860px;margin:auto;padding:36px 20px 70px}h1{font-size:28px;line-height:1.35;margin:0 0 6px}h2{font-size:22px;margin:46px 0 4px;color:#2F4B6B}.q{color:#B8503A;margin:0 0 12px}.g{color:#5d6875;font-size:15px}figure{margin:18px 0;break-inside:avoid}.sc{overflow-x:auto}svg{width:100%;min-width:600px;height:auto;display:block;font-family:inherit}figcaption{color:#5d6875;font-size:15px;text-align:center;margin-top:6px}.so{background:#FCF6CF;border-radius:10px;padding:13px 17px;margin:18px 0}table{border-collapse:collapse;width:100%;margin:14px 0}th{color:#2F4B6B;border-bottom:2px solid #2F4B6B}td,th{padding:9px 8px;text-align:left;font-size:16px}td{border-bottom:1px solid #dde2e9}h2{break-after:avoid}'''
H=f'''<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>encoder와 decoder 그림 설명</title><style>{css}</style></head><body><main>
<h1>encoder와 decoder는 실제로 무엇을 하나</h1><p class="g">GRUT · 레고 경찰서를 14일 전에 산 사용자에게 레고 소방차를 추천하는 예시. 벡터와 확률은 모두 지어낸 값이고, ε = 0.01과 계산 순서는 실제와 같다.</p>
<h2>0. 먼저 전체 모습</h2><p class="q">둘은 어떻게 나누어 일하나?</p>
<p><b>encoder는 읽는 쪽, decoder는 쓰는 쪽</b>이다. encoder는 Cu와 Cv를 읽어 벡터로 바꾸고, decoder는 그 벡터를 보면서 item ID를 쓴다.</p>{f1}
<h2>1. encoder: 글을 벡터로 바꾼다</h2><p class="q">무엇이 들어가고 무엇이 나오나?</p>
<p>Cu 1개와 Cv 2개를 <b>따로</b> 넣는다. 그래서 서로의 내용은 아직 보지 못한다. 나오는 것은 문장 하나당 벡터 하나가 아니라 <b>토큰마다 벡터 하나</b>다.</p>{f2}
<h2>2. encoder 안에서 일어나는 일</h2><p class="q">벡터가 어떻게 바뀌나?</p>
<p>처음에 “레고 경찰서”의 벡터는 레고 경찰서라는 것만 안다. 같은 글에 있는 “14 days ago”를 보고 나면 <b>14일 전에 산 레고 경찰서</b>라는 뜻의 벡터가 된다.</p>{f3}
<p>0.8 × (1, 0) + 0.2 × (0, 1) = <b>(0.8, 0.2)</b>. 얼마나 볼지(0.8, 0.2)는 모델이 학습으로 배운다. T5-small은 이런 층을 6번 거친다.</p>
<h2>3. Cu와 Cv를 합친다</h2><p class="q">따로 읽은 것을 어떻게 한꺼번에 보나?</p>{f4}
<p>먼저 어느 context인지 구분하려고 context-type embedding(Pu, Pv)을 더한다. 그리고 Cv에는 ε = 0.01을 곱해 작게 만든다. 여러 사용자의 transition pattern이 이 사용자의 기록을 덮지 않게 하려는 것이다.</p>
<div class="so"><b>여기까지가 encoder 쪽이고, 추천 한 번에 한 번만 한다.</b> 이제 X는 바뀌지 않는다.</div>
<h2>4. decoder: 첫 번째 토큰을 쓴다</h2><p class="q">무엇을 보고 고르나?</p>
<p>decoder는 매번 세 가지를 한다. <b>쓴 것을 보고, X를 보고, 확률을 낸다.</b> 처음에는 쓴 것이 없으므로 “시작” 토큰만 있다.</p>{f5}
<p>X를 보는 것이 <b>cross-attention</b>이다. 상자 안의 숫자가 얼마나 보는지이고, 클수록 화살표가 굵다.</p>
<h2>5. decoder: 두 번째 토큰을 쓴다</h2><p class="q">첫 번째와 무엇이 달라지나?</p>
<p>X는 그대로다. 달라진 것은 <b>“레고”를 이미 썼다</b>는 것이다. 그래서 X에서 보는 곳과 확률이 달라진다.</p>{f6}
<h2>6. EOS가 나올 때까지 되풀이한다</h2><p class="q">언제 끝나나?</p>{f7}
<p>완성된 item ID는 <b>레고-소방-차</b>이고, 이 ID를 가진 상품이 레고 소방차다. 실제로는 확률이 가장 높은 것 하나만 남기지 않고 <b>beam search</b>로 여러 후보를 함께 만든다.</p>
<h2>7. 학습할 때는 무엇이 다른가</h2><p class="q">그림은 같은데 무엇을 넣나?</p>
<div class="sc"><table><tr><th></th><th>학습</th><th>추론 (추천할 때)</th></tr><tr><td>encoder</td><td>같다</td><td>같다</td></tr><tr><td>decoder에 넣는 앞 토큰</td><td><b>정답</b> 토큰</td><td><b>모델이 쓴</b> 토큰</td></tr><tr><td>확률이 나온 뒤</td><td>정답 토큰의 확률이 높아지도록 파라미터를 바꾼다</td><td>토큰을 골라 이어 쓴다. 파라미터는 그대로다</td></tr></table></div>
<p>예를 들어 학습할 때 모델이 첫 토큰으로 “인형”에 높은 확률을 주었더라도, 두 번째 칸에는 정답인 “레고”를 넣어 준다. 이것이 <b>teacher forcing</b>이다.</p>
<div class="so"><b>한 줄 정리.</b> encoder가 Cu와 Cv를 한 번 읽어 X를 만들고, decoder가 X와 지금까지 쓴 토큰을 보면서 다음 토큰을 하나씩 쓴다.</div>
</main></body></html>'''
open('/home/user/SID_Project/reports/GRUT_인코더디코더_그림설명.html','w',encoding='utf8').write(H)
