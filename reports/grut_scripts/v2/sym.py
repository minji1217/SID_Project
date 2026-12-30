src=open('../ed/ed.py').read(); g={}; exec(src[:src.index("# 1 overview")],g)
T,B,A,S,N,R,G,LB,LR,LG,Y=[g[k] for k in 'T B A S N R G LB LR LG Y'.split()]
g['n']=40
u=lambda a,b,c='':f'{a}<tspan dy="6" font-size="70%">{b}</tspan><tspan dy="-6">{c or "&#8203;"}</tspan>'
su='|s<tspan dy="4" font-size="75%">u</tspan><tspan dy="-4">|</tspan>'
# figure 1
b=f'<rect x="6" y="40" width="540" height="112" rx="12" fill="none" stroke="{N}" stroke-width="2" stroke-dasharray="7 5"/>'
b+=T(276,24,u('s','u',' = 사용자 u가 산 상품을 순서대로 늘어놓은 것'),18,N,1)
for i,(t,d) in enumerate([('곰인형','2012-12-10'),('인형 옷','2012-12-20'),('레고 경찰서','2013-12-01')]):
    x=20+i*176; b+=T(x+80,64,u('i',i+1),19,N,1)+B(x,74,160,42,t,LB,b=1)+T(x+80,139,u('t',i+1,f' = {d}'),15,G)
b+=T(655,64,u('i','4'),19,R,1)+B(575,74,160,42,'?',LR,R,b=1,z=20)+T(655,139,u('t','4',' = 2013-12-15'),15,R,1)
b+=A(548,95,573,95,R)
for k,(x,d) in enumerate([(100,370),(276,360),(452,14)]):
    y=250-k*32; b+=f'<path d="M{x} 156V{y}H655V160" fill="none" stroke="{R if k==2 else "#9DB0C6"}" stroke-width="{3 if k==2 else 1.8}"/>'+f'<rect x="{x+18}" y="{y-13}" width="112" height="24" fill="#fff"/>'+T(x+74,y+6,u('Δt',k+1,f' = {d}일'),16,R if k==2 else G,1)
F1=S(270,b,'상품이 3개이므로 |s<sub>u</sub>| = 3. 그래서 다음에 살 상품은 i<sub>|s_u|+1</sub> = i<sub>4</sub>, 추천하는 날은 t<sub>|s_u|+1</sub> = t<sub>4</sub>다'.replace('s_u','s<sub>u</sub>'))
F1=F1.replace(F1[F1.index('aria-label="'):F1.index('"><defs>')+1],'aria-label="구매 이력 기호"')
b=T(20,62,'ĩ',30,N,1,'start')+T(48,60,'= 레고 소방차의 item ID',16,G,0,'start')
for i,t in enumerate(['레고','소방','차']):
    x=275+i*110; b+=T(x+45,24,u('ĩ',i+1),19,R if i==2 else N,1)+B(x,34,90,42,t,LR if i==2 else LB,R if i==2 else N,b=1)
b+=f'<path d="M275 88V98H475V88" fill="none" stroke="{N}" stroke-width="2"/>'+T(375,122,u('ĩ','&lt;3',' = 3번째보다 앞에 만든 토큰'),16,N,1)+T(620,62,'|ĩ| = 3 (토큰 수)',16,G,0,'start')
F2=S(136,b,'물결(~)이 붙은 ĩ는 상품이 아니라 그 상품의 item ID다. 간단히 보이려고 EOS는 뺐다')
fx=lambda f:f.replace('<figure>','<figure class="edf">')
def tab(t,c,rows): return f'<div class="sy {c}"><b class="st">{t}</b><table>'+''.join(f'<tr><td class="s1">{a}</td><td class="l">{m}</td><td class="l g">{e}</td></tr>' for a,m,e in rows)+'</table></div>'
SU='<sub>u</sub>'; L1='t<sub>|s<sub>u</sub>|+1</sub>'
SYM='<section id="sym"><h2>기호 한눈에 보기</h2><p class="q1">식에 나오는 글자는 무엇을 뜻하나?</p>'+fx(F1)+fx(F2)+'<div class="sg">'+\
tab('기본','',[('u','사용자','민수'),('i','상품','레고 경찰서'),('s'+SU,'사용자 u의 구매 순서','곰인형 → 인형 옷 → 레고 경찰서'),('|s'+SU+'|','산 상품의 개수','3'),(L1,'inference timestamp','2013-12-15')])+\
tab('5.1 Cu','',[('t<sub>i</sub>','absolute timestamp','2013-12-01'),('Δt<sub>i</sub>','target-relative interval','14일'),('C'+SU,'User-level Temporal Context','레고 경찰서 (14 days ago) …')])+\
tab('5.2 Cv','',[('Δt<sub>i,j</sub>','상품 i를 산 뒤 j를 살 때까지의 간격','5일'),('w','time-decaying weight','0.995'),('τ','줄어드는 속도','1024'),('c','w의 가장 작은 값','0.8'),('p<sub>i,j</sub>','i 다음에 j를 살 transition probability','0.495'),('L','Cv에 쓰는 최근 상품의 수','2'),('k','상품마다 고르는 이웃의 수','1'),('N<sub>i</sub>','top-k neighboring items','레고 소방차'),('C<sub>v</sub>','Item-level Transition Context','After 레고 경찰서, …')])+\
tab('5.3 ID 생성','y',[('H','encoder가 낸 벡터들','(0.80, 0.20)'),('P'+SU+', P<sub>v</sub>','context-type embedding','(0.02, 0.01)'),('ε','Cv를 줄이는 값','0.01'),('X','Cu와 Cv를 합친 것','decoder가 본다'),('M, d','토큰 수, 벡터의 길이','d = 512'),('L (식 7)','loss. 작을수록 잘 맞힌 것','위의 L과 다름')])+\
tab('5.4 추론','r',[('s<sub>beam</sub>','beam score','−1.25'),('r<sub>i</sub>','상품 i가 최근에 팔린 횟수','60'),('max<sub>j</sub> r<sub>j</sub>','가장 많이 팔린 상품의 횟수','100'),('N','window size (며칠을 세나)','30일'),('s<sub>trend</sub>','trend score','0.47'),('λ','trend score를 더하는 세기','0.4'),('B','beam size (남기는 후보 수)','50')])+\
'</div><p class="g">예시 숫자 중 τ, c, L, k, ε, N, λ는 Toys의 실제 설정이고, d는 T5-small, B는 공개 코드의 기본값이다. 나머지는 지어낸 예시다.</p></section>'
CS='<style>.sg{display:grid;grid-template-columns:1fr;gap:12px}.sy{border:1px solid #d3dbe4;border-left:7px solid #2F4B6B;border-radius:9px;padding:9px 14px;break-inside:avoid}.sy.y{border-left-color:#C9B65A}.sy.r{border-left-color:#B8503A}.st{color:#2F4B6B}.sy td{padding:5px 8px;white-space:normal!important}.sy tr:last-child td{border:0}.s1{width:112px;text-align:left!important;font-weight:700;font-size:18px;color:#A8442F}.sy td.g{width:36%}.lk{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}.lk span{background:#fff;border:1.5px solid #9DB0C6;border-radius:7px;padding:2px 9px;font-size:15px;font-weight:400}.lk b{color:#A8442F}@media(max-width:600px){.s1{width:76px}.sy td{padding:5px 4px;font-size:15px}}</style>'
def lk(*p): return '<div class="lk">'+''.join(f'<span><b>{a}</b> {m}</span>' for a,m in p)+'</div>'
