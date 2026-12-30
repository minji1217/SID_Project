src=open('../ed/ed.py').read(); g={}; exec(src[:src.index("# 1 overview")],g)
T,B,A,S,N,R,G,LB,LR,LG,Y=[g[k] for k in 'T B A S N R G LB LR LG Y'.split()]
g['n']=200; C9='#C9B65A'
def pan(y,ttl,toks,H,P,pn,c,fill,eps):
    f=lambda v:f'({v[0]:.2f}, {v[1]:.2f})'
    b=T(8,y+16,ttl,17,c,1,'start'); xs=[108+k*158 for k in range(4)]
    b+=T(8,y+79,'H',17,G,1,'start')+T(8,y+129,'더하기',15,G,1,'start')+T(8,y+186,'결과',15,G,1,'start')
    for x,t,h in zip(xs,toks,H):
        s=[h[i]+P[i] for i in (0,1)]
        b+=T(x+70,y+48,t,16,'#1f2328',1)+B(x,y+56,140,36,f(h),'#fff',G,z=16)
        b+=B(x,y+106,140,36,f'+ {pn} {f(P)}',Y,C9,b=1,z=15)+A(x+70,y+142,x+70,y+160)
        b+=B(x,y+162,140,36,f(s),fill,c,b=1,z=16)
        if eps: b+=A(x+70,y+198,x+70,y+216)+B(x,y+218,140,36,'× 0.01',LR,R,b=1,z=16)
    b+=T(752,y+79,'…',20,G,1,'end')+T(752,y+129,'…',20,G,1,'end')
    return b
b=pan(4,'Cu: 토큰 94개에 모두 같은 P₀',['building','bin','month','ago'],[(.8,.2),(.55,.35),(.3,.6),(.1,.45)],(.02,.01),'P₀',N,LB,0)
b+=f'<line x1="5" y1="224" x2="755" y2="224" stroke="#c5ced8" stroke-dasharray="5 5"/>'
b+=pan(238,'Cv 1: 토큰 17개에 모두 같은 P₁. 그다음 0.01도 토큰마다 곱한다',['after','building','users','buy'],[(.6,.5),(.7,.3),(.2,.4),(.35,.65)],(-.01,.03),'P₁',R,'#fff',1)
b=b.replace('-0.01','−0.01')
F=S(498,b,'벡터는 지어낸 값이다(실제 길이는 512). H는 토큰마다 다르지만, 더하는 노란 칸은 모두 같다').replace('<figure>','<figure class="edf">')
P_='<h4 id="p-each">P는 토큰마다 똑같이 더한다</h4>'+F+'<div class="sc"><table><tr><th class="l"></th><th>토큰이 다르면</th><th>사용자가 다르면</th><th>Cu와 Cv 사이는</th></tr><tr><td class="l">H (encoder가 낸 벡터)</td><td>다르다</td><td>다르다</td><td>다르다</td></tr><tr class="hl"><td class="l">P (context-type embedding)</td><td>같다</td><td>같다</td><td><b>다르다</b></td></tr></table></div><p class="g">P₀, P₁, P₂는 공개 코드의 이름이다. 논문은 P<sub>u</sub>(= P₀)와 P<sub>v</sub> 두 개로 설명하지만, 공개 코드는 Cv 문장마다 P₁, P₂를 따로 쓴다.</p>'
