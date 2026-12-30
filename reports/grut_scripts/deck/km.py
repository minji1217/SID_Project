import sys
KOUT=sys.argv[1]; EXS=open('ex.py').read()
exec(EXS[:EXS.index("\n# 0\n")])
sys.stdout=sys.__stdout__
ext=EXS[EXS.index("css+='''")+8:]; css+=ext[:ext.index("'''")]
I={"레고 경찰서":(8,2),"레고 소방차":(9,1),"레고 기차":(7,1),"레고 보관함":(6,3),"곰인형":(2,8),"인형 옷":(1,9),"토끼 인형":(3,9),"인형의 집":(4,7)}
D=lambda p,q:math.hypot(p[0]-q[0],p[1]-q[1])
near=lambda C,ks=I:{k:min(range(len(C)),key=lambda j:D(I[k],C[j])) for k in ks}
def mean(a,j):
    v=[I[k] for k in a if a[k]==j]; return (sum(x for x,_ in v)/len(v),sum(y for _,y in v)/len(v))
C0=[I["레고 보관함"],I["레고 경찰서"]]
a1=near(C0); C1=[mean(a1,0),mean(a1,1)]
a2=near(C1); C2=[mean(a2,0),mean(a2,1)]
a3=near(C2); assert a3==a2 and a1!=a2
f=lambda v:f"{v:.2f}".rstrip('0').rstrip('.')
pc=lambda p:f"({f(p[0])},&nbsp;{f(p[1])})"
COL=[RD,NV]; NM="AB"
def plot(C=None,a=None,lines=False,old=None,ring=(),hi=None,w=640,h=470):
    X=lambda x:60+x*54; Y=lambda y:h-45-y*40
    b=''
    for g_ in range(0,11,2): b+=ln_(X(g_),Y(0),X(g_),Y(10),'#EDF0F4',1)+ln_(X(0),Y(g_),X(10),Y(g_),'#EDF0F4',1)+tx(X(g_),Y(0)+20,g_,14,GY,'middle')+tx(X(0)-10,Y(g_)+5,g_,14,GY,'end')
    b+=ln_(X(0),Y(0),X(10),Y(0),GY)+ln_(X(0),Y(0),X(0),Y(10),GY)
    b+=tx(X(10),Y(0)+38,'첫 번째 숫자 →',14,GY,'end')+tx(X(0)-30,Y(10)-10,'↑ 두 번째 숫자',14,GY)
    if hi:
        for j,c in enumerate(C):
            p=I[hi]; b+=ln_(X(p[0]),Y(p[1]),X(c[0]),Y(c[1]),COL[j],2.5,'7 5')
            q_=(.62,.68)[j]; mx,my=(X(p[0])*(1-q_)+X(c[0])*q_+(-26,26)[j],Y(p[1])*(1-q_)+Y(c[1])*q_+(12,-10)[j]); b+=rc(mx-28,my-14,56,26,'#fff',6,COL[j])+tx(mx,my+5,f"{D(p,c):.2f}",15,COL[j],'middle',700)
    if lines:
        for k,p in I.items(): c=C[a[k]]; b+=ln_(X(p[0]),Y(p[1]),X(c[0]),Y(c[1]),COL[a[k]],1.3,'4 4')
    if old:
        for j,(o,n) in enumerate(zip(old,C)):
            b+=f'<circle cx="{X(o[0])}" cy="{Y(o[1])}" r="15" fill="none" stroke="{COL[j]}" stroke-width="1.5" stroke-dasharray="3 3"/>'
            d=D(o,n) or 1; t0,t1=.0,1-.42/d
            b+=f'<line x1="{X(o[0])}" y1="{Y(o[1])}" x2="{X(o[0]+(n[0]-o[0])*t1)}" y2="{Y(o[1]+(n[1]-o[1])*t1)}" stroke="{COL[j]}" stroke-width="2.5" marker-end="url(#m{j})"/>'
    for k,(x,y) in I.items():
        c=COL[a[k]] if a else '#59636E'; b+=f'<circle cx="{X(x)}" cy="{Y(y)}" r="7" fill="{c}"/>'
        if k in ring: b+=f'<circle cx="{X(x)}" cy="{Y(y)}" r="13" fill="none" stroke="{OR}" stroke-width="3"/>'
        dy=25 if y in(1,7,8,3) else -15
        if k=="레고 경찰서": b+=tx(X(x)+18,Y(y)-9,k,15,c,'start',600)
        elif k=="레고 보관함": b+=tx(X(x)-18,Y(y)+18,k,15,c,'end',600)
        elif k=="곰인형": b+=tx(X(x)-14,Y(y)+5,k,15,c,'end',600)
        elif k=="인형의 집": b+=tx(X(x)+14,Y(y)+2,k,15,c,'start',600)
        else: b+=tx(X(x),Y(y)+dy,k,15,c,'middle',600)
    if C:
        for j,(x,y) in enumerate(C):
            b+=f'<rect x="{X(x)-12}" y="{Y(y)-12}" width="24" height="24" rx="4" fill="#fff" stroke="{COL[j]}" stroke-width="3"/>'+tx(X(x),Y(y)+6,NM[j],16,COL[j],'middle',800)
    df=''.join(f'<defs><marker id="m{j}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="{COL[j]}"/></marker></defs>' for j in(0,1))
    return svg(w,h,df+b)
def dist(C,a): 
    return t(["상품","벡터",f"A {pc(C[0])}까지",f"B {pc(C[1])}까지","가까운 쪽"],[[k,pc(p)]+[f"<b>{D(p,C[j]):.2f}</b>" if a[k]==j else f"{D(p,C[j]):.2f}" for j in(0,1)]+[f"<b>{NM[a[k]]}</b>"] for k,p in I.items()])
def avg(a,j):
    v=[I[k] for k in a if a[k]==j]; n=len(v)
    return f"<b>{NM[j]}</b>: ( ({' + '.join(str(x) for x,_ in v)}) ÷ {n}, ({' + '.join(str(y) for _,y in v)}) ÷ {n} ) = <b>{pc(mean(a,j))}</b>"
B=[]
def st(n,ti,q,body): B.append(f'<section><div class="hd"><span class="no">{n}</span><div><h2>{ti}</h2><p class="q1">{q}</p></div></div>{body}</section>')
st(1,"상품을 숫자로 바꾼다","상품은 어떤 값이라서 거리를 잴 수 있나?",'''<p>상품 글을 text encoder에 넣으면 <b>숫자 묶음(벡터)</b>이 나온다. 뜻이 비슷한 글은 비슷한 숫자가 되도록 이미 학습된 모델이다. GRAM은 NV-Embed를 쓴다. T5가 아니다.</p>'''+
flow(("상품 글","“레고 소방차, 조립 블록 …”",""),("text encoder","NV-Embed","w"),("벡터","(9, 1)","o"))+
'''<p>여기서는 그림으로 그리려고 숫자를 2개만 쓴다. 그러면 상품 하나가 <b>지도 위의 점 하나</b>가 된다.</p>'''+fig(plot(),"상품 8개. 비슷한 상품은 가까이 있다")+
fake("좌표는 모두 설명용이다. 실제 벡터는 숫자가 수천 개라 그림으로 그릴 수 없지만, 계산 방법은 똑같다."))
st(2,"처음 centroid를 정한다","중심점은 아무 벡터나 쓰나?",'''<p>centroid는 <b>묶음의 중심점</b>이다. 먼저 몇 묶음으로 나눌지(K) 사람이 정한다. 여기서는 K = 2다.</p><p>처음에는 어디가 중심인지 모른다. 그래서 보통 <b>상품 K개를 무작위로 골라, 그 상품의 자리를 첫 centroid로 쓴다.</b> 아무 숫자나 만드는 것이 아니다.</p>'''+
fig(plot(C0,ring=()),"무작위로 뽑힌 두 상품: 레고 보관함 → A, 레고 경찰서 → B")+note("일부러 나쁜 시작을 골랐다. 둘 다 레고라서 인형 쪽에는 centroid가 없다. 그래도 아래에서 스스로 고쳐진다. 실제로는 서로 멀리 떨어진 상품을 고르는 방법(k-means++)도 많이 쓴다. GRAM 논문에서 어떤 방법을 썼는지는 확인하지 못했다."))
k="곰인형"; p=I[k]
st(3,"거리를 재서 가까운 쪽에 넣는다","거리는 무엇과 무엇 사이인가?",'''<p><b>상품의 점과 centroid의 점 사이의 직선 거리</b>다. 자로 재는 것과 같다.</p>'''+FM.format("거리 = √( (첫 번째 숫자의 차이)² + (두 번째 숫자의 차이)² )")+fig(plot(C0,hi=k),"곰인형에서 두 centroid까지의 거리")+
f'''<div class="pr">곰인형 (2, 8) → A (6, 3): √( (2−6)² + (8−3)² ) = √(16 + 25) = <b>{D(p,C0[0]):.2f}</b><br>곰인형 (2, 8) → B (8, 2): √( (2−8)² + (8−2)² ) = √(36 + 36) = <b>{D(p,C0[1]):.2f}</b><br>A가 더 가까우니 곰인형은 <b class="red">A</b>에 들어간다.</div><p>상품 8개를 모두 이렇게 한다.</p>'''+dist(C0,a1)+fig(plot(C0,a1,lines=True),"1회차 결과. 인형 4개와 레고 보관함이 A로 묶였다. 아직 이상하다"))
st(4,"centroid를 평균 자리로 옮긴다","중심점은 어떻게 바뀌나?",'''<p>묶음에 든 상품들의 <b>평균</b>을 구해서 centroid를 그 자리로 옮긴다. 이제 centroid는 상품이 아니라 묶음의 한가운데다.</p><div class="pr">'''+avg(a1,0)+'<br>'+avg(a1,1)+'</div>'+fig(plot(C1,a1,old=C0),"점선 원은 원래 자리. A가 인형 쪽으로 크게 움직였다"))
q=I["레고 보관함"]
st(5,"다시 재고, 다시 옮긴다","언제 끝나나?",f'''<p>centroid가 움직였으니 거리를 처음부터 다시 잰다.</p>'''+dist(C1,a2)+f'''<p><b>레고 보관함</b>이 A에서 B로 옮겨 간다. 이제 B까지가 {D(q,C1[1]):.2f}로, A까지의 {D(q,C1[0]):.2f}보다 가깝다. 묶음이 바뀌었으니 평균도 다시 구한다.</p><div class="pr">'''+avg(a2,0)+'<br>'+avg(a2,1)+'</div>'+fig(plot(C2,a2,lines=True,ring=("레고 보관함",)),"2회차 결과. 인형 4개와 레고 4개로 나뉘었다")+
'<p>한 번 더 재면 묶음을 옮기는 상품이 없다. <b>더 바뀌지 않으면 끝난다.</b></p>'+res("k-means = <b>가까운 centroid에 넣기 → 평균으로 옮기기</b>를 바뀌지 않을 때까지 반복하는 것이다."))
# hierarchical check
for ks,i0 in ((["레고 경찰서","레고 소방차","레고 기차","레고 보관함"],("레고 소방차","레고 보관함")),(["곰인형","인형 옷","토끼 인형","인형의 집"],("토끼 인형","인형의 집"))):
    C=[I[x] for x in i0]
    for _ in range(5): a=near(C,ks); C=[mean(a,0),mean(a,1)]
    assert sorted(a.values())==[0,0,0,1],a
def box(x,y,w_,s1,s2,c,fill='#fff'): return rc(x,y,w_,62,fill,8,c)+tx(x+w_/2,y+26,s1,16,c,'middle',700)+tx(x+w_/2,y+48,s2,14,'#4b5563','middle')
b=''
for x1,y1,x2,y2,c in ((360,72,185,130,NV),(360,72,535,130,RD),(185,192,95,250,NV),(185,192,275,250,NV),(535,192,445,250,RD),(535,192,625,250,RD)): b+=ln_(x1,y1,x2,y2,c,2)
b+=box(250,10,220,'상품 전체','8개',GY)+box(95,130,180,'레고 묶음','4개',NV,'#F3F6FA')+box(445,130,180,'인형 묶음','4개',RD,'#FBEFEB')
b+=box(12,250,166,'조립 세트','경찰서 · 소방차 · 기차',NV)+box(192,250,166,'정리용품','보관함',NV)+box(372,250,146,'인형','곰 · 옷 · 토끼',RD)+box(542,250,166,'인형 집','인형의 집',RD)
b+=''.join(rc(x-w_/2,y-16,w_,23,'#fff',5)+tx(x,y,z,14,'#8A5210','middle',700) for x,y,w_,z in ((360,112,96,'k-means 1번'),(185,228,112,'k-means 또 1번'),(535,228,112,'k-means 또 1번')))
st(6,"묶음 안에서 또 나눈다","k-means를 왜 여러 번 하나?",'''<p>큰 묶음 하나로는 “레고”까지만 알 수 있다. 그래서 묶음 안의 상품이 많으면, <b>그 묶음의 상품만 가지고 2~5단계를 다시</b> 한다. 이것이 <b>hierarchical k-means</b>다.</p>'''+fig(svg(720,325,b),"묶음 안에 상품이 3개보다 많으면 다시 나누기로 한 예시")+
note("“여러 번”에는 두 가지가 있다. 하나는 한 번의 k-means 안에서 <b>centroid를 계속 옮기는 것</b>(위의 3~5단계)이고, 다른 하나는 나뉜 묶음 안에서 <b>k-means를 새로 시작하는 것</b>(이 6단계)이다.")+
real("Toys의 설정은 K = 32다. 한 번에 최대 32묶음으로 나누고, ID 길이인 5단계까지 내려간다. 공개된 ID를 보면 첫 단어가 30가지다."))
st(7,"묶음에 단어를 붙이면 ID가 된다","이 묶음이 ID와 무슨 상관인가?",'''<p>k-means는 <b>누구끼리 묶이는지</b>만 정한다. 묶음의 이름은 TF-IDF가 가장 높은 단어로 정한다. 큰 묶음의 단어부터 차례로 이으면 item ID가 된다.</p>'''+
flow(("큰 묶음","196개 → loom",""),("작은 묶음","33개 → bracelet",""),("상품 하나","band, rainbow, step","o"))+
real("고무줄 팔찌의 실제 ID다: <b>loom-bracelet-band-rainbow-step</b>. 같은 큰 묶음의 상품은 모두 loom으로 시작한다.")+
t(["","하는 일","쓰는 것"],[["k-means","비슷한 상품끼리 묶기","text encoder의 벡터"],["TF-IDF","묶음의 이름이 될 단어 고르기","상품 글의 단어 횟수"],["T5","만들어진 ID를 맞히도록 학습","Cu, Cv, item ID"]])+res("ID는 추천 학습을 하기 전에 한 번 만들고 고정한다."))
open(KOUT,'w').write(f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>k-means 그림 설명</title><style>{css}</style></head><body><main><h1>k-means, 밑바닥부터 그림으로</h1><p>GRUT의 item ID를 만들 때 비슷한 상품끼리 묶는 방법이다. 상품 8개를 두 묶음으로 나누는 과정을 처음부터 끝까지 계산한다.</p>{"".join(B)}</main></body></html>')
print(C1,C2)
