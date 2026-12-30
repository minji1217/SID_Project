import sys,random
KOUT=sys.argv[1]; EXS=open('ex.py').read(); exec(EXS[:EXS.index("\n# 0\n")])
ext=EXS[EXS.index("css+='''")+8:]; css+=ext[:ext.index("'''")]
B=[]
def st(n,ti,q,body): B.append(f'<section><div class="hd"><span class="no">{n}</span><div><h2>{ti}</h2><p class="q1">{q}</p></div></div>{body}</section>')
AR=f'<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="{GY}"/></marker></defs>'
def ar(x1,y1,x2,y2,c=GY,w=2): return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}" marker-end="url(#ar)"/>'
def bx(x,y,w,h,a,b_='',c=NV,f='#fff'):
    return rc(x,y,w,h,f,8,c)+(tx(x+w/2,y+h/2-3,a,16,c,'middle',700)+tx(x+w/2,y+h/2+18,b_,14,'#4b5563','middle') if b_ else tx(x+w/2,y+h/2+6,a,16,c,'middle',700))
random.seed(3)
cat=[(random.gauss(85,20),random.gauss(105,20)) for _ in range(13)]; dog=[(random.gauss(225,20),random.gauss(195,20)) for _ in range(13)]
def pts(o): return ''.join(f'<circle cx="{o+x:.0f}" cy="{y+20:.0f}" r="5" fill="{c}"/>' for P,c in((cat,RD),(dog,NV)) for x,y in P)
b=AR+rc(10,40,330,250,'#fff',10,'#D5DBE3')+rc(380,40,330,250,'#fff',10,'#D5DBE3')
b+=tx(175,24,'판별 모델 (discriminative)',17,GY,'middle',700)+tx(545,24,'생성 모델 (generative)',17,RD,'middle',700)
b+=pts(20)+ln_(95,275,265,60,OR,3,'8 5')+tx(105,68,'고양이',15,RD,'middle',700)+tx(245,275,'강아지',15,NV,'middle',700)
b+=''.join(f'<ellipse cx="{390+cx}" cy="{cy+20}" rx="{r}" ry="{r*.95}" fill="{c}" fill-opacity=".10" stroke="{c}" stroke-opacity=".45"/>' for cx,cy,c in((85,105,RD),(225,195,NV)) for r in(28,46,62))+pts(390)
b+=f'<circle cx="497" cy="98" r="9" fill="#fff" stroke="{OR}" stroke-width="4"/>'+ar(575,80,512,94,OR)+tx(580,84,'새로 만든 것',15,'#8A5210','start',700)
b+=tx(475,206,'고양이',15,RD,'middle',700)+tx(665,110+20,'강아지',15,NV,'middle',700)
b+=tx(175,316,'둘을 나누는 경계를 배운다',15,GY,'middle')+tx(545,316,'데이터가 어떻게 생겼는지를 배운다',15,GY,'middle')
st(1,"생성 모델이란","무엇을 배우는 모델인가?",'<p><b>데이터가 나올 확률(분포)을 배워서, 거기서 새로운 데이터를 만들어 낼 수 있는 모델</b>이다. 만들어 내는 것은 글, 그림, 소리 등 무엇이든 될 수 있다.</p>'+fig(svg(720,330,b),"점 하나가 사진 한 장이라고 생각하면 된다")+
t(["","판별 모델","생성 모델"],[["배우는 것","입력이 주어졌을 때 답의 확률 p(y|x)","데이터 자체의 확률 p(x), 또는 조건이 주어진 데이터의 확률 p(x|조건)"],["하는 일","“이 사진은 고양이인가?”에 답한다","“고양이 사진을 만들어 줘”에 답한다"]]))
b=AR
xs=[10,190,370,550]; tk=[("loom","0.5"),("bracelet","0.4"),("band","0.8")]
b+=bx(10,30,150,64,'입력','구매 이력',NV,'#E9EFF6')
for i,(w,p) in enumerate(tk):
    x=xs[i+1]; b+=bx(x,30,150,64,'모델',f'{i+1}번째 토큰 예측',GY)+ar(x+75,96,x+75,140)+bx(x,144,150,60,w,f'확률 {p}',RD,'#FBEFEB')+ar(xs[i]+152,62,x-4,62)
    if i<2: b+=f'<path d="M{x+152} 174 C {x+172} 174, {x+158} 110, {xs[i+2]+28} 98" fill="none" stroke="{OR}" stroke-width="2.5" marker-end="url(#ar)"/>'
b+=tx(85,166,'방금 만든 토큰을',15,'#8A5210','middle',700)+tx(85,188,'다음 입력에 넣는다',15,'#8A5210','middle',700)
st(2,"언어 모델은 어떻게 만들어 내나","GRUT가 쓰는 T5도 이 방식이다",'<p>한 번에 다 만들지 않고 <b>토큰을 하나씩</b> 만든다. 이것을 autoregressive generation이라고 한다.</p>'+fig(svg(720,215,b),"앞에서 만든 것을 보고 다음 것을 만든다")+
'<div class="pr">loom-bracelet-band가 나올 확률 = 0.5 × 0.4 × 0.8 = <b>0.16</b></div>'+fake("확률은 설명용이고, 다섯 토큰 중 앞의 세 개만 그렸다."))
b=AR+tx(175,24,'판별형 추천 (SASRec)',17,GY,'middle',700)+tx(545,24,'생성형 추천 (TIGER, GRUT)',17,RD,'middle',700)+ln_(360,10,360,420,'#D5DBE3',1.5)
for o in(0,370): b+=bx(o+75,42,200,50,'사용자의 구매 이력','',NV,'#E9EFF6')+ar(o+175,94,o+175,124)
b+=bx(75,128,200,50,'모델','',GY)+bx(445,128,200,50,'모델','',GY)+ar(175,180,175,210)+ar(545,180,545,210)
b+=tx(175,232,'상품마다 점수를 매긴다',15,GY,'middle',700)
for i,(w,s) in enumerate((("고무줄 팔찌",.9),("레고 기차",.6),("곰인형",.3),("인형 옷",.2))):
    y=248+i*32; c=RD if i==0 else '#9AA5B1'; b+=tx(120,y+17,w,15,c if i==0 else GY,'end',600)+rc(130,y,s*150,22,c,3)+tx(138+s*150,y+17,f'{s}',14,GY)
b+=ar(175,380,175,392)+tx(175,414,'점수가 가장 높은 상품을 고른다',15,RD,'middle',700)
b+=tx(545,232,'상품의 ID를 직접 만든다',15,GY,'middle',700)
for i,w in enumerate(("loom","bracelet","band","rainbow","step")):
    b+=rc(378+i*68,262,60,40,'#FBEFEB',6,RD)+tx(408+i*68,287,w,13,RD,'middle',700)
b+=ar(545,310,545,346)+tx(545,366,'이 ID를 가진 상품을 찾는다',15,GY,'middle')+tx(545,414,'고무줄 팔찌를 추천한다',15,RD,'middle',700)
st(3,"생성형 추천이란","추천에서는 무엇을 만들어 내나?",'<p><b>사용자 이력을 보고, 다음에 살 상품의 ID를 직접 만들어 내는 추천</b>이다. 새 상품을 발명하는 것이 아니라 <b>이미 있는 상품의 ID</b>를 만든다.</p>'+fig(svg(720,428,b),"같은 구매 이력, 다른 추천 방법. 점수는 설명용이다")+
note("GRUT 논문의 구분: discriminative approach는 상품을 하나씩 순위 매기고(ranks items individually), generative recommendation은 target item의 ID를 직접 생성한다(directly generates the identifier).")+
note("아무 단어나 이어 붙이면 없는 상품이 나올 수 있다. 그래서 추천할 때는 Trie로 <b>실제로 있는 ID만</b> 만들게 제한한다."))
st(4,"헷갈리기 쉬운 것","이것도 생성형인가?",t(["","생성형인가?","이유"],[["Transformer","정해지지 않음","모델의 구조일 뿐이다. SASRec은 Transformer 구조지만 점수를 매긴다"],["Semantic ID","정해지지 않음","상품을 나타내는 방법일 뿐이다. 그 ID를 만들어 내야 생성형 추천이다"],["ChatGPT","맞다","다음 토큰을 하나씩 만들어 낸다"],["GRUT","맞다","item ID의 토큰을 하나씩 만들어 낸다"]])+res("생성형인지는 구조가 아니라 <b>답을 고르느냐, 만들어 내느냐</b>로 정해진다."))
open(KOUT,'w').write(f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>생성형 모델 그림 설명</title><style>{css}</style></head><body><main><h1>생성형 모델이란</h1><p>생성 모델의 뜻부터 생성형 추천까지 그림으로 정리한다.</p>{"".join(B)}</main></body></html>')
