src=open('../ed/ed.py').read(); g={}; exec(src[:src.index("# 1 overview")],g)
T,B,A,S,N,R,G,LB,LR,LG,Y=[g[k] for k in 'T B A S N R G LB LR LG Y'.split()]
g['n']=240; C9='#C9B65A'; OK='#2E7D4F'; fe=lambda f:f.replace('<figure>','<figure class="edf">')
ST={'T':(LB,N),'V':(Y,C9),'E':(LR,R)}
# 1: 나누기 + 어디서 세나
b=''
for k,(t,s) in enumerate((('T','Train'),('V','Validation'),('E','Test'))):
    x=(160,440,600)[k]; w=(272,152,152)[k]; f,c=ST[t]
    b+=B(x,8,w,54,s,f,c,b=1,z=18,sub=('그 앞의 구매 전부','끝에서 두 번째','마지막 구매')[k])
b+=T(150,40,'사용자마다',16,N,1,'end')
for y,l,m in ((84,'Validation 평가','101'),(142,'Test 평가','')):
    b+=T(150,y+29,l,16,N,1,'end')
    rows=[('센다',OK),('안 센다 (맞힐 정답)',R),('안 센다',R)] if y<100 else [('센다',OK),('센다',OK),('안 센다 (맞힐 정답)',R)]
    for (t,c),x,w in zip(rows,(160,440,600),(272,152,152)):
        b+=f'<rect x="{x}" y="{y}" width="{w}" height="46" rx="8" fill="{"#E3F1E8" if c==OK else "#fff"}" stroke="{c}" stroke-width="1.6"{"" if c==OK else " stroke-dasharray=\'5 4\'"}/>'+T(x+w/2,y+29,t,17 if len(t)<6 else 14,c,1)
F1=fe(S(196,b,'구매 목록을 사용자마다 먼저 나눈 뒤, 모든 사용자의 허락된 칸에서만 센다'))
# 2: 시간표
b=f'<rect x="246" y="4" width="252" height="436" rx="10" fill="#EEF6F0" stroke="{OK}" stroke-width="1.8"/><rect x="502" y="4" width="254" height="436" rx="10" fill="#F4F4F5"/>'
b+=T(160,26,'30일보다 전',16,G,1)+T(372,26,'직전 30일',18,OK,1)+T(372,47,'11/15 ~ 12/14',14,G)+T(629,26,'추천하는 날부터',16,G,1)+T(629,47,'12/15 ~',14,G)
P=[('추천받을','사람',[(0,'T','곰인형','11/2',''),(2,'T','경찰서','11/25',''),(4,'V','블록','12/8',''),(5,'E','?','12/15','')]),
('사용자 A','',[(1,'T','곰인형','10/5',''),(3,'T','소방차','12/3','+1'),(5,'V','퍼즐','12/20',''),(6,'E','블록','12/28','')]),
('사용자 B','',[(0,'T','소방차','9/1','①'),(3,'V','소방차','12/10','+1'),(5,'E','공','12/22','')]),
('사용자 C','',[(1,'T','인형','10/1',''),(2,'V','블록','11/20',''),(4,'E','소방차','12/12','②')]),
('사용자 D','',[(1,'T','공','11/3',''),(5,'T','소방차','12/18','③'),(6,'V','퍼즐','12/20',''),(7,'E','공','12/24','')])]
X=[84,164,254,334,414,508,590,672]
for r,(u,u2,L) in enumerate(P):
    y=66+r*75
    b+=T(38,y+ (24 if u2 else 34),u,15,N,1)+(T(38,y+43,u2,15,N,1) if u2 else '')
    if r: b+=f'<line x1="4" y1="{y-9}" x2="756" y2="{y-9}" stroke="#d5dbe2"/>'
    for sl,t,it,d,m in L:
        f,c=ST[t]; x=X[sl]; s=it=='소방차'
        b+=f'<g{"" if s or it=="?" else " opacity=\'.5\'"}><rect x="{x}" y="{y}" width="76" height="54" rx="8" fill="{f}" stroke="{c}" stroke-width="{3 if s else 1.4}"/>'+T(x+38,y+24,it,16,'#1f2328',s or it=='?')+T(x+38,y+44,d,14,G)+'</g>'
        if m:
            c2=OK if m=='+1' else R
            b+=f'<circle cx="{x+70}" cy="{y+3}" r="14" fill="{c2}"/>'+T(x+70,y+8,m if m=='+1' else {'①':'✕1','②':'✕2','③':'✕3'}[m],13,'#fff',1)
y=452
for x,t,s in ((150,'T','Train'),(300,'V','Validation'),(490,'E','Test')):
    f,c=ST[t]; b+=f'<rect x="{x}" y="{y}" width="26" height="18" rx="4" fill="{f}" stroke="{c}" stroke-width="1.6"/>'+T(x+34,y+15,s,15,'#1f2328',1,'start')
b+=T(380,510,'레고 소방차의 r = 1 + 1 = 2',21,OK,1)
F2=fe(S(524,b,'Test 평가에서 12월 15일에 추천할 때 레고 소방차를 세는 방법. 지어낸 기록이다'))
ORIG='''<p>논문은 “number of appearances”라고 쓴다. 최근 N일(Toys는 30일) 동안 <b>모든 사용자가 그 상품을 산 횟수</b>다. 추천하는 당일은 뺀다.</p>
<p><b>① 어느 구매를 세나</b> <span class=tgt3>코드 확인</span></p>'''+F1+'''<p><b>② 그중 직전 30일만 센다</b> <span class=tgt5>예시</span></p>'''+F2+'''<div class="sc"><table><tr><th class="l">세지 않는 소방차</th><th class="l">왜</th></tr><tr><td class="l"><b>✕1</b> 사용자 B, 9/1</td><td class="l">30일보다 전이다</td></tr><tr><td class="l"><b>✕2</b> 사용자 C, 12/12</td><td class="l">날짜는 맞지만 <b>Test</b> 구매다</td></tr><tr><td class="l"><b>✕3</b> 사용자 D, 12/18</td><td class="l">Train 구매지만 추천하는 날보다 <b>뒤</b>다</td></tr></table></div>
<p class="g">사용자마다 Train, Validation, Test가 나뉘는 날짜는 다르다. 그래도 칸(Train · Validation · Test)과 날짜를 따로 확인하므로 정답도 미래도 세지 않는다. 학습 문제로 늘린 행이 아니라 구매 목록에서 세므로, 구매 한 번은 한 번만 센다. 아래에서는 전체를 세었더니 60이었다고 하자.</p>
'''
