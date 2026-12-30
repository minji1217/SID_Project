C={}; exec(open('cnt.py').read().split("# 2: 시간표")[0],C)
T,B,A,S,N,R,G,OK,ST,fe,g=[C[k] for k in 'T B A S N R G OK ST fe g'.split()]
F1=C['F1'].replace('ed241n','ed261n').replace('ed241r','ed261r'); g['n']=261
X=[(112,182),(300,182),(488,76),(570,186)]
D=[('T','Train','구매 전부',[33,21,0,38]),('V','Validation','끝에서 둘째',[6,10,0,22]),('E','Test','마지막',[6,15,2,31])]
b=''
for (x,w),t,u,c in zip(X,('기간 전','세는 기간','당일','추천한 뒤'),('12월 2일까지','12월 3일 ~ 31일','1월 1일','1월 2일부터'),(G,OK,G,G)):
    b+=T(x+w/2,18,t,18 if c==OK else 16,c,1)+T(x+w/2,38,u,14,G)
for r,(k,t,u,V) in enumerate(D):
    y=50+r*108; f,c=ST[k]
    b+=B(4,y,102,98,t,f,c,b=1,z=16,sub=u)
    for (x,w),v,ci in zip(X,V,range(4)):
        ok=ci==1 and k!='E'
        b+=f'<rect x="{x}" y="{y}" width="{w}" height="98" rx="8" fill="{"#E3F1E8" if ok else "#F7F8F9"}" stroke="{OK if ok else "#c5ced8"}" stroke-width="{2.4 if ok else 1.2}"/>'
        pc=4 if w<100 else 10; st=16
        x0=x+(w-(pc-1)*st)/2 if w>100 else x+w/2-(max(v,1)-1)*st/2
        for q in range(v):
            b+=f'<circle cx="{x0+(q%pc)*st:.0f}" cy="{y+16+(q//pc)*15}" r="5.2" fill="{OK if ok else "#C4CBD3"}"/>'
        s=(f'+{v}번' if ok else f'{v}번'); 
        why={(1,'E'):' · Test라 뺀다'}.get((ci,k),'')
        b+=T(x+w/2,y+89,s+why,18 if ok else 14,OK if ok else (R if why else G),1 if ok or why else 0)
b+=T(380,400,'고무줄 팔찌의 r = 21 + 10 = 31번',21,OK,1)
F2=fe(S(414,b,'점 하나가 실제 구매 한 번이다. 고무줄 팔찌는 모두 184번 팔렸고, 초록 점만 센다'))
ADD='''<h4>팔린 횟수 r_i는 어디에서 세나 <span class="k kr">실제</span></h4><p>구매 목록(timestamp.txt)에서 센다. <b>한 줄이 구매 한 번</b>이다. 먼저 사용자마다 Train, Validation, Test로 나눈다.</p>'''+F1+'''<p>이 사용자에게 추천하는 날은 <b>2014년 1월 1일</b>이다. <b>고무줄 팔찌</b>를 산 기록 184번을 모두 놓고, 공개 코드의 방법으로 세면 이렇다.</p>'''+F2+'''<div class="sc"><table><tr><th class="l">두 가지를 따로 확인한다</th><th class="l">왜</th></tr><tr><td class="l"><b>칸</b>: Train이나 Validation인가</td><td class="l">Test의 정답 구매를 세지 않으려고</td></tr><tr><td class="l"><b>날짜</b>: 추천하는 날보다 앞인가</td><td class="l">미래의 구매를 세지 않으려고</td></tr></table></div><p class="g">나뉘는 날짜는 사용자마다 다르다. 그래서 Train인데도 1월 1일보다 뒤인 구매가 38번 있고, 이것도 세지 않는다.</p><div class="note"><b>그런데 논문 표 13의 점수에 맞는 횟수는 48번이다.</b> 31번에 Test 구매 15번과 당일 구매 2번을 더한 수다. 아래 표는 논문의 점수를 따라가려고 48번으로 계산한다.</div><h4>후보 5개의 trend score</h4>'''
