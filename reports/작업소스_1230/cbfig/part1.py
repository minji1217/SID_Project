# 전체 상황 (맨 앞에 들어가는 그림과 글). gen.py 의 그리기 함수를 받아 쓴다
import part2 as D2
def build(g):
    RARE,SKEW=D2.RARE(g).split('<h3>전체 문제로 봐도 흔한 후보를 너무 많이 고른다</h3>')
    T,R,AR,svg,INK,SUB,LINE,GREY,BLUE,ORG,PALE,PO=[g[k] for k in 'T R AR svg INK SUB LINE GREY BLUE ORG PALE PO'.split()]
    GRN,PG='#1c7f52','#e6f4ec'
    M='middle'
    def bx(x,y,w,h,t,ls,f='#fff',st=LINE,tc=INK,d=''):
        n=len(ls); y0=y+h/2-(n*20)/2+5
        return [R(x,y,w,h,f,st,7,1.8,d),T(x+w/2,y0,t,15.5,tc,700,M)]+[T(x+w/2,y0+21+i*20,l,13.5,INK,400,M) for i,l in enumerate(ls)]
    # 지금 어디까지
    o=[]
    for i,(tag,t,ls,f,st,d) in enumerate([
        ('끝남','코드북 실험 1, 2',['Validation, Test 모두','기준보다 높음 (모든 seed)'],PG,GRN,''),
        ('지금 돌고 있음','M4 나머지 설정',['오답 누르기, 8번 학습','오후 5시쯤 끝 (어림)'],PALE,BLUE,''),
        ('마지막','결과 정리',['M4 표의 빈칸 채우기','실험 1, 2를 함께 정리'],'#fff',SUB,'stroke-dasharray="6 4"')]):
        x=6+i*330
        o+=[T(x+134,18,tag,14,{GRN:GRN,BLUE:BLUE}.get(st,SUB),700,M)]+bx(x,28,268,96,t,ls,f,st,INK,d)
        if i: o.append(AR(x-56,76,x-6,76))
    S1=svg(130,o)
    # 문제: 드문 번호
    o=[T(6,18,'정답 기사의 c3 번호가 Train에서 정답이었던 횟수별 Top-1 (Test)',14,INK,700)]
    base,k=238,4.3
    for i,(n,v,p) in enumerate([('0번',11.5,'4.7'),('1~9번',8.9,'8.6'),('10~99번',14.3,'12.1'),('100~999번',31.9,'53.8'),('1000번 이상',41.7,'20.8')]):
        x=16+i*100; h=v*k; rare=i<3
        o+=[R(x,base-h,68,h,ORG if rare else GREY,'none',3),T(x+34,base-h-7,f'{v}%',14,INK,700,M),T(x+34,base+19,n,13,INK,400,M),T(x+34,base+37,f'전체의 {p}%',12,SUB,400,M)]
    y20=base-20*k
    o+=[f'<line x1="6" x2="510" y1="{base}" y2="{base}" stroke="{SUB}"/>',f'<line x1="6" x2="510" y1="{y20}" y2="{y20}" stroke="{INK}" stroke-width="1.5" stroke-dasharray="5 4"/>',T(8,y20-6,'찍어도 맞힐 확률 20%',12.5,INK)]
    o+=[T(745,18,'왜 드문 번호를 못 맞힐까 (해석)',14,INK,700,M)]
    o+=bx(560,34,370,54,'번호 벡터는 모두 랜덤에서 시작',['클릭을 보면서 조금씩 고쳐 감'])
    o+=[AR(650,90,650,114),AR(840,90,840,114)]
    o+=bx(560,118,178,74,'흔한 번호',['많이 나와서','제대로 배움'],'#f2f3f5',GREY)+bx(752,118,178,74,'드문 번호',['몇 번 못 봐서','랜덤 근처에 남음'],PO,ORG)
    o+=[AR(840,194,840,214,ORG)]+bx(610,218,320,54,'점수가 엉뚱하게 나옴',['그래서 정답이어도 고르지 못함'],PO,ORG)
    S2=svg(282,o)
    # 로스 vs 정보
    def row(y,nm,sub,a,b):
        r=[T(4,y+34,nm,15.5,INK,700),T(4,y+55,sub,12.5,SUB)]
        r+=bx(200,y,226,72,*a)+[AR(430,y+36,456,y+36)]+bx(460,y,170,72,'Transformer',['후보마다 점수'],'#fff',LINE)+[AR(634,y+36,660,y+36)]+bx(664,y,288,72,*b)
        return r
    S3=svg(196,row(8,'앞의 실험들','소프트 타깃, M1, M2, M4',('번호 벡터',['그대로: 랜덤에서 시작'],'#fff',LINE),('로스 (채점 방법)',['여기만 바꿈'],PO,ORG))
       +row(112,'코드북 실험','실험 1, 2',('번호 벡터',['여기를 바꿈: 내용이 담긴 벡터'],PG,GRN),('로스 (채점 방법)',['그대로'],'#fff',LINE)))
    # 결과 막대: 드문 / 흔한
    o=[]; base,k=226,5.4
    for gi,(t,s,vs) in enumerate([('정답 c3가 드문 번호 (100번 미만)','전체의 24%',[21.5,21.2,26.9]),('정답 c3가 흔한 번호 (100번 이상)','전체의 76%',[32.3,33.3,31.2])]):
        x0=40+gi*480
        o+=[T(x0+162,base+44,t,14.5,INK,700,M),T(x0+162,base+64,s,12.5,SUB,400,M),f'<line x1="{x0-10}" x2="{x0+334}" y1="{base}" y2="{base}" stroke="{SUB}"/>']
        for i,(n,v,c) in enumerate(zip(['기준','실험 1','실험 2'],vs,[GREY,BLUE,ORG])):
            x=x0+i*120; o+=[R(x,base-v*k,84,v*k,c,'none',3),T(x+42,base-v*k-8,f'{v}%',15,INK,700,M),T(x+42,base+20,n,13.5,INK,400,M)]
    S4=svg(298,o)
    # 7, 8, 9번
    def pan(x,t,D):
        cx,cy,s=x+70,232,58; P=lambda a,b:(cx+a*s,cy-b*s)
        r=[T(x+215,20,t,15.5,INK,700,M),R(x,32,430,226,'#fff',LINE),f'<line x1="{cx}" x2="{cx+320}" y1="{cy}" y2="{cy}" stroke="{LINE}"/><line x1="{cx}" x2="{cx}" y1="{cy}" y2="44" stroke="{LINE}"/>']
        a,b,c=P(2,0),P(0,3),P(1,1.5)
        r+=[f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" stroke="{GREY}" stroke-width="1.5" stroke-dasharray="4 4"/>']
        for (u,v),n in ((a,'7번 (2, 0)'),(b,'8번 (0, 3)')): r+=[f'<circle cx="{u}" cy="{v}" r="8" fill="{SUB}"/>',T(u+14,v-8 if v>200 else v+5,n,13.5,INK,700)]
        if D:
            e=P(1,2.5); r+=[f'<circle cx="{c[0]}" cy="{c[1]}" r="6" fill="#fff" stroke="{ORG}" stroke-width="2"/>',AR(c[0],c[1]-9,e[0],e[1]+13,BLUE,2.5),f'<circle cx="{e[0]}" cy="{e[1]}" r="9" fill="{ORG}"/>',T(e[0]+15,e[1]+5,'9번 (1, 2.5)',14,INK,700),T(c[0]+14,(c[1]+e[1])/2+5,'D = (0, 1)',13.5,BLUE,700),T(x+418,200,'9번만 따로 움직임',13.5,INK,400,'end')]
        else: r+=[f'<circle cx="{c[0]}" cy="{c[1]}" r="9" fill="{ORG}"/>',T(c[0]+15,c[1]+2,'9번 (1, 1.5)',14,INK,700),T(c[0]+27,c[1]+22,'W를 어떻게 바꿔도 7번과 8번의 중간',13.5)]
        return r
    S5=svg(266,pan(10,'실험 2: 코드북 × W',0)+pan(520,'실험 3: 코드북 × W + D',1))
    # 기준선
    o=[]
    for i,(n,v,c,st) in enumerate([('NAML',29.37,'#cfd4dc',''),('기준 모델 (c3 비중 1)',28.87,GREY,''),('기준 모델 (c3 비중 0.25)',30.48,BLUE,''),('코드북 실험 1 (비중 0.25)',31.27,GRN,''),('코드북 실험 2 (비중 0.25)',31.61,GRN,'')]):
        y=6+i*42; w=(v or 31.61)*19.5
        o+=[T(222,y+22,n,14,INK,700 if i>1 else 400,'end')]
        o+=[R(234,y,w,32,c,'none',3),T(234+w+10,y+22,f'{v:.2f}%',15,INK,700)] if v else [R(234,y,w,32,'#fff',GRN,3,2,'stroke-dasharray="6 4"'),T(234+w/2,y+22,'결과 전',14,GRN,700,M)]
    S6=svg(216,o)
    # c3 비중별 Validation Top-1
    px=lambda w:150+w*560; py=lambda v:232-(v-27.5)*62
    o8=[]
    for g in (28,29,30): o8+=[f'<line x1="110" x2="760" y1="{py(g):.0f}" y2="{py(g):.0f}" stroke="{LINE}"/>',T(100,py(g)+4,f'{g}%',12.5,SUB,400,'end')]
    for w,t in ((0,'c3 안 씀 (0)'),(.25,'조금만 (0.25)'),(1,'그대로 다 씀 (1)')): o8.append(T(px(w),256,t,13.5,INK,700,M))
    for n,c,v,dy in (('기준','#7b818c',(28.92,29.73,27.94),(20,20,20)),('실험 1',BLUE,(29.38,30.41,28.86),(-10,-10,18)),('실험 2',ORG,(29.42,30.16,28.92),(-26,20,-10))):
        pts=[(px(w),py(x)) for w,x in zip((0,.25,1),v)]
        o8.append('<polyline fill="none" stroke="%s" stroke-width="2.5" points="%s"/>'%(c,' '.join(f'{x:.0f},{y:.0f}' for x,y in pts)))
        o8+=[f'<circle cx="{x:.0f}" cy="{y:.0f}" r="5" fill="{c}"/>' for x,y in pts]+[T(x,y+d,f'{q:.2f}',12.5,c,700,M) for (x,y),d,q in zip(pts,dy,v)]
    for i,(n,c) in enumerate((('기준','#7b818c'),('실험 1',BLUE),('실험 2',ORG))): o8+=[f'<circle cx="{470+i*95}" cy="16" r="6" fill="{c}"/>',T(484+i*95,21,n,14,INK,700)]
    S8=svg(268,o8).replace('viewBox="0 0 960','style="min-width:560px;max-width:790px" viewBox="0 0 790')
    # M4 벌점 예시
    def gap(x,t,p,n,res,c,f):
        X=lambda v:x+20+(v+3.2)*165; y=86
        o=[R(x,8,466,176,'#fff',LINE),T(x+233,34,t,15.5,INK,700,M),f'<line x1="{x+20}" x2="{x+446}" y1="{y+30}" y2="{y+30}" stroke="{SUB}"/>',T(x+20,y+49,'점수 낮음',12.5,SUB),T(x+446,y+49,'높음',12.5,SUB,400,'end')]
        o+=[f'<circle cx="{X(p):.0f}" cy="{y+30}" r="9" fill="{GRN}"/>',T(X(p)+4,y+9,f'정답 {p:g}'.replace('-','−'),14,GRN,700),f'<circle cx="{X(n):.0f}" cy="{y+30}" r="9" fill="{ORG}"/>',T(X(n)-4,y+9,f'최고 오답 {n:g}'.replace('-','−'),14,ORG,700,'end')]
        return o+[R(x+20,y+60,426,30,f,'none',6),T(x+233,y+80,res,14,c,700,M)]
    S7=svg(192,gap(6,'간격이 0.5보다 작으면 벌점',-1.6,-1.7,'간격 0.1 → 벌점 = 0.5 − 0.1 = 0.4','#8a4a06',PO)+gap(488,'간격이 0.5보다 크면 벌점 없음',-1.0,-2.1,'간격 1.1 → 벌점 0',GRN,PG))
    W8='<td class="wt">결과 전</td>'
    m4=[('기준 (벌점 없음)',['27.93','27.50','28.39','27.94'],['29.76','29.32','30.11','29.73']),('μ 0.3, m 0.5',['27.88','26.93','28.24','27.68'],['30.02','28.79','29.97','29.59']),
        ('μ 0.3, m 1',['28.12',0,0,0],['29.94',0,0,0]),('μ 0.3, m 2',['28.27',0,0,0],['30.02',0,0,0]),('μ 0.1, m 0.5',['27.85',0,0,0],['29.73',0,0,0]),('μ 1, m 0.5',['27.67',0,0,0],['29.77',0,0,0])]
    cell=lambda vs:''.join(W8 if v==0 and i<3 else '<td>아직</td>' if v==0 else f'<td><b>{v}</b></td>' if i==3 else f'<td>{v}</td>' for i,v in enumerate(vs))
    M4T=''.join(f'<tr><th>{n}</th>{cell(a)}{cell(b)}</tr>' for n,a,b in m4)
    st=[('기준 모델','ok','출발점','뉴스 기사를 번호 3개(SID)로 나타내도 추천이 잘 되는지 보려고','c1은 카테고리, c2는 미리 정한 주제 묶음, c3는 RQ-VAE가 배운 세부 번호. Transformer가 후보 5개에 점수를 줌','Test 28.87%. 비교 모델 NAML(29.37%)보다 0.5% 낮음','왜 틀리는지 찾아봄'),
     ('왜 틀리나 진단','ok','원인 발견','기준 모델이 왜 틀리는지 알려고','후보 5개 중 <b>c3가 가장 흔한 후보</b>를 모델이 1등으로 얼마나 고르는지, 실제로 그 후보가 정답인 비율과 비교','그 후보가 실제 정답인 것은 <b>22.5%</b>인데 모델은 <b>34.8%</b>나 고름. <b>흔한 번호로 쏠림</b>. 그래서 정답 c3가 드문 문제(Test의 25.4%)는 12.0%만 맞힘','드문 번호도 배우게 해서 쏠림을 줄여 보자'),
     ('소프트 타깃','no','효과 없음','정답과 비슷한 번호도 조금 맞은 것으로 쳐 주면 더 잘 배울까 해서','정답 번호와 함께 비슷한 번호의 확률도 조금 높이는 로스를 더함','λ 0.1: 27.94 → 24.33%로 떨어짐. λ를 0.001까지 줄이면 27.87%로 기준과 같음 (Test 28.99%). <b>전체 문제에서</b> 가장 흔한 c3 후보를 고른 비율도 커짐 (<b>33.5% → 37.5%</b>, λ 0.1, seed 42)','비슷한 번호를 높인 게 문제였을까?'),
     ('M1, M2','no','효과 없음','방향을 반대로 해 보려고','M1은 정답과 먼 번호일수록 확률을 더 줌. M2는 가장 가까운 10%에는 확률을 주지 않음','23.78%, 23.84%로 소프트 타깃(23.83%)과 거의 같음 (seed 42)','이 로스를 빼고, 틀리게 고른 후보를 직접 눌러 보자'),
     ('M4','no','지금까지 효과 없음','점수가 가장 높은 오답을 직접 낮추려고','정답 점수가 최고 오답보다 m 이상 앞서지 않으면 벌점(세기 μ)을 줌','μ 0.3, m 0.5: 27.94 → 27.68%. <b>다른 설정 4개는 seed를 3개로 늘려 지금 돌리는 중</b>','로스 말고, 모델에 넣는 정보를 바꿔 보자'),
     ('코드북 실험 1, 2','ok','올랐음','드문 번호도 처음부터 내용을 알고 시작하게 하려고','랜덤 벡터 대신 기사 내용이 담긴 코드북 벡터를 씀. 1은 시작만, 2는 고정','27.94 → <b>28.86%, 28.92%</b>. Test에서도 28.87 → <b>30.13%, 30.82%</b>. 모두 seed 3개 전부 기준보다 높음. 쏠림은 실험 2에서만 크게 줄어듦 (Test 34.8 → <b>27.4%</b>)','')]
    ch={'ok':'c-ok','no':'c-no','wait':'c-w'}
    steps=''.join(f'<li><div class="sh"><span class="n">{i+1}</span><b>{t}</b><span class="chip {ch[k]}">{c}</span></div><dl><div><dt>왜</dt><dd>{a}</dd></div><div><dt>무엇을</dt><dd>{b}</dd></div><div><dt>결과</dt><dd>{r}<span class="cond">{D2.COND[i]}</span></dd></div></dl>'+(f'<p class="so">↓ 그래서: {n}</p>' if n else '')+'</li>' for i,(t,k,c,a,b,r,n) in enumerate(st))
    css=f'''.wt{{background:{PALE};color:{BLUE};font-weight:700;white-space:nowrap}}.steps{{list-style:none;padding:0;margin:8px 0}}.steps li{{break-inside:avoid}}.sh{{display:flex;flex-wrap:wrap;align-items:center;gap:9px;border:1px solid {LINE};border-bottom:0;border-radius:8px 8px 0 0;background:#f4f6fa;padding:7px 12px;font-size:1.06em}}.n{{width:1.6em;height:1.6em;border-radius:50%;background:{INK};color:#fff;display:inline-flex;align-items:center;justify-content:center;font-size:.82em;font-weight:700}}
.chip{{font-size:.8em;font-weight:700;border-radius:99px;padding:1px 10px;border:1.5px solid}}.c-ok{{color:{GRN};background:{PG}}}.c-no{{color:#5b6577;background:#fff}}.c-w{{color:{BLUE};background:{PALE};border-style:dashed}}
.steps dl{{display:grid;grid-template-columns:1fr 1.25fr 1.25fr;margin:0;border:1px solid {LINE};border-radius:0 0 8px 8px}}.steps dl>div{{padding:7px 12px;min-width:0}}.steps dl>div+div{{border-left:1px solid {LINE}}}dt{{font-size:.84em;color:{SUB};font-weight:700}}dd{{margin:1px 0 0;font-size:.94em}}.so{{margin:5px 0 9px 14px;font-weight:700;color:{BLUE}}}.key{{background:{PALE};border-radius:8px;padding:10px 14px}}.key p{{margin:2px 0}}
@media print,(min-width:761px){{.mo{{display:none}}}}@media screen and (max-width:640px){{.steps dl{{grid-template-columns:1fr}}.steps dl>div+div{{border-left:0;border-top:1px solid {LINE}}}}}'''
    body=f'''<h1>SID 실험 전체 상황과 코드북 실험</h1><p class="s">12월 30일 낮 12시 기준. 앞부분은 전체 상황, 뒷부분은 코드북 실험의 자세한 방법이에요.<span class="mo"> 그림이 잘리면 옆으로 밀어서 보세요.</span></p>
<section class="key"><p><b>1. 문제:</b> 모델이 후보 5개 중 <b>c3가 가장 흔한 1개를 너무 많이 골라요</b>(실제 정답은 22.5%인데 34.8% 고름). 그래서 정답이 드문 번호인 문제를 많이 놓쳐요.</p><p><b>2. 로스를 바꾼 실험</b>(소프트 타깃, M1, M2, M4)은 지금까지 효과가 없었어요.</p><p><b>3. 코드북 벡터를 쓴 실험</b> 1, 2는 <b>Test에서도 기준보다 높았어요</b> (30.48 → 31.27%, 31.61%).</p><p><b>4. 두 실험은 오른 곳이 달라요.</b> 실험 1은 흔한 번호, 실험 2는 드문 번호에서 올랐어요. 쏠림은 실험 2에서만 크게 줄었어요. 그래서 둘 다 결과로 정리해요.</p></section>
<section><h2>지금 어디까지 왔나</h2><div class="sv">{S1}</div></section>
{D2.COMMON}
{D2.ALL}
<section><h2>왜 이 실험들을 했나: 지금까지의 흐름</h2><p>숫자는 따로 적지 않으면 Top-1이에요. 어떤 조건에서 잰 값인지는 결과 아래에 적었어요.</p><ol class="steps">{steps}</ol></section>
<section><h2>문제: 가장 흔한 번호의 후보를 너무 많이 고른다</h2>{SKEW}<h3>그래서 정답이 드문 번호인 문제를 많이 놓친다</h3><div class="sv">{S2}</div><ul><li>정답의 c3가 드문 번호(100번 미만, 주황)이면 <b>찍는 것(20%)보다도 낮아요.</b></li><li>이런 문제가 <b>Test 122,524개 중 31,135개(25.4%)</b>예요. 4개 중 1개꼴이에요. (0번 5,735개, 1~9번 10,551개, 10~99번 14,849개)</li></ul>{RARE}</section>
{D2.SOFT}
<section><h2>M4 자세히: 점수가 가장 높은 오답을 누르기</h2><p>정답 점수가 <b>점수가 가장 높은 오답</b>보다 m 이상 앞서지 않으면 벌점을 줘요. 벌점은 원래 로스에 더해요.</p>
<p class="key"><b>로스 = 원래 로스 + μ × max(0, m − (정답 점수 − 최고 오답 점수))</b></p><div class="sv">{S7}</div><p class="s">m = 0.5일 때의 예시(설명용 점수).</p>
<ul><li><b>m (간격):</b> 정답이 오답보다 얼마나 앞서야 하는지. 0.5는 기준 모델이 맞힌 문제에서 앞선 간격의 중앙값(0.608)을 참고했어요.</li><li><b>μ (세기):</b> 벌점을 얼마나 세게 줄지.</li></ul>
{D2.M4SET}<h3>결과 (Validation Top-1, %)</h3><div class="t"><table><tr><th rowspan="2">설정</th><th colspan="4">c3 점수 비중 1</th><th colspan="4">c3 점수 비중 0.25</th></tr><tr>{'<th>seed 42</th><th>123</th><th>2026</th><th>평균</th>'*2}</tr>{M4T}</table></div>
<ul><li>seed 3개가 다 나온 <b>μ 0.3, m 0.5는 기준보다 낮아요</b> (비중 1에서 −0.26%, 비중 0.25에서 −0.14%).</li><li>나머지 4가지는 seed 42 하나뿐이라 아직 판단할 수 없어요. 기준도 seed에 따라 27.50~28.39%로 달라져요. 그래서 <b>seed 123, 2026을 하나씩 차례로 돌리고 있어요.</b></li><li>흔한 번호로 쏠리는 것도 줄지 않았어요. 흔한 c3를 가진 후보를 고른 비율이 기준 33.45%, μ 0.1은 33.84%, μ 0.3은 34.88%, μ 1은 35.64%예요(m 0.5, seed 42). 실제로 정답인 비율은 21.40%예요.</li></ul>
<p><b>왜 효과가 없었을까 (해석):</b> 원래 로스도 이미 점수가 높은 오답을 더 세게 내려서 역할이 겹쳐요. 또 벌점은 정답 점수도 함께 올리는데, Train 정답에는 흔한 번호가 많아서 흔한 번호가 더 올라간 것으로 보여요.</p></section>
<section><h2>왜 코드북인가: 바꾸는 곳이 다르다</h2><div class="sv">{S3}</div><ul><li>로스를 바꿔도 드문 번호는 <b>여전히 랜덤에서 시작하고, 배울 기회도 그대로 적어요.</b> 그래서 효과가 없었다고 봐요(해석).</li><li>코드북 벡터에는 <b>기사 내용</b>이 담겨 있어요. 드문 번호도 내용이 비슷한 흔한 번호 가까이에서 시작해요.</li><li>이미 두 논문(DECOR, MME-SID)이 같은 이유로 코드북 벡터를 썼어요. 아래에 자세히 정리했어요.</li></ul></section>
<section><h2>코드북 실험 2가지: 무엇을 보려고 하나</h2>
<div class="t"><table><tr><th></th><th>방법</th><th>보려는 효과</th><th>실제 결과 (Validation)</th></tr>
<tr><th>실험 1<br>시작만</th><td>코드북 벡터에서 시작하고, 번호마다 계속 학습</td><td>출발점만 좋아져도 오르나?</td><td><b>흔한 번호</b>가 올랐음 (32.3 → 33.3%). 드문 번호는 거의 그대로</td></tr>
<tr><th>실험 2<br>고정</th><td>코드북 벡터는 고정하고, 모든 번호가 같이 쓰는 변환 W만 학습</td><td>내용 정보를 끝까지 지키면 드문 번호가 오르나?</td><td><b>드문 번호</b>가 크게 올랐음 (21.5 → 26.9%). 흔한 번호는 조금 내려감 (32.3 → 31.2%)</td></tr></table></div>
<div class="sv">{S4}</div><p class="s">Validation Top-1, seed 3개 평균, c3 점수 비중 0.25.</p><ul><li><b>Test에서도 같은 곳이 올랐어요.</b> 드문 번호는 실험 2가 20.5 → 26.0%, 흔한 번호는 실험 1이 33.9 → 34.7%예요.</li></ul></section>
<section><h2>Test 결과: 실험 1, 2가 기준보다 높다</h2><p class="key"><b>같은 비중 0.25에서 실험 1은 0.79%, 실험 2는 1.13% 높아요. 두 실험 모두 seed 3개에서 전부 올랐어요.</b></p><div class="sv">{S6}</div><p class="s">Test Top-1, seed 3개 평균. 자세한 표는 뒷부분에 있어요.</p>
<ul><li><b>실험 2는 흔한 번호로 쏠리는 것도 절반쯤 줄였어요</b> (Validation, Test 모두). M4가 하려던 일을 코드북 고정이 해낸 거예요. 실험 1은 쏠림이 거의 그대로예요.</li></ul>
{D2.BASE}
<h3>비교 기준이 28.87%가 아니라 30.48%인 이유</h3><p>흔한 번호로 쏠리는 것은 주로 c3 점수 때문이에요. 그래서 재학습 없이 <b>c3 점수에 0.25를 곱해서</b> 더해 봤어요.</p>
<div class="t"><table><tr><th>설명용 예시</th><th>c1 + c2 점수</th><th>c3 점수</th><th>비중 1</th><th>비중 0.25</th></tr><tr><td>정답 후보 (드문 c3)</td><td>−2.0</td><td>−3.0</td><td>−5.0</td><td><b>−2.75 (1등)</b></td></tr><tr><td>오답 후보 (흔한 c3)</td><td>−2.6</td><td>−1.0</td><td><b>−3.6 (1등)</b></td><td>−2.85</td></tr></table></div>
<ul><li>기준 모델도 비중 0.25로 재면 30.48%라서, 코드북 모델은 <b>같은 비중 0.25에서 30.48%를 넘어야</b> 코드북 덕분이라고 할 수 있어요.</li><li>c3 비중을 줄이는 방법은 10월에 Validation에서 먼저 효과를 봤어요. 이번 모델은 Validation에서 0.25가 가장 높아서 <b>0.25로 고정</b>했어요. 0.25는 12월 진단 때 Test에서도 본 값이에요.</li><li>NAML에는 이런 비중 조절을 하지 않았어요. 다만 비중을 조절하지 않아도(비중 1) 실험 1은 <b>30.13%</b>, 실험 2는 <b>30.82%</b>로 NAML(29.37%)보다 높아요.</li></ul></section>
@@SW@@<section><h2>c3를 안 쓰는 것보다 조금이라도 쓰는 게 낫다</h2><p class="key"><b>세 모델 모두 c3를 아예 빼는 것보다 0.25만큼 더했을 때 더 높아요.</b> 다만 그대로 다 더하면(1) 오히려 떨어져요.</p>
<div class="sv">{S8}</div><p class="s">c3 점수 비중을 바꿨을 때의 Validation Top-1, seed 3개 평균.</p>
<ul><li><b>c3는 필요해요.</b> 비중을 0에서 0.25로 올리면 기준은 0.81%, 실험 1은 1.03%, 실험 2는 0.74% 올라요. seed 3개에서 모두 올라요.</li><li><b>Test에서도 같아요.</b> c3를 빼면 기준은 1.18%, 실험 1은 1.60%, 실험 2는 1.79% 떨어져요 (비중 0.25와 비교, seed 3개 평균. c3를 뺄 때는 c2 비중을 Validation에서 가장 높았던 0.75로 맞춤).</li><li><b>아직 온전히 쓰지는 못해요.</b> 온전히 쓸 수 있다면 비중 1이 가장 높아야 하는데, 세 모델 모두 0.25보다 낮아요. Validation에서는 c3를 아예 안 쓸 때보다도 낮고요.</li><li><b>Test에서는 코드북 모델이 달라요.</b> c3를 그대로 다 써도(1) 안 쓸 때보다 높아요: 실험 1은 29.67 → 30.13, 실험 2는 29.82 → 30.82. 기준은 29.29 → 28.87로 낮아져요. seed 3개에서 모두 같은 방향이에요.</li><li>다 썼을 때의 손해는 줄었어요. 비중 0.25에서 1로 올리면 기준은 1.79%, 실험 1은 1.55%, 실험 2는 1.24% 떨어져요. Test에서도 1.61%, 1.14%, 0.79%로 순서가 같아요.</li><li>c3를 안 쓸 때(비중 0)도 실험 1, 2가 0.5%쯤 높아요. 코드북 벡터가 <b>c1, c2 점수도 좋게</b> 만들었다는 뜻이에요.</li><li><b>왜 아직 손해일까(해석):</b> 코드북은 "이 번호가 어떤 내용인지"를 알려줄 뿐이에요. Train 정답에 흔한 번호가 많은 것은 그대로라서, 학습하면서 흔한 번호의 점수가 올라가는 일은 남아 있어요.</li></ul>
<div class="t"><table><tr><th>방법</th><th>하는 일</th><th>c3를 어떻게 다루나</th></tr><tr><th>M4</th><td>학습할 때 점수가 가장 높은 오답에 벌점</td><td>c3 벡터는 그대로, 채점 방법만 바꿈</td></tr><tr><th>비중 0.25</th><td>학습이 끝난 뒤 c3 점수를 1/4만 더함</td><td>c3를 <b>덜 믿음</b></td></tr><tr><th>코드북 벡터</th><td>번호 벡터를 내용이 담긴 벡터로 바꿈</td><td>c3 자체를 <b>더 믿을 만하게</b> 만듦</td></tr></table></div></section>
<section><h2>앞으로의 순서</h2><ol><li><b>M4 나머지 설정:</b> μ와 m을 바꾼 4가지를 seed 123, 2026으로 돌려요. 비중 0.25에서 seed 3개가 모두 기준보다 높지 않으면 M4는 그만하는 것을 추천해요.</li><li><b>결과 정리:</b> M4 표의 빈칸을 채우고, 코드북 실험 1, 2를 <b>둘 다</b> 기준과 비교해 정리해요. Test를 보고 하나만 고르지 않아요.</li></ol><p class="s">둘을 합치는 실험 3은 하지 않기로 했어요. 이유는 맨 뒤에 적었어요.</p></section>
<h1 class="pb" style="margin-top:48px;padding-top:22px;border-top:3px solid {INK}">코드북 실험 자세히 보기</h1>'''
    k=body.index('@@SW@@'); j=body.rindex('</section>',0,k); body=body[:j]+D2.SWEEP+body[j:k]+body[k+6:]
    return css+D2.CSS,body
