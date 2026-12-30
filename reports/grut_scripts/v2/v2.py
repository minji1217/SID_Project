import re,sys
from html.parser import HTMLParser
R='/home/user/SID_Project/reports/'
core=open('../ed/core.py').read()
g={}
exec(core[:core.index("exec(src[src.index(")],g); F0=g['F0'].replace('<figure>','<figure class="edf">').replace('ed1','fz')
def ks(*bs):
    cs='abc'
    return f'<div class="ks n{len(bs)}">'+''.join(f'<div class="kb {cs[i]}"><b>{b[0]}</b><em>{b[1]}</em><span>{b[2]}</span></div>' for i,b in enumerate(bs))+'</div>'
def ef(x): return f'<div class="ef">{x}</div>'
CSS='''<style>.ks{display:grid;gap:12px;margin:14px 0}.n1{grid-template-columns:1fr}.n2{grid-template-columns:1fr 1fr}.n3{grid-template-columns:1fr 1fr 1fr}.kb{border-radius:10px;padding:12px;text-align:center;line-height:1.45;border:2px solid #2F4B6B;background:#DFE8F3}.kb.b{border-color:#B8503A;background:#F6DDD5}.kb.c{border-color:#B9A548;background:#FCF6CF}.kb b{display:block;font-size:19px;color:#2F4B6B}.kb.b b{color:#A8442F}.kb.c b{color:#75641a}.kb em{display:block;font-style:normal;font-weight:700;font-size:17px;margin:3px 0}.kb span{font-size:15px;color:#48525e}.ef{background:#F8EFEC;border-radius:8px;padding:9px 14px;margin:12px 0}
.mod{border:1px solid #d3dbe4;border-top:7px solid #2F4B6B;border-radius:12px;padding:16px 20px 14px;margin:34px 0}.mod.mr{border-top-color:#B8503A}.mod.my{border-top-color:#C9B65A}.mod.mk{border-top-color:#77828f}.mod>h3.m{border:0;margin:0;padding:0;font-size:23px}.mod .hd{margin-top:0;border-top:0;padding-top:0}.mq{color:#B5523B;font-weight:700;font-size:18px;margin:2px 0 10px}
details.dt{background:#F7F9FB;border:1px solid #dbe2ea;border-radius:9px;padding:0 16px;margin:12px 0}details.dt>summary{cursor:pointer;font-weight:700;color:#2F4B6B;padding:11px 0;font-size:17px}details.dt[open]{padding-bottom:12px}details.dt>summary::marker{color:#B8503A}details.dt h3,details.dt h4:first-of-type{margin-top:8px}.bt{border:1.5px solid #2F4B6B;background:#fff;color:#2F4B6B;border-radius:8px;padding:7px 14px;font:inherit;font-size:15px;font-weight:700;cursor:pointer;margin:4px 0 8px}.edf{margin:14px 0}.edf .sc{overflow-x:auto}.edf svg{width:100%;min-width:600px;height:auto;display:block}pre{background:#F3F6FA;border-radius:8px;padding:12px 14px;overflow-x:auto;font-size:14.5px;line-height:1.6;margin:8px 0}tr.go td:first-child{font-weight:700}
@media(max-width:600px){.n2,.n3{grid-template-columns:1fr}.mod{padding:14px 12px}}@media print{.bt{display:none}.edf svg{min-width:0}.ks,.ef,.kb,pre{break-inside:avoid}.n2{grid-template-columns:1fr 1fr}.n3{grid-template-columns:1fr 1fr 1fr}pre{white-space:pre-wrap}.mod{break-inside:auto}summary{break-after:avoid}}</style>'''
JS='''<script>function op(){var h=decodeURIComponent(location.hash.slice(1));if(!h)return;var e=document.getElementById(h);if(!e)return;for(var p=e;p;p=p.parentElement)if(p.tagName=='DETAILS')p.open=true;e.scrollIntoView()}addEventListener('hashchange',op);addEventListener('load',op);document.addEventListener('click',function(e){var a=e.target.closest&&e.target.closest('a[href^="#"]');if(a)setTimeout(op,0)});function al(b){var d=document.querySelectorAll('details'),o=[].some.call(d,function(x){return !x.open});d.forEach(function(x){x.open=o});b.textContent=o?'자세한 내용 모두 접기':'자세한 내용 모두 펼치기'}</script>'''
BT='<button class="bt" onclick="al(this)">자세한 내용 모두 펼치기</button>'
def wrap(s,title,end=None,label=None):
    ms=[m for m in re.finditer(r'<h([345])\b[^>]*>(.*?)</h\1>',s,re.S) if re.sub('<[^>]+>','',m[2]).strip().startswith(title)]
    assert len(ms)==1,(title,len(ms)); m=ms[0]; lv=int(m[1]); i=m.end()
    if end: j=s.index(end,i)
    else:
        pat=r'<h[1-%d]\b|</section>|<!--ED-->|<!--STOP-->'%lv
        j=i+re.search(pat,s[i:]).start()
    idm=re.search(r'\bid="([^"]+)"',s[m.start():m.start()+90].split('>')[0])
    t=label or m[2]
    return s[:m.start()]+f'<details class="dt"{" id=%r"%idm[1] if idm else ""}><summary>{t}</summary>'.replace("'",'"')+s[i:j]+'</details>'+s[j:]
def after(s,a,x):
    assert s.count(a)==1,(s.count(a),a[:60]); return s.replace(a,a+x)
class P(HTMLParser):
    V={'meta','br','img','link','line','rect','path','circle','input','hr','ellipse','polyline','polygon'}
    def __init__(s): super().__init__(); s.st=[]; s.err=[]
    def handle_starttag(s,t,a):
        if t not in s.V: s.st.append((t,s.getpos()))
    def handle_startendtag(s,t,a): pass
    def handle_endtag(s,t):
        if t in s.V: return
        if s.st and s.st[-1][0]==t: s.st.pop()
        elif t=='p' or t=='li': pass
        else:
            s.err.append((t,s.getpos(),s.st[-1:]))
            for k in range(len(s.st)-1,-1,-1):
                if s.st[k][0]==t: del s.st[k:]; break
def check(n,s,old):
    p=P();p.feed(s);q=P();q.feed(old); print(n,'err',len(p.err),'(before',len(q.err),')',p.err[:4],'left',[x[0] for x in p.st])
    ids=re.findall(r'\sid="([^"]+)"',s); print(' dup',[i for i in set(ids) if ids.count(i)>1],'broken',[h for h in re.findall(r'href="#([^"]+)"',s) if h not in ids])
# ================= 논문설명
o=s=open('GRUT_논문설명_최종.html',encoding='utf8').read()
for t in ['“텍스트-투-텍스트 생성 문제”란?','GRUT와 우리 모델의 차이','기여마다 어느 아이디어에 연결되나','inference timestamp는 언제인가','Short-term과 long-term interest는','상품이 다 다른데, 같은 종류인지','T5는 “14 days ago”','많이 산 것과 빨리 산 것','Item ID를 왜 keyword로','Cu와 Cv가 encoder의 파라미터를 공유한다는 뜻','6.5. Time interval group','6.6. 설정값과 속도','아이디어 1. SID','아이디어 2 · 3']: s=wrap(s,t)
T_={}; exec(open('trend.py').read(),T_)
i=s.index('<h4>Cu만 있으면'); j=s.index('<h3',i); body=s[i:j]
body=re.sub(r'<p class="g">Cu만으로 전혀 못 맞힌다는.*?</p>','',body,flags=re.S)
s=s[:i]+T_['HT']+'<details class="dt"><summary>하나씩 빠졌을 때를 예시로 자세히 보기</summary>'+body+'</details>'+s[j:]
s=s.replace('<p><span class=tgt4>해석</span> 세 정보가 서로 무엇을 채워 주는지 예시로 풀면 이렇다.</p>','')
# 배경
i=s.index('<aside class="code-diff" id="background-gen"'); j=s.index('</aside>',i)+8
s=s[:i]+'<details class="dt"><summary>논문의 배경부터 자세히 이해하기</summary>'+s[i:j]+'</details>'+s[j:]
# relative interval -> 표
D={}; exec(open('need.py').read(),D); NEED_=D['NEED']
i=s.index('<h4>왜 relative interval만으로는 부족한가</h4>'); k=re.search(r'<p>.*?</p>',s[i:],re.S); assert 'relative interval' in k[0]
s=s[:i]+NEED_+'<p><span class=tgt5>예시</span> 레고 경찰서를 산 다음 날에 추천할 때와 1년 뒤에 추천할 때를 구별할 수 있어야 한다.</p><div class="sc"><table><tr><th class="l">Cu에 적는 방법</th><th>다음 날 추천</th><th>1년 뒤 추천</th><th>구별</th></tr><tr><td class="l">relative interval<br>(연달아 산 두 아이템 사이)</td><td>인형 옷 → 346일 → 레고</td><td>인형 옷 → 346일 → 레고</td><td>안 됨</td></tr><tr class="hl"><td class="l">target-relative interval<br>(산 날 ~ inference timestamp)</td><td>레고 1일 전</td><td>레고 365일 전</td><td>됨</td></tr></table></div><p class="g">target-relative interval끼리 빼면 두 아이템 사이의 간격도 알 수 있다(347일 − 1일 = 346일). 반대로는 구할 수 없다.</p>'+s[i+k.end():]
# modules
mods=[('5.1.','','이 사용자는 언제 무엇을 샀나?',ks(('absolute timestamp','Dec 1, 2013','산 날짜. 연말 · 계절 같은 때를 안다'),('target-relative interval','14 days ago','추천하는 날 − 산 날. 얼마나 최근인지 안다')),'<b>빼면</b> Recall@5가 Beauty −20.8%, Toys −24.2%. 가장 크게 떨어진다.'),
('5.2.','','다른 사용자들은 이 상품 다음에 무엇을 샀나?',ks(('global item transition graph','먼저 산 것 → 나중에 산 것','모든 사용자의 Train 기록에서 미리 구해 둔다'),('time-decaying weight','5일 0.995 · 400일 0.8','두 상품을 산 간격이 짧을수록 크게 센다'),('top-k neighboring items','레고 소방차','weight의 합이 가장 큰 상품 1개를 글로 적는다')),'<b>빼면</b> Beauty −3.6%, Toys −1.8%.'),
('5.3.','y','Cu와 Cv를 함께 보고 item ID를 어떻게 만드나?',ks(('shared encoder','Cu와 Cv를 따로 읽음','같은 encoder가 글을 벡터로 바꾼다'),('ε = 0.01','Cv를 작게 만들어 합침','이 사용자의 기록을 덮지 않게 한다'),('decoder','한 토큰씩 만듦','합친 X를 보며(cross-attention) item ID를 쓴다')),'<b>ε을 쓰지 않으면</b> Beauty −8.0%, Toys −4.8%.'),
('5.4.','r','요즘 많이 팔리는 상품인가?',ks(('trend score','최근 30일에 팔린 횟수','많이 팔린 상품일수록 크다'),('final score','beam score + λ × trend score','이 점수로 순위를 다시 정한다. 재학습은 없다')),'<b>빼면</b> Beauty −1.9%, Toys −1.4%.')]
ps=[m.start() for m in re.finditer(r'<h3 class="m">',s)]; assert len(ps)==4
end=s.index('</section>',ps[-1]); ps.append(end); parts=[s[:ps[0]]]
for n,(num,c,q,k,e) in enumerate(mods):
    b=s[ps[n]:ps[n+1]]; h=b.index('</h3>')+5; assert num in b[:h]
    parts.append(f'<div class="mod m{c}">'+b[:h]+f'<p class="mq">{q}</p>'+k+ef(e)+b[h:]+'</div>')
s=''.join(parts)+s[end:]
def sec(s,id,x):
    i=s.index(f'<section id="{id}">'); j=s.index('</p>',s.index('class="q1"',i))+4
    return s[:j]+x+s[j:]
s=sec(s,'intro',ks(('지금까지','산 순서만 봤다','어제 산 것과 1년 전에 산 것이 똑같이 보인다'),('GRUT','언제 샀는지도 본다','시간을 글로 적어 넣고, trend score를 더한다')))
s=sec(s,'moti',ks(('시간의 종류가 여러 가지','12월 1일 · 14일 전','→ Cu에 둘 다 적는다'),('시간의 범위가 여러 가지','한 사용자 · 모든 사용자','→ Cu, Cv, trend score'),('item ID 생성과의 통합','섞이면 덮일 수 있다','→ 따로 읽고 ε으로 합친다')))
s=sec(s,'obs',ks(('관찰 1','간격이 길수록 다른 물건을 산다','의미 유사도 0.48 → 0.41 (Beauty)'),('관찰 2','오랜만에 온 사용자는 맞히기 어렵다','Recall@5 0.091 → 0.014 (TiSASRec)')))
s=sec(s,'exp',ks(('전체 성능','네 데이터 모두 1위','Recall@5 최대 +15.4% (Beauty)'),('가장 중요한 것','Cu','빼면 −20.8% (Beauty)'),('가장 좋은 시간 표현','target-relative + absolute','0.0740 (Beauty)')))
s=sec(s,'key',ks(('Cu','이 사용자가 언제 샀나','encoder의 입력'),('Cv','다음에 많이 산 상품은','encoder의 입력'),('trend score','요즘 많이 팔리나','beam score에 더함')))
WF={}; exec(open('wfig.py').read(),WF)
Z={}; exec(open('sym.py').read(),Z); lk=Z['lk']
i=s.index('추천 시각 t'); a=s.rindex('<div',0,i); b=s.index('</div>',i)+6
s=s[:a]+'<div class="diff-math">Δt<sub>i</sub> = '+Z['L1']+' − t<sub>i</sub>'+lk(('Δt<sub>i</sub>','며칠 전에 샀나 (14일)'),(Z['L1'],'추천하는 날 (12월 15일)'),('t<sub>i</sub>','산 날 (12월 1일)'))+'</div>'+s[b:]
def leg(s,start,x):
    i=s.index(start); j=s.index('</div>',i); return s[:j]+x+s[j:]
s=leg(s,'<b>L = −∑',lk(('ĩ<sub>t</sub>','t번째 정답 토큰'),('ĩ<sub>&lt;t</sub>','그 앞의 토큰들'),('|ĩ|','토큰 수')))
s=leg(s,'<b>s_beam(ĩ) =',lk(('ĩ','후보 item ID'),('ĩ<sub>t</sub>','t번째 토큰'),('log P','그 토큰의 확률에 log'),('Trie','실제로 있는 item ID만 만들게 하는 표'),('B','남기는 후보 수')))
def aft(s,start,end,x):
    assert start in s,start
    i=s.index(start); j=s.index(end,i)+len(end); return s[:j]+x+s[j:]
s=s.replace(Z['L1']+' − t<sub>i</sub>'+'<div class="lk">',Z['L1']+' − t<sub>i</sub><div class="lk">')
i=s.index('<div class="diff-math">Δt<sub>i</sub> = '); j=s.index('</div></div>',i)+12; s=s[:j]+Z['fx'](Z['F1'])+s[j:]
i=s.index('<b>L = −∑'); j=s.index('</div></div>',i)+12; s=s[:j]+Z['fx'](Z['F2'])+s[j:]
s=aft(s,'<b>w(Δt) = max','</p>',lk(('w','time-decaying weight. 가까울수록 크게 센다'),('Δt','두 상품을 산 간격'),('τ','줄어드는 속도 (1024)'),('c','w의 가장 작은 값 (0.8)'))+WF['W'])
s=aft(s,'같은 상품의 time-decaying weight를 더하고','</p>',lk(('p','이 상품 다음에 저 상품을 살 확률 (transition probability)')))
s=aft(s,'last L = 2개 item마다','</p>',lk(('L','최근에 산 상품 몇 개를 쓰나 (2개)'),('k','상품마다 이웃을 몇 개 적나 (1개)')))
s=aft(s,'M은 텍스트 토큰 수, d는','</div>',lk(('C','글로 적은 context (Cu, Cv)'),('H','encoder가 글을 읽고 낸 벡터들'),('P','Cu인지 Cv인지 알려 주는 값 (context-type embedding)'),('ε','Cv를 작게 줄이는 값 (0.01)'),('X','둘을 이어 붙인 것. decoder가 본다'),('M','토큰 수'),('d','벡터의 길이 (T5-small은 512)')))
s=aft(s,'decoder가 cross-attention으로 X를 보면서','</p>',lk(('cross-attention','decoder가 X에서 필요한 곳을 골라 보는 것')))
s=aft(s,'teacher forcing으로 이전 정답 토큰을','</p>',lk(('teacher forcing','학습할 때 앞 토큰으로 정답을 넣어 주는 것'),('label','맞혀야 하는 정답')))
s=aft(s,'STEP 3. final score: s_final','</h4>',lk(('s_final','최종 점수'),('s_beam','beam score. 모델이 준 점수'),('s_trend','trend score. 최근에 많이 팔린 정도'),('λ','trend score를 얼마나 더하나 (0.4)')))
s=aft(s,'→ 따로 읽고 ε으로','</div></div>',lk(('ε','Cv를 작게 줄이는 값 (0.01)')))
i=s.index('<b>s_trend(i) = log'); j=s.index('</div>',i); s=s[:i]+'<b>s_trend(i) = log( r_i / max_j r_j + 1 )</b>'+lk(('r_i','상품 i가 최근 N일 동안 팔린 횟수 (number of appearances)'),('max_j r_j','가장 많이 팔린 상품의 횟수 (maximum frequency)'),('N','며칠을 세나 (30일)'))+s[j:]
i=s.index('반대로는 구할 수 없다.'); j=s.index('</p>',i)+4; s=s[:j]+D['ABS']+s[j:]
s=s.replace('</head>',Z['CS']+'</head>',1)
# appendix
i=s.index('<section id="appendix">'); a=s[i:]
for t in ['A.%d. '%k for k in range(1,10)]:
    m=re.search(r'<aside class="code-diff" id="([^"]+)">\s*<h4>('+re.escape(t)+r'.*?)</h4>',a,re.S); j=a.index('</aside>',m.end())
    a=a[:m.start()]+f'<details class="dt" id="{m[1]}"><summary>{m[2]}</summary><div class="code-diff">'+a[m.end():j]+'</div></details>'+a[j+8:]
s=s[:i]+a
# top
k=s.index('<section id="intro">')
top='<div class="so"><b>한 줄 요약.</b> generative recommendation은 산 <b>순서</b>만 봤다. GRUT는 <b>언제 샀는지</b>를 글로 적어 넣고(Cu, Cv), 추론할 때 <b>최근에 많이 팔렸는지</b>를 점수로 더한다(trend score).</div>'+F0+BT+'<p class="g">모듈마다 색 상자가 핵심이다. ▶ 가 붙은 제목은 누르면 자세한 내용이 열린다.</p>'
s=s[:k]+top+s[k:]
s=s.replace('</head>',CSS+'</head>',1).replace('</body>',JS+'</body>',1)
i=s.index('<b>한 줄 요약.'); j=s.index('</div>',i)+6
s=s[:j]+lk(('generative recommendation','다음 상품의 item ID를 한 토큰씩 만들어 추천하는 방법'),('Cu','이 사용자가 언제 무엇을 샀나'),('Cv','다른 사용자들이 다음에 많이 산 것'),('trend score','최근에 많이 팔린 정도'),('inference timestamp','추천하는 날'))+s[j:]
Q={}; exec(open('idfig.py').read(),Q); k_='<div class="mod m"><h3 class="m">5.1.'; assert s.count(k_)==1,s.count(k_); s=s.replace(k_,Q['ID']+k_)
PF={}; exec(open('pfig.py').read(),PF); a_='<b>d</b> 벡터의 길이 (T5-small은 512)</span></div>'; assert s.count(a_)==1; s=s.replace(a_,a_+PF['P_'])
CN={}; exec(open('cnt.py').read(),CN); h_='<h4>r_i: 최근 N일 동안 팔린 횟수</h4>'; assert s.count(h_)==1; i=s.index(h_)+len(h_); j=s.index('<h4>max_j r_j',i); s=s[:i]+CN['ORIG']+s[j:]
check('논문설명',s,o); open(R+'GRUT_논문설명_최종.html','w',encoding='utf8').write(s)
# ================= 실제예시
o=e=open('GRUT_실제예시_최종.html',encoding='utf8').read()
for t in ['계층별 대표 토큰을 받는 과정','3A-3.','Cross-Attention 출력','5A-2A.','5A-3.','5A-4.','5A-5.','5-2. 충돌','그런데 세는 범위가','논문 실제 설정과 축소','참고 자료']:
    try: e=wrap(e,t)
    except AttributeError: print('x',t)
e=wrap(e,'encoder의 값이 w 하나','<p><b>[해석]</b> Cv 쪽에는')
i=e.index('<div class="km-explanation">'); j=e.index('<p>이렇게 나눈 묶음마다'); j2=e.index('</div>',j)+6
assert e[j:j2].endswith('</p></div>')
e=e[:i]+'<details class="dt"><summary>K-means로 묶는 과정을 그림으로 따라가기 (K1 ~ K6)</summary>'+e[i:j]+'</div></details>'+e[j:j2-6]+e[j2:]
K={'s0':('k',ks(('모델이 보는 기록','장난감 5개','2005년 ~ 2014년에 산 것'),('target item (정답)','고무줄 팔찌','가려 두고 맞히게 한다'))),
's1':('',ks(('target-relative interval','추천하는 날 − 산 날','2014-01-01 − 2013-11-19 = 43일'),('글로 바꾸기','1 month ago','43 ÷ 30 = 1.4 → 소수점은 버린다'))),
's2':('',ks(('absolute timestamp','Nov 19, 2013','산 날짜'),('target-relative interval','1 month ago','얼마나 최근인지'))),
's2a':('k',ks(('hierarchical k-means','비슷한 상품끼리 묶기','큰 묶음에서 작은 묶음으로 나눈다'),('TF-IDF','묶음마다 대표 토큰 1개','그 묶음에 유난히 자주 나오는 단어'),('item ID','토큰 5개','loom-bracelet-band-rainbow-step'))),
's3':('',ks(('global item transition graph','9쌍','레고 정리함 다음에 산 것'),('time-decaying weight','0일 1.000 · 133일 0.878','간격이 짧을수록 크다'),('top-k neighboring items','레고 비행기','1위 하나만 글로 적는다'))),
's3a':('y',ks(('token embedding','토큰 → 벡터','번호마다 벡터 하나를 꺼낸다'),('self-attention','주변 토큰을 보고 고친 벡터','(1, 0) → (0.80, 0.20)'))),
's4':('y',ks(('context-type embedding','P를 더함','Cu인지 Cv인지 구분한다'),('ε = 0.01','Cv에만 곱함','(0.59, 0.53) → (0.0059, 0.0053)'))),
's4a':('y',ks(('cross-attention','X에서 필요한 곳을 봄','Cu 0.53 · Cv 0.24 · Cv 0.23'),('softmax','다음 토큰의 확률','loom 0.10'))),
's5a':('y',ks(('teacher forcing','앞에는 정답 토큰을 넣음','시작 → loom → bracelet …'),('loss를 줄임','P(loom) 0.1000 → 0.1010','파라미터를 조금씩 바꾼다'))),
's5':('r',ks(('beam score','log 확률의 합','−4.00 ÷ 5 = −0.80'),('beam search','여러 후보를 함께 남김','없는 item ID는 Trie가 막는다'))),
's6':('r',ks(('number of appearances','최근 30일에 48번','고무줄 팔찌. 전체 상품 중 1위'),('trend score','log(48 ÷ 48 + 1) = 0.6931','많이 팔릴수록 크다'))),
's7':('r',ks(('final score','−0.80 + 0.5 × 0.6931 = −0.453','beam score + λ × trend score'),('순위','5위 → 1위','고무줄 팔찌 (정답)'))),
's8':('k',ks(('Recall@5','1 → 1','5위 안에 있기만 하면 같다'),('NDCG@5','0.3869 → 1','순위가 오른 것이 보인다'))),
's9':('k',ks(('2013-12-30에 추천','소피아 장난감','방금 산 것 (short-term interest)'),('2014-06-30에 추천','RC 헬기','자주 산 것 (long-term interest)'))),
's10':('k','')}
for id,(c,k) in K.items():
    t=f'<section id="{id}">'; assert e.count(t)==1,id
    i=e.index(t); j=e.index('</p></div></div>',i)+16
    e=e[:i]+f'<section id="{id}" class="mod m{c}">'+e[i+len(t):j]+k+e[j:]
data='''<section id="data" class="mod mk"><div class="hd"><span class="no">0A</span><div><h2>실제 데이터는 어떻게 생겼나 <span class="k kr">실제</span></h2><p class="q1">파일에서 모델 입력까지 어떻게 바뀌나?</p></div></div>'''+ks(('파일','상품 번호와 날짜','B003Q24GT0 · 2013-11-19'),('모델의 입력','글 3개','Cu 1개 + Cv 2개'),('정답','item ID 1개','loom-bracelet-band-rainbow-step'))+'''
<h4>0A-1. 공개 데이터 파일</h4>
<p><b>user_sequence.txt</b> 한 줄이 사용자 한 명이고, 산 순서대로 상품 번호가 있다. 날짜는 없다.</p><pre>(사용자) B0002YDPX8 B00008PW0J B000643A52 B003Q24GT0 B007HON9QY B00DMC6KAC</pre>
<p><b>timestamp.txt</b> 한 줄이 구매 한 번이다. 시간은 여기에 있다.</p><pre>(사용자)  B003Q24GT0  1384819200  2013-11-19
(사용자)  B007HON9QY  1388534400  2014-01-01
(사용자)  B00DMC6KAC  1388534400  2014-01-01</pre>
<p><b>item_plain_text.txt</b> 상품을 설명하는 글이다.</p><pre>B00DMC6KAC  title: rainbow loom; categories: toys games; ...</pre>
<p><b>item ID 파일</b> 상품 번호를 item ID로 바꾸는 표다. ▁는 앞에 띄어쓰기가 있다는 표시다.</p><pre>B00DMC6KAC  |loom|▁bracelet|▁band|▁rainbow|▁step</pre>
<h4>0A-2. 한 사용자에게서 문제가 여러 개 나온다</h4><div class="sc"><table><tr><th>용도</th><th class="l">모델이 보는 기록</th><th>정답</th></tr><tr><td>Train</td><td class="l">공구 놀이대</td><td>기린 블록</td></tr><tr><td>Train</td><td class="l">공구 놀이대, 기린 블록</td><td>촉감 공</td></tr><tr><td>Train</td><td class="l">공구 놀이대, 기린 블록, 촉감 공</td><td>소화전 물놀이 호스</td></tr><tr><td>Validation</td><td class="l">앞의 4개</td><td>레고 정리함</td></tr><tr class="hl"><td>Test</td><td class="l">앞의 5개</td><td>고무줄 팔찌</td></tr></table></div>
<h4>0A-3. 모델에 들어가는 글 (Test 문제)</h4><pre>Cu : The current date is Jan 1, 2014. What would user purchase after
     building-bin-plate-divider-drawer (Jan 1, 2014, less than an hour ago),
     water-bath-sprinkle-hydr-spray (Nov 19, 2013, 1 month ago), ... ?
Cv1: after building-bin-plate-divider-drawer, users often buy: building-creator-lons-tail-scor
Cv2: after water-bath-sprinkle-hydr-spray, users often buy: pretend-kitchen-cabinets-upscale-faucet
정답: loom-bracelet-band-rainbow-step</pre>
<p>이 글을 T5 tokenizer가 번호로 바꾸고, 번호마다 벡터를 꺼내 encoder에 넣는다. 예를 들어 정답은 14351, 15073, 1928, 21567, 1147, 1(EOS)이 된다.</p></section>'''
i=e.index('<section id="s1"'); e=e[:i]+data+e[i:]
e=after(e,'장난감 5개</a>','<a href="#data"><b>0A. 실제 데이터</b>파일 → 입력</a>')
i=e.index('<section id="s0"'); e=e[:i]+BT+'<p class="g">번호마다 색 상자가 핵심이다. ▶ 가 붙은 제목은 누르면 자세한 내용이 열린다.</p>'+e[i:]
e=e.replace('</head>',CSS+'</head>',1).replace('</body>',JS+'</body>',1)
V={}; exec(open('inf.py').read(),V)
i=e.index('<section id="s5"'); e=e[:i]+V['SEC']+e[i:]
U={}; exec(open('path.py').read(),U); i=e.index('<section id="s3a"'); e=e[:i]+U['SEC']+e[i:]; a_='<a href="#s3a">'; assert e.count(a_)==1; e=e.replace(a_,'<a href="#path"><b>3A~5 한눈에 보기</b>텍스트 → item ID</a>'+a_)
a_='<a href="#s5">'; assert e.count(a_)==1; e=e.replace(a_,'<a href="#infer"><b>5B. 추론 전체</b>Cu · Cv → 1위</a>'+a_)
def rp(x,y):
    global e
    assert e.count(x)==1,x; e=e.replace(x,y)
rp('target-relative interval, item ID, global item transition graph를 구하고 Cu와 Cv를 글로 만든다</td><td>1 · 2 · 2A · 3</td></tr>','item ID를 붙이고 global item transition graph(Cv의 표)를 만든다. 한 번만 한다</td><td>2A · 3</td></tr><tr><td class="l"><b>입력 만들기</b> (학습과 추론 모두)</td><td class="l">사용자와 추천하는 날에 맞춰 Cu와 Cv를 글로 적는다</td><td>1 · 2 · 3</td></tr>')
rp('<td>5 · 6 · 7 · 8</td>','<td>5B · 5 · 6 · 7 · 8</td>')
i=e.index('<section id="s4"'); j=e.index('</section>',i); k_=e.index('X = [',i); k_=e.rfind('<div',i,k_); assert i<k_<j; print('ctx',e[k_:k_+160]); e=e[:k_]+PF['P_']+e[k_:]
M={}; exec(open('emb.py').read(),M)
i=e.index('3A-1. 사전학습된 모델을 초기값으로 가져온다</h4>')+len('3A-1. 사전학습된 모델을 초기값으로 가져온다</h4>'); j=e.index('<h4>3A-2.',i); e=e[:i]+M['A1']+e[j:]
i=e.index('<details class="dt"><summary>3A-3.'); e=e[:i]+M['A3']+e[i:].replace('<summary>3A-3.','<summary>3A-4.',1)
C2={}; exec(open('cnt2.py').read(),C2); i=e.index('<section id="s6"'); k_='<p>논문의 실제 후보 5개다.'; assert e.count(k_)==1; i=e.index(k_,i); e=e[:i]+C2['ADD']+e[i:]
check('실제예시',e,o); open(R+'GRUT_실제예시_최종.html','w',encoding='utf8').write(e)
