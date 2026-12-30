import re
from pathlib import Path
A='213'
def sid(s,dim=False):
    return '<span class="sid">'+''.join(f'<i class="{"x" if c!=A[k] else ""}">{c}</i>' for k,c in enumerate(s))+'</span>'
def cand(s,p,keep):
    return f'<div class="c {"" if keep else "off"}">{sid(s)}<em>{p}</em><b>{"유지" if keep else "탈락"}</b></div>'
def q(tag,text,ok,yes,no,why):
    return f'<div class="q"><div class="qt"><b>({tag})</b> {text}<strong class="{"ok" if ok else "no"}">{yes if ok else no}</strong></div><p>{why}</p></div>'
def step(n,cs,a,b):
    return f'<div class="card"><h3>{n}번째 자리 생성</h3><div class="cs">{"".join(cs)}</div>{q("a","정답 경로",a[0],"남음","탈락",a[1])}{q("b","복구",b[0],"가능","불가능",b[1])}</div>'
s1=step(1,[cand('1','0.50',1),cand('2','0.30',1),cand('3','0.20',0)],(1,'2가 남아 있음'),(1,'정답 경로가 남아 있음'))
s2=step(2,[cand('11','0.30',1),cand('12','0.20',1),cand('21','0.18',0)],(0,'2-1이 상위 2개에 못 듦'),(1,'1-1 → 1-1-3이면 1자리만 다름'))
s3=step(3,[cand('121','0.18',1),cand('111','0.12',1),cand('112','0.10',0),cand('113','0.05',0)],(0,'2-1-3이 없음'),(0,'둘 다 2자리 이상 다름'))
m=f'<div class="card m"><h3>매칭 분석: 정답과 비교</h3><div class="cs"><div class="r"><span>정답</span><span class="sid ans"><i>2</i><i>1</i><i>3</i></span><em></em></div><div class="r"><span>생성</span>{sid("121")}<em>3자리 다름</em></div><div class="r"><span>생성</span>{sid("111")}<em class="hi">2자리 다름 (최소)</em></div></div><div class="res">이 행의 기록: <b>2자리 다름</b><p>1자리 이내가 아니므로 부분 매칭으로도 못 찾음</p></div></div>'
ar='<div class="ar">→</div>'
rows=[('①','OXX','OOX',2),('②','OOO','OOO',0),('③','OXX','OOO',1),('④','XXX','OXX',3),('⑤','OOX','OOO',1)]
def tab(i,title,yes,no,pct):
    t=f'<div class="t"><h3>{title}</h3><table><tr><th>행</th><th>1자리</th><th>2자리</th><th>3자리</th></tr>'
    for r in rows:t+=f'<tr><td class="n">{r[0]}</td>'+''.join(f'<td class="{"" if c=="O" else "bad"}">{yes if c=="O" else no}</td>' for c in r[i])+'</tr>'
    return t+'<tr class="p"><td class="n">비율</td>'+''.join(f'<td>{p}</td>' for p in pct)+'</tr></table></div>'
t3='<div class="t"><h3>매칭: 정답과의 최소 차이</h3><table><tr><th>행</th><th>최소 차이</th><th>똑같음</th><th>1자리 이내</th></tr>'
for r in rows:
    d=r[3];t3+=f'<tr><td class="n">{r[0]}</td><td>{d}자리</td><td class="{"good" if d==0 else "z"}">{"해당" if d==0 else "–"}</td><td class="{"good" if d<=1 else "z"}">{"해당" if d<=1 else "–"}</td></tr>'
t3+='<tr class="p g"><td class="n">비율</td><td></td><td>20%</td><td>60%</td></tr></table></div>'
body=f'''<div class="top"><span class="k">정답</span> 잉크 (Tail) <span class="sid ans"><i>2</i><i>1</i><i>3</i></span><span class="rule">경로 2개 유지 · 1자리 차이까지 허용 · 설명용 예시</span><span class="lg"><i class="x">1</i> 정답과 다른 자리</span></div>
<h2>STEP 1. Test 행 하나를 끝까지 따라가기</h2>
<div class="row">{s1}{ar}{s2}{ar}{s3}{ar}{m}</div>
<h2>STEP 2. Tail이 정답인 행을 모두 모아 비율 계산 (예: 5행, ①은 위의 행)</h2>
<div class="row2">{tab(1,"(a) 정답 경로 탈락률","남음","탈락",["20%","60%","80%"])}{tab(2,"(b) 복구 불가능 비율","가능","불가능",["0%","20%","40%"])}{t3}</div>'''
css='''@font-face{font-family:N;src:url(p84.woff2);font-weight:400}@font-face{font-family:N;src:url(p87.woff2);font-weight:700}
*{box-sizing:border-box;margin:0;padding:0}body{font-family:N;color:#1a1a1a;background:#fff;width:1560px;padding:24px 28px;font-size:18px}
i,em{font-style:normal}h2{font-size:23px;color:#2f4d6b;margin:24px 0 12px}h3{font-size:19px;margin-bottom:12px}
.top{display:flex;align-items:center;gap:12px;font-size:20px;font-weight:700}.k{color:#2f4d6b}.rule{font-weight:400;color:#6b6b6b;font-size:17px;margin-left:14px}
.lg{margin-left:auto;font-size:16px;font-weight:400;color:#6b6b6b;display:flex;gap:8px;align-items:center}
.sid{display:inline-flex}.sid i,.lg i{width:30px;height:32px;display:flex;align-items:center;justify-content:center;border:1px solid #b9c3cf;margin-right:-1px;font-weight:700;background:#fff;color:#2f4d6b}
.sid i.x,.lg i.x{background:#f4dcd4;color:#b4553b}.ans i{background:#d6e0ea}
.row{display:flex;align-items:stretch}.card{flex:1;background:#f3f5f9;border-radius:12px;padding:16px;display:flex;flex-direction:column}.card.m{flex:1.12;background:#e9eef3}
.ar{width:30px;text-align:center;align-self:center;color:#7388a0;font-size:24px}
.cs{height:176px}.c{display:flex;align-items:center;height:40px;margin-bottom:3px}.c em{margin-left:auto;width:56px;text-align:right}.c b{width:60px;text-align:right;color:#2f4d6b}.c .sid{width:92px}
.off{opacity:.42}.off b{color:#6b6b6b}
.q{background:#fff;border-radius:8px;padding:10px 12px;margin-top:8px}.qt{display:flex;gap:6px}.qt strong{margin-left:auto}.ok{color:#2f4d6b}.no{color:#b4553b}.q p,.res p{font-size:15.5px;color:#6b6b6b;margin-top:4px}
.r{display:flex;align-items:center;height:44px;gap:12px}.r em{font-size:17px}.hi{color:#b4553b;font-weight:700}
.res{background:#fff;border-radius:8px;padding:14px;margin-top:8px;flex:1}.res b{color:#b4553b}
.row2{display:grid;grid-template-columns:1fr 1fr 1fr;gap:24px}table{width:100%;border-collapse:collapse;text-align:center;font-size:17px}th{background:#e9eef3;color:#2f4d6b;height:34px}td{height:33px;border-bottom:1px solid #dfe3ea}
.n{font-weight:700;color:#2f4d6b}.bad{color:#b4553b;background:#fbf1ed;font-weight:700}.z{color:#b9c3cf}.good{color:#2f4d6b;background:#e9eef3;font-weight:700}
.p td{font-weight:700;font-size:20px;height:44px;border:0;color:#b4553b}.p .n{font-size:17px;color:#1a1a1a}.g td{color:#2f4d6b}'''
Path('s110.html').write_text(f'<!doctype html><html><head><meta charset="utf-8"><style>{css}</style></head><body>{body}</body></html>')
Path('chars50.txt').write_text(''.join(sorted(set(re.sub(r'<[^>]+>','',body).replace('\n','')))))
