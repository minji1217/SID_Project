css='''<!doctype html><meta charset=utf-8><style>*{box-sizing:border-box;margin:0}body{font-family:"Noto Sans KR";color:#222;background:#fff;width:1180px;padding:26px 30px}
h1{font-size:23px;font-weight:700}h2{font-size:16px;font-weight:700;color:#2f4d6b}.g{color:#6b6b6b;font-size:13px}.r{color:#b4553b}.n{color:#2f4d6b}
.row{display:flex;align-items:center}.c{width:32px;height:28px;margin:2px;border-radius:4px;display:flex;align-items:center;justify-content:center;font-size:14px;background:#f4dcd4;color:#b4553b}
.c.o{background:#2f4d6b;color:#fff;font-weight:700}.c.t{background:#fff;border:1.5px solid #2f4d6b;color:#2f4d6b;font-weight:700}.l{width:58px;font-size:13px;color:#6b6b6b}
.w{width:92px;padding-left:14px;font-size:14px}.box{border:1px solid #d6e0ea;border-radius:10px;padding:14px 16px}</style>'''
T=[3,7,1,12,5,9]
def row(l,s,t=False,b=''):
    k=sum(a!=x for a,x in zip(s,T))
    return f'<div class=row><div class=l>{l}</div>'+''.join(f'<div class="c {"t" if t else "o" if a==x else ""}">{a}</div>' for a,x in zip(s,T))+f'<div class=w style="{b}">{"" if t else str(k)+"자리 다름"}</div></div>',k
def card(name,S,note):
    ks=[row('',s)[1] for s in S];m=min(ks);h=row('정답',T,True)[0]+'<div style="height:5px"></div>'
    first=ks.index(m)
    for i,s in enumerate(S):h+=row(f'생성 {i+1}',s,False,'color:#b4553b;font-weight:700' if m==4 and i==first else '')[0]
    return f'<div class=box style="margin-top:12px"><div class=row style="justify-content:space-between;margin-bottom:8px"><h2>{name}</h2><div style="font-size:16px;font-weight:700" class=r>→ {m}로 기록</div></div>{h}<div class=g style="margin-top:7px">{note}</div></div>'
A=card('행 A',[[3,0,8,4,2,1],[6,7,8,2,0,1],[3,7,8,4,2,1]],'가장 적게 다른 것이 4자리 → 4')
B=card('행 B',[[3,0,8,4,2,1],[6,7,8,2,0,1],[0,2,1,4,8,3]],'4자리 이하가 하나도 없어야 5')
cnt=[164,85,136,314,585,385,13];assert sum(cnt)==1682
bars=''
for i,c in enumerate(cnt):
    v=c/1682*100;H=v*8.2;x=34+i*76
    bars+=f'<rect x="{x}" y="{330-H:.1f}" width="50" height="{H:.1f}" rx="3" fill="{"#b4553b" if i>=5 else "#b9c4d0"}"/><text x="{x+25}" y="{322-H:.1f}" text-anchor="middle" font-size="15" font-weight="700" fill="#222">{v:.1f}</text><text x="{x+25}" y="352" text-anchor="middle" font-size="15" fill="#222">{i}</text>'
svg=f'<svg width="580" height="385" style="font-family:Noto Sans KR"><line x1="20" y1="330" x2="560" y2="330" stroke="#999"/>{bars}<text x="290" y="377" text-anchor="middle" font-size="13" fill="#6b6b6b">가장 비슷한 SID와 다른 자리 수</text></svg>'
assert round((15/16)**6,2)==.68 and round((15/16)**120*100,2)==.04
AR='<div style="font-size:26px;color:#8a97a5">→</div>'
def st(t,f,v,h=0):
    return f'<div class=box style="width:335px;text-align:center;{"border-color:#b4553b;background:#fbf1ee" if h else ""}"><div style="font-size:14.5px;font-weight:700">{t}</div><div class=g style="margin:3px 0">{f}</div><div style="font-size:25px;font-weight:700" class={"r" if h else "n"}>{v}</div></div>'
open('a.html','w').write(css+f'''<h1>5, 6으로 갈수록 적은 이유: 가장 비슷한 SID 하나만 기록</h1>
<div style="display:flex;gap:34px;margin-top:14px"><div style="width:440px"><h2>1. 기록하는 방법</h2><div class=g>설명용 예시 · 실제는 SID 20개</div>{A}{B}
<div class=g style="margin-top:9px"><b class=n>■</b> 정답과 같은 자리　<b style="color:#e3b3a4">■</b> 다른 자리</div></div>
<div style="flex:1"><h2>2. 그래서 나온 분포</h2><div class=g>Tail 정답 1,682행 중 비율 (%) · 모두 더하면 100%</div>{svg}
<div style="background:#f4dcd4;border-radius:8px;padding:12px 16px;font-size:15px;margin-top:8px"><b class=r>5, 6</b>은 SID 20개가 <b>모두</b> 5자리 이상 다를 때만 기록<br>→ 5는 4보다 적고, 6은 거의 없음</div>
<div class=g style="margin-top:9px;font-size:12px">Industrial · 병렬 SID 6×16 · 일반 Beam Search (B=20) · ReSID 공개 코드 결과</div></div></div>
<h2 style="margin-top:24px">3. 6이 거의 없는 이유</h2><div class=g>설명용 계산 · 자리마다 코드 16개를 무작위로 고른다고 가정</div>
<div style="display:flex;align-items:center;justify-content:space-between;margin-top:10px">{st("한 자리가 틀림","15 ÷ 16","94%")}{AR}{st("SID 1개가 6자리 모두 틀림","0.94 × 0.94 × … (6번)","68%")}{AR}{st("SID 20개가 전부 6자리 모두 틀림","0.68 × 0.68 × … (20번)","0.04%",1)}</div>
<div style="background:#e9eef3;border-radius:8px;padding:11px 16px;font-size:14.5px;margin-top:12px;line-height:1.7">SID 1개만 보면 흔하지만(68%), <b>20개가 전부</b> 그러기는 어려움<br><span class=g>실제 모델은 무작위가 아니고 SID 20개가 서로 비슷해 함께 틀리기 쉬움 → 실제 비율은 0.8%</span></div>''')
def pool(t,s,n,p,q,hi):
    bg,bd=('#fbf1ee','#b4553b') if hi else ('#f3f6f9','#2f4d6b')
    ar='<div style="font-size:24px;color:#8a97a5;width:44px;text-align:center">→</div>'
    b=lambda a,v,u,w:f'<div style="width:{w}px;text-align:center"><div class=g>{a}</div><div style="font-size:23px;font-weight:700;color:{bd}">{v}</div><div style="font-size:13px">{u}</div></div>'
    return f'<div class=row style="justify-content:space-between;padding-right:30px;background:{bg};border-left:5px solid {bd};border-radius:8px;padding:15px 36px 15px 12px;height:128px"><div style="width:215px;padding-left:6px"><div style="font-size:16px;font-weight:700;color:{bd}">{t}</div><div class=g>{s}</div></div>{ar}{b("아이템 후보 풀",n,"정답 포함 "+p,170)}{ar}{b("최종 추천 (최대 200개)",q,"정답 포함",165)}</div>'
sids=''.join(f'<div class=row style="justify-content:center">'+''.join(f'<div class=c style="background:#e9eef3;color:#2f4d6b;width:27px;height:24px;font-size:12px">{a}</div>' for a in s)+'</div>' for s in [[3,7,1,4,5,9],[3,2,1,12,8,9],[0,0,1,12,5,1]])
open('b.html','w').write(css+f'''<h1>후보 풀은 매칭에서 만들어짐</h1>
<div style="display:grid;grid-template-columns:270px 60px 1fr;margin-top:18px;row-gap:10px"><div><h2>① Beam Search</h2><div class=g>결과는 SID (아이템 아님)</div></div><div></div><div><h2>② 매칭 → 아이템 후보 풀</h2><div class=g>SID를 실제 아이템으로 바꿈 · SID가 같은 아이템이 여러 개면 모두 포함</div></div>
<div class=box style="text-align:center;display:flex;flex-direction:column;justify-content:center"><div style="font-size:17px;font-weight:700;margin-bottom:10px" class=n>생성 SID 20개</div>{sids}<div class=g>⋮</div><div style="font-size:13px;margin-top:8px">두 방식 모두 <b>같은 20개</b> 사용</div></div>
<div style="display:flex;align-items:center;justify-content:center;font-size:28px;color:#8a97a5">→</div>
<div style="display:grid;gap:12px">{pool("Exact Matching","생성 SID 20개 중 하나와<br>SID가 똑같은 아이템 전부","평균 68개","9.75%","9.75%",0)}{pool("부분 매칭","생성 SID 20개 중 하나라도<br>3자리 이내로 다른 아이템 전부<br>(위의 68개도 포함)","평균 690개","41.56%","20.39%",1)}</div></div>
<div style="background:#e9eef3;border-radius:8px;padding:13px 18px;font-size:15px;margin-top:18px;line-height:1.75"><b class=n>평균</b> = Tail 요청 1,682개마다 후보 수를 세어 평균낸 값 (전체 3,686개 중 68개는 약 2%, 690개는 약 19%)<br><b class=n>매칭 그래프가 잰 것</b> : 정답 SID와 <b>①의 생성 SID 20개</b> 사이의 거리<br><b class=n>0 막대 (9.75%)</b> = Exact 후보 풀에 정답이 있는 비율　·　<b class=n>0~3 합계 (41.56%)</b> = 부분 매칭 후보 풀에 정답이 있는 비율</div>
<div class=g style="margin-top:9px;font-size:12px">Tail 정답 1,682행 · Industrial · 병렬 SID 6×16 · 점수 보정 없음 · ReSID 공개 코드 결과 · SID 값은 설명용 예시</div>''')
