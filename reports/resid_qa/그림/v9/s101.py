import re
N='#2f4d6b';T='#b4553b'
def sq(k):return ''.join(f'<i style="background:{T if i<k else "#d6e0ea"}"></i>' for i in range(10))
def panel(t,q,find,hit,verdict,col,k,pct,word):
    b=''.join(f'<div class="p {"on" if hit==p else ""}">{p}</div>' for p in ['5-1-4-2','1-3-2-4','8-4-7-1'])
    f=''.join(f'<div class="f">{x}<small>{y}</small></div>' for x,y in find)
    return f'''<div class="panel"><h2>{t}</h2><div class="q">{q}</div>
<div class="row"><div><h4>찾는 경로</h4>{f}</div><div class="ar">→</div><div><h4>Beam에 남은 경로</h4>{b}</div><div class="ar">→</div><div class="v" style="background:{col}">{verdict}</div></div>
<div class="all"><h4>이렇게 Tail 요청을 모두 확인하면 (4단계)</h4><div class="sqs">{sq(k)}</div><div class="n"><b>{pct}</b> {word}</div></div></div>'''
html=f'''<meta charset=utf-8><style>
@font-face{{font-family:K;font-weight:400;src:url(p74.woff2)}}@font-face{{font-family:K;font-weight:700;src:url(p77.woff2)}}
*{{box-sizing:border-box;margin:0}}body{{font-family:K;background:#fff;width:1560px;padding:26px 30px;color:#333}}
.top{{font-size:21px;margin-bottom:18px}}.top b{{letter-spacing:1px}}
.w{{display:grid;grid-template-columns:1fr 1fr;gap:24px}}.panel{{border:2px solid #dfe3ea;border-radius:12px;padding:20px 24px}}
h2{{font-size:24px;color:{N}}}.q{{font-size:20px;margin:6px 0 18px}}h4{{font-size:16px;color:#6b6b6b;font-weight:400;margin-bottom:8px}}
.row{{display:grid;grid-template-columns:190px 30px 170px 30px 1fr;gap:10px;align-items:center;min-height:180px}}
.ar{{font-size:26px;color:#7388a0;text-align:center}}
.f,.p{{font-size:20px;border-radius:7px;padding:7px 12px;margin-bottom:7px;border:1.5px solid #dfe3ea;background:#f3f4f6}}
.f{{background:#fff;border:2px solid {N};color:{N};font-weight:700}}.f small{{font-weight:400;font-size:15px;color:#6b6b6b;margin-left:8px}}
.on{{background:#d6e0ea;border:2px solid {N};color:{N};font-weight:700}}
.v{{color:#fff;font-weight:700;font-size:20px;border-radius:9px;text-align:center;padding:16px 6px;line-height:1.4}}
.all{{border-top:2px solid #dfe3ea;margin-top:18px;padding-top:16px}}.sqs{{display:flex;gap:9px}}i{{width:44px;height:44px;border-radius:7px}}
.n{{font-size:20px;margin-top:12px}}.n b{{font-size:30px;color:{T}}}.ft{{font-size:15px;color:#6b6b6b;margin-top:14px}}
</style><div class="top">4번째 자리까지 생성한 순간 &nbsp;·&nbsp; 정답 <b style="color:{T}">1-2-3-4</b>-5-6 &nbsp;·&nbsp; 정답과 2자리만 다른 아이폰 <b style="color:{N}">1-3-2-4</b>-5-6</div><div class="w">
{panel('(a) 정답 경로 탈락률','정답으로 가는 경로가 남아 있나?',[('1-2-3-4','정답')],None,'없음<br>→ 탈락',T,8,'84.1%','가 정답 경로를 잃음 (10개 중 약 8개)')}
{panel('(b) 부분 매칭으로도 복구 불가능한 비율','정답이나 비슷한 아이템으로 가는 경로가 남아 있나?',[('1-2-3-4','정답'),('1-3-2-4','아이폰')],'1-3-2-4','있음<br>→ 복구 가능',N,5,'50.4%','는 비슷한 경로조차 없음 (10개 중 약 5개)')}
</div><div class="ft">위쪽 SID와 경로는 설명용 예시 (Beam 3개만 표시, 실제 20개) · 비슷한 아이템 = 정답과 3자리 이내로 다른 아이템 · 84.1%, 50.4%는 논문 Fig. 4의 Tail 값 (Industrial)</div>'''
open('i_two.html','w').write(html)
open('chars50.txt','w').write(''.join(sorted(set(re.sub(r'<style>.*?</style>','',html,flags=re.S)))).replace('\n',''))
