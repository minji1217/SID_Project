N='#2f4d6b';T='#b4553b'
def chip(p,s,k):
    st={'n':'background:#f3f4f6;color:#4a4a4a;border:1.5px solid #dfe3ea','s':'background:#d6e0ea;color:#2f4d6b;border:1.5px solid #2f4d6b;font-weight:700','x':'background:#fff;color:#b4553b;border:1.5px dashed #b4553b'}[k]
    return f'<div class="chip" style="{st}"><span>{p}</span><em>{s}</em></div>'
def panel(title,steps,a,b,res):
    h=f'<div class="panel"><div class="pt">{title}</div><div class="g">'
    h+='<div class="lab">남긴 경로<br><small>점수 상위 3개</small></div>'
    for keep,_ in steps:h+='<div class="c">'+''.join(chip(*k) for k in keep)+'</div>'
    h+=f'<div class="res" style="grid-row:1/5;grid-column:8">{res}</div>'
    h+='<div class="lab">탈락한 경로</div>'
    for _,d in steps:h+='<div class="c d">'+(chip(*d,'x') if d else '')+'</div>'
    for name,v in ((('(a) 정답 경로<br><small>1-2-3-4-5-6</small>'),a),(('(b) 복구 가능성<br><small>정답 또는 아이폰 경로</small>'),b)):
        h+=f'<div class="lab">{name}</div>'
        for x in v:h+=f'<div class="st" style="{"background:#e9eef3;color:"+N if x else "background:#f4dcd4;color:"+T}">{"남음" if x else "없음"}</div>'
    return h+'</div></div>'
A=[([('1','.40','s'),('5','.30','n'),('8','.20','n')],None),
([('1-3','.20','s'),('5-1','.15','n'),('8-4','.10','n')],('1-2','.04')),
([('5-1-4','.12','n'),('1-3-2','.10','s'),('8-4-7','.06','n')],None),
([('5-1-4-2','.09','n'),('1-3-2-4','.07','s'),('8-4-7-1','.04','n')],None),
([('5-1-4-2-6','.07','n'),('1-3-2-4-5','.05','s'),('8-4-7-1-2','.03','n')],None),
([('5-1-4-2-6-3','.06','n'),('1-3-2-4-5-6','.04','s'),('8-4-7-1-2-5','.02','n')],None)]
B=[([('5','.40','n'),('8','.30','n'),('1','.20','s')],None),
([('5-1','.25','n'),('8-4','.18','n'),('1-3','.08','s')],('1-2','.03')),
([('5-1-4','.20','n'),('8-4-7','.12','n'),('1-3-2','.05','s')],None),
([('5-1-4-2','.14','n'),('8-4-7-1','.08','n'),('5-1-4-9','.05','n')],('1-3-2-4','.02')),
([('5-1-4-2-6','.12','n'),('8-4-7-1-2','.06','n'),('5-1-4-9-0','.04','n')],None),
([('5-1-4-2-6-3','.10','n'),('8-4-7-1-2-5','.05','n'),('5-1-4-9-0-2','.03','n')],None)]
ra=f'<b style="color:{N}">아이폰 SID가 생성됨</b><p>정답과 2자리만 다름<br>→ 정답도 함께 꺼냄</p><div class="ok" style="background:{N}">복구 가능</div>'
rb=f'<b style="color:{T}">비슷한 SID가 없음</b><p>생성된 3개 모두<br>정답과 6자리 다름</p><div class="ok" style="background:{T}">복구 불가능</div>'
heads='<div></div>'+''.join(f'<div class="h">{i}단계</div>' for i in range(1,7))+'<div class="h">부분 매칭 (마지막에 1번)</div>'
html=f'''<meta charset=utf-8><style>
@font-face{{font-family:K;font-weight:400;src:url(p74.woff2)}}@font-face{{font-family:K;font-weight:700;src:url(p77.woff2)}}
*{{box-sizing:border-box;margin:0}}body{{font-family:K;background:#fff;width:1560px;padding:24px 28px;color:#333}}
.top{{display:flex;gap:44px;font-size:19px;margin-bottom:16px;align-items:center}}.sid{{font-weight:700;letter-spacing:1px}}
.g{{display:grid;grid-template-columns:178px repeat(6,1fr) 226px;gap:7px 9px;align-items:center}}
.h{{text-align:center;font-weight:700;font-size:17px;color:{N}}}
.panel{{border-top:2px solid #dfe3ea;padding:13px 0 16px}}.pt{{font-size:20px;font-weight:700;color:{N};margin-bottom:9px}}
.lab{{font-size:16px;font-weight:700;line-height:1.3}}small{{font-weight:400;color:#6b6b6b;font-size:14px}}
.c{{display:flex;flex-direction:column;gap:5px}}.d{{min-height:33px}}
.chip{{display:flex;justify-content:space-between;border-radius:6px;padding:4px 8px;font-size:15.5px;white-space:nowrap}}em{{font-style:normal;font-size:13.5px;opacity:.8}}
.st{{text-align:center;border-radius:6px;font-weight:700;font-size:16px;padding:7px 0}}
.res{{align-self:stretch;border:1.5px solid #dfe3ea;border-radius:10px;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center;gap:12px;font-size:17px;line-height:1.5}}
.ok{{color:#fff;font-weight:700;border-radius:7px;padding:6px 18px;font-size:18px}}.f{{font-size:14.5px;color:#6b6b6b;border-top:2px solid #dfe3ea;padding-top:10px}}
</style><div class="top"><div>정답 아이템 <span class="sid" style="color:{T}">1-2-3-4-5-6</span></div><div>아이폰 <span class="sid" style="color:{N}">1-3-2-4-5-6</span> (정답과 2자리 다름 → 생성되면 정답을 꺼낼 수 있음)</div></div>
<div class="g" style="margin-bottom:9px">{heads}</div>
{panel('요청 1: 정답 경로는 탈락했지만, 비슷한 경로가 끝까지 남음',A,[1,0,0,0,0,0],[1]*6,ra)}
{panel('요청 2: 4단계에서 비슷한 경로까지 탈락',B,[1,0,0,0,0,0],[1,1,1,0,0,0],rb)}
<div class="f">설명용 예시 (Beam 3개, 실제 논문은 20개) · 오른쪽 작은 숫자 = 경로 점수(지금까지의 확률을 곱한 값) · 파란 칸 = 정답을 꺼낼 수 있는 경로 · 주황 점선 = 그중 탈락한 경로</div>'''
open('i_beam_ex.html','w').write(html)
import re
open('chars50.txt','w').write(''.join(sorted(set(re.sub(r'<style>.*?</style>','',html,flags=re.S)))).replace('\n',''))
