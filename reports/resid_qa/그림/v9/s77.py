import re
from pathlib import Path
exec(open('s76.py').read().split("W=1030;X1=20")[0])
def save(name,b,W,H):
    b=R(0,0,W,H,'#fff')+b
    Path(name+'.html').write_text(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(x4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(x7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">{b}</svg></body></html>')
    return b
allb=''
CWD=480
# data (title removed: card draws title at Y+18, so shift up by 30)
s,e=card(2,-30,'',[('구분',84,'start'),('Industrial · Office',178,'middle'),('In-house',CWD-84-178,'middle')],
 [('데이터','Amazon Reviews','이커머스 광고 플랫폼'),('Head','Train 정답 12회 이상','클릭 80%를 차지하는 상위'),('Tail','Train 정답 1~6회','나머지 아이템')],'',RH=36)
allb+=save('p_data',s,CWD+4,e-14)
# baselines
bw=(CWD-12)/2;bh=104;b=''
for i,(g,ms,d1,d2) in enumerate([('GR','RQ-VAE · TIGER · OneRec','SID를 생성해 아이템을 검색하는','대표 GR 방법'),('Long-tail GR','CRAB · Ghost · SA²CRQ','Tail 아이템 검색 개선을','목표로 한 GR 방법')]):
    xx=2+i*(bw+12);b+=R(xx,2,bw,bh,'#fff',8)+f'<rect x="{xx}" y="2" width="{bw}" height="{bh}" rx="8" fill="none" stroke="{SEP}"/>'
    b+=T(xx+16,2+26,g,12.5,700,NAVY)+T(xx+16,2+50,ms,13.5,700,K)+T(xx+16,2+74,d1,12,400,G)+T(xx+16,2+92,d2,12,400,G)
b+=T(2,bh+26,'모두 같은 Encoder–Decoder GR backbone · SID 방식이나 Tail 장치만 다름',11.5,400,G)
allb+=save('p_base',b,CWD+4,bh+34)
# impl
s,e=card(2,-30,'',[('설정',140,'start'),('Industrial · Office',(CWD-140)/2,'middle'),('In-house',(CWD-140)/2,'middle')],
 [('parallel SID','6자리 × 16코드','8자리 × 300코드'),('Beam 폭 baseline','200','300'),('Beam 폭 ReSID','20','100'),('λ · β · r','0.5 · 0.4 · 3','0.5 · 0.4 · 3')],
 'λ 인기도 보정 · β 관심 점수 · r 허용 불일치 · 데이터셋별 튜닝 없이 같은 값',hl=(2,),RH=30)
allb+=save('p_impl',s,CWD+4,e+8)
Path('chars36.txt').write_text(''.join(sorted(set(re.sub(r'<[^>]+>','',allb)))))
