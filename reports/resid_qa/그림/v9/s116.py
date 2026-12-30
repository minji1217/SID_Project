import re
N='#2f4d6b';K='#1a1a1a';S='#dfe3ea';G='#6b6b6b'
W=1000;H=58+4*62;X=(28,240,600,)
rows=[('Recall@K','정답을 맞힌 비율','상위 K개 안에 정답이 있는 Test 행 수','전체 Test 행 수'),
('NDCG@K','정답이 얼마나 위에 있는지 (1위 = 1점, 아래일수록 낮음)','행별 순위 점수의 합','전체 Test 행 수'),
('EffCov@200','정답 아이템을 얼마나 다양하게 맞혔는지','한 번이라도 맞힌 정답 아이템 종류 수','정답 아이템 종류 수'),
('ExpCov@200','전체 아이템을 얼마나 다양하게 추천했는지','한 번이라도 추천된 아이템 종류 수','전체 아이템 수')]
T=lambda x,y,s,z=18,w=400,c=K,a='start':f'<text x="{x}" y="{y}" font-size="{z}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
b=f'<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="10" fill="#fff" stroke="{S}" stroke-width="2"/><path d="M2,50 V11 a9,9 0 0 1 9,-9 H{W-11} a9,9 0 0 1 9,9 V50 z" fill="#e9eef3"/>'
for x,t in zip((24,170,900),('지표','의미','')):b+=T(x,33,t,18,700,N)
cx=808;b+=T(cx,33,'계산 (분자 / 분모)',18,700,N,'middle')
for i,(m,d,n,q) in enumerate(rows):
    y=50+i*63;b+=(f'<line x1="2" x2="{W-2}" y1="{y}" y2="{y}" stroke="{S}" stroke-width="2"/>' if i else '')
    b+=T(24,y+38,m,18,700,N)+T(170,y+38,d)+T(cx,y+25,n,16.5,400,K,'middle')+f'<line x1="{cx-134}" x2="{cx+134}" y1="{y+33}" y2="{y+33}" stroke="{N}" stroke-width="1.4"/>'+T(cx,y+53,q,16.5,400,K,'middle')
open('s116.html','w').write(f'<!doctype html><html><head><meta charset="utf-8"><style>@font-face{{font-family:N;src:url(p84.woff2);font-weight:400}}@font-face{{font-family:N;src:url(p87.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">{b}</svg></body></html>')
open('chars50.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
