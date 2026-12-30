import re
N='#2f4d6b';K='#1a1a1a'
b='<rect width="1150" height="50" rx="8" fill="#e9eef3"/>'
b+=f'<text x="575" y="32" font-size="19" text-anchor="middle" fill="{K}"><tspan font-weight="700" fill="{N}">요청 1개</tspan> = 사용자 행동 기록 → 추천 200개 생성<tspan dx="22" fill="#6b6b6b">|</tspan><tspan dx="22" font-weight="700" fill="{N}">요청 64개</tspan>를 학습이 끝난 <tspan font-weight="700" fill="{N}">모델 7개</tspan>에 똑같이 넣고, 두 가지 실험 진행</text>'
open('s115.html','w').write(f'<!doctype html><html><head><meta charset="utf-8"><style>@font-face{{font-family:N;src:url(p84.woff2);font-weight:400}}@font-face{{font-family:N;src:url(p87.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="1150" height="50">{b}</svg></body></html>')
open('chars50.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
