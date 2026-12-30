import re
K='#1a1a1a';G='#6b6b6b';TS='#b4553b';SUB='#8ea6cf';BD='#d5d9df'
def T(x,y,s,sz,w=400,c=K):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}">{s}</text>'
def hl(pre,mid,post):return f'{pre}<tspan font-weight="700" fill="{TS}">{mid}</tspan>{post}'
opts=[('추천안','사용자와 비슷한 아이템이 있는 prefix에 가점',('인기도 보정만 하면 ','사용자와 무관한 Tail','도 함께 올라옴 → 사용자 관심으로 걸러 냄')),
('B','사용자 관심에 맞는 prefix만 살아남도록 가점',('인기도 보정은 Tail을 ','가리지 않고',' 올림 → 사용자와 관련 있는 것만 남김')),
('C','prefix 아래 아이템과 사용자의 유사도로 가점',('드물기만 한 Tail이 아니라 ','사용자와 관련 있는 Tail','을 남기기 위함'))]
W=1080;Hh=176;H=Hh*3+8;b=''
for i,(lab,head,(a,m,c)) in enumerate(opts):
    y=i*Hh
    b+=f'<rect x="1" y="{y+1}" width="{W-2}" height="{Hh-10}" rx="10" fill="#fff" stroke="{BD}"/>'
    b+=T(W-20,y+26,lab,13,700,TS if i==0 else G).replace('<text','<text text-anchor="end"')
    b+=T(22,y+46,'Proposed Method:',30,700)+T(302,y+46,'Reachability-Aware Guided Beam Search',22,700)
    b+=T(30,y+78,'3.2. User-Semantic Alignment',17,400,SUB)
    b+=T(30,y+118,head,21,700)
    b+=f'<text x="30" y="{y+146}" font-size="15" fill="{G}">{hl(a,m,c)}</text>'
open('s64.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(r4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(r7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#f4f5f7"/>{b}</svg></body></html>')
open('chars24.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
