import re,sys
K='#1a1a1a';G='#6b6b6b';NAVY='#2f4d6b';BD='#c9d0d8';AR='#8a939c'
def T(x,y,s,sz=14,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=6):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def head(x2,y):return f'<path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
def ln(d):return f'<path d="{d}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
def make(name,on,note=True):
    W,H=(720,126) if note else (712,94);b=''
    bw,bh=178,36
    box=lambda x,y,n,i:R(x,y,bw,bh,NAVY if i in on else '#fff',NAVY if i in on else BD,1.2)+T(x+bw/2,y+23,n,14,700,'#fff' if i in on else G,'middle')
    b+=box(4,4,'① 사용자 벡터 qᵤ',0)+box(4,52,'② 아이템 벡터 tᵢ',1)
    my=4+bh+6  # 46 middle
    b+=ln(f'M{4+bw+2},{4+bh/2} H220 V{my}')+ln(f'M{4+bw+2},{52+bh/2} H220 V{my}')+ln(f'M220,{my} H{258-1}')+head(258,my)
    b+=R(260,my-bh/2,210,bh,NAVY if 2 in on else '#fff',NAVY if 2 in on else BD,1.2)+T(365,my-bh/2+23,'③ User-Semantic Score Φ',14,700,'#fff' if 2 in on else G,'middle')
    b+=ln(f'M{474},{my} H{510-1}')+head(510,my)
    b+=box(512,my-bh/2,'④ 점수 반영 → Beam (3.3)',3)
    if note:b+=T(4,116,'두 벡터를 따로 만든 뒤 비교 · 학습하는 건 ①의 Linear Layer 하나',13,400,G)
    open(name+'.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(p84.woff2);font-weight:400}}@font-face{{font-family:N;src:url(p87.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
    return re.sub(r'<[^>]+>','',b)
t=make('u_12',(0,1))+make('u_3',(2,),False)+make('u_4',(3,),False)
open('chars50.txt','w').write(''.join(sorted(set(t))))
