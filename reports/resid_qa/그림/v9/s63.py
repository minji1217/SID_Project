import re
K='#1a1a1a';G='#6b6b6b';NAVY='#2f4d6b';BD='#c9d0d8';AR='#8a939c'
def T(x,y,s,sz=14,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=6):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.4"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
W,H=860,84;b=''
names=['① 사용자 벡터 qᵤ','② 아이템 벡터 tᵢ','③ prefix 관련성 Φ','④ 가점 → Beam']
x=4;w=178
for i,n in enumerate(names):
    on=i>=2
    b+=R(x,4,w,38,NAVY if on else '#fff',NAVY if on else BD,1.2)+T(x+w/2,28,n,14,700,'#fff' if on else G,'middle')
    if i<3:b+=Rt(x+w+8,x+w+36,23)
    x+=w+44
b+=T(4,72,'학습하는 건 ①의 Linear Layer 하나 · ②~④는 계산만',13,400,G)
open('s63.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(q4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(q7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
open('chars23.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
