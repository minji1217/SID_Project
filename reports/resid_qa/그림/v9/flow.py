import re,sys
from pathlib import Path
K='#1a1a1a';G='#6b6b6b';NAVY='#2f4d6b';BD='#c9d0d8';AR='#8a939c'
def T(x,y,s,sz=14,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=6):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.4"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
allchars=''
for name,on in [('flow_12',{0,1}),('flow_3',{2}),('flow_4',{3}),('flow_34',{2,3}),('flow_none',set())]:
    b='';y=8;bh=34;x=8;i=0
    for t,w in [('① 사용자 벡터 qᵤ',160),('+',0),('② 아이템 벡터 tᵢ',160),('→',0),('③ prefix 관련성 Φ',170),('→',0),('④ Beam 점수 보정',160)]:
        if w==0:
            if t=='+':b+=T(x+13,y+bh/2+7,'+',20,700,AR,'middle');x+=26
            else:b+=Rt(x+6,x+34,y+bh/2);x+=40
            continue
        o=i in on
        b+=R(x,y,w,bh,NAVY if o else '#fff',NAVY if o else BD,1.2)+T(x+w/2,y+22,t,13.5,700,'#fff' if o else G,'middle');x+=w;i+=1
    W=x+8;H=50
    Path(name+'.html').write_text(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(n7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
