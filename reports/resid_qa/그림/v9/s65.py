import re
K='#1a1a1a';G='#6b6b6b';NAVY='#2f4d6b';BD='#c9d0d8';AR='#8a939c';TS='#b4553b';SUB='#8ea6cf'
def T(x,y,s,sz=14,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=6):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.4"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
def make(name,on):
    W,H=1280,250;b=''
    b+=T(22,52,'Proposed Method:',34,700)+T(338,52,'Reachability-Aware Guided Beam Search',26,700)
    b+=T(30,86,'3.2. User-Semantic Alignment',19,400,SUB)
    b+=T(30,130,'사용자 관심사와 관련성이 높은 prefix에 가점 부여',21,700)
    b+=f'<text x="30" y="158" font-size="15.5" fill="{G}">인기도 보정만으로는 <tspan font-weight="700" fill="{TS}">사용자와 관련 없는 Tail 경로</tspan>도 살아남을 수 있음</text>'
    y=192;bh=38
    items=[('① 사용자 벡터 qᵤ',170),('+',0),('② 아이템 벡터 tᵢ',170),('→',0),('③ prefix 관련성 Φ',178),('→',0),('④ Beam 점수 보정',170)]
    x=30;i=0
    for t,w in items:
        if w==0:
            if t=='+':b+=T(x+14,y+bh/2+7,'+',22,700,AR,'middle');x+=28
            else:b+=Rt(x+8,x+38,y+bh/2);x+=46
            continue
        o=i in on
        b+=R(x,y,w,bh,NAVY if o else '#fff',NAVY if o else BD,1.2)+T(x+w/2,y+24,t,14,700,'#fff' if o else G,'middle')
        x+=w;i+=1
    open(name+'.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(p4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(p7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
    return re.sub(r'<[^>]+>','',b)
t=make('s65',(0,1))+make('s66',(2,3))
open('chars26.txt','w').write(''.join(sorted(set(t))))
