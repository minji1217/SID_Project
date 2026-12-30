K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';AR='#8a939c'
def _T(x,y,s,sz=13,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def _R(x,y,w,h,f,st='none',sw=1,rx=6):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def _Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.4"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.4"/>'
MODS=[('① 사용자 벡터 qᵤ','이력 → GR Encoder → Pooling → Linear'),('② 상품 벡터 tᵢ','텍스트 임베딩 → PCA'),('③ prefix 관련성 Φᵤ(p)','prefix 아래 상품과 유사도 모음'),('④ 가점 → Beam','β · (Φ(p‖v) − Φ(p))')]
def strip(y,hl):
    s=_R(22,y,1236,82,'#fff',BD,1,10)
    s+=_T(40,y+24,'User-Semantic Alignment 전체 과정',14,700,NAVY)+_T(1240,y+24,'학습하는 건 ①의 Linear Layer 하나 · 나머지는 계산',12,400,G,'end')
    x=40;w=286
    for i,(t,d) in enumerate(MODS):
        h=i in hl
        s+=_R(x,y+36,w-24 if i<3 else w-24,38,TBG if h else '#fff',TS if h else BD,1.4 if h else 1.1,6)
        s+=_T(x+12,y+52,t,13,700,TS if h else K)+_T(x+12,y+68,d,11,400,G)
        if i<3:s+=_Rt(x+w-22,x+w-2,y+55)
        x+=w+20
    return s
