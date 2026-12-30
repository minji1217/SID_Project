import re
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';AR='#8a939c';ROW='#f5f6f8'
def T(x,y,s,sz=12,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=4):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def L(x1,y1,x2,y2,c=AR,sw=1.3):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{sw}"/>'
W,H=1000,560;b=''
cols=['v=0','v=1','v=2','v=3','…','v=15']
def grid(x,y,title,sub,rowlabels,vals,hl=None,rw=88,cw=70,rh=26,note=''):
    s=T(x,y,title,15,700,NAVY)+T(x,y+20,sub,12,400,G)
    y0=y+34
    # header
    s+=R(x,y0,rw,rh,'#fff')+T(x+8,y0+17,'앞자리 ↓  다음 →',10.5,700,G)
    for j,c in enumerate(cols):
        s+=R(x+rw+j*cw,y0,cw-2,rh,LB,'none',1,4)+T(x+rw+j*cw+cw/2-1,y0+17,c,11.5,700,NAVY,'middle')
    for i,(lab,row) in enumerate(zip(rowlabels,vals)):
        yy=y0+(i+1)*(rh+2)
        h=(i==hl)
        s+=R(x,yy,rw-4,rh,TBG if h else ROW,TS if h else 'none',1.2,4)+T(x+8,yy+17,lab,12,700,TS if h else K)
        for j,v in enumerate(row):
            s+=R(x+rw+j*cw,yy,cw-2,rh,TBG if h else '#fff',BD if not h else TS,1,4)+T(x+rw+j*cw+cw/2-1,yy+17,v,11.5,700 if h else 400,TS if h else K,'middle')
    return s,y0+(len(rowlabels)+1)*(rh+2)
# table 1
b+=T(16,26,'π 표 모양: 가로 = 다음 코드 16칸 (고정) · 세로 = 이미 정한 앞자리 (표마다 늘어남) · 숫자는 설명용',13.5,700)
s,yb=grid(16,64,'표 1 · c1 고를 때','세로 1줄 (앞자리 없음 = 시작)',['시작'],[['0.31','0.12','0.02','0.08','…','0.04']],hl=0)
b+=s
b+=T(560,112,'→ c1을 고를 때는 항상 이 1줄을 씀',12.5,700,TS)
b+=T(560,132,'16칸 = 다음 코드 0~15 각각의 π',12,400,G)
# table 3
labs=['0-0','0-1','⋮','2-1','⋮','15-15']
vals=[['0.20','0.05','0.11','0.02','…','0.06'],['0.07','0.33','0.04','0.09','…','0.01'],['⋮','⋮','⋮','⋮','','⋮'],['0.17','0.013','0.54','0.12','…','0.013'],['⋮','⋮','⋮','⋮','','⋮'],['0.03','0.12','0.08','0.25','…','0.02']]
s,yb3=grid(16,196,'표 3 · c3 고를 때','세로 최대 16 × 16 = 256줄 (c1 c2 조합마다 1줄, 실제 있는 조합만)',labs,vals,hl=3)
b+=s
# lookup callout
ry=196+34+4*28+13
b+=L(540,ry,566,ry)+f'<path d="M560,{ry-5} L567,{ry} L560,{ry+5}" fill="none" stroke="{AR}" stroke-width="1.3"/>'
b+=R(574,ry-46,410,96,'#fff',TS,1.2,8)
b+=T(590,ry-22,'지금까지 만든 prefix가 "2-1"이면',12.5,700,K)
b+=T(590,ry,'표 3에서 "2-1" 줄을 찾아 16칸을 꺼냄',12.5,400,K)
b+=T(590,ry+22,'→ 다음 코드 16개 후보의 logit에서 각각 0.5·log π를 뺌',12.5,700,TS)
b+=T(590,ry+40,'예: v=2는 π 0.54(흔함) → 조금만 오름 (+0.31)',11.5,400,G)
# summary strip
b+=R(16,yb3+14,968,62,ROW,'none',1,6)
b+=T(28,yb3+38,'표는 자리마다 1개 → 총 6개 (c1 ~ c6)   세로 줄 수: 1 → 16 → 256 → 4,096 → … (최대, 실제는 상품 수 이하)',12.5,700,K)
b+=T(28,yb3+60,'뒤쪽 표일수록 한 줄 아래 상품이 적음 → 횟수가 작아 π가 거의 균등(+1 스무딩) → 보정 효과가 작음',12,400,G)
H=yb3+90
open('s50.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(m4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(m7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
open('chars10.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
