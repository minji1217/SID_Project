import re
NAVY='#2f4d6b';HEADBG='#d5e0eb';HEADTX='#26425f';TAILBG='#f3ddd4';TAILTX='#a24a32';TS='#a9553f'
NODE='#eceef1';INK='#1f2a37';GR='#6b7280';LN='#6b7280';SEP='#d9dde2'
def T(x,y,s,sz=16,w=400,c=INK,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def box(x,y,w,h,f,st=''):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{f}" {st}/>'
def arr(x1,y1,x2,y2,c=LN):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="1.6" marker-end="url(#a)"/>'
W,H=1000,610;b=''
defs=f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="{LN}"/></marker></defs>'
def vec(cx,cy,lab,sub):return box(cx-45,cy-24,90,48,NODE)+T(cx,cy+6,lab,18,700,INK)+T(cx,cy+46,sub,13,400,GR)
def cb(cx,cy,lab):return box(cx-50,cy-24,100,48,'#ffffff',f'stroke="{NAVY}" stroke-width="1.5"')+T(cx,cy+6,lab,16,700,NAVY)
def code(cx,cy,lab):return box(cx-26,cy-18,52,36,HEADBG)+T(cx,cy+6,lab,16,700,HEADTX)
# ---- (a) serial
b+=T(30,36,'(a) 순차 SID',19,700,INK,'start')+T(160,36,'일반 RQ-VAE (TIGER 등)',14,400,GR,'start')
y=110;xs=[85,250,415,580,745,910]
b+=vec(xs[0],y,'z','상품 벡터')
b+=cb(xs[1],y,'코드북 1')+vec(xs[2],y,'r1','잔차 = z − 코드1')
b+=cb(xs[3],y,'코드북 2')+vec(xs[4],y,'r2','잔차 = r1 − 코드2')+cb(xs[5],y,'코드북 3')
for i in range(5):
    x1=xs[i]+(45 if i%2==0 else 50);x2=xs[i+1]-(50 if i%2==0 else 45)
    b+=arr(x1+4,y,x2-4,y)
for k,i in enumerate([1,3,5]):
    b+=arr(xs[i],y+26,xs[i],y+70)+code(xs[i],y+92,f'c{k+1}')
b+=T(30,y+150,'→ 앞자리 코드를 뺀 잔차가 다음 자리의 입력: 자리끼리 이어져 있음 (종속)',15,700,INK,'start')
b+=f'<line x1="30" y1="{y+178}" x2="970" y2="{y+178}" stroke="{SEP}" stroke-width="1"/>'
# ---- (b) parallel
y0=356
b+=T(30,y0-24,'(b) 병렬 SID',19,700,INK,'start')+T(160,y0-24,'ReSID가 채택',14,400,GR,'start')
bx,bw=150,800;seg=bw/3
b+=T(bx-24,y0+8,'z',18,700,INK,'end')+T(bx-24,y0+28,'상품 벡터',13,400,GR,'end')
for i in range(3):
    x=bx+i*seg;cx=x+seg/2
    b+=box(x+2,y0-14,seg-4,40,NODE)+T(cx,y0+11,f'조각 {i+1}',15,700,INK)
    b+=arr(cx,y0+28,cx,y0+56)+cb(cx,y0+82,f'코드북 {i+1}')+arr(cx,y0+108,cx,y0+138)+code(cx,y0+160,f'c{i+1}')
b+=T(30,y0+222,'→ 벡터를 조각으로 나눠 조각마다 따로 코드를 붙임: 자리끼리 서로 영향 없음 (독립)',15,700,INK,'start')
b+=T(970,H-10,'예시: 3자리 SID',12,400,'#9ca3af','end')
open('struct.html','w').write(f'''<html><head><style>@font-face{{font-family:N;font-weight:400;src:url(r.woff2)}}@font-face{{font-family:N;font-weight:700;src:url(b.woff2)}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">{defs}<rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>''')
open('chars.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
