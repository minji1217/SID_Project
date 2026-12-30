import re
NAVY='#2f4d6b';HEADBG='#d5e0eb';HEADTX='#26425f';NODE='#eceef1';INK='#1f2a37';GR='#6b7280';LN='#6b7280';SEP='#d9dde2'
def T(x,y,s,sz=14,w=400,c=INK,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def box(x,y,w,h,f,st=''):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{f}" {st}/>'
def arr(x1,y1,x2,y2):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{LN}" stroke-width="1.4" marker-end="url(#a)"/>'
def vec(cx,cy,lab,w=46):return box(cx-w/2,cy-17,w,34,NODE)+T(cx,cy+5,lab,14,700,INK)
def cb(cx,cy,lab):return box(cx-33,cy-17,66,34,'#fff',f'stroke="{NAVY}" stroke-width="1.3"')+T(cx,cy+5,lab,12,700,NAVY)
def code(cx,cy,lab):return box(cx-20,cy-13,40,26,HEADBG)+T(cx,cy+5,lab,13,700,HEADTX)
W,H=1000,220;b=''
defs=f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L10,5L0,10z" fill="{LN}"/></marker></defs>'
# serial
b+=T(20,28,'(a) 순차 SID',16,700,INK,'start')+T(124,28,'일반 RQ-VAE',12,400,GR,'start')
y=90;xs=[40,121,202,283,364,445];kinds=['v','c','v','c','v','c'];labs=['z','코드북1','r1','코드북2','r2','코드북3']
for x,k,l in zip(xs,kinds,labs):b+=vec(x,y,l) if k=='v' else cb(x,y,l)
for i in range(5):
    x1=xs[i]+(23 if kinds[i]=='v' else 33);x2=xs[i+1]-(23 if kinds[i+1]=='v' else 33)
    b+=arr(x1+3,y,x2-3,y)
b+=T(202,y+32,'잔차',11,400,GR)+T(364,y+32,'잔차',11,400,GR)+T(40,y+32,'상품 벡터',11,400,GR)
for k,i in enumerate([1,3,5]):b+=arr(xs[i],y+18,xs[i],y+50)+code(xs[i],y+66,f'c{k+1}')
b+=T(20,y+108,'앞자리 코드를 뺀 잔차가 다음 자리 입력 → 자리끼리 종속',13,700,INK,'start')
b+=f'<line x1="500" y1="16" x2="500" y2="{H-14}" stroke="{SEP}" stroke-width="1"/>'
# parallel
ox=520
b+=T(ox,28,'(b) 병렬 SID',16,700,INK,'start')+T(ox+104,28,'ReSID가 채택',12,400,GR,'start')
bx,bw=ox+50,410;seg=bw/3
b+=T(bx-10,y-28,'z',14,700,INK,'end')
for i in range(3):
    x=bx+i*seg;cx=x+seg/2
    b+=box(x+1.5,y-44,seg-3,28,NODE)+T(cx,y-25,f'조각 {i+1}',12,700,INK)
    b+=arr(cx,y-15,cx,y-3)+cb(cx,y+14,f'코드북{i+1}')+arr(cx,y+32,cx,y+50)+code(cx,y+66,f'c{i+1}')
b+=T(ox,y+108,'벡터를 조각으로 나눠 자리마다 따로 양자화 → 자리끼리 독립',13,700,INK,'start')
b+=T(W-14,H-8,'예시: 3자리 SID',10,400,'#9ca3af','end')
open('struct_s.html','w').write(f'''<html><head><style>@font-face{{font-family:N;font-weight:400;src:url(r2.woff2)}}@font-face{{font-family:N;font-weight:700;src:url(b2.woff2)}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">{defs}<rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>''')
open('chars2.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
