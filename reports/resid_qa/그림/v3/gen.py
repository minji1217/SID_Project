NAVY='#2f4d6b';HEADBG='#d5e0eb';TAILBG='#f3ddd4';TAILTX='#a24a32';TS='#a9553f';INK='#1f2a37';GRAY='#6b7280';NODE='#dde1e7'
def T(x,y,s,sz=18,w=700,c=INK,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,rx=12,st=''):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" {st}/>'
def A(x1,y1,x2,y2,c=NAVY,sw=3):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{sw}" marker-end="url(#ar{c[1:]})"/>'
defs=''.join(f'<marker id="ar{c[1:]}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L10,5L0,10z" fill="{c}"/></marker>' for c in [NAVY,TS])
b=''
# section titles
b+=R(20,16,460,52,NAVY,26)+T(250,50,'순차 SID (RQ-VAE)',24,900,'#fff')
b+=R(520,16,460,52,NAVY,26)+T(750,50,'병렬 SID',24,900,'#fff')
b+=f'<line x1="500" y1="20" x2="500" y2="560" stroke="#cbd5e1" stroke-width="2"/>'
# sequential: x -> c1 -> r1 -> c2 -> r2 -> c3 vertical chain
ys=[110,230,350]
b+=R(40,ys[0]-24,110,48,NODE)+T(95,ys[0]+7,'벡터 x',20,800)
for i,y in enumerate(ys):
    b+=R(210,y-26,110,52,HEADBG)+T(265,y+8,f'코드 {i+1}',20,800,NAVY)
    drift=['어긋남 1','1+1 = 2','1+1+1 = 3'][i]
    b+=R(350,y-22,120,44,TAILBG if i else '#fff',10)+T(410,y+7,drift,17,800,TAILTX)
b+=A(150,ys[0],206,ys[0])
for i in range(2):
    y0,y1=ys[i],ys[i+1]
    b+=f'<path d="M265,{y0+26} L265,{y0+60} L95,{y0+60} L95,{y1-24}" fill="none" stroke="{TS}" stroke-width="3"/>'
    b+=R(40,y1-24,110,48,NODE)+T(95,y1+7,f'잔차 r{i+1}',20,800)
    b+=T(180,y0+82,'남은 차이 넘김',14,700,TAILTX)
    b+=A(150,y1,206,y1)
b+=R(40,440,420,96,TAILBG,16)+T(250,480,'앞 코드의 어긋남이 잔차에 남아',20,800,INK)+T(250,514,'뒷자리로 계속 더해짐',22,900,TAILTX)
# parallel
b+=R(560,86,380,48,NODE)+T(750,117,'벡터 x → 조각 1 | 조각 2 | 조각 3',19,800)
for i,y in enumerate(ys[0:3]):
    yy=y+60
    b+=R(560,yy-24,110,48,NODE)+T(615,yy+7,f'조각 {i+1}',20,800)
    b+=A(670,yy,726,yy)
    b+=R(730,yy-26,110,52,HEADBG)+T(785,yy+8,f'코드 {i+1}',20,800,NAVY)
    b+=R(850,yy-22,110,44,'#fff',10)+T(905,yy+7,'어긋남 1',17,800,TAILTX)
b+=T(980,552,'자리마다 어긋남 1 가정 (설명용 예시)',13,700,GRAY,'end')+R(540,440,420,96,HEADBG,16)+T(750,480,'조각마다 따로 코드를 붙여',20,800,INK)+T(750,514,'자기 자리 어긋남만, 안 쌓임',22,900,NAVY)
open('seq_par.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(f.woff2)}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="1000" height="560" viewBox="0 0 1000 560"><defs>{defs}</defs><rect width="1000" height="560" fill="#fff"/>{b}</svg></body></html>''')
import re;print(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
