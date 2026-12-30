NAVY='#2f4d6b';HEADBG='#d5e0eb';TAILBG='#f3ddd4';TAILTX='#a24a32';TS='#a9553f';INK='#1f2a37';GRAY='#6b7280';GRID='#e5e7eb'
def T(x,y,s,sz=18,w=800,c=INK,a='middle'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,rx=0):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}"/>'
X0,W=200,700;sc=W/100
b=''
b+=T(30,52,'생성은 틀려도, 거의 맞은 SID는 많이 남아 있음',30,900,INK,'start')
b+=T(30,86,'beam이 남긴 SID 중 정답과 같거나 가까운 SID가 있는 비율 · 병렬 SID 6×16, beam 20, Industrial',17,700,GRAY,'start')
# grid
for v in [0,25,50,75,100]:
    x=X0+v*sc;b+=f'<line x1="{x}" y1="130" x2="{x}" y2="390" stroke="{GRID}" stroke-width="2"/>'+T(x,418,f'{v}%',16,700,GRAY)
rows=[('head',41.32,18.45,NAVY,HEADBG,NAVY),('tail',9.75,31.81,TS,TAILBG,TAILTX)]
for i,(nm,ex,add,solid,pale,tx) in enumerate(rows):
    y=160+i*120;h=70
    b+=f'<rect x="40" y="{y+15}" width="120" height="40" rx="20" fill="{solid}"/>'+T(100,y+43,nm,22,900,'#fff')
    w1=ex*sc;w2=add*sc
    b+=f'<path d="M{X0},{y} h{w1-1} v{h} h-{w1-1} z" fill="{solid}"/>'
    b+=f'<path d="M{X0+w1+1},{y} h{w2-5} a4,4 0 0 1 4,4 v{h-8} a4,4 0 0 1 -4,4 h-{w2-5} z" fill="{pale}"/>'
    b+=T(X0+w1/2,y+44,f'{ex:.2f}',20,900,'#fff') if w1>60 else T(X0+w1/2,y+44,f'{ex:.2f}',18,900,'#fff')
    b+=T(X0+w1+w2/2,y+44,f'+{add:.2f}',20,900,tx)
    b+=T(X0+w1+w2+14,y+44,f'{ex+add:.2f}%',22,900,tx,'start')
# legend
ly=455
b+=R(200,ly-16,22,22,NAVY,4)+R(226,ly-16,22,22,TS,4)+T(258,ly+2,'정확히 일치 (exact)',18,800,INK,'start')
b+=R(470,ly-16,22,22,HEADBG,4)+R(496,ly-16,22,22,TAILBG,4)+T(528,ly+2,'3자리 이내 추가 (부분 매칭으로 회수 가능)',18,800,INK,'start')
# takeaway
b+=R(30,495,940,90,TAILBG,16)
b+=T(500,532,'tail: 정확히 맞힌 경우는 드물지만 (9.75%)',22,800,INK)
b+=T(500,568,'거의 맞은 경우까지 보면 4배 이상 (41.56%)',24,900,TAILTX)
b+=T(970,612,'출처: ReSID Fig. 1(b)',14,700,GRAY,'end')
open('fig1b.html','w').write(f'''<html><head><style>@font-face{{font-family:N;src:url(g.woff2)}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="1000" height="625" viewBox="0 0 1000 625"><rect width="1000" height="625" fill="#fff"/>{b}</svg></body></html>''')
import re;print(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
