exec(open('gen.py').read().split("def labeled")[0])
import re
def head_row(name,desc):
    w={'① CRAB':166,'② Ghost':176}.get(name,len(name)*23+28)
    return (T(24,56,name,36,900,NAVY,'start')
            +T(24+w,56,desc,32,700,INK,'start'))
def wrap(body,title,H=620):
    return page(1000,H,body,title)
def crab2():
    b=head_row('① CRAB','인기가 몰린 코드를 쪼개 빈도를 고르게')
    b+='<g transform="translate(90,104) scale(0.82)">'+crab().split('fill="#fff"/>',1)[1].split('</svg>')[0].replace(T(992,520,'설명용 예시',13,500,'#9ca3af','end'),'')+'</g>'
    return wrap(b,'CRAB',540)
def ghost2():
    b=head_row('② Ghost','head SID 물려주기 + 다른 길 head 낮추기')
    g=''
    g+=pill(250,14,450,64,'① head SID 물려받기',NAVY,size=28)+pill(750,14,450,64,'② 다른 길 head 낮추기',NAVY,size=28)
    g+=f'<line x1="500" x2="500" y1="20" y2="510" stroke="#d6dbe1" stroke-width="2"/>'
    def tk(x,y,s,bg,fg): return f'<rect x="{x}" y="{y}" width="64" height="62" rx="14" fill="{bg}"/>'+T(x+32,y+41,s,28,900,fg)
    X0=118;W=72
    g+=pill(62,132,92,46,'head',NAVY,size=22)
    for i,s in enumerate(['255','211','133']): g+=tk(X0+i*W,124,s,HEADBG,HEADTX)
    g+=pill(62,232,92,46,'tail',TAILSOLID,size=22)
    for i,s in enumerate(['255','211','133']): g+=tk(X0+i*W,224,s,HEADBG,HEADTX)
    for i,s in enumerate(['7','2']): g+=tk(X0+(3+i)*W,224,s,TAILBG,TAILTX)
    g+=L(f'M{X0} 300v10H{X0+3*W-8}v-10',HEADTX,3)+T(X0+(3*W-8)/2,344,'물려받음',24,900,HEADTX)
    g+=L(f'M{X0+3*W} 300v10H{X0+5*W-8}v-10',TAILSOLID,3)+T(X0+3*W+(2*W-8)/2,344,'차이만 추가',24,900,TAILTX)
    g+=f'<rect x="20" y="400" width="460" height="104" rx="22" fill="{RESBG}"/>'
    g+=T(250,446,'head와',26,900,INK)+T(250,488,'끝에서 한 번만 갈라짐',30,900,TAILTX)
    def row(y,name,sid,up,bg,fg,tag):
        r=f'<rect x="525" y="{y}" width="450" height="62" rx="16" fill="{bg}"/>'
        r+=T(548,y+41,name,26,900,fg,'start')+T(665,y+40,sid,22,700,fg,'start')
        ax=945;ay=y+31
        d=f'M{ax} {ay+14}V{ay-14}M{ax-10} {ay-4}L{ax} {ay-15}L{ax+10} {ay-4}' if up else f'M{ax} {ay-14}V{ay+14}M{ax-10} {ay+4}L{ax} {ay+15}L{ax+10} {ay+4}'
        return T(750,y-12,tag,20,700,GR)+r+L(d,fg,4.5)
    g+=row(124,'형광펜','255·211·133·7·2',True,TAILBG,TAILTX,'정답 tail')
    g+=row(236,'연필','80·12·5',False,HEADBG,HEADTX,'의미는 비슷, SID는 다른 head')
    g+=row(310,'마커','255·40·8',False,HEADBG,HEADTX,'')
    g+=f'<rect x="520" y="400" width="460" height="104" rx="22" fill="{RESBG}"/>'
    g+=T(750,446,'head 경로 확률 P에 벌점',26,900,INK)+T(750,490,'−log(1−P)',32,900,TAILTX)
    b+='<g transform="translate(90,104) scale(0.82)">'+g+'</g>'
    return wrap(b,'Ghost',540)
pages={'crab_slide':crab2(),'ghost_slide':ghost2()}
for k,v in pages.items(): open(k+'.html','w').write(v)
print(''.join(sorted(set(''.join(pages.values())))))
