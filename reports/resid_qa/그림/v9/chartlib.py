K='#1a1a1a';G='#6b6b6b';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';LN='#e9eef3';SEP='#dfe3ea';GRID='#eceef2';LG='#b9c3cf'
def T(x,y,s,sz=14,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,rx=0):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}"/>'
def L(x1,y1,x2,y2,c=GRID,w=1,d=''):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"{d}/>'
def card(x,y,w,h):return R(x,y,w,h,'#fff',10)+f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="none" stroke="{SEP}"/>'
def page(name,b,W,H,font):
    import re
    from pathlib import Path
    b=R(0,0,W,H,'#fff')+b
    Path(name+'.html').write_text(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url({font}4.woff2);font-weight:400}}@font-face{{font-family:N;src:url({font}7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">{b}</svg></body></html>')
    return ''.join(sorted(set(re.sub(r'<[^>]+>','',b))))
