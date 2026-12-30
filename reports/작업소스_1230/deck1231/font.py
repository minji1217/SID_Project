import re,base64,glob
D='../cbfig/node_modules/@fontsource/noto-sans-kr'
css_=''.join(open(f'{D}/{w}.css').read().replace('url(./files/',f'url(file://{D}/files/') for w in (400,700))
html=open('raw.html',encoding='utf-8').read(); used={ord(c) for c in html}; faces=[]
for blk in re.findall(r'@font-face\s*\{.*?\}',css_,flags=re.S):
    ur=re.search(r'unicode-range:\s*([^;}]+)',blk); f=re.search(r'url\(file://([^)]+\.woff2)\)',blk)
    if not f: continue
    ok=ur is None
    for t in (ur.group(1).split(',') if ur else []):
        p=t.strip()[2:].split('-'); lo=int(p[0].replace('?','0'),16); hi=int(p[-1].replace('?','F'),16); ok=ok or any(lo<=c<=hi for c in used)
    if ok:
        w=re.search(r'font-weight:\s*(\d+)',blk).group(1); d=base64.b64encode(open(f.group(1),'rb').read()).decode()
        faces.append(f"@font-face{{font-family:'Noto Sans KR';font-weight:{w};src:url(data:font/woff2;base64,{d}) format('woff2')"+(f";unicode-range:{ur.group(1)}" if ur else '')+'}')
open('랩미팅_코드북실험_1231.html','w',encoding='utf-8').write(html.replace('@@FONT@@',''.join(faces))); print(len(faces),len(''.join(faces))//1024,'KB')
