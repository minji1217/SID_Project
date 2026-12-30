import re
R='/home/user/SID_Project/reports/'
h=open(R+'GRUT_인코더디코더_그림설명.html',encoding='utf8').read()
b=h[h.index('<h2>0.'):h.index('</main>')]
b=re.sub(r'<h2>(\d)\. (.*?)</h2><p class="q">(.*?)</p>',lambda m:f'<h5>그림 {int(m[1])+1}. {m[2]}</h5>',b)
b=b.replace('그림 8. ','')
b=b.replace('<figure><div class="sc">','<figure class="edf"><div class="sc">').replace('class="g"','class="g"')
box='<style>.ed h5{font-size:18px;color:#2F4B6B;margin:30px 0 6px;break-after:avoid}.edf{margin:14px 0;break-inside:avoid}.edf .sc{overflow-x:auto}.edf svg{width:100%;min-width:600px;height:auto;display:block}.edf figcaption{text-align:center;color:#5d6875;font-size:15px;margin-top:6px}@media print{.edf svg{min-width:0}}</style><div class="ed" id="encoder-decoder"><h4>그림으로 보는 encoder와 decoder</h4><p><span class=tgt5>예시</span> 레고 경찰서를 14일 전에 산 사용자에게 레고 소방차를 추천한다. 벡터와 확률은 지어낸 값이고, ε = 0.01과 계산 순서는 실제와 같다. 상품 하나를 토큰 하나처럼 그렸지만, 실제로는 토큰 여러 개다.</p>'+b+'</div>'
f=R+'GRUT_논문설명_최종.html'; d=open(f,encoding='utf8').read()
if 'id="encoder-decoder"' in d: d=re.sub(r'<!--ED-->.*?<!--/ED-->','',d,flags=re.S)
m=[x for x in re.finditer(r'<h4>Item ID를 왜 keyword로 만드나',d)]; assert len(m)==1
i=m[0].start(); d=d[:i]+'<!--ED-->'+box+'<!--/ED-->'+d[i:]
open(f,'w',encoding='utf8').write(d)
f=R+'GRUT_실제예시_최종.html'; e=open(f,encoding='utf8').read()
if '#encoder-decoder' not in e:
    k='<h4>3A-1.'; assert e.count(k)==1
    e=e.replace(k,'<div class="note">encoder와 decoder가 처음이라면 <a href="GRUT_논문설명_최종.html#encoder-decoder">논문설명 5.3절의 그림</a>을 먼저 보면 쉽다.</div>'+k); open(f,'w',encoding='utf8').write(e)
for x in (d,e):
    ids=re.findall(r'\sid="([^"]+)"',x); print([i for i in set(ids) if ids.count(i)>1],[u for u in re.findall(r'url\(#([^)]+)\)',x) if u not in ids][:3])
