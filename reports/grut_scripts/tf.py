import re,math,collections as c
D={}
for l in open('rec_datasets/Toys/item_plain_text.txt'):
    a,b=l.rstrip('\n').split(' ',1)
    b=re.sub(r'; price:.*$','',b); b=re.sub(r'(^| )(title|categories|brand|description): ',' ',b)
    D[a]=re.findall(r'[a-z0-9]+',b.lower())
N=len(D); df=c.Counter(w for v in D.values() for w in set(v))
v=D['B007HON9QY']; tf=c.Counter(v); print(N,len(v))
r=sorted(((tf[w]*math.log(N/df[w]),w,tf[w],df[w],math.log(N/df[w])) for w in tf),reverse=True)
for x in r[:14]: print('%s tf=%d df=%d idf=%.2f score=%.2f'%(x[1],x[2],x[3],x[4],x[0]))
for w in ('building','the','lego','toys','games','bin','plate','divider','drawer','and'): print(w,tf[w],df[w],round(math.log(N/df[w]),3),round(tf[w]*math.log(N/df[w]),2))
