import re,math,collections as c,os,sys
R='code/GRUT/rec_datasets/Toys/'
try:
    from tokenizers import Tokenizer; tk=Tokenizer.from_file('tok/tokenizer.json'); enc=lambda s:tk.encode(s,add_special_tokens=False).tokens; mode='T5'
except Exception as e: enc=lambda s:['▁'+w for w in re.findall(r'[a-z0-9]+',s)]; mode='word '+str(e)[:80]
print(mode)
I={l.split(' ',1)[0]:l.rstrip().split('|')[1:] for l in open(R+'item_generative_indexing_hierarchy_v1_c32_l5_len32768_split.txt')}
D={}
for l in open(R+'item_plain_text.txt'):
    a,b=l.rstrip('\n').split(' ',1)
    f=dict((k,'') for k in('title','brand','categories','description'))
    m=re.match(r'title: (.*?); categories: (.*?); brand: (.*?); description: (.*?)(; price:.*)?$',b)
    D[a]=enc(' '.join(m.groups()[:4]) if m else b)
N=len(D);df=c.Counter(w for v in D.values() for w in set(v));idf={w:math.log(N/n) for w,n in df.items()}
def vec(ks,norm):
    S=c.Counter()
    for k in ks:
        t=c.Counter(D[k]); v={w:n*idf[w] for w,n in t.items()}
        z=math.sqrt(sum(x*x for x in v.values())) or 1 if norm else 1
        for w,x in v.items(): S[w]+=x/z/len(ks)
    return S
ok=lambda w:len(w.strip('▁'))>1
import json
for norm in(0,1):
    hit=[0]*5;top3=0;n=0
    par=c.defaultdict(list)
    for k,v in I.items(): par[v[0]].append(k)
    for w,ks in par.items():
        r=[x for x,_ in vec(ks,norm).most_common(30) if ok(x)]
        n+=1; hit[0]+=r[0]==w; top3+=w in r[:3]
    print('norm',norm,'level1 top1',hit[0],'top3',top3,'of',n)
    for ks,nm in ((par['▁building'],'L1'),([k for k in I if I[k][:2]==['▁building','bin']],'L2'),(['B007HON9QY'],'item')):
        S=vec(ks,norm); print(nm,len(ks),[(w,round(x,3)) for w,x in S.most_common(12)])
t=c.Counter(D['B007HON9QY']);print(len(D['B007HON9QY']))
for w in ('▁building','bin','plate','divider','▁drawer','▁toys','▁the','▁le','go','▁tray'): print(w,t[w],df[w],round(idf.get(w,0),3),round(t[w]*idf.get(w,0),2))
print(' '.join(D['B007HON9QY'])[:900])
print('#####')
k='B00DMC6KAC';v=I[k];t=c.Counter(D[k]);print(len(D[k]),' '.join(D[k]))
for w in v+['▁toys','▁the','▁games','▁and']: print(w,t[w],df[w],round(idf[w],3),round(t[w]*idf[w],2))
for d in (1,2,3):
    ks=[x for x in I if I[x][:d]==v[:d]]; S=vec(ks,0); print(d,len(ks),[(w,round(x,2)) for w,x in S.most_common(9) ])
ks=[x for x in I if I[x][:2]==v[:2]]
for x in ks[:4]: print(I[x])
