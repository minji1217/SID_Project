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
print('=====')
# 단계별: 부모 토큰 제외, 그룹 내에서 고른 실제 토큰의 순위
def rank(ks,tok,used,norm): 
    r=[x for x,_ in vec(ks,norm).most_common() if x not in used and ok(x)]
    return r.index(tok)+1 if tok in r else None
for k in ('B007HON9QY',)+tuple(x for x,v in I.items() if [t.strip('▁') for t in v[:5]]==['loom','bracelet','band','rainbow','step']):
    v=I[k];print(k,v)
    for d in range(1,len(v)+1):
        ks=[x for x in I if I[x][:d]==v[:d]]
        print(d,v[d-1],len(ks),'rank',[rank(ks,v[d-1],v[:d-1],n) for n in(0,1)],'item rank',rank([k],v[d-1],v[:d-1],0))
for d in range(1,6):
    g=c.defaultdict(list)
    for x,v in I.items(): g[tuple(v[:d])].append(x)
    import random; random.seed(0); q=random.sample(list(g),min(300,len(g)))
    rr=[rank(g[z],z[-1],z[:-1],1) for z in q]
    print(d,len(g),'top1',sum(r==1 for r in rr)/len(q),'top5',sum((r or 99)<=5 for r in rr)/len(q))
