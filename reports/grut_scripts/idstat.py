import collections as c,glob
I={}
for l in open(glob.glob('item_generative*')[0]):
    a,b=l.rstrip('\n').split(' ',1); I[a]=b
print(len(I))
import re
T={k:[x for x in re.split(r'[|]',v) if x.strip()] for k,v in I.items()}
print(list(I.items())[:3]); print(c.Counter(len(v) for v in T.values()))
for d in range(1,6): print(d,len({tuple(v[:d]) for v in T.values()}))
ch=c.defaultdict(set)
for v in T.values():
    for d in range(len(v)): ch[tuple(v[:d])].add(v[d])
for d in range(5): x=[len(s) for k,s in ch.items() if len(k)==d]; print(d,'children max',max(x),'mean',sum(x)/len(x))
