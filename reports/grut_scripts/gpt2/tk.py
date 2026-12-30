import sys; sys.path.insert(0,'tk022')
from tokenizers import Tokenizer
import collections
t=Tokenizer.from_file('tok/tokenizer.json')
c=collections.Counter();ok=0;ex={};n=0;bad=[]
for l in open(sys.argv[1],encoding='utf8'):
    k,v=l.rstrip('\n').split(' ',1); n+=1
    parts=[p for p in v.split('|') if p!='']
    e=t.encode(v); ids=[i for i in e.ids if i not in(1820,9175)]
    c[(len(parts),len(ids))]+=1
    if 'tough' in v and 'camera' in v or 'loom' in v and 'step' in v and 'rainbow' in v: print(k,v,e.tokens,ids,t.encode(v).ids)
    if len(parts)+1!=len(ids): bad.append((v,e.tokens))
print(n,c,bad[:5])
