import sys
exec(open('cvg.py').read().split("W=collections")[0]);import statistics as st
def tm(u,s):
    o=collections.Counter();T=[]
    for i in s:
        o[i]+=1;T.append(ts.get((u,i) if o[i]==1 else (u,f'{i}||{o[i]-1}'),ts.get((u,i))))
    return T
r=[]
for l in open(p+'user_sequence.txt'):
    u,*s=l.split();T=tm(u,s);r.append(T[-1]-min(T[:-1][-20:]))
r.sort();print(d,'test: oldest of last20, days: 10/50/90%',[round(r[int(len(r)*q)]) for q in(.1,.5,.9)])
