exec(open('cvg.py').read().split("r=collections.Counter()\nfor s in S")[0])
for nm,e in(('val',-2),('test',-1)):
    r=collections.Counter()
    for s in S:
        y=s[e];h=s[:e];r['seen']+=y in pop;r['nbr']+=h[-1] in top;L=h[-2:]
        r['top1']+=y in {top[x][0] for x in L if x in top};r['top5']+=y in {z for x in L for z in top.get(x,[])}
    print(d,nm,{k:round(v/len(S)*100,2) for k,v in r.items()},'miss',miss)
