import sys,polars as pl,collections,math,random,numpy as np,pickle
exec(open('cv.py').read().split("W=collections")[0])
name=dict(pl.read_parquet('a.parquet',columns=['category','category_str']).unique().iter_rows())
A0=pl.read_parquet('a.parquet',columns=['article_id','title','published_time','category_str'])
info={r[0]:r[1:] for r in A0.iter_rows()}
mode=sys.argv[1]
if mode=='cat':
    C=collections.defaultdict(collections.Counter);base=collections.Counter()
    for k,u,A,T,*_ in seqs('b.parquet','h.parquet'):
        if k=='end':
            for x,y in zip(A,A[1:]):C[cat.get(x)][cat.get(y)]+=1;base[cat.get(y)]+=1
    t=sum(base.values());print('base',[(name.get(k),round(v/t*100,1)) for k,v in base.most_common(6)])
    for k,_ in base.most_common(8):
        s=sum(C[k].values());print(name.get(k),s,[(name.get(z),round(v/s*100,1)) for z,v in C[k].most_common(4)],'self',round(C[k][k]/s*100,1))
if mode=='fair':
    W=collections.defaultdict(lambda:collections.defaultdict(float));pop=collections.Counter();seen=set()
    for k,u,A,T,*_ in seqs('b.parquet','h.parquet'):
        if k!='end':continue
        seen.update(A);pop.update(A)
        for i in range(len(A)):
            for y in A[i+1:i+21]:
                if y!=A[i]:W[A[i]][y]+=1
    r=collections.Counter()
    for k,u,A,T,cl,iv,t in seqs('vb.parquet','vh.parquet'):
        if k!='row' or not iv or cl[0] not in seen:continue
        c=[v for v in iv if v in seen and v not in cl[1:]]
        if cl[0] not in c or len(c)<2:continue
        L=[x for x in A[-20:] if x in W]
        if not L:continue
        def acc(s):
            m=max(s);w=[v for v,q in zip(c,s) if q==m];return (cl[0] in w)/len(w)
        r['n']+=1;r['rand']+=1/len(c);r['trans']+=acc([sum(W[x].get(v,0) for x in L) for v in c]);r['pop']+=acc([pop[v] for v in c])
        r['norm']+=acc([sum(W[x].get(v,0)/pop[v] for x in L) for v in c])
    print({k:(v if k=='n' else round(v/r['n']*100,2)) for k,v in r.items()})
    b=[pl.read_parquet(f,columns=['article_ids_clicked']).explode('article_ids_clicked')['article_ids_clicked'].value_counts() for f in('b.parquet','vb.parquet')]
    n1,n2=[dict(x.iter_rows()) for x in b]
    for x in sorted(n1,key=lambda z:-n1[z])[:8]:
        if x in W:
            y=max(W[x],key=lambda z:W[x][z]);print(x,info[x][0],n1[x],n2.get(x,0),'->',y,info[y][0],info[y][1],n1.get(y,0),n2.get(y,0),W[x][y])
if mode=='ex':
    out=[]
    for k,u,A,T,cl,iv,t in seqs('vb.parquet','vh.parquet'):
        if k!='row' or len(A)<50:continue
        a=A[-50:];g=[(t-x)/86400 for x in T[-50:]];y=cat.get(cl[0])
        o=[cat.get(q)==y for q,d in zip(a,g) if d>=7];n=[cat.get(q)==y for q,d in zip(a,g) if d<2]
        if len(o)>=12 and len(n)>=8 and .5<np.mean(o)<.75 and .5<np.mean(n)<.75: out.append((u,t,len(o),sum(o),len(n),sum(n),name.get(y),info[cl[0]][0],round(max(g),1),[(round(d,1),name.get(cat.get(q))) for q,d in zip(a,g)]))
        if len(out)>400:break
    random.seed(1);print(len(out));[print(z) for z in random.sample(out,min(3,len(out)))]
