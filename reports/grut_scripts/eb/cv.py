import polars as pl,numpy as np,collections,math,random
random.seed(0)
a=pl.read_parquet('a.parquet',columns=['article_id','category']);cat=dict(a.iter_rows())
def seqs(bf,hf):
    b=pl.read_parquet(bf,columns=['user_id','impression_time','impression_id','article_id','article_ids_clicked','article_ids_inview']).sort('user_id','impression_time','impression_id')
    h={u:([int(x) for x in i],[y.timestamp() for y in t]) for u,i,t in pl.read_parquet(hf,columns=['user_id','article_id_fixed','impression_time_fixed']).iter_rows()}
    cu=None
    for u,t,_,c,cl,iv in b.iter_rows():
        if u!=cu:
            if cu is not None: yield 'end',cu,A,T,None,None,None
            cu=u;A,T=map(list,h.get(u,([],[])))
        t=t.timestamp()
        if c is not None and (not A or A[-1]!=c):A.append(c);T.append(t)
        cl=list(dict.fromkeys(x for x in cl if x is not None))
        if cl: yield 'row',u,A,T,cl,iv,t
        for x in cl:A.append(x);T.append(t)
    yield 'end',cu,A,T,None,None,None
W=collections.defaultdict(lambda:collections.defaultdict(float));WC=collections.defaultdict(collections.Counter);seen=set()
tau=128*86400;c=.8
for k,u,A,T,*_ in seqs('b.parquet','h.parquet'):
    if k!='end':continue
    seen.update(A)
    for i in range(len(A)):
        for j in range(i+1,min(len(A),i+21)):   # next 20 clicks
            if A[i]!=A[j]:
                W[A[i]][A[j]]+=max(math.exp(-(T[j]-T[i])/tau),c)
        if i+1<len(A): WC[cat.get(A[i])][cat.get(A[i+1])]+=1
top={x:sorted(d,key=lambda y:-d[y])[:5] for x,d in W.items()}
r=collections.Counter()
for k,u,A,T,cl,iv,t in seqs('vb.parquet','vh.parquet'):
    if k!='row' or len(A)<2 or not iv:continue
    y=cl[0];r['n']+=1;r['click_seen_train']+=y in seen
    L=A[-2:];r['last_has_nbr']+=A[-1] in top;r['any2_nbr']+=any(x in top for x in L)
    N1={z for x in L for z in top.get(x,[])[:1]};N5={z for x in L for z in top.get(x,[])}
    r['hit_top1']+=y in N1;r['hit_top5']+=y in N5;r['top1_in_candidates']+=bool(N1&set(iv))
    sc=[sum(W[x].get(v,0) for x in A[-5:] if x in W) for v in iv]
    m=max(sc);r['cand_any_score']+=m>0
    if m>0:
        w=[v for v,s in zip(iv,sc) if s==m];r['cov_acc']+=(y in w)/len(w);r['cov_rand']+=1/len(iv)
n=r['n'];print(n,{k:round(v/n*100,2) for k,v in r.items() if k!='n'},'acc when scored',r['cov_acc']/r['cand_any_score'],'rand',r['cov_rand']/r['cand_any_score'])
tot=sum(sum(d.values()) for d in WC.values());print('category: top1 next = self?',[(k,d.most_common(2),sum(d.values())) for k,d in sorted(WC.items(),key=lambda z:-sum(z[1].values()))[:8]])
