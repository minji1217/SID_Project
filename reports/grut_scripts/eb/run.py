import polars as pl,numpy as np,collections
a=pl.read_parquet('a.parquet',columns=['article_id','category']);cat=dict(a.iter_rows())
e=pl.read_parquet('e.parquet');ev=dict(e.select('article_id','event_id').iter_rows());sz=collections.Counter(ev.values())
ed=np.array([6,24,72,168,336])*3600
for nm,bf,hf in(('train','b.parquet','h.parquet'),('val','vb.parquet','vh.parquet')):
    b=pl.read_parquet(bf,columns=['user_id','impression_time','impression_id','article_id','article_ids_clicked']).sort('user_id','impression_time','impression_id')
    h={u:([int(x) for x in i],[y.timestamp() for y in t]) for u,i,t in pl.read_parquet(hf,columns=['user_id','article_id_fixed','impression_time_fixed']).iter_rows()}
    n=np.zeros(6);s=np.zeros(6);ln=np.zeros(6);ls=np.zeros(6);n2=np.zeros(6);s2=np.zeros(6);cu=None;last=[];rows=0
    lag=[]
    for u,t,_,c,cl in b.iter_rows():
        if u!=cu: cu=u;A,T=map(list,h.get(u,([],[])))
        t=t.timestamp()
        if c is not None and (not A or A[-1]!=c): A.append(c);T.append(t)
        cl=list(dict.fromkeys(x for x in cl if x is not None))
        if not cl: continue
        g=t-np.array(T[-50:]);k=np.searchsorted(ed,g,side='right');hc=np.array([cat.get(x,-1) for x in A[-50:]]);m=hc==cat.get(cl[0],-2)
        rows+=1;n+=np.bincount(k,minlength=6);s+=np.bincount(k,weights=m,minlength=6)
        if len(k): ln[k[-1]]+=1;ls[k[-1]]+=m[-1];lag.append(g[-1]/3600)
        ce=ev.get(cl[0])
        if nm=='train' and ce is not None and sz[ce]>1:
            m2=np.array([ev.get(x)==ce for x in A[-50:]]);n2+=np.bincount(k,minlength=6);s2+=np.bincount(k,weights=m2,minlength=6)
        for x in cl:A.append(x);T.append(t)
    np.set_printoptions(suppress=True,precision=2)
    print(nm,rows,'\nshare%',n/n.sum()*100,'\nsamecat%',s/n*100,'\nlast share%',ln/ln.sum()*100,'last samecat',ls/ln*100,'median last h',np.median(lag))
    if nm=='train':print('same event%',s2/n2*100)
