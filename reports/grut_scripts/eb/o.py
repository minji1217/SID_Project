import numpy as np
exec(open('cv.py').read().split("W=collections")[0])
for n,a,b in(('train','b.parquet','h.parquet'),('week2','vb.parquet','vh.parquet')):
    o=[];f=[];l=[]
    for k,u,A,T,cl,iv,t in seqs(a,b):
        if k=='row' and A:o.append((t-T[-50:][0])/86400);f.append((t-T[0])/86400);l.append(len(A))
    print(n,'oldest of last50',np.percentile(o,[10,25,50,75,90,100]).round(1),'full',np.percentile(f,[10,50,90,100]).round(1),'len',np.percentile(l,[10,50,90]),'>=50',np.mean(np.array(l)>=50).round(3))
    print(n,[round(x,1) for x in np.percentile(o,range(10,100,10))],(np.array(o)<14).mean())
