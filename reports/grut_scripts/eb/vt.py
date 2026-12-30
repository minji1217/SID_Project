import sys
exec(open('cv.py').read().split("W=collections")[0])
mode=sys.argv[1]
ti=sorted(x.timestamp() for x in pl.read_parquet('vb.parquet',columns=['impression_time'])['impression_time']);cut=ti[len(ti)//2]
import datetime
W=collections.defaultdict(lambda:collections.defaultdict(float));seen=set()
def add(A,T,lo=None,hi=None):
    for j in range(len(A)):
        if (lo and T[j]<lo) or (hi and T[j]>=hi):continue
        seen.add(A[j])
        for i in range(max(0,j-20),j):
            if A[i]!=A[j]:W[A[i]][A[j]]+=max(math.exp(-(T[j]-T[i])/(128*86400)),.8)
for k,u,A,T,*_ in seqs('b.parquet','h.parquet'):
    if k=='end':add(A,T)
if mode=='tv':
    for k,u,A,T,*_ in seqs('vb.parquet','vh.parquet'):
        if k=='end':add(A,T,lo=ti[0],hi=cut)
top={x:sorted(d,key=lambda y:-d[y])[:5] for x,d in W.items()}
R={'val':collections.Counter(),'test':collections.Counter()}
for k,u,A,T,cl,iv,t in seqs('vb.parquet','vh.parquet'):
    if k!='row':continue
    r=R['val' if t<cut else 'test'];r['n']+=1;y=cl[0];L=A[-2:]
    r['seen']+=y in seen;r['nbr']+=bool(A) and A[-1] in top
    r['top1']+=y in {top[x][0] for x in L if x in top};r['top5']+=y in {z for x in L for z in top.get(x,[])}
print(mode,datetime.datetime.utcfromtimestamp(cut),{s:{k:(v if k=='n' else round(v/r['n']*100,2)) for k,v in r.items()} for s,r in R.items()})
