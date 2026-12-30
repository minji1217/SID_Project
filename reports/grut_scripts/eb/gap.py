import numpy as np
exec(open('cv.py').read().split("W=collections")[0])
r=[];m50=[]
for k,u,A,T,cl,iv,t in seqs('vb.parquet','vh.parquet'):
    if k!='row':continue
    # skip clicks at the same moment as the impression (current article)
    i=len(T)-1
    while i>=0 and t-T[i]<1:i-=1
    if i>=0:r.append((t-T[i])/86400)
    m50.append((t-T[-50:][len(T[-50:])//2])/86400)
r=np.array(r);print(len(r),[(a,round(((r>=a)&(r<b)).mean()*100,1)) for a,b in((0,.25),(.25,1),(1,3),(3,7),(7,99))]);print(np.percentile(m50,[10,33,50,67,90]))
