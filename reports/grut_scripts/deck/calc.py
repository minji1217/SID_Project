import sys,math,json
from datetime import date,timedelta
from collections import defaultdict,Counter
D=sys.argv[1]; TAU=1024;C=.8
T={l.split(' ',1)[0]:l.split(' ',1)[1].split(';')[0].replace('title: ','') for l in open(D+'/item_plain_text.txt')}
L={l.split(' ',1)[0]:l.split(' ',1)[1].strip() for l in open(D+'/item_generative_indexing_hierarchy_v1_c32_l5_len32768_split.txt')}
t={}
for l in list(open(D+'/timestamp.txt'))[1:]:
    a=l.rstrip().split('\t'); t[a[0],a[1]]=date.fromisoformat(a[3][:10])
S={a[0]:a[1:] for a in (l.split() for l in open(D+'/user_sequence.txt'))}
print('users',len(S),'items',len(T),'inter',sum(map(len,S.values())))
G=defaultdict(lambda:defaultdict(list)); np_=0
for u,it in S.items():
    tr=it[:-2]
    for i in range(len(tr)):
        for j in range(i+1,len(tr)):
            d=(t[u,tr[j]]-t[u,tr[i]]).days; G[tr[i]][tr[j]].append(d); np_+=1
print('pairs',np_,'src',len(G),'edges',sum(len(v) for v in G.values()))
w=lambda d:max(math.exp(-d/TAU),C)
U='A2V65NBADV4HY4'; h=S[U][:-1]
for s in h[-2:][::-1]:
    v=G.get(s,{}); tot=sum(w(d) for x in v.values() for d in x)
    r=sorted(v.items(),key=lambda x:-sum(map(w,x[1])))
    print('SRC',s,T[s][:60],'n tgt',len(r),'pairs',sum(map(len,v.values())),'tot %.4f'%tot)
    for k,x in r[:8]: print('   ',k,T[k][:70],L[k],x,'%.4f'%sum(map(w,x)),'%.4f'%(sum(map(w,x))/tot))
    allp=[(t[u,s],u) for u,i in S.items() if s in i[:-2]]; print('  users with s in train',len(allp))
now=t[U,S[U][-1]]
for N in (30,):
    for name,cut in(('train+valid',-1),('all',None)):
        c=Counter()
        for u,it in S.items():
            for i in (it[:cut] if cut else it):
                if now-timedelta(days=N)<t[u,i]<=now-timedelta(days=1): c[i]+=1   # daily_cumsum[end]-cumsum[start]
        m=max(c.values()); print(name,'N',N,'sum',sum(c.values()),'max',m)
        for k,n in c.most_common(12): print('   ',k,T[k][:60],n,'%.4f'%math.log(n/m+1))
        if cut:
            json.dump(c,open(sys.argv[2],'w'))
            print([ (k,T[k][:60],c[k]) for k in T if 'loom' in T[k]][:40])
print('=====')
cand=[k for k in T if ('lego' in T[k] and ('stor' in T[k] or 'box' in T[k] or 'zip' in T[k] or 'case' in T[k])) or ('star wars' in T[k] and ('box' in T[k] or 'bridge' in T[k] or 'zip' in T[k]))]
for k in cand: print(k,T[k][:90],L[k])
def cnt(N,cut,off=1):
    c=Counter()
    for u,it in S.items():
        for i in (it[:cut] if cut else it):
            if now-timedelta(days=N)<t[u,i]<=now-timedelta(days=off): c[i]+=1
    return c
for cut in(-2,-1,None):
    for N in (7,14,30,31,60,90,180,365):
        for off in (0,1):
            c=cnt(N,cut,off); m=max(c.values()); print(cut,N,off,m,[c[k] for k in cand if c[k]*48==7*m or c[k]*48==m][:9], c['B00DMC6KAC'])
