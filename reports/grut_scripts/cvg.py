import collections,math,sys,re
d,tau,c,L=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4])
p=f'code/GRUT/rec_datasets/{d}/'
ts={}
for l in list(open(p+'timestamp.txt'))[1:]:
    u,i,t,_=l.rstrip('\n').split('\t');ts[(u,i)]=int(t)/86400
W=collections.defaultdict(lambda:collections.defaultdict(float));pop=collections.Counter();S=[];miss=0
for l in open(p+'user_sequence.txt'):
    u,*s=l.split();o=collections.Counter();T=[]
    for i in s:
        o[i]+=1;v=ts.get((u,i)) if o[i]==1 else ts.get((u,f'{i}||{o[i]-1}'))
        if v is None:v=ts.get((u,i));miss+=v is None;v=v or 0
        T.append(v)
    S.append(s);a=s[:-2];pop.update(a)
    for x in range(len(a)):
        for y in range(x+1,len(a)):
            if a[x]!=a[y]:W[a[x]][a[y]]+=max(math.exp(-max(0,T[y]-T[x])/tau),c)
top={x:sorted(q,key=lambda z:-q[z])[:5] for x,q in W.items()}
r=collections.Counter()
for s in S:
    y=s[-1];h=s[:-1][-L:]
    r['정답이 Train에 있음']+=y in pop;r['마지막 아이템에 이웃 있음']+=h[-1] in top
    r['최근2개 중 이웃 있음']+=any(x in top for x in s[:-1][-2:])
    r[f'top1 적중 L={L}']+=y in {top[x][0] for x in h if x in top}
    r['top1 적중 최근2개']+=y in {top[x][0] for x in s[:-1][-2:] if x in top}
    r['top5 적중 L=2']+=y in {z for x in s[:-1][-2:] if x in top for z in top[x]}
P=[z for z,_ in pop.most_common(2)];r['인기 2개만 찍기']=sum(s[-1] in P for s in S)
print(d,len(S),'miss',miss,{k:round(v/len(S)*100,2) for k,v in r.items()},'items',len(pop))
if not miss:
    F={};q=collections.Counter()
    def tm(l):
        o=collections.Counter();T=[]
        for i in l[1:]:
            o[i]+=1;T.append(ts.get((l[0],i) if o[i]==1 else (l[0],f'{i}||{o[i]-1}'),ts.get((l[0],i))))
        return T
    X=[l.split() for l in open(p+'user_sequence.txt')];TT=[tm(l) for l in X]
    for l,T in zip(X,TT):
        for i,t in zip(l[1:-2],T[:-2]):F.setdefault(i,[]).append(t)
    for l,T in zip(X,TT):
        z=F.get(l[-1],[]);q['before']+=any(t<T[-1] for t in z);q['after']+=any(t>T[-1] for t in z)
    print(d,'test 정답이 그 날짜 전에도 Train에서 팔림',round(q['before']/len(X)*100,1),'그 뒤에도 Train에서 팔림',round(q['after']/len(X)*100,1))
