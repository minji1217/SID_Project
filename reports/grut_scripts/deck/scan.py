import sys,math,re
src=open(sys.argv[2]).read().split("U='A2V6")[0]; sys.argv=[sys.argv[0],sys.argv[1]]
exec(src)
U='A2V65NBADV4HY4'; now=t[U,S[U][-1]]
I=dict(six='B0031P85VC',swbox='B004R2DS9C',city1='B002OE05L4',city2='B0039R8XF0',bridge='B004PAHZMC',loom='B00DMC6KAC')
print({k:T[v] for k,v in I.items()})
from collections import Counter
hits=[]
day={}
for cut in(-2,-1,None):
    d=defaultdict(Counter)
    for u,it in S.items():
        for i in (it[:cut] if cut else it): d[(now-t[u,i]).days][i]+=1
    day[cut]=d
    for off in range(-3,8):
        c=Counter()
        for x in range(off,off+400):
            c.update(d.get(x,{})); 
            if not c: continue
            m=max(c.values()); s=lambda k:round(math.log(c[I[k]]/m+1),4)
            if s('six')==.1361 and s('loom')==.6931 and s('swbox')==.0206 and s('bridge')==.0206:
                print('MATCH cut',cut,'days ago from',off,'to',x,'max',m,{k:c[v] for k,v in I.items()})
def show(cut,a,b):
    c=Counter(); [c.update(day[cut].get(x,{})) for x in range(a,b+1)]; m=max(c.values())
    print(cut,a,b,'max',m,{k:(c[v],round(math.log(c[v]/m+1),4)) for k,v in I.items()})
show(None,0,29);show(None,1,30);show(None,1,29);show(-1,1,30);show(-1,1,29);show(-1,0,29);show(-2,1,29)
print('loom buyers on the day', [ (i[-1]==I['loom'],i[-2]==I['loom'],u==U) for u,i in S.items() if I['loom'] in i and t[u,I['loom']]==now])
# time leakage in transition graph
s='B007HON9QY'; r=[(T[k][:25],d) for k,v in G[s].items() for d in v]; print(r)
for u,i in S.items():
    if s in i[:-2] and i.index(s)<len(i)-3: print('  graph user src date',t[u,s],[(T[k][:25],str(t[u,k])) for k in i[i.index(s)+1:-2]])
s='B003Q24GT0'
n=f=0
for u,i in S.items():
    if s in i[:-2]:
        for k in i[i.index(s)+1:-2]: n+=1; f+= t[u,k]>now
print('hydrant pairs',n,'after now',f)
# table12 user
print([str(t['A2N8D20LSUU85O',i]) for i in S['A2N8D20LSUU85O']])
