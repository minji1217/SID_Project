import sys,math
src=open(sys.argv[2]).read().split("U='A2V6")[0]; sys.argv=[sys.argv[0],sys.argv[1]]
exec(src)
n1=0;tie=0;one=0
for s,v in G.items():
    r=sorted(((sum(map(w,x)),len(x)) for x in v.values()),reverse=True)
    if r[0][1]==1: n1+=1
print('top1 count==1',n1,len(G),n1/len(G)); e=sum(len(v) for v in G.values()); o=sum(len(x)==1 for v in G.values() for x in v.values()); print('edges count1',o,e,o/e)
