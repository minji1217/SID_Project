import sys
src=open(sys.argv[2]).read().split("U='A2V6")[0]; sys.argv=[sys.argv[0],sys.argv[1]]
exec(src)
now=date(2014,1,1); s='B003Q24GT0'
for cutf in (0,1):
  L2=[]
  for u,i in S.items():
    if s in i[:-2]:
      for k in i[i.index(s)+1:-2]:
        if not cutf or t[u,k]<now: L2.append((-(w((t[u,k]-t[u,s]).days)),T[k][:22],str(t[u,k])))
  print(sorted(L2,key=lambda x:x[0])[:4])
