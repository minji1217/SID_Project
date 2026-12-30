import sys
D=sys.argv[1]
T={l.split(' ',1)[0]:l.split(' ',1)[1].split(';')[0] for l in open(D+'/item_plain_text.txt')}
L={l.split(' ',1)[0]:l.split(' ',1)[1].strip() for l in open(D+'/item_generative_indexing_hierarchy_v1_c32_l5_len32768_split.txt')}
t={}
for l in open(D+'/timestamp.txt'):
    a=l.rstrip().split('\t'); t[a[0],a[1]]=a[3][:10]
for l in open(D+'/user_sequence.txt'):
    a=l.split()
    if a[0] in sys.argv[2:]:
        print(a[0]); [print('  ',i,t[a[0],i],T[i][:100].strip(),L[i]) for i in a[1:]]
