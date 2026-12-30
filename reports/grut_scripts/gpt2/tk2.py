import sys; sys.path.insert(0,'tk022')
from tokenizers import Tokenizer
t=Tokenizer.from_file('tok/tokenizer.json')
I={l.split(' ',1)[0]:l.rstrip().split(' ',1)[1] for l in open('code/GRUT/rec_datasets/Toys/item_generative_indexing_hierarchy_v1_c32_l5_len32768_split.txt')}
import re
seq=sys.argv[1].split(); g=lambda x:I[x]
T=['less than an hour ago','1 month ago','7 years ago','7 years ago','8 years ago'];A=['Jan 1, 2014','Nov 19, 2013','Aug 3, 2006','Aug 3, 2006','Oct 31, 2005']
h=seq[:-1][::-1]
cu='The current date is Jan 1, 2014. What would user purchase after '+', '.join(f'{g(x)} ({a}, {b})' for x,a,b in zip(h,A,T))+' ?'
for s in(cu,g(seq[-1])):
    e=t.encode(s); k=[(a,b) for a,b in zip(e.tokens,e.ids) if b not in(1820,9175)]
    print(len(k),k[:30])
