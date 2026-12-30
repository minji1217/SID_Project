import sys
from pptx import Presentation
p=Presentation(sys.argv[1])
for i in (0,1,2):
  for s in p.slides[i].shapes:
    if s.has_text_frame:
      for q in s.text_frame.paragraphs:
        for r in q.runs:print(i+1,repr(r.text),r.font.bold,r.font.size and r.font.size.pt,r.font.name)
  for n,s in enumerate(x for x in p.slides[i].shapes if x.shape_type==13):
    open(f'r/p{i+1}_{n}.'+s.image.ext,'wb').write(s.image.blob);print('img',i+1,n,s.image.size,s.image.ext)
