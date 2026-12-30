import sys
from pptx import Presentation
p=Presentation(sys.argv[1]);print(p.slide_width,p.slide_height)
def w(shs,ind=''):
  for s in shs:
    pos=tuple(round((v or 0)/12700) for v in (s.left,s.top,s.width,s.height))
    tx=s.text_frame.text.replace('\n',' ⏎ ').replace('\x0b',' ⏎ ') if s.has_text_frame else ''
    print(ind,s.shape_type,pos,tx)
    if s.shape_type==6:w(s.shapes,ind+'  ')
    if getattr(s,'has_table',False) and s.has_table:
      for r in s.table.rows:print(ind,'  |',' | '.join(c.text for c in r.cells))
for i,s in enumerate(p.slides,1):
  print('\n=== ',i);w(s.shapes)
  if s.has_notes_slide and s.notes_slide.notes_text_frame:print('NOTES:',s.notes_slide.notes_text_frame.text)
