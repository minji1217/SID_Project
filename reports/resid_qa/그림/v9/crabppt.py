from pptx import Presentation
p=Presentation('../../ppt2/d.pptx');s=p.slides[1]
sh={h.name:h for h in s.shapes};o=sh['그림 13'];g=sh['그림 14']
n=s.shapes.add_picture('i_crab2.png',o.left,o.top,width=o.width)
g._element.addprevious(n._element);o._element.getparent().remove(o._element)
p.save('ReSID_crab.pptx')
