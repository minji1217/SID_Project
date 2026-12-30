import copy
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
p=Presentation('../../ppt/d.pptx')
ids=p.slides._sldIdLst
for i,e in reversed(list(enumerate(list(ids)))):
    if i!=16:p.part.drop_rel(e.rId);ids.remove(e)
s=p.slides[0];T=[x for x in s.shapes if x.has_text_frame]
def st(sh,t,x=None,y=None,w=None):
    ps=sh.text_frame.paragraphs
    for q in ps[1:]:q._p.getparent().remove(q._p)
    r=ps[0].runs
    for q in r[1:]:q._r.getparent().remove(q._r)
    r[0].text=t
    if x is not None:sh.left,sh.top=Pt(x),Pt(y)
    if w:sh.width=Pt(w)
for x in list(s.shapes):
    if x.shape_type==13:x._element.getparent().remove(x._element)
def dup(sh):
    e=copy.deepcopy(sh._element);sh._element.getparent().append(e);return s.shapes[-1]
title,sub,cond,h1,h2,h3,l1,l2,l3=T
h4=dup(h1);c1=dup(l1);src=dup(cond)
st(sub,'Efficiency Analysis')
st(cond,'추천 200개를 만드는 비용 비교 · Beam: ReSID 20, baseline 200 · 공개 데이터 2개 평균 (ReSID = 1)',None,None,800)
st(h1,'1. Latency: 요청 1개를 처리하는 시간 (낮을수록 좋음)',17,104,460);st(l1,'baseline은 ReSID의 2.0~8.2배',31,128,430)
st(h2,'2. Throughput: 1초에 처리하는 요청 수 (높을수록 좋음)',490,104,460);st(l2,'baseline은 ReSID의 0.06~0.27배',504,128,430)
st(h3,'3. 요청 1개당 걸린 시간 (Industrial)',17,362,460)
st(l3,'',0,0);l3._element.getparent().remove(l3._element);h4._element.getparent().remove(h4._element)
st(c1,'→ 부분 매칭으로 Beam 20만으로도 200개 추천, 추가 계산이 있어도 더 빠름',31,486,850)
st(src,'* 배수는 논문 Fig. 8, 3의 ms는 공개 코드 결과',640,512,310)
for f,x,y,w in(('e_latency',31,154,430),('e_throughput',504,154,430),('e_break',31,388,900)):s.shapes.add_picture(f+'.png',Pt(x),Pt(y),width=Pt(w))
if s.has_notes_slide:s.notes_slide.notes_text_frame.text='Latency: 요청을 1개씩 넣고 측정한 요청당 평균 시간.\nThroughput: 요청을 16개씩 묶어 넣고 1초에 처리한 요청 수.\n(1개씩·16개씩 측정은 공개 코드 기준, test 요청 64개를 3번 반복)\n\nReSID: 디코딩 6.4 ms(인기도 보정·관심 점수 포함) + 부분 매칭·정렬 1.3 ms = 7.7 ms\nOneRec: 디코딩 14.3 ms + 아이템 찾기 1.0 ms = 15.3 ms\n\n발표: 같은 200개를 추천하는 비용을 비교했습니다. baseline은 완전 일치만 쓰기 때문에 Beam 200이 필요하지만, ReSID는 부분 매칭이 있어 Beam 20으로 충분합니다. 그래서 보정과 부분 매칭을 추가해도 더 빠릅니다.'
p.save('efficiency_slide.pptx')
