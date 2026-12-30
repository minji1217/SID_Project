import copy
from pptx import Presentation
from pptx.util import Pt
p=Presentation('../../ppt/d.pptx');o=p.slides[16]
s=p.slides.add_slide(o.slide_layout)
for x in list(s.shapes):x._element.getparent().remove(x._element)
for sh in list(o.shapes)[:3]:
    assert sh.has_text_frame;s.shapes._spTree.append(copy.deepcopy(sh._element))
def st(sh,t):
    r=sh.text_frame.paragraphs[0].runs
    for q in r[1:]:q._r.getparent().remove(q._r)
    r[0].text=t
st(s.shapes[1],'Efficiency Analysis');st(s.shapes[2],'Industrial, Office 평균 · ReSID = 1 기준 · Beam: ReSID 20, baseline 200');s.shapes[2].width=Pt(800)
s.shapes.add_picture('eff2.png',Pt(28),Pt(108),width=Pt(904))
s.notes_slide.notes_text_frame.text='''Latency: 요청을 1개씩 넣고 측정한 요청당 평균 시간
Throughput: 요청을 16개씩 묶어 넣고 1초에 처리한 요청 수
(같은 요청 64개를 3번 반복, Apple M4 CPU는 논문 B.3 / 1개씩·16개씩은 공개 코드)

Q. 왜 Beam이 20 대 200인가?
똑같이 추천 200개를 만드는 비용을 비교한 것. baseline은 완전 일치만 쓰므로 Beam을 20으로 줄이면 200개를 채울 수 없음. ReSID는 부분 매칭이 있어 SID 20개로도 200개를 채움.
근거 (공개 코드, Office): Ghost를 Beam 20으로 줄이면 추천이 20개만 나오고 Tail R@200 13.50 → 4.19, All R@200 30.44 → 15.52

Industrial 요청 1개당 (공개 코드): ReSID 디코딩 6.4 + 매칭·정렬 1.3 = 7.7 ms / OneRec(가장 빠른 baseline) 14.3 + 1.0 = 15.3 ms'''
L=p.slides._sldIdLst;e=L[-1];L.remove(e);L.insert(17,e)
p.save('ReSID_full.pptx');print(len(p.slides))
