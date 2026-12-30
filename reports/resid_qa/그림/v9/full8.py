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
st(s.shapes[1],'Efficiency Analysis');st(s.shapes[2],'막대그래프: Industrial, Office에서 각각 구한 배수의 평균 (ReSID = 1) · ms: Industrial 결과 (공개 코드)');s.shapes[2].width=Pt(800)
s.shapes.add_picture('eff9.png',Pt(40),Pt(102),width=Pt(880))
s.notes_slide.notes_text_frame.text='''[측정 방법] 같은 요청 64개로 실험을 두 번 따로 진행 (ReSID 예시, Industrial, 공개 코드 값을 반올림)

실험 1. 하나씩 넣기 → Latency
1번을 넣고 끝날 때까지 기다림 → 2번을 넣고 기다림 → … → 64번
전체 약 0.49초 ÷ 64개 = 요청 1개에 약 7.7 ms

실험 2. 처음부터 다시, 16개씩 넣기 → Throughput
1~16번을 한꺼번에 → 17~32번 → 33~48번 → 49~64번
전체 약 0.26초 → 64개 ÷ 0.26초 = 1초에 요청 약 249개 (실제로 249개를 넣은 것이 아니라 속도로 환산한 값)
같은 64개인데 실험 2가 더 빨리 끝나는 이유: 16개를 동시에 계산

나머지 6개 모델도 똑같이 두 실험을 진행하고, ReSID를 1로 놓고 몇 배인지 계산한 것이 막대그래프 (Industrial, Office 평균)

[왜 빠른가] Industrial, 요청 1개당 (공개 코드 결과, 논문에는 없음)
ReSID (Beam 20): 디코딩 6.4 ms (인기도 보정, 관심 점수 포함) + 부분 매칭·정렬 1.3 ms = 7.7 ms
OneRec (Beam 200): 디코딩 14.3 ms + 아이템 찾기 1.0 ms = 15.3 ms → ReSID의 2.0배
디코딩 시간에는 클릭 기록을 읽는 시간도 포함
baseline은 완전 일치만 쓰므로 200개를 채우려면 Beam 200, ReSID는 부분 매칭이 있어 Beam 20으로 충분
요청 하나마다 SID를 20개만 이어 가면 되니까, 하나도 빨리 끝나고(Latency) 1초에 더 많이 처리한다(Throughput)

[발표]
같은 요청 64개를 하나씩, 그리고 16개씩 묶어서 두 번 측정했습니다. ReSID는 일반 GR과 비교해도, 같은 목적의 Long-tail 방법과 비교해도 요청 하나를 더 빨리 끝내고, 같은 시간에 더 많은 요청을 처리합니다. 부분 매칭 덕분에 SID를 20개만 생성해도 추천 200개를 채울 수 있기 때문입니다.
(ReSID = 1일 때) Latency: GR 2.0~3.0배, Long-tail GR 2.9~8.2배 / Throughput: GR 0.17~0.27배, Long-tail GR 0.06~0.17배

[GR과 Long-tail GR]
GR: 일반 생성형 추천 모델 (RQ-VAE, TIGER, OneRec)
Long-tail GR: 인기 편향을 줄여, Head에 밀리던 Tail 아이템도 추천 후보에 들어가게 하려는 생성형 추천 모델 (CRAB, Ghost, SA²CRQ)
측정 방법과 읽는 방법은 같고, 모델의 목적만 다름. ReSID의 직접적인 비교 대상은 같은 목적의 Long-tail GR
Ghost가 가장 느린 이유: Tail 아이템의 SID가 더 길어서 (논문 5.6)

Q. 왜 64개인가?
64개를 고른 이유는 논문에 나와 있지 않습니다. 요청 수가 적은 편이라 3번 반복해 평균을 냈고, 이 점은 한계로 볼 수 있습니다.

Q. 왜 Beam이 20 대 200인가?
똑같이 추천 200개를 만드는 비용을 비교한 것입니다. baseline은 완전 일치만 쓰므로 Beam을 20으로 줄이면 200개를 채우지 못합니다.
근거 (공개 코드, Office): Ghost를 Beam 20으로 줄이면 추천이 20개만 나오고 Tail R@200 13.50 → 4.19, All R@200 30.44 → 15.52

Q. 왜 OneRec과 비교했나?
baseline 6개 중 가장 빠른 모델이라서 (6개 전체는 그래프에 있음)

출처: 요청 64개, 3번 반복, Apple M4 CPU, 배수는 논문 (5.6, B.3) / 1개씩·16개씩, 초와 ms는 공개 코드'''
L=p.slides._sldIdLst;e=L[-1];L.remove(e);L.insert(17,e)
p.save('ReSID_full_v8.pptx');print(len(p.slides))
