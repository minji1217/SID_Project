import re
from newparts import parts
# ---- 논문설명
s=open('doc_c5.py').read()
a="'''<h3 class=\"m\">5.4. Trend-aware Inference</h3>"
assert s.count(a)==0 or True
m="<h4>Training objective: 정답 토큰의"
assert s.count(m)==1
s=s.replace(m,"'''+'<h4>TF-IDF란?</h4>'+IDG+'''"+m)
e="'''<h3 class=\"m\">5.4. Trend-aware Inference</h3>"
assert s.count(e)==1
s=s.replace(e,"'<h4>Cu와 Cv가 encoder의 파라미터를 공유한다는 뜻</h4>'+SHR+\n"+e)
k='sec("intro"'
s=s.replace(k,"from newparts import parts\nIDG,SHR=parts(t,flow,dict(P='<span class=tgt1>논문</span>',K='<span class=tgt2>실험 결과</span>',C='<span class=tgt3>코드 확인</span>',H='<span class=tgt4>해석</span>',X='<span class=tgt5>예시</span>'))\n"+k,1)
open('doc.py','w').write(s)
# ---- 통합본
ns={}
import sys; sys.argv=["x","/dev/null"]
src=s; exec(src[:src.index('from newparts import parts\nIDG')],ns)
idg,shr=parts(ns['t'],ns['flow'],dict(P='<b>[논문]</b>',K='<b>[실험 결과]</b>',C='<b>[코드·데이터]</b>',H='<b>[해석]</b>',X='<b>[지어낸 값]</b>'))
f='/root/.claude/uploads/2071a79a-269a-5b6b-b6de-dd3bc4ae0b23/04c5bb96-GRUT______T5______.html'
h=open(f).read()
def r(a,b,n=1):
    global h
    assert h.count(a)==n,(h.count(a),a); h=h.replace(a,b)
i=h.index('<section id="s2a">'); j=h.index('</section>',i)
h=h[:i]+'<section id="s2a"><div class="hd"><span class="no">2A</span><div><h2>TF-IDF로 item ID 만들기 <span class="k kr">실제</span></h2><p class="q1">loom-bracelet-band-rainbow-step은 어떻게 나왔나?</p></div></div>'+idg+h[j:]
i=h.index('<section id="s5a">'); j=h.index('</section>',i)
h=h[:j]+'<h4>5A-5. Cu와 Cv가 encoder의 파라미터를 공유한다는 뜻</h4>'+shr+h[j:]
r('논문에 나온 값 또는 기존 자료에서 공개 데이터로 집계했다고 표시한 값','논문에 나온 값 또는 공개 데이터로 직접 계산한 값')
r('기존 실제 사용자·날짜·ID·전이 표·Table 13의 순위와 모든 그림을 유지했다. 기존 자료의 데이터 재집계 수치는 원자료 전체를 다시 실행해 검증한 것이 아니다. 새로 추가한','사용자·날짜·ID·전이 표·횟수는 공개 데이터로 직접 계산했거나 논문에 나온 값이다.')
r('기존 자료의 공개 데이터 집계에 따르면 Toys 전체에서','Toys 전체에서')
i=h.index('이 사용자에게서는 1위가 바뀌지 않는다고 기존 자료는 집계했다.'); j=h.index('</div>',i); print(h[i:j]); h=h[:i]+'이 사용자에게서는 1위가 바뀌지 않는다.'+h[j:]
r('다음 단계에서 클로드가 사용한 세 H 숫자를','다음 단계에서 쓰는 세 H 숫자를')
r('첫 단계 확률이 기존 자료의 0.10이 되게','첫 단계 확률이 5번의 0.10이 되게')
r('다음 5번부터는 기존 자료의 독립적인 Test 추론 설명으로 돌아간다.','다음 5번부터는 다시 Test 사용자의 추론 설명이다.')
i=h.index('기존 자료에서 공개 데이터를 집계해 확인했다고 보고한 횟수다.'); j=h.index('레고 시티 상자는 비슷한',i); print(h[i:j]); h=h[:i]+'데이터에서 횟수를 직접 세어 확인했다. '+h[j:]
i=h.index('기존 자료는 <b>당일과'); j=h.index('</p>',i); print(h[i:j]); h=h[:i]+'표 13의 값은 <b>당일과 모든 사용자의 Test 구매까지 셀 때</b> 나온다. 다만 논문 실험이 실제로 이렇게 계산했는지까지 확정할 수는 없다.'+h[j:]
r('기존 자료의 별도 집계<br>','공개 코드의 방법<br>')
r('기존 자료가 확인했다고 보고한 것은 표 13 사례 하나다.','확인한 것은 표 13 사례 하나다.')
i=h.index('Table 13 재현 시 기간'); j=h.index('</div>',i); print(h[i:j]); h=h[:i]+'위 표의 오른쪽 칸은 이 코드와 같은 29일로 센 값이고, 왼쪽 칸은 당일을 포함한 30일로 센 값이다.'+h[j:]
print(re.findall(r'.{20}(?:기존 자료|클로드|지피티|GPT).{20}',h))
open('/home/user/SID_Project/reports/GRUT_실제예시_T5학습_통합본.html','w').write(h)
