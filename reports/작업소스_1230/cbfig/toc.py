import re
G=[('전체 상황',[('지금 어디까지 왔나','지금 어디까지 왔나'),('공통 조건 (데이터, 설정, seed)','모든 실험의 공통 조건'),('전체 결과 한눈에 보기','전체 결과 한눈에 보기'),('지금까지의 흐름','왜 이 실험들을 했나'),('진단: 흔한 번호로 쏠린다','문제: 가장 흔한'),('앞으로의 순서','앞으로의 순서')]),
('로스 실험',[('소프트 타깃, M1, M2','로스 실험 자세히'),('M4','M4 자세히')]),
('코드북 실험 결과',[('왜 코드북인가','왜 코드북인가'),('실험 1, 2는 무엇을 보나','코드북 실험 2가지'),('Test 결과 요약, 다른 모델과 비교','Test 결과: 실험 1, 2'),('c3 비중: 왜 0.25인가','왜 0.25인가'),('c3를 안 쓰는 것과 비교','c3를 안 쓰는 것보다'),('설정','코드북 실험의 설정'),('Validation 자세히','실험 1, 2의 실제 결과'),('Test 자세히','실험 1, 2의 Test 결과')]),
('선례 논문',[('코드북을 쓴 이유, TIGER','왜 코드북 벡터를 쓰나'),('DECOR','DECOR는 어떻게'),('MME-SID','MME-SID는 어떻게'),('우리와 다른 점','우리 모델과 다른 점')]),
('코드북 실험 방법',[('무엇에서 시작하고 무엇을 학습하나','그림 1.'),('256칸으로 맞추기','그림 2.'),('실험 2의 변환 W','그림 3.'),('단계별로 바뀌는 것','표. 단계별로'),('학습하면서 움직이는 모습','학습하면서 어떻게'),('참고: 하지 않은 실험 3','참고: 하지 않기로')])]
CSS='''nav.toc{border:1px solid #cfd6e2;border-radius:8px;padding:12px 16px 14px;margin:14px 0 30px;display:grid;grid-template-columns:repeat(3,1fr);gap:12px 22px}nav.toc b{display:block;font-size:14px;margin-bottom:3px}nav.toc a{display:block;font-size:14px;line-height:1.35;padding:4px 0;color:#2f6fd6;text-decoration:none}nav.toc a:hover{text-decoration:underline}
.totop{position:fixed;right:16px;bottom:16px;background:#14181f;color:#fff;text-decoration:none;font-size:14px;font-weight:700;padding:10px 15px;border-radius:22px;z-index:9}h2,h3,nav.toc{scroll-margin-top:12px}@media screen and (max-width:760px){nav.toc{grid-template-columns:1fr}nav.toc a{padding:7px 0}}@media print{.totop{display:none}}'''
JS='''<a class="totop" href="#top">목차로</a><script>document.addEventListener("click",function(e){var a=e.target.closest('a[href^="#"]');if(!a)return;var t=document.getElementById(a.getAttribute("href").slice(1));if(t){e.preventDefault();t.scrollIntoView({block:"start"})}})</script>'''


def add(html):
    n=0; out=[]
    for t,items in G:
        r=f'<div><b>{t}</b>'
        for lab,head in items:
            m=[x for x in re.finditer(r'<(h2|h3)>',html) if html.startswith(head,x.end())]
            assert len(m)==1,(head,len(m)); n+=1; x=m[0]
            html=html[:x.start()]+f'<{x.group(1)} id="s{n}">'+html[x.end():]
            r+=f'<a href="#s{n}">{lab}</a>'
        out.append(r+'</div>')
    nav='<nav class="toc" id="top" aria-label="바로가기">'+''.join(out)+'</nav>'
    a=html.index('</p>',html.index('</h1>'))+4
    html=html[:a]+nav+html[a:]
    return html.replace('</style>',CSS+'</style>',1).replace('</html>',JS+'</html>')
