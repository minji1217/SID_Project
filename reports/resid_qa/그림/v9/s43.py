import re
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';AR='#8a939c'
def T(x,y,s,sz=12,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=5):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Ar(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.2"/><path d="M{x2-6},{y-4} L{x2},{y} L{x2-6},{y+4}" fill="none" stroke="{AR}" stroke-width="1.2"/>'
def cell(x,y,s,kind):
    f,st,c={'ok':(LB,NAVY,NAVY),'bad':(TBG,TS,TS),'gray':('#f4f5f6',BD,G)}[kind]
    return R(x,y,64,28,f,st,1.1,4)+T(x+32,y+19,s,12,700,c,'middle')
W,H=760,226;b=''
rows=[('직렬 SID','2번째 자리 = 1번째 기준에서 남은 값',
       ('16','bad'),('−7','bad'),'1번째 틀림 → 기준이 바뀜 → 2번째 정답도 바뀜','뒷자리까지 같이 틀림',False,('8','+1')),
      ('병렬 SID','2번째 자리 = 2번째 조각만 보고 정함',
       ('절단','bad'),('금속','ok'),'1번째 틀려도 2번째 정답은 그대로','나머지 자리는 정답과 일치',True,('측정','금속'))]
for k,(name,rule,g1,g2,why,res,good,ans) in enumerate(rows):
    y=12+k*100
    b+=R(10,y,W-20,88,'#fff',BD,1,7)
    b+=T(24,y+24,name,13,700,NAVY)+T(24,y+42,rule,10.5,400,G)
    b+=T(268,y+22,'정답',10.5,700,G)+cell(300,y+6,ans[0],'gray')+cell(368,y+6,ans[1],'gray')
    b+=T(268,y+58,'생성',10.5,700,G)+cell(300,y+42,g1[0],g1[1])+cell(368,y+42,g2[0],g2[1])
    b+=Ar(440,462,y+56)
    b+=T(470,y+52,why,11.5,400,K)
    b+=T(470,y+72,res,11.5,700,NAVY if good else TS)
b+=T(12,220,'직렬 예시: 값 9인 상품 = (8, +1). 1번째를 16으로 생성하면 9에 가까워지는 2번째 코드는 −7 쪽 · 병렬 예시: 자리 = (용도, 재질) · 모두 설명용',10,400,G)
open('s43.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(c4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(c7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
open('chars3.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
