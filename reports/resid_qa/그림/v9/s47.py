import re
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';AR='#8a939c';ROW='#f5f6f8'
def T(x,y,s,sz=12,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=5):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}"/>'
def Rt(x1,x2,y):return f'<line x1="{x1}" y1="{y}" x2="{x2-1}" y2="{y}" stroke="{AR}" stroke-width="1.3"/><path d="M{x2-7},{y-5} L{x2},{y} L{x2-7},{y+5}" fill="none" stroke="{AR}" stroke-width="1.3"/>'
def Badge(x,y,n):return f'<circle cx="{x}" cy="{y}" r="10" fill="{NAVY}"/>'+T(x,y+4,n,11.5,700,'#fff','middle')
def table(x,y,cols,widths,rows,hl=None,hdr=True,rh=24):
    s='';cx=[x];[cx.append(cx[-1]+w) for w in widths]
    if hdr:
        for k,c in enumerate(cols):s+=T(cx[k]+6,y+15,c,11,700,G)
        y+=22
    for i,r in enumerate(rows):
        f=TBG if hl and i in hl else (ROW if i%2==0 else '#fff')
        s+=R(x,y+i*rh,sum(widths),rh-2,f,'none',1,4)
        for k,v in enumerate(r):
            col=TS if hl and i in hl and k>0 else K
            s+=T(cx[k]+6,y+i*rh+16,v,12,700 if k==0 else 400,col)
    return s
W,H=1060,452;b=''
b+=T(14,22,'인기도 보정: 무엇을 세고, 어떻게 빼나 (1번째 자리, 코드 4개로 단순화 · 설명용 예시)',14,700)
# panel1
x1=14;y1=44
b+=R(x1,y1,300,330,'#fff',BD,1,8)+Badge(x1+20,y1+22,'1')+T(x1+36,y1+27,'Train 데이터에서 상품별로 세기',13,700)
b+=T(x1+14,y1+48,'정답(다음 클릭) 상품으로 나온 횟수',11,400,G)
b+=table(x1+10,y1+58,['상품','SID','횟수'],[118,70,92],
 [['볼펜 1','0-1-…','300'],['볼펜 2','0-2-…','200'],['노트','1-0-…','300'],['잉크 카트리지','2-3-…','5'],['만년필 닙','2-1-…','3'],['캘리퍼스','3-0-…','2']],hl=[3,4])
b+=T(x1+14,y1+256,'Train 행 = (사용자 이력, 다음 클릭 상품)',11,400,G)
b+=T(x1+14,y1+274,'상품마다 "다음 클릭"으로 나온 횟수를 셈',11,400,G)
b+=T(x1+14,y1+300,'합계 810행',12,700,NAVY)
b+=Rt(x1+304,x1+328,y1+160)
# panel2
x2=346;y2=44
b+=R(x2,y2,330,330,'#fff',BD,1,8)+Badge(x2+20,y2+22,'2')+T(x2+36,y2+27,'앞자리(prefix)별로 묶어 비율 π',13,700)
b+=T(x2+14,y2+48,'빈 prefix(시작) 다음 1번째 자리가 v인 횟수',11,400,G)
b+=table(x2+10,y2+58,['1번째 v','합친 횟수','π(v | 시작)'],[80,110,120],
 [['0','300+200 = 500','501/814 = 0.615'],['1','300','301/814 = 0.370'],['2','5+3 = 8','9/814 = 0.011'],['3','2','3/814 = 0.004']],hl=[2,3])
b+=T(x2+14,y2+196,'π = (횟수 + 1) / (합계 + 코드 수)',12,700,NAVY)
b+=T(x2+14,y2+214,'+1: 한 번도 안 나온 코드도 0이 안 되게 (스무딩)',11,400,G)
b+=R(x2+10,y2+226,310,92,ROW,'none',1,6)
b+=T(x2+20,y2+246,'2번째 자리도 같은 방식, prefix마다 따로',11.5,700)
b+=T(x2+20,y2+266,'예: prefix 2 아래 → 2-1 (3회), 2-3 (5회)',11,400,K)
b+=T(x2+20,y2+284,'π(1 | 2) = 4/12 = 0.33,  π(3 | 2) = 6/12 = 0.50',11,400,K)
b+=T(x2+20,y2+304,'학습 전에 한 번만 계산해 표로 저장',11,400,G)
b+=Rt(x2+334,x2+358,y2+160)
# panel3
x3=708;y3=44
b+=R(x3,y3,338,330,'#fff',BD,1,8)+Badge(x3+20,y3+22,'3')+T(x3+36,y3+27,'디코딩 때 logit에서 빼기',13,700)
b+=T(x3+14,y3+48,'보정 logit = logit − λ·log π   (λ = 0.5)',11.5,700,NAVY)
b+=table(x3+10,y3+58,['v','logit','−0.5·log π','보정'],[40,70,104,104],
 [['0','3.00','+0.24','3.24'],['1','2.60','+0.50','3.10'],['2','1.20','+2.25','3.45'],['3','0.40','+2.80','3.20']],hl=[2])
b+=T(x3+14,y3+196,'softmax 확률',12,700,K)
b+=table(x3+10,y3+202,['v','보정 전','보정 후'],[40,130,148],
 [['0','0.52','0.25'],['1','0.35','0.21'],['2','0.09','0.30'],['3','0.04','0.24']],hl=[2],hdr=True,rh=22)
b+=R(14,386,1032,56,ROW,'none',1,6)
b+=T(26,408,'의미: log π는 음수 → 빼면 점수가 오름. 흔한 코드(0)는 +0.24, 드문 코드(2, 3)는 +2.25, +2.80 → "흔해서 받은 점수"만큼 상대적으로 깎임',12,400,K)
b+=T(26,429,'확률로 보면 P̃ ∝ P ÷ π^0.5 · 결과: 코드 2(잉크 쪽)가 1등으로 올라옴. 그런데 사용자와 무관한 코드 3(캘리퍼스)도 같이 올라옴 → STEP2 필요',12,400,K)
open('s47.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(g4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(g7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
open('chars7.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
