s=open('s89.py').read();exec(s[:s.index('# CRAB 909x402')].replace('q04.woff2','p74.woff2').replace('q07.woff2','p77.woff2'))
c=C();c.t(8,37,'① CRAB',30,700,N,'start');c.t(143,36,'인기 코드 쪼개기 + 형제 코드 가깝게',21,400,'#1a1a1a','start')
def box(x,y,w,t,k,h=38,z=18):
    f,co={'g':('#ecedf1','#1a1a1a'),'h':(L,N),'t':(TL,TC)}[k];c.r(x,y,w,h,f);c.t(x+w/2,y+h/2+6.5,t,z,700,co)
for a,b,h,q in((12,572,'① 인기 코드 쪼개기','학습 전 1번'),(612,896,'② 형제 코드 가깝게','학습 중')):
    c.b+=f'<text x="{(a+b)/2}" y="86" font-size="19" font-weight="700" text-anchor="middle" fill="#1a1a1a">{h} <tspan font-weight="400" font-size="16" fill="{G}">({q})</tspan></text>'
    c.l(f'M{a} 98H{b}','#333',1);c.l(f'M{a} 341H{b}','#d5d9de',1)
c.l('M592 80V398','#d5d9de',1)
def ar(x1,x2,y,co=G,w=2):
    d=1 if x2>x1 else -1;c.l(f'M{x1} {y}H{x2}M{x2-7*d} {y-6}L{x2} {y}L{x2-7*d} {y+6}',co,w)
# trees
X=12;w=78;g=8
xs=[X+i*(w+g) for i in range(3)];ys=(114,180)
box(X+75,114,100,'A 300','g');m=X+125
c.l(f'M{m} 152V166M{xs[0]+39} 166H{xs[2]+39}M{xs[0]+39} 166V180M{m} 166V180M{xs[2]+39} 166V180')
for x,t,k in zip(xs,('B1 150','B2 140','B3 10'),'hht'):box(x,180,w,t,k)
ar(276,306,166)
X=322;xs=[X+i*(w+g) for i in range(3)]
box(xs[0],114,w,'A1 150','g');box(xs[1]+32,114,100,'A2 150','g');m=xs[1]+82
c.l(f'M{xs[0]+39} 152V180M{m} 152V166M{xs[1]+39} 166H{xs[2]+39}M{xs[1]+39} 166V180M{xs[2]+39} 166V180')
for x,t,k in zip(xs,('B1 150','B2 140','B3 10'),'hht'):box(x,180,w,t,k)
c.t(292,240,'숫자: 그 코드를 쓰는 아이템들의 상호작용 횟수 합 (예시)',14.5,400,G)
# SID relabel
for y,n,k,a,b,r,co in((275,'볼펜','head','A','A1','-B1-C5',N),(309,'만년필 잉크','tail','A','A2','-B3-C2',TC)):
    c.r(12,y-22,560,29,'#f6f7f9')
    c.b+=f'<text x="24" y="{y-1}" font-size="17" fill="{co}"><tspan font-weight="700">{n}</tspan> <tspan font-size="15">({k})</tspan></text>'
    c.b+=f'<text x="258" y="{y-1}" font-size="17" text-anchor="end" fill="#333">{a}{r}</text>'
    ar(276,306,y-7)
    c.b+=f'<text x="334" y="{y-1}" font-size="17" fill="#333"><tspan font-weight="700" fill="{TC}">{b}</tspan>{r}</text>'
c.t(560,274,'SID도 바뀜',15,400,G,'end');c.t(560,308,'SID도 바뀜',15,400,G,'end')
c.t(292,362,'앞자리(A, A2) 다음에 B3이 나온 비율',15.5,400,G)
c.b+=f'<text x="292" y="391" font-size="21" text-anchor="middle" fill="#1a1a1a">10 ÷ 300 = 3%  →  10 ÷ 150 = <tspan font-weight="700" fill="{TC}">7%</tspan></text>'
# pull
box(704,114,100,'A2','g');c.l('M754 152V166M660 166H848M660 166V180M848 166V180')
box(621,180,w,'B2 140','h');box(809,180,w,'B3 10','t')
c.t(660,240,'많이 학습됨',15,400,N);c.t(848,240,'적게 학습됨',15,400,TC)
c.l('M660 283H848','#c9ced5',1.5,'stroke-dasharray="4 4"')
for x,co in((660,N),(848,TC)):c.b+=f'<circle cx="{x}" cy="283" r="9" fill="#fff" stroke="{co}" stroke-width="1.8" stroke-dasharray="3 3"/>'
c.b+=f'<circle cx="684" cy="283" r="9" fill="{N}"/><circle cx="790" cy="283" r="9" fill="{TC}"/>'
c.l('M754 271V295',G,2);c.t(754,264,'평균',15,700,G)
ar(836,804,283,TC,2.4)
c.t(754,322,'두 벡터를 평균 쪽으로 당김',16,400,'#333')
c.t(754,362,'결과',15.5,400,G);c.b+=f'<text x="754" y="391" font-size="21" text-anchor="middle" fill="#1a1a1a">B3이 <tspan font-weight="700" fill="{TC}">B2와 비슷해짐</tspan></text>'
c.save('i_crab2',909,402)
Path('chars50.txt').write_text(''.join(sorted(set(allc))))
