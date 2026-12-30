import re
K='#1a1a1a';G='#6b6b6b';LB='#e9eef3';NAVY='#2f4d6b';TS='#b4553b';TBG='#f6e6e0';BD='#c9d0d8';BOX='#eef0f7';SUB='#8ea6cf';PC=['#dbe8f0','#f3ead2','#f2dcdc','#dfe3e8','#e7e0f0','#dcebd9']
def T(x,y,s,sz=16,w=400,c=K,a='start'):return f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" fill="{c}" text-anchor="{a}">{s}</text>'
def R(x,y,w,h,f,st='none',sw=1,rx=6,d=''):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{f}" stroke="{st}" stroke-width="{sw}" {d}/>'
W,H=1280,720;b=''
b+=T(22,52,'Proposed Method',34,700)
b+=T(30,86,'2. Partial SID Matching and Candidate Ranking (논문 4.3)',19,400,SUB)
b+=T(30,132,'Beam Search로 생성한 SID와 부분적으로 일치하는 상품까지 검색',23,700)
b+=R(24,152,780,470,BOX,'none',1,16)
x=50;y=190
b+=T(x,y,'기존의 매칭 방식 (Exact Matching)',18,700)
b+=T(x,y+28,'L단계 디코딩 후 Beam은 완성된 SID B개 반환',15.5)
b+=T(x,y+52,'→ 카탈로그 상품 SID와 완전히 같을 때만 검색 → 일부 자리만 맞은 SID는 버려짐',15.5)
y=298
b+=R(x-10,y-26,740,92,'#e4e7f0','none',1,8)
b+=T(x,y,'Observation 2: 버려진 SID에도 정답과 일치하는 토큰이 남아 있음',18,700)
b+=T(x,y+28,'Tail 정답과 완전히 같은 SID 9.75%  /  3자리 이내로 비슷한 SID 41.56%',15.5)
b+=T(x,y+50,'(Fig. 3(a))',13,400,G)
y=420
b+=T(x,y,'STEP1. 후보 꺼내기',18,700)
b+=T(x,y+28,'카탈로그 상품을 생성 SID B개와 비교 → 하나라도 r(=3)자리 이내로 다르면 후보',15.5)
y=510
b+=T(x,y,'STEP2. 랭킹',18,700)
b+=T(x,y+28,'다른 자리 수 적은 순 → 같으면 점수 높은 Beam에 매칭된 순 → 상위 200개',15.5)
b+=T(48,648,'병렬 SID 6×16, Beam 20, Industrial · 논문 Fig. 3',13,400,G)
b+=f'<path d="M30,672 h22 v-8 l14,14 l-14,14 v-8 h-22 z" fill="#a9a9a9"/>'
b+=T(80,686,'Tail Recall@200: 9.75% (Exact) → 20.39% (3자리까지 허용)',19,400)
# right figure
rx=836;ry=160
def sid(x,y,codes,match=None,cs=34):
    s=''
    for k,c in enumerate(codes):
        if match is None:f,st,col=PC[k],'#7d8792',K
        elif match[k]:f,st,col=PC[k],'#7d8792',K
        else:f,st,col='#fff',TS,TS
        s+=R(x+k*(cs+4),y,cs,32,f,st,1.1,4)+T(x+k*(cs+4)+cs/2,y+22,c,15,700,col,'middle')
    return s
b+=T(rx,ry+8,'STEP1 예시 (r = 3)',15,700)
gen=[2,8,1,3,4,7]
b+=T(rx,ry+44,'생성 SID',13,700,NAVY)+sid(rx+76,ry+22,gen)
items=[('A',[2,8,1,3,4,7],'0자리 다름 → 후보','(Exact로도 검색)',True),
       ('B',[2,5,1,9,4,7],'2자리 다름 → 후보','(Exact면 놓침)',True),
       ('C',[6,5,0,3,4,0],'4자리 다름 → 제외','',False)]
for i,(n,c,t1,t2,ok) in enumerate(items):
    y=ry+76+i*54
    m=[a==g for a,g in zip(c,gen)]
    b+=T(rx+10,y+22,n,15,700,K)+sid(rx+76,y,c,m)
    b+=T(rx+316,y+14,t1,12.5,700,NAVY if ok else G)+T(rx+316,y+31,t2,11.5,400,TS if n=='B' else G)
b+=R(rx+66,ry+68,240,102,'none',TS,1.3,8,'stroke-dasharray="5 4"')
# ranking
y2=ry+262
b+=T(rx,y2,'STEP2 예시: 랭킹',15,700)
hdr=['순위','상품','다른 자리','매칭 Beam 순위']
cx=[rx,rx+60,rx+140,rx+250]
for k,h in enumerate(hdr):b+=T(cx[k],y2+30,h,12,700,G)
rows=[('1','A','0','3위'),('2','B','2','1위'),('3','D','2','5위'),('4','E','3','1위'),('…','','','')]
for i,r in enumerate(rows):
    yy=y2+40+i*30
    b+=R(rx-6,yy,410,26,'#fff' if i%2 else '#f5f6f8','none',1,4)
    for k,v in enumerate(r):b+=T(cx[k],yy+18,v,13.5,700 if k<2 else 400,K)
b+=T(rx,y2+206,'다른 자리 수가 먼저, 같으면 Beam 점수 순 · 상위 200개만 사용',12,400,G)
b+=T(rx,y2+226,'예시 SID·순위는 설명용 (STEP1은 논문 Fig. 5(c) 예시)',11,400,G)
open('s45.html','w').write(f'<!doctype html><html><head><style>@font-face{{font-family:N;src:url(e4.woff2);font-weight:400}}@font-face{{font-family:N;src:url(e7.woff2);font-weight:700}}body{{margin:0;background:#fff}}text{{font-family:N}}</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="#fff"/>{b}</svg></body></html>')
open('chars5.txt','w').write(''.join(sorted(set(re.sub(r'<[^>]+>','',b)))))
