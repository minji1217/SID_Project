const S=process.env.PPTX_SKILL_JS||'';
const P=require('pptxgenjs'); const {applyTheme}=require(S+'/scripts/apply_theme.js');
const F='Noto Sans KR';
const THEME={name:'SID Lab',headFontFace:F,bodyFontFace:F,colors:{dk1:'14181F',lt1:'FFFFFF',dk2:'5B6472',lt2:'F1F4F9',accent1:'9AA3B2',accent2:'2456B8',accent3:'C46A00',accent4:'1E7F4F',accent5:'DCE6F7',accent6:'FBE9D2',hlink:'2456B8',folHlink:'5B6472'}};
const p=new P(); p.layout='LAYOUT_16x9'; p.theme={headFontFace:F,bodyFontFace:F}; p.title='코드북 벡터 실험과 M4 실험';
const X_=require('./html.js')(THEME);const C=p.SchemeColor, G=C.accent1,B=C.accent2,O=C.accent3,INK=C.text1,SUB=C.text2,BG=C.background2,W=C.background1;
p.defineSlideMaster({title:'CONTENT',background:{color:'FFFFFF'},objects:[
 {placeholder:{options:{name:'title',type:'title',x:.5,y:.28,w:9,h:.55,fontSize:22,bold:true,color:INK,align:'left',valign:'middle',margin:0},text:''}},
 {placeholder:{options:{name:'cond',type:'body',x:.5,y:.88,w:9,h:.32,fontSize:11,color:SUB,align:'left',valign:'middle',margin:0,bullet:false},text:''}}],
 slideNumber:{x:9.1,y:5.27,w:.4,h:.2,fontSize:9,color:SUB,align:'right'}});
p.addSection({title:'실험'});
const sl=(t,c,n)=>{const s=p.addSlide({masterName:'CONTENT',sectionTitle:'실험'});X_.wrap(s);s.addText(t,{placeholder:'title'});s.addText(c,{placeholder:'cond'});s.addNotes(n);return s};
const T=(s,t,x,y,w,h,o={})=>s.addText(t,{isTextBox:true,x,y,w,h,fontSize:13,color:INK,margin:0,valign:'top',align:'left',...o});
const box=(s,x,y,w,h,c,n)=>s.addShape('roundRect',{x,y,w,h,rectRadius:.06,fill:{color:c},line:{color:c,width:0},objectName:n||'box'});
const b=(t,o={})=>({text:t,options:{bold:true,...o}}), r=(t,o={})=>({text:t,options:o}), nl=(t,o={})=>({text:t,options:{breakLine:true,paraSpaceAfter:3,...o}});
const key=(s,t,y=4.6,h=.5)=>{box(s,.5,y,9,h,C.accent5,'결론');T(s,t,.7,y,8.6,h,{fontSize:13.5,valign:'middle'})};
const tbl=(s,rows,o)=>{const hi=o.hi||{};s.addTable(rows.map((q,i)=>q.map((v,j)=>({text:String(v),options:{bold:i==0||j==0||(o.sub||[]).includes(i)||(hi[i]||[]).includes(j),color:(i==0||(o.sub||[]).includes(i))?SUB:INK,fill:{color:(i==0||(o.sub||[]).includes(i))?BG:W},align:j==0||o.left?'left':'center',valign:'middle'}}))),{x:o.x,y:o.y,w:o.w,colW:o.colW,rowH:o.rowH||.29,fontSize:o.fs||11,margin:[.02,.08,.02,.08],border:{type:'solid',pt:.75,color:'D5DBE5'},objectName:o.n||'표'})};
const ax={catAxisLabelFontFace:'+mn-lt',valAxisLabelFontFace:'+mn-lt',dataLabelFontFace:'+mn-lt',legendFontFace:'+mn-lt',catAxisLabelFontSize:11,valAxisLabelFontSize:10,dataLabelFontSize:11,legendFontSize:11,catAxisLabelColor:INK,valAxisLabelColor:SUB,dataLabelColor:INK,legendColor:INK,valGridLine:{color:'E3E7EE',size:.75},catGridLine:{style:'none'},valAxisLineShow:false,dataLabelFontBold:true};
const bar=(s,d,o)=>s.addChart('bar',d,{barDir:'col',barGrouping:'clustered',showValue:true,dataLabelPosition:'outEnd',dataLabelFormatCode:'0.00',valAxisLabelFormatCode:'0',...ax,...o});

const nxt=(s,t)=>T(s,[b('그래서 다음:  ',{color:B}),r(t,{color:B})],.7,5.14,8.2,.3,{fontSize:12,valign:'middle'});
// 1 흐름
{const s=sl('지금까지의 흐름: 로스를 바꾸다가, 벡터를 바꾸니 올랐다','Top-1  |  1~5는 c3 비중 1, 6은 c3 비중 0.25  |  seed 3개 평균 (M1, M2만 seed 42 하나)',
`오늘 말씀드릴 내용의 흐름입니다.
기준 모델이 NAML보다 낮아서 왜 틀리는지 봤더니, Train에 자주 나온 흔한 c3를 가진 후보를 실제 정답인 것보다 너무 많이 골랐습니다. 이 쏠림을 줄이려고 먼저 로스를 바꿔 봤습니다. 소프트 타깃, M1, M2, M4 모두 효과가 없었습니다. 그다음 로스 대신 코드의 벡터를 코드북에서 가져왔더니 올랐습니다. 마지막으로 c3 점수의 비중을 줄이니 더 올랐습니다.`);
const D=[['1. 기준 모델','SID로 추천이 잘 되는지 봄','Test 28.87%','NAML 29.37%보다 낮음',BG,INK],['2. 진단','후보 5개 중 c3가 가장 흔한 1개','정답 22.5%, 고름 34.8%','Test. 너무 많이 고름(쏠림)',BG,INK],['3. 소프트 타깃, M1, M2','다른 코드에도 확률을 나눠 줌','27.9 → 약 24%','Validation. 떨어짐',BG,INK],['4. M4','최고 오답을 직접 내림','27.94 → 27.68%','Validation. 효과 없음',BG,INK],['5. 코드북 실험 1, 2','벡터를 기사 내용에서 가져옴','28.87 → 30.13, 30.82%','Test. 올랐음',C.accent5,B],['6. c3 비중 0.25','c3 점수를 줄여서 더함','30.48 → 31.27, 31.61%','Test. 여기서도 기준보다 높음',C.accent5,B]];
D.forEach((d,i)=>{const x=.5+(i%3)*3.1,y=1.35+Math.floor(i/3)*1.62;box(s,x,y,2.8,1.4,d[4],d[0]);
T(s,[nl(d[0],{bold:true,fontSize:13.5}),nl(d[1],{fontSize:11.5,color:SUB}),nl(d[2],{bold:true,fontSize:14,color:d[5]}),r(d[3],{fontSize:11,color:SUB})],x+.15,y,2.55,1.4,{valign:'middle'});
if(i%3<2)T(s,'→',x+2.8,y,.3,1.4,{align:'center',valign:'middle',fontSize:15,bold:true,color:SUB});});
key(s,[b('로스를 바꾼 방법은 모두 효과가 없었고, '),r('코드의 벡터를 바꾼 두 실험이 올랐다.')]);}

// 2 기준, 설정
{const s=sl('1. 기준 모델과 실험 설정','실험마다 한 가지만 바꾸고 나머지는 모두 같게 둠',
`기준 모델은 지난번에 보고드린 튜닝 전 고정 C2 모델입니다. Validation 27.94%, Test 28.87%이고, 비교 모델인 NAML은 Test 29.37%라서 0.5% 낮습니다.
이번 실험은 모두 이 모델에서 한 가지만 바꿨습니다. seed 3개는 Transformer 학습의 랜덤 시작만 바꾼 것이고, SID는 seed 42로 한 번 만든 것을 같이 씁니다.
c3 비중은 1로 비교하다가, 마지막에 0.25로 줄인 결과를 따로 보여 드리겠습니다.

[질문 대비] 튜닝 전 모델을 기준으로 둔 이유: 튜닝한 모델(dropout 0.2)도 Test가 28.83%로 거의 같았고, 이번 실험들도 모두 튜닝 전 설정(lr 5e-5, dropout 0)으로 돌려서 바꾼 것 하나만 비교할 수 있습니다.
[질문 대비] 다른 비교 모델은 Test에서 NRMS 26.24%(제목 + 부제목), TIGER 21.53%입니다.`);
tbl(s,[['항목','내용'],
['기준 모델','튜닝 전 고정 C2 모델: Validation 27.94%, Test 28.87%  (비교 모델 NAML: Test 29.37%)'],
['데이터','EB-NeRD small. Train 232,647 / Validation 122,404 / Test 122,524문제'],
['문제','읽은 기사 최대 50개를 보고, 후보 5개 중 클릭한 1개를 고름 (오답 4개는 같은 화면에서 클릭 안 함)'],
['SID','c1 카테고리 25개, c2 주제 묶음 128개 (학습 전에 고정), c3 세부 코드 512개 (RQ-VAE)'],
['추천 모델','T5 구조 Transformer 2+2층, 256차원, lr 5e-5, dropout 0, batch 128, 최대 30 epoch (patience 5)'],
['seed','42, 123, 2026의 평균. Transformer 학습만 바꾸고 SID는 같은 것을 씀'],
['평가','Top-1 (1등으로 고른 후보가 정답인 비율). 설정은 Validation으로 고르고, Test는 비교에만 사용'],
['후보 점수','c1 + c2 + c3 점수의 합 (c3 비중 1). c3 비중을 0.25로 줄인 결과는 마지막에 따로 봄']],{x:.5,y:1.32,w:9,colW:[1.2,7.8],hi:{1:[1]},rowH:[.36,.4,.39,.39,.39,.39,.39,.39,.39],fs:12,left:true,n:'설정 표'});
nxt(s,'NAML보다 0.5% 낮다. 왜 틀리는지 찾아본다');}

// 3 진단
{const s=sl('2. 진단: c3가 가장 흔한 후보를 너무 많이 고른다','기준 모델  |  Test  |  seed 3개 평균  |  c3 비중 1',
`왜 틀리는지 봤더니, 모델이 흔한 c3를 가진 후보로 쏠려 있었습니다.
왼쪽은 전체 문제입니다. 후보 5개 중 c3가 가장 흔한 후보가 실제 정답인 것은 22.5%인데, 모델은 그 후보를 34.8%나 1등으로 골랐습니다. 문제 100개라면 22~23번만 고르면 되는데 35번쯤 고른 셈입니다.
그래서 정답의 c3가 드문 문제에서 많이 틀립니다. 오른쪽처럼 이런 문제에서는 정답을 12.0%만 고르고, 가장 흔한 오답을 35.1% 골랐습니다.
코드의 벡터는 랜덤에서 시작해 클릭을 보면서 고쳐 갑니다. 흔한 코드는 많이 배우고, 드문 코드는 몇 번 못 봐서 제대로 배우지 못한 것으로 해석합니다.

[질문 대비] 나머지 77.5%가 모두 드문 c3라는 뜻은 아닙니다. 다른 후보 4개 중 하나가 정답이라는 뜻이고, 그 정답의 c3는 드문 것도, 흔하지만 5개 중 1등은 아닌 것도 있습니다. 정답 c3가 드문 문제는 전체의 25.4%입니다.
[질문 대비] 가장 흔한 후보: 후보 5개 중 c3가 Train에서 정답이었던 횟수가 가장 많은 후보입니다. 둘 이상 동점인 1.2%를 뺀 121,019문제에서 셌습니다.
[질문 대비] 드문 문제: 정답 c3가 Train에서 정답이었던 횟수가 100번 미만인 문제로, Test의 25.4%(31,135문제)입니다. 오른쪽은 그중 동점이 없는 30,753문제입니다. 나머지 오답 3개는 합쳐서 52.9%, 하나당 평균 17.6%입니다.`);
T(s,'전체 문제: 후보 5개 중 c3가 가장 흔한 1개 (%)',.5,1.32,4.2,.25,{fontSize:12,bold:true});
s.addChart('bar',[{name:'비율',labels:['실제로 정답인\n비율','모델이 1등으로\n고른 비율'],values:[22.5,34.8]}],{x:.4,y:1.58,w:4.2,h:2.55,barDir:'col',showValue:true,dataLabelPosition:'outEnd',dataLabelFormatCode:'0.0',valAxisLabelFormatCode:'0',...ax,chartColors:['1E7F4F','C46A00'],valAxisMinVal:0,valAxisMaxVal:40,valAxisMajorUnit:10,barGapWidthPct:90,showLegend:false,altText:'실제 정답 22.5, 모델이 고른 비율 34.8'});
T(s,'나머지 77.5%는 다른 4개 중 하나가 정답 (드문 c3만은 아님)',.5,4.2,4.2,.25,{fontSize:10,color:SUB});
T(s,'그중 정답 c3가 드문 문제: 무엇을 골랐나 (%)',5.0,1.32,4.5,.25,{fontSize:12,bold:true});
s.addChart('bar',[{name:'고른 비율',labels:['정답\n(= Top-1)','가장 흔한\n오답 1개','나머지 오답\n3개의 평균'],values:[12.0,35.1,17.6]}],{x:4.9,y:1.58,w:4.65,h:2.55,barDir:'col',showValue:true,dataLabelPosition:'outEnd',dataLabelFormatCode:'0.0',valAxisLabelFormatCode:'0',...ax,chartColors:['1E7F4F','C46A00','9AA3B2'],valAxisMinVal:0,valAxisMaxVal:40,valAxisMajorUnit:10,barGapWidthPct:60,showLegend:false,altText:'정답 12.0, 가장 흔한 오답 35.1, 나머지 17.6'});
T(s,'드문 문제: Train에서 정답이었던 횟수 100번 미만. 전체의 25.4%',5.0,4.2,4.5,.25,{fontSize:10,color:SUB});
key(s,[b('가장 흔한 1개를 실제 정답보다 12.3% 더 고른다(쏠림). '),r('그래서 드문 정답을 많이 놓친다.')]);nxt(s,'드문 코드도 배우게 해서 쏠림을 줄여 본다. 먼저 로스를 바꾼다');}

// 4 소프트 타깃
{const s=sl('3. 소프트 타깃, M1, M2: 로스를 더하니 오히려 떨어졌다','Validation 122,404문제  |  seed 42  |  c3 비중 1  |  λ 0.1, ε 0.1',
`쏠림을 줄이려고 첫 번째로 해 본 것은 소프트 타깃입니다. 정답 코드의 번호를 맞히는 로스를 더하고, 비슷한 코드에도 확률을 조금 나눠 줬습니다. 그런데 4% 정도 떨어졌습니다.
비슷한 코드를 높인 것이 문제였을까 해서, M1은 먼 코드에 더 주고, M2는 가까운 10%를 뺐습니다. 결과는 거의 같았습니다.
가장 흔한 c3를 가진 후보를 고르는 비율도 33.5%에서 37% 정도로 오히려 커졌습니다.
더한 로스가 정답 코드만 맞히게 하니까, Train에서 자주 정답이던 코드를 더 자주 올렸기 때문으로 해석합니다.

[질문 대비] 소프트 타깃은 λ 6개를 seed 3개로 돌렸습니다. λ 0.1의 3개 평균은 24.33%이고, 가장 높은 λ 0.001은 27.87%로 기준 27.94%와 거의 같습니다. λ 0.001의 Test는 28.99%로 기준보다 0.12% 높은데, seed에 따라 흔들리는 정도 0.20보다 작습니다.`);
tbl(s,[['','다른 코드에 확률을 나눠 주는 방법'],['소프트 타깃','정답과 가까운 코드일수록 많이'],['M1','정답과 먼 코드일수록 많이'],['M2','가장 가까운 10%는 0, 나머지는 똑같이']],{x:.5,y:1.32,w:9,colW:[1.6,7.4],rowH:.27,fs:11,left:true,n:'방법 표'});
const L=['기준','소프트 타깃','M1','M2'],K=['9AA3B2','2456B8','2456B8','2456B8'];
T(s,'Top-1 (%)',.5,2.52,4.2,.25,{fontSize:12,bold:true});
bar(s,[{name:'Top-1',labels:L,values:[27.93,23.83,23.78,23.84]}],{x:.4,y:2.72,w:4.4,h:1.58,chartColors:K,valAxisMinVal:20,valAxisMaxVal:30,valAxisMajorUnit:5,barGapWidthPct:70,showLegend:false,altText:'Top-1'});
T(s,'가장 흔한 c3 후보를 1등으로 고른 비율 (%)',5.1,2.52,4.4,.25,{fontSize:12,bold:true});
bar(s,[{name:'쏠림',labels:L,values:[33.45,37.45,37.19,37.24]}],{x:5.0,y:2.72,w:4.5,h:1.58,chartColors:K,valAxisMinVal:20,valAxisMaxVal:40,valAxisMajorUnit:10,barGapWidthPct:70,showLegend:false,altText:'쏠림'});
T(s,'두 그래프 모두 세로축은 20%부터. 그 후보가 실제 정답인 비율은 21.40%',.5,4.32,9,.22,{fontSize:10,color:SUB});
key(s,[b('성능은 떨어지고, 쏠림은 오히려 커졌다. '),r('자주 나온 코드를 더 올리기 때문 (해석)')]);nxt(s,'이 로스를 빼고, 1등으로 잘못 고른 오답을 직접 내려 본다');}

// 5 M4
{const s=sl('4. M4: 점수가 가장 높은 오답을 내려도 오르지 않았다','Validation 122,404문제  |  Top-1 (%)  |  c3 비중 1  |  그래프는 seed 42, 표는 seed 3개',
`M4는 점수가 가장 높은 오답 하나를 골라 직접 내리는 로스입니다. 정답 점수가 최고 오답 점수보다 m만큼 앞설 때까지 벌점을 줍니다. 뮤는 그 벌점의 세기입니다.
seed 42 하나에서는 최대 0.34% 높았지만, seed 3개를 다 돌린 뮤 0.3, m 0.5는 세 seed 모두 기준보다 낮았고 평균은 0.26% 낮았습니다.
기준 로스가 이미 점수가 높은 오답을 더 세게 내리고 있어서, M4가 더해 준 것이 적었기 때문으로 해석합니다.

쏠림도 줄지 않았습니다. seed 42에서 가장 흔한 c3를 가진 후보를 고른 비율이 기준 33.45%, 뮤 0.1은 33.84%, 0.3은 34.88%, 1은 35.64%입니다.

[질문 대비] c3 비중을 0.25로 줄여도 기준 29.73%, M4 29.59%로 0.14% 낮습니다.
[발표 전 확인] 나머지 4개 설정의 seed 123, 2026 결과가 나오면 이 장의 그래프와 표를 seed 3개 평균으로 바꿉니다.`);
box(s,.5,1.32,9,.42,BG,'로스 식');T(s,[b('L = L_rank + μ × max(0, m − (정답 점수 − 최고 오답 점수))'),r('     μ: 벌점의 세기,  m: 앞서야 하는 점수 차이',{color:SUB,fontSize:11})],.7,1.32,8.6,.42,{valign:'middle',fontSize:12.5});
T(s,'seed 42에서 5가지 설정',.5,1.86,5,.25,{fontSize:12,bold:true});
bar(s,[{name:'Top-1',labels:['기준','μ 0.3\nm 0.5','μ 0.3\nm 1','μ 0.3\nm 2','μ 0.1\nm 0.5','μ 1\nm 0.5'],values:[27.93,27.88,28.12,28.27,27.85,27.67]}],{x:.4,y:2.08,w:4.9,h:2.25,chartColors:['9AA3B2','2456B8','2456B8','2456B8','2456B8','2456B8'],valAxisMinVal:26,valAxisMaxVal:29,valAxisMajorUnit:1,barGapWidthPct:55,showLegend:false,altText:'seed 42의 M4 설정별 Top-1'});
T(s,'세로축은 26%부터',.5,4.32,3,.2,{fontSize:10,color:SUB});
T(s,'seed 3개를 다 돌린 μ 0.3, m 0.5',5.6,1.86,3.9,.25,{fontSize:12,bold:true});
tbl(s,[['seed','42','123','2026','평균'],['기준','27.93','27.50','28.39','27.94'],['M4','27.88','26.93','28.24','27.68'],['차이','−0.05','−0.57','−0.15','−0.26']],{x:5.6,y:2.18,w:3.9,colW:[.8,.75,.75,.8,.8],rowH:.33,hi:{1:[4],2:[4],3:[4]},n:'M4 seed별 표'});
T(s,'나머지 4개 설정은 seed 123, 2026 학습 중 (12월 30일)',5.6,3.58,3.9,.22,{fontSize:10,color:SUB});
T(s,[b('쏠림도 줄지 않았다 '),r('(seed 42): 가장 흔한 후보를 고른 비율이 기준 33.45%, μ 0.3은 34.88%')],5.6,3.86,3.9,.5,{fontSize:12});
key(s,[b('해석: '),r('기준 로스가 이미 점수 높은 오답을 더 세게 내리고 있어서, M4가 더해 준 것이 적다.')]);nxt(s,'로스 말고, 모델에 넣는 벡터를 바꿔 본다');}

// 4 선행 연구
{const s=sl('5. 로스 대신 벡터: 선행 연구는 코드북 벡터로 올랐다','nDCG@10 (높을수록 좋음)  |  아마존 상품 데이터, 전체 상품 중에서 고르는 문제라 우리 Top-1과 바로 비교할 수 없음',
`로스를 바꾸는 방법은 효과가 없어서, 모델에 넣는 벡터를 바꾸는 쪽을 봤습니다. 코드북 벡터를 쓴 선행 연구 두 편입니다.
TIGER 같은 기존 방법은 SID 번호만 가져오고, 번호의 벡터는 랜덤에서 새로 배웁니다. 그러면 코드북이 갖고 있던 내용 정보를 잃습니다.
DECOR는 코드북 벡터를 고정해 두고, 번호마다 새로 배우는 벡터를 하나 더 만들어 섞습니다. 코드북을 섞는 것만 더해도 TIGER보다 4.9에서 6.5% 올랐고, 전체 방법은 7.6에서 11.3% 올랐습니다.
MME-SID는 SID 벡터를 코드북에서 시작합니다. Beauty 데이터에서 랜덤 시작보다 약 10% 올랐습니다.
우리 실험 1은 MME-SID처럼 시작만 코드북으로, 실험 2는 DECOR처럼 고정하는 방식을 단순하게 만들어 본 것입니다.

[질문 대비] 여기의 %는 모두 상대 비율입니다. MME-SID의 랜덤 값 0.051은 논문 그래프에서 읽은 어림값입니다. DECOR의 전체 방법에는 문맥에 따라 벡터를 섞는 장치가 더 있고, MME-SID는 클릭, 글, 이미지로 SID를 3벌 만들어 Llama3-8B에 넣습니다. 우리는 이 부분을 넣지 않고 코드북의 효과만 봤습니다.`);
const H=(x,w,t,c,f,d)=>{s.addShape('roundRect',{x,y:1.32,w,h:.4,rectRadius:.06,fill:{color:c},line:{color:c,width:0},objectName:t});T(s,t,x+.15,1.32,w-.3,.4,{bold:true,fontSize:14,color:W,valign:'middle'});box(s,x,1.8,w,.62,f);T(s,d,x+.15,1.8,w-.3,.62,{fontSize:12,valign:'middle'})};
H(.5,5.3,'DECOR (SIGIR 2026): 고정',O,C.accent6,'고정한 코드북 벡터와 새로 배우는 벡터를 섞어서 사용');
H(6.1,3.4,'MME-SID (CIKM 2025): 시작만',B,C.accent5,'SID 벡터를 랜덤 대신 코드북에서 시작하고 계속 학습');
const L=['Scientific','Instrument','Game'],N={dataLabelFormatCode:'0.000',valAxisLabelFormatCode:'0.00',valAxisMinVal:0,valAxisMaxVal:.06,valAxisMajorUnit:.02};
bar(s,[{name:'TIGER (랜덤)',labels:L,values:[.0231,.0308,.0471]},{name:'+ 코드북 섞기',labels:L,values:[.0246,.0323,.0501]},{name:'DECOR 전체',labels:L,values:[.0257,.0339,.0507]}],{x:.4,y:2.47,w:5.45,h:1.8,...N,chartColors:['9AA3B2','E3A35A','C46A00'],barGapWidthPct:45,dataLabelFontSize:9,showLegend:true,legendPos:'t',legendFontSize:10,altText:'DECOR 결과 nDCG@10'});
bar(s,[{name:'nDCG@10',labels:['랜덤에서 시작','코드북에서 시작'],values:[.051,.057]}],{x:6.0,y:2.47,w:3.55,h:1.8,...N,valAxisMaxVal:.07,chartColors:['9AA3B2','2456B8'],barGapWidthPct:80,showLegend:false,altText:'MME-SID 랜덤 0.051, 코드북 0.057'});
T(s,'TIGER보다 코드북 섞기 +4.9~6.5%, 전체 +7.6~11.3% (상대 비율)',.5,4.29,5.4,.22,{fontSize:10,color:SUB});
T(s,'Beauty 데이터, 약 +10%. 0.051은 그래프에서 읽은 값',6.1,4.29,3.5,.22,{fontSize:10,color:SUB});
key(s,[b('두 논문 모두 '),r('코드를 만들 때 배운 내용 정보를 버리지 않았더니 성능이 올랐다.')]);nxt(s,'우리도 해 보자. MME-SID처럼 시작만(실험 1), DECOR처럼 고정(실험 2)');}

// 5 방법
{const s=sl('5-1. 코드북 실험: c2, c3 벡터를 기사 내용에서 가져온다','읽은 기사를 넣을 때와 후보 점수를 계산할 때, 두 곳 모두 같은 방식으로 바꿈',
`코드북 실험입니다. 지금 모델은 코드의 벡터를 랜덤에서 시작합니다. 그래서 RQ-VAE가 배운 내용 정보를 Transformer가 쓰지 못합니다.
실험 1은 코드북 벡터에서 시작하고 계속 학습합니다. 실험 2는 코드북 벡터를 고정하고, 모든 코드가 같이 쓰는 변환 W만 학습합니다.
c1은 카테고리라 코드북이 없어서 세 모델 모두 랜덤에서 시작합니다.
앞 장의 DECOR는 새로 배우는 벡터를 하나 더 섞지만, 우리 실험 2에는 넣지 않았습니다. 코드북을 고정한 효과만 보기 위해서입니다.

[질문 대비] 차원은 256으로 맞췄습니다. c2 중심은 768차원이라 PCA로 줄였고, c3 코드북은 128차원이라 0을 채워 늘렸습니다. 그다음 둘 다 회전하고 크기를 맞췄습니다.`);
const X=[.5,3.6,6.7],w=2.8,D=[['기준','랜덤에서 시작','코드마다 벡터를 학습',G,BG,'드문 코드는 거의 못 배움'],['실험 1: 시작만','코드북 벡터에서 시작','코드마다 벡터를 계속 학습',B,C.accent5,'출발점만 좋아져도 오르는가?'],['실험 2: 고정','코드북 벡터를 고정','같이 쓰는 변환 W만 학습',O,C.accent6,'내용을 끝까지 지키면 오르는가?']];
D.forEach((d,i)=>{const x=X[i];s.addShape('roundRect',{x,y:1.4,w,h:.46,rectRadius:.06,fill:{color:d[3]},line:{color:d[3],width:0},objectName:d[0]});T(s,d[0],x,1.4,w,.46,{align:'center',valign:'middle',bold:true,fontSize:15,color:i?W:INK});
box(s,x,2.0,w,.62,d[4]);T(s,d[1],x,2.0,w,.62,{align:'center',valign:'middle',bold:true});
s.addShape('downArrow',{x:x+w/2-.12,y:2.68,w:.24,h:.24,fill:{color:G},line:{color:G,width:0},objectName:'화살표'});
box(s,x,2.98,w,.62,d[4]);T(s,d[2],x,2.98,w,.62,{align:'center',valign:'middle',bold:true});
T(s,d[5],x,3.7,w,.3,{align:'center',fontSize:12,color:SUB});});
T(s,'코드북 벡터: c2는 미리 정한 주제 묶음의 중심, c3는 SID를 만든 RQ-VAE의 코드북. c1은 모두 랜덤에서 시작. 나머지 설정은 기준과 같음',.5,4.12,9,.36,{fontSize:10.5,color:SUB});
key(s,[b('둘의 차이: '),r('실험 1은 코드마다 따로 배우고, 실험 2는 모든 코드가 W를 같이 쓴다.')]);nxt(s,'드문 코드도 내용을 알고 시작하면 쏠림이 줄고 성능이 오르는지 본다');}

// 결과
const res=(title,cond,v,seeds,k,min,max,note,n,extra)=>{const s=sl(title,cond,note);
T(s,'Top-1 (%), seed 3개 평균',.5,1.32,4,.25,{fontSize:12,bold:true});
bar(s,[{name:'Top-1',labels:v.map(q=>q[0]),values:v.map(q=>q[1])}],{x:.4,y:1.55,w:4.5,h:2.72,chartColors:v.map(q=>q[2]),valAxisMinVal:min,valAxisMaxVal:max,valAxisMajorUnit:1,barGapWidthPct:60,showLegend:false,altText:v.map(q=>q[0]+' '+q[1]).join(', ')});
T(s,`세로축은 ${min}%부터`,.5,4.3,3,.2,{fontSize:10,color:SUB});
T(s,'seed별 값',5.2,1.32,4,.25,{fontSize:12,bold:true});
tbl(s,seeds,{x:5.2,y:1.65,w:4.3,colW:[.9,.67,.67,.68,.68,.7],rowH:.4,fs:12,hi:Object.fromEntries(seeds.map((q,i)=>[i,[4,5]])),n:'seed별 표'});
T(s,extra,5.2,1.65+.4*seeds.length+.15,4.3,.7,{fontSize:12});
key(s,k);nxt(s,n);};
res('5-2. Validation: 실험 1, 2 모두 기준보다 높다','Validation 122,404문제  |  seed 42, 123, 2026  |  c3 비중 1',[['기준',27.94,'9AA3B2'],['실험 1',28.86,'2456B8'],['실험 2',28.92,'C46A00']],
[['','42','123','2026','평균','차이'],['기준','27.93','27.50','28.39','27.94',''],['실험 1','28.77','29.02','28.80','28.86','+0.92'],['실험 2','28.80','28.72','29.23','28.92','+0.98']],
[b('seed 3개에서 모두 기준보다 높다. '),r('로스를 바꾼 실험에서는 없던 결과다.')],26,30,
`코드북 실험의 Validation 결과입니다. 기준이 27.94%, 실험 1이 28.86%, 실험 2가 28.92%입니다. seed 3개에서 모두 기준보다 높았습니다.
로스를 바꾼 실험 중에는 seed 3개에서 모두 오른 것이 없었습니다.`,'Test에서도 같은지 확인한다','실험 1과 실험 2의 평균 차이는 0.06%로 거의 같다.');
res('5-3. Test: 두 실험 모두 기준과 NAML보다 높다','Test 122,524문제  |  seed 42, 123, 2026  |  c3 비중 1',[['기준',28.87,'9AA3B2'],['NAML',29.37,'C3CAD6'],['실험 1',30.13,'2456B8'],['실험 2',30.82,'C46A00']],
[['','42','123','2026','평균','차이'],['기준','28.65','29.04','28.93','28.87',''],['NAML','29.45','29.73','28.94','29.37','+0.50'],['실험 1','30.33','30.17','29.89','30.13','+1.26'],['실험 2','31.19','31.10','30.18','30.82','+1.95']],
[b('기준은 NAML보다 낮았지만, '),r('코드북 벡터를 쓰니 두 실험 모두 NAML을 넘었다.')],27,32,
`Test 결과입니다. 기준은 28.87%로 NAML 29.37%보다 낮았는데, 실험 1은 30.13%, 실험 2는 30.82%로 NAML보다 높아졌습니다. seed 3개에서 모두 기준보다 높았습니다.

[질문 대비] AUC, MRR, nDCG@5도 두 실험 모두 기준보다 높습니다. AUC는 기준 0.6022, 실험 1 0.6116, 실험 2 0.6173이고, NAML은 0.6058입니다.`,'처음 문제였던 쏠림이 줄었는지 확인한다','차이는 기준과 비교한 값');

// 쏠림
{const s=sl('5-4. 실험 2는 흔한 코드로 쏠리는 것을 크게 줄였다','Test  |  seed 3개 평균  |  c3 비중 1',
`처음 진단에서 문제였던 쏠림이 줄었는지 봤습니다.
왼쪽은 가장 흔한 c3를 가진 후보를 1등으로 고른 비율입니다. 실제 정답은 22.5%이고, 기준은 34.8%, 실험 1은 34.5%, 실험 2는 27.4%입니다. 실제보다 더 고른 정도가 기준 12.3%에서 실험 2는 4.9%로 줄었습니다. 실험 1은 12.0%로 거의 그대로입니다.
오른쪽은 정답이 드문 문제와 흔한 문제로 나눈 Top-1입니다. 실험 2는 드문 문제가 12.0%에서 23.1%로 두 배 가까이 올랐고, 흔한 문제는 34.6%에서 33.4%로 조금 낮아졌습니다. 실험 1은 흔한 문제에서 34.6%에서 35.9%로 올랐습니다.
해석하면, 실험 2는 모든 코드가 변환 W를 같이 써서 드문 코드도 흔한 코드에서 배운 것을 쓸 수 있습니다. 실험 1은 코드마다 계속 학습하기 때문에, 자주 나온 코드가 더 많이 배우고 쏠림도 다시 생긴 것으로 보입니다.

[질문 대비] Validation에서도 같은 모양입니다. 실제보다 더 고른 정도는 기준 12.9%, 실험 1 11.3%, 실험 2 6.6%입니다. 드문 문제의 Top-1은 12.5, 12.8, 23.7%, 흔한 문제는 32.7, 33.9, 30.5%입니다.`);
T(s,'가장 흔한 c3 후보를 1등으로 고른 비율 (%)',.5,1.32,4.3,.25,{fontSize:12,bold:true});
s.addChart('bar',[{name:'비율',labels:['실제 정답','기준','실험 1','실험 2'],values:[22.5,34.8,34.5,27.4]}],{x:.4,y:1.58,w:4.3,h:2.65,barDir:'col',showValue:true,dataLabelPosition:'outEnd',dataLabelFormatCode:'0.0',valAxisLabelFormatCode:'0',...ax,chartColors:['1E7F4F','9AA3B2','2456B8','C46A00'],valAxisMinVal:0,valAxisMaxVal:40,valAxisMajorUnit:10,barGapWidthPct:55,showLegend:false,altText:'실제 정답 22.5, 기준 34.8, 실험 1 34.5, 실험 2 27.4'});
T(s,'실제 정답(초록)에 가까울수록 쏠림이 적음',.5,4.26,4.3,.22,{fontSize:10,color:SUB});
T(s,'정답 c3가 드문 문제, 흔한 문제의 Top-1 (%)',5.0,1.32,4.5,.25,{fontSize:12,bold:true});
const L=['드문 문제 (25.4%)','흔한 문제 (74.6%)'];
s.addChart('bar',[{name:'기준',labels:L,values:[11.95,34.64]},{name:'실험 1',labels:L,values:[13.27,35.87]},{name:'실험 2',labels:L,values:[23.14,33.44]}],{x:4.9,y:1.58,w:4.65,h:2.65,barDir:'col',showValue:true,dataLabelPosition:'outEnd',dataLabelFormatCode:'0.00',valAxisLabelFormatCode:'0',...ax,dataLabelFontSize:10,chartColors:['9AA3B2','2456B8','C46A00'],valAxisMinVal:0,valAxisMaxVal:40,valAxisMajorUnit:10,barGapWidthPct:50,showLegend:true,legendPos:'t',altText:'드문 문제와 흔한 문제의 Top-1'});
T(s,'드문 문제: Train에서 정답이었던 횟수 100번 미만',5.0,4.26,4.5,.22,{fontSize:10,color:SUB});
key(s,[b('실험 2는 쏠림이 줄고 드문 문제가 올랐다. '),r('실험 1은 쏠림은 그대로이고 흔한 문제에서 올랐다.')]);nxt(s,'쏠림은 주로 c3 점수에서 온다. c3 점수의 비중을 줄여 본다');}

// c3
{const s=sl('6. c3 비중: 빼는 것보다 약하게라도 쓰는 것이 낫다','Validation 122,404문제  |  Top-1 (%)  |  seed 3개 평균  |  학습이 끝난 뒤 c3 점수에 곱하는 비중만 바꿈',
`지금까지는 c1, c2, c3 점수를 그대로 더했습니다. 여기서는 학습이 끝난 모델에서 c3 점수에 곱하는 비중만 바꿨습니다.
c3를 아예 빼는 것보다 0.25만큼 더하면 세 모델 모두 0.7에서 1.0% 올랐습니다. 그대로 1을 곱한 것보다도 높습니다.
Test에서 비중 0.25로 재면 기준도 30.48%로 오르지만, 실험 1은 31.27%, 실험 2는 31.61%로 여전히 기준보다 높습니다. 즉 코드북의 효과는 비중을 줄여도 남아 있습니다.
가장 흔한 c3 후보를 고른 비율도 기준은 34.8%에서 28.5%로, 실험 2는 27.4%에서 25.2%로 줄었습니다. 실제 정답은 22.5%입니다.

[질문 대비] c1을 1로 두고 c2와 c3 비중을 72가지로 바꿔 봤는데, Validation에서 가장 높은 1 : 0.75 : 0.25도 Test에서는 1 : 1 : 0.25와 차이가 0.04% 안쪽이었습니다. 비중 0.25는 12월 진단 때 Test에서도 본 값입니다.
[질문 대비] Test에서 비중 0일 때는 c2 비중을 Validation에서 가장 높았던 0.75로 맞췄습니다. NAML에는 이런 비중 조절을 하지 않았습니다.`);
const L=['0 (안 씀)','0.25','1 (그대로)'];
bar(s,[{name:'기준',labels:L,values:[28.92,29.73,27.94]},{name:'실험 1',labels:L,values:[29.38,30.41,28.86]},{name:'실험 2',labels:L,values:[29.42,30.16,28.92]}],{x:.4,y:1.3,w:5.6,h:3.0,chartColors:['9AA3B2','2456B8','C46A00'],valAxisMinVal:27,valAxisMaxVal:31,valAxisMajorUnit:1,barGapWidthPct:40,dataLabelFontSize:10,showLegend:true,legendPos:'t',altText:'c3 비중별 Validation Top-1'});
T(s,'가로축은 c3 비중. 세로축은 27%부터',.5,4.3,5,.2,{fontSize:10,color:SUB});
T(s,'Test에서 재면 (%)',6.3,1.45,3.2,.25,{fontSize:12,bold:true});
tbl(s,[['c3 비중','0','0.25','1'],['기준','29.29','30.48','28.87'],['실험 1','29.67','31.27','30.13'],['실험 2','29.82','31.61','30.82']],{x:6.3,y:1.78,w:3.2,colW:[.95,.75,.75,.75],rowH:.33,hi:{1:[2],2:[2],3:[2]},n:'Test c3 비중 표'});
T(s,'Test, seed 3개 평균. 비중 0일 때 c2 비중은 0.75 (Validation에서 가장 높은 값)',6.3,3.17,3.2,.4,{fontSize:10,color:SUB});
T(s,[nl('0.25에서도 실험 1은 +0.79%, 실험 2는 +1.13%로 기준보다 높다.',{fontSize:12}),r('쏠림: 기준 34.8 → 28.5%로 줄었다.',{fontSize:12})],6.3,3.58,3.2,.75,{fontSize:12});
key(s,[b('c3는 필요하지만, 아직 그대로 다 쓰면 손해다. '),r('Validation과 Test 모두 셋 중 0.25가 가장 높다.')]);}

// 정리
{const s=sl('정리: 로스보다 코드의 벡터를 바꾸는 것이 효과가 있었다','Top-1, 같은 조건의 기준과 비교한 차이  |  seed 3개 평균',
`정리하겠습니다.
첫째, 로스를 바꾼 소프트 타깃과 M4는 효과가 없었습니다.
둘째, 코드의 벡터를 코드북으로 바꾼 두 실험은 Validation과 Test 모두에서, seed 3개 전부 기준보다 높았습니다. c3 비중을 0.25로 줄여도 마찬가지입니다.
셋째, 두 실험은 오른 곳이 다릅니다. 실험 1은 흔한 코드, 실험 2는 드문 코드에서 올랐습니다. 처음 문제였던 쏠림을 줄인 것은 실험 2입니다.
한계도 있습니다. 비중 0.25의 Validation에서는 실험 1이, Test에서는 실험 2가 더 높아서 어느 쪽이 낫다고 정하기 어렵습니다. 또 SID는 seed 42로 한 번만 만든 것이라, SID를 다시 만들어도 같은지는 확인하지 않았습니다.`);
tbl(s,[['','바꾼 것','Validation\n비중 1','Test\n비중 1','Test\n비중 0.25','분석'],['소프트 타깃 (λ 0.1)','로스','−3.61%','안 잼','안 잼','흔한 코드로 더 쏠림'],['M4 (μ 0.3, m 0.5)','로스','−0.26%','안 잼','안 잼','기준 로스와 하는 일이 겹침 (해석)'],['실험 1','벡터의 시작점','+0.92%','+1.26%','+0.79%','쏠림은 그대로, 흔한 코드에서 오름'],['실험 2','벡터 고정, W만 학습','+0.98%','+1.95%','+1.13%','쏠림이 줄고, 드문 코드에서 오름']],{x:.5,y:1.32,w:9,colW:[1.75,1.65,1.05,.9,.95,2.7],rowH:[.5,.36,.36,.36,.36],fs:11.5,hi:{3:[2,3,4],4:[2,3,4]},n:'정리 표'});
box(s,.5,3.45,4.4,1.15,C.accent5,'알게 된 것');T(s,[nl('알게 된 것',{bold:true}),r('코드를 만들 때 배운 내용 정보를 추천 모델까지 이어 주면, 같은 SID로도 성능이 오른다.',{fontSize:12})],.7,3.45,4.05,1.15,{valign:'middle'});
box(s,5.1,3.45,4.4,1.15,BG,'한계');T(s,[nl('한계',{bold:true}),nl('실험 1과 2 중 어느 쪽이 나은지는 아직 불분명하다.',{fontSize:12}),r('SID는 한 번(seed 42)만 만들었다.',{fontSize:12})],5.3,3.45,4.1,1.15,{valign:'middle'});
T(s,'남은 것: M4의 나머지 4개 설정을 seed 3개로 확인하는 중 (12월 30일)',.5,4.75,9,.3,{fontSize:12,color:SUB});}
(async()=>{const f='랩미팅_코드북실험_1231.pptx';await p.writeFile({fileName:f});await applyTheme(f,THEME);const J=require('jszip'),fs=require('fs');const z=await J.loadAsync(fs.readFileSync(f));for(const n of Object.keys(z.files).filter(n=>/^ppt\/theme\/theme\d+\.xml$/.test(n))){const t=await z.file(n).async('string');z.file(n,t.replace(/<a:ea typeface="[^"]*"/g,`<a:ea typeface="${F}"`))}for(const n of Object.keys(z.files))if(z.files[n].dir)delete z.files[n];fs.writeFileSync(f,await z.generateAsync({createFolders:false,type:'nodebuffer',compression:'DEFLATE'}));require('fs').writeFileSync('raw.html',X_.html());console.log('ok')})();
