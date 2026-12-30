const {chromium}=require('playwright');(async()=>{const b=await chromium.launch();const U='/root/.claude/uploads/2071a79a-269a-5b6b-b6de-dd3bc4ae0b23/';
for(const [n,f] of [['ex','37e5c63a-GRUT______T5________.html'],['doc','0ede7d22-GRUT___________.html']]){
for(const w of [390,1100]){const p=await b.newPage({viewport:{width:w,height:900}});await p.route('**/*',r=>r.request().url().startsWith('file:')?r.continue():r.abort());await p.goto('file://'+U+f);
const m=await p.evaluate(()=>({sw:document.documentElement.scrollWidth,h:document.documentElement.scrollHeight,first:document.querySelectorAll('h2').length}));console.log(n,w,JSON.stringify(m));
if(w==1100){const y=await p.evaluate(n=>{const e=[...document.querySelectorAll('*')].filter(x=>x.children.length<3&&/계층적으로 다시 K-means/.test(x.textContent)).pop();return e?e.getBoundingClientRect().top+scrollY:0},n);
const t=n+'.png';await p.screenshot({path:t,fullPage:true,clip:{x:0,y:Math.max(0,y-900),width:1100,height:2000}})}await p.close()}}await b.close()})()
