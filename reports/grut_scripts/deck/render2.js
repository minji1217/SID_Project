const {chromium}=require('playwright');(async()=>{const [,,html,pdf,png]=process.argv;const fs=require('fs');const b=await chromium.launch();const p=await b.newPage({viewport:{width:1280,height:800}});await p.goto('file://'+html);
let css='';for(const [w,n] of [[400,'400Regular'],[500,'500Medium'],[700,'700Bold'],[900,'900Black']]){const f=fs.readFileSync(`${__dirname}/fonts/package/${n}/NotoSansKR_${n}.ttf`).toString('base64');css+=`@font-face{font-family:"Noto Sans KR";font-weight:${w};src:url(data:font/ttf;base64,${f})}`}
await p.addStyleTag({content:css});await p.evaluate(()=>document.fonts.ready);await p.waitForTimeout(1500);
await p.screenshot({path:png,fullPage:true});await p.setViewportSize({width:390,height:800});console.log('mobile sw',await p.evaluate(()=>document.documentElement.scrollWidth));
await p.pdf({path:pdf,preferCSSPageSize:true,printBackground:true});await b.close()})()
