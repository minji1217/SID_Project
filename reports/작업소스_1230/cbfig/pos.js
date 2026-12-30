const {chromium}=require('playwright');(async()=>{const b=await chromium.launch();const p=await b.newPage({viewport:{width:1000,height:900}});await p.goto('file://'+process.argv[2]);
for(const a of process.argv.slice(3)){const [f,t]=a.split('=');await p.locator('section',{has:p.locator('h2',{hasText:t})}).first().screenshot({path:f+'.png'});}await b.close()})()
