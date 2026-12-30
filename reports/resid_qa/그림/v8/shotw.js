const {chromium}=require('playwright');
(async()=>{const b=await chromium.launch();const p=await b.newPage({deviceScaleFactor:2,viewport:{width:1300,height:760}});
await p.goto('file://'+process.argv[2]);await p.waitForTimeout(300);
const e=await p.$('svg');await e.screenshot({path:process.argv[3]});await b.close();})();
