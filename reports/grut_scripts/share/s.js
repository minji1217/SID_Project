const {chromium}=require('playwright');(async()=>{const b=await chromium.launch();const p=await b.newPage();
p.on('requestfailed',r=>console.log('FAIL',r.url().slice(0,90),r.failure().errorText));
const r=await p.goto('https://chatgpt.com/share/6b33195a-41ec-83ee-ae93-00a219ebce15',{waitUntil:'domcontentloaded',timeout:30000}).catch(e=>console.log(e.message));
await p.waitForTimeout(8000);console.log(r&&r.status(),p.url(),await p.title());const t=await p.evaluate(()=>document.body.innerText);require('fs').writeFileSync('t.txt',t);console.log(t.length,t.slice(0,500));await b.close()})()
