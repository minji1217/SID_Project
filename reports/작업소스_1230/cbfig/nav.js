const {chromium} = require('playwright');
(async () => {
  const b = await chromium.launch();
  for (const [w, h] of [[1000, 800], [400, 800]]) {
    const p = await b.newPage({viewport: {width: w, height: h}});
    await p.goto('file://' + process.argv[2]);
    await p.screenshot({path: 'n' + w + '.png'});
    let bad = 0;
    const L = await p.$$('nav.toc a');
    for (const a of L) {
      await p.evaluate(() => scrollTo(0, 0));
      await a.click();
      const id = (await a.getAttribute('href')).slice(1);
      const y = await p.evaluate(i => document.getElementById(i).getBoundingClientRect().top, id);
      const end = await p.evaluate(() => innerHeight + scrollY >= document.documentElement.scrollHeight - 2);
      if (Math.abs(y - 12) > 3 && !end) { bad++; console.log(id, y); }
    }
    await p.click('.totop', {timeout: 3000});
    console.log(w, '링크', L.length, '안 맞음', bad, '목차 위치', await p.evaluate(() => document.getElementById('top').getBoundingClientRect().top), '옆 넘침', await p.evaluate(() => document.documentElement.scrollWidth > innerWidth));
  }
  await b.close();
})();
