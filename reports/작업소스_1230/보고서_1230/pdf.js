const {chromium} = require('playwright');
// 마지막 줄이 아주 짧은 문단은 자간을 조금 좁혀 앞줄로 붙인다.
(async () => {
  const b = await chromium.launch(); const p = await b.newPage();
  const errs = []; p.on('pageerror', e => errs.push(String(e))); p.on('requestfailed', r => errs.push('fail ' + r.url()));
  await p.emulateMedia({media: 'print'});
  await p.setViewportSize({width: Math.round((210 - 24) / 25.4 * 96), height: 1200}); // A4 - 좌우 여백 12mm
  await p.goto('file://' + process.argv[2]); await p.evaluate(() => document.fonts.ready); await p.waitForTimeout(800);
  const rep = await p.evaluate(() => {
    const lines = el => { const lh = parseFloat(getComputedStyle(el).lineHeight); return Math.round(el.getBoundingClientRect().height / lh); };
    const lastFrac = el => {
      const r = document.createRange(); r.selectNodeContents(el);
      const rs = [...r.getClientRects()].filter(x => x.width > 0); if (!rs.length) return 1;
      const bot = Math.max(...rs.map(x => x.bottom));
      const last = rs.filter(x => Math.abs(x.bottom - bot) < 4);
      const eb = el.getBoundingClientRect();
      return (Math.max(...last.map(x => x.right)) - eb.left) / eb.width;
    };
    const out = [];
    for (const el of document.querySelectorAll('main p, main li')) {
      if (el.querySelector('ul,ol')) continue;
      const n = lines(el); if (n < 2) continue;
      const f = lastFrac(el); if (f > 0.25) continue;
      let ok = false;
      for (let ls = -0.005; ls >= -0.03; ls -= 0.005) {
        el.style.letterSpacing = ls.toFixed(3) + 'em';
        if (lines(el) < n) { ok = true; out.push(['fixed', ls.toFixed(3), el.textContent.slice(0, 30)]); break; }
      }
      if (!ok) {
        outer: for (let ls = -0.01; ls >= -0.02; ls -= 0.01) for (let ws = -0.04; ws >= -0.1; ws -= 0.03) {
          el.style.letterSpacing = ls.toFixed(3) + 'em'; el.style.wordSpacing = ws.toFixed(2) + 'em';
          if (lines(el) < n) { ok = true; out.push(['fixed2', ls.toFixed(3), ws.toFixed(2), el.textContent.slice(0, 30)]); break outer; }
        }
      }
      if (!ok) { el.style.letterSpacing = ''; el.style.wordSpacing = ''; out.push(['short-left', f.toFixed(2), el.textContent.slice(0, 30)]); }
    }
    return out;
  });
  const fam = await p.evaluate(() => [...document.fonts].filter(f => f.status === 'loaded').map(f => f.family + ' ' + f.weight).slice(0, 3));
  await p.pdf({path: process.argv[3], format: 'A4', printBackground: true, preferCSSPageSize: true});
  console.log(JSON.stringify(rep, null, 0)); console.log('fonts', JSON.stringify(fam), 'errors', JSON.stringify(errs)); await b.close();
})();
