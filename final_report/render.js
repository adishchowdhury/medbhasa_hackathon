// Render with Chromium (HarfBuzz shaping => correct Bengali).
//   node render.js png <in.html> <out.png> <width> <height> <scale>
//   node render.js pdf <in.html> <out.pdf>
const { chromium } = require('playwright');
(async () => {
  const [mode, src, out, w, h, scale] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage(mode === 'png'
    ? { viewport: { width: +w, height: +h }, deviceScaleFactor: +(scale || 2) } : {});
  await page.goto('file://' + require('path').resolve(src), { waitUntil: 'load' });
  await page.evaluate(() => document.fonts.ready);
  if (mode === 'png') {
    await page.screenshot({ path: out, clip: { x: 0, y: 0, width: +w, height: +h } });
  } else {
    await page.pdf({ path: out, format: 'A4', printBackground: true, preferCSSPageSize: true,
      displayHeaderFooter: true, headerTemplate: '<span></span>',
      footerTemplate: '<div style="width:100%;font-size:8px;color:#777;font-family:Noto Sans;padding:0 18mm;display:flex;justify-content:space-between">' +
        '<span>Team JUSL Health Home · MedBhasha (COMSYS Hackathon-8) · Final report</span>' +
        '<span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>',
      margin: { top: '16mm', bottom: '18mm', left: '17mm', right: '17mm' } });
  }
  await browser.close();
})();
