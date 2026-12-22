// Single-process harness: static server + Playwright wall test + flicker diff.
import { chromium } from 'playwright';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';

const root = process.cwd();
const mime = { '.html': 'text/html', '.js': 'text/javascript', '.frag': 'text/plain', '.vert': 'text/plain', '.css': 'text/css', '.png': 'image/png', '.jpg': 'image/jpeg', '.mdl': 'application/octet-stream' };
const server = http.createServer((req, res) => {
  let rel = decodeURIComponent(req.url.split('?')[0]);
  if (rel === '/' || rel === '') rel = '/index.html';
  const p = path.join(root, rel);
  if (!p.startsWith(root)) { res.writeHead(403); return res.end(); }
  fs.readFile(p, (e, d) => {
    if (e) { res.writeHead(404); return res.end('not found'); }
    res.writeHead(200, { 'Content-Type': mime[path.extname(p)] || 'application/octet-stream' });
    res.end(d);
  });
});
const PORT = Number(process.env.PORT) || 8080;
await new Promise((r) => server.listen(PORT, '127.0.0.1', r));
console.log(`SERVER UP on http://127.0.0.1:${PORT}`);

const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
const page = await browser.newPage({ viewport: { width: 320, height: 200 } });
page.on('pageerror', (e) => console.log('PAGE EXC', e.message));
page.on('console', (m) => { if (m.type() === 'error') console.log('PAGE ERR', m.text()); });
page.on('requestfailed', (r) => console.log('PAGE REQFAIL', r.url()));
page.on('response', (r) => { if (r.status() >= 400) console.log('PAGE HTTP', r.status(), r.url()); });
await page.goto(`http://127.0.0.1:${PORT}/`, { waitUntil: 'load' });
console.log('HTML-TITLE', await page.title(), 'HTML-LEN', (await page.content()).length);
await page.waitForTimeout(3000);
console.log('BOOT-STATUS', JSON.stringify(await page.evaluate(() => ({
  canvasW: document.getElementById('gl-canvas') ? document.getElementById('gl-canvas').width : null,
  canvasH: document.getElementById('gl-canvas') ? document.getElementById('gl-canvas').height : null,
  clientW: document.getElementById('gl-canvas') ? document.getElementById('gl-canvas').clientWidth : null,
  loadingStatus: document.getElementById('loading-status') ? document.getElementById('loading-status').textContent : null,
  pct: document.getElementById('loading-pct') ? document.getElementById('loading-pct').textContent : null,
}))));
await page.waitForFunction(() => {
  const c = document.getElementById('gl-canvas');
  return c && c.width > 0;
}, { timeout: 120000 });
await page.waitForTimeout(7000);

async function setRange(id, v) {
  await page.evaluate(([id, v]) => {
    const el = document.getElementById(id);
    el.value = String(v);
    el.dispatchEvent(new Event('input', { bubbles: true }));
  }, [id, v]);
}

async function diffFrames(label, n = 8) {
  const bufs = [];
  for (let i = 0; i < n; i++) { bufs.push(await page.screenshot()); await page.waitForTimeout(150); }
  const res = await page.evaluate(async (b64s) => {
    const load = (b64) => new Promise((res) => { const img = new Image(); img.onload = () => res(img); img.src = 'data:image/png;base64,' + b64; });
    const imgs = await Promise.all(b64s.map(load));
    const cv = document.createElement('canvas');
    cv.width = imgs[0].width; cv.height = imgs[0].height;
    const ctx = cv.getContext('2d');
    const getData = (img) => { ctx.clearRect(0, 0, cv.width, cv.height); ctx.drawImage(img, 0, 0); return ctx.getImageData(0, 0, cv.width, cv.height).data; };
    const out = [];
    let prev = getData(imgs[0]);
    for (let i = 1; i < imgs.length; i++) {
      const cur = getData(imgs[i]);
      let sum = 0, changed = 0;
      for (let p = 0; p < cur.length; p += 4) {
        const d = Math.abs(cur[p] - prev[p]) + Math.abs(cur[p + 1] - prev[p + 1]) + Math.abs(cur[p + 2] - prev[p + 2]);
        sum += d; if (d > 8) changed++;
      }
      out.push({ mean: +(sum / (cur.length / 4)).toFixed(2), changedPct: +(changed / (cur.length / 4)).toFixed(3) });
      prev = cur;
    }
    return out;
  }, bufs.map((b) => b.toString('base64')));
  console.log(label, JSON.stringify(res));
  return res;
}

fs.mkdirSync('repro-shadows', { recursive: true });

// 1. Baseline flicker (temporal ON) vs 7.5-18.9.
const base = await diffFrames('baseline-temporal-ON');
const baseMean = base.map((d) => d.mean);
console.log('BASELINE-RANGE', JSON.stringify([Math.min(...baseMean), Math.max(...baseMean)]));

// 2. Wall leak still: cache on.
await page.screenshot({ path: 'repro-shadows/wall-check-cache-on.png' });

// 3. Sun sweep: stale cache must re-bake via the new uCacheSunDir stamp.
await setRange('ctrl-sun-elevation', 12);
await page.waitForTimeout(600);
const rebakeFrames = [];
for (let i = 0; i < 10; i++) {
  const buf = await page.screenshot();
  rebakeFrames.push(buf);
  await page.waitForTimeout(200);
}
fs.writeFileSync('repro-shadows/rebake-0.png', rebakeFrames[0]);
fs.writeFileSync('repro-shadows/rebake-last.png', rebakeFrames[9]);
const luma = await page.evaluate(async (b64s) => {
  const load = (b64) => new Promise((res) => { const img = new Image(); img.onload = () => res(img); img.src = 'data:image/png;base64,' + b64; });
  const imgs = await Promise.all(b64s.map(load));
  const cv = document.createElement('canvas');
  cv.width = imgs[0].width; cv.height = imgs[0].height;
  const ctx = cv.getContext('2d');
  return imgs.map((img) => {
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.drawImage(img, 0, 0);
    const d = ctx.getImageData(0, 0, cv.width, cv.height).data;
    let s = 0;
    for (let p = 0; p < d.length; p += 4) s += 0.2126 * d[p] + 0.7152 * d[p + 1] + 0.0722 * d[p + 2];
    return +(s / (d.length / 4)).toFixed(1);
  });
}, rebakeFrames.map((b) => b.toString('base64')));
console.log('REBAKE-LUMA-SEQ', JSON.stringify(luma));

await page.waitForTimeout(1500);
await diffFrames('settled-after-sweep');
await page.screenshot({ path: 'repro-shadows/wall-check-low-sun.png' });

await setRange('ctrl-sun-elevation', 45);
await page.waitForTimeout(1500);
await diffFrames('settled-sun-45');
await page.screenshot({ path: 'repro-shadows/wall-check-sun-45.png' });

await browser.close();
server.close();
console.log('WALL_TEST_DONE');
process.exit(0);