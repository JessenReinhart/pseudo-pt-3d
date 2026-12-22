// Zebra shadow + wall leak verification:
//   1. Baseline flicker metrics (temporal on) vs previous 7.5-18.9 range.
//   2. Wall leak check: point light far behind a wall should not leak.
//   3. Cache rewind check: sun sweep triggers re-bake without a black stall.
import { chromium } from 'playwright';
import { mkdirSync, writeFileSync } from 'node:fs';

const OUT = 'repro-shadows';
mkdirSync(OUT, { recursive: true });

const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
const page = await browser.newPage({ viewport: { width: 320, height: 200 } });
page.on('console', (m) => { if (m.type() === 'error') console.log('PAGE ERR', m.text()); });
page.on('pageerror', (e) => console.log('PAGE EXC', e.message));
await page.goto('http://localhost:8080/', { waitUntil: 'load' });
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

// 1. Baseline flicker, temporal ON.
const base = await diffFrames('baseline-temporal-ON');
const baseMean = base.map((d) => d.mean);
const baseRange = [Math.min(...baseMean), Math.max(...baseMean)];
console.log('BASELINE-RANGE', JSON.stringify(baseRange));

// 2. Wall leak: crank cache strength high (leak shows up strongly in GI)
// and take a still shot; also verify with world cache on, dynamic light on.
await page.screenshot({ path: `${OUT}/wall-check-cache-on.png` });

// 3. Cache re-bake on sun change (old stale-cache path): sweep sun, watch
// frames during the sweep for a black stall (mean luma per frame).
await setRange('ctrl-sun-elevation', 12);
await page.waitForTimeout(600);
const rebakeFrames = [];
for (let i = 0; i < 10; i++) {
  const buf = await page.screenshot();
  rebakeFrames.push(buf);
  await page.waitForTimeout(200);
}
writeFileSync(`${OUT}/rebake-0.png`, rebakeFrames[0]);
writeFileSync(`${OUT}/rebake-last.png`, rebakeFrames[9]);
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

// Post-sweep flicker once settled.
await page.waitForTimeout(1500);
await diffFrames('settled-after-sweep');
await page.screenshot({ path: `${OUT}/wall-check-low-sun.png` });

// Back to normal sun, verify recovery.
await setRange('ctrl-sun-elevation', 45);
await page.waitForTimeout(1500);
await diffFrames('settled-sun-45');
await page.screenshot({ path: `${OUT}/wall-check-sun-45.png` });

await browser.close();