// Focused flicker/hole metrics: temporal on vs off, dynamic light on vs off.
import { chromium } from 'playwright';
import { writeFileSync } from 'node:fs';

const OUT = 'repro-shadows';
const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
const page = await browser.newPage({ viewport: { width: 320, height: 200 } });
page.on('console', (m) => { if (m.type() === 'error') console.log('PAGE ERR', m.text()); });
await page.goto('http://localhost:8080/', { waitUntil: 'load' });
await page.waitForTimeout(7000);

async function setRange(id, v) {
  await page.evaluate(([id, v]) => {
    const el = document.getElementById(id);
    el.value = String(v);
    el.dispatchEvent(new Event('input', { bubbles: true }));
  }, [id, v]);
}
async function setCheck(id, on) {
  await page.evaluate(([id, on]) => {
    const el = document.getElementById(id);
    el.checked = on;
    el.dispatchEvent(new Event('change', { bubbles: true }));
  }, [id, on]);
}

// Diff consecutive screenshots in node (decode PNG via sharp? no dep -> use page canvas).
async function diffFrames(label, n = 6) {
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
      out.push({ mean: sum / (cur.length / 4), changedPct: +(changed / (cur.length / 4)).toFixed(3) });
      prev = cur;
    }
    return out;
  }, bufs.map((b) => b.toString('base64')));
  console.log(label, JSON.stringify(res));
  return res;
}

// Baseline: temporal ON.
await diffFrames('temporal-ON');

// Temporal OFF: pure 1-SPP noise should flicker hard.
await setCheck('ctrl-temporal', false);
await page.waitForTimeout(800);
await diffFrames('temporal-OFF');
await setCheck('ctrl-temporal', true);
await page.waitForTimeout(800);

// Dynamic light OFF: isolate orbiting point light.
await setCheck('ctrl-dynamic-light', false);
await page.waitForTimeout(800);
await diffFrames('dynlight-OFF');
await setCheck('ctrl-dynamic-light', true);

// Denoise passes 0: temporal alone vs full pipeline.
await setRange('ctrl-denoise-passes', 0);
await page.waitForTimeout(800);
await diffFrames('denoise-0');
await setRange('ctrl-denoise-passes', 2);

// Sun sweep: elevation low -> long shadows, stress step budgets.
await setRange('ctrl-sun-elevation', 12);
await page.waitForTimeout(1500);
await diffFrames('sun-el-12');
await setRange('ctrl-sun-elevation', 80);
await page.waitForTimeout(1500);
await diffFrames('sun-el-80');
await setRange('ctrl-sun-elevation', 45);
await page.waitForTimeout(800);

// Screenshots for hole inspection at low sun.
await setRange('ctrl-sun-elevation', 12);
await page.waitForTimeout(2000);
await page.screenshot({ path: `${OUT}/hole-el12.png` });
await setRange('ctrl-sun-elevation', 80);
await page.waitForTimeout(2000);
await page.screenshot({ path: `${OUT}/hole-el80.png` });

await browser.close();