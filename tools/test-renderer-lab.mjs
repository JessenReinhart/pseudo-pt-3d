// Browser smoke tests for the default Renderer Lab entrypoint and legacy game route.
// Usage: node tools/test-renderer-lab.mjs

import { createServer } from 'node:http';
import { createReadStream, existsSync, statSync } from 'node:fs';
import { extname, resolve, sep } from 'node:path';
import { chromium } from 'playwright';

const ROOT = resolve('.');
const HOST = '127.0.0.1';
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.json': 'application/json',
  '.glsl': 'text/plain; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.mp3': 'audio/mpeg',
  '.wav': 'audio/wav',
  '.ogg': 'audio/ogg',
};

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

function startServer() {
  const server = createServer((req, res) => {
    try {
      const pathname = decodeURIComponent(new URL(req.url || '/', `http://${HOST}`).pathname);
      const file = pathname === '/' ? resolve(ROOT, 'index.html') : resolve(ROOT, `.${pathname}`);
      if (file !== ROOT && !file.startsWith(ROOT + sep)) {
        res.writeHead(403).end('Forbidden');
        return;
      }
      if (!existsSync(file) || !statSync(file).isFile()) {
        res.writeHead(404).end('Not found');
        return;
      }
      res.writeHead(200, {
        'Content-Type': MIME[extname(file).toLowerCase()] || 'application/octet-stream',
        'Cache-Control': 'no-store',
      });
      createReadStream(file).pipe(res);
    } catch {
      res.writeHead(400).end('Bad request');
    }
  });

  return new Promise((resolveServer, reject) => {
    server.once('error', reject);
    server.listen(0, HOST, () => {
      const address = server.address();
      if (!address || typeof address === 'string') {
        reject(new Error('Could not determine test server address'));
        return;
      }
      resolveServer({ server, baseUrl: `http://${HOST}:${address.port}` });
    });
  });
}

async function main() {
  const { server, baseUrl } = await startServer();
  let browser;
  try {
    browser = await chromium.launch({
      headless: true,
      args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist'],
    });

    // Default URL must be the scene gallery, not the legacy FPS app.
    console.log('[renderer-lab] checking homepage gallery');
    const landing = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    const landingErrors = [];
    landing.on('pageerror', (error) => landingErrors.push(error.message));
    await landing.goto(baseUrl, { waitUntil: 'domcontentloaded', timeout: 60000 });
    assert((await landing.title()) === 'Pseudo-PT · Renderer Lab', 'root page title is not Renderer Lab');
    assert(await landing.locator('#scenes .scene-card').count() === 5, 'root page must expose all five reference scenes');
    assert(await landing.getByRole('heading', { name: 'Light, made visible.' }).count() === 1, 'Renderer Lab hero missing');
    assert(await landing.locator('a[href="./game.html"]').count() >= 1, 'legacy game link missing');
    await landing.evaluate(() => {
      document.querySelectorAll('img[loading="lazy"]').forEach((img) => { img.loading = 'eager'; });
    });
    await landing.waitForFunction(
      () => [...document.querySelectorAll('.feature-visual img, .scene-card img')]
        .every((img) => img.complete && img.naturalWidth > 0),
      null,
      { timeout: 30000 },
    );
    const sceneLinks = await landing.locator('#scenes .scene-card').evaluateAll((cards) => cards.map((card) => {
      const link = new URL(card.href);
      return { scene: link.searchParams.get('scene'), preview: link.searchParams.get('preview'), frames: link.searchParams.get('frames') };
    }));
    assert(sceneLinks.map((x) => x.scene).join(',') === 'window,cornell,emissive,thinwall,dynlight', 'scene cards are out of order or missing');
    assert(sceneLinks.every((x) => x.preview === '1' && x.frames === '64'), 'scene cards must open preview mode at a comparable 64-frame budget');
    assert(landingErrors.length === 0, `Renderer Lab page errors: ${landingErrors.join(' | ')}`);
    if (process.env.RENDERER_LAB_SCREENSHOT) {
      await landing.screenshot({ path: process.env.RENDERER_LAB_SCREENSHOT, fullPage: true });
    }
    await landing.setViewportSize({ width: 390, height: 844 });
    const mobileLayout = await landing.evaluate(() => ({
      viewportWidth: document.documentElement.clientWidth,
      scrollWidth: document.documentElement.scrollWidth,
      sceneColumns: getComputedStyle(document.querySelector('.scene-grid')).gridTemplateColumns.split(' ').length,
    }));
    assert(mobileLayout.scrollWidth <= mobileLayout.viewportWidth + 1, `mobile page overflows horizontally: ${JSON.stringify(mobileLayout)}`);
    assert(mobileLayout.sceneColumns === 1, `mobile scene grid should be one column: ${JSON.stringify(mobileLayout)}`);
    await landing.close();

    // Legacy page remains directly accessible and retains both game modes.
    console.log('[renderer-lab] checking legacy game route');
    const game = await browser.newPage({ viewport: { width: 960, height: 600 } });
    const gameErrors = [];
    game.on('pageerror', (error) => gameErrors.push(error.message));
    await game.goto(`${baseUrl}/game.html`, { waitUntil: 'domcontentloaded', timeout: 60000 });
    await game.waitForSelector('#gl-canvas', { timeout: 30000 });
    assert(await game.locator('#mode-btn-fps').count() === 1, 'Corridor FPS control missing from legacy game page');
    assert(await game.locator('#mode-btn-sandbox').count() === 1, 'Courtyard Sandbox control missing from legacy game page');
    // The renderer may still be baking the legacy world cache on slower
    // software GPUs. Route smoke should not wait for cache convergence: the
    // dedicated harness capture below exercises actual renderer startup.
    await game.waitForFunction(() => {
      const canvas = document.getElementById('gl-canvas');
      const error = document.getElementById('error-banner');
      return !!canvas && canvas.width > 0 && canvas.height > 0 && !!error?.hidden;
    }, null, { timeout: 30000 });
    assert(gameErrors.length === 0, `legacy game page errors: ${gameErrors.join(' | ')}`);
    await game.close();

    // The harness iframe must now embed game.html in renderer-only harness mode.
    console.log('[renderer-lab] checking standalone renderer harness');
    const preview = await browser.newPage({ viewport: { width: 960, height: 600 } });
    const previewErrors = [];
    preview.on('pageerror', (error) => previewErrors.push(error.message));
    const previewUrl = new URL('/test/harness.html', baseUrl);
    previewUrl.search = new URLSearchParams({
      preview: '1', scene: 'window', frames: '2', renderScale: '0.35', useWorldCache: 'false', maxCacheSamples: '8', seed: '1',
    }).toString();
    await preview.goto(previewUrl.href, { waitUntil: 'domcontentloaded', timeout: 60000 });
    await preview.waitForFunction(
      () => document.getElementById('harness-status')?.dataset.state === 'complete',
      null,
      { timeout: 180000 },
    );
    const frame = preview.frames().find((item) => item.url().includes('harness=1'));
    assert(frame, 'standalone harness iframe did not load');
    assert(new URL(frame.url()).pathname === '/game.html', `harness loaded wrong app document: ${frame.url()}`);
    const api = await frame.evaluate(() => {
      const harness = window.__PSEUDO_PT_HARNESS__;
      return { ready: harness?.ready, scene: harness?.scene, frameIndex: harness?.frameIndex };
    });
    assert(api.ready === true && api.scene === 'window' && api.frameIndex === 2, `harness preview state mismatch: ${JSON.stringify(api)}`);
    const status = await preview.locator('#harness-status').evaluate((node) => ({
      state: node.dataset.state, frameIndex: node.dataset.frameIndex, frames: node.dataset.frames,
    }));
    assert(status.state === 'complete' && status.frameIndex === '2' && status.frames === '2', `preview status mismatch: ${JSON.stringify(status)}`);
    assert(previewErrors.length === 0, `preview page errors: ${previewErrors.join(' | ')}`);

    // A plain capture URL must remain paused for the external capture controller.
    await preview.goto(`${baseUrl}/test/harness.html?scene=cornell&frames=6&seed=1`, {
      waitUntil: 'domcontentloaded',
      timeout: 60000,
    });
    await preview.waitForFunction(() => {
      const frame = document.getElementById('app-frame');
      return frame?.contentWindow?.__PSEUDO_PT_HARNESS__?.ready === true;
    }, null, { timeout: 180000 });
    await preview.waitForTimeout(800);
    const captureFrame = preview.frames().find((item) => item.url().includes('harness=1'));
    const captureApi = await captureFrame.evaluate(() => {
      const harness = window.__PSEUDO_PT_HARNESS__;
      return { scene: harness.scene, frameIndex: harness.frameIndex, accumulationFrames: harness.getStats().accumulationFrames };
    });
    assert(captureApi.scene === 'cornell' && captureApi.frameIndex === 0 && captureApi.accumulationFrames === 0,
      `plain capture route should remain paused: ${JSON.stringify(captureApi)}`);
    assert(await preview.locator('#harness-status').count() === 0, 'plain capture route unexpectedly entered preview mode');
    assert(previewErrors.length === 0, `capture page errors: ${previewErrors.join(' | ')}`);
    await preview.close();

    console.log('[renderer-lab] ok: five-scene gallery, mobile layout, both legacy modes, preview rendering, and capture-paused default');
  } finally {
    if (browser) await browser.close();
    await new Promise((resolveClose) => server.close(resolveClose));
  }
}

main().catch((error) => {
  console.error(`[renderer-lab] FAIL: ${error.stack || error}`);
  process.exitCode = 1;
});
