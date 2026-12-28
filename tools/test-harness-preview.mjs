// tools/test-harness-preview.mjs
//
// Playwright coverage for the standalone preview mode of test/harness.html.
//
//   preview=1            after the harness API is ready, the wrapper calls
//                        renderFrames(frames) once (default 8, cap 256) and then
//                        leaves the loop paused. Without preview=1 nothing is
//                        rendered until a capture controller steps the API.
//
// Checks: query passthrough, same-origin game.html?harness=1 iframe, ready=true,
// scene=cornell, preview advances frameIndex and produces non-empty canvas
// pixels, and the plain capture route stays paused at frameIndex 0.
//
// Usage (server must already run on the base URL):
//   node tools/test-harness-preview.mjs [--base-url http://127.0.0.1:8080]

import { chromium } from 'playwright';
import os from 'node:os';
import path from 'node:path';
import process from 'node:process';

function parseArgs(argv) {
  const o = { baseUrl: 'http://127.0.0.1:8080' };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--base-url') o.baseUrl = argv[i + 1] || o.baseUrl;
  }
  return o;
}

function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}

async function openHarness(browser, baseUrl, query) {
  const page = await browser.newPage({ viewport: { width: 640, height: 400 } });
  const pageErrors = [];
  page.on('pageerror', (e) => pageErrors.push(String((e && e.message) || e)));
  await page.goto(`${baseUrl}/test/harness.html?${query}`, { waitUntil: 'domcontentloaded', timeout: 60000 });
  return { page, pageErrors };
}

async function waitForHarness(page) {
  const api = await page.evaluate(
    () => Promise.race([
      window.__PSEUDO_PT_HARNESS_READY__,
      new Promise((_, reject) => setTimeout(() => reject(new Error('harness ready timeout')), 180000)),
    ]),
  );
  assert(api && api.ready === true, 'harness API not ready');
  return api;
}

async function canvasPixels(frame) {
  // Read the drawing buffer with readPixels in the same task as a synchronous
  // renderFrames(1): the WebGL canvas is not preserveDrawingBuffer, so a 2D
  // drawImage/getImageData probe after compositing reads back black even when
  // the renderer output is correct (Playwright element screenshots confirm).
  // Reading inside the same JS task sees the buffer before compositing.
  return frame.evaluate(() => {
    const h = window.__PSEUDO_PT_HARNESS__;
    h.renderFrames(1);
    const c = document.getElementById('gl-canvas');
    const gl = c.getContext('webgl2');
    const w = 64;
    const hgt = 40;
    const px = new Uint8Array(w * hgt * 4);
    gl.readPixels(0, 0, w, hgt, gl.RGBA, gl.UNSIGNED_BYTE, px);
    let nonBlack = 0;
    for (let i = 0; i < px.length; i += 4) {
      if (px[i] + px[i + 1] + px[i + 2] > 12) nonBlack += 1;
    }
    return { nonBlack, total: (px.length / 4), frameIndex: h.frameIndex };
  });
}

async function main() {
  const { baseUrl } = parseArgs(process.argv.slice(2));
  const browser = await chromium.launch({
    headless: true,
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist'],
  });
  try {
    // 1. Preview mode.
    const preview = await openHarness(
      browser,
      baseUrl,
      'preview=1&scene=cornell&frames=2&renderScale=0.35&useWorldCache=false&maxCacheSamples=8&seed=1',
    );
    const frameEl = await preview.page.waitForSelector('iframe#app-frame');
    assert(frameEl, 'wrapper iframe#app-frame missing');
    const appFrame = preview.page.frames().find((f) => f.url().includes('harness=1'));
    assert(appFrame, 'no same-origin game.html?harness=1 frame');
    const appUrl = new URL(appFrame.url());
    assert(appUrl.pathname.endsWith('/game.html'), `iframe path ${appUrl.pathname}`);
    assert(appUrl.origin === new URL(baseUrl).origin, 'iframe is not same-origin');
    for (const [k, v] of [['harness', '1'], ['preview', '1'], ['scene', 'cornell'], ['frames', '2'], ['renderScale', '0.35'], ['maxCacheSamples', '8'], ['useWorldCache', 'false']]) {
      assert(appUrl.searchParams.get(k) === v, `iframe query missing ${k}=${v} (got ${appUrl.search})`);
    }

    const status = preview.page.locator('#harness-status');
    await preview.page.waitForFunction(
      () => document.getElementById('harness-status')?.dataset.state === 'complete',
      null,
      { timeout: 180000 },
    );
    // The preview stepping sets status only; wait for the iframe's own ready flag too.
    const previewReady = await preview.page.evaluate(async () => {
      const win = document.getElementById('app-frame').contentWindow;
      for (let i = 0; i < 1800; i++) {
        if (win.__PSEUDO_PT_HARNESS__ && win.__PSEUDO_PT_HARNESS__.ready === true) return true;
        await new Promise((r) => setTimeout(r, 100));
      }
      return false;
    });
    assert(previewReady, 'preview route: harness ready flag never observed');
    const previewFrame = preview.page.frames().find((f) => f.url().includes('harness=1'));
    assert(previewFrame, 'preview route: no harness=1 frame after status complete');
    const api = await previewFrame.evaluate(() => {
      const h = window.__PSEUDO_PT_HARNESS__;
      return {
        ready: h.ready,
        scene: h.scene,
        frameIndex: h.frameIndex,
        frames: h.frames,
        stats: h.getStats(),
      };
    });
    assert(api.ready === true, 'harness.ready !== true');
    assert(api.scene === 'cornell', `scene ${api.scene} !== cornell`);
    assert(api.frameIndex === 2, `preview frameIndex ${api.frameIndex} !== 6`);
    assert(api.stats.accumulationFrames === 2, `accumulationFrames ${api.stats.accumulationFrames} !== 6`);
    const statusText = await status.textContent();
    assert(/frame 2 \/ 2/i.test(statusText), `status text "${statusText}"`);
    const pixels = await canvasPixels(previewFrame);
    // The pixel probe itself steps exactly one frame, so the index moves 2 -> 3.
    assert(pixels.frameIndex === 3, `pixel probe frameIndex ${pixels.frameIndex} !== 7`);
    assert(pixels.nonBlack > pixels.total * 0.5, `canvas mostly black after preview: ${pixels.nonBlack}/${pixels.total}`);
    assert(preview.pageErrors.length === 0, `page errors: ${preview.pageErrors.join(' | ')}`);
    await previewFrame.locator('#gl-canvas').screenshot({ path: process.env.HARNESS_PREVIEW_PNG || path.join(os.tmpdir(), 'harness-preview.png') });
    await preview.page.close();

    // 2. Plain capture route stays paused.
    const plain = await openHarness(browser, baseUrl, 'scene=cornell&frames=6&seed=1');
    await waitForHarness(plain.page);
    const plainFrame = plain.page.frames().find((f) => f.url().includes('harness=1'));
    assert(plainFrame, 'plain capture route: no harness=1 frame after ready');
    await plain.page.waitForTimeout(1000);
    const paused = await plainFrame.evaluate(() => {
      const h = window.__PSEUDO_PT_HARNESS__;
      return { frameIndex: h.frameIndex, scene: h.scene, accum: h.getStats().accumulationFrames };
    });
    assert(paused.frameIndex === 0, `capture route advanced to ${paused.frameIndex} without a controller`);
    assert(paused.accum === 0, `capture route accumulated ${paused.accum} frames without a controller`);
    assert(paused.scene === 'cornell', `capture route scene ${paused.scene}`);
    assert(plain.pageErrors.length === 0, `page errors: ${plain.pageErrors.join(' | ')}`);
    await plain.page.close();

    console.log('[harness-preview] ok: preview rendered frame 2/2, non-black pixels', pixels.nonBlack, '/', pixels.total, '; capture route paused at frame 0');
  } finally {
    await browser.close();
  }
}

main().catch((e) => {
  console.error(`[harness-preview] FAIL: ${(e && e.stack) || e}`);
  process.exit(1);
});
