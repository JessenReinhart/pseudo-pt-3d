// Generate the static reference-scene thumbnails used by the Renderer Lab homepage.
// Usage: node tools/capture-scene-previews.mjs
// Uses headless Chromium + SwiftShader; no external server or services required.

import { createServer } from 'node:http';
import { createReadStream, existsSync, mkdirSync, statSync } from 'node:fs';
import { extname, resolve, sep } from 'node:path';
import { chromium } from 'playwright';

const ROOT = resolve('.');
const OUTPUT = resolve(ROOT, 'asset', 'previews');
const HOST = '127.0.0.1';
const PORT = 0;
const VIEWPORT = { width: 960, height: 600 };
const FRAMES = 32;
const SCENES = ['window', 'cornell', 'emissive', 'thinwall', 'dynlight'];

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

function createStaticServer() {
  return createServer((req, res) => {
    try {
      const pathname = decodeURIComponent(new URL(req.url || '/', `http://${HOST}`).pathname);
      const candidate = resolve(ROOT, `.\\${pathname.replace(/^[/\\]+/, '')}`);
      if (candidate !== ROOT && !candidate.startsWith(ROOT + sep)) {
        res.writeHead(403).end('Forbidden');
        return;
      }
      const file = pathname === '/' ? resolve(ROOT, 'index.html') : candidate;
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
}

async function main() {
  mkdirSync(OUTPUT, { recursive: true });
  const server = createStaticServer();
  await new Promise((resolveListen, reject) => {
    server.once('error', reject);
    server.listen(PORT, HOST, resolveListen);
  });
  const address = server.address();
  if (!address || typeof address === 'string') throw new Error('Could not determine local server port');
  const baseUrl = `http://${HOST}:${address.port}`;

  let browser;
  try {
    browser = await chromium.launch({
      headless: true,
      args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist'],
    });

    for (const scene of SCENES) {
      const page = await browser.newPage({ viewport: VIEWPORT, deviceScaleFactor: 1 });
      page.on('pageerror', (error) => {
        throw new Error(`${scene}: ${error.message}`);
      });
      const url = new URL('/test/harness.html', baseUrl);
      url.search = new URLSearchParams({
        preview: '1',
        scene,
        frames: String(FRAMES),
        renderScale: '0.6',
        giBounces: '2',
        denoisePasses: '2',
        useWorldCache: 'false',
        seed: '1',
      }).toString();

      try {
        await page.goto(url.href, { waitUntil: 'domcontentloaded', timeout: 60000 });
        await page.waitForFunction(
          () => document.getElementById('harness-status')?.dataset.state === 'complete',
          null,
          { timeout: 120000 },
        );
        const frame = page.frames().find((item) => item.url().includes('harness=1'));
        if (!frame) throw new Error(`${scene}: harness iframe was not found`);
        const state = await frame.evaluate(() => {
          const api = window.__PSEUDO_PT_HARNESS__;
          const canvas = document.getElementById('gl-canvas');
          return {
            ready: api?.ready === true,
            scene: api?.scene,
            frameIndex: api?.frameIndex,
            width: canvas?.width || 0,
            height: canvas?.height || 0,
          };
        });
        if (!state.ready || state.scene !== scene || state.frameIndex !== FRAMES || !state.width || !state.height) {
          throw new Error(`${scene}: renderer state mismatch: ${JSON.stringify(state)}`);
        }

        // Keep the wrapper's QA badge out of the static image assets.
        await page.locator('#harness-status').evaluate((node) => { node.style.display = 'none'; });
        const output = resolve(OUTPUT, `${scene}.png`);
        await frame.locator('#gl-canvas').screenshot({ path: output, animations: 'disabled' });
        console.log(`[scene-preview] ${scene}: ${state.width}×${state.height}, ${state.frameIndex} frames -> ${output}`);
      } finally {
        await page.close();
      }
    }
  } finally {
    if (browser) await browser.close();
    await new Promise((resolveClose) => server.close(resolveClose));
  }
}

main().catch((error) => {
  console.error(`[scene-preview] FAIL: ${error.stack || error}`);
  process.exitCode = 1;
});
