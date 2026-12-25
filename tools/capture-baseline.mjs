#!/usr/bin/env node
// tools/capture-baseline.mjs
//
// Phase-0 Playwright baseline capture CLI.
//
// What it does:
//   For each reference scene (cornell, window, emissive, thinwall, dynlight)
//   it opens test/harness.html in headless Chromium, finds the same-origin app
//   iframe (URL contains harness=1), waits for window.__PSEUDO_PT_HARNESS__
//   with ready=true, settles accumulation/cache, screenshots the requested
//   debug views, and writes one JSON manifest + one PNG per view.
//
// Invocation examples:
//   # SwiftShader quick baseline (CI floor), server must already run:
//   #   python -m http.server 8080   (from the repo root, or: npm run serve)
//   node tools/capture-baseline.mjs
//   node tools/capture-baseline.mjs --scenes cornell,thinwall --views 0,2,7 --frames 16
//   node tools/capture-baseline.mjs --base-url http://127.0.0.1:8080 --tier swiftshader --repeat
//   # Single scene, higher fidelity:
//   node tools/capture-baseline.mjs --scenes emissive --frames 32 --max-cache-samples 16 --render-scale 0.5
//   # Public homepage preset (all five scenes, seven debug views):
//   node tools/capture-baseline.mjs --scenes all --frames 64 --render-scale 0.6 --max-cache-samples 8 \
//     --gi-bounces 2 --denoise-passes 2 --temporal true --use-world-cache false --views 0,1,2,3,4,5,6 \
//     --output docs/baseline/phase0-homepage
//   # High-quality Window capture:
//   node tools/capture-baseline.mjs --scenes window --frames 128 --render-scale 1.0 --gi-bounces 2 \
//     --denoise-passes 2 --temporal true --use-world-cache false --views 0,1,2,3,4,5,6 \
//     --output docs/baseline/phase0-homepage-hq
//
// Renderer overrides (--gi-bounces, --denoise-passes, --temporal,
// --use-world-cache, --world-cache-strength, --exposure) are sent on the
// harness URL only when supplied, so a run without them keeps the per-scene
// defaults. Bounds mirror HARNESS_QUERY_SCHEMA in src/main.js (read-only
// reference): giBounces 1..3, denoisePasses 0..3, worldCacheStrength 0..4
// (this tool narrows it to 0..1), exposure 0.01..16. The engine stores the
// applied values under its own key names (bounces, enableTemporal, scale),
// which manifest.actualConfig reports verbatim.
//
// Determinism: the harness render loop is paused and advanced with
// renderFrames(N), so each debug view is captured after a fresh
// resetAccumulation() plus exactly N frames. `seed` is parsed by the harness
// but never applied (seedApplied=false); changing it does not change pixels.
//
// NOTE on tiers:
//   --tier native MUST be run on an actual GPU host. The script never claims a
//   discrete/integrated GPU from its flag: the manifest records the real
//   WEBGL_debug_renderer_info string, sets isSwiftShader when it matches
//   /swiftshader/i, and flags tierClaimMismatch when --tier native still
//   reports SwiftShader.
//
// Harness contract (built by another worker, read defensively here):
//   - GET /test/harness.html?scene=<name>&renderScale=...&maxCacheSamples=...
//     (plus seed/frames bookkeeping params the app may ignore).
//   - App frame URL contains harness=1 and exposes:
//       { ready, scene, getStats(), getConfig(), setConfig(partial),
//         setDebugView(mode), resetAccumulation(), setCamera(), setScene(name) }
//   - Engine diagnostics (if any) arrive via stats.diagnostics with per-pass
//     records. Field names differ across revisions, so gpuMs / cpuSubmitMs /
//     synchronizedWallMs are read defensively (cpuMs->cpuSubmitMs,
//     wallMs->synchronizedWallMs). Missing timer-query extension support is
//     fine: diagnostics are opt-in and best-effort.

import { chromium } from 'playwright';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';

const SCHEMA_VERSION = 1;
const KNOWN_SCENES = Object.freeze(['cornell', 'window', 'emissive', 'thinwall', 'dynlight']);
const DEFAULT_BASE_URL = 'http://127.0.0.1:8080';
const DEFAULT_TIMEOUT_MS = 60000;
const VIEWPORT = Object.freeze({ width: 640, height: 400 });
// Bounds mirror HARNESS_QUERY_SCHEMA in src/main.js (kept in sync by hand).
const OVERRIDE_BOUNDS = Object.freeze({
  giBounces: { min: 1, max: 3, integer: true },
  denoisePasses: { min: 0, max: 3, integer: true },
  worldCacheStrength: { min: 0, max: 1, integer: false },
  exposure: { min: 0.01, max: 16, integer: false },
});
const SEED_NOTE =
  'seed is parsed and recorded only; the harness reports seedApplied=false and shader RNG is frame-index + pixel derived, so different seed values do not change output';

function printHelp() {
  const lines = [
    'capture-baseline.mjs - Phase-0 Playwright baseline capture',
    '',
    'Usage: node tools/capture-baseline.mjs [options]',
    '',
    'Options:',
    `  --base-url URL            harness server origin (default ${DEFAULT_BASE_URL})`,
    '  --tier swiftshader|native  render tier (default swiftshader)',
    '  --scenes all|a,b,c         comma-separated scene names (default all)',
    `                             known: ${KNOWN_SCENES.join(', ')}`,
    '  --views 0,2,7              comma-separated debug view modes (default 0,2,7)',
    '  --frames N                 settle frames per scene before capture (default 16)',
    '  --max-cache-samples N      cache samples cap for the run (default 8, safe quick baseline)',
    '  --render-scale N           override render scale 0.35..1.0 (default: scene config; 0.35 hint when unset)',
    '  --gi-bounces N             override GI bounces 1..3 (schema bound; default: scene config)',
    '  --denoise-passes N         override a-trous denoise passes 0..3 (default: scene config)',
    '  --temporal true|false      override temporal reprojection (default: scene config)',
    '  --use-world-cache true|false  override world cache (default: scene config)',
    '  --world-cache-strength N   override cache strength 0..1 (default: scene config)',
    '  --exposure N               override exposure 0.01..16 (schema bound; default: scene config)',
    '  --output DIR               output dir (default docs/baseline/<tier>)',
    '  --seed N                   seed, recorded only and never applied (default 1)',
    '  --repeat                   re-capture first scene first view and compare PNG SHA-256',
    `  --timeout-ms N             per-scene timeout ms (default ${DEFAULT_TIMEOUT_MS})`,
    '  --help, -h                 print this help',
    '',
    'Examples:',
    '  node tools/capture-baseline.mjs --repeat',
    '  node tools/capture-baseline.mjs --scenes cornell,thinwall --frames 24',
    '  # Exact public homepage preset, all five scenes:',
    '  node tools/capture-baseline.mjs --scenes all --frames 64 --render-scale 0.6 --gi-bounces 2 --denoise-passes 2 --temporal true --use-world-cache false --views 0,1,2,3,4,5,6 --output docs/baseline/phase0-homepage',
    '  # High-quality Window capture:',
    '  node tools/capture-baseline.mjs --scenes window --frames 128 --render-scale 1.0 --gi-bounces 2 --denoise-passes 2 --temporal true --use-world-cache false --views 0,1,2,3,4,5,6 --output docs/baseline/phase0-homepage-hq',
  ];
  console.log(lines.join('\n'));
}

function fail(msg) {
  console.error(`capture-baseline: error: ${msg}`);
  process.exit(1);
}

function parseArgs(argv) {
  const o = {
    baseUrl: DEFAULT_BASE_URL,
    tier: 'swiftshader',
    scenes: 'all',
    views: '0,2,7',
    frames: '16',
    maxCacheSamples: '8',
    renderScale: null,
    giBounces: null,
    denoisePasses: null,
    temporal: null,
    useWorldCache: null,
    worldCacheStrength: null,
    exposure: null,
    output: null,
    seed: '1',
    repeat: false,
    timeoutMs: String(DEFAULT_TIMEOUT_MS),
    help: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const need = (name) => {
      const v = argv[i + 1];
      if (v === undefined || v.startsWith('--')) fail(`${name} needs a value`);
      i++;
      return v;
    };
    if (a === '--help' || a === '-h') o.help = true;
    else if (a === '--base-url') o.baseUrl = need(a);
    else if (a === '--tier') o.tier = need(a);
    else if (a === '--scenes') o.scenes = need(a);
    else if (a === '--views') o.views = need(a);
    else if (a === '--frames') o.frames = need(a);
    else if (a === '--max-cache-samples') o.maxCacheSamples = need(a);
    else if (a === '--render-scale') o.renderScale = need(a);
    else if (a === '--gi-bounces') o.giBounces = need(a);
    else if (a === '--denoise-passes') o.denoisePasses = need(a);
    else if (a === '--temporal') o.temporal = need(a);
    else if (a === '--use-world-cache') o.useWorldCache = need(a);
    else if (a === '--world-cache-strength') o.worldCacheStrength = need(a);
    else if (a === '--exposure') o.exposure = need(a);
    else if (a === '--output') o.output = need(a);
    else if (a === '--seed') o.seed = need(a);
    else if (a === '--timeout-ms') o.timeoutMs = need(a);
    else if (a === '--repeat') o.repeat = true;
    else fail(`unknown argument ${a} (see --help)`);
  }
  return o;
}

function parseScenes(raw) {
  const s = String(raw).trim().toLowerCase();
  if (s === 'all') return [...KNOWN_SCENES];
  const list = s.split(',').map((x) => x.trim().toLowerCase()).filter(Boolean);
  if (list.length === 0) fail('--scenes is empty');
  for (const name of list) {
    if (!KNOWN_SCENES.includes(name)) fail(`unknown scene "${name}" (known: ${KNOWN_SCENES.join(', ')})`);
  }
  return [...new Set(list)];
}

function parseViews(raw) {
  const list = String(raw).split(',').map((x) => x.trim()).filter((x) => x !== '');
  if (list.length === 0) fail('--views is empty');
  return list.map((x) => {
    const n = Number(x);
    if (!Number.isInteger(n) || n < 0 || n > 16) fail(`bad --views entry "${x}" (expect integers 0..16)`);
    return n;
  });
}

function parsePositiveInt(raw, name) {
  const n = Number(raw);
  if (!Number.isInteger(n) || n <= 0) fail(`${name} must be a positive integer (got "${raw}")`);
  return n;
}

function parseBoolean(raw, name) {
  const v = String(raw).trim().toLowerCase();
  if (v === 'true' || v === '1') return true;
  if (v === 'false' || v === '0') return false;
  fail(`${name} must be true|false (got "${raw}")`);
}

function parseBounded(raw, name, key) {
  const spec = OVERRIDE_BOUNDS[key];
  const n = Number(raw);
  if (!Number.isFinite(n)) fail(`${name} must be a number (got "${raw}")`);
  if (spec.integer && !Number.isInteger(n)) fail(`${name} must be an integer (got "${raw}")`);
  if (n < spec.min || n > spec.max) fail(`${name} must be in ${spec.min}..${spec.max} (got "${raw}")`);
  return n;
}

// Overrides object for the harness URL; only user-supplied values are present.
function buildOverrides(o) {
  const out = {};
  if (o.giBounces !== null) out.giBounces = parseBounded(o.giBounces, '--gi-bounces', 'giBounces');
  if (o.denoisePasses !== null) out.denoisePasses = parseBounded(o.denoisePasses, '--denoise-passes', 'denoisePasses');
  if (o.temporal !== null) out.temporalReprojection = parseBoolean(o.temporal, '--temporal');
  if (o.useWorldCache !== null) out.useWorldCache = parseBoolean(o.useWorldCache, '--use-world-cache');
  if (o.worldCacheStrength !== null) out.worldCacheStrength = parseBounded(o.worldCacheStrength, '--world-cache-strength', 'worldCacheStrength');
  if (o.exposure !== null) out.exposure = parseBounded(o.exposure, '--exposure', 'exposure');
  return out;
}

// Compare requested overrides with the engine config after scene setup.
// Engine key names differ from URL keys (bounces, enableTemporal).
const OVERRIDE_TO_ENGINE_KEY = Object.freeze({
  renderScale: 'scale',
  giBounces: 'bounces',
  denoisePasses: 'denoisePasses',
  temporalReprojection: 'enableTemporal',
  useWorldCache: 'useWorldCache',
  worldCacheStrength: 'worldCacheStrength',
  exposure: 'exposure',
  maxCacheSamples: 'maxCacheSamples',
});

function verifyOverrides(overrides, actualConfig) {
  const mismatches = [];
  const applied = {};
  for (const [k, requested] of Object.entries(overrides)) {
    const engineKey = OVERRIDE_TO_ENGINE_KEY[k] || k;
    const actual = actualConfig ? actualConfig[engineKey] : undefined;
    applied[k] = { requested, engineKey, actual: actual === undefined ? null : actual };
    if (actual === undefined || actual !== requested) mismatches.push(`${k}: requested ${requested}, actual ${actual}`);
  }
  return { ok: mismatches.length === 0, mismatches, applied };
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function sha256Hex(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

function firstFiniteNumber(...vals) {
  for (const v of vals) {
    if (typeof v === 'number' && Number.isFinite(v)) return v;
  }
  return null;
}

// Read one pass record defensively across engine revisions:
// gpuMs stays gpuMs; cpuMs aliases cpuSubmitMs; wallMs aliases synchronizedWallMs.
function normalizePass(raw, index) {
  const r = raw && typeof raw === 'object' ? raw : {};
  return {
    name: typeof r.name === 'string' ? r.name : `pass[${index}]`,
    source: typeof r.source === 'string' ? r.source : null,
    gpuMs: firstFiniteNumber(r.gpuMs),
    cpuSubmitMs: firstFiniteNumber(r.cpuSubmitMs, r.cpuMs, r.cpu),
    synchronizedWallMs: firstFiniteNumber(r.synchronizedWallMs, r.syncWallMs, r.wallMs, r.wall),
    gpuFrame: firstFiniteNumber(r.gpuFrame),
    cpuFrame: firstFiniteNumber(r.cpuFrame),
    wallFrame: firstFiniteNumber(r.wallFrame),
  };
}

function normalizeDiagnostics(stats) {
  const d = stats && typeof stats === 'object' ? stats.diagnostics : null;
  if (!d || typeof d !== 'object') return { available: false, passes: [] };
  const rawPasses = Array.isArray(d.passes) ? d.passes : [];
  const passes = rawPasses.map((p, i) => normalizePass(p, i));
  const hasNumbers = passes.some(
    (p) => p.gpuMs !== null || p.cpuSubmitMs !== null || p.synchronizedWallMs !== null,
  );
  return {
    available: Boolean(d.enabled) || hasNumbers || Boolean(d.timerQuery),
    enabled: Boolean(d.enabled),
    timerQuery: Boolean(d.timerQuery),
    mode: typeof d.mode === 'string' ? d.mode : null,
    measuredFrames: firstFiniteNumber(d.measuredFrames),
    pendingQueries: firstFiniteNumber(d.pendingQueries),
    cacheUpdatePasses: firstFiniteNumber(d.cacheUpdatePasses),
    cacheUpdateFrames: firstFiniteNumber(d.cacheUpdateFrames),
    passes,
  };
}

function buildHarnessUrl(baseUrl, scene, opts) {
  const clean = String(baseUrl).replace(/\/+$/, '');
  const q = new URLSearchParams();
  q.set('scene', scene);
  if (opts.renderScale !== null) q.set('renderScale', String(opts.renderScale));
  for (const [k, v] of Object.entries(opts.overrides)) {
    q.set(k, typeof v === 'boolean' ? String(v) : String(v));
  }
  q.set('maxCacheSamples', String(opts.maxCacheSamples));
  q.set('seed', String(opts.seed));
  q.set('frames', String(opts.frames));
  return `${clean}/test/harness.html?${q.toString()}`;
}

async function readCaptureConfig(frame, viewport) {
  return frame.evaluate((vp) => {
    const h = window.__PSEUDO_PT_HARNESS__;
    const stats = h.getStats();
    const canvas = document.querySelector('#gl-canvas') || document.querySelector('canvas');
    const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
    return {
      viewport: { width: vp.width, height: vp.height },
      canvasWidth: canvas ? canvas.width : null,
      canvasHeight: canvas ? canvas.height : null,
      renderWidth: num(stats.renderWidth),
      renderHeight: num(stats.renderHeight),
      frameIndex: num(h.frameIndex),
      accumulationFrames: num(stats.accumulationFrames),
      debugMode: h && typeof h.getConfig === 'function' ? num(h.getConfig().debugMode) : null,
    };
  }, viewport);
}

// Prefer the app iframe (URL contains harness=1); fall back to any frame that
// exposes a ready harness object. Resolves with the live Frame or throws.
async function waitForHarnessFrame(page, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  const probe = `(() => { try {
    const h = window.__PSEUDO_PT_HARNESS__;
    return !!(h && h.ready === true);
  } catch (e) { return false; } })()`;
  let lastError = null;
  while (Date.now() < deadline) {
    let frames = [];
    try {
      frames = page.frames();
    } catch (e) {
      lastError = e;
      await sleep(250);
      continue;
    }
    const ordered = [
      ...frames.filter((f) => { try { return (f.url() || '').includes('harness=1'); } catch { return false; } }),
      ...frames.filter((f) => { try { return !(f.url() || '').includes('harness=1'); } catch { return true; } }),
    ];
    for (const f of ordered) {
      try {
        if (await f.evaluate(probe)) return f;
      } catch (e) {
        lastError = e;
      }
    }
    await sleep(250);
  }
  throw new Error(
    'harness API not ready: window.__PSEUDO_PT_HARNESS__.ready never became true' +
    (lastError ? ` (last probe: ${lastError.message || lastError})` : ''),
  );
}

async function harnessCall(frame, expr) {
  return frame.evaluate(expr);
}

async function getHarnessStats(frame) {
  const s = await harnessCall(
    frame,
    `(() => { const h = window.__PSEUDO_PT_HARNESS__; const stats = h.getStats(); if (typeof h.frameIndex === 'number') stats.frameIndex = h.frameIndex; return stats; })()`,
  );
  if (!s || typeof s !== 'object') throw new Error('harness getStats() returned no object');
  return s;
}

async function getHarnessConfig(frame) {
  try {
    const c = await harnessCall(
      frame,
      `(() => { const h = window.__PSEUDO_PT_HARNESS__; return typeof h.getConfig === 'function' ? h.getConfig() : null; })()`,
    );
    return c && typeof c === 'object' ? c : {};
  } catch {
    return {};
  }
}

// Best-effort opt-in diagnostics. Never throws: missing support is recorded,
// not fatal. Keeps syncGpu off (it serializes the GPU).
async function enableDiagnostics(frame) {
  try {
    return await harnessCall(
      frame,
      `(() => { try {
        const h = window.__PSEUDO_PT_HARNESS__;
        if (!h) return 'missing-harness';
        if (typeof h.setDiagnostics === 'function') { h.setDiagnostics({ enabled: true }); return 'setDiagnostics'; }
        if (h.engine && typeof h.engine.setDiagnostics === 'function') {
          h.engine.setDiagnostics({ enabled: true }); return 'engine.setDiagnostics';
        }
        if (typeof h.setConfig === 'function') {
          try { h.setConfig({ diagnosticsEnabled: true }); } catch (e) {}
          try { h.setConfig({ enableDiagnostics: true }); } catch (e) {}
          return 'setConfig-probe';
        }
        return 'unsupported';
      } catch (e) { return 'error:' + String((e && e.message) || e); } })()`,
    );
  } catch (e) {
    return `error:${(e && e.message) || e}`;
  }
}

async function checkCanvasAndWebGL2(frame) {
  return frame.evaluate(`(() => { try {
    const canvas = document.querySelector('#gl-canvas') || document.querySelector('canvas');
    const probe = document.createElement('canvas');
    const gl = probe.getContext('webgl2', { failIfMajorPerformanceCaveat: false });
    return { hasCanvas: !!canvas, webgl2: !!gl };
  } catch (e) { return { hasCanvas: false, webgl2: false, error: String((e && e.message) || e) }; } })()`);
}

async function readRendererInfo(frame) {
  return frame.evaluate(`(() => { try {
    const c = document.createElement('canvas');
    const gl = c.getContext('webgl2');
    if (!gl) return { webgl2: false, unmaskedRenderer: null, vendor: null };
    let renderer = null, vendor = null;
    try {
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      if (ext) {
        renderer = gl.getParameter(ext.UNMASKED_RENDERER_WEBGL);
        vendor = gl.getParameter(ext.UNMASKED_VENDOR_WEBGL);
      }
    } catch (e) {}
    const dbg = gl.getParameter(gl.RENDERER);
    return { webgl2: true, unmaskedRenderer: renderer ? String(renderer) : null, vendor: vendor ? String(vendor) : null, rendererString: dbg ? String(dbg) : null };
  } catch (e) { return { webgl2: false, unmaskedRenderer: null, error: String((e && e.message) || e) }; } })()`);
}

async function waitForSettle(frame, frames, timeoutMs) {
  const startStats = await getHarnessStats(frame);
  const startFrame = firstFiniteNumber(startStats.frameIndex) ?? 0;
  const canStep = await frame.evaluate(() => {
    const h = window.__PSEUDO_PT_HARNESS__;
    if (typeof h.pause === 'function') h.pause();
    return !!(h && typeof h.renderFrames === 'function');
  });
  if (canStep) {
    // The RAF loop is paused. Advance one deterministic frame at a time until
    // the cache freezes or the requested frame budget is exhausted.
    let latest = startStats;
    let stepped = 0;
    while (stepped < frames && latest.cacheFrozen !== true) {
      latest = await frame.evaluate(() => window.__PSEUDO_PT_HARNESS__.renderFrames(1));
      stepped += 1;
    }
    latest = await getHarnessStats(frame);
    return { startStats, endStats: latest, startFrame, timedOut: false, steppedFrames: stepped };
  }

  // Compatibility fallback for older harness API versions without stepping.
  const deadline = Date.now() + timeoutMs;
  let latest = startStats;
  let timedOut = false;
  while (Date.now() < deadline) {
    latest = await getHarnessStats(frame);
    const idx = firstFiniteNumber(latest.frameIndex) ?? 0;
    if (latest.cacheFrozen === true || idx - startFrame >= frames) break;
    await sleep(250);
  }
  if (Date.now() >= deadline) {
    try { latest = await getHarnessStats(frame); } catch { /* keep previous */ }
    timedOut = true;
  }
  return { startStats, endStats: latest, startFrame, timedOut };
}

async function settleView(frame, page, mode, frameCount) {
  const result = await frame.evaluate(({ mode, frameCount }) => {
    const h = window.__PSEUDO_PT_HARNESS__;
    if (typeof h.pause === 'function') h.pause();
    if (typeof h.setDebugView === 'function') h.setDebugView(mode);
    if (typeof h.resetAccumulation === 'function') h.resetAccumulation();
    if (typeof h.renderFrames === 'function') return h.renderFrames(frameCount);
    return null;
  }, { mode, frameCount });
  if (result && typeof result.frameIndex === 'number') return result;
  // Compatibility fallback for older harness builds without manual stepping.
  await frame.evaluate(() => new Promise((res) => requestAnimationFrame(() => requestAnimationFrame(res))));
  await page.waitForTimeout(400);
  return null;
}

async function captureScene(browser, scene, cfg) {
  const pageErrors = [];
  const consoleErrors = [];
  const page = await browser.newPage({ viewport: { ...VIEWPORT } });
  page.on('pageerror', (e) => pageErrors.push(String((e && e.stack) || (e && e.message) || e)));
  page.on('console', (msg) => {
    try {
      if (msg.type() === 'error') consoleErrors.push(String(msg.text()));
    } catch { /* ignore listener faults */ }
  });
  const url = buildHarnessUrl(cfg.baseUrl, scene, cfg);
  console.log(`[baseline] ${scene}: ${url}`);
  try {
    await page.goto(url, { waitUntil: 'domcontentloaded', timeout: cfg.timeoutMs });
  } catch (e) {
    await page.close().catch(() => {});
    throw new Error(`navigation failed for scene "${scene}": ${(e && e.message) || e}`);
  }

  const appFrame = await waitForHarnessFrame(page, cfg.timeoutMs).catch(async (e) => {
    await page.close().catch(() => {});
    throw e;
  });

  const canvasCheck = await checkCanvasAndWebGL2(appFrame);
  if (!canvasCheck || canvasCheck.webgl2 !== true || canvasCheck.hasCanvas !== true) {
    await page.close().catch(() => {});
    throw new Error(`missing canvas/WebGL2 for scene "${scene}": ${JSON.stringify(canvasCheck)}`);
  }

  const diagAttempt = await enableDiagnostics(appFrame);
  const sceneConfig = await getHarnessConfig(appFrame);
  const renderer = await readRendererInfo(appFrame);
  const rendererString = renderer.unmaskedRenderer || renderer.rendererString || '';
  const isSwiftShader = /swiftshader/i.test(rendererString);

  // Confirm every explicitly requested renderer setting (including the
  // always-sent cache sample cap and optional render scale) is reflected in
  // the effective engine config before any pixels are captured.
  const requestedOverrides = {
    ...cfg.overrides,
    maxCacheSamples: cfg.maxCacheSamples,
  };
  if (cfg.renderScale !== null) requestedOverrides.renderScale = cfg.renderScale;
  const overrideCheck = verifyOverrides(requestedOverrides, sceneConfig);
  if (!overrideCheck.ok) {
    await page.close().catch(() => {});
    throw new Error(
      `scene "${scene}" did not apply requested overrides: ${overrideCheck.mismatches.join('; ')}`,
    );
  }

  const { startStats, endStats, startFrame, timedOut } = await waitForSettle(appFrame, cfg.frames, cfg.timeoutMs);
  await harnessCall(appFrame, `(() => { const h = window.__PSEUDO_PT_HARNESS__; if (typeof h.pause === 'function') h.pause(); return true; })()`);
  const endFrame = firstFiniteNumber(endStats.frameIndex) ?? startFrame;

  const views = [];
  for (const mode of cfg.views) {
    await settleView(appFrame, page, mode, cfg.frames);
    const stats = await getHarnessStats(appFrame);
    const captureConfig = await readCaptureConfig(appFrame, VIEWPORT);
    const pngName = `${scene}-view${mode}.png`;
    const pngPath = path.join(cfg.outputDir, pngName);
    try {
      await appFrame.locator('#gl-canvas').screenshot({ path: pngPath });
    } catch (e) {
      await page.close().catch(() => {});
      throw new Error(`screenshot failed for scene "${scene}" view ${mode}: ${(e && e.message) || e}`);
    }
    let buf;
    try {
      buf = await fs.promises.readFile(pngPath);
    } catch (e) {
      await page.close().catch(() => {});
      throw new Error(`screenshot file unreadable for scene "${scene}" view ${mode}: ${(e && e.message) || e}`);
    }
    if (!buf || buf.length === 0) {
      await page.close().catch(() => {});
      throw new Error(`screenshot empty for scene "${scene}" view ${mode}`);
    }
    const digest = sha256Hex(buf);
    console.log(`[baseline] ${scene} view=${mode} sha256=${digest.slice(0, 12)}.. bytes=${buf.length}`);
    views.push({
      mode,
      png: pngName,
      sha256: digest,
      bytes: buf.length,
      captureConfig,
      stats: {
        frameIndex: firstFiniteNumber(stats.frameIndex),
        accumulationFrames: firstFiniteNumber(stats.accumulationFrames),
        cacheSamples: firstFiniteNumber(stats.cacheSamples),
        cacheProgress: firstFiniteNumber(stats.cacheProgress),
        cacheFrozen: stats.cacheFrozen === true,
        renderWidth: firstFiniteNumber(stats.renderWidth),
        renderHeight: firstFiniteNumber(stats.renderHeight),
      },
    });
  }

  // Let outstanding GPU timer queries retire after the frame loop is paused.
  // Polling is non-blocking and does not advance render/shader state.
  await appFrame.evaluate(async (maxPolls) => {
    const h = window.__PSEUDO_PT_HARNESS__;
    if (!h || typeof h.pollDiagnostics !== 'function') return;
    let stats = h.getStats();
    for (let i = 0; i < maxPolls; i++) {
      const diag = stats && stats.diagnostics;
      if (!diag || !diag.timerQuery || diag.pendingQueries <= 0) break;
      await new Promise((resolve) => setTimeout(resolve, 16));
      stats = h.pollDiagnostics();
    }
  }, 120);
  const finalStats = await getHarnessStats(appFrame);
  const diagnostics = normalizeDiagnostics(finalStats);
  await page.close().catch(() => {});

  const internalWidth = firstFiniteNumber(finalStats.renderWidth);
  const internalHeight = firstFiniteNumber(finalStats.renderHeight);
  const manifest = {
    schemaVersion: SCHEMA_VERSION,
    generatedAt: new Date().toISOString(),
    tier: cfg.tier,
    baseUrl: cfg.baseUrl,
    scene,
    inputs: {
      tier: cfg.tier,
      scenes: cfg.scenes,
      views: cfg.views,
      frames: cfg.frames,
      maxCacheSamples: cfg.maxCacheSamples,
      renderScaleRequested: cfg.renderScale,
      // Every applied renderer override, exactly as sent on the harness URL.
      overrides: { ...cfg.overrides },
      seed: cfg.seed,
      repeat: cfg.repeat,
      timeoutMs: cfg.timeoutMs,
    },
    seed: { requested: cfg.seed, applied: false, note: SEED_NOTE },
    browser: { name: 'chromium', version: cfg.browserVersion },
    viewport: { ...VIEWPORT },
    // Viewport (640x400) is the CSS size of the captured element. The PNG is
    // not the internal render resolution: the engine renders at
    // renderWidth x renderHeight (viewport * scale, rounded) and the browser
    // upscales it to the canvas backing store.
    capture: {
      viewport: { ...VIEWPORT },
      canvasWidth: views.length ? views[0].captureConfig.canvasWidth : null,
      canvasHeight: views.length ? views[0].captureConfig.canvasHeight : null,
      renderWidth: internalWidth,
      renderHeight: internalHeight,
      framesPerView: cfg.frames,
      resetAccumulationBeforeEachView: true,
    },
    internalResolution: { width: internalWidth, height: internalHeight },
    renderer: {
      unmasked: renderer.unmaskedRenderer,
      vendor: renderer.vendor || null,
      fallback: renderer.rendererString || null,
      string: rendererString,
      isSwiftShader,
      // Never claim a real GPU from the flag: report what the browser reports.
      tierClaimMismatch: cfg.tier === 'native' && isSwiftShader,
    },
    sceneConfig,
    actualConfig: sceneConfig,
    overrideCheck: overrideCheck.applied,
    configErrors: overrideCheck.ok ? [] : overrideCheck.mismatches,
    convergence: {
      framesRequested: cfg.frames,
      startFrame,
      endFrame,
      cacheSamples: firstFiniteNumber(finalStats.cacheSamples),
      cacheProgress: firstFiniteNumber(finalStats.cacheProgress),
      cacheFrozen: finalStats.cacheFrozen === true,
      timedOutWaiting: timedOut,
    },
    diagnosticsAttempt: typeof diagAttempt === 'string' ? diagAttempt : String(diagAttempt),
    diagnostics,
    views,
    pageErrors,
    consoleErrors,
  };
  return { manifest, pageErrors };
}

// Second capture of one view into memory (no extra file) for --repeat.
async function repeatCaptureHash(browser, scene, mode, cfg) {
  const page = await browser.newPage({ viewport: { ...VIEWPORT } });
  const url = buildHarnessUrl(cfg.baseUrl, scene, cfg);
  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: cfg.timeoutMs });
  const appFrame = await waitForHarnessFrame(page, cfg.timeoutMs);
  await waitForSettle(appFrame, cfg.frames, cfg.timeoutMs);
  await settleView(appFrame, page, mode, cfg.frames);
  const buf = await appFrame.locator('#gl-canvas').screenshot();
  await page.close().catch(() => {});
  if (!buf || buf.length === 0) throw new Error(`repeat screenshot empty for scene "${scene}" view ${mode}`);
  return sha256Hex(Buffer.from(buf));
}

async function main() {
  const raw = parseArgs(process.argv.slice(2));
  if (raw.help) {
    printHelp();
    process.exit(0);
  }
  const tier = String(raw.tier).toLowerCase();
  if (tier !== 'swiftshader' && tier !== 'native') fail('--tier must be swiftshader|native');
  const scenes = parseScenes(raw.scenes);
  const views = parseViews(raw.views);
  const frames = parsePositiveInt(raw.frames, '--frames');
  const maxCacheSamples = parsePositiveInt(raw.maxCacheSamples, '--max-cache-samples');
  const seed = parsePositiveInt(raw.seed, '--seed');
  const timeoutMs = parsePositiveInt(raw.timeoutMs, '--timeout-ms');
  const overrides = buildOverrides(raw);
  let renderScale = null;
  if (raw.renderScale !== null) {
    const n = Number(raw.renderScale);
    if (!Number.isFinite(n) || n < 0.35 || n > 1.0) fail('--render-scale must be a number in 0.35..1.0');
    renderScale = n;
  }
  let baseUrl = String(raw.baseUrl).replace(/\/+$/, '');
  try {
    const u = new URL(baseUrl);
    if (u.protocol !== 'http:' && u.protocol !== 'https:') fail('--base-url must be http(s)');
  } catch {
    fail(`--base-url is not a URL: ${raw.baseUrl}`);
  }
  const outputDir = raw.output ? String(raw.output) : path.join('docs', 'baseline', tier);

  const cfg = {
    baseUrl, tier, scenes, views, frames, maxCacheSamples,
    renderScale, overrides, seed, repeat: raw.repeat, timeoutMs, outputDir,
    browserVersion: 'unknown',
  };

  // Never delete existing output; only ensure the directory exists.
  await fs.promises.mkdir(outputDir, { recursive: true });

  const launchArgs = tier === 'swiftshader'
    ? ['--use-gl=angle', '--use-angle=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist']
    : [];
  let browser = null;
  const closeBrowser = async () => {
    if (browser) {
      try { await browser.close(); } catch { /* already closed */ }
      browser = null;
    }
  };
  process.on('SIGINT', () => {
    console.error('\ncapture-baseline: interrupted (SIGINT)');
    closeBrowser().finally(() => process.exit(130));
  });

  try {
    browser = await chromium.launch({ headless: true, args: launchArgs });
  } catch (e) {
    fail(`could not launch Chromium: ${(e && e.message) || e}`);
  }
  try {
    cfg.browserVersion = await browser.version();
  } catch { /* keep unknown */ }
  console.log(`[baseline] tier=${tier} scenes=${scenes.join(',')} views=${views.join(',')} frames=${frames} out=${outputDir}`);
  const overrideKeys = Object.keys(overrides);
  console.log(`[baseline] overrides=${overrideKeys.length ? JSON.stringify(overrides) : 'none (scene defaults)'}`);

  let failed = false;
  for (let i = 0; i < scenes.length; i++) {
    const scene = scenes[i];
    try {
      const { manifest, pageErrors } = await captureScene(browser, scene, cfg);
      if (i === 0 && cfg.repeat) {
        const mode = views[0];
        console.log(`[baseline] ${scene}: --repeat re-capturing view=${mode}`);
        const second = await repeatCaptureHash(browser, scene, mode, cfg);
        const firstEntry = manifest.views.find((v) => v.mode === mode);
        const identical = !!firstEntry && firstEntry.sha256 === second;
        // Only present when --repeat was requested.
        manifest.byteIdentical = {
          view: mode,
          firstSha256: firstEntry ? firstEntry.sha256 : null,
          secondSha256: second,
          identical,
        };
        console.log(`[baseline] ${scene}: repeat byte-identical=${identical}`);
        if (!identical) {
          const outPath = path.join(outputDir, `${scene}.json`);
          await fs.promises.writeFile(outPath, JSON.stringify(manifest, null, 2) + '\n');
          throw new Error(
            `repeat mismatch for scene "${scene}" view ${mode}: ${firstEntry ? firstEntry.sha256 : '?'} != ${second}`,
          );
        }
      }
      const outPath = path.join(outputDir, `${scene}.json`);
      await fs.promises.writeFile(outPath, JSON.stringify(manifest, null, 2) + '\n');
      console.log(`[baseline] ${scene}: wrote ${outPath}`);
      if (pageErrors.length > 0) {
        throw new Error(`scene "${scene}" had ${pageErrors.length} page error(s): ${pageErrors[0]}`);
      }
    } catch (e) {
      console.error(`capture-baseline: scene "${scene}" failed: ${(e && e.message) || e}`);
      failed = true;
      break;
    }
  }

  await closeBrowser();
  if (failed) process.exit(2);
  console.log('[baseline] done');
}

main().catch((e) => {
  console.error(`capture-baseline: fatal: ${(e && e.stack) || (e && e.message) || e}`);
  process.exit(2);
});
