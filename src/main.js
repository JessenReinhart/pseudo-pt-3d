import { VoxelWorld } from './world.js';
import { Camera } from './camera.js';
import { PseudoPathTracerEngine } from './engine.js';
import { initUI } from './ui.js';
import { FpsGame, WEAPON_ORDER } from './fps.js';
import { SoundEngine } from './audio.js';

/**
 * Harness mode: `index.html?harness=1` boots a deterministic reference-scene
 * renderer driven by the capture tool (test/harness.html). Detected only from
 * the `harness=1` query param; anything else is a normal app boot.
 *
 * Frame contract (see test/harness.html):
 *   - App frame window exposes `window.__PSEUDO_PT_HARNESS__` once the world,
 *     camera, engine and the first RAF render are all ready.
 *   - { ready, scene, getStats(), getConfig(), setConfig(partial),
 *     setDebugView(mode), resetAccumulation(), setCamera({position,yaw,pitch}),
 *     setScene(name) }
 *   - getStats() returns a copy of engine stats (never the internal object).
 *   - `frames` and `seed` are accepted on the URL for capture bookkeeping.
 *     The shaders derive their RNG from frame index + pixel coords; there is
 *     no seed uniform, so `seed` is parsed and reported but not applied.
 */

/**
 * Bootstraps the Pseudo Path Tracing demo in hybrid mode:
 *   canvas -> WebGL2 check -> VoxelWorld + Camera + engine -> initUI -> RAF.
 *
 * Default mode is Corridor FPS (`fpsMode = true`): `FpsGame` owns the
 * camera (gravity, collision, bots), triplanar corridor textures are on,
 * the weapon viewmodel + muzzle-flash light are fed per frame, and the
 * tactical FPS HUD is driven from `fps.getHudState()`. Courtyard Sandbox
 * restores the free-fly camera and voxel editing (ui.js guards those
 * controls behind sandbox mode).
 *
 * Sibling contracts:
 *   - VoxelWorld: generateCorridorScene/getCorridorSpawn/
 *     getCorridorTargetSlots/generateDefaultScene
 *   - FpsGame: step(dt, {keys, fire}), resetMatch(), setEnabled(bool),
 *     getHudState(), muzzleFlash, activeWeaponId, walkBob, moveSpeed
 *   - SoundEngine: unlock/preload/playFire/playDraw/playReload/playHit/
 *     playKill/playEmpty/playHurt/setMuted
 *   - Engine: init/setConfig/resize/syncWorldIfDirty/resetAccumulation/
 *     render, setMuzzleFlash(active, pos, intensity, color), viewmodel +
 *     viewmodelState, `_useTextures`/`_texturePromise`
 *   - initUI(engine, world, camera, canvas, {isFpsMode}) -> handle with
 *     `keys`, setFpsMode(), setPanelCollapsed(), togglePanel/Hud
 */

// Corridor FPS ambience for the viewmodel overlay (warm concrete bounce).
const VIEWMODEL_AMBIENT = Object.freeze([0.55, 0.5, 0.44]);
const VIEWMODEL_FLASH_COLOR = Object.freeze([1.0, 0.62, 0.28]);

const DEFAULT_CONFIG = Object.freeze({
  renderScale: 0.75,
  giBounces: 2,
  denoisePasses: 2,
  temporalReprojection: true,
  useTemporalReprojection: true,
  dynamicOrbitingLight: true,
  useDynamicLight: true,
  useWorldCache: true,
  // Keep one consistent default with the HTML slider (value="1").
  worldCacheStrength: 1.0,
  maxCacheSamples: 48,
  sunElevation: (45 * Math.PI) / 180,
  sunElevationRad: (45 * Math.PI) / 180,
  sunElevationDeg: 45,
  sunAzimuth: (35 * Math.PI) / 180,
  sunAzimuthRad: (35 * Math.PI) / 180,
  sunAzimuthDeg: 35,
  exposure: 1.0,
  debugView: 0,
  splitPosition: 0.5,
  split: 0.5,
});

const SANDBOX_CAMERA = Object.freeze({ position: [32, 18, 54], yaw: -Math.PI / 2, pitch: -0.18 });

// Harness URL schema. Every value is parsed with a fixed rule; nothing from
// the query string is evaluated.
const HARNESS_SCENES = Object.freeze(['cornell', 'window', 'emissive', 'thinwall', 'dynlight']);
const HARNESS_QUERY_SCHEMA = Object.freeze({
  renderScale: { type: 'number', min: 0.35, max: 1.0 },
  giBounces: { type: 'integer', min: 1, max: 3 },
  denoisePasses: { type: 'integer', min: 0, max: 3 },
  temporalReprojection: { type: 'boolean' },
  useWorldCache: { type: 'boolean' },
  worldCacheStrength: { type: 'number', min: 0, max: 4 },
  maxCacheSamples: { type: 'integer', min: 1, max: 256 },
  exposure: { type: 'number', min: 0.01, max: 16 },
  sunElevationDeg: { type: 'number', min: -90, max: 90 },
  sunAzimuthDeg: { type: 'number', min: 0, max: 360 },
  sunIntensity: { type: 'number', min: 0, max: 64 },
  dynamicOrbitingLight: { type: 'boolean' },
});

function parseHarnessConfig(params) {
  const out = {};
  if (!params) return out;
  for (const key of Object.keys(HARNESS_QUERY_SCHEMA)) {
    if (!params.has(key)) continue;
    const raw = params.get(key);
    const spec = HARNESS_QUERY_SCHEMA[key];
    if (spec.type === 'boolean') {
      const value = String(raw).trim().toLowerCase();
      if (/^(1|true|yes|on)$/.test(value)) out[key] = true;
      else if (/^(0|false|no|off)$/.test(value)) out[key] = false;
      else continue;
    } else {
      const n = Number(raw);
      if (!Number.isFinite(n)) continue;
      out[key] = Math.min(spec.max, Math.max(spec.min, spec.type === 'integer' ? Math.trunc(n) : n));
    }
  }
  return out;
}

/**
 * Scene selection. An explicit `scene=` is returned verbatim so an unknown
 * name fails loudly in applyReferenceScene (no silent fallback to another
 * scene). Without the param, cornell is the default reference scene.
 */
function harnessSceneName(params) {
  const requested = params && typeof params.get === 'function' ? params.get('scene') : null;
  if (requested) return requested;
  return 'cornell';
}

function harnessCameraFromScene(sceneConfig) {
  const cam = sceneConfig && sceneConfig.camera;
  if (!cam || typeof cam !== 'object') return null;
  const pos = Array.isArray(cam.position) && cam.position.length >= 3
    ? cam.position.map(Number) : null;
  const yaw = Number(cam.yaw);
  const pitch = Number(cam.pitch);
  if (!pos || !pos.every(Number.isFinite) || !Number.isFinite(yaw) || !Number.isFinite(pitch)) return null;
  return { position: pos.slice(0, 3), yaw, pitch };
}

function copyStats(stats) {
  const out = {};
  if (!stats || typeof stats !== 'object') return out;
  for (const k of Object.keys(stats)) {
    const v = stats[k];
    if (typeof v === 'number' || typeof v === 'boolean' || typeof v === 'string') out[k] = v;
    else if (k === 'diagnostics' && v && typeof v === 'object') {
      out.diagnostics = { ...v, passes: Array.isArray(v.passes) ? v.passes.map((pass) => ({ ...pass })) : [] };
    }
  }
  return out;
}

function configSnapshot(engine) {
  const cfg = engine && engine.config && typeof engine.config === 'object' ? engine.config : {};
  const out = {};
  for (const k of Object.keys(cfg)) {
    const v = cfg[k];
    if (typeof v === 'number' || typeof v === 'boolean' || typeof v === 'string') out[k] = v;
  }
  return out;
}

function applyCamera(camera, view) {
  if (!camera || !view) return false;
  try {
    if (Array.isArray(camera.position)) {
      camera.position[0] = view.position[0];
      camera.position[1] = view.position[1];
      camera.position[2] = view.position[2];
    } else {
      camera.position = view.position.slice();
    }
    camera.yaw = view.yaw;
    camera.pitch = Math.max(-1.52, Math.min(1.52, view.pitch));
    camera.moved = true;
    // Rebuild matrices and reset previous-frame reprojection state so the
    // next render starts from a clean temporal history.
    if (typeof camera.updateMatrices === 'function') camera.updateMatrices();
    if (typeof camera.snapshotPrev === 'function') camera.snapshotPrev();
    return true;
  } catch (_) {
    return false;
  }
}

/**
 * Read REFERENCE_SCENE_CONFIGS from the world module (worker A contract).
 * Checked as a module namespace export first, then off the world instance /
 * class, so the harness works whether world.js attaches the map to the class
 * or exports it directly. Returns null when world.js has not landed the
 * export yet.
 */
function referenceSceneConfigs(world, moduleExports) {
  try {
    const candidates = [
      moduleExports && moduleExports.REFERENCE_SCENE_CONFIGS,
      world && world.REFERENCE_SCENE_CONFIGS,
      world && world.constructor && world.constructor.REFERENCE_SCENE_CONFIGS,
    ];
    const cfg = candidates.find((c) => c && typeof c === 'object');
    if (!cfg) return null;
    if (Array.isArray(cfg)) {
      const map = {};
      for (const entry of cfg) {
        if (entry && entry.name && entry.config) map[entry.name] = entry.config;
      }
      return map;
    }
    return cfg;
  } catch (_) {
    return null;
  }
}

/**
 * Rebuild the reference world for `name`, apply its explicit camera and
 * renderer parameters, then reset temporal/cache state so the previous frame
 * and baked cache cannot leak into the new scene.
 *
 * `overrides` (parsed and clamped from the URL) are merged after the scene
 * defaults so capture settings win.
 */
function applyReferenceScene(world, camera, engine, name, overrides) {
  if (!world || typeof world.generateReferenceScene !== 'function') return null;
  // generateReferenceScene throws RangeError on unknown names, rebuilds the
  // 64^3 volume deterministically and returns REFERENCE_SCENE_CONFIGS[name].
  let sceneConfig = null;
  try {
    sceneConfig = world.generateReferenceScene(name);
  } catch (_) {
    return null;
  }
  if (!sceneConfig || typeof sceneConfig !== 'object') return null;

  // Scene `renderer` defaults first, capture overrides after (overrides win).
  // Sun degrees convert to engine radians via buildHarnessEngineConfig.
  const merged = {};
  const sceneRenderer = sceneConfig.renderer && typeof sceneConfig.renderer === 'object'
    ? sceneConfig.renderer
    : (sceneConfig.render && typeof sceneConfig.render === 'object' ? sceneConfig.render : null);
  if (sceneRenderer) Object.assign(merged, sceneRenderer);
  Object.assign(merged, overrides || {});
  const render = buildHarnessEngineConfig(merged);

  const cameraOverride = (sceneConfig.camera && typeof sceneConfig.camera === 'object')
    && (Array.isArray(sceneConfig.camera.position) || typeof sceneConfig.camera.yaw === 'number')
    ? sceneConfig.camera : null;

  if (camera && cameraOverride && applyCamera(camera, cameraOverride)) {
    // Camera changed: invalidate reprojection history before the cache bake.
    if (typeof camera.snapshotPrev === 'function') camera.snapshotPrev();
  }

  if (engine) {
    if (typeof engine.syncWorldIfDirty === 'function') engine.syncWorldIfDirty();
    if (typeof engine.invalidateCache === 'function') engine.invalidateCache();
    if (typeof engine.resetAccumulation === 'function') engine.resetAccumulation();
    if (typeof engine.setConfig === 'function' && Object.keys(render).length > 0) {
      engine.setConfig(render);
    }
  }
  return { name, config: sceneConfig, camera: cameraOverride, render };
}

function normalizeHarnessCamera(view) {
  if (!view || typeof view !== 'object') return null;
  const pos = Array.isArray(view.position) && view.position.length >= 3
    ? view.position.slice(0, 3).map(Number) : null;
  const yaw = Number(view.yaw);
  const pitch = Number(view.pitch);
  if (!pos || !pos.every(Number.isFinite) || !Number.isFinite(yaw) || !Number.isFinite(pitch)) return null;
  return { position: pos, yaw, pitch: Math.max(-1.52, Math.min(1.52, pitch)) };
}

/**
 * Map either a URLSearchParams or a plain object into engine.setConfig keys.
 * Sun degrees convert to radians; unknown keys are dropped (no eval, no
 * arbitrary property passthrough).
 */
function buildHarnessEngineConfig(source) {
  const raw = {};
  if (source && typeof source.get === 'function' && typeof source.has === 'function') {
    Object.assign(raw, parseHarnessConfig(source));
  } else if (source && typeof source === 'object') {
    for (const k of Object.keys(HARNESS_QUERY_SCHEMA)) {
      if (!Object.prototype.hasOwnProperty.call(source, k)) continue;
      const v = source[k];
      if (v === undefined || v === null) continue;
      const spec = HARNESS_QUERY_SCHEMA[k];
      if (spec.type === 'boolean') {
        raw[k] = typeof v === 'string' ? /^(1|true|yes|on)$/i.test(v) : !!v;
      } else {
        const n = Number(v);
        if (!Number.isFinite(n)) continue;
        raw[k] = spec.type === 'integer' ? Math.trunc(n) : n;
      }
    }
  }
  const out = {};
  const numOr = (v) => {
    const n = Number(v);
    return Number.isFinite(n) ? n : undefined;
  };
  const degToRad = (d) => (d * Math.PI) / 180;
  if (raw.sunElevationDeg !== undefined) {
    const n = numOr(raw.sunElevationDeg);
    if (n !== undefined) out.sunElevation = degToRad(Math.max(-90, Math.min(90, n)));
  } else if (raw.sunElevation !== undefined) {
    const n = numOr(raw.sunElevation);
    if (n !== undefined) out.sunElevation = n;
  }
  if (raw.sunAzimuthDeg !== undefined) {
    const n = numOr(raw.sunAzimuthDeg);
    if (n !== undefined) out.sunAzimuth = degToRad(Math.max(0, Math.min(360, n)));
  } else if (raw.sunAzimuth !== undefined) {
    const n = numOr(raw.sunAzimuth);
    if (n !== undefined) out.sunAzimuth = n;
  }
  for (const k of [
    'renderScale', 'giBounces', 'denoisePasses', 'temporalReprojection',
    'useWorldCache', 'worldCacheStrength', 'maxCacheSamples', 'exposure',
    'sunIntensity', 'dynamicOrbitingLight',
  ]) {
    if (raw[k] === undefined) continue;
    if (k === 'temporalReprojection' || k === 'useWorldCache' || k === 'dynamicOrbitingLight') {
      out[k] = !!raw[k];
    } else {
      const n = numOr(raw[k]);
      if (n !== undefined) out[k] = n;
    }
  }
  if (source && typeof source === 'object'
    && !(typeof source.get === 'function' && typeof source.has === 'function')) {
    const dbg = numOr(source.debugView !== undefined ? source.debugView : source.debugMode);
    if (dbg !== undefined) out.debugMode = Math.max(0, Math.min(8, Math.trunc(dbg)));
  }
  return out;
}

function setLoading(pct, label) {
  const screen = document.getElementById('loading-screen');
  if (!screen || screen.hidden) return;
  const clamped = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
  const fill = document.getElementById('loading-bar-fill');
  const bar = document.getElementById('loading-bar');
  const status = document.getElementById('loading-status');
  const pctEl = document.getElementById('loading-pct');
  if (fill) fill.style.width = `${clamped}%`;
  if (bar) bar.setAttribute('aria-valuenow', String(clamped));
  if (status && label) status.textContent = label;
  if (pctEl) pctEl.textContent = `${clamped}%`;
}

function hideLoading(immediate) {
  const screen = document.getElementById('loading-screen');
  if (!screen) return;
  if (immediate) {
    screen.classList.add('is-hidden');
    screen.hidden = true;
    screen.setAttribute('aria-hidden', 'true');
    return;
  }
  screen.classList.add('is-hidden');
  screen.setAttribute('aria-hidden', 'true');
  // Drop out of compositing entirely once the opacity fade finishes.
  const finish = () => { screen.hidden = true; };
  screen.addEventListener('transitionend', finish, { once: true });
  setTimeout(finish, 600);
}

function yieldFrame() {
  return new Promise((resolve) => {
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(() => resolve());
    else setTimeout(resolve, 0);
  });
}

function showError(title, message, hint) {
  const banner = document.getElementById('error-banner');
  const titleEl = document.getElementById('error-title');
  const messageEl = document.getElementById('error-message');
  const hintEl = document.getElementById('error-hint');
  if (titleEl) titleEl.textContent = title;
  if (messageEl) messageEl.textContent = message;
  if (hintEl) hintEl.textContent = hint || '';
  if (banner) banner.hidden = false;
  // Hide the loading overlay immediately so the error banner is visible.
  hideLoading(true);
  console.error(`[pseudo-pt] ${title}: ${message}`);
}

function webgl2Available() {
  try {
    const probe = document.createElement('canvas');
    const gl = probe.getContext('webgl2', { failIfMajorPerformanceCaveat: false });
    return !!gl;
  } catch (_) {
    return false;
  }
}

function viewportSize() {
  const w = window.innerWidth || 1;
  const h = window.innerHeight || 1;
  return { w, h };
}

function isTypingTarget(target) {
  if (!target) return false;
  const tag = target.tagName;
  if (target.isContentEditable || tag === 'SELECT' || tag === 'TEXTAREA') return true;
  if (tag === 'INPUT') {
    return !['range', 'checkbox', 'radio', 'button'].includes(target.type);
  }
  return false;
}

/**
 * Harness-only boot. Same renderer, but none of the game systems:
 * no FpsGame (bots/physics), no SoundEngine, no viewmodel overlay, no
 * pointer-lock / edit / gameplay handlers, no gameplay HUD update. Only the
 * canvas and the render loop are kept. The render loop deliberately ignores
 * keyboard state and pointer-lock deltas so frames are purely camera-driven.
 *
 * World/camera/engine are all initialized here, then the scene defaults +
 * URL overrides are applied via applyReferenceScene(). The capture API
 * `window.__PSEUDO_PT_HARNESS__` is published after the render loop is live.
 */
async function runHarnessBoot(canvas, params) {
  let world = null;
  let camera = null;
  let engine = null;

  setLoading(10, 'Generating reference scene (harness)');
  await yieldFrame();

  try {
    world = new VoxelWorld();
  } catch (err) {
    showError(
      'Voxel world failed to initialise',
      String(err && err.message ? err.message : err),
      'Check src/world.js exports (GRID_SIZE, MATERIALS, VoxelWorld).',
    );
    return;
  }
  await yieldFrame();

  try {
    camera = new Camera();
  } catch (err) {
    showError(
      'Camera failed to initialise',
      String(err && err.message ? err.message : err),
      'Check src/camera.js exports (Camera).',
    );
    return;
  }

  // Defensive defaults if the camera constructor leaves state unset.
  try {
    if (camera && camera.position === undefined) camera.position = [32, 28, 52];
    if (camera && camera.yaw === undefined) camera.yaw = Math.PI * 0.75;
    if (camera && camera.pitch === undefined) camera.pitch = -0.2;
    if (camera && camera.moved === undefined) camera.moved = false;
    if (camera && typeof camera.setAspect === 'function') {
      const { w, h } = viewportSize();
      camera.setAspect(w / h);
    }
  } catch (_) { /* non-fatal */ }

  try {
    engine = new PseudoPathTracerEngine(canvas, world, camera);
  } catch (_) {
    try {
      engine = new PseudoPathTracerEngine();
    } catch (err) {
      showError(
        'Renderer failed to initialise',
        String(err && err.message ? err.message : err),
        'Check src/engine.js exports (PseudoPathTracerEngine).',
      );
      return;
    }
  }

  try {
    if (engine && typeof engine.init === 'function') {
      await engine.init((pct, label) => setLoading(pct, label));
    }
    if (engine && typeof engine.setConfig === 'function') engine.setConfig({ ...DEFAULT_CONFIG });
    if (engine && typeof engine.resize === 'function') {
      const { w, h } = viewportSize();
      engine.resize(w, h);
    }
  } catch (err) {
    showError(
      'Renderer init failed',
      String(err && err.message ? err.message : err),
      'Ensure you are on a WebGL2-capable browser/GPU and serve the files over http(s), not file://.',
    );
    return;
  }

  // Keep texture and viewmodel paths inert in harness mode: the reference
  // scenes are procedural and the harness camera must not pay for weapon
  // overlay work. Guard because engine internals may change names.
  try {
    if (engine) {
      engine._useTextures = false;
      engine.viewmodelState = null;
      engine.viewmodel = null;
    }
  } catch (_) { /* ignore */ }

  // Informative scene list: combine world-module exports (when present) with
  // the fixed reference set so setScene() validates unknown names early.
  let worldModule = null;
  let knownScenes = HARNESS_SCENES;
  try {
    worldModule = await import('./world.js');
    if (worldModule) {
      const names = new Set(HARNESS_SCENES);
      if (Array.isArray(worldModule.REFERENCE_SCENE_NAMES)) {
        for (const n of worldModule.REFERENCE_SCENE_NAMES) names.add(String(n));
      }
      const moduleConfigs = worldModule.REFERENCE_SCENE_CONFIGS;
      if (moduleConfigs && typeof moduleConfigs === 'object') {
        for (const n of Object.keys(moduleConfigs)) names.add(String(n));
      }
      knownScenes = Object.freeze(Array.from(names).sort());
    }
  } catch (_) {
    worldModule = null;
  }

  const baseScene = harnessSceneName(params);

  // Apply scene explicitly via its exported config, then layer URL overrides
  // on top. Unknown scenes fail loudly (no corridor fallback).
  const overrides = buildHarnessEngineConfig(params);
  const applied = applyReferenceScene(world, camera, engine, baseScene, overrides);
  if (!applied) {
    showError(
      'Reference scene unavailable',
      `Scene "${params.get('scene') || baseScene}" is not exported by src/world.js yet.`,
      'Expected VoxelWorld.generateReferenceScene(name) + REFERENCE_SCENE_CONFIGS from worker A.',
    );
    return;
  }
  const sceneView = harnessCameraFromScene(applied.config);
  if (sceneView) applyCamera(camera, sceneView);

  if (engine) {
    try {
      engine.viewmodel = null;
      engine.viewmodelState = null;
      engine._useTextures = false;
      if (typeof engine.setMuzzleFlash === 'function') {
        engine.setMuzzleFlash(false, [0, 0, 0], 0, [1, 1, 1]);
      }
    } catch (_) { /* ignore */ }
  }

  function onResize() {
    const { w, h } = viewportSize();
    try {
      if (camera && typeof camera.setAspect === 'function') camera.setAspect(w / h);
    } catch (_) { /* ignore */ }
    try {
      if (engine && typeof engine.resize === 'function') engine.resize(w, h);
    } catch (err) {
      console.warn('[pseudo-pt harness] resize failed:', err);
    }
  }
  window.addEventListener('resize', onResize);
  onResize();

  // Deterministic-fixed render config: continuous accumulation until the
  // capture tool reads frames; camera matrices are reset after every change.
  try {
    if (camera && typeof camera.updateMatrices === 'function') camera.updateMatrices();
    if (camera && typeof camera.snapshotPrev === 'function') camera.snapshotPrev();
    if (engine && typeof engine.syncWorldIfDirty === 'function') engine.syncWorldIfDirty();
    if (engine && typeof engine.invalidateCache === 'function') engine.invalidateCache();
  } catch (_) { /* ignore */ }

  // Engine.init() warms its own pipeline with two frames. The harness owns a
  // separate fixed-step clock, so reset the shader frame index after the
  // reference scene invalidates the warm-up cache and before capture begins.
  try {
    if (engine) {
      engine.frameIndex = 0;
      if (typeof engine.resetAccumulation === 'function') engine.resetAccumulation();
    }
  } catch (_) { /* optional engine internals */ }
  // Keep the render loop paused until the capture controller explicitly
  // advances it. This prevents load/RAF timing from shifting shader frame RNG.
  // The game-mode HUD (panel, telemetry, hotbar, hints) is not wired in harness
  // mode; hide it so only the canvas is visible.
  const gameHud = document.getElementById('hud');
  if (gameHud) { gameHud.hidden = true; gameHud.style.display = 'none'; }
  setLoading(100, 'Ready');
  hideLoading(false);

  // Harness render loop: no keyboard movement, no FPS step, no sound. Time is
  // frame-count based (1/60s per frame) instead of wall clock, so the
  // orbiting dynamic light lands at the same position after N frames on
  // every run; capture tools can therefore reproduce a given frame.
  let loopLive = false;
  let loopPaused = true;
  let frameCount = 0;
  function frame() {
    requestAnimationFrame(frame);
    loopLive = true;
    if (loopPaused) return;
    try {
      if (engine && typeof engine.render === 'function') {
        engine.render(frameCount / 60);
      }
      frameCount += 1;
    } catch (err) {
      console.error('[pseudo-pt harness] frame error:', err);
    }
  }
  requestAnimationFrame(frame);

  // Publish the capture API after the loop is scheduled: the first RAF tick
  // renders at the next animation frame, so gate readiness on loop liveness.
  const waitForFirstTick = () => new Promise((resolve) => {
    const poll = () => {
      if (loopLive) resolve();
      else requestAnimationFrame(poll);
    };
    poll();
  });
  await waitForFirstTick();

  const parsedSeed = (() => {
    if (!params.has('seed')) return null;
    const n = Number(params.get('seed'));
    return Number.isFinite(n) ? Math.trunc(n) : null;
  })();
  const framesTarget = (() => {
    if (!params.has('frames')) return null;
    const n = Number(params.get('frames'));
    return Number.isFinite(n) && n > 0 ? Math.trunc(n) : null;
  })();

  // Mutable scene name so setScene() updates the reported scene without
  // re-creating the API object (capture code holds one reference).
  const apiState = { scene: applied.name };

  const api = {
    get ready() { return !!(engine && engine.ready); },
    get frameIndex() { return frameCount; },
    get scene() { return apiState.scene; },
    get scenes() { return knownScenes; },
    get seed() { return parsedSeed; },
    get frames() { return framesTarget; },
    // No seed hook exists in the renderer (RNG is frame-index + pixel based);
    // `seed` is parsed and reported for capture bookkeeping only.
    get seedApplied() { return false; },
    getStats() {
      try {
        if (engine && typeof engine.getStats === 'function') return copyStats(engine.getStats());
      } catch (_) { /* ignore */ }
      return {};
    },
    getConfig() { return configSnapshot(engine); },
    setDiagnostics(options = {}) {
      if (!engine || typeof engine.setDiagnostics !== 'function') return false;
      engine.setDiagnostics(options);
      return true;
    },
    pollDiagnostics() {
      if (engine && typeof engine.pollDiagnostics === 'function') return copyStats(engine.pollDiagnostics());
      return copyStats(engine && typeof engine.getStats === 'function' ? engine.getStats() : {});
    },
    pause() { loopPaused = true; return frameCount; },
    resume() { loopPaused = false; return frameCount; },
    renderFrames(count = 1) {
      loopPaused = true;
      const requested = Number(count);
      const n = Number.isFinite(requested) ? Math.max(0, Math.min(4096, Math.trunc(requested))) : 1;
      for (let i = 0; i < n; i++) {
        if (engine && typeof engine.render === 'function') engine.render(frameCount / 60);
        frameCount += 1;
      }
      return { frameIndex: frameCount, ...copyStats(engine && typeof engine.getStats === 'function' ? engine.getStats() : {}) };
    },
    setConfig(partial) {
      const next = buildHarnessEngineConfig(partial);
      if (engine && typeof engine.setConfig === 'function' && Object.keys(next).length > 0) {
        engine.setConfig(next);
      }
      try {
        if (camera && typeof camera.updateMatrices === 'function') camera.updateMatrices();
        if (camera && typeof camera.snapshotPrev === 'function') camera.snapshotPrev();
        if (engine && typeof engine.syncWorldIfDirty === 'function') engine.syncWorldIfDirty();
        if (engine && typeof engine.resetAccumulation === 'function') engine.resetAccumulation();
      } catch (_) { /* ignore */ }
      return configSnapshot(engine);
    },
    setDebugView(mode) {
      const n = Math.max(0, Math.min(8, Math.trunc(Number(mode) || 0)));
      if (engine && typeof engine.setConfig === 'function') engine.setConfig({ debugMode: n });
      if (engine && typeof engine.resetAccumulation === 'function') engine.resetAccumulation();
      return n;
    },
    resetAccumulation() {
      if (engine && typeof engine.syncWorldIfDirty === 'function') {
        try { engine.syncWorldIfDirty(); } catch (_) { /* ignore */ }
      }
      if (engine && typeof engine.resetAccumulation === 'function') {
        try { engine.resetAccumulation(); } catch (_) { /* ignore */ }
      }
      try {
        if (engine && typeof engine.getStats === 'function') return copyStats(engine.getStats());
      } catch (_) { /* ignore */ }
      return {};
    },
    setCamera(view) {
      const normalized = normalizeHarnessCamera(view);
      if (!normalized) return false;
      if (!applyCamera(camera, normalized)) return false;
      try {
        if (engine && typeof engine.syncWorldIfDirty === 'function') engine.syncWorldIfDirty();
        if (engine && typeof engine.resetAccumulation === 'function') engine.resetAccumulation();
      } catch (_) { /* ignore */ }
      return true;
    },
    setScene(name) {
      const next = applyReferenceScene(world, camera, engine, String(name), overrides);
      if (!next) return false;
      try {
        if (engine) {
          engine.viewmodel = null;
          engine.viewmodelState = null;
          engine._useTextures = false;
          if (typeof engine.setMuzzleFlash === 'function') {
            engine.setMuzzleFlash(false, [0, 0, 0], 0, [1, 1, 1]);
          }
        }
        const view = harnessCameraFromScene(next.config);
        if (view) applyCamera(camera, view);
        if (engine && typeof engine.syncWorldIfDirty === 'function') engine.syncWorldIfDirty();
        if (engine && typeof engine.invalidateCache === 'function') engine.invalidateCache();
      } catch (_) { /* ignore */ }
      apiState.scene = next.name;
      return true;
    },
  };

  try {
    window.__PSEUDO_PT_HARNESS__ = api;
  } catch (_) { /* ignore */ }
}

async function boot() {
  // Harness detection: only `harness=1` switches the app into reference-scene
  // capture mode. No query param (or any other value) keeps normal boot.
  const harnessParams = new URLSearchParams(window.location.search);
  const harnessMode = harnessParams.get('harness') === '1';

  const canvas = document.getElementById('gl-canvas');
  if (!canvas) {
    showError(
      'Renderer canvas missing',
      'Could not find #gl-canvas. Check index.html.',
      'Serve the project root with `python3 -m http.server 8080` and open http://localhost:8080.',
    );
    return;
  }

  if (!webgl2Available()) {
    showError(
      'WebGL2 unavailable',
      'Your browser or GPU could not create a WebGL2 context. This demo requires WebGL2 (TEXTURE_3D voxel grid + compute-style fragment passes).',
      'Try a recent Chrome, Edge, or Firefox with hardware acceleration enabled, and check chrome://gpu (or about:support). Very old drivers may need updating.',
    );
    return;
  }

  let world;
  let camera;
  let engine;
  let uiHandle;
  let sound;
  let fps;

  // Corridor FPS is the default mode on boot.
  let fpsMode = true;
  let audioUnlocked = false;
  let muted = false;
  let triggerDown = false;
  let lastMouseDX = 0;
  let lastMouseDY = 0;
  let wasGameOver = false;

  // Heap-allocated viewmodel state: engine.render() reads this object, so
  // reuse one instance and mutate fields instead of allocating per frame.
  const viewmodelState = {
    weaponId: null,
    walkBob: 0,
    moveSpeed: 0,
    flashIntensity: 0,
    flashColor: VIEWMODEL_FLASH_COLOR,
    ambientColor: VIEWMODEL_AMBIENT,
    mouseDX: 0,
    mouseDY: 0,
  };

  setLoading(5, 'Generating voxel world');
  await yieldFrame();

  if (harnessMode) {
    await runHarnessBoot(canvas, harnessParams);
    return;
  }

  try {
    world = new VoxelWorld();
    // Default boot builds the corridor; sandbox mode rebuilds the courtyard.
    if (world && typeof world.generateCorridorScene === 'function') {
      world.generateCorridorScene();
    } else if (world && typeof world.generateDefaultScene === 'function') {
      world.generateDefaultScene();
    }
  } catch (err) {
    showError(
      'Voxel world failed to initialise',
      String(err && err.message ? err.message : err),
      'Check src/world.js exports (GRID_SIZE, MATERIALS, VoxelWorld).',
    );
    return;
  }
  await yieldFrame();

  try {
    camera = new Camera();
  } catch (_) {
    try {
      camera = new Camera();
    } catch (err) {
      showError(
        'Camera failed to initialise',
        String(err && err.message ? err.message : err),
        'Check src/camera.js exports (Camera).',
      );
      return;
    }
  }

  // Defensive defaults if the camera constructor leaves state unset.
  try {
    if (camera && camera.position === undefined) camera.position = [32, 28, 52];
    if (camera && camera.yaw === undefined) camera.yaw = Math.PI * 0.75;
    if (camera && camera.pitch === undefined) camera.pitch = -0.2;
    if (camera && camera.moved === undefined) camera.moved = false;
  } catch (_) { /* ignore */ }
  try {
    if (camera && typeof camera.setAspect === 'function') {
      const { w, h } = viewportSize();
      camera.setAspect(w / h);
    }
  } catch (_) { /* non-fatal */ }

  try {
    engine = new PseudoPathTracerEngine(canvas, world, camera);
  } catch (_) {
    try {
      engine = new PseudoPathTracerEngine();
    } catch (err) {
      showError(
        'Renderer failed to initialise',
        String(err && err.message ? err.message : err),
        'Check src/engine.js exports (PseudoPathTracerEngine).',
      );
      return;
    }
  }

  try {
    if (engine && typeof engine.init === 'function') {
      await engine.init((pct, label) => setLoading(pct, label));
    }
    if (engine && typeof engine.setConfig === 'function') engine.setConfig({ ...DEFAULT_CONFIG });
    if (engine && typeof engine.resize === 'function') {
      const { w, h } = viewportSize();
      engine.resize(w, h);
    }
  } catch (err) {
    showError(
      'Renderer init failed',
      String(err && err.message ? err.message : err),
      'Ensure you are on a WebGL2-capable browser/GPU and serve the files over http(s), not file://.',
    );
    return;
  }

  // Audio + FPS controller. SoundEngine self-unlocks on the first gesture;
  // `unlockAudio` below is the explicit first-gesture path from main.
  try {
    sound = new SoundEngine();
  } catch (err) {
    console.warn('[pseudo-pt] sound engine failed:', err);
    sound = null;
  }
  try {
    fps = new FpsGame(world, camera, sound, { enabled: fpsMode });
  } catch (err) {
    console.warn('[pseudo-pt] fps controller failed:', err);
    fps = null;
  }

  function unlockAudio() {
    if (audioUnlocked) return;
    audioUnlocked = true;
    try {
      if (sound && typeof sound.unlock === 'function') {
        const pending = sound.unlock();
        if (pending && typeof pending.catch === 'function') pending.catch(() => {});
      }
      if (sound && typeof sound.preload === 'function') {
        const pending = sound.preload();
        if (pending && typeof pending.catch === 'function') pending.catch(() => {});
      }
    } catch (_) { /* audio is best-effort */ }
  }

  // Pass the live mode getter so ui.js guards read main's `fpsMode` directly.
  try {
    uiHandle = initUI(engine, world, camera, canvas, { isFpsMode: () => fpsMode });
  } catch (err) {
    showError(
      'UI failed to initialise',
      String(err && err.message ? err.message : err),
      'The renderer is ready but HUD wiring failed. See console for details.',
    );
    return;
  }

  const keys = uiHandle && uiHandle.keys instanceof Set ? uiHandle.keys : new Set();

  /* ------------------------------------------------------- texture toggle */
  // Engine has no public setter: `_texturePromise` resolves to the loaded
  // count after `_startTextureLoad` uploads all three corridor textures.
  // Enable uUseTextures as soon as they exist, and never force it on when
  // loads failed (neutral 1x1 fallbacks would wash out the courtyard).
  async function enableCorridorTexturesNow() {
    if (!engine) return;
    if (engine._texturePromise && typeof engine._texturePromise.then === 'function') {
      try {
        const loaded = await engine._texturePromise;
        // User may have toggled to sandbox while textures streamed in.
        engine._useTextures = fpsMode && loaded === 3;
      } catch (_) {
        engine._useTextures = false;
      }
      return;
    }
    // No in-flight load: init already kicked it off, so trust the count.
    if (fpsMode && engine._texturesLoaded === 3) engine._useTextures = true;
  }

  function setTexturesEnabled(enabled) {
    if (!engine) return;
    if (enabled) {
      void enableCorridorTexturesNow();
    } else {
      engine._useTextures = false;
      if (typeof engine.resetAccumulation === 'function') engine.resetAccumulation();
    }
  }

  /* ------------------------------------------------------------ FPS HUD */
  const hudEls = {
    root: document.getElementById('fps-hud'),
    wave: document.getElementById('hud-wave'),
    score: document.getElementById('hud-score'),
    targets: document.getElementById('hud-targets'),
    hpNum: document.getElementById('hud-hp-num'),
    hpFill: document.getElementById('hud-hp-fill'),
    weaponName: document.getElementById('hud-weapon-name'),
    ammo: document.getElementById('hud-ammo'),
    reserve: document.getElementById('hud-reserve'),
    reloadFill: document.getElementById('hud-reload-fill'),
    clickToPlay: document.getElementById('hud-click-to-play'),
    vignette: document.getElementById('damage-vignette'),
    crosshair: document.getElementById('crosshair'),
    gameOver: document.getElementById('game-over-overlay'),
    goWave: document.getElementById('go-wave'),
    goKills: document.getElementById('go-kills'),
    goScore: document.getElementById('go-score'),
    pills: Array.from(document.querySelectorAll('#hud-weapon-pills .wpill')),
  };

  function updateFpsHud(hud) {
    if (!hudEls.root || !hud) return;
    if (hudEls.wave) hudEls.wave.textContent = String(hud.wave);
    if (hudEls.score) hudEls.score.textContent = String(hud.score);
    if (hudEls.targets) hudEls.targets.textContent = String(hud.aliveTargets);
    if (hudEls.hpNum) {
      hudEls.hpNum.textContent = String(Math.ceil(hud.hp));
      hudEls.hpNum.classList.toggle('low', hud.hp < 35);
    }
    if (hudEls.hpFill) {
      const pct = Math.max(0, Math.min(100, (hud.hp / Math.max(1, hud.maxHp || 100)) * 100));
      hudEls.hpFill.style.width = `${pct}%`;
      hudEls.hpFill.classList.toggle('low', hud.hp < 35);
    }
    if (hudEls.weaponName) hudEls.weaponName.textContent = hud.weaponName || hud.weaponId || '';
    if (hudEls.ammo) {
      hudEls.ammo.textContent = hud.weaponId === 'knife' ? '--' : String(hud.ammo);
      hudEls.ammo.classList.toggle('low', hud.weaponId !== 'knife' && hud.ammo <= Math.max(2, Math.ceil((hud.maxAmmo || 30) * 0.2)));
    }
    if (hudEls.reserve) hudEls.reserve.textContent = String(hud.reserve);
    if (hudEls.reloadFill) {
      hudEls.reloadFill.style.width = hud.reloading ? `${Math.round(hud.reloadProgress * 100)}%` : '0%';
    }
    for (const pill of hudEls.pills) {
      const active = pill.dataset.weapon === hud.weaponId;
      pill.classList.toggle('active', active);
      pill.setAttribute('aria-pressed', active ? 'true' : 'false');
    }
    if (hudEls.vignette) hudEls.vignette.classList.toggle('on', hud.hp < 35 || !!hud.gameOver);
    if (hudEls.crosshair) {
      hudEls.crosshair.classList.toggle('hit', hud.hitmarker > 0 && !hud.hitmarkerKill);
      hudEls.crosshair.classList.toggle('kill', hud.hitmarker > 0 && !!hud.hitmarkerKill);
    }
    if (hudEls.gameOver) {
      if (hud.gameOver) {
        if (!wasGameOver) {
          if (hudEls.goWave) hudEls.goWave.textContent = String(hud.wave);
          if (hudEls.goKills) hudEls.goKills.textContent = String(hud.kills);
          if (hudEls.goScore) hudEls.goScore.textContent = String(hud.score);
          hudEls.gameOver.hidden = false;
          try { if (document.exitPointerLock) document.exitPointerLock(); } catch (_) { /* ignore */ }
        }
      } else {
        hudEls.gameOver.hidden = true;
      }
    }
    wasGameOver = !!hud.gameOver;
  }

  function syncClickToPlay() {
    if (!hudEls.clickToPlay) return;
    const locked = typeof document !== 'undefined' && document.pointerLockElement === canvas;
    hudEls.clickToPlay.hidden = !fpsMode || locked || wasGameOver;
  }

  /* ---------------------------------------------------------- mode switch */
  const modeBtnFps = document.getElementById('mode-btn-fps');
  const modeBtnSandbox = document.getElementById('mode-btn-sandbox');

  function syncModeButtons() {
    if (modeBtnFps) {
      modeBtnFps.classList.toggle('active', fpsMode);
      modeBtnFps.setAttribute('aria-pressed', fpsMode ? 'true' : 'false');
    }
    if (modeBtnSandbox) {
      modeBtnSandbox.classList.toggle('active', !fpsMode);
      modeBtnSandbox.setAttribute('aria-pressed', fpsMode ? 'false' : 'true');
    }
  }

  function setFpsMode(next) {
    fpsMode = !!next;
    if (uiHandle && typeof uiHandle.setFpsMode === 'function') uiHandle.setFpsMode(fpsMode);
    syncModeButtons();
    if (hudEls.root) hudEls.root.hidden = !fpsMode;
    if (hudEls.crosshair) {
      hudEls.crosshair.classList.remove('hit', 'kill');
      hudEls.crosshair.hidden = !fpsMode;
    }
    triggerDown = false;
    lastMouseDX = 0;
    lastMouseDY = 0;

    if (fpsMode) {
      // Corridor FPS: reset match rebuilds the corridor + waves + spawn.
      setTexturesEnabled(true);
      if (fps && typeof fps.setEnabled === 'function') fps.setEnabled(true);
      if (fps && typeof fps.resetMatch === 'function') {
        try { fps.resetMatch(); } catch (err) { console.warn('[pseudo-pt] resetMatch failed:', err); }
      }
      wasGameOver = false;
      if (hudEls.gameOver) hudEls.gameOver.hidden = true;
      if (engine) engine.viewmodelState = viewmodelState;
    } else {
      // Courtyard Sandbox: free-fly camera + voxel editing, no FPS systems.
      if (fps && typeof fps.setEnabled === 'function') fps.setEnabled(false);
      if (engine) {
        engine.viewmodelState = null;
        if (typeof engine.setMuzzleFlash === 'function') {
          engine.setMuzzleFlash(false, [0, 0, 0], 0, VIEWMODEL_FLASH_COLOR);
        }
      }
      setTexturesEnabled(false);
      if (world && typeof world.generateDefaultScene === 'function') {
        try { world.generateDefaultScene(); } catch (err) { console.warn('[pseudo-pt] generateDefaultScene failed:', err); }
      }
      try {
        if (camera && Array.isArray(camera.position)) {
          camera.position[0] = SANDBOX_CAMERA.position[0];
          camera.position[1] = SANDBOX_CAMERA.position[1];
          camera.position[2] = SANDBOX_CAMERA.position[2];
        }
        if (camera) {
          camera.yaw = SANDBOX_CAMERA.yaw;
          camera.pitch = SANDBOX_CAMERA.pitch;
          camera.moved = true;
        }
      } catch (_) { /* ignore */ }
      try {
        if (engine && typeof engine.syncWorldIfDirty === 'function') engine.syncWorldIfDirty();
        if (engine && typeof engine.invalidateCache === 'function') engine.invalidateCache();
      } catch (_) { /* ignore */ }
      if (hudEls.gameOver) hudEls.gameOver.hidden = true;
      wasGameOver = false;
      try { if (document.exitPointerLock) document.exitPointerLock(); } catch (_) { /* ignore */ }
    }
    syncClickToPlay();
    if (fpsMode && fps && typeof fps.getHudState === 'function') updateFpsHud(fps.getHudState());
  }

  if (modeBtnFps) modeBtnFps.addEventListener('click', () => setFpsMode(true));
  if (modeBtnSandbox) modeBtnSandbox.addEventListener('click', () => setFpsMode(false));

  const againBtn = document.getElementById('go-btn-again');
  if (againBtn) {
    againBtn.addEventListener('click', () => {
      unlockAudio();
      if (!fpsMode) setFpsMode(true);
      else if (fps && typeof fps.resetMatch === 'function') {
        try { fps.resetMatch(); } catch (err) { console.warn('[pseudo-pt] resetMatch failed:', err); }
        wasGameOver = false;
        if (hudEls.gameOver) hudEls.gameOver.hidden = true;
        if (engine) engine.viewmodelState = viewmodelState;
        if (fps && typeof fps.getHudState === 'function') updateFpsHud(fps.getHudState());
      }
    });
  }

  for (const pill of hudEls.pills) {
    pill.addEventListener('click', () => {
      unlockAudio();
      const id = pill.dataset.weapon;
      if (fpsMode && fps && id && typeof fps.selectWeapon === 'function') {
        try { fps.selectWeapon(id); } catch (_) { /* ignore */ }
      }
    });
  }

  /* ------------------------------------------------- pointer lock + fire */
  function requestPlayLock() {
    unlockAudio();
    try {
      if (canvas && typeof canvas.requestPointerLock === 'function'
        && document.pointerLockElement !== canvas) {
        const result = canvas.requestPointerLock();
        if (result && typeof result.catch === 'function') result.catch(() => {});
      }
    } catch (_) { /* drag fallback still works */ }
    syncClickToPlay();
  }

  if (hudEls.clickToPlay) {
    hudEls.clickToPlay.addEventListener('click', (event) => {
      event.preventDefault();
      requestPlayLock();
    });
  }

  canvas.addEventListener('pointerdown', (event) => {
    unlockAudio();
    if (!fpsMode) return;
    if (event.target !== canvas) return;
    if (event.button === 0) {
      // Click without pointer lock grabs the lock; fire needs the lock or
      // a drag-look already in progress (handled by ui.js drag fallback).
      if (document.pointerLockElement !== canvas) {
        requestPlayLock();
        // ui.js also drag-looks from this press, so hold-to-fire works.
        triggerDown = true;
      } else {
        triggerDown = true;
      }
    }
  });
  window.addEventListener('pointerup', (event) => {
    if (event.button === 0) triggerDown = false;
  });
  window.addEventListener('blur', () => { triggerDown = false; });
  document.addEventListener('pointerlockchange', () => {
    if (document.pointerLockElement !== canvas) triggerDown = false;
    syncClickToPlay();
  });
  // Capture mousemove deltas for viewmodel sway (pointer-lock path). Drag
  // fallback rotation already happens in ui.js; deltas still feed sway.
  let lastClientX = null;
  let lastClientY = null;
  document.addEventListener('mousemove', (event) => {
    if (!fpsMode) { lastClientX = null; lastClientY = null; return; }
    if (document.pointerLockElement === canvas) {
      lastMouseDX = event.movementX || 0;
      lastMouseDY = event.movementY || 0;
    } else if (lastClientX !== null && lastClientY !== null) {
      lastMouseDX = event.clientX - lastClientX;
      lastMouseDY = event.clientY - lastClientY;
    }
    lastClientX = event.clientX;
    lastClientY = event.clientY;
  });

  window.addEventListener('wheel', (event) => {
    if (!fpsMode || !fps || isTypingTarget(event.target)) return;
    if (event.target !== canvas && document.pointerLockElement !== canvas) return;
    if (typeof fps.nextWeapon !== 'function') return;
    const delta = event.deltaY;
    if (delta > 0) {
      try { fps.nextWeapon(); } catch (_) { /* ignore */ }
    } else if (delta < 0) {
      try {
        const idx = WEAPON_ORDER.indexOf(fps.activeWeaponId);
        const prev = WEAPON_ORDER[(idx + WEAPON_ORDER.length - 1) % WEAPON_ORDER.length];
        fps.selectWeapon(prev);
      } catch (_) { /* ignore */ }
    }
  }, { passive: true });

  // First-gesture audio unlock (SoundEngine also self-unlocks, belt+suspenders).
  for (const type of ['pointerdown', 'keydown', 'touchstart']) {
    window.addEventListener(type, unlockAudio, { passive: true });
  }

  /* ------------------------------------------------------------ hotkeys */
  // Sandbox R re-bake lives in main's keydown (ui.js guards its button path).
  // FPS mode: R reloads (FpsGame via keys), B re-bakes, M mutes.
  window.addEventListener('keydown', (event) => {
    if (isTypingTarget(event.target)) return;
    const code = event.code;

    if (!event.repeat) {
      if (code === 'KeyB' && fpsMode) {
        try { if (engine && typeof engine.invalidateCache === 'function') engine.invalidateCache(); } catch (_) { /* ignore */ }
        return;
      }
      if (code === 'KeyM' && fpsMode) {
        muted = !muted;
        try { if (sound && typeof sound.setMuted === 'function') sound.setMuted(muted); } catch (_) { /* ignore */ }
        return;
      }
      // ui.js owns C/H in sandbox mode; main owns them in FPS mode.
      // Gating both sides prevents a double toggle.
      if (code === 'KeyC' && fpsMode) {
        if (uiHandle && typeof uiHandle.togglePanel === 'function') uiHandle.togglePanel();
        return;
      }
      if (code === 'KeyH' && fpsMode) {
        if (uiHandle && typeof uiHandle.toggleHud === 'function') uiHandle.toggleHud();
        return;
      }
    }
    if (code === 'KeyR' && !event.repeat && !fpsMode) {
      try { if (engine && typeof engine.invalidateCache === 'function') engine.invalidateCache(); } catch (_) { /* ignore */ }
    }
  });

  function onResize() {
    const { w, h } = viewportSize();
    try {
      if (camera && typeof camera.setAspect === 'function') camera.setAspect(w / h);
    } catch (_) { /* ignore */ }
    try {
      if (engine && typeof engine.resize === 'function') engine.resize(w, h);
    } catch (err) {
      console.warn('[pseudo-pt] resize failed:', err);
    }
    syncClickToPlay();
  }

  window.addEventListener('resize', onResize);
  onResize();

  // Boot into Corridor FPS: corridor already generated above; resetMatch
  // finalizes spawn/waves/ammo, textures enable once uploads land, and the
  // top-right controls panel starts collapsed.
  if (fps && typeof fps.setEnabled === 'function') fps.setEnabled(fpsMode);
  if (fps && typeof fps.resetMatch === 'function') {
    try { fps.resetMatch(); } catch (err) { console.warn('[pseudo-pt] boot resetMatch failed:', err); }
  }
  setTexturesEnabled(true);
  if (engine) engine.viewmodelState = viewmodelState;
  if (uiHandle && typeof uiHandle.setFpsMode === 'function') uiHandle.setFpsMode(fpsMode);
  if (uiHandle && typeof uiHandle.setPanelCollapsed === 'function') {
    try { uiHandle.setPanelCollapsed(true); } catch (_) { /* ignore */ }
  }
  syncModeButtons();
  if (hudEls.root) hudEls.root.hidden = !fpsMode;
  if (hudEls.crosshair) hudEls.crosshair.hidden = !fpsMode;
  if (fps && typeof fps.getHudState === 'function') updateFpsHud(fps.getHudState());
  syncClickToPlay();

  // RAF loop. FPS mode: fps.step owns movement/collision/shooting/bots and
  // writes camera position/yaw/pitch; the fly-camera update is skipped so
  // WASD/Space/Shift/Ctrl mean FPS semantics (sprint/jump/crouch). Sandbox:
  // camera.update(dt, keys) exactly once, as before.
  let lastTime = performance.now();
  let stopped = false;

  // Warm the canvas with a real frame before dismissing the loading overlay
  // so the first thing the user sees is a lit scene, not a black flash.
  try {
    setLoading(98, 'Rendering first frame');
    if (engine && typeof engine.render === 'function') engine.render(performance.now() / 1000);
  } catch (err) {
    console.warn('[pseudo-pt] first frame failed:', err);
  }
  await yieldFrame();
  setLoading(100, 'Ready');
  hideLoading(false);

  function frame(now) {
    if (stopped) return;
    requestAnimationFrame(frame);

    const dt = Math.min((now - lastTime) / 1000, 0.05);
    lastTime = now;

    try {
      if (fpsMode) {
        if (fps) {
          fps.step(dt, { keys, fire: triggerDown });
          const hud = typeof fps.getHudState === 'function' ? fps.getHudState() : null;
          const flash = fps.muzzleFlash;

          if (engine && typeof engine.setMuzzleFlash === 'function') {
            const active = !!(flash && flash.active && flash.intensity > 0.001);
            const pos = flash && flash.position ? flash.position
              : (hud && hud.flashPos ? hud.flashPos : [0, 0, 0]);
            const intensity = active
              ? (flash ? flash.intensity : hud.flashIntensity)
              : 0;
            engine.setMuzzleFlash(active, pos, intensity, flash ? flash.color : VIEWMODEL_FLASH_COLOR);
          }

          viewmodelState.weaponId = fps.activeWeaponId || (hud ? hud.weaponId : null);
          viewmodelState.walkBob = hud ? hud.walkBob : fps.walkBob || 0;
          viewmodelState.moveSpeed = hud ? hud.moveSpeed : fps.moveSpeed || 0;
          viewmodelState.flashIntensity = flash ? flash.intensity || 0 : 0;
          viewmodelState.flashColor = flash && flash.color ? flash.color : VIEWMODEL_FLASH_COLOR;
          viewmodelState.ambientColor = VIEWMODEL_AMBIENT;
          viewmodelState.mouseDX = lastMouseDX;
          viewmodelState.mouseDY = lastMouseDY;
          if (engine) engine.viewmodelState = viewmodelState;

          if (engine && typeof engine.syncWorldIfDirty === 'function') engine.syncWorldIfDirty();
          if (hud) updateFpsHud(hud);
          if (fps.gameOver && document.pointerLockElement === canvas) {
            try { if (document.exitPointerLock) document.exitPointerLock(); } catch (_) { /* ignore */ }
          }
        } else if (camera && typeof camera.update === 'function') {
          camera.update(dt, keys);
        }
      } else if (camera && typeof camera.update === 'function') {
        camera.update(dt, keys);
      }

      lastMouseDX = 0;
      lastMouseDY = 0;

      if (engine && typeof engine.render === 'function') {
        engine.render(now / 1000);
      }
    } catch (err) {
      console.error('[pseudo-pt] frame error:', err);
      // Keep the loop alive for transient errors; fatal init errors are
      // already surfaced above.
    }
  }

  requestAnimationFrame(frame);
}

void boot();
