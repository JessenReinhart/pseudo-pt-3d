import { VoxelWorld } from './world.js';
import { Camera } from './camera.js';
import { PseudoPathTracerEngine } from './engine.js';
import { initUI } from './ui.js';

/**
 * Bootstraps the Pseudo Path Tracing demo:
 *   canvas -> WebGL2 capability check -> VoxelWorld + Camera +
 *   PseudoPathTracerEngine -> initUI -> RAF loop.
 *
 * Sibling contracts:
 *   - VoxelWorld: get/set/generateDefaultScene/raycast
 *   - Camera: position/yaw/pitch/moved/getForward/setAspect/update/
 *     rotate/updateMatrices
 *   - PseudoPathTracerEngine: init/setConfig/resize/syncWorldIfDirty/
 *     resetAccumulation/render
 */

const DEFAULT_CONFIG = Object.freeze({
  renderScale: 0.75,
  giBounces: 2,
  denoisePasses: 2,
  temporalReprojection: true,
  useTemporalReprojection: true,
  dynamicOrbitingLight: true,
  useDynamicLight: true,
  useWorldCache: true,
  worldCacheStrength: 0.65,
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

function showError(title, message, hint) {
  const banner = document.getElementById('error-banner');
  const titleEl = document.getElementById('error-title');
  const messageEl = document.getElementById('error-message');
  const hintEl = document.getElementById('error-hint');
  if (titleEl) titleEl.textContent = title;
  if (messageEl) messageEl.textContent = message;
  if (hintEl) hintEl.textContent = hint || '';
  if (banner) banner.hidden = false;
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

async function boot() {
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

  try {
    world = new VoxelWorld();
    if (world && typeof world.generateDefaultScene === 'function') {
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
    if (engine && typeof engine.init === 'function') await engine.init();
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

  try {
    uiHandle = initUI(engine, world, camera, canvas);
  } catch (err) {
    showError(
      'UI failed to initialise',
      String(err && err.message ? err.message : err),
      'The renderer is ready but HUD wiring failed. See console for details.',
    );
    return;
  }

  const keys = uiHandle && uiHandle.keys instanceof Set ? uiHandle.keys : new Set();

  window.addEventListener('keydown', (event) => {
    const target = event.target;
    const tag = target && target.tagName;
    if (event.code !== 'KeyR' || event.repeat || target?.isContentEditable
      || tag === 'SELECT' || tag === 'TEXTAREA'
      || (tag === 'INPUT' && !['range', 'checkbox', 'radio', 'button'].includes(target.type))) return;
    engine.invalidateCache();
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
  }

  window.addEventListener('resize', onResize);
  onResize();

  // RAF loop: movement -> camera matrices -> accumulation reset if moved
  // -> world sync -> render. Movement happens exactly once per frame here;
  // initUI owns input state (keys) and rotation (camera.rotate).
  let lastTime = performance.now();
  let stopped = false;

  function frame(now) {
    if (stopped) return;
    requestAnimationFrame(frame);

    const dt = Math.min((now - lastTime) / 1000, 0.05);
    lastTime = now;

    try {
      if (camera && typeof camera.update === 'function') {
        camera.update(dt, keys);
      }
      if (camera && typeof camera.updateMatrices === 'function') {
        camera.updateMatrices();
      }
      const moved = !!(camera && camera.moved);
      if (moved && engine && typeof engine.resetAccumulation === 'function') {
        engine.resetAccumulation();
      }
      if (moved) {
        try { camera.moved = false; } catch (_) { /* getter-only flag */ }
      }
      if (engine && typeof engine.syncWorldIfDirty === 'function') {
        engine.syncWorldIfDirty();
      }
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
