// WebGL2 Pseudo Path Tracing engine: 4-pass pipeline
// pathtrace -> temporal reprojection -> a-trous denoise -> composite.

import { ViewmodelRenderer } from './viewmodel.js';

const SHADER_URLS = {
  vert: './shaders/fullscreen.vert',
  pathtrace: './shaders/pathtrace.frag',
  cacheUpdate: './shaders/cache_update.frag',
  temporal: './shaders/temporal.frag',
  atrous: './shaders/atrous.frag',
  composite: './shaders/composite.frag',
};

const DEFAULT_CONFIG = Object.freeze({
  scale: 0.75,
  bounces: 2,
  denoisePasses: 2,
  enableTemporal: true,
  dynamicLight: true,
  sunElevation: 0.785,
  sunAzimuth: 0.61,
  sunIntensity: 3.2,
  exposure: 1.0,
  debugMode: 0,
  splitX: 0.5,
  useWorldCache: true,
  worldCacheStrength: 1.0,
  maxCacheSamples: 48,
  adaptiveScale: false,
});

const CACHE_WIDTH = 256;
const CACHE_HEIGHT = 128;
const CACHE_SIZE_3D = 32; // hardware-filtered 32x32x32 world cache
const OCC_SIZE = 16; // 16x16x16 coarse occupancy grid (4x4x4 macro cells)
const MACRO_CELL = 4;
// A dirty AABB below this fraction of the voxel volume uploads via
// texSubImage3D instead of re-uploading the whole 256 KB volume.
const PARTIAL_DIRTY_THRESHOLD = 0.5;
// Soft cache re-bake after a small edit: rewind the internal sample counter
// by this many steps instead of zeroing the cache (no 48-frame black stall).
const SOFT_REBAKE_STEP = 6;

const IDENTITY = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

const DYNAMIC_LIGHT_COLOR = [8.0, 5.2, 3.0];
const ZERO3 = [0, 0, 0];
const ADAPTIVE_MIN_SCALE = 0.35;
const ADAPTIVE_MAX_SCALE = 1.0;
const ADAPTIVE_DWELL_MS = 500;
const ADAPTIVE_STEP = 0.05;
// Target 60fps with hysteresis so the scaler does not oscillate.
const ADAPTIVE_SLOW_MS = 20.0;
const ADAPTIVE_FAST_MS = 12.0;
const TEMPORAL_ALPHA_ON_MOVE = 0.12;
// Sentinel sun dir stamped when the cache has never been baked: guaranteed
// mismatch against any unit sun, so cache_update.frag takes the clear path.
const STAMP_NONE_SUN = [2.0, 0.0, 0.0];
const ATROUS_PHIS = { color: 0.45, normal: 32.0, depth: 1.0 };

// Phase-0 render diagnostics pass table. Indices are stable; records are
// allocated once and reused so the hot path allocates nothing.
const DIAG_PASS_CACHE = 0;
const DIAG_PASS_PATHTRACE = 1;
const DIAG_PASS_TEMPORAL = 2;
const DIAG_PASS_ATROUS0 = 3;
const DIAG_PASS_ATROUS1 = 4;
const DIAG_PASS_ATROUS2 = 5;
const DIAG_PASS_COMPOSITE = 6;
const DIAG_PASS_VIEWMODEL = 7;
const DIAG_PASS_NAMES = [
  'cacheUpdate', 'pathtrace', 'temporal',
  'atrous[0]', 'atrous[1]', 'atrous[2]',
  'composite', 'viewmodel',
];
// Upper bound on outstanding timer queries; older measurements beyond this
// are dropped rather than blocking on the GPU.
const DIAG_MAX_PENDING = 32;

function clamp(v, lo, hi) {
  return Math.min(hi, Math.max(lo, v));
}

function num(v) {
  const n = Number(v);
  return Number.isFinite(n) ? n : undefined;
}

async function fetchText(url) {
  const res = await fetch(url);
  if (!res || !res.ok) {
    throw new Error(`Failed to fetch shader ${url} (${res ? res.status : 'no response'})`);
  }
  return res.text();
}

function loadImage(url) {
  return new Promise((resolve) => {
    if (typeof Image === 'undefined') { resolve(null); return; }
    const img = new Image();
    try { img.decoding = 'async'; } catch (_) { /* optional hint */ }
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = url;
  });
}

function compileShader(gl, type, src, name) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, src);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader) || 'unknown compile error';
    gl.deleteShader(shader);
    console.error(`[pseudo-pt] shader compile failed (${name}):\n${log}`);
    throw new Error(`Shader compile failed (${name}): ${log}`);
  }
  return shader;
}

function linkProgram(gl, vs, fs, name) {
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog) || 'unknown link error';
    console.error(`[pseudo-pt] program link failed (${name}):\n${log}`);
    throw new Error(`Program link failed (${name}): ${log}`);
  }
  return prog;
}

// Yield one animation frame so the browser can paint the loading UI between
// heavy startup stages instead of freezing the main thread.
function yieldFrame() {
  return new Promise((resolve) => {
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(() => resolve());
    else setTimeout(resolve, 0);
  });
}

// Kick off a shader compile without blocking on COMPILE_STATUS, so drivers
// with KHR_parallel_shader_compile can compile on background threads.
function startShader(gl, type, src) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, src);
  gl.compileShader(shader);
  return shader;
}

function assertShader(gl, shader, name) {
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader) || 'unknown compile error';
    gl.deleteShader(shader);
    console.error(`[pseudo-pt] shader compile failed (${name}):\n${log}`);
    throw new Error(`Shader compile failed (${name}): ${log}`);
  }
  return shader;
}

function startProgram(gl, vs, fs) {
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  return prog;
}

function assertProgram(gl, prog, name) {
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog) || 'unknown link error';
    console.error(`[pseudo-pt] program link failed (${name}):\n${log}`);
    throw new Error(`Program link failed (${name}): ${log}`);
  }
  return prog;
}

export class PseudoPathTracerEngine {
  constructor(canvas, world, camera) {
    this.canvas = canvas;
    this.world = world;
    this.camera = camera;

    this.config = { ...DEFAULT_CONFIG };

    this.gl = null;
    this.ready = false;
    this.programs = null;
    this.vao = null;
    this.voxelTex = null;
    this.occupancyTex = null;
    this.gridSize = 64;
    this.occSize = OCC_SIZE;
    this.targets = null;
    this.cacheTextures = null;
    this.cacheTex3D = null;
    this.cacheFBO = null;
    this.cacheIndex = 0;
    this.cacheSamples = 0;
    // Sun direction the world cache is currently baked under. null = not
    // yet baked (stamps a sentinel so the shader mismatch path clears it).
    this._bakedSunDir = null;
    this._uniforms = new Map();

    this.cssWidth = 0;
    this.cssHeight = 0;
    this.renderWidth = 0;
    this.renderHeight = 0;
    this.frameIndex = 0;
    this.accumulationFrames = 0;
    // Index of the temporal target most recently written. The next frame
    // reads from this index and writes to the other one.
    this.temporalIndex = 1;

    this.fps = 0;
    this.frameMs = 0;
    this._lastTime = 0;
    this._stats = {
      fps: 0,
      frameMs: 0,
      renderWidth: 0,
      renderHeight: 0,
      frameIndex: 0,
      accumulationFrames: 0,
      cacheSamples: 0,
      cacheProgress: 0,
      cacheFrozen: false,
      cacheBaking: false,
      scale: this.config.scale,
      adaptiveScale: this.config.adaptiveScale,
    };
    this._historyFormat = null;
    this._hdrFormat = null;
    this._adaptiveLastChange = 0;
    this._adaptiveUserScale = null;

    // Opt-in Phase-0 render diagnostics. Disabled by default; while disabled
    // render() executes the exact same GL calls as before.
    this._diag = { enabled: false, gpuTimers: true, syncGpu: false };
    this._diagTimerExt = null;
    this._diagQueryPool = [];
    this._diagSlots = [];
    for (let i = 0; i < DIAG_MAX_PENDING; i++) {
      this._diagSlots.push({ q: null, id: 0, active: false });
    }
    this._diagPendingCount = 0;
    this._diagActive = null;
    // Per-pass records, allocated once. gpuMs is only ever written from a
    // completed timer query; cpuMs is submission time; wallMs is the
    // gl.finish() synchronized time. -1 means "no measurement yet".
    this._diagRecords = DIAG_PASS_NAMES.map((name) => ({
      name,
      source: 'none',
      gpuMs: -1,
      gpuFrame: -1,
      cpuMs: -1,
      cpuFrame: -1,
      wallMs: -1,
      wallFrame: -1,
    }));
    this._diagCachePasses = 0;
    this._diagCacheFrames = 0;
    this._diagCacheRanThisFrame = false;
    this._diagMeasuredFrames = 0;
    this._diagStats = {
      enabled: false,
      timerQuery: false,
      mode: 'none',
      pendingQueries: 0,
      measuredFrames: 0,
      cacheUpdatePasses: 0,
      cacheUpdateFrames: 0,
      rayTotalsAvailable: false,
      cacheRays: null,
      passes: this._diagRecords,
    };

    // Material textures (faces 1/4/5/8). 1x1 neutral fallbacks exist
    // immediately; the real PNG/JPGs stream in asynchronously.
    this.textures = { wall: null, floor: null, ceiling: null };
    this._useTextures = false;
    this._texturesLoaded = 0;
    this._texturePromise = null;

    // Dynamic muzzle-flash point light (overrides orbiting light while lit).
    this._muzzleFlash = {
      active: false,
      intensity: 0,
      position: [0, 0, 0],
      color: [1.0, 0.78, 0.45],
    };

    // First-person weapon overlay (wired to viewmodel.js).
    this.viewmodel = null;
    this.viewmodelState = null;
  }

  // Accept canonical keys and UI aliases, clamping each to its valid range.
  setConfig(partial = {}) {
    if (!partial || typeof partial !== 'object') return this;
    const cfg = this.config;
    const has = (k) => Object.prototype.hasOwnProperty.call(partial, k)
      && partial[k] !== undefined && partial[k] !== null;
    const pick = (...keys) => {
      for (const k of keys) if (has(k)) return partial[k];
      return undefined;
    };

    let scaleChanged = false;
    let sunChanged = false;

    let v = num(pick('scale', 'renderScale'));
    if (v !== undefined) {
      const s = clamp(v, 0.35, 1.0);
      if (s !== cfg.scale) {
        cfg.scale = s;
        scaleChanged = true;
      }
      // An explicit scale while adaptive is on becomes the new ceiling.
      if (cfg.adaptiveScale) this._adaptiveUserScale = s;
    }

    v = num(pick('bounces', 'giBounces'));
    if (v !== undefined) cfg.bounces = clamp(Math.trunc(v), 1, 3);

    v = num(pick('denoisePasses'));
    if (v !== undefined) cfg.denoisePasses = clamp(Math.trunc(v), 0, 3);

    v = pick('enableTemporal', 'temporalReprojection', 'useTemporalReprojection');
    if (v !== undefined) cfg.enableTemporal = !!v;

    v = pick('dynamicLight', 'dynamicOrbitingLight', 'useDynamicLight');
    if (v !== undefined) cfg.dynamicLight = !!v;

    v = num(pick('sunElevation', 'sunElevationRad'));
    if (v !== undefined) {
      const next = clamp(v, -Math.PI * 0.5, Math.PI * 0.5);
      if (next !== cfg.sunElevation) {
        cfg.sunElevation = next;
        sunChanged = true;
      }
    }

    v = num(pick('sunAzimuth', 'sunAzimuthRad'));
    if (v !== undefined) {
      if (v !== cfg.sunAzimuth) {
        cfg.sunAzimuth = v;
        sunChanged = true;
      }
    }

    v = num(pick('sunIntensity'));
    if (v !== undefined) {
      const next = Math.max(0, v);
      if (next !== cfg.sunIntensity) {
        cfg.sunIntensity = next;
        sunChanged = true;
      }
    }

    v = num(pick('exposure'));
    if (v !== undefined) cfg.exposure = Math.max(0.01, v);

    v = num(pick('debugMode', 'debugView'));
    if (v !== undefined) cfg.debugMode = clamp(Math.round(v), 0, 8);

    v = num(pick('splitX', 'splitPosition'));
    if (v !== undefined) cfg.splitX = clamp(v, 0, 1);

    let invalidateCache = false;

    v = pick('useWorldCache', 'worldCache', 'semiBakedCache');
    if (v !== undefined) cfg.useWorldCache = !!v;

    v = pick('adaptiveScale', 'useAdaptiveScale', 'adaptiveRenderScale');
    if (v !== undefined) {
      cfg.adaptiveScale = !!v;
      if (cfg.adaptiveScale) {
        // Remember the user's requested scale as the ceiling. While
        // adaptive is on, cfg.scale is driven by the scaler, so an
        // explicit scale in the same call still wins as the new ceiling.
        const requested = num(pick('scale', 'renderScale'));
        this._adaptiveUserScale = requested !== undefined
          ? clamp(requested, ADAPTIVE_MIN_SCALE, ADAPTIVE_MAX_SCALE)
          : cfg.scale;
        this._adaptiveLastChange = typeof performance !== 'undefined' ? performance.now() : Date.now();
      } else {
        // Restore the user ceiling unless this call also set scale.
        const requested = num(pick('scale', 'renderScale'));
        if (requested === undefined && this._adaptiveUserScale != null
          && cfg.scale !== this._adaptiveUserScale) {
          cfg.scale = this._adaptiveUserScale;
          scaleChanged = true;
        }
        this._adaptiveUserScale = null;
      }
    }

    v = num(pick('worldCacheStrength', 'cacheStrength'));
    if (v !== undefined) cfg.worldCacheStrength = clamp(v, 0, 4);

    v = num(pick('maxCacheSamples', 'cacheSamplesMax'));
    if (v !== undefined) {
      const next = clamp(Math.trunc(v), 1, 256);
      if (next !== cfg.maxCacheSamples) {
        cfg.maxCacheSamples = next;
        invalidateCache = true;
      }
    }

    // Re-bake only when lighting changes: camera motion and the dynamic
    // orbiting lantern never invalidate the frozen static GI cache.
    if (sunChanged) invalidateCache = true;
    if (invalidateCache) this.invalidateCache();

    if (scaleChanged) {
      if (this.gl && this.targets && this.canvas) {
        const bw = Math.max(1, this.canvas.width || 1);
        const bh = Math.max(1, this.canvas.height || 1);
        const rw = Math.max(1, Math.round(bw * cfg.scale));
        const rh = Math.max(1, Math.round(bh * cfg.scale));
        if (rw !== this.renderWidth || rh !== this.renderHeight) {
          this._resizeTargets(rw, rh);
        } else {
          this.resetAccumulation();
        }
      } else {
        this.resetAccumulation();
      }
    }

    return this;
  }

  async init(onProgress) {
    if (this.ready) return this;
    if (!this.canvas) throw new Error('PseudoPathTracerEngine: canvas is required');

    const report = (pct, label) => {
      if (typeof onProgress !== 'function') return;
      try { onProgress(pct, label); } catch (_) { /* ignore UI errors */ }
    };

    report(10, 'Initializing WebGL2 context and extensions');
    await yieldFrame();

    const gl = this.canvas.getContext('webgl2', {
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: 'high-performance',
    });
    if (!gl) {
      throw new Error('WebGL2 context unavailable. A WebGL2-capable browser/GPU is required.');
    }
    this.gl = gl;

    const extFloat = gl.getExtension('EXT_color_buffer_float');
    if (!extFloat) {
      throw new Error(
        'Float render targets unavailable: need EXT_color_buffer_float.',
      );
    }
    // Optional: lets us compile/link all programs concurrently on worker
    // threads and poll completion across frames instead of stalling.
    const extParallel = gl.getExtension('KHR_parallel_shader_compile');
    const completionStatus = extParallel && extParallel.COMPLETION_STATUS_KHR
      ? extParallel.COMPLETION_STATUS_KHR
      : 0;

    report(25, 'Fetching GLSL shaders');
    await yieldFrame();

    const [vertSrc, ptSrc, cacheSrc, tempSrc, atrousSrc, compSrc] = await Promise.all([
      fetchText(SHADER_URLS.vert),
      fetchText(SHADER_URLS.pathtrace),
      fetchText(SHADER_URLS.cacheUpdate),
      fetchText(SHADER_URLS.temporal),
      fetchText(SHADER_URLS.atrous),
      fetchText(SHADER_URLS.composite),
    ]);

    const fragDefs = [
      ['pathtrace', ptSrc],
      ['cacheUpdate', cacheSrc],
      ['temporal', tempSrc],
      ['atrous', atrousSrc],
      ['composite', compSrc],
    ];
    const total = fragDefs.length;

    if (extParallel && completionStatus) {
      // Parallel path: kick off compileShader + linkProgram for every program
      // BEFORE querying COMPILE_STATUS/LINK_STATUS so ANGLE/D3D11 compiles them
      // on background threads. Poll COMPLETION_STATUS_KHR across RAF ticks.
      report(35, 'Compiling shader programs (parallel)');
      await yieldFrame();

      const vert = startShader(gl, gl.VERTEX_SHADER, vertSrc);
      const entries = fragDefs.map(([name, src]) => {
        const frag = startShader(gl, gl.FRAGMENT_SHADER, src);
        const prog = startProgram(gl, vert, frag);
        return { name, frag, prog };
      });

      let allDone = false;
      let lastDone = -1;
      while (!allDone) {
        await yieldFrame();
        let done = 0;
        allDone = true;
        for (const e of entries) {
          const fragReady = !!gl.getShaderParameter(e.frag, completionStatus);
          const progReady = !!gl.getProgramParameter(e.prog, completionStatus);
          if (fragReady && progReady) done += 1;
          else allDone = false;
        }
        if (done !== lastDone) {
          lastDone = done;
          const pct = Math.round(35 + (80 - 35) * (done / total));
          report(pct, `Compiling shader programs (${done}/${total})`);
        }
      }

      try {
        assertShader(gl, vert, 'fullscreen.vert');
        for (const e of entries) {
          assertShader(gl, e.frag, `${e.name}.frag`);
          assertProgram(gl, e.prog, e.name);
        }
        this.programs = {};
        for (const e of entries) this.programs[e.name] = e.prog;
      } finally {
        gl.deleteShader(vert);
        for (const e of entries) gl.deleteShader(e.frag);
      }
    } else {
      // Fallback path: compile/link one program per yielded frame so the
      // loading UI keeps animating instead of freezing in one long stall.
      this.programs = {};
      let vert = null;
      try {
        vert = compileShader(gl, gl.VERTEX_SHADER, vertSrc, 'fullscreen.vert');
        for (let i = 0; i < total; i++) {
          const [name, src] = fragDefs[i];
          const pct = Math.round(35 + (80 - 35) * (i / total));
          report(pct, `Compiling shader program ${i + 1}/${total} (${name})`);
          await yieldFrame();
          const frag = compileShader(gl, gl.FRAGMENT_SHADER, src, `${name}.frag`);
          try {
            this.programs[name] = linkProgram(gl, vert, frag, name);
          } finally {
            gl.deleteShader(frag);
          }
        }
        report(80, 'Shader programs compiled');
      } finally {
        if (vert) gl.deleteShader(vert);
      }
    }

    await yieldFrame();
    report(85, 'Uploading voxel grid and allocating render targets');

    this._uniforms = new Map();
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);

    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.SCISSOR_TEST);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

    this._createFallbackTextures();
    this._startTextureLoad();

    this._createVoxelTexture();
    this._createCacheTargets();
    this._createCache3DTexture();
    this.ready = true;

    this._initViewmodel();
    await yieldFrame();
    report(88, 'Loading weapon viewmodel');
    await this._preloadPrimaryWeapon();
    await yieldFrame();

    const cw = this.cssWidth
      || (this.canvas && this.canvas.clientWidth)
      || (typeof window !== 'undefined' && window.innerWidth)
      || (this.canvas && this.canvas.width)
      || 1280;
    const ch = this.cssHeight
      || (this.canvas && this.canvas.clientHeight)
      || (typeof window !== 'undefined' && window.innerHeight)
      || (this.canvas && this.canvas.height)
      || 720;
    this.resize(cw, ch);

    // Warm up the pipeline so the canvas is already lit when the loading
    // overlay fades out (avoids a black flash on the first visible frame).
    await yieldFrame();
    report(95, 'Warming up first frame');
    try { this.render(0); } catch (err) {
      console.warn('[pseudo-pt] warmup frame failed:', err);
    }
    await yieldFrame();
    try { this.render(0.016); } catch (err) {
      console.warn('[pseudo-pt] warmup frame failed:', err);
    }
    await yieldFrame();
    report(100, 'Ready');
    return this;
  }

  // 'none' | 'gpu' (timer query) | 'wall' (gl.finish synchronized) | 'cpu'
  _diagMode() {
    const d = this._diag;
    if (!d.enabled) return 'none';
    if (d.gpuTimers && this._diagTimerExt) return 'gpu';
    return d.syncGpu ? 'wall' : 'cpu';
  }

  // Opt-in Phase-0 render diagnostics.
  //   enabled:   master switch, default false.
  //   gpuTimers: use EXT_disjoint_timer_query_webgl2 when available.
  //   syncGpu:   harness-only gl.finish() wall-time fallback. Never on by
  //              default because it serializes the GPU.
  setDiagnostics(opts = {}) {
    const d = this._diag;
    if (!opts || typeof opts !== 'object') return this;
    const has = (k) => Object.prototype.hasOwnProperty.call(opts, k)
      && opts[k] !== undefined && opts[k] !== null;
    if (has('enabled')) d.enabled = !!opts.enabled;
    if (has('gpuTimers')) d.gpuTimers = !!opts.gpuTimers;
    if (has('syncGpu')) d.syncGpu = !!opts.syncGpu;

    const gl = this.gl;
    if (d.enabled && d.gpuTimers && gl && !this._diagTimerExt) {
      try {
        const ext = gl.getExtension('EXT_disjoint_timer_query_webgl2');
        if (ext && ext.TIME_ELAPSED_EXT) this._diagTimerExt = ext;
      } catch (_) { /* unsupported: CPU fallback */ }
    }
    if (!d.enabled) this._diagClear();
    const ds = this._diagStats;
    ds.enabled = d.enabled;
    ds.timerQuery = !!this._diagTimerExt;
    ds.mode = this._diagMode();
    return this;
  }

  // Delete every outstanding/pooled query. Safe on a lost context.
  _diagClear() {
    const gl = this.gl;
    const slots = this._diagSlots;
    for (let i = 0; i < slots.length; i++) {
      const slot = slots[i];
      if (slot.active && slot.q && gl) {
        try { gl.deleteQuery(slot.q); } catch (_) { /* context lost */ }
      }
      slot.active = false;
      slot.q = null;
    }
    if (gl) {
      for (const q of this._diagQueryPool) {
        try { gl.deleteQuery(q); } catch (_) { /* context lost */ }
      }
    }
    this._diagQueryPool.length = 0;
    this._diagPendingCount = 0;
    this._diagActive = null;
  }

  _diagNow() {
    return typeof performance !== 'undefined' ? performance.now() : Date.now();
  }

  _diagAcquireSlot() {
    const slots = this._diagSlots;
    for (let i = 0; i < slots.length; i++) {
      if (!slots[i].active) return slots[i];
    }
    return null;
  }

  _diagReleaseSlot(slot) {
    if (!slot.active) return;
    if (slot.q) this._diagQueryPool.push(slot.q);
    slot.q = null;
    slot.active = false;
    this._diagPendingCount = Math.max(0, this._diagPendingCount - 1);
  }

  // Begin a pass measurement. Returns the start timestamp, or -1 when
  // diagnostics are disabled (the caller then does nothing extra).
  _diagStart(id) {
    const d = this._diag;
    if (!d.enabled) return -1;
    const t0 = this._diagNow();
    const gl = this.gl;
    this._diagActive = null;
    if (d.gpuTimers && this._diagTimerExt && gl) {
      const slot = this._diagAcquireSlot();
      if (slot) {
        const q = this._diagQueryPool.pop() || gl.createQuery();
        if (q) {
          try {
            gl.beginQuery(this._diagTimerExt.TIME_ELAPSED_EXT, q);
            slot.q = q;
            slot.id = id;
            slot.active = true;
            this._diagPendingCount += 1;
            this._diagActive = slot;
          } catch (_) {
            this._diagQueryPool.push(q);
          }
        }
      }
    }
    return t0;
  }

  _diagEnd(id, t0) {
    if (t0 < 0) return;
    const d = this._diag;
    const gl = this.gl;
    const rec = this._diagRecords[id];
    const cpuMs = this._diagNow() - t0;
    const slot = this._diagActive;
    this._diagActive = null;
    if (slot && slot.id === id) {
      try {
        gl.endQuery(this._diagTimerExt.TIME_ELAPSED_EXT);
      } catch (_) {
        this._diagReleaseSlot(slot);
      }
    }
    rec.cpuMs = cpuMs;
    rec.cpuFrame = this.frameIndex;
    if (d.syncGpu && gl) {
      gl.finish();
      rec.wallMs = this._diagNow() - t0;
      rec.wallFrame = this.frameIndex;
      rec.source = 'wall';
    } else {
      rec.source = 'cpu';
    }
  }

  // Non-blocking poll of outstanding timer queries. Results land in later
  // frames. A disjoint GPU state discards every pending measurement.
  _diagPoll() {
    const d = this._diag;
    const gl = this.gl;
    const ext = this._diagTimerExt;
    if (!d.enabled || !gl || !ext || this._diagPendingCount === 0) return;
    let disjoint = false;
    try { disjoint = !!gl.getParameter(ext.GPU_DISJOINT_EXT); } catch (_) { disjoint = false; }
    const slots = this._diagSlots;
    for (let i = 0; i < slots.length; i++) {
      const slot = slots[i];
      if (!slot.active) continue;
      if (disjoint) { this._diagReleaseSlot(slot); continue; }
      let available = false;
      try {
        available = !!gl.getQueryParameter(slot.q, gl.QUERY_RESULT_AVAILABLE);
      } catch (_) { available = false; }
      if (!available) continue;
      let ns = 0;
      try { ns = Number(gl.getQueryParameter(slot.q, gl.QUERY_RESULT)) || 0; } catch (_) { ns = 0; }
      if (ns > 0) {
        const rec = this._diagRecords[slot.id];
        rec.gpuMs = ns / 1e6;
        rec.gpuFrame = this.frameIndex;
        rec.source = 'gpu';
      }
      this._diagReleaseSlot(slot);
    }
  }

  /* ------------------------------------------------------- material textures */

  _makeSolidTexture(rgba) {
    const gl = this.gl;
    const prevActive = gl.getParameter(gl.ACTIVE_TEXTURE);
    gl.activeTexture(gl.TEXTURE0 + 7);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    gl.texImage2D(
      gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0,
      gl.RGBA, gl.UNSIGNED_BYTE,
      new Uint8Array(rgba),
    );
    gl.activeTexture(prevActive);
    return tex;
  }

  // Neutral 1x1 placeholders so the sampler bindings are always valid.
  _createFallbackTextures() {
    if (!this.gl) return;
    const neutral = [190, 190, 190, 255];
    this.textures.wall = this._makeSolidTexture(neutral);
    this.textures.floor = this._makeSolidTexture(neutral);
    this.textures.ceiling = this._makeSolidTexture(neutral);
  }

  _uploadTexture2D(img) {
    const gl = this.gl;
    const prevActive = gl.getParameter(gl.ACTIVE_TEXTURE);
    gl.activeTexture(gl.TEXTURE0 + 7);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, img);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.activeTexture(prevActive);
    return tex;
  }

  // Non-blocking: kicks off the three texture loads and flips
  // uUseTextures on once they are all uploaded.
  _startTextureLoad() {
    if (!this.gl || this._texturePromise) return this._texturePromise;
    const jobs = [
      ['wall', './asset/textures/wall_concrete.png'],
      ['floor', './asset/textures/floor_grate.png'],
      ['ceiling', './asset/textures/ceiling_steel.jpg'],
    ];
    this._texturePromise = Promise.all(jobs.map(async ([key, url]) => {
      const img = await loadImage(url);
      if (!img) return false;
      try {
        const tex = this._uploadTexture2D(img);
        const old = this.textures[key];
        this.textures[key] = tex;
        if (old) this.gl.deleteTexture(old);
        this._texturesLoaded += 1;
        return true;
      } catch (err) {
        console.warn(`[pseudo-pt] texture upload failed for ${url}:`, err);
        return false;
      }
    })).then((results) => {
      const ok = results.filter(Boolean).length;
      if (ok === jobs.length) {
        this._useTextures = true;
        this.resetAccumulation();
      } else {
        console.warn(`[pseudo-pt] only ${ok}/${jobs.length} material textures loaded; retaining neutral fallbacks`);
      }
      this._texturePromise = null;
      return ok;
    }).catch((err) => {
      console.warn('[pseudo-pt] texture load failed:', err);
      this._texturePromise = null;
      return 0;
    });
    return this._texturePromise;
  }

  /* ------------------------------------------------------------- viewmodel */

  _initViewmodel() {
    if (this.viewmodel || !this.gl) return;
    try {
      this.viewmodel = new ViewmodelRenderer(this.gl);
      this.viewmodelState = null;
    } catch (err) {
      console.warn('[pseudo-pt] viewmodel init failed:', err);
      this.viewmodel = null;
    }
  }

  // Await the primary weapon, then stream the remaining four in the
  // background without blocking startup.
  async _preloadPrimaryWeapon() {
    const vm = this.viewmodel;
    if (!vm) return;
    try {
      await vm.loadWeapon('ak47', './asset/models/v_ak47.mdl');
    } catch (err) {
      console.warn('[pseudo-pt] primary weapon load failed:', err);
    }
    const rest = [
      ['m4a1', './asset/models/v_m4a1.mdl'],
      ['mp5', './asset/models/v_mp5.mdl'],
      ['deagle', './asset/models/v_deagle.mdl'],
      ['knife', './asset/models/v_knife.mdl'],
    ];
    let chain = Promise.resolve();
    for (const [id, url] of rest) {
      chain = chain.then(() => vm.loadWeapon(id, url)).catch((err) => {
        console.warn(`[pseudo-pt] background weapon load failed (${id}):`, err);
      });
    }
  }

  // Drives the path-traced dynamic point light from gunfire. Pass active
  // = false to fall back to the orbiting/config dynamic light.
  setMuzzleFlash(active, position, intensity, color) {
    const mf = this._muzzleFlash;
    mf.active = !!active;
    const k = Number(intensity);
    mf.intensity = Number.isFinite(k) ? Math.max(0, k) : (mf.active ? 1 : 0);
    if (Array.isArray(position) && position.length >= 3) {
      for (let i = 0; i < 3; i++) {
        const v = Number(position[i]);
        mf.position[i] = Number.isFinite(v) ? v : 0;
      }
    }
    if (Array.isArray(color) && color.length >= 3) {
      for (let i = 0; i < 3; i++) {
        const v = Number(color[i]);
        mf.color[i] = Number.isFinite(v) ? Math.max(0, v) : 0;
      }
    }
    return this;
  }

  _createVoxelTexture() {
    const gl = this.gl;
    const world = this.world;
    const size = world && Number.isFinite(world.size) && world.size > 0
      ? Math.round(world.size)
      : 64;
    this.gridSize = size;

    const tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_3D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);

    const data = world && world.data ? world.data : null;
    gl.texImage3D(
      gl.TEXTURE_3D, 0, gl.R8UI,
      size, size, size, 0,
      gl.RED_INTEGER, gl.UNSIGNED_BYTE,
      data,
    );
    this.voxelTex = tex;

    // Coarse 16x16x16 occupancy (R8UI, NEAREST): 1 per non-empty 4x4x4 macro
    // cell. Rebuilt from world.occupancy; kept in sync by partial uploads.
    this.occSize = Math.max(1, Math.ceil(size / MACRO_CELL));
    const occTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_3D, occTex);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
    const occData = world && world.occupancy ? world.occupancy : null;
    gl.texImage3D(
      gl.TEXTURE_3D, 0, gl.R8UI,
      this.occSize, this.occSize, this.occSize, 0,
      gl.RED_INTEGER, gl.UNSIGNED_BYTE,
      occData,
    );
    this.occupancyTex = occTex;

    // Legacy dirty contract: the initial full upload above consumed the data.
    // Deliberately NOT cleared here when occupancy was missing, so a world
    // without an occupancy array still forces a sync on the first frame.
    if (world && data && world.occupancy) {
      if (typeof world.clearDirty === 'function') world.clearDirty();
      else world.dirty = false;
    }
  }

  // 256x128 RGBA16F ping-pong atlas for the Semi-Baked World Cache.
  // LINEAR + CLAMP_TO_EDGE as requested; sampling is done manually with
  // texelFetch so tile boundaries stay clean.
  _createCacheTargets() {
    const gl = this.gl;
    if (!gl) return;
    if (this.cacheTextures && this.cacheFBO) return;

    const texA = this._makeTex(CACHE_WIDTH, CACHE_HEIGHT, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, true);
    const texB = this._makeTex(CACHE_WIDTH, CACHE_HEIGHT, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, true);
    const fboA = this._makeFbo([texA]);
    const fboB = this._makeFbo([texB]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.cacheTextures = [texA, texB];
    this.cacheFBO = [fboA, fboB];
    this.cacheIndex = 0;
    this.cacheSamples = 0;
    this._cacheRewindRemaining = 0;
    this._clearCacheTargets();
  }

  _clearCacheTargets() {
    const gl = this.gl;
    if (!gl || !this.cacheFBO) return;
    const prevClear = gl.getParameter(gl.COLOR_CLEAR_VALUE);
    gl.clearColor(0, 0, 0, 0);
    for (const fbo of this.cacheFBO) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    if (this.cacheTex3D && this.cacheFBO[0]) {
      this._syncCacheAtlasTo3D(this.cacheFBO[0]);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (prevClear) gl.clearColor(prevClear[0], prevClear[1], prevClear[2], prevClear[3]);
  }

  // Copy all 32 tiles (8x4 grid of 32x32) from the 256x128 RGBA16F cache
  // atlas FBO into the 32x32x32 RGBA16F TEXTURE_3D so hardware-filtered
  // texture(uWorldCache, uvw) reads always match the baked atlas.
  _syncCacheAtlasTo3D(fbo) {
    const gl = this.gl;
    if (!gl || !fbo || !this.cacheTex3D) return;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, fbo);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_3D, this.cacheTex3D);
    for (let z = 0; z < CACHE_SIZE_3D; z++) {
      const tileX = (z & 7) * CACHE_SIZE_3D;
      const tileY = (z >> 3) * CACHE_SIZE_3D;
      gl.copyTexSubImage3D(
        gl.TEXTURE_3D, 0, 0, 0, z,
        tileX, tileY, CACHE_SIZE_3D, CACHE_SIZE_3D,
      );
    }
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
  }

  // Companion 32x32x32 RGBA16F TEXTURE_3D for hardware-filtered cache reads.
  // Written by cache_update.frag via framebufferTextureLayer on layer z per
  // frame (checkerboard split of the 32 z-slices: frame%2). pathtrace.frag,
  // cache_update.frag (prev feedback) and composite.frag modes 7/8 sample it
  // with one hardware texture() fetch instead of a manual 8-tap trilinear.
  _createCache3DTexture() {
    const gl = this.gl;
    if (!gl || this.cacheTex3D) return;
    const tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_3D, tex);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
    gl.texImage3D(
      gl.TEXTURE_3D, 0, gl.RGBA16F,
      CACHE_SIZE_3D, CACHE_SIZE_3D, CACHE_SIZE_3D, 0,
      gl.RGBA, gl.HALF_FLOAT, null,
    );
    this.cacheTex3D = tex;
  }

  // Clear both ping-pong cache targets to (0,0,0,0) and restart the bake.
  invalidateCache() {
    this.cacheSamples = 0;
    this.cacheIndex = 0;
    this._bakedSunDir = null;
    this._clearCacheTargets();
    this.resetAccumulation();
    return this;
  }

  syncWorldIfDirty() {
    const gl = this.gl;
    const world = this.world;
    if (!gl || !world) return;
    if (!world.dirty) return;
    if (!this.voxelTex) return;

    const size = this.gridSize;
    const occ = this.occSize || OCC_SIZE;
    const isPartial = world.dirtyFull === false
      && Number.isFinite(world.dirtyMinX);

    let uploadedPartial = false;
    if (isPartial && this.occupancyTex && world.data && world.occupancy) {
      const minX = clamp(Math.round(world.dirtyMinX), 0, size);
      const minY = clamp(Math.round(world.dirtyMinY), 0, size);
      const minZ = clamp(Math.round(world.dirtyMinZ), 0, size);
      const maxX = clamp(Math.round(world.dirtyMaxX), minX, size);
      const maxY = clamp(Math.round(world.dirtyMaxY), minY, size);
      const maxZ = clamp(Math.round(world.dirtyMaxZ), minZ, size);
      const w = maxX - minX;
      const h = maxY - minY;
      const d = maxZ - minZ;
      const volume = size * size * size;
      if (w > 0 && h > 0 && d > 0 && (w * h * d) <= volume * PARTIAL_DIRTY_THRESHOLD) {
        // Pack the dirty fine sub-box (rows are contiguous in x, strided in
        // y/z): texSubImage3D with UNPACK_ALIGNMENT=1 reads tightly packed
        // rows, so gather into a scratch buffer.
        const packed = new Uint8Array(w * h * d);
        let p = 0;
        for (let z = minZ; z < maxZ; z++) {
          for (let y = minY; y < maxY; y++) {
            const row = minX + y * size + z * size * size;
            packed.set(world.data.subarray(row, row + w), p);
            p += w;
          }
        }
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_3D, this.voxelTex);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.texSubImage3D(
          gl.TEXTURE_3D, 0, minX, minY, minZ, w, h, d,
          gl.RED_INTEGER, gl.UNSIGNED_BYTE, packed,
        );

        // Occupancy sub-box: macro cells overlapped by the dirty fine box.
        const omx0 = Math.floor(minX / MACRO_CELL);
        const omy0 = Math.floor(minY / MACRO_CELL);
        const omz0 = Math.floor(minZ / MACRO_CELL);
        const omx1 = Math.min(occ, Math.ceil(maxX / MACRO_CELL));
        const omy1 = Math.min(occ, Math.ceil(maxY / MACRO_CELL));
        const omz1 = Math.min(occ, Math.ceil(maxZ / MACRO_CELL));
        const ow = omx1 - omx0;
        const oh = omy1 - omy0;
        const od = omz1 - omz0;
        if (ow > 0 && oh > 0 && od > 0) {
          const opacked = new Uint8Array(ow * oh * od);
          let op = 0;
          for (let z = omz0; z < omz1; z++) {
            for (let y = omy0; y < omy1; y++) {
              const row = omx0 + y * occ + z * occ * occ;
              opacked.set(world.occupancy.subarray(row, row + ow), op);
              op += ow;
            }
          }
          gl.bindTexture(gl.TEXTURE_3D, this.occupancyTex);
          gl.texSubImage3D(
            gl.TEXTURE_3D, 0, omx0, omy0, omz0, ow, oh, od,
            gl.RED_INTEGER, gl.UNSIGNED_BYTE, opacked,
          );
        }
        uploadedPartial = true;
      }
    }

    if (!uploadedPartial) {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_3D, this.voxelTex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      if (world.data) {
        gl.texSubImage3D(
          gl.TEXTURE_3D, 0, 0, 0, 0,
          size, size, size,
          gl.RED_INTEGER, gl.UNSIGNED_BYTE,
          world.data,
        );
      }
      if (this.occupancyTex && world.occupancy) {
        gl.bindTexture(gl.TEXTURE_3D, this.occupancyTex);
        gl.texSubImage3D(
          gl.TEXTURE_3D, 0, 0, 0, 0,
          occ, occ, occ,
          gl.RED_INTEGER, gl.UNSIGNED_BYTE,
          world.occupancy,
        );
      }
    }

    if (typeof world.clearDirty === 'function') world.clearDirty();
    else world.dirty = false;

    this.resetAccumulation();
    if (uploadedPartial) {
      // Small edit: gently rewind the cache sample counter without clearing
      // the cache texture to black. The shader-side per-texel prev.a stays
      // high, so stale GI blends out over the next samples instead of a
      // 48-frame black/flicker stall from a hard invalidateCache().
      this.cacheSamples = Math.max(0, this.cacheSamples - SOFT_REBAKE_STEP);
      this._cacheRewindRemaining = SOFT_REBAKE_STEP;
    } else {
      // Full volume change: static GI cache is stale, re-bake from scratch.
      this.invalidateCache();
    }
  }

  resize(cssWidth, cssHeight) {
    const cw = Math.max(1, Math.floor(num(cssWidth) || 1));
    const ch = Math.max(1, Math.floor(num(cssHeight) || 1));
    this.cssWidth = cw;
    this.cssHeight = ch;

    const dprRaw = typeof window !== 'undefined' ? num(window.devicePixelRatio) : 1;
    const dpr = dprRaw ? clamp(dprRaw, 1, 2) : 1;
    const bw = Math.max(1, Math.round(cw * dpr));
    const bh = Math.max(1, Math.round(ch * dpr));

    if (this.canvas) {
      if (this.canvas.width !== bw) this.canvas.width = bw;
      if (this.canvas.height !== bh) this.canvas.height = bh;
    }

    if (this.camera && typeof this.camera.setAspect === 'function') {
      this.camera.setAspect(cw / ch);
    }

    if (!this.gl) return;

    const rw = Math.max(1, Math.round(bw * this.config.scale));
    const rh = Math.max(1, Math.round(bh * this.config.scale));
    if (this.targets && rw === this.renderWidth && rh === this.renderHeight) return;
    this._resizeTargets(rw, rh);
  }

  _makeTex(width, height, internalFormat, format, type, linear = false) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    const filter = linear ? gl.LINEAR : gl.NEAREST;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, width, height, 0, format, type, null);
    return tex;
  }

  // Probe a candidate colour format by building a 1x1 FBO and checking
  // completeness. Drivers that do not support the format (or cannot render
  // to it) fail here and we fall back to RGBA16F.
  _probeRenderFormat(internalFormat, format, type, linear = false) {
    const gl = this.gl;
    if (!gl) return false;
    const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    const prevTex = gl.getParameter(gl.TEXTURE_BINDING_2D);
    let tex = null;
    let fbo = null;
    let ok = false;
    try {
      tex = this._makeTex(1, 1, internalFormat, format, type, linear);
      fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    } catch (_) {
      ok = false;
    } finally {
      gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
      gl.bindTexture(gl.TEXTURE_2D, prevTex);
      if (fbo) gl.deleteFramebuffer(fbo);
      if (tex) gl.deleteTexture(tex);
    }
    // Clear any GL error the probe may have raised so the frame stays clean.
    while (gl.getError() !== gl.NO_ERROR) { /* drain */ }
    return ok;
  }

  // Resolve (once, cached) the compressed colour formats used by the HDR
  // targets. history: R16F (1 channel) when renderable; accum/atrous:
  // R11F_G11F_B10F (packed 32-bit) when supported. Both fall back to RGBA16F.
  _resolveTargetFormats() {
    const gl = this.gl;
    if (this._historyFormat && this._hdrFormat) {
      return { history: this._historyFormat, hdr: this._hdrFormat };
    }
    const rgba = {
      internalFormat: gl.RGBA16F,
      format: gl.RGBA,
      type: gl.HALF_FLOAT,
      channels: 4,
      name: 'RGBA16F',
    };
    let history = rgba;
    if (this._probeRenderFormat(gl.R16F, gl.RED, gl.HALF_FLOAT, true)) {
      history = {
        internalFormat: gl.R16F,
        format: gl.RED,
        type: gl.HALF_FLOAT,
        channels: 1,
        name: 'R16F',
      };
    }
    let hdr = rgba;
    if (this._probeRenderFormat(gl.R11F_G11F_B10F, gl.RGB, gl.HALF_FLOAT, true)) {
      hdr = {
        internalFormat: gl.R11F_G11F_B10F,
        format: gl.RGB,
        type: gl.HALF_FLOAT,
        channels: 3,
        name: 'R11F_G11F_B10F',
      };
    }
    this._historyFormat = history;
    this._hdrFormat = hdr;
    return { history, hdr };
  }

  _isTargetComplete() {
    const gl = this.gl;
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      throw new Error(`Framebuffer incomplete (0x${Number(status).toString(16)})`);
    }
  }

  _makeFbo(textures) {
    const gl = this.gl;
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    const attachments = [];
    for (let i = 0; i < textures.length; i++) {
      const attachment = gl.COLOR_ATTACHMENT0 + i;
      gl.framebufferTexture2D(gl.FRAMEBUFFER, attachment, gl.TEXTURE_2D, textures[i], 0);
      attachments.push(attachment);
    }
    gl.drawBuffers(attachments);
    this._isTargetComplete();
    return fbo;
  }

  _disposeTargets() {
    const gl = this.gl;
    const t = this.targets;
    if (!gl || !t) {
      this.targets = null;
      return;
    }
    for (const fbo of [...t.pathFBO, ...t.temporalFBO, ...t.atrousFBO]) {
      gl.deleteFramebuffer(fbo);
    }
    const texs = [
      t.rawRadiance, t.albedo,
      ...t.normalDepth, ...t.accum, ...t.history, ...t.atrous,
    ];
    for (const tex of texs) gl.deleteTexture(tex);
    this.targets = null;
  }

  _resizeTargets(width, height) {
    const gl = this.gl;
    if (!gl) return;
    this._disposeTargets();
    this.renderWidth = width;
    this.renderHeight = height;

    const rgba = {
      internalFormat: gl.RGBA16F,
      format: gl.RGBA,
      type: gl.HALF_FLOAT,
      channels: 4,
      name: 'RGBA16F',
    };
    // Track everything build() allocates so a mid-build incompleteness can
    // dispose partial resources instead of leaking them.
    let created = null;
    const disposeCreated = () => {
      if (!created) return;
      for (const fbo of [...created.pathFBO, ...created.temporalFBO, ...created.atrousFBO]) {
        gl.deleteFramebuffer(fbo);
      }
      const texs = [
        created.rawRadiance, created.albedo,
        ...created.normalDepth, ...created.accum, ...created.history, ...created.atrous,
      ];
      for (const tex of texs) gl.deleteTexture(tex);
      created = null;
    };
    const build = (hdrFmt, histFmt) => {
      const f16 = () => this._makeTex(width, height, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
      // rawRadiance stays RGBA16F: .a carries the DDA step count for the
      // Debug Mode 5 heatmap, so it must keep all four channels.
      const rawRadiance = f16();
      const albedo = this._makeTex(width, height, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
      const normalDepth = [f16(), f16()];
      // LINEAR on accum/atrous smooths temporal reprojection and denoise
      // taps when moving. R11F_G11F_B10F is linearly filterable in WebGL2.
      // history is R16F (1 channel, LINEAR): only .r (sample count) is read.
      const accum = [
        this._makeTex(width, height, hdrFmt.internalFormat, hdrFmt.format, hdrFmt.type, true),
        this._makeTex(width, height, hdrFmt.internalFormat, hdrFmt.format, hdrFmt.type, true),
      ];
      const history = [
        this._makeTex(width, height, histFmt.internalFormat, histFmt.format, histFmt.type, true),
        this._makeTex(width, height, histFmt.internalFormat, histFmt.format, histFmt.type, true),
      ];
      const atrous = [
        this._makeTex(width, height, hdrFmt.internalFormat, hdrFmt.format, hdrFmt.type, true),
        this._makeTex(width, height, hdrFmt.internalFormat, hdrFmt.format, hdrFmt.type, true),
      ];

      created = {
        rawRadiance, albedo, normalDepth, accum, history, atrous,
        pathFBO: [], temporalFBO: [], atrousFBO: [],
      };
      // Push one FBO at a time so a throw mid-list still leaves every
      // already-created FBO in `created` for disposeCreated().
      created.pathFBO.push(this._makeFbo([rawRadiance, normalDepth[0], albedo]));
      created.pathFBO.push(this._makeFbo([rawRadiance, normalDepth[1], albedo]));
      created.temporalFBO.push(this._makeFbo([accum[0], history[0]]));
      created.temporalFBO.push(this._makeFbo([accum[1], history[1]]));
      created.atrousFBO.push(this._makeFbo([atrous[0]]));
      created.atrousFBO.push(this._makeFbo([atrous[1]]));
      const out = { ...created, formats: { hdr: hdrFmt.name, history: histFmt.name } };
      created = null;
      return out;
    };

    const resolved = this._resolveTargetFormats();
    let targets;
    try {
      targets = build(resolved.hdr, resolved.history);
    } catch (err) {
      // A multi-attachment FBO can be incomplete on some drivers even when
      // the single-attachment probe passed. Fall back to RGBA16F once.
      disposeCreated();
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      if (resolved.hdr !== rgba || resolved.history !== rgba) {
        this._hdrFormat = rgba;
        this._historyFormat = rgba;
        targets = build(rgba, rgba);
      } else {
        throw err;
      }
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.targets = targets;
    this.resetAccumulation();
  }

  resetAccumulation() {
    this.accumulationFrames = 0;
    this.temporalIndex = 1;

    const gl = this.gl;
    const t = this.targets;
    if (!gl || !t) return;

    gl.clearColor(0, 0, 0, 0);
    for (const fbo of t.temporalFBO) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  _loc(prog, name) {
    let map = this._uniforms.get(prog);
    if (!map) {
      map = new Map();
      this._uniforms.set(prog, map);
    }
    let loc = map.get(name);
    if (loc === undefined) {
      loc = this.gl.getUniformLocation(prog, name);
      map.set(name, loc);
    }
    return loc;
  }

  _bindTex2D(unit, tex) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
  }

  _drawFullscreen() {
    const gl = this.gl;
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  _matricesDiffer(a, b) {
    if (!a || !b) return false;
    for (let i = 0; i < 16; i++) {
      if (Math.abs(a[i] - b[i]) > 1e-5) return true;
    }
    return false;
  }

  // Adaptive resolution scaler: nudges cfg.scale within [0.35, 1.0] (never
  // above the user's requested ceiling) using the frameMs EMA, with a 500ms
  // dwell between changes and hysteresis between the slow/fast thresholds so
  // the scale does not oscillate around a single target.
  _updateAdaptiveScale(now) {
    const cfg = this.config;
    if (!cfg.adaptiveScale) return;
    if (!(this.frameMs > 0)) return;
    if (now - this._adaptiveLastChange < ADAPTIVE_DWELL_MS) return;

    const ceiling = this._adaptiveUserScale != null
      ? clamp(this._adaptiveUserScale, ADAPTIVE_MIN_SCALE, ADAPTIVE_MAX_SCALE)
      : ADAPTIVE_MAX_SCALE;
    let next = cfg.scale;
    if (this.frameMs > ADAPTIVE_SLOW_MS) {
      next = clamp(cfg.scale - ADAPTIVE_STEP, ADAPTIVE_MIN_SCALE, ceiling);
    } else if (this.frameMs < ADAPTIVE_FAST_MS) {
      next = clamp(cfg.scale + ADAPTIVE_STEP, ADAPTIVE_MIN_SCALE, ceiling);
    }
    if (Math.abs(next - cfg.scale) < 1e-4) return;

    cfg.scale = next;
    this._adaptiveLastChange = now;
    const gl = this.gl;
    if (gl && this.targets && this.canvas) {
      const bw = Math.max(1, this.canvas.width || 1);
      const bh = Math.max(1, this.canvas.height || 1);
      const rw = Math.max(1, Math.round(bw * next));
      const rh = Math.max(1, Math.round(bh * next));
      if (rw !== this.renderWidth || rh !== this.renderHeight) {
        this._resizeTargets(rw, rh);
      } else {
        this.resetAccumulation();
      }
    } else {
      this.resetAccumulation();
    }
  }

  render(timeSec = 0) {
    const gl = this.gl;
    if (!gl || !this.ready) return this.getStats();

    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (this._lastTime > 0) {
      const dt = now - this._lastTime;
      if (dt > 0) {
        this.frameMs = this.frameMs > 0 ? this.frameMs * 0.9 + dt * 0.1 : dt;
        this.fps = 1000 / this.frameMs;
      }
    }
    this._lastTime = now;
    this._updateAdaptiveScale(now);

    // Opt-in diagnostics: collect completed queries; the per-frame cache-work
    // flag resets here (frames where the cache pass did not run).
    this._diagCacheRanThisFrame = false;
    if (this._diag.enabled) this._diagPoll();

    this.syncWorldIfDirty();
    if (!this.targets) {
      const bw = this.canvas ? this.canvas.width : 1;
      const bh = this.canvas ? this.canvas.height : 1;
      this._resizeTargets(
        Math.max(1, Math.round(bw * this.config.scale)),
        Math.max(1, Math.round(bh * this.config.scale)),
      );
    }

    const t = this.targets;
    const p = this.programs;
    const cfg = this.config;
    const rw = this.renderWidth;
    const rh = this.renderHeight;

    const cam = this.camera || {};
    if (typeof cam.updateMatrices === 'function') cam.updateMatrices();

    const invViewProj = cam.invViewProj || IDENTITY;
    const prevViewProj = cam.prevViewProj || invViewProj;
    const camPos = cam.position || [32, 18, 54];
    const cameraMoved = !!cam.moved || this._matricesDiffer(cam.viewProj, cam.prevViewProj);
    const ndIndex = this.frameIndex & 1;
    const prevTemporal = this.temporalIndex;
    const writeTemporal = 1 - prevTemporal;

    const time = num(timeSec) || 0;

    // Sun direction from elevation / azimuth.
    const el = cfg.sunElevation;
    const az = cfg.sunAzimuth;
    const ce = Math.cos(el);
    let sx = Math.cos(az) * ce;
    let sy = Math.sin(el);
    let sz = Math.sin(az) * ce;
    const sl = Math.hypot(sx, sy, sz) || 1;
    sx /= sl;
    sy /= sl;
    sz /= sl;

    // Orbiting dynamic point light.
    const dlx = 32 + Math.cos(time * 0.7) * 14;
    const dly = 15 + Math.sin(time * 1.3) * 3;
    const dlz = 32 + Math.sin(time * 0.7) * 14;
    const dlc = cfg.dynamicLight ? DYNAMIC_LIGHT_COLOR : ZERO3;
    // Muzzle flash overrides the orbiting light while a shot is live so
    // gunfire visibly illuminates corridor walls in real time.
    let lightX = dlx;
    let lightY = dly;
    let lightZ = dlz;
    let lightC = dlc;
    const mf = this._muzzleFlash;
    if (mf.active && mf.intensity > 0.001) {
      const k = mf.intensity * 11.0;
      lightX = mf.position[0];
      lightY = mf.position[1];
      lightZ = mf.position[2];
      lightC = [mf.color[0] * k, mf.color[1] * k, mf.color[2] * k];
    }

    // Pass 1: path trace (MRT: radiance, normal/depth, albedo).
    {
      const prog = p.pathtrace;
      // Semi-Baked World Cache: update only until converged; once frozen the
      // pass is skipped on the CPU too (true 0-ray cost).
      if (cfg.useWorldCache && this.cacheSamples < cfg.maxCacheSamples && this.cacheFBO) {
        const cacheStart = this._diagStart(DIAG_PASS_CACHE);
        const srcIndex = this.cacheIndex;
        const dstIndex = 1 - srcIndex;
        const cacheProg = p.cacheUpdate;
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.cacheFBO[dstIndex]);
        gl.viewport(0, 0, CACHE_WIDTH, CACHE_HEIGHT);
        gl.useProgram(cacheProg);

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_3D, this.voxelTex);
        gl.uniform1i(this._loc(cacheProg, 'uVoxelGrid'), 0);

        this._bindTex2D(1, this.cacheTextures[srcIndex]);
        gl.uniform1i(this._loc(cacheProg, 'uPrevCache'), 1);

        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_3D, this.occupancyTex);
        gl.uniform1i(this._loc(cacheProg, 'uOccupancyGrid'), 2);

        gl.uniform3f(this._loc(cacheProg, 'uGridSize'), this.gridSize, this.gridSize, this.gridSize);
        gl.uniform3f(this._loc(cacheProg, 'uSunDir'), sx, sy, sz);
        // Sun-dir bake stamp: cache_update.frag compares this against the
        // live uSunDir; a mismatch (sun moved since the bake) drops the
        // stale radiance and re-bakes every probe from scratch. Sentinel
        // (2,0,0) means "never baked", which always mismatches a unit sun.
        const stamp = this._bakedSunDir || STAMP_NONE_SUN;
        gl.uniform3f(this._loc(cacheProg, 'uCacheSunDir'), stamp[0], stamp[1], stamp[2]);
        gl.uniform1f(this._loc(cacheProg, 'uSunIntensity'), cfg.sunIntensity);
        gl.uniform1i(this._loc(cacheProg, 'uFrameIndex'), this.frameIndex);
        gl.uniform1f(this._loc(cacheProg, 'uMaxCacheSamples'), cfg.maxCacheSamples);
        // While a soft re-bake is pending, decay stale per-texel counts so
        // the shader freeze branch re-traces instead of copying through.
        gl.uniform1f(this._loc(cacheProg, 'uCacheRewind'), this._cacheRewindRemaining > 0 ? SOFT_REBAKE_STEP : 0.0);
        if (this._cacheRewindRemaining > 0) this._cacheRewindRemaining -= 1;
        this._drawFullscreen();
        this._syncCacheAtlasTo3D(this.cacheFBO[dstIndex]);

        this.cacheIndex = dstIndex;
        this.cacheSamples += 1;
        // Once the bake converges, record the sun dir the cache was baked
        // under so a later sun move can be detected via the shader stamp.
        if (this.cacheSamples >= cfg.maxCacheSamples && this._bakedSunDir === null) {
          this._bakedSunDir = [sx, sy, sz];
        }
        this._diagEnd(DIAG_PASS_CACHE, cacheStart);
        if (this._diag.enabled) {
          this._diagCachePasses += 1;
          if (!this._diagCacheRanThisFrame) {
            this._diagCacheRanThisFrame = true;
            this._diagCacheFrames += 1;
          }
        }
      }

      const ptStart = this._diagStart(DIAG_PASS_PATHTRACE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, t.pathFBO[ndIndex]);
      gl.viewport(0, 0, rw, rh);
      gl.useProgram(prog);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_3D, this.voxelTex);
      gl.uniform1i(this._loc(prog, 'uVoxelGrid'), 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_3D, this.cacheTex3D);
      gl.uniform1i(this._loc(prog, 'uWorldCache'), 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_3D, this.occupancyTex);
      gl.uniform1i(this._loc(prog, 'uOccupancyGrid'), 2);
      // Material textures on units 3/4/5 (front faces unused; the back face
      // would otherwise sample unit 0, the 3D voxel sampler).
      const t3 = gl.TEXTURE3;
      const t4 = gl.TEXTURE4;
      const t5 = gl.TEXTURE5;
      gl.activeTexture(t3);
      gl.bindTexture(gl.TEXTURE_2D, this.textures.wall);
      gl.uniform1i(this._loc(prog, 'uTexWall'), 3);
      gl.activeTexture(t4);
      gl.bindTexture(gl.TEXTURE_2D, this.textures.floor);
      gl.uniform1i(this._loc(prog, 'uTexFloor'), 4);
      gl.activeTexture(t5);
      gl.bindTexture(gl.TEXTURE_2D, this.textures.ceiling);
      gl.uniform1i(this._loc(prog, 'uTexCeiling'), 5);
      gl.uniform1i(this._loc(prog, 'uUseTextures'), this._useTextures ? 1 : 0);
      gl.uniform3f(this._loc(prog, 'uGridSize'), this.gridSize, this.gridSize, this.gridSize);
      gl.uniform2f(this._loc(prog, 'uResolution'), rw, rh);
      gl.uniform3f(this._loc(prog, 'uCamPos'), camPos[0], camPos[1], camPos[2]);
      gl.uniformMatrix4fv(this._loc(prog, 'uInvViewProj'), false, invViewProj);
      gl.uniform3f(this._loc(prog, 'uSunDir'), sx, sy, sz);
      gl.uniform1f(this._loc(prog, 'uSunIntensity'), cfg.sunIntensity);
      gl.uniform3f(this._loc(prog, 'uDynamicLightPos'), lightX, lightY, lightZ);
      gl.uniform3f(this._loc(prog, 'uDynamicLightColor'), lightC[0], lightC[1], lightC[2]);
      gl.uniform1i(this._loc(prog, 'uFrameIndex'), this.frameIndex);
      gl.uniform1i(this._loc(prog, 'uBounces'), cfg.bounces);
      gl.uniform1i(this._loc(prog, 'uUseWorldCache'), cfg.useWorldCache ? 1 : 0);
      gl.uniform1f(this._loc(prog, 'uWorldCacheStrength'), cfg.worldCacheStrength);
      gl.uniform1f(this._loc(prog, 'uMaxCacheSamples'), cfg.maxCacheSamples);
      gl.uniform1f(this._loc(prog, 'uCellSize'), this.gridSize / 64.0);
      gl.uniform1f(this._loc(prog, 'uSceneEps'), 0.0005 * Math.max(4.0, this.gridSize));
      this._drawFullscreen();
      this._diagEnd(DIAG_PASS_PATHTRACE, ptStart);
    }

    // Pass 2: temporal reprojection / accumulation (ping-pong).
    {
      const prog = p.temporal;
      const tempStart = this._diagStart(DIAG_PASS_TEMPORAL);
      gl.bindFramebuffer(gl.FRAMEBUFFER, t.temporalFBO[writeTemporal]);
      gl.viewport(0, 0, rw, rh);
      gl.useProgram(prog);

      this._bindTex2D(0, t.rawRadiance);
      this._bindTex2D(1, t.normalDepth[ndIndex]);
      this._bindTex2D(2, t.accum[prevTemporal]);
      this._bindTex2D(3, t.normalDepth[ndIndex ^ 1]);
      this._bindTex2D(4, t.history[prevTemporal]);
      gl.uniform1i(this._loc(prog, 'uCurrRadiance'), 0);
      gl.uniform1i(this._loc(prog, 'uCurrNormalDepth'), 1);
      gl.uniform1i(this._loc(prog, 'uPrevRadiance'), 2);
      gl.uniform1i(this._loc(prog, 'uPrevNormalDepth'), 3);
      gl.uniform1i(this._loc(prog, 'uPrevHistory'), 4);
      gl.uniformMatrix4fv(this._loc(prog, 'uInvViewProj'), false, invViewProj);
      gl.uniformMatrix4fv(this._loc(prog, 'uPrevViewProj'), false, prevViewProj);
      gl.uniform3f(this._loc(prog, 'uCamPos'), camPos[0], camPos[1], camPos[2]);
      gl.uniform2f(this._loc(prog, 'uResolution'), rw, rh);
      gl.uniform1f(this._loc(prog, 'uTemporalAlpha'), TEMPORAL_ALPHA_ON_MOVE);
      gl.uniform1i(this._loc(prog, 'uCameraMoved'), cameraMoved ? 1 : 0);
      gl.uniform1i(this._loc(prog, 'uEnableTemporal'), cfg.enableTemporal ? 1 : 0);
      this._drawFullscreen();
      this._diagEnd(DIAG_PASS_TEMPORAL, tempStart);
    }

    // Pass 3: edge-stopping a-trous denoise (0..3 passes, ping-pong).
    const passes = cfg.denoisePasses;
    let denoised = t.accum[writeTemporal];
    for (let i = 0; i < passes; i++) {
      const dst = i & 1;
      const inputTex = i === 0 ? t.accum[writeTemporal] : t.atrous[dst ^ 1];
      const prog = p.atrous;
      const atrousStart = this._diagStart(DIAG_PASS_ATROUS0 + i);

      gl.bindFramebuffer(gl.FRAMEBUFFER, t.atrousFBO[dst]);
      gl.viewport(0, 0, rw, rh);
      gl.useProgram(prog);

      this._bindTex2D(0, inputTex);
      this._bindTex2D(1, t.normalDepth[ndIndex]);
      this._bindTex2D(2, t.albedo);
      gl.uniform1i(this._loc(prog, 'uInputRadiance'), 0);
      gl.uniform1i(this._loc(prog, 'uNormalDepth'), 1);
      gl.uniform1i(this._loc(prog, 'uAlbedo'), 2);
      gl.uniform2f(this._loc(prog, 'uResolution'), rw, rh);
      gl.uniform1i(this._loc(prog, 'uStepSize'), 1 << i);
      gl.uniform1f(this._loc(prog, 'uPhiColor'), ATROUS_PHIS.color);
      gl.uniform1f(this._loc(prog, 'uPhiNormal'), ATROUS_PHIS.normal);
      gl.uniform1f(this._loc(prog, 'uPhiDepth'), ATROUS_PHIS.depth);
      this._drawFullscreen();
      this._diagEnd(DIAG_PASS_ATROUS0 + i, atrousStart);

      denoised = t.atrous[dst];
    }

    // Pass 4: composite to the canvas (albedo remodulation, tonemap, debug).
    {
      const prog = p.composite;
      const compStart = this._diagStart(DIAG_PASS_COMPOSITE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
      gl.useProgram(prog);

      this._bindTex2D(0, denoised);
      this._bindTex2D(1, t.rawRadiance);
      this._bindTex2D(2, t.albedo);
      this._bindTex2D(3, t.normalDepth[ndIndex]);
      if (this.cacheTex3D) {
        gl.activeTexture(gl.TEXTURE4);
        gl.bindTexture(gl.TEXTURE_3D, this.cacheTex3D);
      }
      gl.uniform1i(this._loc(prog, 'uDenoisedRadiance'), 0);
      gl.uniform1i(this._loc(prog, 'uRawRadiance'), 1);
      gl.uniform1i(this._loc(prog, 'uAlbedo'), 2);
      gl.uniform1i(this._loc(prog, 'uNormalDepth'), 3);
      gl.uniform1i(this._loc(prog, 'uWorldCache'), 4);
      gl.uniform1i(this._loc(prog, 'uDebugMode'), cfg.debugMode);
      gl.uniform1f(this._loc(prog, 'uSplitX'), cfg.splitX);
      gl.uniform1f(this._loc(prog, 'uExposure'), cfg.exposure);
      gl.uniform2f(this._loc(prog, 'uResolution'), this.renderWidth, this.renderHeight);
      gl.uniform3f(this._loc(prog, 'uGridSize'), this.gridSize, this.gridSize, this.gridSize);
      gl.uniform3f(this._loc(prog, 'uCamPos'), camPos[0], camPos[1], camPos[2]);
      gl.uniformMatrix4fv(this._loc(prog, 'uInvViewProj'), false, invViewProj);
      gl.uniform1f(this._loc(prog, 'uMaxCacheSamples'), cfg.maxCacheSamples);
      this._drawFullscreen();
      this._diagEnd(DIAG_PASS_COMPOSITE, compStart);
    }

    // First-person weapon overlay, drawn on top of the composited frame.
    // Pass the live camera FOV + drawing-buffer aspect so the viewmodel uses
    // the same projection as the corridor camera (no FOV/aspect mismatch).
    if (this.viewmodel && this.viewmodelState && this.viewmodelState.weaponId) {
      const vs = this.viewmodelState;
      const vmStart = this._diagStart(DIAG_PASS_VIEWMODEL);
      const vmCam = this.camera || {};
      const camFovDeg = vmCam.fov && Number.isFinite(vmCam.fov)
        ? vmCam.fov * 180 / Math.PI : undefined;
      const vmAspect = (this.canvas && this.canvas.width && this.canvas.height)
        ? this.canvas.width / this.canvas.height
        : (Number.isFinite(vmCam.aspect) && vmCam.aspect > 0 ? vmCam.aspect : undefined);
      try {
        this.viewmodel.render(vs.weaponId, {
          time,
          moveSpeed: vs.moveSpeed || 0,
          walkBob: vs.walkBob || 0,
          mouseDX: vs.mouseDX || 0,
          mouseDY: vs.mouseDY || 0,
          ambientColor: vs.ambientColor || [0.55, 0.5, 0.44],
          flashIntensity: vs.flashIntensity || 0,
          flashColor: vs.flashColor || [1.0, 0.55, 0.2],
          exposure: cfg.exposure || 1,
          fov: camFovDeg,
          aspect: vmAspect,
        });
      } catch (err) {
        console.warn('[pseudo-pt] viewmodel render failed:', err);
        this.viewmodelState = null;
      }
      this._diagEnd(DIAG_PASS_VIEWMODEL, vmStart);
    }

    if (this._diag.enabled) this._diagMeasuredFrames += 1;
    // Advance ping-pong state, snapshot camera history, clear moved flag.
    this.temporalIndex = writeTemporal;
    this.frameIndex += 1;
    this.accumulationFrames = Math.min(this.accumulationFrames + 1, 128);

    if (typeof cam.snapshotPrev === 'function') cam.snapshotPrev();
    try {
      if (this.camera) this.camera.moved = false;
    } catch (_) { /* read-only flag */ }

    return this.getStats();
  }

  // Poll timer-query availability without rendering or blocking. Useful after
  // a capture batch has paused the frame loop so the last results can retire.
  pollDiagnostics() {
    this._diagPoll();
    return this.getStats();
  }

  getStats() {
    const maxCacheSamples = Math.max(1, this.config.maxCacheSamples || 1);
    const cacheProgress = clamp(this.cacheSamples / maxCacheSamples, 0, 1);
    const cacheFrozen = this.cacheSamples >= maxCacheSamples;
    // Reuse one stats object so the per-frame UI poll allocates nothing.
    const s = this._stats;
    s.fps = this.fps;
    s.frameMs = this.frameMs;
    s.renderWidth = this.renderWidth;
    s.renderHeight = this.renderHeight;
    s.frameIndex = this.frameIndex;
    s.accumulationFrames = this.accumulationFrames;
    s.cacheSamples = this.cacheSamples;
    s.cacheProgress = cacheProgress;
    s.cacheFrozen = cacheFrozen;
    s.cacheBaking = this.config.useWorldCache && !cacheFrozen;
    s.scale = this.config.scale;
    s.adaptiveScale = this.config.adaptiveScale;
    s.hdrFormat = this._hdrFormat ? this._hdrFormat.name : 'RGBA16F';
    s.historyFormat = this._historyFormat ? this._historyFormat.name : 'RGBA16F';
    const ds = this._diagStats;
    ds.enabled = this._diag.enabled;
    ds.timerQuery = !!this._diagTimerExt;
    ds.mode = this._diagMode();
    ds.pendingQueries = this._diagPendingCount;
    ds.measuredFrames = this._diagMeasuredFrames;
    ds.cacheUpdatePasses = this._diagCachePasses;
    ds.cacheUpdateFrames = this._diagCacheFrames;
    ds.rayTotalsAvailable = false;
    ds.cacheRays = null;
    s.diagnostics = ds;
    return s;
  }
}
