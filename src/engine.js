// WebGL2 Pseudo Path Tracing engine: 4-pass pipeline
// pathtrace -> temporal reprojection -> a-trous denoise -> composite.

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
});

const CACHE_WIDTH = 256;
const CACHE_HEIGHT = 128;

const IDENTITY = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

const DYNAMIC_LIGHT_COLOR = [8.0, 5.2, 3.0];
const TEMPORAL_ALPHA_ON_MOVE = 0.12;
const ATROUS_PHIS = { color: 0.45, normal: 32.0, depth: 1.0 };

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
    this.gridSize = 64;
    this.targets = null;
    this.cacheTextures = null;
    this.cacheFBO = null;
    this.cacheIndex = 0;
    this.cacheSamples = 0;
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

  async init() {
    if (this.ready) return this;
    if (!this.canvas) throw new Error('PseudoPathTracerEngine: canvas is required');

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

    const [vertSrc, ptSrc, cacheSrc, tempSrc, atrousSrc, compSrc] = await Promise.all([
      fetchText(SHADER_URLS.vert),
      fetchText(SHADER_URLS.pathtrace),
      fetchText(SHADER_URLS.cacheUpdate),
      fetchText(SHADER_URLS.temporal),
      fetchText(SHADER_URLS.atrous),
      fetchText(SHADER_URLS.composite),
    ]);

    const vert = compileShader(gl, gl.VERTEX_SHADER, vertSrc, 'fullscreen.vert');
    const fragDefs = [
      ['pathtrace', ptSrc],
      ['cacheUpdate', cacheSrc],
      ['temporal', tempSrc],
      ['atrous', atrousSrc],
      ['composite', compSrc],
    ];
    const frags = [];
    try {
      for (const [name, src] of fragDefs) {
        frags.push([name, compileShader(gl, gl.FRAGMENT_SHADER, src, `${name}.frag`)]);
      }
      this.programs = {};
      for (const [name, frag] of frags) {
        this.programs[name] = linkProgram(gl, vert, frag, name);
      }
    } finally {
      gl.deleteShader(vert);
      for (const [, frag] of frags) gl.deleteShader(frag);
    }

    this._uniforms = new Map();
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);

    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.SCISSOR_TEST);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

    this._createVoxelTexture();
    this._createCacheTargets();
    this.ready = true;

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
    if (world && data) world.dirty = false;
    this.voxelTex = tex;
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
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (prevClear) gl.clearColor(prevClear[0], prevClear[1], prevClear[2], prevClear[3]);
  }

  // Clear both ping-pong cache targets to (0,0,0,0) and restart the bake.
  invalidateCache() {
    this.cacheSamples = 0;
    this.cacheIndex = 0;
    this._clearCacheTargets();
    this.resetAccumulation();
    return this;
  }

  syncWorldIfDirty() {
    const gl = this.gl;
    const world = this.world;
    if (!gl || !world || !this.voxelTex) return;
    if (!world.dirty) return;

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_3D, this.voxelTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    if (world.data) {
      gl.texSubImage3D(
        gl.TEXTURE_3D, 0, 0, 0, 0,
        this.gridSize, this.gridSize, this.gridSize,
        gl.RED_INTEGER, gl.UNSIGNED_BYTE,
        world.data,
      );
    }
    world.dirty = false;
    this.resetAccumulation();
    // Geometry changed: static GI cache is stale, re-bake from scratch.
    this.invalidateCache();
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

    const f16 = () => this._makeTex(width, height, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
    const rawRadiance = f16();
    const albedo = this._makeTex(width, height, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
    const normalDepth = [f16(), f16()];
    // RGBA16F is linearly filterable in WebGL2: LINEAR smooths temporal
    // reprojection between pixels when moving. normalDepth/history/
    // rawRadiance/albedo stay NEAREST so geometric edges never interpolate
    // across depth discontinuities.
    const accum = [
      this._makeTex(width, height, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, true),
      this._makeTex(width, height, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, true),
    ];
    const history = [f16(), f16()];
    const atrous = [f16(), f16()];

    const pathFBO = [
      this._makeFbo([rawRadiance, normalDepth[0], albedo]),
      this._makeFbo([rawRadiance, normalDepth[1], albedo]),
    ];
    const temporalFBO = [
      this._makeFbo([accum[0], history[0]]),
      this._makeFbo([accum[1], history[1]]),
    ];
    const atrousFBO = [
      this._makeFbo([atrous[0]]),
      this._makeFbo([atrous[1]]),
    ];

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.targets = {
      rawRadiance,
      albedo,
      normalDepth,
      accum,
      history,
      atrous,
      pathFBO,
      temporalFBO,
      atrousFBO,
    };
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
    const dlc = cfg.dynamicLight ? DYNAMIC_LIGHT_COLOR : [0, 0, 0];

    // Pass 1: path trace (MRT: radiance, normal/depth, albedo).
    {
      const prog = p.pathtrace;
      // Semi-Baked World Cache: update only until converged; once frozen the
      // pass is skipped on the CPU too (true 0-ray cost).
      if (cfg.useWorldCache && this.cacheSamples < cfg.maxCacheSamples && this.cacheFBO) {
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

        gl.uniform3f(this._loc(cacheProg, 'uGridSize'), this.gridSize, this.gridSize, this.gridSize);
        gl.uniform3f(this._loc(cacheProg, 'uSunDir'), sx, sy, sz);
        gl.uniform1f(this._loc(cacheProg, 'uSunIntensity'), cfg.sunIntensity);
        gl.uniform1i(this._loc(cacheProg, 'uFrameIndex'), this.frameIndex);
        gl.uniform1f(this._loc(cacheProg, 'uMaxCacheSamples'), cfg.maxCacheSamples);
        this._drawFullscreen();

        this.cacheIndex = dstIndex;
        this.cacheSamples += 1;
      }

      gl.bindFramebuffer(gl.FRAMEBUFFER, t.pathFBO[ndIndex]);
      gl.viewport(0, 0, rw, rh);
      gl.useProgram(prog);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_3D, this.voxelTex);
      gl.uniform1i(this._loc(prog, 'uVoxelGrid'), 0);
      if (this.cacheTextures) {
        this._bindTex2D(1, this.cacheTextures[this.cacheIndex]);
      }
      gl.uniform1i(this._loc(prog, 'uWorldCache'), 1);
      gl.uniform3f(this._loc(prog, 'uGridSize'), this.gridSize, this.gridSize, this.gridSize);
      gl.uniform2f(this._loc(prog, 'uResolution'), rw, rh);
      gl.uniform3f(this._loc(prog, 'uCamPos'), camPos[0], camPos[1], camPos[2]);
      gl.uniformMatrix4fv(this._loc(prog, 'uInvViewProj'), false, invViewProj);
      gl.uniform3f(this._loc(prog, 'uSunDir'), sx, sy, sz);
      gl.uniform1f(this._loc(prog, 'uSunIntensity'), cfg.sunIntensity);
      gl.uniform3f(this._loc(prog, 'uDynamicLightPos'), dlx, dly, dlz);
      gl.uniform3f(this._loc(prog, 'uDynamicLightColor'), dlc[0], dlc[1], dlc[2]);
      gl.uniform1i(this._loc(prog, 'uFrameIndex'), this.frameIndex);
      gl.uniform1i(this._loc(prog, 'uBounces'), cfg.bounces);
      gl.uniform1i(this._loc(prog, 'uUseWorldCache'), cfg.useWorldCache ? 1 : 0);
      gl.uniform1f(this._loc(prog, 'uWorldCacheStrength'), cfg.worldCacheStrength);
      gl.uniform1f(this._loc(prog, 'uMaxCacheSamples'), cfg.maxCacheSamples);
      this._drawFullscreen();
    }

    // Pass 2: temporal reprojection / accumulation (ping-pong).
    {
      const prog = p.temporal;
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
    }

    // Pass 3: edge-stopping a-trous denoise (0..3 passes, ping-pong).
    const passes = cfg.denoisePasses;
    let denoised = t.accum[writeTemporal];
    for (let i = 0; i < passes; i++) {
      const dst = i & 1;
      const inputTex = i === 0 ? t.accum[writeTemporal] : t.atrous[dst ^ 1];
      const prog = p.atrous;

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

      denoised = t.atrous[dst];
    }

    // Pass 4: composite to the canvas (albedo remodulation, tonemap, debug).
    {
      const prog = p.composite;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
      gl.useProgram(prog);

      this._bindTex2D(0, denoised);
      this._bindTex2D(1, t.rawRadiance);
      this._bindTex2D(2, t.albedo);
      this._bindTex2D(3, t.normalDepth[ndIndex]);
      if (this.cacheTextures) {
        this._bindTex2D(4, this.cacheTextures[this.cacheIndex]);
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
    }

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

  getStats() {
    const maxCacheSamples = Math.max(1, this.config.maxCacheSamples || 1);
    const cacheProgress = clamp(this.cacheSamples / maxCacheSamples, 0, 1);
    const cacheFrozen = this.cacheSamples >= maxCacheSamples;
    return {
      fps: this.fps,
      frameMs: this.frameMs,
      renderWidth: this.renderWidth,
      renderHeight: this.renderHeight,
      frameIndex: this.frameIndex,
      accumulationFrames: this.accumulationFrames,
      cacheSamples: this.cacheSamples,
      cacheProgress,
      cacheFrozen,
      cacheBaking: this.config.useWorldCache && !cacheFrozen,
    };
  }
}
