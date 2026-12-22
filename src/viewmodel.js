/**
 * viewmodel.js
 * WebGL2 first-person weapon viewmodel renderer for GoldSrc `.mdl`
 * assets (see mdl_loader.js). Draws directly on the engine's main
 * `gl` context after the path-traced composite pass.
 *
 * Depth handling: `engine.js` creates its context with
 * `{ depth: false }`, so `gl.getParameter(gl.DEPTH_BITS)` is 0 on
 * the default framebuffer and `gl.clear(gl.DEPTH_BUFFER_BIT)` would
 * be a no-op. When no default depth buffer exists this renderer
 * draws the weapon into an offscreen framebuffer (RGBA8 color +
 * DEPTH_COMPONENT24 renderbuffer sized to the drawing buffer),
 * then alpha-blits it over the canvas with a fullscreen triangle.
 * Weapon self-occlusion is therefore correct in both modes. When a
 * depth buffer does exist, it draws straight to the default
 * framebuffer after clearing only the depth bit.
 *
 * All GL state the renderer touches (program, VAO, framebuffer,
 * viewport, texture unit/binding, depth test/func/mask, blend,
 * cull, scissor) is saved on entry and restored on exit, so the
 * path tracer's next frame is undisturbed.
 *
 * Integrator contract:
 *   const vm = new ViewmodelRenderer(engine.gl);
 *   await vm.loadWeapon('ak47', './asset/models/v_ak47.mdl');
 *   // per frame, after engine.render(t):
 *   vm.render('ak47', { time: t, moveSpeed, ambientColor: [r,g,b],
 *                       flashIntensity, mouseDX, mouseDY });
 *   // input hooks: vm.triggerFire(); vm.triggerReload(); vm.triggerDraw();
 */
import { createFallbackWeaponMesh, loadGoldSrcMDL } from './mdl_loader.js';

const DEG = Math.PI / 180;
const VIEW_FOV = 60;
const VIEW_NEAR = 0.03;
const VIEW_FAR = 100;
const TARGET_LENGTH = 1.35;
// Aim yaw: toe the barrel slightly inward so the muzzle converges toward
// the crosshair while the receiver stays low-right (classic FPS look).
const AIM_YAW = 7 * Math.PI / 180;
// Classic FPS (CS-style) framing, verified numerically: the AK47 idle pose
// bbox (seq bounds) projects at FOV 60 / 16:9 to receiver NDC (0.44, -0.56)
// and muzzle NDC (0.20, -0.30) - receiver cropped low-right, muzzle rising
// toward screen centre. z = -0.80 keeps the stock behind the near plane.
const BASE_POSITION = [0.34, -0.44, -0.80];
const RELOAD_DURATION = 2.4;
const DRAW_DURATION = 0.45;
const FIRE_FLASH_DURATION = 0.16;
const MAX_BONES = 72;

const VERT_SRC = `#version 300 es
layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUV;
layout(location = 3) in float aBoneIdx;
uniform mat4 uMVP;
uniform mat4 uModelView;
uniform float uUseSkinning;
uniform mat4 uBones[${MAX_BONES}];
out vec3 vNormal;
out vec3 vViewPos;
out vec2 vUV;
void main() {
  vec3 pos = aPosition;
  vec3 norm = aNormal;
  if (uUseSkinning > 0.5) {
    int bi = clamp(int(aBoneIdx + 0.5), 0, ${MAX_BONES - 1});
    mat4 bm = uBones[bi];
    vec3 gp = (bm * vec4(aPosition, 1.0)).xyz;
    vec3 gn = mat3(bm) * aNormal;
    pos = vec3(gp.x, gp.z, gp.y);
    norm = vec3(gn.x, gn.z, gn.y);
  }
  vec4 viewPos = uModelView * vec4(pos, 1.0);
  vViewPos = viewPos.xyz;
  vNormal = mat3(uModelView) * norm;
  vUV = aUV;
  gl_Position = uMVP * vec4(pos, 1.0);
}
`;

const FRAG_SRC = `#version 300 es
precision highp float;
uniform sampler2D uTexture;
uniform float uUseTexture;
uniform vec3 uTint;
uniform vec3 uAmbientColor;
uniform vec3 uFlashColor;
uniform float uFlashIntensity;
uniform float uExposure;
in vec3 vNormal;
in vec3 vViewPos;
in vec2 vUV;
out vec4 fragColor;
void main() {
  vec3 n = normalize(vNormal);
  vec3 viewDir = normalize(-vViewPos);
  vec3 albedo = uTint;
  float alpha = 1.0;
  if (uUseTexture > 0.5) {
    vec4 texel = texture(uTexture, vUV);
    albedo = texel.rgb;
    alpha = texel.a;
  }
  vec3 groundColor = uAmbientColor * vec3(0.34, 0.27, 0.20);
  vec3 hemi = mix(groundColor, uAmbientColor, n.y * 0.5 + 0.5);
  vec3 lightDir = normalize(vec3(0.35, 0.75, 0.55));
  float diffuse = max(dot(n, lightDir), 0.0);
  vec3 halfVec = normalize(lightDir + viewDir);
  float spec = pow(max(dot(n, halfVec), 0.0), 36.0) * 0.38;
  vec3 color = albedo * (hemi * 1.2 + diffuse * vec3(1.05, 0.98, 0.88) * 0.8)
    + spec * vec3(1.0);
  float facing = clamp(dot(n, viewDir), 0.0, 1.0);
  color += uFlashColor * uFlashIntensity * (0.25 + 1.4 * facing);
  fragColor = vec4(color * uExposure, alpha);
}
`;

const BLIT_VERT_SRC = `#version 300 es
layout(location = 0) in vec2 aPos;
out vec2 vUV;
void main() {
  vUV = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

const BLIT_FRAG_SRC = `#version 300 es
precision highp float;
uniform sampler2D uTex;
in vec2 vUV;
out vec4 fragColor;
void main() {
  fragColor = texture(uTex, vUV);
}
`;

function num(v) {
  const n = Number(v);
  return Number.isFinite(n) ? n : undefined;
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function easeOutCubic(t) {
  const c = 1 - t;
  return 1 - c * c * c;
}

function mat4Identity(out) {
  out.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  return out;
}

function mat4Multiply(out, a, b) {
  const a0 = a[0]; const a1 = a[1]; const a2 = a[2]; const a3 = a[3];
  const a4 = a[4]; const a5 = a[5]; const a6 = a[6]; const a7 = a[7];
  const a8 = a[8]; const a9 = a[9]; const a10 = a[10]; const a11 = a[11];
  const a12 = a[12]; const a13 = a[13]; const a14 = a[14]; const a15 = a[15];
  const b0 = b[0]; const b1 = b[1]; const b2 = b[2]; const b3 = b[3];
  const b4 = b[4]; const b5 = b[5]; const b6 = b[6]; const b7 = b[7];
  const b8 = b[8]; const b9 = b[9]; const b10 = b[10]; const b11 = b[11];
  const b12 = b[12]; const b13 = b[13]; const b14 = b[14]; const b15 = b[15];
  out[0] = a0 * b0 + a4 * b1 + a8 * b2 + a12 * b3;
  out[1] = a1 * b0 + a5 * b1 + a9 * b2 + a13 * b3;
  out[2] = a2 * b0 + a6 * b1 + a10 * b2 + a14 * b3;
  out[3] = a3 * b0 + a7 * b1 + a11 * b2 + a15 * b3;
  out[4] = a0 * b4 + a4 * b5 + a8 * b6 + a12 * b7;
  out[5] = a1 * b4 + a5 * b5 + a9 * b6 + a13 * b7;
  out[6] = a2 * b4 + a6 * b5 + a10 * b6 + a14 * b7;
  out[7] = a3 * b4 + a7 * b5 + a11 * b6 + a15 * b7;
  out[8] = a0 * b8 + a4 * b9 + a8 * b10 + a12 * b11;
  out[9] = a1 * b8 + a5 * b9 + a9 * b10 + a13 * b11;
  out[10] = a2 * b8 + a6 * b9 + a10 * b10 + a14 * b11;
  out[11] = a3 * b8 + a7 * b9 + a11 * b10 + a15 * b11;
  out[12] = a0 * b12 + a4 * b13 + a8 * b14 + a12 * b15;
  out[13] = a1 * b12 + a5 * b13 + a9 * b14 + a13 * b15;
  out[14] = a2 * b12 + a6 * b13 + a10 * b14 + a14 * b15;
  out[15] = a3 * b12 + a7 * b13 + a11 * b14 + a15 * b15;
  return out;
}

function mat4Perspective(out, fovyRad, aspect, near, far) {
  const f = 1 / Math.tan(fovyRad * 0.5);
  const nf = 1 / (near - far);
  out.set([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
  return out;
}

function mat4Translation(out, x, y, z) {
  out.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]);
  return out;
}

function mat4Scaling(out, s) {
  out.set([s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, 0, 0, 0, 1]);
  return out;
}

function mat4RotX(out, a) {
  const c = Math.cos(a);
  const s = Math.sin(a);
  out.set([1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1]);
  return out;
}

function mat4RotY(out, a) {
  const c = Math.cos(a);
  const s = Math.sin(a);
  out.set([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]);
  return out;
}

function mat4RotZ(out, a) {
  const c = Math.cos(a);
  const s = Math.sin(a);
  out.set([c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  return out;
}

function normalizeColor(c, fallback) {
  if (Array.isArray(c)) {
    if (c.length >= 3) {
      const r = num(c[0]);
      const g = num(c[1]);
      const b = num(c[2]);
      if (r !== undefined && g !== undefined && b !== undefined) {
        return [clamp(r, 0, 1.5), clamp(g, 0, 1.5), clamp(b, 0, 1.5)];
      }
    }
    return fallback;
  }
  if (c && typeof c === 'object' && !ArrayBuffer.isView(c)) {
    const r = num(c.r);
    const g = num(c.g);
    const b = num(c.b);
    if (r !== undefined && g !== undefined && b !== undefined) {
      return [clamp(r, 0, 1.5), clamp(g, 0, 1.5), clamp(b, 0, 1.5)];
    }
    return fallback;
  }
  if (ArrayBuffer.isView(c) && c.length >= 3) {
    const r = num(c[0]);
    const g = num(c[1]);
    const b = num(c[2]);
    if (r !== undefined && g !== undefined && b !== undefined) {
      return [clamp(r, 0, 1.5), clamp(g, 0, 1.5), clamp(b, 0, 1.5)];
    }
    return fallback;
  }
  if (typeof c === 'string') {
    const m = /^#?([0-9a-f]{6})$/i.exec(c.trim());
    if (m) {
      const v = parseInt(m[1], 16);
      return [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
    }
  }
  return fallback;
}

function compileShader(gl, type, src, name) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, src);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader) || 'unknown compile error';
    gl.deleteShader(shader);
    throw new Error(`ViewmodelRenderer: shader compile failed (${name}): ${log}`);
  }
  return shader;
}

function linkProgram(gl, vsSrc, fsSrc, name) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc, `${name}.vert`);
  let fs = null;
  let prog = null;
  try {
    fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc, `${name}.frag`);
    prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog) || 'unknown link error';
      throw new Error(`ViewmodelRenderer: program link failed (${name}): ${log}`);
    }
  } finally {
    gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
  }
  return prog;
}

function nowSeconds() {
  if (typeof performance !== 'undefined' && performance.now) return performance.now() / 1000;
  return Date.now() / 1000;
}

const FALLBACK_TINTS = [
  [0.52, 0.55, 0.58],
  [0.58, 0.52, 0.42],
  [0.42, 0.44, 0.47],
  [0.55, 0.48, 0.38],
];

function tintForWeapon(weaponId) {
  const s = String(weaponId || '');
  let h = 0;
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) >>> 0;
  return FALLBACK_TINTS[h % FALLBACK_TINTS.length];
}

function seqFrameCount(s) {
  return s ? (s.numframes ?? s.numFrames ?? 0) : 0;
}

function seqLabel(s) {
  return String((s && (s.name ?? s.label)) || '').toLowerCase();
}

function buildAnimMap(sequences) {
  const map = { idle: -1, shoot: [], reload: -1, draw: -1 };
  if (!Array.isArray(sequences)) return map;
  const usable = (s) => Boolean(s && s.hasInlineAnim && seqFrameCount(s) > 0);

  for (let i = 0; i < sequences.length; i++) {
    const s = sequences[i];
    if (!usable(s)) continue;
    const label = seqLabel(s);
    if (map.idle < 0 && (label === 'idle' || label === 'idle1' || label === 'juan14arg')) {
      map.idle = i;
    } else if (map.idle < 0 && label.startsWith('idle') && !label.includes('unsil')) {
      map.idle = i;
    }
    if (label.startsWith('shoot') && !label.includes('unsil') && !label.includes('empty')) {
      map.shoot.push(i);
    } else if (label === 'slash1' || label === 'slash2' || label === 'stab') {
      map.shoot.push(i);
    }
    if (map.reload < 0 && label === 'reload') {
      map.reload = i;
    }
    if (map.draw < 0 && label === 'draw') {
      map.draw = i;
    }
  }
  if (map.idle < 0) {
    const first = sequences.findIndex(usable);
    if (first >= 0) map.idle = first;
  }
  if (map.reload < 0) {
    const idx = sequences.findIndex((s) => {
      const label = seqLabel(s);
      return usable(s) && label.includes('reload') && !label.includes('unsil');
    });
    if (idx >= 0) map.reload = idx;
  }
  if (map.draw < 0) {
    const idx = sequences.findIndex((s) => {
      const label = seqLabel(s);
      return usable(s) && label.includes('draw') && !label.includes('unsil');
    });
    if (idx >= 0) map.draw = idx;
  }
  return map;
}

function makeIdentityBoneArray() {
  const arr = new Float32Array(MAX_BONES * 16);
  for (let i = 0; i < MAX_BONES; i++) {
    const o = i * 16;
    arr[o] = 1;
    arr[o + 5] = 1;
    arr[o + 10] = 1;
    arr[o + 15] = 1;
  }
  return arr;
}

export class ViewmodelRenderer {
  constructor(gl, options = {}) {
    if (!gl) throw new Error('ViewmodelRenderer: gl context is required');
    this.gl = gl;
    const base = options.basePosition;
    this.basePosition = Array.isArray(base) && base.length >= 3
      ? [num(base[0]) ?? BASE_POSITION[0], num(base[1]) ?? BASE_POSITION[1], num(base[2]) ?? BASE_POSITION[2]]
      : BASE_POSITION.slice();

    this._cache = new Map();
    this._entries = new Map();
    this._uniforms = new Map();
    this._offscreen = null;
    this.depthBits = 0;
    try {
      this.depthBits = gl.getParameter(gl.DEPTH_BITS) || 0;
    } catch (_) {
      this.depthBits = 0;
    }
    this.hasDefaultDepth = this.depthBits > 0;

    this._fireStart = -1e9;
    this._reloadStart = -1e9;
    this._drawStart = -1e9;
    this._shotCount = 0;
    this._activeSeq = -1;
    this._activeSeqStart = -1e9;
    this._activeSeqDuration = 0;
    this._activeSeqFps = 30;
    this._activeSeqWeapon = null;
    this._activeSeqKind = 'idle';
    this._pendingAnim = null;
    this._lastTime = null;
    this._bobPhase = 0;
    this._bobAmp = 0;
    this._swayX = 0;
    this._swayY = 0;
    this._mvp = new Float32Array(16);
    this._modelView = new Float32Array(16);
    this._proj = new Float32Array(16);
    this._tmpB = new Float32Array(16);

    this.program = linkProgram(gl, VERT_SRC, FRAG_SRC, 'viewmodel');
    this._blitProgram = linkProgram(gl, BLIT_VERT_SRC, BLIT_FRAG_SRC, 'viewmodelBlit');
    this._blitLocTex = gl.getUniformLocation(this._blitProgram, 'uTex');

    const saved = this._saveState();
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this._dummyTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this._dummyTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE,
      new Uint8Array([255, 255, 255, 255]));
    this._blitVao = gl.createVertexArray();
    this._blitBuf = gl.createBuffer();
    gl.bindVertexArray(this._blitVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this._blitBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this._restoreState(saved);
    void mat4Identity;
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

  _saveState() {
    const gl = this.gl;
    return {
      program: gl.getParameter(gl.CURRENT_PROGRAM),
      vao: gl.getParameter(gl.VERTEX_ARRAY_BINDING),
      fbo: gl.getParameter(gl.FRAMEBUFFER_BINDING),
      viewport: Array.from(gl.getParameter(gl.VIEWPORT)),
      activeTexture: gl.getParameter(gl.ACTIVE_TEXTURE),
      tex2d: gl.getParameter(gl.TEXTURE_BINDING_2D),
      arrayBuffer: gl.getParameter(gl.ARRAY_BUFFER_BINDING),
      elemBuffer: gl.getParameter(gl.ELEMENT_ARRAY_BUFFER_BINDING),
      depthTest: gl.isEnabled(gl.DEPTH_TEST),
      depthFunc: gl.getParameter(gl.DEPTH_FUNC),
      depthMask: gl.getParameter(gl.DEPTH_WRITEMASK),
      blend: gl.isEnabled(gl.BLEND),
      blendSrc: gl.getParameter(gl.BLEND_SRC_RGB),
      blendDst: gl.getParameter(gl.BLEND_DST_RGB),
      blendEq: gl.getParameter(gl.BLEND_EQUATION_RGB),
      cullFace: gl.isEnabled(gl.CULL_FACE),
      cullMode: gl.getParameter(gl.CULL_FACE_MODE),
      frontFace: gl.getParameter(gl.FRONT_FACE),
      scissorTest: gl.isEnabled(gl.SCISSOR_TEST),
      clearColor: Array.from(gl.getParameter(gl.COLOR_CLEAR_VALUE)),
      colorMask: Array.from(gl.getParameter(gl.COLOR_WRITEMASK)),
    };
  }

  _restoreState(s) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, s.fbo);
    gl.viewport(s.viewport[0], s.viewport[1], s.viewport[2], s.viewport[3]);
    gl.bindVertexArray(s.vao);
    gl.useProgram(s.program);
    gl.activeTexture(s.activeTexture);
    gl.bindTexture(gl.TEXTURE_2D, s.tex2d);
    gl.bindBuffer(gl.ARRAY_BUFFER, s.arrayBuffer);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, s.elemBuffer);
    if (s.depthTest) gl.enable(gl.DEPTH_TEST); else gl.disable(gl.DEPTH_TEST);
    gl.depthFunc(s.depthFunc);
    gl.depthMask(s.depthMask);
    if (s.blend) gl.enable(gl.BLEND); else gl.disable(gl.BLEND);
    gl.blendEquation(s.blendEq);
    gl.blendFunc(s.blendSrc, s.blendDst);
    if (s.cullFace) gl.enable(gl.CULL_FACE); else gl.disable(gl.CULL_FACE);
    gl.cullFace(s.cullMode);
    gl.frontFace(s.frontFace);
    if (s.scissorTest) gl.enable(gl.SCISSOR_TEST); else gl.disable(gl.SCISSOR_TEST);
    gl.colorMask(s.colorMask[0], s.colorMask[1], s.colorMask[2], s.colorMask[3]);
    gl.clearColor(s.clearColor[0], s.clearColor[1], s.clearColor[2], s.clearColor[3]);
  }

  _ensureOffscreen() {
    const gl = this.gl;
    const canvas = gl.canvas;
    const w = Math.max(1, (canvas && canvas.width) || 1);
    const h = Math.max(1, (canvas && canvas.height) || 1);
    const cur = this._offscreen;
    if (cur && cur.width === w && cur.height === h) return cur;
    if (cur) this._disposeOffscreen();

    const saved = this._saveState();
    const fbo = gl.createFramebuffer();
    const tex = gl.createTexture();
    const depth = gl.createRenderbuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
    const complete = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    this._restoreState(saved);
    if (!complete) {
      gl.deleteFramebuffer(fbo);
      gl.deleteTexture(tex);
      gl.deleteRenderbuffer(depth);
      while (gl.getError() !== gl.NO_ERROR) { /* drain probe errors */ }
      return null;
    }
    this._offscreen = { fbo, tex, depth, width: w, height: h };
    return this._offscreen;
  }

  _disposeOffscreen() {
    const gl = this.gl;
    const o = this._offscreen;
    if (!o) return;
    gl.deleteFramebuffer(o.fbo);
    gl.deleteTexture(o.tex);
    gl.deleteRenderbuffer(o.depth);
    this._offscreen = null;
  }

  async loadWeapon(weaponId, url) {
    const id = String(weaponId || 'weapon');
    const cached = this._cache.get(id);
    if (cached) return cached;
    const targetUrl = url || this._defaultUrl(id);
    const promise = this._buildEntry(id, targetUrl);
    this._cache.set(id, promise);
    try {
      const entry = await promise;
      this._entries.set(id, entry);
      return entry;
    } catch (err) {
      this._cache.delete(id);
      throw err;
    }
  }

  _defaultUrl(weaponId) {
    const id = weaponId.toLowerCase();
    const file = id.startsWith('v_') ? id : `v_${id}`;
    return `./asset/models/${file}.mdl`;
  }

  async _buildEntry(weaponId, url) {
    let model = null;
    let isFallback = false;
    try {
      model = await loadGoldSrcMDL(url);
      if (!model || !model.meshes || model.meshes.length === 0) {
        throw new Error('parsed model has no meshes');
      }
    } catch (err) {
      if (typeof console !== 'undefined') {
        console.warn(`[viewmodel] failed to load ${url} (${err && err.message}); using fallback mesh`);
      }
      const fb = createFallbackWeaponMesh(weaponId);
      model = {
        name: `fallback:${weaponId}`,
        bones: [],
        sequences: [],
        textures: [],
        meshes: [fb],
        bounds: fb.bounds,
      };
      isFallback = true;
    }
    return this._uploadEntry(weaponId, model, isFallback);
  }

  _uploadEntry(weaponId, model, isFallback) {
    const gl = this.gl;
    const saved = this._saveState();
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

    const glTextures = [];
    for (const tex of model.textures || []) {
      const glTex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, glTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, tex.width, tex.height, 0,
        gl.RGBA, gl.UNSIGNED_BYTE, tex.data);
      gl.generateMipmap(gl.TEXTURE_2D);
      glTextures.push(glTex);
    }

    const animMap = !isFallback && typeof model.evaluatePose === 'function'
      ? buildAnimMap(model.sequences)
      : { idle: -1, shoot: [], reload: -1, draw: -1 };
    const hasInlineAnim = !isFallback && typeof model.evaluatePose === 'function' && animMap.idle >= 0;

    const draws = [];
    for (const mesh of model.meshes) {
      if (!mesh.indices || mesh.indices.length === 0) continue;
      if (!mesh.positions || mesh.positions.length === 0) continue;
      const useSkin = Boolean(hasInlineAnim && mesh.localPositions && mesh.localNormals && mesh.boneIndices);
      const posData = useSkin ? mesh.localPositions : mesh.positions;
      const normData = useSkin ? mesh.localNormals : mesh.normals;

      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const posBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
      gl.bufferData(gl.ARRAY_BUFFER, posData, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      const normBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
      gl.bufferData(gl.ARRAY_BUFFER, normData, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
      const uvBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, uvBuf);
      gl.bufferData(gl.ARRAY_BUFFER, mesh.uvs, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);
      const buffers = [posBuf, normBuf, uvBuf];
      if (useSkin) {
        const boneBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, boneBuf);
        gl.bufferData(gl.ARRAY_BUFFER, mesh.boneIndices, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(3);
        gl.vertexAttribPointer(3, 1, gl.FLOAT, false, 0, 0);
        buffers.push(boneBuf);
      } else {
        gl.disableVertexAttribArray(3);
        gl.vertexAttrib1f(3, 0);
      }
      const idxBuf = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);
      buffers.push(idxBuf);
      draws.push({
        vao,
        buffers,
        indexCount: mesh.indices.length,
        textureIndex: mesh.textureIndex,
        useSkin,
      });
    }

    this._restoreState(saved);

    let bounds = model.bounds || null;
    if (hasInlineAnim && Array.isArray(model.sequences) && model.sequences[animMap.idle]) {
      const seq = model.sequences[animMap.idle];
      const bmin = seq.bboxmin;
      const bmax = seq.bboxmax;
      if (Array.isArray(bmin) && Array.isArray(bmax)
        && bmin.length >= 3 && bmax.length >= 3) {
        // Sequence bboxes are raw GoldSrc (x, y, z); convert to the shader's
        // posed space (x, z, y), preserving per-axis min/max ordering.
        const a = [bmin[0], bmin[2], bmin[1]];
        const b = [bmax[0], bmax[2], bmax[1]];
        const min = [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.min(a[2], b[2])];
        const max = [Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.max(a[2], b[2])];
        bounds = {
          min,
          max,
          center: [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2],
          size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
        };
      }
    }
    let scale = 1;
    let center = [0, 0, 0];
    if (!isFallback && bounds && bounds.size) {
      const longest = Math.max(bounds.size[0], bounds.size[1], bounds.size[2]);
      if (longest > 1e-6) scale = TARGET_LENGTH / longest;
      center = bounds.center ? bounds.center.slice() : [0, 0, 0];
    }
    return {
      weaponId,
      model,
      isFallback,
      draws,
      textures: glTextures,
      scale,
      center,
      tint: tintForWeapon(weaponId),
      triangleCount: draws.reduce((s, d) => s + d.indexCount / 3, 0),
      animMap,
      hasInlineAnim,
      boneMatrices: hasInlineAnim ? makeIdentityBoneArray() : null,
    };
  }

  getWeapon(weaponId) {
    return this._entries.get(String(weaponId));
  }

  dispose(weaponId) {
    const id = String(weaponId);
    const entry = this._entries.get(id);
    this._cache.delete(id);
    this._entries.delete(id);
    if (!entry) return;
    const gl = this.gl;
    for (const d of entry.draws) {
      gl.deleteVertexArray(d.vao);
      for (const b of d.buffers) gl.deleteBuffer(b);
    }
    for (const t of entry.textures) gl.deleteTexture(t);
  }

  disposeAll() {
    for (const id of [...this._entries.keys()]) this.dispose(id);
    this._disposeOffscreen();
  }

  triggerFire(timeSec) {
    const t = num(timeSec);
    const ts = t !== undefined ? t : nowSeconds();
    this._fireStart = ts;
    this._shotCount++;
    this._pendingAnim = { kind: 'shoot', time: ts, shotIndex: this._shotCount - 1 };
  }

  triggerReload(timeSec) {
    const t = num(timeSec);
    const ts = t !== undefined ? t : nowSeconds();
    this._reloadStart = ts;
    this._pendingAnim = { kind: 'reload', time: ts, shotIndex: 0 };
  }

  triggerDraw(timeSec) {
    const t = num(timeSec);
    const ts = t !== undefined ? t : nowSeconds();
    this._drawStart = ts;
    this._pendingAnim = { kind: 'draw', time: ts, shotIndex: 0 };
  }

  _updatePose(entry, tNow) {
    if (!entry.hasInlineAnim || !entry.boneMatrices) return false;
    const map = entry.animMap;
    const seqs = entry.model.sequences || [];

    if (this._activeSeqWeapon !== entry.weaponId) {
      this._activeSeqWeapon = entry.weaponId;
      this._activeSeq = map.idle;
      this._activeSeqKind = 'idle';
      this._activeSeqStart = tNow;
      this._activeSeqDuration = 0;
      this._activeSeqFps = 0;
    }

    if (this._pendingAnim) {
      const pend = this._pendingAnim;
      this._pendingAnim = null;
      let chosen = -1;
      if (pend.kind === 'shoot' && map.shoot.length > 0) {
        chosen = map.shoot[pend.shotIndex % map.shoot.length];
      } else if (pend.kind === 'reload' && map.reload >= 0) {
        chosen = map.reload;
      } else if (pend.kind === 'draw' && map.draw >= 0) {
        chosen = map.draw;
      }
      if (chosen >= 0 && seqs[chosen]) {
        const s = seqs[chosen];
        const fps = s.fps > 0 ? s.fps : 30;
        const nFrames = seqFrameCount(s);
        this._activeSeq = chosen;
        this._activeSeqKind = pend.kind;
        this._activeSeqStart = pend.time;
        this._activeSeqFps = fps;
        this._activeSeqDuration = nFrames > 1 ? (nFrames - 1) / fps : 0;
      }
    }

    let seqIdx = this._activeSeq;
    let frame = 0;
    if (this._activeSeqKind !== 'idle' && seqIdx >= 0 && seqs[seqIdx]) {
      const age = Math.max(0, tNow - this._activeSeqStart);
      if (this._activeSeqDuration > 0 && age >= this._activeSeqDuration) {
        this._activeSeq = map.idle;
        this._activeSeqKind = 'idle';
        this._activeSeqDuration = 0;
        seqIdx = map.idle;
      } else {
        const nFrames = seqFrameCount(seqs[seqIdx]);
        frame = Math.min(Math.max(0, nFrames - 1), age * this._activeSeqFps);
      }
    }

    if (this._activeSeqKind === 'idle' && seqIdx >= 0 && seqs[seqIdx]) {
      const s = seqs[seqIdx];
      const nFrames = seqFrameCount(s);
      if (s.fps > 0 && nFrames > 1) {
        frame = (Math.max(0, tNow) * s.fps) % nFrames;
      } else {
        frame = 0;
      }
    }

    if (seqIdx < 0) return false;
    entry.model.evaluatePose(seqIdx, frame, entry.boneMatrices);
    return true;
  }

  render(weaponId, state = {}) {
    const gl = this.gl;
    const entry = this._entries.get(String(weaponId));
    if (!entry || entry.draws.length === 0) return false;
    const st = state || {};

    const tOpt = num(st.time);
    const tNow = tOpt !== undefined ? tOpt : nowSeconds();
    let dt = 0;
    if (this._lastTime !== null) dt = clamp(tNow - this._lastTime, 0, 0.1);
    this._lastTime = tNow;

    let moveSpeedRaw = num(st.moveSpeed);
    if (moveSpeedRaw === undefined) moveSpeedRaw = num(st.speed);
    if (moveSpeedRaw === undefined) moveSpeedRaw = 0;
    const moveNorm = clamp(Math.abs(moveSpeedRaw) / 4, 0, 1);
    const bobLerp = dt > 0 ? 1 - Math.exp(-dt * 6) : 0;
    this._bobAmp += (moveNorm - this._bobAmp) * bobLerp;
    this._bobPhase += dt * (3 + Math.abs(moveSpeedRaw) * 1.6);
    const bobX = Math.sin(this._bobPhase) * 0.016 * this._bobAmp;
    const bobY = Math.abs(Math.sin(this._bobPhase * 0.5)) * -0.014 * this._bobAmp
      + Math.sin(tNow * 1.4) * 0.0022;

    let rawDX = num(st.mouseDX);
    if (rawDX === undefined) rawDX = num(st.lookDX);
    if (rawDX === undefined) rawDX = num(st.deltaX);
    if (rawDX === undefined) rawDX = num(st.swayX);
    let rawDY = num(st.mouseDY);
    if (rawDY === undefined) rawDY = num(st.lookDY);
    if (rawDY === undefined) rawDY = num(st.deltaY);
    if (rawDY === undefined) rawDY = num(st.swayY);
    const autoSway = num(st.mouseDX) === undefined && num(st.swayX) !== undefined
      && num(st.swayY) !== undefined;
    const swayScale = autoSway ? 0.05 : 0.012;
    const swayTargetX = rawDX !== undefined ? clamp(-rawDX * swayScale, -0.09, 0.09) : 0;
    const swayTargetY = rawDY !== undefined ? clamp(rawDY * swayScale, -0.07, 0.07) : 0;
    const swayLerp = dt > 0 ? 1 - Math.exp(-dt * 9) : 0;
    this._swayX += (swayTargetX - this._swayX) * swayLerp;
    this._swayY += (swayTargetY - this._swayY) * swayLerp;

    const fireAge = tNow - this._fireStart;
    let recoil = 0;
    let flashProc = 0;
    if (fireAge >= 0 && fireAge < 1) {
      recoil = Math.exp(-fireAge * 9);
      if (fireAge < FIRE_FLASH_DURATION) {
        flashProc = Math.exp(-fireAge * 20) * (1 - fireAge / FIRE_FLASH_DURATION * 0.35);
      }
    }
    let flashState = num(st.flashIntensity);
    if (flashState === undefined) flashState = num(st.muzzleFlash);
    if (flashState === undefined) flashState = 0;
    const flash = Math.max(clamp(Math.abs(flashState), 0, 2), clamp(flashProc, 0, 1));
    const recoilSide = (this._shotCount % 2 === 0 ? 1 : -1) * 0.012 * recoil;

    const skinned = this._updatePose(entry, tNow);
    const useInlineReload = skinned && entry.animMap.reload >= 0;
    const useInlineDraw = skinned && entry.animMap.draw >= 0;

    const reloadAge = tNow - this._reloadStart;
    let reloadDip = 0;
    let reloadRoll = 0;
    let reloadPitch = 0;
    if (!useInlineReload && reloadAge >= 0 && reloadAge < RELOAD_DURATION) {
      const p = reloadAge / RELOAD_DURATION;
      const env = Math.sin(p * Math.PI);
      reloadDip = -0.17 * env;
      reloadPitch = 0.3 * env;
      reloadRoll = 0.4 * Math.sin(p * Math.PI * 2) * env;
    }

    const drawAge = tNow - this._drawStart;
    let drawDrop = 0;
    let drawPitch = 0;
    if (!useInlineDraw && drawAge >= 0 && drawAge < DRAW_DURATION) {
      const p = easeOutCubic(clamp(drawAge / DRAW_DURATION, 0, 1));
      drawDrop = -0.38 * (1 - p);
      drawPitch = -0.55 * (1 - p);
    }

    const mv = this._modelView;
    const posX = this.basePosition[0] + bobX + this._swayX * 0.35;
    const posY = this.basePosition[1] + bobY + this._swayY * 0.3 + reloadDip + drawDrop
      + recoil * 0.018;
    const posZ = this.basePosition[2] + recoil * 0.075;
    const pitch = -0.02 + recoil * 0.055 + reloadPitch + drawPitch - this._swayY * 0.55;
    const yaw = recoilSide - this._swayX * 0.55;
    const roll = reloadRoll + this._swayX * 0.3 + Math.sin(this._bobPhase) * 0.012 * this._bobAmp;
    mat4Translation(mv, posX, posY, posZ);
    mat4RotZ(this._tmpB, roll);
    mat4Multiply(mv, mv, this._tmpB);
    mat4RotY(this._tmpB, yaw);
    mat4Multiply(mv, mv, this._tmpB);
    mat4RotX(this._tmpB, pitch);
    mat4Multiply(mv, mv, this._tmpB);
    mat4Scaling(this._tmpB, entry.scale);
    mat4Multiply(mv, mv, this._tmpB);
    if (entry.hasInlineAnim) {
      // GoldSrc posed idle weapons point along +X (barrel) with +Z up;
      // the skinned shader swaps to (x, z, y), so RotY(+PI/2) sends the
      // barrel down -Z (forward) while preserving screen-right and up.
      // AIM_YAW toes the barrel slightly inward so the muzzle converges
      // toward the crosshair (FPS aim), verified against AK47 bone NDCs.
      mat4RotY(this._tmpB, Math.PI / 2 + AIM_YAW);
      mat4Multiply(mv, mv, this._tmpB);
    }
    mat4Translation(this._tmpB, -entry.center[0], -entry.center[1], -entry.center[2]);
    mat4Multiply(mv, mv, this._tmpB);

    const canvas = gl.canvas;
    const aspectRaw = num(st.aspect);
    const aspect = aspectRaw && aspectRaw > 0 ? aspectRaw
      : (canvas && canvas.width && canvas.height ? canvas.width / canvas.height : 16 / 9);
    const fovRaw = num(st.fov);
    const fov = fovRaw && fovRaw > 0 ? fovRaw : VIEW_FOV;
    mat4Perspective(this._proj, fov * DEG, aspect, VIEW_NEAR, VIEW_FAR);
    mat4Multiply(this._mvp, this._proj, mv);

    const ambient = normalizeColor(st.ambientColor, [0.55, 0.5, 0.44]);
    const flashColor = normalizeColor(st.flashColor, [1.0, 0.52, 0.14]);
    const exposureRaw = num(st.exposure);
    const exposure = exposureRaw !== undefined && exposureRaw > 0 ? exposureRaw : 1;

    const offscreen = this.hasDefaultDepth ? null : this._ensureOffscreen();
    const saved = this._saveState();
    try {
      this._drawWeapon(entry, offscreen, ambient, flashColor, flash, exposure);
      if (offscreen) this._blitOffscreen(offscreen);
    } finally {
      this._restoreState(saved);
    }
    return true;
  }

  _drawWeapon(entry, offscreen, ambient, flashColor, flash, exposure) {
    const gl = this.gl;
    const prog = this.program;
    if (offscreen) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, offscreen.fbo);
      gl.viewport(0, 0, offscreen.width, offscreen.height);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    } else {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, gl.canvas.width || 1, gl.canvas.height || 1);
      gl.clear(gl.DEPTH_BUFFER_BIT);
    }
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.SCISSOR_TEST);

    gl.useProgram(prog);
    gl.uniformMatrix4fv(this._loc(prog, 'uMVP'), false, this._mvp);
    gl.uniformMatrix4fv(this._loc(prog, 'uModelView'), false, this._modelView);
    gl.uniform3f(this._loc(prog, 'uAmbientColor'), ambient[0], ambient[1], ambient[2]);
    gl.uniform3f(this._loc(prog, 'uFlashColor'), flashColor[0], flashColor[1], flashColor[2]);
    gl.uniform1f(this._loc(prog, 'uFlashIntensity'), flash);
    gl.uniform1f(this._loc(prog, 'uExposure'), exposure);
    gl.uniform1i(this._loc(prog, 'uTexture'), 0);
    if (entry.hasInlineAnim && entry.boneMatrices) {
      gl.uniformMatrix4fv(this._loc(prog, 'uBones[0]'), false, entry.boneMatrices);
    }

    gl.activeTexture(gl.TEXTURE0);
    for (const draw of entry.draws) {
      const useTex = draw.textureIndex >= 0 && draw.textureIndex < entry.textures.length;
      gl.bindTexture(gl.TEXTURE_2D, useTex ? entry.textures[draw.textureIndex] : this._dummyTex);
      gl.uniform1f(this._loc(prog, 'uUseTexture'), useTex ? 1 : 0);
      gl.uniform1f(this._loc(prog, 'uUseSkinning'), draw.useSkin ? 1 : 0);
      const tint = useTex ? [1, 1, 1] : entry.tint;
      gl.uniform3f(this._loc(prog, 'uTint'), tint[0], tint[1], tint[2]);
      gl.bindVertexArray(draw.vao);
      gl.drawElements(gl.TRIANGLES, draw.indexCount, gl.UNSIGNED_INT, 0);
    }
    gl.bindVertexArray(null);
  }

  _blitOffscreen(offscreen) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, gl.canvas.width || offscreen.width, gl.canvas.height || offscreen.height);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this._blitProgram);
    gl.uniform1i(this._blitLocTex, 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, offscreen.tex);
    gl.bindVertexArray(this._blitVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
  }
}

export default ViewmodelRenderer;
