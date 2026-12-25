// tools/reference-gi.mjs
// Phase-0 deterministic CPU reference lighting estimator.
//
// PURPOSE AND LIMITS (read before comparing numbers against the GPU)
// ------------------------------------------------------------------
// This is a *reference approximation*, not a path-tracer ground truth. It
// exists so that angular-integral conventions, direct-term units and cache
// units can be compared against a slow, seeded, CPU-side estimator whose
// every constant is copied from the shaders.
//
// Radiance model (first-bounce only, explicit next-event estimation):
//   miss (ray leaves the grid / exceeds max distance) -> procedural sky
//        gradient from shaders/pathtrace.frag skyColor(dir, false), i.e. the
//        sun DISK is excluded. The disk is excluded on purpose: the shader
//        adds sun light with NEE at the receiving surface, so counting the
//        disk here would double-count it. cache_update.frag excludes it too.
//   emissive hit (material 6 / 7) -> shader matEmission(), unclamped.
//   diffuse hit -> shader PALETTE albedo * (direct sun E/pi at the hit
//        + dynamic point light E/pi at the hit), each with one CPU shadow
//        ray via VoxelWorld.raycast.
//   NO recursive GI. Rays that hit a surface terminate there. Multi-bounce
//   energy is therefore missing by construction.
//
// Simplifications, all deliberate and all flagged in the JSON output:
//   - Metal (id 5) is treated with the same albedo * direct approximation as
//     a diffuse surface. The shader mirrors gold; this reference does not.
//   - Voxel AO (computeVoxelAO) is not applied.
//   - Primary-hit textures (applyPrimaryTexture) are not applied; albedo is
//     the flat palette entry, which is what the world cache bake uses.
//   - The sky is evaluated at the ray direction only, with no distance or
//     world-extent term; rays that run past --max-distance are treated as
//     misses and receive sky.
//   - The shader's emissive clamp on diffuse bounces (min(em, 7.0)) is NOT
//     applied, so emissive radiance here is the raw palette emission.
//   - The sun shadow ray is a single deterministic ray along uSunDir (no
//     jittered SUN_ANGLE disk), so penumbrae do not appear.
//   - The probe estimator in cache_update.frag weights sky by 0.55, emissive
//     by 0.85 and adds 0.45 * albedo * cached feedback. This reference
//     computes the plain uniform-sphere average of the same radiance model
//     with those weights set to 1 and no feedback. It does NOT reproduce the
//     shader's empirical mixed estimator.
//
// Estimator conventions (both are exact Monte Carlo estimators of the
// stated integrals, pdf-correct):
//   isotropicMeanRGB            = (1/4pi) * integral over the sphere of L(w) dw
//                               = mean of L(w_i) for uniform-sphere samples
//                                 (pdf = 1/4pi, so f/pdf = L).
//   cosineWeightedEOverPiRGB    = (1/pi) * integral over the hemisphere of
//                                 L(w) * cos(theta) dw
//                               = mean of L(w_i) for cosine-weighted samples
//                                 (pdf = cos(theta)/pi, so f/pdf = L).
// Both are reported per RGB channel with a standard error from the per-sample
// variance.
//
// Usage:
//   node tools/reference-gi.mjs [--scene all|cornell|window|emissive|thinwall|dynlight]
//                               [--samples N] [--seed N] [--output path]
//                               [--max-distance N] [--pretty]
// Prints JSON to stdout unless --output is given (file is written only when
// requested, parent directories are created).

import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  VoxelWorld,
  REFERENCE_SCENE_NAMES,
  REFERENCE_SCENE_CONFIGS,
} from '../src/world.js';

export const SCHEMA_VERSION = 'pseudo-pt-3d.reference-gi/1';

// ---------------------------------------------------------------------------
// Shader-copied constants. Sources noted per block; keep in sync manually.
// ---------------------------------------------------------------------------

// shaders/pathtrace.frag PALETTE[9] (identical in shaders/cache_update.frag).
export const SHADER_PALETTE = [
  [0.50, 0.50, 0.50], // 0 air fallback
  [0.56, 0.58, 0.61], // 1 stone
  [0.68, 0.22, 0.14], // 2 red brick
  [0.18, 0.50, 0.16], // 3 green moss
  [0.14, 0.36, 0.72], // 4 blue tile
  [0.95, 0.74, 0.30], // 5 gold metal
  [1.00, 0.62, 0.26], // 6 warm crystal
  [0.26, 0.84, 1.00], // 7 cyan crystal
  [0.86, 0.85, 0.82], // 8 white plaster
];

// shaders/pathtrace.frag matEmission() / cache_update.frag matEmission().
export const SHADER_EMISSION = [
  [0, 0, 0],
  [0, 0, 0],
  [0, 0, 0],
  [0, 0, 0],
  [0, 0, 0],
  [0, 0, 0],
  [1.00, 0.58, 0.22].map((v) => v * 6.0), // 6 warm crystal
  [0.22, 0.80, 1.00].map((v) => v * 5.5), // 7 cyan crystal
  [0, 0, 0],
];

export const EMISSIVE_IDS = [6, 7];
export const METAL_ID = 5;

// shaders/pathtrace.frag evalDirectLight(): sun colour multiplied by
// uSunIntensity * INV_PI * ndl.
const SUN_COLOR = [1.0, 0.94, 0.82];
// src/engine.js DYNAMIC_LIGHT_COLOR.
const DYNAMIC_LIGHT_COLOR = [8.0, 5.2, 3.0];
// shaders/pathtrace.frag evalDirectLight(): atten = 1 / (0.5 + d2 * 0.12),
// gated when atten * dndl <= 0.004.
const DYNAMIC_LIGHT_ATTEN_BIAS = 0.5;
const DYNAMIC_LIGHT_ATTEN_K = 0.12;
const DYNAMIC_LIGHT_GATE = 0.004;

// shaders/pathtrace.frag skyColor(): sky gradient constants.
const SKY_ZENITH = [0.07, 0.19, 0.50];
const SKY_HORIZON = [0.58, 0.72, 0.90];
const SKY_GROUND = [0.075, 0.075, 0.095];
const SKY_GLOW_WIDE = [1.0, 0.58, 0.28];
const SKY_GLOW_WIDE_GAIN = 0.22;
const SKY_GLOW_INNER = [1.0, 0.78, 0.48];
const SKY_GLOW_INNER_GAIN = 0.45;
const SKY_GAIN = 1.1;

const PI = 3.141592653589793;
const INV_PI = 0.3183098861837907;

export const DEFAULT_SAMPLES = 2048;
export const DEFAULT_SEED = 1;
export const DEFAULT_MAX_DISTANCE = 80;
export const MIN_SAMPLES = 1;
export const MAX_SAMPLES = 1_000_000;

export const ESTIMATOR_DESCRIPTION =
  'Deterministic CPU first-bounce reference estimator (direct sun + dynamic ' +
  'point light NEE, emissive hits, procedural sky misses). Not a path-tracer ' +
  'ground truth: no recursive GI, no voxel AO, no primary textures, metal ' +
  'shaded as diffuse, sun disk excluded from sky.';

// ---------------------------------------------------------------------------
// Small vector helpers (plain arrays, allocation-light).
// ---------------------------------------------------------------------------

export function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function normalize3(v) {
  const l = Math.hypot(v[0], v[1], v[2]);
  if (!(l > 1e-12)) return [0, 0, 0];
  return [v[0] / l, v[1] / l, v[2] / l];
}

export function add3(a, b) {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function sub3(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function scale3(a, s) {
  return [a[0] * s, a[1] * s, a[2] * s];
}

// ---------------------------------------------------------------------------
// Seeded PRNG. 32-bit mulberry32: deterministic, fast, no Math.random.
// ---------------------------------------------------------------------------

export function createPrng(seed) {
  let a = (Number(seed) >>> 0) || 0x9e3779b9;
  return function next() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Hash a (seed, scene, sample, stream) tuple into a sub-seed so every point
// and both estimators get an independent, reproducible stream. Order of
// evaluation therefore does not affect results.
export function deriveSeed(seed, sceneIndex, sampleIndex, streamIndex) {
  let h = (Number(seed) >>> 0) ^ 0x811c9dc5;
  const mix = (v) => {
    h = Math.imul(h ^ (v >>> 0), 0x01000193) >>> 0;
    h = (h ^ (h >>> 13)) >>> 0;
    h = Math.imul(h, 0x5bd1e995) >>> 0;
    h = (h ^ (h >>> 15)) >>> 0;
  };
  mix(0x1234abcd);
  mix(sceneIndex);
  mix(sampleIndex);
  mix(streamIndex);
  return h >>> 0;
}

// ---------------------------------------------------------------------------
// Direction sampling.
// ---------------------------------------------------------------------------

// Uniform sphere, pdf = 1 / (4 pi).
export function sampleUniformSphere(u1, u2) {
  const z = u1 * 2 - 1;
  const phi = 2 * PI * u2;
  const r = Math.sqrt(Math.max(0, 1 - z * z));
  return [r * Math.cos(phi), z, r * Math.sin(phi)];
}

// Cosine-weighted hemisphere around n, pdf = cos(theta) / pi.
export function sampleCosineHemisphere(u1, u2, n) {
  const r = Math.sqrt(Math.min(Math.max(u1, 0), 1));
  const phi = 2 * PI * u2;
  const x = r * Math.cos(phi);
  const y = r * Math.sin(phi);
  const z = Math.sqrt(Math.max(0, 1 - u1));
  const t = tangentFor(n);
  const b = cross3(n, t);
  return normalize3([
    t[0] * x + b[0] * y + n[0] * z,
    t[1] * x + b[1] * y + n[1] * z,
    t[2] * x + b[2] * y + n[2] * z,
  ]);
}

export function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

// Stable orthonormal tangent (Frisvad / Duff-style branch on sign of z).
export function tangentFor(n) {
  const nz = n[2] >= 0 ? 1 : -1;
  const a = -1 / (nz + n[2]);
  const bb = n[0] * n[1] * a;
  return normalize3([1 + nz * n[0] * n[0] * a, nz * bb, -nz * n[0]]);
}

// ---------------------------------------------------------------------------
// Scene-independent lighting setup, mirroring src/engine.js.
// ---------------------------------------------------------------------------

// engine.js: sun dir from elevation/azimuth (radians), normalized.
export function sunDirectionFromAngles(elevationRad, azimuthRad) {
  const ce = Math.cos(elevationRad);
  return normalize3([
    Math.cos(azimuthRad) * ce,
    Math.sin(elevationRad),
    Math.sin(azimuthRad) * ce,
  ]);
}

// engine.js render(): orbiting point light. time = 0 here.
export function dynamicLightPosition(timeSec = 0) {
  return [
    32 + Math.cos(timeSec * 0.7) * 14,
    15 + Math.sin(timeSec * 1.3) * 3,
    32 + Math.sin(timeSec * 0.7) * 14,
  ];
}

export function degToRad(d) {
  return (Number(d) * PI) / 180;
}

// Resolve the lighting state for one scene config.
export function resolveLighting(renderer = {}) {
  const sunElevationDeg = Number.isFinite(renderer.sunElevationDeg) ? renderer.sunElevationDeg : 45;
  const sunAzimuthDeg = Number.isFinite(renderer.sunAzimuthDeg) ? renderer.sunAzimuthDeg : 35;
  const sunIntensity = Number.isFinite(renderer.sunIntensity) ? renderer.sunIntensity : 0;
  const sunDir = sunDirectionFromAngles(degToRad(sunElevationDeg), degToRad(sunAzimuthDeg));
  const dynamicEnabled = !!renderer.dynamicOrbitingLight;
  const lightPos = dynamicLightPosition(0);
  const lightColor = dynamicEnabled ? DYNAMIC_LIGHT_COLOR.slice() : [0, 0, 0];
  return {
    sunDir,
    sunIntensity,
    sunEnabled: sunIntensity > 0,
    dynamicEnabled,
    lightPos,
    lightColor,
    time: 0,
  };
}

// ---------------------------------------------------------------------------
// Radiance model.
// ---------------------------------------------------------------------------

// shaders/pathtrace.frag skyColor(dir, false) / cache_update.frag skyGradient.
export function skyGradient(dir, sunDir) {
  const d = normalize3(dir);
  const y = d[1];
  const yc = Math.min(1, Math.max(0, y));
  const mixT = Math.pow(yc, 0.55);
  const edge = smoothstep(-0.10, 0.04, y);
  const sd = Math.max(dot3(d, normalize3(sunDir)), 0);
  const wide = Math.pow(sd, 6) * SKY_GLOW_WIDE_GAIN;
  const inner = Math.pow(sd, 48) * SKY_GLOW_INNER_GAIN;
  const out = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    const sky = SKY_HORIZON[i] + (SKY_ZENITH[i] - SKY_HORIZON[i]) * mixT;
    let col = SKY_GROUND[i] + (sky - SKY_GROUND[i]) * edge;
    col += SKY_GLOW_WIDE[i] * wide;
    col += SKY_GLOW_INNER[i] * inner;
    out[i] = col * SKY_GAIN;
  }
  return out;
}

export function smoothstep(e0, e1, x) {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

export function matAlbedo(id) {
  const i = Math.min(Math.max(id | 0, 0), SHADER_PALETTE.length - 1);
  return SHADER_PALETTE[i];
}

export function matEmission(id) {
  const i = Math.min(Math.max(id | 0, 0), SHADER_EMISSION.length - 1);
  return SHADER_EMISSION[i];
}

export function isEmissive(id) {
  return id === 6 || id === 7;
}

// Direct E/pi at a surface point: sun NEE + optional point light NEE.
// Mirrors shaders/pathtrace.frag evalDirectLight() minus sun jitter.
export function directLightAt(world, point, normal, lighting, eps, maxDistance) {
  const out = [0, 0, 0];
  const origin = add3(point, scale3(normal, eps));

  if (lighting.sunEnabled) {
    const ndl = dot3(normal, lighting.sunDir);
    if (ndl > 0) {
      const occ = world.raycast(origin, lighting.sunDir, maxDistance);
      if (!occ.hit) {
        const k = lighting.sunIntensity * INV_PI * ndl;
        out[0] += SUN_COLOR[0] * k;
        out[1] += SUN_COLOR[1] * k;
        out[2] += SUN_COLOR[2] * k;
      }
    }
  }

  if (lighting.dynamicEnabled && Math.hypot(...lighting.lightColor) > 0.001) {
    const toLight = sub3(lighting.lightPos, point);
    const d2 = dot3(toLight, toLight);
    const dist = Math.sqrt(d2);
    if (dist > 1e-4) {
      const dl = scale3(toLight, 1 / dist);
      const dndl = dot3(normal, dl);
      if (dndl > 0) {
        const atten = 1 / (DYNAMIC_LIGHT_ATTEN_BIAS + d2 * DYNAMIC_LIGHT_ATTEN_K);
        if (atten * dndl > DYNAMIC_LIGHT_GATE) {
          const maxDist = dist - eps * 2;
          if (maxDist > 0) {
            const occ = world.raycast(origin, dl, maxDist);
            if (!occ.hit) {
              const k = atten * INV_PI * dndl;
              out[0] += lighting.lightColor[0] * k;
              out[1] += lighting.lightColor[1] * k;
              out[2] += lighting.lightColor[2] * k;
            }
          }
        }
      }
    }
  }

  return out;
}

/**
 * Outgoing radiance seen along one ray, first bounce only.
 * Returns { rgb, kind, material, dist, normal } where kind is one of
 * 'miss' | 'emissive' | 'diffuse' | 'metal-as-diffuse' | 'inside'.
 */
export function traceRadiance(world, origin, dir, lighting, opts) {
  const { maxDistance, eps } = opts;
  const hit = world.raycast(origin, dir, maxDistance);

  if (!hit.hit) {
    return { rgb: skyGradient(dir, lighting.sunDir), kind: 'miss', material: 0, dist: maxDistance, normal: null };
  }

  const voxel = hit.voxel;
  const mat = world.get(voxel[0], voxel[1], voxel[2]);
  const n = hit.normal;
  const nl = Math.hypot(n[0], n[1], n[2]);

  if (nl < 0.5) {
    // Ray started inside a solid voxel (dist 0, zero normal). The shader
    // falls back to normal = -rd; report it and shade with no direct term.
    return { rgb: [0, 0, 0], kind: 'inside', material: mat, dist: hit.dist, normal: n };
  }

  const hp = add3(origin, scale3(dir, hit.dist));
  const nn = [n[0] / nl, n[1] / nl, n[2] / nl];

  if (isEmissive(mat)) {
    const em = matEmission(mat);
    return { rgb: [em[0], em[1], em[2]], kind: 'emissive', material: mat, dist: hit.dist, normal: nn };
  }

  const albedo = matAlbedo(mat);
  const direct = directLightAt(world, hp, nn, lighting, eps, maxDistance);
  const rgb = [albedo[0] * direct[0], albedo[1] * direct[1], albedo[2] * direct[2]];
  return {
    rgb,
    kind: mat === METAL_ID ? 'metal-as-diffuse' : 'diffuse',
    material: mat,
    dist: hit.dist,
    normal: nn,
  };
}

// ---------------------------------------------------------------------------
// Estimators.
// ---------------------------------------------------------------------------

function newStats() {
  return {
    sum: [0, 0, 0],
    sumSq: [0, 0, 0],
    kinds: { miss: 0, emissive: 0, diffuse: 0, 'metal-as-diffuse': 0, inside: 0 },
    materialHits: {},
  };
}

function accumulate(stats, rgb, kind, material) {
  for (let i = 0; i < 3; i++) {
    stats.sum[i] += rgb[i];
    stats.sumSq[i] += rgb[i] * rgb[i];
  }
  stats.kinds[kind] = (stats.kinds[kind] || 0) + 1;
  if (kind !== 'miss') {
    stats.materialHits[material] = (stats.materialHits[material] || 0) + 1;
  }
}

function finalize(stats, count) {
  const mean = [0, 0, 0];
  const stderr = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    mean[i] = stats.sum[i] / count;
    const meanSquare = mean[i] * mean[i];
    const secondMoment = stats.sumSq[i] / count;
    const rawVariance = secondMoment - meanSquare;
    // Suppress only variance at floating-point round-off scale. Constant
    // radiance samples should report zero uncertainty instead of a spurious
    // ~1e-8 standard error from subtracting nearly equal moments.
    const roundoff = Number.EPSILON * Math.max(Math.abs(secondMoment), meanSquare) * 16;
    const variance = rawVariance <= roundoff ? 0 : Math.max(0, rawVariance);
    stderr[i] = count > 1 ? Math.sqrt(variance / count) : 0;
  }
  return { mean, stderr };
}

/**
 * Estimate both angular integrals at one sample point.
 * Returns plain serializable data.
 */
export function estimatePoint(world, point, lighting, opts) {
  const { seed, sceneIndex, sampleIndex } = opts;
  const samples = assertSamples(opts.samples);
  const maxDistance = assertMaxDistance(opts.maxDistance);
  const eps = opts.eps;
  const pos = point.position;
  const n = normalize3(point.normal);

  const iso = newStats();
  const cos = newStats();

  const rngIso = createPrng(deriveSeed(seed, sceneIndex, sampleIndex, 0));
  const rngCos = createPrng(deriveSeed(seed, sceneIndex, sampleIndex, 1));

  for (let i = 0; i < samples; i++) {
    const dIso = sampleUniformSphere(rngIso(), rngIso());
    const rIso = traceRadiance(world, pos, dIso, lighting, { maxDistance, eps });
    accumulate(iso, rIso.rgb, rIso.kind, rIso.material);

    const dCos = sampleCosineHemisphere(rngCos(), rngCos(), n);
    const rCos = traceRadiance(world, pos, dCos, lighting, { maxDistance, eps });
    accumulate(cos, rCos.rgb, rCos.kind, rCos.material);
  }

  const isoOut = finalize(iso, samples);
  const cosOut = finalize(cos, samples);

  return {
    name: point.name,
    position: [pos[0], pos[1], pos[2]],
    normal: [n[0], n[1], n[2]],
    isotropicMeanRGB: isoOut.mean,
    isotropicStandardErrorRGB: isoOut.stderr,
    cosineWeightedEOverPiRGB: cosOut.mean,
    cosineWeightedStandardErrorRGB: cosOut.stderr,
    isotropicDirections: {
      total: samples,
      kinds: iso.kinds,
      hits: samples - iso.kinds.miss,
      misses: iso.kinds.miss,
      materialHits: iso.materialHits,
    },
    cosineDirections: {
      total: samples,
      kinds: cos.kinds,
      hits: samples - cos.kinds.miss,
      misses: cos.kinds.miss,
      materialHits: cos.materialHits,
    },
  };
}

function assertSamples(samples) {
  if (!Number.isInteger(samples) || samples < MIN_SAMPLES || samples > MAX_SAMPLES) {
    throw new RangeError(`samples must be an integer in [${MIN_SAMPLES}, ${MAX_SAMPLES}], got ${JSON.stringify(samples)}`);
  }
  return samples;
}

function assertMaxDistance(maxDistance) {
  if (!Number.isFinite(maxDistance) || maxDistance <= 0) {
    throw new RangeError(`maxDistance must be a positive number, got ${JSON.stringify(maxDistance)}`);
  }
  return maxDistance;
}

/**
 * Run the reference estimator for one scene.
 */
export function estimateScene(name, opts = {}) {
  const samples = assertSamples(opts.samples ?? DEFAULT_SAMPLES);
  const seed = opts.seed ?? DEFAULT_SEED;
  const maxDistance = assertMaxDistance(opts.maxDistance ?? DEFAULT_MAX_DISTANCE);
  const sceneIndex = REFERENCE_SCENE_NAMES.indexOf(name);
  if (sceneIndex < 0) {
    throw new RangeError(`Unknown reference scene "${String(name)}". Expected one of: ${REFERENCE_SCENE_NAMES.join(', ')}`);
  }

  const world = new VoxelWorld();
  const config = world.generateReferenceScene(name) || REFERENCE_SCENE_CONFIGS[name];
  const lighting = resolveLighting(config.renderer);
  const eps = 0.0005 * Math.max(4, world.size);

  const points = [];
  const sceneSamples = Array.isArray(config.samples) ? config.samples : [];
  for (let i = 0; i < sceneSamples.length; i++) {
    const sp = sceneSamples[i];
    if (!sp || !Array.isArray(sp.position) || !Array.isArray(sp.normal)) continue;
    points.push(estimatePoint(world, sp, lighting, {
      samples,
      seed,
      sceneIndex,
      sampleIndex: i,
      maxDistance,
      eps,
    }));
  }

  return {
    name,
    description: config.description ?? null,
    camera: config.camera ?? null,
    renderer: config.renderer ?? null,
    lighting: {
      sunDir: lighting.sunDir,
      sunIntensity: lighting.sunIntensity,
      sunEnabled: lighting.sunEnabled,
      dynamicEnabled: lighting.dynamicEnabled,
      lightPos: lighting.lightPos,
      lightColor: lighting.lightColor,
      time: lighting.time,
    },
    gridSize: world.size,
    eps,
    samplePoints: points,
  };
}

/**
 * Full report for a list of scenes.
 */
export function buildReport(opts = {}) {
  const sceneArg = opts.scene ?? 'all';
  const names = sceneArg === 'all'
    ? REFERENCE_SCENE_NAMES.slice()
    : [sceneArg];
  for (const n of names) {
    if (!REFERENCE_SCENE_NAMES.includes(n)) {
      throw new RangeError(`Unknown scene "${String(n)}". Expected "all" or one of: ${REFERENCE_SCENE_NAMES.join(', ')}`);
    }
  }

  const samples = assertSamples(opts.samples ?? DEFAULT_SAMPLES);
  const seed = opts.seed ?? DEFAULT_SEED;
  const maxDistance = assertMaxDistance(opts.maxDistance ?? DEFAULT_MAX_DISTANCE);

  const scenes = names.map((n) => estimateScene(n, { samples, seed, maxDistance }));

  return {
    schemaVersion: SCHEMA_VERSION,
    estimator: ESTIMATOR_DESCRIPTION,
    estimatorId: 'cpu-first-bounce-reference',
    seed,
    samplesPerPoint: samples,
    maxDistance,
    deterministic: true,
    metadata: {
      generator: 'tools/reference-gi.mjs',
      prng: 'mulberry32',
      seedDerivation: 'fnv-style mix of (seed, sceneIndex, sampleIndex, streamIndex)',
      angularWeighting: {
        isotropic: 'uniform sphere, pdf 1/(4 pi), estimate = mean(L)',
        cosine: 'cosine hemisphere about the supplied normal, pdf cos/pi, estimate = mean(L) = E/pi',
      },
      radianceModel: {
        miss: 'skyGradient(dir) with sun disk excluded (shader skyColor(dir, false))',
        emissive: 'shader matEmission(), unclamped',
        diffuse: 'shader PALETTE albedo * (sun E/pi + point light E/pi), each with one CPU shadow ray',
        recursiveGI: 'none (first bounce only)',
      },
      constants: {
        palette: SHADER_PALETTE,
        emission: SHADER_EMISSION,
        sunColor: SUN_COLOR,
        dynamicLightColor: DYNAMIC_LIGHT_COLOR,
        dynamicLightAttenuation: `1 / (${DYNAMIC_LIGHT_ATTEN_BIAS} + d2 * ${DYNAMIC_LIGHT_ATTEN_K})`,
        dynamicLightGate: DYNAMIC_LIGHT_GATE,
        skyZenith: SKY_ZENITH,
        skyHorizon: SKY_HORIZON,
        skyGround: SKY_GROUND,
        skyGain: SKY_GAIN,
      },
      simplifications: [
        'No recursive GI: rays terminate at the first surface hit.',
        'Metal id 5 shaded with the diffuse albedo * direct approximation instead of mirroring.',
        'Voxel ambient occlusion (computeVoxelAO) not applied.',
        'Primary-hit textures (applyPrimaryTexture) not applied; flat palette albedo.',
        'Sun disk excluded from sky radiance to avoid double counting NEE.',
        'Single deterministic sun shadow ray (no SUN_ANGLE jitter, no penumbra).',
        'Emissive radiance not clamped by the diffuse-bounce min(em, 7.0).',
        'Rays beyond --max-distance are treated as sky misses.',
        'Does not reproduce cache_update.frag empirical weights (0.55 sky / 0.85 emissive / 0.45 feedback).',
      ],
      dateIndependent: true,
    },
    scenes,
  };
}

// ---------------------------------------------------------------------------
// CLI.
// ---------------------------------------------------------------------------

export function parseArgs(argv) {
  const out = {
    scene: 'all',
    samples: DEFAULT_SAMPLES,
    seed: DEFAULT_SEED,
    output: null,
    maxDistance: DEFAULT_MAX_DISTANCE,
    pretty: false,
    help: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const take = (name) => {
      const eq = arg.indexOf('=');
      if (eq > 0 && arg.startsWith(`${name}=`)) return arg.slice(eq + 1);
      if (arg !== name) return null;
      const v = argv[i + 1];
      if (v === undefined) throw new Error(`Missing value for ${name}`);
      i += 1;
      return v;
    };

    if (arg === '--help' || arg === '-h') { out.help = true; continue; }
    if (arg === '--pretty') { out.pretty = true; continue; }

    if (arg === '--scene' || arg.startsWith('--scene=')) {
      out.scene = String(take('--scene'));
      continue;
    }
    if (arg === '--output' || arg.startsWith('--output=')) {
      out.output = String(take('--output'));
      continue;
    }
    if (arg === '--samples' || arg.startsWith('--samples=')) {
      const v = Number(take('--samples'));
      if (!Number.isInteger(v) || v < MIN_SAMPLES || v > MAX_SAMPLES) {
        throw new Error(`--samples must be an integer in [${MIN_SAMPLES}, ${MAX_SAMPLES}], got "${argv[i]}"`);
      }
      out.samples = v;
      continue;
    }
    if (arg === '--seed' || arg.startsWith('--seed=')) {
      const v = Number(take('--seed'));
      if (!Number.isFinite(v) || !Number.isInteger(v)) {
        throw new Error(`--seed must be an integer, got "${argv[i]}"`);
      }
      out.seed = v;
      continue;
    }
    if (arg === '--max-distance' || arg.startsWith('--max-distance=')) {
      const v = Number(take('--max-distance'));
      if (!Number.isFinite(v) || v <= 0) {
        throw new Error(`--max-distance must be a positive number, got "${argv[i]}"`);
      }
      out.maxDistance = v;
      continue;
    }
    throw new Error(`Unknown argument "${arg}"`);
  }

  return out;
}

const USAGE = `Usage: node tools/reference-gi.mjs [options]

  --scene <all|cornell|window|emissive|thinwall|dynlight>  (default all)
  --samples <N>        rays per point per estimator (default ${DEFAULT_SAMPLES}, min ${MIN_SAMPLES})
  --seed <N>           PRNG seed (default ${DEFAULT_SEED})
  --output <path>      write JSON here instead of stdout (parent dirs created)
  --max-distance <N>   ray max distance in voxels (default ${DEFAULT_MAX_DISTANCE})
  --pretty             indent JSON output
  --help               show this message

Output is a deterministic first-bounce CPU reference approximation, not a
path-tracer ground truth.`;

export async function main(argv = process.argv.slice(2)) {
  let args;
  try {
    args = parseArgs(argv);
  } catch (err) {
    process.stderr.write(`reference-gi: ${err.message}\n\n${USAGE}\n`);
    return 2;
  }

  if (args.help) {
    process.stdout.write(`${USAGE}\n`);
    return 0;
  }

  let report;
  try {
    report = buildReport({
      scene: args.scene,
      samples: args.samples,
      seed: args.seed,
      maxDistance: args.maxDistance,
    });
  } catch (err) {
    process.stderr.write(`reference-gi: ${err.message}\n`);
    return 2;
  }

  const json = args.pretty ? JSON.stringify(report, null, 2) : JSON.stringify(report);

  if (args.output) {
    const abs = path.resolve(args.output);
    await mkdir(path.dirname(abs), { recursive: true });
    await writeFile(abs, `${json}\n`, 'utf8');
    process.stdout.write(`reference-gi: wrote ${abs}\n`);
  } else {
    process.stdout.write(`${json}\n`);
  }
  return 0;
}

const isDirectRun = (() => {
  try {
    return process.argv[1] && path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));
  } catch (_) {
    return false;
  }
})();

if (isDirectRun) {
  main().then((code) => {
    process.exitCode = code;
  }).catch((err) => {
    process.stderr.write(`reference-gi: ${err && err.stack ? err.stack : err}\n`);
    process.exitCode = 1;
  });
}
