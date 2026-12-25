// tools/test-reference-gi.mjs
// CPU-only tests for tools/reference-gi.mjs. Uses node:assert. No third-party deps.

import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { VoxelWorld } from '../src/world.js';
import {
  SCHEMA_VERSION,
  SHADER_PALETTE,
  SHADER_EMISSION,
  createPrng,
  deriveSeed,
  sampleUniformSphere,
  sampleCosineHemisphere,
  normalize3,
  dot3,
  skyGradient,
  matAlbedo,
  matEmission,
  isEmissive,
  sunDirectionFromAngles,
  dynamicLightPosition,
  resolveLighting,
  traceRadiance,
  directLightAt,
  estimatePoint,
  estimateScene,
  buildReport,
  parseArgs,
  smoothstep,
} from './reference-gi.mjs';

const TOOL = fileURLToPath(new URL('./reference-gi.mjs', import.meta.url));

let passed = 0;
function test(name, fn) {
  return Promise.resolve()
    .then(fn)
    .then(() => {
      passed += 1;
      process.stdout.write(`ok ${passed} - ${name}\n`);
    })
    .catch((err) => {
      process.stderr.write(`not ok - ${name}\n${err && err.stack ? err.stack : err}\n`);
      process.exitCode = 1;
    });
}

function makeWorld(setter) {
  const w = new VoxelWorld();
  w.clear();
  setter(w);
  return w;
}

function darkLighting() {
  return resolveLighting({ sunIntensity: 0, dynamicOrbitingLight: false });
}

function finiteVec3(v, label = 'vec3') {
  assert.equal(Array.isArray(v), true, `${label}: expected array`);
  assert.equal(v.length, 3, `${label}: expected RGB triple`);
  for (const c of v) {
    assert.equal(Number.isFinite(c), true, `${label}: non-finite channel ${c}`);
    assert.equal(c >= 0, true, `${label}: negative channel ${c}`);
  }
}

function closeTo(actual, expected, tol, label) {
  assert.equal(Math.abs(actual - expected) <= tol, true, `${label}: ${actual} vs ${expected}`);
}

// ---------------------------------------------------------------------------
// 1. PRNG and deterministic seeding
// ---------------------------------------------------------------------------

await test('PRNG same seed yields identical stream', () => {
  const a = createPrng(12345);
  const b = createPrng(12345);
  for (let i = 0; i < 64; i++) assert.equal(a(), b());
});

await test('PRNG stream stays in [0, 1) and differs across seeds', () => {
  const a = createPrng(1);
  const b = createPrng(2);
  let diff = 0;
  for (let i = 0; i < 1000; i++) {
    const va = a();
    const vb = b();
    assert.equal(va >= 0 && va < 1, true);
    assert.equal(vb >= 0 && vb < 1, true);
    if (va !== vb) diff += 1;
  }
  assert.equal(diff > 900, true, 'seeds should produce different streams');
});

await test('deriveSeed is stable and independent per stream', () => {
  assert.equal(deriveSeed(1, 0, 0, 0), deriveSeed(1, 0, 0, 0));
  const seeds = new Set([
    deriveSeed(1, 0, 0, 0),
    deriveSeed(1, 0, 0, 1),
    deriveSeed(1, 0, 1, 0),
    deriveSeed(1, 1, 0, 0),
    deriveSeed(2, 0, 0, 0),
  ]);
  assert.equal(seeds.size, 5);
});

// ---------------------------------------------------------------------------
// 2. Direction sampling: unit length, hemisphere, distribution
// ---------------------------------------------------------------------------

await test('uniform sphere samples are unit length and cover the sphere', () => {
  const rng = createPrng(42);
  let sumY = 0;
  let sumSqY = 0;
  const n = 5000;
  for (let i = 0; i < n; i++) {
    const d = sampleUniformSphere(rng(), rng());
    const len = Math.hypot(d[0], d[1], d[2]);
    closeTo(len, 1, 1e-9, 'unit length');
    assert.equal(d[1] >= -1 && d[1] <= 1, true);
    sumY += d[1];
    sumSqY += d[1] * d[1];
  }
  closeTo(sumY / n, 0, 0.05, 'mean y');
  // Uniform on [-1, 1] has E[y^2] = 1/3.
  closeTo(sumSqY / n, 1 / 3, 0.03, 'E[y^2]');
});

await test('cosine hemisphere samples are unit and lie in the normal hemisphere', () => {
  const rng = createPrng(7);
  const normals = [[0, 1, 0], [1, 0, 0], [0, 0, -1], normalize3([1, 2, 3])];
  for (const n of normals) {
    let sumCos = 0;
    let sumCosSq = 0;
    const count = 4000;
    for (let i = 0; i < count; i++) {
      const d = sampleCosineHemisphere(rng(), rng(), n);
      closeTo(Math.hypot(d[0], d[1], d[2]), 1, 1e-9, 'unit length');
      const c = dot3(d, n);
      assert.equal(c >= -1e-9, true, `not in hemisphere: ${c}`);
      sumCos += c;
      sumCosSq += c * c;
    }
    // Cosine-weighted hemisphere: E[cos theta] = 2/3, E[cos^2] = 1/2.
    closeTo(sumCos / count, 2 / 3, 0.02, 'E[cos]');
    closeTo(sumCosSq / count, 0.5, 0.02, 'E[cos^2]');
  }
});

// ---------------------------------------------------------------------------
// 3. Shader palette copies
// ---------------------------------------------------------------------------

await test('palette and emission match shader constants', () => {
  assert.deepEqual(SHADER_PALETTE[1], [0.56, 0.58, 0.61]);
  assert.deepEqual(SHADER_PALETTE[2], [0.68, 0.22, 0.14]);
  assert.deepEqual(SHADER_PALETTE[8], [0.86, 0.85, 0.82]);
  assert.equal(SHADER_PALETTE.length, 9);
  assert.equal(SHADER_EMISSION.length, 9);
  assert.deepEqual(matAlbedo(0), SHADER_PALETTE[0]);
  assert.deepEqual(matAlbedo(99), SHADER_PALETTE[8], 'ids clamp to the palette');

  // Emission is palette * gain in the shader, so compare with a tolerance.
  const e6 = matEmission(6);
  const e7 = matEmission(7);
  closeTo(e6[0], 6.0, 1e-12, 'warm R');
  closeTo(e6[1], 3.48, 1e-12, 'warm G');
  closeTo(e6[2], 1.32, 1e-12, 'warm B');
  closeTo(e7[0], 1.21, 1e-12, 'cyan R');
  closeTo(e7[1], 4.4, 1e-12, 'cyan G');
  closeTo(e7[2], 5.5, 1e-12, 'cyan B');
  assert.deepEqual(matEmission(1), [0, 0, 0]);
  assert.equal(isEmissive(6), true);
  assert.equal(isEmissive(7), true);
  assert.equal(isEmissive(5), false);
  assert.equal(isEmissive(0), false);
});

// ---------------------------------------------------------------------------
// 4. Sky: sun disk excluded, direction-dependent gradient
// ---------------------------------------------------------------------------

await test('skyGradient excludes sun disk and varies with direction', () => {
  const sunDir = normalize3([0.4, 0.7, 0.3]);
  const zenith = skyGradient([0, 1, 0], sunDir);
  const horizon = skyGradient(normalize3([1, 0, 1]), sunDir);
  const ground = skyGradient([0, -1, 0], sunDir);
  finiteVec3(zenith, 'zenith');
  finiteVec3(horizon, 'horizon');
  finiteVec3(ground, 'ground');
  assert.equal(ground[0] < horizon[0], true, 'ground darker than horizon in R');
  // Sky gradient: zenith is a deeper blue, the horizon mixes toward pale blue.
  assert.equal(zenith[2] < horizon[2], true, 'zenith blue deeper than horizon blue');
  assert.equal(zenith[0] < horizon[0], true, 'zenith red lower than horizon red');

  // Straight at the sun: gradient + halos only. The shader disk term is
  // uSunIntensity * 14, so a disk leak would blow far past this bound.
  const towardSun = skyGradient(sunDir, sunDir);
  finiteVec3(towardSun, 'towardSun');
  for (const c of towardSun) assert.equal(c < 5, true, `sun disk leaked into sky: ${c}`);

  // Away from the sun the halo terms vanish, so it is dimmer than at the sun.
  const away = skyGradient([-sunDir[0], sunDir[1], -sunDir[2]], sunDir);
  assert.equal(away[0] < towardSun[0], true, 'halo should brighten the sun side');
});

await test('smoothstep clamps and hits its endpoints', () => {
  assert.equal(smoothstep(-0.1, 0.04, -1), 0);
  assert.equal(smoothstep(-0.1, 0.04, 1), 1);
  closeTo(smoothstep(-0.1, 0.04, 0.04), 1, 1e-12, 'upper edge');
  closeTo(smoothstep(-0.1, 0.04, -0.1), 0, 1e-12, 'lower edge');
});

// ---------------------------------------------------------------------------
// 5. Engine-mirrored sun and dynamic light formulas
// ---------------------------------------------------------------------------

await test('sun direction mirrors engine elevation/azimuth formula', () => {
  const el = Math.PI / 4;
  const az = 0.61;
  const d = sunDirectionFromAngles(el, az);
  closeTo(Math.hypot(d[0], d[1], d[2]), 1, 1e-12, 'unit');
  closeTo(d[1], Math.sin(el), 1e-12, 'y');
  closeTo(d[0], Math.cos(az) * Math.cos(el), 1e-12, 'x');
  closeTo(d[2], Math.sin(az) * Math.cos(el), 1e-12, 'z');
});

await test('dynamic light position matches engine time=0', () => {
  assert.deepEqual(dynamicLightPosition(0), [46, 15, 32]);
});

await test('resolveLighting respects scene flags', () => {
  const off = resolveLighting({ sunElevationDeg: 45, sunAzimuthDeg: 35, sunIntensity: 0, dynamicOrbitingLight: false });
  assert.equal(off.sunEnabled, false);
  assert.equal(off.dynamicEnabled, false);
  assert.deepEqual(off.lightColor, [0, 0, 0]);

  const on = resolveLighting({ sunElevationDeg: 45, sunAzimuthDeg: 35, sunIntensity: 3.2, dynamicOrbitingLight: true });
  assert.equal(on.sunEnabled, true);
  assert.equal(on.dynamicEnabled, true);
  assert.deepEqual(on.lightColor, [8, 5.2, 3]);
  assert.deepEqual(on.lightPos, [46, 15, 32]);
  closeTo(Math.hypot(...on.sunDir), 1, 1e-12, 'sun dir unit');
});

// ---------------------------------------------------------------------------
// 6. Trace classification on handcrafted worlds
// ---------------------------------------------------------------------------

await test('traceRadiance miss returns sky, hit returns emissive/diffuse', () => {
  const world = makeWorld((w) => {
    for (let y = 0; y <= 20; y++) {
      for (let z = 0; z <= 20; z++) w.set(10, y, z, 1);
    }
    w.set(10, 5, 5, 6);
  });
  const lighting = darkLighting();
  const opts = { maxDistance: 80, eps: 0.001 };

  const miss = traceRadiance(world, [2.5, 5.5, 5.5], [-1, 0, 0], lighting, opts);
  assert.equal(miss.kind, 'miss');
  assert.deepEqual(miss.rgb, skyGradient([-1, 0, 0], lighting.sunDir));

  const emissive = traceRadiance(world, [2.5, 5.5, 5.5], [1, 0, 0], lighting, opts);
  assert.equal(emissive.kind, 'emissive');
  assert.equal(emissive.material, 6);
  assert.deepEqual(emissive.rgb, matEmission(6));

  const diffuse = traceRadiance(world, [2.5, 2.5, 2.5], [1, 0, 0], lighting, opts);
  assert.equal(diffuse.kind, 'diffuse');
  assert.equal(diffuse.material, 1);
  assert.deepEqual(diffuse.rgb, [0, 0, 0], 'no light means zero on a diffuse hit');
});

await test('maxDistance bounds hits and yields sky beyond it', () => {
  const world = makeWorld((w) => {
    w.set(20, 5, 5, 1);
  });
  const lighting = darkLighting();
  const short = traceRadiance(world, [2.5, 5.5, 5.5], [1, 0, 0], lighting, { maxDistance: 5, eps: 0.001 });
  assert.equal(short.kind, 'miss');
  const long = traceRadiance(world, [2.5, 5.5, 5.5], [1, 0, 0], lighting, { maxDistance: 80, eps: 0.001 });
  assert.equal(long.kind, 'diffuse');
});

await test('metal id 5 is flagged metal-as-diffuse', () => {
  const world = makeWorld((w) => {
    w.set(10, 5, 5, 5);
  });
  const lit = resolveLighting({ sunElevationDeg: 90, sunAzimuthDeg: 0, sunIntensity: 1, dynamicOrbitingLight: false });
  const r = traceRadiance(world, [2.5, 5.5, 5.5], [1, 0, 0], lit, { maxDistance: 80, eps: 0.001 });
  assert.equal(r.kind, 'metal-as-diffuse');
  assert.equal(r.material, 5);
  finiteVec3(r.rgb, 'metal radiance');
});

await test('inside-solid ray reports inside kind with zero normal', () => {
  const world = makeWorld((w) => {
    w.set(2, 2, 2, 1);
  });
  const r = traceRadiance(world, [2.5, 2.5, 2.5], [1, 0, 0], darkLighting(), { maxDistance: 80, eps: 0.001 });
  assert.equal(r.kind, 'inside');
  assert.deepEqual(r.rgb, [0, 0, 0]);
});

// ---------------------------------------------------------------------------
// 7. Direct NEE shadowing and attenuation
// ---------------------------------------------------------------------------

await test('sun NEE: unoccluded face gets sunIntensity/pi * ndl, shadowed gets zero', () => {
  const world = makeWorld((w) => {
    // Floor slab at y=0 and a blocker at y=6 with an opening over x 0..3.
    for (let x = 0; x <= 10; x++) for (let z = 0; z <= 10; z++) w.set(x, 0, z, 1);
    for (let x = 0; x <= 10; x++) for (let z = 0; z <= 10; z++) w.set(x, 6, z, 1);
    for (let x = 0; x <= 3; x++) for (let z = 0; z <= 10; z++) w.set(x, 6, z, 0);
  });
  const lit = resolveLighting({ sunElevationDeg: 90, sunAzimuthDeg: 0, sunIntensity: 2, dynamicOrbitingLight: false });
  const open = directLightAt(world, [2.5, 1.0, 2.5], [0, 1, 0], lit, 0.001, 80);
  const blocked = directLightAt(world, [8.5, 1.0, 8.5], [0, 1, 0], lit, 0.001, 80);

  // Sun straight up means ndl = 1, so E/pi = sunIntensity * invPi * sunColor.
  const invPi = 0.3183098861837907;
  closeTo(open[0], 2 * invPi, 1e-12, 'open R');
  closeTo(open[1], 2 * invPi * 0.94, 1e-12, 'open G');
  closeTo(open[2], 2 * invPi * 0.82, 1e-12, 'open B');
  assert.deepEqual(blocked, [0, 0, 0]);
});

await test('sun NEE respects cosine falloff on tilted normals', () => {
  const world = makeWorld((w) => {
    for (let x = 0; x <= 10; x++) for (let z = 0; z <= 10; z++) w.set(x, 0, z, 1);
  });
  const lit = resolveLighting({ sunElevationDeg: 90, sunAzimuthDeg: 0, sunIntensity: 1, dynamicOrbitingLight: false });
  const flat = directLightAt(world, [5.5, 1.0, 5.5], [0, 1, 0], lit, 0.001, 80);
  // Normal tilted so ndl = 0.5 against a straight-up sun.
  const tilt = directLightAt(world, [5.5, 1.0, 5.5], normalize3([1, 0.5773502691896258, 0]), lit, 0.001, 80);
  closeTo(tilt[0], flat[0] * 0.5, 1e-9, 'tilted R');
  assert.equal(flat[0] > 0, true, 'flat receiver should be lit');
});

await test('dynamic point light NEE with and without shadow', () => {
  // Engine light at (46, 15, 32) for time 0. One blocker voxel below it.
  const world = makeWorld((w) => {
    w.set(46, 12, 32, 1);
  });
  const lit = resolveLighting({ sunIntensity: 0, dynamicOrbitingLight: true });

  const clear = directLightAt(world, [40.5, 10.0, 32.5], [0, 1, 0], lit, 0.001, 80);
  finiteVec3(clear, 'dynamic clear');
  assert.equal(clear[0] > 0, true, 'dynamic light should contribute');

  const shadowed = directLightAt(world, [46.5, 10.0, 32.5], [0, 1, 0], lit, 0.001, 80);
  assert.deepEqual(shadowed, [0, 0, 0], 'blocker should shadow the receiver');
});

await test('dynamic light off contributes nothing', () => {
  const world = makeWorld(() => {});
  const off = resolveLighting({ sunIntensity: 0, dynamicOrbitingLight: false });
  assert.deepEqual(directLightAt(world, [46.5, 10.0, 32.5], [0, 1, 0], off, 0.001, 80), [0, 0, 0]);
});

// ---------------------------------------------------------------------------
// 8. Estimators: exactness and direction weighting
// ---------------------------------------------------------------------------

await test('both estimators are exact in a closed uniform-radiance room', () => {
  // Every ray from an interior point hits emissive id 7, so L is constant.
  // Uniform-sphere mean and cosine-weighted E/pi must both equal L exactly.
  const world = makeWorld((w) => {
    for (let x = 0; x <= 8; x++) {
      for (let y = 0; y <= 8; y++) {
        for (let z = 0; z <= 8; z++) {
          const shell = x === 0 || x === 8 || y === 0 || y === 8 || z === 0 || z === 8;
          if (shell) w.set(x, y, z, 7);
        }
      }
    }
  });
  const point = { name: 'center', position: [4.5, 4.5, 4.5], normal: [0, 1, 0] };
  const res = estimatePoint(world, point, darkLighting(), {
    samples: 256, seed: 9, sceneIndex: 0, sampleIndex: 0, maxDistance: 80, eps: 0.001,
  });
  const expected = matEmission(7);
  for (let i = 0; i < 3; i++) {
    closeTo(res.isotropicMeanRGB[i], expected[i], 1e-9, `isotropic[${i}]`);
    closeTo(res.cosineWeightedEOverPiRGB[i], expected[i], 1e-9, `cosine[${i}]`);
    assert.equal(res.isotropicStandardErrorRGB[i] < 1e-6, true, 'zero variance');
    assert.equal(res.cosineWeightedStandardErrorRGB[i] < 1e-6, true, 'zero variance');
  }
  assert.equal(res.isotropicDirections.hits, 256);
  assert.equal(res.isotropicDirections.misses, 0);
  assert.equal(res.isotropicDirections.kinds.emissive, 256);
  assert.equal(res.cosineDirections.hits, 256);
  assert.equal(res.cosineDirections.misses, 0);
  assert.equal(res.cosineDirections.kinds.emissive, 256);
});

await test('cosine weighting favours the hemisphere the normal points at', () => {
  // Emissive floor slab, open sky above. A downward normal sees the slab over
  // the whole cosine-weighted hemisphere, so cosine E/pi is far above the
  // isotropic mean, which only sees the slab over the lower half of the sphere.
  const world = makeWorld((w) => {
    for (let x = 0; x <= 40; x++) for (let z = 0; z <= 40; z++) w.set(x, 0, z, 6);
  });
  const point = { name: 'above_floor', position: [20.5, 8.5, 20.5], normal: [0, -1, 0] };
  const res = estimatePoint(world, point, darkLighting(), {
    samples: 512, seed: 3, sceneIndex: 0, sampleIndex: 0, maxDistance: 80, eps: 0.001,
  });
  finiteVec3(res.isotropicMeanRGB, 'iso');
  finiteVec3(res.cosineWeightedEOverPiRGB, 'cos');
  assert.equal(res.isotropicDirections.kinds.miss > 0, true, 'isotropic must see sky');
  assert.equal(res.isotropicDirections.kinds.emissive > 0, true, 'isotropic must see the slab');
  assert.equal(res.cosineDirections.kinds.emissive > res.isotropicDirections.kinds.emissive, true, 'downward cosine rays hit the slab more often');
  assert.equal(res.cosineWeightedEOverPiRGB[0] > res.isotropicMeanRGB[0], true, 'cosine > isotropic');
  // The cosine estimate is bounded above by the slab emission.
  const em = matEmission(6);
  for (let i = 0; i < 3; i++) {
    assert.equal(res.cosineWeightedEOverPiRGB[i] <= em[i] + 1e-9, true, 'bounded by emission');
  }
});

await test('standard error shrinks with more samples', () => {
  const world = makeWorld((w) => {
    for (let x = 0; x <= 20; x++) for (let z = 0; z <= 20; z++) w.set(x, 0, z, 1);
  });
  const point = { name: 'p', position: [10.5, 5.5, 10.5], normal: [0, 1, 0] };
  const opts = { seed: 11, sceneIndex: 0, sampleIndex: 0, maxDistance: 80, eps: 0.001 };
  const few = estimatePoint(world, point, darkLighting(), { ...opts, samples: 64 });
  const many = estimatePoint(world, point, darkLighting(), { ...opts, samples: 4096 });
  assert.equal(few.isotropicStandardErrorRGB[0] > many.isotropicStandardErrorRGB[0], true);
});

// ---------------------------------------------------------------------------
// 9. Argument validation
// ---------------------------------------------------------------------------

await test('zero and invalid sample counts are rejected', () => {
  assert.throws(() => parseArgs(['--samples', '0']), /--samples/);
  assert.throws(() => parseArgs(['--samples', '-4']), /--samples/);
  assert.throws(() => parseArgs(['--samples', '1.5']), /--samples/);
  assert.throws(() => parseArgs(['--samples', 'abc']), /--samples/);
  assert.throws(() => buildReport({ scene: 'cornell', samples: 0 }), /samples/);
  assert.throws(() => estimateScene('cornell', { samples: 0 }), /samples/);
  assert.throws(() => estimatePoint(new VoxelWorld(), { position: [1, 1, 1], normal: [0, 1, 0] }, darkLighting(), {
    samples: 0, seed: 1, sceneIndex: 0, sampleIndex: 0, maxDistance: 80, eps: 0.001,
  }), /samples/);
  assert.throws(() => estimateScene('cornell', { samples: 8, maxDistance: 0 }), /maxDistance/);
});

await test('unknown scene names are rejected', () => {
  assert.throws(() => estimateScene('nope', { samples: 4 }), /Unknown reference scene/);
  assert.throws(() => buildReport({ scene: 'nope', samples: 4 }), /Unknown scene/);
});

// ---------------------------------------------------------------------------
// 10. Determinism and finiteness of the full report
// ---------------------------------------------------------------------------

await test('scene report is deterministic across runs', () => {
  const a = estimateScene('cornell', { samples: 32, seed: 5 });
  const b = estimateScene('cornell', { samples: 32, seed: 5 });
  assert.deepEqual(a, b);
});

await test('different seed changes the estimate', () => {
  const a = estimateScene('cornell', { samples: 32, seed: 5 });
  const b = estimateScene('cornell', { samples: 32, seed: 6 });
  let differs = false;
  for (const [i, pa] of a.samplePoints.entries()) {
    const pb = b.samplePoints[i];
    for (let c = 0; c < 3; c++) {
      if (pa.isotropicMeanRGB[c] !== pb.isotropicMeanRGB[c]) differs = true;
    }
  }
  assert.equal(differs, true);
});

await test('report has schema, seed, estimator, config and per-sample fields', () => {
  const report = buildReport({ scene: 'all', samples: 16, seed: 1 });
  assert.equal(report.schemaVersion, SCHEMA_VERSION);
  assert.equal(report.deterministic, true);
  assert.equal(report.seed, 1);
  assert.equal(report.samplesPerPoint, 16);
  assert.equal(typeof report.estimator, 'string');
  assert.equal(report.estimator.length > 20, true);
  assert.equal(/ground truth/i.test(report.estimator), true, 'estimator must disclaim ground truth');
  assert.equal(Array.isArray(report.metadata.simplifications), true);
  assert.equal(report.metadata.simplifications.length > 0, true);
  assert.equal(report.metadata.dateIndependent, true);
  assert.equal(Array.isArray(report.scenes), true);
  assert.equal(report.scenes.length, 5);

  for (const scene of report.scenes) {
    assert.equal(typeof scene.name, 'string');
    assert.equal(scene.name.length > 0, true);
    assert.equal(typeof scene.description, 'string');
    assert.equal(typeof scene.camera, 'object');
    assert.equal(typeof scene.renderer, 'object');
    assert.equal(typeof scene.lighting, 'object');
    assert.equal(typeof scene.lighting.sunDir, 'object');
    assert.equal(scene.gridSize, 64);
    assert.equal(Array.isArray(scene.samplePoints), true);
    assert.equal(scene.samplePoints.length > 0, true);

    for (const p of scene.samplePoints) {
      assert.equal(typeof p.name, 'string');
      assert.equal(p.name.length > 0, true);
      assert.equal(p.position.length, 3);
      assert.equal(p.normal.length, 3);
      finiteVec3(p.isotropicMeanRGB, `${scene.name}/${p.name} iso`);
      finiteVec3(p.isotropicStandardErrorRGB, `${scene.name}/${p.name} iso se`);
      finiteVec3(p.cosineWeightedEOverPiRGB, `${scene.name}/${p.name} cos`);
      finiteVec3(p.cosineWeightedStandardErrorRGB, `${scene.name}/${p.name} cos se`);

      for (const key of ['isotropicDirections', 'cosineDirections']) {
        const d = p[key];
        assert.equal(d.total, 16);
        assert.equal(d.hits + d.misses, d.total);
        assert.equal(d.misses, d.kinds.miss);
        let kindSum = 0;
        for (const k of ['miss', 'emissive', 'diffuse', 'metal-as-diffuse', 'inside']) {
          assert.equal(Number.isInteger(d.kinds[k]), true, `${key}.kinds.${k}`);
          assert.equal(d.kinds[k] >= 0, true, `${key}.kinds.${k}`);
          kindSum += d.kinds[k];
        }
        assert.equal(kindSum, d.total, `${key} kind counts must sum to total`);
      }
    }
  }
});

await test('cornell closed box has no sky misses and samples the panel', () => {
  const scene = estimateScene('cornell', { samples: 32, seed: 1 });
  for (const p of scene.samplePoints) {
    assert.equal(p.isotropicDirections.misses, 0);
    assert.equal(p.cosineDirections.misses, 0);
  }
  const under = scene.samplePoints.find((p) => p.name === 'under_panel');
  // The receiving normal faces the emissive ceiling panel. The cosine-weighted
  // estimator should therefore see the nearby panel, not the floor below.
  assert.equal(under.cosineDirections.kinds.emissive > 0, true, 'panel sampled by cosine hemisphere');
  assert.equal(under.cosineWeightedEOverPiRGB[0] > 0, true);
});

await test('thinwall leak ratio: dark side is darker than the bright control', () => {
  const scene = estimateScene('thinwall', { samples: 256, seed: 4 });
  const dark = scene.samplePoints.find((p) => p.name === 'dark_center_floor');
  const bright = scene.samplePoints.find((p) => p.name === 'bright_control');
  assert.equal(bright.isotropicMeanRGB[0] > dark.isotropicMeanRGB[0], true, 'bright control should be brighter');
  assert.equal(scene.lighting.sunEnabled, true);
});

await test('dynlight scene enables the dynamic point light', () => {
  const scene = estimateScene('dynlight', { samples: 64, seed: 2 });
  assert.equal(scene.lighting.dynamicEnabled, true);
  assert.deepEqual(scene.lighting.lightPos, [46, 15, 32]);
  const anyLit = scene.samplePoints.some((p) => p.cosineWeightedEOverPiRGB[0] > 0);
  assert.equal(anyLit, true, 'point light should light at least one sample');
});

// ---------------------------------------------------------------------------
// 11. CLI: stdout, --output with parent creation, --pretty, invalid args
// ---------------------------------------------------------------------------

function runCli(args) {
  return spawnSync(process.execPath, [TOOL, ...args], { encoding: 'utf8' });
}

await test('CLI prints deterministic JSON to stdout', () => {
  const r = runCli(['--scene', 'cornell', '--samples', '8', '--seed', '1']);
  assert.equal(r.status, 0, r.stderr);
  const parsed = JSON.parse(r.stdout);
  assert.equal(parsed.seed, 1);
  assert.equal(parsed.samplesPerPoint, 8);
  assert.equal(parsed.scenes.length, 1);
  assert.equal(parsed.scenes[0].name, 'cornell');
  const again = runCli(['--scene', 'cornell', '--samples', '8', '--seed', '1']);
  assert.equal(again.stdout, r.stdout, 'same args must give byte-identical output');
});

await test('CLI --output writes the file, creates parent dirs, keeps stdout clean', async () => {
  const dir = await mkdtemp(path.join(os.tmpdir(), 'reference-gi-'));
  try {
    const outPath = path.join(dir, 'nested', 'deep', 'report.json');
    const r = runCli(['--scene', 'emissive', '--samples', '8', '--seed', '1', '--output', outPath, '--pretty']);
    assert.equal(r.status, 0, r.stderr);
    const text = await readFile(outPath, 'utf8');
    const parsed = JSON.parse(text);
    assert.equal(parsed.schemaVersion, SCHEMA_VERSION);
    assert.equal(parsed.scenes[0].name, 'emissive');
    assert.equal(text.includes('\n  "schemaVersion"'), true, 'pretty output should be indented');
    assert.equal(r.stdout.includes('schemaVersion'), false, 'JSON must not be echoed to stdout');
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

await test('CLI rejects invalid args clearly', () => {
  const badScene = runCli(['--scene', 'nope', '--samples', '4']);
  assert.equal(badScene.status, 2);
  assert.match(badScene.stderr, /Unknown scene/);

  const badSamples = runCli(['--samples', '0']);
  assert.equal(badSamples.status, 2);
  assert.match(badSamples.stderr, /--samples/);

  const unknown = runCli(['--bogus']);
  assert.equal(unknown.status, 2);
  assert.match(unknown.stderr, /Unknown argument/);

  const missing = runCli(['--samples']);
  assert.equal(missing.status, 2);
  assert.match(missing.stderr, /Missing value/);

  const badDist = runCli(['--max-distance', '0']);
  assert.equal(badDist.status, 2);
  assert.match(badDist.stderr, /--max-distance/);

  const help = runCli(['--help']);
  assert.equal(help.status, 0);
  assert.match(help.stdout, /Usage: node tools\/reference-gi\.mjs/);
});

await test('--max-distance turns near hits into sky misses', () => {
  // Sample points sit at voxel centres or .5 offsets, so no surface is closer
  // than 0.5 along any axis. A 0.01 cap cannot reach anything: all sky.
  const scene = estimateScene('window', { samples: 32, seed: 1, maxDistance: 0.01 });
  for (const p of scene.samplePoints) {
    assert.equal(p.isotropicDirections.misses, 32);
    assert.equal(p.cosineDirections.misses, 32);
  }
});

if (process.exitCode) {
  process.stderr.write('SOME TESTS FAILED\n');
} else {
  process.stdout.write(`all ${passed} tests passed\n`);
}
