#version 300 es
// Semi-Baked World-Space Radiance Cache update.
//
// Atlas: 256x128 RGBA16F, 8x4 tiles of 32x32, encoding a 32x32x32
// world-space irradiance probe grid over [0, uGridSize]:
//   tile = px / 32, vz = tile.y * 8 + tile.x, vx = px.x % 32, vy = px.y % 32
// Probe texel .rgb is demodulated indirect irradiance (the same quantity
// pathtrace.frag adds as diffuse GI), .a is the accumulated sample count.
// Convergence freeze: once .a reaches uMaxCacheSamples the texel is copied
// through untouched and ZERO rays are traced (also skipped on the CPU).
//
// Optimizations:
//   - 2-level DDA using the 16x16x16 uOccupancyGrid (4x4x4 macro cells).
//   - Per-probe ray throttling driven by prev.a: 4 rays while young,
//     2 rays while maturing, 1 ray once mature.
//   - Radiance step budgets shrink as probes mature; sun shadows keep a full-grid budget.
//   - Previous-cache feedback is skipped while prev.a < 2.
precision highp float;
precision highp int;
precision highp usampler3D;

uniform highp usampler3D uVoxelGrid;
uniform highp usampler3D uOccupancyGrid;
uniform sampler2D uPrevCache;
uniform vec3 uGridSize;
uniform vec3 uSunDir;
uniform float uSunIntensity;
uniform int uFrameIndex;
uniform float uMaxCacheSamples;
uniform float uCacheRewind; // legacy: kept for compatibility, 0 when unused
uniform vec3 uCacheSunDir; // stamped: sun dir the cache was baked under
layout(location = 0) out vec4 oCache;

const float PI = 3.141592653589793;
const float INV_PI = 0.3183098861837907;
const float MAX_CACHE_RADIANCE = 3.5;
const int MAX_DDA_STEPS = 256; // hard safety ceiling for defensive retries
const int SUN_SHADOW_STEPS = 192; // full 64^3 diagonal: 189 crossings + start cell
// Bake-stamp tolerance: uCacheSunDir is stored per probe; a mismatch beyond
// this dot product means the sun moved and the whole tile re-bakes.
const float SUN_STAMP_MATCH = 0.9995;

const vec3 PALETTE[9] = vec3[9](
  vec3(0.50, 0.50, 0.50),
  vec3(0.56, 0.58, 0.61),
  vec3(0.68, 0.22, 0.14),
  vec3(0.18, 0.50, 0.16),
  vec3(0.14, 0.36, 0.72),
  vec3(0.95, 0.74, 0.30),
  vec3(1.00, 0.62, 0.26),
  vec3(0.26, 0.84, 1.00),
  vec3(0.86, 0.85, 0.82)
);

uint gSeed = 1u;

uint wangHash(uint x) {
  x = (x ^ 61u) ^ (x >> 16u);
  x *= 9u;
  x = x ^ (x >> 4u);
  x *= 0x27d4eb2du;
  x = x ^ (x >> 15u);
  return x;
}

float rand01() {
  gSeed = wangHash(gSeed);
  return float(gSeed) * 2.3283064365386963e-10;
}

// ---------------------------------------------------------------------------
// Atlas packing helpers (must match pathtrace.frag / composite.frag)
// ---------------------------------------------------------------------------
ivec2 cachePixel(ivec3 c) {
  int cx = clamp(c.x, 0, 31);
  int cy = clamp(c.y, 0, 31);
  int cz = clamp(c.z, 0, 31);
  int tileX = cz & 7;
  int tileY = cz >> 3;
  return ivec2(tileX * 32 + cx, tileY * 32 + cy);
}

// Manual trilinear sampling of the previous cache via texelFetch, so the
// LINEAR-filtered atlas never bleeds across tile boundaries.
vec4 sampleWorldCachePrev(vec3 worldPos) {
  vec3 q = clamp(worldPos / uGridSize * 32.0 - 0.5, vec3(0.0), vec3(31.0));
  ivec3 base = ivec3(floor(q));
  vec3 f = clamp(q - vec3(base), vec3(0.0), vec3(1.0));
  ivec3 b0 = base;
  vec4 result = vec4(0.0);
  for (int dz = 0; dz < 2; dz++) {
    for (int dy = 0; dy < 2; dy++) {
      for (int dx = 0; dx < 2; dx++) {
        vec3 w = vec3(
          dx == 0 ? 1.0 - f.x : f.x,
          dy == 0 ? 1.0 - f.y : f.y,
          dz == 0 ? 1.0 - f.z : f.z);
        vec4 s = texelFetch(uPrevCache, cachePixel(b0 + ivec3(dx, dy, dz)), 0);
        result += s * (w.x * w.y * w.z);
      }
    }
  }
  return result;
}

// ---------------------------------------------------------------------------
// Materials: exact same palette (0..8) as pathtrace.frag
// ---------------------------------------------------------------------------
vec3 matAlbedo(uint m) {
  return PALETTE[int(min(m, 8u))];
}

vec3 matEmission(uint m) {
  if (m == 6u) return vec3(1.00, 0.58, 0.22) * 6.0;
  if (m == 7u) return vec3(0.22, 0.80, 1.00) * 5.5;
  return vec3(0.0);
}

bool isEmissive(uint m) { return m == 6u || m == 7u; }

// ---------------------------------------------------------------------------
// Procedural sky (matches pathtrace.frag)
// ---------------------------------------------------------------------------
vec3 skyGradient(vec3 dir) {
  vec3 d = normalize(dir);
  vec3 sunDir = normalize(uSunDir);
  float y = d.y;
  vec3 zenith = vec3(0.07, 0.19, 0.50);
  vec3 horizon = vec3(0.58, 0.72, 0.90);
  vec3 ground = vec3(0.075, 0.075, 0.095);
  vec3 sky = mix(horizon, zenith, pow(clamp(y, 0.0, 1.0), 0.55));
  vec3 col = mix(ground, sky, smoothstep(-0.10, 0.04, y));
  float sd = max(dot(d, sunDir), 0.0);
  col += vec3(1.0, 0.58, 0.28) * pow(sd, 6.0) * 0.22;
  col += vec3(1.0, 0.78, 0.48) * pow(sd, 48.0) * 0.45;
  return col * 1.1;
}

// ---------------------------------------------------------------------------
// Voxel DDA over the 64x64x64 grid with 2-level occupancy leap. Advances to
// the next cell before testing (so rays starting on a surface or inside a
// solid never self-hit). escapeSolid lets probes buried inside geometry march
// out to the nearest exterior instead of reporting a spurious interior face;
// this keeps the trilinear field smooth and leak-free of pure-black interior
// probes.
// ---------------------------------------------------------------------------
struct HitInfo {
  float t;
  vec3 normal;
  uint mat;
};

bool inGrid64(ivec3 c) {
  return all(greaterThanEqual(c, ivec3(0))) && all(lessThan(c, ivec3(64)));
}

uint voxelAt(ivec3 c) {
  if (!inGrid64(c)) return 0u;
  return texelFetch(uVoxelGrid, c, 0).r;
}

vec3 gridTMaxCache(vec3 ro, ivec3 cell, ivec3 stepDir, vec3 cellSize, vec3 invD) {
  vec3 bound = vec3(cell) * cellSize;
  bound.x += stepDir.x > 0 ? cellSize.x : 0.0;
  bound.y += stepDir.y > 0 ? cellSize.y : 0.0;
  bound.z += stepDir.z > 0 ? cellSize.z : 0.0;
  vec3 tm = (bound - ro) * invD;
  tm.x = stepDir.x == 0 ? 1e30 : tm.x;
  tm.y = stepDir.y == 0 ? 1e30 : tm.y;
  tm.z = stepDir.z == 0 ? 1e30 : tm.z;
  return tm;
}

HitInfo traceGrid(vec3 ro, vec3 rd, int maxSteps, bool escapeSolid) {
  HitInfo h;
  h.t = -1.0;
  h.normal = vec3(0.0, 1.0, 0.0);
  h.mat = 0u;

  vec3 cellSize = uGridSize / 64.0;
  vec3 gp = ro / cellSize;
  ivec3 cell = ivec3(floor(gp));

  ivec3 stepDir = ivec3(
    rd.x > 0.0 ? 1 : (rd.x < 0.0 ? -1 : 0),
    rd.y > 0.0 ? 1 : (rd.y < 0.0 ? -1 : 0),
    rd.z > 0.0 ? 1 : (rd.z < 0.0 ? -1 : 0));

  vec3 invD = vec3(
    abs(rd.x) > 1e-8 ? 1.0 / rd.x : (rd.x >= 0.0 ? 1e8 : -1e8),
    abs(rd.y) > 1e-8 ? 1.0 / rd.y : (rd.y >= 0.0 ? 1e8 : -1e8),
    abs(rd.z) > 1e-8 ? 1.0 / rd.z : (rd.z >= 0.0 ? 1e8 : -1e8));

  vec3 tDelta = abs(cellSize * invD);
  vec3 tMax = gridTMaxCache(ro, cell, stepDir, cellSize, invD);

  bool escaping = escapeSolid && voxelAt(cell) != 0u;
  float t = 0.0;
  vec3 normal = vec3(0.0, 1.0, 0.0);

  int limit = maxSteps < 1 ? 1 : (maxSteps > MAX_DDA_STEPS ? MAX_DDA_STEPS : maxSteps);
  for (int i = 0; i < MAX_DDA_STEPS; i++) {
    if (i >= limit) break;

    // 2-level hierarchy: from an air cell inside an empty 4x4x4 macro cell,
    // leap straight to the macro boundary instead of crossing 4 fine cells.
    bool leapt = false;
    if (!escaping && inGrid64(cell) && voxelAt(cell) == 0u) {
      ivec3 occCell = cell >> 2;
      if (texelFetch(uOccupancyGrid, occCell, 0).r == 0u) {
        ivec3 macroLo = occCell << 2;
        vec3 mb = vec3(macroLo) * cellSize;
        mb.x += stepDir.x > 0 ? 4.0 * cellSize.x : 0.0;
        mb.y += stepDir.y > 0 ? 4.0 * cellSize.y : 0.0;
        mb.z += stepDir.z > 0 ? 4.0 * cellSize.z : 0.0;
        vec3 tm = (mb - ro) * invD;
        tm.x = stepDir.x == 0 ? 1e30 : tm.x;
        tm.y = stepDir.y == 0 ? 1e30 : tm.y;
        tm.z = stepDir.z == 0 ? 1e30 : tm.z;

        int axis;
        float tLeap;
        if (tm.x <= tm.y && tm.x <= tm.z) {
          axis = 0;
          tLeap = tm.x;
        } else if (tm.y <= tm.z) {
          axis = 1;
          tLeap = tm.y;
        } else {
          axis = 2;
          tLeap = tm.z;
        }

        ivec3 macroHi = macroLo + ivec3(3);
        vec3 pNew = ro + rd * tLeap;
        ivec3 newCell = clamp(ivec3(floor(pNew / cellSize)), macroLo, macroHi);
        if (axis == 0) {
          newCell.x = stepDir.x > 0 ? macroLo.x + 4 : macroLo.x - 1;
        } else if (axis == 1) {
          newCell.y = stepDir.y > 0 ? macroLo.y + 4 : macroLo.y - 1;
        } else {
          newCell.z = stepDir.z > 0 ? macroLo.z + 4 : macroLo.z - 1;
        }
        if (!inGrid64(newCell)) return h;
        t = tLeap;
        cell = newCell;
        tMax = gridTMaxCache(ro, cell, stepDir, cellSize, invD);
        if (axis == 0) {
          normal = vec3(stepDir.x > 0 ? -1.0 : 1.0, 0.0, 0.0);
        } else if (axis == 1) {
          normal = vec3(0.0, stepDir.y > 0 ? -1.0 : 1.0, 0.0);
        } else {
          normal = vec3(0.0, 0.0, stepDir.z > 0 ? -1.0 : 1.0);
        }
        leapt = true;
      }
    }

    if (!leapt) {
      if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
        t = tMax.x;
        cell.x += stepDir.x;
        tMax.x += tDelta.x;
        normal = vec3(stepDir.x > 0 ? -1.0 : 1.0, 0.0, 0.0);
      } else if (tMax.y <= tMax.z) {
        t = tMax.y;
        cell.y += stepDir.y;
        tMax.y += tDelta.y;
        normal = vec3(0.0, stepDir.y > 0 ? -1.0 : 1.0, 0.0);
      } else {
        t = tMax.z;
        cell.z += stepDir.z;
        tMax.z += tDelta.z;
        normal = vec3(0.0, 0.0, stepDir.z > 0 ? -1.0 : 1.0);
      }
    }

    if (!inGrid64(cell)) return h;

    uint m = texelFetch(uVoxelGrid, cell, 0).r;
    if (escaping) {
      if (m == 0u) escaping = false;
      continue;
    }
    if (m != 0u) {
      h.t = t;
      h.normal = normal;
      h.mat = m;
      return h;
    }
  }
  return h;
}

// Inline occlusion loop (no HitInfo copy, same 2-level leap). Same tri-state
// contract as pathtrace.frag: 1.0 occluded, 0.0 resolved clear (grid exited),
// -1.0 only when the step budget ran out while still inside the grid. Callers
// must retry at MAX_DDA_STEPS on -1.0 and fail closed if still unresolved.
float isOccluded(vec3 ro, vec3 rd, int maxSteps) {
  vec3 cellSize = uGridSize / 64.0;
  vec3 gp = ro / cellSize;
  ivec3 cell = ivec3(floor(gp));

  ivec3 stepDir = ivec3(
    rd.x > 0.0 ? 1 : (rd.x < 0.0 ? -1 : 0),
    rd.y > 0.0 ? 1 : (rd.y < 0.0 ? -1 : 0),
    rd.z > 0.0 ? 1 : (rd.z < 0.0 ? -1 : 0));

  vec3 invD = vec3(
    abs(rd.x) > 1e-8 ? 1.0 / rd.x : (rd.x >= 0.0 ? 1e8 : -1e8),
    abs(rd.y) > 1e-8 ? 1.0 / rd.y : (rd.y >= 0.0 ? 1e8 : -1e8),
    abs(rd.z) > 1e-8 ? 1.0 / rd.z : (rd.z >= 0.0 ? 1e8 : -1e8));

  vec3 tDelta = abs(cellSize * invD);
  vec3 tMax = gridTMaxCache(ro, cell, stepDir, cellSize, invD);
  float t = 0.0;

  int limit = maxSteps < 1 ? 1 : (maxSteps > MAX_DDA_STEPS ? MAX_DDA_STEPS : maxSteps);
  for (int i = 0; i < MAX_DDA_STEPS; i++) {
    // Resolve exits first, then inspect the current cell before the budget.
    // A blocker reached on the final allowed step is still a definite hit.
    if (!inGrid64(cell)) return 0.0;
    if (voxelAt(cell) != 0u) return 1.0;
    if (i >= limit) return -1.0;

    bool leapt = false;
    if (inGrid64(cell) && voxelAt(cell) == 0u) {
      ivec3 occCell = cell >> 2;
      if (texelFetch(uOccupancyGrid, occCell, 0).r == 0u) {
        ivec3 macroLo = occCell << 2;
        vec3 mb = vec3(macroLo) * cellSize;
        mb.x += stepDir.x > 0 ? 4.0 * cellSize.x : 0.0;
        mb.y += stepDir.y > 0 ? 4.0 * cellSize.y : 0.0;
        mb.z += stepDir.z > 0 ? 4.0 * cellSize.z : 0.0;
        vec3 tm = (mb - ro) * invD;
        tm.x = stepDir.x == 0 ? 1e30 : tm.x;
        tm.y = stepDir.y == 0 ? 1e30 : tm.y;
        tm.z = stepDir.z == 0 ? 1e30 : tm.z;

        int axis;
        float tLeap;
        if (tm.x <= tm.y && tm.x <= tm.z) {
          axis = 0;
          tLeap = tm.x;
        } else if (tm.y <= tm.z) {
          axis = 1;
          tLeap = tm.y;
        } else {
          axis = 2;
          tLeap = tm.z;
        }
        ivec3 macroHi = macroLo + ivec3(3);
        vec3 pNew = ro + rd * tLeap;
        ivec3 newCell = clamp(ivec3(floor(pNew / cellSize)), macroLo, macroHi);
        if (axis == 0) {
          newCell.x = stepDir.x > 0 ? macroLo.x + 4 : macroLo.x - 1;
        } else if (axis == 1) {
          newCell.y = stepDir.y > 0 ? macroLo.y + 4 : macroLo.y - 1;
        } else {
          newCell.z = stepDir.z > 0 ? macroLo.z + 4 : macroLo.z - 1;
        }
        if (!inGrid64(newCell)) return 0.0;
        t = tLeap;
        cell = newCell;
        tMax = gridTMaxCache(ro, cell, stepDir, cellSize, invD);
        leapt = true;
      }
    }

    if (!leapt) {
      if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
        t = tMax.x;
        cell.x += stepDir.x;
        tMax.x += tDelta.x;
      } else if (tMax.y <= tMax.z) {
        t = tMax.y;
        cell.y += stepDir.y;
        tMax.y += tDelta.y;
      } else {
        t = tMax.z;
        cell.z += stepDir.z;
        tMax.z += tDelta.z;
      }
    }

    if (!inGrid64(cell)) return 0.0;
  }

  // Resolve the final cell if the hard implementation ceiling is hit.
  if (!inGrid64(cell)) return 0.0;
  if (voxelAt(cell) != 0u) return 1.0;
  return -1.0;
}

// Shared sun-visibility policy. Retries an unresolved trace once at
// MAX_DDA_STEPS and fails closed: still-unresolved counts as shadowed.
float sunVisible(vec3 ro, vec3 rd, int maxSteps) {
  float occ = isOccluded(ro, rd, maxSteps);
  if (occ < 0.0) occ = isOccluded(ro, rd, MAX_DDA_STEPS);
  return (occ >= 0.0 && occ < 0.5) ? 1.0 : 0.0;
}

vec3 sanitizeClamp(vec3 v, float cap) {
  v = clamp(v, vec3(0.0), vec3(cap));
  // NaN fails every comparison; replace poisoned channels with 0.
  if (!(v.x >= 0.0)) v.x = 0.0;
  if (!(v.y >= 0.0)) v.y = 0.0;
  if (!(v.z >= 0.0)) v.z = 0.0;
  return v;
}

// One uniform-sphere ray from an air probe centre: sky / emissive / shaded hit.
vec3 traceRadiance(vec3 ro, vec3 rd, int radSteps, int shadowSteps, bool useFeedback) {
  vec3 cellSize = uGridSize / 64.0;
  vec3 epsOff = cellSize * 0.05;

  HitInfo h = traceGrid(ro, rd, radSteps, false);
  if (h.t < 0.0) {
    // Exclude the sun disk (already handled by direct NEE in pathtrace.frag)
    // so indirect GI never double-counts sunlight or washes out shadows.
    return sanitizeClamp(skyGradient(rd) * 0.55, MAX_CACHE_RADIANCE);
  }
  if (isEmissive(h.mat)) {
    return sanitizeClamp(matEmission(h.mat) * 0.85, MAX_CACHE_RADIANCE);
  }

  vec3 hp = ro + rd * h.t;
  vec3 n = normalize(h.normal);
  vec3 albedo = matAlbedo(h.mat);

  // Direct Sun NEE (1 shadow ray, step budget supplied by caller). Skipped
  // entirely when the sun is off so no visibility work is wasted.
  vec3 directDemod = vec3(0.0);
  vec3 L = normalize(uSunDir);
  float ndl = dot(n, L);
  if (uSunIntensity > 0.0 && ndl > 0.0) {
    if (sunVisible(hp + n * epsOff, L, shadowSteps) > 0.5) {
      directDemod += vec3(1.0, 0.94, 0.82) * uSunIntensity * INV_PI * ndl;
    }
  }

  // Energy-conserving multi-bounce feedback from the previous cache.
  vec3 feedback = vec3(0.0);
  if (useFeedback) {
    feedback = sampleWorldCachePrev(hp + n * cellSize).rgb;
  }

  vec3 contrib = albedo * directDemod + 0.45 * albedo * feedback;
  return sanitizeClamp(contrib, MAX_CACHE_RADIANCE);
}

void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  vec4 prev = texelFetch(uPrevCache, px, 0);

  // Sun-dir bake stamp: the cache stores the sun direction it was baked
  // under in uCacheSunDir. When the CPU detects a mismatch (sun moved), it
  // clears the stamp and every probe fully re-bakes instead of blending
  // stale sun-lit radiance into the new lighting.
  bool sunMismatch = dot(normalize(uCacheSunDir + vec3(1e-6)), normalize(uSunDir)) < SUN_STAMP_MATCH;

  // Semi-Baked Convergence Freeze: 0 rays traced once converged, unless a
  // soft re-bake rewind is pending (stale texel counts decay so they get
  // re-traced and blended with fresh radiance) or the sun stamp mismatches
  // (full re-bake: frozen radiance is invalid, drop it and start fresh).
  if (prev.a >= uMaxCacheSamples && !sunMismatch) {
    oCache = vec4(prev.rgb, max(prev.a - uCacheRewind, 0.0));
    return;
  }
  if (sunMismatch && prev.a > 0.0) {
    // Full re-bake: discard stale radiance entirely rather than blending
    // it out over many samples (which leaves a stale-sun ghost for seconds).
    oCache = vec4(0.0, 0.0, 0.0, 0.0);
    return;
  }

  // Decode (vx, vy, vz) in [0..31]^3 from the atlas pixel.
  ivec2 tile = px / 32;
  int vx = px.x % 32;
  int vy = px.y % 32;
  int vz = tile.y * 8 + tile.x;

  // Find an air sub-voxel inside this probe's 2x2x2 block of the 64^3 grid.
  // Probes buried completely inside solid walls stay zeroed & frozen so they
  // never march out into the sky and leak bright light through walls.
  ivec3 base64 = ivec3(vx, vy, vz) * 2;
  vec3 airSum = vec3(0.0);
  float airCount = 0.0;
  for (int dz = 0; dz < 2; dz++) {
    for (int dy = 0; dy < 2; dy++) {
      for (int dx = 0; dx < 2; dx++) {
        ivec3 c64 = base64 + ivec3(dx, dy, dz);
        if (voxelAt(c64) == 0u) {
          airSum += vec3(c64) + 0.5;
          airCount += 1.0;
        }
      }
    }
  }
  if (airCount < 0.5) {
    // Fully buried probe: stays frozen and zeroed so it never leaks bright
    // light through walls, but during a rewind its count decays so a probe
    // that becomes air again after an edit can be re-traced.
    oCache = vec4(0.0, 0.0, 0.0, max(prev.a - uCacheRewind, 0.0));
    return;
  }

  vec3 cellSize = uGridSize / 64.0;
  vec3 center = (airSum / airCount) * cellSize;

  int frame = uFrameIndex < 0 ? 0 : uFrameIndex;
  gSeed = wangHash(
    uint(px.x) + uint(px.y) * 65537u + uint(frame) * 26699u + 7919u);

  // Per-probe ray throttling driven by accumulated sample count: young probes get
  // 4 rays, maturing probes 2, mature probes 1. Keep the sun-shadow budget
  // complete from the first trace: retrying every short-budget clear ray at
  // MAX_DDA_STEPS multiplies work across the entire 32^3 cache atlas.
  int rays = prev.a < 8.0 ? 4 : (prev.a < 24.0 ? 2 : 1);
  int radSteps = prev.a >= 4.0 ? 48 : 64;
  int shadowSteps = SUN_SHADOW_STEPS;
  bool useFeedback = prev.a >= 2.0;

  vec3 sum = vec3(0.0);
  for (int r = 0; r < 4; r++) {
    if (r >= rays) break;
    float u1 = rand01();
    float u2 = rand01();
    float z = u1 * 2.0 - 1.0;
    float phi = 2.0 * PI * u2;
    float sr = sqrt(max(1.0 - z * z, 0.0));
    vec3 dir = normalize(vec3(sr * cos(phi), z, sr * sin(phi)));
    sum += traceRadiance(center, dir, radSteps, shadowSteps, useFeedback);
  }

  vec3 newIrrad = sanitizeClamp(sum / float(rays), MAX_CACHE_RADIANCE);
  float newCount = prev.a + 1.0;
  vec3 blended = mix(prev.rgb, newIrrad, 1.0 / newCount);
  blended = sanitizeClamp(blended, MAX_CACHE_RADIANCE);
  float countOut = prev.a >= 0.0 ? newCount : 1.0;
  oCache = vec4(blended, countOut);
}
