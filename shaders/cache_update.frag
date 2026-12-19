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
precision highp float;
precision highp int;
precision highp usampler3D;

uniform highp usampler3D uVoxelGrid;
uniform sampler2D uPrevCache;
uniform vec3 uGridSize;
uniform vec3 uSunDir;
uniform float uSunIntensity;
uniform int uFrameIndex;
uniform float uMaxCacheSamples;

layout(location = 0) out vec4 oCache;

const float PI = 3.141592653589793;
const float INV_PI = 0.3183098861837907;
const float MAX_CACHE_RADIANCE = 3.5;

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
  if (m == 1u) return vec3(0.56, 0.58, 0.61);
  if (m == 2u) return vec3(0.68, 0.22, 0.14);
  if (m == 3u) return vec3(0.18, 0.50, 0.16);
  if (m == 4u) return vec3(0.14, 0.36, 0.72);
  if (m == 5u) return vec3(0.95, 0.74, 0.30);
  if (m == 6u) return vec3(1.00, 0.62, 0.26);
  if (m == 7u) return vec3(0.26, 0.84, 1.00);
  if (m == 8u) return vec3(0.86, 0.85, 0.82);
  return vec3(0.5);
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

vec3 skyWithSun(vec3 dir) {
  vec3 col = skyGradient(dir);
  vec3 sunDir = normalize(uSunDir);
  float sd = max(dot(normalize(dir), sunDir), 0.0);
  float disk = smoothstep(0.9994, 0.9997, sd);
  col += vec3(1.0, 0.90, 0.72) * uSunIntensity * 14.0 * disk;
  return col;
}

// ---------------------------------------------------------------------------
// Voxel DDA over the 64x64x64 grid. Advances to the next cell before testing
// (so rays starting on a surface or inside a solid never self-hit).
// escapeSolid lets probes buried inside geometry march out to the nearest
// exterior instead of reporting a spurious interior face; this keeps the
// trilinear field smooth and leak-free of pure-black interior probes.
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
  vec3 tMax;
  tMax.x = rd.x > 0.0 ? (float(cell.x + 1) - gp.x) * cellSize.x * invD.x
         : (rd.x < 0.0 ? (gp.x - float(cell.x)) * cellSize.x * (-invD.x) : 1e30);
  tMax.y = rd.y > 0.0 ? (float(cell.y + 1) - gp.y) * cellSize.y * invD.y
         : (rd.y < 0.0 ? (gp.y - float(cell.y)) * cellSize.y * (-invD.y) : 1e30);
  tMax.z = rd.z > 0.0 ? (float(cell.z + 1) - gp.z) * cellSize.z * invD.z
         : (rd.z < 0.0 ? (gp.z - float(cell.z)) * cellSize.z * (-invD.z) : 1e30);

  bool escaping = escapeSolid && voxelAt(cell) != 0u;
  float t = 0.0;
  vec3 normal = vec3(0.0, 1.0, 0.0);

  int limit = maxSteps < 1 ? 1 : maxSteps;
  for (int i = 0; i < limit; i++) {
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

bool isOccluded(vec3 ro, vec3 rd, int maxSteps) {
  HitInfo h = traceGrid(ro, rd, maxSteps, false);
  return h.t >= 0.0;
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
vec3 traceRadiance(vec3 ro, vec3 rd) {
  vec3 cellSize = uGridSize / 64.0;
  vec3 epsOff = cellSize * 0.05;

  HitInfo h = traceGrid(ro, rd, 64, false);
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

  // Direct Sun NEE (1 shadow ray, up to 48 steps), modulated by hit albedo.
  vec3 directDemod = vec3(0.0);
  vec3 L = normalize(uSunDir);
  float ndl = dot(n, L);
  if (ndl > 0.0) {
    if (!isOccluded(hp + n * epsOff, L, 48)) {
      directDemod += vec3(1.0, 0.94, 0.82) * uSunIntensity * INV_PI * ndl;
    }
  }

  // Energy-conserving multi-bounce feedback from the previous cache.
  vec3 feedback = sampleWorldCachePrev(hp + n * cellSize).rgb;

  vec3 contrib = albedo * directDemod + 0.45 * albedo * feedback;
  return sanitizeClamp(contrib, MAX_CACHE_RADIANCE);
}

void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  vec4 prev = texelFetch(uPrevCache, px, 0);

  // Semi-Baked Convergence Freeze: 0 rays traced once converged.
  if (prev.a >= uMaxCacheSamples) {
    oCache = prev;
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
    oCache = vec4(0.0, 0.0, 0.0, uMaxCacheSamples);
    return;
  }

  vec3 cellSize = uGridSize / 64.0;
  vec3 center = (airSum / airCount) * cellSize;

  int frame = uFrameIndex < 0 ? 0 : uFrameIndex;
  gSeed = wangHash(
    uint(px.x) + uint(px.y) * 65537u + uint(frame) * 26699u + 7919u);

  // 4 random (uniform sphere) directions per frame for clean, fast convergence.
  vec3 sum = vec3(0.0);
  for (int r = 0; r < 4; r++) {
    float u1 = rand01();
    float u2 = rand01();
    float z = u1 * 2.0 - 1.0;
    float phi = 2.0 * PI * u2;
    float sr = sqrt(max(1.0 - z * z, 0.0));
    vec3 dir = normalize(vec3(sr * cos(phi), z, sr * sin(phi)));
    sum += traceRadiance(center, dir);
  }

  vec3 newIrrad = sanitizeClamp(sum * 0.25, MAX_CACHE_RADIANCE);
  float newCount = prev.a + 1.0;
  vec3 blended = mix(prev.rgb, newIrrad, 1.0 / newCount);
  blended = sanitizeClamp(blended, MAX_CACHE_RADIANCE);
  float countOut = prev.a >= 0.0 ? newCount : 1.0;
  oCache = vec4(blended, countOut);
}
