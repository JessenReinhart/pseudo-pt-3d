#version 300 es
// Pseudo Path Tracer core (1 SPP per frame, voxel DDA, NEE + GI).
//
// Conventions:
//   - Voxel grid is a 64x64x64 R8UI texture covering world box [0, uGridSize].
//     cellSize = uGridSize / 64.0, cell = floor(worldPos / cellSize).
//   - Material ids: 0 air, 1 stone, 2 red brick, 3 green moss, 4 blue tile,
//     5 gold metal, 6 warm emissive crystal, 7 cyan emissive crystal, 8 white plaster.
//   - oRadiance.rgb holds DEMODULATED light for non-emissive primary hits
//     (outgoing radiance / albedo, i.e. "irradiance") so composite can do
//     albedo * denoised. Sky and emissive hits store direct radiance.
//   - oRadiance.a = clamp(steps / 128, 0, 1) for the DDA heatmap / denoiser.
//   - oNormalDepth = vec4(worldNormal, linearHitDistance) or depth -1 for sky.
//   - oAlbedo = vec4(albedo, 1.0 if sky/emissive else 0.0).
precision highp float;
precision highp int;
precision highp usampler3D;

uniform highp usampler3D uVoxelGrid;
uniform vec3 uGridSize;
uniform vec2 uResolution;
uniform vec3 uCamPos;
uniform mat4 uInvViewProj;
uniform vec3 uSunDir;
uniform float uSunIntensity;
uniform vec3 uDynamicLightPos;
uniform vec3 uDynamicLightColor;
uniform int uFrameIndex;
uniform int uBounces;
uniform sampler2D uWorldCache;
uniform int uUseWorldCache;
uniform float uWorldCacheStrength;
uniform float uMaxCacheSamples;

layout(location = 0) out vec4 oRadiance;
layout(location = 1) out vec4 oNormalDepth;
layout(location = 2) out vec4 oAlbedo;

in vec2 vUv;

const float PI = 3.141592653589793;
const float INV_PI = 0.3183098861837907;
const float MAX_BOUNCE_RADIANCE = 6.5;  // diffuse firefly cap
const float MAX_METAL_RADIANCE = 10.0;  // mirrored gold keeps its highlights
const float SUN_ANGLE = 0.035; // angular radius of jittered sun disk (radians)
const int MAX_DDA_STEPS = 192; // 64+64+64 cell crossings covers full diagonal
const int PRIMARY_STEPS = 160; // primary camera rays
const int BOUNCE_STEPS = 96;   // shadow + indirect GI rays
const int FG_STEPS = 22;       // short-range final gather into frozen world cache

// ---------------------------------------------------------------------------
// RNG: Wang hash stream seeded per pixel / per frame for light sampling.
// ---------------------------------------------------------------------------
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
  return float(gSeed) * 2.3283064365386963e-10; // 1 / 2^32
}

// Halton radical inverse, used for the per-frame uniform sub-pixel offset.
float halton(int index, int base) {
  float f = 1.0;
  float r = 0.0;
  int i = index;
  for (int k = 0; k < 16; k++) {
    if (i <= 0) break;
    f /= float(base);
    r += f * float(i % base);
    i /= base;
  }
  return r;
}

vec2 halton23(int index) {
  return vec2(halton(index, 2), halton(index, 3));
}

// ---------------------------------------------------------------------------
// Voxel traversal: Amanatides & Woo 3D DDA with ray-AABB slab entry test.
// ---------------------------------------------------------------------------
struct HitInfo {
  float t;
  vec3 normal;
  uint mat;
  int steps;
  ivec3 cell;
};

float invAxis(float d) {
  if (abs(d) < 1e-8) {
    return d >= 0.0 ? 1e8 : -1e8;
  }
  return 1.0 / d;
}

HitInfo traceGrid(vec3 ro, vec3 rd, float maxDist, int maxSteps) {
  HitInfo h;
  h.t = -1.0;
  h.normal = vec3(0.0);
  h.mat = 0u;
  h.steps = 0;
  h.cell = ivec3(0);

  vec3 cellSize = uGridSize / 64.0;
  vec3 invD = vec3(invAxis(rd.x), invAxis(rd.y), invAxis(rd.z));

  // Slab intersection against [0, uGridSize].
  vec3 t0 = (vec3(0.0) - ro) * invD;
  vec3 t1 = (uGridSize - ro) * invD;
  vec3 tmn = min(t0, t1);
  vec3 tmx = max(t0, t1);
  float tEnter = max(max(tmn.x, tmn.y), tmn.z);
  float tExit = min(min(tmx.x, tmx.y), tmx.z);
  if (tExit < max(tEnter, 0.0)) return h;

  float tStart = max(tEnter, 0.0);
  if (tStart > maxDist) return h;

  vec3 pStart = ro + rd * (tStart + 1e-4);
  ivec3 cell = ivec3(floor(pStart / cellSize));
  cell = clamp(cell, ivec3(0), ivec3(63));

  ivec3 stepDir;
  stepDir.x = rd.x > 0.0 ? 1 : (rd.x < 0.0 ? -1 : 0);
  stepDir.y = rd.y > 0.0 ? 1 : (rd.y < 0.0 ? -1 : 0);
  stepDir.z = rd.z > 0.0 ? 1 : (rd.z < 0.0 ? -1 : 0);

  vec3 tDelta = abs(cellSize * invD);

  vec3 bound = vec3(cell) * cellSize;
  bound.x += stepDir.x > 0 ? cellSize.x : 0.0;
  bound.y += stepDir.y > 0 ? cellSize.y : 0.0;
  bound.z += stepDir.z > 0 ? cellSize.z : 0.0;
  vec3 tMax = (bound - ro) * invD;
  if (stepDir.x == 0) tMax.x = 1e30;
  if (stepDir.y == 0) tMax.y = 1e30;
  if (stepDir.z == 0) tMax.z = 1e30;

  float t = tStart;
  vec3 normal = -rd; // fallback when the ray starts inside a solid voxel

  int stepLimit = maxSteps < 1 ? 1 : (maxSteps > MAX_DDA_STEPS ? MAX_DDA_STEPS : maxSteps);
  for (int i = 0; i < stepLimit; i++) {
    if (cell.x < 0 || cell.x > 63 || cell.y < 0 || cell.y > 63 || cell.z < 0 || cell.z > 63) break;

    uint mat = texelFetch(uVoxelGrid, cell, 0).r;
    h.steps = i + 1;
    if (mat != 0u) {
      h.t = t;
      h.normal = normal;
      h.mat = mat;
      h.cell = cell;
      return h;
    }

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

    if (t > tExit || t > maxDist) break;
  }

  return h;
}

bool isOccluded(vec3 ro, vec3 rd, float maxDist, int maxSteps) {
  HitInfo h = traceGrid(ro, rd, maxDist, maxSteps);
  return h.t >= 0.0;
}

// ---------------------------------------------------------------------------
// Analytical voxel ambient occlusion (zero extra rays).
// Samples the 8 neighbors in the plane of the hit face and bilinearly
// interpolates the classic 4-corner voxel AO across the face.
// ---------------------------------------------------------------------------
float voxelSolid(ivec3 c) {
  if (c.x < 0 || c.x > 63 || c.y < 0 || c.y > 63 || c.z < 0 || c.z > 63) return 0.0;
  uint m = texelFetch(uVoxelGrid, c, 0).r;
  // Air and emissive crystals do not cast dark AO.
  if (m == 0u || m == 6u || m == 7u) return 0.0;
  return 1.0;
}

float aoCorner(float s1, float s2, float c) {
  return (s1 + s2 > 1.5) ? 0.25 : 1.0 - (s1 + s2 + c) * 0.22;
}

float computeVoxelAO(ivec3 cell, vec3 normal, vec3 localFrac) {
  ivec3 n = ivec3(round(normal));
  if (n.x == 0 && n.y == 0 && n.z == 0) n = ivec3(0, 1, 0);

  ivec3 t1;
  ivec3 t2;
  float u;
  float v;
  if (n.y != 0) {
    t1 = ivec3(1, 0, 0);
    t2 = ivec3(0, 0, 1);
    u = localFrac.x;
    v = localFrac.z;
  } else if (n.x != 0) {
    t1 = ivec3(0, 0, 1);
    t2 = ivec3(0, 1, 0);
    u = localFrac.z;
    v = localFrac.y;
  } else {
    t1 = ivec3(1, 0, 0);
    t2 = ivec3(0, 1, 0);
    u = localFrac.x;
    v = localFrac.y;
  }

  ivec3 base = cell + n;
  float sN = voxelSolid(base + t2);
  float sS = voxelSolid(base - t2);
  float sE = voxelSolid(base + t1);
  float sW = voxelSolid(base - t1);
  float cNE = voxelSolid(base + t1 + t2);
  float cNW = voxelSolid(base - t1 + t2);
  float cSE = voxelSolid(base + t1 - t2);
  float cSW = voxelSolid(base - t1 - t2);

  float aSW = aoCorner(sS, sW, cSW);
  float aSE = aoCorner(sS, sE, cSE);
  float aNW = aoCorner(sN, sW, cNW);
  float aNE = aoCorner(sN, sE, cNE);

  float fu = smoothstep(0.0, 1.0, u);
  float fv = smoothstep(0.0, 1.0, v);
  float aoS = mix(aSW, aSE, fu);
  float aoN = mix(aNW, aNE, fu);
  float ao = mix(aoS, aoN, fv);
  return clamp(ao, 0.28, 1.0);
}

// ---------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------
vec3 matAlbedo(uint m) {
  if (m == 1u) return vec3(0.56, 0.58, 0.61); // stone
  if (m == 2u) return vec3(0.68, 0.22, 0.14); // red brick
  if (m == 3u) return vec3(0.18, 0.50, 0.16); // green moss
  if (m == 4u) return vec3(0.14, 0.36, 0.72); // blue tile
  if (m == 5u) return vec3(0.95, 0.74, 0.30); // gold metal
  if (m == 6u) return vec3(1.00, 0.62, 0.26); // warm crystal
  if (m == 7u) return vec3(0.26, 0.84, 1.00); // cyan crystal
  if (m == 8u) return vec3(0.86, 0.85, 0.82); // white plaster
  return vec3(0.5);
}

vec3 matEmission(uint m) {
  if (m == 6u) return vec3(1.00, 0.58, 0.22) * 6.0;
  if (m == 7u) return vec3(0.22, 0.80, 1.00) * 5.5;
  return vec3(0.0);
}

bool isEmissive(uint m) {
  return m == 6u || m == 7u;
}

bool isMetal(uint m) {
  return m == 5u;
}

// ---------------------------------------------------------------------------
// Procedural sky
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
  col += vec3(1.0, 0.58, 0.28) * pow(sd, 6.0) * 0.22;  // wide warm glow
  col += vec3(1.0, 0.78, 0.48) * pow(sd, 48.0) * 0.45; // inner halo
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
// Sampling helpers
// ---------------------------------------------------------------------------
float sceneEps() {
  float ext = max(uGridSize.x, max(uGridSize.y, uGridSize.z));
  return 0.0005 * (ext > 4.0 ? ext : 4.0);
}

// Duff et al. branchless orthonormal basis around a unit normal.
void buildBasis(vec3 n, out vec3 t, out vec3 b) {
  float s = n.z >= 0.0 ? 1.0 : -1.0;
  float a = -1.0 / (s + n.z);
  float bb = n.x * n.y * a;
  t = vec3(1.0 + s * n.x * n.x * a, s * bb, -s * n.x);
  b = vec3(bb, s + n.y * n.y * a, -n.y);
}

vec3 sampleSunDir() {
  vec3 s = normalize(uSunDir);
  vec3 t;
  vec3 b;
  buildBasis(s, t, b);
  float r1 = rand01();
  float r2 = rand01();
  float phi = 2.0 * PI * r1;
  float r = sqrt(r2) * SUN_ANGLE;
  return normalize(s + t * (cos(phi) * r) + b * (sin(phi) * r));
}

// ---------------------------------------------------------------------------
// World-space radiance cache sampling (256x128 RGBA16F atlas: 8x4 tiles of
// 32x32 probes covering [0, uGridSize]). Manual texelFetch trilinear so the
// LINEAR-filtered atlas never bleeds across tile boundaries.
// .rgb = demodulated indirect irradiance, .a = accumulated sample count.
// ---------------------------------------------------------------------------
ivec2 worldCachePixel(ivec3 c) {
  int cx = clamp(c.x, 0, 31);
  int cy = clamp(c.y, 0, 31);
  int cz = clamp(c.z, 0, 31);
  int tileX = cz & 7;
  int tileY = cz >> 3;
  return ivec2(tileX * 32 + cx, tileY * 32 + cy);
}

vec4 sampleWorldCache(vec3 worldPos) {
  vec3 q = clamp(worldPos / uGridSize * 32.0 - 0.5, vec3(0.0), vec3(31.0));
  ivec3 base = ivec3(floor(q));
  vec3 f = clamp(q - vec3(base), vec3(0.0), vec3(1.0));
  ivec3 b0 = base;
  vec4 acc = vec4(0.0);
  float wSum = 0.0;
  for (int dz = 0; dz < 2; dz++) {
    for (int dy = 0; dy < 2; dy++) {
      for (int dx = 0; dx < 2; dx++) {
        float wx = dx == 0 ? 1.0 - f.x : f.x;
        float wy = dy == 0 ? 1.0 - f.y : f.y;
        float wz = dz == 0 ? 1.0 - f.z : f.z;
        float w = wx * wy * wz;
        vec4 s = texelFetch(uWorldCache, worldCachePixel(b0 + ivec3(dx, dy, dz)), 0);
        // Ignore zeroed solid-wall probes so walls neither darken nor leak sky.
        float valid = (s.r + s.g + s.b) > 1e-5 ? 1.0 : 0.0;
        acc += s * (w * valid);
        wSum += w * valid;
      }
    }
  }
  return wSum > 1e-4 ? acc / wSum : vec4(0.0);
}

bool cellSolid(ivec3 c) {
  if (c.x < 0 || c.x > 63 || c.y < 0 || c.y > 63 || c.z < 0 || c.z > 63) return false;
  return texelFetch(uVoxelGrid, c, 0).r != 0u;
}

vec3 cosineHemisphere(vec3 n) {
  float r1 = rand01();
  float r2 = rand01();
  float phi = 2.0 * PI * r1;
  float r = sqrt(r2);
  vec3 t;
  vec3 b;
  buildBasis(n, t, b);
  vec3 dir = t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - r2));
  return normalize(dir);
}

// ---------------------------------------------------------------------------
// Direct lighting (NEE) for diffuse surfaces. Returns L_o / albedo.
// ---------------------------------------------------------------------------
vec3 evalDirectLight(vec3 p, vec3 n) {
  vec3 result = vec3(0.0);
  float eps = sceneEps();

  // Soft sun: jitter direction within a small cone, then shadow ray.
  vec3 L = sampleSunDir();
  float ndl = dot(n, L);
  if (ndl > 0.0) {
    if (!isOccluded(p + n * eps, L, 1e9, BOUNCE_STEPS)) {
      result += vec3(1.0, 0.94, 0.82) * uSunIntensity * INV_PI * ndl;
    }
  }

  // Dynamic point light: shadowed, softened inverse square falloff.
  if (length(uDynamicLightColor) > 0.001) {
    vec3 toLight = uDynamicLightPos - p;
    float d2 = dot(toLight, toLight);
    float dist = sqrt(d2);
    if (dist > 1e-4) {
      vec3 dl = toLight / dist;
      float dndl = dot(n, dl);
      if (dndl > 0.0) {
        float maxDist = dist - eps * 2.0;
        if (maxDist > 0.0 && !isOccluded(p + n * eps, dl, maxDist, BOUNCE_STEPS)) {
          float atten = 1.0 / (0.5 + d2 * 0.12);
          result += uDynamicLightColor * atten * INV_PI * dndl;
        }
      }
    }
  }

  return result;
}

// Mirror highlight from the moving point light on gold (not in the environment map).
vec3 evalMetalDynamicGlint(vec3 p, vec3 n, vec3 viewDir) {
  vec3 result = vec3(0.0);
  if (length(uDynamicLightColor) > 0.001) {
    float eps = sceneEps();
    vec3 R = reflect(viewDir, n);
    vec3 toLight = uDynamicLightPos - p;
    float d2 = dot(toLight, toLight);
    float dist = sqrt(d2);
    if (dist > 1e-4) {
      vec3 dl = toLight / dist;
      float sd = max(dot(R, dl), 0.0);
      float glint = pow(sd, 48.0);
      if (glint > 0.001) {
        float maxDist = dist - eps * 2.0;
        if (maxDist > 0.0 && !isOccluded(p + n * eps, dl, maxDist, BOUNCE_STEPS)) {
          float atten = 1.0 / (0.5 + d2 * 0.12);
          result += uDynamicLightColor * atten * glint * 0.6;
        }
      }
    }
  }
  return result;
}

// ---------------------------------------------------------------------------
// Indirect GI: cosine-weighted diffuse bounces, mirror reflection for gold.
// Returns incoming radiance at the primary hit, including NEE at each bounce.
// ---------------------------------------------------------------------------
vec3 evalIndirectLight(vec3 origin, vec3 normal, vec3 viewDir, bool metalStart) {
  vec3 accum = vec3(0.0);
  vec3 throughput = vec3(1.0);
  vec3 curOrigin = origin;
  vec3 curNormal = normal;
  vec3 curView = viewDir;
  bool curMetal = metalStart;
  float eps = sceneEps();

  int maxBounces = uBounces < 1 ? 1 : (uBounces > 3 ? 3 : uBounces);
  float radianceCap = metalStart ? MAX_METAL_RADIANCE : MAX_BOUNCE_RADIANCE;

  for (int b = 0; b < 3; b++) {
    if (b >= maxBounces) break;

    vec3 dir;
    if (curMetal) {
      dir = normalize(reflect(curView, curNormal));
    } else {
      dir = cosineHemisphere(curNormal);
    }

    vec3 rayOrigin = curOrigin + curNormal * eps;
    HitInfo h = traceGrid(rayOrigin, dir, 1e9, BOUNCE_STEPS);

    if (h.t < 0.0) {
      // Exclude the sun disk for diffuse rays (already handled by NEE);
      // keep it for mirror chains so gold shows a sharp sun reflection.
      accum += throughput * (curMetal ? skyWithSun(dir) : skyGradient(dir));
      break;
    }

    vec3 hp = rayOrigin + dir * h.t;
    uint hm = h.mat;

    if (isEmissive(hm)) {
      // Clamp emissive hits on diffuse bounces so a single 1-SPP sample does
      // not sparkle against bright crystals.
      vec3 em = curMetal ? matEmission(hm) : min(matEmission(hm), vec3(7.0));
      accum += throughput * em;
      break;
    }

    vec3 hn = normalize(h.normal);

    if (isMetal(hm)) {
      throughput *= matAlbedo(hm);
      curOrigin = hp;
      curNormal = hn;
      curView = dir;
      curMetal = true;
    } else {
      throughput *= matAlbedo(hm);
      curOrigin = hp;
      curNormal = hn;
      curView = dir;
      curMetal = false;
      accum += throughput * evalDirectLight(hp, hn);
    }

    if (max(throughput.r, max(throughput.g, throughput.b)) < 0.01) break;
    accum = min(accum, vec3(radianceCap));
  }

  return min(accum, vec3(radianceCap));
}

// Metallic single-reflection path for the world cache mode: 1 sharp mirror
// ray, then instant multi-bounce irradiance from the cache at diffuse hits.
vec3 evalMetalCached(vec3 origin, vec3 normal, vec3 viewDir) {
  float eps = sceneEps();
  vec3 R = normalize(reflect(viewDir, normal));
  vec3 rayOrigin = origin + normal * eps;
  HitInfo h = traceGrid(rayOrigin, R, 1e9, BOUNCE_STEPS);

  if (h.t < 0.0) return skyWithSun(R);
  vec3 hp = rayOrigin + R * h.t;
  uint hm = h.mat;
  if (isEmissive(hm)) return min(matEmission(hm), vec3(MAX_METAL_RADIANCE));

  vec3 albedo2 = matAlbedo(hm);
  vec3 hn = normalize(h.normal);
  if (isMetal(hm)) {
    // Secondary mirror: fall back to the reflected sky (keeps gold gold).
    return albedo2 * skyWithSun(R) * 0.85;
  }

  vec3 cellSize = uGridSize / 64.0;
  vec3 direct2 = evalDirectLight(hp, hn);
  vec3 cached = sampleWorldCache(hp + hn * cellSize * 1.15).rgb * uWorldCacheStrength;
  return albedo2 * clamp(direct2 + cached, vec3(0.0), vec3(MAX_BOUNCE_RADIANCE));
}

// Hybrid Final Gather: 1 short live cosine-hemisphere bounce (22 DDA steps)
// terminated into the frozen World-Space Radiance Cache for bounces 2..inf.
// Preserves crisp local color bleeding, crystal glow, and bounce shadows while
// keeping deep multi-bounce GI 0-ray free.
vec3 evalDiffuseFinalGather(vec3 origin, vec3 normal) {
  float eps = sceneEps();
  vec3 cellSize = uGridSize / 64.0;
  vec3 dir = cosineHemisphere(normal);
  vec3 rayOrigin = origin + normal * eps;
  HitInfo h = traceGrid(rayOrigin, dir, 1e9, FG_STEPS);

  if (h.t < 0.0) {
    // Exited the 64^3 world cleanly into open sky.
    if (h.steps < FG_STEPS) {
      return skyGradient(dir);
    }
    // Exceeded short-range budget inside the world: read far-field frozen cache.
    vec3 farPos = rayOrigin + dir * (16.0 * cellSize.x);
    if (any(lessThan(farPos, vec3(0.0))) || any(greaterThan(farPos, uGridSize))) {
      return skyGradient(dir);
    }
    vec4 farCache = sampleWorldCache(farPos);
    return min(farCache.rgb * uWorldCacheStrength, vec3(MAX_BOUNCE_RADIANCE));
  }

  vec3 hp = rayOrigin + dir * h.t;
  uint hm = h.mat;
  if (isEmissive(hm)) {
    return min(matEmission(hm), vec3(7.0));
  }

  vec3 hn = normalize(h.normal);
  vec3 albedo2 = matAlbedo(hm);
  vec3 direct2 = isMetal(hm) ? vec3(0.0) : evalDirectLight(hp, hn);
  vec3 cached2 = sampleWorldCache(hp + hn * cellSize * 1.15).rgb * uWorldCacheStrength;
  return min(albedo2 * (direct2 + cached2), vec3(MAX_BOUNCE_RADIANCE));
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
void main() {
  int frame = uFrameIndex < 0 ? 0 : uFrameIndex;
  gSeed = wangHash(
    uint(gl_FragCoord.x) +
    uint(gl_FragCoord.y) * 65537u +
    uint(frame) * 26699u +
    1u
  );

  // Uniform per-frame Halton(2,3) sub-pixel jitter cycling over 8 frames:
  // every pixel of a frame shares the same offset, so voxel edges reproject
  // cleanly in time instead of shimmering.
  int jitterIdx = frame & 7;
  vec2 jitterPx = (halton23(jitterIdx) - 0.5) * 0.8;
  vec2 uv = (gl_FragCoord.xy + jitterPx) / uResolution;
  vec2 ndc = uv * 2.0 - 1.0;
  vec4 farPoint = uInvViewProj * vec4(ndc, 1.0, 1.0);
  vec3 farPos = farPoint.xyz / farPoint.w;
  vec3 rd = normalize(farPos - uCamPos);
  vec3 ro = uCamPos;

  HitInfo hit = traceGrid(ro, rd, 1e9, PRIMARY_STEPS);
  float stepsNorm = clamp(float(hit.steps) / 128.0, 0.0, 1.0);

  vec3 outRadiance = vec3(0.0);
  vec3 outAlbedo = vec3(1.0);
  float outAlbedoFlag = 1.0;
  vec3 outNormal = vec3(0.0);
  float outDepth = -1.0;

  if (hit.t < 0.0) {
    // Primary ray missed the grid: procedural sky + visible sun disk.
    outRadiance = skyWithSun(rd);
  } else {
    vec3 p = ro + rd * hit.t;
    vec3 n = normalize(hit.normal);
    uint mat = hit.mat;

    outNormal = n;
    outDepth = hit.t;

    if (isEmissive(mat)) {
      outRadiance = matEmission(mat);
    } else {
      vec3 albedo = matAlbedo(mat);
      bool metal = isMetal(mat);
      bool useCache = uUseWorldCache == 1;

      vec3 cellSize = uGridSize / 64.0;
      vec3 localFrac = clamp(p / cellSize - vec3(hit.cell), 0.0, 1.0);
      float voxelAO = computeVoxelAO(hit.cell, n, localFrac);

      vec3 direct = vec3(0.0);
      if (metal) {
        direct += evalMetalDynamicGlint(p, n, rd);
      } else {
        direct += evalDirectLight(p, n);
      }
      vec3 indirect;
      if (useCache) {
        // Hybrid Final Gather + Semi-Baked World Cache:
        // 1 short live bounce (22 DDA steps) for natural local color bleed,
        // crystal glow, and bounce shadows, terminated into the frozen World
        // Cache for 0-ray multi-bounce GI (bounces 2..inf).
        indirect = metal
          ? evalMetalCached(p, n, rd)
          : evalDiffuseFinalGather(p, n);
      } else {
        indirect = evalIndirectLight(p, n, rd, metal);
      }

      // Noise-free AO: deep shade in creases, crisp contact shadows in corners.
      direct *= mix(0.72, 1.0, voxelAO);
      indirect *= mix(0.38, 1.0, voxelAO);

      float radianceCap = metal ? MAX_METAL_RADIANCE : MAX_BOUNCE_RADIANCE;
      vec3 stored = clamp(direct + indirect, vec3(0.0), vec3(radianceCap));

      outRadiance = stored;
      outAlbedo = albedo;
      outAlbedoFlag = 0.0;
    }
  }

  oRadiance = vec4(outRadiance, stepsNorm);
  oNormalDepth = vec4(outNormal, outDepth);
  oAlbedo = vec4(outAlbedo, outAlbedoFlag);
}
