#version 300 es
// Pseudo Path Tracer core (1 SPP per frame, hierarchical voxel DDA, NEE + GI).
//
// Conventions:
//   - Voxel grid is a 64x64x64 R8UI texture covering world box [0, uGridSize].
//     cellSize = uCellSize (= uGridSize / 64.0), cell = floor(worldPos / cellSize).
//   - Occupancy grid is a 16x16x16 R8UI usampler3D (one flag per 4x4x4 macro
//     cell). Empty macro cells are leapt analytically in the DDA.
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
precision highp sampler3D;

uniform highp usampler3D uVoxelGrid;
uniform highp usampler3D uOccupancyGrid;
uniform sampler3D uWorldCache;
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
uniform int uUseWorldCache;
uniform float uWorldCacheStrength;
uniform float uMaxCacheSamples;
uniform float uCellSize;
uniform float uSceneEps;
uniform sampler2D uTexWall;
uniform sampler2D uTexFloor;
uniform sampler2D uTexCeiling;
uniform int uUseTextures;

layout(location = 0) out vec4 oRadiance;
layout(location = 1) out vec4 oNormalDepth;
layout(location = 2) out vec4 oAlbedo;

in vec2 vUv;

const float PI = 3.141592653589793;
const float INV_PI = 0.3183098861837907;
const float MAX_BOUNCE_RADIANCE = 6.5;  // diffuse firefly cap
const float MAX_METAL_RADIANCE = 10.0;  // mirrored gold keeps its highlights
const float SUN_ANGLE = 0.035; // angular radius of jittered sun disk (radians)
const int MAX_DDA_STEPS = 256; // 64+64+64 cell crossings covers full diagonal
const int PRIMARY_STEPS = 160; // primary camera rays
const int BOUNCE_STEPS = 96;   // indirect GI rays
const int SHADOW_STEPS = 160;  // point-light / glint shadow rays
const int SUN_SHADOW_STEPS = 192; // 64^3 grid diagonal: 189 crossings + start cell
const int FG_STEPS = 22;       // short-range final gather into frozen world cache
// Sun rays travel to the edge of the full grid. Give them a complete budget
// up front instead of repeatedly tracing 72/48 steps and then retrying 256.
const int SUN_PRIMARY_STEPS = SUN_SHADOW_STEPS;
const int SUN_SECONDARY_STEPS = SUN_SHADOW_STEPS;
const ivec3 GRID_HI = ivec3(63);

// R2 low-discrepancy sequence constants.
const float R2_X = 0.7548776662;
const float R2_Y = 0.5698402910;

// Halton(2, 3) sequence for the per-frame uniform sub-pixel offset.
const vec2 HALTON_8[8] = vec2[8](
  vec2(0.0, 0.0),
  vec2(0.5, 0.3333333333),
  vec2(0.25, 0.6666666667),
  vec2(0.75, 0.1111111111),
  vec2(0.125, 0.4444444444),
  vec2(0.625, 0.7777777778),
  vec2(0.375, 0.2222222222),
  vec2(0.875, 0.5555555556)
);

// Material palette indexed directly by material id (0..8).
const vec3 PALETTE[9] = vec3[9](
  vec3(0.50, 0.50, 0.50), // 0 air fallback
  vec3(0.56, 0.58, 0.61), // 1 stone
  vec3(0.68, 0.22, 0.14), // 2 red brick
  vec3(0.18, 0.50, 0.16), // 3 green moss
  vec3(0.14, 0.36, 0.72), // 4 blue tile
  vec3(0.95, 0.74, 0.30), // 5 gold metal
  vec3(1.00, 0.62, 0.26), // 6 warm crystal
  vec3(0.26, 0.84, 1.00), // 7 cyan crystal
  vec3(0.86, 0.85, 0.82)  // 8 white plaster
);

// ---------------------------------------------------------------------------
// RNG: Interleaved Gradient Noise spatially, R2-rotated per frame.
// ---------------------------------------------------------------------------
int gFrame = 0;
float gSampleCounter = 0.0;

float ign(vec2 p) {
  return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

float rand01() {
  gSampleCounter += 1.0;
  float n = gSampleCounter;
  float ignVal = ign(gl_FragCoord.xy + vec2(n * 5.588238, n * 1.713604));
  return fract(ignVal + R2_X * float(gFrame & 1023) + R2_Y * n);
}

// ---------------------------------------------------------------------------
// Uniform helpers (fall back to grid-derived values when unset).
// ---------------------------------------------------------------------------
float cellSizeF() {
  return uCellSize > 0.0 ? uCellSize : uGridSize.x / 64.0;
}

float sceneEps() {
  if (uSceneEps > 0.0) return uSceneEps;
  float ext = max(uGridSize.x, max(uGridSize.y, uGridSize.z));
  return 0.0005 * (ext > 4.0 ? ext : 4.0);
}

// ---------------------------------------------------------------------------
// Voxel traversal: Amanatides & Woo 3D DDA with 2-level occupancy leap.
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

vec3 gridTMax(vec3 ro, ivec3 cell, ivec3 stepDir, vec3 cellSize, vec3 invD) {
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

HitInfo traceGrid(vec3 ro, vec3 rd, float maxDist, int maxSteps) {
  HitInfo h;
  h.t = -1.0;
  h.normal = vec3(0.0);
  h.mat = 0u;
  h.steps = 0;
  h.cell = ivec3(0);

  vec3 cellSize = vec3(cellSizeF());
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
  ivec3 cell = clamp(ivec3(floor(pStart / cellSize)), ivec3(0), GRID_HI);

  ivec3 stepDir = ivec3(
    rd.x > 0.0 ? 1 : (rd.x < 0.0 ? -1 : 0),
    rd.y > 0.0 ? 1 : (rd.y < 0.0 ? -1 : 0),
    rd.z > 0.0 ? 1 : (rd.z < 0.0 ? -1 : 0));

  vec3 tDelta = abs(cellSize * invD);
  vec3 tMax = gridTMax(ro, cell, stepDir, cellSize, invD);

  float t = tStart;
  vec3 normal = -rd; // fallback when the ray starts inside a solid voxel

  int stepLimit = maxSteps < 1 ? 1 : (maxSteps > MAX_DDA_STEPS ? MAX_DDA_STEPS : maxSteps);
  for (int i = 0; i < MAX_DDA_STEPS; i++) {
    if (i >= stepLimit) break;
    if (any(lessThan(cell, ivec3(0))) || any(greaterThan(cell, GRID_HI))) break;

    uint mat = texelFetch(uVoxelGrid, cell, 0).r;
    h.steps = i + 1;
    if (mat != 0u) {
      h.t = t;
      h.normal = normal;
      h.mat = mat;
      h.cell = cell;
      return h;
    }

    // 2-level hierarchy: an empty 4x4x4 macro cell lets the ray leap directly
    // to the next macro boundary, skipping up to 4 fine cells per axis.
    ivec3 occCell = cell >> 2;
    uint occ = texelFetch(uOccupancyGrid, occCell, 0).r;
    if (occ == 0u) {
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

      if (tLeap > tExit || tLeap > maxDist) break;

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
      if (any(lessThan(newCell, ivec3(0))) || any(greaterThan(newCell, GRID_HI))) break;

      t = tLeap;
      cell = newCell;
      tMax = gridTMax(ro, cell, stepDir, cellSize, invD);
      if (axis == 0) {
        normal = vec3(stepDir.x > 0 ? -1.0 : 1.0, 0.0, 0.0);
      } else if (axis == 1) {
        normal = vec3(0.0, stepDir.y > 0 ? -1.0 : 1.0, 0.0);
      } else {
        normal = vec3(0.0, 0.0, stepDir.z > 0 ? -1.0 : 1.0);
      }
      continue;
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

// Inline occlusion loop (no HitInfo copy, same 2-level leap).
// Returns 1.0 occluded, 0.0 resolved clear (grid exited or maxDist passed),
// -1.0 only when the loop budget ran out while the ray was still in bounds and
// before maxDist. Callers must retry at full budget on -1.0 and fail closed if
// it is still unresolved; treating -1.0 as clear leaks light through walls.
float isOccluded(vec3 ro, vec3 rd, float maxDist, int maxSteps) {
  vec3 cellSize = vec3(cellSizeF());
  vec3 invD = vec3(invAxis(rd.x), invAxis(rd.y), invAxis(rd.z));

  vec3 t0 = (vec3(0.0) - ro) * invD;
  vec3 t1 = (uGridSize - ro) * invD;
  vec3 tmn = min(t0, t1);
  vec3 tmx = max(t0, t1);
  float tEnter = max(max(tmn.x, tmn.y), tmn.z);
  float tExit = min(min(tmx.x, tmx.y), tmx.z);
  if (tExit < max(tEnter, 0.0)) return 0.0;

  float tStart = max(tEnter, 0.0);
  if (tStart > maxDist) return 0.0;

  vec3 pStart = ro + rd * (tStart + 1e-4);
  ivec3 cell = clamp(ivec3(floor(pStart / cellSize)), ivec3(0), GRID_HI);

  ivec3 stepDir = ivec3(
    rd.x > 0.0 ? 1 : (rd.x < 0.0 ? -1 : 0),
    rd.y > 0.0 ? 1 : (rd.y < 0.0 ? -1 : 0),
    rd.z > 0.0 ? 1 : (rd.z < 0.0 ? -1 : 0));

  vec3 tDelta = abs(cellSize * invD);
  vec3 tMax = gridTMax(ro, cell, stepDir, cellSize, invD);
  float t = tStart;

  int stepLimit = maxSteps < 1 ? 1 : (maxSteps > MAX_DDA_STEPS ? MAX_DDA_STEPS : maxSteps);
  for (int i = 0; i < MAX_DDA_STEPS; i++) {
    // Resolve exits first, then inspect the current cell before the budget.
    // A blocker reached on the final allowed step is still a definite hit.
    if (any(lessThan(cell, ivec3(0))) || any(greaterThan(cell, GRID_HI))) return 0.0;
    if (t >= tExit || t >= maxDist) return 0.0;
    if (texelFetch(uVoxelGrid, cell, 0).r != 0u) return 1.0;
    // Still in bounds, before maxDist, and not a blocker: genuinely unresolved.
    if (i >= stepLimit) return -1.0;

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
      if (tLeap >= tExit || tLeap >= maxDist) return 0.0;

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
      if (any(lessThan(newCell, ivec3(0))) || any(greaterThan(newCell, GRID_HI))) return 0.0;

      t = tLeap;
      cell = newCell;
      tMax = gridTMax(ro, cell, stepDir, cellSize, invD);
      continue;
    }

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

    if (t >= tExit || t >= maxDist) return 0.0;
  }

  // Also resolve the final cell if the hard implementation ceiling is hit.
  if (any(lessThan(cell, ivec3(0))) || any(greaterThan(cell, GRID_HI))) return 0.0;
  if (t >= tExit || t >= maxDist) return 0.0;
  if (texelFetch(uVoxelGrid, cell, 0).r != 0u) return 1.0;
  return -1.0; // loop cap reached before resolution: caller retries at full budget
}

// Shared direct-light visibility policy. Retries an unresolved trace once at
// MAX_DDA_STEPS and fails closed: -1.0 after retry counts as shadowed.
// Returns 1.0 visible, 0.0 blocked or unresolved.
float shadowVisibility(vec3 ro, vec3 rd, float maxDist, int maxSteps) {
  float occ = isOccluded(ro, rd, maxDist, maxSteps);
  if (occ < 0.0) occ = isOccluded(ro, rd, maxDist, MAX_DDA_STEPS);
  return (occ >= 0.0 && occ < 0.5) ? 1.0 : 0.0;
}

// ---------------------------------------------------------------------------
// Analytical voxel ambient occlusion (zero extra rays), distance gated.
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

float computeVoxelAO(ivec3 cell, vec3 normal, vec3 localFrac, float hitT) {
  if (hitT > 28.0) return 1.0; // far field: skip AO entirely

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

  if (hitT > 14.0) {
    // Mid field: 4 side taps only, no corner interpolation.
    float side = (sN + sS + sE + sW) * 0.25;
    return clamp(1.0 - side * 0.42, 0.28, 1.0);
  }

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
  return PALETTE[int(min(m, 8u))];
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
// Primary-hit surface texturing (face-axis tiling, 0.25 = 1 tile per 4 voxels)
// ---------------------------------------------------------------------------
vec2 faceUV(vec3 p, vec3 n, float cellSize) {
  vec3 voxP = p / max(cellSize, 1e-4);
  vec3 an = abs(n);
  if (an.y >= an.x && an.y >= an.z) return voxP.xz * 0.25;
  if (an.x >= an.z) return voxP.zy * 0.25;
  return voxP.xy * 0.25;
}

vec3 applyPrimaryTexture(vec3 albedo, uint mat, vec3 p, vec3 n, float cellSize) {
  if (uUseTextures != 1) return albedo;
  vec2 uv = faceUV(p, n, cellSize);
  if (mat == 1u) {
    // STONE: concrete walls read clearly under GI.
    vec3 tw = texture(uTexWall, uv).rgb;
    return mix(albedo, albedo * tw * 2.1, 0.85);
  }
  if (mat == 4u) {
    // BLUE_TILE: industrial slate concrete + grate floor slab, tinted blue.
    vec3 tf = texture(uTexFloor, uv).rgb;
    float lum = dot(tf, vec3(0.333333));
    vec3 slate = vec3(lum) * 1.15;
    vec3 tinted = mix(slate, tf * albedo * 2.6, 0.45);
    return mix(albedo, tinted, 0.72);
  }
  if (mat == 5u) {
    // GOLD_METAL: brushed riveted steel for bulkheads and crates.
    vec3 tc = texture(uTexCeiling, uv).rgb;
    return mix(albedo, tc * vec3(1.15, 1.10, 1.02) * 1.25, 0.65);
  }
  if (mat == 8u) {
    // WHITE_PLASTER: subtle concrete detail.
    vec3 tw = texture(uTexWall, uv).rgb;
    return mix(albedo, albedo * (0.65 + tw * 0.7), 0.5);
  }
  return albedo;
}

// ---------------------------------------------------------------------------
// Procedural sky (merged: single normalize(dir), optional sun disk)
// ---------------------------------------------------------------------------
vec3 skyColor(vec3 dir, bool withSun) {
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
  col *= 1.1;
  if (withSun) {
    float disk = smoothstep(0.9994, 0.9997, sd);
    col += vec3(1.0, 0.90, 0.72) * uSunIntensity * 14.0 * disk;
  }
  return col;
}

vec3 skyGradient(vec3 dir) {
  return skyColor(dir, false);
}

vec3 skyWithSun(vec3 dir) {
  return skyColor(dir, true);
}

// ---------------------------------------------------------------------------
// Sampling helpers
// ---------------------------------------------------------------------------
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
// Hardware-filtered 3D world radiance cache (32x32x32 RGBA16F sampler3D).
// One LINEAR texture() lookup replaces the old 8-tap texelFetch trilinear.
// Probe centers sit at (i + 0.5) * gridSize / 32, which maps worldPos /
// uGridSize directly onto texel-center coordinates.
// .rgb = demodulated indirect irradiance, .a = accumulated sample count.
// ---------------------------------------------------------------------------
vec4 sampleWorldCache(vec3 worldPos) {
  vec3 uvw = clamp(worldPos / uGridSize, vec3(0.0), vec3(1.0));
  return texture(uWorldCache, uvw);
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
vec3 evalDirectLight(vec3 p, vec3 n, int sunSteps) {
  vec3 result = vec3(0.0);
  float eps = sceneEps();

  // Soft sun: skip all sun visibility work when the sun is off.
  if (uSunIntensity > 0.0) {
    vec3 L = sampleSunDir();
    float ndl = dot(n, L);
    if (ndl > 0.0) {
      if (shadowVisibility(p + n * eps, L, 1e9, sunSteps) > 0.5) {
        result += vec3(1.0, 0.94, 0.82) * uSunIntensity * INV_PI * ndl;
      }
    }
  }

  // Dynamic point light: contribution-gated shadow ray, distance-capped steps.
  if (length(uDynamicLightColor) > 0.001) {
    vec3 toLight = uDynamicLightPos - p;
    float d2 = dot(toLight, toLight);
    float dist = sqrt(d2);
    if (dist > 1e-4) {
      vec3 dl = toLight / dist;
      float dndl = dot(n, dl);
      if (dndl > 0.0) {
        float atten = 1.0 / (0.5 + d2 * 0.12);
        if (atten * dndl > 0.004) {
          float maxDist = dist - eps * 2.0;
          if (maxDist > 0.0) {
            // Fast-path cap 160; unresolved rays retry with MAX_DDA_STEPS.
            // 1.8 covers the worst-case sqrt(3) diagonal crossing rate, so a
            // normal clear ray resolves in one trace.
            int shadowSteps = int(dist / cellSizeF() * 1.8) + 8;
            shadowSteps = shadowSteps > SHADOW_STEPS ? SHADOW_STEPS : shadowSteps;
            if (shadowVisibility(p + n * eps, dl, maxDist, shadowSteps) > 0.5) {
              result += uDynamicLightColor * atten * INV_PI * dndl;
            }
          }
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
        if (maxDist > 0.0 && shadowVisibility(p + n * eps, dl, maxDist, SHADOW_STEPS) > 0.5) {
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
      // Secondary NEE only for the first two indirect bounces.
      if (b < 2) {
        accum += throughput * evalDirectLight(hp, hn, SUN_SECONDARY_STEPS);
      }
    }

    float tpMax = max(throughput.r, max(throughput.g, throughput.b));
    if (tpMax < 0.04) break;
    // Russian roulette once throughput is low (never on the first bounce).
    if (b >= 1 && tpMax < 0.25) {
      float p = max(tpMax, 0.04);
      if (rand01() > p) break;
      throughput /= p;
    }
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

  vec3 cellSize = vec3(cellSizeF());
  vec3 direct2 = evalDirectLight(hp, hn, SUN_SECONDARY_STEPS);
  vec3 cached = sampleWorldCache(hp + hn * cellSize * 1.15).rgb * uWorldCacheStrength;
  return albedo2 * clamp(direct2 + cached, vec3(0.0), vec3(MAX_BOUNCE_RADIANCE));
}

// Hybrid Final Gather: 1 short live cosine-hemisphere bounce (22 DDA steps)
// terminated into the frozen World-Space Radiance Cache for bounces 2..inf.
vec3 evalDiffuseFinalGather(vec3 origin, vec3 normal) {
  float eps = sceneEps();
  vec3 cellSize = vec3(cellSizeF());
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
  vec3 direct2 = isMetal(hm) ? vec3(0.0) : evalDirectLight(hp, hn, SUN_SECONDARY_STEPS);
  vec3 cached2 = sampleWorldCache(hp + hn * cellSize * 1.15).rgb * uWorldCacheStrength;
  return min(albedo2 * (direct2 + cached2), vec3(MAX_BOUNCE_RADIANCE));
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
void main() {
  int frame = uFrameIndex < 0 ? 0 : uFrameIndex;
  gFrame = frame;
  gSampleCounter = 0.0;

  // Uniform per-frame Halton(2,3) sub-pixel jitter cycling over 8 frames:
  // every pixel of a frame shares the same offset, so voxel edges reproject
  // cleanly in time instead of shimmering.
  int jitterIdx = frame & 7;
  vec2 jitterPx = (HALTON_8[jitterIdx] - 0.5) * 0.8;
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
      vec3 cellSize = vec3(cellSizeF());
      albedo = applyPrimaryTexture(albedo, mat, p, n, cellSize.x);
      vec3 localFrac = clamp(p / cellSize - vec3(hit.cell), 0.0, 1.0);
      float voxelAO = computeVoxelAO(hit.cell, n, localFrac, hit.t);

      vec3 direct = vec3(0.0);
      if (metal) {
        direct += evalMetalDynamicGlint(p, n, rd);
      } else {
        direct += evalDirectLight(p, n, SUN_PRIMARY_STEPS);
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
