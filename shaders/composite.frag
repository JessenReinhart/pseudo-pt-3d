#version 300 es
// Final composite: re-modulate albedo, ACES filmic tonemap, gamma, debug modes.
// uDebugMode: 0 full Pseudo-PT, 1 raw 1-SPP, 2 irradiance only, 3 normals,
//             4 linear depth, 5 DDA steps heatmap, 6 split raw | denoised,
//             7 world cache only, 8 cache convergence heatmap.
precision highp float;
precision highp int;

uniform sampler2D uDenoisedRadiance;
uniform sampler2D uRawRadiance;
uniform sampler2D uAlbedo;
uniform sampler2D uNormalDepth;
uniform sampler2D uWorldCache;
uniform int uDebugMode;
uniform float uSplitX;
uniform float uExposure;
uniform vec2 uResolution;
uniform vec3 uGridSize;
uniform vec3 uCamPos;
uniform mat4 uInvViewProj;
uniform float uMaxCacheSamples;

layout(location = 0) out vec4 oColor;

in vec2 vUv;

vec3 acesFilmic(vec3 x) {
  x = max(x, vec3(0.0));
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 toDisplay(vec3 linearColor) {
  vec3 c = linearColor * uExposure;
  c = acesFilmic(c);
  return pow(c, vec3(1.0 / 2.2));
}

vec3 sampleFinalColor(vec2 uv) {
  vec4 den = texture(uDenoisedRadiance, uv);
  vec4 alb = texture(uAlbedo, uv);
  bool direct = alb.a > 0.5; // sky or emissive: no albedo modulation
  vec3 lin = direct ? den.rgb : den.rgb * alb.rgb;
  return toDisplay(lin);
}

float fxaaLuma(vec3 c) {
  return dot(c, vec3(0.299, 0.587, 0.114));
}

// FXAA 3.11-lite: 5-tap contrast check + 2-tap edge blend + 4-tap fallback.
vec3 applyFXAA(vec2 uv, vec2 invRes) {
  vec3 rgbM = sampleFinalColor(uv);
  vec3 rgbNW = sampleFinalColor(uv + invRes * vec2(-1.0, -1.0));
  vec3 rgbNE = sampleFinalColor(uv + invRes * vec2(1.0, -1.0));
  vec3 rgbSW = sampleFinalColor(uv + invRes * vec2(-1.0, 1.0));
  vec3 rgbSE = sampleFinalColor(uv + invRes * vec2(1.0, 1.0));
  float lumaM = fxaaLuma(rgbM);
  float lumaNW = fxaaLuma(rgbNW);
  float lumaNE = fxaaLuma(rgbNE);
  float lumaSW = fxaaLuma(rgbSW);
  float lumaSE = fxaaLuma(rgbSE);
  float lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
  float lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
  float lumaRange = lumaMax - lumaMin;
  // Early-out: flat surfaces stay 100% sharp, saves bandwidth.
  if (lumaRange < max(0.04, lumaMax * 0.10)) {
    return rgbM;
  }
  vec2 dir = vec2(
    -((lumaNW + lumaNE) - (lumaSW + lumaSE)),
    ((lumaNW + lumaSW) - (lumaNE + lumaSE))
  );
  float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * 0.03125, 1.0 / 128.0);
  float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
  dir = clamp(dir * rcpDirMin, vec2(-4.0), vec2(4.0)) * invRes;
  vec3 rgbA = 0.5 * (
    sampleFinalColor(uv + dir * (1.0 / 3.0 - 0.5)) +
    sampleFinalColor(uv + dir * (2.0 / 3.0 - 0.5))
  );
  vec3 rgbB = rgbA * 0.5 + 0.25 * (
    sampleFinalColor(uv + dir * -0.5) +
    sampleFinalColor(uv + dir * 0.5)
  );
  float lumaB = fxaaLuma(rgbB);
  if ((lumaB < lumaMin) || (lumaB > lumaMax)) {
    return rgbA;
  }
  return rgbB;
}

vec3 heatmap(float t) {
  float x = clamp(t, 0.0, 1.0);
  vec3 c = mix(vec3(0.04, 0.05, 0.35), vec3(0.05, 0.75, 1.00), smoothstep(0.0, 0.35, x));
  c = mix(c, vec3(0.15, 0.95, 0.25), smoothstep(0.30, 0.60, x));
  c = mix(c, vec3(1.00, 0.92, 0.15), smoothstep(0.55, 0.80, x));
  c = mix(c, vec3(1.00, 0.12, 0.04), smoothstep(0.78, 1.00, x));
  return c;
}

// 256x128 RGBA16F atlas: 8x4 tiles of 32x32 probes over [0, uGridSize].
// Manual texelFetch trilinear so filtered lookups never bleed across tiles.
ivec2 worldCachePixel(ivec3 c) {
  int cx = clamp(c.x, 0, 31);
  int cy = clamp(c.y, 0, 31);
  int cz = clamp(c.z, 0, 31);
  int tileX = cz & 7;
  int tileY = cz >> 3;
  return ivec2(tileX * 32 + cx, tileY * 32 + cy);
}

vec4 sampleWorldCacheAt(vec3 worldPos) {
  vec3 q = clamp(worldPos / uGridSize * 32.0 - 0.5, vec3(0.0), vec3(31.0));
  ivec3 base = ivec3(floor(q));
  vec3 f = clamp(q - vec3(base), vec3(0.0), vec3(1.0));
  ivec3 b0 = base;
  vec4 acc = vec4(0.0);
  for (int dz = 0; dz < 2; dz++) {
    for (int dy = 0; dy < 2; dy++) {
      for (int dx = 0; dx < 2; dx++) {
        float wx = dx == 0 ? 1.0 - f.x : f.x;
        float wy = dy == 0 ? 1.0 - f.y : f.y;
        float wz = dz == 0 ? 1.0 - f.z : f.z;
        acc += texelFetch(uWorldCache, worldCachePixel(b0 + ivec3(dx, dy, dz)), 0)
          * (wx * wy * wz);
      }
    }
  }
  return acc;
}

vec3 reconstructRayDir(vec2 uv) {
  vec2 ndc = uv * 2.0 - 1.0;
  vec4 farPoint = uInvViewProj * vec4(ndc, 1.0, 1.0);
  vec3 farPos = farPoint.xyz / farPoint.w;
  return normalize(farPos - uCamPos);
}

// Convergence heatmap: dark blue = 0%, cyan -> amber = baking, emerald = 100% frozen.
vec3 convergenceHeatmap(float t) {
  float x = clamp(t, 0.0, 1.0);
  vec3 c = mix(vec3(0.03, 0.05, 0.28), vec3(0.05, 0.72, 1.00), smoothstep(0.0, 0.30, x));
  c = mix(c, vec3(1.00, 0.62, 0.14), smoothstep(0.28, 0.72, x));
  c = mix(c, vec3(0.10, 0.95, 0.48), smoothstep(0.86, 1.00, x));
  return c;
}

void main() {
  vec4 den = texture(uDenoisedRadiance, vUv);
  vec4 raw = texture(uRawRadiance, vUv);
  vec4 alb = texture(uAlbedo, vUv);
  vec4 nd = texture(uNormalDepth, vUv);

  float pxUv = fwidth(vUv.x);

  bool direct = alb.a > 0.5; // sky or emissive: no albedo modulation
  vec3 denLinear = direct ? den.rgb : den.rgb * alb.rgb;
  vec3 rawLinear = direct ? raw.rgb : raw.rgb * alb.rgb;

  vec3 outCol;

  if (uDebugMode == 0) {
    // Full Pseudo-PT: denoised + re-modulated + FXAA (zero extra FBO).
    vec2 safeRes = max(uResolution, vec2(1.0));
    outCol = applyFXAA(vUv, 1.0 / safeRes);
  } else if (uDebugMode == 1) {
    // Raw 1-SPP.
    outCol = toDisplay(rawLinear);
  } else if (uDebugMode == 2) {
    // Irradiance only (demodulated, no albedo).
    outCol = toDisplay(den.rgb);
  } else if (uDebugMode == 3) {
    // World-space normals in [0, 1].
    outCol = clamp(nd.rgb * 0.5 + 0.5, 0.0, 1.0);
  } else if (uDebugMode == 4) {
    // Linear hit distance (near = white, far = black, sky = dark blue).
    if (nd.a < 0.0) {
      outCol = vec3(0.02, 0.03, 0.05);
    } else {
      float dv = nd.a / (nd.a + 12.0);
      outCol = vec3(clamp(1.0 - dv, 0.0, 1.0));
    }
  } else if (uDebugMode == 5) {
    // DDA steps heatmap (alpha channel = steps / 128).
    outCol = heatmap(raw.a);
  } else if (uDebugMode == 6) {
    // Split screen: left raw 1-SPP, right denoised + FXAA, thin white divider.
    vec3 rawDisp = toDisplay(rawLinear);
    vec2 safeRes = max(uResolution, vec2(1.0));
    vec3 denDisp = applyFXAA(vUv, 1.0 / safeRes);
    outCol = vUv.x < uSplitX ? rawDisp : denDisp;
    float halfLine = max(pxUv * 1.5, 1e-5);
    if (abs(vUv.x - uSplitX) < halfLine) {
      outCol = vec3(1.0);
    }
  } else if (uDebugMode == 7) {
    // World Cache Only: demodulated cache irradiance at the hit surface.
    vec3 rd = reconstructRayDir(vUv);
    if (nd.a < 0.0) {
      outCol = toDisplay(vec3(0.015, 0.03, 0.06));
    } else {
      vec3 worldPos = uCamPos + rd * nd.a;
      outCol = toDisplay(sampleWorldCacheAt(worldPos).rgb);
    }
  } else if (uDebugMode == 8) {
    // Cache Convergence Heatmap: sampleCount / uMaxCacheSamples at hit worldPos.
    vec3 rd = reconstructRayDir(vUv);
    if (nd.a < 0.0) {
      outCol = vec3(0.015, 0.02, 0.04);
    } else {
      vec3 worldPos = uCamPos + rd * nd.a;
      float samples = sampleWorldCacheAt(worldPos).a;
      float t = clamp(samples / max(uMaxCacheSamples, 1.0), 0.0, 1.0);
      outCol = convergenceHeatmap(t);
    }
  } else {
    outCol = toDisplay(denLinear);
  }

  oColor = vec4(clamp(outCol, 0.0, 1.0), 1.0);
}
