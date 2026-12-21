#version 300 es
// Final composite: re-modulate albedo, ACES filmic tonemap, gamma, debug modes.
// uDebugMode: 0 full Pseudo-PT, 1 raw 1-SPP, 2 irradiance only, 3 normals,
//             4 linear depth, 5 DDA steps heatmap, 6 split raw | denoised,
//             7 world cache only, 8 cache convergence heatmap.
precision highp float;
precision highp int;
precision highp sampler3D;

uniform sampler2D uDenoisedRadiance;
uniform sampler2D uRawRadiance;
uniform sampler2D uAlbedo;
uniform sampler2D uNormalDepth;
// Bound in engine.js to the 32x32x32 RGBA16F cacheTex3D (TEXTURE_3D, LINEAR).
uniform sampler3D uWorldCache;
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

const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);

vec3 acesFilmic(vec3 x) {
  x = max(x, vec3(0.0));
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// Fast sqrt-based sRGB OETF: x^(1/2.2) approximated by sqrt with a small
// linear correction. Max error ~0.01 display units, no pow().
vec3 fastGamma(vec3 c) {
  vec3 s = sqrt(max(c, vec3(0.0)));
  return clamp(s * (1.0 + 0.15 * (1.0 - s)), 0.0, 1.0);
}

// ACES + gamma applied exactly once per final pixel.
vec3 toDisplay(vec3 linearColor) {
  return fastGamma(acesFilmic(linearColor * uExposure));
}

// Linear remodulated radiance (denoised * albedo unless sky/emissive).
vec3 sampleLinear(vec2 uv) {
  vec4 den = texture(uDenoisedRadiance, uv);
  vec4 alb = texture(uAlbedo, uv);
  return alb.a > 0.5 ? den.rgb : den.rgb * alb.rgb;
}

// Bounded, monotonic luma for edge detection; keeps FXAA in linear space.
float fxaaLuma(vec3 c) {
  float l = dot(max(c, vec3(0.0)), LUMA);
  return l / (1.0 + l);
}

// FXAA 3.11-lite in linear radiance. rgbM is the already-fetched center color
// (no double fetch); the result stays linear and is tonemapped once by caller.
vec3 applyFXAA(vec2 uv, vec2 invRes, vec3 rgbM) {
  vec3 rgbNW = sampleLinear(uv + invRes * vec2(-1.0, -1.0));
  vec3 rgbNE = sampleLinear(uv + invRes * vec2(1.0, -1.0));
  vec3 rgbSW = sampleLinear(uv + invRes * vec2(-1.0, 1.0));
  vec3 rgbSE = sampleLinear(uv + invRes * vec2(1.0, 1.0));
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
    sampleLinear(uv + dir * (1.0 / 3.0 - 0.5)) +
    sampleLinear(uv + dir * (2.0 / 3.0 - 0.5))
  );
  vec3 rgbB = rgbA * 0.5 + 0.25 * (
    sampleLinear(uv + dir * -0.5) +
    sampleLinear(uv + dir * 0.5)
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

// Hardware-filtered 32^3 RGBA16F world cache (TEXTURE_3D, LINEAR). Probe
// centres sit at (i + 0.5) / 32, so worldPos / uGridSize maps directly onto
// the [0, 1] texture volume; one texture() fetch replaces the 8-tap trilinear.
vec4 sampleWorldCacheAt(vec3 worldPos) {
  vec3 uvw = clamp(worldPos / uGridSize, vec3(0.0), vec3(1.0));
  return texture(uWorldCache, uvw);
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

  bool direct = alb.a > 0.5; // sky or emissive: no albedo modulation
  vec3 denLinear = direct ? den.rgb : den.rgb * alb.rgb;
  vec3 rawLinear = direct ? raw.rgb : raw.rgb * alb.rgb;

  vec3 outCol;

  if (uDebugMode == 0) {
    // Full Pseudo-PT: denoised + re-modulated + FXAA (zero extra FBO).
    // denLinear is the already-fetched center, so FXAA never re-reads vUv.
    vec2 safeRes = max(uResolution, vec2(1.0));
    outCol = toDisplay(applyFXAA(vUv, 1.0 / safeRes, denLinear));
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
    // fwidth only lives here so modes 0-5, 7, 8 skip derivative setup.
    float pxUv = fwidth(vUv.x);
    vec3 rawDisp = toDisplay(rawLinear);
    vec2 safeRes = max(uResolution, vec2(1.0));
    vec3 denDisp = toDisplay(applyFXAA(vUv, 1.0 / safeRes, denLinear));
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
