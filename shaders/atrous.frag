#version 300 es
// 3x3 edge-stopping A-Trous wavelet denoiser (dilated by uStepSize).
// Kernel is separable [1/4, 1/2, 1/4] outer product:
//   corners 1/16, edges 1/8, center 1/4.
// The center tap seeds sumK/wsum so the loop only visits neighbors, and the
// albedo texture is only read once (center) for the emissive early-out.
// Filters demodulated irradiance only; sky and emissive pixels pass through.
// Preserves the alpha channel (DDA step count).
precision highp float;
precision highp int;

uniform sampler2D uInputRadiance;
uniform sampler2D uNormalDepth;
uniform sampler2D uAlbedo;
uniform vec2 uResolution;
uniform int uStepSize;
uniform float uPhiColor;
uniform float uPhiDepth;

layout(location = 0) out vec4 oFiltered;

in vec2 vUv;

const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);
float luma(vec3 c) { return dot(max(c, vec3(0.0)), LUMA); }
vec3 toKaris(vec3 c) { return max(c, vec3(0.0)) / (1.0 + luma(c)); }
vec3 fromKaris(vec3 c) { return max(c, vec3(0.0)) / max(1.0 - luma(c), 0.04); }

void main() {
  vec4 center = texture(uInputRadiance, vUv);
  vec4 cND = texture(uNormalDepth, vUv);
  vec4 cAlb = texture(uAlbedo, vUv);
  float centerDepth = cND.a;

  // Skip sky and emissive pixels. This is the only albedo fetch in the shader.
  if (centerDepth < 0.0 || cAlb.a > 0.5) {
    oFiltered = center;
    return;
  }

  vec3 cn = cND.rgb;
  float cnLen = length(cn);
  vec3 centerNormal = cnLen > 1e-5 ? (cn / cnLen) : vec3(0.0, 1.0, 0.0);
  vec3 centerK = toKaris(center.rgb);
  float cLumK = luma(centerK);

  vec2 texel = 1.0 / uResolution;
  int stepInt = uStepSize < 1 ? 1 : uStepSize;
  vec2 stepUv = texel * float(stepInt);

  // Seed with the center tap (kernel weight 1/4); the loop adds neighbors only.
  vec3 sumK = centerK * 0.25;
  float wsum = 0.25;

  // Wide dilated passes (step >= 4) are bandwidth-bound and already smooth:
  // keep only the 4 cardinal taps, dropping the diagonals.
  bool wide = stepInt >= 4;

  for (int i = 0; i < 8; i++) {
    if (wide && i >= 4) break;
    // i 0..3: cardinal (+x, -x, +y, -y); i 4..7: diagonal (+x+y, -x+y, +x-y, -x-y).
    int k = i & 3;
    bool diag = i >= 4;
    float sx = (k == 0) ? 1.0 : ((k == 1) ? -1.0 : 0.0);
    float sy = (k == 2) ? 1.0 : ((k == 3) ? -1.0 : 0.0);
    if (diag) {
      sx = (k == 0 || k == 2) ? 1.0 : -1.0;
      sy = (k == 0 || k == 1) ? 1.0 : -1.0;
    }
    float baseW = diag ? 0.0625 : 0.125;

    vec2 uv = vUv + vec2(sx, sy) * stepUv;
    vec4 sND = texture(uNormalDepth, uv);
    if (sND.a < 0.0) continue; // never pull sky radiance into diffuse irradiance

    vec3 sK = toKaris(texture(uInputRadiance, uv).rgb);

    vec3 sN = sND.rgb;
    float sLen = length(sN);
    vec3 nrm = sLen > 1e-5 ? (sN / sLen) : vec3(0.0, 1.0, 0.0);

    // Fast squared smooth remap replacing pow(nd, 16+): 0 below 0.85, 1 at 1.
    float nd = clamp(dot(centerNormal, nrm), 0.0, 1.0);
    float wn = clamp((nd - 0.85) / 0.15, 0.0, 1.0);
    wn *= wn;

    float relD = abs(sND.a - centerDepth) / max(centerDepth * 0.15, 0.25);
    float wd = exp(-relD * max(uPhiDepth, 0.1));

    float sLumK = luma(sK);
    float wc = exp(-abs(sLumK - cLumK) / max(uPhiColor, 0.15));

    float w = baseW * wn * wd * wc;
    sumK += sK * w;
    wsum += w;
  }

  vec3 result = wsum > 1e-6 ? fromKaris(sumK / wsum) : center.rgb;
  oFiltered = vec4(result, center.a);
}
