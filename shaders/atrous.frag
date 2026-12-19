#version 300 es
// 3x3 edge-stopping A-Trous wavelet denoiser (9 taps, dilated by uStepSize).
// Kernel is separable [1/4, 1/2, 1/4] outer product:
//   corners 1/16, edges 1/8, center 1/4.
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
uniform float uPhiNormal;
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

  // Skip sky and emissive pixels.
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

  vec3 sumK = vec3(0.0);
  float wsum = 0.0;

  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 uv = vUv + vec2(float(x), float(y)) * stepUv;
      vec4 s = texture(uInputRadiance, uv);
      vec3 sK = toKaris(s.rgb);
      vec4 sND = texture(uNormalDepth, uv);
      vec4 sAlb = texture(uAlbedo, uv);

      float w = ((x == 0) ? 0.5 : 0.25) * ((y == 0) ? 0.5 : 0.25);

      if (sND.a < 0.0 || sAlb.a > 0.5) {
        w = 0.0; // never pull sky or emissive radiance into diffuse irradiance
      }

      if (w > 0.0) {
        vec3 sN = sND.rgb;
        float sLen = length(sN);
        vec3 nrm = sLen > 1e-5 ? (sN / sLen) : vec3(0.0, 1.0, 0.0);

        float nd = clamp(dot(centerNormal, nrm), 0.0, 1.0);
        float wn = pow(nd, max(uPhiNormal, 16.0));

        float relD = abs(sND.a - centerDepth) / max(centerDepth * 0.15, 0.25);
        float wd = exp(-relD * max(uPhiDepth, 0.1));

        float sLumK = luma(sK);
        float wc = exp(-abs(sLumK - cLumK) / max(uPhiColor, 0.15));

        w *= wn * wd * wc;
      }

      sumK += sK * w;
      wsum += w;
    }
  }

  vec3 result = wsum > 1e-6 ? fromKaris(sumK / wsum) : center.rgb;
  oFiltered = vec4(result, center.a);
}
