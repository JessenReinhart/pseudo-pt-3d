#version 300 es
// Temporal accumulation / reprojection pass.
// History count is stored raw (float, 1..128) in every channel of oHistory.r,
// read back from uPrevHistory.r on the next frame.
precision highp float;
precision highp int;

uniform sampler2D uCurrRadiance;
uniform sampler2D uCurrNormalDepth;
uniform sampler2D uPrevRadiance;
uniform sampler2D uPrevNormalDepth;
uniform sampler2D uPrevHistory;
uniform mat4 uInvViewProj;
uniform mat4 uPrevViewProj;
uniform vec3 uCamPos;
uniform vec2 uResolution;
uniform float uTemporalAlpha;
uniform int uCameraMoved;
uniform int uEnableTemporal;

layout(location = 0) out vec4 oAccumRadiance;
layout(location = 1) out vec4 oHistory;

in vec2 vUv;

// Reinhard/Karis tone compression: maps HDR radiance into a bounded range
// (luma -> [0, 1)) so local variance statistics and clamps stay well behaved
// for unbounded 1-SPP firefly samples.
float luma(vec3 c) { return dot(max(c, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722)); }
vec3 toKaris(vec3 c) { return max(c, vec3(0.0)) / (1.0 + luma(c)); }
vec3 fromKaris(vec3 c) { return max(c, vec3(0.0)) / max(1.0 - luma(c), 0.04); }

void main() {
  vec4 currRad = texture(uCurrRadiance, vUv);
  vec4 currND = texture(uCurrNormalDepth, vUv);
  float currDepth = currND.a;

  // Temporal disabled or primary ray hit the sky: pass through.
  if (uEnableTemporal == 0 || currDepth < 0.0) {
    oAccumRadiance = currRad;
    oHistory = vec4(1.0, 1.0, 1.0, 1.0);
    return;
  }

  float currNLen = length(currND.rgb);
  vec3 currNormal = currNLen > 1e-5 ? (currND.rgb / currNLen) : vec3(0.0, 1.0, 0.0);

  // 3x3 neighborhood in Karis space, gated by normal and relative depth so
  // only samples on the same surface contribute. Provides muK/sigmaK for
  // firefly clamping plus spatialAvg (the same-surface mean) which is used
  // to pre-fill newly revealed (disoccluded) pixels.
  vec2 texel = 1.0 / uResolution;
  vec3 sumK = vec3(0.0);
  vec3 sum2K = vec3(0.0);
  float cntK = 0.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 suv = vUv + vec2(float(x), float(y)) * texel;
      vec4 nd = texture(uCurrNormalDepth, suv);
      if (nd.a < 0.0) continue; // sky neighbor
      vec3 n = nd.rgb;
      float nl = length(n);
      n = nl > 1e-5 ? n / nl : vec3(0.0, 1.0, 0.0);
      if (dot(currNormal, n) < 0.85) continue;
      if (abs(nd.a - currDepth) / max(currDepth, 0.25) > 0.12) continue;
      vec3 sK = toKaris(texture(uCurrRadiance, suv).rgb);
      sumK += sK;
      sum2K += sK * sK;
      cntK += 1.0;
    }
  }
  vec3 muK = toKaris(currRad.rgb);
  vec3 sigmaK = vec3(0.0);
  vec3 spatialAvg = currRad.rgb;
  if (cntK > 0.5) {
    float invCnt = 1.0 / cntK;
    muK = sumK * invCnt;
    vec3 e2K = sum2K * invCnt;
    sigmaK = sqrt(max(e2K - muK * muK, vec3(0.0)));
    spatialAvg = fromKaris(muK);
  }

  // Reconstruct world position from current depth and camera.
  vec2 ndc = vUv * 2.0 - 1.0;
  vec4 farH = uInvViewProj * vec4(ndc, 1.0, 1.0);
  vec3 farPos = farH.xyz / farH.w;
  vec3 rayDir = normalize(farPos - uCamPos);
  vec3 worldPos = uCamPos + rayDir * currDepth;

  // Reproject into the previous frame.
  vec4 prevClip = uPrevViewProj * vec4(worldPos, 1.0);
  vec2 prevUv = vec2(0.5);
  bool valid = prevClip.w > 1e-5;
  if (valid) {
    prevUv = (prevClip.xy / prevClip.w) * 0.5 + 0.5;
    valid = prevUv.x >= 0.0 && prevUv.x <= 1.0 && prevUv.y >= 0.0 && prevUv.y <= 1.0;
  }

  vec4 prevRad = vec4(0.0);
  float prevHist = 0.0;

  if (valid) {
    vec4 prevND = texture(uPrevNormalDepth, prevUv);
    prevRad = texture(uPrevRadiance, prevUv);
    prevHist = texture(uPrevHistory, prevUv).r;

    float prevDepth = prevND.a;
    vec3 prevNormal = prevND.rgb;

    if (prevDepth < 0.0) valid = false;
    if (dot(currNormal, prevNormal) < 0.85) valid = false;
    float relDepth = abs(currDepth - prevDepth) / max(currDepth, 0.1);
    if (relDepth > 0.08) valid = false;
    if (!(prevHist >= 1.0) || prevHist > 128.5) valid = false;
    // Reject non-finite / negative history (NaN fails the >= test).
    if (!(prevRad.r >= 0.0 && prevRad.g >= 0.0 && prevRad.b >= 0.0)) valid = false;
  }

  // Pre-clamp the current 1-SPP sample while the camera moves, in Karis
  // space against the same-surface neighborhood, so isolated fireflies are
  // suppressed before they can enter the history buffer. The spatialAvg
  // ceiling catches spikes that inflate sigmaK enough to pass the clamp.
  vec3 currRgb = currRad.rgb;
  if (uCameraMoved == 1) {
    vec3 loK = max(muK - 2.0 * sigmaK, vec3(0.0));
    vec3 hiK = muK + 1.8 * sigmaK;
    vec3 clampedK = clamp(toKaris(currRgb), loK, hiK);
    vec3 ceilRgb = max(spatialAvg * 2.2, vec3(0.35));
    currRgb = min(fromKaris(clampedK), ceilRgb);
  }

  vec3 accumRgb;
  float newHist;

  if (!valid) {
    // Disocclusion pre-fill: emit the clean same-surface 3x3 average
    // instead of the raw noisy sample (kills sparkling on moving edges).
    accumRgb = spatialAvg;
    newHist = 1.0;
  } else {
    prevHist = clamp(prevHist, 1.0, 128.0);
    newHist = prevHist + 1.0;
    if (newHist > 128.0) newHist = 128.0;

    vec3 histRgb = prevRad.rgb;

    if (uCameraMoved == 1) {
      // Softer history clamp: wider bounds than the current-sample clamp
      // so legitimately revealed detail survives while stale outliers go.
      vec3 loK = max(muK - 2.6 * sigmaK, vec3(0.0));
      vec3 hiK = muK + 2.6 * sigmaK;
      histRgb = fromKaris(clamp(toKaris(histRgb), loK, hiK));
    }

    float alpha;
    if (uCameraMoved == 1) {
      float alphaBase = min(uTemporalAlpha, 0.14);
      alpha = clamp(max(alphaBase, 1.0 / newHist), 0.08, 1.0);
    } else {
      alpha = clamp(1.0 / newHist, 0.0, 1.0);
    }
    accumRgb = mix(histRgb, currRgb, alpha);
  }

  // Keep the DDA step alpha channel from the current frame (not blended).
  oAccumRadiance = vec4(accumRgb, currRad.a);
  oHistory = vec4(newHist, newHist, newHist, newHist);
}
