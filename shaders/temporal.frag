#version 300 es
// Temporal accumulation / reprojection pass.
// History count is stored raw (float, 1..128) in oHistory.r, read back from
// uPrevHistory.r on the next frame. The other channels are constant padding so
// the output is valid for both R16F and RGBA16F history targets.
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

// Unified geometric rejection thresholds shared by the history accept test
// and the neighborhood statistics gather.
const float NORMAL_ACCEPT = 0.90;
const float NORMAL_STATS = 0.80;
const float REL_DEPTH = 0.10;
const float DEPTH_FLOOR = 0.10;

// Reinhard/Karis tone compression: maps HDR radiance into a bounded range
// (luma -> [0, 1)) so local variance statistics and clamps stay well behaved
// for unbounded 1-SPP firefly samples.
float luma(vec3 c) { return dot(max(c, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722)); }
vec3 toKaris(vec3 c) { return max(c, vec3(0.0)) / (1.0 + luma(c)); }
vec3 fromKaris(vec3 c) { return max(c, vec3(0.0)) / max(1.0 - luma(c), 0.04); }

// YCoCg: luma in .x, chroma in .y/.z (may be negative). Lifting the variance
// statistics into this space lets chroma use tighter bounds than luma, which
// kills colored fireflies/ghosting without dulling brightness.
vec3 toYCoCg(vec3 c) {
  return vec3(
    dot(c, vec3(0.25, 0.5, 0.25)),
    dot(c, vec3(0.5, 0.0, -0.5)),
    dot(c, vec3(-0.25, 0.5, -0.25))
  );
}
vec3 fromYCoCg(vec3 c) {
  return vec3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

// Variance clipping in YCoCg (of Karis-compressed radiance). yScale bounds the
// luma channel, cScale bounds both chroma channels (tighter by design).
vec3 clampYCoCg(vec3 rgb, vec3 mu, vec3 sigma, float yScale, float cScale) {
  vec3 ycc = toYCoCg(toKaris(rgb));
  vec3 lo = mu - vec3(yScale, cScale, cScale) * sigma;
  vec3 hi = mu + vec3(yScale, cScale, cScale) * sigma;
  lo.x = max(lo.x, 0.0);
  hi.x = max(hi.x, 0.0);
  return fromKaris(fromYCoCg(clamp(ycc, lo, hi)));
}

void main() {
  vec4 currRad = texture(uCurrRadiance, vUv);
  vec4 currND = texture(uCurrNormalDepth, vUv);
  float currDepth = currND.a;

  // Temporal disabled or primary ray hit the sky: pass through.
  if (uEnableTemporal == 0 || currDepth < 0.0) {
    oAccumRadiance = currRad;
    oHistory = vec4(1.0, 0.0, 0.0, 1.0);
    return;
  }

  float currNLen = length(currND.rgb);
  vec3 currNormal = currNLen > 1e-5 ? (currND.rgb / currNLen) : vec3(0.0, 1.0, 0.0);

  // 5-tap cross neighborhood (center + 4 cardinal) in YCoCg/Karis space,
  // gated by normal and relative depth so only same-surface samples contribute.
  // Provides muY/sigmaY for variance clipping plus spatialAvg (same-surface
  // mean) used to pre-fill newly revealed (disoccluded) pixels.
  vec2 texel = 1.0 / uResolution;
  vec3 centerY = toYCoCg(toKaris(currRad.rgb));
  vec3 sumY = centerY;
  vec3 sum2Y = centerY * centerY;
  float cnt = 1.0;

  // Loop over the 4 cardinal neighbors using index arithmetic (no arrays).
  for (int i = 0; i < 4; i++) {
    // i = 0: +x, 1: -x, 2: +y, 3: -y
    float sx = (i == 0) ? 1.0 : ((i == 1) ? -1.0 : 0.0);
    float sy = (i == 2) ? 1.0 : ((i == 3) ? -1.0 : 0.0);
    vec2 suv = vUv + vec2(sx, sy) * texel;
    vec4 nd = texture(uCurrNormalDepth, suv);
    if (nd.a < 0.0) continue; // sky neighbor
    vec3 n = nd.rgb;
    float nl = length(n);
    n = nl > 1e-5 ? n / nl : vec3(0.0, 1.0, 0.0);
    if (dot(currNormal, n) < NORMAL_STATS) continue;
    if (abs(nd.a - currDepth) / max(currDepth, DEPTH_FLOOR) > REL_DEPTH) continue;
    vec3 sY = toYCoCg(toKaris(texture(uCurrRadiance, suv).rgb));
    sumY += sY;
    sum2Y += sY * sY;
    cnt += 1.0;
  }

  float invCnt = 1.0 / cnt;
  vec3 muY = sumY * invCnt;
  vec3 sigmaY = sqrt(max(sum2Y * invCnt - muY * muY, vec3(0.0)));
  vec3 spatialAvg = fromKaris(fromYCoCg(muY));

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
    float pnl = length(prevNormal);
    if (pnl > 1e-5) prevNormal /= pnl;

    if (prevDepth < 0.0) valid = false;
    if (dot(currNormal, prevNormal) < NORMAL_ACCEPT) valid = false;
    float relDepth = abs(currDepth - prevDepth) / max(currDepth, DEPTH_FLOOR);
    if (relDepth > REL_DEPTH) valid = false;
    if (!(prevHist >= 1.0) || prevHist > 128.5) valid = false;
    // Reject non-finite / negative history (NaN fails the >= test).
    if (!(prevRad.r >= 0.0 && prevRad.g >= 0.0 && prevRad.b >= 0.0)) valid = false;
  }

  // Pre-clamp the current 1-SPP sample while the camera moves, against the
  // same-surface neighborhood, so isolated fireflies are suppressed before
  // they can enter the history buffer. The spatialAvg ceiling catches spikes
  // that inflate sigmaY enough to pass the clamp.
  vec3 currRgb = currRad.rgb;
  if (uCameraMoved == 1) {
    vec3 clamped = clampYCoCg(currRgb, muY, sigmaY, 2.0, 1.5);
    vec3 ceilRgb = max(spatialAvg * 2.2, vec3(0.35));
    currRgb = min(clamped, ceilRgb);
  }

  vec3 accumRgb;
  float newHist;

  if (!valid) {
    // Disocclusion pre-fill: emit the clean same-surface neighborhood average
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
      histRgb = clampYCoCg(histRgb, muY, sigmaY, 2.6, 1.8);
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
  oHistory = vec4(newHist, 0.0, 0.0, 1.0);
}
