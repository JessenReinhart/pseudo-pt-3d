# Phase 0 Radiometry Audit

**Status: measurement foundation landed; full M0 acceptance is not yet complete.**

The five reference worlds, harness, CPU estimator, pass diagnostics, and baseline capture CLI are implemented. This note records what the current measurements can support and separates confirmed observations from questions that still need a cache-matched experiment.

## Capture conditions

The checked-in baseline is generated with Chromium headless + ANGLE/SwiftShader (software rendering):

- Renderer: `ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero)), SwiftShader driver)`.
- Tier: SwiftShader only. No integrated-GPU or discrete-GPU run is included.
- Viewport: 640 x 400 CSS pixels; internal resolution: 224 x 140 at render scale 0.35.
- Scene config is taken from each reference scene, with render scale overridden to 0.35 and max cache samples capped at 8 for a short reproducible capture.
- Capture seed is recorded as bookkeeping only. The renderer has no external seed hook; its shader sampling is driven by its frame index and pixel position.
- Cache convergence was observed at the requested eight-sample cap in each scene. The manifest stores per-scene stats and the actual WebGL renderer string.
- EXT_disjoint_timer_query_webgl2 was exposed by SwiftShader. All five manifests contain six resolved GPU pass timings (cache update, pathtrace, temporal, two configured atrous passes, composite) with pendingQueries=0; CPU submission times are recorded alongside them. These are software-renderer GPU command timings, not integrated/discrete hardware measurements.

The baseline set is in [baseline/swiftshader](baseline/swiftshader/). It contains three WebGL canvas captures per scene (debug views 0, 2, and 7) and one JSON manifest per scene. Repeat capture of the Cornell full canvas at identical settings passed the SHA-256 byte-identical check after the harness was changed to pause at frame 0 and explicitly step frames.

## CPU reference model and limitations

`tools/reference-gi.mjs` reports two different angular quantities at each named point:

- `isotropicMeanRGB`: uniform-sphere average of outgoing radiance, `(1 / 4π) ∫ L(ω) dω`.
- `cosineWeightedEOverPiRGB`: cosine-hemisphere integral, `(1 / π) ∫ L(ω) max(n·ω, 0) dω`.

The estimator is deterministic and reports standard error and direction hit/miss counts. It uses the shader palette and emission values, procedural sky without the sun disk, direct sun NEE and the engine's dynamic point-light position at time zero, and `VoxelWorld.raycast`.

It is a **direct/emissive first-bounce reference approximation**, not path-tracer ground truth. It intentionally does not recurse into indirect GI, does not apply voxel AO or primary textures, treats metal as diffuse, excludes the sun disk from sky, and uses one deterministic sun shadow direction rather than the shader's jittered sun cone. It also does not reproduce the cache shader's empirical sky/emissive/feedback weights (0.55 / 0.85 / 0.45). These limitations matter when interpreting the comparisons below.

Full machine-readable results: [cpu-reference-2048.json](baseline/cpu-reference-2048.json). Values below use seed 1 and 2,048 directions per estimator per point. RGB values are linear and rounded to three decimals.

## Measured angular quantities

The selected point per scene is a useful representative, not a claim that one point characterizes the full scene.

| Scene | Point | Isotropic mean C(p), RGB | Cosine E/π, RGB | C / (E/π), per channel |
|---|---|---:|---:|---:|
| Cornell | floor_center | 0.152, 0.088, 0.034 | 0.445, 0.258, 0.098 | 0.342, 0.342, 0.342 |
| Window | floor_sun_patch | 0.261, 0.243, 0.207 | 0.039, 0.037, 0.039 | 6.706, 6.552, 5.261 |
| Emissive | near_warm_floor | 1.071, 0.699, 0.346 | 1.559, 0.978, 0.448 | 0.687, 0.714, 0.772 |
| Thinwall | dark_center_floor | 0.000, 0.000, 0.000* | 0.000, 0.000, 0.000 | n/a |
| Dynamic light | view_floor_center | 0.025, 0.017, 0.010 | 0.019, 0.012, 0.008 | 1.359, 1.359, 1.359 |

*The thin-wall dark sample has a very small nonzero uniform-sphere red/green/blue mean before display rounding (about 6.35e-5, 5.90e-5, 4.96e-5); its cosine-weighted estimate is zero at this sample count. The first-bounce CPU model does not model light reflected through multiple surfaces, so this is not a cache-leak measurement.

The results demonstrate that an isotropic radiance mean and a normal-dependent `E/π` value are not interchangeable. The window's sun-patch point is a particularly strong counterexample: its uniform-sphere mean is much larger than its upward-facing cosine integral because the sphere average includes bright sky directions that contribute little to the floor's cosine hemisphere. Different points and normals produce different ratios.

## Audit decisions

| Quantity / question | Observation | Decision |
|---|---|---|
| Cache probe value `C(p)` | The cache update samples uniformly distributed directions. The CPU measurements show that the resulting isotropic mean can differ substantially from the cosine-weighted `E/π` at the same location. | **Keep the name “isotropic RGB radiance mean” (or “isotropic radiance cache”). Do not call it irradiance or an irradiance probe.** Preserve this distinction in code and UI terminology. |
| Direct sun term | The shader's direct term is NEE proportional to `sunIntensity * max(n·l, 0) / π`, with visibility from a shadow ray. The CPU reference mirrors the formula but uses one deterministic sun direction. | **Keep the `E_sun/π` terminology.** Validate exact GPU agreement only after comparing equivalent fixed-direction cases; current SwiftShader captures do not isolate this term numerically. |
| Cache consumed as `E/π` | The pointwise ratios above range from roughly 0.34 to 6.7 in the selected points. | **Treat current cache consumption as an approximation, not an identity.** Do not rescale globally from these few points. A future directional/normal-aware cache or a consumer-side correction requires a separate A/B phase. |
| Sky scaler 0.55 | The window samples include explicit sky misses, but the CPU estimator reports unweighted sky radiance and does not model the cache shader's running estimator. | **Defer a change.** First compare the exact shader-weighted probe estimator at matched points; retain 0.55 for the baseline. |
| Emissive scaler 0.85 | The CPU model uses raw shader emission and records emissive hit counts, but intentionally does not fold the cache's 0.85 multiplier into the reference. | **Defer a change.** Reproduce the cache estimator weights before judging energy bias; retain 0.85 for the baseline. |
| Feedback scaler 0.45 | The CPU reference is first-bounce-only and cannot measure energy from bounce 3+ or feedback stability. | **Not measured.** Keep 0.45 unchanged until a recursive reference or controlled cache-feedback experiment exists. |
| Albedo application count | The CPU direct-hit approximation applies material albedo once at the hit. It does not emulate the full GPU cache / gather / composite sequence. | **Not confirmed end-to-end.** Use a controlled two-wall colour-ratio capture before changing albedo placement. |
| Texture versus palette bounce | The CPU reference uses flat palette albedo and does not sample the renderer's primary textures. | **Not measured.** Keep current behavior until a paired texture-on / texture-off baseline is captured. |
| Effective boot cache strength | `DEFAULT_CONFIG.worldCacheStrength`, the HTML slider value, and the UI fallback now agree at 1.0. | **Confirmed: effective default is 1.0.** The duplicate 0.65 source was removed from the boot default. |

## Implementation notes

- Diagnostics are opt-in. They record per-pass CPU submission time and asynchronous GPU timer-query results when available, or explicitly synchronized wall time when requested. In this SwiftShader run, timer queries resolved for six passes per scene; unavailable passes (third atrous pass and viewmodel) are marked none. Query results were polled without advancing the render loop.
- Cache update pass counts and frames are exposed. Exact probe-ray totals are not available from CPU-side instrumentation and are explicitly marked unavailable rather than inferred.
- The harness fixes the camera and renderer settings, disables gameplay systems, and holds its RAF loop paused at frame 0 until the capture tool steps it. Its seed parameter is not represented as applied.
- The dynamic-light scene exercises the engine's orbiting light with a deterministic frame clock. The CPU reference samples the corresponding engine light position at time zero; later frames move it as the production renderer does.

## Remaining M0 acceptance work

This implementation is a usable baseline foundation, but it does **not** satisfy every roadmap acceptance item yet:

1. Run the same baseline matrix on one integrated GPU and one discrete GPU. SwiftShader is the only tier captured in this environment.
2. Expand the capture matrix beyond debug views 0/2/7 to cache on/off, strength 0.65/1.0, textures on/off, temporal on/off, and debug views 0/1/2/7/8.
3. Add a cache-matched CPU estimator for the exact 0.55 / 0.85 / 0.45 probe update weights and a recursive or otherwise independent indirect-light anchor before deciding those scalers.
4. Compare corridor and courtyard default-render captures against a pre-Phase-0 image set. No such pre-change baseline is included here.

These are explicitly outstanding; SwiftShader output is useful for structural regressions, not a substitute for hardware timing or the missing radiometric experiments.
