# Rendering Roadmap

Staged technical plan for evolving the hybrid lighting in `pseudo-pt-3d`.
Status: planning document. Nothing in this file describes shipped behaviour unless it is labelled **Confirmed**. Every number quoted under *Confirmed* is read from source, not measured.

Scope: `shaders/`, `src/engine.js`, `src/world.js`, `src/main.js`, and the Playwright harness scripts. Rust core (`rust-core/`) is out of scope except as an optional CPU reference.

Related reading: `README.md` (pipeline summary), `repro-shadows.mjs`, `repro-metrics.mjs`, `wall-test.mjs`, `wall-test-run.mjs` (existing smoke and flicker scripts).

---

## 1. Executive principle, goals, non-goals

### Principle

Keep the renderer's identity intact: one DDA-traced camera ray per pixel at 1 SPP through the voxel grid, a frozen world-space radiance cache for multi-bounce GI, a short live final gather for local detail, then temporal accumulation and edge-aware denoising. Every change must be measurable against that baseline on the same deterministic scenes, and every new term must be expressible as a named radiometric quantity with an explicit toggle so it can be A/B compared and switched off.

**The renderer never rasterizes world geometry.** All world visibility comes from voxel DDA in fragment shaders. The only rasterized geometry is the first-person weapon viewmodel overlay (`src/viewmodel.js`), drawn after composite and irrelevant to GI.

### Goals

1. A deterministic validation harness (scenes, CPU reference, pass timings, captures) that exists before any algorithmic change.
2. An audited, documented radiometric contract for the world cache, so later work is argued in units rather than tuned constants.
3. Fewer wall and doorway leaks from the world cache without raising the per-frame ray budget.
4. A directional radiance representation evaluated side by side with the isotropic RGB radiance cache, adopted only if it wins on quality per byte and per sample when judged as an estimator for `E/π`.
5. Transient bounce from the dynamic point light and muzzle flash without rebaking static probes.
6. A screen-space GI reactive correction layer for disocclusion and newly revealed surfaces, clearly separated from the existing live world-space final gather and from temporal accumulation.
7. Stable performance and memory on older GPUs, with debug views and low-end fallbacks maintained.

### Non-goals

- Replacing voxel DDA with mesh rasterization, hardware ray tracing, or a compute-shader pipeline.
- Raising default sample counts, bounce counts, or resolution to buy quality.
- Path-traced area lights, spectral rendering, volumetrics, participating media, refraction, or physically based BRDFs beyond diffuse plus mirror metal.
- Persistent disk caching of bakes, streaming, or world sizes other than 64^3.
- Replacing the temporal accumulator or the a-trous denoiser. They stay as the stabilisation layer.

---

## 2. Current architecture snapshot (Confirmed, from code)

### 2.1 Per-frame passes

| Order | Pass | File | What it does |
|---|---|---|---|
| 0 (while baking) | World cache update | `shaders/cache_update.frag`, `engine.js` render() | Fullscreen over a 256x128 RGBA16F ping-pong atlas. One pass per frame until `cacheSamples >= maxCacheSamples`, then skipped entirely on the CPU. |
| 1 | Path trace | `shaders/pathtrace.frag` | MRT: `oRadiance` (demodulated light, `.a` = DDA steps/128), `oNormalDepth` (world normal, linear hit distance or -1 for sky), `oAlbedo` (`.a` = 1 for sky/emissive). |
| 2 | Temporal | `shaders/temporal.frag` | Reprojection with normal/depth rejection, YCoCg/Karis variance clipping, 5-tap same-surface disocclusion pre-fill, history length up to 128 in an R16F channel. |
| 3 | A-trous | `shaders/atrous.frag` | 0-3 edge-stopping passes on demodulated outgoing light (comment shorthand says irradiance; strictly `E/π` only where a receiving normal is defined), 4 or 8 taps depending on step, preserves `.a`. |
| 4 | Composite | `shaders/composite.frag` | Re-modulates albedo once (skipped for sky/emissive), ACES, fast gamma, FXAA, debug modes 0-8. |
| 5 | Viewmodel | `src/viewmodel.js` | Rasterized weapon overlay. Not part of GI. |

Per-pixel sampling: `PRIMARY_STEPS` 160, `BOUNCE_STEPS` 96, `SHADOW_STEPS` 160, `FG_STEPS` 22, `SUN_PRIMARY_STEPS` 72, `SUN_SECONDARY_STEPS` 48, `MAX_DDA_STEPS` 256. Sub-pixel jitter is Halton(2,3) over 8 frames, shared per frame. RNG is IGN plus an R2 rotation keyed on frame index. World traversal uses the 64^3 R8UI voxel texture plus a 16^3 occupancy grid for 4^3 macro-cell leaps.

### 2.2 Shading model (Confirmed)

- Materials 0..8: air, stone, red brick, green moss, blue tile, gold (mirror metal), warm emissive, cyan emissive, white plaster. Palette lives in three places: `pathtrace.frag` `PALETTE`, `cache_update.frag` `PALETTE` (identical), and `world.js` `MATERIALS` (slightly different values, for example stone 0.604 vs 0.56, used only by the hotbar UI). The CPU reference must copy the shader palette, not `MATERIALS`.
- Diffuse: `E/π` from sun NEE (jittered cone `SUN_ANGLE` 0.035 rad, colour `(1.0, 0.94, 0.82)`), plus `E/π` from one point light (orbiting lantern `DYNAMIC_LIGHT_COLOR` `[8.0, 5.2, 3.0]` or muzzle flash at `intensity * 11`), plus indirect.
- Metal (id 5): mirror ray, sun disk kept in sky for mirror chains, dynamic glint `pow(sd, 48) * 0.6`.
- Analytic voxel AO multiplies direct by `mix(0.72, 1.0, ao)` and indirect by `mix(0.38, 1.0, ao)` within 28 world units, skipped beyond.
- Radiance caps: `MAX_BOUNCE_RADIANCE` 6.5, `MAX_METAL_RADIANCE` 10.0, emissive hits on diffuse bounces clamped to 7.0.

### 2.3 Indirect lighting, two paths (Confirmed)

`uUseWorldCache = 1` (default, `useWorldCache: true`):

- `evalDiffuseFinalGather(p, n)`: one cosine-hemisphere ray with a 22-step DDA budget. This is the **live world-space final gather**.
  - Hit within budget: returns `albedo_hit * (E_sun/π at hit + strength * cache(hit + n_hit * 1.15 cell))`.
  - Escaped the grid in fewer than 22 steps: returns sky gradient (no sun disk).
  - Budget exhausted inside the world: samples cache at `origin + dir * 16 cells` with no albedo factor, clamped to 6.5.
- `evalMetalCached`: one mirror ray, then `albedo_hit * (direct + cache)` at a diffuse hit, or 0.85 * sun-lit sky on a mirror chain.

`uUseWorldCache = 0`:

- `evalIndirectLight`: 1-3 cosine-weighted diffuse bounces (or mirror chain for metal), throughput *= albedo per bounce, NEE at the first two bounces, Russian roulette after bounce 1.

In both paths the primary surface albedo is applied exactly once, in `composite.frag` (`alb.a > 0.5 ? den : den * alb`).

### 2.4 World radiance cache (Confirmed, isotropic RGB radiance cache / probe field)

| Property | Value |
|---|---|
| Probe grid | 32^3 over the 64^3 voxel world, so each probe owns a 2x2x2 voxel block |
| Storage | Ping-pong 256x128 RGBA16F atlas (8x4 tiles of 32x32) plus a 32^3 RGBA16F `TEXTURE_3D`, synced by `copyTexSubImage3D` per z-slice every update frame |
| Probe position | Centroid of air voxels in its 2x2x2 block. Fully buried probes stay zero and frozen. |
| Channels | `.rgb` = running mean of per-ray estimates, `.a` = accumulated sample count |
| Rays per update | 4 while `.a < 8`, 2 while `.a < 24`, 1 after. Directions uniform on the sphere. |
| Step budgets | Radiance DDA 64 (48 after `.a >= 4`), sun shadow 48 (32 after `.a >= 4`) |
| Per-ray estimate | miss: `0.55 * sky(ω)` (sun disk excluded). Emissive hit: `0.85 * emission`. Diffuse hit: `albedo * E_sun/π + 0.45 * albedo * cache_prev(hit + n * 1 cell)`, enabled once `.a >= 2`. All clamped to `MAX_CACHE_RADIANCE` 3.5. |
| Convergence | Running mean, frozen at `maxCacheSamples` (default 48, UI range 16..96, engine clamp 1..256) |
| Read path | `pathtrace.frag` and `composite.frag` use hardware `texture()` on the 3D texture (trilinear). `cache_update.frag` feedback uses an 8-tap `texelFetch` trilinear on the atlas. |
| Strength | `uWorldCacheStrength`: effective runtime default 1.0. `main.js` passes 0.65 at its engine config call, but `ui.js` `applyInitialDefaults()` runs after `initUI`, reads the HTML slider value 1.0, and calls `setConfigSafe`, so the live boot value is 1.0. The duplicate 0.65 versus 1.0 sources are maintainability debt. Phase 0 should consolidate and verify a single source of truth instead of treating the final effective value as unknown. |

Invalidation rules (Confirmed):

| Trigger | Mechanism | Scope |
|---|---|---|
| Sun direction change | `setConfig` calls `invalidateCache()` (clears both atlas targets, resets `cacheSamples`, resets temporal history). Separately the shader compares a stamped bake sun direction (`SUN_STAMP_MATCH` dot 0.9995) and zeroes any mismatching probe. | Full |
| Sun intensity change | `invalidateCache()` only. The stamp does not cover intensity. | Full |
| `maxCacheSamples` change | `invalidateCache()` | Full |
| Full world upload (scene reset, mode switch) | `invalidateCache()` | Full |
| Partial voxel edit (geometry, material, emissive) | Dirty AABB up to 50% of the volume (`PARTIAL_DIRTY_THRESHOLD`) uploads via `texSubImage3D`; then `cacheSamples -= 6` and `uCacheRewind = 6` for 6 frames, which decays `.a` by 6 per frozen probe so it re-traces and blends fresh radiance over stale radiance. | Global soft rewind, not localised to the dirty AABB |
| Dynamic light, muzzle flash, camera motion | No effect on the cache. The bake never evaluates the point light. | None |

### 2.5 Radiometric contract as implemented (Confirmed, to be audited in Phase 0)

Let `C(p)` be the probe value at world point `p`. Per update, the shader computes the running mean of `r(ω)` over uniform sphere directions. `r(ω)` mixes three different terms (sky miss, emissive hit, diffuse surface return), so `C(p)` is an isotropic RGB radiance estimate, a probe field, not a directional irradiance field and not strictly a receiving-surface `E/π` value:

```
C(p) ≈ (1/4π) ∫ r(ω) dω
```

The consumer (`evalDiffuseFinalGather`, `evalMetalCached`) treats `C(p)` as the same quantity as `evalDirectLight`, which is irradiance over π. Irradiance here is strictly the surface-normal-dependent quantity below; the cache never evaluates it:

```
E(p, n)/π = (1/π) ∫_hemisphere L_i(ω) (n·ω) dω
```

These coincide only for an isotropic incident field. There is no universal scalar bound between them for arbitrary angular distributions. The probe stores an unweighted full-sphere mean, while `E/π` is a cosine-weighted hemisphere integral against the receiving normal. A narrow directional lobe, and how the receiving normal aligns with it, can change the ratio `C` to `E/π` substantially, and a grazing configuration can drive `E/π` toward zero relative to a nonzero sphere mean. The purpose of Phase 0 is to measure this error against the CPU reference per scene, not assume a fixed factor. The empirical factors `0.55` (sky), `0.85` (emissive), and `0.45` (feedback) sit inside this unit ambiguity. This is a convention limit to quantify, not a proven bug.

Receiving albedo chain for the nominal two-bounce path, primary `p1` then gather hit `p2` then probe `p3`:

```
composite:      ρ1 * indirect(p1)
indirect(p1) =  ρ2 * ( E_sun(p2)/π + s * C(p2 + 1.15 cell) )
C(p3)        =  mean over ω of ρ3(ω) * ( E_sun/π + 0.45 * C_prev )
```

`ρ1`, `ρ2`, and `ρ3` are each applied once. The audit must confirm this on a reference scene before anyone claims a double-albedo defect. Two open details to check:

- The budget-exhausted fallback uses `C(farPos)` with no albedo factor. If `farPos` lands inside solid geometry, `C` is a buried probe (zero) and the fallback returns black.
- `cache_update.frag` offsets feedback by 1.0 cell along the normal, `pathtrace.frag` offsets by 1.15 cells. Harmless today, but the contract should pick one.

### 2.6 Texture versus palette albedo (Confirmed)

Primary hits call `applyPrimaryTexture` when `uUseTextures` is on (corridor FPS mode after textures load). Materials 1, 4, 5, and 8 are retextured: stone gets concrete, blue tile gets a slate grate, gold gets brushed steel (losing its gold tint), plaster gets a subtle concrete detail. Bounce surfaces in `evalIndirectLight`, `evalDiffuseFinalGather`, `evalMetalCached`, and every ray in `cache_update.frag` use the flat palette albedo. So a textured primary surface and the same surface seen as a bounce target have different reflectance. The effect is small for gray stone and largest for gold, where the bounce colour stays gold while the surface reads steel. Whether this matters visually is a Phase 0 measurement, not an assumption.

### 2.7 Telemetry and tests (Confirmed)

- `engine.getStats()` exposes `fps`, `frameMs` (RAF interval EMA, not GPU pass time), resolution, `cacheSamples`, `cacheProgress`, `cacheFrozen`, `cacheBaking`, `scale`, target formats. There is no per-pass timing, no ray or step counters, and no GPU identification.
- Debug modes 0-8 include 1 (raw 1 SPP), 2 (demodulated outgoing light only; shader comment says irradiance only), 7 (isotropic radiance cache only at hit; shader comment says cache irradiance), 8 (cache convergence heatmap). There is no indirect-only or gather-only view.
- `repro-shadows.mjs`, `repro-metrics.mjs`, `wall-test.mjs`, `wall-test-run.mjs` drive the live page through Playwright on SwiftShader at 320x200 or 640x400, toggle panel controls by DOM id, and compute consecutive-frame pixel diffs. They cover flicker, re-bake luma stalls, and wall-leak screenshots on the corridor scene only. They are functional smoke tests. They are not deterministic reference scenes and not GPU baselines.
- Scene generators: `generateCorridorScene()` (boot default, sealed shell with skylight slits, one-voxel-thick side walls, alcove doorways) and `generateDefaultScene()` (open courtyard with red and blue walls, arched windows, crystal annex). Neither is designed for radiometric comparison.

---

## 3. Target direction

The end state keeps the current four-stage pixel pipeline and the frozen static cache, and adds three separable layers:

```
static world cache (frozen, corrected, optionally directional)
        +
transient dynamic-light bounce (per-frame, probe-free, decays)
        +
live final gather (existing, world-space, unchanged in role)
        +
screen-space GI reactive correction (optional, confidence-weighted, world-cache fallback)
        ->
temporal accumulation -> a-trous -> composite
```

Each layer has a strength uniform defaulting to its current behaviour so every phase can be A/B tested against the previous phase on the same scene and camera.

---

## 4. Phases (dependency order)

### Phase 0: Baseline, harness, and radiometric audit (first milestone)

Purpose: produce the measurement foundation and settle the radiometric vocabulary before any algorithm changes.

Tasks

1. Deterministic harness entry. Add URL parameters or a `test/harness.html` page that: loads a named reference scene, disables FPS bots, audio, viewmodel, adaptive scale, and the orbiting light, pins camera position and orientation, render scale, exposure, sun, and cache settings, and exposes `engine.getStats()` on `window` for Playwright. Seeded so two runs on the same GPU produce identical frames.
2. Reference scene generators in `world.js`, each a pure function that fills the 64^3 grid:
   - `cornell`: closed box, one red wall, one blue wall, white floor and ceiling, a single emissive ceiling panel, sun disabled.
   - `window`: closed room with one opening to the sky, sun at a fixed elevation, to test sky visibility and occlusion through the opening.
   - `emissive`: dark room with one warm crystal cluster and one cyan cluster, sun off, to test emissive bounce colour and falloff.
   - `thinwall`: two rooms separated by a one-voxel wall with a doorway, bright sky on one side, dark on the other, camera on the dark side. This reproduces the corridor's one-voxel side walls.
   - `dynlight`: closed gray room, sun off, fixed point light at a named position, to test direct and bounced point-light contribution.
3. CPU reference integrator `tools/reference-gi.mjs`. Node script using `VoxelWorld` and `world.raycast` with the shared palette and sky function, cosine-weighted Monte Carlo with a high sample count, outputs `E/π` at named world points and normals per scene to JSON. This is the ground truth for the audit and for every later phase. It runs on CPU, needs no GPU, and can run in CI.
4. Pass instrumentation. Add CPU submit timestamps around each pass in `render()` when a `perfSync` flag is set, plus a 1x1 `readPixels` after each pass only in that mode, and record rays-per-frame counters for the cache pass (probes updated, rays issued). Expose through `getStats()`. Outside harness mode the overhead must be zero.
5. Capture script `tools/capture-baseline.mjs`. For each scene and each config in a fixed matrix (cache on/off, strength 0.65/1.0, textures on/off, temporal on/off, debug 0/1/2/7/8), write PNGs and a JSON of stats. Run on three tiers: SwiftShader (CI floor), one integrated GPU, one discrete GPU. Record GPU string from `WEBGL_debug_renderer_info`.
6. Radiometric audit. Using the CPU reference and debug views 2 and 7, fill this table for each scene and record it in a new `docs/RADIOMETRY.md`:

| Quantity | Symbol | Where | Reference vs renderer | Decision |
|---|---|---|---|---|
| Cache probe value | `C(p)` | `cache_update.frag` | vs CPU uniform-sphere mean at the same points | name and keep, or rescale |
| Direct term | `E_sun/π` | `evalDirectLight` | vs CPU NEE | expected to match within noise |
| Consumer assumption | `C` used as `E/π` | `evalDiffuseFinalGather` | vs CPU cosine-weighted `E/π` at `p2` | quantify gap per scene |
| Sky scaler | 0.55 | `traceRadiance` | effect on window and thinwall scenes | keep, rename, or fold into `C` definition |
| Emissive scaler | 0.85 | `traceRadiance` | effect on emissive scene | keep or remove |
| Feedback scaler | 0.45 | `traceRadiance` | energy of bounce 3+ in cornell | keep or replace with a derived factor |
| Albedo application count | 1 per surface | composite, gather, cache | cornell wall-to-wall colour ratio vs CPU | confirm or fix |
| Texture vs palette bounce | n/a | `applyPrimaryTexture` | cornell with textured stone vs flat stone | decide whether bounce rays should sample textures |
| Effective boot `worldCacheStrength` | 1.0 | `main.js`, `index.html`, `ui.js` | `applyInitialDefaults()` applies the slider value 1.0 after the 0.65 boot config | record 1.0 as the effective value and consolidate the 0.65 and 1.0 sources into one |

7. Terminology. Adopt these names in code comments and docs: *isotropic RGB radiance cache* (or *probe field* / *isotropic radiance estimate*) for `C(p)`; reserve *irradiance* for the surface-normal-dependent `E/π`; *demodulated outgoing light* for `oRadiance.rgb` on diffuse hits; *final gather* for the 22-step live world-space ray; *cache strength* for `uWorldCacheStrength`. Do not call `C(p)` an irradiance field or irradiance probes.

Deliverables: harness entry, five scene generators, CPU reference script, instrumented stats, capture script, baseline JSON and PNG set per tier, `docs/RADIOMETRY.md` with the filled table and agreed conventions.

Acceptance criteria

- Each reference scene renders to a byte-identical PNG across two runs on the same machine and config.
- Baseline stats JSON exists for all three tiers with pass timings and cache convergence frame count per scene.
- The radiometry table is filled with measured values and every row has a decision.
- No change to default rendering output on the corridor and courtyard scenes (PNG diff against pre-Phase-0 capture within noise, temporal off).

Risks

- `gl.finish` is unreliable in Chrome, so CPU-side timing may under-report GPU time. Mitigate with the `readPixels` sync in harness mode and treat numbers as relative, never absolute.
- SwiftShader timings do not predict integrated or discrete GPUs. Use them only for regression deltas.
- The CPU reference shares code with the renderer's `world.js` DDA, so a DDA bug would be invisible to the comparison. Keep one hand-computed case (cornell wall ratio) as an independent anchor.

### Phase 1: Cache correctness (leaks, placement, invalidation)

Depends on Phase 0 scenes and the thinwall leak metric.

Purpose: reduce light leaking through thin walls and doorways, and make rebakes precise, without changing what the cache stores.

Tasks

1. Normal- and visibility-aware interpolation in the consumer. Cheapest option first: offset the sample point further along the hit normal (today 1.15 cells) and add a short DDA "probe visibility" check from the hit point toward the sampled probe centre, rejecting probes whose centre is not line-of-sight. Second option: per-probe metadata (mean distance to nearest surface, dominant normal, validity) stored in a second small texture, used to weight trilinear taps and to reject probes on the wrong side of a wall.
2. Camera-depth rejection is allowed only for on-screen pixels and only as a supplement. It cannot fix off-screen or hidden geometry and must not be the primary mechanism.
3. Probe placement. Replace the centroid-of-air rule with a surface-aware rule: probes adjacent to a solid voxel snap toward the air side of that face and record the face normal. Probes straddling a thin wall split into two half-probes or pick the side with more air. Buried probes keep zero.
4. Localised partial rebake. When `world.dirty` is a partial AABB, convert it to a probe index box, rewind `.a` only for probes inside that box expanded by one probe ring (to account for rays leaving the edited region), and leave all other probes frozen. Keep the existing global soft rewind as a fallback for full uploads.
5. Material and emissive edits flow through the same partial path. Confirm with tests: change a wall to emissive, change a wall to gold, remove a wall, add a wall.
6. Add debug views: probe validity overlay, probe sample count overlay (exists as mode 8), and "cache minus CPU reference" error heatmap in harness mode only.

Deliverables: updated `cache_update.frag`, `pathtrace.frag`, `composite.frag`, `engine.js`, tests per edit type, updated leak metric in the capture script.

Acceptance criteria

- Thinwall scene: measurable leak ratio (dark-room irradiance with and without the dividing wall) reduced relative to Phase 0 baseline by a target set after Phase 0 numbers exist.
- Partial edit re-traces only probes inside the dirty box plus one ring. Counted by the Phase 0 probe counter.
- Cornell colour bleed ratio stays within the noise band of the Phase 0 reference.
- No per-frame cost increase when the cache is frozen. Any consumer-side visibility check must be bounded to a fixed small step count.

Risks

- Consumer-side visibility checks add rays per pixel. Budget them and gate by distance to the probe.
- Surface-aware placement changes every probe position, so all Phase 0 captures must be re-run and the radiometry table re-measured.

### Phase 2: Directional radiance experiment (A/B, not a commitment)

Depends on Phase 1 placement, since directional data amplifies placement errors.

Purpose: test whether a compact directional representation removes the isotropic-probe error quantified in Phase 0 at acceptable cost. A directional cache stores incident radiance per direction; irradiance `E/π` for a surface is then derived at read time by weighting with the receiving normal. The current isotropic cache cannot do that.

Design before code

- Candidate A (baseline): isotropic RGB radiance, 8 bytes per probe (RGBA16F), 1 hardware `texture()` per read.
- Candidate B: L1 spherical harmonics, 4 coefficients per channel = 12 floats. Storage options: three RGBA16F textures or one RGBA32F atlas, 32-48 bytes per probe. Read cost: 4 coefficients plus 3 dot products with the receiving normal.
- Candidate C (only if B loses): 4 or 8 axis-aligned lobes stored as RGBA16F pairs.
- Cost table to fill before implementation: bytes per probe, extra texture fetches per consumer read, bake rays needed to reach a stable estimate at the current 48-frame budget.

Quality criteria, measured on the Phase 0 scenes with the CPU reference as ground truth

- Error in derived `E/π` at surface points as a function of receiving normal direction (the quantity isotropic probes cannot represent).
- Wall leak ratio in thinwall and window scenes.
- Temporal stability during bake (frame-to-frame change during the first 48 frames).
- Frozen-state per-frame time delta versus Candidate A.

Implementation shape

- Keep the isotropic cache as the default path and the fallback. Add a config enum `cacheDirectional: 0 | 1` and a strength uniform so both can run in the same build.
- Bake SH by projecting each `traceRadiance` sample onto the basis at the probe centre. Because the probe has no normal, SH is the natural fit.
- Evaluate the two candidates under the same low-sample regime the cache already lives in. SH with 1-4 rays per probe per frame will ring on hard shadows. Measure ringing explicitly.

Decision gate: adopt SH only if the error improvement on the window and thinwall scenes exceeds the leak and ringing regressions and the frozen per-frame cost stays within a budget agreed after Phase 0. Otherwise record the result and keep isotropic.

Risks

- Low-sample SH ringing can be worse than the isotropic blur it replaces.
- Memory grows 4-6x for the cache. Still small in absolute terms but it changes the sync cost per update frame.

### Phase 3: Transient dynamic-light bounce

Depends on Phase 0 instrumentation for the timing budget. Independent of Phase 2 in mechanism, but should be evaluated on the final cache representation.

Purpose: let the orbiting lantern and muzzle flash light nearby surfaces through bounce, without touching the frozen static cache and without a per-frame rebake.

Tasks

1. Add a small transient probe layer: a coarse grid (for example 16^3) of RGB bounce values updated each frame from a few rays per probe toward the point light with a shadow test, or computed analytically from the light and the nearest surface normal via a short DDA. Decay each probe toward zero over N frames so a light that moves or turns off leaves no residue.
2. Read the transient layer in the final gather at the gather hit and at the primary hit, multiplied by the same albedo chain as the static cache, with its own strength uniform.
3. Keep the transient layer out of `invalidateCache()`. It must never trigger a static rebake.
4. Tests on the `dynlight` scene: light on, light off, light moving, muzzle flash pulse. Measure contribution at fixed points versus CPU reference with the same light, temporal stability (frame diff during motion), and per-frame cost.

Deliverables: new shader pass or an extension of `cache_update.frag` gated by a flag, `dynlight` scene metrics, strength uniform, debug view "transient only".

Acceptance criteria

- Muzzle flash visibly raises irradiance on surfaces not in direct view of the flash, and the raise decays within a bounded number of frames after the flash ends.
- Static cache `.a` values are unchanged by dynamic light motion.
- Per-frame cost measured in Phase 0 terms stays within the budget set for the phase.

Risks

- Another fullscreen pass per frame on old GPUs. Keep the transient grid coarse and the ray count per probe at 1.
- Double counting with direct NEE. The transient layer must only carry the bounced component. Verify with a scene where the light is fully occluded from the measured point but not from its neighbours.

### Phase 4: Screen-space GI reactive correction (optional)

Depends on a stable Phase 1 cache and Phase 0 disocclusion metrics. Last rendering feature, by design. Optional: the phase may be rejected or left off by default if it fails its acceptance criteria.

Purpose: hide the delay between a surface becoming visible and the static cache reflecting it, by tracing one-bounce indirect light in screen space against the current frame's buffers.

Distinction from existing mechanisms

- The **live world-space final gather** (`evalDiffuseFinalGather`) runs per pixel, is one cosine-hemisphere ray with a 22-step voxel DDA budget, and can hit geometry anywhere in the world, including off-screen. It stays as the primary local indirect term.
- **Temporal accumulation** averages history for pixels that remain visible. It does not help a pixel whose history was rejected.
- The proposed **screen-space GI (SSGI)** term is different in kind: it ray-marches against the current frame's screen-space buffers only. It is not a neighbour blur. It cannot see off-screen or occluded geometry, so it never stands alone and always falls back to the world cache.

SSGI algorithm (proposed)

1. Surface reconstruction. For each pixel flagged by confidence, recover the visible surface position and normal from `oNormalDepth` (linear hit distance and world normal) and `uInvViewProj`, the same reconstruction `composite.frag` debug modes 7 and 8 already use.
2. Ray generation. Generate a small set (proposed 2-4) of cosine-weighted view-space directions in the hemisphere around the reconstructed normal, using the existing per-frame IGN/R2 randomisation.
3. Screen-space ray march. Project each direction from the reconstructed origin into clip space and march it against the current-frame screen-space depth buffer (hit distance from `oNormalDepth.a`, linearised). At each step compare the marched fragment depth with the stored depth using a thickness threshold to accept a hit, and a depth-discontinuity test to reject steps that jump across silhouettes.
4. Radiance gather at valid hits. At each valid screen hit, sample an explicitly defined **source radiance buffer**: outgoing light at the hit pixel before this phase's own contribution. The gather result is the cosine-weighted average over rays, then weighted by the confidence.
5. No recursive double counting. `oRadiance.rgb` (and its temporally accumulated and denoised descendants) contains direct plus indirect light from the current path trace. Sampling it recursively as the bounce source adds a bounce that the path trace already computed. Before SSGI samples anything, one of these must hold, and the choice must be documented in `docs/RADIOMETRY.md`:
   - A direct-only (primary-surface, one-bounce-free) buffer is written by `pathtrace.frag` as an extra MRT target, or
   - A documented decomposition of the existing radiance into direct and indirect parts exists with measured error, and only the direct part is sampled.
   The phase must not blindly sample the full final radiance.
6. Misses, off-screen rays, and disocclusion. Rays that leave the screen or exceed the maximum march distance return no radiance. For those rays the pixel falls back to the world-cache term, weighted by the fraction of rays that missed. A pixel whose reconstructed surface was disoccluded this frame (rejected temporal history) starts with low confidence and converges over subsequent frames as history builds, using edge-aware rejection against `oNormalDepth` so light is not pulled across a depth or normal edge.
7. Combination. SSGI is a temporary, local correction. It replaces or attenuates the overlapping portion of the cache/final-gather indirect term by exactly the amount the SSGI confidence covers. Final indirect for a pixel = `(1 - k) * existing_cache_gather_term + k * ssgi_result`, where `k` in [0, 1] is the SSGI confidence. No adding the same bounce twice.
8. Budget. Low resolution (proposed half or quarter of the render resolution), few rays (2-4), fixed short march (proposed 12-16 steps max), early-out for pixels with full confidence and no change. Appropriate for WebGL2 fragment shaders and older GPUs. These numbers are proposals, to be fixed after Phase 0 timing data.

Tasks

1. Add a confidence channel (reuse `.a` of an existing target or add an R8 target) marking pixels whose temporal history was rejected, whose final gather hit the budget-exhausted fallback, or whose cache sample is a low-count probe.
2. Define and write the source radiance buffer (direct-only MRT target or documented decomposition), as described in step 5 above. This is a prerequisite for task 3.
3. Add the SSGI pass between temporal and a-trous, gated by `reactiveGI: 0 | 1` and a strength uniform. It must be a no-op when no pixel is flagged.
4. Blend by confidence so the static cache term is attenuated by exactly the correction amount added. No additive layering without subtraction.
5. Tests: disocclusion behind cover in the corridor, doorway traversal in thinwall, fast camera turns. Measure ghosting, flicker, and how long each newly revealed pixel takes to settle with and without the phase.

Acceptance criteria

- Newly revealed pixels reach a stable value faster than baseline without introducing ghost trails on camera turns.
- With the flag off, output is byte-identical to the pre-phase build.
- Static cache convergence time is unchanged.
- The combined indirect term is never the sum of two estimates of the same bounce: with SSGI confidence at 1, the cache/final-gather contribution to the flagged pixel is 0 for the SSGI-covered portion.

Risks

- Screen-space methods can pull light from the wrong side of a depth edge. Every sample must be gated by normal and depth like the a-trous pass already is.
- Screen-space visibility is incomplete: rays that miss everything in screen space see black unless the world cache fallback is applied. The fallback is not optional.
- Sampling the full final radiance recursively inflates energy. The source buffer requirement in step 5 blocks this; the direct-only target costs one more MRT slot and the decomposition option risks leaking indirect into the source.
- It can mask cache bugs. Keep the flag off in Phase 1 and Phase 2 evaluations.
- The SSGI pass and the source buffer add fullscreen work on old GPUs. The low-resolution, few-ray, early-out budget in step 8 is the mitigation.

### Phase 5: Performance and quality hardening

Depends on all prior phases being toggleable.

Tasks

1. Adaptive probe budgeting. While baking, order or weight probe updates by camera proximity and scene dirtiness so probes near the camera converge first. Keep the frozen static cache persistent regardless of view. Keep the global convergence guarantee so a probe never stays at low sample count forever.
2. Budget review after Phases 1-4: per-frame rays and steps per pass, per-pass time, memory for every render target and cache texture. Record in `docs/RADIOMETRY.md` or a new `docs/PERF.md`.
3. Quality presets: low (cache on, 1 a-trous pass, reactive off, transient on if cheap), medium (current defaults), high (directional cache if adopted, reactive on). Each preset must be selectable from the panel and the harness.
4. Maintain every debug view and add the Phase 1 overlays. Verify each view still compiles and renders after each phase.
5. Regression suite: run `tools/capture-baseline.mjs` on the corridor, courtyard, and five reference scenes in CI on SwiftShader. Fail on shader compile errors, on NaN or black frames, and on temporal-diff regressions beyond a band agreed after Phase 0.

Acceptance criteria

- Default preset meets the frame budget agreed after Phase 0 on the integrated GPU tier.
- Low preset meets the same budget on SwiftShader at 0.35x scale, as a floor rather than a target.
- No phase can be shown to regress a metric from an earlier phase without that regression being recorded.

Risks

- Budget targets cannot be set until Phase 0 produces numbers. Do not invent them now.

---

## 5. First milestone (small, measurable)

Milestone M0 equals Phase 0. Concretely, in this order:

1. Harness entry with pinned scene and camera. PR size: small. Touches `src/main.js` and possibly a new `test/harness.html`.
2. Five reference scene generators in `src/world.js`. PR size: medium, pure data, no shader changes.
3. `tools/reference-gi.mjs` CPU integrator with JSON output for named sample points. PR size: medium, no renderer changes.
4. Pass instrumentation behind `perfSync` plus cache ray counters in `getStats()`. PR size: small.
5. `tools/capture-baseline.mjs` and the first baseline run on SwiftShader plus one real GPU. PR size: small script, large committed JSON and PNG set.
6. `docs/RADIOMETRY.md` with the filled audit table and agreed names. PR size: docs only.

Exit condition for M0: a later PR can say "thinwall leak ratio went from X to Y" or "SH reduced normal-direction error by Z" with numbers that come from the harness, not from screenshots.

Do not start Phase 1 or Phase 2 before step 6 is merged.

---

## 6. Deferred work and explicit non-goals

- Rasterizing world geometry, shadow maps, G-buffer based deferred shading. Incompatible with the voxel DDA identity.
- GPU compute (`WebGL2` has none, `WebGPU` is a separate project).
- Path-traced emissive area lights with NEE toward emissive voxels. Emissives are found by rays only. A dedicated emissive light list is a possible future Phase but out of scope.
- Textured albedo in bounce rays. Decide after Phase 0 measurement whether to pursue. Deferred by default because it adds texture fetches to every bounce and cache ray.
- World sizes above 64^3, sparse voxel octrees, streaming.
- Mirror or glossy materials beyond the single mirror bounce for gold.
- Persistent cache serialisation to disk or IndexedDB.
- Anti-aliasing beyond the existing Halton jitter and FXAA.
- Any change to the viewmodel renderer.

---

## 7. Open architectural decisions

| Decision | Needed by | Options | Current lean |
|---|---|---|---|
| Definition of `C(p)`: keep as isotropic RGB radiance estimate and rescale at the consumer, or store cosine-weighted `E/π` for a probe normal | Phase 0 | (a) keep and document the 0.55/0.85/0.45 factors, (b) fold the factors into the definition and remove them from the shader, (c) store per-probe normal and cosine-weight the bake | Decide from the audit table, not in advance |
| Texture sampling in bounce rays | Phase 0 | (a) keep palette albedo in bounces, (b) sample textures in the final gather only, (c) sample in cache bake too | (a) unless the audit shows a visible shift on the corridor |
| Consumer-side visibility check vs per-probe metadata | Phase 1 | (a) ray check per pixel sample, (b) metadata texture, (c) both | Start with (b) since it costs no rays at read time |
| Directional representation | Phase 2 | isotropic, L1 SH, lobes | No lean. Decided by the gate criteria |
| Transient layer placement | Phase 3 | own pass, or fold into `cache_update.frag` with a separate target | Own pass with its own grid, so it never interferes with the frozen cache |
| SSGI source radiance buffer | Phase 4 | direct-only MRT target from `pathtrace.frag`, or documented direct/indirect decomposition of existing radiance | Direct-only target. Cleaner separation, one extra MRT slot |
| SSGI pass location | Phase 4 | before a-trous, or after a-trous as a final blend | Before a-trous so the denoiser smooths the result |
| Budget targets per GPU tier | Phase 0 | set after first baseline run | Not yet defined |

---

## 8. Definition of done

The roadmap is complete when all of the following hold:

- Five reference scenes, the harness entry, the CPU reference, and the capture script exist and run in CI on SwiftShader.
- `docs/RADIOMETRY.md` records the agreed definitions, the audit table, and the decisions for every open item in Section 7 that Phase 0 owns.
- Thinwall, window, and doorway leak metrics are tracked per phase and show improvement over the Phase 0 baseline without a frozen-state per-frame cost regression.
- Either the directional radiance cache is adopted with evidence from the gate criteria, or the experiment is recorded as rejected with the same evidence.
- Dynamic light and muzzle flash bounce is present, toggleable, and decays correctly.
- Screen-space GI reactive correction is present, toggleable, off by default until it passes the disocclusion and ghosting tests, and never replaces the world cache term without subtracting it.
- Every new feature has a strength uniform and a debug view, and every phase can be turned off to reproduce the previous phase's output.
- The corridor and courtyard default scenes still render with the same pipeline structure and no regression in the Phase 0 capture set.

---

## 9. Issue-sized task breakdown

Labels: `phase-0` ... `phase-5`, plus `docs`, `harness`, `shader`, `engine`, `world`.

| ID | Phase | Title | Files | Depends on |
|---|---|---|---|---|
| R0.1 | 0 | Add deterministic harness entry (pinned scene, camera, lights, no FPS systems) | `src/main.js`, `test/harness.html` (new) | none |
| R0.2 | 0 | Add `cornell` reference scene generator | `src/world.js` | none |
| R0.3 | 0 | Add `window` reference scene generator | `src/world.js` | none |
| R0.4 | 0 | Add `emissive` reference scene generator | `src/world.js` | none |
| R0.5 | 0 | Add `thinwall` reference scene generator | `src/world.js` | none |
| R0.6 | 0 | Add `dynlight` reference scene generator | `src/world.js` | none |
| R0.7 | 0 | CPU reference integrator with JSON output | `tools/reference-gi.mjs` (new) | R0.2-R0.6 |
| R0.8 | 0 | Pass timing and cache ray counters behind `perfSync` | `src/engine.js` | none |
| R0.9 | 0 | Expose engine handle and stats on `window` in harness mode | `src/main.js` | R0.1 |
| R0.10 | 0 | Capture script and baseline run on SwiftShader and one real GPU | `tools/capture-baseline.mjs` (new), `docs/baseline/` (new) | R0.1-R0.9 |
| R0.11 | 0 | Resolve effective `worldCacheStrength` boot value | `src/main.js`, `src/ui.js`, `index.html` | none |
| R0.12 | 0 | Radiometric audit table and terminology doc | `docs/RADIOMETRY.md` (new) | R0.7, R0.10 |
| R1.1 | 1 | Per-probe metadata texture (validity, mean hit distance, dominant normal) | `shaders/cache_update.frag`, `src/engine.js` | R0.12 |
| R1.2 | 1 | Metadata-weighted cache interpolation in consumers | `shaders/pathtrace.frag`, `shaders/composite.frag` | R1.1 |
| R1.3 | 1 | Surface-aware probe placement | `shaders/cache_update.frag` | R1.1 |
| R1.4 | 1 | Localised partial rebake from dirty AABB | `src/engine.js`, `shaders/cache_update.frag` | R0.8 |
| R1.5 | 1 | Edit-type tests (add, remove, material change, emissive change) | `tools/capture-baseline.mjs` | R1.4 |
| R1.6 | 1 | Probe validity and error debug views | `shaders/composite.frag`, `src/ui.js`, `index.html` | R1.1 |
| R2.1 | 2 | SH cost and quality criteria document | `docs/RADIOMETRY.md` | R0.12 |
| R2.2 | 2 | SH bake path behind `cacheDirectional` flag | `shaders/cache_update.frag`, `src/engine.js` | R2.1, R1.3 |
| R2.3 | 2 | SH consumer evaluation with isotropic fallback | `shaders/pathtrace.frag`, `shaders/composite.frag` | R2.2 |
| R2.4 | 2 | A/B evaluation on reference scenes and gate decision | `tools/capture-baseline.mjs`, `docs/RADIOMETRY.md` | R2.3 |
| R3.1 | 3 | Transient probe grid and decay | `shaders/cache_update.frag` or new shader, `src/engine.js` | R0.8 |
| R3.2 | 3 | Transient read in final gather and primary, with strength uniform | `shaders/pathtrace.frag` | R3.1 |
| R3.3 | 3 | Dynamic light and muzzle flash tests on `dynlight` scene | `tools/capture-baseline.mjs` | R3.2 |
| R4.1 | 4 | Confidence channel for rejected history, fallback hits, low-count probes | `shaders/temporal.frag`, `shaders/pathtrace.frag`, `src/engine.js` | R1.2 |
| R4.2 | 4 | Direct-only source radiance buffer (MRT target) | `shaders/pathtrace.frag`, `src/engine.js` | R4.1 |
| R4.3 | 4 | SSGI ray-march pass before a-trous | new shader, `src/engine.js` | R4.2 |
| R4.4 | 4 | Disocclusion and ghosting tests | `tools/capture-baseline.mjs` | R4.3 |
| R5.1 | 5 | Camera-weighted probe update order during bake | `shaders/cache_update.frag`, `src/engine.js` | R1.4 |
| R5.2 | 5 | Budget and memory report | `docs/PERF.md` (new), `src/engine.js` | R0.10, R4.3 |
| R5.3 | 5 | Quality presets and panel wiring | `src/engine.js`, `src/ui.js`, `index.html` | R2.4, R3.2, R4.3 |
| R5.4 | 5 | CI regression run on SwiftShader | `package.json`, CI config | R0.10, R5.3 |
