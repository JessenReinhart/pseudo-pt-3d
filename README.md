# Pseudo Path Tracing 3D

A real-time **WebGL2 voxel ray/path tracer**. Every pixel is traced with an
Amanatides and Woo 3D DDA through a `64x64x64` voxel volume stored as an
`R8UI` `TEXTURE_3D`. No world geometry is rasterized and all world visibility uses voxel DDA. The one exception is the first-person weapon viewmodel, a separate rasterized overlay in `src/viewmodel.js` drawn after composite. No shadow maps.

This is rendering research/prototype software. It is not a production
renderer, and this document makes no performance claims and describes no test
suite or benchmarks.

`docs/RENDERING_ROADMAP.md` is the staged technical plan for future rendering
work. It is a planning document: it describes shipped behaviour only where it
is labelled **Confirmed**.

## Entry points

The site root (`/`) is the **Renderer Lab**: a scene gallery for the five deterministic reference tests. Choose a scene to open its standalone preview, or compare the same scene at 16, 64, and 128 accumulated frames. The preview budget is not a convergence guarantee.

The original gameplay experience remains available at [`/game.html`](./game.html). It boots **Corridor FPS** by default; **Courtyard Sandbox** is available from its control panel. The standalone test harness is at `/test/harness.html` and remains capture-paused unless `preview=1` is set.

## Modes

The legacy gameplay page (`/game.html`) boots **Corridor FPS** by default. A second mode, **Courtyard Sandbox**, is available from the control panel.

| Mode | Camera | Scene | Systems |
|---|---|---|---|
| Corridor FPS (default) | First person: gravity, collision, jump, crouch, sprint | Enclosed industrial corridor with alcoves, choke sections, skylight slits, and emissive ceiling strips | Waves of voxel target bots, hitscan weapons (AK-47, M4A1, MP5-NAVY, Desert Eagle, Tactical Knife), muzzle-flash point light, weapon viewmodel, HUD, sound |
| Courtyard Sandbox | Free-fly | Sunlit temple courtyard scene | Voxel editing, material hotbar, manual cache re-bake |

## Rendering

### Traversal

- `64x64x64` `R8UI` voxel texture covering the world box `[0, 64]^3`.
- `16x16x16` occupancy texture, one flag per `4x4x4` macro cell. Empty macro cells are leapt over analytically, so the DDA can skip up to 4 fine cells per axis in one step.
- Amanatides and Woo 3D DDA with the two-level occupancy skip is used for primary, shadow, bounce, and cache rays.

### Lighting model (per internal-resolution pixel, 1 SPP per frame)

- **Primary visibility** is traced per internal-resolution pixel through the inverse view-projection, with a per-frame Halton(2,3) sub-pixel jitter cycling over 8 frames.
- **Direct sun** uses next-event estimation (NEE): the sun direction is jittered within a small cone, then a shadow ray is traced. A miss returns the procedural sky including the sun disk.
- **Dynamic point light** uses NEE with one distance-capped shadow ray. The light is an orbiting warm lantern, overridden by the weapon muzzle flash while a shot is live.
- **Gold metal** uses a mirror reflection path instead of diffuse NEE: a sharp reflection plus a dynamic-light glint.
- **Voxel ambient occlusion** is analytic and noise-free (no extra rays), and distance-gated so far pixels skip it.
- **Materials**: stone, red brick, green moss, blue tile, gold metal, warm crystal (emissive), cyan crystal (emissive), white plaster. Corridor FPS mode additionally tints some faces with textures from `asset/textures/`.

### Indirect GI: two paths

1. **Multi-bounce path tracing** (World Cache off). Cosine-weighted diffuse bounces, up to three bounces (`GI Bounces` slider, 1 to 3), with NEE at the first bounces, mirror handling for gold, throughput cutoff, Russian roulette, and firefly radiance caps.
2. **World-cache path** (World Cache on, default). A single short live cosine-hemisphere bounce with a **22-step DDA budget** is traced per pixel, then terminated into a frozen world-space radiance cache that stands in for all further bounces. Gold traces one sharp mirror ray, then the cache supplies the indirect term at the diffuse hit.

### Temporal reprojection, denoising, composite

- Temporal reprojection accumulates the 1-SPP input across frames with geometry and normal rejection and YCoCg variance clipping of Karis-compressed radiance. History stores a raw sample count from 1 to 128.
- 0 to 3 demodulated edge-stopping À-trous passes (default 2), 3x3 kernel. Filtering operates on demodulated irradiance, so albedo detail survives. Sky and emissive pixels pass through unfiltered.
- Composite re-modulates albedo, applies exposure, ACES filmic tonemap, gamma, and FXAA, then upscales to the canvas.
- Render scale 0.35x to 1.0x (default 0.75x) sets the internal resolution. Tracing, accumulation, and denoising run at the internal resolution.

## Semi-Baked World-Space Radiance Cache

The cache stores a **`32x32x32` grid of probes** in a **`256x128` `RGBA16F` ping-pong atlas** (8x4 tiles of 32x32), plus a `32x32x32` `RGBA16F` `TEXTURE_3D` copy used for hardware-filtered trilinear sampling with one `texture()` fetch. Each probe holds one **isotropic RGB running mean of radiance contributions** sampled in uniformly distributed directions. It is not a clean demodulated irradiance field: shaded cache-ray hits fold in the albedo of the material they hit, the eventual camera-visible receiving surface albedo is applied later in the primary composite path, and the sky miss term excludes the sun disk. Alpha stores the accumulated sample count.

- Probe placement: each probe covers a `2x2x2` block of fine voxels, and its sample origin sits in the air voxels of that block.
- Fully solid `2x2x2` blocks stay zeroed and frozen so buried probes never leak light through walls.
- Progressive ray schedule per update: 4 rays while a probe has fewer than 8 samples, 2 rays until 24 samples, 1 ray after. Step budgets shrink once a probe has 4 or more samples.
- Sample-cap freeze: once a probe reaches `Max Cache Samples` (default 48), the update pass is skipped on the CPU and zero rays are traced.
- Limitations: each probe stores one isotropic RGB value, so directional information is lost. The cache ignores the dynamic point light. It is **not true SSGI**. It is an approximate isotropic radiance cache with a one-bounce live final gather sampled by a short 22-step ray, not a physically exact solution.

### Per-ray estimator (`cache_update.frag`)

Each update traces uniform-sphere directions from the probe's air-voxel center. One ray returns one of three terms, clamped to `3.5`:

- **Sky miss**: procedural sky gradient without the sun disk, scaled by `0.55`. The sun disk is excluded because direct sun is handled by NEE in `pathtrace.frag`.
- **Emissive hit**: the material emission, scaled by `0.85`.
- **Shaded material hit**: `albedo * (direct sun NEE + 0.45 * previous cache value)`. The NEE term is one shadow ray and contributes `sunIntensity * ndl / pi` when unoccluded. The previous-cache feedback is a single-bounce approximation read at the hit and is enabled once the probe has 2 or more samples.

The rays of one update are averaged, then folded into the probe as a running mean: `mix(previous, mean, 1 / newSampleCount)`. The sample count rises by 1 per update.

Because the probe value is a uniform-sphere mean, it has no directional or surface-normal dependence. The pathtracer uses it as the demodulated indirect term at a diffuse hit, which is an approximation: for non-isotropic incident lighting the value can differ from the true normal-dependent `E / pi` irradiance term for that surface.

### Cache invalidation

| Change | Effect on the static cache |
|---|---|
| Sun direction change (elevation or azimuth) | Full rebake. `setConfig` marks the change and calls `invalidateCache()`: both cache targets are cleared and every probe restarts from zero. |
| Sun intensity change | Full rebake. `setConfig` marks the change and calls `invalidateCache()`, same path as a sun direction change. |
| Small voxel edit | Partial `texSubImage3D` upload of the dirty sub-box, then a soft rebake: the sample counter rewinds so stale GI blends out instead of flashing black. |
| Full world change (scene regenerate, mode switch) | Full volume re-upload and cache invalidated from scratch. |

Camera movement and the orbiting dynamic light do not invalidate the cache.

## Live pipeline order

Each frame, in order:

1. World cache update (`cache_update.frag`), conditionally, while the bake has not converged. The pass stops after convergence and stays skipped until invalidated.
2. Pathtrace (`pathtrace.frag`) with MRT outputs: demodulated radiance with DDA step count in alpha, world normal with linear depth, and albedo with a sky/emissive flag.
3. Temporal reprojection (`temporal.frag`).
4. 0 to 3 À-trous denoise passes (`atrous.frag`).
5. Composite to the canvas (`composite.frag`).
6. Weapon viewmodel overlay, only in Corridor FPS mode.

The cache update runs before tracing so the pathtracer reads the freshest cache state.

## Controls

### Both modes

| Input | Action |
|---|---|
| Drag, double-click, or `L` / `P` | Mouse look. Double-click, `L`, and `P` toggle pointer lock. |
| `C` | Collapse or expand the control panel |
| `H` | Hide or show the HUD |

### Corridor FPS mode

| Input | Action |
|---|---|
| `WASD` or arrow keys | Move |
| `Shift` | Sprint (only while moving forward, not crouching) |
| `Space` | Jump |
| `Ctrl` | Crouch |
| Left mouse button | Fire. Hold for automatic weapons. |
| `R` | Reload |
| `1`-`5` (or numpad `1`-`5`), or HUD weapon pills | Select weapon: AK-47, M4A1, MP5-NAVY, Desert Eagle, Tactical Knife |
| Mouse wheel or `Q` | Cycle weapon |
| `B` | Re-bake cache |
| `M` | Mute audio |

### Courtyard Sandbox mode

| Input | Action |
|---|---|
| `WASD` | Move |
| `Space` / `Shift` | Fly up / down |
| Left click or `F` | Break voxel (CPU raycast, 60 units) |
| Right click or `G` | Place selected material on the hit face |
| `1`-`8` (or numpad `1`-`8`), or hotbar click | Select material |
| `R` | Re-bake cache |
| `Reset Scene` button | Regenerate the courtyard scene |

## Configuration

All settings live in the top-right control panel.

| Setting | Range | Default |
|---|---|---|
| Render Scale | 0.35x to 1.0x | 0.75x |
| GI Bounces | 1 to 3 | 2 |
| À-Trous Denoise Passes | 0 to 3 | 2 |
| Temporal Reprojection | on / off | on |
| Dynamic Orbiting Light | on / off | on |
| Semi-Baked World Cache | on / off | on |
| World Cache Strength | 0 to 2 | 1.0 |
| Max Cache Samples | 16 to 96 | 48 |
| Sun Elevation | 5 to 90 degrees | 45 degrees |
| Sun Azimuth | 0 to 360 degrees | 35 degrees |
| Exposure | 0.4 to 2 | 1.0 |
| Debug view | 0 to 8 | 0 |
| Split Position | 0 to 1 | 0.5 (debug view 6 only) |

## Debug views

| Value | View |
|---|---|
| 0 | Full Pseudo-PT (denoised, re-modulated, FXAA) |
| 1 | Raw 1-SPP |
| 2 | Irradiance only (demodulated, no albedo) |
| 3 | World-space normals |
| 4 | Linear depth |
| 5 | DDA steps heatmap |
| 6 | Split screen (raw on the left, denoised on the right) |
| 7 | World Cache only |
| 8 | Cache convergence heatmap |

## Run locally

Serve the project root over HTTP. ES modules do not load from `file://`.

```sh
python -m http.server 8080
```

or

```sh
npx --yes serve -l 8080 .
```

On Windows, `run.bat` does the same thing, tries `py -3` then `python`, and
accepts an optional port argument (default 8080).

Open `http://localhost:8080`.

Requirements:

- A WebGL2-capable browser and GPU.
- `EXT_color_buffer_float` is required for the HDR render targets. The engine throws at init if it is missing.
- No build step and no rendering dependencies. `package.json` lists `playwright` only for local browser automation scripts.

## Project layout

```
index.html            Renderer Lab landing page and reference-scene gallery
lab.css               Renderer Lab responsive layout and visual styling
game.html             Original WebGL app, legacy FPS and Courtyard modes
styles.css            Legacy gameplay HUD and renderer control styling
run.bat               Windows launcher for the static server
src/main.js           Boot, mode switching, frame loop, FPS HUD wiring
src/engine.js         WebGL2 engine: render targets, voxel upload, cache, pass order
src/world.js          JS VoxelWorld, occupancy grid, CPU DDA, corridor and courtyard scenes
src/camera.js         Fly camera and matrix math
src/ui.js             HUD wiring, pointer lock, voxel editing, telemetry
src/fps.js            Corridor FPS gameplay: movement, weapons, bots, waves
src/audio.js          Web Audio sound engine
src/viewmodel.js      Weapon viewmodel overlay
src/mdl_loader.js     Loader for the viewmodel .mdl assets
shaders/              GLSL ES 3.00 passes
  fullscreen.vert     Fullscreen triangle
  pathtrace.frag      Primary rays, NEE, indirect GI
  cache_update.frag   World cache probe update
  temporal.frag       Temporal reprojection and accumulation
  atrous.frag         Edge-stopping À-trous denoiser
  composite.frag      Albedo re-modulation, tonemap, FXAA, debug views
asset/models/         Weapon .mdl files (5 are used by src/fps.js)
asset/sound/weapons/  Weapon fire, reload, and draw sounds
asset/textures/       Three material textures for the corridor mode
asset/previews/       Static screenshots of the five renderer reference scenes
test/harness.html     Same-origin deterministic render harness wrapper
tools/reference-gi.mjs  CPU first-bounce angular-integral reference
tools/capture-baseline.mjs  Playwright canvas capture + JSON manifest tool
tools/capture-scene-previews.mjs  Regenerate Renderer Lab scene thumbnails
tools/test-reference-gi.mjs  CPU estimator and scene tests
tools/test-renderer-lab.mjs  Renderer Lab, legacy route, and harness smoke tests
docs/RENDERING_ROADMAP.md  Staged rendering research roadmap
docs/RADIOMETRY.md    Phase 0 measurements, interpretation, and open items
docs/baseline/        CPU reference JSON and SwiftShader baseline PNGs/manifests
rust-core/            Rust crate mirroring the JS world (not loaded at runtime)
```

## Rust WASM core

`rust-core/` is a zero-dependency Rust crate (`pseudo-pt-rust-core` 0.1.0,
edition 2021, `cdylib` plus `rlib`) that mirrors the JS world: the
`64x64x64` `VoxelWorld`, its `16x16x16` occupancy grid, a procedural scene
generator, and an Amanatides and Woo DDA raycast with the same occupancy skip.

It exposes an opaque-handle C ABI (`world_new`, `world_free`, `world_ptr`,
`world_len`, `world_get`, `world_set`, `world_raycast`, `world_occupancy_ptr`,
`world_rebuild_occupancy`, and related helpers) so it can be instantiated from
JS with `WebAssembly.instantiate` and no `wasm-bindgen`.

```sh
rustup target add wasm32-unknown-unknown
cd rust-core
cargo test --release
cargo build --release --target wasm32-unknown-unknown
# -> target/wasm32-unknown-unknown/release/pseudo_pt_rust_core.wasm
```

**Status: the browser build does not load the WASM module.** `src/` contains
no `WebAssembly` or `.wasm` reference, and `src/main.js` imports the JavaScript
`VoxelWorld`. The crate is a parallel reference implementation, not a runtime
dependency.

## Phase 0 research harness

The deterministic reference-scene harness is available separately from the normal FPS boot:

```text
http://localhost:8080/test/harness.html?scene=cornell&frames=16&seed=1
```

Supported scenes: `cornell`, `window`, `emissive`, `thinwall`, and `dynlight`. The wrapper embeds the real renderer in `iframe#app-frame`; the app frame publishes `window.__PSEUDO_PT_HARNESS__` once the renderer and capture loop are ready. See `test/harness.html` for the API contract and URL overrides.

**Capture vs. preview.** The plain route renders nothing on its own: the render loop stays paused until a capture controller (`tools/capture-baseline.mjs`) calls `renderFrames()`, which keeps captures deterministic. To look at the renderer in a browser, opt into preview mode:

```text
http://localhost:8080/test/harness.html?preview=1&scene=cornell&frames=16
```

With `preview=1` the wrapper steps `renderFrames()` once after the harness is ready (`frames` default 8, clamped to 1..256; all scene and render parameters are forwarded as usual). A `#harness-status` badge reports `loading`, `ready`, `rendering`, `complete` or `error` (also in `data-state`) so visual QA can wait for completion. Run `node tools/test-harness-preview.mjs` against a running server to check this automatically.

CPU-only reference tests and measurements:

```sh
node tools/test-reference-gi.mjs
node tools/reference-gi.mjs --scene all --samples 2048 --seed 1 --pretty --output docs/baseline/cpu-reference-2048.json
```

Capture a short SwiftShader baseline (requires the installed Playwright Chromium browser):

```sh
node tools/capture-baseline.mjs --tier swiftshader --scenes all --views 0,2,7 --frames 16 --max-cache-samples 8 --render-scale 0.35 --output docs/baseline/swiftshader
```

Pass `--tier native` on a machine with the target GPU for a hardware run. The tool records the actual WebGL renderer string. SwiftShader is software rendering, not a GPU performance tier. The optional `--repeat` flag checks byte-identical canvas captures for the first scene/view.

The CPU reference is a direct/emissive first-bounce approximation, not path-tracer ground truth. The capture seed is currently bookkeeping only; shader sampling is driven by frame index and pixel position. See `docs/RADIOMETRY.md` for current measurements, definitions, limitations, and M0 work still outstanding.
## Troubleshooting

- **WebGL2 error banner**: enable hardware acceleration, update GPU drivers, use a recent Chrome, Edge, or Firefox.
- **Float target error**: the GPU or driver lacks `EXT_color_buffer_float`. The engine refuses to start without it.
- **Black screen or frozen frame**: open DevTools. Engine warnings are logged with the `[pseudo-pt]` prefix and fatal init errors appear in the page error banner.
- **Low frame rate**: lower `Render Scale`, set `GI Bounces` to 1, reduce À-trous passes, or switch to debug view 1 to isolate denoiser cost.
- **Stale GI after a sun change**: sun updates are debounced about 150 ms, so the rebake starts shortly after the drag settles.

## Deploy to Vercel

This repository is a static browser app: there is no build step or server-side runtime. Import `JessenReinhart/pseudo-pt-3d` into Vercel and use these project settings:

- Framework Preset: **Other**
- Root Directory: `.`
- Build Command: leave empty
- Output Directory: `.`
- Install Command: leave empty

Vercel serves the Renderer Lab landing page (`index.html`) at `/`, the legacy FPS/Courtyard app (`game.html`) at `/game.html`, and the deterministic renderer harness at `/test/harness.html`. The harness embeds `game.html?harness=1` so it can use the same renderer without starting gameplay. The app loads its ES modules, GLSL shaders, textures, models, and audio directly from the repository paths. `vercel.json` adds basic response security headers; it does not change the renderer or require a build. Every push to the connected production branch can trigger a new deployment, while other branches receive preview deployments.
