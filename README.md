# Pseudo Path Tracing 3D

A real-time 3D voxel renderer designed to run smoothly on **older GPUs**,
built around `WebGL2` and a `64x64x64` `TEXTURE_3D` grid.

> No build step. No CDN dependencies. No framework.

## Architecture

| Stage | Technique | Why it stays fast |
|---|---|---|
| Grid traversal | **Voxel DDA** (Amanatides & Woo) | One grid tap per step, no scene graph, no triangles |
| Shading | **1-SPP NEE** (next-event estimation) | One shadow ray per pixel, analytic direct light |
| GI | **Temporal Reprojection** temporal accumulation | Reuses history across frames, so 1 sample per frame looks like many |
| Denoising | **Demodulated À-Trous** 0-3 passes | Edge-aware smoothing that respects albedo, so flat areas stay sharp |

The pipeline renders at a scaled internal resolution (`Render Scale`
`0.35x-1.0x`, default `0.75x`), denoises at the scaled size, then
upscales to fullscreen. Optional **Debug Views** (raw 1-SPP, irradiance
only, normals, depth, DDA heatmap, raw|denoised split) are available in
the control panel.

```
Voxel DDA (shadow/GI) -> 1-SPP NEE -> Temporal accumulation -> Demodulated À-Trous -> Upscale
```

## Run locally

Serve the project root over HTTP (ES modules do not work from `file://`):

```sh
python3 -m http.server 8080
# or
bunx serve
# or
npx serve
```

Open `http://localhost:8080`. Requires a WebGL2-capable browser/GPU
(see `chrome://gpu` if it shows an error banner).

## Controls

| Input | Action |
|---|---|
| `WASD` + `Space` / `Shift` | Fly (up / down) |
| Drag / double-click / `L` | Mouse look (pointer lock) |
| Left click / `F` | Break voxel (raycast 60 units) |
| Right click / `G` | Place selected material on the face |
| `1`-`8` or hotbar click | Select material |
| `R` / `Reset Scene` | Regenerate default scene |
| `C` | Collapse control panel |
| `H` | Hide HUD |

## Compile `rust-core` to WASM

`rust-core/` is a zero-dependency Rust crate mirroring the JS world:
`64x64x64` `VoxelWorld`, procedural scene generator, and the same DDA
raycast, with `#[no_mangle] pub extern "C"` exports (`world_ptr`,
`world_len`, `world_set`, `world_get`, `world_raycast`,
`world_generate_default`).

```sh
rustup target add wasm32-unknown-unknown
cd rust-core
cargo test --release
cargo build --release --target wasm32-unknown-unknown
# -> target/wasm32-unknown-unknown/release/pseudo_pt_rust_core.wasm
```

Compiled with `opt-level = "s"` + LTO, the module is roughly **~15 KB** —
small enough to keep the `TEXTURE_3D` upload path single-threaded and
cache-friendly. The JS game does not load the WASM by default; it is a
ready-to-link engine core for the shader pipeline.

## Why this runs on older GPUs

1. **Render Scale 0.35x** first: pixel count drops quadratically
   (`0.75x` is ~56% of full-res pixels, `0.5x` is 25%).
2. **1 SPP** instead of many: one primary + one shadow ray per pixel;
   all extra quality comes from temporal reuse, not extra samples.
3. **Temporal Reprojection**: history blends carry over 90%+ of the
   signal, so noise decays without more ray tracing.
4. **Demodulated denoising**: blur operates on irradiance, not final
   color, so textures and normal detail survive the stabilisation.
5. **Dense grid, not meshes**: a `TEXTURE_3D` lookup replaces vertex
   submission, draw-call sorting, and shadow maps entirely.
6. **Configurable cost**: GI bounces `1-3`, À-Trous passes `0-3`, and
   7 debug views let you trade quality for fill rate at runtime.

## Project layout

```
index.html          Fullscreen canvas + HUD (telemetry, panel, hotbar)
styles.css          Dark glass HUD, no external fonts/CDN
src/main.js         Bootstraps world/camera/engine + RAF loop
src/ui.js           HUD wiring, input, voxel edit, telemetry
src/world.js        JS VoxelWorld + scene (SIBLING)
src/camera.js       JS fly camera (SIBLING)
src/engine.js       WebGL2 PseudoPathTracerEngine (SIBLING)
shaders/            GLSL passes (SIBLING)
rust-core/          Rust/WASM core: Cargo.toml + src/lib.rs
```

## Troubleshooting

- **WebGL2 banner**: enable hardware acceleration, update GPU drivers,
  and use a recent Chrome/Edge/Firefox/Safari.
- **Black screen**: open DevTools console; engine init errors are
  logged with `[pseudo-pt]` prefixes and shown in the error banner.
- **Low FPS**: drop `Render Scale` to `0.5x`, set GI Bounces to `1`,
  and reduce À-Trous passes to `1`. Try Debug View `1: Raw 1-SPP`
  to isolate denoiser cost.
