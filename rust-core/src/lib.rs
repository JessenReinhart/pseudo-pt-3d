//! Pseudo-PT Rust core: a zero-dependency voxel world, procedural scene
//! generator, and Amanatides & Woo 3D DDA raycast for the WebGL2
//! `TEXTURE_3D` shader pipeline.
//!
//! The world is a dense `64 x 64 x 64` byte grid (`u8` per voxel), laid out
//! as `index(x, y, z) = x + GRID_SIZE * (y + GRID_SIZE * z)` so the raw
//! buffer can be uploaded directly as a 3D texture with one
//! `texImage3D` call. Material ids are identical to the JS `MATERIALS`
//! table in `src/world.js`:
//!
//! | id | name          |
//! |----|---------------|
//! | 0  | Air           |
//! | 1  | Stone         |
//! | 2  | Red Brick     |
//! | 3  | Green Moss    |
//! | 4  | Blue Tile     |
//! | 5  | Gold Metal    |
//! | 6  | Warm Crystal  |
//! | 7  | Cyan Crystal  |
//! | 8  | White Plaster |
//!
//! A coarse `16 x 16 x 16` occupancy grid (one byte per `4 x 4 x 4` block
//! of voxels, 4096 bytes) tracks which macro cells contain any solid
//! voxel. `raycast_dda` uses it to skip empty space in O(1) per macro cell.
//!
//! ## Build to WASM
//!
//! ```sh
//! rustup target add wasm32-unknown-unknown
//! cargo build --release --target wasm32-unknown-unknown
//! # -> target/wasm32-unknown-unknown/release/pseudo_pt_rust_core.wasm
//! ```
//!
//! JS glue (with a tiny hand-rolled loader, no wasm-bindgen required):
//!
//! ```js
//! const bytes = await fetch('rust-core/target/wasm32-unknown-unknown/release/pseudo_pt_rust_core.wasm').then(r => r.arrayBuffer());
//! const { instance } = await WebAssembly.instantiate(bytes);
//! const ex = instance.exports;
//! const world = ex.world_new();
//! ex.world_generate_default(world);
//! const ptr = ex.world_ptr(world);   // *const u8 data buffer
//! const len = ex.world_len();        // 262144
//! const grid = new Uint8Array(ex.memory.buffer, ptr, len);
//! const occ = new Uint8Array(ex.memory.buffer, ex.world_occupancy_ptr(world), ex.world_occupancy_len()); // 4096
//! // slice() to detach before uploading if the buffer may grow.
//! gl.texImage3D(..., new Uint8Array(grid)); // or texSubImage3D for dirty edits
//! ```

#![allow(clippy::too_many_arguments)]


pub const GRID_SIZE: i32 = 64;
pub const GRID_SIZE_USIZE: usize = 64;
pub const WORLD_LEN: usize = GRID_SIZE_USIZE * GRID_SIZE_USIZE * GRID_SIZE_USIZE;

/// Fine voxels per occupancy macro cell along each axis.
pub const MACRO_CELL: usize = 4;
/// Occupancy grid dimension (`GRID_SIZE / MACRO_CELL`).
pub const OCC_GRID_SIZE: usize = GRID_SIZE_USIZE / MACRO_CELL;
/// Occupancy grid length (`16 * 16 * 16`).
pub const OCC_LEN: usize = OCC_GRID_SIZE * OCC_GRID_SIZE * OCC_GRID_SIZE;

/// Farthest distance a DDA ray may travel, in voxel units.
pub const DEFAULT_MAX_DIST: f32 = 60.0;

/// Hard cap on DDA iterations. A ray crossing a 64^3 grid can step at most
/// 64 times per axis (192 total) plus a margin for floating-point jitter.
pub const MAX_DDA_STEPS: u32 = 512;

// Material ids. Keep in sync with `MATERIALS` in `src/world.js`.
pub const MAT_AIR: u8 = 0;
pub const MAT_STONE: u8 = 1;
pub const MAT_RED_BRICK: u8 = 2;
pub const MAT_GREEN_MOSS: u8 = 3;
pub const MAT_BLUE_TILE: u8 = 4;
pub const MAT_GOLD_METAL: u8 = 5;
pub const MAT_WARM_CRYSTAL: u8 = 6;
pub const MAT_CYAN_CRYSTAL: u8 = 7;
pub const MAT_WHITE_PLASTER: u8 = 8;

/// Dense voxel grid plus coarse occupancy. `data[index]` is the material
/// id; `MAT_AIR` is empty. `occupancy[m]` is `1` when any voxel inside the
/// corresponding `4 x 4 x 4` block is non-zero.
#[derive(Clone, Debug)]
pub struct VoxelWorld {
    data: Vec<u8>,
    occupancy: Box<[u8; OCC_LEN]>,
}

#[inline]
fn macro_index(x: i32, y: i32, z: i32) -> usize {
    let mx = (x >> 2) as usize;
    let my = (y >> 2) as usize;
    let mz = (z >> 2) as usize;
    mx + OCC_GRID_SIZE * (my + OCC_GRID_SIZE * mz)
}

#[inline]
fn macro_coord_in_bounds(x: i32, y: i32, z: i32) -> bool {
    (x >> 2) >= 0 && (x >> 2) < OCC_GRID_SIZE as i32
        && (y >> 2) >= 0 && (y >> 2) < OCC_GRID_SIZE as i32
        && (z >> 2) >= 0 && (z >> 2) < OCC_GRID_SIZE as i32
}

impl VoxelWorld {
    pub fn new() -> Self {
        Self {
            data: vec![MAT_AIR; WORLD_LEN],
            occupancy: Box::new([0u8; OCC_LEN]),
        }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Raw data pointer suitable for a `TEXTURE_3D` upload. Valid until
    /// the world is mutated or freed; JS should `slice()` the view.
    pub fn as_ptr(&self) -> *const u8 {
        self.data.as_ptr()
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    /// Mutable slice over voxel data. Occupancy is NOT updated by writes
    /// through this slice; call [`rebuild_occupancy`](Self::rebuild_occupancy)
    /// afterwards.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Coarse occupancy grid (`OCC_LEN` bytes).
    pub fn occupancy(&self) -> &[u8; OCC_LEN] {
        &self.occupancy
    }

    /// Raw pointer to the occupancy grid (zero-copy FFI).
    pub fn occupancy_ptr(&self) -> *const u8 {
        self.occupancy.as_ptr()
    }

    #[inline]
    pub fn in_bounds(x: i32, y: i32, z: i32) -> bool {
        x >= 0 && x < GRID_SIZE && y >= 0 && y < GRID_SIZE && z >= 0 && z < GRID_SIZE
    }

    #[inline]
    fn index(x: i32, y: i32, z: i32) -> Option<usize> {
        if !Self::in_bounds(x, y, z) {
            return None;
        }
        Some(
            x as usize
                + GRID_SIZE_USIZE * (y as usize + GRID_SIZE_USIZE * (z as usize)),
        )
    }

    /// Occupancy of the macro cell containing `(x, y, z)`. Out of bounds is `0`.
    #[inline]
    pub fn macro_occupied(&self, x: i32, y: i32, z: i32) -> u8 {
        if !macro_coord_in_bounds(x, y, z) {
            return 0;
        }
        self.occupancy[macro_index(x, y, z)]
    }

    /// Recompute the whole occupancy grid from voxel data. O(WORLD_LEN).
    pub fn rebuild_occupancy(&mut self) {
        self.occupancy.fill(0);
        for z in 0..GRID_SIZE {
            for y in 0..GRID_SIZE {
                let row = (y as usize + GRID_SIZE_USIZE * z as usize) * GRID_SIZE_USIZE;
                for x in 0..GRID_SIZE {
                    if self.data[row + x as usize] != MAT_AIR {
                        self.occupancy[macro_index(x, y, z)] = 1;
                    }
                }
            }
        }
    }

    /// Re-scan one macro cell (O(64)) and update its occupancy bit.
    fn refresh_macro(&mut self, x: i32, y: i32, z: i32) {
        if !macro_coord_in_bounds(x, y, z) {
            return;
        }
        let mi = macro_index(x, y, z);
        let bx = (x >> 2) << 2;
        let by = (y >> 2) << 2;
        let bz = (z >> 2) << 2;
        let mut any = 0u8;
        'outer: for dz in 0..MACRO_CELL as i32 {
            for dy in 0..MACRO_CELL as i32 {
                for dx in 0..MACRO_CELL as i32 {
                    if self.get(bx + dx, by + dy, bz + dz) != MAT_AIR {
                        any = 1;
                        break 'outer;
                    }
                }
            }
        }
        self.occupancy[mi] = any;
    }

    /// Read a voxel. Out-of-bounds reads return [`MAT_AIR`] instead of
    /// panicking, which keeps raycasters and shaders simple.
    pub fn get(&self, x: i32, y: i32, z: i32) -> u8 {
        match Self::index(x, y, z) {
            Some(i) => self.data[i],
            None => MAT_AIR,
        }
    }

    /// Write a voxel. Out-of-bounds writes are silently ignored so JS
    /// edits never trap. Occupancy is updated incrementally: O(1) when
    /// writing a non-zero material, O(64) scan of the 4^3 block when
    /// clearing to air.
    pub fn set(&mut self, x: i32, y: i32, z: i32, mat: u8) {
        let Some(i) = Self::index(x, y, z) else {
            return;
        };
        self.data[i] = mat;
        if mat != MAT_AIR {
            // Fast path: the macro cell definitely contains a solid voxel.
            self.occupancy[macro_index(x, y, z)] = 1;
        } else {
            self.refresh_macro(x, y, z);
        }
    }

    /// Reset every voxel to air and clear the occupancy grid.
    pub fn clear(&mut self) {
        self.data.fill(MAT_AIR);
        self.occupancy.fill(0);
    }

    pub fn fill(&mut self, mat: u8) {
        self.data.fill(mat);
        self.rebuild_occupancy();
    }

    /// Procedural default scene: rolling terrain from a deterministic
    /// height field, a brick castle corner, a tiled pond, and trees.
    /// Pure integer math, no RNG state, so JS and WASM agree byte-for-byte.
    pub fn generate_default_scene(&mut self) {
        self.clear();

        // Rolling terrain. Height field is a smooth sum of two sine waves,
        // quantised to voxel steps. Y up, x/z across the grid.
        for z in 0..GRID_SIZE {
            for x in 0..GRID_SIZE {
                let height = terrain_height(x, z);
                for y in 0..=height {
                    let mat = if y == height {
                        // Beach ring near the pond height.
                        if height <= 8 { MAT_WHITE_PLASTER } else { MAT_GREEN_MOSS }
                    } else {
                        MAT_STONE
                    };
                    self.set(x, y, z, mat);
                }
            }
        }

        // Tiled pond: flatten a small depression.
        for z in 44..56 {
            for x in 44..56 {
                for y in 0..6 {
                    self.set(x, y, z, MAT_BLUE_TILE);
                }
            }
        }

        // Castle: two brick towers + a connecting wall on the north side.
        fill_box(self, 6, 0, 6, 13, 24, 13, MAT_RED_BRICK);
        fill_box(self, 6, 0, 20, 13, 18, 27, MAT_RED_BRICK);
        fill_box(self, 6, 0, 13, 22, 10, 20, MAT_RED_BRICK);
        // Crenellations.
        for i in (6..=13).step_by(2) {
            self.set(i, 25, 6, MAT_RED_BRICK);
            self.set(i, 25, 13, MAT_RED_BRICK);
        }
        // Stone keep.
        fill_box(self, 40, 0, 8, 52, 14, 20, MAT_STONE);
        self.set(46, 15, 9, MAT_STONE);
        self.set(46, 15, 19, MAT_STONE);

        // Trees: short wood trunks with leaf blobs.
        for &(tx, tz) in &[(24, 30), (32, 38), (18, 44), (36, 22), (28, 52)] {
            for y in 0..6 {
                self.set(tx, terrain_height(tx, tz) + 1 + y, tz, MAT_GOLD_METAL);
            }
            let top = terrain_height(tx, tz) + 6;
            for dz in -2i32..=2 {
                for dx in -2i32..=2 {
                    for dy in 0..=2 {
                        if dx.abs() + dy + dz.abs() <= 3 {
                            self.set(tx + dx, top + dy, tz + dz, MAT_GREEN_MOSS);
                        }
                    }
                }
            }
        }

        // Crystal windows on the keep.
        for y in 8..11 {
            self.set(40, y, 14, MAT_CYAN_CRYSTAL);
            self.set(52, y, 14, MAT_CYAN_CRYSTAL);
        }

        // Guard against any drift between `set` and the grid.
        #[cfg(debug_assertions)]
        {
            let mut check = self.clone();
            check.rebuild_occupancy();
            debug_assert_eq!(&*check.occupancy, &*self.occupancy);
        }
    }

    pub fn raycast(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
    ) -> Option<Hit> {
        raycast_dda(self, origin, dir, max_dist)
    }
}

impl Default for VoxelWorld {
    fn default() -> Self {
        Self::new()
    }
}

/// One DDA hit: the first solid voxel along the ray.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub voxel: [i32; 3],
    pub normal: [i32; 3],
    pub material: u8,
    pub distance: f32,
    pub steps: u32,
}

/// Deterministic terrain height in `[4, 18]`, smooth over x/z.
fn terrain_height(x: i32, z: i32) -> i32 {
    let fx = x as f32 / GRID_SIZE as f32;
    let fz = z as f32 / GRID_SIZE as f32;
    let h = 11.0 + 4.0 * (fx * 6.2831 * 2.0).sin() * (fz * 6.2831 * 1.5).cos()
        + 2.5 * (fx * 6.2831 * 4.0 + fz * 6.2831 * 3.0).sin();
    h.round().clamp(4.0, 18.0) as i32
}

fn fill_box(world: &mut VoxelWorld, x0: i32, y0: i32, z0: i32, x1: i32, y1: i32, z1: i32, mat: u8) {
    for z in z0..=z1 {
        for y in y0..=y1 {
            for x in x0..=x1 {
                world.set(x, y, z, mat);
            }
        }
    }
}

/// Amanatides & Woo voxel traversal accelerated by the coarse occupancy
/// grid: empty 4^3 macro cells are skipped in a single step.
///
/// - `dir` need not be normalised but should be non-zero; components of
///   exactly `0.0` are handled (that axis never steps).
/// - Returns `None` on a miss, including when the ray exits the grid
///   before `max_dist`.
/// - A ray starting inside a solid voxel reports an immediate hit with
///   distance `0`, normal `[0, 1, 0]`, and `steps = 0`.
pub fn raycast_dda(world: &VoxelWorld, origin: [f32; 3], dir: [f32; 3], max_dist: f32) -> Option<Hit> {
    if !max_dist.is_finite() || max_dist <= 0.0 {
        return None;
    }
    if !(origin.iter().all(|v| v.is_finite()) && dir.iter().all(|v| v.is_finite())) {
        return None;
    }
    let len_sq = dir.iter().map(|v| v * v).sum::<f32>();
    if len_sq == 0.0 {
        return None;
    }

    let length = len_sq.sqrt();
    let dir = [dir[0] / length, dir[1] / length, dir[2] / length];
    let mut voxel = [
        origin[0].floor() as i32,
        origin[1].floor() as i32,
        origin[2].floor() as i32,
    ];

    // Starting inside a solid voxel is an immediate hit.
    let start_mat = world.get(voxel[0], voxel[1], voxel[2]);
    if start_mat != MAT_AIR {
        return Some(Hit {
            voxel,
            normal: [0, 1, 0],
            material: start_mat,
            distance: 0.0,
            steps: 0,
        });
    }

    let mut step = [0i32; 3];
    let mut t_delta = [f32::INFINITY; 3];
    let mut t_max = [f32::INFINITY; 3];

    for axis in 0..3 {
        let d = dir[axis];
        if d > 0.0 {
            step[axis] = 1;
            t_delta[axis] = 1.0 / d;
            t_max[axis] = ((voxel[axis] as f32 + 1.0) - origin[axis]) / d;
        } else if d < 0.0 {
            step[axis] = -1;
            t_delta[axis] = 1.0 / -d;
            t_max[axis] = (origin[axis] - voxel[axis] as f32) / -d;
        } else {
            step[axis] = 0;
        }
    }

    let mut t;
    let mut normal;
    let mut steps: u32 = 0;

    while steps < MAX_DDA_STEPS {
        // Advance along the smallest t_max axis.
        let axis = if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] {
            0
        } else if t_max[1] <= t_max[2] {
            1
        } else {
            2
        };

        t = t_max[axis];
        if t > max_dist {
            return None;
        }
        voxel[axis] += step[axis];
        normal = [0, 0, 0];
        normal[axis] = -step[axis];
        t_max[axis] += t_delta[axis];
        steps += 1;

        let mat = world.get(voxel[0], voxel[1], voxel[2]);
        if mat != MAT_AIR {
            return Some(Hit {
                voxel,
                normal,
                material: mat,
                distance: t,
                steps,
            });
        }
        // Early-out once outside the grid: for a convex box the ray
        // cannot re-enter, so there is nothing left to hit.
        if !VoxelWorld::in_bounds(voxel[0], voxel[1], voxel[2]) {
            return None;
        }

        // Occupancy skip: the current voxel is empty and so is its whole
        // macro cell. Jump to the ray's exit from that 4^3 block.
        if world.macro_occupied(voxel[0], voxel[1], voxel[2]) == 0 {
            steps += 1;
            if !skip_empty_macro(world, origin, dir, step, &mut voxel, &mut t_max, &mut t, &mut normal, max_dist) {
                return None;
            }
            if !VoxelWorld::in_bounds(voxel[0], voxel[1], voxel[2]) {
                return None;
            }
            let mat = world.get(voxel[0], voxel[1], voxel[2]);
            if mat != MAT_AIR {
                return Some(Hit {
                    voxel,
                    normal,
                    material: mat,
                    distance: t,
                    steps,
                });
            }
        }
    }

    None
}

/// Advance `voxel` to the first fine voxel at or beyond the exit of its
/// (empty) macro cell. Returns `false` when the exit lies past `max_dist`.
/// `normal` keeps the face crossed on entry to the skipped cell, which is
/// the face of the macro boundary; fine stepping resumes afterwards.
fn skip_empty_macro(
    world: &VoxelWorld,
    origin: [f32; 3],
    dir: [f32; 3],
    step: [i32; 3],
    voxel: &mut [i32; 3],
    t_max: &mut [f32; 3],
    t: &mut f32,
    normal: &mut [i32; 3],
    max_dist: f32,
) -> bool {
    const EPS: f32 = 1e-5;
    // Loop over consecutive empty macro cells; bounded by MAX_DDA_STEPS
    // via the caller's step accounting.
    for _ in 0..MAX_DDA_STEPS {
        // Distance at which the ray exits this macro cell per axis.
        let mut t_exit = f32::INFINITY;
        let mut exit_axis = usize::MAX;
        for axis in 0..3 {
            if step[axis] == 0 {
                continue;
            }
            let boundary = if step[axis] > 0 {
                ((voxel[axis] >> 2) + 1) as f32 * MACRO_CELL as f32
            } else {
                (voxel[axis] >> 2) as f32 * MACRO_CELL as f32
            };
            let ta = (boundary - origin[axis]) / dir[axis];
            if ta < t_exit {
                t_exit = ta;
                exit_axis = axis;
            }
        }
        if !(t_exit.is_finite()) || t_exit > max_dist {
            return false;
        }
        if t_exit <= *t {
            // Numerical stall: nudge forward one fine step to guarantee progress.
            t_exit = *t + EPS;
        }

        // New voxel coordinates at t_exit, nudged across the boundary on
        // stepping axes so floor() lands on the far side.
        for axis in 0..3 {
            let mut p = origin[axis] + dir[axis] * t_exit;
            if step[axis] != 0 {
                p += step[axis] as f32 * EPS;
            }
            voxel[axis] = p.floor() as i32;
        }
        *t = t_exit;
        if exit_axis != usize::MAX {
            *normal = [0, 0, 0];
            normal[exit_axis] = -step[exit_axis];
        }

        // Rebuild t_max for each stepping axis from the new voxel.
        for axis in 0..3 {
            if step[axis] > 0 {
                t_max[axis] = ((voxel[axis] as f32 + 1.0) - origin[axis]) / dir[axis];
            } else if step[axis] < 0 {
                t_max[axis] = (origin[axis] - voxel[axis] as f32) / -dir[axis];
            }
        }

        // Out of the grid along a stepping axis: cannot re-enter.
        for axis in 0..3 {
            let v = voxel[axis];
            if (v < 0 && step[axis] <= 0) || (v >= GRID_SIZE && step[axis] >= 0) {
                return false;
            }
        }

        if world.macro_occupied(voxel[0], voxel[1], voxel[2]) != 0 {
            return true;
        }
    }
    false
}

/* ------------------------------------------------------------- WASM FFI
 *
 * Opaque-handle API: `world_new` allocates a world with
 * `Box::into_raw`; JS owns the handle and must call `world_free` once
 * at shutdown. `world_ptr` + `world_len` are the fast path for a whole
 * grid upload; `world_occupancy_ptr` + `world_occupancy_len` expose the
 * coarse grid; `world_get`/`world_set`/`world_raycast` support edits.
 */

fn valid_world<'a>(world: *const VoxelWorld) -> Option<&'a VoxelWorld> {
    if world.is_null() {
        None
    } else {
        // SAFETY: pointer comes from `world_new` or `world_new_default`
        // and is only used while the JS side still owns it.
        unsafe { Some(&*world) }
    }
}

fn valid_world_mut<'a>(world: *mut VoxelWorld) -> Option<&'a mut VoxelWorld> {
    if world.is_null() {
        None
    } else {
        // SAFETY: as above; the JS side aliases no other reference while
        // a `*mut` call is in flight.
        unsafe { Some(&mut *world) }
    }
}

/// Allocate an empty world. Returns a non-null handle or null on failure.
#[no_mangle]
pub extern "C" fn world_new() -> *mut VoxelWorld {
    Box::into_raw(Box::new(VoxelWorld::new())) as *mut VoxelWorld
}

/// Allocate a world pre-filled with the default scene.
#[no_mangle]
pub extern "C" fn world_new_default() -> *mut VoxelWorld {
    let mut world = VoxelWorld::new();
    world.generate_default_scene();
    Box::into_raw(Box::new(world)) as *mut VoxelWorld
}

/// Free a handle from [`world_new`] / [`world_new_default`]. Null-safe.
#[no_mangle]
pub extern "C" fn world_free(world: *mut VoxelWorld) {
    if world.is_null() {
        return;
    }
    // SAFETY: paired with `Box::into_raw` above; called exactly once per
    // handle by the JS owner.
    unsafe {
        drop(Box::from_raw(world));
    }
}

/// Pointer to the raw `u8` voxel buffer (`WORLD_LEN` bytes).
/// Returns null for a null world.
#[no_mangle]
pub extern "C" fn world_ptr(world: *const VoxelWorld) -> *const u8 {
    match valid_world(world) {
        Some(w) => w.as_ptr(),
        None => core::ptr::null(),
    }
}

/// Byte length of the voxel buffer (64^3 = 262144).
#[no_mangle]
pub extern "C" fn world_len() -> usize {
    WORLD_LEN
}

/// Pointer to the coarse occupancy grid (`OCC_LEN` = 4096 bytes, one
/// byte per 4^3 macro cell, `1` = contains any solid voxel).
/// Zero-copy: valid until the world is mutated or freed.
/// Returns null for a null world.
#[no_mangle]
pub extern "C" fn world_occupancy_ptr(world: *const VoxelWorld) -> *const u8 {
    match valid_world(world) {
        Some(w) => w.occupancy_ptr(),
        None => core::ptr::null(),
    }
}

/// Byte length of the occupancy grid (16^3 = 4096).
#[no_mangle]
pub extern "C" fn world_occupancy_len() -> usize {
    OCC_LEN
}

/// Occupancy grid dimension (16), for JS-side indexing.
#[no_mangle]
pub extern "C" fn world_occupancy_size() -> i32 {
    OCC_GRID_SIZE as i32
}

/// Grid dimension (64), for texture-shape setup from JS.
#[no_mangle]
pub extern "C" fn world_grid_size() -> i32 {
    GRID_SIZE
}

/// Set a voxel. Out-of-bounds writes are ignored; null world is a no-op.
#[no_mangle]
pub extern "C" fn world_set(world: *mut VoxelWorld, x: i32, y: i32, z: i32, mat: u8) {
    if let Some(w) = valid_world_mut(world) {
        w.set(x, y, z, mat);
    }
}

/// Get a voxel. Out-of-bounds (or null world) returns [`MAT_AIR`].
#[no_mangle]
pub extern "C" fn world_get(world: *const VoxelWorld, x: i32, y: i32, z: i32) -> u8 {
    match valid_world(world) {
        Some(w) => w.get(x, y, z),
        None => MAT_AIR,
    }
}

/// Regenerate the procedural default scene in place.
#[no_mangle]
pub extern "C" fn world_generate_default(world: *mut VoxelWorld) -> i32 {
    if let Some(w) = valid_world_mut(world) {
        w.generate_default_scene();
        1
    } else {
        0
    }
}

/// Reset every voxel to air and clear the occupancy grid.
#[no_mangle]
pub extern "C" fn world_clear(world: *mut VoxelWorld) -> i32 {
    if let Some(w) = valid_world_mut(world) {
        w.clear();
        1
    } else {
        0
    }
}

/// Recompute the occupancy grid from voxel data (after bulk writes via
/// `world_ptr` on the JS side, or as a consistency check).
#[no_mangle]
pub extern "C" fn world_rebuild_occupancy(world: *mut VoxelWorld) -> i32 {
    if let Some(w) = valid_world_mut(world) {
        w.rebuild_occupancy();
        1
    } else {
        0
    }
}

/// DDA raycast. Returns 1 on hit (and writes outputs), 0 on miss.
/// Null out-pointers are tolerated (that component is skipped).
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn world_raycast(
    world: *const VoxelWorld,
    ox: f32,
    oy: f32,
    oz: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    max_dist: f32,
    out_voxel: *mut i32,
    out_normal: *mut i32,
    out_material: *mut u8,
    out_distance: *mut f32,
) -> i32 {
    let Some(w) = valid_world(world) else {
        return 0;
    };
    let Some(hit) = raycast_dda(w, [ox, oy, oz], [dx, dy, dz], max_dist) else {
        return 0;
    };
    // SAFETY: JS provides writable out-pointers with room for 3 i32s.
    unsafe {
        if !out_voxel.is_null() {
            out_voxel.write(hit.voxel[0]);
            out_voxel.add(1).write(hit.voxel[1]);
            out_voxel.add(2).write(hit.voxel[2]);
        }
        if !out_normal.is_null() {
            out_normal.write(hit.normal[0]);
            out_normal.add(1).write(hit.normal[1]);
            out_normal.add(2).write(hit.normal[2]);
        }
        if !out_material.is_null() {
            out_material.write(hit.material);
        }
        if !out_distance.is_null() {
            out_distance.write(hit.distance);
        }
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled_world() -> VoxelWorld {
        let mut world = VoxelWorld::new();
        world.set(32, 32, 32, MAT_STONE);
        world
    }

    fn expected_occupancy(world: &VoxelWorld) -> Vec<u8> {
        let mut occ = vec![0u8; OCC_LEN];
        for z in 0..GRID_SIZE {
            for y in 0..GRID_SIZE {
                for x in 0..GRID_SIZE {
                    if world.get(x, y, z) != MAT_AIR {
                        occ[macro_index(x, y, z)] = 1;
                    }
                }
            }
        }
        occ
    }

    #[test]
    fn material_ids_match_src_world_js() {
        assert_eq!(MAT_AIR, 0);
        assert_eq!(MAT_STONE, 1);
        assert_eq!(MAT_RED_BRICK, 2);
        assert_eq!(MAT_GREEN_MOSS, 3);
        assert_eq!(MAT_BLUE_TILE, 4);
        assert_eq!(MAT_GOLD_METAL, 5);
        assert_eq!(MAT_WARM_CRYSTAL, 6);
        assert_eq!(MAT_CYAN_CRYSTAL, 7);
        assert_eq!(MAT_WHITE_PLASTER, 8);
    }

    #[test]
    fn new_world_is_all_air() {
        let world = VoxelWorld::new();
        assert_eq!(world.len(), WORLD_LEN);
        assert_eq!(world.len(), 262144);
        assert_eq!(world.get(0, 0, 0), MAT_AIR);
        assert_eq!(world.get(63, 63, 63), MAT_AIR);
        assert_eq!(world.occupancy().len(), 4096);
        assert!(world.occupancy().iter().all(|&v| v == 0));
    }

    #[test]
    fn set_get_roundtrip() {
        let mut world = VoxelWorld::new();
        world.set(10, 20, 30, MAT_GOLD_METAL);
        assert_eq!(world.get(10, 20, 30), MAT_GOLD_METAL);
        world.set(10, 20, 30, MAT_AIR);
        assert_eq!(world.get(10, 20, 30), MAT_AIR);
    }

    #[test]
    fn out_of_bounds_is_air_and_never_panics() {
        let mut world = VoxelWorld::new();
        world.set(-1, 0, 0, MAT_STONE);
        world.set(64, 64, 64, MAT_STONE);
        world.set(i32::MAX, 0, 0, MAT_STONE);
        assert_eq!(world.get(-1, 0, 0), MAT_AIR);
        assert_eq!(world.get(100, 100, 100), MAT_AIR);
        assert_eq!(world.get(i32::MIN, 0, 0), MAT_AIR);
        assert_eq!(world.macro_occupied(-1, 0, 0), 0);
        assert_eq!(world.macro_occupied(64, 64, 64), 0);
    }

    #[test]
    fn occupancy_set_marks_macro_cell() {
        let mut world = VoxelWorld::new();
        assert_eq!(world.occupancy()[macro_index(5, 5, 5)], 0);
        world.set(5, 5, 5, MAT_STONE);
        assert_eq!(world.occupancy()[macro_index(5, 5, 5)], 1);
        assert_eq!(world.occupancy().iter().filter(|&&v| v == 1).count(), 1);
        assert_eq!(world.occupancy(), &expected_occupancy(&world)[..]);
    }

    #[test]
    fn occupancy_clear_rescans_block_only() {
        let mut world = VoxelWorld::new();
        world.set(5, 5, 5, MAT_STONE);
        world.set(7, 7, 7, MAT_STONE); // same macro cell (4..8)
        world.set(5, 5, 5, MAT_AIR);
        assert_eq!(world.occupancy()[macro_index(5, 5, 5)], 1, "sibling voxel keeps cell occupied");
        world.set(7, 7, 7, MAT_AIR);
        assert_eq!(world.occupancy()[macro_index(5, 5, 5)], 0, "cell empties once block is air");
        assert!(world.occupancy().iter().all(|&v| v == 0));
    }

    #[test]
    fn occupancy_matches_rebuild_after_random_edits() {
        let mut world = VoxelWorld::new();
        // Deterministic pseudo-random edits.
        let mut s = 0x1234_5678u32;
        for _ in 0..2000 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let x = (s >> 8) % 64;
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let y = (s >> 8) % 64;
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let z = (s >> 8) % 64;
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let mat = ((s >> 16) % 10) as u8;
            world.set(x as i32, y as i32, z as i32, mat);
        }
        let incremental = world.occupancy().to_vec();
        world.rebuild_occupancy();
        assert_eq!(world.occupancy(), &incremental[..]);
        assert_eq!(world.occupancy(), &expected_occupancy(&world)[..]);
    }

    #[test]
    fn occupancy_clear_resets_grid() {
        let mut world = filled_world();
        world.clear();
        assert!(world.occupancy().iter().all(|&v| v == 0));
        assert!(world.as_slice().iter().all(|&v| v == MAT_AIR));
    }

    #[test]
    fn occupancy_after_generate_default_is_accurate() {
        let mut world = VoxelWorld::new();
        world.generate_default_scene();
        let incremental = world.occupancy().to_vec();
        assert!(incremental.iter().any(|&v| v == 1), "scene must occupy cells");
        world.rebuild_occupancy();
        assert_eq!(world.occupancy(), &incremental[..]);
        assert_eq!(world.occupancy(), &expected_occupancy(&world)[..]);
        // Floor layer means every x/z macro column is occupied at y=0.
        for mz in 0..OCC_GRID_SIZE {
            for mx in 0..OCC_GRID_SIZE {
                let i = macro_index((mx * MACRO_CELL) as i32, 0, (mz * MACRO_CELL) as i32);
                assert_eq!(world.occupancy()[i], 1, "floor macro mx={mx} mz={mz}");
            }
        }
        // Sky is empty.
        assert_eq!(world.occupancy()[macro_index(32, 63, 32)], 0);
        assert_ne!(world.occupancy()[macro_index(32, 0, 32)], 0);
    }

    #[test]
    fn fill_updates_occupancy() {
        let mut world = VoxelWorld::new();
        world.fill(MAT_STONE);
        assert!(world.occupancy().iter().all(|&v| v == 1));
        world.fill(MAT_AIR);
        assert!(world.occupancy().iter().all(|&v| v == 0));
    }

    #[test]
    fn default_scene_fills_floor_and_castle() {
        let mut world = VoxelWorld::new();
        world.generate_default_scene();
        // Floor present across the grid.
        assert_eq!(world.get(0, 0, 0), MAT_STONE);
        // Top of terrain outside the castle footprint is moss.
        assert_eq!(world.get(16, terrain_height(16, 16), 16), MAT_RED_BRICK, "castle wall overwrites terrain");
        // Castle bricks.
        assert_eq!(world.get(10, 5, 10), MAT_RED_BRICK);
        // Keep stone.
        assert_eq!(world.get(46, 2, 14), MAT_STONE);
        // Tree trunk.
        assert_eq!(
            world.get(24, terrain_height(24, 30) + 1, 30),
            MAT_GOLD_METAL
        );
        // Sky stays air.
        assert_eq!(world.get(32, 63, 32), MAT_AIR);
    }

    #[test]
    fn default_scene_is_deterministic() {
        let mut a = VoxelWorld::new();
        let mut b = VoxelWorld::new();
        a.generate_default_scene();
        b.generate_default_scene();
        assert_eq!(a.as_slice(), b.as_slice());
        assert_eq!(a.occupancy(), b.occupancy());
    }

    #[test]
    fn raycast_hits_voxel_on_axis() {
        let world = filled_world();
        let hit = raycast_dda(&world, [32.5, 32.5, 0.0], [0.0, 0.0, 1.0], 60.0)
            .expect("ray must hit the stone voxel");
        assert_eq!(hit.voxel, [32, 32, 32]);
        assert_eq!(hit.normal, [0, 0, -1]);
        assert_eq!(hit.material, MAT_STONE);
        assert!(hit.distance > 0.0 && hit.distance < 60.0);
    }

    #[test]
    fn raycast_misses_empty_world() {
        let world = VoxelWorld::new();
        assert!(raycast_dda(&world, [32.5, 32.5, 32.5], [1.0, 0.0, 0.0], 60.0).is_none());
    }

    #[test]
    fn raycast_reports_correct_face_normal() {
        let world = filled_world();
        // From below.
        let hit = raycast_dda(&world, [32.5, 0.0, 32.5], [0.0, 1.0, 0.0], 60.0).unwrap();
        assert_eq!(hit.voxel, [32, 32, 32]);
        assert_eq!(hit.normal, [0, -1, 0]);
        // From above.
        let hit = raycast_dda(&world, [32.5, 60.0, 32.5], [0.0, -1.0, 0.0], 60.0).unwrap();
        assert_eq!(hit.voxel, [32, 32, 32]);
        assert_eq!(hit.normal, [0, 1, 0]);
    }

    #[test]
    fn raycast_starting_inside_is_immediate_hit() {
        let world = filled_world();
        let hit = raycast_dda(&world, [32.5, 32.5, 32.5], [1.0, 0.0, 0.0], 60.0).unwrap();
        assert_eq!(hit.distance, 0.0);
        assert_eq!(hit.steps, 0);
    }

    #[test]
    fn raycast_zero_direction_is_miss() {
        let world = filled_world();
        assert!(raycast_dda(&world, [0.5, 0.5, 0.5], [0.0, 0.0, 0.0], 60.0).is_none());
    }

    #[test]
    fn raycast_respects_max_dist() {
        let world = filled_world();
        let miss = raycast_dda(&world, [32.5, 32.5, 0.0], [0.0, 0.0, 1.0], 5.0);
        assert!(miss.is_none());
    }

    #[test]
    fn raycast_skips_empty_macros_and_matches_brute_force() {
        let mut world = VoxelWorld::new();
        world.generate_default_scene();
        // Deterministic pseudo-random rays.
        let mut s = 0x9E37_79B9u32;
        let mut rnd = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1u32 << 24) as f32
        };
        for _ in 0..500 {
            let origin = [rnd() * 64.0, rnd() * 64.0, rnd() * 64.0];
            let dir = [rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0];
            let a = raycast_dda(&world, origin, dir, 60.0);
            let b = brute_force_raycast(&world, origin, dir, 60.0);
            match (a, b) {
                (Some(ha), Some(hb)) => {
                    assert_eq!(ha.voxel, hb.voxel, "origin {origin:?} dir {dir:?}");
                    assert_eq!(ha.material, hb.material);
                    assert_eq!(ha.normal, hb.normal, "origin {origin:?} dir {dir:?}");
                    assert!((ha.distance - hb.distance).abs() < 1e-3, "origin {origin:?} dir {dir:?}");
                }
                (None, None) => {}
                _ => panic!("disagreement at origin {origin:?} dir {dir:?}: accelerated={a:?} brute={b:?}"),
            }
        }
    }

    #[test]
    fn raycast_acceleration_reduces_steps() {
        let mut world = VoxelWorld::new();
        world.generate_default_scene();
        // Straight down from the sky through mostly empty space onto the floor.
        let hit = raycast_dda(&world, [32.5, 63.5, 32.5], [0.0, -1.0, 0.0], 60.0).unwrap();
        assert_ne!(hit.material, MAT_AIR, "ray must land on solid terrain");
        // Brute force needs ~60 fine steps; accelerated should be far fewer.
        assert!(hit.steps < 30, "expected fewer steps, got {}", hit.steps);
    }

    #[test]
    fn raycast_hit_on_macro_boundary_from_empty_cell() {
        // Voxel at the very start of a macro cell, approached through empty cells.
        let mut world = VoxelWorld::new();
        world.set(8, 8, 8, MAT_WARM_CRYSTAL);
        let hit = raycast_dda(&world, [8.5, 8.5, 0.0], [0.0, 0.0, 1.0], 60.0).unwrap();
        assert_eq!(hit.voxel, [8, 8, 8]);
        assert_eq!(hit.normal, [0, 0, -1]);
        assert!((hit.distance - 8.0).abs() < 1e-4);
    }

    #[test]
    fn raycast_diagonal_through_empty_grid_exits_cleanly() {
        let world = VoxelWorld::new();
        assert!(raycast_dda(&world, [-10.0, -10.0, -10.0], [1.0, 1.0, 1.0], 200.0).is_none());
        assert!(raycast_dda(&world, [70.0, 70.0, 70.0], [-1.0, -1.0, -1.0], 200.0).is_none());
    }

    /// Reference implementation: fine-grained Amanatides & Woo without the
    /// occupancy skip, used to validate the accelerated path.
    fn brute_force_raycast(world: &VoxelWorld, origin: [f32; 3], dir: [f32; 3], max_dist: f32) -> Option<Hit> {
        let len = dir.iter().map(|v| v * v).sum::<f32>().sqrt();
        if len == 0.0 {
            return None;
        }
        let dir = [dir[0] / len, dir[1] / len, dir[2] / len];
        let mut voxel = [
            origin[0].floor() as i32,
            origin[1].floor() as i32,
            origin[2].floor() as i32,
        ];
        if world.get(voxel[0], voxel[1], voxel[2]) != MAT_AIR {
            return Some(Hit { voxel, normal: [0, 1, 0], material: world.get(voxel[0], voxel[1], voxel[2]), distance: 0.0, steps: 0 });
        }
        let mut step = [0i32; 3];
        let mut t_delta = [f32::INFINITY; 3];
        let mut t_max = [f32::INFINITY; 3];
        for axis in 0..3 {
            let d = dir[axis];
            if d > 0.0 {
                step[axis] = 1;
                t_delta[axis] = 1.0 / d;
                t_max[axis] = ((voxel[axis] as f32 + 1.0) - origin[axis]) / d;
            } else if d < 0.0 {
                step[axis] = -1;
                t_delta[axis] = 1.0 / -d;
                t_max[axis] = (origin[axis] - voxel[axis] as f32) / -d;
            }
        }
        let mut normal;
        let mut steps = 0u32;
        while steps < 4096 {
            let axis = if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] { 0 } else if t_max[1] <= t_max[2] { 1 } else { 2 };
            let t = t_max[axis];
            if t > max_dist {
                return None;
            }
            voxel[axis] += step[axis];
            normal = [0, 0, 0];
            normal[axis] = -step[axis];
            t_max[axis] += t_delta[axis];
            steps += 1;
            let mat = world.get(voxel[0], voxel[1], voxel[2]);
            if mat != MAT_AIR {
                return Some(Hit { voxel, normal, material: mat, distance: t, steps });
            }
            if !VoxelWorld::in_bounds(voxel[0], voxel[1], voxel[2]) {
                return None;
            }
        }
        None
    }

    #[test]
    fn ffi_set_get_roundtrip() {
        let world = world_new();
        assert!(!world.is_null());
        world_set(world, 5, 6, 7, MAT_CYAN_CRYSTAL);
        assert_eq!(world_get(world, 5, 6, 7), MAT_CYAN_CRYSTAL);
        assert_eq!(world_get(world, 5, 6, 8), MAT_AIR);
        assert_eq!(world_len(), WORLD_LEN);
        assert_eq!(world_grid_size(), GRID_SIZE);
        world_free(world);
        world_free(core::ptr::null_mut());
        assert_eq!(world_get(core::ptr::null(), 0, 0, 0), MAT_AIR);
    }

    #[test]
    fn ffi_occupancy_ptr_len() {
        let world = world_new();
        assert_eq!(world_occupancy_len(), 4096);
        assert_eq!(world_occupancy_size(), 16);
        let ptr = world_occupancy_ptr(world);
        assert!(!ptr.is_null());
        // SAFETY: ptr points to OCC_LEN live bytes owned by `world`.
        let occ = unsafe { core::slice::from_raw_parts(ptr, world_occupancy_len()) };
        assert!(occ.iter().all(|&v| v == 0));
        world_set(world, 40, 40, 40, MAT_BLUE_TILE);
        assert_eq!(occ[macro_index(40, 40, 40)], 1, "zero-copy view reflects edits");
        assert_eq!(occ.iter().filter(|&&v| v == 1).count(), 1);

        world_generate_default(world);
        assert!(occ.iter().filter(|&&v| v == 1).count() > 100);

        assert_eq!(world_clear(world), 1);
        assert!(occ.iter().all(|&v| v == 0));

        // Bulk write through world_ptr then rebuild.
        let dptr = world_ptr(world) as *mut u8;
        // SAFETY: dptr points to WORLD_LEN live bytes owned by `world`.
        unsafe { dptr.add(macro_index(3, 3, 3) * 64).write(MAT_STONE) };
        assert_eq!(occ[macro_index(3, 3, 3)], 0, "bulk write bypasses occupancy");
        assert_eq!(world_rebuild_occupancy(world), 1);
        assert_eq!(occ[macro_index(3, 3, 3)], 1);

        world_free(world);
        assert!(world_occupancy_ptr(core::ptr::null()).is_null());
        assert_eq!(world_clear(core::ptr::null_mut()), 0);
        assert_eq!(world_rebuild_occupancy(core::ptr::null_mut()), 0);
    }

    #[test]
    fn ffi_raycast_roundtrip() {
        let world = world_new();
        world_set(world, 32, 32, 32, MAT_RED_BRICK);
        let mut voxel = [0i32; 3];
        let mut normal = [0i32; 3];
        let mut material = 0u8;
        let mut distance = 0f32;
        let hit = world_raycast(world, 32.5, 32.5, 0.0, 0.0, 0.0, 1.0, 60.0,
            voxel.as_mut_ptr(), normal.as_mut_ptr(), &mut material, &mut distance);
        assert_eq!(hit, 1);
        assert_eq!(voxel, [32, 32, 32]);
        assert_eq!(normal, [0, 0, -1]);
        assert_eq!(material, MAT_RED_BRICK);
        assert!((distance - 32.0).abs() < 1e-4);
        world_free(world);
    }
}
