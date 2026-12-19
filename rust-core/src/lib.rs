//! Pseudo-PT Rust core: a zero-dependency voxel world, procedural scene
//! generator, and Amanatides & Woo 3D DDA raycast for the WebGL2
//! `TEXTURE_3D` shader pipeline.
//!
//! The world is a dense `64 x 64 x 64` byte grid (`u8` per voxel), laid out
//! as `index(x, y, z) = x + GRID_SIZE * (y + GRID_SIZE * z)` so the raw
//! buffer can be uploaded directly as a 3D texture with one
//! `texImage3D` call. Material ids match the JS `MATERIALS` table:
//!
//! | id | name   |
//! |----|--------|
//! | 0  | Air    |
//! | 1  | Grass  |
//! | 2  | Dirt   |
//! | 3  | Stone  |
//! | 4  | Wood   |
//! | 5  | Leaves |
//! | 6  | Sand   |
//! | 7  | Glass  |
//! | 8  | Brick  |
//!
//! ## Build to WASM
//!
//! ```sh
//! rustup target add wasm32-unknown-unknown
//! cargo build --release --target wasm32-unknown-unknown
//! # -> target/wasm32-unknown-unknown/release/pseudo_pt_rust_core.wasm (~15 KB)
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
//! // slice() to detach before uploading if the buffer may grow.
//! gl.texImage3D(..., new Uint8Array(grid)); // or texSubImage3D for dirty edits
//! ```

#![allow(clippy::too_many_arguments)]


pub const GRID_SIZE: i32 = 64;
pub const GRID_SIZE_USIZE: usize = 64;
pub const WORLD_LEN: usize = GRID_SIZE_USIZE * GRID_SIZE_USIZE * GRID_SIZE_USIZE;

/// Farthest distance a DDA ray may travel, in voxel units.
pub const DEFAULT_MAX_DIST: f32 = 60.0;

/// Hard cap on DDA iterations. A ray crossing a 64^3 grid can step at most
/// 64 times per axis (192 total) plus a margin for floating-point jitter.
pub const MAX_DDA_STEPS: u32 = 512;

// Material ids. Keep in sync with `MATERIALS` in `src/world.js`.
pub const MAT_AIR: u8 = 0;
pub const MAT_GRASS: u8 = 1;
pub const MAT_DIRT: u8 = 2;
pub const MAT_STONE: u8 = 3;
pub const MAT_WOOD: u8 = 4;
pub const MAT_LEAVES: u8 = 5;
pub const MAT_SAND: u8 = 6;
pub const MAT_GLASS: u8 = 7;
pub const MAT_BRICK: u8 = 8;

/// Dense voxel grid. `data[index]` is the material id; `MAT_AIR` is empty.
#[derive(Clone, Debug)]
pub struct VoxelWorld {
    data: Vec<u8>,
}

impl VoxelWorld {
    pub fn new() -> Self {
        Self {
            data: vec![MAT_AIR; WORLD_LEN],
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

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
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

    /// Read a voxel. Out-of-bounds reads return [`MAT_AIR`] instead of
    /// panicking, which keeps raycasters and shaders simple.
    pub fn get(&self, x: i32, y: i32, z: i32) -> u8 {
        match Self::index(x, y, z) {
            Some(i) => self.data[i],
            None => MAT_AIR,
        }
    }

    /// Write a voxel. Out-of-bounds writes are silently ignored so JS
    /// edits never trap.
    pub fn set(&mut self, x: i32, y: i32, z: i32, mat: u8) {
        if let Some(i) = Self::index(x, y, z) {
            self.data[i] = mat;
        }
    }

    pub fn fill(&mut self, mat: u8) {
        self.data.fill(mat);
    }

    /// Procedural default scene: rolling terrain from a deterministic
    /// height field, a brick castle corner, a sand pond, and trees.
    /// Pure integer math, no RNG state, so JS and WASM agree byte-for-byte.
    pub fn generate_default_scene(&mut self) {
        self.fill(MAT_AIR);

        // Rolling terrain. Height field is a smooth sum of two sine waves,
        // quantised to voxel steps. Y up, x/z across the grid.
        for z in 0..GRID_SIZE {
            for x in 0..GRID_SIZE {
                let height = terrain_height(x, z);
                for y in 0..=height {
                    let mat = if y == height {
                        // Beach ring near the pond height.
                        if height <= 8 { MAT_SAND } else { MAT_GRASS }
                    } else if y + 1 >= height {
                        MAT_DIRT
                    } else {
                        MAT_STONE
                    };
                    self.set(x, y, z, mat);
                }
            }
        }

        // Sand pond: flatten a small depression to water-like sand.
        for z in 44..56 {
            for x in 44..56 {
                for y in 0..6 {
                    self.set(x, y, z, MAT_SAND);
                }
            }
        }

        // Castle: two brick towers + a connecting wall on the north side.
        fill_box(self, 6, 0, 6, 13, 24, 13, MAT_BRICK);
        fill_box(self, 6, 0, 20, 13, 18, 27, MAT_BRICK);
        fill_box(self, 6, 0, 13, 22, 10, 20, MAT_BRICK);
        // Crenellations.
        for i in (6..=13).step_by(2) {
            self.set(i, 25, 6, MAT_BRICK);
            self.set(i, 25, 13, MAT_BRICK);
        }
        // Stone keep.
        fill_box(self, 40, 0, 8, 52, 14, 20, MAT_STONE);
        self.set(46, 15, 9, MAT_STONE);
        self.set(46, 15, 19, MAT_STONE);

        // Trees: short wood trunks with leaf blobs.
        for &(tx, tz) in &[(24, 30), (32, 38), (18, 44), (36, 22), (28, 52)] {
            for y in 0..6 {
                self.set(tx, terrain_height(tx, tz) + 1 + y, tz, MAT_WOOD);
            }
            let top = terrain_height(tx, tz) + 6;
            for dz in -2i32..=2 {
                for dx in -2i32..=2 {
                    for dy in 0..=2 {
                        if dx.abs() + dy + dz.abs() <= 3 {
                            self.set(tx + dx, top + dy, tz + dz, MAT_LEAVES);
                        }
                    }
                }
            }
        }

        // Glass windows on the keep.
        for y in 8..11 {
            self.set(40, y, 14, MAT_GLASS);
            self.set(52, y, 14, MAT_GLASS);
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

/// Amanatides & Woo voxel traversal.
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
            t_delta[axis] = (1.0f32 / d).abs();
            t_max[axis] = ((voxel[axis] as f32 + 1.0) - origin[axis]).abs() / d.abs();
        } else if d < 0.0 {
            step[axis] = -1;
            t_delta[axis] = (1.0f32 / d).abs();
            t_max[axis] = (origin[axis] - voxel[axis] as f32).abs() / d.abs();
        } else {
            step[axis] = 0;
        }
    }

    let mut t = 0.0f32;
    let mut normal = [0i32; 3];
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
    }

    None
}

/* ------------------------------------------------------------- WASM FFI
 *
 * Opaque-handle API: `world_new` allocates a world with
 * `Box::into_raw`; JS owns the handle and must call `world_free` once
 * at shutdown. `world_ptr` + `world_len` are the fast path for a whole
 * grid upload; `world_get`/`world_set`/`world_raycast` support edits.
 */

fn valid_world(world: *const VoxelWorld) -> Option<&VoxelWorld> {
    if world.is_null() {
        None
    } else {
        // SAFETY: pointer comes from `world_new` or `world_new_default`
        // and is only used while the JS side still owns it.
        unsafe { Some(&*world) }
    }
}

fn valid_world_mut(world: *mut VoxelWorld) -> Option<&mut VoxelWorld> {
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

    #[test]
    fn new_world_is_all_air() {
        let world = VoxelWorld::new();
        assert_eq!(world.len(), WORLD_LEN);
        assert_eq!(world.len(), 262144);
        assert_eq!(world.get(0, 0, 0), MAT_AIR);
        assert_eq!(world.get(63, 63, 63), MAT_AIR);
    }

    #[test]
    fn set_get_roundtrip() {
        let mut world = VoxelWorld::new();
        world.set(10, 20, 30, MAT_WOOD);
        assert_eq!(world.get(10, 20, 30), MAT_WOOD);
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
    }

    #[test]
    fn default_scene_fills_floor_and_castle() {
        let mut world = VoxelWorld::new();
        world.generate_default_scene();
        // Floor present across the grid.
        assert_eq!(world.get(0, 0, 0), MAT_STONE);
        assert_eq!(world.get(16, terrain_height(16, 16), 16), MAT_GRASS);
        // Castle bricks.
        assert_eq!(world.get(10, 5, 10), MAT_BRICK);
        // Keep stone.
        assert_eq!(world.get(46, 2, 14), MAT_STONE);
        // Tree trunk.
        assert_eq!(
            world.get(24, terrain_height(24, 30) + 1, 30),
            MAT_WOOD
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
    fn ffi_set_get_roundtrip() {
        let world = world_new();
        assert!(!world.is_null());
        world_set(world, 5, 6, 7, MAT_GLASS);
        assert_eq!(world_get(world, 5, 6, 7), MAT_GLASS);
        assert_eq!(world_get(world, 5, 6, 8), MAT_AIR);
        assert_eq!(world_len(), WORLD_LEN);
        assert_eq!(world_grid_size(), GRID_SIZE);
        world_free(world);
        world_free(core::ptr::null_mut());
        assert_eq!(world_get(core::ptr::null(), 0, 0, 0), MAT_AIR);
    }

    #[test]
    fn ffi_raycast_roundtrip() {
        let world = world_new();
        world_set(world, 32, 32, 32, MAT_BRICK);
        let mut voxel = [0i32; 3];
        let mut normal = [0i32; 3];
        let mut material = 0u8;
        let mut distance = 0f32;
        let hit = world_raycast(world, 32.5, 32.5, 0.0, 0.0, 0.0, 1.0, 60.0,
            voxel.as_mut_ptr(), normal.as_mut_ptr(), &mut material, &mut distance);
        assert_eq!(hit, 1);
        assert_eq!(voxel, [32, 32, 32]);
        assert_eq!(normal, [0, 0, -1]);
        assert_eq!(material, MAT_BRICK);
        assert_eq!(distance, 32.0);
        world_free(world);
    }
}
