// src/world.js
// Zero-dependency voxel world for the Pseudo Path Tracing demo.
// Layout convention: index = x + y * size + z * size * size
// (matches WebGL2 texImage3D R8UI texture layout: x fastest, then y, then z).

export const GRID_SIZE = 64;

// Coarse occupancy grid over the fine voxel volume: each macro cell covers a
// 4x4x4 block of fine voxels (16x16x16 macro cells for the default 64^3 grid).
// 1 means the macro cell contains at least one non-zero voxel; 0 means the
// whole 4x4x4 block is empty, so the GLSL DDA can leap across it in one step.
export const MACRO_CELL = 4;
export const OCCUPANCY_SIZE = GRID_SIZE / MACRO_CELL;

export const MATERIALS = {
  0: { id: 0, name: 'Air', color: '#000000', rgb: [0, 0, 0], emissive: false },
  1: { id: 1, name: 'Stone', color: '#9aa0a6', rgb: [0.6039, 0.6275, 0.6510], emissive: false },
  2: { id: 2, name: 'Red Brick', color: '#c94a38', rgb: [0.7882, 0.2902, 0.2196], emissive: false },
  3: { id: 3, name: 'Green Moss', color: '#4b9c52', rgb: [0.2941, 0.6118, 0.3216], emissive: false },
  4: { id: 4, name: 'Blue Tile', color: '#3c78c8', rgb: [0.2353, 0.4706, 0.7843], emissive: false },
  5: { id: 5, name: 'Gold Metal', color: '#e8b948', rgb: [0.9098, 0.7255, 0.2824], emissive: false },
  6: { id: 6, name: 'Warm Crystal', color: '#ffaa44', rgb: [1.0, 0.6667, 0.2667], emissive: true },
  7: { id: 7, name: 'Cyan Crystal', color: '#44e5ff', rgb: [0.2667, 0.8980, 1.0], emissive: true },
  8: { id: 8, name: 'White Plaster', color: '#e8e6df', rgb: [0.9098, 0.9020, 0.8745], emissive: false },
};

// Internal short material ids.
const AIR = 0;
const STONE = 1;
const RED_BRICK = 2;
const GREEN_MOSS = 3;
const BLUE_TILE = 4;
const GOLD_METAL = 5;
const WARM_CRYSTAL = 6;
const CYAN_CRYSTAL = 7;
const WHITE_PLASTER = 8;

// Phase-0 deterministic reference scenes (see docs/RENDERING_ROADMAP.md M0).
// Stable order; harness scripts and the CPU reference rely on it.
export const REFERENCE_SCENE_NAMES = ['cornell', 'window', 'emissive', 'thinwall', 'dynlight'];

// Plain serializable harness metadata, keyed by scene name. Renderer values
// mirror PseudoPathTracerEngine.setConfig keys, except sun angles are given
// in degrees (engine consumes radians; the harness converts). Sample points
// are air positions just off a surface with a unit receiving normal.
export const REFERENCE_SCENE_CONFIGS = {
  cornell: {
    description: 'Closed Cornell-style box: red west wall, blue east wall, white floor/back/front/ceiling, warm emissive ceiling panel, sun disabled.',
    camera: { position: [32, 20, 39], yaw: -Math.PI / 2, pitch: 0 },
    renderer: { sunElevationDeg: 45, sunAzimuthDeg: 35, sunIntensity: 0, dynamicOrbitingLight: false, exposure: 1.0, renderScale: 0.75, giBounces: 2, denoisePasses: 2, useWorldCache: true, worldCacheStrength: 1.0, maxCacheSamples: 48 },
    samples: [
      { name: 'floor_center', position: [32, 9.5, 32], normal: [0, 1, 0] },
      { name: 'red_wall', position: [21.5, 20, 32], normal: [1, 0, 0] },
      { name: 'blue_wall', position: [42.5, 20, 32], normal: [-1, 0, 0] },
      { name: 'back_wall', position: [32, 20, 21.5], normal: [0, 0, 1] },
      { name: 'under_panel', position: [32, 30.5, 32], normal: [0, 1, 0] },
    ],
  },
  window: {
    description: 'Closed white room with one side-window opening in the east wall; fixed sun (elev 45, azim 35) throws a patch on the floor. Samples contrast the sunlit patch against occluded floor.',
    camera: { position: [22, 16, 30], yaw: 0, pitch: -0.05 },
    renderer: { sunElevationDeg: 45, sunAzimuthDeg: 35, sunIntensity: 3.2, dynamicOrbitingLight: false, exposure: 1.0, renderScale: 0.75, giBounces: 2, denoisePasses: 2, useWorldCache: true, worldCacheStrength: 1.0, maxCacheSamples: 48 },
    samples: [
      { name: 'floor_sun_patch', position: [35, 9.5, 25], normal: [0, 1, 0] },
      { name: 'floor_shade', position: [24, 9.5, 38], normal: [0, 1, 0] },
      { name: 'wall_below_window', position: [42.5, 14, 30], normal: [-1, 0, 0] },
      { name: 'west_wall_lit', position: [21.5, 18, 30], normal: [1, 0, 0] },
    ],
  },
  emissive: {
    description: 'Dark sealed stone room, sun off: warm crystal floor cluster west, cyan cluster east. Floor samples sit at increasing distance from each cluster.',
    camera: { position: [32, 16, 39], yaw: -Math.PI / 2, pitch: -0.05 },
    renderer: { sunElevationDeg: 45, sunAzimuthDeg: 35, sunIntensity: 0, dynamicOrbitingLight: false, exposure: 1.0, renderScale: 0.75, giBounces: 2, denoisePasses: 2, useWorldCache: true, worldCacheStrength: 1.0, maxCacheSamples: 48 },
    samples: [
      { name: 'near_warm_floor', position: [28.5, 9.5, 30.5], normal: [0, 1, 0] },
      { name: 'mid_room_floor', position: [32, 9.5, 32], normal: [0, 1, 0] },
      { name: 'near_cyan_floor', position: [35.5, 9.5, 30.5], normal: [0, 1, 0] },
      { name: 'far_corner_floor', position: [32, 9.5, 55.5], normal: [0, 1, 0] },
    ],
  },
  thinwall: {
    description: 'Two chambers split by a one-voxel wall (x=32) with a narrow doorway (y9..13, z30..31); skylight over the bright east chamber only, fixed sun (elev 75, azim 35), camera on the dark west side. Dark-side floor samples divided by bright_control give the leak ratio.',
    camera: { position: [22, 15, 40], yaw: 0, pitch: -0.05 },
    renderer: { sunElevationDeg: 75, sunAzimuthDeg: 35, sunIntensity: 3.2, dynamicOrbitingLight: false, exposure: 1.0, renderScale: 0.75, giBounces: 2, denoisePasses: 2, useWorldCache: true, worldCacheStrength: 1.0, maxCacheSamples: 48 },
    samples: [
      { name: 'dark_center_floor', position: [24, 9.5, 32], normal: [0, 1, 0] },
      { name: 'dark_divider_face', position: [31.5, 11, 28], normal: [-1, 0, 0] },
      { name: 'dark_far_corner', position: [18.5, 9.5, 22.5], normal: [0, 1, 0] },
      { name: 'bright_control', position: [35, 9.5, 30], normal: [0, 1, 0] },
    ],
  },
  dynlight: {
    description: 'Sealed neutral stone room with a central column, sun off, dynamicOrbitingLight on. The engine point light time-orbits, so samples are reproducible surface locations in the camera view, not fixed-light measurements.',
    camera: { position: [32, 16, 41], yaw: -Math.PI / 2, pitch: -0.08 },
    renderer: { sunElevationDeg: 45, sunAzimuthDeg: 35, sunIntensity: 0, dynamicOrbitingLight: true, exposure: 1.0, renderScale: 0.75, giBounces: 2, denoisePasses: 2, useWorldCache: true, worldCacheStrength: 1.0, maxCacheSamples: 48 },
    samples: [
      { name: 'view_floor_center', position: [32, 9.5, 37], normal: [0, 1, 0] },
      { name: 'view_floor_left', position: [27, 9.5, 37], normal: [0, 1, 0] },
      { name: 'view_floor_right', position: [37, 9.5, 37], normal: [0, 1, 0] },
    ],
  },
};

export class VoxelWorld {
  constructor(size = GRID_SIZE) {
    this.size = size;
    this.data = new Uint8Array(size * size * size);
    this.dirty = true;
    this.dirtyFull = true;
    // Coarse 16x16x16 occupancy for hierarchical DDA (4096 bytes).
    this.occSize = Math.max(1, Math.ceil(size / MACRO_CELL));
    this.occupancy = new Uint8Array(this.occSize * this.occSize * this.occSize);
    // Dirty AABB in fine-voxel coordinates (inclusive min, exclusive max).
    this.dirtyMinX = 0;
    this.dirtyMinY = 0;
    this.dirtyMinZ = 0;
    this.dirtyMaxX = size;
    this.dirtyMaxY = size;
    this.dirtyMaxZ = size;
    this._rebuildOccupancy();
  }

  // Recompute a single macro cell from the fine data (4x4x4 = 64 checks).
  _recomputeMacroCell(mx, my, mz) {
    const os = this.occSize;
    const s = this.size;
    const x0 = mx * MACRO_CELL;
    const y0 = my * MACRO_CELL;
    const z0 = mz * MACRO_CELL;
    let any = 0;
    for (let z = z0; z < Math.min(z0 + MACRO_CELL, s) && !any; z++) {
      for (let y = y0; y < Math.min(y0 + MACRO_CELL, s) && !any; y++) {
        for (let x = x0; x < Math.min(x0 + MACRO_CELL, s); x++) {
          if (this.data[x + y * s + z * s * s] !== 0) { any = 1; break; }
        }
      }
    }
    this.occupancy[mx + my * os + mz * os * os] = any;
  }

  _rebuildOccupancy() {
    const os = this.occSize;
    for (let mz = 0; mz < os; mz++) {
      for (let my = 0; my < os; my++) {
        for (let mx = 0; mx < os; mx++) this._recomputeMacroCell(mx, my, mz);
      }
    }
  }

  // Grow the dirty AABB by one fine voxel (no-op once dirtyFull is set).
  _growDirty(x, y, z) {
    if (this.dirtyFull) return;
    if (x < this.dirtyMinX) this.dirtyMinX = x;
    if (y < this.dirtyMinY) this.dirtyMinY = y;
    if (z < this.dirtyMinZ) this.dirtyMinZ = z;
    if (x + 1 > this.dirtyMaxX) this.dirtyMaxX = x + 1;
    if (y + 1 > this.dirtyMaxY) this.dirtyMaxY = y + 1;
    if (z + 1 > this.dirtyMaxZ) this.dirtyMaxZ = z + 1;
  }

  markDirtyFull() {
    const s = this.size;
    this.dirty = true;
    this.dirtyFull = true;
    this.dirtyMinX = 0; this.dirtyMinY = 0; this.dirtyMinZ = 0;
    this.dirtyMaxX = s; this.dirtyMaxY = s; this.dirtyMaxZ = s;
  }

  // Called by the engine after a successful upload. Collapses the AABB to
  // empty so the next edit seeds a fresh 1-voxel box (see _growDirty).
  clearDirty() {
    this.dirty = false;
    this.dirtyFull = false;
    this.dirtyMinX = 0; this.dirtyMinY = 0; this.dirtyMinZ = 0;
    this.dirtyMaxX = 0; this.dirtyMaxY = 0; this.dirtyMaxZ = 0;
  }

  clear() {
    this.data.fill(0);
    this.occupancy.fill(0);
    this.markDirtyFull();
    return this;
  }

  index(x, y, z) {
    const s = this.size;
    return x + y * s + z * s * s;
  }

  inBounds(x, y, z) {
    const s = this.size;
    return x >= 0 && y >= 0 && z >= 0 && x < s && y < s && z < s;
  }

  get(x, y, z) {
    if (!this.inBounds(x, y, z)) return 0;
    return this.data[this.index(x, y, z)];
  }

  set(x, y, z, matId) {
    if (!this.inBounds(x, y, z)) return false;
    const i = this.index(x, y, z);
    const v = matId & 0xff;
    if (this.data[i] === v) return true;
    this.data[i] = v;
    this.dirty = true;
    this._growDirty(x, y, z);
    // Only the affected macro cell can change occupancy.
    this._recomputeMacroCell(
      Math.floor(x / MACRO_CELL),
      Math.floor(y / MACRO_CELL),
      Math.floor(z / MACRO_CELL),
    );
    return true;
  }

  /**
   * Builds a sunlit temple courtyard / Cornell-style ruin diorama.
   * Everything is laid out to look good from the default camera
   * [32, 18, 54] looking toward [32, 12, 28].
   */
  generateDefaultScene() {
    const self = this;
    const set = (x, y, z, m) => self.set(x, y, z, m);

    const fill = (x0, y0, z0, x1, y1, z1, m) => {
      const xa = Math.min(x0, x1), xb = Math.max(x0, x1);
      const ya = Math.min(y0, y1), yb = Math.max(y0, y1);
      const za = Math.min(z0, z1), zb = Math.max(z0, z1);
      for (let z = za; z <= zb; z++) {
        for (let y = ya; y <= yb; y++) {
          for (let x = xa; x <= xb; x++) set(x, y, z, m);
        }
      }
    };

    const carve = (x0, y0, z0, x1, y1, z1) => fill(x0, y0, z0, x1, y1, z1, AIR);

    const sphere = (cx, cy, cz, r, m) => {
      const r2 = r * r;
      const x0 = Math.floor(cx - r), x1 = Math.ceil(cx + r);
      const y0 = Math.floor(cy - r), y1 = Math.ceil(cy + r);
      const z0 = Math.floor(cz - r), z1 = Math.ceil(cz + r);
      for (let z = z0; z <= z1; z++) {
        for (let y = y0; y <= y1; y++) {
          for (let x = x0; x <= x1; x++) {
            const dx = (x + 0.5) - cx;
            const dy = (y + 0.5) - cy;
            const dz = (z + 0.5) - cz;
            if (dx * dx + dy * dy + dz * dz <= r2) set(x, y, z, m);
          }
        }
      }
    };

    // Vertical crystal spire (or column) rising from y0 for h voxels.
    const spire = (x, y0, z, h, m) => {
      for (let i = 0; i < h; i++) set(x, y0 + i, z, m);
    };

    // Rounded arch mask. `ax` is the horizontal voxel coordinate across the
    // opening (x for front/back walls, z for side walls).
    const archInside = (ax, y, c, halfW, yBase, ySpring) => {
      if (ax < c - halfW || ax > c + halfW || y < yBase) return false;
      if (y <= ySpring) return true;
      const dy = y - ySpring;
      if (dy > halfW) return false;
      const dax = ax - c;
      return dax * dax + dy * dy <= halfW * halfW;
    };

    const archAdjacent = (ax, y, c, halfW, yBase, ySpring) =>
      archInside(ax - 1, y, c, halfW, yBase, ySpring) ||
      archInside(ax + 1, y, c, halfW, yBase, ySpring) ||
      archInside(ax, y - 1, c, halfW, yBase, ySpring) ||
      archInside(ax, y + 1, c, halfW, yBase, ySpring);

    // Arch opening in a wall whose thickness runs along z (front/back walls).
    // trimMat/trimZ decorate the outward (camera facing) face at z = trimZ.
    const archZ = (cx, halfW, yBase, ySpring, z0, z1, trimMat, trimZ) => {
      for (let x = cx - halfW; x <= cx + halfW; x++) {
        for (let y = yBase; y <= ySpring + halfW; y++) {
          if (archInside(x, y, cx, halfW, yBase, ySpring)) {
            fill(x, y, z0, x, y, z1, AIR);
          }
        }
      }
      if (trimMat !== undefined && trimZ !== undefined) {
        for (let x = cx - halfW - 1; x <= cx + halfW + 1; x++) {
          for (let y = yBase; y <= ySpring + halfW + 1; y++) {
            if (archInside(x, y, cx, halfW, yBase, ySpring)) continue;
            if (archAdjacent(x, y, cx, halfW, yBase, ySpring)) set(x, y, trimZ, trimMat);
          }
        }
      }
    };

    // Arch opening in a wall whose thickness runs along x (left/right walls).
    // trimMat/trimX decorate the inward (courtyard facing) face at x = trimX.
    const archX = (cz, halfW, yBase, ySpring, x0, x1, trimMat, trimX) => {
      for (let z = cz - halfW; z <= cz + halfW; z++) {
        for (let y = yBase; y <= ySpring + halfW; y++) {
          if (archInside(z, y, cz, halfW, yBase, ySpring)) {
            fill(x0, y, z, x1, y, z, AIR);
          }
        }
      }
      if (trimMat !== undefined && trimX !== undefined) {
        for (let z = cz - halfW - 1; z <= cz + halfW + 1; z++) {
          for (let y = yBase; y <= ySpring + halfW + 1; y++) {
            if (archInside(z, y, cz, halfW, yBase, ySpring)) continue;
            if (archAdjacent(z, y, cz, halfW, yBase, ySpring)) set(trimX, y, z, trimMat);
          }
        }
      }
    };

    // Bulk path: whole volume changes, so no per-voxel AABB growth needed.
    this.markDirtyFull();
    this.data.fill(0);

    // =========================================================================
    // 1. BASE FLOOR SLAB (top surface at y = 3)
    // =========================================================================
    fill(0, 0, 0, 63, 2, 63, STONE);

    // Colored blue tile processional path leading up to the altar.
    fill(30, 2, 40, 34, 2, 58, BLUE_TILE);
    // Blue tile border ring around the altar platform.
    fill(20, 2, 16, 44, 2, 16, BLUE_TILE);
    fill(20, 2, 40, 44, 2, 40, BLUE_TILE);
    fill(20, 2, 16, 20, 2, 40, BLUE_TILE);
    fill(44, 2, 16, 44, 2, 40, BLUE_TILE);

    // =========================================================================
    // 2. CENTRAL STEPPED ALTAR + GOLD MONOLITH
    // =========================================================================
    // Step 1: broad stone plinth (x 21..43, z 17..39, y 3..4).
    fill(21, 3, 17, 43, 4, 39, STONE);
    // Blue tile trim on the outer top ring of step 1.
    for (let x = 21; x <= 43; x++) {
      set(x, 4, 17, BLUE_TILE);
      set(x, 4, 39, BLUE_TILE);
    }
    for (let z = 17; z <= 39; z++) {
      set(21, 4, z, BLUE_TILE);
      set(43, 4, z, BLUE_TILE);
    }
    // Gold corner finials on step 1.
    for (const [fx, fz] of [[21, 17], [43, 17], [21, 39], [43, 39]]) {
      set(fx, 5, fz, GOLD_METAL);
      set(fx, 6, fz, GOLD_METAL);
    }

    // Step 2: red brick with white plaster edge trim (top surface y = 7).
    fill(24, 5, 20, 40, 6, 36, RED_BRICK);
    for (let x = 24; x <= 40; x++) {
      set(x, 6, 20, WHITE_PLASTER);
      set(x, 6, 36, WHITE_PLASTER);
    }
    for (let z = 20; z <= 36; z++) {
      set(24, 6, z, WHITE_PLASTER);
      set(40, 6, z, WHITE_PLASTER);
    }

    // Step 3: blue tile (top surface y = 9).
    fill(27, 7, 23, 37, 8, 33, BLUE_TILE);

    // Gold pedestal (top surface y = 11).
    fill(29, 9, 25, 35, 10, 31, GOLD_METAL);

    // Gold monolith with bevel shoulder and cyan crystal finial.
    fill(31, 11, 27, 33, 22, 29, GOLD_METAL);
    fill(31, 23, 27, 33, 23, 29, GOLD_METAL);
    spire(32, 24, 28, 4, CYAN_CRYSTAL);

    // Flanking gold obelisks with warm crystal tips on step 2.
    for (const ox of [25, 39]) {
      fill(ox, 7, 27, ox, 16, 27, GOLD_METAL);
      set(ox, 17, 27, GOLD_METAL);
      spire(ox, 18, 27, 2, WARM_CRYSTAL);
    }

    // =========================================================================
    // 3. INNER SANCTUM (visible through the central arch, glowing crystal shrine)
    // =========================================================================
    // Raised stone platform behind the back wall (top surface y = 5).
    fill(24, 3, 2, 40, 4, 7, STONE);
    fill(26, 4, 3, 38, 4, 6, WHITE_PLASTER); // bright plaster inlay on the platform top
    // Gold pedestal for the crystal shrine.
    fill(30, 5, 3, 34, 6, 5, GOLD_METAL);

    // Cyan crystal heart of the shrine.
    spire(32, 7, 4, 12, CYAN_CRYSTAL);
    spire(31, 7, 4, 6, CYAN_CRYSTAL);
    spire(33, 7, 4, 7, CYAN_CRYSTAL);
    spire(32, 7, 3, 6, CYAN_CRYSTAL);
    spire(32, 7, 5, 5, CYAN_CRYSTAL);
    // Warm crystal accents flanking the shrine.
    spire(28, 5, 4, 5, WARM_CRYSTAL);
    spire(29, 5, 5, 3, WARM_CRYSTAL);
    spire(36, 5, 4, 5, WARM_CRYSTAL);
    spire(35, 5, 3, 3, WARM_CRYSTAL);
    spire(27, 5, 3, 3, WARM_CRYSTAL);
    spire(37, 5, 5, 3, WARM_CRYSTAL);

    // =========================================================================
    // 4. BACK WALL WITH GRAND CENTRAL ARCH + LEFT ARCH
    // =========================================================================
    fill(6, 3, 8, 58, 27, 11, STONE);
    // Blue tile decorative band along the top of the back wall front face.
    fill(6, 24, 11, 58, 25, 11, BLUE_TILE);
    // Grand central arch, topped at y = 21 (trimmed with white plaster).
    archZ(32, 6, 3, 15, 8, 11, WHITE_PLASTER, 11);
    // Left arch open to the sunlit sky behind.
    archZ(16, 3, 3, 11, 8, 11, WHITE_PLASTER, 11);
    // White plaster pilaster strips flanking the central arch.
    fill(22, 3, 11, 23, 23, 11, WHITE_PLASTER);
    fill(39, 3, 11, 39, 23, 11, WHITE_PLASTER);

    // =========================================================================
    // 5. LEFT WALL: RED BRICK (rich red color bleeding)
    // =========================================================================
    fill(6, 3, 8, 9, 19, 47, RED_BRICK);
    // Crenellated ruin skyline.
    for (let z = 12; z <= 46; z++) {
      if (((z - 8) % 6) < 3) fill(6, 20, z, 9, 21, z, RED_BRICK);
    }
    // Tall arched window in the left wall (sky light).
    archX(41, 3, 6, 11, 6, 9, WHITE_PLASTER, 9);
    // Red brick pilasters protruding into the courtyard.
    for (const pz of [20, 27, 34]) {
      fill(8, 3, pz, 10, 23, pz + 1, RED_BRICK);
      fill(8, 24, pz, 10, 24, pz + 1, WHITE_PLASTER);
    }

    // =========================================================================
    // 6. RIGHT WALL: BLUE TILE (rich blue color bleeding + sun shafts)
    // =========================================================================
    fill(54, 3, 8, 57, 20, 47, BLUE_TILE);
    for (let z = 12; z <= 46; z++) {
      if (((z - 8) % 8) < 4) fill(54, 21, z, 57, 22, z, BLUE_TILE);
    }
    // Arched windows letting direct sunlight shaft into the courtyard.
    archX(30, 3, 6, 11, 54, 57, WHITE_PLASTER, 54);
    archX(41, 2, 12, 13, 54, 57, WHITE_PLASTER, 54);
    // Blue tile pilasters with plaster caps.
    for (const pz of [22, 36, 44]) {
      fill(53, 3, pz, 55, 24, pz + 1, BLUE_TILE);
      fill(53, 25, pz, 55, 25, pz + 1, WHITE_PLASTER);
    }

    // =========================================================================
    // 7. FRONT CORNER PILLARS + LOW BROKEN BALUSTRADES
    // =========================================================================
    // Left corner pillar (red brick, plaster cap).
    fill(8, 3, 44, 11, 16, 47, RED_BRICK);
    fill(8, 17, 44, 11, 18, 47, WHITE_PLASTER);
    // Right corner pillar (blue tile, plaster cap).
    fill(51, 3, 44, 53, 16, 47, BLUE_TILE);
    fill(51, 17, 44, 53, 18, 47, WHITE_PLASTER);
    // Low balustrades either side of the central vista.
    fill(12, 3, 46, 22, 6, 47, STONE);
    fill(12, 6, 46, 22, 6, 47, BLUE_TILE);
    fill(42, 3, 46, 50, 6, 47, STONE);
    fill(42, 6, 46, 50, 6, 47, BLUE_TILE);

    // =========================================================================
    // 8. DARK CRYSTAL ALCOVE (right-back annex, lit by warm + cyan crystals)
    // =========================================================================
    // Annex shell. Right side reuses the blue tile wall at x = 54.
    fill(45, 3, 11, 46, 13, 20, STONE);  // left side wall
    fill(45, 12, 11, 54, 13, 20, STONE); // roof slab
    fill(45, 3, 19, 54, 13, 20, STONE);  // front wall (doorway carved below)
    // Interior cavity: x 47..53, y 3..11, z 12..18.
    fill(47, 3, 12, 53, 11, 18, AIR);
    // Doorway opening.
    fill(48, 3, 19, 51, 9, 20, AIR);
    // Gold door frame on the front face.
    for (let y = 3; y <= 10; y++) {
      set(47, y, 19, GOLD_METAL);
      set(52, y, 19, GOLD_METAL);
    }
    for (let x = 48; x <= 51; x++) set(x, 10, 19, GOLD_METAL);
    // Blue tile floor inside the chamber (top voxel of the floor slab).
    fill(47, 2, 12, 53, 2, 18, BLUE_TILE);
    // Warm red brick accent on the chamber's interior left wall.
    fill(46, 4, 13, 46, 7, 15, RED_BRICK);

    // Warm crystal cluster on the chamber floor (left side of the doorway).
    spire(48, 3, 14, 6, WARM_CRYSTAL);
    spire(49, 3, 13, 4, WARM_CRYSTAL);
    spire(48, 3, 15, 3, WARM_CRYSTAL);
    spire(49, 3, 15, 2, WARM_CRYSTAL);
    spire(47, 3, 13, 3, WARM_CRYSTAL);
    spire(47, 3, 16, 2, WARM_CRYSTAL);
    spire(50, 3, 17, 2, WARM_CRYSTAL); // glint near the threshold

    // Cyan crystal cluster on the chamber floor (right side).
    spire(52, 3, 15, 7, CYAN_CRYSTAL);
    spire(51, 3, 16, 4, CYAN_CRYSTAL);
    spire(53, 3, 14, 3, CYAN_CRYSTAL);
    spire(52, 3, 13, 2, CYAN_CRYSTAL);
    spire(51, 3, 13, 3, CYAN_CRYSTAL);
    // Cyan stalactite crystals hanging from the ceiling slab (ceiling at y = 12).
    spire(50, 9, 15, 3, CYAN_CRYSTAL);
    spire(49, 10, 13, 2, CYAN_CRYSTAL);
    spire(52, 9, 12, 3, CYAN_CRYSTAL);
    spire(48, 10, 16, 2, CYAN_CRYSTAL);
    spire(51, 10, 14, 2, CYAN_CRYSTAL);

    // Small crystal cluster outside the chamber by the doorway.
    spire(46, 3, 23, 3, CYAN_CRYSTAL);
    spire(47, 3, 24, 2, WARM_CRYSTAL);
    spire(45, 3, 24, 1, CYAN_CRYSTAL);

    // =========================================================================
    // 9. MOSSY GARDEN CORNER (left side, between red wall and altar)
    // =========================================================================
    // Irregular moss carpet on the courtyard floor.
    for (let x = 10; x <= 20; x++) {
      for (let z = 21; z <= 36; z++) {
        const dx = (x + 0.5 - 15.4) / 5.6;
        const dz = (z + 0.5 - 28.5) / 8.0;
        const d = dx * dx + dz * dz;
        if (d <= 1.0) set(x, 3, z, GREEN_MOSS);
        if (d <= 0.55 && ((x * 7 + z * 13) & 3) !== 0) set(x, 4, z, GREEN_MOSS);
      }
    }
    // Soft moss mounds / bushes.
    sphere(13.2, 4.4, 25.5, 2.5, GREEN_MOSS);
    sphere(12.6, 4.0, 32.6, 2.0, GREEN_MOSS);
    sphere(17.6, 4.2, 30.0, 2.2, GREEN_MOSS);
    sphere(18.2, 3.8, 23.2, 1.7, GREEN_MOSS);
    // Broken red brick column overgrown with moss.
    fill(17, 3, 33, 18, 9, 34, RED_BRICK);
    fill(17, 10, 33, 18, 10, 34, GREEN_MOSS);
    set(17, 8, 33, GREEN_MOSS);
    set(18, 7, 34, GREEN_MOSS);
    set(17, 6, 34, GREEN_MOSS);
    set(18, 5, 33, GREEN_MOSS);
    // Moss creeping up the inner face of the red wall and a pilaster.
    for (let z = 22; z <= 34; z++) {
      const top = 5 + ((z * 5) % 5);
      for (let y = 4; y <= top; y++) {
        if (this.get(9, y, z) !== AIR) set(9, y, z, GREEN_MOSS);
      }
    }
    for (let y = 4; y <= 9; y++) {
      if (this.get(10, y, 27) !== AIR) set(10, y, 27, GREEN_MOSS);
    }
    // Little garden crystals poking out of the moss.
    spire(14, 3, 31, 4, WARM_CRYSTAL);
    spire(15, 3, 31, 2, WARM_CRYSTAL);
    spire(15, 3, 35, 3, CYAN_CRYSTAL);
    // Mossy stone ruin block.
    fill(11, 3, 35, 13, 4, 36, STONE);
    fill(11, 5, 35, 13, 5, 36, GREEN_MOSS);

    // =========================================================================
    // 10. OVERHEAD SKYLIGHT PERGOLA BEAMS (dramatic light shafts + shadows)
    // =========================================================================
    // Cross beams sitting above the main beams.
    for (const bz of [17, 28, 39]) {
      fill(6, 29, bz, 58, 30, bz + 1, STONE);
    }
    // Main beams running front-to-back.
    for (const bx of [13, 22, 31, 40, 49]) {
      fill(bx, 27, 8, bx + 1, 28, 47, STONE);
    }
    // Front lintel tying the pergola together.
    fill(6, 27, 46, 58, 28, 47, STONE);
    // Thin hanging moss garlands over the garden side.
    for (const mz of [23, 26, 29, 32]) {
      fill(13, 25, mz, 14, 26, mz, GREEN_MOSS);
    }

    // =========================================================================
    // 11. SCATTERED RUIN RUBBLE (adds scale + small color accents)
    // =========================================================================
    fill(11, 3, 18, 12, 3, 19, STONE);
    fill(20, 3, 43, 21, 3, 44, STONE);
    fill(22, 3, 41, 23, 4, 42, STONE);
    set(23, 3, 44, RED_BRICK);
    set(19, 3, 44, BLUE_TILE);
    fill(38, 3, 42, 39, 3, 43, STONE);
    set(31, 3, 47, BLUE_TILE);
    set(33, 3, 46, RED_BRICK);

    this._rebuildOccupancy();
    this.markDirtyFull();
    return this;
  }

  /**
   * Builds an enclosed industrial tactical FPS corridor.
   * Spine: floor top at y = 1, ceiling at y = 11..12, outer walls at
   * x = 21 and x = 43, end walls at z = 2..3 and z = 61..62, so the
   * interior is x = 22..42 and z = 4..60. A wider central bulkhead
   * junction (x = 14..50, z = 26..36) has flanking alcoves behind
   * doorway frames, and two choke sections narrow the interior to
   * x = 25..39. The shell is sealed except for diagonal skylight
   * vent slits carved through the junction ceiling.
   */
  generateCorridorScene() {
    this.clear();

    const self = this;
    const set = (x, y, z, m) => self.set(x, y, z, m);

    const fill = (x0, y0, z0, x1, y1, z1, m) => {
      const xa = Math.min(x0, x1), xb = Math.max(x0, x1);
      const ya = Math.min(y0, y1), yb = Math.max(y0, y1);
      const za = Math.min(z0, z1), zb = Math.max(z0, z1);
      for (let z = za; z <= zb; z++) {
        for (let y = ya; y <= yb; y++) {
          for (let x = xa; x <= xb; x++) set(x, y, z, m);
        }
      }
    };

    const carve = (x0, y0, z0, x1, y1, z1) => fill(x0, y0, z0, x1, y1, z1, AIR);

    // =========================================================================
    // 1. FLOOR SLABS: stone base y = 0, blue tile walking surface y = 1
    // =========================================================================
    fill(21, 0, 2, 43, 1, 62, STONE);
    fill(21, 1, 2, 43, 1, 62, BLUE_TILE);
    // Wider junction slab so the flanking alcoves have a solid floor.
    fill(14, 0, 26, 50, 1, 36, STONE);
    fill(14, 1, 26, 50, 1, 36, BLUE_TILE);

    // Red brick hazard guide stripes flush with the floor along the walls.
    fill(22, 1, 4, 22, 1, 60, RED_BRICK);
    fill(42, 1, 4, 42, 1, 60, RED_BRICK);
    fill(15, 1, 27, 15, 1, 35, RED_BRICK);
    fill(49, 1, 27, 49, 1, 35, RED_BRICK);
    fill(25, 1, 12, 25, 1, 15, RED_BRICK);
    fill(39, 1, 12, 39, 1, 15, RED_BRICK);
    fill(25, 1, 44, 25, 1, 47, RED_BRICK);
    fill(39, 1, 44, 39, 1, 47, RED_BRICK);
    // Flush gold floor plates at the junction and choke thresholds.
    fill(28, 1, 25, 36, 1, 26, GOLD_METAL);
    fill(28, 1, 36, 36, 1, 37, GOLD_METAL);
    fill(28, 1, 11, 36, 1, 12, GOLD_METAL);
    fill(28, 1, 47, 36, 1, 48, GOLD_METAL);

    // =========================================================================
    // 2. CEILING SLABS: y = 11..12 over the spine and the wider junction
    // =========================================================================
    fill(21, 11, 2, 43, 12, 62, STONE);
    fill(14, 11, 26, 50, 12, 36, STONE);

    // =========================================================================
    // 3. PERIMETER WALLS (sealed shell, alcove doorways carved below)
    // =========================================================================
    // End walls two voxels thick, leaving interior z = 4..60.
    fill(21, 2, 2, 43, 10, 3, STONE);
    fill(21, 2, 61, 43, 10, 62, STONE);
    // Main side walls, leaving interior x = 22..42.
    fill(21, 2, 2, 21, 10, 62, STONE);
    fill(43, 2, 2, 43, 10, 62, STONE);
    // Junction outer side walls at x = 14 and x = 50.
    fill(14, 2, 26, 14, 10, 36, STONE);
    fill(50, 2, 26, 50, 10, 36, STONE);
    // Junction connector walls closing the north and south sides of the
    // flanking alcoves (x = 15..20 and x = 44..49, z = 27..35).
    fill(14, 2, 26, 21, 10, 26, STONE);
    fill(43, 2, 26, 50, 10, 26, STONE);
    fill(14, 2, 36, 21, 10, 36, STONE);
    fill(43, 2, 36, 50, 10, 36, STONE);
    // Alcove doorways through the partition walls: y = 2..8, z = 29..33.
    carve(21, 2, 29, 21, 8, 33, AIR);
    carve(43, 2, 29, 43, 8, 33, AIR);

    // =========================================================================
    // 4. CHOKE SECTIONS: interior narrowed to x = 25..39
    // =========================================================================
    for (const [cz0, cz1] of [[12, 15], [44, 47]]) {
      fill(22, 2, cz0, 24, 10, cz1, STONE);
      fill(40, 2, cz0, 42, 10, cz1, STONE);
    }

    // =========================================================================
    // 5. SUPPORT RIBS: vertical concrete ribs every 8 voxels, protruding
    //    2 voxels inward from both walls (skipped at z = 32, where the
    //    alcove doorways are; the junction gets alcove corner ribs)
    // =========================================================================
    for (const rz of [8, 16, 24, 40, 48, 56]) {
      fill(22, 2, rz, 23, 10, rz + 1, STONE);
      fill(41, 2, rz, 42, 10, rz + 1, STONE);
    }
    // Alcove corner ribs protruding from the junction outer walls.
    fill(15, 2, 27, 16, 10, 28, STONE);
    fill(15, 2, 34, 16, 10, 35, STONE);
    fill(48, 2, 27, 49, 10, 28, STONE);
    fill(48, 2, 34, 49, 10, 35, STONE);

    // =========================================================================
    // 6. GOLD CEILING BULKHEADS AND DUCTING
    // =========================================================================
    for (const bz of [8, 16, 24, 40, 48, 56]) {
      fill(21, 11, bz, 43, 11, bz + 1, GOLD_METAL);
    }
    fill(14, 11, 26, 50, 11, 26, GOLD_METAL);
    fill(14, 11, 36, 50, 11, 36, GOLD_METAL);
    // Bulkhead beams hanging 1 voxel below the ceiling at the junction mouths.
    fill(22, 10, 26, 42, 10, 26, GOLD_METAL);
    fill(22, 10, 36, 42, 10, 36, GOLD_METAL);
    // Longitudinal ceiling ducts along both walls, pausing through the junction.
    fill(24, 10, 4, 25, 10, 25, GOLD_METAL);
    fill(38, 10, 4, 39, 10, 25, GOLD_METAL);
    fill(24, 10, 37, 25, 10, 60, GOLD_METAL);
    fill(38, 10, 37, 39, 10, 60, GOLD_METAL);

    // =========================================================================
    // 7. HAZARD BANDS, PLASTER TRIM, AND DOORWAY FRAMES
    // =========================================================================
    // Red brick hazard band flush with the wall faces at y = 8. The main
    // side wall segments stop short of the alcove doorways (z = 29..33).
    fill(21, 8, 4, 21, 8, 28, RED_BRICK);
    fill(21, 8, 34, 21, 8, 60, RED_BRICK);
    fill(43, 8, 4, 43, 8, 28, RED_BRICK);
    fill(43, 8, 34, 43, 8, 60, RED_BRICK);
    fill(14, 8, 26, 14, 8, 36, RED_BRICK);
    fill(50, 8, 26, 50, 8, 36, RED_BRICK);
    fill(22, 8, 3, 42, 8, 3, RED_BRICK);
    fill(22, 8, 61, 42, 8, 61, RED_BRICK);
    // White plaster trim line flush with the wall faces at y = 10.
    fill(21, 10, 4, 21, 10, 60, WHITE_PLASTER);
    fill(43, 10, 4, 43, 10, 60, WHITE_PLASTER);
    fill(14, 10, 26, 14, 10, 36, WHITE_PLASTER);
    fill(50, 10, 26, 50, 10, 36, WHITE_PLASTER);
    // White plaster panels on the end walls behind the end lanes.
    fill(28, 4, 3, 36, 6, 3, WHITE_PLASTER);
    fill(28, 4, 61, 36, 6, 61, WHITE_PLASTER);
    // Intermittent plaster wall panels between ribs.
    for (const pz of [10, 18, 42, 50]) {
      fill(21, 5, pz, 21, 6, pz + 2, WHITE_PLASTER);
      fill(43, 5, pz, 43, 6, pz + 2, WHITE_PLASTER);
    }
    // Doorway frames: plaster posts flanking each y = 2..8 opening and a
    // plaster lintel at y = 9 (y = 10 is already plaster trim).
    for (const dx of [21, 43]) {
      fill(dx, 2, 28, dx, 8, 28, WHITE_PLASTER);
      fill(dx, 2, 34, dx, 8, 34, WHITE_PLASTER);
      fill(dx, 9, 28, dx, 9, 34, WHITE_PLASTER);
    }
    // Frame pillars 1 voxel proud of the partition on both faces.
    fill(22, 2, 28, 22, 8, 28, WHITE_PLASTER);
    fill(22, 2, 34, 22, 8, 34, WHITE_PLASTER);
    fill(42, 2, 28, 42, 8, 28, WHITE_PLASTER);
    fill(42, 2, 34, 42, 8, 34, WHITE_PLASTER);
    fill(20, 2, 28, 20, 8, 28, WHITE_PLASTER);
    fill(20, 2, 34, 20, 8, 34, WHITE_PLASTER);
    fill(44, 2, 28, 44, 8, 28, WHITE_PLASTER);
    fill(44, 2, 34, 44, 8, 34, WHITE_PLASTER);
    // Flush gold thresholds through the doorways.
    fill(20, 1, 29, 22, 1, 33, GOLD_METAL);
    fill(42, 1, 29, 44, 1, 33, GOLD_METAL);

    // =========================================================================
    // 8. RECESSED CEILING LIGHTS: gold housing plate in the ceiling layer
    //    (y = 11) with an emissive strip flush with the ceiling underside,
    //    framed by gold rails hanging 1 voxel at y = 10. Strips alternate
    //    warm amber and cool cyan roughly every 9 voxels along z.
    // =========================================================================
    const lightStrips = [
      [6, 7, WARM_CRYSTAL],
      [15, 16, CYAN_CRYSTAL],
      [24, 25, WARM_CRYSTAL],
      [34, 35, CYAN_CRYSTAL],
      [43, 44, WARM_CRYSTAL],
      [52, 53, CYAN_CRYSTAL],
      [59, 60, WARM_CRYSTAL],
    ];
    for (const [lz0, lz1, lmat] of lightStrips) {
      fill(27, 11, lz0 - 1, 37, 11, lz1 + 1, GOLD_METAL);
      fill(29, 11, lz0, 35, 11, lz1, lmat);
      fill(28, 10, lz0, 28, 10, lz1, GOLD_METAL);
      fill(36, 10, lz0, 36, 10, lz1, GOLD_METAL);
    }

    // =========================================================================
    // 9. SKYLIGHT VENT SLITS: diagonal slits through the junction ceiling
    //    (y = 11..12, z = 29..33), the only opening in the shell. A gold
    //    vent plate and a raised curb ring frame the slits.
    // =========================================================================
    fill(26, 11, 29, 38, 11, 33, GOLD_METAL);
    for (let x = 25; x <= 39; x++) {
      set(x, 13, 28, GOLD_METAL);
      set(x, 13, 34, GOLD_METAL);
    }
    for (let z = 28; z <= 34; z++) {
      set(25, 13, z, GOLD_METAL);
      set(39, 13, z, GOLD_METAL);
    }
    for (let i = 0; i < 5; i++) {
      const vz = 29 + i;
      carve(26 + i, 11, vz, 26 + i, 12, vz, AIR);
      carve(29 + i, 11, vz, 29 + i, 12, vz, AIR);
      carve(32 + i, 11, vz, 32 + i, 12, vz, AIR);
    }

    // =========================================================================
    // 10. TACTICAL COVER: heavy crates, waist-high barriers, backstops.
    //     Heights are 3 voxels (y = 2..4) for crates and 2 voxels
    //     (y = 2..3) for barriers, staggered off the central lanes and
    //     clear of every spawn and target slot column.
    // =========================================================================
    // Heavy gold crates with stone caps.
    fill(36, 2, 18, 38, 3, 19, GOLD_METAL);
    fill(36, 4, 18, 38, 4, 19, STONE);
    fill(26, 2, 40, 28, 3, 41, GOLD_METAL);
    fill(26, 4, 40, 28, 4, 41, STONE);
    fill(24, 2, 49, 26, 3, 50, GOLD_METAL);
    fill(24, 4, 49, 26, 4, 50, STONE);
    // Low stone barriers with red brick caps.
    fill(25, 2, 23, 28, 3, 23, STONE);
    fill(25, 3, 23, 28, 3, 23, RED_BRICK);
    fill(38, 2, 28, 40, 3, 29, STONE);
    fill(38, 3, 28, 40, 3, 28, RED_BRICK);
    fill(24, 2, 34, 26, 3, 35, STONE);
    fill(24, 3, 34, 26, 3, 34, RED_BRICK);
    fill(30, 2, 35, 34, 3, 35, STONE);
    fill(30, 3, 35, 34, 3, 35, RED_BRICK);
    fill(36, 2, 38, 39, 3, 38, STONE);
    fill(36, 3, 38, 39, 3, 38, RED_BRICK);
    fill(38, 2, 51, 40, 3, 52, STONE);
    fill(38, 3, 51, 40, 3, 51, RED_BRICK);
    fill(27, 2, 54, 29, 3, 54, STONE);
    fill(27, 3, 54, 29, 3, 54, RED_BRICK);
    // Cover tucked inside the choke sections, off the center lane.
    fill(26, 2, 13, 27, 3, 14, STONE);
    fill(37, 2, 45, 38, 3, 46, STONE);
    // Red brick backstops against the alcove outer walls and end walls.
    fill(15, 2, 29, 15, 4, 33, RED_BRICK);
    fill(49, 2, 29, 49, 4, 33, RED_BRICK);
    fill(28, 2, 4, 36, 3, 4, RED_BRICK);
    fill(28, 2, 60, 36, 3, 60, RED_BRICK);
    // Small gold crates inside the alcoves, clear of the doorway frames.
    fill(18, 2, 34, 19, 3, 35, GOLD_METAL);
    fill(45, 2, 27, 46, 3, 28, GOLD_METAL);

    this._rebuildOccupancy();
    this.markDirtyFull();
    return this;
  }

  /**
   * Phase-0 deterministic reference worlds (docs/RENDERING_ROADMAP.md R0.2-R0.6).
   * Clears the 64^3 volume, writes one of five fixed layouts straight into the
   * typed array (bulk writes, no per-voxel occupancy recompute), rebuilds
   * occupancy once, marks the world dirty-full, and returns
   * REFERENCE_SCENE_CONFIGS[name]. Unknown names throw a RangeError.
   * No RNG and no clock, so repeated calls produce identical data.
   */
  generateReferenceScene(name) {
    if (!Object.prototype.hasOwnProperty.call(REFERENCE_SCENE_CONFIGS, name)) {
      throw new RangeError(
        `Unknown reference scene "${String(name)}". Expected one of: ${REFERENCE_SCENE_NAMES.join(', ')}`,
      );
    }

    const s = this.size;
    const data = this.data;
    data.fill(0);

    // Bulk typed-array writer, clamped to the grid. Every scene below builds
    // its geometry through this, so a scene is a handful of box writes.
    const fill = (x0, y0, z0, x1, y1, z1, m) => {
      const xa = Math.max(0, Math.min(x0, x1)), xb = Math.min(s - 1, Math.max(x0, x1));
      const ya = Math.max(0, Math.min(y0, y1)), yb = Math.min(s - 1, Math.max(y0, y1));
      const za = Math.max(0, Math.min(z0, z1)), zb = Math.min(s - 1, Math.max(z0, z1));
      for (let z = za; z <= zb; z++) {
        const zOff = z * s * s;
        for (let y = ya; y <= yb; y++) {
          const off = zOff + y * s;
          for (let x = xa; x <= xb; x++) data[off + x] = m;
        }
      }
    };

    switch (name) {
      case 'cornell': this._fillCornell(fill); break;
      case 'window': this._fillWindow(fill); break;
      case 'emissive': this._fillEmissive(fill); break;
      case 'thinwall': this._fillThinwall(fill); break;
      case 'dynlight': this._fillDynlight(fill); break;
      default: break;
    }

    this._rebuildOccupancy();
    this.markDirtyFull();
    return REFERENCE_SCENE_CONFIGS[name];
  }

  // cornell: sealed box, interior air x21..42, y9..30, z21..55. Red west wall
  // (inner face x=20), blue east wall (inner face x=43), white floor, back,
  // front and ceiling, warm emissive ceiling panel at y=31. Sun disabled.
  _fillCornell(fill) {
    fill(19, 7, 19, 44, 32, 57, WHITE_PLASTER);  // sealed shell
    fill(21, 9, 21, 42, 30, 55, AIR);            // interior air
    fill(19, 9, 21, 20, 30, 55, RED_BRICK);      // red west wall
    fill(43, 9, 21, 44, 30, 55, BLUE_TILE);      // blue east wall
    fill(27, 31, 27, 37, 31, 37, WARM_CRYSTAL);  // emissive ceiling panel
  }

  // window: sealed white room, interior air x21..42, y9..30, z21..42, with a
  // single east-wall opening (x43..44, y18..25, z26..38) to the sky. Fixed sun
  // (elev 45, azim 35) lands a patch on the floor around x29..36, z17..33.
  _fillWindow(fill) {
    fill(19, 7, 19, 44, 32, 44, WHITE_PLASTER);  // sealed shell
    fill(21, 9, 21, 42, 30, 42, AIR);            // interior air
    fill(43, 18, 26, 44, 25, 38, AIR);           // the only opening to the sky
  }

  // emissive: sealed dark stone room, interior air x21..42, y9..30, z21..55.
  // Warm crystal cluster on the west floor, cyan cluster on the east floor.
  _fillEmissive(fill) {
    fill(19, 7, 19, 44, 32, 57, STONE);          // sealed shell
    fill(21, 9, 21, 42, 30, 55, AIR);            // interior air
    fill(23, 9, 29, 26, 13, 32, WARM_CRYSTAL);   // warm cluster (west)
    fill(37, 9, 29, 40, 13, 32, CYAN_CRYSTAL);   // cyan cluster (east)
  }

  // thinwall: shell x15..44, y7..32, z19..57. Dark west chamber air x17..31,
  // bright east chamber air x33..41, one-voxel divider at x=32 with a narrow
  // doorway (y9..13, z30..31). Roof is open over the bright chamber only.
  _fillThinwall(fill) {
    fill(15, 7, 19, 44, 32, 57, WHITE_PLASTER);  // shell, includes the divider
    fill(17, 9, 21, 31, 30, 55, AIR);            // dark chamber
    fill(33, 9, 21, 41, 30, 55, AIR);            // bright chamber
    fill(32, 9, 30, 32, 13, 31, AIR);            // narrow doorway
    fill(33, 31, 21, 41, 32, 55, AIR);           // skylight over bright chamber
  }

  // dynlight: sealed neutral stone room, interior air x16..47, y9..30,
  // z16..47, wide enough to contain the engine's orbiting point light
  // (radius 14 around (32, 15, 32)). Central column plus two corner blocks
  // stay clear of that orbit. Sun disabled.
  _fillDynlight(fill) {
    fill(14, 7, 14, 49, 32, 49, STONE);          // sealed shell
    fill(16, 9, 16, 47, 30, 47, AIR);            // interior air
    fill(30, 9, 30, 34, 22, 34, STONE);          // central column
    fill(16, 9, 16, 19, 13, 19, STONE);          // corner block, north-west
    fill(44, 9, 16, 47, 13, 19, STONE);          // corner block, north-east
  }

  /**
   * Player spawn inside the south end of the corridor, standing on the
   * floor (top at y = 1) and looking north along -Z down the hallway.
   * Voxels (32, 2..5, 56) are AIR and the voxel at y = 1 is solid.
   */
  getCorridorSpawn() {
    return { x: 32.0, y: 2.0, z: 56.0, yaw: 0.0, pitch: 0.0 };
  }

  /**
   * Tactical target slots along the corridor lanes, the choke sections,
   * the central junction, and both flanking alcoves. Every slot stands
   * at y = 2.0 on the solid floor top (y = 1) with clear AIR headroom,
   * and each patrol range along its axis stays in open floor space.
   */
  getCorridorTargetSlots() {
    return [
      { x: 32, y: 2.0, z: 8, patrolAxis: 'z', range: 3 },
      { x: 27, y: 2.0, z: 19, patrolAxis: 'z', range: 3 },
      { x: 37, y: 2.0, z: 21, patrolAxis: 'x', range: 2 },
      { x: 32, y: 2.0, z: 14, patrolAxis: 'z', range: 2 },
      { x: 27, y: 2.0, z: 31, patrolAxis: 'x', range: 3 },
      { x: 37, y: 2.0, z: 31, patrolAxis: 'x', range: 3 },
      { x: 17, y: 2.0, z: 31, patrolAxis: 'z', range: 2 },
      { x: 47, y: 2.0, z: 31, patrolAxis: 'z', range: 2 },
      { x: 29, y: 2.0, z: 39, patrolAxis: 'z', range: 3 },
      { x: 36, y: 2.0, z: 42, patrolAxis: 'z', range: 3 },
      { x: 32, y: 2.0, z: 45, patrolAxis: 'z', range: 2 },
      { x: 36, y: 2.0, z: 54, patrolAxis: 'z', range: 3 },
    ];
  }

  /**
   * CPU Amanatides & Woo DDA raycast against the voxel grid.
   * dir does not need to be normalized (it will be normalized internally).
   * Returns { hit, voxel:[x,y,z], normal:[nx,ny,nz], dist }.
   */
  raycast(origin, dir, maxDist = 80) {
    const ox = origin[0], oy = origin[1], oz = origin[2];
    let dx = dir[0], dy = dir[1], dz = dir[2];
    const dl = Math.hypot(dx, dy, dz);
    if (!(dl > 1e-8)) {
      return { hit: false, voxel: [0, 0, 0], normal: [0, 0, 0], dist: maxDist };
    }
    dx /= dl;
    dy /= dl;
    dz /= dl;

    const maxD = Math.max(0, maxDist);

    let x = Math.floor(ox);
    let y = Math.floor(oy);
    let z = Math.floor(oz);

    // Starting inside a solid voxel.
    if (this.inBounds(x, y, z) && this.get(x, y, z) !== 0) {
      return { hit: true, voxel: [x, y, z], normal: [0, 0, 0], dist: 0 };
    }

    const stepX = dx > 0 ? 1 : (dx < 0 ? -1 : 0);
    const stepY = dy > 0 ? 1 : (dy < 0 ? -1 : 0);
    const stepZ = dz > 0 ? 1 : (dz < 0 ? -1 : 0);

    const tDeltaX = dx !== 0 ? Math.abs(1 / dx) : Infinity;
    const tDeltaY = dy !== 0 ? Math.abs(1 / dy) : Infinity;
    const tDeltaZ = dz !== 0 ? Math.abs(1 / dz) : Infinity;

    let tMaxX = dx !== 0 ? (stepX > 0 ? (x + 1 - ox) : (ox - x)) * tDeltaX : Infinity;
    let tMaxY = dy !== 0 ? (stepY > 0 ? (y + 1 - oy) : (oy - y)) * tDeltaY : Infinity;
    let tMaxZ = dz !== 0 ? (stepZ > 0 ? (z + 1 - oz) : (oz - z)) * tDeltaZ : Infinity;

    let nx = 0, ny = 0, nz = 0;
    let dist = 0;
    const size = this.size;

    for (let iter = 0; iter < 4096; iter++) {
      if (tMaxX <= tMaxY && tMaxX <= tMaxZ) {
        dist = tMaxX;
        if (dist > maxD) break;
        x += stepX;
        tMaxX += tDeltaX;
        nx = -stepX; ny = 0; nz = 0;
      } else if (tMaxY <= tMaxZ) {
        dist = tMaxY;
        if (dist > maxD) break;
        y += stepY;
        tMaxY += tDeltaY;
        nx = 0; ny = -stepY; nz = 0;
      } else {
        dist = tMaxZ;
        if (dist > maxD) break;
        z += stepZ;
        tMaxZ += tDeltaZ;
        nx = 0; ny = 0; nz = -stepZ;
      }

      // The ray can no longer re-enter the grid.
      if ((x < 0 && stepX <= 0) || (x >= size && stepX >= 0) ||
          (y < 0 && stepY <= 0) || (y >= size && stepY >= 0) ||
          (z < 0 && stepZ <= 0) || (z >= size && stepZ >= 0)) {
        break;
      }

      if (this.inBounds(x, y, z) && this.get(x, y, z) !== 0) {
        return { hit: true, voxel: [x, y, z], normal: [nx, ny, nz], dist };
      }
    }

    return { hit: false, voxel: [0, 0, 0], normal: [0, 0, 0], dist: maxD };
  }
}
