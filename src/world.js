// src/world.js
// Zero-dependency voxel world for the Pseudo Path Tracing demo.
// Layout convention: index = x + y * size + z * size * size
// (matches WebGL2 texImage3D R8UI texture layout: x fastest, then y, then z).

export const GRID_SIZE = 64;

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

export class VoxelWorld {
  constructor(size = GRID_SIZE) {
    this.size = size;
    this.data = new Uint8Array(size * size * size);
    this.dirty = true;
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
    this.data[i] = matId & 0xff;
    this.dirty = true;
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

    this.dirty = true;
    return this;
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
