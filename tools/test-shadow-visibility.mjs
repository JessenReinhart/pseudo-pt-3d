// tools/test-shadow-visibility.mjs
// CPU mirror of the GLSL tri-state DDA shadow visibility contract, plus
// source guards for the performance-critical full-grid sunlight budgets.
// This does not compile shaders or exercise GPU execution.
// Keep in sync with shaders/pathtrace.frag and shaders/cache_update.frag.
//
// Contract:
//   1 = blocked
//   0 = resolved clear (no ray/grid intersection, grid exit, or maxDist passed)
//  -1 = unresolved (step budget ended while ray is still inside the grid)
//
// Callers retry -1 once at MAX_DDA_STEPS. A residual -1 fails closed (shadowed).

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const GRID = 64;
const MACRO = 16;
const MAX_DDA_STEPS = 256;
// 64^3 DDA can visit at most 190 cells on a full diagonal. Use a safe
// 192-step one-pass budget for all rays that target the edge of the grid.
const SUN_PRIMARY_STEPS = 192;
const SUN_SECONDARY_STEPS = 192;
const SHADOW_STEPS = 160;
const pathtraceShader = readFileSync(new URL('../shaders/pathtrace.frag', import.meta.url), 'utf8');
const cacheShader = readFileSync(new URL('../shaders/cache_update.frag', import.meta.url), 'utf8');

function makeWorld() {
  return {
    voxels: new Uint8Array(GRID * GRID * GRID),
    occupancy: new Uint8Array(MACRO * MACRO * MACRO),
    setVoxel(x, y, z) {
      this.voxels[x + y * GRID + z * GRID * GRID] = 1;
      this.occupancy[(x >> 2) + (y >> 2) * MACRO + (z >> 2) * MACRO * MACRO] = 1;
    },
    markAllMacroCellsOccupied() {
      // Occupied macro cells disable the empty-space 4^3 leap, while the
      // voxel array stays empty except for any explicit blocker.
      this.occupancy.fill(1);
    },
    hasVoxel(x, y, z) {
      return this.voxels[x + y * GRID + z * GRID * GRID] !== 0;
    },
    isMacroOccupied(x, y, z) {
      return this.occupancy[(x >> 2) + (y >> 2) * MACRO + (z >> 2) * MACRO * MACRO] !== 0;
    },
  };
}

const inGrid = (c) => c.every((v) => v >= 0 && v < GRID);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function intersectGrid(ro, rd) {
  let tEnter = -Infinity;
  let tExit = Infinity;
  for (let axis = 0; axis < 3; axis++) {
    if (Math.abs(rd[axis]) < 1e-8) {
      if (ro[axis] < 0 || ro[axis] >= GRID) return null;
      continue;
    }
    let a = (0 - ro[axis]) / rd[axis];
    let b = (GRID - ro[axis]) / rd[axis];
    if (a > b) [a, b] = [b, a];
    tEnter = Math.max(tEnter, a);
    tExit = Math.min(tExit, b);
  }
  if (tExit < Math.max(tEnter, 0)) return null;
  return { tEnter, tExit };
}

function gridTMax(ro, cell, stepDir, invD) {
  return cell.map((c, axis) => {
    if (stepDir[axis] === 0) return 1e30;
    const boundary = stepDir[axis] > 0 ? c + 1 : c;
    return (boundary - ro[axis]) * invD[axis];
  });
}

function gridTMaxMacro(ro, cell, stepDir, invD) {
  return cell.map((c, axis) => {
    if (stepDir[axis] === 0) return 1e30;
    const macroLo = c >> 2;
    const boundary = macroLo * 4 + (stepDir[axis] > 0 ? 4 : 0);
    return (boundary - ro[axis]) * invD[axis];
  });
}

function isOccluded(world, ro, rd, maxDist, maxSteps) {
  const hit = intersectGrid(ro, rd);
  if (!hit) return 0;

  const tStart = Math.max(hit.tEnter, 0);
  if (tStart >= maxDist) return 0;

  const pStart = ro.map((v, axis) => v + rd[axis] * (tStart + 1e-4));
  let cell = pStart.map((v) => clamp(Math.floor(v), 0, GRID - 1));
  const stepDir = rd.map((v) => (v > 0 ? 1 : v < 0 ? -1 : 0));
  const invD = rd.map((v) => (Math.abs(v) > 1e-8 ? 1 / v : (v >= 0 ? 1e8 : -1e8)));
  const tDelta = invD.map((v) => Math.abs(v));
  let tMax = gridTMax(ro, cell, stepDir, invD);
  let t = tStart;
  const stepLimit = clamp(Math.trunc(maxSteps), 1, MAX_DDA_STEPS);

  for (let i = 0; i < MAX_DDA_STEPS; i++) {
    // Resolution takes precedence over the budget check. In particular, a
    // ray leaving the grid on its final allowed step is clear, not exhausted.
    if (!inGrid(cell) || t >= hit.tExit || t >= maxDist) return 0;
    // Inspect the current cell before declaring the visit budget exhausted.
    if (world.hasVoxel(cell[0], cell[1], cell[2])) return 1;
    if (i >= stepLimit) return -1;

    if (!world.isMacroOccupied(cell[0], cell[1], cell[2])) {
      const tMacro = gridTMaxMacro(ro, cell, stepDir, invD);
      let axis = 0;
      if (tMacro[1] <= tMacro[0] && tMacro[1] <= tMacro[2]) axis = 1;
      else if (tMacro[2] <= tMacro[0]) axis = 2;
      const tLeap = tMacro[axis];
      if (tLeap >= hit.tExit || tLeap >= maxDist) return 0;

      const macroLo = cell.map((v) => (v >> 2) << 2);
      const macroHi = macroLo.map((v) => v + 3);
      const pNew = ro.map((v, a) => v + rd[a] * tLeap);
      const newCell = pNew.map((v, a) => clamp(Math.floor(v), macroLo[a], macroHi[a]));
      newCell[axis] = stepDir[axis] > 0 ? macroLo[axis] + 4 : macroLo[axis] - 1;
      if (!inGrid(newCell)) return 0;

      t = tLeap;
      cell = newCell;
      tMax = gridTMax(ro, cell, stepDir, invD);
      continue;
    }

    let axis = 0;
    if (tMax[1] <= tMax[0] && tMax[1] <= tMax[2]) axis = 1;
    else if (tMax[2] <= tMax[0]) axis = 2;
    t = tMax[axis];
    cell = [...cell];
    cell[axis] += stepDir[axis];
    tMax = [...tMax];
    tMax[axis] += tDelta[axis];

    if (!inGrid(cell) || t >= hit.tExit || t >= maxDist) return 0;
  }

  // MAX_DDA_STEPS is the hard implementation ceiling. A 64^3 grid needs
  // at most 192 single-axis crossings, so this is defensive.
  return -1;
}

function shadowVisible(world, ro, rd, maxDist, maxSteps) {
  let result = isOccluded(world, ro, rd, maxDist, maxSteps);
  if (result < 0) result = isOccluded(world, ro, rd, maxDist, MAX_DDA_STEPS);
  return result === 0 ? 1 : 0; // blocked or unresolved => fail closed
}

async function run(name, fn) {
  fn();
  process.stdout.write(`ok - ${name}\n`);
}

const origin = [0.5, 0.5, 0.5];
const diagonal = [1 / Math.sqrt(3), 1 / Math.sqrt(3), 1 / Math.sqrt(3)];

await run('GLSL sunlight uses a single full-grid budget in both paths', () => {
  assert.match(pathtraceShader, /const int SUN_SHADOW_STEPS = 192;/);
  assert.match(pathtraceShader, /const int SUN_PRIMARY_STEPS = SUN_SHADOW_STEPS;/);
  assert.match(pathtraceShader, /const int SUN_SECONDARY_STEPS = SUN_SHADOW_STEPS;/);
  assert.match(cacheShader, /const int SUN_SHADOW_STEPS = 192;/);
  assert.match(cacheShader, /int shadowSteps = SUN_SHADOW_STEPS;/);
});

await run('blocker within budget is blocked', () => {
  const w = makeWorld();
  w.setVoxel(4, 4, 4);
  assert.equal(isOccluded(w, origin, diagonal, Infinity, 48), 1);
});

await run('blocker reached on the final allowed macro leap is blocked', () => {
  const w = makeWorld();
  // Macro cell 0 is empty, so the first DDA visit leaps directly to x=4.
  // The blocker is therefore reached exactly as the one-step budget ends.
  w.setVoxel(4, 0, 0);
  assert.equal(isOccluded(w, origin, [1, 0, 0], Infinity, 1), 1);
  assert.equal(shadowVisible(w, origin, [1, 0, 0], Infinity, 1), 0);
});

await run('empty macro leap to grid exit is clear on the final allowed step', () => {
  const w = makeWorld();
  assert.equal(isOccluded(w, [60.5, 0.5, 0.5], [1, 0, 0], Infinity, 1), 0);
});

await run('empty macro leap into an unresolved occupied region is not clear', () => {
  const w = makeWorld();
  w.markAllMacroCellsOccupied();
  w.occupancy[0] = 0;
  assert.equal(isOccluded(w, origin, [1, 0, 0], Infinity, 1), -1);
});

await run('normal grid exit is clear, not unresolved', () => {
  const w = makeWorld();
  w.markAllMacroCellsOccupied();
  assert.equal(isOccluded(w, origin, diagonal, Infinity, MAX_DDA_STEPS), 0);
  assert.equal(isOccluded(w, origin, [1, 0, 0], Infinity, MAX_DDA_STEPS), 0);
});

await run('grid exit on the final allowed step is still clear', () => {
  const w = makeWorld();
  w.markAllMacroCellsOccupied();
  // Axis ties are resolved X, then Y, then Z. The exact (1,1,1) ray
  // therefore leaves through the X face on the 190th single-axis step.
  assert.equal(isOccluded(w, origin, diagonal, Infinity, 190), 0);
  assert.equal(isOccluded(w, origin, diagonal, Infinity, 189), -1);
});

await run('maxDist ending before a blocker is clear, not unresolved', () => {
  const w = makeWorld();
  w.setVoxel(10, 0, 0);
  assert.equal(isOccluded(w, origin, [1, 0, 0], 5, MAX_DDA_STEPS), 0);
  assert.equal(shadowVisible(w, origin, [1, 0, 0], 5, SUN_PRIMARY_STEPS), 1);
});

function makeDenseDiagonal(blocker) {
  const w = makeWorld();
  w.markAllMacroCellsOccupied();
  if (blocker) w.setVoxel(60, 60, 60);
  return w;
}

await run('sun shadow budgets reach distant blockers in one pass', () => {
  const w = makeDenseDiagonal(true);
  assert.equal(isOccluded(w, origin, diagonal, Infinity, SUN_SECONDARY_STEPS), 1);
  assert.equal(isOccluded(w, origin, diagonal, Infinity, SUN_PRIMARY_STEPS), 1);
  assert.equal(isOccluded(w, origin, diagonal, Infinity, SHADOW_STEPS), -1);
  assert.equal(isOccluded(w, origin, diagonal, Infinity, MAX_DDA_STEPS), 1);
  assert.equal(shadowVisible(w, origin, diagonal, Infinity, SUN_SECONDARY_STEPS), 0);
});

await run('dense diagonal without blocker resolves clear at full budget', () => {
  const w = makeDenseDiagonal(false);
  assert.equal(isOccluded(w, origin, diagonal, Infinity, MAX_DDA_STEPS), 0);
});

await run('retry policy blocks distant blocker and never turns unresolved into lit', () => {
  const w = makeDenseDiagonal(true);
  assert.equal(shadowVisible(w, origin, diagonal, Infinity, SUN_SECONDARY_STEPS), 0);
  assert.equal(shadowVisible(w, origin, diagonal, Infinity, SUN_PRIMARY_STEPS), 0);
  assert.equal(shadowVisible(w, origin, diagonal, Infinity, SHADOW_STEPS), 0);
});

await run('full-budget retry resolves ordinary clear ray in one logical visibility result', () => {
  const w = makeWorld();
  w.markAllMacroCellsOccupied();
  assert.equal(shadowVisible(w, origin, diagonal, Infinity, SUN_PRIMARY_STEPS), 1);
});

process.stdout.write('all 12 shadow visibility tests passed\n');
