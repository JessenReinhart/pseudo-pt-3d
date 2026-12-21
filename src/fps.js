// src/fps.js
// Tight-corridor FPS gameplay controller for the pseudo path tracer.
//
// Owns: weapon catalog, player movement/collision, hitscan shooting with
// muzzle flash state (a dynamic point light the renderer can inject into
// shaders/pathtrace.frag), and tactical voxel target bots that live directly
// in the VoxelWorld so they are path traced with real shadows and emissive
// bounce lighting.
//
// Integration contract (all optional at runtime, guarded):
//   world.generateCorridorScene()
//   world.getCorridorSpawn() -> {x,y,z,yaw,pitch} | [x,y,z]
//   world.getCorridorTargetSlots() -> [{x,y,z,patrolAxis,range,speed}, ...]
//   camera: position (eye), yaw, pitch, moved, getForward, getRight
//   soundEngine: playFire/playDraw/playReload/playHit/playKill/playEmpty/playHurt

export const WEAPONS = Object.freeze({
  ak47: Object.freeze({
    id: 'ak47',
    name: 'AK-47',
    model: './asset/models/v_ak47.mdl',
    dmg: 34,
    rpm: 600,
    mag: 30,
    reserve: 120,
    auto: true,
    reloadTime: 2.1,
    spread: 0.024,
    recoil: 0.018,
  }),
  m4a1: Object.freeze({
    id: 'm4a1',
    name: 'M4A1',
    model: './asset/models/v_m4a1.mdl',
    dmg: 28,
    rpm: 680,
    mag: 30,
    reserve: 120,
    auto: true,
    reloadTime: 1.9,
    spread: 0.018,
    recoil: 0.014,
  }),
  mp5: Object.freeze({
    id: 'mp5',
    name: 'MP5-NAVY',
    model: './asset/models/v_mp5.mdl',
    dmg: 22,
    rpm: 800,
    mag: 30,
    reserve: 150,
    auto: true,
    reloadTime: 1.7,
    spread: 0.026,
    recoil: 0.011,
  }),
  deagle: Object.freeze({
    id: 'deagle',
    name: 'Desert Eagle',
    model: './asset/models/v_deagle.mdl',
    dmg: 58,
    rpm: 260,
    mag: 7,
    reserve: 42,
    auto: false,
    reloadTime: 1.6,
    spread: 0.014,
    recoil: 0.042,
  }),
  knife: Object.freeze({
    id: 'knife',
    name: 'Tactical Knife',
    model: './asset/models/v_knife.mdl',
    dmg: 65,
    rpm: 140,
    mag: 0,
    reserve: 0,
    auto: false,
    reloadTime: 0,
    melee: true,
    range: 3.8,
  }),
});

export const WEAPON_ORDER = Object.freeze(['ak47', 'm4a1', 'mp5', 'deagle', 'knife']);

// Voxel material ids from src/world.js (kept local so fps.js has no import
// cycle with world.js; the ids are the stable VoxelWorld data contract).
const AIR = 0;
const STONE = 1;
const RED_BRICK = 2;
const GOLD_METAL = 5;
const WARM_CRYSTAL = 6;
const CYAN_CRYSTAL = 7;

// Bot voxel footprint.
const BOT_WIDE_W = 2;
const BOT_SLIM_W = 1;
const BOT_H = 4;
const BOT_D = 1;

// Player capsule-ish AABB.
const PLAYER_RADIUS = 0.5;
const STAND_HEIGHT = 2.0;
const CROUCH_HEIGHT = 1.35;
const EYE_STAND = 1.65;
const EYE_CROUCH = 1.15;

const GRAVITY = 18.0;
const JUMP_VELOCITY = 6.4;
const WALK_SPEED = 4.8;
const SPRINT_SPEED = 7.4;
const CROUCH_SPEED = 2.4;

const PITCH_LIMIT = 1.52;
const BOT_VOXEL_THROTTLE = 0.1; // ~10 Hz voxel commits
const BOT_SIGHT_RANGE = 46;
const BOT_TELEGRAPH_TIME = 0.5;
const HEADSHOT_MULT = 1.5;

const FLASH_COLORS = {
  ak47: [1.0, 0.78, 0.45],
  m4a1: [1.0, 0.86, 0.62],
  mp5: [1.0, 0.82, 0.5],
  deagle: [1.0, 0.7, 0.36],
  knife: [1.0, 0.85, 0.6],
};

function clamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

function isFiniteNum(v) {
  return typeof v === 'number' && Number.isFinite(v);
}

function isDown(keys, ...names) {
  if (!keys) return false;
  if (typeof keys.has === 'function') {
    for (const n of names) if (keys.has(n)) return true;
    return false;
  }
  if (Array.isArray(keys)) {
    for (const n of names) if (keys.includes(n)) return true;
    return false;
  }
  for (const n of names) if (keys[n]) return true;
  return false;
}

function cellKey(world, x, y, z) {
  const s = world.size || 64;
  return x + y * s + z * s * s;
}

export class FpsGame {
  constructor(world, camera, soundEngine, options = {}) {
    this.world = world;
    this.camera = camera;
    this.sound = soundEngine || null;
    this.options = options || {};

    // Gameplay is only active in Corridor FPS mode; main/engine flips this
    // to false for free-fly sandbox mode.
    this.enabled = this.options.enabled !== undefined ? !!this.options.enabled : true;

    // Tunables.
    this.radius = PLAYER_RADIUS;
    this.standHeight = STAND_HEIGHT;
    this.crouchHeight = CROUCH_HEIGHT;
    this.eyeStand = EYE_STAND;
    this.eyeCrouch = EYE_CROUCH;
    this.headshotMultiplier = isFiniteNum(this.options.headshotMultiplier)
      ? this.options.headshotMultiplier : HEADSHOT_MULT;
    this.waveIntermission = isFiniteNum(this.options.waveIntermission)
      ? this.options.waveIntermission : 1.2;
    this.baseWaveSize = isFiniteNum(this.options.waveSize) ? Math.max(1, Math.floor(this.options.waveSize)) : 4;

    // Player state (position is feet).
    this.position = { x: 0, y: 4, z: 0 };
    this.velocity = { x: 0, y: 0, z: 0 };
    this.onGround = false;
    this.crouching = false;
    this.eyeOffset = EYE_STAND;
    this.walkBob = 0;
    this.bobPhase = 0;
    this.moveSpeed = 0;

    // Match state.
    this.maxHp = 100;
    this.hp = 100;
    this.score = 0;
    this.kills = 0;
    this.wave = 1;
    this.gameOver = false;

    // Weapons.
    this.activeWeaponId = 'ak47';
    this.weapon = WEAPONS.ak47;
    this.weaponStates = {};
    for (const id of WEAPON_ORDER) {
      const def = WEAPONS[id];
      this.weaponStates[id] = { ammo: def.mag, reserve: def.reserve };
    }
    this.fireTimer = 0;
    this.drawTimer = 0;
    this.reloading = false;
    this.reloadTimer = 0;
    this.reloadTotal = 0;
    this.spreadBloom = 0;
    this._recoilPitch = 0;
    this._emptyClicked = false;

    // Feedback state.
    this.muzzleFlash = {
      active: false,
      intensity: 0,
      position: [0, 0, 0],
      color: FLASH_COLORS.ak47.slice(),
    };
    this.sparkFlash = {
      active: false,
      intensity: 0,
      position: [0, 0, 0],
      normal: [0, 1, 0],
      color: [1.0, 0.9, 0.7],
    };
    this.hitmarker = 0;
    this.hitmarkerKill = false;
    this.hurtFlash = 0;

    // Bots.
    this.bots = [];
    this.slots = [];
    this._nextBotId = 1;
    this._cellOwner = new Map(); // voxel key -> bot id (for erasing/ownership)
    this.wavePending = false;
    this.waveTimer = 0;

    // Input edge tracking.
    this._prevTrigger = false;
    this._prevJump = false;
    this._prevReload = false;
    this._prevDigits = [false, false, false, false, false];
    this._prevCycle = false;

    // Spawn cache.
    this._spawn = { x: 0, y: 4, z: 0, yaw: -Math.PI / 2, pitch: 0 };
  }

  /* ------------------------------------------------------------- helpers */

  _sfx(name, ...args) {
    const s = this.sound;
    if (!s || typeof s[name] !== 'function') return;
    try { s[name](...args); } catch (_) { /* audio must never break gameplay */ }
  }

  _worldGet(x, y, z) {
    if (!this.world || typeof this.world.get !== 'function') return 0;
    return this.world.get(x, y, z) | 0;
  }

  _worldSet(x, y, z, mat) {
    if (!this.world || typeof this.world.set !== 'function') return;
    this.world.set(x, y, z, mat | 0);
  }

  _inBounds(x, y, z) {
    const s = (this.world && this.world.size) || 64;
    return x >= 0 && y >= 0 && z >= 0 && x < s && y < s && z < s;
  }

  _key(x, y, z) {
    return cellKey(this.world || { size: 64 }, x, y, z);
  }

  setEnabled(enabled) {
    this.enabled = !!enabled;
    if (!this.enabled) {
      this._prevTrigger = false;
      this.velocity.x = 0;
      this.velocity.z = 0;
    }
  }

  /* ------------------------------------------------------------ spawning */

  _parseSpawn(raw) {
    if (!raw) return null;
    let x, y, z, yaw, pitch;
    if (Array.isArray(raw)) {
      x = raw[0]; y = raw[1]; z = raw[2];
    } else if (raw && Array.isArray(raw.position)) {
      x = raw.position[0]; y = raw.position[1]; z = raw.position[2];
    } else if (raw && typeof raw === 'object') {
      x = raw.x; y = raw.y; z = raw.z;
      yaw = raw.yaw;
      pitch = raw.pitch;
    }
    if (!isFiniteNum(x) || !isFiniteNum(y) || !isFiniteNum(z)) return null;
    return {
      x, y, z,
      yaw: isFiniteNum(yaw) ? yaw : null,
      pitch: isFiniteNum(pitch) ? pitch : null,
    };
  }

  _fallbackSpawn() {
    const cam = this.camera;
    const px = cam && Array.isArray(cam.position) && isFiniteNum(cam.position[0]) ? cam.position[0] : 32;
    const py = cam && Array.isArray(cam.position) && isFiniteNum(cam.position[1]) ? cam.position[1] - this.eyeStand : 8;
    const pz = cam && Array.isArray(cam.position) && isFiniteNum(cam.position[2]) ? cam.position[2] : 52;
    const yaw = cam && isFiniteNum(cam.yaw) ? cam.yaw : -Math.PI / 2;
    return { x: px, y: Math.max(1, py), z: pz, yaw, pitch: 0 };
  }

  _parseSlot(slot, index) {
    if (!slot) return null;
    let x, y, z, patrolAxis, range, speed, hp;
    if (Array.isArray(slot)) {
      x = slot[0]; y = slot[1]; z = slot[2];
    } else if (Array.isArray(slot.position)) {
      x = slot.position[0]; y = slot.position[1]; z = slot.position[2];
      patrolAxis = slot.patrolAxis; range = slot.range; speed = slot.speed; hp = slot.hp;
    } else if (typeof slot === 'object') {
      x = slot.x; y = slot.y; z = slot.z;
      patrolAxis = slot.patrolAxis; range = slot.range; speed = slot.speed; hp = slot.hp;
    }
    if (!isFiniteNum(x) || !isFiniteNum(z)) return null;
    if (!isFiniteNum(y)) y = this._spawn.y;
    return {
      x, y, z,
      patrolAxis: patrolAxis === 'z' ? 'z' : (patrolAxis === 'x' ? 'x' : (index % 2 === 0 ? 'x' : 'z')),
      range: isFiniteNum(range) ? Math.max(0, range) : 2.2,
      speed: isFiniteNum(speed) ? Math.max(0, speed) : 0.75,
      hp: isFiniteNum(hp) ? Math.max(1, hp) : null,
    };
  }

  _fallbackSlots(spawn) {
    const yaw = isFiniteNum(spawn.yaw) ? spawn.yaw : -Math.PI / 2;
    const fx = Math.cos(yaw), fz = Math.sin(yaw);
    const rx = -Math.sin(yaw), rz = Math.cos(yaw);
    const dists = [9, 13, 17, 21, 25, 29];
    const lats = [0, -2, 2, -3, 3, 0];
    const out = [];
    for (let i = 0; i < dists.length; i++) {
      out.push({
        x: Math.round(spawn.x + fx * dists[i] + rx * lats[i]),
        y: Math.floor(spawn.y),
        z: Math.round(spawn.z + fz * dists[i] + rz * lats[i]),
        patrolAxis: i % 2 === 0 ? 'x' : 'z',
        range: 1.8,
        speed: 0.7,
      });
    }
    return out;
  }

  /* ---------------------------------------------------------- match reset */

  resetMatch() {
    // Remove previous bot voxels before the scene is regenerated.
    this._clearAllBots();

    const w = this.world;
    if (w && typeof w.generateCorridorScene === 'function') {
      try { w.generateCorridorScene(); } catch (err) {
        console.warn('[fps] generateCorridorScene failed:', err);
      }
    }
    this._cellOwner.clear();
    this.bots = [];

    // Spawn.
    let spawn = null;
    if (w && typeof w.getCorridorSpawn === 'function') {
      try { spawn = this._parseSpawn(w.getCorridorSpawn()); } catch (_) { spawn = null; }
    }
    if (!spawn) spawn = this._fallbackSpawn();
    const fallback = this._fallbackSpawn();
    if (!isFiniteNum(spawn.yaw)) spawn.yaw = fallback.yaw;
    if (!isFiniteNum(spawn.pitch)) spawn.pitch = 0;
    this._spawn = { x: spawn.x, y: spawn.y, z: spawn.z, yaw: spawn.yaw, pitch: spawn.pitch };

    // Player state.
    this.position = { x: spawn.x, y: spawn.y, z: spawn.z };
    this.velocity = { x: 0, y: 0, z: 0 };
    this.onGround = false;
    this.crouching = false;
    this.eyeOffset = this.eyeStand;
    this.walkBob = 0;
    this.bobPhase = 0;
    this.moveSpeed = 0;
    // Nudge out of any solid voxel the spawn point may overlap.
    let guard = 0;
    while (this._collides(this.position.x, this.position.y, this.position.z, this.standHeight) && guard < 16) {
      this.position.y += 1;
      guard++;
    }

    // Match counters.
    this.maxHp = 100;
    this.hp = 100;
    this.score = 0;
    this.kills = 0;
    this.wave = 1;
    this.gameOver = false;

    // Weapon state.
    for (const id of WEAPON_ORDER) {
      const def = WEAPONS[id];
      this.weaponStates[id] = { ammo: def.mag, reserve: def.reserve };
    }
    this.activeWeaponId = 'ak47';
    this.weapon = WEAPONS.ak47;
    this.fireTimer = 0;
    this.drawTimer = 0.3;
    this.reloading = false;
    this.reloadTimer = 0;
    this.reloadTotal = 0;
    this.spreadBloom = 0;
    this._recoilPitch = 0;
    this._emptyClicked = false;

    // Feedback state.
    this.muzzleFlash.active = false;
    this.muzzleFlash.intensity = 0;
    this.muzzleFlash.color = FLASH_COLORS.ak47.slice();
    this.sparkFlash.active = false;
    this.sparkFlash.intensity = 0;
    this.hitmarker = 0;
    this.hitmarkerKill = false;
    this.hurtFlash = 0;

    // Camera.
    if (this.camera) {
      this.camera.yaw = spawn.yaw;
      this.camera.pitch = clamp(spawn.pitch, -PITCH_LIMIT, PITCH_LIMIT);
      this._syncCamera(true);
    }

    // Target slots.
    let slots = null;
    if (w && typeof w.getCorridorTargetSlots === 'function') {
      try {
        const raw = w.getCorridorTargetSlots();
        if (Array.isArray(raw) && raw.length > 0) {
          slots = raw.map((s, i) => this._parseSlot(s, i)).filter(Boolean);
        }
      } catch (_) { slots = null; }
    }
    if (!slots || slots.length === 0) slots = this._fallbackSlots(spawn);
    this.slots = slots;

    this.wavePending = false;
    this.waveTimer = 0;
    this._prevTrigger = false;
    this._prevJump = false;
    this._prevReload = false;
    this._prevDigits = [false, false, false, false, false];
    this._prevCycle = false;

    this._spawnWave(1);
    this._sfx('playDraw');
    return this.getHudState();
  }

  _clearAllBots() {
    for (const bot of this.bots) this._eraseBot(bot);
    this.bots = [];
    this._cellOwner.clear();
  }

  /* ---------------------------------------------------------------- waves */

  _spawnWave(wave) {
    const slots = this.slots && this.slots.length > 0 ? this.slots : this._fallbackSlots(this._spawn);
    const count = Math.min(slots.length, Math.max(1, this.baseWaveSize + (wave - 1)));
    for (let i = 0; i < count; i++) {
      const slot = slots[i];
      const hpBase = slot.hp != null ? slot.hp : 100 + (wave - 1) * 25;
      const maxHp = Math.max(1, Math.round(hpBase));
      const bot = {
        id: this._nextBotId++,
        x: slot.x,
        y: slot.y,
        z: slot.z,
        baseX: slot.x,
        baseZ: slot.z,
        patrolAxis: slot.patrolAxis,
        range: slot.range,
        phase: (i * 1.37) % (Math.PI * 2),
        dir: i % 2 === 0 ? 1 : -1,
        speed: slot.speed,
        hp: maxHp,
        maxHp,
        alive: true,
        hitFlash: 0,
        fireCooldown: 0.35 + Math.random() * 0.45,
        muzzle: 0,
        telegraph: 0,
        alert: false,
        alertTimer: 0,
        w: BOT_SLIM_W,
        cells: [],
        cellKeys: new Set(),
        anchor: null,
        lastAx: null,
        lastAy: null,
        lastAz: null,
        lastStateKey: '',
        voxelTimer: 0,
      };

      // Find a clear footprint (prefer 2 wide, fall back to 1 wide).
      const fit = this._findFitAnchor(bot, Math.floor(bot.x), Math.floor(bot.y), Math.floor(bot.z));
      if (fit) {
        bot.w = fit.w;
        bot.x = fit.x;
        bot.z = fit.z;
        bot.y = fit.y;
        bot.baseX = fit.x;
        bot.baseZ = fit.z;
      } else {
        bot.w = BOT_SLIM_W;
      }
      this.bots.push(bot);
      this._commitBot(bot, true);
    }
  }

  _findFitAnchor(bot, ax, ay, az) {
    const offsets = [
      [0, 0, 0], [0, 1, 0], [0, 2, 0],
      [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1],
      [1, 1, 0], [-1, 1, 0], [0, 1, 1], [0, 1, -1],
    ];
    for (const width of [BOT_WIDE_W, BOT_SLIM_W]) {
      const savedW = bot.w;
      bot.w = width;
      for (const [ox, oy, oz] of offsets) {
        if (this._botFits(bot, ax + ox, ay + oy, az + oz)) {
          return { x: ax + ox, y: ay + oy, z: az + oz, w: width };
        }
      }
      bot.w = savedW;
    }
    return null;
  }

  /* ----------------------------------------------------------- bot voxels */

  _botFits(bot, ax, ay, az) {
    const w = bot.w || BOT_SLIM_W;
    for (let dz = 0; dz < BOT_D; dz++) {
      for (let dy = 0; dy < BOT_H; dy++) {
        for (let dx = 0; dx < w; dx++) {
          const cx = ax + dx, cy = ay + dy, cz = az + dz;
          if (!this._inBounds(cx, cy, cz)) return false;
          const key = this._key(cx, cy, cz);
          const owner = this._cellOwner.get(key);
          if (owner !== undefined && owner !== bot.id) return false;
          const v = this._worldGet(cx, cy, cz);
          if (v !== AIR && owner !== bot.id) return false;
        }
      }
    }
    return true;
  }

  _botMaterial(bot, dy) {
    if (dy === BOT_H - 1) {
      // Head / core crystal: cyan idle, warm amber when alerted or firing.
      return (bot.alert || bot.muzzle > 0) ? WARM_CRYSTAL : CYAN_CRYSTAL;
    }
    if (bot.hitFlash > 0) return WARM_CRYSTAL;
    // Legs gold, torso high-contrast red tactical armor (never concrete STONE,
    // which blends into corridor walls/crates).
    return dy === 0 ? GOLD_METAL : RED_BRICK;
  }

  _commitBot(bot, force = false) {
    if (!bot || !bot.alive) return;
    const ax = Math.floor(bot.x);
    const ay = Math.floor(bot.y);
    const az = Math.floor(bot.z);
    const stateKey = `${bot.alert ? 1 : 0}|${bot.muzzle > 0 ? 1 : 0}|${bot.hitFlash > 0 ? 1 : 0}|${bot.w}`;
    const moved = ax !== bot.lastAx || ay !== bot.lastAy || az !== bot.lastAz;
    const stateChanged = stateKey !== bot.lastStateKey;
    if (!force) {
      if (!moved && !stateChanged) return;
      if (moved && !stateChanged && bot.voxelTimer < BOT_VOXEL_THROTTLE) return;
    }

    const w = bot.w || BOT_SLIM_W;
    const oldByKey = new Map();
    for (const c of bot.cells) oldByKey.set(this._key(c.x, c.y, c.z), c);

    // Desired cells; skip cells occupied by the static world or another bot.
    const desired = [];
    const desiredKeys = new Set();
    for (let dy = 0; dy < BOT_H; dy++) {
      for (let dz = 0; dz < BOT_D; dz++) {
        for (let dx = 0; dx < w; dx++) {
          const cx = ax + dx, cy = ay + dy, cz = az + dz;
          if (!this._inBounds(cx, cy, cz)) continue;
          const key = this._key(cx, cy, cz);
          const owner = this._cellOwner.get(key);
          if (owner !== undefined && owner !== bot.id) continue;
          const existing = this._worldGet(cx, cy, cz);
          const ownOld = oldByKey.has(key) || owner === bot.id;
          if (existing !== AIR && !ownOld) continue; // never overwrite static geometry
          desired.push({ x: cx, y: cy, z: cz, mat: this._botMaterial(bot, dy), key });
          desiredKeys.add(key);
        }
      }
    }

    // Erase cells the bot vacated.
    for (const c of bot.cells) {
      const key = this._key(c.x, c.y, c.z);
      if (desiredKeys.has(key)) continue;
      if (this._worldGet(c.x, c.y, c.z) === c.mat) this._worldSet(c.x, c.y, c.z, AIR);
      if (this._cellOwner.get(key) === bot.id) this._cellOwner.delete(key);
    }

    // Write desired cells (world.set is a no-op if the material is unchanged).
    const nextCells = [];
    const nextKeys = new Set();
    for (const c of desired) {
      this._cellOwner.set(c.key, bot.id);
      if (this._worldGet(c.x, c.y, c.z) !== c.mat) this._worldSet(c.x, c.y, c.z, c.mat);
      nextCells.push({ x: c.x, y: c.y, z: c.z, mat: c.mat });
      nextKeys.add(c.key);
    }

    bot.cells = nextCells;
    bot.cellKeys = nextKeys;
    bot.anchor = { x: ax, y: ay, z: az };
    bot.lastAx = ax;
    bot.lastAy = ay;
    bot.lastAz = az;
    bot.lastStateKey = stateKey;
    bot.voxelTimer = 0;
  }

  _eraseBot(bot) {
    if (!bot) return;
    for (const c of bot.cells || []) {
      const key = this._key(c.x, c.y, c.z);
      if (this._worldGet(c.x, c.y, c.z) === c.mat) this._worldSet(c.x, c.y, c.z, AIR);
      if (this._cellOwner.get(key) === bot.id) this._cellOwner.delete(key);
    }
    bot.cells = [];
    bot.cellKeys = new Set();
    bot.anchor = null;
    bot.lastAx = null;
    bot.lastAy = null;
    bot.lastAz = null;
    bot.lastStateKey = '';
  }

  /* ------------------------------------------------------------- line of sight */

  _hasLineOfSight(ox, oy, oz, tx, ty, tz, ignoreKeys) {
    let dx = tx - ox, dy = ty - oy, dz = tz - oz;
    const len = Math.hypot(dx, dy, dz);
    if (!(len > 1e-4)) return true;
    dx /= len; dy /= len; dz /= len;

    let x = Math.floor(ox), y = Math.floor(oy), z = Math.floor(oz);
    const stepX = dx > 0 ? 1 : (dx < 0 ? -1 : 0);
    const stepY = dy > 0 ? 1 : (dy < 0 ? -1 : 0);
    const stepZ = dz > 0 ? 1 : (dz < 0 ? -1 : 0);
    const tDeltaX = dx !== 0 ? Math.abs(1 / dx) : Infinity;
    const tDeltaY = dy !== 0 ? Math.abs(1 / dy) : Infinity;
    const tDeltaZ = dz !== 0 ? Math.abs(1 / dz) : Infinity;
    let tMaxX = dx !== 0 ? (stepX > 0 ? (x + 1 - ox) : (ox - x)) * tDeltaX : Infinity;
    let tMaxY = dy !== 0 ? (stepY > 0 ? (y + 1 - oy) : (oy - y)) * tDeltaY : Infinity;
    let tMaxZ = dz !== 0 ? (stepZ > 0 ? (z + 1 - oz) : (oz - z)) * tDeltaZ : Infinity;

    const s = (this.world && this.world.size) || 64;
    let dist = 0;
    for (let iter = 0; iter < 4096; iter++) {
      if (tMaxX <= tMaxY && tMaxX <= tMaxZ) {
        dist = tMaxX; x += stepX; tMaxX += tDeltaX;
      } else if (tMaxY <= tMaxZ) {
        dist = tMaxY; y += stepY; tMaxY += tDeltaY;
      } else {
        dist = tMaxZ; z += stepZ; tMaxZ += tDeltaZ;
      }
      if (dist > len) return true;
      if (x < 0 || y < 0 || z < 0 || x >= s || y >= s || z >= s) return true;
      const key = x + y * s + z * s * s;
      if (ignoreKeys && ignoreKeys.has(key)) continue;
      if (this._worldGet(x, y, z) !== AIR) return false;
    }
    return true;
  }

  /* ------------------------------------------------------------ raycasters */

  _raycastWorld(ox, oy, oz, dx, dy, dz, maxDist) {
    // DDA against static voxels only (ignores bot-owned cells). dir normalized.
    let x = Math.floor(ox), y = Math.floor(oy), z = Math.floor(oz);
    const s = (this.world && this.world.size) || 64;
    if (this._inBounds(x, y, z) && this._worldGet(x, y, z) !== AIR && !this._cellOwner.has(this._key(x, y, z))) {
      return { hit: true, dist: 0, voxel: [x, y, z], normal: [0, 0, 0] };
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
    for (let iter = 0; iter < 4096; iter++) {
      if (tMaxX <= tMaxY && tMaxX <= tMaxZ) {
        dist = tMaxX; x += stepX; tMaxX += tDeltaX; nx = -stepX; ny = 0; nz = 0;
      } else if (tMaxY <= tMaxZ) {
        dist = tMaxY; y += stepY; tMaxY += tDeltaY; nx = 0; ny = -stepY; nz = 0;
      } else {
        dist = tMaxZ; z += stepZ; tMaxZ += tDeltaZ; nx = 0; ny = 0; nz = -stepZ;
      }
      if (dist > maxDist) break;
      if (x < 0 || y < 0 || z < 0 || x >= s || y >= s || z >= s) break;
      const key = x + y * s + z * s * s;
      if (this._cellOwner.has(key)) continue;
      if (this._worldGet(x, y, z) !== AIR) {
        return { hit: true, dist, voxel: [x, y, z], normal: [nx, ny, nz] };
      }
    }
    return { hit: false, dist: maxDist, voxel: null, normal: null };
  }

  _rayAabb(ox, oy, oz, dx, dy, dz, minx, miny, minz, maxx, maxy, maxz) {
    let tmin = 0;
    let tmax = Infinity;
    const o = [ox, oy, oz];
    const d = [dx, dy, dz];
    const mn = [minx, miny, minz];
    const mx = [maxx, maxy, maxz];
    for (let i = 0; i < 3; i++) {
      if (Math.abs(d[i]) < 1e-9) {
        if (o[i] < mn[i] || o[i] > mx[i]) return -1;
      } else {
        let t1 = (mn[i] - o[i]) / d[i];
        let t2 = (mx[i] - o[i]) / d[i];
        if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
        if (t1 > tmin) tmin = t1;
        if (t2 < tmax) tmax = t2;
        if (tmin > tmax) return -1;
      }
    }
    return tmin;
  }

  _botAnchor(bot) {
    if (bot.anchor) return bot.anchor;
    return { x: Math.floor(bot.x), y: Math.floor(bot.y), z: Math.floor(bot.z) };
  }

  /* -------------------------------------------------------------- physics */

  _collides(px, py, pz, height) {
    const r = this.radius;
    const eps = 1e-4;
    const x0 = Math.floor(px - r + eps);
    const x1 = Math.floor(px + r - eps);
    const y0 = Math.floor(py + eps);
    const y1 = Math.floor(py + height - eps);
    const z0 = Math.floor(pz - r + eps);
    const z1 = Math.floor(pz + r - eps);
    const s = (this.world && this.world.size) || 64;
    for (let y = y0; y <= y1; y++) {
      if (y < 0) return true;
      if (y >= s) continue;
      for (let z = z0; z <= z1; z++) {
        if (z < 0 || z >= s) return true;
        for (let x = x0; x <= x1; x++) {
          if (x < 0 || x >= s) return true;
          if (this._worldGet(x, y, z) === AIR) continue;
          // Bot voxels do not block the player so bots cannot trap them.
          if (this._cellOwner.has(x + y * s + z * s * s)) continue;
          return true;
        }
      }
    }
    return false;
  }

  _syncCamera(force = false) {
    const cam = this.camera;
    if (!cam) return;
    const eyeY = this.position.y + this.eyeOffset;
    const pos = cam.position;
    if (Array.isArray(pos)) {
      if (force || pos[0] !== this.position.x || pos[1] !== eyeY || pos[2] !== this.position.z) {
        pos[0] = this.position.x;
        pos[1] = eyeY;
        pos[2] = this.position.z;
        cam.moved = true;
      }
    } else {
      cam.position = [this.position.x, eyeY, this.position.z];
      cam.moved = true;
    }
  }

  /* -------------------------------------------------------------- shooting */

  reload() {
    if (!this.enabled || this.gameOver || this.reloading) return false;
    const def = this.weapon;
    if (!def || def.melee) return false;
    const st = this.weaponStates[this.activeWeaponId];
    if (!st) return false;
    if (st.ammo >= def.mag) return false;
    if (st.reserve <= 0) return false;
    this.reloading = true;
    this.reloadTotal = Math.max(0.05, def.reloadTime || 1);
    this.reloadTimer = this.reloadTotal;
    this._sfx('playReload', this.activeWeaponId, this.reloadTotal);
    return true;
  }

  selectWeapon(id) {
    if (!id || !WEAPONS[id] || id === this.activeWeaponId) return false;
    this.activeWeaponId = id;
    this.weapon = WEAPONS[id];
    this.reloading = false;
    this.reloadTimer = 0;
    this.reloadTotal = 0;
    this.fireTimer = 0;
    this.drawTimer = 0.35;
    this._emptyClicked = false;
    this._sfx('playDraw');
    return true;
  }

  nextWeapon() {
    const idx = WEAPON_ORDER.indexOf(this.activeWeaponId);
    const next = WEAPON_ORDER[(idx + 1) % WEAPON_ORDER.length];
    return this.selectWeapon(next);
  }

  /** Attempt one shot. Returns a hit event or null if blocked (cooldown/reload). */
  tryFire() {
    if (!this.enabled || this.gameOver) return null;
    if (this.fireTimer > 0 || this.drawTimer > 0 || this.reloading) return null;
    const cam = this.camera;
    if (!cam) return null;
    const def = this.weapon;
    const id = this.activeWeaponId;
    const st = this.weaponStates[id];
    if (!def || !st) return null;

    const melee = !!def.melee;
    if (!melee) {
      if (st.ammo <= 0) {
        if (!this._emptyClicked) {
          this._emptyClicked = true;
          this._sfx('playEmpty');
        }
        if (st.reserve > 0) this.reload();
        return null;
      }
      st.ammo -= 1;
    }
    this._emptyClicked = false;
    this.fireTimer = 60 / Math.max(1, def.rpm || 600);

    // Spread: weapon cone + bloom + movement penalty.
    const horizontalSpeed = Math.hypot(this.velocity.x, this.velocity.z);
    const movePenalty = melee ? 0 : clamp(horizontalSpeed / SPRINT_SPEED, 0, 1) * 0.012;
    const spread = melee ? 0 : Math.max(0, (def.spread || 0) + this.spreadBloom + movePenalty);
    const yaw = cam.yaw + (Math.random() * 2 - 1) * spread;
    const pitch = clamp(cam.pitch + (Math.random() * 2 - 1) * spread, -PITCH_LIMIT, PITCH_LIMIT);
    const cp = Math.cos(pitch);
    const dir = [cp * Math.cos(yaw), Math.sin(pitch), cp * Math.sin(yaw)];

    const eye = Array.isArray(cam.position) ? cam.position : [this.position.x, this.position.y + this.eyeOffset, this.position.z];
    const ox = eye[0], oy = eye[1], oz = eye[2];

    // Muzzle flash light state (for pathtrace.frag dynamic point light).
    if (!melee) {
      const right = [-Math.sin(cam.yaw), 0, Math.cos(cam.yaw)];
      const fwdH = [Math.cos(cam.yaw), 0, Math.sin(cam.yaw)];
      this.muzzleFlash.active = true;
      this.muzzleFlash.intensity = 1;
      this.muzzleFlash.position = [
        ox + fwdH[0] * 0.9 + right[0] * 0.18,
        oy + Math.sin(cam.pitch) * 0.9 - 0.12,
        oz + fwdH[2] * 0.9 + right[2] * 0.18,
      ];
      this.muzzleFlash.color = (FLASH_COLORS[id] || FLASH_COLORS.m4a1).slice();
    }

    this._sfx('playFire', id);

    // 1) Bot bounding boxes first (nearest hit wins).
    const maxRange = melee ? (def.range || 3.8) : 90;
    let bestBot = null;
    let bestT = Infinity;
    for (const bot of this.bots) {
      if (!bot.alive) continue;
      const a = this._botAnchor(bot);
      const w = bot.w || BOT_SLIM_W;
      const t = this._rayAabb(
        ox, oy, oz, dir[0], dir[1], dir[2],
        a.x, a.y, a.z,
        a.x + w, a.y + BOT_H, a.z + BOT_D,
      );
      if (t >= 0 && t <= maxRange && t < bestT) {
        bestT = t;
        bestBot = bot;
      }
    }

    // 2) Static world walls (ignores bot voxels) for spark flash.
    const wall = this._raycastWorld(ox, oy, oz, dir[0], dir[1], dir[2], maxRange);
    const wallDist = wall.hit ? wall.dist : Infinity;

    let event;
    if (bestBot && bestT <= wallDist + 1e-3) {
      const hitPos = [ox + dir[0] * bestT, oy + dir[1] * bestT, oz + dir[2] * bestT];
      const a = this._botAnchor(bestBot);
      const headshot = hitPos[1] >= a.y + BOT_H - 1;
      const dmg = Math.max(1, Math.round(def.dmg * (headshot ? this.headshotMultiplier : 1)));
      bestBot.hp -= dmg;
      bestBot.hitFlash = 0.14;
      let killed = false;
      if (bestBot.hp <= 0) {
        killed = true;
        bestBot.hp = 0;
        bestBot.alive = false;
        this._eraseBot(bestBot);
        this.score += headshot ? 200 : 100;
        this.kills += 1;
        this._sfx('playKill');
      } else {
        this._sfx('playHit');
        this._commitBot(bestBot, true);
      }
      this.hitmarker = 0.22;
      this.hitmarkerKill = killed;
      event = { hit: true, headshot, killed, hitPos, damage: dmg, botId: bestBot.id };
    } else if (wall.hit) {
      const hitPos = [ox + dir[0] * wallDist, oy + dir[1] * wallDist, oz + dir[2] * wallDist];
      if (!melee) {
        this.sparkFlash.active = true;
        this.sparkFlash.intensity = 0.8;
        this.sparkFlash.position = hitPos.slice();
        this.sparkFlash.normal = wall.normal ? wall.normal.slice() : [0, 1, 0];
      }
      event = { hit: false, headshot: false, killed: false, hitPos, wall: true };
    } else {
      event = { hit: false, headshot: false, killed: false, hitPos: null };
    }

    // Recoil kick + recovery debt, bloom.
    const recoil = def.recoil || 0;
    if (recoil > 0) {
      cam.pitch = clamp(cam.pitch + recoil, -PITCH_LIMIT, PITCH_LIMIT);
      cam.yaw += (Math.random() - 0.5) * recoil * 0.7;
      this._recoilPitch += recoil * 0.85;
      this.spreadBloom = Math.min(0.06, this.spreadBloom + (def.spread || 0.01) * 0.4);
      cam.moved = true;
    }
    return event;
  }

  /** Alias kept for callers that prefer fire() naming. */
  fire() {
    return this.tryFire();
  }

  /* ------------------------------------------------------------------ bots */

  _damagePlayer(amount) {
    if (this.gameOver || !this.enabled) return;
    const dmg = Math.max(1, Math.round(amount));
    this.hp = Math.max(0, this.hp - dmg);
    this.hurtFlash = 0.35;
    this._sfx('playHurt');
    if (this.hp <= 0) {
      this.gameOver = true;
      this.reloading = false;
      this.velocity.x = 0;
      this.velocity.z = 0;
    }
  }

  _updateBots(dt) {
    const cam = this.camera;
    const eye = cam && Array.isArray(cam.position)
      ? cam.position
      : [this.position.x, this.position.y + this.eyeOffset, this.position.z];
    const px = eye[0], py = eye[1], pz = eye[2];

    for (const bot of this.bots) {
      if (!bot.alive) continue;
      bot.voxelTimer += dt;
      if (bot.hitFlash > 0) bot.hitFlash = Math.max(0, bot.hitFlash - dt);
      if (bot.muzzle > 0) bot.muzzle = Math.max(0, bot.muzzle - dt);

      // Patrol oscillation along patrolAxis.
      if (bot.range > 0 && bot.speed > 0) {
        bot.phase += dt * (bot.speed / Math.max(0.5, bot.range)) * bot.dir;
        const offset = Math.sin(bot.phase) * bot.range;
        const nx = bot.patrolAxis === 'z' ? bot.baseX : bot.baseX + offset;
        const nz = bot.patrolAxis === 'z' ? bot.baseZ + offset : bot.baseZ;
        if (this._botFits(bot, Math.floor(nx), Math.floor(bot.y), Math.floor(nz))) {
          bot.x = nx;
          bot.z = nz;
        } else {
          bot.dir *= -1;
        }
      }

      // Line-of-sight + telegraph/fire.
      if (this.gameOver) {
        bot.alert = false;
        bot.telegraph = 0;
        bot.alertTimer = 0;
      } else {
        const a = this._botAnchor(bot);
        const w = bot.w || BOT_SLIM_W;
        const hx = a.x + w * 0.5;
        const hy = a.y + BOT_H - 0.5;
        const hz = a.z + BOT_D * 0.5;
        const dx = px - hx, dy = py - hy, dz = pz - hz;
        const dist = Math.hypot(dx, dy, dz);
        const los = dist <= BOT_SIGHT_RANGE
          && this._hasLineOfSight(hx, hy, hz, px, py, pz, bot.cellKeys);

        if (los) {
          bot.alert = true;
          bot.alertTimer = 0.7;
          if (bot.telegraph < BOT_TELEGRAPH_TIME) {
            bot.telegraph = Math.min(BOT_TELEGRAPH_TIME, bot.telegraph + dt);
          } else {
            bot.fireCooldown -= dt;
            if (bot.fireCooldown <= 0) {
              const dmg = Math.round(8 + Math.random() * 4); // 8-12
              bot.muzzle = 0.12;
              bot.fireCooldown = 0.85 + Math.random() * 0.55;
              this._damagePlayer(dmg);
            }
          }
        } else {
          bot.telegraph = Math.max(0, bot.telegraph - dt * 1.5);
          bot.alertTimer -= dt;
          if (bot.alertTimer <= 0) bot.alert = false;
        }
      }

      // Commit voxel changes (state changes immediate, movement ~10 Hz).
      this._commitBot(bot, false);
    }
  }

  _updateWave(dt) {
    if (this.gameOver) return;
    let alive = 0;
    for (const bot of this.bots) if (bot.alive) alive++;
    if (alive > 0) {
      this.wavePending = false;
      return;
    }
    if (!this.wavePending) {
      this.wavePending = true;
      this.waveTimer = this.waveIntermission;
    }
    this.waveTimer -= dt;
    if (this.waveTimer <= 0) {
      this.wavePending = false;
      this.wave += 1;
      this.hp = Math.min(this.maxHp, this.hp + 25);
      this._spawnWave(this.wave);
    }
  }

  /* ------------------------------------------------------------------ step */

  step(dt, input) {
    if (!this.enabled) return;
    if (!isFiniteNum(dt) || dt <= 0) return;
    dt = Math.min(dt, 0.05);

    // Decay feedback timers regardless of game-over.
    this.fireTimer = Math.max(0, this.fireTimer - dt);
    this.drawTimer = Math.max(0, this.drawTimer - dt);
    this.hitmarker = Math.max(0, this.hitmarker - dt);
    if (this.hitmarker <= 0) this.hitmarkerKill = false;
    this.hurtFlash = Math.max(0, this.hurtFlash - dt);
    this.spreadBloom = Math.max(0, this.spreadBloom - dt * 0.12);
    if (this.muzzleFlash.intensity > 0) {
      this.muzzleFlash.intensity = Math.max(0, this.muzzleFlash.intensity - dt * 14);
      if (this.muzzleFlash.intensity <= 0) this.muzzleFlash.active = false;
    }
    if (this.sparkFlash.intensity > 0) {
      this.sparkFlash.intensity = Math.max(0, this.sparkFlash.intensity - dt * 9);
      if (this.sparkFlash.intensity <= 0) this.sparkFlash.active = false;
    }

    // Recoil recovery.
    if (this._recoilPitch > 0 && this.camera) {
      const desired = this._recoilPitch * Math.exp(-8 * dt);
      const delta = this._recoilPitch - desired;
      this.camera.pitch = clamp(this.camera.pitch - delta, -PITCH_LIMIT, PITCH_LIMIT);
      this._recoilPitch = desired;
      if (this._recoilPitch < 1e-5) this._recoilPitch = 0;
      this.camera.moved = true;
    }

    // Normalize input shape.
    let keys = null;
    let obj = null;
    if (input) {
      if (typeof input.has === 'function' || Array.isArray(input)) {
        keys = input;
      } else if (typeof input === 'object') {
        obj = input;
        keys = input.keys || null;
      }
    }

    // Weapon switching (digits 1-5 or explicit input).
    if (!this.gameOver) {
      for (let i = 0; i < WEAPON_ORDER.length; i++) {
        const down = isDown(keys, `Digit${i + 1}`, `Numpad${i + 1}`);
        if (down && !this._prevDigits[i]) this.selectWeapon(WEAPON_ORDER[i]);
        this._prevDigits[i] = down;
      }
      const cycleDown = isDown(keys, 'KeyQ') || !!(obj && obj.cycleWeapon);
      if (cycleDown && !this._prevCycle) this.nextWeapon();
      this._prevCycle = cycleDown;
      if (obj && typeof obj.weaponId === 'string' && WEAPONS[obj.weaponId]) {
        this.selectWeapon(obj.weaponId);
      }
    }

    // Reload input.
    const reloadDown = isDown(keys, 'KeyR', 'r', 'R') || !!(obj && obj.reload);
    const reloadPressed = (reloadDown && !this._prevReload) || !!(obj && obj.reloadPressed);
    this._prevReload = reloadDown;
    if (reloadPressed && !this.gameOver) this.reload();

    // Reload timer.
    if (this.reloading) {
      this.reloadTimer -= dt;
      if (this.reloadTimer <= 0) {
        const def = this.weapon;
        const st = this.weaponStates[this.activeWeaponId];
        if (def && st && !def.melee) {
          const need = Math.max(0, def.mag - st.ammo);
          const take = Math.min(need, st.reserve);
          st.ammo += take;
          st.reserve -= take;
        }
        this.reloading = false;
        this.reloadTimer = 0;
        this.reloadTotal = 0;
      }
    }

    // Player input flags.
    const forwardInput = (isDown(keys, 'KeyW', 'ArrowUp', 'w', 'W') ? 1 : 0)
      - (isDown(keys, 'KeyS', 'ArrowDown', 's', 'S') ? 1 : 0)
      + (obj && isFiniteNum(obj.forward) ? obj.forward : 0);
    const strafeInput = (isDown(keys, 'KeyD', 'ArrowRight', 'd', 'D') ? 1 : 0)
      - (isDown(keys, 'KeyA', 'ArrowLeft', 'a', 'A') ? 1 : 0)
      + (obj && isFiniteNum(obj.strafe) ? obj.strafe : 0);
    const jumpDown = isDown(keys, 'Space', ' ') || !!(obj && obj.jump);
    const jumpPressed = (jumpDown && !this._prevJump) || !!(obj && obj.jumpPressed);
    this._prevJump = jumpDown;
    const sprintDown = isDown(keys, 'ShiftLeft', 'ShiftRight', 'Shift', 'shift') || !!(obj && obj.sprint);
    const crouchDown = isDown(keys, 'ControlLeft', 'ControlRight', 'Control', 'control') || !!(obj && obj.crouch);

    // Crouch state + eye smoothing.
    if (!this.gameOver) {
      if (crouchDown) {
        this.crouching = true;
      } else if (this.crouching) {
        // Only stand up when there is headroom.
        if (!this._collides(this.position.x, this.position.y, this.position.z, this.standHeight)) {
          this.crouching = false;
        }
      }
    }
    const height = this.crouching ? this.crouchHeight : this.standHeight;
    const eyeTarget = this.crouching ? this.eyeCrouch : this.eyeStand;
    this.eyeOffset += (eyeTarget - this.eyeOffset) * (1 - Math.exp(-14 * dt));

    // Physics.
    if (!this.gameOver) {
      const yaw = this.camera ? this.camera.yaw : 0;
      const fx = Math.cos(yaw), fz = Math.sin(yaw);
      const rx = -Math.sin(yaw), rz = Math.cos(yaw);
      let wishX = fx * forwardInput + rx * strafeInput;
      let wishZ = fz * forwardInput + rz * strafeInput;
      const wishLen = Math.hypot(wishX, wishZ);
      if (wishLen > 1e-6) {
        wishX /= wishLen;
        wishZ /= wishLen;
      }
      const sprinting = sprintDown && !this.crouching && forwardInput > 0;
      const maxSpeed = this.crouching ? CROUCH_SPEED : (sprinting ? SPRINT_SPEED : WALK_SPEED);
      const targetVx = wishX * maxSpeed;
      const targetVz = wishZ * maxSpeed;
      const accel = this.onGround ? 14 : 4;
      const k = 1 - Math.exp(-accel * dt);
      this.velocity.x += (targetVx - this.velocity.x) * k;
      this.velocity.z += (targetVz - this.velocity.z) * k;

      // Jump.
      if (jumpPressed && this.onGround && !this.crouching) {
        this.velocity.y = JUMP_VELOCITY;
        this.onGround = false;
      }

      // Separate-axis collision: X, Z, then Y.
      const nx = this.position.x + this.velocity.x * dt;
      if (!this._collides(nx, this.position.y, this.position.z, height)) {
        this.position.x = nx;
      } else {
        this.velocity.x = 0;
      }
      const nz = this.position.z + this.velocity.z * dt;
      if (!this._collides(this.position.x, this.position.y, nz, height)) {
        this.position.z = nz;
      } else {
        this.velocity.z = 0;
      }

      this.velocity.y -= GRAVITY * dt;
      const ny = this.position.y + this.velocity.y * dt;
      if (!this._collides(this.position.x, ny, this.position.z, height)) {
        this.position.y = ny;
        this.onGround = false;
      } else {
        if (this.velocity.y < 0) {
          const snapped = Math.floor(ny) + 1;
          if (!this._collides(this.position.x, snapped, this.position.z, height)) {
            this.position.y = snapped;
          }
          this.onGround = true;
        } else {
          const snapped = Math.floor(ny + height) - height;
          if (!this._collides(this.position.x, snapped, this.position.z, height)) {
            this.position.y = snapped;
          }
        }
        this.velocity.y = 0;
      }
      if (!this.onGround && this._collides(this.position.x, this.position.y - 0.02, this.position.z, height)) {
        this.onGround = true;
        if (this.velocity.y < 0) this.velocity.y = 0;
      }

      this.moveSpeed = Math.hypot(this.velocity.x, this.velocity.z);

      // Smooth walking bob for the viewmodel.
      let bobTarget = 0;
      if (this.onGround && this.moveSpeed > 0.3) {
        this.bobPhase += dt * (this.moveSpeed * 1.7 + 2.0);
        const amp = clamp(this.moveSpeed / WALK_SPEED, 0, 1.4) * (this.crouching ? 0.5 : 1);
        bobTarget = Math.sin(this.bobPhase) * amp;
      }
      this.walkBob += (bobTarget - this.walkBob) * (1 - Math.exp(-12 * dt));
      if (Math.abs(this.walkBob) < 1e-4 && bobTarget === 0) this.walkBob = 0;
    } else {
      this.moveSpeed = 0;
      this.walkBob += (0 - this.walkBob) * (1 - Math.exp(-8 * dt));
    }

    // Keep the camera eye glued to the player.
    this._syncCamera(false);

    // Bots + waves.
    this._updateBots(dt);
    this._updateWave(dt);

    // Trigger handling.
    const triggerDown = !!(obj && (obj.fire || obj.trigger || obj.shooting));
    const triggerPressed = (triggerDown && !this._prevTrigger) || !!(obj && obj.firePressed);
    if (!this.gameOver) {
      if (triggerDown) {
        if (this.weapon && this.weapon.auto) {
          if (this.fireTimer <= 0) this.tryFire();
        } else if (triggerPressed) {
          this.tryFire();
        }
      } else if (triggerPressed) {
        this.tryFire();
      }
    }
    if (!triggerDown) this._emptyClicked = false;
    this._prevTrigger = triggerDown;

    // Camera sync once more in case recoil moved the view (position unchanged).
    this._syncCamera(false);
  }

  /* ------------------------------------------------------------------- HUD */

  getHudState() {
    const def = this.weapon || WEAPONS[this.activeWeaponId] || WEAPONS.ak47;
    const st = this.weaponStates[this.activeWeaponId] || { ammo: 0, reserve: 0 };
    let aliveTargets = 0;
    for (const bot of this.bots) if (bot.alive) aliveTargets++;
    const reloadProgress = this.reloading && this.reloadTotal > 0
      ? clamp(1 - this.reloadTimer / this.reloadTotal, 0, 1)
      : 0;
    const flashPos = this.muzzleFlash.active
      ? [this.muzzleFlash.position[0], this.muzzleFlash.position[1], this.muzzleFlash.position[2]]
      : [0, 0, 0];
    return {
      hp: this.hp,
      maxHp: this.maxHp,
      score: this.score,
      kills: this.kills,
      wave: this.wave,
      aliveTargets,
      totalTargets: this.bots.length,
      weaponId: this.activeWeaponId,
      weaponName: def.name,
      ammo: st.ammo,
      maxAmmo: def.mag,
      reserve: st.reserve,
      reloading: this.reloading,
      reloadProgress,
      hitmarker: this.hitmarker,
      hitmarkerKill: this.hitmarkerKill,
      gameOver: this.gameOver,
      flashIntensity: this.muzzleFlash.intensity,
      flashPos,
      walkBob: this.walkBob,
      moveSpeed: this.moveSpeed,
    };
  }
}

export default FpsGame;
