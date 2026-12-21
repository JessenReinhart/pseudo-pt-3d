import { VoxelWorld } from './world.js';
import { Camera } from './camera.js';
import { PseudoPathTracerEngine } from './engine.js';
import { initUI } from './ui.js';
import { FpsGame, WEAPON_ORDER } from './fps.js';
import { SoundEngine } from './audio.js';

/**
 * Bootstraps the Pseudo Path Tracing demo in hybrid mode:
 *   canvas -> WebGL2 check -> VoxelWorld + Camera + engine -> initUI -> RAF.
 *
 * Default mode is Corridor FPS (`fpsMode = true`): `FpsGame` owns the
 * camera (gravity, collision, bots), triplanar corridor textures are on,
 * the weapon viewmodel + muzzle-flash light are fed per frame, and the
 * tactical FPS HUD is driven from `fps.getHudState()`. Courtyard Sandbox
 * restores the free-fly camera and voxel editing (ui.js guards those
 * controls behind sandbox mode).
 *
 * Sibling contracts:
 *   - VoxelWorld: generateCorridorScene/getCorridorSpawn/
 *     getCorridorTargetSlots/generateDefaultScene
 *   - FpsGame: step(dt, {keys, fire}), resetMatch(), setEnabled(bool),
 *     getHudState(), muzzleFlash, activeWeaponId, walkBob, moveSpeed
 *   - SoundEngine: unlock/preload/playFire/playDraw/playReload/playHit/
 *     playKill/playEmpty/playHurt/setMuted
 *   - Engine: init/setConfig/resize/syncWorldIfDirty/resetAccumulation/
 *     render, setMuzzleFlash(active, pos, intensity, color), viewmodel +
 *     viewmodelState, `_useTextures`/`_texturePromise`
 *   - initUI(engine, world, camera, canvas, {isFpsMode}) -> handle with
 *     `keys`, setFpsMode(), setPanelCollapsed(), togglePanel/Hud
 */

// Corridor FPS ambience for the viewmodel overlay (warm concrete bounce).
const VIEWMODEL_AMBIENT = Object.freeze([0.55, 0.5, 0.44]);
const VIEWMODEL_FLASH_COLOR = Object.freeze([1.0, 0.62, 0.28]);

const DEFAULT_CONFIG = Object.freeze({
  renderScale: 0.75,
  giBounces: 2,
  denoisePasses: 2,
  temporalReprojection: true,
  useTemporalReprojection: true,
  dynamicOrbitingLight: true,
  useDynamicLight: true,
  useWorldCache: true,
  worldCacheStrength: 0.65,
  maxCacheSamples: 48,
  sunElevation: (45 * Math.PI) / 180,
  sunElevationRad: (45 * Math.PI) / 180,
  sunElevationDeg: 45,
  sunAzimuth: (35 * Math.PI) / 180,
  sunAzimuthRad: (35 * Math.PI) / 180,
  sunAzimuthDeg: 35,
  exposure: 1.0,
  debugView: 0,
  splitPosition: 0.5,
  split: 0.5,
});

const SANDBOX_CAMERA = Object.freeze({ position: [32, 18, 54], yaw: -Math.PI / 2, pitch: -0.18 });

function setLoading(pct, label) {
  const screen = document.getElementById('loading-screen');
  if (!screen || screen.hidden) return;
  const clamped = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
  const fill = document.getElementById('loading-bar-fill');
  const bar = document.getElementById('loading-bar');
  const status = document.getElementById('loading-status');
  const pctEl = document.getElementById('loading-pct');
  if (fill) fill.style.width = `${clamped}%`;
  if (bar) bar.setAttribute('aria-valuenow', String(clamped));
  if (status && label) status.textContent = label;
  if (pctEl) pctEl.textContent = `${clamped}%`;
}

function hideLoading(immediate) {
  const screen = document.getElementById('loading-screen');
  if (!screen) return;
  if (immediate) {
    screen.classList.add('is-hidden');
    screen.hidden = true;
    screen.setAttribute('aria-hidden', 'true');
    return;
  }
  screen.classList.add('is-hidden');
  screen.setAttribute('aria-hidden', 'true');
  // Drop out of compositing entirely once the opacity fade finishes.
  const finish = () => { screen.hidden = true; };
  screen.addEventListener('transitionend', finish, { once: true });
  setTimeout(finish, 600);
}

function yieldFrame() {
  return new Promise((resolve) => {
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(() => resolve());
    else setTimeout(resolve, 0);
  });
}

function showError(title, message, hint) {
  const banner = document.getElementById('error-banner');
  const titleEl = document.getElementById('error-title');
  const messageEl = document.getElementById('error-message');
  const hintEl = document.getElementById('error-hint');
  if (titleEl) titleEl.textContent = title;
  if (messageEl) messageEl.textContent = message;
  if (hintEl) hintEl.textContent = hint || '';
  if (banner) banner.hidden = false;
  // Hide the loading overlay immediately so the error banner is visible.
  hideLoading(true);
  console.error(`[pseudo-pt] ${title}: ${message}`);
}

function webgl2Available() {
  try {
    const probe = document.createElement('canvas');
    const gl = probe.getContext('webgl2', { failIfMajorPerformanceCaveat: false });
    return !!gl;
  } catch (_) {
    return false;
  }
}

function viewportSize() {
  const w = window.innerWidth || 1;
  const h = window.innerHeight || 1;
  return { w, h };
}

function isTypingTarget(target) {
  if (!target) return false;
  const tag = target.tagName;
  if (target.isContentEditable || tag === 'SELECT' || tag === 'TEXTAREA') return true;
  if (tag === 'INPUT') {
    return !['range', 'checkbox', 'radio', 'button'].includes(target.type);
  }
  return false;
}

async function boot() {
  const canvas = document.getElementById('gl-canvas');
  if (!canvas) {
    showError(
      'Renderer canvas missing',
      'Could not find #gl-canvas. Check index.html.',
      'Serve the project root with `python3 -m http.server 8080` and open http://localhost:8080.',
    );
    return;
  }

  if (!webgl2Available()) {
    showError(
      'WebGL2 unavailable',
      'Your browser or GPU could not create a WebGL2 context. This demo requires WebGL2 (TEXTURE_3D voxel grid + compute-style fragment passes).',
      'Try a recent Chrome, Edge, or Firefox with hardware acceleration enabled, and check chrome://gpu (or about:support). Very old drivers may need updating.',
    );
    return;
  }

  let world;
  let camera;
  let engine;
  let uiHandle;
  let sound;
  let fps;

  // Corridor FPS is the default mode on boot.
  let fpsMode = true;
  let audioUnlocked = false;
  let muted = false;
  let triggerDown = false;
  let lastMouseDX = 0;
  let lastMouseDY = 0;
  let wasGameOver = false;

  // Heap-allocated viewmodel state: engine.render() reads this object, so
  // reuse one instance and mutate fields instead of allocating per frame.
  const viewmodelState = {
    weaponId: null,
    walkBob: 0,
    moveSpeed: 0,
    flashIntensity: 0,
    flashColor: VIEWMODEL_FLASH_COLOR,
    ambientColor: VIEWMODEL_AMBIENT,
    mouseDX: 0,
    mouseDY: 0,
  };

  setLoading(5, 'Generating voxel world');
  await yieldFrame();

  try {
    world = new VoxelWorld();
    // Default boot builds the corridor; sandbox mode rebuilds the courtyard.
    if (world && typeof world.generateCorridorScene === 'function') {
      world.generateCorridorScene();
    } else if (world && typeof world.generateDefaultScene === 'function') {
      world.generateDefaultScene();
    }
  } catch (err) {
    showError(
      'Voxel world failed to initialise',
      String(err && err.message ? err.message : err),
      'Check src/world.js exports (GRID_SIZE, MATERIALS, VoxelWorld).',
    );
    return;
  }
  await yieldFrame();

  try {
    camera = new Camera();
  } catch (_) {
    try {
      camera = new Camera();
    } catch (err) {
      showError(
        'Camera failed to initialise',
        String(err && err.message ? err.message : err),
        'Check src/camera.js exports (Camera).',
      );
      return;
    }
  }

  // Defensive defaults if the camera constructor leaves state unset.
  try {
    if (camera && camera.position === undefined) camera.position = [32, 28, 52];
    if (camera && camera.yaw === undefined) camera.yaw = Math.PI * 0.75;
    if (camera && camera.pitch === undefined) camera.pitch = -0.2;
    if (camera && camera.moved === undefined) camera.moved = false;
  } catch (_) { /* ignore */ }
  try {
    if (camera && typeof camera.setAspect === 'function') {
      const { w, h } = viewportSize();
      camera.setAspect(w / h);
    }
  } catch (_) { /* non-fatal */ }

  try {
    engine = new PseudoPathTracerEngine(canvas, world, camera);
  } catch (_) {
    try {
      engine = new PseudoPathTracerEngine();
    } catch (err) {
      showError(
        'Renderer failed to initialise',
        String(err && err.message ? err.message : err),
        'Check src/engine.js exports (PseudoPathTracerEngine).',
      );
      return;
    }
  }

  try {
    if (engine && typeof engine.init === 'function') {
      await engine.init((pct, label) => setLoading(pct, label));
    }
    if (engine && typeof engine.setConfig === 'function') engine.setConfig({ ...DEFAULT_CONFIG });
    if (engine && typeof engine.resize === 'function') {
      const { w, h } = viewportSize();
      engine.resize(w, h);
    }
  } catch (err) {
    showError(
      'Renderer init failed',
      String(err && err.message ? err.message : err),
      'Ensure you are on a WebGL2-capable browser/GPU and serve the files over http(s), not file://.',
    );
    return;
  }

  // Audio + FPS controller. SoundEngine self-unlocks on the first gesture;
  // `unlockAudio` below is the explicit first-gesture path from main.
  try {
    sound = new SoundEngine();
  } catch (err) {
    console.warn('[pseudo-pt] sound engine failed:', err);
    sound = null;
  }
  try {
    fps = new FpsGame(world, camera, sound, { enabled: fpsMode });
  } catch (err) {
    console.warn('[pseudo-pt] fps controller failed:', err);
    fps = null;
  }

  function unlockAudio() {
    if (audioUnlocked) return;
    audioUnlocked = true;
    try {
      if (sound && typeof sound.unlock === 'function') {
        const pending = sound.unlock();
        if (pending && typeof pending.catch === 'function') pending.catch(() => {});
      }
      if (sound && typeof sound.preload === 'function') {
        const pending = sound.preload();
        if (pending && typeof pending.catch === 'function') pending.catch(() => {});
      }
    } catch (_) { /* audio is best-effort */ }
  }

  // Pass the live mode getter so ui.js guards read main's `fpsMode` directly.
  try {
    uiHandle = initUI(engine, world, camera, canvas, { isFpsMode: () => fpsMode });
  } catch (err) {
    showError(
      'UI failed to initialise',
      String(err && err.message ? err.message : err),
      'The renderer is ready but HUD wiring failed. See console for details.',
    );
    return;
  }

  const keys = uiHandle && uiHandle.keys instanceof Set ? uiHandle.keys : new Set();

  /* ------------------------------------------------------- texture toggle */
  // Engine has no public setter: `_texturePromise` resolves to the loaded
  // count after `_startTextureLoad` uploads all three corridor textures.
  // Enable uUseTextures as soon as they exist, and never force it on when
  // loads failed (neutral 1x1 fallbacks would wash out the courtyard).
  async function enableCorridorTexturesNow() {
    if (!engine) return;
    if (engine._texturePromise && typeof engine._texturePromise.then === 'function') {
      try {
        const loaded = await engine._texturePromise;
        // User may have toggled to sandbox while textures streamed in.
        engine._useTextures = fpsMode && loaded === 3;
      } catch (_) {
        engine._useTextures = false;
      }
      return;
    }
    // No in-flight load: init already kicked it off, so trust the count.
    if (fpsMode && engine._texturesLoaded === 3) engine._useTextures = true;
  }

  function setTexturesEnabled(enabled) {
    if (!engine) return;
    if (enabled) {
      void enableCorridorTexturesNow();
    } else {
      engine._useTextures = false;
      if (typeof engine.resetAccumulation === 'function') engine.resetAccumulation();
    }
  }

  /* ------------------------------------------------------------ FPS HUD */
  const hudEls = {
    root: document.getElementById('fps-hud'),
    wave: document.getElementById('hud-wave'),
    score: document.getElementById('hud-score'),
    targets: document.getElementById('hud-targets'),
    hpNum: document.getElementById('hud-hp-num'),
    hpFill: document.getElementById('hud-hp-fill'),
    weaponName: document.getElementById('hud-weapon-name'),
    ammo: document.getElementById('hud-ammo'),
    reserve: document.getElementById('hud-reserve'),
    reloadFill: document.getElementById('hud-reload-fill'),
    clickToPlay: document.getElementById('hud-click-to-play'),
    vignette: document.getElementById('damage-vignette'),
    crosshair: document.getElementById('crosshair'),
    gameOver: document.getElementById('game-over-overlay'),
    goWave: document.getElementById('go-wave'),
    goKills: document.getElementById('go-kills'),
    goScore: document.getElementById('go-score'),
    pills: Array.from(document.querySelectorAll('#hud-weapon-pills .wpill')),
  };

  function updateFpsHud(hud) {
    if (!hudEls.root || !hud) return;
    if (hudEls.wave) hudEls.wave.textContent = String(hud.wave);
    if (hudEls.score) hudEls.score.textContent = String(hud.score);
    if (hudEls.targets) hudEls.targets.textContent = String(hud.aliveTargets);
    if (hudEls.hpNum) {
      hudEls.hpNum.textContent = String(Math.ceil(hud.hp));
      hudEls.hpNum.classList.toggle('low', hud.hp < 35);
    }
    if (hudEls.hpFill) {
      const pct = Math.max(0, Math.min(100, (hud.hp / Math.max(1, hud.maxHp || 100)) * 100));
      hudEls.hpFill.style.width = `${pct}%`;
      hudEls.hpFill.classList.toggle('low', hud.hp < 35);
    }
    if (hudEls.weaponName) hudEls.weaponName.textContent = hud.weaponName || hud.weaponId || '';
    if (hudEls.ammo) {
      hudEls.ammo.textContent = hud.weaponId === 'knife' ? '--' : String(hud.ammo);
      hudEls.ammo.classList.toggle('low', hud.weaponId !== 'knife' && hud.ammo <= Math.max(2, Math.ceil((hud.maxAmmo || 30) * 0.2)));
    }
    if (hudEls.reserve) hudEls.reserve.textContent = String(hud.reserve);
    if (hudEls.reloadFill) {
      hudEls.reloadFill.style.width = hud.reloading ? `${Math.round(hud.reloadProgress * 100)}%` : '0%';
    }
    for (const pill of hudEls.pills) {
      const active = pill.dataset.weapon === hud.weaponId;
      pill.classList.toggle('active', active);
      pill.setAttribute('aria-pressed', active ? 'true' : 'false');
    }
    if (hudEls.vignette) hudEls.vignette.classList.toggle('on', hud.hp < 35 || !!hud.gameOver);
    if (hudEls.crosshair) {
      hudEls.crosshair.classList.toggle('hit', hud.hitmarker > 0 && !hud.hitmarkerKill);
      hudEls.crosshair.classList.toggle('kill', hud.hitmarker > 0 && !!hud.hitmarkerKill);
    }
    if (hudEls.gameOver) {
      if (hud.gameOver) {
        if (!wasGameOver) {
          if (hudEls.goWave) hudEls.goWave.textContent = String(hud.wave);
          if (hudEls.goKills) hudEls.goKills.textContent = String(hud.kills);
          if (hudEls.goScore) hudEls.goScore.textContent = String(hud.score);
          hudEls.gameOver.hidden = false;
          try { if (document.exitPointerLock) document.exitPointerLock(); } catch (_) { /* ignore */ }
        }
      } else {
        hudEls.gameOver.hidden = true;
      }
    }
    wasGameOver = !!hud.gameOver;
  }

  function syncClickToPlay() {
    if (!hudEls.clickToPlay) return;
    const locked = typeof document !== 'undefined' && document.pointerLockElement === canvas;
    hudEls.clickToPlay.hidden = !fpsMode || locked || wasGameOver;
  }

  /* ---------------------------------------------------------- mode switch */
  const modeBtnFps = document.getElementById('mode-btn-fps');
  const modeBtnSandbox = document.getElementById('mode-btn-sandbox');

  function syncModeButtons() {
    if (modeBtnFps) {
      modeBtnFps.classList.toggle('active', fpsMode);
      modeBtnFps.setAttribute('aria-pressed', fpsMode ? 'true' : 'false');
    }
    if (modeBtnSandbox) {
      modeBtnSandbox.classList.toggle('active', !fpsMode);
      modeBtnSandbox.setAttribute('aria-pressed', fpsMode ? 'false' : 'true');
    }
  }

  function setFpsMode(next) {
    fpsMode = !!next;
    if (uiHandle && typeof uiHandle.setFpsMode === 'function') uiHandle.setFpsMode(fpsMode);
    syncModeButtons();
    if (hudEls.root) hudEls.root.hidden = !fpsMode;
    if (hudEls.crosshair) {
      hudEls.crosshair.classList.remove('hit', 'kill');
      hudEls.crosshair.hidden = !fpsMode;
    }
    triggerDown = false;
    lastMouseDX = 0;
    lastMouseDY = 0;

    if (fpsMode) {
      // Corridor FPS: reset match rebuilds the corridor + waves + spawn.
      setTexturesEnabled(true);
      if (fps && typeof fps.setEnabled === 'function') fps.setEnabled(true);
      if (fps && typeof fps.resetMatch === 'function') {
        try { fps.resetMatch(); } catch (err) { console.warn('[pseudo-pt] resetMatch failed:', err); }
      }
      wasGameOver = false;
      if (hudEls.gameOver) hudEls.gameOver.hidden = true;
      if (engine) engine.viewmodelState = viewmodelState;
    } else {
      // Courtyard Sandbox: free-fly camera + voxel editing, no FPS systems.
      if (fps && typeof fps.setEnabled === 'function') fps.setEnabled(false);
      if (engine) {
        engine.viewmodelState = null;
        if (typeof engine.setMuzzleFlash === 'function') {
          engine.setMuzzleFlash(false, [0, 0, 0], 0, VIEWMODEL_FLASH_COLOR);
        }
      }
      setTexturesEnabled(false);
      if (world && typeof world.generateDefaultScene === 'function') {
        try { world.generateDefaultScene(); } catch (err) { console.warn('[pseudo-pt] generateDefaultScene failed:', err); }
      }
      try {
        if (camera && Array.isArray(camera.position)) {
          camera.position[0] = SANDBOX_CAMERA.position[0];
          camera.position[1] = SANDBOX_CAMERA.position[1];
          camera.position[2] = SANDBOX_CAMERA.position[2];
        }
        if (camera) {
          camera.yaw = SANDBOX_CAMERA.yaw;
          camera.pitch = SANDBOX_CAMERA.pitch;
          camera.moved = true;
        }
      } catch (_) { /* ignore */ }
      try {
        if (engine && typeof engine.syncWorldIfDirty === 'function') engine.syncWorldIfDirty();
        if (engine && typeof engine.invalidateCache === 'function') engine.invalidateCache();
      } catch (_) { /* ignore */ }
      if (hudEls.gameOver) hudEls.gameOver.hidden = true;
      wasGameOver = false;
      try { if (document.exitPointerLock) document.exitPointerLock(); } catch (_) { /* ignore */ }
    }
    syncClickToPlay();
    if (fpsMode && fps && typeof fps.getHudState === 'function') updateFpsHud(fps.getHudState());
  }

  if (modeBtnFps) modeBtnFps.addEventListener('click', () => setFpsMode(true));
  if (modeBtnSandbox) modeBtnSandbox.addEventListener('click', () => setFpsMode(false));

  const againBtn = document.getElementById('go-btn-again');
  if (againBtn) {
    againBtn.addEventListener('click', () => {
      unlockAudio();
      if (!fpsMode) setFpsMode(true);
      else if (fps && typeof fps.resetMatch === 'function') {
        try { fps.resetMatch(); } catch (err) { console.warn('[pseudo-pt] resetMatch failed:', err); }
        wasGameOver = false;
        if (hudEls.gameOver) hudEls.gameOver.hidden = true;
        if (engine) engine.viewmodelState = viewmodelState;
        if (fps && typeof fps.getHudState === 'function') updateFpsHud(fps.getHudState());
      }
    });
  }

  for (const pill of hudEls.pills) {
    pill.addEventListener('click', () => {
      unlockAudio();
      const id = pill.dataset.weapon;
      if (fpsMode && fps && id && typeof fps.selectWeapon === 'function') {
        try { fps.selectWeapon(id); } catch (_) { /* ignore */ }
      }
    });
  }

  /* ------------------------------------------------- pointer lock + fire */
  function requestPlayLock() {
    unlockAudio();
    try {
      if (canvas && typeof canvas.requestPointerLock === 'function'
        && document.pointerLockElement !== canvas) {
        const result = canvas.requestPointerLock();
        if (result && typeof result.catch === 'function') result.catch(() => {});
      }
    } catch (_) { /* drag fallback still works */ }
    syncClickToPlay();
  }

  if (hudEls.clickToPlay) {
    hudEls.clickToPlay.addEventListener('click', (event) => {
      event.preventDefault();
      requestPlayLock();
    });
  }

  canvas.addEventListener('pointerdown', (event) => {
    unlockAudio();
    if (!fpsMode) return;
    if (event.target !== canvas) return;
    if (event.button === 0) {
      // Click without pointer lock grabs the lock; fire needs the lock or
      // a drag-look already in progress (handled by ui.js drag fallback).
      if (document.pointerLockElement !== canvas) {
        requestPlayLock();
        // ui.js also drag-looks from this press, so hold-to-fire works.
        triggerDown = true;
      } else {
        triggerDown = true;
      }
    }
  });
  window.addEventListener('pointerup', (event) => {
    if (event.button === 0) triggerDown = false;
  });
  window.addEventListener('blur', () => { triggerDown = false; });
  document.addEventListener('pointerlockchange', () => {
    if (document.pointerLockElement !== canvas) triggerDown = false;
    syncClickToPlay();
  });
  // Capture mousemove deltas for viewmodel sway (pointer-lock path). Drag
  // fallback rotation already happens in ui.js; deltas still feed sway.
  let lastClientX = null;
  let lastClientY = null;
  document.addEventListener('mousemove', (event) => {
    if (!fpsMode) { lastClientX = null; lastClientY = null; return; }
    if (document.pointerLockElement === canvas) {
      lastMouseDX = event.movementX || 0;
      lastMouseDY = event.movementY || 0;
    } else if (lastClientX !== null && lastClientY !== null) {
      lastMouseDX = event.clientX - lastClientX;
      lastMouseDY = event.clientY - lastClientY;
    }
    lastClientX = event.clientX;
    lastClientY = event.clientY;
  });

  window.addEventListener('wheel', (event) => {
    if (!fpsMode || !fps || isTypingTarget(event.target)) return;
    if (event.target !== canvas && document.pointerLockElement !== canvas) return;
    if (typeof fps.nextWeapon !== 'function') return;
    const delta = event.deltaY;
    if (delta > 0) {
      try { fps.nextWeapon(); } catch (_) { /* ignore */ }
    } else if (delta < 0) {
      try {
        const idx = WEAPON_ORDER.indexOf(fps.activeWeaponId);
        const prev = WEAPON_ORDER[(idx + WEAPON_ORDER.length - 1) % WEAPON_ORDER.length];
        fps.selectWeapon(prev);
      } catch (_) { /* ignore */ }
    }
  }, { passive: true });

  // First-gesture audio unlock (SoundEngine also self-unlocks, belt+suspenders).
  for (const type of ['pointerdown', 'keydown', 'touchstart']) {
    window.addEventListener(type, unlockAudio, { passive: true });
  }

  /* ------------------------------------------------------------ hotkeys */
  // Sandbox R re-bake lives in main's keydown (ui.js guards its button path).
  // FPS mode: R reloads (FpsGame via keys), B re-bakes, M mutes.
  window.addEventListener('keydown', (event) => {
    if (isTypingTarget(event.target)) return;
    const code = event.code;

    if (!event.repeat) {
      if (code === 'KeyB' && fpsMode) {
        try { if (engine && typeof engine.invalidateCache === 'function') engine.invalidateCache(); } catch (_) { /* ignore */ }
        return;
      }
      if (code === 'KeyM' && fpsMode) {
        muted = !muted;
        try { if (sound && typeof sound.setMuted === 'function') sound.setMuted(muted); } catch (_) { /* ignore */ }
        return;
      }
      // ui.js owns C/H in sandbox mode; main owns them in FPS mode.
      // Gating both sides prevents a double toggle.
      if (code === 'KeyC' && fpsMode) {
        if (uiHandle && typeof uiHandle.togglePanel === 'function') uiHandle.togglePanel();
        return;
      }
      if (code === 'KeyH' && fpsMode) {
        if (uiHandle && typeof uiHandle.toggleHud === 'function') uiHandle.toggleHud();
        return;
      }
    }
    if (code === 'KeyR' && !event.repeat && !fpsMode) {
      try { if (engine && typeof engine.invalidateCache === 'function') engine.invalidateCache(); } catch (_) { /* ignore */ }
    }
  });

  function onResize() {
    const { w, h } = viewportSize();
    try {
      if (camera && typeof camera.setAspect === 'function') camera.setAspect(w / h);
    } catch (_) { /* ignore */ }
    try {
      if (engine && typeof engine.resize === 'function') engine.resize(w, h);
    } catch (err) {
      console.warn('[pseudo-pt] resize failed:', err);
    }
    syncClickToPlay();
  }

  window.addEventListener('resize', onResize);
  onResize();

  // Boot into Corridor FPS: corridor already generated above; resetMatch
  // finalizes spawn/waves/ammo, textures enable once uploads land, and the
  // top-right controls panel starts collapsed.
  if (fps && typeof fps.setEnabled === 'function') fps.setEnabled(fpsMode);
  if (fps && typeof fps.resetMatch === 'function') {
    try { fps.resetMatch(); } catch (err) { console.warn('[pseudo-pt] boot resetMatch failed:', err); }
  }
  setTexturesEnabled(true);
  if (engine) engine.viewmodelState = viewmodelState;
  if (uiHandle && typeof uiHandle.setFpsMode === 'function') uiHandle.setFpsMode(fpsMode);
  if (uiHandle && typeof uiHandle.setPanelCollapsed === 'function') {
    try { uiHandle.setPanelCollapsed(true); } catch (_) { /* ignore */ }
  }
  syncModeButtons();
  if (hudEls.root) hudEls.root.hidden = !fpsMode;
  if (hudEls.crosshair) hudEls.crosshair.hidden = !fpsMode;
  if (fps && typeof fps.getHudState === 'function') updateFpsHud(fps.getHudState());
  syncClickToPlay();

  // RAF loop. FPS mode: fps.step owns movement/collision/shooting/bots and
  // writes camera position/yaw/pitch; the fly-camera update is skipped so
  // WASD/Space/Shift/Ctrl mean FPS semantics (sprint/jump/crouch). Sandbox:
  // camera.update(dt, keys) exactly once, as before.
  let lastTime = performance.now();
  let stopped = false;

  // Warm the canvas with a real frame before dismissing the loading overlay
  // so the first thing the user sees is a lit scene, not a black flash.
  try {
    setLoading(98, 'Rendering first frame');
    if (engine && typeof engine.render === 'function') engine.render(performance.now() / 1000);
  } catch (err) {
    console.warn('[pseudo-pt] first frame failed:', err);
  }
  await yieldFrame();
  setLoading(100, 'Ready');
  hideLoading(false);

  function frame(now) {
    if (stopped) return;
    requestAnimationFrame(frame);

    const dt = Math.min((now - lastTime) / 1000, 0.05);
    lastTime = now;

    try {
      if (fpsMode) {
        if (fps) {
          fps.step(dt, { keys, fire: triggerDown });
          const hud = typeof fps.getHudState === 'function' ? fps.getHudState() : null;
          const flash = fps.muzzleFlash;

          if (engine && typeof engine.setMuzzleFlash === 'function') {
            const active = !!(flash && flash.active && flash.intensity > 0.001);
            const pos = flash && flash.position ? flash.position
              : (hud && hud.flashPos ? hud.flashPos : [0, 0, 0]);
            const intensity = active
              ? (flash ? flash.intensity : hud.flashIntensity)
              : 0;
            engine.setMuzzleFlash(active, pos, intensity, flash ? flash.color : VIEWMODEL_FLASH_COLOR);
          }

          viewmodelState.weaponId = fps.activeWeaponId || (hud ? hud.weaponId : null);
          viewmodelState.walkBob = hud ? hud.walkBob : fps.walkBob || 0;
          viewmodelState.moveSpeed = hud ? hud.moveSpeed : fps.moveSpeed || 0;
          viewmodelState.flashIntensity = flash ? flash.intensity || 0 : 0;
          viewmodelState.flashColor = flash && flash.color ? flash.color : VIEWMODEL_FLASH_COLOR;
          viewmodelState.ambientColor = VIEWMODEL_AMBIENT;
          viewmodelState.mouseDX = lastMouseDX;
          viewmodelState.mouseDY = lastMouseDY;
          if (engine) engine.viewmodelState = viewmodelState;

          if (engine && typeof engine.syncWorldIfDirty === 'function') engine.syncWorldIfDirty();
          if (hud) updateFpsHud(hud);
          if (fps.gameOver && document.pointerLockElement === canvas) {
            try { if (document.exitPointerLock) document.exitPointerLock(); } catch (_) { /* ignore */ }
          }
        } else if (camera && typeof camera.update === 'function') {
          camera.update(dt, keys);
        }
      } else if (camera && typeof camera.update === 'function') {
        camera.update(dt, keys);
      }

      lastMouseDX = 0;
      lastMouseDY = 0;

      if (engine && typeof engine.render === 'function') {
        engine.render(now / 1000);
      }
    } catch (err) {
      console.error('[pseudo-pt] frame error:', err);
      // Keep the loop alive for transient errors; fatal init errors are
      // already surfaced above.
    }
  }

  requestAnimationFrame(frame);
}

void boot();
