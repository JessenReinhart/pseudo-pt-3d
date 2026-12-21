import { MATERIALS, GRID_SIZE } from './world.js';

/**
 * Browser HUD + input wiring for the Pseudo Path Tracing demo.
 *
 * Contract (shared with sibling modules):
 *   - world:   { get(x,y,z), set(x,y,z,matId), generateDefaultScene(),
 *                raycast(origin, dir, maxDist) }
 *   - camera:  { position, yaw, pitch, moved, getForward(), setAspect(a),
 *                update(dt, keys), rotate(dx, dy), updateMatrices() }
 *   - engine:  { init(), setConfig(partial), resize(w, h),
 *                syncWorldIfDirty(), resetAccumulation(), render(timeSec) }
 *
 * `initUI(engine, world, camera, canvas)` wires every HUD control to
 * `engine.setConfig(...)` / `engine.resetAccumulation()`, owns WASD +
 * Space/Shift key state (exposed as `keys` so the main RAF loop can call
 * `camera.update(dt, keys)` exactly once per frame), handles drag-look
 * and pointer-lock look, breaks/places voxels via `world.raycast`, and
 * refreshes telemetry DOM at ~6 Hz so DOM never bottlenecks FPS.
 */

const FALLBACK_GRID_SIZE = 64;
const EDIT_DISTANCE = 60;
const DRAG_THRESHOLD_PX = 6;
const TELEMETRY_INTERVAL_MS = 167; // ~6 Hz

const FALLBACK_MATERIALS = [
  { id: 1, name: 'Grass', color: '#5cab43' },
  { id: 2, name: 'Dirt', color: '#7a5230' },
  { id: 3, name: 'Stone', color: '#8a8f98' },
  { id: 4, name: 'Wood', color: '#a67c52' },
  { id: 5, name: 'Leaves', color: '#3e7a2e' },
  { id: 6, name: 'Sand', color: '#d9c27a' },
  { id: 7, name: 'Glass', color: '#aee8ff' },
  { id: 8, name: 'Brick', color: '#b5462f' },
];

function el(id) {
  return typeof document !== 'undefined' ? document.getElementById(id) : null;
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function toRad(deg) {
  return (deg * Math.PI) / 180;
}

function gridSize() {
  return typeof GRID_SIZE === 'number' && Number.isFinite(GRID_SIZE) && GRID_SIZE > 0
    ? GRID_SIZE
    : FALLBACK_GRID_SIZE;
}

/** Convert one sibling `MATERIALS` entry into a stable {id,name,css} shape. */
function cssFromMaterialEntry(entry) {
  if (!entry) return '#888888';
  if (typeof entry === 'string') {
    if (entry.startsWith('#')) return entry;
    if (entry.startsWith('rgb')) return entry;
    return '#888888';
  }
  if (Array.isArray(entry.color) && entry.color.length >= 3) {
    const [r, g, b] = entry.color;
    const hex = (v) =>
      clamp(Math.round(Number(v) * 255), 0, 255).toString(16).padStart(2, '0');
    // If values already look like 0..255 integers, don't scale them up.
    const isByte = entry.color.every((v) => Number(v) > 1);
    if (isByte) {
      const bhex = (v) => clamp(Math.round(Number(v)), 0, 255).toString(16).padStart(2, '0');
      return `#${bhex(r)}${bhex(g)}${bhex(b)}`;
    }
    return `#${hex(r)}${hex(g)}${hex(b)}`;
  }
  if (typeof entry.color === 'string' && entry.color.startsWith('#')) return entry.color;
  if (typeof entry.hex === 'string') return entry.hex;
  if (typeof entry.css === 'string') return entry.css;
  if (Array.isArray(entry.albedo) && entry.albedo.length >= 3) {
    const [r, g, b] = entry.albedo;
    const hex = (v) => clamp(Math.round(Number(v) * 255), 0, 255).toString(16).padStart(2, '0');
    return `#${hex(r)}${hex(g)}${hex(b)}`;
  }
  if (Array.isArray(entry.rgb) && entry.rgb.length >= 3) {
    const [r, g, b] = entry.rgb;
    const bhex = (v) => clamp(Math.round(Number(v)), 0, 255).toString(16).padStart(2, '0');
    return `#${bhex(r)}${bhex(g)}${bhex(b)}`;
  }
  return '#888888';
}

function nameFromMaterialEntry(entry, fallback) {
  if (!entry) return fallback;
  if (typeof entry.name === 'string') return entry.name;
  if (typeof entry.label === 'string') return entry.label;
  return fallback;
}

/**
 * Derive 8 hotbar materials (ids 1..8) from `MATERIALS`, tolerating the
 * array-of-objects, map-like, and numeric-keyed-object shapes siblings
 * might use. Falls back to a fixed palette if the export is unusable.
 */
function getMaterialList() {
  try {
    if (Array.isArray(MATERIALS) && MATERIALS.length >= 1) {
      const list = [];
      for (let i = 0; i < 8; i += 1) {
        const entry = MATERIALS.length >= 9 ? MATERIALS[i + 1] : MATERIALS[i];
        const fb = FALLBACK_MATERIALS[i];
        if (entry !== undefined && entry !== null) {
          list.push({
            id: i + 1,
            name: nameFromMaterialEntry(entry, fb.name),
            color: cssFromMaterialEntry(entry),
          });
        } else {
          list.push({ ...fb });
        }
      }
      return list;
    }
    if (MATERIALS && typeof MATERIALS === 'object') {
      const entries = Object.entries(MATERIALS)
        .map(([key, value]) => {
          const numId = Number(key);
          const id = Number.isFinite(numId) && numId >= 0 && numId <= 64
            ? numId
            : null;
          const name = typeof key === 'string' && key.trim() !== '' ? key : 'Voxel';
          const color = typeof value === 'string'
            ? cssFromMaterialEntry(value)
            : cssFromMaterialEntry(value);
          if (id === 0) return null; // Air occupies id 0, never placeable.
          if (id !== null && id >= 1 && id <= 8) {
            return { id, name: nameFromMaterialEntry(value, name), color };
          }
          return { id: null, name: nameFromMaterialEntry(value, name), color };
        })
        .filter(Boolean);
      const byId = new Map();
      for (const item of entries) {
        if (item.id !== null && !byId.has(item.id)) byId.set(item.id, item);
      }
      if (byId.size >= 1) {
        const list = [];
        let overflow = 0;
        for (let i = 1; i <= 8; i += 1) {
          if (byId.has(i)) list.push(byId.get(i));
          else {
            const unnamed = entries.filter((e) => e.id === null);
            if (unnamed[overflow]) {
              list.push({ id: i, name: unnamed[overflow].name, color: unnamed[overflow].color });
              overflow += 1;
            } else {
              list.push({ ...FALLBACK_MATERIALS[i - 1] });
            }
          }
        }
        return list;
      }
      if (entries.length >= 1) {
        const list = [];
        for (let i = 0; i < 8; i += 1) {
          const item = entries[i];
          if (item) list.push({ id: i + 1, name: item.name, color: item.color });
          else list.push({ ...FALLBACK_MATERIALS[i] });
        }
        return list;
      }
    }
  } catch (_) {
    // Fall through to fallback palette.
  }
  return FALLBACK_MATERIALS.map((m) => ({ ...m }));
}

/**
 * Normalize the many shapes a `world.raycast(...)` implementation might
 * return into `{ voxel: [x,y,z], normal: [nx,ny,nz], materialId }`.
 * Returns null for a miss.
 */
function normalizeHit(hit) {
  if (!hit) return null;
  if (hit.hit === false) return null;
  if (typeof hit.hit === 'boolean' || hit.voxel !== undefined || hit.x !== undefined
    || ArrayBuffer.isView(hit)) {
    const rawVoxel = hit.voxel ?? hit.position ?? hit.pos ?? null;
    let voxel = null;
    if (Array.isArray(rawVoxel) && rawVoxel.length >= 3) {
      voxel = [Math.floor(rawVoxel[0]), Math.floor(rawVoxel[1]), Math.floor(rawVoxel[2])];
    } else if (rawVoxel && typeof rawVoxel === 'object') {
      voxel = [
        Math.floor(rawVoxel.x ?? rawVoxel[0] ?? 0),
        Math.floor(rawVoxel.y ?? rawVoxel[1] ?? 0),
        Math.floor(rawVoxel.z ?? rawVoxel[2] ?? 0),
      ];
    } else if (typeof rawVoxel === 'number') {
      voxel = [Math.floor(hit.x ?? 0), Math.floor(hit.y ?? 0), Math.floor(hit.z ?? 0)];
    } else if (hit.x !== undefined && hit.y !== undefined && hit.z !== undefined) {
      voxel = [Math.floor(hit.x), Math.floor(hit.y), Math.floor(hit.z)];
    } else if (ArrayBuffer.isView(hit) && hit.length >= 3) {
      voxel = [Math.floor(Number(hit[0])), Math.floor(Number(hit[1])), Math.floor(Number(hit[2]))];
    } else if (Array.isArray(hit) && hit.length >= 3) {
      voxel = [Math.floor(hit[0]), Math.floor(hit[1]), Math.floor(hit[2])];
    }
    if (!voxel) return null;
    const rawNormal = hit.normal ?? hit.faceNormal ?? hit.n ?? [0, 1, 0];
    let normal = [0, 1, 0];
    if (Array.isArray(rawNormal) && rawNormal.length >= 3) {
      normal = [Math.trunc(rawNormal[0]), Math.trunc(rawNormal[1]), Math.trunc(rawNormal[2])];
    } else if (rawNormal && typeof rawNormal === 'object') {
      normal = [
        Math.trunc(rawNormal.x ?? rawNormal[0] ?? 0),
        Math.trunc(rawNormal.y ?? rawNormal[1] ?? 0),
        Math.trunc(rawNormal.z ?? rawNormal[2] ?? 0),
      ];
    }
    const materialId = hit.materialId ?? hit.material ?? hit.mat ?? hit.id ?? null;
    return { voxel, normal, materialId };
  }
  if ((Array.isArray(hit) || ArrayBuffer.isView(hit)) && hit.length >= 3
    && typeof hit[0] === 'number') {
    return {
      voxel: [Math.floor(hit[0]), Math.floor(hit[1]), Math.floor(hit[2])],
      normal: [0, 1, 0],
      materialId: null,
    };
  }
  return null;
}

function firstFiniteNumber(...values) {
  for (const v of values) {
    if (typeof v === 'number' && Number.isFinite(v)) return v;
  }
  return null;
}

export function initUI(engine, world, camera, canvas, hooks = {}) {
  const keys = new Set();

  // Hybrid-mode guard: main.js owns the Corridor FPS / Courtyard Sandbox
  // toggle and reports the live mode through hooks.isFpsMode(). Sandbox
  // edit controls (break/place, material hotbar, R re-bake) must stay inert
  // in FPS mode, where LMB fires, 1-5 switch weapons, and R reloads.
  // `fpsModeState` is the fallback when no hook is supplied (or before main
  // syncs it via setFpsMode), defaulting to FPS to match main.js boot.
  let fpsModeState = true;

  function isFpsMode() {
    try {
      if (hooks && typeof hooks.isFpsMode === 'function') return !!hooks.isFpsMode();
    } catch (_) { /* fall back to internal state */ }
    return fpsModeState;
  }

  // Hint line + voxel hotbar chrome for the active mode. FPS hides the
  // material hotbar and sandbox edit hints; sandbox hides the FPS hints.
  function syncModeChrome() {
    const fps = isFpsMode();
    const setHidden = (id, hidden) => {
      const node = el(id);
      if (node) node.hidden = hidden;
    };
    setHidden('hint-fly', fps);
    setHidden('hint-fps', !fps);
    setHidden('hint-edit', fps);
    setHidden('hint-place', fps);
    setHidden('hint-material', fps);
    setHidden('hint-rebake', fps);
    setHidden('hint-rebake-fps', !fps);
    setHidden('hotbar', fps);
  }

  function setFpsMode(next) {
    fpsModeState = !!next;
    syncModeChrome();
  }
  let selectedMaterial = 1;
  let disposed = false;

  /* ------------------------------------------------ engine helpers */
  function setConfigSafe(partial) {
    try {
      if (engine && typeof engine.setConfig === 'function') {
        engine.setConfig(partial);
        return;
      }
      if (engine && engine.config && typeof engine.config === 'object') {
        Object.assign(engine.config, partial);
      }
    } catch (err) {
      console.warn('[pseudo-pt] setConfig failed:', err);
    }
  }

  // Coalesce render-scale resizes to at most one per animation frame so
  // dragging the slider never rebuilds FBOs several times per frame.
  let resizeRaf = 0;
  function scheduleResize() {
    if (resizeRaf || typeof requestAnimationFrame !== 'function') return;
    resizeRaf = requestAnimationFrame(() => {
      resizeRaf = 0;
      try {
        if (engine && typeof engine.resize === 'function') {
          engine.resize(window.innerWidth, window.innerHeight);
        }
      } catch (err) {
        console.warn('[pseudo-pt] resize failed:', err);
      }
    });
  }

  function resetAccumulationSafe() {
    try {
      if (engine && typeof engine.resetAccumulation === 'function') {
        engine.resetAccumulation();
      }
    } catch (err) {
      console.warn('[pseudo-pt] resetAccumulation failed:', err);
    }
  }

  // Sun angle edits invalidate the engine's radiance cache inside
  // setConfig(), which wipes the cache textures. Coalesce drag input to at
  // most one update per ~150 ms so the sun tracks the handle smoothly
  // without stalling the cache on every input event; a trailing flush
  // applies the final value once the drag settles.
  const SUN_UPDATE_DEBOUNCE_MS = 150;
  let sunUpdateTimer = 0;
  let pendingSunConfig = null;

  function applyPendingSunConfig() {
    const partial = pendingSunConfig;
    pendingSunConfig = null;
    if (!partial || disposed) return;
    setConfigSafe(partial);
    resetAccumulationSafe();
  }

  function onSunSettle() {
    sunUpdateTimer = 0;
    if (disposed || !pendingSunConfig) return;
    applyPendingSunConfig();
    // Keep the window open in case the drag is still in progress.
    sunUpdateTimer = setTimeout(onSunSettle, SUN_UPDATE_DEBOUNCE_MS);
  }

  function queueSunConfig(partial) {
    pendingSunConfig = pendingSunConfig ? { ...pendingSunConfig, ...partial } : { ...partial };
    if (sunUpdateTimer) return; // Inside the debounce window: coalesce.
    applyPendingSunConfig();
    sunUpdateTimer = setTimeout(onSunSettle, SUN_UPDATE_DEBOUNCE_MS);
  }

  function syncWorldSafe() {
    try {
      if (engine && typeof engine.syncWorldIfDirty === 'function') {
        engine.syncWorldIfDirty();
      }
    } catch (err) {
      console.warn('[pseudo-pt] syncWorldIfDirty failed:', err);
    }
  }

  /* ------------------------------------------------ voxel editing */
  function castFromCamera() {
    try {
      if (!world || typeof world.raycast !== 'function') return null;
      if (!camera || typeof camera.getForward !== 'function') return null;
      const origin = camera.position;
      // Copy out of the camera's scratch vector: world.raycast may hold it.
      const fwd = camera.getForward();
      if (!origin || !fwd) return null;
      const dir = [fwd[0], fwd[1], fwd[2]];
      return normalizeHit(world.raycast(origin, dir, EDIT_DISTANCE));
    } catch (err) {
      console.warn('[pseudo-pt] raycast failed:', err);
      return null;
    }
  }

  function breakTargetVoxel() {
    if (isFpsMode()) return false; // LMB fires in FPS mode; never edits.
    const hit = castFromCamera();
    if (!hit) return false;
    try {
      world.set(hit.voxel[0], hit.voxel[1], hit.voxel[2], 0);
      syncWorldSafe();
      resetAccumulationSafe();
      return true;
    } catch (err) {
      console.warn('[pseudo-pt] world.set failed:', err);
      return false;
    }
  }

  function placeSelectedVoxel() {
    if (isFpsMode()) return false; // RMB is unused for edits in FPS mode.
    const hit = castFromCamera();
    if (!hit) return false;
    const size = gridSize();
    const target = [
      hit.voxel[0] + hit.normal[0],
      hit.voxel[1] + hit.normal[1],
      hit.voxel[2] + hit.normal[2],
    ];
    for (let axis = 0; axis < 3; axis += 1) {
      if (target[axis] < 0 || target[axis] >= size) return false;
    }
    try {
      world.set(target[0], target[1], target[2], selectedMaterial);
      syncWorldSafe();
      resetAccumulationSafe();
      return true;
    } catch (err) {
      console.warn('[pseudo-pt] world.set failed:', err);
      return false;
    }
  }

  function resetScene() {
    if (isFpsMode()) return; // Sandbox-only: would wipe the corridor scene.
    try {
      if (world && typeof world.generateDefaultScene === 'function') {
        world.generateDefaultScene();
      }
    } catch (err) {
      console.warn('[pseudo-pt] generateDefaultScene failed:', err);
    }
    syncWorldSafe();
    resetAccumulationSafe();
  }

  function rebakeCache() {
    if (isFpsMode()) return; // FPS re-bake is B, wired in main.js.
    if (engine && typeof engine.invalidateCache === 'function') engine.invalidateCache();
  }

  /* ------------------------------------------------ hotbar */
  const hotbarEl = el('hotbar');
  const materials = getMaterialList();
  const slotButtons = [];

  function setSelectedMaterial(id) {
    selectedMaterial = clamp(Math.trunc(id), 1, 8);
    for (const [index, button] of slotButtons.entries()) {
      const active = materials[index] && materials[index].id === selectedMaterial;
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', active ? 'true' : 'false');
    }
  }

  function buildHotbar() {
    if (!hotbarEl) return;
    hotbarEl.textContent = '';
    slotButtons.length = 0;
    for (const [index, material] of materials.entries()) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'slot';
      button.dataset.materialId = String(material.id);
      button.title = `${material.id}: ${material.name}`;
      button.setAttribute('aria-pressed', 'false');
      button.setAttribute('aria-label', `Select material ${material.id}, ${material.name}`);
      const key = document.createElement('span');
      key.className = 'key';
      key.textContent = String(index + 1);
      key.setAttribute('aria-hidden', 'true');
      const swatch = document.createElement('span');
      swatch.className = 'swatch';
      swatch.style.background = material.color;
      const label = document.createElement('span');
      label.className = 'name';
      label.textContent = material.name;
      button.append(key, swatch, label);
      button.addEventListener('click', () => {
        if (isFpsMode()) return; // Hotbar is hidden in FPS; clicks stay inert.
        setSelectedMaterial(material.id);
      });
      hotbarEl.appendChild(button);
      slotButtons.push(button);
    }
    setSelectedMaterial(selectedMaterial);
  }

  buildHotbar();

  /* ------------------------------------------------ panel collapse */
  const panel = el('control-panel');
  const panelToggle = el('panel-toggle');

  function setPanelCollapsed(collapsed) {
    if (panel) panel.classList.toggle('collapsed', collapsed);
    if (panelToggle) panelToggle.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
  }

  function togglePanel() {
    const collapsed = panel ? panel.classList.contains('collapsed') : false;
    setPanelCollapsed(!collapsed);
  }

  if (panelToggle) panelToggle.addEventListener('click', togglePanel);

  /* ------------------------------------------------ HUD visibility */
  const hudRoot = el('hud');

  function toggleHud() {
    if (hudRoot) hudRoot.classList.toggle('hud-hidden');
  }

  /* ------------------------------------------------ control wiring */
  function bindRange(inputId, outputId, format, onChange) {
    const input = el(inputId);
    const output = el(outputId);
    function render() {
      if (!input) return;
      const value = Number(input.value);
      if (output) output.textContent = format(value);
      onChange(value);
    }
    if (input) {
      input.addEventListener('input', render);
      input.addEventListener('change', renderBackfill);
    }
    function renderBackfill() {
      if (input && output) output.textContent = format(Number(input.value));
    }
    return { input, output, refresh: renderBackfill };
  }

  function bindToggle(inputId, onChange) {
    const input = el(inputId);
    if (input) input.addEventListener('change', () => onChange(!!input.checked));
    return input;
  }

  // Render Scale: "Old GPU Turbo Mode" 0.35x..1.0x, default 0.75x.
  bindRange('ctrl-render-scale', 'val-render-scale', (v) => `${v.toFixed(2)}×`, (v) => {
    setConfigSafe({ renderScale: v });
    scheduleResize();
    resetAccumulationSafe();
  });

  // GI Bounces 1..3, default 2.
  bindRange('ctrl-gi-bounces', 'val-gi-bounces', (v) => String(Math.trunc(v)), (v) => {
    setConfigSafe({ giBounces: Math.trunc(v) });
    resetAccumulationSafe();
  });

  // À-Trous Denoise Passes 0..3, default 2.
  bindRange('ctrl-denoise-passes', 'val-denoise-passes', (v) => String(Math.trunc(v)), (v) => {
    setConfigSafe({ denoisePasses: Math.trunc(v) });
    resetAccumulationSafe();
  });

  bindToggle('ctrl-temporal', (checked) => {
    setConfigSafe({ temporalReprojection: checked, useTemporalReprojection: checked });
    resetAccumulationSafe();
  });

  bindToggle('ctrl-dynamic-light', (checked) => {
    setConfigSafe({ dynamicOrbitingLight: checked, useDynamicLight: checked });
    resetAccumulationSafe();
  });

  bindToggle('ctrl-world-cache', (checked) => {
    setConfigSafe({ useWorldCache: checked });
    resetAccumulationSafe();
  });
  bindRange('ctrl-cache-strength', 'val-cache-strength', (v) => v.toFixed(2), (v) => {
    setConfigSafe({ worldCacheStrength: v });
    resetAccumulationSafe();
  });
  bindRange('ctrl-cache-samples', 'val-cache-samples', (v) => String(Math.trunc(v)), (v) => {
    setConfigSafe({ maxCacheSamples: Math.trunc(v) });
    resetAccumulationSafe();
  });
  const rebakeButton = el('btn-rebake-cache');
  if (rebakeButton) rebakeButton.addEventListener('click', rebakeCache);

  // Sun angles: pass both radian and degree aliases so the engine can
  // consume whichever convention it implements.
  bindRange('ctrl-sun-elevation', 'val-sun-elevation', (v) => `${Math.trunc(v)}°`, (v) => {
    queueSunConfig({ sunElevation: toRad(v), sunElevationRad: toRad(v), sunElevationDeg: v });
  });

  bindRange('ctrl-sun-azimuth', 'val-sun-azimuth', (v) => `${Math.trunc(v)}°`, (v) => {
    queueSunConfig({ sunAzimuth: toRad(v), sunAzimuthRad: toRad(v), sunAzimuthDeg: v });
  });

  bindRange('ctrl-exposure', 'val-exposure', (v) => v.toFixed(2), (v) => {
    setConfigSafe({ exposure: v });
  });

  const debugViewInput = el('ctrl-debug-view');
  const splitRow = el('row-split');
  function syncDebugView() {
    const mode = debugViewInput ? Number(debugViewInput.value) : 0;
    if (splitRow) splitRow.classList.toggle('is-hidden', mode !== 6);
    setConfigSafe({ debugView: mode });
    resetAccumulationSafe();
  }
  if (debugViewInput) debugViewInput.addEventListener('change', syncDebugView);

  bindRange('ctrl-split', 'val-split', (v) => `${Math.round(v * 100)}%`, (v) => {
    setConfigSafe({ splitPosition: v, split: v });
  });

  const resetButton = el('btn-reset-scene');
  if (resetButton) resetButton.addEventListener('click', resetScene);

  // Push current DOM defaults into the engine once, so sliders, panel
  // labels, and engine state agree even before the first user input.
  (function applyInitialDefaults() {
    const getNum = (id, fallback) => {
      const node = el(id);
      const v = node ? Number(node.value) : NaN;
      return Number.isFinite(v) ? v : fallback;
    };
    const temporal = el('ctrl-temporal');
    const dynamicLight = el('ctrl-dynamic-light');
    const worldCache = el('ctrl-world-cache');
    const sunEl = getNum('ctrl-sun-elevation', 45);
    const sunAz = getNum('ctrl-sun-azimuth', 35);
    setConfigSafe({
      renderScale: getNum('ctrl-render-scale', 0.75),
      giBounces: Math.trunc(getNum('ctrl-gi-bounces', 2)),
      denoisePasses: Math.trunc(getNum('ctrl-denoise-passes', 2)),
      temporalReprojection: temporal ? !!temporal.checked : true,
      useTemporalReprojection: temporal ? !!temporal.checked : true,
      dynamicOrbitingLight: dynamicLight ? !!dynamicLight.checked : true,
      useDynamicLight: dynamicLight ? !!dynamicLight.checked : true,
      useWorldCache: worldCache ? !!worldCache.checked : true,
      worldCacheStrength: getNum('ctrl-cache-strength', 1),
      maxCacheSamples: Math.trunc(getNum('ctrl-cache-samples', 48)),
      sunElevation: toRad(sunEl),
      sunElevationRad: toRad(sunEl),
      sunElevationDeg: sunEl,
      sunAzimuth: toRad(sunAz),
      sunAzimuthRad: toRad(sunAz),
      sunAzimuthDeg: sunAz,
      exposure: getNum('ctrl-exposure', 1),
      debugView: debugViewInput ? Number(debugViewInput.value) : 0,
      splitPosition: getNum('ctrl-split', 0.5),
      split: getNum('ctrl-split', 0.5),
    });
    syncDebugView();
  })();

  /* ------------------------------------------------ pointer look + edit */
  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  let downX = 0;
  let downY = 0;
  let accumulatedDrag = 0;
  let pendingEditTimer = 0;
  let pendingEdit = null;

  // A single click edits a voxel, but a double-click toggles pointer lock.
  // Defer the click edit briefly so the second click can cancel it.
  function scheduleEdit(action) {
    cancelPendingEdit();
    pendingEdit = action;
    pendingEditTimer = setTimeout(() => {
      pendingEditTimer = 0;
      const run = pendingEdit;
      pendingEdit = null;
      if (run && !isFpsMode()) run();
    }, 190);
  }

  function cancelPendingEdit() {
    if (pendingEditTimer) {
      clearTimeout(pendingEditTimer);
      pendingEditTimer = 0;
    }
    pendingEdit = null;
  }
  const crosshair = el('crosshair');

  function isPointerLocked() {
    return typeof document !== 'undefined' && document.pointerLockElement === canvas;
  }

  function togglePointerLock() {
    try {
      if (isPointerLocked()) {
        if (typeof document.exitPointerLock === 'function') document.exitPointerLock();
      } else if (canvas && typeof canvas.requestPointerLock === 'function') {
        const result = canvas.requestPointerLock();
        if (result && typeof result.catch === 'function') result.catch(() => {});
      }
    } catch (_) {
      // Pointer lock is best-effort; drag-look always works as fallback.
    }
  }

  function syncLockChrome() {
    const locked = isPointerLocked();
    if (canvas) canvas.classList.toggle('pointer-locked', locked);
    if (crosshair) crosshair.classList.toggle('locked', locked);
  }

  function onPointerDown(event) {
    if (event.target !== canvas) return;
    try {
      if (typeof canvas.focus === 'function') canvas.focus({ preventScroll: true });
    } catch (_) {
      try { canvas.focus(); } catch (_) { /* ignore */ }
    }
    downX = event.clientX;
    downY = event.clientY;
    lastX = event.clientX;
    lastY = event.clientY;
    accumulatedDrag = 0;
    dragging = true;
    if (isPointerLocked()) {
      if (!isFpsMode()) {
        if (event.button === 0) breakTargetVoxel();
        else if (event.button === 2) placeSelectedVoxel();
      }
      dragging = false;
      return;
    }
    if (pendingEditTimer) {
      // Second click of a double-click: let dblclick handle pointer lock.
      cancelPendingEdit();
    }
    if (event.button !== 0 && event.button !== 2) return;
    try {
      if (canvas && typeof canvas.setPointerCapture === 'function'
        && typeof event.pointerId === 'number') {
        canvas.setPointerCapture(event.pointerId);
      }
    } catch (_) { /* ignore */ }
  }

  function onPointerMove(event) {
    if (isPointerLocked()) return; // Handled by global mousemove below.
    if (!dragging) return;
    const dx = event.clientX - lastX;
    const dy = event.clientY - lastY;
    lastX = event.clientX;
    lastY = event.clientY;
    accumulatedDrag += Math.hypot(dx, dy);
    try {
      if (camera && typeof camera.rotate === 'function') camera.rotate(dx, dy);
    } catch (_) { /* ignore */ }
  }

  function onPointerUp(event) {
    const wasDrag = accumulatedDrag > DRAG_THRESHOLD_PX
      || Math.hypot(event.clientX - downX, event.clientY - downY) > DRAG_THRESHOLD_PX;
    if (!isPointerLocked() && !isFpsMode() && !wasDrag && event.target === canvas) {
      if (event.button === 0) scheduleEdit(breakTargetVoxel);
      else if (event.button === 2) scheduleEdit(placeSelectedVoxel);
    }
    dragging = false;
  }

  function onPointerCancel() {
    dragging = false;
    accumulatedDrag = 0;
  }

  function onLockedMouseMove(event) {
    if (!isPointerLocked() || !camera || typeof camera.rotate !== 'function') return;
    const dx = event.movementX || 0;
    const dy = event.movementY || 0;
    if (dx === 0 && dy === 0) return;
    try {
      camera.rotate(dx, dy);
    } catch (_) { /* ignore */ }
  }

  function onContextMenu(event) {
    event.preventDefault();
  }

  function onDoubleClick(event) {
    if (event.target !== canvas) return;
    event.preventDefault();
    cancelPendingEdit();
    togglePointerLock();
  }

  if (canvas) {
    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', onPointerUp);
    canvas.addEventListener('pointercancel', onPointerCancel);
    canvas.addEventListener('contextmenu', onContextMenu);
    canvas.addEventListener('dblclick', onDoubleClick);
  }
  if (typeof document !== 'undefined') {
    document.addEventListener('mousemove', onLockedMouseMove);
    document.addEventListener('pointerlockchange', syncLockChrome);
  }

  /* ------------------------------------------------ keyboard */
  function isTypingTarget(target) {
    if (!target) return false;
    const tag = String(target.tagName || '').toUpperCase();
    if (tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable === true) return true;
    if (tag === 'INPUT') {
      const type = String(target.type || 'text').toLowerCase();
      // Sliders/checkboxes are not text entry; let WASD keep driving the
      // camera after the user adjusts a control.
      return !['range', 'checkbox', 'radio', 'button'].includes(type);
    }
    return false;
  }

  function onKeyDown(event) {
    if (isTypingTarget(event.target)) return;

    const code = event.code;
    keys.add(code);
    // Add legacy `key` forms too; sibling `Camera` implementations may
    // poll either representation.
    if (typeof event.key === 'string' && event.key.length > 0) {
      keys.add(event.key);
      if (event.key.length === 1) {
        keys.add(event.key.toLowerCase());
        keys.add(event.key.toUpperCase());
      }
    }

    if (code === 'Space' && (event.target === canvas || event.target === document.body)) {
      event.preventDefault();
    }

    if (event.repeat) return;

    if (code === 'KeyL' || code === 'KeyP') {
      togglePointerLock();
      return;
    }
    if (code === 'KeyF') {
      if (!isFpsMode()) breakTargetVoxel();
      return;
    }
    if (code === 'KeyG') {
      if (!isFpsMode()) renderPlaceFallback();
      return;
    }
    // C/H toggle panel/HUD in both modes. In FPS mode main.js owns the
    // keydown and calls the exposed togglePanel/toggleHud handles, so ui
    // stays out of the way here to avoid a double toggle.
    if (code === 'KeyC') {
      if (!isFpsMode()) togglePanel();
      return;
    }
    if (code === 'KeyH') {
      if (!isFpsMode()) toggleHud();
      return;
    }
    const digitMatch = /^Digit([1-8])$/.exec(code || '');
    if (digitMatch) {
      // Digits 1-5 switch weapons in FPS (handled by FpsGame via `keys`).
      if (!isFpsMode()) setSelectedMaterial(Number(digitMatch[1]));
      return;
    }
    const numpadMatch = /^Numpad([1-8])$/.exec(code || '');
    if (numpadMatch) {
      if (!isFpsMode()) setSelectedMaterial(Number(numpadMatch[1]));
    }
  }

  function renderPlaceFallback() {
    placeSelectedVoxel();
  }

  function onKeyUp(event) {
    keys.delete(event.code);
    if (typeof event.key === 'string') {
      keys.delete(event.key);
      if (event.key.length === 1) {
        keys.delete(event.key.toLowerCase());
        keys.delete(event.key.toUpperCase());
      }
    }
  }

  function onBlur() {
    keys.clear();
  }

  if (typeof window !== 'undefined') {
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);
  }

  /* ------------------------------------------------ telemetry @ ~6 Hz */
  // Cache every DOM node the telemetry tick touches once at init so the
  // updater never queries the document.
  const fpsEl = el('tel-fps');
  const msEl = el('tel-ms');
  const resEl = el('tel-res');
  const accumEl = el('tel-accum');
  const cacheEl = el('tel-cache');
  const scaleInput = el('ctrl-render-scale');
  const worldCacheInput = el('ctrl-world-cache');

  function readEngineStats() {
    let stats = null;
    try {
      if (engine && typeof engine.getStats === 'function') stats = engine.getStats();
      else if (engine && typeof engine.getTelemetry === 'function') stats = engine.getTelemetry();
      else if (engine && engine.stats && typeof engine.stats === 'object') stats = engine.stats;
    } catch (_) { /* ignore */ }
    return stats;
  }

  function updateTelemetry() {
    if (disposed) return;
    const stats = readEngineStats();
    const engineFps = firstFiniteNumber(
      stats && stats.fps, stats && stats.FPS, stats && stats.frameRate,
      engine && engine.fps, engine && engine.frameRate,
    );
    const engineMs = firstFiniteNumber(
      stats && stats.frameTimeMs, stats && stats.ms, stats && stats.frameMs,
      engine && engine.frameTimeMs, engine && engine.frameTime, engine && engine.lastFrameMs,
      engine && engine.frameMs,
    );
    const width = firstFiniteNumber(
      stats && stats.renderWidth, stats && stats.width,
      engine && engine.renderWidth, engine && engine.internalWidth, engine && engine.width,
    );
    const height = firstFiniteNumber(
      stats && stats.renderHeight, stats && stats.height,
      engine && engine.renderHeight, engine && engine.internalHeight, engine && engine.height,
    );
    const accum = firstFiniteNumber(
      stats && (stats.accumulationFrames ?? stats.accumulatedFrames ?? stats.accumFrames ?? stats.frameCount ?? stats.totalFrames),
      engine && (engine.accumulationFrames ?? engine.accumulatedFrames ?? engine.accumFrames ?? engine.frameCount ?? engine.totalFrames ?? engine.accumulatedSamples ?? engine.sampleCount),
    );
    const fps = engineFps !== null ? engineFps : 0;
    const ms = engineMs !== null ? engineMs : 0;
    const scale = scaleInput ? Number(scaleInput.value) : 0.75;
    const cssW = window.innerWidth || (canvas && canvas.clientWidth) || 0;
    const cssH = window.innerHeight || (canvas && canvas.clientHeight) || 0;
    const resW = width !== null ? Math.round(width) : Math.round(cssW * scale);
    const resH = height !== null ? Math.round(height) : Math.round(cssH * scale);

    if (fpsEl) fpsEl.textContent = fps > 0 ? String(Math.round(fps)) : '--';
    if (msEl) msEl.textContent = ms > 0 ? ms.toFixed(1) : '--';
    if (resEl) resEl.textContent = resW > 0 && resH > 0 ? `${resW}×${resH}` : '--';
    if (accumEl) accumEl.textContent = accum !== null && accum >= 0 ? String(Math.round(accum)) : '--';
    if (cacheEl) {
      const enabled = worldCacheInput ? worldCacheInput.checked : false;
      const progress = stats && Number.isFinite(stats.cacheProgress)
        ? Math.round(clamp(stats.cacheProgress, 0, 1) * 100) : null;
      const state = !enabled ? 'off' : stats?.cacheFrozen ? 'frozen' : stats?.cacheBaking ? 'baking' : 'unknown';
      cacheEl.dataset.state = state;
      cacheEl.textContent = state === 'off' ? 'Off' : state === 'frozen' ? '100% FROZEN (0 RAYS)'
        : state === 'baking' ? `Baking ${progress === null ? '--' : `${progress}%`}` : '--';
    }
  }

  const telemetryTimer = typeof setInterval !== 'undefined'
    ? setInterval(updateTelemetry, TELEMETRY_INTERVAL_MS)
    : 0;
  updateTelemetry();

  function dispose() {
    disposed = true;
    cancelPendingEdit();
    if (resizeRaf) cancelAnimationFrame(resizeRaf);
    if (telemetryTimer) clearInterval(telemetryTimer);
    if (sunUpdateTimer) clearTimeout(sunUpdateTimer);
    sunUpdateTimer = 0;
    pendingSunConfig = null;
    if (canvas) {
      canvas.removeEventListener('pointerdown', onPointerDown);
      canvas.removeEventListener('pointermove', onPointerMove);
      canvas.removeEventListener('pointerup', onPointerUp);
      canvas.removeEventListener('pointercancel', onPointerCancel);
      canvas.removeEventListener('contextmenu', onContextMenu);
      canvas.removeEventListener('dblclick', onDoubleClick);
    }
    if (typeof document !== 'undefined') {
      document.removeEventListener('mousemove', onLockedMouseMove);
      document.removeEventListener('pointerlockchange', syncLockChrome);
    }
    if (typeof window !== 'undefined') {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
    }
  }

  syncLockChrome();
  syncModeChrome();

  return {
    keys,
    getSelectedMaterial: () => selectedMaterial,
    setSelectedMaterial,
    resetScene,
    rebakeCache,
    breakVoxel: breakTargetVoxel,
    placeVoxel: placeSelectedVoxel,
    togglePointerLock,
    togglePanel,
    setPanelCollapsed,
    toggleHud,
    setFpsMode,
    isFpsMode,
    getFpsMode: isFpsMode,
    updateTelemetry,
    dispose,
  };
}
