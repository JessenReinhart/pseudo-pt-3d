// src/audio.js
// Web Audio sound engine for the corridor FPS.
// Real weapon .wav files live in ./asset/sound/weapons/ (relative to the
// page root, like the rest of src/*.js asset URLs). Every sample-based
// sound has a synthesized fallback so gunplay is never silent when a file
// is missing, still loading, or the AudioContext is unavailable.
//
// AK-47 note: ak74/ only ships mechanical handling sounds (mag out/in,
// bolt pull/release) with no fire sample, so the AK fire crack is the
// unsilenced M4A1 sample pitched down (0.88x) for a heavier 7.62 character,
// layered on reload by the real ak74 mechanical clips. If that sample also
// fails to load, a punchy synthesized rifle crack is used instead.

const BASE = './asset/sound/weapons/';

// Fire samples per weapon: ordered fallback URLs + playback rate tweak.
// First entry that decodes wins; variants rotate per shot.
const FIRE_SAMPLES = {
  ak47: {
    rate: 0.88,
    urls: ['m4a1_unsil-1.wav', 'm4a1_unsil-2.wav', 'm4a1-1.wav', 'm4a1-2.wav'],
  },
  m4a1: {
    rate: 1.0,
    urls: ['m4a1_unsil-1.wav', 'm4a1_unsil-2.wav', 'm4a1-1.wav', 'm4a1-2.wav'],
  },
  mp5: {
    rate: 1.06,
    urls: ['mp5-1.wav', 'mp5-2.wav'],
  },
  deagle: {
    rate: 0.96,
    urls: ['deagle-1.wav', 'deagle-2.wav'],
  },
  knife: { rate: 1.0, urls: [] }, // synthesized whoosh only
};

// Synthesized fire fallback character per weapon: burst length, body thump,
// brightness (lowpass), and level. Keeps silent-failure shots distinct.
const FIRE_SYNTH = {
  ak47: { dur: 0.16, thumpHz: 95, thumpTo: 42, cutoff: 2400, gain: 0.85 },
  m4a1: { dur: 0.13, thumpHz: 110, thumpTo: 48, cutoff: 3200, gain: 0.75 },
  mp5: { dur: 0.10, thumpHz: 130, thumpTo: 60, cutoff: 3800, gain: 0.6 },
  deagle: { dur: 0.30, thumpHz: 85, thumpTo: 34, cutoff: 1500, gain: 1.0 },
  knife: { dur: 0.18, thumpHz: 0, thumpTo: 0, cutoff: 0, gain: 0.5 },
};

// Reload choreography per weapon: [file, offsetSeconds] mechanical clips.
// Offsets roughly track the fps.js reloadTime values (ak47 2.1s, m4a1 1.9s,
// mp5 1.7s, deagle 1.6s) and are scaled when playReload gets a duration.
const RELOAD_SEQUENCES = {
  ak47: [
    ['ak74/magout.wav', 0.12],
    ['ak74/magin.wav', 0.72],
    ['ak74/boltpull.wav', 1.45],
    ['ak74/boltrelease.wav', 1.78],
  ],
  m4a1: [
    ['mp5k/magout.wav', 0.1],
    ['mp5k/magin.wav', 0.65],
    ['mp5k/boltrelease.wav', 1.3],
    ['mp5k/boltlock.wav', 1.55],
  ],
  mp5: [
    ['mp5k/magout.wav', 0.1],
    ['mp5k/magin.wav', 0.6],
    ['mp5k/boltpull.wav', 1.15],
    ['mp5k/boltrelease.wav', 1.4],
  ],
  deagle: [
    ['draw.wav', 0.05],
    ['mp5k/magout.wav', 0.35],
    ['mp5k/magin.wav', 0.85],
    ['mp5k/boltrelease.wav', 1.25],
  ],
  knife: [],
};

// Every sample file worth pre-decoding on unlock (deduped).
const PRELOAD_FILES = [
  ...new Set([
    ...Object.values(FIRE_SAMPLES).flatMap((s) => s.urls),
    'draw.wav',
    'm4/draw.wav',
    'sg_explode.wav',
    ...Object.values(RELOAD_SEQUENCES).flatMap((seq) => seq.map(([f]) => f)),
  ]),
];

const DEFAULT_RELOAD_SECONDS = { ak47: 2.1, m4a1: 1.9, mp5: 1.7, deagle: 1.6, knife: 0 };

export class SoundEngine {
  constructor(options = {}) {
    this.ctx = null;
    this.master = null;
    this.muted = false;
    this.volume = typeof options.volume === 'number' ? options.volume : 0.9;
    this.unlocked = false;
    this.ready = null; // promise for the in-flight preload, if any

    this._buffers = new Map(); // url -> AudioBuffer (decoded)
    this._loading = new Map(); // url -> Promise<AudioBuffer|null>
    this._fireVariant = new Map(); // weaponId -> rotation counter
    this._noiseBuffer = null;
    this._lastHurtAt = 0;

    // Lazily create/resume on the first real user gesture (browser autoplay
    // policy). Explicit unlock() calls from game code work too.
    this._onGesture = () => { void this.unlock(); };
    this._gestureTargets = [];
    if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
      for (const type of ['pointerdown', 'keydown', 'touchstart']) {
        window.addEventListener(type, this._onGesture, { passive: true });
        this._gestureTargets.push(type);
      }
    }
  }

  /* ------------------------------------------------------------- context */

  _ensureContext() {
    if (this.ctx) return this.ctx;
    const AC = typeof window !== 'undefined'
      ? (window.AudioContext || window.webkitAudioContext)
      : (typeof AudioContext !== 'undefined' ? AudioContext : null);
    if (!AC) return null;
    try {
      this.ctx = new AC();
      this.master = this.ctx.createGain();
      this.master.gain.value = this.muted ? 0 : this.volume;
      this.master.connect(this.ctx.destination);
    } catch (_) {
      this.ctx = null;
      this.master = null;
    }
    return this.ctx;
  }

  /** Create/resume the AudioContext and start preloading samples. */
  async unlock() {
    const ctx = this._ensureContext();
    if (!ctx) return false;
    try {
      if (ctx.state === 'suspended') await ctx.resume();
    } catch (_) { /* still usable for scheduling in some engines */ }
    this.unlocked = ctx.state !== 'closed';
    if (!this.ready) {
      this.ready = Promise.allSettled(
        PRELOAD_FILES.map((f) => this._load(f)),
      ).then(() => true);
    }
    return this.unlocked;
  }

  /** Alias for unlock(), for callers that think in resume() terms. */
  resume() { return this.unlock(); }

  /** Kick (or re-kick) sample preloading. Safe before unlock: resolves idle. */
  preload() {
    if (!this.ctx) return Promise.resolve(false);
    if (!this.ready) {
      this.ready = Promise.allSettled(PRELOAD_FILES.map((f) => this._load(f)))
        .then(() => true);
    }
    return this.ready;
  }

  _ready() {
    const ctx = this.ctx;
    if (!ctx || !this.master) return false;
    if (ctx.state === 'suspended') {
      // Best effort: a play call right after a gesture usually resumes fine.
      try { const p = ctx.resume(); if (p && p.catch) p.catch(() => {}); } catch (_) {}
    }
    return ctx.state !== 'closed';
  }

  setMuted(muted) {
    this.muted = !!muted;
    if (this.ctx && this.master) {
      const t = this.ctx.currentTime;
      try {
        this.master.gain.setTargetAtTime(this.muted ? 0 : this.volume, t, 0.02);
      } catch (_) {
        this.master.gain.value = this.muted ? 0 : this.volume;
      }
    }
  }

  setVolume(volume) {
    const v = typeof volume === 'number' && Number.isFinite(volume) ? volume : this.volume;
    this.volume = Math.max(0, Math.min(1.5, v));
    if (this.ctx && this.master && !this.muted) {
      try { this.master.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.02); } catch (_) {}
    }
  }

  dispose() {
    if (typeof window !== 'undefined') {
      for (const type of this._gestureTargets) {
        try { window.removeEventListener(type, this._onGesture); } catch (_) {}
      }
    }
    this._gestureTargets = [];
    if (this.ctx) {
      try { void this.ctx.close(); } catch (_) {}
      this.ctx = null;
      this.master = null;
      this.unlocked = false;
      this.ready = null;
    }
  }

  /* --------------------------------------------------------------- loading */

  _decode(arrayBuffer) {
    const ctx = this.ctx;
    return new Promise((resolve) => {
      let settled = false;
      const done = (buf) => { if (!settled) { settled = true; resolve(buf || null); } };
      try {
        const p = ctx.decodeAudioData(arrayBuffer, done, () => done(null));
        if (p && typeof p.then === 'function') p.then(done, () => done(null));
      } catch (_) {
        done(null);
      }
    });
  }

  _load(file) {
    if (this._buffers.has(file)) return Promise.resolve(this._buffers.get(file));
    if (this._loading.has(file)) return this._loading.get(file);
    const task = (async () => {
      try {
        if (typeof fetch !== 'function') return null;
        const res = await fetch(BASE + file);
        if (!res || !res.ok) return null;
        const buf = await this._decode(await res.arrayBuffer());
        if (buf) this._buffers.set(file, buf);
        return buf;
      } catch (_) {
        return null;
      } finally {
        this._loading.delete(file);
      }
    })();
    this._loading.set(file, task);
    return task;
  }

  _getBuffer(file) {
    return this._buffers.get(file) || null;
  }

  _firstLoadedBuffer(urls) {
    for (const f of urls) {
      const b = this._getBuffer(f);
      if (b) return b;
    }
    return null;
  }

  /* ----------------------------------------------------------- primitives */

  _noise() {
    const ctx = this.ctx;
    if (!this._noiseBuffer) {
      const len = Math.max(1, Math.floor(ctx.sampleRate * 1.0));
      this._noiseBuffer = ctx.createBuffer(1, len, ctx.sampleRate);
      const data = this._noiseBuffer.getChannelData(0);
      for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
    }
    return this._noiseBuffer;
  }

  _playBuffer(buffer, { rate = 1, gain = 1, when = 0, filterType = null, filterFreq = 0, filterQ = 0.8 } = {}) {
    if (!buffer || !this._ready()) return false;
    const ctx = this.ctx;
    const t = ctx.currentTime + Math.max(0, when);
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.playbackRate.value = rate;
    const g = ctx.createGain();
    g.gain.value = gain;
    let node = src;
    if (filterType) {
      const filter = ctx.createBiquadFilter();
      filter.type = filterType;
      filter.frequency.value = filterFreq;
      filter.Q.value = filterQ;
      node.connect(filter);
      node = filter;
    }
    node.connect(g);
    g.connect(this.master);
    try {
      src.start(t);
      return true;
    } catch (_) {
      return false;
    }
  }

  _noiseBurst({ dur = 0.1, gain = 0.5, when = 0, type = 'bandpass', freq = 2000, freqEnd = 0, q = 0.9 } = {}) {
    if (!this._ready()) return false;
    const ctx = this.ctx;
    const t = ctx.currentTime + Math.max(0, when);
    const src = ctx.createBufferSource();
    src.buffer = this._noise();
    src.loop = true;
    const filter = ctx.createBiquadFilter();
    filter.type = type;
    filter.frequency.setValueAtTime(freq, t);
    if (freqEnd > 0) filter.frequency.exponentialRampToValueAtTime(Math.max(20, freqEnd), t + dur);
    filter.Q.value = q;
    const g = ctx.createGain();
    g.gain.setValueAtTime(gain, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    src.connect(filter);
    filter.connect(g);
    g.connect(this.master);
    src.start(t);
    src.stop(t + dur + 0.05);
    return true;
  }

  _tone({ type = 'sine', from = 440, to = 0, dur = 0.1, gain = 0.4, when = 0 } = {}) {
    if (!this._ready()) return false;
    const ctx = this.ctx;
    const t = ctx.currentTime + Math.max(0, when);
    const osc = ctx.createOscillator();
    osc.type = type;
    osc.frequency.setValueAtTime(Math.max(1, from), t);
    if (to > 0) osc.frequency.exponentialRampToValueAtTime(Math.max(1, to), t + dur);
    const g = ctx.createGain();
    g.gain.setValueAtTime(gain, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    osc.connect(g);
    g.connect(this.master);
    osc.start(t);
    osc.stop(t + dur + 0.05);
    return true;
  }

  /* ------------------------------------------------------------ synth voices */

  _synthFire(weaponId) {
    const s = FIRE_SYNTH[weaponId] || FIRE_SYNTH.m4a1;
    if (weaponId === 'knife') {
      this._synthKnife();
      return true;
    }
    // Crack: broadband noise through a lowpass that closes fast...
    this._noiseBurst({
      dur: s.dur, gain: s.gain, type: 'lowpass', freq: s.cutoff, freqEnd: Math.max(300, s.cutoff * 0.25), q: 0.6,
    });
    // ...plus a bright snap transient on top.
    this._noiseBurst({ dur: s.dur * 0.4, gain: s.gain * 0.5, type: 'highpass', freq: 2500, q: 0.7 });
    // ...plus the body thump pitch-dropping under it.
    this._tone({ type: 'sine', from: s.thumpHz, to: s.thumpTo, dur: s.dur * 1.1, gain: s.gain * 0.9 });
    return true;
  }

  _synthHit() {
    // Crisp high-frequency tick: short bright sine ping + needle click.
    this._tone({ type: 'sine', from: 2100, to: 1400, dur: 0.045, gain: 0.5 });
    this._noiseBurst({ dur: 0.02, gain: 0.3, type: 'highpass', freq: 5000, q: 0.8 });
  }

  _synthEmpty() {
    // Short metallic empty-chamber click: dry square blip + metal tick.
    this._tone({ type: 'square', from: 820, to: 300, dur: 0.035, gain: 0.28 });
    this._noiseBurst({ dur: 0.025, gain: 0.35, type: 'bandpass', freq: 4200, q: 4 });
  }

  _synthKnife() {
    // Whoosh: noise bandpass sweeping upward fast, like a blade swing.
    this._noiseBurst({
      dur: 0.18, gain: 0.55, type: 'bandpass', freq: 500, freqEnd: 3600, q: 1.6,
    });
  }

  _synthHurt() {
    // Low thud: pitching sine body + muffled noise impact.
    this._tone({ type: 'sine', from: 95, to: 42, dur: 0.2, gain: 0.85 });
    this._noiseBurst({ dur: 0.12, gain: 0.4, type: 'lowpass', freq: 400, q: 0.7 });
  }

  _synthClick(when, freq, gain = 0.4) {
    this._noiseBurst({ dur: 0.03, gain, when, type: 'bandpass', freq, q: 3 });
    this._tone({ type: 'square', from: freq * 0.4, to: freq * 0.2, dur: 0.03, gain: gain * 0.4, when });
  }

  _synthReload(weaponId, scale) {
    // Fallback choreography mirrors the sample sequences' timing shape.
    const at = (t) => t * scale;
    if (weaponId === 'knife') {
      this._synthKnife();
      return;
    }
    this._synthClick(at(0.12), 1700, 0.35); // mag out
    this._synthClick(at(0.62), 1300, 0.3);
    this._synthClick(at(0.72), 2100, 0.45); // mag in clack
    this._synthClick(at(1.2), 2600, 0.3); // bolt pull
    this._synthClick(at(1.45), 3000, 0.35);
    this._synthClick(at(1.75), 3400, 0.5); // bolt release snap
  }

  /* ------------------------------------------------------------------ API */

  playFire(weaponId) {
    const id = FIRE_SAMPLES[weaponId] ? weaponId : 'm4a1';
    if (!this._ready()) return false;
    if (id === 'knife') {
      this._synthKnife();
      return true;
    }
    const spec = FIRE_SAMPLES[id];
    // Rotate variants so sustained auto fire does not machine-gun one clip.
    const n = spec.urls.length;
    const start = (this._fireVariant.get(id) || 0) % Math.max(1, n);
    this._fireVariant.set(id, start + 1);
    let played = false;
    for (let i = 0; i < n && !played; i++) {
      const file = spec.urls[(start + i) % n];
      const buf = this._getBuffer(file);
      if (buf) {
        played = this._playBuffer(buf, {
          rate: spec.rate * (0.97 + Math.random() * 0.06),
          gain: 0.9,
        });
      }
    }
    if (!played) this._synthFire(id);
    return true;
  }

  playDraw() {
    if (!this._ready()) return false;
    const buf = this._firstLoadedBuffer(['draw.wav', 'm4/draw.wav']);
    if (buf) return this._playBuffer(buf, { rate: 1.0, gain: 0.8 });
    this._noiseBurst({ dur: 0.09, gain: 0.2, type: 'bandpass', freq: 1800, q: 1.2 });
    return true;
  }

  playReload(weaponId, reloadSeconds) {
    const id = RELOAD_SEQUENCES[weaponId] ? weaponId : 'm4a1';
    if (!this._ready()) return false;
    const nominal = DEFAULT_RELOAD_SECONDS[id] || 1.9;
    const total = typeof reloadSeconds === 'number' && reloadSeconds > 0 ? reloadSeconds : nominal;
    const scale = nominal > 0 ? total / nominal : 1;
    if (id === 'knife') {
      this._synthKnife();
      return true;
    }
    let playedAny = false;
    for (const [file, offset] of RELOAD_SEQUENCES[id]) {
      const buf = this._getBuffer(file);
      if (buf) {
        playedAny = this._playBuffer(buf, {
          rate: 0.98 + Math.random() * 0.04,
          gain: 0.85,
          when: offset * scale,
        }) || playedAny;
      }
    }
    if (!playedAny) this._synthReload(id, scale);
    return true;
  }

  playHit() {
    if (!this._ready()) return false;
    this._synthHit();
    return true;
  }

  playKill() {
    if (!this._ready()) return false;
    const buf = this._getBuffer('sg_explode.wav');
    if (buf) {
      // Explosion thump under a confirming double-tick.
      this._playBuffer(buf, { rate: 0.9, gain: 0.9 });
      this._tone({ type: 'sine', from: 1500, to: 1000, dur: 0.05, gain: 0.35, when: 0.02 });
      this._tone({ type: 'sine', from: 1900, to: 1300, dur: 0.06, gain: 0.35, when: 0.09 });
      return true;
    }
    // Synth fallback: sub boom + two rising ticks.
    this._tone({ type: 'sine', from: 130, to: 36, dur: 0.35, gain: 0.9 });
    this._noiseBurst({ dur: 0.25, gain: 0.5, type: 'lowpass', freq: 900, q: 0.7 });
    this._tone({ type: 'sine', from: 1400, to: 950, dur: 0.05, gain: 0.4, when: 0.03 });
    this._tone({ type: 'sine', from: 1900, to: 1300, dur: 0.07, gain: 0.4, when: 0.11 });
    return true;
  }

  playEmpty() {
    if (!this._ready()) return false;
    this._synthEmpty();
    return true;
  }

  playHurt() {
    if (!this._ready()) return false;
    // Throttle stacked bot hits so a burst does not machine-gun the thud.
    const now = this.ctx.currentTime;
    if (now - this._lastHurtAt < 0.12) return true;
    this._lastHurtAt = now;
    this._synthHurt();
    return true;
  }
}

export default SoundEngine;
