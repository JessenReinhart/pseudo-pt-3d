// Fly camera with pure-JS column-major 4x4 matrix math (no dependencies).

const ROTATE_SENSITIVITY = 0.0025;
const PITCH_LIMIT = 1.52;
const WORLD_UP = [0, 1, 0];

/** Build a right-handed perspective matrix (clip depth -1..1). */
export function perspective(fovy, aspect, near, far, out = new Float32Array(16)) {
  const f = 1 / Math.tan(fovy * 0.5);
  const nf = 1 / (near - far);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

/** Build a right-handed look-at view matrix. */
export function lookAt(eye, center, up, out = new Float32Array(16)) {
  let zx = eye[0] - center[0];
  let zy = eye[1] - center[1];
  let zz = eye[2] - center[2];
  let len = Math.hypot(zx, zy, zz);
  if (len > 0) { zx /= len; zy /= len; zz /= len; }

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz);
  if (len > 0) { xx /= len; xy /= len; xz /= len; }

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

/** Multiply two column-major 4x4 matrices: out = a * b. */
export function multiply(a, b, out = new Float32Array(16)) {
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4], b1 = b[c * 4 + 1], b2 = b[c * 4 + 2], b3 = b[c * 4 + 3];
    out[c * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

/** Invert a column-major 4x4 matrix. Returns identity if singular. */
export function invert(m, out = new Float32Array(16)) {
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];

  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!det) {
    out.fill(0);
    out[0] = out[5] = out[10] = out[15] = 1;
    return out;
  }
  det = 1 / det;

  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return out;
}

function isDown(keys, ...names) {
  if (!keys) return false;
  if (typeof keys.has === 'function') {
    for (const name of names) if (keys.has(name)) return true;
    return false;
  }
  if (Array.isArray(keys)) {
    for (const name of names) if (keys.includes(name)) return true;
    return false;
  }
  for (const name of names) if (keys[name]) return true;
  return false;
}

export class Camera {
  constructor() {
    this.position = [32, 18, 54];
    this.yaw = -Math.PI / 2;
    this.pitch = -0.18;
    this.fov = 60 * Math.PI / 180;
    this.near = 0.1;
    this.far = 200.0;
    this.aspect = 16 / 9;
    this.moveSpeed = 18.0;
    this.moved = true;

    this.viewProj = new Float32Array(16);
    this.invViewProj = new Float32Array(16);
    this.prevViewProj = new Float32Array(16);

    this._view = new Float32Array(16);
    this._proj = new Float32Array(16);
    this._target = [0, 0, 0];

    // Reusable scratch vectors so per-frame queries never allocate.
    this._fwd = [0, 0, 1];
    this._right = [1, 0, 0];

    this.updateMatrices();
    this.snapshotPrev();
  }

  /**
   * Unit forward vector. Writes into `out` when supplied; otherwise returns
   * the shared `_fwd` scratch. Callers that only read immediately (camera
   * math, raycast dir) avoid allocation; callers that keep the vector must
   * pass their own `out`.
   */
  getForward(out) {
    const cp = Math.cos(this.pitch);
    const v = out || this._fwd;
    v[0] = cp * Math.cos(this.yaw);
    v[1] = Math.sin(this.pitch);
    v[2] = cp * Math.sin(this.yaw);
    return v;
  }

  /**
   * Horizontal right vector: cross(forward, worldUp), normalized. Writes
   * into `out` when supplied; otherwise returns the shared `_right` scratch.
   */
  getRight(out) {
    const v = out || this._right;
    v[0] = -Math.sin(this.yaw);
    v[1] = 0;
    v[2] = Math.cos(this.yaw);
    return v;
  }

  setAspect(aspect) {
    if (Number.isFinite(aspect) && aspect > 0) {
      this.aspect = aspect;
      this.updateMatrices();
    }
    return this.aspect;
  }

  rotate(dx, dy) {
    const x = Number.isFinite(dx) ? dx : 0;
    const y = Number.isFinite(dy) ? dy : 0;
    this.yaw += x * ROTATE_SENSITIVITY;
    this.pitch -= y * ROTATE_SENSITIVITY;
    this.pitch = Math.max(-PITCH_LIMIT, Math.min(PITCH_LIMIT, this.pitch));
    this.moved = true;
  }

  update(dt, keys) {
    if (!Number.isFinite(dt) || dt <= 0 || !keys) return;

    const forwardInput = (isDown(keys, 'KeyW', 'w', 'W') ? 1 : 0)
      - (isDown(keys, 'KeyS', 's', 'S') ? 1 : 0);
    const strafeInput = (isDown(keys, 'KeyD', 'd', 'D') ? 1 : 0)
      - (isDown(keys, 'KeyA', 'a', 'A') ? 1 : 0);
    const verticalInput = (isDown(keys, 'Space', ' ') ? 1 : 0)
      - (isDown(keys, 'ShiftLeft', 'ShiftRight', 'Shift', 'shift') ? 1 : 0);

    if (forwardInput === 0 && strafeInput === 0 && verticalInput === 0) return;

    const fwd = this.getForward();
    const right = this.getRight();
    const dx = fwd[0] * forwardInput + right[0] * strafeInput;
    const dy = fwd[1] * forwardInput + verticalInput;
    const dz = fwd[2] * forwardInput + right[2] * strafeInput;

    const len = Math.hypot(dx, dy, dz);
    if (len === 0) return;

    const step = (this.moveSpeed * dt) / len;
    this.position[0] += dx * step;
    this.position[1] += dy * step;
    this.position[2] += dz * step;
    this.moved = true;
  }

  updateMatrices() {
    const fwd = this.getForward();
    const eye = this.position;
    this._target[0] = eye[0] + fwd[0];
    this._target[1] = eye[1] + fwd[1];
    this._target[2] = eye[2] + fwd[2];

    perspective(this.fov, this.aspect, this.near, this.far, this._proj);
    lookAt(eye, this._target, WORLD_UP, this._view);
    multiply(this._proj, this._view, this.viewProj);
    invert(this.viewProj, this.invViewProj);
  }

  snapshotPrev() {
    this.prevViewProj.set(this.viewProj);
  }
}
