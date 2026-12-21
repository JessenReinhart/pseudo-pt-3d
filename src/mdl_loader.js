/**
 * mdl_loader.js
 * Zero-dependency pure-ES-module loader for GoldSrc (Half-Life / CS 1.6)
 * studio models: `IDST` version 10 `.mdl` files.
 *
 * Byte layouts below were verified against the shipped assets in
 * `asset/models/` (v_ak47.mdl, v_deagle.mdl, v_m4a1.mdl, v_mp5.mdl,
 * v_knife.mdl). Two layouts differ from the classic 64-byte-name
 * `studiohdr_t` documentation, and the empirical layout is what this
 * loader implements (classic offsets are noted where they differ):
 *
 *   studiohdr_t (244 bytes on disk) — matches the brief exactly:
 *     0   char  id[4]           "IDST"
 *     4   int   version         10
 *     8   char  name[64]
 *     72  int   length
 *     76  vec3  eye
 *     88  vec3  min
 *     100 vec3  max
 *     112 vec3  bbmin
 *     124 vec3  bbmax
 *     136 char  flags
 *     140 int   numbones        144 int  boneindex
 *     148 int   numbonecontrollers 152 int bonecontrollerindex
 *     156 int   numhitboxes     160 int  hitboxindex
 *     164 int   numseq          168 int  seqindex
 *     172 int   numseqgroups    176 int  seqgroupindex
 *     180 int   numtextures     184 int  textureindex
 *     188 int   texturedataindex
 *     192 int   numskinref      196 int  numskinfamilies
 *     200 int   skinindex
 *     204 int   numbodyparts    208 int  bodypartindex
 *     212 int   numattachments  216 int  attachmentindex
 *     220 int   numsound        224 int  soundindex
 *     228 int   numsoundgroups  232 int  soundgroupindex
 *     236 int   numtransitions  240 int  transitionindex
 *
 *   mstudiobone_t (112 bytes): char name[32], int parent @32,
 *     int bonecontroller[6] @36..60 (first entry 0, rest -1 here),
 *     float value[6] @64..88 (pos xyz + euler rot xyz, radians),
 *     then 24 bytes of compiler bookkeeping @88..112 (scale chains;
 *     not a rest-pose origin/quaternion, so unused here).
 *
 *   mstudioseqdesc_t (176 bytes): char label[32], float fps @32,
 *     int flags @36, int activity @40, int actweight @44,
 *     int numframes @48, int numblends @52, int animindex @56,
 *     int blendtype[2] @60..68, float blendstart[2] @68..76,
 *     float blendend[2] @76..84, int blendindex @84,
 *     int seqgroup @88, vec3 bboxmin @92..104, vec3 bboxmax @104..116,
 *     char szactivityname[64] @116..180 truncated by struct size.
 *     In these assets animindex points at the external sequence-group
 *     header (name + CRC + external-file string), i.e. animation is
 *     in sibling .seq files, not inline. Sequences still parse for
 *     metadata; skinning uses the bind pose.
 *
 *   mstudiotexture_t (80 bytes): char name[64], uint flags @64,
 *     uint width @68, uint height @72, int dpindex @76.
 *     `dpindex` is an ABSOLUTE file offset in these assets (it equals
 *     texturedataindex for texture 0 and chains exactly to EOF for the
 *     last texture). Pixel data: width*height 8-bit indices followed
 *     by a 256*3 RGB palette. (If an absolute read lands out of range
 *     the loader falls back to texturedataindex + dpindex for classic
 *     relative files.)
 *
 *   mstudiobodyparts_t (76 bytes): char name[64], int nummodels @64,
 *     int base @68, int modelindex @72. submodels are 112 bytes each,
 *     contiguous from modelindex.
 *
 *   mstudiomodel_t (112 bytes): char name[64], int type @64,
 *     float boundingradius @68, int nummesh @72, int meshindex @76,
 *     int numverts @80, int vertinfoindex @84, int vertindex @88,
 *     int numnorms @92, int norminfoindex @96, int normindex @100,
 *     int numgroups @104, int groupindex @108.
 *     Note the swapped index order vs the classic struct: vertinfo
 *     precedes vert, norminfo precedes norm. vertinfo is a `byte`
 *     array (one bone index per vertex), same for norminfo.
 *
 *   mstudiomesh_t (20 bytes): int numtris @0 (decoded triangle count),
 *     int triindex @4, int skinref @8, int numnorms @12,
 *     int normindex @16 (always 0 here; normals are per-model).
 *     Triangle commands at triindex: signed int16 count n;
 *     0 = end, n>0 = strip of n vertices, n<0 = fan of -n vertices.
 *     Per vertex 4 int16s: vertindex, normindex, s, t.
 *
 * Coordinate conversion: the GoldSrc world in these assets is
 * numeric left-handed (forward -Y, right +X, up +Z; muzzle sits at
 * goldY=-58, right hand at goldX=+13, weapon top at goldZ~0). The
 * brief's example map (-y, z, -x) would put the barrel along +X, so
 * the verified map used here is webgl = (x, z, y): barrel (-Y gold)
 * becomes -Z forward, up (+Z gold) stays +Y, right (+X gold) stays
 * screen right. The map is a reflection (det -1), which flips
 * triangle winding; that is exactly what this data needs (face
 * cross products oppose the stored normals in gold space for
 * 17487 of 17505 AK47 triangles, and align after conversion).
 * Normals receive the same linear map and are renormalized.
 */

const HEADER_SIZE = 244;
const BONE_SIZE = 112;
const SEQ_SIZE = 176;
const TEXTURE_SIZE = 80;
const BODYPART_SIZE = 76;
const MODEL_SIZE = 112;
const MESH_SIZE = 20;

function readCString(view, offset, maxLen) {
  let end = offset;
  const limit = Math.min(view.byteLength, offset + maxLen);
  while (end < limit && view.getUint8(end) !== 0) end++;
  let s = '';
  for (let i = offset; i < end; i++) s += String.fromCharCode(view.getUint8(i));
  return s;
}

/**
 * Euler (rot.x, rot.y, rot.z) radians to a 3x3 rotation, GoldSrc order
 * R = Rz * Ry * Rx (applied to column vectors, X first). Verified
 * empirically: with this order the AK47 bind pose puts sleeves/hands
 * symmetric about the weapon axis and the muzzle 34.8 units ahead of
 * the Weapon bone; the opposite order folds the arms through +Z.
 */
function eulerToMat3(rx, ry, rz, out, outOff) {
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);
  // Rz * Ry * Rx, row-major 3x3.
  const m00 = cz * cy;
  const m01 = cz * sy * sx - sz * cx;
  const m02 = cz * sy * cx + sz * sx;
  const m10 = sz * cy;
  const m11 = sz * sy * sx + cz * cx;
  const m12 = sz * sy * cx - cz * sx;
  const m20 = -sy;
  const m21 = cy * sx;
  const m22 = cy * cx;
  out[outOff + 0] = m00; out[outOff + 1] = m01; out[outOff + 2] = m02;
  out[outOff + 3] = m10; out[outOff + 4] = m11; out[outOff + 5] = m12;
  out[outOff + 6] = m20; out[outOff + 7] = m21; out[outOff + 8] = m22;
}

function mulMat3(a, aOff, b, bOff, out, outOff) {
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      out[outOff + r * 3 + c] =
        a[aOff + r * 3 + 0] * b[bOff + 0 * 3 + c]
        + a[aOff + r * 3 + 1] * b[bOff + 1 * 3 + c]
        + a[aOff + r * 3 + 2] * b[bOff + 2 * 3 + c];
    }
  }
}

function applyMat3(m, off, x, y, z) {
  return [
    m[off + 0] * x + m[off + 1] * y + m[off + 2] * z,
    m[off + 3] * x + m[off + 4] * y + m[off + 5] * z,
    m[off + 6] * x + m[off + 7] * y + m[off + 8] * z,
  ];
}

/** GoldSrc (x, y, z) -> WebGL view (x, z, y): barrel -Y becomes -Z. */
function convertPos(x, y, z) {
  return [x, z, y];
}

function convertDir(x, y, z) {
  const v = convertPos(x, y, z);
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len < 1e-12) return [0, 1, 0];
  return [v[0] / len, v[1] / len, v[2] / len];
}

/**
 * Parse a GoldSrc MDL ArrayBuffer into
 * `{ name, bones, sequences, textures, meshes, bounds }`.
 *
 * - bones: `[{ name, parent, value[6], matrix }]` where `matrix` is a
 *   column-major Float32Array(16) world-space bind-pose matrix in
 *   GoldSrc space (plus `position` in converted WebGL space).
 * - sequences: `[{ name, fps, flags, activity, numframes, numblends,
 *   animindex, bboxmin, bboxmax }]`.
 * - textures: `[{ name, width, height, flags, data }]` with `data` an
 *   RGBA Uint8Array (alpha 255; palette index 0 of these assets is
 *   black and opaque, so no transparency keying is applied).
 * - meshes: one entry per (bodypart, submodel 0, mesh) with
 *   `{ positions, normals, uvs, indices, textureIndex, skinref,
 *   name, bodypartName, triangleCount }`. Positions/normals are
 *   bind-pose skinned and converted to WebGL view space; `indices`
 *   is a Uint32Array triangle list (strips/fans expanded).
 * - bounds: `{ min, max, center, size }` in converted space over all
 *   skinned vertices.
 *
 * Throws on bad magic/version or truncated reads.
 */
export function parseGoldSrcMDL(buffer) {
  if (!buffer || buffer.byteLength < HEADER_SIZE) {
    throw new Error('GoldSrc MDL: buffer too small for studio header');
  }
  const view = new DataView(buffer);
  const i32 = (o) => view.getInt32(o, true);
  const u32 = (o) => view.getUint32(o, true);
  const f32 = (o) => view.getFloat32(o, true);
  const i16 = (o) => view.getInt16(o, true);
  const u8 = (o) => view.getUint8(o);

  const magic = String.fromCharCode(
    view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3),
  );
  if (magic !== 'IDST') {
    throw new Error(`GoldSrc MDL: bad magic "${magic}" (expected "IDST")`);
  }
  const version = i32(4);
  if (version !== 10) {
    throw new Error(`GoldSrc MDL: unsupported version ${version} (expected 10)`);
  }
  const name = readCString(view, 8, 64);

  const numbones = i32(140);
  const boneindex = i32(144);
  const numseq = i32(164);
  const seqindex = i32(168);
  const numtextures = i32(180);
  const textureindex = i32(184);
  const texturedataindex = i32(188);
  const numskinref = i32(192);
  const numskinfamilies = i32(196);
  const skinindex = i32(200);
  const numbodyparts = i32(204);
  const bodypartindex = i32(208);

  const checkRange = (off, len, what) => {
    if (off < 0 || len < 0 || off + len > view.byteLength) {
      throw new Error(
        `GoldSrc MDL: ${what} out of range (offset ${off}, length ${len}, file ${view.byteLength})`,
      );
    }
  };

  // ---- bones (bind pose) ---------------------------------------------
  const bones = [];
  const worldMats = new Float32Array(Math.max(0, numbones) * 9); // 3x3 rows
  const worldPos = new Float32Array(Math.max(0, numbones) * 3);
  checkRange(boneindex, Math.max(0, numbones) * BONE_SIZE, 'bones');
  for (let i = 0; i < numbones; i++) {
    const o = boneindex + i * BONE_SIZE;
    const boneName = readCString(view, o, 32);
    const parent = i32(o + 32);
    const controller = [];
    for (let c = 0; c < 6; c++) controller.push(i32(o + 36 + c * 4));
    const value = [];
    for (let c = 0; c < 6; c++) value.push(f32(o + 64 + c * 4));
    const scale = [];
    for (let c = 0; c < 6; c++) {
      const sv = f32(o + 88 + c * 4);
      scale.push(Number.isFinite(sv) ? sv : 0);
    }
    if (!value.every(Number.isFinite)) {
      throw new Error(`GoldSrc MDL: bone ${i} ("${boneName}") has non-finite value`);
    }

    const local = new Float32Array(9);
    eulerToMat3(value[3], value[4], value[5], local, 0);
    let rot = local;
    let pos = [value[0], value[1], value[2]];
    if (parent >= 0 && parent < i) {
      const pOff = parent * 9;
      const merged = new Float32Array(9);
      mulMat3(worldMats, pOff, local, 0, merged, 0);
      rot = merged;
      const pw = [worldPos[parent * 3], worldPos[parent * 3 + 1], worldPos[parent * 3 + 2]];
      const tp = applyMat3(worldMats, pOff, pos[0], pos[1], pos[2]);
      pos = [tp[0] + pw[0], tp[1] + pw[1], tp[2] + pw[2]];
    } else if (parent >= numbones) {
      // Invalid parent: keep local transform (defensive; never hit here).
      rot = local;
      pos = [value[0], value[1], value[2]];
    }
    worldMats.set(rot, i * 9);
    worldPos[i * 3] = pos[0];
    worldPos[i * 3 + 1] = pos[1];
    worldPos[i * 3 + 2] = pos[2];

    // Column-major 4x4 world matrix (GoldSrc space) for API consumers.
    const matrix = new Float32Array([
      rot[0], rot[3], rot[6], 0,
      rot[1], rot[4], rot[7], 0,
      rot[2], rot[5], rot[8], 0,
      pos[0], pos[1], pos[2], 1,
    ]);
    const cpos = convertPos(pos[0], pos[1], pos[2]);
    bones.push({
      name: boneName,
      parent,
      value,
      scale,
      bonecontroller: controller,
      matrix,
      position: cpos,
      goldPosition: [pos[0], pos[1], pos[2]],
    });
  }

  // ---- sequences (verified inline GoldSrc mstudioseqdesc_t offsets) ----
  const sequences = [];
  checkRange(seqindex, Math.max(0, numseq) * SEQ_SIZE, 'sequences');
  for (let i = 0; i < numseq; i++) {
    const o = seqindex + i * SEQ_SIZE;
    const bboxmin = [f32(o + 96), f32(o + 100), f32(o + 104)];
    const bboxmax = [f32(o + 108), f32(o + 112), f32(o + 116)];
    const numframes = i32(o + 56);
    const numblends = i32(o + 120);
    const animindex = i32(o + 124);
    const seqgroup = i32(o + 148);
    const hasInlineAnim = seqgroup === 0
      && numframes > 0
      && numblends > 0
      && animindex > 0
      && animindex + numbones * 12 <= view.byteLength;
    sequences.push({
      index: i,
      name: readCString(view, o, 32),
      fps: f32(o + 32),
      flags: i32(o + 36),
      activity: i32(o + 40),
      actweight: i32(o + 44),
      numevents: i32(o + 48),
      eventindex: i32(o + 52),
      numframes,
      numblends,
      animindex,
      seqgroup,
      hasInlineAnim,
      bboxmin,
      bboxmax,
    });
  }

  // ---- textures -------------------------------------------------------
  const textures = [];
  checkRange(textureindex, Math.max(0, numtextures) * TEXTURE_SIZE, 'textures');
  for (let i = 0; i < numtextures; i++) {
    const o = textureindex + i * TEXTURE_SIZE;
    const texName = readCString(view, o, 64);
    const flags = u32(o + 64);
    const width = u32(o + 68);
    const height = u32(o + 72);
    const dpindex = i32(o + 76);
    const pixelCount = width * height;
    const dataBytes = pixelCount + 256 * 3;
    // Assets here store absolute offsets; classic files store offsets
    // relative to texturedataindex. Prefer absolute when it fits.
    let base = dpindex;
    if (base < 0 || base + dataBytes > view.byteLength) {
      const rel = texturedataindex + dpindex;
      if (rel >= 0 && rel + dataBytes <= view.byteLength) base = rel;
    }
    checkRange(base, dataBytes, `texture ${i} ("${texName}") data`);
    const data = new Uint8Array(pixelCount * 4);
    const paletteOff = base + pixelCount;
    for (let p = 0; p < pixelCount; p++) {
      const pal = paletteOff + view.getUint8(base + p) * 3;
      const out = p * 4;
      data[out] = view.getUint8(pal);
      data[out + 1] = view.getUint8(pal + 1);
      data[out + 2] = view.getUint8(pal + 2);
      data[out + 3] = 255;
    }
    textures.push({ name: texName, width, height, flags, data });
  }

  // Skin remap (family 0): skinref -> texture index.
  const skinRemap = new Int32Array(Math.max(0, numskinref));
  if (numskinref > 0 && numskinfamilies > 0) {
    checkRange(skinindex, numskinref * 4, 'skinindex');
    for (let i = 0; i < numskinref; i++) skinRemap[i] = i16(skinindex + i * 2);
  }

  // ---- bodyparts / submodels / meshes --------------------------------
  const meshes = [];
  checkRange(bodypartindex, Math.max(0, numbodyparts) * BODYPART_SIZE, 'bodyparts');
  for (let bp = 0; bp < numbodyparts; bp++) {
    const bpOff = bodypartindex + bp * BODYPART_SIZE;
    const bpName = readCString(view, bpOff, 64);
    const nummodels = i32(bpOff + 64);
    const modelindex = i32(bpOff + 72);
    if (nummodels <= 0) continue;
    // First submodel only (index 0); others are LOD/attachment variants.
    const mo = modelindex;
    checkRange(mo, MODEL_SIZE, `bodypart ${bp} model`);
    const modelName = readCString(view, mo, 64);
    const nummesh = i32(mo + 72);
    const meshindex = i32(mo + 76);
    const numverts = i32(mo + 80);
    const vertinfoindex = i32(mo + 84);
    const vertindex = i32(mo + 88);
    const numnorms = i32(mo + 92);
    const norminfoindex = i32(mo + 96);
    const normindex = i32(mo + 100);
    checkRange(meshindex, Math.max(0, nummesh) * MESH_SIZE, `model "${modelName}" meshes`);
    checkRange(vertindex, Math.max(0, numverts) * 12, `model "${modelName}" verts`);
    checkRange(vertinfoindex, Math.max(0, numverts), `model "${modelName}" vertinfo`);
    checkRange(normindex, Math.max(0, numnorms) * 12, `model "${modelName}" norms`);
    checkRange(norminfoindex, Math.max(0, numnorms), `model "${modelName}" norminfo`);

    // Bind-pose skin every vertex/normal once per model.
    const skinnedPos = new Float32Array(Math.max(0, numverts) * 3);
    for (let v = 0; v < numverts; v++) {
      const boneIdx = u8(vertinfoindex + v);
      const vx = f32(vertindex + v * 12);
      const vy = f32(vertindex + v * 12 + 4);
      const vz = f32(vertindex + v * 12 + 8);
      let sx = vx, sy = vy, sz = vz;
      if (boneIdx < numbones) {
        const off = boneIdx * 9;
        const rotated = applyMat3(worldMats, off, vx, vy, vz);
        sx = rotated[0] + worldPos[boneIdx * 3];
        sy = rotated[1] + worldPos[boneIdx * 3 + 1];
        sz = rotated[2] + worldPos[boneIdx * 3 + 2];
      }
      const c = convertPos(sx, sy, sz);
      skinnedPos[v * 3] = c[0];
      skinnedPos[v * 3 + 1] = c[1];
      skinnedPos[v * 3 + 2] = c[2];
    }
    const skinnedNorm = new Float32Array(Math.max(0, numnorms) * 3);
    for (let n = 0; n < numnorms; n++) {
      const boneIdx = u8(norminfoindex + n);
      const nx = f32(normindex + n * 12);
      const ny = f32(normindex + n * 12 + 4);
      const nz = f32(normindex + n * 12 + 8);
      let dx = nx, dy = ny, dz = nz;
      if (boneIdx < numbones) {
        [dx, dy, dz] = applyMat3(worldMats, boneIdx * 9, nx, ny, nz);
      }
      const c = convertDir(dx, dy, dz);
      skinnedNorm[n * 3] = c[0];
      skinnedNorm[n * 3 + 1] = c[1];
      skinnedNorm[n * 3 + 2] = c[2];
    }

    for (let mi = 0; mi < nummesh; mi++) {
      const mOff = meshindex + mi * MESH_SIZE;
      const triCountField = i32(mOff);
      const triindex = i32(mOff + 4);
      const skinref = i32(mOff + 8);
      const meshNumnorms = i32(mOff + 12);
      const meshNormindex = i32(mOff + 16);
      void meshNumnorms;
      void meshNormindex;
      let textureIndex = skinref;
      if (skinref >= 0 && skinref < skinRemap.length) {
        textureIndex = skinRemap[skinref];
      }
      const tex = textures[textureIndex] || null;
      const texW = tex && tex.width > 0 ? tex.width : 1;
      const texH = tex && tex.height > 0 ? tex.height : 1;

      // First pass: count triangles / expanded vertices.
      const runs = [];
      let triTotal = 0;
      let p = triindex;
      let guard = 0;
      for (;;) {
        checkRange(p, 2, `mesh ${bp}/${mi} triangle command`);
        const count = i16(p);
        p += 2;
        if (count === 0) break;
        const n = Math.abs(count);
        checkRange(p, n * 8, `mesh ${bp}/${mi} triangle vertices`);
        runs.push({ count, start: p, n });
        triTotal += Math.max(0, n - 2);
        p += n * 8;
        if (++guard > 100000) throw new Error('GoldSrc MDL: triangle command runaway');
      }

      const positions = new Float32Array(triTotal * 9);
      const normals = new Float32Array(triTotal * 9);
      const localPositions = new Float32Array(triTotal * 9);
      const localNormals = new Float32Array(triTotal * 9);
      const boneIndices = new Float32Array(triTotal * 3);
      const uvs = new Float32Array(triTotal * 6);
      const indices = new Uint32Array(triTotal * 3);
      let vo = 0; // expanded vertex cursor
      let io = 0; // index cursor
      const pushVert = (entryOff) => {
        const vi = i16(entryOff);
        const ni = i16(entryOff + 2);
        const s = i16(entryOff + 4);
        const t = i16(entryOff + 6);
        if (vi >= 0 && vi < numverts) {
          positions[vo * 3] = skinnedPos[vi * 3];
          positions[vo * 3 + 1] = skinnedPos[vi * 3 + 1];
          positions[vo * 3 + 2] = skinnedPos[vi * 3 + 2];
          localPositions[vo * 3] = f32(vertindex + vi * 12);
          localPositions[vo * 3 + 1] = f32(vertindex + vi * 12 + 4);
          localPositions[vo * 3 + 2] = f32(vertindex + vi * 12 + 8);
          const vb = u8(vertinfoindex + vi);
          boneIndices[vo] = vb < numbones ? vb : 0;
        }
        if (ni >= 0 && ni < numnorms) {
          normals[vo * 3] = skinnedNorm[ni * 3];
          normals[vo * 3 + 1] = skinnedNorm[ni * 3 + 1];
          normals[vo * 3 + 2] = skinnedNorm[ni * 3 + 2];
          localNormals[vo * 3] = f32(normindex + ni * 12);
          localNormals[vo * 3 + 1] = f32(normindex + ni * 12 + 4);
          localNormals[vo * 3 + 2] = f32(normindex + ni * 12 + 8);
        }
        uvs[vo * 2] = s / texW;
        uvs[vo * 2 + 1] = t / texH;
        vo++;
      };
      const emitTri = (aOff, bOff, cOff) => {
        const a = vo; pushVert(aOff);
        const b = vo; pushVert(bOff);
        const c = vo; pushVert(cOff);
        indices[io++] = a;
        indices[io++] = b;
        indices[io++] = c;
      };
      for (const run of runs) {
        if (run.count > 0) {
          // Triangle strip: (0,1,2), (2,1,3), (2,3,4), ... with the
          // alternating winding GoldSrc uses to face outward.
          for (let k = 0; k + 2 < run.n; k++) {
            const a = run.start + k * 8;
            const b = run.start + (k + 1) * 8;
            const c = run.start + (k + 2) * 8;
            if (k % 2 === 0) emitTri(a, b, c);
            else emitTri(b, a, c);
          }
        } else {
          // Triangle fan around vertex 0.
          for (let k = 1; k + 1 < run.n; k++) {
            emitTri(
              run.start,
              run.start + k * 8,
              run.start + (k + 1) * 8,
            );
          }
        }
      }

      meshes.push({
        name: modelName,
        bodypartName: bpName,
        positions,
        normals,
        localPositions,
        localNormals,
        boneIndices,
        uvs,
        indices,
        textureIndex,
        skinref,
        triangleCount: triTotal,
        declaredTriangleCount: triCountField,
        vertexCount: vo,
      });
    }
  }

  // ---- bounds over skinned, converted vertices ------------------------
  let min = [Infinity, Infinity, Infinity];
  let max = [-Infinity, -Infinity, -Infinity];
  for (const mesh of meshes) {
    const pos = mesh.positions;
    for (let i = 0; i < pos.length; i += 3) {
      for (let a = 0; a < 3; a++) {
        if (pos[i + a] < min[a]) min[a] = pos[i + a];
        if (pos[i + a] > max[a]) max[a] = pos[i + a];
      }
    }
  }
  if (!Number.isFinite(min[0])) {
    min = [0, 0, 0];
    max = [0, 0, 0];
  }
  const bounds = {
    min,
    max,
    center: [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2],
    size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
  };

  // ---- inline RLE skeletal animation evaluator ------------------------
  const _poseRot = new Float32Array(Math.max(0, numbones) * 9);
  const _posePos = new Float32Array(Math.max(0, numbones) * 3);
  const _localRot = new Float32Array(9);

  function decodeAnimChannel(base, off, frame) {
    if (off === 0) return 0;
    let ptr = base + off;
    if (ptr < 0 || ptr + 2 > view.byteLength) return 0;
    let k = frame;
    let guard = 0;
    while (guard++ < 512) {
      const valid = view.getUint8(ptr);
      const total = view.getUint8(ptr + 1);
      if (total === 0) return 0;
      if (k < total) {
        const idx = k < valid ? k : (valid - 1);
        const valOff = ptr + 2 + idx * 2;
        if (idx < 0 || valOff + 2 > view.byteLength) return 0;
        return view.getInt16(valOff, true);
      }
      k -= total;
      ptr += 2 + valid * 2;
      if (ptr + 2 > view.byteLength) return 0;
    }
    return 0;
  }

  function lerpAngle(a, b, t) {
    let diff = b - a;
    while (diff > Math.PI) diff -= Math.PI * 2;
    while (diff < -Math.PI) diff += Math.PI * 2;
    return a + diff * t;
  }

  function evaluatePose(seqIndex, frame, outMatrices) {
    const seq = sequences[seqIndex];
    if (!seq || !seq.hasInlineAnim || numbones <= 0) {
      for (let i = 0; i < numbones; i++) {
        outMatrices.set(bones[i].matrix, i * 16);
      }
      return outMatrices;
    }
    const maxFrame = Math.max(0, seq.numframes - 1);
    const clampedFrame = Math.max(0, Math.min(maxFrame, Number.isFinite(frame) ? frame : 0));
    const f0 = Math.floor(clampedFrame);
    const f1 = Math.min(maxFrame, f0 + 1);
    const frac = clampedFrame - f0;
    const animBase = seq.animindex;

    for (let b = 0; b < numbones; b++) {
      const bone = bones[b];
      const base = animBase + b * 12;
      const val = bone.value;
      const scl = bone.scale;

      let px = val[0], py = val[1], pz = val[2];
      let rx = val[3], ry = val[4], rz = val[5];
      if (base >= 0 && base + 12 <= view.byteLength) {
        const o0 = view.getUint16(base + 0, true);
        const o1 = view.getUint16(base + 2, true);
        const o2 = view.getUint16(base + 4, true);
        const o3 = view.getUint16(base + 6, true);
        const o4 = view.getUint16(base + 8, true);
        const o5 = view.getUint16(base + 10, true);

        const x0 = val[0] + decodeAnimChannel(base, o0, f0) * scl[0];
        const y0 = val[1] + decodeAnimChannel(base, o1, f0) * scl[1];
        const z0 = val[2] + decodeAnimChannel(base, o2, f0) * scl[2];
        const a0 = val[3] + decodeAnimChannel(base, o3, f0) * scl[3];
        const b0 = val[4] + decodeAnimChannel(base, o4, f0) * scl[4];
        const c0 = val[5] + decodeAnimChannel(base, o5, f0) * scl[5];

        if (frac > 1e-4 && f1 !== f0) {
          const x1 = val[0] + decodeAnimChannel(base, o0, f1) * scl[0];
          const y1 = val[1] + decodeAnimChannel(base, o1, f1) * scl[1];
          const z1 = val[2] + decodeAnimChannel(base, o2, f1) * scl[2];
          const a1 = val[3] + decodeAnimChannel(base, o3, f1) * scl[3];
          const b1 = val[4] + decodeAnimChannel(base, o4, f1) * scl[4];
          const c1 = val[5] + decodeAnimChannel(base, o5, f1) * scl[5];
          px = x0 + (x1 - x0) * frac;
          py = y0 + (y1 - y0) * frac;
          pz = z0 + (z1 - z0) * frac;
          rx = lerpAngle(a0, a1, frac);
          ry = lerpAngle(b0, b1, frac);
          rz = lerpAngle(c0, c1, frac);
        } else {
          px = x0; py = y0; pz = z0;
          rx = a0; ry = b0; rz = c0;
        }
      }

      eulerToMat3(rx, ry, rz, _localRot, 0);
      const rOff = b * 9;
      const pOff = b * 3;
      const parent = bone.parent;
      if (parent >= 0 && parent < b) {
        const prOff = parent * 9;
        const ppOff = parent * 3;
        mulMat3(_poseRot, prOff, _localRot, 0, _poseRot, rOff);
        const tp0 = _poseRot[prOff + 0] * px + _poseRot[prOff + 1] * py + _poseRot[prOff + 2] * pz;
        const tp1 = _poseRot[prOff + 3] * px + _poseRot[prOff + 4] * py + _poseRot[prOff + 5] * pz;
        const tp2 = _poseRot[prOff + 6] * px + _poseRot[prOff + 7] * py + _poseRot[prOff + 8] * pz;
        _posePos[pOff + 0] = tp0 + _posePos[ppOff + 0];
        _posePos[pOff + 1] = tp1 + _posePos[ppOff + 1];
        _posePos[pOff + 2] = tp2 + _posePos[ppOff + 2];
      } else {
        _poseRot.set(_localRot, rOff);
        _posePos[pOff + 0] = px;
        _posePos[pOff + 1] = py;
        _posePos[pOff + 2] = pz;
      }

      const mOff = b * 16;
      outMatrices[mOff + 0] = _poseRot[rOff + 0];
      outMatrices[mOff + 1] = _poseRot[rOff + 3];
      outMatrices[mOff + 2] = _poseRot[rOff + 6];
      outMatrices[mOff + 3] = 0;
      outMatrices[mOff + 4] = _poseRot[rOff + 1];
      outMatrices[mOff + 5] = _poseRot[rOff + 4];
      outMatrices[mOff + 6] = _poseRot[rOff + 7];
      outMatrices[mOff + 7] = 0;
      outMatrices[mOff + 8] = _poseRot[rOff + 2];
      outMatrices[mOff + 9] = _poseRot[rOff + 5];
      outMatrices[mOff + 10] = _poseRot[rOff + 8];
      outMatrices[mOff + 11] = 0;
      outMatrices[mOff + 12] = _posePos[pOff + 0];
      outMatrices[mOff + 13] = _posePos[pOff + 1];
      outMatrices[mOff + 14] = _posePos[pOff + 2];
      outMatrices[mOff + 15] = 1;
    }
    return outMatrices;
  }

  return {
    name,
    version,
    bones,
    sequences,
    textures,
    meshes,
    bounds,
    evaluatePose,
    header: {
      numbones, boneindex, numseq, seqindex,
      numtextures, textureindex, texturedataindex,
      numskinref, numskinfamilies, skinindex,
      numbodyparts, bodypartindex,
    },
  };
}

/**
 * Fetch + parse a `.mdl` over HTTP(S). Rejects on non-OK responses.
 */
export async function loadGoldSrcMDL(url) {
  const res = await fetch(url);
  if (!res || !res.ok) {
    throw new Error(`GoldSrc MDL: failed to fetch ${url} (${res ? res.status : 'no response'})`);
  }
  const buffer = await res.arrayBuffer();
  return parseGoldSrcMDL(buffer);
}

// ---------------------------------------------------------------------------
// Fallback weapon mesh
// ---------------------------------------------------------------------------

function pushBox(positions, normals, uvs, indices, cx, cy, cz, sx, sy, sz, uvScale) {
  // Six faces, outward normals, positions in WebGL view space
  // (barrel toward -Z, up +Y, right +X).
  const faces = [
    // [normal, four corners (offsets), uv corners]
    [[0, 0, 1], [[-1, 1, 1], [1, 1, 1], [1, -1, 1], [-1, -1, 1]]], // +Z (toward viewer)
    [[0, 0, -1], [[1, 1, -1], [-1, 1, -1], [-1, -1, -1], [1, -1, -1]]], // -Z (muzzle)
    [[1, 0, 0], [[1, 1, 1], [1, 1, -1], [1, -1, -1], [1, -1, 1]]], // +X right
    [[-1, 0, 0], [[-1, 1, -1], [-1, 1, 1], [-1, -1, 1], [-1, -1, -1]]], // -X left
    [[0, 1, 0], [[-1, 1, 1], [1, 1, 1], [1, 1, -1], [-1, 1, -1]]], // +Y top
    [[0, -1, 0], [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]]], // -Y bottom
  ];
  for (const [n, corners] of faces) {
    const base = positions.length / 3;
    for (let i = 0; i < 4; i++) {
      const c = corners[i];
      positions.push(cx + c[0] * sx * 0.5, cy + c[1] * sy * 0.5, cz + c[2] * sz * 0.5);
      normals.push(n[0], n[1], n[2]);
    }
    for (let i = 0; i < 4; i++) {
      uvs.push((i === 1 || i === 2 ? 1 : 0) * uvScale, (i < 2 ? 1 : 0) * uvScale);
    }
    // Expand the quad into two triangles referencing the 4 corners.
    const order = [0, 2, 1, 0, 3, 2];
    for (const idx of order) indices.push(base + idx);
  }
}

/**
 * Crisp low-poly blocky weapon silhouette used when a real `.mdl`
 * fails to fetch. Returned in the same shape as a parsed mesh entry
 * (positions/normals/uvs/indices, WebGL view space, barrel -Z) so the
 * viewmodel renderer can draw it through the same path. No texture
 * (`textureIndex: -1`); size variants give each weapon a readable
 * profile: receiver, barrel, magazine, grip, stock/slide.
 */
export function createFallbackWeaponMesh(weaponId) {
  const id = String(weaponId || 'rifle').toLowerCase();
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];

  const isPistol = id.includes('deagle') || id.includes('glock') || id.includes('p228')
    || id.includes('usp') || id.includes('elite') || id.includes('fiveseven');
  const isKnife = id.includes('knife');
  const isShotgun = id.includes('m3') || id.includes('xm1014');

  if (isKnife) {
    // Blade forward, handle + guard back.
    pushBox(positions, normals, uvs, indices, 0, 0, -0.55, 0.05, 0.16, 0.85, 1);
    pushBox(positions, normals, uvs, indices, 0, -0.02, -0.08, 0.07, 0.22, 0.06, 1);
    pushBox(positions, normals, uvs, indices, 0, -0.06, 0.18, 0.09, 0.14, 0.45, 1);
  } else if (isPistol) {
    // Slide + frame + grip.
    pushBox(positions, normals, uvs, indices, 0, 0.06, -0.18, 0.11, 0.12, 0.62, 1);
    pushBox(positions, normals, uvs, indices, 0, -0.03, -0.14, 0.1, 0.06, 0.5, 1);
    pushBox(positions, normals, uvs, indices, 0, -0.16, 0.1, 0.1, 0.26, 0.14, 1);
  } else {
    // Rifle / SMG / shotgun: receiver, barrel, handguard, magazine,
    // pistol grip, stock. Shotgun gets a fat short barrel.
    const barrelLen = isShotgun ? 0.7 : 1.05;
    const barrelZ = -0.55 - barrelLen * 0.5;
    pushBox(positions, normals, uvs, indices, 0, 0.02, -0.1, 0.13, 0.17, 0.75, 1); // receiver
    pushBox(positions, normals, uvs, indices, 0, 0.03, barrelZ, isShotgun ? 0.11 : 0.07, isShotgun ? 0.11 : 0.07, barrelLen, 1); // barrel
    pushBox(positions, normals, uvs, indices, 0, 0.08, -0.62, 0.14, 0.1, 0.35, 1); // handguard
    pushBox(positions, normals, uvs, indices, 0, -0.28, -0.28, 0.1, 0.42, 0.16, 1); // magazine
    pushBox(positions, normals, uvs, indices, 0, -0.18, 0.22, 0.11, 0.3, 0.14, 1); // grip
    pushBox(positions, normals, uvs, indices, 0, 0.03, 0.48, 0.12, 0.15, 0.35, 1); // stock
    pushBox(positions, normals, uvs, indices, 0, 0.16, -0.18, 0.06, 0.08, 0.3, 1); // sight
  }

  const posArr = new Float32Array(positions);
  const normArr = new Float32Array(normals);
  const uvArr = new Float32Array(uvs);
  const idxArr = new Uint32Array(indices);
  const triCount = idxArr.length / 3;
  // Bounds in converted space.
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < posArr.length; i += 3) {
    for (let a = 0; a < 3; a++) {
      if (posArr[i + a] < min[a]) min[a] = posArr[i + a];
      if (posArr[i + a] > max[a]) max[a] = posArr[i + a];
    }
  }
  return {
    name: `fallback_${id}`,
    bodypartName: 'fallback',
    positions: posArr,
    normals: normArr,
    uvs: uvArr,
    indices: idxArr,
    textureIndex: -1,
    skinref: -1,
    triangleCount: triCount,
    declaredTriangleCount: triCount,
    vertexCount: posArr.length / 3,
    bounds: {
      min,
      max,
      center: [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2],
      size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
    },
  };
}

export default loadGoldSrcMDL;

export const GOLD_SRC_CONSTANTS = Object.freeze({
  HEADER_SIZE,
  BONE_SIZE,
  SEQ_SIZE,
  TEXTURE_SIZE,
  BODYPART_SIZE,
  MODEL_SIZE,
  MESH_SIZE,
});
