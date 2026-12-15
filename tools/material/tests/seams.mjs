// Compare exported finishes on identical smooth shared edges. This checks the
// top mip using bilinear sampling. It does not measure shadows, lower mips,
// disjoint mesh boundaries, unseen hard creases or anisotropic filtering.
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
const sharp = createRequire(import.meta.url)(process.env.MATERIAL_SHARP || 'sharp');
const [, , file, slot] = process.argv;
if (!slot) throw Error('node tests/seams.mjs model.glb "Material name"');
const buf = readFileSync(file),
  end = 20 + buf.readUInt32LE(12),
  doc = JSON.parse(buf.subarray(20, end)),
  bin = buf.subarray(end + 8);
const which = doc.materials.findIndex((m) => m.name === slot),
  mat = doc.materials[which];
assert(mat);
const map = mat.pbrMetallicRoughness.baseColorTexture;
const orm = mat.pbrMetallicRoughness.metallicRoughnessTexture;
const norm = mat.normalTexture;
function data(id) {
  const a = doc.bufferViews[id];
  const start = a.byteOffset || 0;
  return bin.subarray(start, start + a.byteLength);
}
function reader(k) {
  const a = doc.accessors[k],
    view = doc.bufferViews[a.bufferView],
    bin = data(a.bufferView),
    n = { SCALAR: 1, VEC3: 3, VEC2: 2, VEC4: 4 }[a.type],
    size = { 5126: 4, 5125: 4, 5123: 2, 5121: 1 }[a.componentType];
  assert(n && size && !a.sparse);
  return (i) =>
    Array.from({ length: n }, (_, j) => {
      assert(i >= 0 && i < a.count);
      const k = (a.byteOffset || 0) + (view.byteStride || size * n) * i + size * j;
      return a.componentType === 5126 ? bin.readFloatLE(k) : bin.readUIntLE(k, size);
    });
}
async function sampler(t, colour) {
  assert.equal(t.texCoord, map.texCoord);
  assert(!t.extensions?.KHR_texture_transform);
  const b = data(doc.images[doc.textures[t.index].source].bufferView);
  const {
    data: image,
    info: { width: n, height, channels },
  } = await sharp(b).raw().toBuffer({ resolveWithObject: true });
  assert.equal(n, height);
  assert.equal(channels, 3);
  const f = Array.from({ length: 256 }, (_, i) =>
    !colour ? i / 255 : i <= 10 ? i / 255 / 12.92 : ((i / 255 + 0.055) / 1.055) ** 2.4,
  );
  const texel = (x, y, k) => f[image[3 * ((((y % n) + n) % n) * n + (((x % n) + n) % n)) + k]];
  return ([u, v]) => {
    const x = u * n - 0.5,
      y = v * n - 0.5,
      ix = Math.floor(x),
      iy = Math.floor(y),
      s = x - ix,
      t = y - iy;
    return [0, 1, 2].map(
      (c) =>
        ((1 - s) * texel(ix, iy, c) + s * texel(ix + 1, iy, c)) * (1 - t) +
        ((1 - s) * texel(ix, iy + 1, c) + s * texel(ix + 1, iy + 1, c)) * t,
    );
  };
}
const [readColor, readNormal, readOrm] = await Promise.all([
  sampler(map, true),
  sampler(norm, false),
  sampler(orm, false),
]);
const dot = (x, y) => x.reduce((s, v, i) => s + v * y[i], 0);
const cross = ([x, y, z], [a, b, c]) => [y * c - z * b, z * a - x * c, x * b - y * a];
const unit = (v) => {
  let l = Math.hypot(...v);
  return v.map((x) => x / l);
};
const at = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t);
const srgb = (x) => 255 * (x <= 0.0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - 0.055);
function sample([a, b], t) {
  const uv = at(a.uv, b.uv, t),
    n = unit(at(a.n, b.n, t)),
    tangent = unit(at(a.t, b.t, t).slice(0, 3)),
    v = cross(n, tangent);
  const [x, y, z] = readNormal(uv).map((q) => 2 * q - 1),
    strength = norm.scale ?? 1;
  const surface = unit(n.map((val, i) => val * z + strength * (tangent[i] * x + v[i] * a.t[3] * y)));
  return [readColor(uv).map(srgb), surface, readOrm(uv)];
}
const bag = [],
  hash = createHash('sha256');
let holes = 0,
  hard = 0,
  count = 0;
for (const mesh of doc.meshes)
  for (const p of mesh.primitives) {
    if (p.material !== which) continue;
    const pos = reader(p.attributes.POSITION),
      tn = reader(p.attributes.TANGENT),
      vn = reader(p.attributes.NORMAL),
      uv = reader(p.attributes['TEXCOORD_' + (map.texCoord || 0)]),
      ix = reader(p.indices);
    const edges = new Map();
    for (let k = 0; k < doc.accessors[p.indices].count; k += 3) {
      const tri = [0, 1, 2].map((j) => ix(k + j)[0]);
      for (let i = 0; i < 3; i++) {
        const pair = [tri[i], tri[(i + 1) % 3]].map((id) => ({ id, pos: pos(id) }));
        const key = ([x, y, z]) => [x, y, z].join('/');
        if (key(pair[0].pos) > key(pair[1].pos)) pair.reverse();
        const id = pair.map((v) => key(v.pos)).join('|');
        const list = edges.get(id) || [];
        list.push(pair);
        edges.set(id, list);
      }
    }
    for (const [id, entries] of edges) {
      if (entries.length !== 2) {
        holes++;
        continue;
      }
      if (entries[0].every((v, i) => v.id === entries[1][i].id)) continue;
      const [a, b] = entries.map((pair) => pair.map(({ id }) => ({ n: vn(id), uv: uv(id), t: tn(id) })));
      if (a.some(({ n }, i) => dot(n, b[i].n) < 0.999)) {
        hard++;
        continue;
      }
      const L = Math.hypot(...entries[0][0].pos.map((x, i) => x - entries[0][1].pos[i]));
      if (L < 1e-10) continue;
      hash.update(id + ';');
      count++;
      for (const t of [0.125, 0.375, 0.625, 0.875]) {
        const [c0, n0, m0] = sample(a, t),
          [c1, n1, m1] = sample(b, t);
        bag.push([
          L / 4,
          c0.reduce((z, c, i) => z + Math.abs(c - c1[i]), 0) / 3,
          (Math.acos(Math.max(-1, Math.min(1, dot(n0, n1)))) * 180) / Math.PI,
          Math.abs(m0[1] - m1[1]) * 255,
          Math.abs(m0[2] - m1[2]) * 255,
        ]);
      }
    }
  }
assert(count);
const length = bag.reduce((v, x) => v + x[0], 0);
function stats(i) {
  const mean = bag.reduce((v, x) => v + x[i] * x[0], 0) / length;
  bag.sort((a, b) => a[i] - b[i]);
  const percentile = (t) => {
    let w = 0;
    for (const s of bag) {
      w += s[0];
      if (w >= length * t) return s[i];
    }
  };
  return { mean, p50: percentile(0.5), p95: percentile(0.95), p99: percentile(0.99), max: bag.at(-1)[i] };
}
console.log(
  JSON.stringify(
    {
      slot,
      sha256: createHash('sha256').update(buf).digest('hex'),
      edge_set: hash.digest('hex'),
      count,
      excluded: { boundary_or_nonmanifold: holes, hard },
      samples: bag.length,
      weight: 'local edge length',
      rgb8: stats(1),
      normal_degrees: stats(2),
      roughness8: stats(3),
      metal8: stats(4),
    },
    null,
    2,
  ),
);
