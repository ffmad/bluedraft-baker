// Optional standalone QA of a dress result. Requires only Node.
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';

const [, , original, finished, report] = process.argv;
if (!report) throw Error('node tests/preservation.mjs source.glb copy.glb dress-receipt.json');
const sha = (buf) => createHash('sha256').update(buf).digest('hex');
function open(file) {
  const data = readFileSync(file);
  assert.equal(data.readUInt32LE(8), data.length);
  const end = 20 + data.readUInt32LE(12);
  const root = JSON.parse(data.subarray(20, end));
  const bin = data.subarray(end + 8);
  function array(i) {
    const a = root.accessors[i];
    assert(a && !a.sparse);
    const view = root.bufferViews[a.bufferView];
    const width =
      { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 }[a.type] *
      { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 }[a.componentType];
    assert(width > 0);
    const start = (view.byteOffset || 0) + (a.byteOffset || 0);
    const stride = view.byteStride || width;
    const at = (i) => {
      assert(i >= 0 && i < a.count);
      return start + i * stride;
    };
    return {
      a,
      width,
      read: (i) => bin.subarray(at(i), at(i) + width),
      number: (i) => bin.readUIntLE(at(i), width),
    };
  }
  function draw(p) {
    if (p.indices === undefined)
      return { count: root.accessors[p.attributes.POSITION].count, at: (i) => i };
    const indices = array(p.indices);
    return { count: indices.a.count, at: indices.number };
  }
  return { data, root, bin, array, draw };
}
const old = open(original),
  next = open(finished),
  r = JSON.parse(readFileSync(report));
assert.equal(r.version, 1);
if (r.format === 'bluedraft.material-model-receipt' || r.format === 'bluedraft.material-finish') {
  assert.equal(r.output_sha256, sha(next.data));
  assert.equal(r.original_bin_sha256, sha(old.bin));
  assert.equal(r.original_bin_bytes, old.bin.length);
} else {
  assert.equal(r.format, 'bluedraft.material-plan-receipt');
  assert.equal(r.written, true);
}
assert.equal(sha(old.data), r.input_sha256);
assert.equal(next.data.length, r.output_bytes);
assert(next.bin.subarray(0, old.bin.length).equals(old.bin));
// Expected edits, derived from the original per-node assignments rather than
// trusting the exported primitive IDs. Reuse of original accessors and mesh
// isolation are checked independently of the implementation's allocation order.
const scoped = r.bindings.filter((b) => b.part),
  originalCount = old.root.materials.length;
const meshOrigins = new Map(old.root.meshes.map((_, i) => [i, i]));
const expected = new Map();
for (const { part, material, material_index } of scoped) {
  assert.ok(material_index >= originalCount);
  const source = part.slot ?? old.root.materials.findIndex((v) => v.name === part.source);
  assert.equal(old.root.materials[source].name, part.source);
  assert.ok(source >= 0);
  const slot = old.root.nodes[part.node].mesh;
  const target = next.root.nodes[part.node].mesh;
  assert.ok(target === slot || (target >= old.root.meshes.length && target < next.root.meshes.length));
  if (meshOrigins.has(target)) assert.equal(meshOrigins.get(target), slot);
  meshOrigins.set(target, slot);
  assert.ok(old.root.meshes[slot].primitives.some((p) => p.material === source));
  const key = part.node + '-' + source;
  assert.ok(!expected.has(key));
  expected.set(key, material_index);
  assert.equal(next.root.materials[material_index].name, material);
  assert.ok(!old.root.materials[material_index]);
  old.root.materials[material_index] = { ...old.root.materials[source], name: material };
}
if (scoped.length) {
  assert.equal(next.root.nodes.length, old.root.nodes.length);
  assert.equal(next.root.meshes.length, meshOrigins.size);
  const original = old.root.meshes;
  const equivalent = Array.from({ length: meshOrigins.size }, (_, i) =>
    structuredClone(original[meshOrigins.get(i)]),
  );
  for (const [id, node] of old.root.nodes.entries()) {
    if (node.mesh == null) continue;
    const ref = next.root.nodes[id].mesh;
    const src = original[node.mesh];
    if (!scoped.some((v) => v.part.node === id)) assert.equal(ref, node.mesh);
    node.mesh = ref;
    for (const [j, p] of src.primitives.entries()) {
      const material = expected.get(id + '-' + p.material) ?? p.material;
      assert.equal(next.root.meshes[ref].primitives[j].material, material, 'changed unrelated node ' + id);
      if (material !== undefined) equivalent[ref].primitives[j].material = material;
    }
  }
  old.root.meshes = equivalent;
}
for (const key of ['nodes', 'scenes', 'scene', 'animations', 'asset', 'extensions', 'cameras', 'skins'])
  assert.deepEqual(next.root[key], old.root[key], key);
for (const key of ['textures', 'images', 'samplers', 'accessors', 'bufferViews']) {
  const prefix = old.root[key] || [];
  assert.deepEqual(next.root[key]?.slice(0, prefix.length) || [], prefix, key);
}
const byMaterial = new Map(r.bindings.map((info) => [info.material_index, info]));
assert.equal(old.root.materials.length, next.root.materials.length);
for (const [index, m] of old.root.materials.entries()) {
  const n = next.root.materials[index],
    binding = byMaterial.get(index);
  if (!binding) assert.deepEqual(m, n);
  for (const key of [
    'name',
    'alphaMode',
    'alphaCutoff',
    'doubleSided',
    'extensions',
    'occlusionTexture',
    'emissiveTexture',
    'emissiveFactor',
  ])
    assert.deepEqual(m[key], n[key], key);
  if (binding?.detail_only)
    for (const key of ['baseColorFactor', 'baseColorTexture'])
      assert.deepEqual(m.pbrMetallicRoughness?.[key], n.pbrMetallicRoughness?.[key], key);
}
let reindexedPrimitives = 0,
  verifiedCorners = 0;
assert.equal(old.root.meshes.length, next.root.meshes.length);
for (const [i, m] of old.root.meshes.entries()) {
  const other = next.root.meshes[i];
  assert.equal(m.name, other.name);
  assert.equal(m.primitives.length, other.primitives.length);
  for (const [j, p] of m.primitives.entries()) {
    const q = other.primitives[j],
      binding = byMaterial.get(p.material);
    if (!binding?.panels) {
      assert.deepEqual(p, q);
      continue;
    }
    assert.equal(p.mode, q.mode);
    assert.equal(p.material, q.material);
    assert.equal(typeof q.attributes['TEXCOORD_' + binding.uv_channel], 'number');
    const a = old.draw(p),
      b = next.draw(q);
    assert.equal(a.count, b.count);
    const streams = Object.entries(p.attributes)
      .filter(([k]) => k !== 'TANGENT')
      .map(([k, id]) => {
        const u = old.array(id),
          v = next.array(q.attributes[k]);
        for (const field of ['componentType', 'normalized', 'type']) assert.equal(u.a[field], v.a[field]);
        return [k, u.read, v.read];
      });
    for (let k = 0; k < a.count; k++) {
      const x = a.at(k),
        y = b.at(k);
      for (const [attr, u, v] of streams)
        if (!u(x).equals(v(y))) throw Error('changed ' + attr + ' in ' + m.name + ' at corner ' + k);
    }
    reindexedPrimitives++;
    verifiedCorners += a.count;
  }
}
console.log(
  JSON.stringify(
    {
      original: r.input_sha256,
      copy: sha(next.data),
      prefix: sha(old.bin),
      meshes: old.root.meshes.length,
      isolated: scoped.length,
      animations: (old.root.animations || []).length,
      materials: old.root.materials.length,
      reindexedPrimitives,
      verifiedCorners,
    },
    null,
    2,
  ),
);
