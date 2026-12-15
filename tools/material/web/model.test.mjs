import { make, turnedSample } from './fixture.mjs';
import test from 'node:test';
import { strict as assert } from 'node:assert';
import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { describeSource, indexParts, validateSetup } from './object-plan.mjs';
import { materialEngine } from './engine.mjs';
const kernel =
  process.env.MATERIAL_WASM ??
  new URL('target/wasm32-unknown-unknown/release/bluedraft_material_web.wasm', import.meta.url);
const api = await materialEngine(await readFile(kernel));
const sha = (b) => createHash('sha256').update(b).digest('hex');
const binding = {
  material: 'Sample 1',
  panels: false,
  detail_only: false,
  normal_scale: 0.67,
  recipe: {
    ...JSON.parse(await readFile(new URL('../examples/selvedge.json', import.meta.url), 'utf8')),
    resolution: 128,
    math: 'portable-v1',
  },
};
const source = make(),
  input_sha256 = sha(new Uint8Array(source));
const plan = {
  format: 'bluedraft.material-setup',
  version: 1,
  resolution: 128,
  samples: 4,
  bindings: [binding],
  input_sha256,
};
const bake = (src, b = binding) => api.model(src, { mode: 'dress', bindings: [{ ...b, samples: 4 }] });
test('offline preflight refuses invalid, external and compressed assets', () => {
  assert.throws(() => describeSource(new ArrayBuffer(19)), /32 MiB/);
  for (const edit of [
    (r) => (r.buffers[0].uri = 'local.bin'),
    (r) => (r.images = [{ uri: 'map.png' }]),
    (r) => (r.extensionsUsed = ['EXT_meshopt_compression']),
    (r) => r.scenes.push({}),
    (r) => (r.accessors[0].count = 3_000_001),
  ])
    assert.throws(() => describeSource(make(edit)));
  assert.equal(
    describeSource(make((r) => r.materials.push({ ...r.materials[0] })))[0].reason,
    'duplicate name',
  );
});
test('binding validation checks the exact source and all user options', () => {
  const check = (p, opts = {}) =>
    validateSetup(p, input_sha256, [{ name: 'Sample 1', auto: true, ...opts }], api.check);
  assert.deepEqual(check(plan), plan);
  for (const patch of [
    { input_sha256: '0'.repeat(64) },
    { resolution: 5000 },
    { format: 'material-plan' },
    { samples: 3 },
    { bindings: [] },
    { bindings: [binding, binding] },
    { garbage: 42 },
  ])
    assert.throws(() => check({ ...plan, ...patch }));
  for (const opt of [{ alpha: true }, { auto: false }, { reason: 'unlit' }])
    assert.throws(() => check(plan, opt));
  assert.throws(
    () => check({ ...plan, bindings: [{ ...binding, recipe: { ...binding.recipe, math: 'native' } }] }),
    /portable/,
  );
});
test('WebAssembly fits a 250 mm sample, bakes portable maps and preserves source', () => {
  const fit = api.model(source, { mode: 'measure' });
  assert.equal(fit.report.input_sha256, input_sha256);
  assert.ok(fit.report.materials[0].auto);
  const { glb, report } = bake(source);
  assert.equal(sha(glb), report.output_sha256);
  assert.equal(report.input_sha256, input_sha256);
  assert.equal(report.bindings.length, 1);
  const pack = api.bundle(binding.recipe, { samples: 4 });
  for (const k of ['albedo.png', 'orm.png', 'normal.png'])
    assert.ok(Buffer.from(glb).includes(pack.maps[k]), 'shared map ' + k);
  assert.equal(sha(bake(source).glb), sha(glb));
  const changed = bake(source, { ...binding, panels: true });
  assert.notEqual(sha(changed.glb), sha(glb));
  assert.equal(sha(new Uint8Array(source)), input_sha256);
});
test('worker enforces alpha, duplicate and recipe checks without the UI', () => {
  const cutout = make((r) => (r.materials[0].alphaMode = 'MASK'));
  assert.throws(() => bake(cutout), /alpha/);
  assert.ok(bake(cutout, { ...binding, detail_only: true }).glb.length);
  const opts = { ...binding, samples: 1 };
  assert.throws(() => api.model(source, { mode: 'dress', bindings: [opts, opts] }), /duplicate/);
  assert.throws(
    () => bake(source, { ...binding, recipe: { ...binding.recipe, resolution: 2048 } }),
    /1024/,
  );
  assert.throws(
    () => bake(source, { ...binding, recipe: { ...binding.recipe, math: 'native' } }),
    /portable/,
  );
});

test('isolated finish with identical node names retains the sibling, coordinates and transform', () => {
  const src = make((r) => {
    r.nodes[0].name = 'leg';
    r.nodes.push({ mesh: 0, name: 'leg', translation: [1, 0, 0] });
    r.scenes[0].nodes.push(1);
  });
  const args = api.model(src, { mode: 'measure' }).report;
  const rows = indexParts(args.materials, describeSource(src));
  assert.equal(rows.length, 3);
  const isolated = { ...binding, material: rows[2].name, part: rows[2].part };
  const paired = { ...plan, version: 2, input_sha256: args.input_sha256, bindings: [isolated] };
  assert.deepEqual(isolated.part, { source: 'Sample 1', node: 1 });
  assert.equal(validateSetup(paired, args.input_sha256, rows, api.check), paired);
  for (const p of [
    { ...paired, version: 1 },
    { ...paired, bindings: [binding] },
    { ...paired, bindings: [{ ...isolated, part: rows[1].part }] },
  ])
    assert.throws(() => validateSetup(p, args.input_sha256, rows, api.check));
  const result = bake(src, isolated);
  const bytes = Buffer.from(result.glb);
  const gltf = JSON.parse(bytes.subarray(20, 20 + bytes.readUInt32LE(12)));
  assert.deepEqual(result.report.bindings[0].part, isolated.part);
  assert.equal(gltf.nodes[1].mesh, 1);
  assert.equal(gltf.nodes[0].mesh, 0);
  assert.deepEqual(gltf.nodes[1].translation, [1, 0, 0]);
  assert.equal(gltf.meshes[0].primitives[0].material, 0);
  assert.equal(gltf.meshes[1].primitives[0].material, 1);
  assert.deepEqual(gltf.meshes[0].primitives[0].attributes, gltf.meshes[1].primitives[0].attributes);
  assert.equal(gltf.materials[0].pbrMetallicRoughness, undefined);
  assert.throws(() => bake(src, { ...isolated, part: { node: 23, source: 'Sample 1' } }), /scene/);
  assert.throws(() => bake(src, { ...isolated, material: 'Sample 1' }), /collides/);
});

test('a curved wrap is explicit, checked and baked into a new physical atlas', () => {
  const wrap = { ...binding, panels: true, wrap: true };
  const setup = { ...plan, version: 2, bindings: [wrap] };
  const validate = (s) => validateSetup(s, input_sha256, [{ name: 'Sample 1', auto: true }], api.check);
  assert.equal(validate(setup), setup);
  assert.throws(() => validate({ ...setup, version: 1 }));
  assert.throws(() => validate({ ...setup, bindings: [{ ...wrap, panels: false }] }));
  assert.throws(() => bake(source, { ...wrap, panels: false }));
  const result = bake(source, wrap);
  const { atlas } = result.report.bindings[0].panels;
  assert.equal(atlas.resolution, 512);
  assert.equal(atlas.raster.overlap_pixels, 0);
  assert.equal(atlas.raster.subpixel_charts, 0);
  assert.equal(atlas.charts, 1);
  assert.ok(atlas.pixels_per_mm > 1 && atlas.raster.covered_pixels > 1e5);
  assert.equal(sha(bake(source, wrap).glb), sha(result.glb));
  assert.equal(sha(new Uint8Array(source)), input_sha256);
});

test(
  'native and browser pack a symmetrical turned surface byte for byte',
  { skip: !process.env.MATERIAL_CLI },
  async (t) => {
    const { mkdtemp, writeFile, rm } = await import('node:fs/promises');
    const { tmpdir } = await import('node:os');
    const { join, resolve } = await import('node:path');
    const { execFileSync } = await import('node:child_process');
    const dir = await mkdtemp(join(tmpdir(), 'material-turned-'));
    t.after(() => rm(dir, { recursive: true, force: true }));
    const opts = { ...binding, panels: true, wrap: true };
    for (const n of [64, 96, 128]) {
      const bytes = new Uint8Array(turnedSample(n));
      const job = { ...plan, version: 2, bindings: [opts], input_sha256: sha(bytes) };
      const path = join(dir, 'setup.json'),
        file = join(dir, 'turned.glb'),
        out = join(dir, String(n));
      await writeFile(path, JSON.stringify(job));
      await writeFile(file, bytes);
      execFileSync(resolve(process.env.MATERIAL_CLI), ['finish', path, '--input', file, '--out', out]);
      const expected = await readFile(join(out, 'model.glb'));
      assert.equal(sha(bake(bytes, opts).glb), sha(expected), 'circular profile, segments ' + n);
    }
  },
);

test(
  'optional real model uses the same UV chart order and bytes on both targets',
  { skip: !(process.env.MATERIAL_CLI && process.env.MATERIAL_SOURCE && process.env.MATERIAL_SETUP) },
  async (t) => {
    const { mkdtemp, rm } = await import('node:fs/promises');
    const { tmpdir } = await import('node:os');
    const { join, resolve } = await import('node:path');
    const { execFileSync } = await import('node:child_process');
    const dir = await mkdtemp(join(tmpdir(), 'material-pair-'));
    t.after(() => rm(dir, { recursive: true, force: true }));
    const src = resolve(process.env.MATERIAL_SOURCE),
      path = resolve(process.env.MATERIAL_SETUP),
      out = join(dir, 'native');
    const job = JSON.parse(await readFile(path, 'utf8'));
    const bytes = await readFile(src);
    assert.equal(sha(bytes), job.input_sha256);
    const bindings = job.bindings.map((b) => ({
      ...b,
      samples: job.samples,
      recipe: { ...b.recipe, resolution: job.resolution },
    }));
    const { glb } = api.model(bytes, { mode: 'dress', bindings });
    execFileSync(resolve(process.env.MATERIAL_CLI), ['finish', path, '--input', src, '--out', out]);
    assert.equal(sha(glb), sha(await readFile(join(out, 'model.glb'))));
  },
);
