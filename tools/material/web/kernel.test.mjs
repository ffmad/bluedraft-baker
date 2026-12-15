import assert from 'node:assert/strict';
import test from 'node:test';
import { readFile, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { tmpdir } from 'node:os';
import { materialEngine } from './engine.mjs';
import { archiveBundle } from './zip.mjs';
const kernel =
  process.env.MATERIAL_WASM ??
  new URL('target/wasm32-unknown-unknown/release/bluedraft_material_web.wasm', import.meta.url);
const decoded = (v) => JSON.parse(new TextDecoder().decode(v));
const engine = await materialEngine(await readFile(kernel));
const sample = async (name, size) => ({
  ...decoded(await readFile(new URL('../examples/' + name + '.json', import.meta.url))),
  resolution: size,
});
const sha = (b) => createHash('sha256').update(b).digest('hex');
test('standalone Rust worker, strict recipe validation and native-only limits', async () => {
  const r = await sample('selvedge', 64);
  assert(engine.check(r));
  assert.throws(() => engine.preview({ ...r, hue: 1 }), /unknown field/);
  assert.throws(() => engine.check({ ...r, math: 'native' }), /portable/);
  assert.throws(() => engine.check({ ...r, name: 'hello/..' }), /invalid/);
  assert.throws(() => engine.preview(r, { samples: 5 }), /samples/);
  assert.throws(() => engine.check(r, { only: 'missing' }), /solo/);
  const big = { ...r, resolution: 4096 };
  assert(engine.check(big));
  assert.throws(() => engine.bundle(big), /CLI/);
  assert(engine.check(r));
});
test('raw previews and height bytes survive memory growth, masks track the covering field', async () => {
  const r = await sample('ash-glaze', 65);
  const a = engine.preview(r, { samples: 4 });
  const snap = structuredClone(a);
  const masks = Object.keys(a.maps).filter((k) => k.startsWith('masks/'));
  assert.equal(masks.length, r.layers.length);
  assert.equal(a.maps['height.png'].length, r.resolution ** 2 * 2);
  const zh = new DataView(
    a.maps['height.png'].buffer,
    a.maps['height.png'].byteOffset,
    r.resolution ** 2 * 2,
  );
  const vals = Array.from({ length: r.resolution ** 2 }, (_, i) => zh.getUint16(i * 2, false));
  assert.equal(Math.min(...vals), 0);
  assert.equal(Math.max(...vals), 65535);
  const b = engine.preview({ ...r, resolution: 260 });
  assert.equal(b.maps['normal.png'].length, 260 ** 2 * 3);
  for (const [k, raw] of Object.entries(a.maps)) assert.deepEqual(raw, snap.maps[k]);
  r.layers[0].opacity = 0;
  const z = engine.preview(r, { samples: 4 });
  assert(z.maps[masks[0]].every((b) => b === 0));
  assert.notEqual(sha(a.maps['albedo.png']), sha(z.maps['albedo.png']));
});
test('archives contain complete byte-verified bundles, no free paths', async () => {
  const r = await sample('old-brass', 82);
  const { maps, range } = engine.bundle(r, { samples: 4 });
  const m = decoded(maps['manifest.json']);
  assert.equal(m.seed, r.seed);
  assert.deepEqual(m.height_range_mm.map(Math.fround), range);
  assert.equal(decoded(maps['recipe.json']).math, 'portable-v1');
  for (const asset of [m.recipe, ...Object.values(m.masks), ...Object.values(m.maps)]) {
    assert.equal(asset.sha256, sha(maps[asset.path]));
    assert.equal(asset.bytes, maps[asset.path].length);
  }
  const zip = archiveBundle(maps);
  assert.equal(zip.type, 'application/zip');
  assert.deepEqual(
    await zip.arrayBuffer(),
    await archiveBundle(engine.bundle(r, { samples: 4 }).maps).arrayBuffer(),
  );
  assert.throws(() => archiveBundle({ ...maps, '../bad.png': new Uint8Array(1) }), /filename/);
  assert.throws(() => archiveBundle({}), /Incomplete/);
});
test(
  'ordinary CLI reproduces WebAssembly ZIPs after extraction',
  { skip: !process.env.MATERIAL_CLI },
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'material-cross-'));
    t.after(() => rm(root, { recursive: true, force: true }));
    for (const [name, n, samples] of [
      ['breccia', 211, 1],
      ['ink-velvet', 79, 4],
      ['old-brass', 129, 1],
      ['leaf-fall', 107, 4],
      ['honey-oak', 257, 4],
      ['selvedge', 113, 4],
      ['ash-glaze', 512, 1],
      ...[
        'ink-velvet',
        'old-brass',
        'leaf-fall',
        'selvedge',
        'breccia',
        'breccia-cut',
        'riverbed',
        'weathered-flagstone',
        'honey-oak',
      ].map((name) => [name, 512, 1]),
    ]) {
      const r = await sample(name, n);
      const archive = archiveBundle(engine.bundle(r, { samples }).maps);
      const part = name + '-' + n + '-' + samples;
      const p = join(root, part + '.zip'),
        out = join(root, part);
      await writeFile(p, new Uint8Array(await archive.arrayBuffer()));
      execFileSync('unzip', ['-qq', p, '-d', out]);
      const report = execFileSync(resolve(process.env.MATERIAL_CLI), ['verify', out, '--reproduce'], {
        encoding: 'utf-8',
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      assert.match(report, /reproduced/);
      await rm(out, { recursive: true });
      await rm(p);
    }
  },
);
