import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { compileFamily, readFamily, tuneFamily } from './family.mjs';
import { materialEngine } from './engine.mjs';
const read = async (path) =>
  JSON.parse(await readFile(new URL('../' + path + '.json', import.meta.url), 'utf8'));
const engine = await materialEngine(
  await readFile(
    process.env.MATERIAL_WASM ??
      new URL('target/wasm32-unknown-unknown/release/bluedraft_material_web.wasm', import.meta.url),
  ),
);
const kiln = await read('families/kiln'),
  base = await read('examples/ash-glaze');
test('family compiler never writes to the source, and produces ordinary portable recipes', async () => {
  for (const name of ['kiln', 'velours', 'timber']) {
    const spec = await read('families/' + name);
    const input = [await read('examples/' + spec.base)];
    const before = structuredClone([spec, input]);
    const { info, presets } = compileFamily(spec, input, engine.check);
    assert.deepEqual(before, [spec, input]);
    assert.equal(presets.length, spec.presets.length);
    for (const [i, preset] of presets.entries()) {
      const r = preset.recipe;
      assert.equal(r.math, 'portable-v1');
      assert.equal(engine.check(r), true);
      assert.deepEqual(
        info.dials.map((d) => readFamily(r, d)),
        spec.presets[i].values,
      );
      const clone = structuredClone(r);
      clone.layers.reverse();
      for (const d of info.dials) {
        tuneFamily(clone, d, 31);
        assert.equal(readFamily(clone, d), 31);
      }
      assert.equal(clone.seed, r.seed);
    }
  }
});
test('manual edits outside the linked range retain a distinct custom state', () => {
  const { info, presets } = compileFamily(kiln, [base], engine.check);
  const r = structuredClone(presets[0].recipe);
  const dial = info.dials.find((d) => d.label === 'Crazing');
  r.layers.find((l) => l.id === 'crazing').opacity = 0.1;
  assert.equal(readFamily(r, dial), null);
  tuneFamily(r, dial, 0);
  assert.equal(readFamily(r, dial), 0);
  for (const id of ['pooled', 'crazing', 'secondary'])
    assert.equal(r.layers.find((l) => l.id === id).opacity, 0);
});
test('unknown paths, invalid presets, overlapping dials and unsafe combinations fail before publication', () => {
  for (const mutate of [
    (s) => (s.script = 'no'),
    (s) => s.version++,
    (s) => (s.base = 'missing'),
    (s) => (s.name = '<tag>'),
    (s) => s.presets[0].values.pop(),
    (s) => (s.presets[0].values[0] = -1),
    (s) => (s.presets[1].name = s.presets[0].name),
    (s) => (s.presets[0].paint.missing = '#aabbcc'),
    (s) => (s.dials[0].bind = { '__proto__.field.x': [0, 10] }),
    (s) => (s.dials[0].bind = { 'base.missing': [0, 1] }),
    (s) => (s.dials[1].bind = s.dials[0].bind),
    (s) => (s.dials[0].bind = { 'iron.field.diameter_mm': [0.19, 12] }),
    // Each end independently fits the original. The simultaneous extremes do not.
    (s) => {
      s.dials[0].bind = { 'kiln.field.low': [0.2, 0.7] };
      s.dials[1].bind = { 'kiln.field.high': [0.6, 0.9] };
    },
  ]) {
    const spec = structuredClone(kiln);
    mutate(spec);
    assert.throws(() => compileFamily(spec, [base], engine.check));
  }
  assert.equal({}.x, undefined);
});

test('pebbled grain keeps shoulders on the same cells at each dial value and separates polish from relief', async () => {
  const family = await read('families/pebbled-grain');
  const { info, presets } = compileFamily(family, [], engine.check);
  assert.deepEqual(
    presets.map((p) => p.recipe.name),
    ['graphite', 'saddle', 'sea-glass'],
  );
  for (const [i, p] of presets.entries()) {
    const recipe = structuredClone(p.recipe);
    const layer = (id) => recipe.layers.find((l) => l.id === id);
    assert.deepEqual(
      info.dials.map((d) => readFamily(recipe, d)),
      family.presets[i].values,
    );
    const cells = ['crowns', 'shoulders', 'creases'].map(layer);
    for (const amount of [0, 37, 100]) {
      for (const dial of info.dials) {
        const before = recipe.layers.map((l) => l.relief_mm);
        tuneFamily(recipe, dial, amount);
        // A descending range can encode its lower endpoint as IEEE -0.
        assert.ok(readFamily(recipe, dial) === amount);
        if (dial.label === 'Polish')
          assert.deepEqual(
            recipe.layers.map((l) => l.relief_mm),
            before,
          );
        assert.equal(engine.check(recipe), true);
      }
      assert.equal(recipe.seed, p.recipe.seed);
      for (const c of cells) {
        assert.equal(c.field.kind, 'cells');
        assert.ok(c.field_key);
        assert.equal(c.field_key, cells[0].field_key);
        assert.equal(c.field.scale_mm, cells[0].field.scale_mm);
        assert.equal(c.field.warp, cells[0].field.warp);
      }
      assert.ok(cells[2].field.edge_mm < cells[1].field.edge_mm);
      assert.ok(cells[0].relief_mm > 0 && cells[1].relief_mm < 0 && cells[2].relief_mm < 0);
    }
  }
});
