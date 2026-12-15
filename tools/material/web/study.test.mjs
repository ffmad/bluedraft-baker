import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { isStudy, makeStudy, readStudy, checkMotion } from './study.mjs';

// The envelope is independent of geometry. model.test.mjs covers model ingestion.
const model = new Uint8Array([0, 7, 128, 255]).buffer;
const setup = {
  input_sha256: createHash('sha256').update(new Uint8Array(model)).digest('hex'),
  bindings: [{ material: 'cuillère / 抹茶 <b>' }],
};
const view = {
  eye: [1, 0, 1],
  target: [0, 0, 0],
  aspect: 1.5,
  track: true,
  solo: false,
  active: setup.bindings[0].material,
  preview: 320,
  clip: 0,
  seconds: 1.5,
};
test('closing and reopening preserves binary data and the paused camera', async () => {
  const bytes = await (await makeStudy(model, setup, view)).arrayBuffer();
  assert.ok(isStudy(bytes));
  assert.deepEqual(await readStudy(bytes), { model, setup, view });
  assert.deepEqual(await readStudy(await (await makeStudy(model, setup)).arrayBuffer()), {
    model,
    setup,
    view: null,
  });
  checkMotion(view, [{ duration: 1.5 }]);
  assert.throws(() => checkMotion(view, []));
  assert.throws(() => checkMotion(view, [{ duration: 1 }]));
});
test('source and metadata have independent integrity checks', async () => {
  await assert.rejects(makeStudy(new Uint8Array([0]).buffer, setup), /model differs/);
  const bytes = await (await makeStudy(model, setup, view)).arrayBuffer();
  for (const i of [0, 11, 26, 48, 85, bytes.byteLength - 1]) {
    const copy = new Uint8Array(bytes.slice(0));
    copy[i] ^= 255;
    await assert.rejects(readStudy(copy.buffer));
    await assert.rejects(readStudy(bytes.slice(0, i)));
  }
  await assert.rejects(makeStudy(model, { ...setup, big: 'x'.repeat(2 * 1024 ** 2) }), /two MiB/);
});
test('pose data cannot reference an unassigned surface or impossible clip', async () => {
  for (const change of [
    { target: view.eye },
    { eye: [0, Infinity, 1] },
    { active: 'x' },
    { clip: -1 },
    { seconds: -1 },
    { solo: 1 },
    { preview: 4096 },
    { aspect: 0 },
    { path: './arbitrary' },
  ]) {
    await assert.rejects(makeStudy(model, setup, { ...view, ...change }), /camera/);
  }
});
