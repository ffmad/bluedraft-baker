// Regression for two opt-in textured bindings on the same café GLB
// and an optional initially plain grip.
// Check completed studies independently of the optimizer's preference.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const [table, chair, grip, cloth] = process.argv.slice(2);
if (!chair)
  throw Error('Run node tests/fit-structure.mjs table-result chair-result [grip-result [loom-result]]');
async function study(dir, name) {
  const job = JSON.parse(await readFile(new URL('../fit-examples/' + name + '.json', import.meta.url)));
  const r = JSON.parse(await readFile(resolve(dir, 'report.json')));
  assert.equal(r.input_sha256, job.input_sha256);
  assert.equal(r.reference.sha256, job.photo_sha256);
  assert.deepEqual(r.reference.polygon, job.polygon ?? null);
  assert.deepEqual(r.reference.crop, job.crop);
  assert.equal(r.target.node, job.node);
  assert.equal(r.settings.allow_recolor, job.allow_recolor ?? false);
  assert.equal(r.target.locked, false);
  assert.equal(r.structure.enough_pairs, true);
  assert.equal(r.gpu.backend, 'WebGPU');
  assert.equal(r.baseline_repeat_exact, true);
  assert.equal(r.matte_iou, 1);
  assert.equal(r.primary.outside_peak, 0);
  assert.equal(r.changed.outside_peak, 0);
  return r;
}
const slab = await study(table, 'table');
const seat = await study(chair, 'upholstery');
// Reproduce the adversarial case. If search itself changes, review and
// re-baseline this fixture instead of letting an unrelated failure pass.
for (const split of ['train', 'holdout']) {
  const cost = slab.primary[split];
  assert.ok(cost.before.total - cost.after.total >= 1, 'original scoring must prefer the substitution');
}
assert.equal(slab.structure.lost_structure, true);
assert.equal(slab.structure.added_repeat, true);
assert.equal(slab.decision, 'keep_source');
assert.equal(seat.structure.keep_source, false);
assert.equal(seat.decision, 'review_proposal');
assert.equal(slab.structure_veto, true);
assert.ok(slab.reason_codes.includes('lost_structure') && slab.reason_codes.includes('added_repeat'));
assert.deepEqual(seat.reason_codes, []);
if (grip) {
  const r = await study(grip, 'grip');
  const h = r.primary.holdout;
  assert.ok(h.before.total - h.after.total > 1);
  assert.equal(r.structure_veto, false);
  assert.equal(r.reference_veto, true);
  assert.deepEqual(r.reason_codes, ['missing_features']);
  assert.equal(r.decision, 'keep_source');
  for (const side of ['source_missing', 'candidate_missing'])
    assert.ok(r.reference_check[side].includes('directional_contours'));
  console.log('Rejected a missing reference feature even though the original grip was plain.');
}
if (cloth) {
  const r = JSON.parse(await readFile(resolve(cloth, 'report.json')));
  assert.ok(r.reference_check.observed.includes('regular_spacing'));
  assert.equal(r.structure.corroborated_repeat, true);
  assert.equal(r.decision, 'review_proposal');
  console.log('Kept a strongly corroborated periodic pattern eligible for review.');
}
console.log(
  'Rejected pattern loss and unsupported repeat on stone. Retained the fabric proposal for review.',
);
