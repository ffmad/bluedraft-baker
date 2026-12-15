// Offline integration check for a recorded native fit, including the web
// editor's real deserializer. Does not require Chrome or access to a server.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { readStudy } from '../web/study.mjs';
import { describeSource, indexParts, validateSetup } from '../web/object-plan.mjs';

const [jobPath, dir] = process.argv.slice(2);
if (!dir) throw Error('Run node tests/fit-report.mjs job.json new-fit-folder');
const sha = (b) => createHash('sha256').update(b).digest('hex');
const source = (p) => readFile(resolve(dirname(jobPath), p));
const data = (p) => readFile(resolve(dir, p));
const json = async (p) => JSON.parse(await data(p));
const raw = await readFile(jobPath);
const job = JSON.parse(raw);
const report = await json('report.json');
assert.equal(report.format, 'bluedraft.material-fit-report');
assert.equal(report.version, 1);
assert.equal(sha(raw), report.job_sha256);
const original = await source(job.model);
assert.equal(sha(original), report.input_sha256);
assert.equal(sha(await source(job.photo)), report.reference.sha256);
if (job.mask) assert.equal(sha(await source(job.mask)), report.reference.mask_sha256);
for (const [p, digest] of Object.entries(report.evidence_sha256)) {
  assert.match(p, /^(?:proposal\/(?:plate-01\/)?)?[a-z0-9-]+\.(?:png|html|json)$/);
  assert.equal(sha(await data(p)), digest, p);
}
const packed = await data('proposal.bdmaterial');
assert.equal(sha(packed), report.study_sha256);
const { model, setup, view } = await readStudy(Uint8Array.from(packed).buffer);
assert.equal(sha(Buffer.from(model)), report.input_sha256);
assert.deepEqual(setup, await json('proposal/setup.json'));
assert.deepEqual(view.eye, report.view.eye);
assert.deepEqual(view.target, report.view.center);
assert.equal(view.active, report.target.binding);
assert.equal(view.clip, -1);
assert.equal(report.target.node, job.node);
assert.equal(report.target.source, job.material);
const info = describeSource(model);
const root = JSON.parse(original.subarray(20, 20 + original.readUInt32LE(12)));
const choices = indexParts(
  info.map((_, index) => ({
    index,
    nodes: root.nodes.flatMap((n, i) =>
      root.meshes[n.mesh]?.primitives.some((p) => p.material === index) ? [i] : [],
    ),
  })),
  info,
);
for (const s of [setup, await json('alternative-setup.json')]) {
  validateSetup(s, report.input_sha256, choices, (r) => assert.equal(r.format, 'bluedraft.material-recipe'));
  assert.equal(s.bindings.length, 1);
  assert.equal(s.bindings[0].material, view.active);
}
assert.equal(report.gpu.backend, 'WebGPU');
assert.equal(report.gpu.revision, '187');
assert.equal(report.baseline_repeat_exact, true);
assert.equal(report.verification.verified, true);
assert.equal(report.verification.reproduced_maps, true);
assert.equal(sha(await data('proposal/model.glb')), report.verification.output_sha256);
assert.equal(sha(await data('proposal/plate-01/recipe.json')), report.recipe_sha256);
assert.equal(report.audit.other_nodes_unchanged, root.nodes.length - 1);
assert.equal(report.audit.clips_unchanged, root.animations?.length ?? 0);
assert.equal(report.primary.outside_pixels_over_one, 0);
assert.equal(report.changed.outside_pixels_over_one, 0);
assert.ok(report.matte_iou >= 0.995);
assert.equal(report.trials[report.selected_trial].family, report.family);
assert.equal(report.finalists[0].trial, report.selected_trial);
assert.ok(report.finalists[0].objective <= report.finalists[1].objective);
assert.ok(report.trials.length <= 38);
for (const [i, t] of report.trials.entries()) {
  assert.equal(i, t.id);
  assert.ok(t.parent === null || (t.parent >= 0 && t.parent < t.id));
}
const improved = ['train', 'holdout'].every(
  (k) => report.primary[k].before.total - report.primary[k].after.total >= 1,
);
const ref = report.reference_check;
assert.equal(ref.version, 1);
assert.ok(['insufficient_evidence', 'missing_features', 'no_veto'].includes(ref.status));
assert.equal(ref.keep_source, ref.status !== 'no_veto');
assert.ok(ref.observations.length === 1 && ref.source.length === 2 && ref.candidate.length === 2);
assert.ok(report.feature_check_us > 0);
for (const folds of [...ref.observations, ...ref.source, ...ref.candidate]) {
  assert.equal(folds.length, 2);
  for (const { pixels, clipped, bands } of folds) {
    assert.ok(pixels >= 80 && clipped >= 0 && clipped <= 1);
    assert.ok(
      bands.length === 3 &&
        bands.every((b) => b.pixels <= pixels && b.contrast >= 0 && b.coherence <= 1.000001),
    );
  }
}
for (const key of [...ref.candidate_missing, ...ref.source_missing]) assert.ok(ref.observed.includes(key));
if (ref.status === 'missing_features') assert.ok(ref.candidate_missing.length > 0);
if (ref.status === 'insufficient_evidence') assert.ok(ref.uncertainty.length > 0);
if (ref.status === 'no_veto') assert.equal(ref.candidate_missing.length + ref.uncertainty.length, 0);
const g = report.structure;
if (g.corroborated_repeat) {
  assert.equal(ref.status, 'no_veto');
  assert.ok(ref.observed.includes('regular_spacing'));
  for (const folds of [...ref.observations, ...ref.candidate]) {
    if (folds.every((s) => s.repeat.correlation >= 0.36 && s.repeat.recovery >= 0.52)) continue;
    const [a, b] = folds.map((s) => s.fixed_lag);
    assert.deepEqual(a.offset_px, b.offset_px);
    assert.equal(a.radius_px, b.radius_px);
    assert.ok(a.lag_px >= 3 && b.lag_px === a.lag_px);
    for (const s of [a, b]) assert.ok(s.pairs >= 96 && s.correlation >= 0.2 && s.recovery >= 0.32);
    assert.ok(a.correlation ** 2 * a.pairs >= 25 && b.correlation ** 2 * b.pairs >= 9);
  }
  const photo = Math.max(...ref.observations.flat().map((s) => s.repeat.correlation));
  const candidate = Math.min(...ref.candidate.flat().map((s) => s.repeat.correlation));
  assert.ok(1 - candidate >= 0.5 * (1 - photo) || candidate - photo < 0.15);
}
assert.equal(g.version, 1);
assert.equal(report.structure_veto, g.keep_source);
assert.equal(report.reference_veto, ref.keep_source);
const attribution = report.geometry_check;
if (attribution) {
  assert.equal(report.geometry_veto, attribution.keep_source);
  assert.equal(attribution.rigs.flat().length, 4);
  for (const key of ['primary', 'changed']) assert.ok(report.evidence_sha256['neutral-' + key + '.png']);
  assert.equal(
    attribution.keep_source,
    !['additional_detail', 'no_resolved_reference'].includes(attribution.status),
  );
  if (attribution.status === 'additional_detail')
    for (const f of attribution.rigs.flat())
      assert.ok(f.sites >= 192 && f.tiles >= 3 && f.supported_tiles * 2 >= f.tiles);
}
const reasons = [
  ...(!g.enough_pairs ? ['insufficient_pairs'] : []),
  ...(g.lost_structure ? ['lost_structure'] : []),
  ...(g.added_repeat ? ['added_repeat'] : []),
  ...(ref.keep_source ? [ref.status, ...ref.uncertainty] : []),
  ...(attribution?.keep_source ? [attribution.status] : []),
  ...(!improved ? ['insufficient_improvement'] : []),
];
assert.deepEqual(report.reason_codes, reasons);
assert.equal(report.decision === 'keep_source', reasons.length > 0);
if (job.polygon || job.mask) assert.ok(report.evidence_sha256['reference-mask.png']);
assert.equal(g.keep_source, !g.enough_pairs || g.lost_structure || g.added_repeat);
if (g.enough_pairs) {
  const rigs = [g.primary, g.changed];
  const prior = [...g.photo, ...rigs.flatMap(([a]) => a)];
  const supported = Math.max(...prior.map((p) => p.dip / Math.max(p.peak, 1)));
  const all = (fn) => rigs.every(([a, b]) => g.photo.every((p, i) => fn(p, a[i], b[i])));
  assert.equal(
    g.lost_structure,
    all(
      (p, a, b) =>
        Math.min(a.rise, p.rise) > 1 &&
        b.rise + 1 < Math.min(a.rise, p.rise) &&
        Math.abs(p.rise - b.rise) > Math.abs(p.rise - a.rise) + 1,
    ),
  );
  assert.equal(g.added_repeat, !g.corroborated_repeat && all((_, a, b) => b.dip > 1 + supported * b.peak));
}
assert.equal(
  report.decision,
  improved && !g.keep_source && !ref.keep_source ? 'review_proposal' : 'keep_source',
);
console.log(
  'Verified source, study, alternate setup, isolated part, frames and scores',
  report.target.binding,
  report.decision,
);
