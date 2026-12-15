#!/usr/bin/env node
// Emit one self-contained HTML file from this trusted source checkout.
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { gzipSync } from 'node:zlib';
import { createHash } from 'node:crypto';
import { materialEngine } from './engine.mjs';
import { archiveBundle } from './zip.mjs';
import { serveWorker } from './worker.mjs';
import { compileFamily, familyChannels, tuneFamily, readFamily } from './family.mjs';
const [, , filename, ...extra] = process.argv;
let familyPath;
if (extra[0] === '--family') {
  extra.shift();
  familyPath = extra.shift();
  if (!familyPath) throw Error('Supply a family JSON');
}
const models = extra[0] === '--models';
const alternateInput = models && extra.length === 5 && extra[3] === '--alternative' ? extra[4] : undefined;
const studyInput =
  models && (extra.length === 3 || alternateInput) && extra[1] === '--study' ? extra[2] : undefined;
if (!filename?.endsWith('.html') || (extra.length && (!models || (extra.length !== 1 && !studyInput))))
  throw Error(
    'Usage: node web/build.mjs out/material-lab.html [--family collection.json] [--models [--study local.bdmaterial [--alternative setup.json]]]',
  );
const source = (name) => readFile(new URL(name, import.meta.url), 'utf8');
const binary = await readFile(
  process.env.MATERIAL_WASM ??
    new URL('target/wasm32-unknown-unknown/release/bluedraft_material_web.wasm', import.meta.url),
);
const engine = await materialEngine(binary);
const sha = createHash('sha256').update(binary).digest('hex');
const presets = [];
for (const [id, label] of [
  ['breccia-cut', 'Marble'],
  ['ink-velvet', 'Velvet'],
  ['ash-glaze', 'Porcelain'],
  ['old-brass', 'Brass'],
  ['selvedge', 'Twill'],
  ['leaf-fall', 'Leaves'],
  ['riverbed', 'Shingle'],
  ['weathered-flagstone', 'Flagstone'],
  ['breccia', 'Breccia'],
  ['honey-oak', 'Oak'],
]) {
  const recipe = JSON.parse(await source('../examples/' + id + '.json'));
  recipe.math = 'portable-v1';
  engine.check(recipe);
  const sample = engine.preview({ ...recipe, resolution: 88 });
  const swatch = Buffer.from(sample.maps['albedo.png']).toString('base64');
  presets.push({ recipe, label, swatch });
}
let family;
let familyScript = '';
let familyStyle = '';
if (familyPath) {
  const bytes = await readFile(familyPath);
  if (bytes.length > 1048576) throw Error('Family JSON exceeds one MiB');
  const output = compileFamily(
    JSON.parse(bytes),
    presets.map((s) => s.recipe),
    engine.check,
  );
  family = output.info;
  familyStyle = await source('family.css');
  familyScript = [familyChannels, tuneFamily, readFamily, await source('family.js')].join('\n') + '\n';
  presets.length = 0;
  for (const item of output.presets) {
    const preview = engine.preview({ ...item.recipe, resolution: 144 });
    presets.push({
      ...item,
      swatch: Buffer.from(preview.maps['albedo.png']).toString('base64'),
      side: 144,
    });
  }
}
const worker = [materialEngine, archiveBundle, serveWorker].join('\n') + '\nserveWorker();';
const objects = models
  ? await (await import('./build-model.mjs')).modelAssets(binary)
  : { css: '', script: '' };
let study;
if (studyInput) {
  const { readStudy, maxStudy } = await import('./study.mjs');
  const { describeSource, indexParts, validateSetup } = await import('./object-plan.mjs');
  const { stat } = await import('node:fs/promises');
  const info = await stat(studyInput);
  if (!info.isFile() || info.size > maxStudy) throw Error('Choose a local study file up to 34 MiB.');
  const bytes = await readFile(studyInput);
  const { model, setup } = await readStudy(Uint8Array.from(bytes).buffer);
  const rows = describeSource(model);
  const { report } = engine.model(model, { mode: 'measure' });
  validateSetup(setup, report.input_sha256, indexParts(report.materials, rows), engine.check);
  study = { data: gzipSync(bytes, { level: 6 }).toString('base64'), bytes: bytes.length };
  if (alternateInput) {
    const detail = await stat(alternateInput);
    if (!detail.isFile() || detail.size > 2 * 1024 ** 2)
      throw Error('Use a local material setup up to two MiB.');
    const other = JSON.parse(await readFile(alternateInput, 'utf8'));
    study.alternative = validateSetup(
      other,
      report.input_sha256,
      indexParts(report.materials, rows),
      engine.check,
    );
  }
}
const page = (await source('index.html')).replace(
  "default-src 'none';",
  models ? "default-src 'none'; connect-src blob:;" : "default-src 'none';",
);
const sources = {
  STYLE: (await source('style.css')) + '\n' + objects.css + familyStyle,
  DATA: JSON.stringify({
    worker,
    presets,
    family,
    study,
    sha,
    compressed: gzipSync(binary, { level: 9 }).toString('base64'),
  }).replaceAll('<', '\\u003c'),
  APP:
    objects.script +
    familyScript +
    materialEngine.toString() +
    '\n' +
    (
      await Promise.all(
        ['../src/studio.js', '../src/relief.js', 'preview.js', 'controls.js', 'app.js'].map(source),
      )
    ).join('\n'),
};
if (/<\/script/i.test(sources.APP) || /<\/style/i.test(sources.STYLE))
  throw Error('Unexpected closing tag');
const output = page.replace(/\/\* (STYLE|DATA|APP) \*\//g, (_, key) => sources[key]);
const target = resolve(filename);
await mkdir(dirname(target), { recursive: true });
await writeFile(target, output, { flag: 'wx' });
console.log(
  JSON.stringify({
    file: target,
    bytes: Buffer.byteLength(output),
    wasm_sha256: sha,
    html_sha256: createHash('sha256').update(output).digest('hex'),
  }),
);
