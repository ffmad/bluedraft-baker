// Exercise a built material family through the same offline page a designer gets.
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import { mkdir, readFile, writeFile, readdir } from 'node:fs/promises';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
const [file, outDir] = process.argv.slice(2);
if (!file || !outDir) throw Error('Use a family HTML file and a fresh review directory');
const { chromium } = createRequire(import.meta.url)(process.env.MATERIAL_PLAYWRIGHT || 'playwright');
await mkdir(outDir);
const out = (s) => resolve(outDir, s);
const b = await chromium.launch({
  channel: 'chrome',
  headless: true,
  args: ['--disable-background-networking', '--disable-extensions'],
});
const ctx = await b.newContext({
  offline: true,
  viewport: { width: 1440, height: 900 },
  acceptDownloads: true,
});
const p = await ctx.newPage();
const report = {
  html_sha256: createHash('sha256')
    .update(await readFile(file))
    .digest('hex'),
  presets: [],
  issues: [],
};
const q = (s) => p.locator('#' + s),
  click = (s) => q(s).click();
p.on('request', (r) => {
  if (/^https?:/.test(r.url())) report.issues.push(r.url());
});
p.on('pageerror', (e) => report.issues.push(e.message));
p.on('console', (m) => {
  if (['error', 'warning'].includes(m.type())) report.issues.push(m.text().slice(0, 300));
});
p.setDefaultTimeout(10000);
const shot = async (name) => {
  await p.evaluate(
    () => new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(() => ok()))),
  );
  const overflow = await p.evaluate(() => ({
    x: document.documentElement.scrollWidth - innerWidth,
    host: document.querySelector('#tabs')?.scrollWidth - document.querySelector('#tabs')?.clientWidth,
  }));
  await p.screenshot({ path: out(name + '.jpg'), quality: 87 });
  assert.equal(overflow.x, 0);
  assert.ok(overflow.host <= 1, 'controls fit');
};
const loaded = async () => {
  await p.waitForFunction(
    () =>
      document.getElementById('canvasbox').dataset.revision || !document.getElementById('problem').hidden,
  );
  assert.equal(await q('problem').textContent(), '');
};
const save = async (id, name) => {
  const [d] = await Promise.all([p.waitForEvent('download'), click(id)]);
  await d.saveAs(out(name));
  await d.delete();
};
const current = async () => JSON.parse(await q('json').inputValue());
try {
  await p.goto(pathToFileURL(resolve(file)).href);
  await loaded();
  await q('design').waitFor();
  const originals = await current();
  await shot('first');
  const items = q('library').locator('button:not(#blank)');
  const count = await items.count();
  for (let i = 0; i < count; i++) {
    if (i) await items.nth(i).click();
    await loaded();
    const r = await current();
    report.presets.push(r.name);
    assert.ok(await q('design').isVisible());
    assert.equal(
      await q('design').locator('input[type=range]').count(),
      (await q('design').locator('.dial').count()) - 1,
    );
    if (i !== 0) await shot('preset-' + i);
  }
  assert.equal(new Set(report.presets).size, count);
  await items.first().click();
  await loaded();
  await p.locator('[data-mode=plane]').click();
  await shot('tile');
  await q('hold-pattern').check();
  await q('hold-0').check();
  const held = await q('family-0').inputValue();
  await click('variation');
  await loaded();
  const changed = await current();
  assert.equal(changed.seed, originals.seed);
  assert.equal(await q('family-0').inputValue(), held);
  if ((await q('design').locator('input[type=range]').count()) > 1) assert.notDeepEqual(changed, originals);
  await click('undo');
  await loaded();
  assert.deepEqual(await current(), originals);
  await click('redo');
  await loaded();
  assert.deepEqual(await current(), changed);
  await q('family-0').fill(held === '17' ? '73' : '17');
  await loaded();
  await click('compare');
  await q('wipe').waitFor();
  await q('wipe').fill('41');
  await shot('wipe');
  await click('compare');
  await save('save', 'variation.json');
  await p.locator('[data-tab=source]').click();
  const exported = JSON.parse(await readFile(out('variation.json'), 'utf8'));
  assert.deepEqual(await current(), exported);
  await click('export');
  await q('pixels').selectOption('512');
  await q('samples').selectOption('4');
  await click('bake');
  await q('download').waitFor({ timeout: 50000 });
  await save('download', 'maps.zip');
  await click('close');
  execFileSync('unzip', ['-qq', out('maps.zip'), '-d', out('plates')]);
  const packed = JSON.parse(await readFile(out('plates/recipe.json'), 'utf8'));
  // Rust expands default fields on serialization. Compare every generated file
  // against the native rendering of the raw downloaded editor recipe below.
  assert.equal(packed.resolution, 512);
  assert.deepEqual(
    packed.layers.map((l) => l.id),
    exported.layers.map((l) => l.id),
  );
  if (process.env.MATERIAL_CLI) {
    execFileSync(resolve(process.env.MATERIAL_CLI), [
      'render',
      out('variation.json'),
      '--out',
      out('native'),
      '--res',
      '512',
      '--samples',
      '4',
    ]);
    const names = await readdir(out('plates'), { recursive: true, withFileTypes: true });
    const hash = async (path) =>
      createHash('sha256')
        .update(await readFile(path))
        .digest('hex');
    report.files = 0;
    for (const entry of names)
      if (entry.isFile()) {
        const local = resolve(entry.parentPath, entry.name);
        const relative = local.slice(out('plates').length + 1);
        if (relative === 'manifest.json') {
          // Record the packager's identity. Only this field may differ between
          // bluedraft-material-web and bluedraft-material on the same release.
          const browser = JSON.parse(await readFile(local, 'utf8'));
          const native = JSON.parse(await readFile(out('native/manifest.json'), 'utf8'));
          report.generators = [browser.generator, native.generator];
          assert.match(native.generator, /^bluedraft-material /);
          assert.equal(browser.generator, native.generator.replace('material ', 'material-web '));
          assert.deepEqual({ ...browser, generator: native.generator }, native);
        } else assert.equal(await hash(local), await hash(out('native/' + relative)), relative);
        report.files++;
      }
    report.verified = execFileSync(
      resolve(process.env.MATERIAL_CLI),
      ['verify', out('plates'), '--reproduce'],
      { encoding: 'utf8' },
    ).trim();
    assert.match(report.verified, /reproduced/);
  }
  await q('upload').setInputFiles(out('variation.json'));
  await loaded();
  await p.locator('[data-tab=design]').click();
  assert.equal(await q('family-0').inputValue(), held === '17' ? '73' : '17');
  for (const [width, height] of [
    [390, 844],
    [844, 390],
    [320, 644],
  ]) {
    await p.setViewportSize({ width, height });
    await p.evaluate(() => window.scrollTo(0, 0));
    if (await q('edit').isVisible()) await click('edit');
    await shot('controls-' + width);
    if (await q('done').isVisible()) await click('done');
  }
  assert.deepEqual(report.issues, []);
  report.ok = true;
} catch (e) {
  await p.screenshot({ path: out('failed.jpg'), quality: 86 });
  console.log('status', report.issues, (await q('problem').textContent({ timeout: 500 })).slice(0, 180));
  throw e;
} finally {
  console.log(JSON.stringify(report).slice(0, 600));
  await writeFile(out('checked.json'), JSON.stringify(report, null, 2));
  await b.close();
}
