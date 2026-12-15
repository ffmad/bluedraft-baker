// Exercise ordinary study controls without a server. Requires local Chrome and Playwright.
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import { readStudy } from './study.mjs';
const [file, source, config, dest, mode = 'webgpu', boot] = process.argv.slice(2);
if (!dest || !['webgpu', 'webgl'].includes(mode))
  throw Error('Use page.html source.glb setup.json new-directory [webgpu|webgl] [embedded]');
const { chromium } = createRequire(import.meta.url)(process.env.MATERIAL_PLAYWRIGHT || 'playwright');
await mkdir(dest);
const out = (name) => resolve(dest, name);
const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');
const bytes = await readFile(source);
const id = sha(bytes);
const plan = JSON.parse(await readFile(config));
assert.equal(plan.input_sha256, id);
const [first] = plan.bindings;
const url = pathToFileURL(resolve(file)).href + (mode === 'webgl' ? '?backend=webgl' : '');
const browser = await chromium.launch({
  channel: 'chrome',
  headless: true,
  downloadsPath: out('downloads'),
  args: ['--disable-background-networking', '--disable-extensions'],
});
const issues = [];
let page;
const q = (s) => page.locator('#' + s),
  click = (s) => q(s).click();
const setup = async (w = 1440, h = 900) => {
  const ctx = await browser.newContext({
    offline: true,
    viewport: { width: w, height: h },
    acceptDownloads: true,
  });
  page = await ctx.newPage();
  page.setDefaultTimeout(35000);
  page.on('request', (r) => {
    if (/^https?:/.test(r.url())) issues.push(r.url());
  });
  page.on('pageerror', (e) => issues.push(e.message));
  page.on('console', (m) => {
    if (['error', 'warning'].includes(m.type())) issues.push(m.text().slice(0, 230));
  });
  await page.goto(url);
  if (!boot) await page.waitForFunction(() => document.getElementById('canvasbox').dataset.revision);
};
const save = async (button, name) => {
  const [d] = await Promise.all([page.waitForEvent('download'), click(button)]);
  await d.saveAs(out(name));
  await d.delete();
};
const ready = async (name) => {
  await page.waitForFunction(
    ([key, digest]) => {
      const stage = document.getElementById('stage3d');
      return (
        (stage.dataset.variant === key && stage.dataset.source === digest) ||
        document.getElementById('model-notice').classList.contains('error')
      );
    },
    [name, id],
  );
  await q('model-picker').waitFor({ state: 'hidden' });
  assert.equal(
    await q('stage3d').getAttribute('data-variant'),
    name,
    await q('model-notice').textContent(),
  );
  assert.equal(await q('model-backend').textContent(), mode === 'webgpu' ? 'WebGPU' : 'WebGL2');
};
const shot = async (name) => {
  await page.waitForTimeout(420);
  await page.screenshot({ path: out(name + '.jpg'), quality: 90 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
};
async function read(file) {
  return readStudy(Uint8Array.from(await readFile(out(file))).buffer);
}
try {
  const start = Date.now();
  await setup();
  if (boot) {
    const chosen = boot === 'embedded' ? first.material : boot;
    await ready(chosen);
    assert.equal(await q('model-keep').getAttribute('data-kept'), 'true');
    console.log('Boot ms', Date.now() - start);
    await shot('boot');
    await click('model-source');
    await shot('original');
    await click('model-source');
    await click('model-export');
    await save('save-plan', 'roundtrip.json');
    assert.deepEqual(JSON.parse(await readFile(out('roundtrip.json'))), plan);
    await click('cancel-model');
    await page.context().close();
    await setup(390, 844);
    await ready(chosen);
    await shot('phone');
    await click('model-export');
    await shot('phone-save');
    await click('cancel-model');
  } else {
    await click('model-open');
    await q('model-input').setInputFiles(source);
    await page.waitForFunction(
      (digest) => document.getElementById('stage3d').dataset.source === digest,
      id,
    );
    await click('model-export');
    await q('plan-file').setInputFiles(config);
    await ready(first.material);
    console.log('Initial ms', Date.now() - start);
    const choices = await q('model-clips').locator('option').count();
    const selected = plan.bindings.find((x) => x.material === 'Toasted porcelain') || first;
    if (selected !== first) {
      await q('model-slots').selectOption(selected.material);
      await ready(selected.material);
    }
    await click('model-focus');
    if (choices > 1) {
      const index = choices > 2 ? 1 : 0;
      await q('model-clips').selectOption(String(index));
      await q('model-time').fill('597');
    }
    if (first.part) await click('model-solo');
    const panel = await q('stage3d').boundingBox();
    await page.mouse.move(panel.x + panel.width * 0.47, panel.y + panel.height * 0.53);
    await page.mouse.down();
    await page.mouse.move(panel.x + panel.width * 0.61, panel.y + panel.height * 0.45, { steps: 8 });
    await page.mouse.up();
    await page.waitForTimeout(1050);
    await shot('before');
    await click('model-export');
    await shot('save');
    await save('save-study', 'demo.bdmaterial');
    const saved = await read('demo.bdmaterial');
    assert.deepEqual(saved.setup, plan);
    assert.equal(saved.view.active, selected.material);
    if (choices > 1) assert.ok(saved.view.seconds > 0);
    await page.context().close();
    const t = Date.now();
    await setup();
    await click('model-open');
    await q('model-input').setInputFiles(out('demo.bdmaterial'));
    await ready(selected.material);
    console.log('Study loaded in ms', Date.now() - t);
    await shot('after');
    await click('model-export');
    await save('study-source', 'original.glb');
    assert.equal(sha(await readFile(out('original.glb'))), id);
    await save('save-study', 'again.bdmaterial');
    const again = await read('again.bdmaterial');
    assert.deepEqual(again.setup, saved.setup);
    const { eye: E, target: T, ...other } = saved.view;
    const { eye, target, ...next } = again.view;
    assert.deepEqual(next, other);
    const delta = Math.max(...[...eye, ...target].map((v, i) => Math.abs(v - [...E, ...T][i])));
    console.log('Camera delta, m', delta, 'clip', next.clip, 'playhead', next.seconds);
    assert.ok(delta < 1e-6);
    await writeFile(out('view.json'), JSON.stringify({ view: saved.view, delta }, null, 2));
    await click('bake-model');
    await q('get-model').waitFor({ state: 'visible', timeout: 90000 });
    await save('get-model', 'preview.glb');
    await save('get-receipt', 'report.json');
    const summary = JSON.parse(await readFile(out('report.json')));
    assert.equal(sha(await readFile(out('preview.glb'))), summary.output_sha256);
    console.log('Output', summary.output_sha256);
    await click('cancel-model');
    const bad = await readFile(out('demo.bdmaterial'));
    for (const i of [60, bad.length - 1]) {
      bad[i] ^= 1;
      await click('model-swap');
      await q('model-input').setInputFiles({
        name: 'broken.bdmaterial',
        mimeType: 'application/octet-stream',
        buffer: bad,
      });
      await page.waitForFunction(() => document.getElementById('model-error').textContent.includes('hash'));
      console.log(await q('model-error').textContent());
      await q('model-picker').locator('[data-dismiss]').click();
      await ready(selected.material);
      bad[i] ^= 1;
    }
    await shot('preserved');
    await page.context().close();
    await setup(390, 844);
    await click('model-open');
    await q('model-input').setInputFiles(out('demo.bdmaterial'));
    await ready(selected.material);
    await shot('phone');
    await click('model-export');
    await shot('phone-save');
    await page.setViewportSize({ width: 844, height: 390 });
    await shot('landscape-save');
    await click('cancel-model');
    await click('model-fit');
    await shot('landscape');
  }
  console.log('requests and console issues', issues);
  assert.deepEqual(issues, []);
} catch (e) {
  console.error(
    issues,
    await page
      .locator('#model-notice,#model-error,#model-progress,#problem')
      .allTextContents()
      .catch(() => []),
  );
  await page.screenshot({ path: out('failed.jpg'), quality: 92 }).catch(() => {});
  throw e;
} finally {
  await browser.close();
}
