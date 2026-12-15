// Optional acceptance test with local companion models. No server or network needed.
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import { mkdir, readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
const { chromium } = createRequire(import.meta.url)(process.env.MATERIAL_PLAYWRIGHT || 'playwright');
const [file, models, dir, flag] = process.argv.slice(2);
if (!dir || (flag && flag !== 'webgl'))
  throw Error(
    'Usage: node web/model-browser.mjs out/lab.html path/to/companion/live out/fresh-dir [webgl]',
  );
await mkdir(dir);
const out = (name) => resolve(dir, name);
const sha = (buf) => createHash('sha256').update(buf).digest('hex');
const source = resolve(models, 'matcha-atelier/cafe_animated.glb');
const plant = resolve(models, 'ficus-audrey/baked.glb');
const b = await chromium.launch({
  channel: 'chrome',
  headless: true,
  args: ['--disable-background-networking', '--disable-extensions'],
});
try {
  const ctx = await b.newContext({
    offline: true,
    viewport: { width: 1440, height: 900 },
    acceptDownloads: true,
  });
  const p = await ctx.newPage();
  p.setDefaultTimeout(14000);
  const issues = [];
  p.on('pageerror', (e) => {
    issues.push(e.message);
    console.error(e.stack?.slice(0, 390));
  });
  p.on('console', (m) => {
    if (['error', 'warning'].includes(m.type())) issues.push(m.text().slice(0, 250));
  });
  p.on('request', (r) => {
    if (/^http/.test(r.url())) issues.push('external');
  });
  const shot = async (name) => {
    await p.waitForTimeout(270);
    await p.screenshot({ path: out(name + '.jpg'), quality: 90 });
    const overflow = await p.evaluate(() => [
      document.documentElement.scrollWidth - innerWidth,
      document.documentElement.scrollHeight - innerHeight,
    ]);
    assert.equal(overflow[0], 0, name);
    // The phone layer inspector intentionally scrolls below the swatch. Edit pins it.
    if (p.viewportSize().width > 820 || (await p.locator('body.editing').count()))
      assert.equal(overflow[1], 0, name);
  };
  const q = (s) => p.locator('#' + s),
    click = async (s) => q(s).click();
  const ready = async () => p.waitForFunction(() => document.querySelector('#canvasbox').dataset.revision);
  const variant = async (name) => {
    await p.waitForFunction(
      (n) =>
        document.querySelector('#stage3d').dataset.variant === n ||
        document.querySelector('#model-notice').classList.contains('error'),
      name,
    );
    assert.equal(
      await q('stage3d').getAttribute('data-variant'),
      name,
      await q('model-notice').textContent(),
    );
  };
  const change = async (name) => {
    await q('model-slots').selectOption(name);
    await variant(name);
  };
  const recipe = async (n) => {
    await p.locator('#library button').nth(n).click();
    await ready();
    await variant(await q('model-slots').inputValue());
  };
  const read = async (name) => JSON.parse(await readFile(out(name), 'utf8'));
  async function open(path) {
    await click((await q('model-swap').isVisible()) ? 'model-swap' : 'model-open');
    await q('model-input').setInputFiles(path);
    const id = sha(await readFile(path));
    await p.waitForFunction((id) => document.querySelector('#stage3d').dataset.source === id, id);
    await q('model-picker').waitFor({ state: 'hidden' });
  }
  async function download(button, name) {
    const [d] = await Promise.all([p.waitForEvent('download'), click(button)]);
    await d.saveAs(out(name));
    await d.delete();
  }
  async function exportGlb(name, file) {
    await click('bake-model');
    await q('get-model').waitFor({ state: 'visible' });
    await download('get-receipt', name + '.json');
    await download('get-model', name + '.glb');
    const receipt = await read(name + '.json');
    assert.equal(receipt.output_sha256, sha(await readFile(out(name + '.glb'))));
    assert.equal(receipt.input_sha256, sha(await readFile(file)));
    console.log(name, await q('model-progress').textContent(), receipt.output_sha256);
    execFileSync(
      process.execPath,
      [
        fileURLToPath(new URL('../tests/preservation.mjs', import.meta.url)),
        file,
        out(name + '.glb'),
        out(name + '.json'),
      ],
      { stdio: 'inherit' },
    );
    await click('cancel-model');
  }
  try {
    await p.goto(pathToFileURL(resolve(file)).href + (flag === 'webgl' ? '?backend=webgl' : ''));
    await ready();
    await q('quality').selectOption('160');
    await ready();
    await click('model-open');
    await q('model-input').setInputFiles({
      name: 'invalid.glb',
      mimeType: 'model/gltf-binary',
      buffer: Buffer.from('bad'),
    });
    await q('model-error').filter({ hasText: '32 MiB' }).waitFor();
    await p.locator('#model-picker [data-dismiss]').click();
    await open(source);
    const backend = await q('model-backend').textContent();
    console.log('backend', backend);
    if (flag) assert.equal(backend, 'WebGL2');
    await shot('source');
    await change('Breccia');
    await click('model-keep');
    await change('Ink blue velvet');
    await recipe(1);
    await click('model-keep');
    await change('Toasted porcelain');
    await recipe(2);
    await click('model-settings');
    await q('model-strength').fill('0.81');
    await click('apply-fit');
    await variant('Toasted porcelain');
    await click('model-focus');
    await q('model-clips').selectOption('1');
    await q('model-time').fill('500');
    await shot('cup');
    const at = await q('model-seconds').textContent();
    assert.match(at, /0\.90 s/);
    await click('model-source');
    assert.equal(await q('model-source').getAttribute('aria-pressed'), 'true');
    await click('model-source');
    assert.equal(await q('model-seconds').textContent(), at);
    await click('model-play');
    await p.waitForTimeout(280);
    await click('model-play');
    assert.notEqual(await q('model-seconds').textContent(), at);
    await click('model-keep');
    await click('show-tile');
    await click('model-open');
    await variant('Toasted porcelain');
    await click('model-fit');
    await q('model-slots').selectOption('Ink blue velvet');
    await q('model-slots').selectOption('Breccia');
    await variant('Breccia');
    for (const [width, height] of [
      [390, 844],
      [844, 390],
      [320, 640],
      [1440, 900],
    ]) {
      await p.setViewportSize({ width, height });
      await click('model-fit');
      await shot('model-' + width);
      for (const id of [
        'model-keep',
        'model-export',
        'model-swap',
        'model-focus',
        'model-source',
        'model-settings',
        'model-fit',
        'model-clips',
        'model-time',
      ]) {
        assert.ok(await q(id).isVisible(), id);
        await q(id).click({ trial: true, timeout: 1600 });
      }
      if (width < 500) {
        await click('edit');
        await shot('edit-' + width);
        await click('done');
      }
    }
    await click('model-export');
    await q('model-res').selectOption('1024');
    await q('model-samples').selectOption('16');
    await click('bake-model');
    await p.waitForTimeout(180);
    await click('cancel-model');
    await click('model-export');
    assert.ok(await q('get-model').isHidden());
    await q('model-res').selectOption('128');
    await q('model-samples').selectOption('1');
    await download('save-plan', 'setup.json');
    const setup = await read('setup.json');
    assert.equal(setup.bindings.length, 3);
    assert.equal(setup.bindings.at(-1).normal_scale, 0.81);
    await p.getByRole('button', { name: 'Remove Breccia' }).click();
    assert.equal(await p.locator('#model-bindings button').count(), 2);
    await q('plan-file').setInputFiles(out('setup.json'));
    await variant('Breccia');
    await click('model-export');
    await download('save-plan', 'restored.json');
    assert.deepEqual(await read('restored.json'), setup);
    await exportGlb('model', source);
    await open(out('model.glb'));
    await shot('reopened');
    assert.equal(await p.locator('#model-clips option').count(), 4);
    await open(plant);
    assert.ok(await q('model-clips').isHidden());
    await click('model-export');
    await q('plan-file').setInputFiles(out('setup.json'));
    await q('model-progress').filter({ hasText: 'different source' }).waitFor();
    await click('cancel-model');
    await change('ficus_audrey_foliage');
    await click('model-settings');
    assert.ok(await q('model-detail').isChecked());
    assert.ok(await q('model-detail').isDisabled());
    await click('apply-fit');
    await variant('ficus_audrey_foliage');
    await shot('cutout');
    await click('model-export');
    await exportGlb('foliage', plant);
    assert.deepEqual(issues, []);
    console.log(
      'Offline export, edits, cancel, reload, touch layouts, animated and WebP cutout sources passed',
    );
  } catch (e) {
    console.error(
      issues,
      await p.evaluate(() =>
        ['model-error', 'problem', 'model-progress', 'model-notice'].map(
          (n) => document.getElementById(n)?.textContent,
        ),
      ),
    );
    await p.screenshot({ path: out('failed.jpg'), quality: 90 });
    throw e;
  }
} finally {
  await b.close();
}
