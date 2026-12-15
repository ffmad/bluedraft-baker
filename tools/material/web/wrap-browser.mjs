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
  throw Error('Usage: node web/wrap-browser.mjs out/lab.html path/to/companion/live out/fresh-dir [webgl]');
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
  p.setDefaultTimeout(45000);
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

    const hero = 'Toasted porcelain / #17';
    for (const [id, path, name, preset] of [
      ['handle', source, hero, 3],
      ['pot', resolve(models, 'pachira-money-tree/baked.glb'), 'cream_ceramic / #0', 8],
      ['rim', resolve(models, 'chronograph-watch/chronograph_animated.glb'), 'BakedPBR / #1', 3],
    ]) {
      if (process.env.ONLY_WRAP && !process.env.ONLY_WRAP.split(',').includes(id)) continue;
      console.log('Opening', id);
      await open(path);
      const backend = await q('model-backend').textContent();
      if (flag) assert.equal(backend, 'WebGL2');
      console.log(backend);
      await p.locator('#library button').nth(preset).click();
      await ready();
      await change(name);
      await click('model-focus');
      await shot(id + '-curved');
      if (id === 'handle') {
        await click('model-export');
        await q('model-res').selectOption('512');
        await q('model-samples').selectOption('4');
        await exportGlb('panel', path);
      }
      await click('model-settings');
      await q('model-uv').selectOption('wrap');
      const start = Date.now();
      await click('apply-fit');
      await variant(name);
      console.log('first wrapped preview ms', Date.now() - start);
      await shot(id + '-wrapped');
      await click('model-settings');
      assert.match(await q('model-scale').textContent(), /px\/mm/);
      await click('apply-fit');
      await variant(name);
      await click('model-export');
      await q('model-res').selectOption('512');
      await q('model-samples').selectOption('4');
      await download('save-plan', id + '.material-setup.json');
      const settings = await read(id + '.material-setup.json');
      assert.equal(settings.version, 2);
      assert.equal(settings.bindings[0].wrap, true);
      await p.locator('#model-bindings button').first().click();
      await q('plan-file').setInputFiles(out(id + '.material-setup.json'));
      await variant(name);
      await click('model-export');
      await exportGlb(id, path);
      await open(out(id + '.glb'));
      await change(name);
      await click('model-source');
      await click('model-focus');
      await shot(id + '-reopened');
    }
    assert.deepEqual(issues, []);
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
