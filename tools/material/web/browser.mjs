// Optional end-to-end QA with local Playwright and Chrome. Keeps screenshots
// and downloads only in a new, explicitly supplied evidence directory.
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import { mkdir } from 'node:fs/promises';
import { execFileSync } from 'node:child_process';
const [file, dir, extra] = process.argv.slice(2);
if (!dir || extra) throw Error('Usage: node web/browser.mjs out/lab.html out/new-review');
const { chromium } = createRequire(import.meta.url)(process.env.MATERIAL_PLAYWRIGHT || 'playwright');
await mkdir(dir);
const out = resolve(dir, 'lab');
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
  p.setDefaultTimeout(30000);
  const issues = [];
  p.on('pageerror', (e) => {
    issues.push(e.message);
    console.error(e.stack?.slice(0, 390));
  });
  p.on('console', (m) => {
    if (['error', 'warning'].includes(m.type())) console.log(m.type(), m.text().slice(0, 250));
  });
  p.on('request', (r) => {
    if (/^http/.test(r.url())) issues.push('external');
  });
  const shot = async (name) => {
    await p.waitForTimeout(240);
    assert.equal(
      await p.evaluate(() => document.documentElement.scrollWidth - window.innerWidth),
      0,
      'horizontal overflow',
    );
    assert.equal(
      await p.evaluate(() => {
        const a = document.querySelector('#canvasbox').getBoundingClientRect();
        return a.width > 205 && a.height > 120;
      }),
      true,
    );
    await p.screenshot({ path: out + '-' + name + '.jpg', quality: 88 });
    console.log(
      name,
      await p.evaluate(() => [
        document.body.scrollWidth - innerWidth,
        document.body.scrollHeight - innerHeight,
        document.querySelector('#timing')?.textContent,
        document.querySelector('#problem')?.textContent,
      ]),
    );
  };
  await p.goto(pathToFileURL(resolve(file)).href);
  const q = (s) => p.locator(s);
  try {
    await p.waitForFunction(
      () => document.querySelector('#canvasbox').dataset.revision,
      {},
      { timeout: 30000 },
    );
  } catch (e) {
    await shot('failed');
    throw e;
  }

  const { default: assert } = await import('node:assert/strict');

  const ready = async () => {
    await p.waitForFunction(() => !!document.querySelector('#canvasbox').dataset.revision, null, {
      timeout: 30000,
    });
    await p.waitForTimeout(60);
  };
  const inspect = () => p.evaluate(() => JSON.stringify(recipe));
  const click = async (s) => q(s).click();
  const save = async (s, f) => {
    const [d] = await Promise.all([p.waitForEvent('download'), click(s)]);
    await d.saveAs(f);
    console.log('download', d.suggestedFilename());
  };
  const digest = async () =>
    p.evaluate(() => {
      let h = 2166136261;
      for (const v of picture.albedo) h = Math.imul(v ^ h, 16777619);
      return h >>> 0;
    });
  const prop = async (name) => p.locator('#properties button', { hasText: name }).click();
  const tab = async (name) => click('[data-tab="' + name + '"]');
  const input = async (name, value) => q('[aria-label="' + name + '"]:visible').fill(String(value));
  const active = () => q('#properties h2').textContent();
  const check = async () => assert.equal(await q('#problem').textContent(), '');
  const cmp = async () => {
    const actual = await p.evaluate(() => ({
      model: JSON.stringify(recipe),
      display: JSON.stringify(picture.data['albedo.png'].length),
      size: picture.n,
    }));
    assert.equal(actual.size, 160);
    assert.equal(+actual.display, 3 * 160 ** 2);
  };
  try {
    await q('#quality').selectOption('160');
    await ready();
    await cmp();
    const before = await digest();
    await click('#list input >> nth=0');
    await ready();
    assert.notEqual(await digest(), before);
    await click('#undo');
    await ready();
    assert.equal(await digest(), before);
    await click('#redo');
    await ready();
    assert.notEqual(await digest(), before);
    await click('#undo');
    await ready();
    await click('#compare');
    await q('#wipe').fill('40');
    await input('Coverage', 0.92);
    await ready();
    await check();
    await shot('compare');
    await click('#showmask');
    await ready();
    assert.equal(await q('#mode').inputValue(), 'mask');
    await click('#showmask');
    await prop('Duplicate');
    await ready();
    assert.equal(await active(), 'Blush 1');
    await prop('Lower');
    await ready();
    await prop('Raise');
    await ready();
    await prop('Delete');
    await ready();
    await check();

    await q('#list button').filter({ hasText: 'Calcite' }).first().click();
    await prop('Delete');
    assert.match(await q('#problem').textContent(), /blocked/);
    await tab('settings');
    await input('Tile width', 0);
    assert(await q('#save').isDisabled());
    assert(await q('#export').isDisabled());
    await input('Tile width', 640);
    await check();
    await click('#shuffle');
    await ready();
    await tab('source');
    const old = await q('#json').inputValue();
    await q('#json').fill('{');
    await click('#apply');
    assert.equal(await q('#json').inputValue(), '{');
    assert(await q('#save').isDisabled());
    await tab('stack');
    assert(await q('#source').isVisible());
    await click('#discard');
    await ready();
    assert.equal(await q('#json').inputValue(), old);
    await tab('stack');
    await click('#compare');
    for (const kind of ['noise', 'vein', 'cells', 'scatter', 'strand', 'weave', 'uniform']) {
      await q('#newkind').selectOption(kind);
      await click('#add');
      await check();
      assert.equal(await active(), kind[0].toUpperCase() + kind.slice(1) + ' 1');
      await click('#undo');
    }
    await q('#quality').selectOption('512');
    await q('#library button').nth(3).click();
    await p.waitForTimeout(190);
    await q('#library button').nth(5).click();
    await p.waitForTimeout(160);
    await q('#library button').nth(4).click();
    await q('#quality').selectOption('160');
    await ready();
    await check();
    assert.equal(await q('#title').textContent(), 'Selvedge');
    const present = await digest();
    await click('[data-mode="repeat"]');
    await p.waitForTimeout(150);
    await click('[data-mode="relief"]');
    await shot('depth');
    await click('[data-mode="orb"]');
    await click('#export');
    await q('#pixels').selectOption('1024');
    await q('#samples').selectOption('16');
    await click('#bake');
    await p.waitForTimeout(290);
    await click('#cancel');
    await p.waitForTimeout(120);
    assert(!(await q('#sheet').isVisible()));
    await save('#save', out + '-saved.json');
    await q('#library button').nth(2).click();
    await ready();
    assert.notEqual(await digest(), present);
    await q('#upload').setInputFiles(out + '-saved.json');
    await p.waitForTimeout(120);
    await ready();
    assert.equal(await digest(), present);
    await click('#export');
    await q('#pixels').selectOption('128');
    await q('#samples').selectOption('4');
    await click('#bake');
    await q('#download').waitFor({ state: 'visible' });
    await shot('exported');
    await save('#download', out + '-saved.zip');
    await click('#close');
    await p.waitForTimeout(120);
    await check();
    for (const [i, title] of [
      'Breccia cut',
      'Ink velvet',
      'Ash glaze',
      'Old brass',
      'Selvedge',
      'Leaf fall',
      'Riverbed',
      'Weathered flagstone',
      'Breccia',
    ].entries()) {
      await q('#library button').nth(i).click();
      await ready();
      await check();
      await cmp();
      assert.equal(await q('#title').textContent(), title);
    }

    await click('#blank');
    await ready();
    await check();
    assert.equal(await q('#count').textContent(), '0');
    for (const kind of ['leaf', 'pebble', 'pebble', 'yarn']) {
      await q('#newkind').selectOption(kind);
      await click('#add');
      await check();
      await ready();
    }
    assert.equal(await q('#count').textContent(), '12');
    const family = JSON.parse(await inspect());
    assert.equal(Object.keys(family.imprints).length, 3);
    await input('Threads', '24');
    await ready();
    await check();
    await tab('settings');
    assert.equal(await q('#settings [aria-label="Threads"]').inputValue(), '24');
    await input('Threads', '20');
    await ready();
    await tab('stack');
    assert.equal(await q('#properties [aria-label="Threads"]').inputValue(), '20');
    await input('Threads', '22');
    await ready();
    await check();
    await prop('+ Metallic');
    await input('Metallic', '0.748');
    await ready();
    await q('[aria-label="Deposit on"]:visible').selectOption('hollow');
    await ready();
    await check();
    await shot('shared');
    await save('#save', out + '-shared.json');
    await click('#export');
    await q('#pixels').selectOption('256');
    await q('#samples').selectOption('1');
    await click('#bake');
    await q('#download').waitFor({ state: 'visible' });
    await save('#download', out + '-shared.zip');
    await click('#close');
    await q('#library button').nth(1).click();
    await ready();
    await p.setViewportSize({ width: 390, height: 844 });
    await click('#edit');
    await tab('stack');
    await click('#list button >> nth=1');
    await input('Coverage', 0.825);
    await ready();
    await check();
    await shot('phoneedit');
    await click('#done');
    await click('#export');
    await shot('phoneexport');
    await click('#cancel');
    await p.setViewportSize({ width: 844, height: 390 });
    await click('#list button >> nth=1');
    await shot('landscape');
    assert.deepEqual(issues, []);
    if (process.env.MATERIAL_CLI)
      for (const variant of ['shared', 'saved']) {
        const path = out + '-' + variant;
        execFileSync('unzip', ['-qq', path + '.zip', '-d', path]);
        const result = execFileSync(resolve(process.env.MATERIAL_CLI), ['verify', path, '--reproduce'], {
          encoding: 'utf-8',
        });
        assert.match(result, /reproduced/);
        console.log(result.trim());
      }
    console.log('Passed offline editing, cancellation, download, reload and phone layouts');
  } catch (err) {
    console.log(await q('#problem').textContent());
    await shot('oops');
    throw err;
  }
} finally {
  await b.close();
}
