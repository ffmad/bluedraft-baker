import { createRequire } from 'node:module';
import { readFile, mkdir } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { pathToFileURL } from 'node:url';
import { resolve, basename } from 'node:path';
import assert from 'node:assert/strict';
import { readStudy } from '../web/study.mjs';
const [pageFile, qa, ...results] = process.argv.slice(2);
if (!results.length)
  throw Error('Use node tests/fit-browser.mjs material-model.html new-qa-directory result-folder [...]');
const local = createRequire(resolve(process.env.MATERIAL_DEPS || '.', 'package.json'));
const { chromium } = local(process.env.MATERIAL_PLAYWRIGHT || 'playwright');
await mkdir(qa);
const browser = await chromium.launch({
  channel: 'chrome',
  headless: true,
  args: ['--disable-background-networking', '--disable-extensions'],
});
const errors = [];
const sha = (b) => createHash('sha256').update(b).digest('hex');
async function fresh(width, height) {
  const ctx = await browser.newContext({ offline: true, viewport: { width, height }, acceptDownloads: true });
  const p = await ctx.newPage();
  p.setDefaultTimeout(16000);
  p.on('request', (r) => {
    if (/^https?:/.test(r.url())) errors.push(r.url());
  });
  p.on('pageerror', (e) => errors.push(e.message));
  p.on('console', (m) => {
    if (['error', 'warning'].includes(m.type())) errors.push(m.text().slice(0, 220));
  });
  return p;
}
async function shot(p, name) {
  await p.screenshot({ path: qa + '/' + name + '.jpg', quality: 91, fullPage: false });
  assert.equal(await p.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0, name);
}
try {
  for (const folder of results) {
    const name = basename(resolve(folder));
    const json = async (f) => JSON.parse(await readFile(folder + '/' + f));
    const report = await json('report.json');
    const setup = await json('proposal/setup.json');
    for (const [w, h] of [
      [1410, 1010],
      [390, 844],
    ]) {
      const p = await fresh(w, h);
      await p.goto(pathToFileURL(folder + '/index.html').href);
      assert.equal(await p.locator('#heading').innerText(), report.target.source);
      assert.equal(
        await p.locator('#decision').innerText(),
        report.decision === 'keep_source' ? 'Keep original' : 'Review candidate',
      );
      assert.equal(
        await p.locator('#caution').isVisible(),
        report.structure.keep_source || report.reference_check.keep_source || !!report.geometry_veto,
      );
      assert.ok((await p.locator('#observed').innerText()).length > 0);
      if (report.reference_check.status === 'missing_features')
        assert.match(await p.locator('#caution').innerText(), /lacks .* under both lights/);
      assert.ok((await p.locator('#pattern').innerText()).length > 0);
      await shot(p, name + '-' + w);
      if (report.geometry_check) {
        await p.locator('#neutral').check();
        assert.equal(await p.locator('#before').getAttribute('src'), 'neutral-primary.png');
        await p.locator('#changed').click();
        assert.equal(await p.locator('#before').getAttribute('src'), 'neutral-changed.png');
        await p.locator('#neutral').uncheck();
      } else await p.locator('#changed').click();
      assert.equal(await p.locator('#before').getAttribute('src'), 'before-changed.png');
      await p.locator('#split').focus();
      await p.keyboard.press('End');
      assert.equal(await p.locator('#after').getAttribute('src'), 'after-changed.png');
      assert.equal(await p.locator('#pair').evaluate((e) => e.style.getPropertyValue('--cut')), '100%');
      await p.keyboard.press('Home');
      await p.locator('#alt summary').click();
      await p.locator('details:not(#alt) summary').click();
      assert.equal(await p.locator('#trials tr').count(), report.trials.length + 2);
      assert.equal(
        await p.evaluate(() => document.documentElement.scrollWidth - innerWidth),
        0,
        'expanded comparison overflow',
      );
      await p.evaluate(async () => Promise.all([...document.images].map((i) => i.decode())));
      await p.context().close();
    }
    const p = await fresh(1440, 979);
    await p.goto(pathToFileURL(pageFile).href);
    const q = (s) => p.locator('#' + s);
    await p.waitForFunction(() => document.getElementById('canvasbox').dataset.revision);
    await q('model-open').click();
    await q('model-input').setInputFiles(folder + '/proposal.bdmaterial');
    await p.waitForFunction(
      ([id, n]) => {
        const el = document.getElementById('stage3d');
        return (
          (el.dataset.source === id && el.dataset.variant === n) ||
          document.getElementById('model-notice').classList.contains('error')
        );
      },
      [report.input_sha256, report.target.binding],
    );
    assert.equal(
      await q('stage3d').getAttribute('data-variant'),
      report.target.binding,
      await q('model-notice').textContent(),
    );
    assert.equal(await q('model-backend').textContent(), 'WebGPU');
    await q('model-picker').waitFor({ state: 'hidden' });
    await p.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => r()))));
    await shot(p, name + '-lab');
    await q('model-export').click();
    const event = p.waitForEvent('download');
    await q('save-study').click();
    const download = await event;
    const data = await readStudy(Uint8Array.from(await readFile(await download.path())).buffer);
    await download.delete();
    assert.equal(sha(Buffer.from(data.model)), report.input_sha256);
    assert.deepEqual(data.setup, setup);
    const diff = Math.max(
      ...[...data.view.target, ...data.view.eye].map((v, i) =>
        Math.abs(v - [...report.view.center, ...report.view.eye][i]),
      ),
    );
    assert(diff <= 1e-6, 'camera drift ' + diff);
    await p.context().close();
    console.log(
      name,
      'UI ok. Material Lab opened and re-saved WebGPU study, source and setup match, camera drift',
      diff,
    );
  }
  console.log('console and network issues', errors);
  assert.equal(errors.length, 0);
} finally {
  await browser.close();
}
