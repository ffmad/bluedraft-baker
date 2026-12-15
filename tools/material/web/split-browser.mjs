// Check what actually reached the display. Use an embedded study with visibly
// different materials and an animated part. No server or external requests.
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import { mkdir, writeFile, readFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
const [file, dest, mode = 'webgpu', layout = 'wide', variant = 'single'] = process.argv.slice(2);
if (!dest || !['webgpu', 'webgl'].includes(mode))
  throw Error('Use page.html new-directory webgpu|webgl wide|phone|short');
const req = createRequire(import.meta.url);
const { chromium } = req(process.env.MATERIAL_PLAYWRIGHT || 'playwright');
const sharp = req(process.env.MATERIAL_SHARP || 'sharp');
await mkdir(dest);
const out = (s) => resolve(dest, s);
const url = pathToFileURL(resolve(file)).href + (mode === 'webgl' ? '?backend=webgl' : '');
const [width, height, dpr] = {
  wide: [1440, 900, 1],
  phone: [390, 844, 2.6],
  short: [844, 390, 1.5],
  small: [320, 658, 2],
  laptop: [1140, 754, 1.25],
}[layout];
const report = { mode, width, height, dpr, variant, measurements: [], problems: [] },
  issues = report.problems;
const browser = await chromium.launch({
  channel: 'chrome',
  headless: true,
  args: ['--disable-background-networking', '--disable-extensions'],
});
const ctx = await browser.newContext({
  offline: true,
  viewport: { width, height },
  deviceScaleFactor: dpr,
  hasTouch: layout === 'phone',
  acceptDownloads: true,
});
const page = await ctx.newPage();
page.setDefaultTimeout(16000);
const q = (s) => page.locator('#' + s),
  click = (s) => q(s).click();
page.on('request', (r) => {
  if (/^https?:/.test(r.url())) issues.push(r.url());
});
page.on('pageerror', (e) => issues.push(e.message));
page.on('console', (m) => {
  if (['error', 'warning'].includes(m.type())) issues.push(m.text().slice(0, 200));
});
async function settle(frames = 4) {
  await page.evaluate(async (n) => {
    for (let i = 0; i < n; i++) await new Promise(requestAnimationFrame);
  }, frames);
}
async function snap(name) {
  await settle();
  await page.screenshot({ path: out(name + '.jpg'), quality: 91, scale: 'css' });
}
async function pixels() {
  await settle();
  // Capture the real canvas without the interactive controls. CSS has no effect
  // on camera state, scissor bounds or model visibility in the renderer.
  const buffer = await q('stage3d').screenshot({
    style: '.model-tools,#model-curtain,#model-notice,#busy{visibility:hidden!important}',
    scale: 'css',
  });
  return sharp(buffer).removeAlpha().raw().toBuffer({ resolveWithObject: true });
}
function judge(a, b, wipe, pct) {
  const { width: w, height: h } = a.info;
  assert.deepEqual(wipe.info, b.info);
  assert.deepEqual(wipe.info, a.info);
  const delta = (img, p, j) => Math.abs(img.data[p] - j);
  let total = 0,
    count = 0,
    mismatch = 0;
  const values = [0, 0],
    n = [0, 0],
    defect = [0, 0];
  for (let y = 2; y < h - 2; y++)
    for (let x = 2; x < w - 2; x++) {
      if (Math.abs(x - (w * pct) / 100) < 3) continue;
      const side = Number(x > (w * pct) / 100);
      const base = side ? b : a;
      for (let c = 0; c < 3; c++) {
        const p = (y * w + x) * 3 + c;
        const err = delta(wipe, p, base.data[p]);
        values[side] += err;
        n[side]++;
        if (err > 4) {
          mismatch++;
          defect[side]++;
        }
        total += delta(b, p, a.data[p]);
        count++;
      }
    }
  const row = {
    pct,
    width: w,
    height: h,
    signal: total / count,
    mae: values.map((v, i) => v / n[i]),
    wrong: defect.map((v, i) => v / n[i]),
    mismatch: mismatch / count,
  };
  report.measurements.push(row);
  console.log(row);
  return row;
}
async function range(pct) {
  const h = q('model-grip');
  const curtain = await q('model-curtain').boundingBox();
  const box = await h.boundingBox();
  const y = box.y + box.height * 0.55;
  await page.mouse.move(box.x + box.width * 0.5, y);
  await page.mouse.down();
  await page.mouse.move(curtain.x + (curtain.width * pct) / 100, y, { steps: 5 });
  await page.mouse.up();
  assert.equal(await h.getAttribute('aria-valuenow'), String(pct));
}
const dual = variant.startsWith('pair');
async function downloadSetup(id) {
  await click('model-export');
  assert.equal(await q('save-title').textContent(), 'Save look ' + id.toUpperCase());
  await snap('save');
  const [d] = await Promise.all([page.waitForEvent('download'), click('save-plan')]);
  const stream = await d.createReadStream(),
    chunks = [];
  for await (const c of stream) chunks.push(c);
  const result = JSON.parse(Buffer.concat(chunks));
  await d.delete();
  await click('cancel-model');
  return result;
}
async function checkEdits() {
  await pick('a');
  const first = await downloadSetup('a');
  const name = await q('model-slots').inputValue();
  const change = async (index) => {
    await page.locator('#library button').nth(index).click();
    await wait();
    const val = await q('title').textContent();
    await click('model-keep');
    return val;
  };
  const labelA = await change(5);
  await pick('b');
  const second = await downloadSetup('b');
  assert.equal(first.input_sha256, second.input_sha256);
  assert.notDeepEqual(first, second);
  const labelB = await change(4);
  assert.notEqual(labelA, labelB);
  const lastB = await downloadSetup('b');
  assert.notDeepEqual(second, lastB);
  await pick('a');
  assert.equal(await q('title').textContent(), labelA);
  const lastA = await downloadSetup('a');
  assert.notDeepEqual(first, lastA);
  assert.deepEqual(
    first.bindings.filter((x) => x.material !== name),
    lastA.bindings.filter((x) => x.material !== name),
  );
  await click('undo');
  await wait();
  assert.deepEqual(await downloadSetup('a'), first);
  await pick('b');
  assert.deepEqual(await downloadSetup('b'), lastB);
  await click('undo');
  await wait();
  assert.deepEqual(await downloadSetup('b'), second);
  await pick('a');
  await click('redo');
  await wait();
  assert.deepEqual(await downloadSetup('a'), lastA);
  await pick('b');
  await click('redo');
  await wait();
  assert.deepEqual(await downloadSetup('b'), lastB);
  assert.equal(await q('model-time').inputValue(), '420');
  await click('model-compare');
  await q('quality').selectOption('320');
  await wait();
  await q('model-curtain').waitFor({ state: 'hidden' });
  await click('model-compare');
  await q('model-grip').waitFor();
  await snap('changed');
  await click('model-compare');
  await click('model-export');
  page.once('dialog', (d) => d.accept());
  await click('close-look');
  await q('model-looks').waitFor({ state: 'hidden' });
  const upload = (setup) =>
    q('look-file').setInputFiles({
      name: 'proposal.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify(setup)),
    });
  await upload({ ...first, input_sha256: 'f'.repeat(64) });
  await page.waitForFunction(() =>
    document.querySelector('#model-progress').textContent.includes('different source'),
  );
  await upload(first);
  await q('model-grip').waitFor();
  await click('model-compare');
  assert.deepEqual(await downloadSetup('a'), lastB);
  await pick('b');
  assert.deepEqual(await downloadSetup('b'), first);
  await click('model-export');
  page.once('dialog', (d) => d.accept());
  await click('close-look');
  await click('copy-look');
  await page.waitForFunction(
    () => document.getElementById('look-b').getAttribute('aria-pressed') === 'true',
  );
  await wait();
  assert.deepEqual(await downloadSetup('b'), first);
  await pick('a');
  assert.deepEqual(await downloadSetup('a'), first);
  report.edits = true;
  console.log(
    'Two editable studies, isolated history, quality, source check, alternate import and duplication OK',
  );
}
async function pick(id) {
  await click('look-' + id);
  await page.waitForFunction(
    (id) => document.getElementById('look-' + id).getAttribute('aria-pressed') === 'true',
    id,
  );
  await wait();
  await settle(5);
}
async function samples(label, values) {
  await settle(9);
  let a, b;
  if (dual) {
    await pick('a');
    a = await pixels();
    await pick('b');
    b = await pixels();
    if (label === 'motion') await pick('a');
  } else {
    b = await pixels();
    await click('model-source');
    await settle(6);
    a = await pixels();
  }
  await click('model-compare');
  const grip = q('model-grip');
  await grip.waitFor();
  await snap(label);
  for (const pct of values) {
    if ((await grip.getAttribute('aria-valuenow')) !== String(pct)) await range(pct);
    judge(a, b, await pixels(), pct);
  }
}
const wait = async () => {
  await page.waitForFunction(
    () =>
      document.getElementById('stage3d')?.dataset.variant || document.querySelector('#model-notice.error'),
  );
  assert.ok(await q('stage3d').getAttribute('data-variant'), await q('model-notice').textContent());
  await q('model-compare').waitFor();
  await settle(4);
};
try {
  const start = performance.now();
  await page.goto(url);
  await wait();
  report.readyMs = performance.now() - start;
  assert.equal(await q('model-backend').textContent(), mode === 'webgpu' ? 'WebGPU' : 'WebGL2');
  if (dual) {
    assert.equal(await q('look-a').getAttribute('aria-pressed'), 'true');
    await snap('look-a');
    // Cold comparison should prepare the other look on demand and leave A active.
    await click('model-compare');
    await q('model-grip').waitFor();
    assert.equal(await q('look-a').getAttribute('aria-pressed'), 'true');
    await snap('initial');
    await click('model-compare');
    await pick('b');
    await snap('look-b');
  }
  await samples('still', [50, 23, 77]);
  const n = q('model-grip');
  await n.press('Shift+ArrowLeft');
  assert.equal(await n.getAttribute('aria-valuenow'), '67');
  await n.press('Escape');
  await n.waitFor({ state: 'hidden' });
  if (!(await q('model-play').isVisible())) {
    await q('model-clips').selectOption('0');
  }
  // Move and pause using normal controls. Restoring the other side must not
  // restart the animation or change the selected surface.
  await click('model-compare');
  await click('model-play');
  await page.waitForTimeout(540);
  await click('model-play');
  const t = await q('model-time').inputValue();
  assert.ok(+t > 0);
  await click('model-compare');
  await q('model-time').fill('420');
  await samples('motion', [36, 67]);
  assert.equal(await q('model-time').inputValue(), '420');
  const area = await q('stage3d').boundingBox();
  const { x, y, width: w, height: h } = area;
  await page.mouse.move(x + w * 0.27, y + h * 0.6);
  await page.mouse.down();
  await page.mouse.move(x + w * 0.15, y + h * 0.49, { steps: 4 });
  await page.mouse.up();
  await settle(36);
  await snap('orbit');
  await click('model-compare');
  await samples('orbit-pair', [54]);
  await click('model-source');
  await n.waitFor({ state: 'hidden' });
  await click('model-source');
  assert.equal(await q('model-time').inputValue(), '420');
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
  assert.equal(
    await page.evaluate(
      () =>
        document.querySelector('#model-top').getBoundingClientRect().right >
        document.querySelector('#model-review').getBoundingClientRect().left,
    ),
    false,
  );
  if (variant === 'pair-edit') await checkEdits();
  if (variant === 'pair-export') {
    const jobs = [];
    for (const letter of ['a', 'b']) {
      await pick(letter);
      await click('model-export');
      const saveFile = async (id, path) => {
        const [d] = await Promise.all([page.waitForEvent('download', { timeout: 60000 }), click(id)]);
        assert.ok(d.suggestedFilename().includes('-look-' + letter), d.suggestedFilename());
        await d.saveAs(out(path));
        await d.delete();
      };
      await saveFile('save-plan', letter + '-setup.json');
      await click('bake-model');
      await q('get-model').waitFor({ timeout: 65000 });
      await saveFile('get-model', letter + '.glb');
      await saveFile('get-receipt', letter + '.json');
      await click('cancel-model');
      const result = JSON.parse(await readFile(out(letter + '.json'), 'utf8'));
      jobs.push(result.output_sha256);
      console.log(letter, result.output_sha256);
    }
    assert.notEqual(...jobs);
    report.exports = jobs;
  }
  assert.deepEqual(issues, []);
  assert.ok(
    report.measurements.some((r) => r.signal > 1),
    'choose an example with a perceptible difference',
  );
  assert.ok(
    report.measurements.every((r) => r.mae.every((k) => k < 0.8) && r.wrong.every((v) => v < 0.01)),
    'split differs from the two full reference frames',
  );
} catch (e) {
  console.log(String(e), issues.slice(0, 2), await byText());
  await page.screenshot({ path: out('failure.jpg'), quality: 87, scale: 'css' });
  throw e;
} finally {
  await browser.close();
  await writeFile(out('results.json'), JSON.stringify(report, null, 2));
}
async function byText() {
  return (await page.locator('#model-notice,#model-error').allTextContents()).join(' ');
}
