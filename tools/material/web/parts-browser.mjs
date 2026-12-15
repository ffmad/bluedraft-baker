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
    'Usage: node web/parts-browser.mjs out/lab.html path/to/companion/live out/fresh-dir [webgl]',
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
  p.setDefaultTimeout(30000);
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
    const groups = [
      ['shelf', 'paris-loft-kitchen/kitchen_png.glb', 'oak_shelf', 22, 9],
      ['bowl', 'matcha-atelier/cafe_animated.glb', 'Toasted porcelain', 17, 3],
      ['chip', 'bluedraft-pocket/pocket_animated.glb', 'ECAD_OBJ_Material_0', 31, 3],
    ];
    for (const [id, asset, slot, node, n] of groups) {
      const input = resolve(models, asset);
      await open(input);
      console.log('backend', await q('model-backend').textContent(), id);
      const key = slot + (id === 'chip' ? ' [12]' : '') + ' / #' + node;
      await p.locator('#library button').nth(n).click();
      await ready();
      // A material can be picked as one broad finish or as any individual part.
      await change(key);
      await click('model-focus');
      await shot(id + '-part');
      await click('model-solo');
      await shot(id + '-solo');
      if (id === 'chip') {
        await click('model-source');
        await shot(id + '-solo-original');
        await click('model-source');
        await p.setViewportSize({ width: 390, height: 844 });
        await shot(id + '-phone');
        await p.setViewportSize({ width: 1440, height: 900 });
      }
      await click('model-solo');
      if (id !== 'chip') {
        const rect = await q('stage3d').boundingBox();
        await click('model-source');
        await p.waitForTimeout(220);
        await shot(id + '-source');
        if (id === 'shelf') {
          // The centre ray hits a white bowl. Aim at the exposed right end of the shelf.
          await p.mouse.click(rect.x + rect.width * 0.88, rect.y + rect.height * 0.758);
          await p.waitForTimeout(480);
          assert.equal(await q('model-slots').inputValue(), key);
          assert.equal(await q('model-source').getAttribute('aria-pressed'), 'false');
        } else await click('model-source');
      }
      await click('model-keep');
      if (id === 'bowl') {
        await change(slot);
        await recipe(2);
        await click('model-keep');
        await q('model-clips').selectOption('0');
        await q('model-time').fill('520');
        await click('model-fit');
        await shot(id + '-group');
      }
      await click('model-export');
      await q('model-res').selectOption(id === 'shelf' ? '512' : '128');
      await q('model-samples').selectOption(id === 'shelf' ? '4' : '1');
      await download('save-plan', id + '.material-setup.json');
      const setup = await read(id + '.material-setup.json');
      assert.equal(setup.version, 2);
      assert.deepEqual(setup.bindings[0].part, {
        source: slot,
        node,
        ...(id === 'chip' ? { slot: 12 } : {}),
      });
      await p.locator('#model-bindings button').first().click();
      await q('plan-file').setInputFiles(out(id + '.material-setup.json'));
      await variant(key);
      await click('model-export');
      await download('save-plan', 'restored.json');
      assert.deepEqual(await read('restored.json'), setup);
      await exportGlb(id, input);
      if (id === 'chip') {
        const bytes = await readFile(out(id + '.glb'));
        const gltf = JSON.parse(bytes.subarray(20, 20 + bytes.readUInt32LE(12)));
        assert.notEqual(gltf.nodes[31].mesh, gltf.nodes[43].mesh);
        assert.equal(gltf.animations.length, 15);
      }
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
