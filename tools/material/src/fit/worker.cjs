// Embedded into the native CLI. One disposable, offline Chrome profile per job.
// Only the compiled-in stage is bundled. No input from the job is executable.
const fs = require('node:fs/promises');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const os = require('node:os');
const { createRequire } = require('node:module');
const readline = require('node:readline');
const reply = (obj) => process.stdout.write(JSON.stringify(obj) + '\n');
let browser, tmp, page, error;
async function start(source) {
  const local = createRequire(path.resolve(process.env.MATERIAL_DEPS || '.', 'package.json'));
  const { chromium } = local(process.env.MATERIAL_PLAYWRIGHT || 'playwright');
  const build = await local('esbuild').build({
    stdin: { contents: source, sourcefile: 'fit-stage.js' },
    write: false,
    target: 'es2022',
    bundle: true,
    platform: 'browser',
    format: 'iife',
    minify: true,
    logLevel: 'silent',
    plugins: [
      {
        name: 'local-three',
        setup(b) {
          b.onResolve({ filter: /^three($|\/)/ }, ({ path: p }) => ({
            path: local.resolve(p === 'three' ? 'three/webgpu' : p),
          }));
        },
      },
    ],
  });
  tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'bd-fit-gpu-'));
  await fs.writeFile(path.join(tmp, 'stage.js'), build.outputFiles[0].contents, { flag: 'wx' });
  const file = path.join(tmp, 'index.html');
  await fs.writeFile(
    file,
    '<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; script-src \'self\'; img-src blob: data:; connect-src blob:"><input type="file" multiple><script src="./stage.js"></script>',
    { flag: 'wx' },
  );
  browser = await chromium.launch({
    headless: true,
    channel: 'chrome',
    args: ['--disable-background-networking', '--disable-extensions'],
  });
  const ctx = await browser.newContext({ offline: true, acceptDownloads: false, serviceWorkers: 'block' });
  page = await ctx.newPage();
  page.on('pageerror', (e) => {
    error = e.message;
  });
  page.on('request', (req) => {
    if (/^https?:/.test(req.url())) error = 'Unexpected network request';
  });
  page.on('console', (m) => {
    if (m.type() === 'error' || m.type() === 'warning') error = m.text().slice(0, 500);
  });
  await page.goto(pathToFileURL(file).href);
  const gpu = await page.evaluate(() => window.initStage());
  return { ...gpu, chrome: browser.version() };
}
async function main() {
  const reader = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of reader) {
    const msg = JSON.parse(line);
    if (msg.kind === 'quit') break;
    let timer;
    const work = async () => {
      if (msg.kind === 'start') return await start(msg.source);
      const { files, ...args } = msg;
      await page.locator('input').setInputFiles(files);
      return await page.evaluate((a) => window.stage(a), args);
    };
    try {
      const result = await Promise.race([
        work(),
        new Promise((_, reject) => {
          timer = setTimeout(() => reject(Error('WebGPU stage timed out')), 60000);
        }),
      ]);
      if (error) throw Error(error);
      reply({ ok: result });
    } finally {
      clearTimeout(timer);
    }
  }
}
main()
  .catch((e) => {
    reply({ error: String(e.message || e).slice(0, 1800) });
    process.exitCode = 1;
  })
  .finally(async () => {
    await browser?.close();
    if (tmp) await fs.rm(tmp, { recursive: true, force: true });
    process.stdin.destroy();
  });
