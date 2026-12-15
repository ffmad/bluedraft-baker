// Optional build-time dependencies. Never resolve anything from the network.
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';
export async function modelAssets(kernel) {
  const exports = WebAssembly.Module.exports(await WebAssembly.compile(kernel));
  if (!exports.some((e) => e.name === 'evaluate_model'))
    throw Error('Build the Rust worker with --features models');
  const dir = fileURLToPath(new URL('.', import.meta.url));
  const base = process.env.MATERIAL_DEPS
    ? resolve(process.env.MATERIAL_DEPS, 'package.json')
    : import.meta.url;
  const require = createRequire(base);
  const esbuild = require('esbuild');
  const root = resolve(require.resolve('three/webgpu'), '../..');
  const manifest = JSON.parse(await readFile(join(root, 'package.json'), 'utf8'));
  if (manifest.version !== '0.187.0') throw Error('Use three 0.187.0 for the model viewer');
  const lic = await readFile(join(root, 'LICENSE'), 'utf8');
  const result = await esbuild.build({
    absWorkingDir: dir,
    entryPoints: ['object.mjs'],
    outfile: 'object.js',
    platform: 'browser',
    target: 'es2022',
    format: 'iife',
    globalName: 'BluedraftObjectView',
    charset: 'utf8',
    bundle: true,
    minify: true,
    write: false,
    legalComments: 'inline',
    plugins: [
      {
        name: 'three-exports',
        setup(b) {
          b.onResolve({ filter: /^three($|\/)/ }, ({ path }) => ({
            path: require.resolve(path === 'three' ? 'three/webgpu' : path),
          }));
        },
      },
    ],
  });
  const script =
    '/* Three.js ' + manifest.version + '\n' + lic + '\n*/\n' + result.outputFiles[0].text + '\n';
  return {
    css: await readFile(join(dir, 'object.css'), 'utf8'),
    script: script.replace(/<\/script/gi, '<\\/script'),
  };
}
