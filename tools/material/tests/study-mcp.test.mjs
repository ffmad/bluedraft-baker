// Pass MATERIAL_CLI=/absolute/path/to/bluedraft-material. Exercises actual pipes and the CLI, no SDK.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, execFileSync } from 'node:child_process';
import { once } from 'node:events';
import { mkdtemp, writeFile, readFile, rm, readdir, mkdir, symlink } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { tmpdir } from 'node:os';
import { createHash } from 'node:crypto';
import { createInterface } from 'node:readline';
import { make } from '../web/fixture.mjs';
import { makeStudy, readStudy } from '../web/study.mjs';
const digest = (b) => createHash('sha256').update(new Uint8Array(b)).digest('hex');
const command = process.env.MATERIAL_CLI && resolve(process.env.MATERIAL_CLI);

async function session(args, callback) {
  const child = spawn(command, ['mcp', ...args], { stdio: ['pipe', 'pipe', 'inherit'] });
  const end = once(child, 'exit');
  const reader = createInterface({ input: child.stdout })[Symbol.asyncIterator]();
  let id = 0;
  async function request(method, params) {
    child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id: ++id, method, params }) + '\n');
    const { value, done } = await reader.next();
    assert.equal(done, false);
    const resp = JSON.parse(value);
    assert.equal(resp.id, id);
    if (resp.error) throw Error(resp.error.code + ' ' + resp.error.message);
    return resp.result;
  }
  const call = async (name, args = {}, error = false) => {
    const r = await request('tools/call', { name, arguments: args });
    assert.equal(r.isError, error, r.content[0].text);
    if (!error) assert.deepEqual(r.structuredContent, JSON.parse(r.content[0].text));
    return error ? r.content[0].text : r.structuredContent;
  };
  try {
    await request('initialize', {
      protocolVersion: '2025-11-25',
      clientInfo: { name: 'material-study-check', version: '1' },
      capabilities: {},
    });
    child.stdin.write('{"jsonrpc":"2.0","method":"notifications/initialized"}\n');
    await callback(
      (await request('tools/list', {})).tools.map((t) => t.name),
      call,
    );
  } finally {
    child.stdin.end();
    await end;
  }
}
test(
  'MCP study tools are opt-in and preserve the chosen model, approved proposal and camera',
  { skip: !command, timeout: 30000 },
  async () => {
    const tmp = await mkdtemp(join(tmpdir(), 'bdmaterial-'));
    const file = join(tmp, 'test.bdmaterial'),
      root = join(tmp, 'proofs');
    const args = ['--max-res', '256', '--max-samples', '1', '--root', root];
    try {
      const model = make();
      const recipe = JSON.parse(await readFile(new URL('../examples/ash-glaze.json', import.meta.url)));
      recipe.math = 'portable-v1';
      const material = 'Sample 1';
      const setup = {
        format: 'bluedraft.material-setup',
        version: 1,
        resolution: 256,
        samples: 4,
        input_sha256: digest(model),
        bindings: [{ material, panels: false, detail_only: false, normal_scale: 0.7, recipe }],
      };
      const view = {
        active: material,
        eye: [0, 1, 2],
        target: [0, 0, 0],
        aspect: 1.33,
        track: true,
        solo: false,
        clip: -1,
        seconds: 0,
        preview: 320,
      };
      const bytes = Buffer.from(await (await makeStudy(model, setup, view)).arrayBuffer());
      await writeFile(file, bytes);
      await mkdir(root);
      await session(args, async (tools, call) => {
        assert.equal(tools.length, 10);
        assert.ok(!tools.includes('material_study'));
        await assert.rejects(call('material_study', {}), /-32602 Unknown tool/);
      });
      await session([...args, '--study', file], async (tools, call) => {
        assert.equal(tools.length, 13);
        const query = await call('material_study');
        assert.equal(query.input_sha256, digest(model));
        assert.equal((await call('material_study', { material })).binding.recipe.name, recipe.name);
        await call('material_study', { path: file }, true);
        // The operator owns the path. Replacing the file cannot retarget this session.
        await writeFile(file, 'replaced');
        const change = { material, preset: 'honey-oak', seed: 23 };
        const proposal = { changes: [change], res: 128, samples: 1 };
        for (const bad of [
          { res: 1024 },
          { samples: 4 },
          { changes: [{ ...change, part: { node: 1 } }] },
          { changes: [{ ...change, material: 'other' }] },
          { changes: [change, change] },
          { changes: [{ ...change, recipe }] },
          { changes: [{ ...change, normal_scale: 9 }] },
          { changes: [{ ...change, seed: 9007199254740992 }] },
          { input: file },
        ])
          await call('material_try_finish', { ...proposal, ...bad }, true);
        const trial = await call('material_try_finish', proposal);
        assert.equal(trial.written, false);
        assert.equal(trial.changes[0].after.seed, 23);
        const submit = { output: 'chair', review_sha256: trial.review_sha256 };
        await call('material_try_finish', { ...proposal, changes: [{ material }] }, true);
        await call('material_finish', submit, true);
        const second = await call('material_try_finish', {
          ...proposal,
          changes: [{ ...change, seed: 54 }],
        });
        assert.notEqual(trial.review_sha256, second.review_sha256);
        await call('material_finish', submit, true);
        assert.deepEqual(await readdir(root), []);
        const req = { ...submit, review_sha256: second.review_sha256 };
        await call('material_finish', { ...req, output: '../escape' }, true);
        await symlink(tmp, join(root, 'link'), 'dir');
        await call('material_finish', { ...req, output: 'link' }, true);
        const result = await call('material_finish', req);
        assert.equal(result.verified, true);
        assert.equal(result.output_sha256, digest(await readFile(result.model)));
        const baked = await readStudy(Uint8Array.from(await readFile(result.study)).buffer);
        assert.deepEqual(baked.view, view);
        assert.deepEqual(baked.model, model);
        const next = baked.setup.bindings[0];
        assert.equal(next.recipe.seed, 54);
        assert.equal(next.recipe.math, 'portable-v1');
        assert.equal(next.recipe.name, 'honey-oak');
        assert.equal(next.normal_scale, 0.7);
        await call('material_finish', req, true);
        assert.equal(await readFile(file, 'utf8'), 'replaced');
        const verify = JSON.parse(
          execFileSync(
            command,
            ['verify-finish', join(root, 'chair'), '--input', result.study, '--reproduce'],
            { encoding: 'utf8' },
          ),
        );
        assert.equal(verify.output_sha256, result.output_sha256);
        await writeFile(file, bytes);
        assert.throws(
          () =>
            execFileSync(command, ['verify-finish', join(root, 'chair'), '--input', file], {
              stdio: 'pipe',
            }),
          /differs/,
        );
      });
    } finally {
      await rm(tmp, { force: true, recursive: true });
    }
  },
);
