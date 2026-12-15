// Optional browser projection math tests, using Node's built-in test runner.
import { test } from 'node:test';
import { strict as assert } from 'node:assert';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
const project = runInNewContext(
  readFileSync(new URL('../src/relief.js', import.meta.url), 'utf8') + ';reliefImage;',
);
function render(
  n,
  view,
  { tile = n, scale = 1, width = n, height = n, step = false, displacement = 0 } = {},
) {
  const samples = new Float32Array(n * n),
    rgb = new Uint8ClampedArray(n * n * 3);
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const p = n * j + i;
      rgb.set([i, j, step && j === n / 2 + 3 ? 255 : 0], 3 * p);
      samples[p] = displacement + (step && j === n / 2 + 3 ? 8 * scale : 0);
    }
  const dst = new Uint8ClampedArray(width * height * 4);
  const stats = project(
    dst,
    width,
    height,
    n,
    tile,
    samples,
    [displacement, displacement + (step ? 8 * scale : 0)],
    rgb,
    view,
  );
  return { stats, dst, at: (x, y) => Array.from(dst.slice((y * width + x) * 4, (y * width + x + 1) * 4)) };
}
const front = { elevation: 90, azimuth: 0, zoom: 1, lift: 1 };
test('overhead and quarter-turn camera sample the expected texel centres', () => {
  const a = render(64, front),
    b = render(64, { ...front, azimuth: 90 });
  for (let j = 0; j < 64; j++)
    for (let i = 0; i < 64; i++) {
      assert.deepEqual(a.at(i, j), [i, j, 0, 255]);
      assert.deepEqual(b.at(i, j), [j, 63 - i, 0, 255]);
    }
});
test('real elevation foreshortens and the near ridge occludes the far surface', () => {
  const view = { ...front, elevation: 30 },
    screen = render(64, view);
  assert(Math.abs(screen.at(24, 41)[1] - screen.at(24, 33)[1] - 16) <= 1);
  const ridge = render(64, view, { step: true });
  assert(ridge.at(32, 31)[2] > 170);
  assert(ridge.at(32, 31)[1] > screen.at(32, 31)[1] + 3);
  const half = render(64, view, { step: true, tile: 32, scale: 0.5 });
  assert.deepEqual(half.dst, ridge.dst);
  const moved = render(64, view, { step: true, displacement: -47 });
  assert.deepEqual(moved.dst, ridge.dst);
});
test('no unfilled pixels across wrap joins, magnification, shallow angles or negative heights', () => {
  for (const elevation of [12, 29, 88])
    for (const zoom of [0.5, 1, 16])
      for (const azimuth of [-315, 22, 270]) {
        const frame = render(
          64,
          { elevation, zoom, azimuth, lift: 40 },
          { width: 91, height: 107, step: true, displacement: -8 },
        );
        for (let i = 3; i < frame.dst.length; i += 4) assert.equal(frame.dst[i], 255);
        assert(frame.stats.steps <= 4200);
      }
});

const { terrainLight, terrainHorizons } = runInNewContext(
  readFileSync(new URL('../src/relief.js', import.meta.url), 'utf8') + ';({terrainLight,terrainHorizons});',
);
test('horizon is measured in mm, wraps to the next tile and shadows face away from the light', () => {
  const n = 64,
    plane = new Float32Array(n * n);
  for (let i = 0; i < n; i++) plane[i * n] = 4;
  const h = terrainHorizons(plane, n, 0.5);
  const toRight = terrainLight(h, 1, 0, 0.75, 1),
    toLeft = terrainLight(h, -1, 0, 0.75, 1);
  assert.equal(h[(n - 1) * 8], 8);
  assert.equal(toRight.visibility(63), 0);
  assert.equal(toRight.visibility(1), 1);
  assert.equal(toLeft.visibility(1), 0);
  assert.equal(toLeft.visibility(63), 1);
  assert.equal(toRight.sky(0), 1);
  assert(toRight.sky(1) < 0.8);
  assert.equal(terrainLight(h, 1, 0, 0.75, 0).sky(1), 1);
});
