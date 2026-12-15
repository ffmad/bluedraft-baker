import { test } from 'node:test';
import { strict as assert } from 'node:assert';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
const apply = runInNewContext(
  readFileSync(new URL('../src/weather.js', import.meta.url), 'utf8') + ';reliefGates;',
);

test('wear recomputes the uncoated surface and follows both wrapped edges', () => {
  const layers = ['base', 'ridge', 'hollow', 'slope', 'height'].map((feature, i) => ({
    raw: new Uint8Array(1024),
    enabled: true,
    parent: -1,
    excludes: [],
    opacity: 1,
    relief_mm: 1,
    weather: i ? { feature, low_mm: 0, high_mm: 0.7, radius_mm: i === 4 ? undefined : 2.75 } : undefined,
  }));
  layers[0].raw[0] = 255;
  apply(layers, 32, 32);
  const tap = (i) => layers.slice(1).map((l) => l.weatherWeights[i]);
  assert.deepEqual(tap(0), [1, 0, 1, 1]);
  assert.deepEqual(tap(815), [0, 0, 0, 0]);
  assert.ok(tap(3)[1] > 0);
  assert.deepEqual(tap(3), tap(29));
  assert.deepEqual(tap(96), tap(928));
  layers[0].opacity = 0;
  apply(layers, 32, 32);
  assert.deepEqual(tap(0), [0, 0, 0, 0]);
  assert.deepEqual(tap(928), [0, 0, 0, 0]);
});
