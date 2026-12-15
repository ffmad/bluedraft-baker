'use strict';
// Offline material inspector. Original maps and preview edits have separate paths.
const $ = (id) => document.getElementById(id);
const data = JSON.parse($('bundle').textContent);
const size = data.grid,
  count = size * size,
  source = data.recipe,
  masks = new Map();
const pixels = $('view').getContext('2d'),
  chart = $('trace').getContext('2d');
const labels = {
  lit: 'Lit',
  albedo: 'Colour',
  height: 'Height',
  normal: 'Normal',
  roughness: 'Rough',
  metallic: 'Metal',
  mask: 'Mask',
};
const clamp = (x, min = 0, max = 1) => Math.min(max, Math.max(min, x));
const latin = (id) =>
  id
    .split(/[-_]/)
    .map((w) => w[0]?.toUpperCase() + w.slice(1))
    .join(' ');
const sig = (v) => (Math.abs(v) < 1e-8 ? '0' : Number(v.toPrecision(4)).toString());
const linear = (hex) => [1, 3, 5].map((i) => lut[parseInt(hex.slice(i, i + 2), 16)]);
const rel = () => source.tile_mm / size;
let recipe,
  enabled,
  solo,
  selected,
  mode = 'lit',
  shape = 'orb',
  dirty = true,
  scheduled = false,
  current = null;
let lightX = -0.48,
  lightY = 0.55,
  inside = false,
  row = (size / 2) | 0,
  probe = -1,
  previewAspect;
const fieldName = (i) => 'field/' + recipe.layers[i].id;
const maskName = (i) => 'masks/' + recipe.layers[i].id + '.png';
const originalSolo = source.layers.findIndex((l) => l.id === data.settings.only);
const composeArrays = () => ({
  albedo: new Uint8Array(count * 3),
  normal: new Uint8Array(count * 3),
  orm: new Uint8Array(count * 3),
  height: new Float32Array(count),
  coverage: [],
  range: [0, 0],
});
let initial, edited, horizons;
const resetView = () => ({ elevation: 28, azimuth: 24, zoom: 1, lift: 1 });
let viewPose = resetView(),
  orbitStart = null;
function isDraft() {
  return (
    !enabled.every(Boolean) || solo !== originalSolo || JSON.stringify(source) !== JSON.stringify(recipe)
  );
}
async function inflate(str) {
  const packed = Uint8Array.from(atob(str), (c) => c.charCodeAt(0));
  const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream('deflate'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
async function readMaps() {
  if (!window.DecompressionStream)
    throw new Error('Open in a current browser with DecompressionStream support.');
  for (const key of Object.keys(data.maps)) {
    const raw = await inflate(data.maps[key]);
    const channels =
      key === 'height.png' ? 2 : ['orm.png', 'normal.png', 'albedo.png'].includes(key) ? 3 : 1;
    if (raw.length !== count * channels) throw new Error('Invalid map length for ' + key);
    masks.set(key, raw);
  }
  delete data.maps;
  $('bundle').textContent = '';
  initial = {
    albedo: masks.get('albedo.png'),
    normal: masks.get('normal.png'),
    orm: masks.get('orm.png'),
    height: new Float32Array(count),
    range: data.height,
    coverage: recipe.layers.map((l, i) => masks.get(maskName(i))),
  };
  const [lo, hi] = initial.range,
    raw = masks.get('height.png');
  for (let p = 0; p < count; p++)
    initial.height[p] = lo + ((hi - lo) * (raw[2 * p] * 256 + raw[2 * p + 1])) / 65535;
}
function derive() {
  // Re-compose the working copy in linear light from ungated coverage.
  // Field averages differ slightly from a subpixel blend of all layers.
  if (!edited) edited = composeArrays();
  const { albedo, orm, height, normal, coverage } = edited;
  const prepared = recipe.layers.map((l, k) => {
    coverage[k] ??= new Uint8Array(count);
    return {
      ...l,
      raw: masks.get(fieldName(k)),
      color: l.albedo && linear(l.albedo),
      excludes: (l.cutouts || []).map((id) => recipe.layers.findIndex((a) => a.id === id)),
      parent: recipe.layers.findIndex((a) => a.id === l.mask),
      enabled: enabled[k],
    };
  });
  reliefGates(prepared, size, recipe.tile_mm);
  const weights = new Float64Array(prepared.length),
    base = recipe.base,
    c = linear(base.albedo);
  let lo = Infinity,
    hi = -Infinity;
  for (let p = 0; p < count; p++) {
    let red = c[0],
      green = c[1],
      blue = c[2],
      rough = base.roughness,
      metal = base.metallic,
      z = 0;
    for (let k = 0; k < prepared.length; k++) {
      const l = prepared[k];
      let gate = l.parent === -1 ? 1 : l.invert_mask ? 1 - weights[l.parent] : weights[l.parent];
      for (let j = 0; j < l.excludes.length; j++) gate *= 1 - weights[l.excludes[j]];
      if (l.weatherWeights) gate *= l.weatherWeights[p];
      const a = l.enabled ? (l.raw[p] / 255) * l.opacity * gate : 0;
      weights[k] = a;
      coverage[k][p] = Math.round(255 * a);
      if (solo !== -1 && k !== solo) continue;
      if (l.color) {
        red += (l.color[0] - red) * a;
        green += (l.color[1] - green) * a;
        blue += (l.color[2] - blue) * a;
      }
      if (l.roughness != null) rough += (l.roughness - rough) * a;
      if (l.metallic != null) metal += (l.metallic - metal) * a;
      z += l.relief_mm * a;
    }
    const i = 3 * p;
    albedo[i] = byte(red);
    albedo[i + 1] = byte(green);
    albedo[i + 2] = byte(blue);
    orm[i] = 255;
    orm[i + 1] = Math.round(rough * 255);
    orm[i + 2] = Math.round(metal * 255);
    height[p] = z;
    lo = Math.min(lo, z);
    hi = Math.max(hi, z);
  }
  edited.range = [lo, hi];
  for (let p = 0; p < count; p++) {
    const x =
      height[p % size === 0 ? p + size - 1 : p - 1] - height[(p + 1) % size === 0 ? p - size + 1 : p + 1];
    const y = height[(p + size) % count] - height[(count + p - size) % count];
    const z = 2 * rel(),
      scale = 127.5 / Math.sqrt(x * x + y * y + z * z);
    normal[p * 3] = Math.round(x * scale + 127.5);
    normal[p * 3 + 1] = Math.round(y * scale + 127.5);
    normal[p * 3 + 2] = Math.round(z * scale + 127.5);
  }
  return edited;
}
function queue(rebuild = false) {
  dirty ||= rebuild;
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => {
    scheduled = false;
    if (dirty) {
      const draft = isDraft();
      current = draft ? derive() : initial;
      horizons = null;
      const check = data.audit;
      $('badge').textContent = draft
        ? 'Draft preview'
        : !check.consistent
          ? 'Channel mismatch'
          : check.review.length
            ? 'Inspect source'
            : 'Verified maps';
      $('badge').classList.toggle('alert', !draft && (!check.consistent || check.review.length > 0));
      $('badge').classList.toggle('draft', draft);
      $('reset').disabled = !draft;
      $('save').textContent = draft ? 'Save edits' : 'Save recipe';
      updateStack();
      dirty = false;
    }
    paint();
    plot();
  });
}
function studio() {
  const shade = shape === 'relief' && $('depth-shadows').checked && viewPose.lift;
  if (shade) horizons ??= terrainHorizons(current.height, size, rel());
  return analyticStudio({ current, lightX, lightY, viewPose, shadow: shade ? horizons : null });
}
function depth(W, H, buf, shader) {
  const canvas = $('view');
  canvas.classList.add('lit');
  canvas.parentElement.classList.remove('orb');
  $('line').hidden = true;
  $('light').hidden = false;
  const result = reliefImage(
    buf.data,
    W,
    H,
    size,
    recipe.tile_mm,
    current.height,
    current.range,
    terrainColors(current, shader, viewPose),
    viewPose,
  );
  pixels.putImageData(buf, 0, 0);
  $('tilt').textContent = viewPose.elevation + '°';
  $('elevation').value = viewPose.elevation;
  $('depth-scale').value = viewPose.lift;
  $('depth-zoom').value = viewPose.zoom;
  $('hint').textContent =
    'Drag to orbit · ' +
    sig(result.span) +
    ' mm wide · ' +
    (viewPose.lift === 1 ? 'Actual height' : viewPose.lift === 0 ? 'Flat' : viewPose.lift + '× height') +
    (result.steps === 4200 ? ' · Sample limit' : '');
}
function paint() {
  const canvas = $('view'),
    width = canvas.clientWidth,
    height = canvas.clientHeight;
  if (width < 1 || height < 1) return;
  const lit = mode === 'lit',
    orb = lit && shape === 'orb',
    repeats = shape === 'repeat' ? 3 : 1;
  const oblique = shape === 'relief';
  $('depth-control').hidden = !oblique;
  canvas.parentElement.classList.toggle('depth', oblique);
  canvas.setAttribute(
    'aria-label',
    oblique
      ? 'Relief view. Drag or use arrow keys to orbit. Shift-drag moves the light.'
      : 'Material preview. Drag or use the arrow keys to light.',
  );
  const cap = oblique && orbitStart ? 488 : 1000;
  const factor = Math.min(2, window.devicePixelRatio || 1, cap / Math.max(width, height));
  const W = Math.round(width * factor),
    H = Math.round(height * factor);
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const side = orb ? Math.min(W * 0.93, H * 0.8) : Math.min(W, H),
    top = (H - side) * 0.5 + (orb ? H * 0.013 : 0),
    left = (W - side) * 0.5;
  previewAspect = { width: side / factor, top: top / factor, left: left / factor };
  const img = pixels.createImageData(W, H),
    out = img.data;
  const {
    albedo,
    orm,
    height: relief,
    normal,
    coverage,
    range: [lo, hi],
  } = current;
  const span = hi - lo || 1,
    shader = studio();
  if (oblique) {
    depth(W, H, img, shader);
    return;
  }
  const mask = coverage[selected];
  const start = Math.max(0, Math.floor(left)),
    end = Math.min(W, start + Math.floor(side));
  for (let y = Math.floor(top); y < Math.floor(top) + Math.floor(side); y++) {
    const v = (y + 0.5 - Math.floor(top)) / Math.floor(side),
      sy = 1 - 2 * v;
    for (let x = start; x < end; x++) {
      const u = (x + 0.5 - start) / Math.floor(side),
        sx = 2 * u - 1;
      let tx = u,
        ty = v,
        z = 1;
      if (orb) {
        const radial = 1 - sy * sy - sx * sx;
        if (radial <= 0) continue;
        z = Math.sqrt(radial);
        // Azimuthal map over the visible hemisphere, no longitudinal seam.
        const r = Math.sqrt(1 - radial);
        const f = r < 0.00001 ? 1 / Math.PI : Math.asin(r) / (Math.PI * r);
        tx = 0.5 + f * sx;
        ty = 0.5 - f * sy;
      }
      const ix = Math.min(size - 1, Math.floor((tx * repeats - Math.floor(tx * repeats)) * size));
      const iy = Math.min(size - 1, Math.floor((ty * repeats - Math.floor(ty * repeats)) * size));
      const p = iy * size + ix,
        k = p * 3,
        i = (y * W + x) * 4;
      if (lit) {
        shader(out, i, k, orb ? sx : 0, orb ? sy : 0, z);
      } else if (mode === 'albedo' || mode === 'normal') {
        const array = mode === 'albedo' ? albedo : normal;
        out[i] = array[k];
        out[i + 1] = array[k + 1];
        out[i + 2] = array[k + 2];
      } else {
        const c =
          mode === 'roughness'
            ? orm[k + 1]
            : mode === 'metallic'
              ? orm[k + 2]
              : mode === 'height'
                ? (255 * (relief[p] - lo)) / span
                : (mask?.[p] ?? 0);
        out[i] = out[i + 1] = out[i + 2] = c;
      }
      out[i + 3] = 255;
    }
  }
  pixels.putImageData(img, 0, 0);
  canvas.classList.toggle('lit', lit);
  $('light').hidden = !lit;
  canvas.parentElement.classList.toggle('orb', orb);
  $('hint').textContent = orb
    ? 'Drag to light'
    : mode === 'mask'
      ? 'Coverage · ' + latin(recipe.layers[selected].id)
      : repeats === 3
        ? 'Tile repeats every ' + sig(recipe.tile_mm) + ' mm'
        : size + ' px preview';
  if (!orb && shape !== 'repeat' && inside) {
    const l = $('line');
    l.hidden = false;
    Object.assign(l.style, {
      width: previewAspect.width + 'px',
      left: previewAspect.left + 'px',
      top: previewAspect.top + ((row + 0.5) / size) * previewAspect.width + 'px',
    });
  } else $('line').hidden = true;
}
function plot() {
  if (!current) return;
  const c = $('trace'),
    w = c.clientWidth,
    h = c.clientHeight;
  if (!w || !h) return;
  c.width = w * 2;
  c.height = h * 2;
  chart.setTransform(2, 0, 0, 2, 0, 0);
  const {
    range: [lo, hi],
    height,
  } = current;
  const span = hi - lo;
  const ordinate = (value) => (span > 0 ? 5 + (h - 10) * (1 - (value - lo) / span) : h * 0.5);
  for (let i = 0; i < 5; i++) {
    const y = 5 + ((h - 10) * i) / 4;
    chart.fillStyle = '#303534';
    chart.fillRect(0, y, w, 0.5);
  }
  const path = new Path2D();
  for (let i = 0; i < size; i++) {
    const x = ((i + 0.5) / size) * w,
      y = ordinate(height[row * size + i]);
    if (i === 0) path.moveTo(0, y);
    path.lineTo(x, y);
  }
  path.lineTo(w, ordinate(height[row * size + size - 1]));
  chart.strokeStyle = '#97e0c5';
  chart.lineWidth = 1.25;
  chart.stroke(path);
  path.lineTo(w, h);
  path.lineTo(0, h);
  chart.fillStyle = '#89dbbe24';
  chart.fill(path);
  if (probe !== -1) {
    const x = ((probe + 0.5) / size) * w,
      v = height[row * size + probe];
    chart.fillStyle = '#ffbe73';
    chart.fillRect(x, 0, 1, h);
    chart.beginPath();
    chart.arc(x, ordinate(v), 3, 0, Math.PI * 2);
    chart.fill();
    $('point').textContent = 'X ' + sig((probe + 0.5) * rel()) + ' mm  ·  Z ' + sig(v) + ' mm';
  } else $('point').textContent = 'Move over the profile to measure a point';
  $('rowmm').textContent = sig((row + 0.5) * rel()) + ' mm';
  $('hi').textContent = sig(hi);
  $('lo').textContent = sig(lo);
  $('span').textContent = sig(span) + ' mm range';
}

function make(tag, text, props = {}) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  return Object.assign(e, props);
}
function drawMask(canvas, k) {
  const ctx = canvas.getContext('2d'),
    img = ctx.createImageData(40, 40);
  const l = k < 0 ? recipe.base : recipe.layers[k],
    color = linear(l.albedo ?? '#dbf9ed');
  for (let y = 0; y < 40; y++)
    for (let x = 0; x < 40; x++) {
      const p = Math.floor(((y + 0.5) * size) / 40) * size + Math.floor(((x + 0.5) * size) / 40);
      const a = k < 0 ? 1 : current.coverage[k][p] / 255;
      const j = (y * 40 + x) * 4;
      for (let i = 0; i < 3; i++) img.data[j + i] = byte(0.007 * (1 - a) + a * color[i]);
      img.data[j + 3] = 255;
    }
  ctx.putImageData(img, 0, 0);
}
function updateStack() {
  for (const el of $('stack').children) {
    const i = +el.dataset.layer;
    el.dataset.current = i === selected;
    el.classList.toggle('inactive', i >= 0 && (!enabled[i] || (solo >= 0 && solo !== i)));
    const checkbox = el.querySelector('input');
    if (i >= 0) checkbox.checked = enabled[i];
    const btn = el.querySelector('button');
    btn.setAttribute('aria-pressed', String(i === selected));
    drawMask(el.querySelector('canvas'), i);
  }
  $('solo').setAttribute('aria-pressed', String(solo >= 0));
  $('solo').disabled = selected < 0 && solo === -1;
  $('restore').disabled = enabled.every(Boolean) && solo < 0;
  $('mask').hidden = selected < 0;
  $('mask').textContent = mode === 'mask' ? 'View lit' : 'View mask';
  $('command').textContent =
    'bluedraft-material render recipe.json --samples ' +
    data.settings.samples +
    (solo < 0 ? '' : ' --only ' + recipe.layers[solo].id) +
    ' --out ./out/variant';
}
function showMode(id) {
  if (id === 'mask' && selected < 0) return;
  mode = id;
  if (mode !== 'lit' && (shape === 'orb' || shape === 'relief')) shape = 'flat';
  for (const b of $('modes').children) {
    b.setAttribute('aria-pressed', String(b.dataset.mode === id));
    b.disabled = b.dataset.mode === 'mask' && selected < 0;
  }
  for (const b of $('shapes').children) b.setAttribute('aria-pressed', String(b.dataset.shape === shape));
  $('mask').textContent = mode === 'mask' ? 'View lit' : 'View mask';
  queue();
}
function control(target, key, label, type) {
  const wrap = make('label', null, { className: 'controller' });
  const input = make('input', null, { type, value: String(target[key]) });
  input.setAttribute('aria-label', label);
  input.dataset.key = key;
  const value = make('output');
  if (type === 'range') {
    input.min = '0';
    input.max = '1';
    input.step = '0.001';
    input.value = String(target[key]);
  } else if (type === 'number') {
    input.min = -recipe.tile_mm / (recipe.layout?.copies || 1);
    input.max = recipe.tile_mm / (recipe.layout?.copies || 1);
    if (key === 'radius_mm') {
      input.min = Number(input.max) / 65536;
      input.max = Number(input.max) / 2;
    }
    if (key === 'low_mm' || key === 'high_mm') {
      input.max = Number(input.max) * 32;
      input.min = target.feature === 'height' ? -Number(input.max) : 0;
    }
    input.step = 'any';
  }
  function updateText() {
    value.textContent = type === 'color' ? target[key] : type === 'number' ? 'mm' : target[key].toFixed(3);
  }
  input.oninput = () => {
    if (!input.value || !input.validity.valid) return;
    if (key === 'low_mm' && Number(input.value) >= target.high_mm) return;
    if (key === 'high_mm' && Number(input.value) <= target.low_mm) return;
    target[key] = type === 'color' ? input.value : Number(input.value);
    updateText();
    queue(true);
  };
  input.onchange = () => {
    input.value = String(target[key]);
  };
  updateText();
  wrap.append(label, input, value);
  $('props').append(wrap);
}
function select(k) {
  selected = k;
  const base = k < 0;
  const target = base ? recipe.base : recipe.layers[k];
  $('selected').textContent = base ? 'Substrate' : latin(target.id);
  $('spec').textContent = base
    ? 'Uniform base'
    : [
        latin(target.field.kind),
        ...(target.weather ? [latin(target.weather.feature)] : []),
        ...(target.field.kind === 'imprint'
          ? [
              latin(target.field.set),
              latin(target.field.channel),
              recipe.imprints[target.field.set].length_mm + ' mm',
            ]
          : []),
        ...['scale_mm', 'spacing_mm', 'pitch_mm', 'diameter_mm', 'width_mm']
          .filter((a) => target.field[a] != null)
          .map((a) => a.substring(0, a.length - 3) + ' ' + target.field[a] + ' mm'),
      ].join(' · ');
  $('props').replaceChildren();
  if (!base) control(target, 'opacity', 'Coverage', 'range');
  if (target.albedo != null) control(target, 'albedo', 'Colour', 'color');
  if (target.roughness != null) control(target, 'roughness', 'Roughness', 'range');
  if (target.metallic != null) control(target, 'metallic', 'Metallic', 'range');
  if (!base) control(target, 'relief_mm', 'Relief', 'number');
  if (target.weather) {
    if (target.weather.radius_mm != null) control(target.weather, 'radius_mm', 'Radius', 'number');
    control(target.weather, 'low_mm', 'Start', 'number');
    control(target.weather, 'high_mm', 'Full', 'number');
  }
  $('layerInfo').textContent = base
    ? 'Layers blend over the substrate in linear light.'
    : (target.mask
        ? 'Masked by ' + (target.invert_mask ? 'the inverse of ' : '') + latin(target.mask) + '. '
        : '') +
      (target.cutouts?.length ? 'Excluded by ' + target.cutouts.map(latin).join(', ') + '. ' : '') +
      (target.field_key ? 'Shared seed with ' + target.field_key + '. ' : '') +
      (target.weather ? 'Measured on the relief before the first weathered layer. ' : '') +
      'Use Solo to view this layer over the substrate.';
  if (base && mode === 'mask') mode = 'lit';
  showMode(mode);
  if (current) updateStack();
}
function setupStack() {
  $('stack').replaceChildren();
  for (let i = recipe.layers.length - 1; i >= -1; i--) {
    const row = make('div', null, { className: 'layer' });
    row.dataset.layer = i;
    const name = i < 0 ? 'Substrate' : latin(recipe.layers[i].id);
    const lab = make('label');
    if (i >= 0) {
      const input = make('input', null, { type: 'checkbox', checked: true });
      input.setAttribute('aria-label', 'Apply ' + name);
      input.onchange = () => {
        enabled[i] = input.checked;
        if (i === solo && !enabled[i]) solo = -1;
        queue(true);
      };
      lab.append(input);
    }
    const button = make('button');
    const icon = make('canvas', null, { width: 40, height: 40 });
    icon.setAttribute('aria-hidden', 'true');
    const layer = recipe.layers[i];
    button.append(icon, make('strong', name), make('em', layer?.field?.kind ?? 'base'));
    button.onclick = () => {
      if (solo >= 0) {
        solo = i;
        if (i >= 0) enabled[i] = true;
        queue(true);
      }
      select(i);
    };
    row.append(lab, button);
    $('stack').append(row);
  }
}
function reset() {
  recipe = structuredClone(source);
  enabled = recipe.layers.map(() => true);
  solo = originalSolo;
  selected = solo >= 0 ? solo : recipe.layers.length - 1;
}
function sourceChecks() {
  const a = data.audit;
  const n = a.review.length + a.errors.length;
  $('qa-result').textContent = n ? n + ' to inspect' : 'Channels consistent';
  $('qa-result').classList.toggle('alert', !!n);
  $('qa').open = !!n;
  $('qa-input').textContent =
    'Measured on the original ' +
    a.resolution +
    ' × ' +
    a.resolution +
    ' tile at ' +
    sig(a.mm_per_pixel) +
    ' mm/px. Re-render to check any draft edits.';
  for (const note of [...a.errors, ...a.review]) $('qa-notes').append(make('li', note));
  const periods = a.channels.periodicity.translations;
  const repeat = source.layout ? periods.find((x) => x.copies === source.layout.copies) : null;
  const scoreOf = (x) => Math.min(x.u.correlation ?? -1, x.v.correlation ?? -1);
  const lag = repeat ?? periods.reduce((best, x) => (scoreOf(x) > scoreOf(best) ? x : best));
  const pair = (x) =>
    [x.u, x.v].map((m) => (m.correlation === null ? 'flat' : m.correlation.toFixed(3))).join(' / ');
  for (const [label, value, detail] of [
    [
      'Normal direction',
      a.normals.out_of_bounds_texels + ' defects',
      'Peak Δ ' + sig(a.normals.max_vector_error) + ' / ' + sig(a.normals.vector_tolerance),
    ],
    [
      'Height from masks',
      a.height.out_of_bounds_texels + ' defects',
      'Peak Δ ' + sig(a.height.max_mask_residual_mm * 1000) + ' µm',
    ],
    [
      repeat ? 'At source span' : 'Strongest paired repeat',
      pair(lag),
      'U/V correlation · ' + sig(lag.shift_mm) + ' mm',
    ],
    ['Packed roughness', a.orm_mismatches + ' defects', 'Mean ' + sig(a.channels.roughness.mean / 255)],
    [
      'Surface colour',
      'Y′ ' + a.channels.albedo_luma.median,
      'RGB ' + a.channels.albedo_mean_srgb.map(Math.round).join(' '),
    ],
  ]) {
    const el = make('div');
    el.append(make('span', label), make('strong', value), make('span', detail));
    $('qa-metrics').append(el);
  }
  for (const [key, axis] of Object.entries(a.edges_8bit)) {
    if (key.startsWith('masks/')) continue;
    const b = make('tr'),
      th = make('th', latin(key.slice(0, -4)), { scope: 'row' });
    b.append(th);
    for (const d of [axis.u, axis.v]) {
      const t = make('td', d.join.toFixed(2));
      if (d.review) t.className = 'alert';
      b.append(t, make('td', d.interior_mean.toFixed(2)));
    }
    $('qa-edges').append(b);
  }
  $('qa-save').onclick = () => {
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(a, null, 2) + '\n'], { type: 'application/json' }),
    );
    make('a', null, { href: url, download: source.name + '-source-audit.json' }).click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
}
function bind() {
  sourceChecks();
  for (const [id, label] of Object.entries(labels)) {
    const b = make('button', label);
    b.dataset.mode = id;
    b.onclick = () => showMode(id);
    $('modes').append(b);
  }
  for (const b of $('shapes').children)
    b.onclick = () => {
      shape = b.dataset.shape;
      showMode(shape === 'orb' || shape === 'relief' ? 'lit' : mode);
    };
  $('row').max = String(size - 1);
  $('row').value = String(row);
  $('row').oninput = () => {
    row = +$('row').value;
    plot();
    if (inside) queue();
  };
  $('trace').onpointermove = (e) => {
    probe = clamp(Math.floor((size * e.offsetX) / $('trace').clientWidth), 0, size - 1);
    plot();
  };

  for (const entry of [$('trace'), $('row')]) {
    entry.onpointerenter = () => {
      inside = true;
      queue();
    };
    entry.onpointerleave = () => {
      inside = false;
      probe = -1;
      queue();
    };
  }
  $('pin').onclick = () => {
    const edit = document.body.classList.toggle('editing');
    $('pin').setAttribute('aria-pressed', String(edit));
    $('pin').textContent = edit ? 'Show profile' : 'Edit layers';
    if (edit) $('pin').scrollIntoView({ block: 'start' });
    queue();
  };
  $('elevation').oninput = (e) => {
    viewPose.elevation = +e.target.value;
    queue();
  };
  $('depth-zoom').onchange = (e) => {
    viewPose.zoom = +e.target.value;
    queue();
  };
  $('depth-scale').onchange = (e) => {
    viewPose.lift = +e.target.value;
    queue();
  };
  $('depth-shadows').onchange = () => queue();
  $('depth-reset').onclick = () => {
    $('depth-shadows').checked = true;
    viewPose = resetView();
    queue();
  };
  const view = $('view');
  function position(e) {
    if (orbitStart) {
      const { x, y, azimuth, elevation } = orbitStart;
      viewPose.azimuth = (azimuth - (e.clientX - x) * 0.48) % 360;
      viewPose.elevation = clamp(Math.round(elevation + (e.clientY - y) * 0.3), 12, 88);
      queue();
      return;
    }
    const box = view.getBoundingClientRect();
    lightX = clamp((2 * (e.clientX - box.left)) / box.width - 1, -0.975, 0.975);
    lightY = clamp(1 - (2 * (e.clientY - box.top)) / box.height, -0.975, 0.975);
    queue();
  }
  view.onpointerdown = (e) => {
    if (mode !== 'lit') return;
    if (!e.isPrimary) return;
    view.setPointerCapture(e.pointerId);
    if (shape === 'relief' && !e.shiftKey) {
      orbitStart = { x: e.clientX, y: e.clientY, ...viewPose };
      return;
    }
    position(e);
  };
  view.onpointermove = (e) => {
    if (view.hasPointerCapture(e.pointerId)) position(e);
  };
  view.onlostpointercapture = () => {
    if (orbitStart) {
      orbitStart = null;
      queue();
    }
  };
  view.onkeydown = (e) => {
    if (mode !== 'lit' || !e.key.startsWith('Arrow')) return;
    e.preventDefault();
    if (shape === 'relief' && !e.shiftKey) {
      viewPose.azimuth =
        (viewPose.azimuth + 5 * (Number(e.key === 'ArrowRight') - Number(e.key === 'ArrowLeft'))) % 360;
      viewPose.elevation = clamp(
        viewPose.elevation + 2 * (Number(e.key === 'ArrowUp') - Number(e.key === 'ArrowDown')),
        12,
        88,
      );
      queue();
      return;
    }
    lightX = clamp(
      lightX + Number(e.key === 'ArrowRight') * 0.08 - Number(e.key === 'ArrowLeft') * 0.08,
      -0.975,
      0.975,
    );
    lightY = clamp(
      lightY + Number(e.key === 'ArrowUp') * 0.08 - Number(e.key === 'ArrowDown') * 0.08,
      -0.975,
      0.975,
    );
    queue();
  };
  $('light').onclick = () => {
    lightX = -0.48;
    lightY = 0.55;
    queue();
  };
  $('mask').onclick = () => showMode(mode === 'mask' ? 'lit' : 'mask');
  $('restore').onclick = () => {
    solo = -1;
    enabled.fill(true);
    queue(true);
  };
  $('solo').onclick = () => {
    solo = solo === -1 ? selected : -1;
    if (solo >= 0) enabled[solo] = true;
    queue(true);
  };
  $('reset').onclick = () => {
    reset();
    select(selected);
    queue(true);
  };
  $('save').disabled = false;
  $('save').onclick = () => {
    const copy = structuredClone(recipe);
    copy.layers.forEach((l, i) => {
      if (!enabled[i]) l.opacity = 0;
    });
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(copy, null, 2) + '\n'], { type: 'application/json' }),
    );
    const link = make('a', null, {
      href: url,
      download: copy.name + (isDraft() ? '-variant' : '') + '.json',
    });
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  };
  new ResizeObserver(() => queue()).observe(view);
}
async function start() {
  reset();
  await readMaps();
  const name = latin(recipe.name);
  document.title = name + ' · BlueDraft';
  $('name').textContent = name;
  $('summary').textContent =
    recipe.tile_mm +
    ' mm tile  ·  ' +
    recipe.resolution +
    '²  ·  ' +
    size +
    '² preview  ·  seed ' +
    recipe.seed;
  $('digest').textContent = 'Recipe SHA-256  ' + data.source;
  $('loading').hidden = true;
  document.querySelector('main').hidden = false;
  setupStack();
  bind();
  select(selected);
  queue(true);
}
start().catch((error) => {
  $('loading').hidden = false;
  $('loading').textContent = error.message;
  console.error(error);
});
