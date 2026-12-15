// Surface projection and lighting are deliberately independent of the bake.
// Flat maps show the exported channels. Depth samples physical displacements.
const clamp = (x, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, x));
const by = (id) => document.getElementById(id);
const num = (n) => Number(n.toPrecision(4)).toString();
const plate = by('view'),
  holder = by('canvasbox'),
  ctx = plate.getContext('2d');
const original = () => ({ lightX: -0.47, lightY: 0.45, azimuth: 24, elevation: 28, zoom: 1, lift: 1 });
let orbit = original(),
  shape = 'orb',
  channel = 'lit',
  comparison = false,
  drag,
  dirty;
let picture, reference;
function surface(recipe, p) {
  const data = p.maps,
    [lo, hi] = p.range,
    n = p.resolution;
  const raw = data['height.png'],
    heights = new Float32Array(n * n);
  for (let i = 0; i < n * n; i++)
    heights[i] = lo + ((hi - lo) * ((raw[i * 2] << 8) + raw[2 * i + 1])) / 65535;
  return {
    n,
    range: p.range,
    mm: recipe.tile_mm,
    data,
    height: heights,
    albedo: data['albedo.png'],
    normal: data['normal.png'],
    orm: data['orm.png'],
  };
}
function swatch(el, raw, side, rgb) {
  el.width = el.height = side;
  const target = el.getContext('2d'),
    img = target.createImageData(side, side);
  for (let i = 0; i < side * side; i++) {
    const s = 4 * i,
      j = 3 * i;
    for (let k = 0; k < 3; k++) img.data[s + k] = rgb ? 14 + ((rgb[k] - 14) * raw[i]) / 255 : raw[j + k];
    img.data[s + 3] = 255;
  }
  target.putImageData(img, 0, 0);
}
function imageOf(field, w, h, cut) {
  const depth = shape === 'relief',
    sphere = shape === 'orb',
    repeat = shape === 'repeat' ? 3 : 1;
  const { n, range, mm, albedo, orm, normal, data, height } = field;
  const mask = data['masks/' + activeId() + '.png'];
  const scaleZ =
    comparison && reference
      ? [Math.min(reference.range[0], picture.range[0]), Math.max(reference.range[1], picture.range[1])]
      : range;
  const lit = channel === 'lit',
    rangeZ = scaleZ[1] - scaleZ[0] || 1;
  const img = ctx.createImageData(w, h),
    pixels = img.data;
  // Keep the silhouette clear of controls even on a phone in portrait.
  const modes = by('modes');
  const edge = ((modes.offsetLeft + modes.clientWidth + 8) * w) / holder.clientWidth;
  const ceiling = ((modes.offsetTop + modes.clientHeight + 6) * h) / holder.clientHeight;
  const nominal = Math.floor(Math.min((sphere ? 0.89 : 0.9) * h, 0.95 * w));
  const reserve =
    Math.pow(Math.max(0, w / 2 - edge), 2) + Math.pow(Math.max(0, h / 2 - ceiling), 2) <
    Math.pow(nominal * 0.5, 2);
  const ruled = !sphere && (w - nominal) * 0.5 < edge;
  const small = reserve || ruled;
  const planeSide = small ? Math.floor(Math.min(nominal, Math.max(25, h - 1.7 * ceiling))) : nominal;
  const dy = small ? 0.15 * ceiling : 0;
  const shader =
    lit &&
    analyticStudio({
      current: field,
      lightX: orbit.lightX,
      lightY: orbit.lightY,
      viewPose: orbit,
      shadow: depth && orbit.lift ? (field.horizons ??= terrainHorizons(height, n, mm / n)) : null,
    });
  function color(buf, out, k, gx, gy, gz) {
    const base = k * 3;
    if (lit) {
      shader(buf, out, base, gx, gy, gz);
      return;
    }
    if (channel === 'albedo' || channel === 'normal') {
      const raw = channel === 'normal' ? normal : albedo;
      buf[out] = raw[base];
      buf[out + 1] = raw[base + 1];
      buf[out + 2] = raw[base + 2];
    } else {
      const v =
        channel === 'roughness'
          ? orm[base + 1]
          : channel === 'metallic'
            ? orm[base + 2]
            : channel === 'height'
              ? (255 * (height[k] - scaleZ[0])) / rangeZ
              : mask?.[k] || 0;
      buf[out] = buf[out + 1] = buf[out + 2] = v;
    }
  }
  if (depth) {
    const colors = lit ? terrainColors(field, shader, orbit) : new Uint8ClampedArray(n * n * 3);
    if (!lit) for (let i = 0; i < n * n; i++) color(colors, 3 * i, i, 0, 0, 1);
    reliefImage(pixels, w, h, n, mm, height, range, colors, orbit);
  } else {
    const d = planeSide;
    for (let y = 0; y < h; y++) {
      const sy = (h - 1 - 2 * (y - dy)) / d;
      if (Math.abs(sy) > 1) continue;
      const z2 = 1 - sy * sy;
      for (let x = cut[0]; x < cut[1]; x++) {
        const sx = (2 * x + 1 - w) / d;
        if (Math.abs(sx) > 1) continue;
        const z = sphere ? z2 - sx * sx : 1;
        if (z <= 0) continue;
        const radius = sphere ? Math.sqrt(1 - z) : 1;
        const fac = sphere
          ? radius < 0.00001
            ? 1 / Math.PI
            : Math.asin(radius) / (Math.PI * radius)
          : 0.5;
        const u = (0.5 + (sx * fac) / orbit.zoom) * repeat,
          v = (0.5 - (sy * fac) / orbit.zoom) * repeat;
        const ix = Math.min(n - 1, Math.floor((u - Math.floor(u)) * n)),
          iy = Math.min(n - 1, Math.floor((v - Math.floor(v)) * n));
        const dest = 4 * (y * w + x);
        color(pixels, dest, iy * n + ix, sphere ? sx : 0, sphere ? sy : 0, Math.sqrt(z));
        pixels[dest + 3] = sphere ? 255 * clamp(z * d * 0.32) : 255;
      }
    }
  }
  ctx.putImageData(img, 0, 0, cut[0], 0, cut[1] - cut[0], h);
}
function redraw() {
  if (dirty) return;
  dirty = requestAnimationFrame(() => {
    dirty = 0;
    if (!picture || document.body.classList.contains('object-active')) return;
    // Cap only display pixels. The Rust worker always sees the selected sample grid.
    const dpr = Math.min(devicePixelRatio || 1, drag?.pointerId != null ? 1 : 1.6);
    const a = holder.clientWidth,
      b = holder.clientHeight,
      scale = Math.min(dpr, Math.sqrt((drag ? 190000 : 890000) / Math.max(1, a * b)));
    const w = Math.max(2, Math.round(a * scale)),
      h = Math.max(2, Math.round(b * scale));
    if (plate.width !== w || plate.height !== h) {
      plate.width = w;
      plate.height = h;
    }
    const split = comparison && reference ? Math.round((w * Number(by('wipe').value)) / 100) : 0;
    if (split) imageOf(reference, w, h, [0, split]);
    if (split < w) imageOf(picture, w, h, [split, w]);
    const mm = picture.mm / orbit.zoom;
    by('measure').textContent =
      shape === 'relief'
        ? num(mm) + ' mm wide'
        : shape === 'repeat'
          ? num(picture.mm) + ' mm / tile'
          : num(mm) + (shape === 'orb' ? ' mm tile' : ' mm wide');
    by('hint').textContent =
      shape === 'relief'
        ? (orbit.lift === 1 ? 'Actual' : 'Height ×' + orbit.lift) + ' · Drag to orbit'
        : channel === 'mask'
          ? activeId() || 'Choose a layer'
          : channel === 'lit'
            ? 'Drag to light'
            : channel === 'height'
              ? num(picture.range[1] - picture.range[0]) + ' mm relief'
              : picture.n + ' × ' + picture.n;
    holder.classList.toggle('orb', shape === 'orb');
  });
}
function comparisonState(active) {
  comparison = active;
  by('compare').setAttribute('aria-pressed', String(active));
  by('divider').hidden = by('wipe').hidden = !active;
  by('divider').style.left = by('wipe').value + '%';
  redraw();
}
function chooseShape(mode) {
  shape = mode;
  for (const button of by('modes').children) {
    const selected = button.dataset.mode === mode;
    button.classList.toggle('active', selected);
    button.setAttribute('aria-pressed', String(selected));
  }
  orbit.lift = orbit.zoom = 1;
  const z = by('zoom');
  z.replaceChildren();
  z.setAttribute('aria-label', mode === 'relief' ? 'Height scale' : 'Zoom');
  for (const value of mode === 'relief' ? [0, 1, 2, 5, 10, 25, 50, 100] : [1, 2, 4, 8])
    z.add(
      new Option(
        mode === 'relief' ? 'Height ' + value + '×' : value + '× zoom',
        String(value),
        value === 1,
        value === 1,
      ),
    );
  z.hidden = mode === 'repeat';
  redraw();
}
function chooseChannel(next) {
  by('mode').value = channel = next;
  if (next !== 'lit' && shape === 'orb') chooseShape('plane');
  redraw();
}
function move(x, y, relight) {
  if (shape === 'relief' && !relight) {
    orbit.elevation = clamp(orbit.elevation - y * 77, 7, 85);
    orbit.azimuth += x * 160;
  } else {
    orbit.lightX = clamp(orbit.lightX + x * 2.6, -1, 1);
    orbit.lightY = clamp(orbit.lightY - y * 2.6, -1, 1);
  }
  redraw();
}
function setupStage() {
  for (const button of by('modes').children) button.onclick = () => chooseShape(button.dataset.mode);
  by('mode').onchange = (e) => chooseChannel(e.target.value);
  by('zoom').onchange = (e) => {
    orbit[shape === 'relief' ? 'lift' : 'zoom'] = Number(e.target.value);
    redraw();
  };
  by('wipe').oninput = () => comparisonState(true);
  by('compare').onclick = () => comparisonState(!comparison);
  by('recenter').onclick = () => {
    orbit = original();
    chooseShape(shape);
  };
  plate.onpointerdown = (e) => {
    if (e.isPrimary && !drag) {
      plate.setPointerCapture(e.pointerId);
      drag = e;
    }
  };
  plate.onpointermove = (e) => {
    if (e.pointerId !== drag?.pointerId) return;
    move(
      (e.clientX - drag.clientX) / holder.clientWidth,
      (e.clientY - drag.clientY) / holder.clientHeight,
      e.shiftKey,
    );
    drag = e;
  };
  plate.onlostpointercapture = (e) => {
    if (e.pointerId === drag?.pointerId) {
      drag = null;
      redraw();
    }
  };
  plate.onkeydown = (e) => {
    const dir = { ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] }[e.key];
    if (dir) {
      e.preventDefault();
      move(dir[0] * 0.045, dir[1] * 0.045, e.shiftKey);
    }
  };
  new ResizeObserver(redraw).observe(holder);
  chooseShape('orb');
}
