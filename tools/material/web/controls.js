const el = (tag, text = '', cls = '') => {
  const n = document.createElement(tag);
  if (text) n.textContent = text;
  if (cls) n.className = cls;
  return n;
};
const action = (text, handler, title = '') => {
  const btn = el('button', text);
  btn.type = 'button';
  if (title) btn.title = title;
  btn.onclick = handler;
  return btn;
};
const label = (s) =>
  s
    .replaceAll(/[-_]/g, ' ')
    .trim()
    .replace(/^./, (a) => a.toUpperCase());
function group(node, name, body) {
  const section = el('div', '', 'group');
  section.append(el('h3', name));
  if (body) section.append(el('p', body, 'quiet'));
  node.append(section);
  return section;
}
function field(node, spec, key, title, options = {}) {
  const {
    min,
    max,
    step = 0.01,
    unit = '',
    kind = 'number',
    choices,
    change,
    defaultValue,
    ratio = false,
  } = options;
  const row = el('div', '', 'control'),
    name = el('span', title);
  const value = spec[key] ?? defaultValue;
  const input = el(choices ? 'select' : 'input');
  const check = kind === 'checkbox';
  if (choices) for (const [id, text] of Object.entries(choices)) input.add(new Option(text, id));
  else input.type = kind;
  input.setAttribute('aria-label', title);
  if (check) input.checked = Boolean(value);
  else input.value = value ?? '';
  if (min != null) input.min = min;
  if (max != null) input.max = max;
  input.step = String(step);
  const out = el('output', kind === 'color' ? value : unit);
  let slider;
  if (ratio) {
    slider = el('input');
    slider.type = 'range';
    slider.min = min ?? 0;
    slider.max = max ?? 1;
    slider.step = step;
    slider.value = value;
    slider.setAttribute('aria-label', title + ' slider');
    slider.oninput = () => {
      input.value = slider.value;
      edit(Number(slider.value));
    };
  } else if (choices || kind === 'text') row.classList.add('full');
  const edit = (v) => {
    if (change) {
      change(v);
      return;
    }
    update(() => {
      spec[key] = v;
    }, input);
  };
  input[check || choices || kind === 'text' ? 'onchange' : 'oninput'] = () => {
    const v = kind === 'number' && !choices ? input.valueAsNumber : check ? input.checked : input.value;
    if (kind === 'number' && !choices && !Number.isFinite(v)) return;
    if (slider) slider.value = v;
    if (kind === 'color') out.textContent = v;
    edit(v);
  };
  input.onblur = () => {
    if (kind === 'number' && !choices && !Number.isFinite(input.valueAsNumber))
      input.value = String(spec[key] ?? defaultValue);
  };
  row.append(name);
  if (slider) row.append(slider);
  row.append(input);
  if (!slider && !choices && kind !== 'text') row.append(out);
  node.append(row);
  return input;
}
function proportion(node, spec, key, title, defaultValue = 0, min = 0, max = 1) {
  return field(node, spec, key, title, { min, max, step: 0.001, ratio: true, defaultValue });
}
function mm(node, spec, key, title, defaultValue = 0) {
  return field(node, spec, key, title, {
    unit: 'mm',
    step: Math.max(0.00001, 10 ** Math.floor(Math.log10(Math.abs(spec[key] || 0.1)) - 2)),
    defaultValue,
  });
}
function values(node, obj, exclude = []) {
  const ratios = [
    'warp',
    'broken',
    'edge_wear',
    'edge_variation',
    'opacity',
    'roundness',
    'density',
    'bend',
    'jaggedness',
    'fork',
    'tooth',
    'curl',
    'low',
    'high',
  ];
  for (const [key, value] of Object.entries(obj)) {
    if (exclude.includes(key) || value == null) continue;
    const title = label(key.replace(/_(mm|deg)$/, ''));
    if (key === 'cut')
      field(node, obj, key, 'Saw cut', {
        choices: { mixed: 'Mixed boards', quarter: 'Quarter sawn', crown: 'Crown cut' },
      });
    else if (typeof value === 'boolean') field(node, obj, key, title, { kind: 'checkbox' });
    else if (typeof value === 'number') {
      if (ratios.includes(key)) proportion(node, obj, key, title);
      else if (key.endsWith('_mm')) mm(node, obj, key, title);
      else
        field(node, obj, key, title, {
          step: [
            'threads',
            'boards',
            'strands',
            'plies',
            'turns',
            'octaves',
            'terraces',
            'copies',
            'variant',
          ].includes(key)
            ? 1
            : 0.01,
          unit: key.endsWith('_deg') ? '°' : '',
        });
    } else if (key === 'elongation')
      value.forEach((_, k) =>
        field(node, value, k, 'Stretch ' + (k ? 'V' : 'U'), { min: 1, max: 128, step: 0.1 }),
      );
  }
}
function colourFields(node, obj) {
  if (obj.albedo != null) field(node, obj, 'albedo', 'Colour', { kind: 'color' });
  if (obj.roughness != null) proportion(node, obj, 'roughness', 'Roughness');
  if (obj.metallic != null || obj === recipe.base) proportion(node, obj, 'metallic', 'Metallic');
}
function fieldParams(host, layer) {
  const fieldSpec = layer.field;
  if (fieldSpec.kind !== 'uniform') {
    const section = group(host, label(fieldSpec.kind));
    values(section, fieldSpec);
    if (fieldSpec.kind === 'timber') {
      field(section, fieldSpec, 'channel', 'Channel', {
        choices: {
          ground: 'Growth colour',
          latewood: 'Latewood',
          pores: 'Open pores',
          ray: 'Medullary rays',
          fibre: 'Long fibres',
          knot: 'Knots',
          join: 'Board joins',
        },
      });
      timberFields(host);
    }
    if (fieldSpec.kind === 'yarn' || fieldSpec.kind === 'imprint') {
      const keys =
        fieldSpec.kind === 'yarn'
          ? ['warp', 'weft', 'height', 'filament']
          : ['coverage', 'interior', 'profile', 'tone', 'rim', 'vein'];
      field(section, fieldSpec, 'channel', 'Channel', {
        choices: Object.fromEntries(keys.map((k) => [k, label(k)])),
      });
      const data = fieldSpec.kind === 'yarn' ? recipe.loom : recipe.imprints?.[fieldSpec.set];
      if (data) {
        const related = group(
          host,
          fieldSpec.kind === 'yarn' ? 'Loom' : label(fieldSpec.set),
          'Shared by every layer using this pattern.',
        );
        values(related, data);
        if (data.shape) values(related, data.shape);
      }
    }
    if (layer.field_key)
      section.append(
        el('p', 'Uses the ' + layer.field_key + ' seed. Scale and shape stay independent.', 'quiet'),
      );
  }
  if (selected > 0) {
    const deposits = group(host, 'Weathering');
    field(deposits, { feature: layer.weather?.feature ?? '' }, 'feature', 'Deposit on', {
      choices: { '': 'Off', height: 'High ground', ridge: 'Ridges', hollow: 'Hollows', slope: 'Slopes' },
      change: (v) =>
        rewrite(() => {
          if (!v) {
            delete layer.weather;
            return;
          }
          const mm = recipe.tile_mm / (recipe.layout?.copies || 1);
          const range = picture?.range || [0, 0];
          const observed = Math.max(range[1] - range[0], mm * 0.00002);
          const d = Math.max(0.000001, +observed.toPrecision(4));
          layer.weather =
            v === 'height'
              ? {
                  feature: v,
                  low_mm: +(range[0] + 0.2 * d).toPrecision(4),
                  high_mm: +(range[0] + 0.8 * d).toPrecision(6),
                }
              : {
                  feature: v,
                  radius_mm: +(mm / 24).toPrecision(5),
                  low_mm: 0,
                  high_mm: +(0.18 * d).toPrecision(4),
                };
        }),
    });
  }
  if (layer.weather) {
    const section = group(
      host,
      label(layer.weather.feature) + ' deposit',
      'Uses the relief below the first weathered layer. Lower and upper limits are in millimetres.',
    );
    values(section, layer.weather);
  }
}
function drawProperties() {
  const host = by('properties'),
    layer = recipe.layers[selected];
  host.replaceChildren();
  host.scrollTop = 0;
  if (!layer) {
    host.append(el('p', 'Choose a kind above and add the first layer.', 'quiet'));
    return;
  }
  const title = el('div', '', 'row');
  const mask = action(
    'Mask',
    () => chooseChannel(channel === 'mask' ? 'lit' : 'mask'),
    'Show selected layer coverage',
  );
  mask.id = 'showmask';
  title.append(el('h2', label(layer.id)), mask);
  host.append(title);
  if (layer.mask || layer.cutouts?.length) {
    const depends = layer.mask ? (layer.invert_mask ? 'Outside ' : 'Inside ') + label(layer.mask) : '';
    host.append(
      el(
        'p',
        [depends, ...(layer.cutouts || []).map((s) => 'Minus ' + label(s))].filter(Boolean).join(' · '),
        'dependency',
      ),
    );
  }
  proportion(host, layer, 'opacity', 'Coverage', 1);
  colourFields(host, layer);
  const channels = el('div', '', 'row channels');
  const descriptions = { albedo: 'Colour', roughness: 'Roughness', metallic: 'Metallic' };
  for (const [k, title] of Object.entries(descriptions)) {
    const isSet = layer[k] != null;
    const b = action(
      (isSet ? '− ' : '+ ') + title,
      () =>
        rewrite(() => {
          if (isSet) delete layer[k];
          else layer[k] = recipe.base[k] ?? 0;
        }),
      isSet ? 'Stop painting ' + title.toLowerCase() : 'Also paint ' + title.toLowerCase(),
    );
    b.setAttribute('aria-pressed', String(isSet));
    channels.append(b);
  }
  host.append(channels);
  mm(host, layer, 'relief_mm', 'Relief');
  fieldParams(host, layer);
  if (selected > 0) {
    const node = group(host, 'Coverage mask');
    const prev = Object.fromEntries(recipe.layers.slice(0, selected).map((l) => [l.id, label(l.id)]));
    field(node, layer, 'mask', 'Inside', {
      choices: { '': 'Full tile', ...prev },
      defaultValue: '',
      change: (value) =>
        rewrite(() => {
          if (value) layer.mask = value;
          else {
            delete layer.mask;
            delete layer.invert_mask;
          }
        }),
    });
    if (layer.mask) field(node, layer, 'invert_mask', 'Invert', { kind: 'checkbox', defaultValue: false });
  }
  const actions = el('div', '', 'row actions');
  const move = (n) =>
    rewrite(() => {
      recipe.layers.splice(selected, 1);
      selected += n;
      recipe.layers.splice(selected, 0, layer);
    });
  const up = action('Raise', () => move(1)),
    down = action('Lower', () => move(-1));
  up.disabled = selected >= recipe.layers.length - 1;
  down.disabled = selected === 0;
  const clone = action('Duplicate', () =>
    rewrite(() => {
      const newLayer = structuredClone(layer);
      newLayer.id = nextId(layer.id);
      if (!['imprint', 'yarn', 'timber'].includes(layer.field.kind))
        newLayer.field_key = layer.field_key || layer.id;
      recipe.layers.splice(++selected, 0, newLayer);
    }),
  );
  const remove = action('Delete', () =>
    rewrite(() => {
      recipe.layers.splice(selected, 1);
      selected = Math.min(selected, recipe.layers.length - 1);
    }),
  );
  actions.append(up, down, clone, remove);
  host.append(actions);
}
function refreshThumbs() {
  if (!picture) return;
  const checks = by('list').children;
  for (const row of checks) {
    const i = Number(row.dataset.index),
      l = recipe.layers[i],
      mask = picture.data['masks/' + l.id + '.png'];
    if (!mask) continue;
    const c = l.albedo ?? '#b0bfbc';
    const raw = new Uint8Array(32 * 32),
      rgb = [1, 3, 5].map((k) => parseInt(c.slice(k, k + 2), 16));
    for (let y = 0; y < 32; y++)
      for (let x = 0; x < 32; x++)
        raw[y * 32 + x] =
          mask[
            Math.floor(((y + 0.5) / 32) * picture.n) * picture.n + Math.floor(((x + 0.5) / 32) * picture.n)
          ];
    const peak = Math.max(1, ...raw);
    const target = row.querySelector('canvas');
    target.title = 'Coverage thumbnail, normalized for visibility. Mask view shows exact coverage.';
    swatch(
      target,
      raw.map((x) => Math.round(255 * Math.sqrt(x / peak))),
      32,
      rgb.map((x) => Math.round(130 + 0.46 * x)),
    );
  }
}
function mark() {
  for (const row of by('list').children) {
    const id = Number(row.dataset.index);
    row.classList.toggle('selected', id === selected);
    row.querySelector('button').setAttribute('aria-pressed', String(id === selected));
    row.querySelector('input').checked = recipe.layers[id]?.opacity !== 0;
  }
  by('mode').querySelector('option[value="mask"]').disabled = !recipe.layers.length;
  if (!recipe.layers.length && channel === 'mask') chooseChannel('lit');
}
function drawList() {
  const list = by('list');
  list.replaceChildren();
  by('count').textContent = recipe.layers.length;
  for (let i = recipe.layers.length - 1; i >= 0; i--) {
    const l = recipe.layers[i],
      row = el('div', '', 'entry');
    row.dataset.index = i;
    const on = el('input');
    on.type = 'checkbox';
    on.setAttribute('aria-label', 'Enable ' + label(l.id));
    on.onchange = () => {
      update(() => {
        if (!on.checked) {
          muted[l.id] = l.opacity ?? 1;
          l.opacity = 0;
        } else l.opacity = muted[l.id] || 1;
      });
      if (selected === i) drawProperties();
    };
    const b = action('', () => {
      selected = i;
      mark();
      drawProperties();
      redraw();
      focusControls('layer');
    });
    b.append(el('canvas'), el('span', label(l.id)), el('small', l.field.kind));
    row.append(on, b);
    list.append(row);
  }
  mark();
  refreshThumbs();
  const row = list.querySelector('.selected');
  if (row)
    list.scrollTop = Math.max(
      0,
      row.getBoundingClientRect().top - list.getBoundingClientRect().top + list.scrollTop - 48,
    );
  drawProperties();
}
function timberFields(host) {
  const section = group(
    host,
    'Grain',
    'Shared by all timber layers. U runs along the boards unless Along V is enabled.',
  );
  values(section, recipe.timber);
  if (recipe.timber.along_v == null)
    field(section, recipe.timber, 'along_v', 'Along V', { kind: 'checkbox', defaultValue: false });
  if (recipe.timber.knot_mm == null)
    field(section, recipe.timber, 'knot_mm', 'Knot', { unit: 'mm', defaultValue: 0 });
}
function drawSettings() {
  const host = by('settings');
  host.replaceChildren();
  host.append(el('h2', 'Surface'));
  field(host, recipe, 'name', 'Recipe ID', { kind: 'text' });
  mm(host, recipe, 'tile_mm', 'Tile width');
  field(host, recipe, 'resolution', 'Export size', { step: 1, min: 16, max: 4096, unit: 'px' });
  field(host, recipe, 'seed', 'Seed', { step: 1, min: 0, max: Number.MAX_SAFE_INTEGER });
  const buttons = el('div', '', 'row');
  const random = action('New seed', () =>
    rewrite(() => {
      recipe.seed = crypto.getRandomValues(new Uint32Array(1))[0];
    }),
  );
  random.id = 'shuffle';
  buttons.append(random);
  host.append(buttons);
  host.append(el('p', 'Changing width preserves the sizes of individual details in millimetres.', 'quiet'));
  colourFields(group(host, 'Base'), recipe.base);
  if (recipe.timber) timberFields(host);
  if (recipe.loom) values(group(host, 'Loom'), recipe.loom);
  if (recipe.layout) values(group(host, 'Layout'), recipe.layout);
  for (const [key, data] of Object.entries(recipe.imprints || {})) {
    const section = group(host, label(key) + ' · ' + label(data.shape.kind));
    values(section, data);
    values(section, data.shape);
  }
  const small = group(host, 'Render');
  small.append(
    el(
      'p',
      'Portable Rust math · 1 sample per preview pixel. Use Bake maps for the final resolution and sampling.',
      'quiet',
    ),
  );
}
function nextId(base) {
  let n = 1,
    id;
  do {
    id = base.slice(0, 55) + '-' + n++;
  } while (recipe.layers.some((l) => l.id === id) || Object.hasOwn(recipe.imprints || {}, id));
  return id;
}
function createLayer() {
  const kind = by('newkind').value;
  const size = recipe.tile_mm / (recipe.layout?.copies || 1);
  const f = {
    uniform: {},
    noise: { scale_mm: size * 0.2, octaves: 4, low: 0.18, high: 0.79, warp: 0.2 },
    cells: { scale_mm: size * 0.12, warp: 0.25 },
    vein: { scale_mm: size * 0.25, width_mm: size * 0.007, warp: 0.18, broken: 0.12 },
    scatter: { spacing_mm: size * 0.06, diameter_mm: size * 0.012, aspect: 0.82 },
    strand: {
      spacing_mm: size * 0.14,
      length_mm: size * 0.15,
      width_mm: size * 0.002,
      bend: 0.5,
      fork: 0.16,
      jaggedness: 0.22,
    },
    weave: { pitch_mm: size / 24, fill: 0.85, strands: 5, twill: true },
  }[kind];
  if (kind === 'timber' || kind === 'yarn' || kind === 'pebble' || kind === 'leaf') {
    addSharedPattern(kind, size);
    return;
  }
  const layer = {
    id: nextId(kind),
    field: { kind, ...f },
    albedo: '#e2ceaf',
    opacity: 0.45,
    relief_mm: 0,
    roughness: 0.55,
  };
  rewrite(() => {
    recipe.layers.push(layer);
    selected = recipe.layers.length - 1;
  });
}

// A stamp is a family of co-registered fields. Build the relief and colour
// together, with separate editable paint layers sharing the same source.
function addSharedPattern(kind, size) {
  rewrite(() => {
    const yarn = kind === 'yarn';
    const groupId = nextId(kind);
    const compact = (n) => Number(n.toPrecision(6));
    const spec = (channel, props) => {
      const id = nextId(kind + '-' + channel);
      const field =
        yarn || kind === 'timber' ? { kind, channel } : { kind: 'imprint', set: groupId, channel };
      recipe.layers.push({ id, field, ...props });
    };
    if (kind === 'timber') {
      recipe.timber ??= {
        cut: 'mixed',
        boards: 3,
        ring_mm: compact(size / 92),
        figure_mm: compact(size / 25),
        pore_mm: compact(size / 1350),
        knot_mm: compact(size / 64),
        along_v: false,
      };
      spec('ground', { albedo: '#ca9552', roughness: 0.43 });
      spec('latewood', { albedo: '#7a421c', opacity: 0.64, relief_mm: compact(size * 0.000021) });
      spec('ray', { albedo: '#efc691', opacity: 0.52 });
      spec('fibre', { albedo: '#805224', opacity: 0.35, relief_mm: compact(size * 0.000019) });
      spec('pores', {
        albedo: '#482215',
        roughness: 0.64,
        opacity: 0.7,
        relief_mm: compact(-size * 0.00019),
      });
      spec('knot', { albedo: '#462412', opacity: 0.69 });
      spec('join', { albedo: '#442216', opacity: 0.75, relief_mm: compact(-size * 0.00024) });
    } else if (yarn) {
      recipe.loom ??= { threads: 16, fill: 0.87, plies: 3, turns: 8, flute: 0.15, twill: false };
      spec('warp', { albedo: '#6a4148', roughness: 0.81 });
      spec('weft', { albedo: '#d2b48e', roughness: 0.79 });
      spec('height', { relief_mm: compact((0.65 * size) / recipe.loom.threads) });
    } else {
      const stone = kind === 'pebble';
      const spacing = size / (stone ? 11 : 6),
        length = spacing * (stone ? 0.85 : 1.28);
      recipe.imprints ??= {};
      recipe.imprints[groupId] = {
        shape: stone ? { kind, roundness: 0.45 } : { kind, bend: 0.55, curl: 0.35, tooth: 0.32 },
        spacing_mm: compact(spacing),
        length_mm: compact(length),
        aspect: stone ? 0.76 : 0.46,
        density: 0.87,
        variation: 0.55,
      };
      spec('coverage', { albedo: stone ? '#726760' : '#965a2c', roughness: 0.78 });
      spec('profile', { relief_mm: compact(length * (stone ? 0.15 : 0.026)) });
      spec(stone ? 'tone' : 'vein', { albedo: stone ? '#ad9984' : '#eaa957', opacity: 0.64 });
    }
    selected = recipe.layers.length - 1;
  });
}
