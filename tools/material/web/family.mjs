// Family definitions are data. Target existing numeric channels by stable
// layer ID, never an arbitrary expression, index, object path or script.
export function familyChannels(r, changes) {
  const bindings = [];
  for (const [key, range] of Object.entries(changes)) {
    const m = /^([a-z0-9_-]+)\.(?:(field)\.)?([a-z][a-z0-9_]*)$/.exec(key);
    if (!m) throw Error('Use layer.property or layer.field.property for ' + key);
    const layer = m[1] === 'base' ? r.base : r.layers.find((l) => l.id === m[1]);
    const obj = m[2] ? layer?.field : layer;
    const k = m[3];
    if (!obj || !Object.hasOwn(obj, k) || !Number.isFinite(obj[k])) throw Error('No numeric field ' + key);
    if (
      !Array.isArray(range) ||
      range.length !== 2 ||
      !range.every(Number.isFinite) ||
      range[0] === range[1]
    )
      throw Error('Bad endpoints for ' + key);
    bindings.push({ obj, k, lo: range[0], hi: range[1] });
  }
  if (!bindings.length || bindings.length > 32) throw Error('One to 32 targets per control');
  return bindings;
}
export function tuneFamily(r, dial, value) {
  if (!Number.isInteger(value) || value < 0 || value > 100) throw Error('Use an integer from 0 to 100');
  for (const { obj, k, lo, hi } of familyChannels(r, dial.bind))
    obj[k] = Number((lo + ((hi - lo) * value) / 100).toFixed(7));
}
export function readFamily(r, dial) {
  const channels = familyChannels(r, dial.bind);
  const { obj, k, lo, hi } = channels[0];
  const n = Math.round(((obj[k] - lo) * 100) / (hi - lo));
  return n < 0 ||
    n > 100 ||
    channels.some((b) => Math.abs(b.obj[b.k] - (b.lo + ((b.hi - b.lo) * n) / 100)) > 1e-6)
    ? null
    : n;
}
export function compileFamily(spec, templates, check) {
  function keys(x, allow) {
    if (!x || Array.isArray(x) || typeof x !== 'object') throw Error('Expected an object');
    for (const key of Object.keys(x)) if (!allow.includes(key)) throw Error('Unknown family field ' + key);
  }
  function label(s, max = 30) {
    if (typeof s !== 'string' || !s.trim() || s.length > max || /[\x00-\x1f<>]/.test(s))
      throw Error('Invalid label');
    return s;
  }
  keys(spec, ['format', 'version', 'name', 'guide', 'base', 'add', 'dials', 'presets']);
  if (spec.format !== 'bluedraft.material-family' || spec.version !== 1)
    throw Error('Expected a v1 material family');
  const base = structuredClone(
    typeof spec.base === 'string' ? templates.find((r) => r.name === spec.base) : spec.base,
  );
  if (!base || !Array.isArray(base.layers) || base.layers.some((l) => l.id === 'base'))
    throw Error('Unknown or invalid base recipe');
  base.math = 'portable-v1';
  if (spec.add) base.layers.push(...structuredClone(spec.add));
  check(base);
  if (base.layers.some((l) => l.id === 'base')) throw Error('Reserved layer name base');
  if (!Array.isArray(spec.dials) || !spec.dials.length || spec.dials.length > 10)
    throw Error('Use 1–10 controls');
  const bound = new Set(),
    titles = new Set();
  for (const d of spec.dials) {
    keys(d, ['label', 'bind', 'tip']);
    label(d.label);
    if (d.tip) label(d.tip, 135);
    if (titles.has(d.label)) throw Error('Duplicate control');
    titles.add(d.label);
    familyChannels(base, d.bind);
    for (const path of Object.keys(d.bind)) {
      if (bound.has(path)) throw Error('Multiple writers for ' + path);
      bound.add(path);
    }
    for (const n of [0, 1, 50, 99, 100]) {
      const clone = structuredClone(base);
      tuneFamily(clone, d, n);
      check(clone);
      if (readFamily(clone, d) !== n) throw Error('Control does not round-trip ' + d.label);
    }
  }
  if (!Array.isArray(spec.presets) || spec.presets.length < 2 || spec.presets.length > 10)
    throw Error('Use 2–10 presets');
  const seen = new Set();
  const presets = spec.presets.map((p) => {
    keys(p, ['name', 'seed', 'paint', 'values']);
    label(p.name, 24);
    if (seen.has(p.name)) throw Error('Duplicate preset');
    seen.add(p.name);
    const recipe = structuredClone(base);
    recipe.name = p.name;
    recipe.seed = p.seed ?? base.seed;
    if (!Array.isArray(p.values) || p.values.length !== spec.dials.length)
      throw Error('One value per dial in ' + p.name);
    for (const [id, c] of Object.entries(p.paint ?? {})) {
      const o = id === 'base' ? recipe.base : recipe.layers.find((l) => l.id === id);
      if (!o || !/^#[0-9a-f]{6}$/i.test(c)) throw Error('Invalid paint for ' + id);
      o.albedo = c;
    }
    spec.dials.forEach((d, i) => tuneFamily(recipe, d, p.values[i]));
    check(recipe);
    return { recipe, label: p.name.replaceAll('-', ' ').replace(/^./, (c) => c.toUpperCase()) };
  });
  // Check every extreme combination on the template. The runtime rechecks
  // after any layer change, including manual overrides in the JSON editor.
  for (let i = 0; i < 2 ** spec.dials.length; i++) {
    const trial = structuredClone(base);
    spec.dials.forEach((d, j) => tuneFamily(trial, d, ((i >> j) & 1) * 100));
    check(trial);
  }
  return { info: { name: label(spec.name), guide: label(spec.guide, 200), dials: spec.dials }, presets };
}
