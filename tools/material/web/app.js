const kit = JSON.parse(by('bundle').textContent);
const workerUrl = URL.createObjectURL(new Blob([kit.worker], { type: 'text/javascript' }));
const from64 = (str) => {
  const raw = atob(str),
    a = new Uint8Array(raw.length);
  for (let i = 0; i < a.length; i++) a[i] = raw.charCodeAt(i);
  return a;
};
let objectLab;
let kernel,
  validator,
  recipe,
  baseline,
  preset = -1,
  selected = -1,
  muted = {},
  tab = 'stack';
let timer,
  revision = 0,
  renderer,
  exporter,
  ready = null,
  unsavedJson = false,
  seq = 0,
  previewBase;
const activeId = () => recipe.layers[selected]?.id;
const undo = [],
  redo = [];
let priorKey,
  priorTime = -Infinity;
function snapshot() {
  return structuredClone({ recipe, muted, selected, preset, baseline });
}
function adopt(s) {
  ({ recipe, muted, selected, preset, baseline } = s);
}
function exception(s = '') {
  by('problem').textContent = s;
  by('problem').hidden = !s;
}
function working(s = '') {
  by('busy').textContent = s;
  by('busy').hidden = !s;
}
function headline() {
  by('title').textContent = label(recipe.name);
  by('dimensions').textContent = num(recipe.tile_mm) + ' mm  ·  Seed ' + recipe.seed;
  by('undo').disabled = undo.length === 0;
  by('redo').disabled = redo.length === 0;
  for (const [i, button] of [...by('library').children].entries())
    button.setAttribute('aria-pressed', String(i === preset));
}
function allow(value) {
  by('save').disabled = by('export').disabled = !value || unsavedJson;
}
function job() {
  const worker = new Worker(workerUrl);
  let cancel,
    pending,
    prev,
    closed = false;
  function stop() {
    if (closed) return;
    closed = true;
    worker.terminate();
    if (cancel) cancel(new DOMException('Superseded', 'AbortError'));
    pending = false;
    clearTimeout(prev);
  }
  const run = (props) =>
    new Promise((ok, no) => {
      if (closed || pending) throw Error('Worker unavailable');
      const id = ++seq;
      cancel = no;
      pending = true;
      prev = setTimeout(
        () => {
          no(Error('Render timed out. Reduce the resolution or sample count.'));
          stop();
        },
        ['bundle', 'model'].includes(props.op) ? 240000 : 30000,
      );
      const finish = () => {
        cancel = null;
        pending = false;
        clearTimeout(prev);
      };
      worker.onmessage = ({ data }) => {
        if (data.id !== id) return;
        finish();
        if (data.error) no(Error(data.error));
        else ok(data);
      };
      worker.onerror = (e) => {
        finish();
        no(Error(e.message || 'Unavailable worker'));
        stop();
      };
      worker.postMessage({ ...props, id });
    });
  const init = run({ op: 'init', kernel });
  init.catch(() => {});
  return {
    stop,
    get active() {
      return closed || pending;
    },
    render: async (props) => {
      await init;
      return run(props);
    },
  };
}
function requestPreview() {
  const key = ++revision;
  clearTimeout(timer);
  delete by('canvasbox').dataset.revision;
  objectLab?.pending();
  if (renderer?.active) {
    renderer.stop();
    renderer = undefined;
  }
  try {
    validator.check(recipe);
    allow(true);
    exception();
  } catch (e) {
    exception('Showing previous preview. ' + e.message);
    working('Invalid changes');
    allow(false);
    return;
  }
  const r = structuredClone(recipe),
    base = baseline,
    size = Number(by('quality').value);
  working('Baking preview…');
  timer = setTimeout(async () => {
    const lane = (renderer ??= job());
    try {
      const sizes = size > 160 ? [128, size] : [size];
      for (const n of sizes) {
        if (key !== revision) return;
        const step = await lane.render({ op: 'preview', recipe: r, size: n, samples: 1 });
        if (key !== revision) return;
        if (comparison && previewBase === base && n !== size && reference?.n !== n) continue;
        if (!reference || base !== previewBase) {
          if (JSON.stringify(base) === JSON.stringify(r)) {
            reference = surface(base, step.p);
            previewBase = base;
          }
        }
        if (n === size && (base !== previewBase || size !== reference?.n)) {
          if (JSON.stringify(base) === JSON.stringify(r)) reference = surface(base, step.p);
          else {
            const src = await lane.render({ op: 'preview', recipe: base, size, samples: 1 });
            if (key !== revision) return;
            reference = surface(base, src.p);
          }
          previewBase = base;
        }
        picture = surface(r, step.p);
        by('timing').textContent = n + '² · ' + Math.round(step.ms) + ' ms';
        by('previewstatus').textContent = 'Relief ' + num(picture.range[1] - picture.range[0]) + ' mm';
        by('compare').disabled = !reference || previewBase !== base;
        refreshThumbs();
        redraw();
        if (n === size) {
          if (!unsavedJson) working('');
          by('canvasbox').dataset.revision = String(key);
          if (!unsavedJson) objectLab?.ready(picture, r);
        }
      }
    } catch (e) {
      if (key === revision && e.name !== 'AbortError') {
        exception(e.message);
        working('Preview failed');
        renderer?.stop();
        renderer = null;
      }
    }
  }, 105);
}
function renderState() {
  headline();
  if (kit.family && tab === 'design') drawFamily();
  drawList();
  drawSettings();
  by('json').value = JSON.stringify(recipe, null, 2);
  unsavedJson = false;
  by('quality').disabled = false;
  requestPreview();
}
function record(prev, key) {
  const now = performance.now();
  if (key == null || key !== priorKey || now - priorTime > 750) {
    undo.push(prev);
    if (undo.length > 48) undo.shift();
  }
  priorTime = now;
  priorKey = key;
  redo.length = 0;
}
// Number edits may pass through an invalid intermediate state. Never replace
// a valid image with a failed render or enable a download for invalid values.
function update(callback, key) {
  const prev = snapshot();
  callback();
  record(prev, key);
  headline();
  mark();
  requestPreview();
}
function rewrite(callback) {
  const prev = snapshot();
  try {
    callback();
    validator.check(recipe);
  } catch (e) {
    adopt(prev);
    renderState();
    exception('Change blocked. ' + e.message);
    return false;
  }
  const same = prev.recipe.layers[prev.selected]?.id === activeId();
  const top = by('properties').scrollTop;
  record(prev);
  renderState();
  if (same) by('properties').scrollTop = top;
  return true;
}
function restore(from, to) {
  if (!from.length || unsavedJson) return;
  const prev = snapshot();
  adopt(from.pop());
  priorKey = null;
  to.push(prev);
  if (preset !== prev.preset || JSON.stringify(prev.baseline) !== JSON.stringify(baseline))
    comparisonState(false);
  renderState();
}
function loadRecipe(data, i = -1, first = false) {
  if (unsavedJson) {
    exception('Apply or discard the JSON edit before choosing another material.');
    return;
  }
  const next = structuredClone(data);
  if (next.math == null || next.math === 'native') next.math = 'portable-v1';
  validator.check(next);
  if (!first) record(snapshot());
  recipe = next;
  baseline = structuredClone(next);
  muted = {};
  preset = i;
  selected = recipe.layers.length - 1;
  comparisonState(false);
  chooseChannel('lit');
  by('compare').disabled = true;
  by('wipe').value = '50';
  setTab(kit.family && i >= 0 ? 'design' : 'stack');
  renderState();
}
function setTab(name) {
  if (tab === 'source' && name !== tab && unsavedJson) {
    exception('Apply or discard the JSON edit first.');
    return;
  }
  if (name !== tab && recipe) {
    if (name === 'settings') drawSettings();
    if (name === 'stack') drawList();
    if (kit.family && name === 'design') drawFamily();
  }
  tab = name;
  for (const button of by('tabs').children) {
    const active = button.dataset.tab === name;
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', String(active));
    by(button.dataset.tab).hidden = !active;
  }
  if (name === 'source' && !unsavedJson) by('json').value = JSON.stringify(recipe, null, 2);
}
function focusControls(why) {
  if (!matchMedia('(max-width:820px) and (min-height:521px)').matches) return;
  if (!document.body.classList.contains('editing')) return;
  const node = why === 'layer' ? by('properties') : by('tabs');
  window.scrollBy({
    top:
      node.getBoundingClientRect().top -
      document.querySelector('.display').getBoundingClientRect().bottom -
      8,
    behavior: 'instant',
  });
}
function download(file, bytes, mime) {
  const link = el('a'),
    url = URL.createObjectURL(new Blob([bytes], { type: mime }));
  link.download = file;
  link.href = url;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
function cancelBundle() {
  exporter?.stop();
  exporter = null;
  if (ready) URL.revokeObjectURL(ready);
  ready = null;
  by('download').hidden = true;
  by('bake').hidden = false;
  by('bake').disabled = false;
  by('pixels').disabled = by('samples').disabled = false;
  by('export-status').textContent = '';
  by('cancel').textContent = 'Cancel';
}
function bill() {
  cancelBundle();
  const n = Number(by('pixels').value),
    s = Number(by('samples').value);
  by('summary').textContent =
    n + ' × ' + n + ' px · ' + num(recipe.tile_mm / n) + ' mm/px · ' + (recipe.layers.length + 5) + ' maps';
  if (n * n * s > 2_000_000)
    by('export-status').textContent =
      'A dense bake may take several minutes. Cancel to change the sampling.';
}
async function bundle() {
  const n = Number(by('pixels').value),
    samples = Number(by('samples').value),
    r = { ...recipe, resolution: n };
  const lane = (exporter = job()),
    stamp = performance.now();
  by('bake').disabled = true;
  by('pixels').disabled = by('samples').disabled = true;
  const progress = () =>
    (by('export-status').textContent =
      'Baking on this device · ' + ((performance.now() - stamp) / 1000).toFixed(1) + ' s');
  progress();
  const tick = setInterval(progress, 170);
  try {
    const { zip, count } = await lane.render({ op: 'bundle', recipe: r, samples });
    if (lane !== exporter) return;
    ready = URL.createObjectURL(zip);
    by('download').href = ready;
    by('download').download = r.name + '-' + n + 'px-' + samples + 'spp.zip';
    by('download').hidden = false;
    by('bake').hidden = true;
    by('export-status').textContent =
      count +
      ' files · ' +
      (zip.size / 1024 / 1024).toFixed(2) +
      ' MiB · ' +
      ((performance.now() - stamp) / 1000).toFixed(2) +
      ' s';
    by('cancel').textContent = 'Close';
  } catch (e) {
    if (lane === exporter) {
      cancelBundle();
      by('export-status').textContent = e.message;
    }
  } finally {
    clearInterval(tick);
    lane.stop();
    if (lane === exporter) exporter = null;
  }
}
function setupFiles() {
  by('open').onclick = () => by('upload').click();
  by('upload').onchange = async (e) => {
    const file = e.target.files[0];
    e.target.value = '';
    if (!file) return;
    try {
      if (file.size > 1024 * 1024) throw Error('Use a recipe up to one MiB.');
      loadRecipe(JSON.parse(await file.text()));
    } catch (e) {
      exception('Cannot load recipe. ' + e.message);
    }
  };
  by('save').onclick = () =>
    download(recipe.name + '.json', JSON.stringify(recipe, null, 2) + '\n', 'application/json');
  by('export').onclick = () => {
    const px = by('pixels');
    if (recipe.resolution <= 1024 && ![...px.options].some((o) => +o.value === recipe.resolution))
      px.add(new Option(recipe.resolution));
    px.value = String(Math.min(1024, recipe.resolution));
    bill();
    by('export-name').textContent = label(recipe.name) + ' · ' + num(recipe.tile_mm) + ' mm';
    by('sheet').showModal();
  };
  by('close').onclick = by('cancel').onclick = () => by('sheet').close();
  by('sheet').onclose = cancelBundle;
  by('pixels').onchange = by('samples').onchange = bill;
  by('bake').onclick = bundle;
}

function setupEditor() {
  if (kit.family) mountFamily();
  for (const entry of by('tabs').children)
    entry.onclick = () => {
      setTab(entry.dataset.tab);
      focusControls('tab');
    };
  for (const [i, { recipe: r, label: title, swatch: sample }] of kit.presets.entries()) {
    const button = action('', () => loadRecipe(r, i), label(r.name));
    const icon = el('canvas');
    swatch(icon, from64(sample), kit.presets[i].side || 88);
    button.append(icon, el('span', title));
    by('library').append(button);
  }
  by('undo').onclick = () => restore(undo, redo);
  by('redo').onclick = () => restore(redo, undo);
  by('add').onclick = createLayer;
  for (const kind of [
    'noise',
    'vein',
    'cells',
    'scatter',
    'strand',
    'weave',
    'uniform',
    'leaf',
    'pebble',
    'yarn',
    'timber',
  ])
    by('newkind').add(new Option(label(kind), kind));
  const blank = action(
    'New',
    () =>
      loadRecipe({
        format: 'bluedraft.material-recipe',
        version: 1,
        name: 'untitled',
        tile_mm: 120,
        resolution: 512,
        seed: 1,
        base: { albedo: '#aca495', roughness: 0.57, metallic: 0 },
        layers: [],
      }),
    'Start a blank editable surface',
  );
  blank.id = 'blank';
  blank.setAttribute('aria-label', 'New material');
  by('library').append(blank);
  by('quality').onchange = requestPreview;
  by('json').oninput = () => {
    unsavedJson = true;
    objectLab?.pending();
    by('discard').hidden = false;
    allow(false);
    by('quality').disabled = true;
    by('undo').disabled = by('redo').disabled = true;
    working('JSON pending');
  };
  by('discard').onclick = () => {
    renderState();
    by('discard').hidden = true;
  };
  by('apply').onclick = () => {
    try {
      const r = JSON.parse(by('json').value);
      if (r.math == null) r.math = 'portable-v1';
      validator.check(r);
      rewrite(() => {
        recipe = r;
        muted = {};
        selected = recipe.layers.length - 1;
      });
      by('discard').hidden = true;
    } catch (e) {
      exception('JSON unchanged. ' + e.message);
    }
  };
  document.addEventListener('keydown', (e) => {
    if (e.target.closest('textarea,input,select,dialog') || by('sheet').open) return;
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      by(e.shiftKey ? 'redo' : 'undo').click();
    }
  });
  by('edit').onclick = () => {
    document.body.classList.add('editing');
    focusControls('tab');
  };
  by('done').onclick = () => {
    document.body.classList.remove('editing');
    window.scrollTo(0, 0);
  };
  window.addEventListener('pagehide', () => {
    cancelBundle();
  });
}
async function launch() {
  allow(false);
  const bytes = from64(kit.compressed);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  kernel = await WebAssembly.compile(await new Response(stream).arrayBuffer());
  validator = await materialEngine(kernel);
  setupStage();
  setupFiles();
  setupEditor();
  if (typeof BluedraftObjectView !== 'undefined') {
    objectLab = BluedraftObjectView.start({
      by,
      job,
      download,
      redraw,
      canChange: () => !unsavedJson,
      openRecipe: (r, switching = false) => loadRecipe(r, -1, switching),
      exchangeHistory: (other) => {
        const prior = { undo: undo.splice(0), redo: redo.splice(0) };
        if (other) {
          undo.push(...other.undo);
          redo.push(...other.redo);
        }
        priorKey = null;
        headline();
        return prior;
      },
      validate: (r) => validator.check(r),
      showSurface: () => {
        comparisonState(false);
        chooseChannel('lit');
      },
    });
  }
  loadRecipe(kit.presets[0].recipe, 0, true);
  if (kit.study && objectLab) {
    const { data, bytes, alternative } = kit.study;
    delete kit.study;
    if (!Number.isSafeInteger(bytes) || bytes < 44 || bytes > 34 * 1024 ** 2 + 44)
      throw Error('Invalid study size.');
    const decoded = new Uint8Array(bytes);
    const parts = new Blob([from64(data)])
      .stream()
      .pipeThrough(new DecompressionStream('gzip'))
      .getReader();
    let offset = 0;
    try {
      for (;;) {
        const { done, value } = await parts.read();
        if (done) break;
        if (offset + value.length > decoded.length) throw Error('Oversized study data.');
        decoded.set(value, offset);
        offset += value.length;
      }
      if (offset !== decoded.length) throw Error('Study data is incomplete.');
    } finally {
      await parts.cancel();
    }
    await objectLab.openStudy(decoded, alternative);
  }
}
launch().catch((e) => {
  working('Unable to start');
  exception(e.message);
  console.error(e);
});
