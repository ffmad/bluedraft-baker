import { isStudy, readStudy, makeStudy, maxStudy, checkMotion } from './study.mjs';
import { setupObjectControls } from './object-controls.mjs';
import { createStage } from './object-stage.mjs';
import { describeSource, indexParts, setupVersion, validateSetup } from './object-plan.mjs';

export function start({
  by,
  job,
  download,
  redraw,
  canChange,
  openRecipe,
  exchangeHistory,
  validate,
  showSurface,
}) {
  setupObjectControls(by);
  const el = (s) => document.createElement(s);
  const dialog = by('model-picker'),
    save = by('model-save'),
    fit = by('model-fit-panel');
  const slots = by('model-slots'),
    clip = by('model-clips');
  let stage,
    fileInfo,
    raw,
    report,
    inputs = [],
    clips = [],
    latest,
    draft,
    shown = false,
    playing = false,
    at = 0,
    original = false;
  let stream,
    loadSeq = 0,
    viewSeq = 0,
    variantKey,
    modelJob,
    exportJob,
    downloadURL,
    receipt;
  const kept = new Map();
  const curtain = by('model-curtain'),
    grip = by('model-grip'),
    compare = by('model-compare');
  let cut = 50;
  function slide(value) {
    cut = Math.min(95, Math.max(5, Math.round(value)));
    grip.setAttribute('aria-valuenow', String(cut));
    grip.setAttribute(
      'aria-valuetext',
      by('model-left').textContent +
        ' ' +
        cut +
        '%, ' +
        by('model-right').textContent +
        ' ' +
        (100 - cut) +
        '%',
    );
    grip.style.left = cut + '%';
    grip.classList.toggle('near-left', cut < 22);
    grip.classList.toggle('near-right', cut > 78);
    stage?.split(curtain.hidden ? null : cut / 100);
  }
  function compareModel(active) {
    if (active && original) sourceMode(false);
    compare.setAttribute('aria-pressed', String(active));
    curtain.hidden = !active;
    slide(cut);
  }
  // Each look has a setup, a preview at the current quality and its own
  // recipe undo stack. Share a single original model, camera and playhead.
  let pair = null;
  const quality = () => Number(by('quality').value);
  function resetPair(other = null) {
    compareModel(false);
    stage?.clearOther();
    pair = other ? { active: 'A', other: { plan: clone(other) } } : null;
    by('model-looks').hidden = !pair;
    updatePair();
  }
  function updatePair() {
    const labels = pair ? ['A', 'B'] : ['Original', 'Edited'];
    for (const [index, id] of ['model-left', 'model-right'].entries()) {
      const on = labels[index] === pair?.active;
      by(id).textContent = labels[index] + (on ? ' · Editing' : '');
      by(id).classList.toggle('editing-now', on);
      if (pair) {
        const b = by(index === 0 ? 'look-a' : 'look-b');
        b.setAttribute('aria-pressed', String(on));
        const plan = on ? included() : pair.other.plan.bindings;
        b.title = 'Edit look ' + labels[index] + ' · ' + plan.map((b) => b.recipe.name).join(' / ');
      }
    }
    compare.title = pair ? 'Compare A and B in the same view' : 'Compare the original and edited model';
    slide(cut);
    controls();
  }
  async function preparePeer() {
    if (!pair) return true;
    if (pair.other.size === quality()) return true;
    if (modelJob || !variantKey || !ready()) return false;
    const selected = pair,
      peer = selected.other;
    const n = quality();
    const bindingList = peer.plan.bindings.map((b) => ({
      ...b,
      recipe: { ...b.recipe, resolution: n },
      samples: 1,
    }));
    const work = model({ mode: 'dress', bindings: bindingList });
    modelJob = work;
    const current = () => pair === selected && peer === pair.other && work === modelJob && n === quality();
    controls();
    status('Preparing look ' + (pair.active === 'A' ? 'B' : 'A') + '…');
    try {
      const { glb, report: stats } = await work.promise;
      if (
        !current() ||
        !(await stage.secondLook(glb.buffer, selected.active === 'A', current)) ||
        !current()
      )
        return false;
      peer.size = n;
      peer.report = stats;
      peer.key = null;
      status();
      return true;
    } catch (e) {
      if (current()) status('Could not fit the other look. ' + e.message, true);
      return false;
    } finally {
      if (work === modelJob) {
        modelJob = null;
        controls();
      }
    }
  }
  async function pickLook(letter) {
    if (!pair || !ready() || modelJob || !variantKey) return;
    if (pair.active === letter) {
      sourceMode(false);
      return;
    }
    if (!(await preparePeer())) return;
    const next = pair.other;
    const label = draft?.material;
    const nextActive = next.plan.bindings.find((b) => b.material === label) ?? next.plan.bindings[0];
    const staySolo =
      label === nextActive.material && by('model-solo').getAttribute('aria-pressed') === 'true';
    const previous = clone(setup());
    const history = exchangeHistory(next.label === nextActive.material ? next.history : null);
    stage.swapLooks();
    pair = {
      active: letter,
      other: { plan: previous, size: quality(), key: variantKey, report, label, history },
    };
    report = next.report;
    // A preview rendered as a complete GLB can later be patched on the GPU.
    // A parked look may have had a different selection when it was retained.
    variantKey = next.key ?? signature(nextActive, next.plan.bindings);
    applySetup(next.plan, null, nextActive.material);
    if (staySolo) {
      by('model-solo').setAttribute('aria-pressed', 'true');
      stage.inspectOnly(draft.material, draft.part, false);
    }
    updatePair();
  }
  by('look-a').onclick = () => pickLook('A');
  by('look-b').onclick = () => pickLook('B');
  compare.onclick = async () => {
    if (!curtain.hidden) compareModel(false);
    else if (await preparePeer()) compareModel(true);
  };

  const drag = (e) => {
    const box = curtain.getBoundingClientRect();
    if (box.width) slide((100 * (e.clientX - box.left)) / box.width);
  };
  grip.onpointerdown = (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    e.preventDefault();
    grip.focus({ preventScroll: true });
    grip.setPointerCapture(e.pointerId);
    drag(e);
  };
  grip.onpointermove = (e) => {
    if (grip.hasPointerCapture(e.pointerId)) drag(e);
  };
  grip.onkeydown = (e) => {
    const step = e.shiftKey ? 10 : 1;
    const next = {
      Home: 5,
      End: 95,
      ArrowLeft: cut - step,
      ArrowDown: cut - step,
      ArrowRight: cut + step,
      ArrowUp: cut + step,
      PageDown: cut - 10,
      PageUp: cut + 10,
    };
    if (e.key === 'Escape') {
      compareModel(false);
      compare.focus();
    } else if (Object.hasOwn(next, e.key)) slide(next[e.key]);
    else return;
    e.preventDefault();
    e.stopPropagation();
  };
  const clone = (v) => structuredClone(v);
  const ready = () => latest && canChange();
  const keyChoice = (material) => inputs.find((r) => r.name === material);
  function status(s = '', error = false) {
    const note = by('model-notice');
    note.textContent = s;
    note.hidden = !s;
    note.classList.toggle('error', error);
  }
  function toast(s, error = false) {
    const p = by('model-progress');
    p.textContent = s;
    p.classList.toggle('error', error);
  }
  // JSON objects have no meaningful key order. Rust and the browser may
  // serialize the exact same assignments with different field order.
  function equivalent(a, b) {
    if (a === b) return true;
    if (!a || !b || typeof a !== 'object' || typeof b !== 'object' || Array.isArray(a) !== Array.isArray(b))
      return false;
    const keys = Object.keys(a);
    return (
      keys.length === Object.keys(b).length &&
      keys.every((k) => Object.hasOwn(b, k) && equivalent(a[k], b[k]))
    );
  }
  function controls() {
    by('model-keep').disabled = !draft || !ready() || !variantKey || Boolean(modelJob) || original;
    const isKept = draft && latest && equivalent(kept.get(draft.material), current());
    by('model-keep').textContent = isKept ? 'Kept ✓' : 'Keep';
    by('model-keep').dataset.kept = String(Boolean(isKept));
    by('model-focus').disabled = !draft;
    by('model-solo').disabled = !draft || !variantKey || Boolean(modelJob);
    by('model-settings').disabled = !draft || !ready() || Boolean(modelJob);
    by('model-export').disabled = !raw || !ready() || Boolean(modelJob);
    by('model-source').disabled = !variantKey || Boolean(modelJob) || !ready();
    compare.disabled = curtain.hidden && by('model-source').disabled;
    for (const id of ['look-a', 'look-b']) by(id).disabled = by('model-source').disabled;
  }
  function current() {
    return draft && latest ? { ...draft, recipe: clone(latest.recipe) } : null;
  }
  function included() {
    const all = new Map(kept);
    const active = current();
    if (active) all.set(active.material, active);
    return [...all.values()];
  }
  function slotOptions() {
    const selected = draft?.material;
    slots.replaceChildren(
      new Option(kept.size ? kept.size + ' kept · Pick surface' : 'Pick material…', ''),
    );
    let group;
    for (const row of inputs) {
      let text = row.name || 'Unnamed #' + row.index;
      let unavailable = !!row.reason;
      if (!row.part) {
        group = slots;
        if (row.count) {
          group = el('optgroup');
          group.label = row.reason ? row.name + ' [' + row.index + ']' : row.name;
          slots.append(group);
          const isolated = [...kept.values()].filter(
            (k) => k.part?.source === row.name && (k.part.slot == null || k.part.slot === row.index),
          ).length;
          if (isolated >= row.count) unavailable = true;
          text = (isolated ? 'Other ' + (row.count - isolated) : 'All ' + row.count) + ' · ' + text;
        }
      } else text = row.label + ' · #' + row.part.node;
      const opt = new Option(
        (kept.has(row.name) ? '✓ ' : '') + text + (row.reason ? ' · ' + row.reason : ''),
        row.name,
      );
      opt.disabled = unavailable;
      group.append(opt);
    }
    if (selected) slots.value = selected;
    slots.title = draft?.part
      ? keyChoice(selected).label + ' only · ' + selected
      : selected || 'Select an entire surface or one part';
    controls();
  }
  function sourceMode(active) {
    if (active) compareModel(false);
    original = active;
    by('model-source').setAttribute('aria-pressed', String(active));
    by('model-source').textContent = active ? 'Edited' : 'Original';
    stage?.useOriginal(active);
    controls();
  }
  function showModel(v) {
    shown = v;
    if (v) showSurface();
    document.body.classList.toggle('object-active', v);
    by('model-open').textContent = raw ? 'Resume 3D' : 'Model';
    if (v) {
      stage?.updateSize();
      refresh();
    } else {
      pause();
      redraw();
    }
  }
  function stopFit() {
    viewSeq++;
    modelJob?.stop();
    modelJob = undefined;
  }
  function solo(value) {
    if (!value && by('model-solo').getAttribute('aria-pressed') === 'false') return;
    by('model-solo').setAttribute('aria-pressed', String(value));
    stage?.inspectOnly(value ? draft.material : null, value ? draft.part : null);
  }
  by('model-solo').onclick = () => solo(by('model-solo').getAttribute('aria-pressed') !== 'true');
  function clear() {
    solo(false);
    stopFit();
    variantKey = null;
    compareModel(false);
    stage?.clearVariant();
    delete by('stage3d').dataset.variant;
    sourceMode(false);
  }
  function pending() {
    if (pair && !curtain.hidden && pair.other.size !== quality()) compareModel(false);
    delete by('stage3d').dataset.variant;
    latest = null;
    stopFit();
    if (shown && draft) status('Previous surface · awaiting valid preview');
    controls();
  }
  function select(name, switching = false) {
    if (!canChange()) {
      slotOptions();
      status('Apply or discard the recipe edit first.', true);
      return;
    }
    const row = keyChoice(name);
    if (name && (!row || row.reason)) {
      slotOptions();
      status(row?.reason || 'Choose a named material from the list.', true);
      return;
    }
    if (name && !kept.has(name) && kept.size >= 8) {
      slotOptions();
      status('Remove a kept finish in Save… before adding another.', true);
      return;
    }
    // A shared default has to cover at least one part. Never silently discard a kept choice.
    if (
      row?.part &&
      kept.has(row.part.source) &&
      !kept.has(name) &&
      [...kept.values()].filter((k) => k.part?.source === row.part.source).length + 1 >= row.count
    ) {
      slotOptions();
      status(
        'This is the last part using the shared finish. Select the shared row to edit it, or remove it in Save….',
        true,
      );
      return;
    }
    // Reselecting the visible material on the model must not revert its in-progress recipe.
    if (name && draft?.material === name && ready() && variantKey) {
      sourceMode(false);
      slotOptions();
      return;
    }
    solo(false);
    const old = kept.get(name);
    draft = name
      ? {
          material: name,
          ...(row.part ? { part: row.part } : {}),
          panels: old?.panels ?? !row.auto,
          ...(old?.wrap ? { wrap: true } : {}),
          detail_only: old?.detail_only ?? row.alpha,
          normal_scale: old?.normal_scale ?? 0.7,
        }
      : null;
    sourceMode(false);
    slotOptions();
    if (old) openRecipe(old.recipe, switching);
    else refresh();
  }
  function model(op) {
    const lane = job();
    return {
      stop: lane.stop,
      promise: lane.render({ op: 'model', glb: raw, request: op }).finally(() => lane.stop()),
    };
  }
  function signature(active, bindings) {
    return JSON.stringify([
      active?.material,
      active?.panels,
      active?.wrap ? [active.normal_scale, active.recipe] : null,
      active?.detail_only,
      active?.recipe.tile_mm,
      quality(),
      bindings.filter((k) => k.material !== active?.material),
    ]);
  }
  async function refresh() {
    if (!stage || !shown || !raw || !ready()) return;
    stopFit();
    const stamp = viewSeq,
      valid = () => stamp === viewSeq;
    if (!draft && !kept.size) {
      clear();
      status(
        inputs.some((r) => r.part)
          ? 'Tap a part to finish it alone. Use the list for a shared finish.'
          : 'Pick a material on the model or in the list.',
      );
      return;
    }
    const key = signature(current(), included());
    delete by('stage3d').dataset.variant;
    const apply = () => {
      if (draft && !draft.wrap) stage.updateMaterial(draft, latest.picture);
      by('stage3d').dataset.variant = draft?.material || 'kept';
      controls();
      status();
      if (pair) updatePair();
      if (pair?.openCompare) {
        pair.openCompare = false;
        compare.click();
      }
    };
    try {
      if (key === variantKey) {
        apply();
        return;
      }
      status(draft?.wrap ? 'Wrapping in 3D…' : 'Fitting surfaces…');
      const bindings = included().map((b) => ({
        ...b,
        // Small placeholder for the actively edited slot. Three replaces it
        // with identical Rust preview data before the first displayed frame.
        recipe: {
          ...b.recipe,
          resolution: b.material === draft?.material && !b.wrap ? 16 : latest.picture.n,
        },
        samples: 1,
      }));
      const work = model({ mode: 'dress', bindings });
      modelJob = work;
      controls();
      const { glb, report: summary } = await work.promise;
      if (!valid()) return;
      if (!(await stage.variant(glb.buffer, valid)) || !valid()) return;
      variantKey = key;
      modelJob = null;
      report = summary;
      apply();
    } catch (e) {
      if (valid()) {
        clear();
        status('Original shown. ' + e.message, true);
      }
    }
  }
  function pause() {
    playing = false;
    by('model-play').textContent = '▶';
    if (clip.value) stage?.play(Number(clip.value), at, false);
  }
  function frame(time, duration) {
    at = time;
    by('model-time').value = String((1000 * time) / duration);
    by('model-seconds').textContent = time.toFixed(2) + ' s';
  }
  function setClip() {
    const i = clip.value === '' ? -1 : Number(clip.value);
    playing = false;
    at = 0;
    stage.play(i, 0, false);
    by('model-play').textContent = '▶';
    for (const id of ['model-play', 'model-time', 'model-seconds']) by(id).hidden = i < 0;
    frame(0, 1);
  }
  clip.onchange = setClip;
  by('model-play').onclick = () => {
    playing = !playing;
    by('model-play').textContent = playing ? 'Ⅱ' : '▶';
    stage.play(Number(clip.value), at, playing);
  };
  by('model-time').oninput = (e) => {
    const d = clips[Number(clip.value)].duration;
    pause();
    frame((d * Number(e.target.value)) / 1000, d);
    stage.play(+clip.value, at, false);
  };
  function picker() {
    if (!canChange()) {
      status('Apply or discard your JSON edit first.', true);
      return;
    }
    pause();
    by('model-error').textContent = '';
    by('model-warning').hidden = !raw;
    by('model-warning').textContent =
      'Opening another GLB clears the current model setup. Save it first to reuse your finishes.';
    dialog.showModal();
  }
  by('model-open').onclick = () => {
    if (raw) showModel(true);
    else picker();
  };
  by('model-swap').onclick = picker;
  by('model-choose').onclick = () => by('model-input').click();
  dialog.onclose = () => {
    loadSeq++;
    stream?.stop();
    stream = null;
    by('model-choose').disabled = false;
  };
  by('model-input').onchange = async (e) => {
    const f = e.target.files[0];
    e.target.value = '';
    if (!f) return;
    return loadFile(f);
  };
  async function loadFile(f, other = null) {
    const ticket = ++loadSeq,
      valid = () => ticket === loadSeq;
    const msg = by('model-error');
    try {
      by('model-choose').disabled = true;
      msg.textContent = 'Checking local geometry…';
      if (!f.size || f.size > maxStudy) throw Error('Choose a study or an uncompressed GLB up to 32 MiB');
      const bytes = await f.arrayBuffer();
      const study = isStudy(bytes) || /\.bdmaterial$/i.test(f.name) ? await readStudy(bytes) : null;
      const buffer = study?.model ?? bytes;
      const info = describeSource(buffer);
      if (!valid()) return;
      const lane = (stream = job());
      const { report: measure } = await lane.render({
        op: 'model',
        glb: buffer,
        request: { mode: 'measure' },
      });
      lane.stop();
      if (!valid()) return;
      const rows = indexParts(measure.materials, info);
      if (!rows.some((r) => !r.reason)) throw Error('No editable named PBR material in this file.');
      const setup = study && validateSetup(study.setup, measure.input_sha256, rows, validate);
      const second = other && validateSetup(other, measure.input_sha256, rows, validate);
      msg.textContent = 'Opening scene…';
      stage ??= await createStage(
        by('stage3d'),
        (name, node, slot) => {
          const hit = inputs.find(
            (r) =>
              r.part &&
              r.part.source === name &&
              r.part.node === node &&
              (r.part.slot == null || r.part.slot === slot),
          );
          select(hit?.name ?? name);
        },
        frame,
        (error) => status(error.message, true),
      );
      if (!valid()) return;
      stopFit();
      const next = await stage.attach(buffer, valid, (clips) => checkMotion(study?.view, clips));
      if (!valid() || !next) return;
      msg.textContent = '';
      resetPair();
      exchangeHistory();
      raw = buffer;
      inputs = rows;
      clips = next;
      draft = null;
      kept.clear();
      clear();
      fileInfo = { sha: measure.input_sha256, name: f.name.replace(/\.bdmaterial$/i, '.glb') };
      slotOptions();
      clip.replaceChildren(new Option('Rest pose', ''));
      clip.hidden = !clips.length;
      for (const [i, { name, duration }] of clips.entries())
        if (Number.isFinite(duration) && duration > 0)
          clip.add(new Option(name || 'Clip ' + (i + 1), String(i)));
      setClip();
      by('model-backend').textContent = stage.backend;
      by('stage3d').dataset.source = fileInfo.sha;
      showModel(true);
      stage.frame(null);
      if (setup) applySetup(setup, study.view);
      if (second) {
        resetPair(second);
        pair.openCompare = location.hash === '#compare';
      }
      dialog.close();
    } catch (e) {
      if (valid()) msg.textContent = e.message;
    } finally {
      if (valid()) {
        stream?.stop();
        stream = null;
        by('model-choose').disabled = false;
      }
    }
  }
  by('show-tile').onclick = () => showModel(false);
  by('model-fit').onclick = () => {
    solo(false);
    stage.frame(null);
  };
  by('model-focus').onclick = () => stage.frame(draft?.material, draft?.part);
  by('model-source').onclick = () => sourceMode(!original);
  slots.onchange = () => select(slots.value);
  by('model-keep').onclick = () => {
    const b = current();
    if (!b) return;
    kept.set(b.material, b);
    slotOptions();
    status('Kept ' + b.material + ' · ' + kept.size + ' / 8');
  };
  function uvHint() {
    by('uv-hint').textContent =
      by('model-uv').value === 'wrap'
        ? 'Blend three projections in rest space. Best for mottled surfaces. Wrap softens directional patterns and needs a separate texture per finish.'
        : by('model-uv').value === 'panels'
          ? 'Create a second metric UV layout. A pattern may break at panel seams.'
          : 'Use measured scale on UV 0. Requires at least 95% of the area within 20%.';
  }
  by('model-settings').onclick = () => {
    if (!draft) return;
    pause();
    const row = keyChoice(draft.material);
    const binding = report?.bindings?.find((b) => b.material === draft.material);
    const m = (binding?.panels?.measurement || binding?.measurement)?.fit;
    by('fit-name').textContent = row.part
      ? row.label + ' only · ' + draft.material
      : draft.material +
        (row.count
          ? ' · shared across ' + row.count + ' parts before any overrides'
          : ' · ' + row.triangles.toLocaleString() + ' triangles');
    by('model-scale').textContent =
      m && variantKey
        ? '95th percentile scale error ' + (m.p95_relative_error * 100).toFixed(2) + '%.'
        : row.issues?.join(' · ') || 'Ready for measured UVs.';
    const atlas = binding?.panels?.atlas;
    if (atlas && variantKey)
      by('model-scale').textContent =
        'Preview at ' +
        atlas.pixels_per_mm.toFixed(2) +
        ' px/mm across ' +
        atlas.charts +
        ' patches. ' +
        (atlas.raster.subpixel_charts
          ? atlas.raster.subpixel_charts + ' patches below a pixel. Increase resolution.'
          : '');
    by('model-uv').options[0].disabled = !(row.auto || row.part);
    by('model-uv').value = draft.wrap ? 'wrap' : draft.panels ? 'panels' : 'auto';
    uvHint();
    by('model-detail').checked = draft.detail_only;
    by('model-detail').disabled = row.alpha;
    by('model-strength').value = draft.normal_scale;
    by('fit-error').textContent = '';
    fit.showModal();
  };
  by('model-uv').onchange = uvHint;
  by('clear-preview').onclick = () => {
    select('');
    fit.close();
  };
  by('apply-fit').onclick = () => {
    const n = by('model-strength').valueAsNumber;
    if (!Number.isFinite(n) || n < 0 || n > 8) {
      by('fit-error').textContent = 'Choose a strength from 0 to 8.';
      return;
    }
    draft.normal_scale = n;
    draft.detail_only = by('model-detail').checked;
    draft.panels = by('model-uv').value !== 'auto';
    if (by('model-uv').value === 'wrap') draft.wrap = true;
    else delete draft.wrap;
    fit.close();
    sourceMode(false);
    refresh();
  };

  let saveId = 0;
  function resetExport() {
    saveId++;
    exportJob?.stop();
    exportJob = null;
    if (downloadURL) URL.revokeObjectURL(downloadURL);
    downloadURL = null;
    receipt = null;
    by('get-model').removeAttribute('href');
    by('get-model').hidden = by('get-receipt').hidden = true;
    by('bake-model').hidden = false;
    by('cancel-model').textContent = 'Cancel';
    locked(false);
    toast();
  }
  function locked(on) {
    for (const elem of save.querySelectorAll('select,button:not([data-dismiss]):not(#cancel-model)'))
      elem.disabled = on;
    by('bake-model').disabled = on || !included().length;
    by('save-plan').disabled = by('save-study').disabled = on || !included().length;
  }
  function setup() {
    return {
      format: 'bluedraft.material-setup',
      version: setupVersion(included()),
      input_sha256: fileInfo.sha,
      resolution: +by('model-res').value,
      samples: +by('model-samples').value,
      bindings: included(),
    };
  }
  function json(name, value) {
    download(stem() + '.' + name + '.json', JSON.stringify(value, null, 2) + '\n', 'application/json');
  }
  function showStack() {
    resetExport();
    const box = by('model-bindings'),
      items = included();
    box.replaceChildren();
    by('save-title').textContent = pair ? 'Save look ' + pair.active : 'Save model';
    by('pair-hint').textContent = 'Saving exports this look only. Save each look separately to keep both.';
    by('pair-hint').hidden = !pair;
    by('copy-look').hidden = by('load-look').hidden = Boolean(pair) || !items.length;
    by('close-look').hidden = !pair;
    if (pair) by('close-look').textContent = 'Remove look ' + (pair.active === 'A' ? 'B' : 'A');
    by('model-name').textContent = fileInfo.name + ' · ' + items.length + ' / 8 surfaces';
    if (!items.length) box.textContent = 'No finishes yet. Pick a material or load a setup.';
    for (const b of items) {
      const row = el('div'),
        span = el('span'),
        remove = el('button');
      span.textContent =
        (b.part ? keyChoice(b.material).label + ' only · ' + b.material : b.material) +
        ' → ' +
        b.recipe.name +
        (b.wrap ? ' · wrap' : '') +
        (b.detail_only ? ' · keep colour' : '') +
        (b.material === draft?.material ? ' · preview' : '');
      remove.textContent = 'Remove';
      if (pair && items.length === 1) {
        remove.disabled = true;
        remove.title = 'Keep one assignment while comparing looks.';
      }
      remove.setAttribute('aria-label', 'Remove ' + b.material);
      remove.onclick = () => {
        solo(false);
        kept.delete(b.material);
        if (draft?.material === b.material) draft = null;
        sourceMode(false);
        slotOptions();
        refresh();
        showStack();
      };
      row.append(span, remove);
      box.append(row);
    }
    locked(false);
  }
  by('model-export').onclick = () => {
    pause();
    showStack();
    save.showModal();
  };
  const stem = (include = true) =>
    fileInfo.name.replace(/\.glb$/i, '') + (include && pair ? '-look-' + pair.active.toLowerCase() : '');
  by('study-source').onclick = () => download(stem(false) + '.glb', raw, 'model/gltf-binary');
  by('save-study').onclick = async () => {
    resetExport();
    const seq = saveId;
    try {
      const plan = validateSetup(setup(), fileInfo.sha, inputs, validate);
      const active = draft?.material ?? plan.bindings[0].material;
      const camera = { active, ...stage.snapshot(active), preview: Number(by('quality').value) };
      checkMotion(camera, clips);
      locked(true);
      toast('Checking study…');
      const bytes = await makeStudy(raw, plan, camera);
      if (seq !== saveId || !save.open) return;
      download(stem() + '.bdmaterial', bytes, 'application/octet-stream');
      toast('Study ready · ' + (bytes.size / 1024 ** 2).toFixed(2) + ' MiB');
    } catch (e) {
      if (seq === saveId) toast(e.message, true);
    } finally {
      if (seq === saveId) locked(false);
    }
  };
  function applySetup(plan, view = null, switchTo = null) {
    resetExport();
    solo(false);
    kept.clear();
    draft = null;
    sourceMode(false);
    for (const item of plan.bindings) kept.set(item.material, item);
    by('model-res').value = String(plan.resolution);
    by('model-samples').value = String(plan.samples);
    if (view) by('quality').value = String(view.preview);
    slotOptions();
    select(switchTo ?? view?.active ?? plan.bindings[0].material, true);
    if (view) {
      clip.value = view.clip < 0 ? '' : String(view.clip);
      setClip();
      if (view.clip >= 0) frame(view.seconds, clips[view.clip].duration);
      if (view.solo) solo(true);
      stage.restore(view, draft.material, draft.part);
    }
  }
  by('save-plan').onclick = () => json('material-setup', setup());
  by('copy-look').onclick = async () => {
    if (pair || !included().length) return;
    resetPair(setup());
    save.close();
    await pickLook('B');
  };
  by('load-look').onclick = () => by('look-file').click();
  by('close-look').onclick = () => {
    if (
      !pair ||
      !confirm('Remove the other look from this session? Unsaved edits in that look will be lost.')
    )
      return;
    resetPair();
    showStack();
  };
  by('look-file').onchange = async (e) => {
    const f = e.target.files[0];
    e.target.value = '';
    if (!f || pair) return;
    try {
      if (f.size > 2 * 1024 ** 2) throw Error('Choose a second setup up to two MiB.');
      const src = await f.text();
      if (!save.open || pair) return;
      const plan = validateSetup(JSON.parse(src), fileInfo.sha, inputs, validate);
      resetPair(plan);
      save.close();
      if (await preparePeer()) compareModel(true);
    } catch (e) {
      toast(e.message, true);
    }
  };
  by('open-plan').onclick = () => by('plan-file').click();
  by('plan-file').onchange = async (e) => {
    const f = e.target.files[0];
    e.target.value = '';
    if (!f) return;
    try {
      if (f.size > 2 * 1024 ** 2) throw Error('Choose a setup up to two MiB.');
      const text = await f.text();
      if (!save.open) return;
      const plan = validateSetup(JSON.parse(text), fileInfo.sha, inputs, validate);
      exchangeHistory();
      applySetup(plan);
      save.close();
    } catch (e) {
      toast(e.message, true);
    }
  };
  by('model-res').onchange = by('model-samples').onchange = resetExport;
  by('cancel-model').onclick = () => save.close();
  save.onclose = resetExport;
  by('get-receipt').onclick = () => json('material-report', receipt);
  by('bake-model').onclick = async () => {
    const plan = setup();
    const bindings = plan.bindings.map((b) => ({
      ...b,
      samples: plan.samples,
      recipe: { ...b.recipe, resolution: plan.resolution },
    }));
    locked(true);
    const start = performance.now();
    const tick = setInterval(
      () =>
        toast(
          'Baking ' +
            bindings.length +
            ' surfaces locally · ' +
            ((performance.now() - start) * 0.001).toFixed(1) +
            ' s',
        ),
      170,
    );
    let lane;
    try {
      lane = exportJob = model({ mode: 'dress', bindings });
      const { report, glb } = await lane.promise;
      if (lane !== exportJob) return;
      if (report.input_sha256 !== fileInfo.sha) throw Error('The source changed. Reload the model.');
      receipt = report;
      downloadURL = URL.createObjectURL(new Blob([glb], { type: 'model/gltf-binary' }));
      const link = by('get-model');
      link.href = downloadURL;
      link.download = stem() + '-finished.glb';
      by('get-receipt').hidden = link.hidden = false;
      by('bake-model').hidden = true;
      by('cancel-model').textContent = 'Close';
      toast(
        'Ready · ' +
          (glb.length / 1048576).toFixed(2) +
          ' MiB · ' +
          ((performance.now() - start) * 0.001).toFixed(2) +
          ' s',
      );
    } catch (e) {
      if (exportJob === lane) toast(e.message, true);
    } finally {
      clearInterval(tick);
      if (exportJob === lane) {
        locked(false);
        exportJob = null;
      }
    }
  };
  window.addEventListener('pagehide', () => {
    stopFit();
    resetExport();
    pause();
  });
  controls();
  return {
    openStudy(bytes, other = null) {
      picker();
      return loadFile(new File([bytes], 'study.bdmaterial'), other);
    },
    pending,
    ready(picture, recipe) {
      latest = { picture, recipe };
      controls();
      refresh();
    },
  };
}
