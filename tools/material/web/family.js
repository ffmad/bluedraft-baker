// Loaded only in a family-specific edition. The regular edit, compare,
// history, file format and exporter paths remain the source of truth.
const holds = new Set();
function mountFamily() {
  const spec = kit.family;
  document.title = spec.name + ' · BlueDraft';
  document.querySelector('.brand span').textContent = spec.name;
  document.querySelector('.shelf h2').textContent = 'Finishes';
  const t = el('button', 'Design');
  t.dataset.tab = 'design';
  by('tabs').prepend(t);
  const host = el('div', '', 'section');
  host.id = 'design';
  by('tabs').after(host);
}
function drawFamily() {
  const host = by('design'),
    spec = kit.family;
  const scroll = host.scrollTop;
  const focused = host.contains(document.activeElement) ? document.activeElement.id : null;
  host.replaceChildren();
  host.append(el('h2', spec.name), el('p', spec.guide, 'family-note'));
  const vary = action('New variation', () => {
    // Seeded local exploration. Leave paint and the other recipe fields alone.
    let state = recipe.seed;
    // Pattern lock preserves the spatial field. Include current dial values
    // in the variation seed so successive gestures don't walk to an extreme.
    for (const d of spec.dials) state = Math.imul(state ^ (readFamily(recipe, d) ?? 101), 0x01000193) >>> 0;
    const next = () => (state = (Math.imul(state, 1664525) + 1013904223) >>> 0);
    rewrite(() => {
      if (!holds.has('pattern')) recipe.seed = next();
      for (const [i, dial] of spec.dials.entries()) {
        if (holds.has(i)) continue;
        const v = readFamily(recipe, dial);
        if (v === null) continue;
        const n = Math.max(0, Math.min(100, v + ((next() >>> 16) % 43) - 21));
        tuneFamily(recipe, dial, n);
      }
    });
  });
  vary.id = 'variation';
  vary.classList.add('primary');
  const reset = action('Reset', () => loadRecipe(baseline, preset));
  reset.id = 'reset-family';
  const bar = el('div', '', 'row family-bar');
  bar.append(vary, reset);
  host.append(bar);
  const editable = [];
  function updateLocks() {
    vary.disabled = absent || !editable.some((k) => !holds.has(k));
  }
  function pin(k, name) {
    const check = el('input');
    check.type = 'checkbox';
    check.id = 'hold-' + k;
    check.checked = holds.has(k);
    check.setAttribute('aria-label', 'Hold ' + name);
    check.onchange = () => {
      if (check.checked) holds.add(k);
      else holds.delete(k);
      updateLocks();
    };
    return check;
  }
  const head = el('div', '', 'row family-head');
  head.append(el('span', 'Hold'), el('span', 'Parameters'));
  host.append(head);
  const pattern = el('label', '', 'row dial');
  pattern.append(
    pin('pattern', 'pattern'),
    el('span', 'Pattern seed'),
    el('span', String(recipe.seed), 'reading'),
  );
  host.append(pattern);
  editable.push('pattern');
  let absent = false,
    custom = false;
  for (const [i, dial] of spec.dials.entries()) {
    const id = 'family-' + i;
    const line = el('div', '', 'dial'),
      h = el('div', '', 'row');
    const title = el('label', dial.label);
    title.htmlFor = id;
    const lock = pin(i, dial.label);
    let v;
    try {
      v = readFamily(recipe, dial);
    } catch {
      absent = true;
      continue;
    }
    if (v === null) custom = true;
    else editable.push(i);
    const readout = el('output', v === null ? 'Custom' : String(v) + '%', 'reading');
    readout.htmlFor = id;
    h.append(lock, title, readout);
    const input = el('input');
    input.type = 'range';
    input.min = 0;
    input.max = 100;
    input.step = 1;
    input.value = v ?? 50;
    input.id = id;
    const hint = el('p', dial.tip || Object.keys(dial.bind).join(' · '), 'quiet');
    hint.id = 'hint-' + i;
    input.setAttribute('aria-describedby', hint.id);
    input.oninput = () => {
      const probe = structuredClone(recipe);
      try {
        tuneFamily(probe, dial, +input.value);
        validator.check(probe);
      } catch (e) {
        exception(e.message);
        input.value = readFamily(recipe, dial) ?? 50;
        return;
      }
      readout.textContent = input.value + '%';
      if (!editable.includes(i)) editable.push(i);
      updateLocks();
      update(() => {
        recipe = probe;
      }, id);
    };
    line.append(h, input, hint);
    host.append(line);
  }
  if (absent) {
    vary.disabled = true;
    host.append(
      el('p', 'Some channels are missing. Choose a finish to restore all controls.', 'family-note'),
    );
  } else updateLocks();
  if (custom)
    host.append(
      el(
        'p',
        'Custom values stay fixed during variation. Move the slider to link those channels again.',
        'family-note',
      ),
    );
  const caption = el(
    'p',
    'Hold keeps a setting during variation. Presets replace the material. Undo restores your previous edit.',
    'quiet',
  );
  host.append(caption);
  host.scrollTop = scroll;
  if (focused) by(focused)?.focus({ preventScroll: true });
}
