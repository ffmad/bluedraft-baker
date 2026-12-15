// Preview the Rust weathering gates on independently reduced draft fields.
// Each probe footprint is compiled once, including toroidal bilinear weights.
function reliefGates(layers, n, tileMm) {
  const first = layers.findIndex((l) => l.weather);
  if (first < 0) return;
  const h = new Float32Array(n * n),
    amounts = new Float32Array(first);
  for (let p = 0; p < h.length; p++) {
    let height = 0;
    for (let j = 0; j < first; j++) {
      const l = layers[j];
      let w = l.enabled ? (l.raw[p] / 255) * l.opacity : 0;
      if (l.parent >= 0) w *= l.invert_mask ? 1 - amounts[l.parent] : amounts[l.parent];
      for (const dep of l.excludes) w *= 1 - amounts[dep];
      amounts[j] = w;
      height += w * l.relief_mm;
    }
    h[p] = height;
  }
  for (const l of layers) {
    if (!l.weather) continue;
    const { feature, radius_mm, low_mm, high_mm } = l.weather;
    const r = ((radius_mm || 0) * n) / tileMm;
    const probes = Array.from({ length: 16 }, (_, i) => {
      const a = (Math.PI / 4) * i + (i >= 8 ? Math.PI / 8 : 0);
      const k = r * (i >= 8 ? 0.5 : 1);
      const x = Math.cos(a) * k,
        y = Math.sin(a) * k;
      const dx = Math.floor(x),
        dy = Math.floor(y);
      return { x: (dx + n) % n, y: (dy + n) % n, fx: x - dx, fy: y - dy };
    });
    const weights = (l.weatherWeights = new Float32Array(h.length));
    for (let y = 0, i = 0; y < n; y++)
      for (let x = 0; x < n; x++, i++) {
        const center = h[i];
        let score = center;
        if (feature !== 'height') {
          let sum = 0;
          for (const probe of probes) {
            let x0 = x + probe.x,
              y0 = y + probe.y;
            if (x0 >= n) x0 -= n;
            if (y0 >= n) y0 -= n;
            const x1 = x0 + 1 === n ? 0 : x0 + 1;
            const top = y0 * n,
              bottom = y0 + 1 === n ? 0 : top + n;
            const a = h[top + x0] + probe.fx * (h[top + x1] - h[top + x0]);
            const b = h[bottom + x0] + probe.fx * (h[bottom + x1] - h[bottom + x0]);
            const d = a - center + (b - a) * probe.fy;
            sum += feature === 'slope' ? Math.abs(d) : d;
          }
          score = sum * (feature === 'ridge' ? -1 / 16 : 1 / 16);
        }
        const t = Math.max(0, Math.min(1, (score - low_mm) / (high_mm - low_mm)));
        weights[i] = t * t * (3 - 2 * t);
      }
  }
}
