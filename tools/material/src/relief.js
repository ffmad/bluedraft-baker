// Project a periodic height field into an orthographic camera. The horizontal
// coordinate of any ray fixes one vertical section of the surface. Traverse
// that section from near to far and keep the first intersection of each ray.
// All distances are in millimetres except the final conversion to pixels.
function reliefImage(dst, w, h, grid, tileMm, height, range, colors, view) {
  const e = (view.elevation * Math.PI) / 180;
  const yaw = (view.azimuth * Math.PI) / 180;
  const sn = Math.sin(e),
    cs = Math.cos(e),
    c = Math.cos(yaw),
    s = Math.sin(yaw);
  const span = tileMm / view.zoom;
  const centerZ = (range[0] + range[1]) / 2;
  const mm = span / w;
  const amplitude = (range[1] - range[0]) * view.lift;
  // Always begin in front of the closest possible peak. At both ends the
  // projected interval overshoots the viewport so each row is filled once.
  const half = ((h + 2) * mm + amplitude * cs) / (2 * sn);
  const steps = Math.min(4200, Math.max(h + 3, Math.ceil((2 * half * grid * 1.5) / tileMm)));
  const delta = (-2 * half) / steps;
  const factor = grid / tileMm;
  const du = delta * s * factor,
    dv = delta * c * factor;
  const middle = (grid - 1) / 2;
  const sample = (u, v, dest) => {
    const x = Math.floor(u),
      y = Math.floor(v);
    const fx = u - x,
      fy = v - y;
    const ix = x - grid * Math.floor(x / grid),
      iy = y - grid * Math.floor(y / grid);
    const x1 = ix + 1 === grid ? 0 : ix + 1,
      y1 = iy + 1 === grid ? 0 : iy + 1;
    const a = iy * grid + ix,
      b = iy * grid + x1,
      d = y1 * grid + ix,
      f = y1 * grid + x1;
    const wa = (1 - fx) * (1 - fy),
      wb = fx * (1 - fy),
      wd = (1 - fx) * fy,
      wf = fx * fy;
    if (dest < 0) return height[a] * wa + height[b] * wb + height[d] * wd + height[f] * wf;
    for (let k = 0; k < 3; k++)
      dst[dest + k] =
        colors[3 * a + k] * wa + colors[3 * b + k] * wb + colors[3 * d + k] * wd + colors[3 * f + k] * wf;
    dst[dest + 3] = 255;
  };
  for (let x = 0; x < w; x++) {
    const transverse = (x + 0.5 - w / 2) * mm;
    const startU = middle + (transverse * c + half * s) * factor;
    const startV = middle + (-transverse * s + half * c) * factor;
    let line = h - 1,
      previous = h + 2;
    for (let i = 0; i <= steps && line >= 0; i++) {
      const u = startU + i * du,
        v = startV + i * dv;
      const z = (sample(u, v, -1) - centerZ) * view.lift;
      const pos = (h - 1) / 2 + ((half + i * delta) * sn - z * cs) / mm;
      while (pos <= line && line >= 0) {
        const back = (line - pos) / (previous - pos);
        sample(u - back * du, v - back * dv, 4 * (line * w + x));
        line--;
      }
      previous = pos;
    }
  }
  return { span, steps };
}

function terrainColors(current, shader, view) {
  const e = (view.elevation * Math.PI) / 180,
    a = (view.azimuth * Math.PI) / 180;
  // Rotate decoded tangent normals by precisely the projection's view matrix.
  const matrix = [Math.cos(a), Math.sin(a), Math.sin(e), Math.cos(e), view.lift];
  const colors = new Uint8ClampedArray(current.albedo.length);
  for (let i = 0; i < colors.length; i += 3) shader(colors, i, i, 0, 0, 1, matrix);
  return colors;
}

// Eight horizon directions at the texel centre. Values are tangents in
// mm/mm. Cache azimuth-independent slopes and evaluate the changing key from
// them. This is a bounded, interleaved approximation for inspection only.
function terrainHorizons(height, n, pitch) {
  const h = new Float32Array(8 * n * n);
  for (const [j, [du, dv]] of [
    [1, 0],
    [1, 1],
    [0, 1],
    [-1, 1],
    [-1, 0],
    [-1, -1],
    [0, -1],
    [1, -1],
  ].entries()) {
    const direction = pitch * Math.hypot(du, dv);
    for (let k = 1; k <= n / 3; k *= 2) {
      const inv = 1 / (direction * k);
      const shiftU = (n + du * k) % n;
      for (let y = 0; y < n; y++) {
        const target = y * n;
        const from = ((n + y + dv * k) % n) * n;
        let xx = shiftU;
        for (let x = 0; x < n; x++) {
          const i = target + x;
          const slope = (height[from + xx] - height[i]) * inv;
          if (slope > h[i * 8 + j]) h[i * 8 + j] = slope;
          if (++xx === n) xx = 0;
        }
      }
    }
  }
  return h;
}

function terrainLight(h, lx, ly, lz, lift) {
  const azimuth = (8 + (Math.atan2(ly, lx) * 4) / Math.PI) % 8;
  const a = Math.floor(azimuth),
    b = (a + 1) % 8,
    k = azimuth - a;
  const reach = Math.hypot(lx, ly);
  const altitude = lz / Math.max(0.001, reach);
  const softness = 0.12 * (1 + Math.min(9, altitude * altitude));
  const visibility = (i) => {
    const u = h[8 * i + a],
      v = h[8 * i + b];
    const slope = (u + (v - u) * k) * lift;
    const t = Math.max(0, Math.min(1, (altitude - slope + softness) / (2 * softness)));
    return t * t * (3 - 2 * t);
  };
  const sky = (i) => {
    let blocked = 0;
    for (let j = i * 8; j < i * 8 + 8; j++) {
      const s = h[j] * lift;
      blocked += (s * s) / (1 + s * s);
    }
    return 1 - (0.94 * blocked) / 8;
  };
  return { visibility, sky };
}
