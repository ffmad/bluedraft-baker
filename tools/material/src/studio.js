const toLinear = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
const lut = Float32Array.from({ length: 256 }, (_, i) => toLinear(i / 255));
const transfer = Uint8ClampedArray.from({ length: 8193 }, (_, i) => {
  const x = i / 8192;
  return 255 * (x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(x, 1 / 2.4) - 0.055);
});
const byte = (x) => transfer[clamp(Math.round(8192 * x), 0, 8192)];
function analyticStudio({ current, lightX, lightY, viewPose, shadow = null }) {
  // Compact analytic studio. Diffuse sky, ground bounce, broad right rim,
  // anisotropic softbox reflection and a movable GGX key.
  const nz = Math.sqrt(Math.max(0.025, 1 - lightX * lightX - lightY * lightY));
  const denom = Math.hypot(lightX, lightY, nz);
  const lx = lightX / denom,
    ly = lightY / denom,
    lz = nz / denom;
  const hl = Math.hypot(lx, ly, 1 + lz),
    hx = lx / hl,
    hy = ly / hl,
    hz = (1 + lz) / hl;
  const { albedo, orm, normal } = current;
  if (shadow && viewPose.lift) {
    const horizons = shadow;
    const a = (viewPose.azimuth * Math.PI) / 180,
      e = (viewPose.elevation * Math.PI) / 180;
    const f = ly * Math.sin(e) - lz * Math.cos(e);
    shadow = terrainLight(
      horizons,
      lx * Math.cos(a) - f * Math.sin(a),
      -lx * Math.sin(a) - f * Math.cos(a),
      ly * Math.cos(e) + lz * Math.sin(e),
      viewPose.lift,
    );
  }
  return (dest, index, k, gx, gy, gz, matrix) => {
    // Rotate the tangent normal onto an orthonormal basis at the sphere.
    const tx = (normal[k] - 127.5) / 127.5,
      ty = (normal[k + 1] - 127.5) / 127.5,
      tz = (normal[k + 2] - 127.5) / 127.5;
    const nd = (gx * tx + gy * ty) / (1 + gz);
    let nx = tx + gx * (tz - nd),
      ny = ty + gy * (tz - nd),
      nz = tz * gz - tx * gx - ty * gy;
    if (matrix) {
      const [c, s, t, b, lift] = matrix;
      nx = (tx * c + ty * s) * lift;
      const horizon = (-tx * s + ty * c) * lift;
      ny = horizon * t + tz * b;
      nz = -horizon * b + tz * t;
    }
    const inv = 1 / Math.sqrt(Math.max(0.00001, nx * nx + ny * ny + nz * nz));
    nx *= inv;
    ny *= inv;
    nz *= inv;
    const rough = orm[k + 1] / 255,
      metal = orm[k + 2] / 255;
    const nl = Math.max(0, nx * lx + ny * ly + nz * lz),
      nh = Math.max(0, nx * hx + ny * hy + nz * hz),
      nv = Math.max(0.025, nz);
    const a = Math.max(0.055, rough * rough),
      a2 = a * a,
      q = nh * nh * (a2 - 1) + 1;
    const vis =
      1 /
      Math.max(
        0.08,
        2 * (nl * Math.sqrt(nv * nv * (1 - a2) + a2) + nv * Math.sqrt(nl * nl * (1 - a2) + a2)),
      );
    const d = a2 / (Math.PI * q * q);
    const key = nl * 1.12 * (shadow ? shadow.visibility(k / 3) : 1);
    const ambient = shadow ? shadow.sky(k / 3) : 1;
    const edge = Math.pow(clamp(1 - nv), 5),
      fr = Math.pow(1 - hz, 5);
    const sky = clamp(0.45 + ny * 0.45),
      ground = clamp(-ny);
    const bounce = 0.12 + 0.42 * sky + 0.05 * ground;
    const rim = clamp(0.76 * nx + 0.42 * ny - nz * 0.52);
    // Reflection directions through the specular lobe, softened by roughness.
    const rx = 2 * nv * nx,
      ry = 2 * nv * ny,
      rz = 2 * nv * nz - 1;
    const w = 0.05 + 0.59 * a;
    const box =
      clamp((0.29 + w - Math.abs(rx + 0.54)) / w) *
      clamp((0.18 + w - Math.abs(ry - 0.53)) / w) *
      clamp(2 * rz);
    const edgeLight = clamp((0.08 + w - Math.abs(rx - 0.84)) / w) * clamp(ry + 1) * clamp(rz + 0.7);
    const reflection = (1 - a) * (0.055 + Math.max(0, ry) * 0.23 + box * 2.5 + edgeLight * 2.2) + 0.14 * a;
    for (let channel = 0; channel < 3; channel++) {
      const color = lut[albedo[k + channel]],
        f0 = 0.04 + (color - 0.04) * metal;
      const gloss = (f0 + (1 - f0) * fr) * vis * d * key * 1.45;
      const env = (f0 + (1 - f0) * edge * (1 - rough * 0.75)) * reflection;
      const cool = channel === 0 ? 0.89 : channel === 1 ? 0.97 : 1.08;
      const direct = channel === 0 ? 1.03 : channel === 1 ? 1 : 0.93;
      const surface = color * (1 - metal) * (ambient * (bounce + rim * 0.9 * cool) + key * direct);
      const v = Math.max(0, surface + gloss * direct + ambient * env * cool);
      const mapped = v < 0.68 ? v : 0.68 + 0.32 * (1 - 1 / (1 + (v - 0.68) / 0.32));
      dest[index + channel] = byte(mapped);
    }
  };
}
