// r187 WebGPU. CPU canvas is used only for local photo decoding and pixel readback.
import * as T from 'three/webgpu';
import { texture } from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
const scene = new T.Scene(),
  camera = new T.PerspectiveCamera(33, 1, 0.001, 100);
const light = new T.DirectionalLight(),
  fill = new T.DirectionalLight();
const background = new T.Color(0x383b40);
let renderer, env, deviceError;
function buffer(w, h) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c.getContext('2d', { willReadFrequently: true });
}
const png = (ctx) => ctx.canvas.toDataURL('image/png').split(',')[1];
const rigs = [
  {
    key: [0.68, 0.98, 0.92],
    keyColor: 0xffeee0,
    power: 2.2,
    fill: [-1, 0.5, 0.5],
    fillColor: 0xd6e5ff,
    fillPower: 0.52,
    ambient: 0.48,
  },
  {
    key: [-1, 0.38, -0.35],
    keyColor: 0xc0deff,
    power: 3.0,
    fill: [0.45, 0.4, 1],
    fillColor: 0xffdec5,
    fillPower: 0.47,
    ambient: 0.31,
  },
];
window.initStage = async () => {
  if (T.REVISION !== '187') throw Error('Use three 0.187.0');
  if (!navigator.gpu) throw Error('A hardware WebGPU adapter is required');
  renderer = new T.WebGPURenderer({ antialias: true, alpha: false });
  // r187 installs a WebGL fallback by default. Disable it before requesting a device.
  renderer._getFallback = null;
  await renderer.init();
  if (!renderer.backend.isWebGPUBackend) throw Error('WebGPU did not initialize');
  const device = renderer.backend.device;
  const { vendor, architecture, description, device: id, isFallbackAdapter } = device.adapterInfo;
  if (
    isFallbackAdapter ||
    /swiftshader|llvmpipe|software/i.test([vendor, architecture, description].join(' '))
  )
    throw Error('Software adapter refused');
  device.addEventListener('uncapturederror', (e) => {
    deviceError = e.error.message;
  });
  device.lost.then((e) => {
    deviceError = 'WebGPU device lost ' + e.message;
  });
  renderer.setPixelRatio(1);
  renderer.outputColorSpace = T.SRGBColorSpace;
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.74;
  const room = new RoomEnvironment(),
    pm = new T.PMREMGenerator(renderer);
  env = pm.fromScene(room, 0.035);
  room.dispose();
  pm.dispose();
  scene.add(light, fill);
  return {
    backend: 'WebGPU',
    vendor,
    architecture,
    description,
    device: id,
    isFallbackAdapter,
    revision: T.REVISION,
    rigs,
    tone: 'ACESFilmic',
    exposure: 0.74,
  };
};
async function reference(files, { crop, polygon }) {
  const photo = await createImageBitmap(files[0], { imageOrientation: 'from-image' });
  const [w, h] = [photo.width, photo.height];
  if (w * h > 48000000) throw Error('Reference too large');
  const [x, y, a, b] = crop ?? [0, 0, w, h];
  if (x + a > w || y + b > h || a < 16 || b < 16)
    throw Error('Crop must be inside the oriented photo and at least 16 px on each axis');
  const k = Math.min(1, 768 / Math.max(a, b));
  const W = Math.round(a * k),
    H = Math.round(b * k);
  if (Math.min(W, H) < 16) throw Error('Crop too narrow');
  function read(img, soft) {
    const ctx = buffer(W, H);
    ctx.imageSmoothingEnabled = soft;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, x, y, a, b, 0, 0, W, H);
    img.close();
    return png(ctx);
  }
  const rgb = read(photo, true);
  let mask;
  if (files[1]) {
    const img = await createImageBitmap(files[1], { imageOrientation: 'from-image' });
    if (img.width !== w || img.height !== h) throw Error('Mask must match the oriented source dimensions');
    mask = read(img, false);
  }
  if (polygon) {
    const ctx = buffer(W, H);
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = '#fff';
    ctx.beginPath();
    for (const [u, v] of polygon) {
      if (u < x || v < y || u > x + a || v > y + b) throw Error('Polygon outside the photo crop');
      ctx.lineTo(((u - x) * W) / a, ((v - y) * H) / b);
    }
    ctx.closePath();
    ctx.fill();
    mask = png(ctx);
  }
  return { rgb, mask, size: [w, h], crop: [x, y, a, b] };
}
function snapshot(n) {
  const ctx = buffer(n, n);
  renderer.render(scene, camera);
  ctx.drawImage(renderer.domElement, 0, 0);
  return png(ctx);
}
function configure(fit, objects) {
  const box = new T.Box3();
  for (const o of objects) {
    o.geometry.computeBoundingBox();
    box.union(o.geometry.boundingBox.clone().applyMatrix4(o.matrixWorld));
  }
  const center = box.getCenter(new T.Vector3()),
    span = box.getSize(new T.Vector3()).length();
  if (!Number.isFinite(span) || span < 0.000001) throw Error('Invalid target bounds');
  const direction = new T.Vector3(...fit.direction).normalize();
  if (Math.abs(direction.y) > 0.9999) camera.up.set(0, 0, -1);
  const distance = (span * 0.58) / Math.sin((camera.fov * Math.PI) / 360) / fit.zoom;
  camera.position.copy(center).addScaledVector(direction, distance);
  camera.near = distance / 1000;
  camera.far = distance * 1000;
  camera.lookAt(center);
  camera.updateProjectionMatrix();
  return {
    eye: camera.position.toArray(),
    center: center.toArray(),
    verticalFov: camera.fov,
    up: camera.up.toArray(),
    near: camera.near,
    far: camera.far,
  };
}
function frame(v) {
  camera.position.fromArray(v.eye);
  camera.up.fromArray(v.up);
  camera.near = v.near;
  camera.far = v.far;
  camera.fov = v.verticalFov;
  camera.lookAt(...v.center);
  camera.updateProjectionMatrix();
}
function copyCutout(matte, m) {
  if (m.alphaTest > 0 || m.transparent) {
    matte.opacity = m.opacity;
    if (m.opacityNode) matte.opacityNode = m.opacityNode;
    else if (m.map) matte.opacityNode = texture(m.map).a.mul(m.opacity);
    matte.alphaTest = m.alphaTest || 0.5;
  }
}
function idMap(objects, targets, n) {
  const original = new Map(),
    tone = renderer.toneMapping;
  scene.background = new T.Color(0);
  scene.environment = null;
  renderer.toneMapping = T.NoToneMapping;
  for (const o of objects) {
    const m = o.material;
    original.set(o, m);
    const matte = new T.MeshBasicNodeMaterial({ color: targets.has(o) ? 0xffffff : 0, side: m.side });
    // Preserve cutouts without carrying source RGB into the matte.
    copyCutout(matte, m);
    o.material = matte;
  }
  const result = snapshot(n);
  for (const [o, m] of original) {
    o.material.dispose();
    o.material = m;
  }
  renderer.toneMapping = tone;
  return result;
}
function release(objects) {
  const textures = new Set();
  for (const o of objects) {
    for (const v of Object.values(o.material)) if (v?.isTexture) textures.add(v);
    o.geometry.dispose();
    o.material.dispose();
  }
  for (const t of textures) {
    t.dispose();
    t.image?.close?.();
  }
}
async function model(file, v) {
  const manager = new T.LoadingManager();
  manager.setURLModifier((s) => {
    if (!s.startsWith('blob:')) throw Error('Non-embedded GLB resource');
    return s;
  });
  const buffer = await file.arrayBuffer();
  // Share the editor's limits on scene complexity and supported formats.
  // Rust embeds object-plan.mjs alongside this stage.
  if (!v.view) describeSource(buffer);
  const glb = await new GLTFLoader(manager).parseAsync(buffer, '');
  const root = glb.scene,
    objects = [],
    targets = new Set();
  scene.add(root);
  root.updateMatrixWorld(true);
  const ids = glb.parser.associations;
  root.traverse((o) => {
    if (!o.isMesh) return;
    objects.push(o);
    let node;
    for (let t = o; t && node == null; t = t.parent) node = ids.get(t)?.nodes;
    if (node === v.node && ids.get(o.material)?.materials === v.slot) targets.add(o);
  });
  if (!targets.size) throw Error('No visible mesh for selected node and material');
  const view = v.view ?? configure(v, targets);
  frame(view);
  const n = v.size;
  renderer.setSize(n, n, false);
  // Temporary control on the same geometry. Mask it *after* swapping so
  // the host can reject a changed footprint. Never serialize this material.
  const originals = new Map();
  if (v.neutral) {
    for (const o of targets) {
      const m = o.material;
      const plain = new T.MeshStandardNodeMaterial({
        color: new T.Color(0.18, 0.18, 0.18),
        roughness: 0.92,
        metalness: 0,
        side: m.side,
      });
      copyCutout(plain, m);
      originals.set(o, m);
      o.material = plain;
    }
  }
  const matte = v.matte ? idMap(objects, targets, n) : undefined;
  scene.environment = env.texture;
  scene.background = background;
  const frames = [];
  for (const rig of rigs.slice(0, v.relight ? 2 : 1)) {
    light.position.fromArray(rig.key);
    light.color.set(rig.keyColor);
    light.intensity = rig.power;
    fill.position.fromArray(rig.fill);
    fill.color.set(rig.fillColor);
    fill.intensity = rig.fillPower;
    scene.environmentIntensity = rig.ambient;
    // r187 analytic lights update per animation frame, not per render().
    // A change of rig must have a frame boundary even in a headless tab.
    await new Promise(requestAnimationFrame);
    frames.push(snapshot(n));
  }
  await renderer.backend.device.queue.onSubmittedWorkDone();
  scene.remove(root);
  for (const [o, m] of originals) {
    o.material.dispose();
    o.material = m;
  }
  release(objects);
  if (deviceError) throw Error(deviceError);
  return { frames, matte, view, targets: targets.size, animations: glb.animations.length };
}
window.stage = async (args) => {
  const input = document.querySelector('input'),
    files = Array.from(input.files);
  input.value = '';
  return args.kind === 'photo' ? reference(files, args) : model(files[0], args);
};
