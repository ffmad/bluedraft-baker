// Optional isolated viewport. Uses the r187 universal renderer with the
// actual backend reported by the instance, including WebGL2 fallback.
import * as T from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

function disposeTree(root) {
  if (!root) return;
  const things = new Set();
  root.traverse((o) => {
    if (o.skeleton) things.add(o.skeleton);
    if (o.geometry) things.add(o.geometry);
    if (o.material)
      for (const m of Array.isArray(o.material) ? o.material : [o.material]) {
        if (things.has(m)) continue;
        for (const v of Object.values(m)) if (v?.isTexture) things.add(v);
        things.add(m);
      }
  });
  for (const o of things) {
    o.dispose();
    if (o.isTexture) o.image?.close?.();
  }
}
function parsedModel(g) {
  const meshes = [];
  const byName = new Map();
  const nodeIds = new WeakMap(),
    slotIds = new WeakMap();
  g.scene.traverse((o) => {
    if (!o.isMesh) return;
    o.castShadow = true;
    o.receiveShadow = true;
    meshes.push(o);
    slotIds.set(o, g.parser.associations.get(o.material)?.materials);
    // Multi-primitive meshes arrive as a group with one mesh child per draw.
    // Use the nearest associated glTF node, never a sanitized display name.
    for (let at = o; at; at = at.parent) {
      const id = g.parser.associations.get(at)?.nodes;
      if (Number.isInteger(id)) {
        nodeIds.set(o, id);
        break;
      }
    }
    const name = o.material?.name;
    if (!byName.has(name)) byName.set(name, []);
    byName.get(name).push(o);
  });
  const mixer = new T.AnimationMixer(g.scene);
  const actions = g.animations.map((c) => mixer.clipAction(c).setLoop(T.LoopOnce, 1));
  let last = -1;
  return {
    scene: g.scene,
    meshes,
    byName,
    nodeIds,
    slotIds,
    clips: g.animations,
    pose: (index, t) => {
      const act = actions[index];
      if (last !== index) {
        mixer.stopAllAction();
        last = index;
      }
      if (!act) return;
      act.reset();
      act.clampWhenFinished = true;
      act.play();
      mixer.setTime(t);
    },
    dispose: () => {
      mixer.stopAllAction();
      mixer.uncacheRoot(g.scene);
      disposeTree(g.scene);
    },
  };
}
async function load(buffer) {
  const manager = new T.LoadingManager();
  manager.setURLModifier((url) => {
    if (!url.startsWith('blob:')) throw Error('Only embedded GLB resources are supported');
    return url;
  });
  const g = await new GLTFLoader(manager).parseAsync(buffer, '');
  return parsedModel(g);
}
function rgba(rgb) {
  const out = new Uint8Array((rgb.length / 3) * 4);
  for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) {
    out[j] = rgb[i];
    out[j + 1] = rgb[i + 1];
    out[j + 2] = rgb[i + 2];
    out[j + 3] = 255;
  }
  return out;
}
function channel(view, original, bytes, n, textureKey) {
  // Keep the exact transform or physical panel UV channel from Rust.
  if (!view[textureKey] || view[textureKey].image.width !== n) {
    view[textureKey]?.dispose();
    const map = new T.DataTexture(rgba(bytes), n, n, T.RGBAFormat, T.UnsignedByteType);
    map.flipY = false;
    map.generateMipmaps = true;
    map.minFilter = T.LinearMipmapLinearFilter;
    map.magFilter = T.LinearFilter;
    map.anisotropy = 4;
    map.wrapS = map.wrapT = T.RepeatWrapping;
    map.channel = original.channel;
    map.repeat.copy(original.repeat);
    map.offset.copy(original.offset);
    map.center.copy(original.center);
    map.rotation = original.rotation;
    if (textureKey === 'map') map.colorSpace = T.SRGBColorSpace;
    view[textureKey] = map;
  } else {
    view[textureKey].image.data = rgba(bytes);
  }
  view[textureKey].needsUpdate = true;
  return view[textureKey];
}

export async function createStage(host, onPick, reportTime, onFailure) {
  const forceWebGL = new URLSearchParams(location.search).get('backend') === 'webgl';
  const renderer = new T.WebGPURenderer({ antialias: true, alpha: false, forceWebGL });
  await renderer.init();
  const backend = renderer.backend?.isWebGPUBackend
    ? 'WebGPU'
    : renderer.backend?.isWebGLBackend
      ? 'WebGL2'
      : 'Other';
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.7));
  renderer.outputColorSpace = T.SRGBColorSpace;
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.74;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  const element = renderer.domElement;
  host.append(element);
  element.tabIndex = 0;
  element.setAttribute('aria-label', 'Orbit, zoom and pick an editable material');
  const world = new T.Scene(),
    room = new RoomEnvironment();
  const pm = new T.PMREMGenerator(renderer);
  const env = pm.fromScene(room, 0.035);
  room.dispose();
  pm.dispose();
  world.environment = env.texture;
  world.environmentIntensity = 0.46;
  world.background = new T.Color(0xc9c7c1);
  const camera = new T.PerspectiveCamera(33, 1, 0.001, 100);
  const controls = new OrbitControls(camera, element);
  controls.enableDamping = true;
  controls.dampingFactor = 0.16;
  controls.screenSpacePanning = true;
  controls.zoomToCursor = true;
  const key = new T.DirectionalLight(0xffe9d3, 2.46);
  key.castShadow = true;
  key.shadow.mapSize.set(1536, 1536);
  const fill = new T.DirectionalLight(0xd6e5ff, 0.55);
  const floor = new T.Mesh(
    new T.PlaneGeometry(1, 1),
    new T.MeshStandardMaterial({ color: 0xaca69e, roughness: 0.87 }),
  );
  floor.receiveShadow = true;
  floor.rotation.x = -Math.PI / 2;
  world.add(key, key.target, fill, fill.target, floor);
  let source,
    model,
    visible,
    original = false,
    cut = null,
    clip = -1,
    playing = false,
    at = 0,
    previous = 0,
    raf,
    dirty = true,
    ended = false;
  let tracking;
  let other,
    otherViews = new Map(),
    editLeft = false;
  let solo = null;
  // Layers leave the node graph in place, so nested transforms and animation
  // clips still execute when a parent surface is hidden in the inspection view.
  const masks = new WeakMap();
  function isolate(subject) {
    if (!subject) return;
    const keep = solo ? new Set(selection(subject, solo.name, solo.part)) : null;
    for (const m of subject.meshes) {
      if (!masks.has(m)) masks.set(m, m.layers.mask);
      m.layers.mask = keep && !keep.has(m) ? 0 : masks.get(m);
    }
  }
  function inspectOnly(name, part, refit = true) {
    solo = name ? { name, part } : null;
    isolate(source);
    isolate(model);
    isolate(other);
    if (solo && refit) frame(name, part);
    redraw();
  }
  let bound = new T.Box3(),
    size = 1,
    views = new Map();
  const redraw = () => {
    dirty = true;
    if (!raf && !ended && host.clientWidth) raf = requestAnimationFrame(paint);
  };
  const updateSize = () => {
    if (!host.clientWidth || !host.clientHeight) return;
    const { clientWidth: w, clientHeight: h } = host;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    redraw();
  };
  new ResizeObserver(updateSize).observe(host);
  // A quiet OrbitControls instance retains sub-threshold inertia. A redraw
  // requested by the divider or the animation must never advance that orbit.
  let orbiting = false;
  controls.addEventListener('change', () => {
    orbiting = true;
    redraw();
  });
  function stopInertia() {
    controls.enableDamping = false;
    controls.update();
    controls.enableDamping = true;
    orbiting = false;
  }
  function show(next) {
    if (visible === next) return;
    if (visible) world.remove(visible.scene);
    if (next) world.add(next.scene);
    visible = next;
  }
  const savedScissor = new T.Vector4();
  function drawSplit(left, right) {
    // Share time, camera and full-image projection. Restrict the final colour
    // transform as well as the scene pass. Leave the renderer clean for orbit,
    // picking and the next single-view frame, even when a draw fails.
    const test = renderer.getScissorTest();
    renderer.getScissor(savedScissor);
    const ratio = renderer.getPixelRatio();
    const w = element.width,
      h = element.height;
    const edge = Math.max(1, Math.min(w - 1, Math.round(w * cut)));
    // Three floors the physical scissor bounds after scaling by pixel ratio.
    const px = (v) => (v + 0.001) / ratio;
    try {
      renderer.setScissorTest(true);
      show(left);
      renderer.setScissor(0, 0, px(edge), px(h));
      renderer.render(world, camera);
      show(right);
      renderer.setScissor(px(edge), 0, px(w - edge), px(h));
      renderer.render(world, camera);
    } finally {
      renderer.setScissor(savedScissor);
      renderer.setScissorTest(test);
      // Ray picks must always refer to the editable assignment, even on A.
      show(model);
    }
  }
  function paint(t) {
    raf = null;
    if (ended || !source || !host.clientWidth) return;
    try {
      if (playing) {
        const duration = source.clips[clip].duration;
        if (previous && t >= previous) at = (at + Math.min((t - previous) * 0.001, 0.15)) % duration;
        previous = t;
        reportTime(at, duration);
      }
      const target = original || !model ? source : model;
      show(target);
      if (dirty || playing) {
        target.pose(clip, at);
        follow(target);
        dirty = false;
        if (orbiting) {
          orbiting = false;
          controls.update();
        }
        const nr = Math.max(size * 0.000005, camera.position.distanceTo(controls.target) * 0.012);
        if (Math.abs(nr - camera.near) > nr * 0.01) {
          camera.near = nr;
          camera.updateProjectionMatrix();
        }
        if (cut !== null && model && !original && element.width > 1) {
          const peer = other ?? source;
          peer.pose(clip, at);
          if (other && editLeft) drawSplit(model, peer);
          else drawSplit(peer, model);
        } else renderer.render(world, camera);
      }
      if (playing) redraw();
    } catch (error) {
      playing = false;
      onFailure(error);
    }
  }

  function selection(subject, name, part) {
    if (!name) return subject.meshes;
    if (part)
      return subject.meshes.filter(
        (o) =>
          subject.nodeIds.get(o) === part.node &&
          (o.material.name === name ||
            (o.material.name === part.source &&
              (part.slot == null || part.slot === subject.slotIds.get(o)))),
      );
    return subject.byName.get(name) || [];
  }
  function bounds(subject, name, part) {
    const items = selection(subject, name, part);
    const box = new T.Box3();
    subject.scene.updateMatrixWorld(true);
    for (const m of items || []) {
      if (!m.geometry.boundingBox) m.geometry.computeBoundingBox();
      box.union(m.geometry.boundingBox.clone().applyMatrix4(m.matrixWorld));
    }
    return box;
  }
  function follow(target) {
    if (!tracking) return;
    const b = bounds(target, tracking.name, tracking.part);
    if (b.isEmpty()) {
      tracking = undefined;
      return;
    }
    const next = b.getCenter(new T.Vector3());
    const delta = next.clone().sub(tracking.center);
    controls.target.add(delta);
    camera.position.add(delta);
    tracking.center = next;
  }
  function frame(name, part) {
    const subject = original || !model ? source : model;
    if (!subject) return;
    const box = bounds(subject, name, part);
    if (box.isEmpty()) return;
    stopInertia();
    const center = box.getCenter(new T.Vector3());
    const items = selection(subject, name, part);
    const direction = name
      ? camera.position.clone().sub(controls.target).normalize()
      : new T.Vector3(1.08, 1.07, 1.49).normalize();
    // Fit projected vertices, including the near edge of deep objects.
    // A single bounding sphere leaves a thin surface tiny on wide screens.
    const right = new T.Vector3().crossVectors(camera.up, direction).normalize();
    const up = new T.Vector3().crossVectors(direction, right);
    const halfWidth = Math.tan((camera.fov * Math.PI) / 360) * camera.aspect;
    const halfHeight = halfWidth / camera.aspect;
    let d = 0;
    const p = new T.Vector3();
    for (const mesh of items) {
      const a = mesh.geometry.getAttribute('position');
      if (!a) continue;
      for (let j = 0; j < a.count; j++) {
        p.fromBufferAttribute(a, j).applyMatrix4(mesh.matrixWorld).sub(center);
        d = Math.max(
          d,
          p.dot(direction) +
            Math.max(
              Math.abs(p.dot(right)) / (halfWidth * 0.9),
              Math.abs(p.dot(up)) /
                (halfHeight * (host.offsetTop > 1 ? 0.91 : camera.aspect < 1.4 ? 0.7 : 0.81)),
            ),
        );
      }
    }
    const distance = Math.max(size * 0.0005, d);
    controls.target.copy(center);
    camera.position.copy(center).addScaledVector(direction, distance);
    tracking = name ? { center: center.clone(), name, part } : undefined;
    camera.near = distance * 0.012;
    camera.far = Math.max(size * 30, distance * 3);
    camera.updateProjectionMatrix();
    camera.lookAt(center);
    controls.update();
    redraw();
  }
  function reset(model) {
    bound.setFromObject(model.scene);
    if (bound.isEmpty()) throw Error('No displayable geometry in this scene');
    size = bound.getSize(new T.Vector3()).length();
    if (!Number.isFinite(size) || size <= 1e-7) throw Error('Invalid model bounds');
    const centre = bound.getCenter(new T.Vector3());
    floor.position.copy(centre);
    floor.position.y = bound.min.y - size * 0.00018;
    floor.scale.setScalar(size * 140);
    key.target.position.copy(centre);
    key.position.copy(centre).addScaledVector(new T.Vector3(-0.63, 1.3, 0.74), size);
    fill.target.position.copy(centre);
    fill.position.copy(centre).addScaledVector(new T.Vector3(1, 0.3, -1.65), size);
    const s = size * 0.87;
    Object.assign(key.shadow.camera, {
      left: -s,
      right: s,
      top: s,
      bottom: -s,
      near: size * 0.1,
      far: size * 3,
    });
    key.shadow.camera.updateProjectionMatrix();
    key.shadow.normalBias = size * 0.00024;
    key.shadow.bias = -0.00014;
    controls.maxDistance = size * 20;
    controls.minDistance = size * 0.0005;
    updateSize();
    frame(null);
  }
  const pickRay = new T.Raycaster(),
    pointer = new T.Vector2();
  let down;
  element.addEventListener('pointerdown', (event) => {
    if (!event.isPrimary || event.button !== 0) {
      down = null;
      return;
    }
    down = [event.pointerId, event.clientX, event.clientY];
  });
  element.addEventListener('pointerup', (event) => {
    if (
      !down ||
      down[0] !== event.pointerId ||
      Math.hypot(down[1] - event.clientX, down[2] - event.clientY) > 4 ||
      !visible
    )
      return;
    down = null;
    const rect = element.getBoundingClientRect();
    pointer.set(
      ((event.clientX - rect.left) * 2) / rect.width - 1,
      1 - ((event.clientY - rect.top) * 2) / rect.height,
    );
    pickRay.setFromCamera(pointer, camera);
    const o = pickRay.intersectObjects(visible.meshes, false)[0]?.object;
    if (o?.material?.name) onPick(o.material.name, visible.nodeIds.get(o), visible.slotIds.get(o));
  });
  function disposeVariant(subject, cache) {
    for (const p of cache.values())
      for (const v of [p.map, p.normalMap, p.orm]) {
        if (v) {
          v.dispose();
          v.image?.close?.();
        }
      }
    subject?.dispose();
    cache.clear();
  }
  function clearOther() {
    disposeVariant(other, otherViews);
    other = null;
    editLeft = false;
    redraw();
  }
  function clearVariant() {
    show(source);
    disposeVariant(model, views);
    model = null;
    views = new Map();
  }
  return {
    backend,
    frame,
    inspectOnly,
    redraw,
    updateSize,
    clearVariant,
    clearOther,
    async secondLook(buffer, isLeft, valid) {
      const next = await load(buffer);
      if (!valid()) {
        next.dispose();
        return false;
      }
      clearOther();
      other = next;
      editLeft = isLeft;
      isolate(other);
      other.pose(clip, at);
      redraw();
      return true;
    },
    swapLooks() {
      if (!other || !model) throw Error('Choose two ready looks first.');
      [model, other] = [other, model];
      [views, otherViews] = [otherViews, views];
      editLeft = !editLeft;
      model.pose(clip, at);
      show(model);
      redraw();
    },
    snapshot(active) {
      return {
        eye: camera.position.toArray(),
        target: controls.target.toArray(),
        aspect: camera.aspect,
        track: !!tracking && tracking.name === active,
        solo: !!solo && solo.name === active,
        clip,
        seconds: clip < 0 ? 0 : at,
      };
    },
    restore(view, name, part) {
      // Never run an animation on open. Preserve the paused pose and the subject
      // underneath an orbit. Broaden the view when moved to a narrower screen.
      playing = false;
      stopInertia();
      clip = view.clip;
      at = view.seconds;
      source.pose(clip, at);
      const center = new T.Vector3().fromArray(view.target);
      const delta = new T.Vector3().fromArray(view.eye).sub(center);
      const distance = delta.length() * Math.max(1, view.aspect / camera.aspect);
      controls.target.copy(center);
      camera.position
        .copy(center)
        .addScaledVector(delta.normalize(), Math.min(controls.maxDistance, distance));
      camera.far = Math.max(size * 30, Math.min(controls.maxDistance, distance) * 3);
      camera.updateProjectionMatrix();
      camera.lookAt(center);
      controls.update();
      tracking = undefined;
      if (view.track) {
        const b = bounds(source, name, part);
        if (!b.isEmpty()) tracking = { name, part, center: b.getCenter(new T.Vector3()) };
      }
      redraw();
    },
    async attach(buffer, valid, checkClips) {
      const next = await load(buffer);
      if (!valid()) {
        next.dispose();
        return null;
      }
      try {
        checkClips?.(next.clips);
      } catch (e) {
        next.dispose();
        throw e;
      }
      clearVariant();
      clearOther();
      show(next);
      source?.dispose();
      solo = null;
      source = next;
      clip = -1;
      at = previous = 0;
      original = false;
      playing = false;
      reset(source);
      return source.clips.map((c) => ({ name: c.name, duration: c.duration }));
    },
    async variant(buffer, valid) {
      const next = await load(buffer);
      if (!valid()) {
        next.dispose();
        return false;
      }
      clearVariant();
      model = next;
      isolate(model);
      model.pose(clip, at);
      redraw();
      return true;
    },
    updateMaterial(binding, picture) {
      const targets = model?.byName.get(binding.material);
      if (!targets?.length) throw Error('No loaded mesh matches ' + binding.material);
      const unique = new Set(targets.map((x) => x.material));
      for (const mat of unique) {
        let packet = views.get(mat);
        if (!packet) {
          packet = {
            textures: {},
            normalMap: mat.normalMap,
            orm: mat.roughnessMap,
            map: binding.detail_only ? null : mat.map,
            sign: mat.normalScale.y < 0 || Object.is(mat.normalScale.y, -0) ? -1 : 1,
          };
          views.set(mat, packet);
        }
        if (!packet.normalMap || !packet.orm || (!binding.detail_only && !packet.map))
          throw Error('Missing fitted texture');
        const s = packet.textures,
          n = picture.n;
        mat.normalMap = channel(s, packet.normalMap, picture.normal, n, 'normalMap');
        mat.normalScale.set(binding.normal_scale, packet.sign * binding.normal_scale);
        mat.roughnessMap = mat.metalnessMap = channel(s, packet.orm, picture.orm, n, 'orm');
        if (!binding.detail_only) mat.map = channel(s, packet.map, picture.albedo, n, 'map');
        mat.needsUpdate = true;
      }
      redraw();
    },
    split(fraction) {
      cut = fraction;
      redraw();
    },
    useOriginal(value) {
      original = value;
      redraw();
    },
    play(next, time, isPlaying) {
      clip = next;
      at = time;
      previous = 0;
      playing = isPlaying && next >= 0;
      redraw();
    },
  };
}
