// Preflight before decoding. Keep all input references local to the GLB.
export function describeSource(buffer) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 28 || buffer.byteLength > 32 * 1024 ** 2)
    throw Error('Choose a local GLB under 32 MiB');
  const data = new DataView(buffer);
  const u32 = (off) => data.getUint32(off, true);
  if (
    u32(0) !== 0x46546c67 ||
    u32(4) !== 2 ||
    u32(8) !== buffer.byteLength ||
    u32(16) !== 0x4e4f534a ||
    u32(12) > 4 * 1024 ** 2 ||
    u32(12) + 28 > buffer.byteLength
  )
    throw Error('Expected a GLB 2.0 with a header up to 4 MiB');
  const root = JSON.parse(
    new TextDecoder('utf-8', { fatal: true }).decode(new Uint8Array(buffer, 20, u32(12))),
  );
  if (
    !Array.isArray(root.scenes) ||
    root.scenes.length !== 1 ||
    root.buffers?.length !== 1 ||
    root.buffers[0].uri != null ||
    root.images?.some((i) => i.uri != null || !Number.isInteger(i.bufferView))
  )
    throw Error('Use a single scene with embedded resources only');
  if (root.images?.some((i) => !['image/png', 'image/jpeg', 'image/webp'].includes(i.mimeType)))
    throw Error('Use PNG, JPEG or WebP images');
  if (
    root.extensionsUsed?.some((e) =>
      [
        'EXT_meshopt_compression',
        'KHR_meshopt_compression',
        'KHR_draco_mesh_compression',
        'EXT_mesh_gpu_instancing',
        'KHR_texture_basisu',
      ].includes(e),
    )
  )
    throw Error('Use an uncompressed, expanded GLB before web optimization.');
  if (!Array.isArray(root.materials) || !root.materials.length || root.materials.length > 128)
    throw Error('Use one to 128 named materials');
  if (
    (root.nodes?.length || 0) > 10000 ||
    (root.accessors?.length || 0) > 64000 ||
    (root.images?.length || 0) > 256
  )
    throw Error('Use a smaller assembly for browser editing');
  let corners = 0;
  for (const mesh of root.meshes || [])
    for (const p of mesh.primitives) {
      const n = root.accessors[p.indices ?? p.attributes.POSITION]?.count;
      if (!Number.isSafeInteger(n) || n < 0 || n > 3_000_000) throw Error('Invalid primitive count');
      corners += n;
    }
  if (corners > 3_000_000) throw Error('Use at most one million source triangles');
  const nodeLabels = (root.nodes || []).map((n, i) =>
    typeof n.name === 'string' && n.name.trim() ? n.name.slice(0, 96) : 'Node ' + i,
  );
  const partsAllowed = !root.extensionsUsed?.some((name) =>
    ['KHR_materials_variants', 'KHR_animation_pointer'].includes(name),
  );
  return root.materials.map((m, i) => {
    const name = typeof m.name === 'string' ? m.name : '';
    let reason;
    if (!name.trim()) reason = 'unnamed';
    else if (m.extensions?.KHR_materials_unlit || m.extensions?.KHR_materials_pbrSpecularGlossiness)
      reason = 'requires PBR';
    else if (!root.meshes?.some((mesh) => mesh.primitives.some((p) => p.material === i))) reason = 'unused';
    else if (root.materials.some((b, j) => i !== j && b.name === name)) reason = 'duplicate name';
    return { name, reason, nodeLabels, partsAllowed, alpha: (m.alphaMode || 'OPAQUE') !== 'OPAQUE' };
  });
}

// Slot names remain selectable for the complete assembly. A picked part is
// addressed by its scene node, including when multiple nodes share a mesh.
// Labels are deliberately outside the saved contract. Only the source hash,
// original material, numerical node ID and collision-free key are persisted.
export function indexParts(materials, info) {
  const result = [],
    used = new Set(info.map((v) => v.name));
  for (const m of materials) {
    const { nodeLabels, partsAllowed, ...original } = info[m.index];
    const row = { ...m, ...original };
    result.push(row);
    const repeated = row.reason === 'duplicate name';
    if ((!repeated && row.reason) || !partsAllowed || !m.nodes?.length || (!repeated && m.nodes.length < 2))
      continue;
    row.count = m.nodes.length;
    for (const node of m.nodes) {
      const label = nodeLabels[node] || 'Node ' + node;
      let alias = row.name.slice(0, 150) + (repeated ? ' [' + m.index + ']' : '') + ' / #' + node;
      while (used.has(alias)) alias += '_';
      used.add(alias);
      result.push({
        ...row,
        reason: undefined,
        name: alias,
        part: { source: row.name, node, ...(repeated ? { slot: m.index } : {}) },
        label,
      });
    }
  }
  return result;
}
export function setupVersion(bindings) {
  return bindings.some((b) => b?.part || b?.wrap) ? 2 : 1;
}
function exact(o, keys) {
  if (
    !o ||
    typeof o !== 'object' ||
    Array.isArray(o) ||
    Object.keys(o).length !== keys.length ||
    keys.some((k) => !Object.hasOwn(o, k))
  )
    throw Error('Unexpected setup fields');
}
export function validateSetup(plan, sha, inputs, validate) {
  exact(plan, ['format', 'version', 'input_sha256', 'resolution', 'samples', 'bindings']);
  if (plan.format !== 'bluedraft.material-setup' || ![1, 2].includes(plan.version))
    throw Error('Use a material setup v1 or v2 file');
  if (plan.input_sha256 !== sha) throw Error('This setup belongs to a different source GLB.');
  if (![128, 256, 512, 1024].includes(plan.resolution) || ![1, 4, 16].includes(plan.samples))
    throw Error('Unsupported model export settings');
  if (!Array.isArray(plan.bindings) || !plan.bindings.length || plan.bindings.length > 8)
    throw Error('Select 1 to 8 materials');
  if (plan.version !== setupVersion(plan.bindings))
    throw Error('Use v2 for isolated or wrapped surfaces and v1 for ordinary finishes');
  const names = new Set();
  for (const b of plan.bindings) {
    exact(b, [
      'material',
      'panels',
      'detail_only',
      'normal_scale',
      'recipe',
      ...(b?.part ? ['part'] : []),
      ...(b?.wrap === true ? ['wrap'] : []),
    ]);
    const row = inputs.find((k) => k.name === b.material);
    if (!row || row.reason || names.has(b.material)) throw Error('Unknown or ambiguous material');
    if (b.part || row.part) {
      exact(b.part, ['node', 'source', ...(row.part?.slot != null ? ['slot'] : [])]);
      if (
        !row.part ||
        b.part.node !== row.part.node ||
        b.part.source !== row.part.source ||
        b.part.slot !== row.part.slot
      )
        throw Error('Part does not match this source');
    }
    names.add(b.material);
    if ((b.wrap && !b.panels) || typeof b.panels !== 'boolean' || (!row.part && !row.auto && !b.panels))
      throw Error('This surface needs new physical panels');
    if (typeof b.detail_only !== 'boolean' || (row.alpha && !b.detail_only))
      throw Error('Keep the original colour on alpha surfaces');
    if (!Number.isFinite(b.normal_scale) || b.normal_scale < 0 || b.normal_scale > 8)
      throw Error('Invalid normal strength');
    if (b.recipe?.math !== 'portable-v1') throw Error('Import portable-v1 recipes only');
    validate(b.recipe);
  }
  return plan;
}
