// Minimal metric triangle for the paired browser and stdio tests.
export function make(
  modify = () => {},
  sections = [
    new Float32Array([0, 0, 0, 0.25, 0, 0, 0, 0.25, 0]),
    new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    new Float32Array([0, 0, 1, 0, 0, 1]),
  ],
) {
  const bin = Buffer.concat(sections.map((a) => Buffer.from(a.buffer)));
  let pos = 0;
  const root = {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, material: 0 }] }],
    materials: [{ name: 'Sample 1' }],
    accessors: sections.map((_, i) => ({
      type: i === 2 ? 'VEC2' : 'VEC3',
      componentType: 5126,
      count: sections[0].length / 3,
      bufferView: i,
      ...(i === 0 ? { min: [0, 0, 0], max: [0.25, 0.25, 0] } : {}),
    })),
    bufferViews: sections.map((bytes) => {
      const block = { byteOffset: pos, byteLength: bytes.byteLength, buffer: 0 };
      pos += block.byteLength;
      return block;
    }),
    buffers: [{ byteLength: bin.length }],
  };
  modify(root);
  const json = Buffer.from(JSON.stringify(root));
  const len = (json.length + 3) & ~3;
  const data = Buffer.alloc(28 + len + bin.length, 32);
  [0x46546c67, 2, data.length, len, 0x4e4f534a].forEach((n, i) => data.writeUInt32LE(n, 4 * i));
  json.copy(data, 20);
  data.writeUInt32LE(bin.length, len + 20);
  data.writeUInt32LE(0x004e4942, len + 24);
  bin.copy(data, len + 28);
  return new Uint8Array(data).buffer;
}

// Repeated inclined walls expose sub-ulp differences in panel directions.
// A single flat triangle never tests chart order or nearly equal bounds.
export function turnedSample(segments = 96) {
  const position = [],
    normal = [],
    uv = [];
  const rings = [
    [0.032, 0],
    [0.042, 0.016],
    [0.049, 0.036],
    [0.053, 0.065],
    [0.055, 0.074],
  ];
  for (let i = 0; i < segments; i++)
    for (let j = 0; j < rings.length - 1; j++) {
      for (const [u, v] of [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 0],
        [0, 1],
        [1, 1],
      ]) {
        const a = (2 * Math.PI * ((i + u) % segments)) / segments;
        const [r, y] = rings[j + v];
        position.push(r * Math.cos(a), y, r * Math.sin(a));
        normal.push(Math.cos(a), 0, Math.sin(a));
        uv.push((i + u) / segments, (j + v) / (rings.length - 1));
      }
    }
  return make(
    (r) => {
      Object.assign(r.accessors[0], { min: [-0.055, 0, -0.055], max: [0.055, 0.074, 0.055] });
    },
    [position, normal, uv].map((a) => new Float32Array(a)),
  );
}
