// Store already-compressed PNGs without a second DEFLATE pass. Only accept
// known ASCII bundle names. No filesystem, ZIP64, comments or host metadata.
export function archiveBundle(maps) {
  const crcTable = Uint32Array.from({ length: 256 }, (_, v) => {
    for (let k = 0; k < 8; k++) v = (v >>> 1) ^ (v & 1 ? 0xedb88320 : 0);
    return v;
  });
  const crc32 = (data) => {
    let c = 0xffffffff;
    for (let i = 0; i < data.length; i++) c = crcTable[(c ^ data[i]) & 255] ^ (c >>> 8);
    return ~c >>> 0;
  };
  const keys = Object.keys(maps);
  if (
    keys.length > 39 ||
    ![
      'recipe.json',
      'manifest.json',
      'normal.png',
      'albedo.png',
      'roughness.png',
      'orm.png',
      'height.png',
    ].every((k) => Object.hasOwn(maps, k))
  )
    throw Error('Incomplete material');
  let position = 0;
  const entries = [],
    enc = new TextEncoder(),
    directories = [];
  for (const name of keys) {
    if (
      !/^(?:manifest\.json|recipe\.json|(?:albedo|normal|roughness|height|orm)\.png|masks\/[a-z][a-z0-9_-]{0,63}\.png)$/.test(
        name,
      )
    )
      throw Error('Unexpected bundle filename');
    const path = enc.encode(name),
      data = maps[name];
    if (!(data instanceof Uint8Array) || !data.length || data.length > 1 << 26)
      throw Error('Bad material bytes');
    const header = new Uint8Array(30 + path.length),
      h = new DataView(header.buffer);
    const u16 = (i, n) => h.setUint16(i, n, true),
      u32 = (i, n) => h.setUint32(i, n, true);
    u32(0, 0x04034b50);
    u16(4, 20);
    u16(12, 33);
    u32(14, crc32(data));
    u32(18, data.length);
    u32(22, data.length);
    u16(26, path.length);
    header.set(path, 30);
    const central = new Uint8Array(46 + path.length),
      v = new DataView(central.buffer);
    v.setUint32(0, 0x02014b50, true);
    v.setUint16(4, 20, true);
    central.set(header.subarray(4, 30), 6);
    v.setUint32(42, position, true);
    central.set(path, 46);
    entries.push(header, data);
    directories.push(central);
    position += header.length + data.length;
    if (position > 65 << 20) throw Error('Archive exceeds browser limit');
  }
  const tail = new Uint8Array(22),
    end = new DataView(tail.buffer);
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, keys.length, true);
  end.setUint16(10, keys.length, true);
  end.setUint32(
    12,
    directories.reduce((n, d) => n + d.length, 0),
    true,
  );
  end.setUint32(16, position, true);
  return new Blob([...entries, ...directories, tail], { type: 'application/zip' });
}
