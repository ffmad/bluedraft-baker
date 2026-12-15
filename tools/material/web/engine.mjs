// Import in a worker. There are no network calls, FS access, glue libraries or
// module globals shared by renderers. Byte arrays survive subsequent renders.
export async function materialEngine(bytes) {
  const module = bytes instanceof WebAssembly.Module ? bytes : await WebAssembly.compile(bytes);
  if (WebAssembly.Module.imports(module).length) throw Error('Use the self-contained material kernel');
  const { exports: k } = await WebAssembly.instantiate(module);
  const encode = new TextEncoder(),
    decode = new TextDecoder('utf-8', { fatal: true });
  function run(mode, recipe, { samples = 1, only = null } = {}) {
    const input = encode.encode(
      JSON.stringify({ recipe: { math: 'portable-v1', ...recipe }, samples, only, mode }),
    );
    if (input.length > 1048576) throw Error('Input exceeds one MiB');
    const ptr = k.prepare(input.length);
    if (!ptr) throw Error('Input buffer unavailable');
    new Uint8Array(k.memory.buffer, ptr, input.length).set(input);
    const start = k.evaluate_request(),
      len = k.result_len();
    const view = new DataView(k.memory.buffer, start, len);
    const n = view.getUint32(len - 4, true),
      end = len - 4 - n;
    if (end < 0) throw Error('Invalid result trailer');
    const result = JSON.parse(decode.decode(new Uint8Array(view.buffer, start + end, n)));
    if (result.error) throw Error(result.error);
    if (mode === 'check') return result.valid === true;
    const maps = Object.create(null);
    const data = new Uint8Array(view.buffer, start, end).slice();
    for (const { path, offset, size } of result.files) {
      if (size <= 0 || offset < 0 || offset + size > end || Object.hasOwn(maps, path))
        throw Error('Invalid map span');
      maps[path] = data.subarray(offset, offset + size);
    }
    return { resolution: result.size, range: result.height_range_mm, maps };
  }
  function model(buffer, request) {
    if (!k.prepare_model || !k.evaluate_model) throw Error('Build the optional model kernel first');
    const bytes = buffer instanceof ArrayBuffer ? new Uint8Array(buffer) : buffer;
    if (!(bytes instanceof Uint8Array) || !bytes.length || bytes.length > 32 * 1024 ** 2)
      throw Error('Choose a self-contained GLB up to 32 MiB');
    const desc = encode.encode(JSON.stringify(request));
    if (desc.length > 2 * 1024 ** 2) throw Error('Model request exceeds two MiB');
    const total = 4 + desc.length + bytes.length;
    const ptr = k.prepare_model(total);
    if (!ptr) throw Error('Model input unavailable');
    const view = new Uint8Array(k.memory.buffer, ptr, total);
    new DataView(view.buffer, view.byteOffset, 4).setUint32(0, desc.length, true);
    view.set(desc, 4);
    view.set(bytes, 4 + desc.length);
    const pos = k.evaluate_model(),
      len = k.result_len(),
      data = new DataView(k.memory.buffer, pos, len);
    const n = data.getUint32(len - 4, true),
      end = len - 4 - n;
    if (end < 0) throw Error('Invalid model response');
    const report = JSON.parse(decode.decode(new Uint8Array(data.buffer, pos + end, n)));
    if (report.error) throw Error(report.error);
    if (end !== (report.output_bytes || 0)) throw Error('Mismatched model length');
    return { report, glb: end ? new Uint8Array(data.buffer, pos, end).slice() : null };
  }
  return Object.freeze({
    model,
    check: (r, s) => run('check', r, s),
    preview: (r, s) => run('preview', r, s),
    bundle: (r, s) => run('bundle', r, s),
  });
}
