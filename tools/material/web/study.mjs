// One data-only material study. No ZIP paths, executable sections or model rewrites.
// [8-byte magic][u32le metadata size][SHA-256 metadata][UTF-8 JSON][verbatim GLB]
const magic = new TextEncoder().encode('BDMAT1\r\n');
const maxDoc = 2 * 1024 ** 2;
const maxModel = 32 * 1024 ** 2;
const head = 44;
export const maxStudy = head + maxDoc + maxModel;

const digest = async (a) => {
  if (!globalThis.crypto?.subtle)
    throw Error('Open Material Lab locally or over HTTPS to check study hashes.');
  return new Uint8Array(await crypto.subtle.digest('SHA-256', a));
};
const equal = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
const hex = (a) => Array.from(a, (x) => x.toString(16).padStart(2, '0')).join('');
const exact = (o, fields) =>
  o &&
  typeof o === 'object' &&
  !Array.isArray(o) &&
  Object.keys(o).length === fields.length &&
  fields.every((key) => Object.hasOwn(o, key));
const point = (a) =>
  Array.isArray(a) && a.length === 3 && a.every((n) => Number.isFinite(n) && Math.abs(n) < 1e8);
function validateView(v, plan) {
  if (v === null) return;
  if (
    !exact(v, ['active', 'eye', 'target', 'aspect', 'solo', 'track', 'clip', 'seconds', 'preview']) ||
    !point(v.target) ||
    !point(v.eye) ||
    Math.hypot(...v.eye.map((x, i) => x - v.target[i])) < 1e-8 ||
    !Number.isFinite(v.aspect) ||
    v.aspect < 0.05 ||
    v.aspect > 20 ||
    ![160, 320, 512].includes(v.preview) ||
    !plan?.bindings?.some?.((b) => b?.material === v.active) ||
    typeof v.track !== 'boolean' ||
    typeof v.solo !== 'boolean' ||
    !Number.isSafeInteger(v.clip) ||
    v.clip < -1 ||
    !Number.isFinite(v.seconds) ||
    v.seconds < 0 ||
    (v.clip < 0 && v.seconds !== 0)
  )
    throw Error('Invalid study camera or selection.');
}
export function checkMotion(view, clips) {
  if (view && view.clip >= 0) {
    const duration = clips[view.clip]?.duration;
    if (!Number.isFinite(duration) || duration <= 0 || view.seconds > duration + 1e-5)
      throw Error('The study playhead is outside the selected clip.');
  }
}

export function isStudy(source) {
  return source.byteLength >= head && equal(new Uint8Array(source, 0, 8), magic);
}

export async function makeStudy(model, setup, view = null) {
  if (!(model instanceof ArrayBuffer) || !model.byteLength || model.byteLength > maxModel)
    throw Error('Choose a GLB up to 32 MiB.');
  validateView(view, setup);
  if (hex(await digest(model)) !== setup.input_sha256)
    throw Error('Study model differs from the saved setup.');
  const metadata = new TextEncoder().encode(
    JSON.stringify({ format: 'bluedraft.material-study', version: 1, setup, view }),
  );
  if (metadata.byteLength > maxDoc) throw Error('Reduce the setup to under two MiB.');
  const header = new Uint8Array(head);
  header.set(magic);
  new DataView(header.buffer).setUint32(8, metadata.byteLength, true);
  header.set(await digest(metadata), 12);
  return new Blob([header, metadata, model], { type: 'application/octet-stream' });
}
export async function readStudy(buffer) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength > maxStudy || !isStudy(buffer))
    throw Error('Expected a material study v1.');
  const n = new DataView(buffer).getUint32(8, true);
  const size = buffer.byteLength - head - n;
  if (!n || n > maxDoc || size <= 0 || size > maxModel)
    throw Error('Truncated or oversized material study.');
  const metadata = new Uint8Array(buffer, head, n);
  if (!equal(await digest(metadata), new Uint8Array(buffer, 12, 32)))
    throw Error('The study metadata failed its hash check.');
  const doc = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(metadata));
  if (
    !exact(doc, ['format', 'version', 'setup', 'view']) ||
    doc.format !== 'bluedraft.material-study' ||
    doc.version !== 1
  )
    throw Error('Unrecognized material study format.');
  validateView(doc.view, doc.setup);
  const model = buffer.slice(head + n);
  if (hex(await digest(model)) !== doc.setup?.input_sha256)
    throw Error('The original GLB failed its hash check.');
  return { model, setup: doc.setup, view: doc.view };
}
