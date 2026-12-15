// Functions used here are passed by the single-file builder. Instantiate a
// fresh worker for expensive bakes so cancellation releases its WASM memory.
export function serveWorker() {
  let wasm = null;
  self.onmessage = async ({ data: req }) => {
    const { id, op, recipe, samples, only } = req;
    const time = performance.now();
    try {
      if (op === 'init') {
        wasm = await materialEngine(req.kernel);
        self.postMessage({ id, op });
        return;
      }
      if (op === 'model') {
        const result = wasm.model(req.glb, req.request);
        self.postMessage(
          { id, op, ...result, ms: performance.now() - time },
          result.glb ? [result.glb.buffer] : [],
        );
        return;
      }
      wasm.check(recipe, { samples, only });
      if (op === 'check') {
        self.postMessage({ id, op });
        return;
      }
      if (op === 'bundle') {
        const r = wasm.bundle(recipe, { samples, only });
        const zip = archiveBundle(r.maps);
        self.postMessage({ op, id, zip, count: Object.keys(r.maps).length, ms: performance.now() - time });
      } else if (op === 'preview') {
        const p = wasm.preview({ ...recipe, resolution: req.size }, { samples, only });
        self.postMessage({ op, id, ms: performance.now() - time, p }, [p.maps['albedo.png'].buffer]);
      } else throw Error('Unknown task');
    } catch (e) {
      self.postMessage({ id, op, error: String(e.message || e).slice(0, 300) });
    }
  };
}
