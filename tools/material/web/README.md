# BlueDraft Material Lab

Open the generated HTML file in a recent browser. All previewing, editing and baking happen on the device. No server, account, external API, GPU, Node or Rust is needed to open the built file. The page uses WebAssembly, JavaScript, a worker and the browser's gzip decoder. It embeds the compiled kernel and ten recipes. It never auto-saves a drawing.

For a versatile first finish try **Oak**. Change the cut and the board count on the shared timber panel. Reverse the direction if the grain runs across the shelf. Keep the physical tile size larger than the show face for a non-repeating top, then use a finer quarter cut on the legs. Save both assignments to the same setup. At low preview resolutions some pores disappear. Zoom into a high-resolution export to judge fine grain.

## Build from this checkout

From `tools/material` use a current Rust toolchain with the `wasm32-unknown-unknown` standard library and Node 24. The editor build needs no npm packages.

```sh
rustup target add wasm32-unknown-unknown
cargo build --manifest-path web/Cargo.toml --release --locked --target wasm32-unknown-unknown
node web/build.mjs out/lab.html
```

Both the builder and the optional browser check require a fresh destination. The page includes the kernel SHA-256 in its JSON data bundle. Use a trusted checkout. Keep the source and Baker's AGPLv3 license with any redistributed build.

## Try it

- Pick a material, or choose **New** and add a layer. For a small woven swatch set **Surface → Tile width** to 12 mm and add **Yarn**. The three linked layers share one loom. **Leaf** and **Pebble** create shared stamps with separate coverage, relief and colour detail. Their spacing is in millimetres.
- Select a layer to edit the way it paints. **Mask** shows coverage including opacity. Small thumbnails are normalized for readability. **Inside** and **Invert** reuse coverage from layers below. Unchecking a layer sets opacity to zero. The Rust validator blocks a reorder or deletion that would break a dependency.
- Try **Weathering** on a layer above a textured substrate. The first weathered layer fixes the underlying height map for all later deposits. Check the thresholds in millimetres. Use **Compare** to slide between the initial and current recipe. Drag the sphere to relight or drag **Depth** to orbit. Height magnification affects the view only.
- Use **Recipe** on the right to edit any recipe field, then apply or discard before switching materials. Use the download button in the top bar to **save the JSON**. Undo and redo are per page and include preset changes. **Open** accepts a local recipe up to 1 MiB. The loader opts native files into portable math in memory. The original disk file is never overwritten.
- **Bake maps** writes the full selected size and sample count in a ZIP with `manifest.json`, `recipe.json` and each map. Preview uses one sample per pixel at the chosen preview size, with a coarse pass first. Actual time depends on the device. Heavy bakes can be cancelled. Browser limits are 1024², 1/4/16 samples, 32 layers, 64 MiB of output. WebAssembly and image memory also need working space. For 4K or a low-memory machine save the recipe and run the CLI.

```sh
cargo build --locked --release
unzip my-archive.zip -d out/unpacked
target/release/bluedraft-material verify out/unpacked --reproduce
target/release/bluedraft-material render out/unpacked/recipe.json --res 4096 --samples 4 --out out/final
```

All exported albedo channels are sRGB. Masks, roughness, ORM and height are data. Normals are tangent-space OpenGL. The height map is a 16-bit PNG with its physical interval in the manifest. The sphere and depth display are lighting previews. They cannot predict a particular object's UV stretch, camera, lights, post-processing or the appearance of the underside of a fibre.

## Tests

```sh
MATERIAL_CLI=target/release/bluedraft-material node --test web/kernel.test.mjs
MATERIAL_CLI=target/release/bluedraft-material node web/browser.mjs out/lab.html out/browser-check
```

The second command requires optional local Playwright and Chrome. Set `MATERIAL_PLAYWRIGHT` to the absolute package folder if Playwright is installed outside the checkout. Both tests use `unzip` for the CLI round trip. The first can also run with no native build by omitting the environment variable, which skips the reproduction case. Set `MATERIAL_WASM` to select a separately built copy of the trusted kernel. Tests compare the exported bundles and exercise cancellation, undo, recipe validation, dependent layers, shared patterns, mobile viewport layout and a new user-created surface with networking disabled. Viewport checks do not establish mobile device support.


## Optional model mode

Build a second single-file editor with a Three.js r187 scene and the metric fitting code. Only this mode needs the GPU for its 3D view. It uses WebGPU when available and supports WebGL2. Open the file with `?backend=webgl` to explicitly test WebGL2. The status on the model identifies the backend. The standalone page includes Three.js and a copy of its MIT notice.

Use the same Rust and Node setup. For this build only, point `MATERIAL_DEPS` at a local project that resolves Three.js 0.187.0 and esbuild (tested with 0.28.2). No plugins or services are needed at runtime.

```sh
cargo build --release --locked --manifest-path web/Cargo.toml --target wasm32-unknown-unknown --features models
MATERIAL_DEPS=/path/to/bluedraft-companion node web/build.mjs out/model.html --models
node --test web/model.test.mjs
node web/model-browser.mjs out/model.html /path/to/bluedraft-companion/live out/model-proof
node web/model-browser.mjs out/model.html /path/to/bluedraft-companion/live out/webgl-proof webgl
```

To check isolated finishes, run `node web/parts-browser.mjs out/model.html /path/to/companion/live out/parts` with the local kitchen, animated café and Pocket samples. Pass `webgl` as a final argument to force the alternate renderer. The general browser tests require the local café and Ficus Audrey GLBs, Chrome and optional Playwright. The kernel tests build a small synthetic model internally. Test the standalone editor too if you change shared code.

1. **Model** opens a local file. Use the original rigid GLB before any compression, with metres as units. A single scene, unique material names, normal attributes, embedded PNG/JPEG/WebP images, at most 32 MiB, 128 materials and one million source triangles are supported for input. No external resources, instancing extensions, Meshopt, Draco or Basis. Use trusted inputs. These bounds do not limit the decoded image memory of an arbitrary file.
2. Tap a mesh to edit one part. Choose **All** in the list to finish a whole shared material, or select its individual parts below. **Solo** temporarily hides the rest for inspection, including when a selected piece sits inside another object. **Fit** clears Solo. Change recipes on the shelf. **Focus** follows the chosen material while an animation plays. **Fit** resets the whole view. Drag to orbit, scroll to zoom and scrub an animation using the bottom controls. **Original** toggles source and preview at the same pose. **Swatch** returns to the tile, **Resume 3D** returns to the model.
3. **Fit settings** (compact **Tune**) reports mapping accuracy. UV 0 uses measured scale where the source meets the native fit criterion. Otherwise the new panel option generates metric UVs. Panel boundaries can show discontinuities, especially on curved surfaces. **Keep original colour** protects an existing label or artwork. It is enforced for cutouts and transparency. The material still gets new roughness, metalness and normal maps. Scenes with animation use the GLB's own clips only.
4. **Keep** pins a finish before switching material slots. Unpinned previews are discarded when switching. The current slot always contributes its latest valid preview to the save list, even while viewing Original. **Save…** manages up to eight assignments. Inspect the list, save the editable setup, then choose a resolution and sample count and **Bake GLB**. Preview uses one sample and the toolbar resolution. Save the output and its report separately. Reopen a setup with **Save… → Load setup** on the exact source GLB. A different byte hash is rejected. Opening a different model clears kept assignments.
5. All fits start from the source. Original binary data, including unused attributes, can increase the file size. Output is limited to 64 MiB. There is no autosave. Save the setup before any large bake. Do a small proof first. The lab does not write a live project or change its camera, script, simulation or source files.


### Handing a setup to the native baker

Use a saved **setup**, the original source GLB, and the standalone `bluedraft-material` executable. Entering the model's finished copy as input will fail the source hash check. Without `--out`, `finish` checks the source, all material names, UV fits and recipes in memory. Choose a fresh directory to render.

```sh
bluedraft-material finish chair.material-setup.json --input chair.glb
bluedraft-material finish chair.material-setup.json --input chair.glb --out chair-proof
bluedraft-material verify-finish chair-proof --input chair.glb --reproduce --against chair.material-report.json
bluedraft-material finish chair.material-setup.json --input chair.glb --out chair-master --res 4096 --samples 4
bluedraft-material verify-finish chair-master --input chair.glb
```

- **Proof.** With unchanged settings the browser and native paths use the same portable arithmetic and PNG encoder. Use the browser **Report** from the original bake as the independent reference for `--against`. It checks both model hashes and the exported byte count. Changed resolution, sampling, encoding or setup will generally invalidate that comparison.
- **Master.** `--res` and `--samples` override the saved quality for every slot. Large tiles automatically render in bands. `--low-memory` forces this also on smaller ones and can change PNG bytes. The finished GLB still needs memory for the assembly and embedded maps. Budget space for all per-layer masks and the appended GLB.
- **Hand-off.** Each distinct effective recipe is rendered once as an ordinary bundle. The folder also holds the original `setup.json`, a reusable hash-pinned `plan.json`, and `model.glb`. `report.json` is written last. Treat a failed or interrupted folder as incomplete. A setup makes no changes to existing models or earlier renders.
- **Verification.** `verify-finish` checks the setup against the source, derives the exact expected plan, verifies all bundles and compares a fresh in-memory assembly to the reported and actual GLB bytes. Add `--reproduce` to rerender masks and maps from the recipes as well. The checks detect drift. They do not authenticate who supplied the original files.

### Wrap a curved part

Pick the handle in the viewport. Check the node number to confirm whether the change applies to that part or all uses of the material. Choose **Fit settings → Wrap curved surface** and apply. Choose a 512 or 1024 px preview for close work. Use **Original**, **Solo** and the motion slider to check silhouette, grain and smoothness. Under **Save…**, choose 1024 px for a close proof and save both the setup and the report. A wrapped setup uses version 2. Its embedded atlas has at least 512 px per side even in a 128 px draft. Source tile sizes and atlas pixel density are separate.

The [projection notes](../README.md#continuous-finishes-on-curved-surfaces) describe limits and the optional numerical seam test. The opt-in browser regression `node web/wrap-browser.mjs out/material-model.html /path/to/companion/live out/new-folder` needs the three named fixtures, Chrome, and Playwright as in the other acceptance tests. Append `webgl` to exercise the fallback.

### Take the model with you

**Save… → Save study** downloads a **.bdmaterial** data file for a selected or kept finish. It contains the entire original GLB, including hidden parts and metadata, a setup, and the selected material, camera, preview resolution, solo and follow state and paused animation time. Check for private data before sharing. **Setup only** stays small and has to be reopened on the same source file. Use **Original GLB** to recover that source.

- Open a study with **Model → Open model or study**. The viewer checks the two hashes, assignments, recipes and selected clip before replacing the loaded scene. A narrower screen pulls the camera back to avoid clipping. The file opens in the edited state, paused. History, panel state and unsaved JSON are excluded.
- To make a local, directly editable demonstration, run `node web/build.mjs out/example.html --models --study example.bdmaterial` in a trusted local checkout. This uses the same build dependencies as the regular model editor. The HTML file includes the editor, model, recipes and camera, gzip-compressed. Double-click it in a current browser with WebAssembly. Nothing is uploaded. Use data-only studies for exchange. HTML contains executable code and should only be opened from a source you trust.
- For a proof without a browser, run `bluedraft-material finish example.bdmaterial --out new-proof` then `bluedraft-material verify-finish new-proof --input example.bdmaterial --reproduce`. Native output ignores the viewer state. It matches the source model and assignments in the study.
- The binary layout is eight ASCII magic bytes `BDMAT1\r\n`, a little-endian unsigned 32-bit JSON length, the 32-byte SHA-256 of the following UTF-8 JSON, that JSON and the original GLB unchanged. JSON has format `bluedraft.material-study`, version 1, a `setup` including the GLB SHA-256, and a `view` object or null. Limits are two MiB for the JSON and 32 MiB for the GLB. Integrity checking requires a secure browser context or local file and cannot establish who supplied a file.
- This file is for finish studies only. A BlueDraft project retains its own blueprint and construction history. If an agent is generating larger assets, keep the small setup and original model separate.

For an optional round-trip check run `node web/study-browser.mjs out/material-model.html scene.glb scene.material-setup.json out/new-proof webgpu`. This uses offline Chrome. Use `webgl` for the fallback. The test loads and saves through the UI, reopens in a clean context, compares the saved view and model bytes, exercises damaged inputs and captures both phone orientations.


### Live comparison

Once a finish is visible, **Compare** splits the actual 3D view. The original appears at left, your edited model at right. Orbit, play a clip, or scrub the time control. Both halves use the same camera and animation time. Click or tap a part on either side to edit it. **Original** temporarily shows the complete source and closes the split. **Compare** again restores the editable view.

Drag the divider, or focus the grip and press the arrow keys. Hold Shift for larger steps. Home and End approach each edge. Escape closes the comparison. The split costs a second scene render and is optional. It is only a review tool and never affects the GLB.

For a display regression check on an embedded study with motion and visible changes, run `node web/split-browser.mjs study.html new-directory webgpu wide`. Repeat with `webgl phone`. Supply `MATERIAL_PLAYWRIGHT` and `MATERIAL_SHARP` for local dependencies if needed. The script takes independent full frames, checks the left and right regions at multiple splits, and repeats after advancing the animation and orbiting. It compares CSS pixels away from the divider with UI overlays hidden. No GPU flags are forced. Phone dimensions emulate a viewport in desktop Chrome.


### Compare two finishes

1. Add a finish and open **Save**. Choose **Duplicate as B** to try an alternative or **Load B setup** to import a different setup, including one produced by the local material agent. It must target the exact same original GLB.
2. Click **A** or **B** above the model to edit that version. Each keeps its own assignments and Undo history. Both use the same camera and clip time. In **Compare**, A always stays on the left and B on the right even when you switch the active editor. **Original** still reveals the untouched model. Preparing both versions uses additional CPU and GPU memory. Reduce preview size on smaller devices.
3. Save the two versions separately. **Save look A** and **Save look B** export only the active version, including its setup, model and receipt. Use **Remove look** to keep just the active one. Changing the original model or closing this tab discards unsaved changes.

You can package both versions in one offline review page. Save A as a study and B as a setup. Build locally and append `#compare` to the HTML URL to open the divider immediately.

```sh
node web/build.mjs out/pair.html --models --study a.bdmaterial --alternative b.material-setup.json
node web/split-browser.mjs out/pair.html out/compare webgpu wide pair-export
node web/split-browser.mjs out/pair.html out/phone webgl phone pair
```

The first check also saves the two GLBs, setups and receipts. For a complete native comparison run `finish` on each downloaded setup with the same original GLB and check each result with `verify-finish --against` and the corresponding browser receipt. The optional `pair-edit` test uses the four-assignment Matcha example to exercise editing, undo, import and removal.


To include a real asset in the cross-target regression suite set `MATERIAL_SOURCE` to the GLB and `MATERIAL_SETUP` to the browser setup, in addition to `MATERIAL_CLI` and the model-enabled `MATERIAL_WASM`. Run `node --test web/model.test.mjs`. A steep turned profile with many nearly identical patches is especially useful here. The angle computation must agree down to the ordering of patches. Old native exports may differ in their UV placement and embedded maps. Keep their original output files and receipts together.


### Focused material tools

Use `node web/build.mjs out/kiln.html --family families/kiln.json` for the data-defined glaze editor. See [the authoring and review workflow](../families/README.md) for related surfaces, tests, known limitations and the scope of a Design Brain record.

