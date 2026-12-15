# Fit a finish from a photograph

`bluedraft-material fit` takes one local reference region and one existing GLB surface. It produces an editable **proposal**. The source model stays untouched, even if the proposal scores better. A person or host application chooses the correspondence, camera and permissions. The tool searches for a recipe and parameters, renders on the mesh, measures differences, and refines its choices.

The useful idea from [ShaderAgent](https://github.com/VAST-AI-Research/ShaderAgent) is to evaluate the appearance of a rendered candidate against a marked region and use that feedback to improve it. Here the candidates are bounded Rust recipes. The method uses no learned model, generated shader code, remote inference, Blender or CUDA. It cannot identify the true material, segment a scene, recover camera lighting or lay out a decal from one photo.

## Run locally

Run from `bluedraft-baker/tools/material` with Rust, Node and a hardware-WebGPU-capable local Google Chrome. The worker resolves Three.js r187, esbuild and Playwright from `MATERIAL_DEPS` (default current directory). `MATERIAL_PLAYWRIGHT` optionally points to an absolute Playwright module directory. Tested with Node 24, three 0.187.0, esbuild 0.28.2, playwright 1.63.0 and Chrome 159 on Apple silicon. If installing separately, put those three npm packages in a dedicated tools folder outside the project. The CLI installs nothing. The isolated browser context is offline and checks the backend, device and frame stability. No WebGL fallback.

```sh
cargo build --release --locked
M=target/release/bluedraft-material
export MATERIAL_DEPS=/absolute/path/to/local/node-project
RUN=$(mktemp -d)
"$M" fit fit-examples/glaze.json --out "$RUN/cup"
node tests/fit-report.mjs fit-examples/glaze.json "$RUN/cup"
"$M" verify-finish "$RUN/cup/proposal" --input "$RUN/cup/proposal.bdmaterial" --reproduce
```

The [example jobs](fit-examples/) point to a sibling Companion checkout and pin particular local assets with SHA-256. Those photographs and models are not bundled. For another project, create your own local job, e.g. the minimal version below, and choose a new output path with an existing parent. Use an already isolated image if omitting the region. Jobs are trusted local files. A host accepting untrusted requests must resolve paths within its own workspace and validate access.

```json
{
  "format": "bluedraft.material-fit",
  "version": 1,
  "model": "model.glb",
  "photo": "reference.jpg",
  "node": 17,
  "material": "Toasted porcelain"
}
```

| Field | Meaning |
| --- | --- |
| `model`, `photo` | Absolute or relative to the job file. Use an uncompressed, self-contained metallic-roughness GLB supported by [Material Lab](web/README.md), and a JPEG, PNG or WebP image. Job ≤1 MiB, individual inputs ≤32 MiB, photo ≤48 MP. |
| `input_sha256`, `photo_sha256` | Optional lowercase digests. Pin both for a reproducible study. |
| `node`, `material`, `slot` | Zero-based glTF node index and exact name of a material on its own mesh. Selects every primitive of that material on the node. Supply the material index `slot` for duplicate names. A shared binding is isolated in the output. |
| `crop` | Optional `[left, top, width, height]` in pixels after EXIF orientation. Long side is capped at 768 px for analysis. Both axes must remain ≥16 px. |
| `polygon` or `mask` | Optional 3–256 `[x,y]` vertices inside the crop in **full oriented photo coordinates**, or a full-size aligned PNG with opaque white inside and black outside. At least 512 interior pixels must survive edge exclusion, with enough contiguous support for measurements in both partitions. |
| `direction`, `zoom` | Vector from center toward camera, default `[0.75,0.55,1.25]`. Zoom defaults to 1.1, range 0.2–4. Check `visible.png` to ensure the intended surface faces the camera. |
| `detail_only`, `allow_recolor` | Both default to false and cannot both be true. Base color on a plain opaque material may change. Set `detail_only` to protect it too. An opaque texture stays protected unless `allow_recolor` explicitly permits replacing it. Alpha materials keep base color even with that permission. Fitting writes relief and roughness, so use a separate protected binding for authored detail in those channels. |
| `resolution`, `rounds` | Final plate size 256, 512 (default) or 1024. Refinement rounds 1–3, default 2. |
| `use_roughness_prior` | Defaults to true. Set false to test sensitivity to explicit source roughness. Mixed per-pixel metal masks with a nonzero factor are rejected. |

## Review and integration

Read the JSON summary on stdout after a successful exit. A failed run may leave partial files. Only a finished `report.json` marks a complete study. Never replace the source automatically.

- Open `index.html` locally. Compare the original, candidate and alternate on the same camera under the key and opposing light. Check **Compare candidate with matte geometry** to see how much detail comes from the mesh. Check the sample and surface mask before judging color. The review includes cropped reference pixels and the study embeds the entire original model. Keep the directory local unless cleared for sharing.
- `review_proposal` invites review. `keep_source` recommends the original if either partition improves by less than one point or a measured outside pixel changes by more than one code value. The surface pattern check can also veto a score improvement. The candidate remains inspectable either way. A small gap between families is marked `uncertainty.close_ranking`.
- Open `proposal.bdmaterial` in Material Lab model mode to edit the selected binding. It contains the source GLB, setup and rest camera. Use `proposal/setup.json` or `alternative-setup.json` with `finish` and the original GLB for a native bake. `proposal/plate-01/recipe.json` contains the portable recipe. `proposal/model.glb` is the isolated export.
- `report.json` includes asset and evidence hashes, masks and camera metadata, adapter, trial scores and parents, timings, metrics, audit, and uncertainty. The CLI verifies maps from the saved study, checks original geometry resources, animations and unaffected nodes, replays the baseline exactly under both lights and requires target mask IoU ≥0.995.
- For a browser test, build the [offline model editor](web/README.md) first. Run `node tests/fit-browser.mjs /path/to/material-model.html "$RUN/screens" "$RUN/cup"`. The test exercises the comparison controls at two viewport sizes, opens the study on WebGPU, and re-exports it to compare model, settings and camera.

## What the score can tell you

The mesh supplies metalness. At 0.5 and above, three low-relief metal finishes compete. Otherwise six families compete, covering glaze, velvet, woven cloth, wood, polished stone and fine satin grain. No object names enter the optimizer. Trials adjust color where permitted, contrast, roughness and normal strength. Up to 34 unique preview trials use 128 px and one sample. The two leading families run again at delivery resolution with four samples and one further refinement each.

All candidates are rendered in Three.js on the actual mesh at rest. The camera, exposure, primary lighting, resolution (576 × 576) and visibility region are fixed. The photo and rendering may have different viewpoints. The score compares **distributions**, without claiming pixel alignment. Spatial blocks reserve roughly a quarter of each region for the final check. Neighbor measurements stay inside the same partition. This tests sensitivity within one view. Only the primary training blocks affect search. The changed lighting is a visual stress test without reference truth.

Lower error is better. The heuristic in `src/fit/score.rs` uses sRGB code values and a weighted sum of median RGB distance (0.55), luma spread around the median (0.25), highlight tail (0.10), log differences of texture at two scales (7) and their balance (7). Ranking adds `64 × max(0, |roughness − authored| − 0.08)²` when a scalar prior is available. Scores are neither percentages nor calibrated probabilities. Light, grain scale, view, shadows and exposure can all favor a physically wrong recipe. The strongest next check is a separately photographed view or light with a known material.

## Surface pattern check

The [spatial check](src/fit/score/spatial.rs) runs after selection. It cannot improve a candidate’s rank or trigger a replacement. Use **`decision`** as the gate. `structure_veto` describes regression relative to the existing surface. `reference_veto` tests whether the proposed image lacks evidence found in the reference, even on a blank original. `geometry_veto` tests whether a patterned proposal adds distributed detail beyond a neutral rendering of that mesh. Each can independently block a proposal. The images, cost and editable recipe remain available for diagnosis even when the original wins.

1. Measure mean absolute luma differences at consecutive pixel distances on both axes and diagonals. Every pair must stay within the same connected run of pixels in the same partition. The largest lag is half a partition block, capped at 32 px. Both axes need at least 64 pairs at every distance through at least 8 px in both partitions. If evidence is too sparse, keep the source.
2. Measure the rise in mean horizontal and vertical differences from 1–3 px to the upper half of the supported range. Flag a loss only when the reference and original have a rise above one code value, the new rise falls below both, and it ends up farther from the reference than the original. Each comparison allows one luma code value.
3. A repeating pattern produces a dip between two higher shoulders in a directional difference curve. Compare its prominence against the strongest relative prominence already supported by the photo or original. A new dip must exceed this allowance by more than one luma code value. A repeat supported across every observation and both lights can clear an off-axis false alarm. For weaker peaks, a displacement chosen in the training blocks has to recur at that **same** displacement and band in withheld blocks. If the candidate more than halves the normalized residual and increases correlation by at least 0.15 even against the clearest photo, the original alarm stays. Neither test can waive a loss of broad structure.
4. Each veto requires that same form of regression on **both partitions under both lights**. The changed light can reject a proposal but has no influence on the ranking. `structure.photo` contains two records ordered by fitted and held-out blocks. `structure.primary` and `structure.changed` each contain the original pair followed by the proposed pair.

The independent [reference check](src/fit/score/reference.rs) estimates fine detail, coherent directional contours, connected ridges and regular spacing. It uses [three local frequency bands](src/fit/score/features.rs), clipped tail energy, gradient directions, contour connectivity and correlations along 24 directions. Sampling stops at mask holes and partition boundaries. At 8-bit precision, a fine response below one luminance code value or a peak below two across all bands triggers abstention. A feature must be strong in both partitions of one view and supported in both partitions of every other view. Strong disagreements, inconsistent support across lights, sparse masks, defocus and highlight-dominated observations can cause abstention. The source and candidate each get their own missing feature list. A source omission is diagnostic. A confirmed candidate omission blocks review eligibility.

A repeat found on one scale can be supported by a coarser measurement at the same displacement across both partitions. A long streak can imitate repetition along its length, so in strongly oriented bands the weak fixed-displacement test alone cannot establish a repeat. Shorter segments can support a known ridge. If only one partition confirms a known direction at two scales, a clear shared axis across both partitions can corroborate it. These secondary measurements cannot establish a feature on their own. When the evidence is inconclusive, `reason_codes` includes `insufficient_evidence` and the specific reason.

- `unconfirmed_reference_detail` means multiscale detail in one partition failed to get confirmation, leaving no reliable feature. A small print or uneven visibility can do this. Check coverage before interpreting the absence of a feature.
- `unconfirmed_direction` means both partitions of every photograph share a clear direction at a common scale, but neither light confirms a direction in the candidate. Views may differ in angle or size. A single scale can justify caution but does not prove that a particular feature is missing.
- `unconfirmed_broad_structure` means the photos show connected variation growing across both wider scales, while detail in both renderings falls across those scales. This can happen when only generic fine detail survives, or when broad ridges appear as short fragments without a clear ridge at any candidate scale. Scale, lighting and blur can cause this disagreement. Inspect a closer view with a known footprint.
- `conflicting_pattern_cues` means a balanced repeat on one side conflicts with one-sided creases on the other, in every partition. Check focus and scale before trying another finish.

These tests detect some losses of visible structure. They cannot identify a material, prove exact cell topology or reconstruct a pattern hidden by blur. A missing direction on a grip is weaker evidence than a measurement of its cells. The tests tolerate changes of contrast, angle and sampling, without estimating a metric scale. Different structures can still agree on all four features. A softened atlas can retain just enough detail to remain eligible. Review the final resolution at close range. Patterns repeatable only at lags above 32 px, lighting imitating texture, strong perspective and unresolved fine features require particular caution.

The local regression opts into recoloring two café surfaces and checks a camera grip with a plain starting surface. It requires the pinned local café and camera assets. Use a fresh `RUN` directory.

```sh
for part in table upholstery grip; do
  "$M" fit "fit-examples/$part.json" --out "$RUN/$part"
  node tests/fit-report.mjs "fit-examples/$part.json" "$RUN/$part"
done
node tests/fit-structure.mjs "$RUN/table" "$RUN/upholstery" "$RUN/grip"
cargo test --locked fit::tests
cargo test --locked --test pattern_check
```

## Check prepared images without fitting

`bluedraft-material check-pattern job.json` reads local PNGs and prints a JSON report to stdout. It hashes the source GLB only for capture-bound observations. It opens no browser, performs no search and writes no assets. Run separately from capture or first preview. An offline host may prepare the inputs from a pinned observation sidecar. Keep original frame IDs, source digests, orientation, camera and mask transforms, model revision and light settings in that sidecar.

| Host field | Interpretation |
| --- | --- |
| `decision` | `keep_source` blocks the proposal, including abstentions. `no_veto` allows inspection only. Full `fit` additionally checks appearance improvement and isolation, returning `review_proposal` or `keep_source`. No decision applies an edit. |
| `structure_veto` | Relative regression or insufficient pairs. The stone-to-cloth example has `lost_structure` and `added_repeat`. |
| `reference_veto` | Missing features or inconclusive evidence. A plain replacement for a plain grip can have `structure_veto: false` yet still yield `keep_source`. |
| `geometry_veto` | With paired matte controls, see `geometry_check.status` for detail attributable to the finish. |
| `scale_veto` | With calibration, see `scale_check.radius_status` and `balance_status`. Missing calibration leaves physical size unknown. |
| `reason_codes` | All applicable reasons. Inspect `reference_check.status`, `observed`, `source_missing`, `candidate_missing` and `uncertainty` to explain the result. |
| `observation_inputs`, `distinct_samples` | Per-input IDs, original file and decoded RGB digests, actual crop, crop RGB and mask digests, `counted` and `issues`. Only counted observations enter the evidence arrays, in input order. |

Treat errors, missing reports and unknown decisions as unavailable. Withhold any recommendation. Both commands exit successfully on a completed `keep_source` decision. Machine-readable reasons accompany the top-level decision in stdout and in a completed fit's `report.json`. Keep timings separate. `elapsed_us` measures the standalone computation including reading and decoding files. `feature_check_us` in a fit covers feature extraction and classification only. Measure process wall time separately.

### Separate the finish from the shape

Each full fit renders the selected mesh again in 18% gray with roughness 0.92 and zero metalness. This happens after ranking. The temporary material inherits the alpha cutout. The matte and camera must match the source exactly. The extra time is included in `finalists_and_close` and broken out as `neutral_within_finalists_and_close`. The proposal and original model never receive this temporary material.

To reuse the check independently, put a `neutral` PNG in **both** render records. A fit produces `neutral-primary.png` and `neutral-changed.png`. Older unpinned jobs can omit both and retain their previous checks. No geometry conclusion is available in that case.

[The check](src/fit/score/geometry.rs) removes the local offset and estimates how much of the candidate's high-frequency contrast follows the neutral geometry in each 16 px tile. A gain change or a few glints cannot establish added detail. At least half the supported tiles, in both partitions and both lights, must show distributed residual contrast. `geometry_confounded`, `insufficient_control_support` and `inconsistent_finish_evidence` withhold the candidate. `additional_detail` cannot prove it is the *right* pattern. `no_resolved_reference` leaves this test inactive, which allows smooth colors and glazes. A baked shadow, sharp reflection, camera slip or noise can still imitate a finish.

### Two photographs of the same surface

Supply one to four observations. For a pair or larger set, give every frame its unique original `sample_id` and the lowercase SHA-256 of its **whole, oriented input PNG**. Example with manually chosen tabletop patches from two camera angles and the two matched renders of the same mesh below. Replace the sample files, hashes and coordinates together.

```json
{
  "format": "bluedraft.pattern-check",
  "version": 1,
  "observations": [
    {
      "sample_id": "table-view-03", "image": "table.png",
      "source_sha256": "374ecadb464512cba90752420af9a71569a0d7b639c1061c24a624cc91356820",
      "crop": [102, 457, 276, 91]
    },
    {
      "sample_id": "table-view-02", "image": "chair.png",
      "source_sha256": "4538dd92438c17d6e5606029bffaeed17f5b3535ca99c0d6673f791ca2564027",
      "crop": [12, 560, 102, 125]
    }
  ],
  "renders": [
    {"source":"before-primary.png", "candidate":"after-primary.png", "mask":"visible.png"},
    {"source":"before-changed.png", "candidate":"after-changed.png", "mask":"visible.png"}
  ]
}
```

- Paths are relative to the job file. Each observation's optional `mask` covers the **full input**. Supply static, non-interlaced 8-bit PNGs up to 32 MiB, 16,384 px per side and 48 million pixels. Crop is `[left, top, width, height]` in oriented pixels from the upper left. The crop (or full image if omitted) must be 3–768 px on each side. Full frames are decoded row by row. Use a tight material-only crop with enough interior pixels for both partitions. Use white for selected pixels and black elsewhere. Only opaque interiors count (alpha and mask luma at least 250/255).
- Exactly two render pairs, 8-bit PNGs up to 8 MiB with dimensions 3–768 px. Use the same camera and visible area, changing only the lighting. The host must verify the render origin, registration, scene geometry, unchanged outside pixels and actual relighting. The command checks image support and records input hashes. For a single fit result, reuse `crop.png` and `reference-mask.png` when present. `sample.png` already has its boundary eroded.
- Change the second record to the first file and hash with a new ID and a new crop such as `[142, 460, 179, 90]`. The second entry becomes `counted: false`, `distinct_samples` becomes 1 and the whole job returns `keep_source` with `insufficient_evidence` and `duplicate_source_frame`. This works across lossless re-encodings and alpha changes. A repeated ID or identical crop RGB across different containers also causes abstention. A wrong file digest or invalid crop fails the command.
- A distinct digest cannot establish independent capture. Recompression, resizing or externally cropping first can evade identity checks. Keep the original sample ID across derivations. The host must check capture diversity, overlap and transforms before interpreting multiple views. The two lights characterize a proposal, never the number of photographed samples.

## Select a surface from a frozen capture

Run this **offline after capture**. Reading the sidecar and pinned files produces only a JSON suggestion on stdout. There is no fitting, capture hook, mask update or model replacement.

```sh
"$M" select-region orbit/observations/index.json --sample frame-3
"$M" select-region orbit/observations/index.json --sample frame-3 --seed 151 345
```

Use an existing `bluedraft.observations.v1` bundle with `object.glb` beside the observations folder. The example seed is an **x y pixel in the full upright source**, with the origin at the top left. The reader supports translation-only crops up to 768 px per axis, RGB8 and gray8 PNGs, direct or recovered poses and a GLB up to 128 MiB. The index must identify one unique sample. Camera accuracy and mask quality remain the caller’s responsibility.

- `choose_surface` offers distinct patches. Pick the intended one or specify a seed. `review_patch` offers one area. `no_supported_region` asks for a better view or a different seed.
- The [selector](src/fit/score/region.rs) scans fully masked interiors at an 8 px stride. It favors larger contiguous areas with similar chroma, brightness and local texture. It rejects clipping and abrupt transitions. It can still mix similarly colored parts, shadows or a background included in a poor mask.
- `pattern_ready` indicates usable local photo detail only. A false result can still provide a color sample. For small patches from 48 px per side, two contiguous halves provide separate spatial samples without resampling. Each must satisfy the existing contrast and coverage requirements.
- Copy the chosen `suggestions[i].observation` into a pattern job. Use the same physical part in each view and an aligned render mask on that part. Supply **both** neutral controls. The CLI cannot infer correspondence between a point in the photo and a face in the render.
- A capture pin binds index bytes, reconstruction revision, mesh, pose revision and mask bytes. Source PNG and decoded full RGB8/mask8 planes are rechecked. A stale input, mixed captures or mismatched crop bounds stop the command. Duplicate photos with a different crop still count once and withhold the decision. If moving the bundle, update the paths only and retain the hashes.
- File hashes establish consistency with the supplied index. They cannot authenticate a capture, prove independent viewpoints, or establish the origin of a render.

## Check physical scale

Only supply a `calibration` object to `check-pattern` when local physical measurements exist. This example covers two photos and one shared render camera, in pixels per millimeter, with lower and upper uncertainty bounds per view.

```json
{
  "observation_px_per_mm": [[6.4, 6.6], [8.1, 8.3]],
  "render_px_per_mm": [10.3, 10.6]
}
```

Use a measured span **on the same surface and in the same pixel grid**, including local foreshortening and uncertainty. Relative reconstruction units, arbitrary UV scale or cropped image width alone do not establish mm. Omit calibration when unknown. This leaves `scale_check` absent.

[The comparison](src/fit/score/scale.rs) measures the distance where the centered luma response reaches half its peak. It compares intervals across partitions and both lights. A second check compares broad to fine contrast at corresponding physical distances, so a shared fine grain cannot hide every change in larger structure. The measurement is a contrast radius. It does not give thread pitch, grain diameter or a recipe parameter. Both checks must be consistent for `overlapping_scale`. Disagreement, unresolved peaks, insufficient area, a sampling ratio above 3× or calibration intervals wider than 20% withhold the candidate. Use large interior patches for this check. Small crops can support pattern detection without supporting physical scale.

These checks are conservative diagnostics. They do not recover the topology of veins, cracks or leather, identify a material by name, or authorize an automatic edit.

