# BlueDraft Material

A standalone Rust tool for deterministic square PBR plates and selective GLB finishes. Its CPU commands work without an installed BlueDraft, GPU, Python or image generation service. It has its own lockfile. The existing Baker CLI remains available for full atlas jobs.

[Fit a finish from a photo](FITTING.md) with the optional `fit` command. Choose a reference area and a mesh part, compare two editable recipes under two lights, then decide whether to keep either one. This command also needs local Node, Chrome and hardware WebGPU. For a read-only comparison of prepared images, [`check-pattern`](FITTING.md#check-prepared-images-without-fitting) runs in Rust alone. [`select-region`](FITTING.md#select-a-surface-from-a-frozen-capture) suggests local samples inside a recorded mask. Compare a proposed finish with the same mesh in matte gray, and [check physical scale](FITTING.md#check-physical-scale) when measurements are available.

## Material Lab

For an editor focused on a specific design question, see [material families](families/README.md). Try a glaze, upholstered seat or timber finish. Each definition binds a few meaningful controls to the recipe without changing the renderer.

[Build the offline editor](web/README.md) to change layers, light, wear and scale in the browser. It runs the same Rust rasterizer in a worker. Export the editable JSON or bake the PNGs, masks and manifest directly to a ZIP. The editor works without a local server. The [optional model mode](web/README.md#optional-model-mode) previews and exports on animated assemblies. Pass a saved model setup to [`finish`](web/README.md#handing-a-setup-to-the-native-baker) for native 4K production and `verify-finish` for an independent reconstruction.

The optional recipe field `"math": "portable-v1"` selects pinned software functions shared by the native and WebAssembly builds. `render --portable` opts in at the command line. An absent field retains the original native arithmetic. Always use the recipe in the exported bundle to reproduce it. Rounding differences of even one code value will fail the hash check.

## First plate

From this folder with a recent stable Rust toolchain, run the following commands. Choose a fresh directory for every render.

```sh
cargo build --release --locked
M=target/release/bluedraft-material
"$M" check examples/breccia.json
"$M" render examples/breccia.json --out out/slab --res 512 --samples 4
"$M" verify out/slab --reproduce
"$M" inspect out/slab --out out/slab.html
"$M" render examples/breccia.json --only calcite --out out/vein
"$M" render examples/breccia.json --through clasts --out out/matrix
"$M" render examples/ink-velvet.json --seed 15 --out out/nap
"$M" render examples/ash-glaze.json --out out/cup
```

To bake an uncompressed GLB with the existing Baker, use a node or material name from **your file**. The command prints the style on stdout. Save the JSON next to your plate directory for a portable config.

```sh
"$M" style out/slab --target pedestal_slab --relative slab > out/finish.json
bluedraft-baker bake --in pedestal.glb --config out/finish.json --out out/test.glb --no-webp
```

The current Baker uses metres for model coordinates and plate repeat. It projects albedo, XY normal slopes and the green channel of ORM, computes its own ambient occlusion and takes metallic from the style. It clamps repeat to at least 1 mm. It does not displace geometry. Check the output on a disposable copy before replacing a textured GLB. A fresh atlas bake can lose pre-existing maps, decals, sheen or other authoring features. A 512 px whole-chair atlas cannot resolve a 0.64 mm yarn.

## Check the exported maps

Run `bluedraft-material audit out/slab` to print a `bluedraft.material-audit` v1 report. Open **Source checks** in the HTML inspector to review the same information and save the JSON. Metrics always refer to the full-resolution source. Re-render draft edits to measure them.

* The command verifies bundle integrity first. It then checks packed roughness and neutral AO, mask opacity limits, height reconstructed from effective layer coverage, and tangent normals reconstructed from the 16-bit height map with wrapping central differences. Bounds include independent mask, height and vector rounding. A coarse height step relative to the pixel pitch can make the normal test insensitive. That condition is reported.
* Technical contradictions set `consistent` to false and cause a nonzero CLI exit. With MCP, inspect `consistent` in the result. Hashes alone cannot detect swapped channels if somebody also rewrites the recorded hashes.
* Edge statistics compare a one-texel step across the join with every parallel step inside the tile. In 8-bit units, a join above both 2.5 times the mean and 1.25 times the 99th percentile, plus one level, prompts review. An active layer that rounds entirely to zero also prompts review. These are heuristics. Check repeated tiles at the intended distance for visible patterns.
* Reported luma is a weighted sum of sRGB bytes. Roughness, metallic and coverage have linear scale. A consistent result says nothing about real-world material identification or manufacturing tolerances.

## Examine physical relief in a GLB

```sh
"$M" specimen out/slab --out out/stone.glb --segments 128 --backing-mm 19
"$M" specimen out/nap --out out/crop.glb --segments 192 --window-mm 43,45,9.5,6.5 --backing-mm 0.37
"$M" specimen out/nap --out out/crop-detail.glb --segments 192 --window-mm 43,45,9.5,6.5 --backing-mm 0.37 --exaggerate 5
```

The default is one tile at actual scale. A window specifies X, Y, width and depth in millimetres from the top left, in image order. It wraps across joins and spans at most four repeats in either direction. Use `--window-mm=-1,-1,4,4` for a crop crossing the origin. Segments (4–512) count intervals on the longer side. Increase the grid density or select a smaller window for finer relief.

The exporter audits the source before constructing the mesh. Heights come from the 16-bit map, with bilinear filtering and up to 8 × 8 samples per vertex on coarse grids. The GLB uses metres and Y up. Wrapped samples outside the window keep the edge normals continuous. Only geometry supplies slope. The top carries the source colour and roughness/metallic maps. Hard boundaries intentionally split vertices. The top, sides and base form a closed shell after welding by position.

A grey display backing sits below the lowest sampled point. Its thickness is a visualization choice. These files have no inferred internal material, undercuts or free fibres. The receipt and glTF node extras record crop, height range before and after sampling, backing thickness, grid, magnification and recipe hash. Leave `--exaggerate` at 1 for physical measurements. Any other value changes the displayed height.

## Construct an interlaced fabric

```sh
"$M" render examples/selvedge.json --out out/twill --samples 4
"$M" loom out/twill --threads 10 --out out/twill-cut.glb
"$M" inspect out/twill --out out/twill.html
```

Use `loom` for a macro cutaway. It exports two named glTF nodes with individually closed yarns and unobstructed air gaps. Treat this as a high-detail study. For large upholstered objects use the much smaller texture set from `render`. The yarns model fluted bundles with twist. They have no cloth dynamics or individual free fibres.

One top-level `loom` block defines the structure. Set `threads` to the count across either direction of the tile, from 2 to 256, divisible by 2 for plain weave or 4 for `twill: true`. The pitch is tile size divided by that count. `fill` (0.15–0.9) determines width relative to pitch. `plies` (1–6) sets longitudinal ridge count, `turns` (0 to twice the thread count) is the integer winding repeat across the tile, and `flute` (0–0.22) controls groove depth. Plies are ridges within each yarn.

Each `yarn` field takes one channel. For a structural export use one fully opaque, unmasked layer each for `warp` and `weft`, each with a dye colour, and one such layer for `height` with `relief_mm` equal to the thickness envelope (0.01–1.6 pitches). The optional `filament` channel traces the winding. Yarn fields share the seed of the loom and always follow its crossings. The layers use the same physical profiles for PNGs and triangles. Additional layers can tint and texture the yarns. Dye is evaluated separately for each axis, so the hidden thread retains its colour. Structural GLBs use at most 1024 px and four samples for dye. Extra height layers remain in the baked tile. The GLB receipt names each omitted relief layer.

The crop starts at the top left. `--threads` defaults to one tile or 12 threads per side, whichever is smaller. Large crops are bounded by 24 per side and 750,000 vertices. A 10 × 10 cut of the sample has 309,120 triangles. Use a fresh path for each GLB.

## Cover a larger physical area

Choose a single source recipe, then keep the same output dimensions, samples and pixel pitch for your comparisons. The following commands write the expanded recipe to stdout before rendering. Use new filenames for redirection.

```sh
"$M" expand examples/breccia-cut.json --copies 4 --mode grow > out/counter.json
"$M" expand examples/breccia-cut.json --copies 4 --mode hex --variant 9 --quarter-turns > out/patches.json
"$M" render out/patches.json --res 768 --samples 4 --out out/patches
"$M" audit out/patches
```

* `grow` expands the domain by the requested factor, leaving feature dimensions in millimetres. It is the default and a good starting point for continuous veins.
* `grid` repeats the exact source field and provides a baseline for comparison. Use integer multiples of the source image resolution for exact texel alignment.
* `hex` uses staggered rows of seeded patches with smooth compact radial weights. Each layer reads the same coordinates and weights. Earlier masks gate the blended fields, and normals come from the final height. A variant changes patch offsets independently of the layer seed. Optional quarter turns suit isotropic grain. Fine patterns can lose contrast at a blend. Use grid or grow for continuous weave. Physical looms keep one integral thread grid.
* Copies are 2–16 per axis. `tile_mm` always describes the complete output. In grid or hex mode the source spans `tile_mm / layout.copies`. The expanded recipe increases pixel count per axis up to the 4096 cap. Check the resulting pixel pitch. An already arranged recipe cannot be expanded again.
* `audit` measures U and V correlation of display-space luma at translations near one half, third and smaller fractions of the new span. It samples up to 65,536 texels at deterministic positions and reports the actual nearest-texel shifts in millimetres. Constant fields have null correlation. A repeating design can be intentional, and any finite sheet repeats at its full extent. Inspect the image in context.

## Large tiles and storage

```sh
RAYON_NUM_THREADS=4 "$M" render examples/breccia.json --res 4096 --samples 4 --measure
RAYON_NUM_THREADS=4 "$M" render examples/breccia.json --res 4096 --samples 4 --out out/large
"$M" verify out/large --reproduce
```

`--measure` evaluates and encodes every map to a digest sink without creating the bundle. It reports the predicted sum of file sizes, manifest digest, peak-to-valley limits, sample settings and elapsed computation time. It is a full render and can take as much CPU time as writing the files. The estimate excludes filesystem allocation overhead and disk I/O. Compare against a real render with the same binary, settings and recipe.

Above 1024 pixels the tool streams horizontal strips to PNG writers. Use `--low-memory` to force that path on a smaller tile. One full-size height array (64 MiB at 4096²) allows wrap-around normals and a single physical range across all strips. Recipes using weather add one uncoated height array of equal size during shading. Compression affects file bytes. Decoded pixels are the same. `settings.streamed` is present on streamed bundles so reproduction uses the same encoder. Existing bundles without that field use the original full-image path.

## Let an agent build a material

Use `bluedraft-material schema` for a JSON Schema for editor completions. Run `check` for the additional cross-field and physical constraints. The optional MCP server uses [local stdio](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) and runs as a separate process. It does not register itself. Start with a dedicated pre-existing output folder you control.

```sh
mkdir -p ./out/agent
"$M" mcp --root "$PWD/out/agent" --max-res 1024 --max-samples 4
```

For an MCP client, set these fields to absolute local paths. The binary stays in the standalone tools directory after a release build.

```json
{
  "command": "/absolute/path/to/bluedraft-baker/tools/material/target/release/bluedraft-material",
  "args": ["mcp", "--root", "/absolute/path/to/empty-material-workspace"]
}
```

A typical session uses these calls after [initialization](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle).

| Tool | Sample arguments | Result |
| --- | --- | --- |
| `material_catalog` | `{}` | Installed presets, limits and map convention |
| `material_recipe` | `{"preset":"ink-velvet"}` | Editable recipe. Use `{"bundle":"navy"}` for a saved recipe or `{}` for the schema |
| `material_check` | `{"preset":"ink-velvet","res":384,"samples":4}` | Validation with tile size, pitch, layer ids and seed |
| `material_render` | `{"preset":"ink-velvet","res":384,"samples":4,"output":"navy"}` | New folder and manifest receipt |
| `material_view` | `{"bundle":"navy","mask":"weft","size":256}` | PNG thumbnail as an MCP image. Use `"channel":"albedo"` instead of mask for the colour |
| `material_audit` | `{"bundle":"navy"}` | Per-pixel consistency checks and tile edge statistics |
| `material_verify` | `{"bundle":"navy","reproduce":true}` | Digest, layout and reproduction result |
| `material_loom` | `{"bundle":"twill","output":"sample","threads":6}` | Two sets of interlaced yarns for a close-up |
| `material_specimen` | `{"bundle":"navy","output":"fabric","segments":128}` | Local displaced GLB with a display backing |
| `material_inspect` | `{"bundle":"navy","output":"navy-review"}` | New self-contained HTML inspector |

For a custom variation, edit the recipe from `material_recipe`. Replace the `preset` argument of check and render with `recipe` containing the entire object. Pass a different `seed` or isolate a layer with `only` or `through`. Always use a fresh output id.

The server accepts direct child ids only. It serves existing verified bundles and writes new bundles, HTML files and GLB specimens. It cannot modify an existing GLB, change a source recipe, launch the Baker or register a client. Use a private workspace, separate from live assets and other writers. Limits are per request. The host is responsible for disk space and process lifetime. Inputs use one JSON-RPC message per line, up to 1 MiB. Requests run sequentially. The compatibility set is 2024-11-05, 2025-03-26, 2025-06-18 and 2025-11-25. Older clients receive text and image blocks, newer clients also get structured results.

## Inspect and edit a material offline

Open the HTML produced by `inspect` in a modern browser with DecompressionStream support. It needs no server or runtime library. The file includes a copy of the recipe and a reduced view of the verified maps. Treat it like the source if your recipe is private.

**Depth** is a CPU preview from the side. Drag to orbit, shift-drag to light, or use the arrow keys and the zoom and elevation controls. Each vertical screen column follows a section of the periodic height field from near to far, retaining the first intersection. This gives real parallax and valley occlusion. **Actual** preserves the relief-to-span ratio. Flatten or exaggerate it to study the form. The label reports visible width in millimetres. An optional eight-direction horizon estimate approximates shadow and ambient occlusion. These view settings leave the material files and exported recipe unchanged.

Expect reduced detail when inspecting a small preview or very shallow angles. The viewer bounds the work at 4,200 section intervals per column and reports when it reaches this limit. For close detail run `inspect --size 768`. Overhangs need separate geometry. The loom GLB contains individual threads, while Depth sees the topmost surface only.

* Drag on the sphere or use its arrow keys to relight the surface. Choose Tile for the flat colour, normal, roughness, metal, height and individual mask views. Use 3 × 3 to find seams and visible repetition.
* Move the Row slider across the tile and point at the cross-section to measure displacement in millimetres, relative to the base. The plot fits the vertical range. It describes the surface height only. The sphere is an analytical lit preview and does not represent a deformed mesh.
* Select a layer and change its parameters. An unchecked layer sets its coverage to zero and affects later masks. Solo retains the dependencies of the selected layer. On a small screen, Edit layers keeps the surface in view while you adjust it.
* Save recipe downloads a new JSON file. Reset restores the source. Disabled layers save with zero opacity. Solo is a viewing mode and only affects the final bake with the matching `--only` argument. The footer shows the corresponding command and sample count.

The original preview reads the exported map bytes at up to `--size 512` by default (range 16–768). Colour reduction uses linear light. Height retains 16-bit precision. Edits use independently sampled 8-bit fields at up to four samples per preview texel, with dependent masks applied after averaging. Expect some difference in fine details. The Rust render of the downloaded recipe is authoritative. Rebuild the inspector from a new bundle to see that result.

## Keep a textured model intact

When a model already has decals, joints or extension materials, use `bind` to attach the maps to one uniquely named glTF material in a **new** self-contained GLB. Pass the physical span of one unit of the existing TEXCOORD_0 UVs. For example, use a fabric pattern cut at 136 mm per UV repeat.

```sh
"$M" bind out/nap --input chair.glb --out out/chair-test.glb \
  --material "Ink blue velvet" --span-mm 136 --normal-scale 0.65
```

To measure a GLB first, run `"$M" uv chair.glb` or filter by the exact material name with `--material`. The JSON groups each indexed material across all scene instances at rest. For each triangle the two world-space derivatives of position with respect to raw UV0 give millimetres per U and V. The proposed scale is the surface-area-weighted median of each. Error is the largest absolute departure from 1 among both principal stretches after that scale, so a sheared surface can fail even when both axis lengths look right. A negative UV determinant indicates a winding difference and does not by itself fail a fit.

Use `--span-mm auto` for a measured fit. This requires coverage on all nondegenerate surfaces, at least 95% of world area within 20% in both principal directions, and no unsupported users. A rejected fit writes nothing. Use a projection or unwrap first when the scale varies. Passing this check says nothing about pattern orientation, UV overlap or whether the finish is artistically appropriate.

Measurement supports self-contained, metre-based, single-scene triangle GLBs with dense position and UV0 accessors. Ordinary nested transforms and repeated mesh instances count. WebP and Basis images remain embedded and don't need decoding. Use uncompressed geometry. Expand GPU instancing first. Skins, morphs and scale animation are outside the automatic guarantee. The report measures rest geometry including hidden faces, and ignores old texture transforms since new maps start from the original UV coordinates.

Anisotropic UVs can use `--span-mm 180,130`. Specify `--detail-only` to keep the existing colour, tint and opacity. This is required for alpha-masked and blended surfaces. All primitives using that material change. Names are case sensitive. Non-uniform UV density cannot be corrected with one scale. For a solid without suitable existing UVs, use the triplanar Baker style above.

* The binder replaces the target material's normal and metallic-roughness textures and optionally base colour, leaving existing occlusion, extensions such as sheen, geometry and animation intact. The new texture references require KHR_texture_transform support for scale. The JSON receipt includes physical repeat counts, recipe digest and the SHA-256 of the original binary prefix.
* It appends new PNGs. The original buffer and any superseded images stay embedded. Expect a larger file and possible unused-object notices. Work from the original for each iteration. Do not use a material change to redact private content.
* Supply a trusted, single-buffer GLB with embedded images, an unambiguous metallic-roughness material, normals and UVs. Unlit and specular-gloss materials are rejected. Binding does not unwrap, repack or re-generate tangents.

## Finish an assembly in one pass

Place a JSON plan alongside the plate directories. Use `dress` without an output path to preflight the **whole** assignment on the actual source. With `--out`, the command creates a fresh GLB after every target, plate and optional digest has passed. Fully identical maps of a given role are embedded only once.

```json
{
  "format": "bluedraft.material-plan",
  "version": 1,
  "bindings": [
    {"material": "Breccia", "bundle": "slab", "span_mm": "auto"},
    {"material": "Oat ash glaze", "bundle": "cup", "detail_only": true, "normal_scale": 0.5}
  ]
}
```

```sh
"$M" dress out/plan.json --input cafe.glb
"$M" dress out/plan.json --input cafe.glb --out out/finished.glb
```

Every binding needs an exact, distinct material name and a relative `bundle` inside the plan directory. Auto measurement is the default. Use a number or [U, V] array in millimetres for explicit art direction, with the same limits as `bind`. Include `input_sha256` on the plan and `recipe_sha256` per binding to enforce source and recipe pins from a previous receipt. The receipt also reports original binary digest, assembly growth and per-material settings. Use a fresh unmodified source for each iteration to avoid accumulating superseded maps.

### Curved or unwrapped surfaces

Use `"mapping":"panels"` on a binding to opt into a new, physical UV channel. See [an example assembly plan](plans/matcha.json). The default leaves vertices and UVs alone. For projected bindings, omit `span_mm`. Each new UV unit covers one physical tile.

```sh
mkdir -p out/atelier
cp plans/matcha.json out/atelier/plan.json
for finish in breccia-cut ash-glaze ink-velvet
do
  "$M" render examples/"$finish".json --out out/atelier/"$finish" --res 768 --samples 4
done
"$M" dress out/atelier/plan.json --input cafe_animated.glb --out out/atelier/demo.glb > out/atelier/report.json
"$M" uv out/atelier/demo.glb --material "Ink blue velvet" --channel 1
node tests/preservation.mjs cafe_animated.glb out/atelier/demo.glb out/atelier/report.json
```

* For each rigid primitive, the projector fits planes to connected regions with similar normals in the rest pose. It aligns the longest shared boundaries first, rotating the pattern around folds. Tangents are rebuilt for the new channel. Adjacent panels may split vertices at joins. Their original position, normal, colour and prior UV streams remain byte-equivalent in draw order. The receipt measures principal scale error from the **requested** millimetres on the appended accessors. Projection fails if error at the 95th area percentile reaches 7.5%, or if over 0.01% of area lies outside ±20%.
* Best for fine glaze, mineral grain, fabric nap and other stochastic textures. It is a repeat projection, **not** a unique atlas. Patterns can rotate or have discontinuities around a handle or across a closed shape. `phase_rms_tiles` estimates mismatch in tile units sampled on common panel edges within that primitive. An edge score alone does not establish a visual match. Keep original art using `detail_only` or author a UV chart for checks, stripes and decals.
* The first free channel must agree across the target primitives and be in 0–3. Requires normals, ordinary dense attributes, triangle lists and constant physical scale. Tangent-dependent clearcoat normals, anisotropy, primitive extensions, differing instance metrics, morphs and skins are unsupported. Original animation data stays in place. Verify your viewer honours the new channel, especially if it assumes all tangent maps use UV0. Additional vertex data increases file and GPU memory costs. The optional Node check compares original binary data, graph, old material slots, and every reindexed triangle corner with the source. Use it alongside the glTF validator and rendered checks.

## Recipe v1

Use `format: "bluedraft.material-recipe"`, `version: 1`, a lowercase id for `name`, `tile_mm` for the physical side, a nonnegative JS-safe integer `seed`, `resolution` in pixels, a `base` and an ordered `layers` array. See the complete recipes under examples. Referencing unknown keys, forward dependencies or duplicate ids is an error.

* Base colour is a six-digit sRGB hex string, with linear roughness and optional metallic in [0,1]. Each layer has an id and field. It can override any subset of those three channels. Colours mix in linear light.
* `opacity` scales coverage. The layer can be multiplied by the effective mask of one earlier layer with `"mask": "id"`, optionally complemented with `"invert_mask": true`. The signed displacement `relief_mm` adds independently according to coverage. Colour-only and mask-only layers are allowed. `cutouts` can list distinct earlier ids. Each applies a factor of `1 − effective coverage` at every subsample, after the ordinary mask and before averaging. For example reserve a leaf interior first, subtract it from the soil grains, and finally paint the leaf itself.
* Each layer receives its own seed derived from the recipe seed and layer id. Reordering or adding unrelated layers leaves their fields stable. Set a shared `field_key` to reuse exactly the same spatial seed across layers, e.g. aligning a fracture and its mineral fill. Prefix export saves the truncated recipe. Solo applies one layer to the substrate, retains all masks for dependencies, and records the solo choice in the manifest settings.
* `--samples` accepts 1, 4 or 16 stratified samples per texel. Use 1 for iteration, 4 for initial inspection and 16 for a heavily subpixel detail check. Height is sampled before its gradient is computed. Use `RAYON_NUM_THREADS` to set a CPU budget. Input resolution is 16–4096 square with up to 32 layers.

| Field | Parameters |
| --- | --- |
| uniform | full coverage before masks, useful for deposited layers |
| noise | scale_mm, low/high density ramp, octaves 1–8, optional elongation [x,y], warp 0–1 and terraces 2–32 for layered mineral bands |
| cells | scale_mm, warp 0–1, optional edge_mm to select boundaries instead of whole grains, edge_variation 0–1 for variable widths and edge_wear 0–1 for interrupted edges |
| vein | scale_mm, width_mm, warp 0–1 and broken 0–1 |
| scatter | spacing_mm, diameter_mm, minor/major aspect, optional angle_deg and spread_deg |
| strand | spacing_mm, length_mm up to twice the spacing, width_mm up to half the length, optional angle_deg and spread_deg, bend, jaggedness and fork probability (each 0–1) |
| yarn | channel warp, weft, height or filament, requires a loom block |
| imprint | named set under `imprints`, channel `coverage`, `interior`, `profile`, `tone`, `rim` or `vein` |
| weave | pitch_mm, fill, strands, twill |

### Deposits and wear

To change where colour, metallic, roughness or relief is applied, add a `weather` object to a layer. The tool takes a snapshot of the combined height immediately before the first such layer. All weathering reads that one uncoated surface, including when isolating a single layer. Put scratches, dents and fractures before that point. This extra rendering pass is skipped on other recipes.

```json
{
  "id": "exposed",
  "field": {"kind":"uniform"},
  "weather": {"feature":"ridge", "radius_mm":2.8, "low_mm":0.025, "high_mm":0.091},
  "albedo": "#ebbf76", "roughness":0.19, "metallic":0.99, "opacity":0.91
}
```

Coverage starts at zero at `low_mm` and reaches one at `high_mm`. It multiplies the usual field, masks and opacity. The `height` feature uses the signed height in mm and takes no radius. The other features measure excursions in mm against 16 bilinear samples on two rings, wrapping both axes. `hollow` measures how far the neighbourhood sits above the centre. `ridge` reverses its sign. `slope` measures the mean absolute excursion in mm over the footprint. Use a radius from one or more pixels to at most half the source tile. Coarse preview sampling can lose fine cuts. These masks describe position on the material itself. Geometry-specific wear at the corner of an object requires information from the receiving mesh.

`old-brass` pairs polished ridges with dark oxide in hammer marks. In `weathered-flagstone`, isolate earth, moss or wear and compare with a render through `bed-grain`. The offline inspector recomputes these masks when you edit earlier relief. Save the edited recipe and run the CLI for full resolution.

### Stones and fallen leaves

```sh
"$M" render examples/riverbed.json --samples 4 --out out/river
"$M" render examples/leaf-fall.json --samples 4 --out out/litter
"$M" inspect out/litter --size 512 --out out/litter.html
```

The 384 mm examples share a projection among colour, roughness and relief. Each named set defines a repeatable population. The closest exposed point at a sample supplies all channels within the set. Between sets the layer order and masks still govern. In Depth mode rotate the light and look across the surface at grazing angles.

* Define a set with `spacing_mm` for approximate centre spacing, `length_mm` for maximum envelope (≤1.55 times spacing), and `aspect` for width relative to length. `density` controls site occupancy and `variation` randomizes scale. Optional `angle_deg` and `spread_deg` specify a preferred axis and angular jitter. Omit both for full rotations. A maximum of 12 sets is supported.
* Choose `{"kind":"pebble","roundness":0.3}` for sloping mineral facets and intermittent veins. Set `"separate":true` on the set to reduce sizes against neighbouring footprints across both tile boundaries. This is a deterministic packing of bounding discs within a population. It needs at most 128 sites along each axis. Soft edge coverage may touch. Separate populations can overlap each other.
* Choose `{"kind":"leaf","bend":0.7,"curl":0.5,"tooth":0.25}` for a blade with stem, arched cross section, toothed edge and branching veins. These parameters are fractions. An imprint layer, e.g. `{"kind":"imprint","set":"litter","channel":"profile"}`, uses the set name as its spatial seed. No `field_key` is needed.
* Use `coverage` for the silhouette, `interior` for a feathered exclusion, `profile` for normalized height, `tone` to vary hue between individuals, and `rim` and `vein` for detail. All include shape coverage. Use grow mode to cover larger ground without crossfading the silhouettes. Height maps collapse overhangs and undersides. For close shots of floating tips use separate geometry.

In `examples/breccia-cut.json`, the feather and strike layers share the same path via `field_key` at different widths. The paired edges, transverse fractures and grain each have an editable mask. The simpler `breccia` preset remains available for earlier projects.

The lattice wraps in both directions. Feature spacing rounds to an integer number of repeats. Weave rounds to whole 2-thread or 4-thread repeats. Feature widths are nominal, especially after warping. This is a layered height field. There are no undercuts, loose geometric fibres or subsurface scattering.

## Bundle v1

A completed directory has `manifest.json` with format `bluedraft.material`, version 1, generator version, name, tile_mm, resolution, seed, sample settings, effective recipe path and digest, maps and masks keyed by role or id. Paths are relative to the manifest. Every payload has a byte count and SHA-256 hash. Times and machine paths stay out of the bundle. A manifest is written last. Successful verification checks the declared files, not authenticity of a remote source.

| File | Encoding |
| --- | --- |
| recipe.json | Normalized effective JSON with resolution and seed overrides |
| albedo.png | sRGB RGB8 |
| normal.png | Linear RGB8 OpenGL tangent XYZ, +Y up in the image |
| roughness.png | Linear grey8 |
| orm.png | Linear RGB8, R = 255 neutral AO, G = roughness, B = metallic |
| height.png | Linear grey16. Height in mm = min + value / 65535 × (max − min) using height_range_mm. A flat tile has equal extrema |
| masks/&lt;id&gt;.png | Linear grey8 effective coverage before any covering layers |

`verify --reproduce` also re-evaluates the recipe with the recorded settings and checks encoded bytes. Use the same executable and locked dependencies for exact reproduction. Floating-point math and compression may differ across platforms or versions.

## Development checks

Optional projection checks use Node 22+ with no npm packages. Run `node --test tests/relief.test.mjs` for texel registration, foreshortening, self-occlusion, shadow direction and extreme views.

```sh
cargo fmt --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo test --release --locked
```

AGPL-3.0-only, under the BlueDraft Baker repository license.

### Timber

Start with `examples/honey-oak.json`. All seven masks share a periodic saw cut. Paint early ground, denser latewood, radial flecks (`ray`), fibres, recessed pores, knots and the optional join on independent layers. The knot changes the grain direction as well as the stain. The same seed, tile size and `timber` section keep those features registered across changes of pigment or finish.

- `cut` selects `crown`, `quarter` or `mixed` across 1–32 boards. `along_v` swaps U and V for a crosswise UV layout. Inspect the actual UV orientation first. Auto scale alone cannot identify the long edge on a part.
- `ring_mm` sets nominal growth spacing, rounded to a whole count per tile. `figure_mm` sets sweep. Keep it below 40% of board width. `knot_mm` is an upper limit on an occasional eye, zero removes all knots. `pore_mm` controls vessel scale. A 0.3 mm pore on a 1.92 m slab is smaller than a texel even at 4K. Inspect the polish on a shorter tile.
- A 1920 mm dining top works with 10 strips, 4.6 mm growth, 21 mm sweep, seed 39. Pair with single-strip 500 mm quarter-cut rails. The supplied recipe is decorative longitudinal timber. End grain and true through-volume cuts would require additional authoring.


### One part within a shared finish

Use the **Model** editor or attach an optional `part` to a binding in a setup or dress plan. Use version 2 for a plan containing any part selection and pin the SHA-256 of the original GLB. Use version 1 unchanged for ordinary whole-material bindings. Run `uv` to list the **zero-based** node and material indices. A selection refers to a direct mesh node, excluding descendants. Here node 22 gets its own finish while every other use of the source material is retained.

```json
{"material":"oak_shelf / #22","part":{"source":"oak_shelf","node":22},"mapping":"existing","bundle":"plate-01"}
```

The new material name must be unique within the file. When the original label repeats, include `"slot":12` inside `part` to require that specific source material index too. The browser assigns aliases and slot indices automatically. Save the setup there for future editing. A whole-material binding in the same plan applies to the remaining parts. Keep at least one part on the original material if using both.

The tool remaps the matching primitives before UV measurement. If two nodes reference one mesh, it adds a mesh descriptor for the selected instance referencing the same original accessors. Both projected modes can split vertices on chart boundaries. Material variants, animation pointers and GPU-instancing extensions need expansion before isolation. Output receipts add the selected `part` to each scoped binding. Run `node tests/preservation.mjs source.glb model.glb report.json` to compare every untouched node and primitive against the pinned original.

### Continuous finishes on curved surfaces

For a round handle, glazed pot or watch bezel, use **Fit settings → Wrap curved surface**. This is an opt-in projection on rigid geometry. The same recipe sampled at a point in rest space has the same orientation across adjacent UV islands. The result consists of ordinary embedded base colour, ORM and tangent normal maps. Existing motion transforms move the finish with each part. No custom shader is needed at playback.

In a version 2 material plan set `"mapping":"wrap"` and omit `span_mm`. In a version 2 editor setup set `"panels":true,"wrap":true`. Both require the original source digest. Use `finish`, `verify-finish` or `dress` as for panels. Native builds can increase resolution through 4096 px.

- Each binding packs its own oriented charts at a common number of pixels per mm. Resolution is the larger of the recipe width and 512. The baker blends three projections in linear light and transforms the relief into the final tangent frame. It extends the edges into gutters for filtering.
- Read `bindings[].panels.atlas` in the assembly receipt. Check chart count, actual pixels per mm, mapped fraction, hashes of the embedded maps and the subpixel count. An overcrowded or overlapping atlas can fail. Limit the binding to a smaller part or increase resolution. A small triangle or a sharp crease can still show stepping.
- Flat, patterned or labelled surfaces benefit from custom UVs. Wrap blends direction changes, which can soften grain, repeat artwork or distort weave. It does not produce a solid wood volume. Protect logos and cutouts using the existing colour option. Each model needs inspection both near and far with a moving light.
- For a controlled seam comparison, run `node tests/seams.mjs model.glb 'Material name'` on the two exports with Sharp installed for the test. Compare only matching edge sets. The test samples the two sides of smooth split edges, weighted by physical edge length in local space. It excludes hard and nonmanifold edges and does not certify visual quality.


### Portable model studies

The [offline model editor](web/README.md#take-the-model-with-you) can keep the unmodified GLB, setup and paused 3D view together in a data-only `.bdmaterial` file. Use a fresh output path. No temporary extraction is needed.

```sh
"$M" finish finish-study.bdmaterial
"$M" finish finish-study.bdmaterial --out out/proof
"$M" verify-finish out/proof --input finish-study.bdmaterial --reproduce
```

The camera and animation playhead are viewer settings. The native path checks the study and source hashes and renders the assigned materials on the full model. Passing an existing JSON setup and `--input model.glb` still works.


### Let a local agent try another finish

Use **Save → Save study** in the model editor. Start the server with a private output directory and specify that one study explicitly. The ten default tools remain available. Leaving off `--study` removes the three tools below.

```sh
mkdir -p "$PWD/out/variants"
"$M" mcp --root "$PWD/out/variants" --study "$PWD/finish-study.bdmaterial" --max-res 512 --max-samples 4
```

1. Call `material_study` with `{}` for the assigned labels, recipe names, node selectors and source hash. Repeat with `{"material":"Breccia"}` for that full binding. Use exact labels from your file.
2. Call `material_try_finish` with `{"changes":[{"material":"Breccia","preset":"honey-oak","seed":71}],"res":512,"samples":4}`. Read the before and after values, all planned bindings, quality, and `review_sha256`. A complete inline `recipe` can replace `preset`. You can also change just `seed` or `normal_scale`. This is a dry run. It checks the model and projection without rendering.
3. Call `material_finish` with `{"output":"oak-01","review_sha256":"<digest from the last trial>"}`. Confirm `verified`, open `oak-01/study.bdmaterial` in the local editor and inspect the model in motion. Use `oak-01/model.glb` in a viewer. Recheck with `"$M" verify-finish out/variants/oak-01 --input out/variants/oak-01/study.bdmaterial --reproduce`.

Each trial starts from the same snapshot in memory. Include all intended edits in one call. A subsequent trial invalidates the previous one, even if validation fails. The digest guards against stale choices. It cannot prove a human approved a change. Enforce human approval for writes in the client if needed. To continue editing the result in another session, start the process with the resulting study.

The client cannot choose new paths for the model or change which parts are targeted. The server keeps existing colour protection, projections and camera settings. Specify lower quality in the trial if the saved quality exceeds server limits. Wrapped surfaces need a server maximum of at least 512. The saved study includes the **entire original GLB**. Keep the output private and limit access to trusted clients. Study tools return material names, recipes and result paths. No model bytes are returned over these calls.

Test locally with `MATERIAL_CLI="$M" node --test tests/study-mcp.test.mjs`.
