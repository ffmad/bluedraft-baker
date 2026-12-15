# Designing a material family

A family turns a working material recipe into a focused editor. All families use the same preview, numeric validation, recipe history, A/B comparison and exporter. A new family is data. It can introduce palettes, layers, linked controls and constraints expressible by the existing engine. New physical phenomena still need implementation and tests.

## Try it

From `tools/material`, follow [the browser setup](../web/README.md) to compile the Rust WebAssembly module. Then run

```sh
node web/build.mjs out/kiln.html --family families/kiln.json
node web/build.mjs out/upholstery.html --family families/velours.json
node web/build.mjs out/timber.html --family families/timber.json
node web/build.mjs out/grain.html --family families/pebbled-grain.json
```

Open a page offline and choose a preset. **Hold** the pattern seed to preserve the positions of features while exploring finishes. Hold a dial to protect it during **New variation**. Moving it yourself is still allowed. Use **Compare** to see the starting recipe at the same angle. **Reset** restores that preset. **Undo** also works across variations and preset changes.

**Recipe** downloads an ordinary `bluedraft.material-recipe`. The linked dial values are inferred from the recipe on reopening. Use the **Design** tab in the originating family to see them. A manual change that breaks a link appears as **Custom**. Variation leaves that group alone until you move its dial. Held controls are preferences for this session. **Bake maps** exports the full map set, masks, physical range, recipe and hashes. Opening the same JSON in the general model editor also works.

For a prepared model, select a material slot and use the top-bar **Open** button to apply the recipe. Use **Keep** before switching slots. Save the resulting **setup** alongside the original GLB, or export a study to contain both. If two looks are open, save each separately. The finish is baked from the original. The existing animation and untouched surfaces should survive.

## Pebbled grain

[Pebbled grain](pebbled-grain.json) is a manual starting point for embossed grips, upholstery or coated panels. Graphite, saddle and sea-glass share a 48 mm tile. **Grain size** sets a nominal 1.45–3.95 mm spacing. The raised faces, shoulders and narrow creases use the same seed and distortion. **Directional grain** adjusts the strength of a second grain across them. **Polish** changes the sheen independently of emboss depth.

Inspect a close-up and a grazing view. Compare a 1024 px panel with a wrapped finish on curves. A large wrapped part may need more atlas pixels to resolve the creases. The offline editor's saved resolution and the native export resolution are separate. For a high-resolution check, run `bluedraft-material finish my-grip.bdmaterial --res 2048 --out out/grip-2k`. Inspect the seams after changing the projection.

This family is opt-in. It does not enter the photo fitter's automatic shortlist. A [pattern check](../FITTING.md) can find missing detail while still allowing the wrong cell sizes, grain shape or material. Judge the actual piece under both lights before choosing it.

## What to encode

- Start with a physical observation, a working example and a counterexample. Describe what must stay fixed across edits. Include a unit, a characteristic scale, a likely failure and a view that would reveal it.
- Name controls after the decision a designer makes. In [Kiln](kiln.json), moving **Cell size** changes the crack centres and the adjacent pooled pigment together. Their shared field key and scale keep both registered. The secondary network recedes where the pigment pools. **Crazing** at zero removes all three. These cues approximate a fired glaze. They do not simulate kiln stress, optical depth or food safety.
- In [Upholstery](velours.json), rotation moves the pile, loose fibres and tips as a group. The ground weave stays fixed. A useful negative test requests fibres broader than their allowed spacing. In [Table finishes](timber.json), the same tree cut and pattern should survive a change of polish. The knots must stay put.
- Build a few intentionally different endpoints. Diagnose a weak result before tuning. For a ceramic surface that looks like stone, compare the silhouette, scale, gloss at grazing angles, line width, pigment, and the hierarchy of fine and coarse features. Check whether the issue is in the recipe, mapping or lighting. Changing a single dark crack cannot fix a geometric or projection error.

## Data contract

Use `format: bluedraft.material-family`, version 1. Provide a name, short guide, and a base recipe by built-in name or a complete inline recipe. The optional `add` array appends ordinary recipe layers in paint order. Use one to ten named dials with a label, optional tip and a nonempty `bind` table. Each path names one existing numeric channel. Supported forms are `base.roughness`, `layer-id.opacity` and `layer-id.field.scale_mm`, for example. The two endpoints are physical values at 0 and 100 percent. Reversed ranges are valid. Each path has one writer. Use continuous fields.

Each of two to ten presets provides a unique lowercase recipe name and one integer value per dial in order. Optional `paint` maps layer IDs or `base` to hex colours. Optional `seed` fixes layout. Files cannot inject programs, fetch resources or choose local paths. The builder checks every preset, individual endpoints, intermediate probes and all combinations of the extremes. The runtime checks actual intermediate values. The endpoint sweep alone does not prove every interior point.

## Review and reuse

Run `node --test web/family.test.mjs` and `MATERIAL_CLI=target/release/bluedraft-material node web/family-browser.mjs out/kiln.html out/kiln-check`. Supply the existing `MATERIAL_WASM` and `MATERIAL_PLAYWRIGHT` overrides if needed. Repeat on a different family. The browser check exercises each preset and one full variation export per page. It checks every binary and the expanded recipe against a fresh native render, including each mask. The manifest identifies the actual packager. Both packager versions and all other fields must agree.

Use a same-camera review on the intended part, in the full assembly and in motion. Preserve the old recipe and comparison until reviewed. A good Design Brain record would link a source revision, family, preset, controls, changed targets, measured checks, rejected alternative with a reason, images and an explicit approval state. This tool never writes into the Brain. A technical pass alone cannot supply an approval.
