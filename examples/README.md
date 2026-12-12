# Bake the control dial

The [quick start](../README.md#quick-start) uses three files. You can run it from a checkout with just the Baker executable.

| File | What to inspect |
|---|---|
| [dial.glb](dial.glb) | Untextured 80 mm enclosure with ten named parts and a `scale` anchor on the top panel. |
| [dial.json](dial.json) | Material styles, weighted texel allocation, parts kept separate, and a single silkscreen decal. |
| [scale.png](scale.png) | Transparent artwork for the dial graduations. The recipe resolves it relative to itself. |

To use a neutral preset on another GLB, start with [industrial-clean.json](industrial-clean.json). It has no dependencies on this model.

## Inspect the result

The quick start emits one 1024 px atlas set. The blue top, grip and orange pointer are separate meshes named `dial`, `grip` and `index`. The remaining parts share `volume_main`. One material references four images. Check the log for a nonzero texel count for `scale`. The output GLB records the scale's part and pixel density in `asset.extras.baked_decals`.

Try changing `texel_weight` on `dial`, then compare `out/maps/basecolor.png` and the scale's density. Both compete for space in the same atlas. Use `--res 2048` to increase the total budget.

## Optional source rebuild

The original geometry and artwork are included for editing. Run the following commands from the repository root if you have Sculta 0.4.6 and Jolteon with GPU support.

1. Regenerate the geometry with `sculta eval --strict --scene --out examples/dial.glb examples/dial.sculta`. The [Sculta file](dial.sculta) uses millimetres. Export converts to glTF metres and Y-up.
2. If editing [scale.svg](scale.svg), export it as a transparent 1024 × 1024 PNG named `examples/scale.png`. Keep the transparent area around the tick marks so they stay aligned with the knob.
3. Run the [quick start](../README.md#quick-start) again to refresh `out/dial-png.glb`.
4. Render the pair below. The two scenes share a camera and lights. The first excludes the hidden underside foot from the visibility check. The second uses the PNG version of the bake.

```sh
jolteon eval examples/before.jolt --backend gpu --out out/before.png
jolteon eval examples/after.jolt --backend gpu --out out/after.png
```
