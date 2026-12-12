# Material recipes

[Back to BlueDraft Baker](../README.md) · [Working dial recipe](../examples/dial.json)

A recipe describes the finish of named parts and how much texture space each receives. Files ending in `.toml` use TOML. Other extensions use JSON. Use trusted files because recipes can reference local images and directories. Relative paths start at the recipe's directory.

## From a neutral model to a finish

On the [example GLB](../examples/dial.glb), this TOML gives the top of the dial a spun blue finish. Save it as `out/finish.toml` after the quick start.

```toml
preset = "industrial_clean"
res = 1024
noise_scale = 0.68
split_patterns = ["dial", "grip", "index"]

[styles.dial]
base_srgb = [0.24, 0.41, 0.52]
metallic = 0.78
grain = "spun"
grain_amp = 0.075
spun_axis = "y"
texel_weight = 2.0

[styles.grip]
base_srgb = [0.13, 0.19, 0.24]
metallic = 0.0
roughness = 0.52

[styles.grip.plate]
dir = "builtin:micro_pbt_polymer"
tile_m = 0.028
albedo_mode = "grain_multiply"
```

```sh
./target/release/bluedraft-baker bake --in examples/dial.glb \
  --config out/finish.toml --out out/finish.glb --no-webp
```

Only the dial and grip have overrides here. For the orange index, printed marks, magnesium base and status light, see [dial.json](../examples/dial.json).

### How a part gets its style

Baker reads each primitive's material factors, converts the input base colour from linear to sRGB, and applies overrides in this order.

1. `styles` entry for the glTF material name.
2. `styles` entry for the glTF node name.
3. Each matching `part_styles` node pattern, in recipe order. A value can be an inline object or a named style.

Later fields win. Merging is shallow, so a later `plate` replaces the entire earlier plate. Style names and `part_styles` globs are case-sensitive. Group, exclusion and split globs are case-insensitive. Prefer unique node names, especially for moving pieces.

```json
{
  "preset": "industrial_clean",
  "styles": {
    "rubber": { "base_srgb": [0.1, 0.12, 0.15], "roughness": 0.72, "metallic": 0 }
  },
  "part_styles": {
    "foot*": "rubber",
    "foot_front*": { "texel_weight": 2 }
  }
}
```

### Finish controls

| Style field | Meaning |
|---|---|
| `base_srgb` | RGB channels from 0 to 1, in display sRGB. |
| `metallic`, `roughness` | Scalar PBR factors from 0 to 1. The clean preset preserves input metallic factors. The default weathered finish softens highly metallic inputs unless `raw_metallic` is true or `metallic` is explicit. |
| `grain`, `grain_amp` | `bead` or `cast` for fine texture, `spun` for turned surfaces, `fresn` for the specialized emissive lens pattern. Amplitude controls normal variation. |
| `spun_center`, `spun_axis` | Optional centre in scene coordinates and axis `x`, `y` or `z`. The default axis is `y`. The spun finish also modulates roughness. |
| `wear`, `grime`, `dust`, `macro_mottle` | Edge exposure, cavity dirt, upward-facing dust and colour variation. Start near zero for clean hardware. Global `dust.strength` scales per-style dust. |
| `emissive` | RGB triplet for glowing areas. A nonzero contribution produces an emissive map. |
| `texel_weight` | Positive multiplier on the part's surface-area weighting during packing. Doubling the weight prioritizes area, without guaranteeing twice the linear resolution. |
| `team_paint` | Mark recolourable areas for a renderer that understands the optional mask. |

The `industrial_clean` preset reduces wear, sets grime and dust to zero by default and uses a 512 px occlusion buffer. Without it the defaults include stronger wear and dust. Set global `noise_scale` to control the spatial scale of procedural details and `wear_band` to tune edge width.

## Embedded and local materials

The executable embeds `builtin:micro_pbt_polymer` and `builtin:beadblasted_magnesium`. A plate is a set of tileable maps projected along three axes, weighted by the surface normal.

```json
{
  "styles": {
    "housing": {
      "plate": {
        "dir": "materials/brushed",
        "tile_m": 0.04,
        "albedo_mode": "grain_multiply",
        "albedo_blend": 0.4,
        "normal_scale": 0.5,
        "rough_blend": 0.55
      }
    }
  }
}
```

- A 40 mm repeat uses `tile_m = 0.04`. Supply metre-scale glTF coordinates.
- For discovery, place `albedo.png`, `normal.png` and `orm.png` in the directory. At least one map is required. PNG, JPEG and WebP are supported. Explicit `albedo`, `normal` and `orm` file paths on the plate override the matching map and resolve from the recipe directory.
- The default mixes in the albedo colour. `grain_multiply` uses its luminance variation to keep the part's tint. Plate normals contribute slopes. The plate's ORM **green channel** affects roughness. Baker calculates occlusion from geometry and metallic from the style and surface effects.

## Resolution, groups and occlusion

The default is one 2048 px square atlas. Split large assemblies into groups when an exterior or a display needs much more detail than the rest.

```json
{
  "atlas_groups": [
    { "name": "outside", "patterns": ["panel", "base", "dial*"], "res": 2048 },
    { "name": "other", "patterns": ["*"], "res": 512 }
  ],
  "exclude_from_atlas": ["screen"],
  "ao_dirs": 48,
  "ao_sm_res": 512,
  "ao_scope": "smart_layers",
  "interior_layers": ["electronics", "battery"]
}
```

- The first matching group wins. Unmatched parts go to the last group. Empty groups are skipped. Give groups distinct names for QA files such as `orm_outside.png`.
- Resolution precedence is `--res`, group `res`, group `size`, global `res`, then 2048. A CLI override sets every group to the same width. Increasing width from 1024 to 2048 quadruples the pixel count.
- `exclude_from_atlas` emits a separate material with constant factors. Use it for parts you will shade later. Original texture maps and optical shaders are not carried forward. Nodes marked `extras.bluedraft_ecad = true` are omitted from the baked geometry.
- `ao_dirs` sets direction count (1–512). `ao_sm_res` sets the projection buffer width (8–4096, default 280 outside the clean preset). The combined limit is `max(32, ao_dirs) × ao_sm_res² ≤ 268435456`. For cutaways, `smart_layers` restricts occluders for named interior parts or layers to that interior set. Exterior surfaces still use the full scene.
- `webp_quality` is an integer between 0 and 100, default 90 on builds with adjustable quality. Use `--no-webp` for a lossless PNG build.

## Decals

Use an RGBA raster with transparent space outside the ink. The [dial example](../examples/dial.json) pairs a named Sculta anchor in `asset.extras.sculta_decals` with `scale.png`. Rasterize SVG artwork before baking. A name without a matching anchor is skipped unless it has an inline placement.

For a GLB without anchors, specify an oriented box using metres in the assembled, Y-up glTF frame. This placement describes the top of the example's panel. Save the recipe next to the decal or adjust its path.

```json
{
  "preset": "industrial_clean",
  "decals": [{
    "name": "dial_marks",
    "map": "scale.png",
    "preset": "silkscreen",
    "target_part": "panel",
    "at": [0, 0.0182, 0],
    "normal": [0, 1, 0],
    "up": [0, 0, -1],
    "size": [0.074, 0.074, 0.0004]
  }]
}
```

`at` is the centre. `normal` points outward and `up` points toward the top of the artwork. `size` gives full width, height and projection depth. Use `target_part`, `target_layer` or `target_material` to restrict receivers by exact name. `min_ndot` defaults to 0.55 and filters faces by alignment.

Choose `silkscreen` for printed ink or `foil_sticker` for a sticker with edge relief. Optional `roughness`, `metallic` and `scuff` control the finish. Baker normally gives a planar receiving face a separate chart with `decal_face_boost` of 4.5. Set `planar_decal_uv` to false to skip that step.

Check the printed texel count for each decal. The result also records `asset.extras.baked_decals` with `px_per_mm` and `px_size` when measurable. Missing density or zero painted texels merits checking the target, projection and artwork alpha.

## Moving parts

By default Baker groups geometry by output material under a single mesh. Use `split_patterns` to keep individual mesh names and `group_mode` to retain layer nodes for animation.

```json
{
  "group_mode": "layers",
  "layers": ["body", "dial_pivot"],
  "split_patterns": ["dial", "index", "button_*"],
  "preserve_layer_transforms": true,
  "preserve_input_extras": true
}
```

- Use exact layer node names from the input. For all named parts set `split_patterns` to `["*"]`. Parts sharing a name in a group will merge.
- `preserve_layer_transforms` keeps selected layer frames relative to the root. Other intermediate parents are flattened. Separate mesh names alone do not reconstruct original pivots. Check the resulting origins and transforms.
- `preserve_input_extras` carries metadata for the asset, single root, retained layers and split nodes. Baker replaces the source decal anchor list with bake records. Use `node_extras` to add root metadata.
- By default the model's lowest point moves to Y = 0 unless layer transforms are preserved. Set `ground_y0` to false to disable that translation explicitly.
- Run Baker on the static assembly, then add animation (for example with `bluedraft animate`), rig and compress as needed. Existing animation clips are dropped. Skins, morph targets, GPU instancing and compressed geometry require earlier preparation.

## Optional paint masks

`team_mask` defaults to `none`. In `baseColorAlpha` mode the base colour alpha channel encodes recolourable paint coverage. In `splitZones` mode materials are separated into paint, fixed hardware and emissive zones. Declare `team_paint: true` on the intended styles. Consumers must implement the custom material extras such as `wzPlayerMask`. Generic glTF viewers show the base colours.

## Troubleshooting

| Symptom | First check |
|---|---|
| Viewer shows geometry without textures | Open the `--out-png` version to check support for `EXT_texture_webp`. |
| Overlapping patterns or blank faces | Provide unique, non-overlapping `TEXCOORD_0` for complex parts. The box fallback can overlap on concave shapes. Missing normals and tangents are generated. |
| An override seems ignored | Compare the node and material names including case. Check the order of matching patterns. Unknown recipe fields can be ignored. |
| No scale or label appears | Check the anchor name and target part, map path, alpha, facing normal and depth. See [Decals](#decals). |
| Interior looks too dark | Use `smart_layers` and verify the interior layer names. |
| Bake consumes too much memory | Lower atlas resolution and `ao_sm_res` first. Split large assemblies into groups. A 4096 px production bake used about 1.9 GiB on the [benchmark machine](../BENCHMARKS.md). |
| Output lost node structure or textures | Return to the original GLB. See [Moving parts](#moving-parts) before baking again. |
