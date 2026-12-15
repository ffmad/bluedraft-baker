# BlueDraft Baker

Turn an untextured GLB and a JSON or TOML recipe into a **textured, self-contained GLB**. BlueDraft Baker is a standalone Rust command-line tool for physically based rendering (PBR). It packs UVs, computes ambient occlusion, adds surface finishes and projects artwork into texture atlases on the CPU.

| Input · 10-part control dial | Output · one material, four maps |
|:---:|:---:|
| ![Unpainted control dial with a plain face](docs/before.png) | ![Baked blue dial with a spun finish, rubber grip, scale, orange pointer and green indicator](docs/after.png) |

Both views show the [same model](examples/dial.glb) under the same camera and lights. The [recipe](examples/dial.json) applies polymer and magnesium grain, draws the printed scale from a decal, and keeps the dial, grip and pointer separate for animation. Jolteon rendered the previews. Baker writes the GLB and texture maps.

[Quick start](#quick-start) · [Recipe guide](docs/recipes.md) · [CLI options](#cli-options) · [Benchmarks](BENCHMARKS.md) · [Troubleshooting](docs/recipes.md#troubleshooting)

## Quick start

You need Git, a current stable Rust toolchain with Cargo, and a C compiler for the default WebP encoder. Once built, the executable includes two material sets and runs without Python, Blender, a GPU, or a BlueDraft installation.

Run these commands in a terminal. The repository includes all inputs for the example.

```sh
git clone https://github.com/ffmad/bluedraft-baker.git
cd bluedraft-baker
cargo build --release --locked
./target/release/bluedraft-baker doctor --json

./target/release/bluedraft-baker bake \
  --in examples/dial.glb \
  --config examples/dial.json \
  --out out/dial.glb \
  --out-png out/dial-png.glb \
  --qa-dir out/maps
```

Open **`out/dial-png.glb`** in a glTF 2.0 viewer. Look for a printed arc of ticks and the orange pointer. The log reports how many texels received the scale and its density in pixels per millimetre.

| Output | Use |
|---|---|
| `out/dial.glb` | Compact model with embedded WebP maps. The viewer must support `EXT_texture_webp`. |
| `out/dial-png.glb` | Same geometry with embedded PNG maps for broad viewer compatibility. |
| `out/maps/` | Lossless `basecolor.png`, `normal.png`, `orm.png` and, for this example, `emissive.png`. ORM packs occlusion, roughness and metallic into red, green and blue. |

Try changing `styles.dial.base_srgb` in [dial.json](examples/dial.json) to `[0.63, 0.25, 0.10]` and run the bake again. The dial changes colour while the scale stays fixed.

### Install or build without libwebp

To put the command on your Cargo binary path, run `cargo install --path . --locked` from the checkout. To install directly from Git instead, run `cargo install --git https://github.com/ffmad/bluedraft-baker.git --locked bluedraft-baker`. The checkout is only needed for the examples and development.

| Build | WebP | PNG |
|---|---|---|
| `cargo build --release --locked` | Adjustable quality, default 90. Compiles libwebp from source. | Lossless |
| `cargo build --release --locked --no-default-features` | Lossless via Rust. Omit `webp_quality` when writing WebP. | Lossless |

Both builds use the platform linker. Run `bluedraft-baker doctor --json` to check the version, thread count, embedded plates and `webp_quality` capability. The same feature flag works with `cargo install`.

## Bake your own assembly

1. Export a static glTF 2.0 binary with triangles and a single embedded buffer. Give parts and materials meaningful names. For complex shapes, supply non-overlapping UVs on each primitive. Simple parts can use automatic box projection.
2. Start with [industrial-clean.json](examples/industrial-clean.json). Add named styles, external maps or decals using the [recipe guide](docs/recipes.md). Local paths are relative to the recipe.
3. Write to a **new** path. Inspect the PNG maps before adding animation, rigging, or geometry compression.

```sh
bluedraft-baker bake --in assembly.glb --config examples/industrial-clean.json \
  --out out/assembly.glb --no-webp --res 2048
```

**Keep the source GLB.** Baking repacks UV coordinates, replaces texture maps and normally merges parts. It reads material factors from the input. It does not copy existing textures, animation clips or the full node hierarchy. Skip this stage if you need to preserve a finished textured asset. See [moving parts](docs/recipes.md#moving-parts) for named layers, pivots and separate nodes.

## CLI options

```text
bluedraft-baker bake --in <raw.glb> --config <recipe.json|recipe.toml> --out <baked.glb> [OPTIONS]
```

| Option | Effect |
|---|---|
| `--in`, `--input` | Source GLB. Expand instances and decompress geometry first. |
| `--config`, `--materials` | Trusted local JSON or TOML recipe. |
| `--out`, `--output` | Primary output GLB. Parent directories are created automatically. |
| `--no-webp` | Embed PNG maps in the primary GLB. |
| `--out-png <path>` | Write an additional PNG-based GLB to a distinct path in the same bake. |
| `--qa-dir <dir>` | Save individual PNG maps. With several atlas groups, filenames include the group name. |
| `--res <pixels>`, `--resolution` | Override every square atlas width, including group overrides. Range 16–8192. |
| `--ao-dirs <count>` | Override the number of ambient occlusion samples. Default 48. |
| `--help`, `--version` | Show usage or version. Use `bake --help` for the bake arguments. |

The original flag-only invocation still works. Set `RAYON_NUM_THREADS` to cap CPU parallelism. For quick previews try `--res 512 --ao-dirs 12`.

## BlueDraft integration

BlueDraft builds can call Baker after assembly and before animation. Companion delegates local bakes to this executable. Either put `bluedraft-baker` on `PATH`, build it in a sibling `bluedraft-baker/` checkout, or set an absolute path in the shell that launches the client.

```sh
export BLUEDRAFT_BAKER="$PWD/target/release/bluedraft-baker"
```

Legacy script overrides take precedence. Check `BLUEDRAFT_BAKER_SCRIPT` and the project's `[build].baker_script` if a client still launches Python. A project can have its own separate post-processing steps.

## Performance

On an Apple M5 Pro with 15 CPU threads, a Pocket assembly with 4096 px and 2048 px atlases took **1.91 s** to bake to WebP, down from **15.55 s** in the Python and C pipeline. Median peak memory fell from 5,190 to 1,907 MiB. The [benchmark report](BENCHMARKS.md) covers six projects, file sizes, fidelity checks and measurement conditions.

## Development

```sh
cargo fmt --check
cargo test --locked
cargo test --locked --no-default-features
cargo clippy --locked --all-targets -- -D warnings
```

The [CLI tests](tests/cli.rs) run the executable in temporary directories with an empty `PATH`. They cover the quick start, atlas packing, generated UVs, repeatability, decals, material zones and invalid inputs. The [example sources](examples/README.md) explain how to rebuild the demo geometry and reproduce the previews.

## License

[GNU Affero General Public License v3.0](LICENSE)

### Predict atlas density

Set `"max_density_ratio": 2.5` in a recipe to opt into a pre-raster check. The planner groups parts by the output layer, split name and atlas, and divides occupied UV pixel area by world-space surface area before taking the square root. An over-budget plan gets one automatic repack weighted by UV occupancy, keeping the same atlas sizes and material emphasis. A second failure stops before shading. Independent or excluded materials and non-atlased geometry still need final GLB verification. Existing recipes without this key retain their packing.

```sh
bluedraft-baker bake --in raw.glb --config bake_config.json --out baked.glb --density-only
```

This prints a JSON line per attempted layout including the extreme primitives, pixels per metre and ratio. The required output path is left untouched.

### Iterating on several atlases

Use `bluedraft-baker bake --in raw.glb --config bake_config.json --no-webp --atlas-cache /path/to/private-cache --out baked.glb`. A parent build can also set `BLUEDRAFT_BAKER_CACHE` to an absolute directory. Leave it unset for a one-off build. The first bake does extra work to populate that directory. Removing it only costs the next bake time.

The cache stores encoded PNG sets for a trusted local project. Keep this directory outside your project and out of shared archives. The key includes all geometry (including other layers that can cast shadows), the baker executable, global settings, UV charts, resolved styles and decoded plate pixels. The compiler checks layout and density on each run. Corruption causes a fresh bake. Decals, WebP, dual exports and QA images bypass this cache.
