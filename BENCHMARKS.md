# BlueDraft Baker performance

On this Apple M5 Pro, the Rust release baked the production Pocket project with a 4096 px exterior and 2048 px interior in **1.91 s**. The previous Python pipeline with its compiled C kernels took **15.55 s**. Both wrote WebP at quality 90.

## Full bakes

Each time includes starting a fresh process, reading the raw GLB and recipe, packing UVs, baking all maps and decals, encoding and writing the final GLB. A run never reuses baked output. The memory columns are the median peak resident set size reported by macOS for the baker process, in MiB.

| Project | Atlas width (px) | Format | Python + C | Rust | Speedup | Before MiB | After MiB | GLB size change |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Rangefinder | 1024 | WebP | 0.822 s | 0.128 s | 6.41× | 618 | 181 | +0.001% |
| Chronograph | 1024 | WebP | 1.179 s | 0.200 s | 5.91× | 843 | 190 | -0.001% |
| CO₂ sensor | 1024 | WebP | 0.950 s | 0.123 s | 7.72× | 546 | 167 | +0.023% |
| Pocket | 1024 + 1024 | WebP | 2.396 s | 0.345 s | 6.95× | 1136 | 338 | +0.000% |
| Swatch | 1024 | WebP | 1.378 s | 0.212 s | 6.50× | 768 | 191 | +0.001% |
| TP7 recorder | 1024 | WebP | 1.409 s | 0.170 s | 8.30× | 941 | 215 | +0.005% |
| CO₂ sensor | 2048 | WebP | 2.833 s | 0.351 s | 8.06× | 1704 | 452 | +0.034% |
| CO₂ sensor | 4096 | WebP | 11.122 s | 1.244 s | 8.94× | 3812 | 1605 | -0.001% |
| Pocket | 4096 + 2048 | WebP | 15.545 s | 1.906 s | 8.15× | 5190 | 1907 | +0.010% |
| CO₂ sensor | 1024 | PNG | 0.982 s | 0.090 s | 10.96× | 544 | 162 | +11.546% |
| Pocket | 1024 + 1024 | PNG | 2.344 s | 0.264 s | 8.88× | 1136 | 342 | +5.818% |
| CO₂ sensor | 4096 | PNG | 10.502 s | 0.668 s | 15.73× | 4582 | 1468 | +20.699% |
| Pocket | 4096 + 2048 | PNG | 15.195 s | 1.040 s | 14.61× | 5134 | 1757 | +13.132% |

The WebP files differ in size by less than 0.04%. The Rust PNG encoder prioritizes fast iteration. It can write larger lossless files, especially for the 4096 px sensor.

## Method

- Measured on macOS, Apple M5 Pro, 15 logical CPUs, 24 GiB unified memory. Rust 1.100.1, `cargo build --release --locked`, default features and 15 Rayon threads. The v0.1.0 baseline used Python 3.13.17, NumPy 2.5.4, Pillow 13.0.0, SciPy distance transforms and its optimized native C kernels.
- Five paired runs for each 1024 px WebP case and three paired runs for each other case. The two executables ran serially, alternating which ran first. Each entry is a median. Speedup divides the median elapsed times before rounding. Compilation and package installation are excluded.
- One additional 1024 px sensor run with an empty v0.1 kernel cache, including the C build, took 1.338 s. The prebuilt Rust CLI took 0.136 s. These are single observations and excluded from the table.
- The six inputs came from existing Companion projects. For the smaller comparisons, both implementations received the same copy of each recipe with the top-level and group resolutions set to the test size. The 4096 px rows use the original project recipes. Decal maps, materials, AO and geometry were held constant. No extra QA maps or duplicate outputs were requested in timed runs.
- For a local comparison use the commands below on the same raw input. Use fresh output filenames and warm the old kernel once before timing. The six project assets are local fixtures and are not bundled in the crate.

```sh
"$OLD_BAKER" bake --in raw.glb --config bake_config.json --out old.glb
target/release/bluedraft-baker bake --in raw.glb --config bake_config.json --out new.glb
```

Add `--no-webp` to both commands for PNG. These timings cover the Baker stage only. They exclude CAD modeling, optional project scripts, texture verification and publishing.

## Fidelity checks

Across the six 1024 px PNG comparisons, vertex positions, index buffers, packed UVs, scene topology and the 40 emitted decal records matched exactly. There were 42 recipe entries. Both versions emitted 12 of the 14 Pocket entries. The two unused PCB entries have no matching anchors in the raw GLB. Vertex normals and tangents matched to an absolute tolerance of 0.00001. The maximum absolute error in base color was 2 out of 255. Each of the 22 decoded maps averaged less than 0.002 levels of absolute error per channel. Some pixels differ at occlusion boundaries and the lossy WebP encodings also differ.

The Khronos glTF validator found zero errors and zero warnings in the six 1024 px PNG bakes and the 4096 px WebP and PNG outputs for both Pocket and the sensor. Pocket also passed strict texture verification after its own optics step, with the same 14 pivots and 15 animation clips as the baseline.
