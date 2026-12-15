//! Exercise the shipped binary in an empty working directory with no PATH.
//! All fixtures (including the UV-less glTF panel) are generated from scratch.
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Case(PathBuf);
impl Drop for Case {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl Case {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("bd-baker {name}-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
    fn write(&self, name: &str, data: impl AsRef<[u8]>) {
        fs::write(self.0.join(name), data).unwrap();
    }
    fn panel(&self, nodes: Value) {
        let mut data: Vec<u8> = [
            -0.1_f32, -0.1, 0., 0.1, -0.1, 0., 0.1, 0.1, 0., -0.1, 0.1, 0.,
        ]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
        data.extend([0u16, 1, 2, 0, 2, 3].into_iter().flat_map(u16::to_le_bytes));
        let mut j=serde_json::to_vec(&json!({
            "asset":{"version":"2.0","extras":{"sculta_unit":"mm"}},"scene":0,"scenes":[{"nodes":[0]}],"nodes":nodes,
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0}]}],
            "materials":[{"name":"plastic"}],"buffers":[{"byteLength":60}],
            "bufferViews":[{"buffer":0,"byteLength":48},{"buffer":0,"byteOffset":48,"byteLength":12}],
            "accessors":[
                {"bufferView":0,"componentType":5126,"type":"VEC3","count":4,"min":[-0.1,-0.1,0],"max":[0.1,0.1,0]},
                {"bufferView":1,"componentType":5123,"type":"SCALAR","count":6}
            ]
        })).unwrap();
        while !j.len().is_multiple_of(4) {
            j.push(b' ');
        }
        let mut bytes = b"glTF".to_vec();
        for n in [2, (28 + j.len() + data.len()) as u32, j.len() as u32] {
            bytes.extend(n.to_le_bytes());
        }
        bytes.extend(b"JSON");
        bytes.extend(j);
        bytes.extend((data.len() as u32).to_le_bytes());
        bytes.extend(b"BIN\0");
        bytes.extend(data);
        self.write("panel.glb", bytes);
    }
    fn run(&self, args: &[&str], threads: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_bluedraft-baker"))
            .args(args)
            .current_dir(&self.0)
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", threads)
            .output()
            .unwrap()
    }
    fn ok(&self, args: &[&str]) -> String {
        let out = self.run(args, "2");
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    }
    fn read(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap()
    }
    fn inspect(&self, name: &str, size: u32, webp: bool) -> Value {
        let bytes = self.read(name);
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            bytes.len()
        );
        if !webp {
            gltf::Gltf::from_slice(&bytes).unwrap();
        }
        let g = gltf::binary::Glb::from_slice(&bytes).unwrap();
        let j: Value = serde_json::from_slice(&g.json).unwrap();
        let bin = g.bin.unwrap();
        assert_eq!(j["extensionsRequired"][0] == "EXT_texture_webp", webp);
        for image in j["images"].as_array().unwrap() {
            let view = &j["bufferViews"][image["bufferView"].as_u64().unwrap() as usize];
            let i = view["byteOffset"].as_u64().unwrap() as usize;
            let n = view["byteLength"].as_u64().unwrap() as usize;
            let data = &bin[i..i + n];
            assert_eq!(
                image["mimeType"],
                if webp { "image/webp" } else { "image/png" }
            );
            let map = image::load_from_memory(data).unwrap();
            assert_eq!((map.width(), map.height()), (size, size));
        }
        j
    }
}

#[test]
fn standalone_diagnostics() {
    let c = Case::new("diagnostics");
    let j: Value = serde_json::from_str(&c.ok(&["doctor", "--json"])).unwrap();
    assert_eq!(j["ready"], true);
    assert_eq!(j["kernel"], "rust");
    assert!(j["metal_ao"].is_boolean());
    assert_eq!(j["webp_quality"], cfg!(feature = "webp-quality"));
    assert_eq!(j["plates"].as_array().unwrap().len(), 2);
    assert!(c
        .ok(&["--version"])
        .contains(j["version"].as_str().unwrap()));
}

#[test]
fn builtin_texture_dual_output_and_automatic_uvs() {
    let c = Case::new("builtin");
    c.panel(json!([{"name":"panel","mesh":0}]));
    c.write(
        "recipe.json",
        json!({"preset":"industrial_clean","ao_dirs":4,"ao_sm_res":64,
            "styles":{"plastic":{"plate":{"dir":"builtin:micro_pbt_polymer"}}}
        })
        .to_string(),
    );
    c.ok(&[
        "bake",
        "--input",
        "panel.glb",
        "--materials",
        "recipe.json",
        "--output",
        "web.glb",
        "--out-png",
        "plain.glb",
        "--resolution",
        "128",
        "--qa-dir",
        "qa",
    ]);
    let a = c.inspect("web.glb", 128, true);
    let b = c.inspect("plain.glb", 128, false);
    for key in ["nodes", "meshes", "materials", "accessors"] {
        assert_eq!(a[key], b[key]);
    }
    let attrs = &a["meshes"][0]["primitives"][0]["attributes"];
    for attr in ["NORMAL", "TANGENT", "TEXCOORD_0"] {
        assert!(attrs[attr].is_number());
    }
    assert_eq!(a["images"].as_array().unwrap().len(), 3);
    for name in ["basecolor", "normal", "orm"] {
        let img = image::open(c.0.join(format!("qa/{name}.png")))
            .unwrap()
            .into_rgb8();
        assert!(img.pixels().any(|px| px != img.get_pixel(64, 64)));
    }
}

#[test]
fn legacy_flags_toml_and_repeatable_thread_counts() {
    let c = Case::new("toml");
    c.panel(json!([{"name":"panel","mesh":0}]));
    c.write("materials.toml","res=128\nao_dirs=4\nao_sm_res=64\n[styles.panel.plate]\ndir='builtin:beadblasted_magnesium'\n");
    let args = [
        "--in",
        "panel.glb",
        "--config",
        "materials.toml",
        "--out",
        "new folder/test.glb",
        "--no-webp",
    ];
    c.ok(&args);
    c.inspect("new folder/test.glb", 128, false);
    let before = c.read("new folder/test.glb");
    let out = c.run(&args, "1");
    assert!(out.status.success(), "{out:?}");
    assert_eq!(before, c.read("new folder/test.glb"));
}

#[test]
fn split_layers_keep_transforms_and_extras_and_exclude_displays() {
    let c = Case::new("layers");
    c.panel(json!([
        {"name":"unit","children":[1],"translation":[1,2,3],"extras":{"unit":true}},
        {"name":"housing","translation":[0,0,1],"children":[2,3,4],"extras":{"layer":true}},
        {"name":"button","mesh":0,"extras":{"joint":"x"}},
        {"name":"screen","mesh":0,"translation":[1,0,0]},
        {"name":"pcb","mesh":0,"extras":{"bluedraft_ecad":true}}
    ]));
    c.write(
        "recipe.json",
        json!({"group_mode":"layers","layers":["housing"],"ao_dirs":4,"ao_sm_res":64,
            "split_patterns":["but*"],"exclude_from_atlas":["screen"],"preserve_input_extras":true,
            "preserve_layer_transforms":true,"node_extras":{"config":123},
            "atlas_groups":[{"name":"case","res":1024}],"styles":{"screen":{"emissive":[0,1,0]}}
        })
        .to_string(),
    );
    c.ok(&[
        "bake",
        "--in",
        "panel.glb",
        "--config",
        "recipe.json",
        "--out",
        "result.glb",
        "--no-webp",
        "--res",
        "96",
    ]);
    let j = c.inspect("result.glb", 96, false);
    let nodes = j["nodes"].as_array().unwrap();
    let node = |name: &str| nodes.iter().find(|n| n["name"] == name).unwrap();
    assert_eq!(node("unit")["translation"], json!([1, 2, 3]));
    assert_eq!(node("unit")["extras"], json!({"unit":true,"config":123}));
    assert_eq!(node("housing")["translation"], json!([0, 0, 1]));
    assert_eq!(node("button")["extras"]["joint"], "x");
    assert_eq!(j["asset"]["extras"]["sculta_unit"], "mm");
    assert_eq!(j["materials"][1]["name"], "ExcludedPBR_screen");
    assert_eq!(j["meshes"].as_array().unwrap().len(), 2);
    assert_eq!(j["accessors"][0]["count"], 4);
}

#[test]
fn projected_ink_cuts_the_paint_mask() {
    let c = Case::new("decal");
    c.panel(json!([{"name":"panel","mesh":0}]));
    image::RgbaImage::from_pixel(16, 16, image::Rgba([255, 0, 0, 255]))
        .save(c.0.join("ink.png"))
        .unwrap();
    c.write("recipe.json",json!({"res":128,"ao_dirs":4,"ao_sm_res":64,"team_mask":"baseColorAlpha",
        "ground_y0":false,"styles":{"plastic":{"team_paint":true,"base_srgb":[0,0,1]}},
        "decals":[{"name":"ink","map":"ink.png","preset":"silkscreen","at":[0,0,0],"normal":[0,0,1],"up":[0,1,0],"size":[0.05,0.05,0.01]}]
    }).to_string());
    c.ok(&[
        "--in",
        "panel.glb",
        "--config",
        "recipe.json",
        "--out",
        "result.glb",
        "--no-webp",
        "--qa-dir",
        "maps",
    ]);
    let j = c.inspect("result.glb", 128, false);
    let stamp = &j["asset"]["extras"]["baked_decals"][0];
    assert_eq!(stamp["name"], "ink");
    assert!(stamp["px_per_mm"].as_f64().unwrap() > 0.1);
    assert_eq!(
        j["materials"][0]["extras"]["wzPlayerMask"],
        "baseColorAlpha"
    );
    let base = image::open(c.0.join("maps/basecolor.png"))
        .unwrap()
        .into_rgba8();
    assert!(base.pixels().filter(|p| p.0 == [255, 0, 0, 0]).count() > 100);
    assert!(base.pixels().filter(|p| p[2] > 100 && p[3] > 100).count() > 100);
}

#[test]
fn rejects_invalid_inputs_without_overwriting_existing_output() {
    let c = Case::new("errors");
    c.panel(json!([{"name":"panel","mesh":0}]));
    let args = [
        "--in",
        "panel.glb",
        "--config",
        "recipe.json",
        "--out",
        "previous.glb",
        "--no-webp",
    ];
    c.write("previous.glb", b"previous");
    for cfg in [
        json!({"res":0}),
        json!({"res":100000}),
        json!({"ao_dirs":0}),
        json!({"ao_sm_res":1}),
        json!({"atlas_groups":[{"name":"../escape"}]}),
        json!({"res":64,"styles":{"plastic":{"plate":{"dir":"builtin:unknown"}}}}),
    ] {
        c.write("recipe.json", cfg.to_string());
        let out = c.run(&args, "1");
        assert!(!out.status.success());
        assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked"));
    }
    c.write("recipe.json", "{}");
    c.write("panel.glb", "not a glb");
    assert!(!c.run(&args, "1").status.success());
    assert_eq!(c.read("previous.glb"), b"previous");
}

#[test]
fn independent_atlases_and_zones_keep_their_texture_indices() {
    let c = Case::new("multi");
    c.panel(json!([
        {"name":"device","children":[1,2,3]},
        {"name":"housing","mesh":0},{"name":"trim","mesh":0,"translation":[1,0,0]},
        {"name":"indicator","mesh":0,"translation":[0,1,0]}
    ]));
    c.write("config.json",json!({"res":96,"ao_dirs":8,"ao_sm_res":64,"team_mask":"splitZones",
        "team_blend":"nativeGrainMerge","styles":{"housing":{"team_paint":true},"indicator":{"emissive":[0,1,0]}},
        "atlas_groups":[{"name":"shell","patterns":["housing","trim"]},{"name":"lights","patterns":["*"]}]
    }).to_string());
    c.ok(&[
        "bake",
        "--in",
        "panel.glb",
        "--config",
        "config.json",
        "--out",
        "result.glb",
        "--no-webp",
    ]);
    let j = c.inspect("result.glb", 96, false);
    let prims = j["meshes"][0]["primitives"].as_array().unwrap();
    assert_eq!(
        prims
            .iter()
            .map(|p| p["material"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        vec![0, 1, 5]
    );
    let mats = &j["materials"];
    assert_eq!(mats[0]["extras"]["wzPlayerBlend"], "nativeGrainMerge");
    assert!(mats[1].get("extras").is_none());
    assert_eq!(
        mats[5]["pbrMetallicRoughness"]["baseColorTexture"]["index"],
        3
    );
    assert_eq!(mats[5]["emissiveTexture"]["index"], 6);
}

#[test]
fn quick_start_bakes_the_shipped_dial() {
    let c = Case::new("quick start");
    let examples = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let stdout = c.ok(&[
        "bake",
        "--in",
        examples.join("dial.glb").to_str().unwrap(),
        "--config",
        examples.join("dial.json").to_str().unwrap(),
        "--out",
        "out/dial.glb",
        "--out-png",
        "out/dial-png.glb",
        "--qa-dir",
        "out/maps",
    ]);
    assert!(stdout.contains("[main] scale: ") && !stdout.contains("scale: 0 texels"));
    let webp = c.inspect("out/dial.glb", 1024, true);
    let png = c.inspect("out/dial-png.glb", 1024, false);
    assert_eq!(webp["nodes"], png["nodes"]);
    assert_eq!(png["images"].as_array().unwrap().len(), 4);
    let mark = &png["asset"]["extras"]["baked_decals"][0];
    assert_eq!(mark["part"], "panel");
    assert!(mark["px_per_mm"].as_f64().unwrap() > 1.);
    for name in ["dial", "grip", "index"] {
        assert!(png["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|node| { node["name"] == name && node["mesh"].is_number() }));
    }
    for map in ["basecolor", "normal", "orm", "emissive"] {
        let path = c.0.join(format!("out/maps/{map}.png"));
        assert_eq!(image::image_dimensions(path).unwrap(), (1024, 1024));
    }
}

#[test]
fn optical_khr_extensions_and_direct_planar_cylindrical_maps() {
    let c = Case::new("optical_direct");
    c.panel(json!([
        {"name":"root","children":[1,2,3]},
        {"name":"frosted_lens","mesh":0},
        {"name":"faceplate","mesh":0,"translation":[0.4,0,0]},
        {"name":"led_ring","mesh":0,"translation":[-0.4,0,0]}
    ]));
    image::RgbImage::from_pixel(64, 32, image::Rgb([220, 40, 10]))
        .save(c.0.join("face.png"))
        .unwrap();
    image::RgbImage::from_pixel(32, 16, image::Rgb([30, 140, 255]))
        .save(c.0.join("led.png"))
        .unwrap();
    c.write(
        "recipe.json",
        json!({
            "preset": "industrial_clean",
            "res": 64,
            "ao_dirs": 4,
            "ao_sm_res": 32,
            "split_patterns": ["*"],
            "part_styles": {
                "frosted_lens": {
                    "base_srgb": [0.95, 0.96, 0.98],
                    "alpha": 0.42,
                    "alpha_mode": "BLEND",
                    "metallic": 0.0,
                    "roughness": 0.28,
                    "ior": 1.54,
                    "specular": 0.55
                },
                "faceplate": {
                    "base_color_map": "face.png",
                    "metallic": 0.72,
                    "roughness": 0.34,
                    "uv_projection": { "mode": "planar", "axis": "z", "normal_min": 0.3 }
                },
                "led_ring": {
                    "base_color_map": "led.png",
                    "emissive_map": "led.png",
                    "emissive": [1.0, 1.0, 1.0],
                    "emissive_strength": 2.6,
                    "metallic": 0.0,
                    "roughness": 0.16,
                    "uv_projection": { "mode": "cylindrical", "axis": "y", "phase_deg": 45.0 }
                }
            }
        })
        .to_string(),
    );
    c.ok(&[
        "bake",
        "--in",
        "panel.glb",
        "--config",
        "recipe.json",
        "--out",
        "out.glb",
        "--out-png",
        "out_png.glb",
    ]);
    let bytes = c.read("out_png.glb");
    gltf::Gltf::from_slice(&bytes).unwrap();
    let g = gltf::binary::Glb::from_slice(&bytes).unwrap();
    let j: Value = serde_json::from_slice(&g.json).unwrap();
    let exts = j["extensionsUsed"].as_array().unwrap();
    for required in [
        "KHR_materials_ior",
        "KHR_materials_specular",
        "KHR_materials_emissive_strength",
    ] {
        assert!(
            exts.iter().any(|e| e == required),
            "Missing {required} in {exts:?}"
        );
    }
    let mats = j["materials"].as_array().unwrap();
    assert_eq!(mats.len(), 3);
    let lens = mats
        .iter()
        .find(|m| m["name"] == "ExcludedPBR_frosted_lens")
        .unwrap();
    assert_eq!(lens["alphaMode"], "BLEND");
    assert!(
        (lens["pbrMetallicRoughness"]["baseColorFactor"][3]
            .as_f64()
            .unwrap()
            - 0.42)
            .abs()
            < 1e-4
    );
    assert!(
        (lens["extensions"]["KHR_materials_ior"]["ior"]
            .as_f64()
            .unwrap()
            - 1.54)
            .abs()
            < 1e-4
    );
    let led = mats
        .iter()
        .find(|m| m["name"] == "ExcludedPBR_led_ring")
        .unwrap();
    assert!(
        (led["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"]
            .as_f64()
            .unwrap()
            - 2.6)
            .abs()
            < 1e-4
    );
    assert_eq!(
        led["pbrMetallicRoughness"]["baseColorTexture"]["index"], led["emissiveTexture"]["index"],
        "Shared base_color_map and emissive_map should deduplicate image embedding"
    );
    // Cylindrical LED map uses repeat-S sampler (index 1)
    let led_tex = led["emissiveTexture"]["index"].as_u64().unwrap() as usize;
    assert_eq!(j["textures"][led_tex]["sampler"], 1);
    assert_eq!(j["samplers"][1]["wrapS"], 10497);
    // Only 2 unique images embedded (face.png + led.png)
    assert_eq!(j["images"].as_array().unwrap().len(), 2);
}

#[test]
fn density_check_uses_output_groups_and_never_writes_a_failed_bake() {
    let c = Case::new("density");
    c.panel(
        json!([{"name":"root","children":[1,2]},{"name":"left","mesh":0},
        {"name":"right","mesh":0,"translation":[0.4,0.,0.]}]),
    );
    c.write(
        "recipe.json",
        json!({"max_density_ratio":1.5,"atlas_groups":[
        {"name":"large","patterns":["left"],"res":512},
        {"name":"small","patterns":["*"],"res":64}]})
        .to_string(),
    );
    c.write("keep.glb", "untouched");
    let args = [
        "bake",
        "--in",
        "panel.glb",
        "--config",
        "recipe.json",
        "--out",
        "keep.glb",
    ];
    let failure = c.run(&args, "2");
    assert!(!failure.status.success());
    assert!(
        String::from_utf8_lossy(&failure.stderr).contains("before rasterization"),
        "{failure:?}"
    );
    assert!(!String::from_utf8_lossy(&failure.stdout).contains("Rasterized"));
    c.write(
        "recipe.json",
        r#"{"split_patterns":["*"],"max_density_ratio":1.1}"#,
    );
    let info = c.ok(&[&args[..], &["--density-only"]].concat());
    assert!(info.contains("\"atlased_primitives\":2"), "{info}");
    assert_eq!(c.read("keep.glb"), b"untouched");
}

#[test]
fn local_png_cache_is_scoped_checked_and_replayable() {
    let c = Case::new("atlas-cache");
    let shape = |x: f64| json!([{"name":"kit","children":[1,2]},{"name":"base","mesh":0},{"name":"rim","mesh":0,"translation":[x,0,0]}]);
    c.panel(shape(1.));
    let mut cfg = json!({"res":96,"ao_dirs":4,"ao_sm_res":64,"styles":{"base":{"plate":{"albedo":"coat.png"}},"rim":{"emissive":[0,1,0]}},"atlas_groups":[{"name":"A","patterns":["base"]},{"name":"B","patterns":["rim"]}]});
    let coat = |v| {
        image::RgbImage::from_pixel(8, 8, image::Rgb([v, 63, 82]))
            .save(c.0.join("coat.png"))
            .unwrap()
    };
    coat(20);
    let compare = |v: &Value, hits: usize| {
        c.write("cache.json", v.to_string());
        let args = [
            "bake",
            "--in",
            "panel.glb",
            "--config",
            "cache.json",
            "--out",
            "result.glb",
            "--no-webp",
        ];
        c.ok(&args);
        let reference = c.read("result.glb");
        let mut cached = args.to_vec();
        cached.extend(["--atlas-cache", "store"]);
        let output = c.ok(&cached);
        assert_eq!(output.matches("Atlas cache hit").count(), hits, "{output}");
        assert!(c.read("result.glb") == reference)
    };
    compare(&cfg, 0);
    compare(&cfg, 2);
    let file = fs::read_dir(c.0.join("store"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let mut corrupt = fs::read(&file).unwrap();
    corrupt[80] ^= 4;
    fs::write(file, corrupt).unwrap();
    compare(&cfg, 1);
    coat(234);
    compare(&cfg, 1);
    cfg["styles"]["rim"]["emissive"] = json!([1, 0, 0]);
    compare(&cfg, 1);
    cfg["ao_dirs"] = json!(8);
    compare(&cfg, 0);
    c.panel(shape(1.2));
    compare(&cfg, 0);
    compare(&cfg, 2);
}

#[test]
fn editing_distant_group_preserves_cache_hit_on_untouched_group() {
    let c = Case::new("atlas-cache-incremental");
    // Three well-separated groups inside a fixed outer span (`diag ~ 21`):
    // `left` at x=0, `mid` at x=10, `right` at x=20 (`ao_pad ~ 5.25`).
    // Moving `mid` slightly (10.0 -> 10.4) keeps `left` and `right` completely outside `mid`'s
    // AO neighborhood while preserving global `scene.diag` — so A and C hit cache (2 hits), B rebuilds!
    let make = |mid_x: f64| {
        json!([
            {"name":"kit","children":[1,2,3]},
            {"name":"left","mesh":0,"translation":[0.0,0,0]},
            {"name":"mid","mesh":0,"translation":[mid_x,0,0]},
            {"name":"right","mesh":0,"translation":[20.0,0,0]}
        ])
    };
    c.panel(make(10.0));
    let cfg = json!({
        "res": 64,
        "ao_dirs": 8,
        "ao_sm_res": 48,
        "atlas_groups": [
            {"name":"A","patterns":["left"]},
            {"name":"B","patterns":["mid"]},
            {"name":"C","patterns":["right"]}
        ]
    });
    c.write("cfg.json", cfg.to_string());
    let base_args = [
        "bake",
        "--in",
        "panel.glb",
        "--config",
        "cfg.json",
        "--out",
        "out.glb",
        "--no-webp",
        "--atlas-cache",
        "store",
    ];
    let cold = c.ok(&base_args);
    assert_eq!(cold.matches("Atlas cache hit").count(), 0, "{cold}");
    let warm = c.ok(&base_args);
    assert_eq!(warm.matches("Atlas cache hit").count(), 3, "{warm}");

    c.panel(make(10.4));
    let inc = c.ok(&base_args);
    assert_eq!(
        inc.matches("Atlas cache hit").count(),
        2,
        "untouched distant atlas groups A & C must hit cache when mid changes: {inc}"
    );
    let inc_glb = c.read("out.glb");
    c.ok(&[
        "bake",
        "--in",
        "panel.glb",
        "--config",
        "cfg.json",
        "--out",
        "cold.glb",
        "--no-webp",
    ]);
    assert_eq!(inc_glb, c.read("cold.glb"), "incremental cache output must match cold bake byte-for-byte");
}

#[test]
fn metal_gpu_and_cpu_fallback_parity() {
    let c = Case::new("metal-parity");
    // Multi-panel occluded assembly: horizontal base + upright back wall + canopy overhang.
    c.panel(json!([
        {"name":"rig","children":[1,2,3]},
        {"name":"deck","mesh":0,"rotation":[-0.7071068,0,0,0.7071068],"translation":[0,0.0,0]},
        {"name":"wall","mesh":0,"translation":[0,0.1,-0.1]},
        {"name":"canopy","mesh":0,"rotation":[0.7071068,0,0,0.7071068],"translation":[0,0.15,0]}
    ]));
    c.write(
        "recipe.json",
        json!({
            "res": 128,
            "ao_dirs": 24,
            "ao_sm_res": 128,
            "ao_scope": "smart_layers",
            "interior_layers": ["canopy"],
            "styles": {
                "plastic": {
                    "base_srgb": [0.6, 0.62, 0.65],
                    "plate": {"dir": "builtin:micro_pbt_polymer"}
                }
            }
        })
        .to_string(),
    );

    // Doctor reports metal_ao=false when BLUEDRAFT_GPU=0.
    let doc_cpu = Command::new(env!("CARGO_BIN_EXE_bluedraft-baker"))
        .args(["doctor", "--json"])
        .current_dir(&c.0)
        .env("PATH", "")
        .env("BLUEDRAFT_GPU", "0")
        .output()
        .unwrap();
    assert!(doc_cpu.status.success(), "{doc_cpu:?}");
    let dj: Value = serde_json::from_slice(&doc_cpu.stdout).unwrap();
    assert_eq!(dj["metal_ao"], false);

    let run_mode = |gpu: &str, out_glb: &str, qa: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_bluedraft-baker"))
            .args([
                "bake",
                "--in",
                "panel.glb",
                "--config",
                "recipe.json",
                "--out",
                out_glb,
                "--no-webp",
                "--qa-dir",
                qa,
            ])
            .current_dir(&c.0)
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", "2")
            .env("BLUEDRAFT_GPU", gpu)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
    };

    run_mode("0", "cpu.glb", "qa_cpu");
    run_mode("1", "gpu_a.glb", "qa_gpu_a");
    run_mode("1", "gpu_b.glb", "qa_gpu_b");

    // Repeated GPU runs must be byte-for-byte deterministic.
    assert_eq!(c.read("gpu_a.glb"), c.read("gpu_b.glb"));

    let jc = c.inspect("cpu.glb", 128, false);
    let jg = c.inspect("gpu_a.glb", 128, false);
    for key in ["nodes", "meshes", "materials", "accessors"] {
        assert_eq!(jc[key], jg[key]);
    }
    for map in ["basecolor", "normal", "orm"] {
        let a = image::open(c.0.join(format!("qa_cpu/{map}.png")))
            .unwrap()
            .into_rgb8();
        let b = image::open(c.0.join(format!("qa_gpu_a/{map}.png")))
            .unwrap()
            .into_rgb8();
        assert_eq!(a.dimensions(), b.dimensions());
        let sum: u64 = a
            .as_raw()
            .iter()
            .zip(b.as_raw())
            .map(|(&x, &y)| x.abs_diff(y) as u64)
            .sum();
        let mae = sum as f64 / a.as_raw().len() as f64;
        assert!(
            mae < 1.0,
            "GPU vs CPU map '{map}' MAE={mae:.4}/255 exceeded tolerance"
        );
    }
}
