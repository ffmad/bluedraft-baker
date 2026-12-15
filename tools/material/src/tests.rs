use super::{bundle::*, fields::*, recipe::*, surface::*};
use rayon::ThreadPoolBuilder;
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU32, Ordering},
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let p = std::env::temp_dir().join(format!(
            "bd-surface-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn example(name: &str) -> Recipe {
    let mut r = read_recipe(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("examples/{name}.json")),
    )
    .unwrap();
    r.resolution = 48;
    r
}
fn full() -> Settings {
    Settings {
        samples: 1,
        streamed: false,
        only: None,
    }
}

#[test]
fn every_pattern_wraps_continuously_in_both_axes() {
    for name in [
        "honey-oak",
        "leaf-fall",
        "riverbed",
        "ink-velvet",
        "ash-glaze",
        "breccia",
        "breccia-cut",
        "selvedge",
    ] {
        let r = example(name);
        for l in &r.layers {
            let s = Sampler::for_layer(&r, l, 1024);
            for i in 0..129 {
                let t = i as f32 / 128.;
                for (u, v) in [(0., t), (t, 0.), (0.25, t), (t, 0.75)] {
                    let a = s.sample(u, v);
                    // Test the interior limit approaching the boundary as well as
                    // direct integer offsets (canonicalized by the sampler).
                    if u == 0. || v == 0. {
                        let edge = 1. - f32::EPSILON;
                        let b = if u == 0. {
                            s.sample(edge, v)
                        } else {
                            s.sample(u, edge)
                        };
                        assert!(
                            (a - b).abs() < 1. / 255.,
                            "edge discrepancy for {} at {u},{v}: {a} vs {b}",
                            l.id
                        );
                    }
                    for b in [s.sample(u + 1., v), s.sample(u, v - 1.)] {
                        assert!((a - b).abs() < 0.001, "{} at {u},{v} -> {a} vs {b}", l.id);
                    }
                }
            }
        }
    }
}

#[test]
fn tilt_has_opengl_sign_and_physical_slope() {
    let mut s = Surface {
        math: Default::default(),
        size: 3,
        pixels: vec![Texel::default(); 9],
        masks: vec![],
        stride: 1,
        pixel_mm: 0.5,
    };
    assert_eq!(s.normal(4), [128, 128, 255]);
    s.pixels[5].height = 1.;
    assert_eq!(s.normal(4), [37, 128, 218]);
    s.pixels[5].height = 0.;
    s.pixels[7].height = 1.;
    assert_eq!(s.normal(4), [128, 218, 218]);
    assert_eq!(s.normal(1), [128, 37, 218]);
    s.pixel_mm = 1.;
    assert_eq!(s.normal(4), [128, 185, 242]);
}

#[test]
fn ramp_roundtrips_rgb_and_linear_midpoint() {
    for i in 0..=255 {
        let c = format!("#{i:02x}{i:02x}{i:02x}");
        assert_eq!(linear_rgb(&c).unwrap().map(srgb), [i; 3]);
    }
    assert_eq!(srgb(0.5), 188);
    for bad in ["#fff", "é00000", "#gggggg", "#ffffffffff", "green"] {
        assert!(linear_rgb(bad).is_err());
    }
}

#[test]
fn same_seed_matches_across_threads_but_variants_differ() {
    let tmp = Temp::new();
    let mut r = example("breccia");
    let build = |r: &Recipe, n: usize, label: &str| {
        ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| export(r, &full(), &tmp.0.join(label)).unwrap())
    };
    let a = build(&r, 1, "one");
    let b = build(&r, 4, "four");
    assert_eq!(a, b);
    r.seed += 1;
    let c = build(&r, 2, "two");
    assert_ne!(a.maps["albedo"], c.maps["albedo"]);
    assert_ne!(a.maps["height"], c.maps["height"]);
    verify(&tmp.0.join("two"), true).unwrap();
}

#[test]
fn masks_keep_their_own_seed_and_solo_uses_mask_dependencies() {
    let tmp = Temp::new();
    let mut r = example("ash-glaze");
    r.layers.truncate(2);
    let first = r.layers[0].id.clone();
    let second = r.layers[1].id.clone();
    let a = export(&r, &full(), &tmp.0.join("a")).unwrap();
    r.layers.reverse();
    let b = export(&r, &full(), &tmp.0.join("b")).unwrap();
    assert_eq!(a.masks, b.masks);
    r.layers.reverse();
    r.layers[1].mask = Some(first.clone());
    let c = export(&r, &full(), &tmp.0.join("c")).unwrap();
    let d = export(
        &r,
        &Settings {
            only: Some(second.clone()),
            streamed: false,
            samples: 1,
        },
        &tmp.0.join("d"),
    )
    .unwrap();
    assert_eq!(a.masks[&first], d.masks[&first]);
    assert_ne!(a.masks[&second], d.masks[&second]);
    assert_eq!(c.masks, d.masks);
    assert_ne!(c.maps["height"], d.maps["height"]);
    let s = render(&r, &full()).unwrap();
    assert!(s.masks.as_chunks::<2>().0.iter().all(|p| p[1] <= p[0]));
}

#[test]
fn flat_base_no_masks_and_sixteen_bit_height() {
    let tmp = Temp::new();
    let mut r = example("breccia");
    r.layers.clear();
    let m = export(&r, &full(), &tmp.0.join("p")).unwrap();
    assert_eq!(m.height_range_mm, [0., 0.]);
    assert_eq!(m.maps["height"].bits_per_channel, 16);
    assert!(m.masks.is_empty());
    verify(&tmp.0.join("p"), true).unwrap();
}

#[test]
fn rejects_unsupported_schema_unknown_fields_and_unsafe_inputs() {
    let r = example("ash-glaze");
    let mut bad = serde_json::to_value(&r).unwrap();
    bad["layers"][0]["field"]["unexpected"] = 1.into();
    assert!(serde_json::from_value::<Recipe>(bad).is_err());
    for bad in ["../outside", "x/..", "con", "COM9", "lpt1", "_a", ""] {
        assert!(check_id(bad).is_err());
    }
    for mutate in [
        |r: &mut Recipe| r.version = 2,
        |r: &mut Recipe| r.seed = u64::MAX,
        |r: &mut Recipe| r.resolution = 65535,
        |r: &mut Recipe| r.layers[1].id = r.layers[0].id.clone(),
        |r: &mut Recipe| r.layers[0].mask = Some(r.layers[1].id.clone()),
        |r: &mut Recipe| r.tile_mm = 0.,
        |r: &mut Recipe| r.layers[1].opacity = f32::NAN,
        |r: &mut Recipe| r.base.roughness = 1.001,
    ] {
        let mut b = r.clone();
        mutate(&mut b);
        assert!(b.validate().is_err());
    }
    assert!(Settings {
        samples: 3,
        streamed: false,
        only: None
    }
    .validate(&r)
    .is_err());
}

#[test]
fn portable_bundle_detects_corruption_and_never_replaces_a_directory() {
    let tmp = Temp::new();
    let r = example("ink-velvet");
    let here = tmp.0.join("p");
    let there = tmp.0.join("relocated");
    export(&r, &full(), &here).unwrap();
    assert!(export(&r, &full(), &here).is_err());
    fs::rename(&here, &there).unwrap();
    let mut m = verify(&there, false).unwrap();
    let map = &mut m.maps.get_mut("normal").unwrap().path;
    let path = there.join(&*map);
    *map = "../lost.png".into();
    let manifest = there.join("manifest.json");
    let original = fs::read(&manifest).unwrap();
    fs::write(&manifest, serde_json::to_vec(&m).unwrap()).unwrap();
    assert!(verify(&there, false).is_err());
    fs::write(&manifest, original).unwrap();
    let mut bytes = fs::read(&path).unwrap();
    bytes[0] ^= 255;
    fs::write(path, bytes).unwrap();
    assert!(verify(&there, false).is_err());
}

#[test]
fn cli_definition_is_consistent() {
    use clap::CommandFactory;
    super::Cli::command().debug_assert();
}

#[test]
fn shared_field_key_gives_registered_shapes() {
    let mut r = example("ash-glaze");
    r.layers.truncate(1);
    let mut l = r.layers[0].clone();
    l.field_key = Some(l.id.clone());
    l.id = "layer-b".into();
    r.layers.push(l);
    let s = render(&r, &full()).unwrap();
    assert!(s.masks.as_chunks::<2>().0.iter().all(|[a, b]| a == b));
}

fn stub_glb(doc: &serde_json::Value) -> Vec<u8> {
    let mut json = serde_json::to_vec(doc).unwrap();
    json.resize(json.len().next_multiple_of(4), b' ');
    let mut data = b"glTF\x02\x00\x00\x00".to_vec();
    data.extend_from_slice(&((json.len() + 32) as u32).to_le_bytes());
    data.extend_from_slice(&(json.len() as u32).to_le_bytes());
    data.extend_from_slice(b"JSON");
    data.extend(json);
    data.extend_from_slice(b"\x04\x00\x00\x00BIN\0abcd");
    data
}

fn stub_header() -> serde_json::Value {
    serde_json::json!({
     "asset":{"version":"2.0"},"buffers":[{"byteLength":4}],
     "materials":[{"name":"other","extras":{"tag":2}},{"name":"panel","alphaMode":"OPAQUE",
          "extensions":{"KHR_materials_sheen":{"sheenRoughnessFactor":0.7}},
          "pbrMetallicRoughness":{"baseColorFactor":[0.6,0.8,0.2,1]}}],
     "extensionsUsed":["KHR_materials_sheen"],
     "nodes":[{"name":"fixed","mesh":0,"children":[1]},{"name":"lid"}],
     "meshes":[{"primitives":[{"material":1,"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}}]}],
     "animations":[{"name":"open","channels":[{"target":{"node":1,"path":"rotation"}}]}]
    })
}

#[test]
fn binding_preserves_other_materials_animations_and_binary() {
    use crate::glb::*;
    let t = Temp::new();
    let dir = t.0.join("set");
    let r = example("ink-velvet");
    export(&r, &full(), &dir).unwrap();
    let root = stub_header();
    let src = stub_glb(&root);
    let input = t.0.join("in.glb");
    fs::write(&input, &src).unwrap();
    for detail_only in [true, false] {
        let out = t.0.join(format!("out-{detail_only}.glb"));
        let opt = Options {
            material: "panel".into(),
            span_mm: Some([r.tile_mm as f64, r.tile_mm as f64 * 2.]),
            normal_scale: 0.73,
            detail_only,
        };
        bind(&dir, &input, &out, &opt).unwrap();
        let bytes = fs::read(&out).unwrap();
        let d = Document::parse(&bytes).unwrap();
        for key in ["nodes", "meshes", "animations"] {
            assert_eq!(root[key], d.root[key]);
        }
        assert_eq!(root["materials"][0], d.root["materials"][0]);
        assert_eq!(
            root["materials"][1]["extensions"],
            d.root["materials"][1]["extensions"]
        );
        assert!(d.bin.starts_with(b"abcd"));
        let got = &d.root["materials"][1];
        assert_eq!(
            got["normalTexture"]["extensions"]["KHR_texture_transform"]["scale"],
            serde_json::json!([1., 2.])
        );
        assert_eq!(
            got["pbrMetallicRoughness"]["baseColorTexture"].is_null(),
            detail_only
        );
        if detail_only {
            assert_eq!(
                got["pbrMetallicRoughness"]["baseColorFactor"],
                root["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"]
            );
        }
        assert!(bind(&dir, &input, &out, &opt).is_err());
        assert_eq!(fs::read(&out).unwrap(), bytes);
    }
    assert_eq!(fs::read(input).unwrap(), src);
}

#[test]
fn binding_fails_closed_on_ambiguous_or_unsupported_inputs() {
    use crate::glb::*;
    let t = Temp::new();
    let dir = t.0.join("set");
    let r = example("ink-velvet");
    export(&r, &full(), &dir).unwrap();
    let input = t.0.join("in.glb");
    let output = t.0.join("out.glb");
    let opt = Options {
        material: "panel".into(),
        span_mm: Some(parse_span("144").unwrap()),
        normal_scale: 1.,
        detail_only: false,
    };
    for id in 0..6 {
        let mut root = stub_header();
        match id {
            0 => root["materials"][0]["name"] = "panel".into(),
            1 => root["materials"][1]["alphaMode"] = "MASK".into(),
            2 => {
                root["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] =
                    serde_json::Value::Null
            }
            3 => root["buffers"][0]["uri"] = "elsewhere.bin".into(),
            4 => root["materials"][1]["extensions"]["KHR_materials_unlit"] = serde_json::json!({}),
            _ => root["meshes"][0]["primitives"][0]["material"] = 0.into(),
        }
        fs::write(&input, stub_glb(&root)).unwrap();
        assert!(bind(&dir, &input, &output, &opt).is_err());
        assert!(!output.exists());
    }
    let stub = stub_glb(&stub_header());
    for n in 0..stub.len() {
        assert!(Document::parse(&stub[..n]).is_err());
    }
    for s in ["-1", "0", "1,0", "NaN", "2,3,4", ""] {
        assert!(parse_span(s).is_err());
    }
}

#[test]
fn inspector_uses_verified_bundle_does_not_clobber_and_preserves_authored_values() {
    let root = Temp::new();
    let dir = root.0.join("tile");
    let page = root.0.join("tile.html");
    let r = example("ink-velvet");
    export(&r, &full(), &dir).unwrap();
    assert!(super::inspect::write(&dir, &page, 1024).is_err());
    super::inspect::write(&dir, &page, 32).unwrap();
    let s = fs::read_to_string(&page).unwrap();
    let payload = s
        .split_once("id=\"bundle\">")
        .unwrap()
        .1
        .split_once("</script>")
        .unwrap()
        .0;
    assert!(payload.contains("\"pitch_mm\":0.64,"));
    assert!(payload.contains("\"grid\":32"));
    assert!(payload.contains("\"field/weft\":"));
    assert!(
        !s.contains("/* DATA */") && !s.contains("/* STYLE */") && !s.contains("/* INSPECTOR */")
    );
    assert!(super::inspect::write(&dir, &page, 48).is_err());
    assert_eq!(s, fs::read_to_string(&page).unwrap());
    fs::write(dir.join("height.png"), b"bad").unwrap();
    let bad = root.0.join("bad.html");
    assert!(super::inspect::write(&dir, &bad, 24).is_err());
    assert!(!bad.exists());
}

#[test]
fn streamed_bands_are_pixel_identical_and_measure_is_exact() {
    use std::collections::BTreeMap;
    let tmp = Temp::new();
    let pixels = |path: &std::path::Path| {
        let mut data = BTreeMap::new();
        verify_with(path, false, |_, name, raw| {
            data.insert(name.to_owned(), sha(raw));
            Ok(())
        })
        .unwrap();
        data
    };
    for (i, (id, n, samples)) in [
        ("breccia", 143, 1),
        ("breccia-cut", 127, 4),
        ("ink-velvet", 257, 4),
        ("ash-glaze", 135, 16),
        ("old-brass", 177, 4),
        ("ash-glaze", 16, 1),
    ]
    .into_iter()
    .enumerate()
    {
        let mut r = example(id);
        r.resolution = n;
        if n == 16 {
            r.layers.clear();
        }
        let a = tmp.0.join(format!("raw-{i}"));
        let b = tmp.0.join(format!("stream-{i}"));
        let settings = Settings {
            samples,
            streamed: false,
            only: None,
        };
        let whole = export(&r, &settings, &a).unwrap();
        let (predicted, actual) = {
            let s = Settings {
                streamed: true,
                ..settings
            };
            let result = ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap()
                .install(|| measure(&r, &s).unwrap());
            let written = ThreadPoolBuilder::new()
                .num_threads(3)
                .build()
                .unwrap()
                .install(|| export(&r, &s, &b).unwrap());
            (result, written)
        };
        let (meta, bytes, hash) = predicted;
        let doc = fs::read(b.join("manifest.json")).unwrap();
        assert_eq!(hash, sha(&doc));
        assert_eq!(
            bytes,
            doc.len() as u64
                + actual.recipe.bytes
                + actual
                    .maps
                    .values()
                    .chain(actual.masks.values())
                    .map(|v| fs::metadata(b.join(&v.path)).unwrap().len())
                    .sum::<u64>()
        );
        assert_eq!(meta, actual);
        assert_eq!(whole.height_range_mm, actual.height_range_mm);
        assert_eq!(pixels(&a), pixels(&b));
        verify(&b, true).unwrap();
    }
    assert!(!Settings::for_tile(1024, 1, None).streamed);
    assert!(Settings::for_tile(1025, 1, None).streamed);
}

#[test]
fn strand_bounds_support_and_toroidal_join() {
    let mut r = example("breccia-cut");
    let mut layer = r.layers.iter().position(|l| l.id == "strike").unwrap();
    let f = Field::Strand {
        spacing_mm: 80.,
        length_mm: 160.,
        width_mm: 80.,
        angle_deg: Some(37.),
        spread_deg: 180.,
        fork: 1.,
        bend: 1.,
        jaggedness: 1.,
    };
    r.layers[layer].field = f;
    r.validate().unwrap();
    let s = Sampler::new(&r.layers[layer].field, 8437, 640., 2048, r.math);
    let mut n = 0;
    for i in 0..512 {
        let t = i as f32 / 512.;
        for (x, y) in [(t, 0.), (0., t), (-0.0025, t), (t, -0.007)] {
            let a = s.sample(x, y);
            let b = s.sample(x + 1., y + 1.);
            assert!(
                (a - b).abs() < 0.001 && (0.0..=1.0).contains(&a),
                "{x} {y} => {a} {b}"
            );
            if a > 0.1 {
                n += 1;
            }
        }
    }
    assert!(n > 25);
    for (name, field, value) in [
        ("strike", "length_mm", 161.),
        ("strike", "width_mm", 81.),
        ("strike", "fork", 1.01),
        ("matrix", "warp", -0.4),
        ("calcite", "edge_wear", 1.1),
    ] {
        layer = r.layers.iter().position(|l| l.id == name).unwrap();
        let mut bad = serde_json::to_value(&r).unwrap();
        bad["layers"][layer]["field"][field] = value.into();
        assert!(
            serde_json::from_value::<Recipe>(bad)
                .unwrap()
                .validate()
                .is_err(),
            "{field}"
        );
    }
}

#[test]
fn audit_respects_solo_masks_and_flat_bases() {
    let tmp = Temp::new();
    for (name, solo, flat) in [
        ("ash-glaze", true, false),
        ("breccia", false, true),
        ("ink-velvet", false, false),
        ("breccia-cut", false, false),
    ] {
        let mut r = example(name);
        if flat {
            r.layers.clear();
        }
        let dst = tmp.0.join(name);
        let opt = Settings {
            samples: 16,
            streamed: !flat,
            only: solo.then(|| r.layers[1].id.clone()),
        };
        export(&r, &opt, &dst).unwrap();
        let report = crate::audit::inspect(&dst).unwrap();
        assert_eq!(report["consistent"], true, "{name}: {}", report["errors"]);
        assert_eq!(report["masks"].as_object().unwrap().len(), r.layers.len());
        if solo {
            assert_eq!(report["masks"][&r.layers[0].id]["active"], false);
        }
    }
}

#[test]
fn audit_detects_inverted_normals_and_bad_channels_even_if_hashes_match() {
    let tmp = Temp::new();
    let dst = tmp.0.join("wrong");
    let mut r = example("ash-glaze");
    r.layers.truncate(1);
    r.layers[0].relief_mm = 8.;
    r.layers[0].opacity = 1.;
    let mut m = export(&r, &full(), &dst).unwrap();
    for (name, op) in [("normal", 1), ("orm", 2), (&*r.layers[0].id, 3)] {
        let data = if op == 3 {
            m.masks.get_mut(name)
        } else {
            m.maps.get_mut(name)
        }
        .unwrap();
        let path = dst.join(&data.path);
        let mut input = png::Decoder::new(std::io::Cursor::new(fs::read(&path).unwrap()))
            .read_info()
            .unwrap();
        let mut raw = vec![0; input.output_buffer_size().unwrap()];
        input.next_frame(&mut raw).unwrap();
        match op {
            1 => {
                for b in raw.iter_mut().skip(1).step_by(3) {
                    *b = 255 - *b;
                }
            }
            2 => {
                raw[1] ^= 128;
                raw[3] = 0;
            }
            _ => raw.fill(0),
        }
        let mut bytes = vec![];
        {
            let mut writer =
                png::Encoder::new(&mut bytes, r.resolution as u32, r.resolution as u32);
            writer.set_color(if op == 3 {
                png::ColorType::Grayscale
            } else {
                png::ColorType::Rgb
            });
            writer
                .write_header()
                .unwrap()
                .write_image_data(&raw)
                .unwrap();
        }
        data.bytes = bytes.len() as u64;
        data.sha256 = sha(&bytes);
        fs::write(path, bytes).unwrap();
    }
    fs::write(dst.join("manifest.json"), serde_json::to_vec(&m).unwrap()).unwrap();
    verify(&dst, false).unwrap();
    let report = crate::audit::inspect(&dst).unwrap();
    assert_eq!(report["consistent"], false);
    assert_eq!(report["orm_mismatches"], 2);
    assert!(
        report["normals"]["would_match_if_green_flipped"]
            .as_u64()
            .unwrap()
            > 50
    );
    assert!(report["height"]["out_of_bounds_texels"].as_u64().unwrap() > 50);
}

#[test]
fn layouts_share_coordinates_with_masks_and_keep_the_physical_pitch() {
    use crate::fields::layout::{expand, Mode};
    let mut original = example("ash-glaze");
    original.resolution = 64;
    let s = render(&original, &full()).unwrap();
    let grid = expand(original.clone(), 4, Mode::Grid, 0, false).unwrap();
    let repeated = render(&grid, &full()).unwrap();
    assert_eq!(repeated.pixel_mm, s.pixel_mm);
    for i in 0..256 * 256 {
        let j = (i / 256 % 64) * 64 + i % 64;
        assert_eq!(s.pixels[j].albedo, repeated.pixels[i].albedo);
        assert_eq!(s.pixels[j].height, repeated.pixels[i].height);
        assert_eq!(s.normal(j), repeated.normal(i));
        assert_eq!(
            &s.masks[j * s.stride..(j + 1) * s.stride],
            &repeated.masks[i * s.stride..(i + 1) * s.stride]
        );
    }
    let mut r = expand(original.clone(), 4, Mode::Hex, 121, true).unwrap();
    let patches = render(&r, &full()).unwrap();
    assert_eq!(repeated.pixel_mm, patches.pixel_mm);
    let n = patches
        .pixels
        .iter()
        .zip(&repeated.pixels)
        .filter(|(a, b)| a.height != b.height)
        .count();
    assert!(n > 62000);
    r.resolution = 135;
    let t = render(&r, &full()).unwrap();
    let rows = render_rows(&r, &full(), 5, 94).unwrap();
    assert_eq!(
        &t.masks[5 * 135 * t.stride..99 * 135 * t.stride],
        rows.masks.as_slice()
    );
    let grow = expand(original, 4, Mode::Grow, 0, false).unwrap();
    assert!(grow.layout.is_none());
    assert_eq!(grow.source_mm(), grid.tile_mm);
    assert!(expand(grid, 2, Mode::Hex, 0, false).is_err());
    assert!(expand(example("ink-velvet"), 3, Mode::Hex, 0, false).is_err());
    assert!(expand(example("selvedge"), 3, Mode::Grow, 0, false).is_err());
}

#[test]
fn each_texel_of_a_three_tile_grid_matches_the_prime_sized_source() {
    use crate::fields::layout::{expand, Mode};
    let mut source = example("breccia-cut");
    source.resolution = 41;
    let a = render(&source, &full()).unwrap();
    let b = render(&expand(source, 3, Mode::Grid, 0, false).unwrap(), &full()).unwrap();
    for (i, t) in b.pixels.iter().enumerate() {
        let j = (i / 123 % 41) * 41 + (i % 41);
        assert_eq!(t.albedo, a.pixels[j].albedo);
        assert_eq!(t.height, a.pixels[j].height);
        assert_eq!(a.normal(j), b.normal(i));
    }
}

#[test]
fn cutouts_exclude_the_same_pixels_that_their_imprint_covers() {
    let mut r = example("leaf-fall");
    r.resolution = 147;
    let mut c=r.layers.iter().find(|l| matches!(l.field,Field::Imprint{ref set,channel:imprint::Channel::Coverage} if set=="litter")).unwrap().clone();
    c.id = "occupant".to_owned();
    c.opacity = 1.;
    c.cutouts.clear();
    let mut t = c.clone();
    t.id = "exclusion".into();
    t.cutouts = vec![c.id.clone()];
    r.layers = vec![c, t];
    let s = render(&r, &Settings::for_tile(r.resolution, 1, None)).unwrap();
    let mut n = 0;
    for pair in s.masks.as_chunks::<2>().0 {
        if pair[0] == 255 {
            n += 1;
            assert_eq!(pair[1], 0);
        }
        assert!(pair[1] <= 64);
    }
    assert!(n > 800);
    r.layers[1].cutouts.push("occupant".into());
    assert!(r.validate().is_err());
    r.layers[1].cutouts = vec!["future".into()];
    assert!(r.validate().is_err());
    r.layers[1].cutouts.clear();
    r.imprints.get_mut("litter").unwrap().separate = true;
    assert!(r.validate().is_err());
}

#[test]
fn weather_reads_one_periodic_surface_including_for_solo() {
    use crate::weather::{Feature, Substrate, Weather};
    let mut r = example("old-brass");
    r.resolution = 32;
    r.tile_mm = 32.;
    r.layers.truncate(5);
    for (index, feature) in [
        Feature::Ridge,
        Feature::Hollow,
        Feature::Slope,
        Feature::Height,
    ]
    .into_iter()
    .enumerate()
    {
        r.layers[index + 1].weather = Some(Weather {
            feature,
            low_mm: 0.,
            high_mm: 0.7,
            radius_mm: if index == 3 { None } else { Some(2.75) },
        });
    }
    let mut profile = vec![0f32; 32 * 32];
    profile[0] = 1.;
    profile[16] = -1.;
    let bed = Substrate::new(&r, profile);
    let sample = |x, y| {
        let mut w = [1.; 32];
        bed.weights(x, y, &mut w);
        [w[1], w[2], w[3], w[4]]
    };
    assert_eq!(sample(0, 0), [1., 0., 1., 1.]);
    assert_eq!(sample(16, 0), [0., 1., 1., 0.]);
    assert_eq!(sample(24, 12), [0.; 4]);
    assert!(sample(3, 0)[1] > 0.);
    for i in 1..5 {
        for (a, b) in sample(i, 0).into_iter().zip(sample(32 - i, 0)) {
            assert!((a - b).abs() < 1e-5);
        }
        for (a, b) in sample(0, i).into_iter().zip(sample(0, 32 - i)) {
            assert!((a - b).abs() < 1e-5);
        }
    }
    let mut r = example("old-brass");
    r.resolution = 139;
    let normal = render(&r, &full()).unwrap();
    let mut solo = full();
    solo.only = Some("verdigris".into());
    let s = render(&r, &solo).unwrap();
    assert_eq!(s.masks, normal.masks);
    let k = r.layers.iter().position(|l| l.id == "dark").unwrap();
    r.layers[k].relief_mm = 14.;
    let revised = render(&r, &full()).unwrap();
    assert_eq!(s.masks, revised.masks);
    assert_ne!(normal.height_range(), revised.height_range());
    let w = r.layers[k].weather.as_mut().unwrap();
    w.high_mm = w.low_mm;
    assert!(r.validate().is_err());
}

#[test]
fn plans_preflight_deduplicate_pin_and_reject_partial_applications() {
    use crate::glb::*;
    use serde_json::json;
    let t = Temp::new();
    let dir = t.0.join("slate");
    let r = example("ink-velvet");
    export(&r, &full(), &dir).unwrap();
    let mut root = stub_header();
    let mut clone = root["meshes"][0]["primitives"][0].clone();
    clone["material"] = json!(0);
    root["meshes"][0]["primitives"]
        .as_array_mut()
        .unwrap()
        .push(clone);
    let original = stub_glb(&root);
    let hash = crate::bundle::sha(&original);
    let input = t.0.join("assembly.glb");
    fs::write(&input, &original).unwrap();
    let recipe = verify(&dir, false).unwrap().recipe.sha256;
    let job = json!({"format":"bluedraft.material-plan","version":1,"input_sha256":hash,"bindings":[
        {"material":"panel","bundle":"slate","span_mm":[100,150],"recipe_sha256":recipe},
        {"material":"other","bundle":"slate","span_mm":60,"detail_only":true}
    ]});
    let file = t.0.join("bindings.json");
    let out = t.0.join("styled.glb");
    let save = |j: &serde_json::Value| fs::write(&file, serde_json::to_vec(j).unwrap()).unwrap();
    for i in 0..7 {
        let mut invalid = job.clone();
        match i {
            0 => invalid["input_sha256"] = json!("changed"),
            1 => invalid["bindings"][1]["recipe_sha256"] = json!("unexpected"),
            2 => invalid["bindings"][1]["material"] = json!("panel"),
            3 => invalid["bindings"][1]["bundle"] = json!("../slate"),
            4 => invalid["bindings"][1]["material"] = json!("missing"),
            5 => invalid["bindings"][1]["span_mm"] = json!([0, 133]),
            _ => invalid["bindings"][1]["normal_strenght"] = json!(2.),
        }
        save(&invalid);
        assert!(plan::run(&file, &input, Some(&out)).is_err());
        assert!(!out.exists());
    }
    save(&job);
    let check = plan::run(&file, &input, None).unwrap();
    assert_eq!(check["written"], false);
    assert!(!out.exists());
    let receipt = plan::run(&file, &input, Some(&out)).unwrap();
    assert_eq!(receipt["bindings"], check["bindings"]);
    assert_eq!(receipt["embedded_maps"], 3);
    let result = Document::parse(&fs::read(out).unwrap()).unwrap();
    assert_eq!(result.root["samplers"].as_array().unwrap().len(), 1);
    assert_eq!(result.root["animations"], root["animations"]);
    assert_eq!(result.root["nodes"], root["nodes"]);
    assert_eq!(result.root["meshes"], root["meshes"]);
    assert_eq!(
        result.root["materials"][0]["normalTexture"]["index"],
        result.root["materials"][1]["normalTexture"]["index"]
    );
    assert_eq!(fs::read(input).unwrap(), original);
}
