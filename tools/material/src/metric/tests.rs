use super::*;

fn plane() -> Document {
    // Interleaved positions and normalized U16 UVs, indexed. Parent scale
    // and translation, then a quarter turn about Z. Local 1 × .2 metres.
    let mut bin = vec![];
    for (x, y, u, v) in [
        (0f32, 0f32, 0u16, 0u16),
        (1., 0., 65535, 0),
        (0., 0.2, 0, 65535),
        (1., 0.2, 65535, 65535),
    ] {
        for n in [x, y, 0.] {
            bin.extend(n.to_le_bytes())
        }
        for n in [u, v] {
            bin.extend(n.to_le_bytes())
        }
    }
    bin.extend([0, 1, 2, 2, 1, 3, 0, 0]);
    let root = json!({
        "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
        "nodes":[{"children":[1],"scale":[3.,2.,1.],"translation":[8.,-5.,0.]},
            {"mesh":0,"rotation":[0.,0.,std::f64::consts::FRAC_1_SQRT_2,std::f64::consts::FRAC_1_SQRT_2]}],
        "materials":[{"name":"slab"}],
        "meshes":[{"primitives":[{"material":0,"indices":2,"attributes":{"POSITION":0,"TEXCOORD_0":1}}]}],
        "buffers":[{"byteLength":70}],"bufferViews":[{"buffer":0,"byteLength":64,"byteStride":16},{"buffer":0,"byteLength":6,"byteOffset":64}],
        "accessors":[{"bufferView":0,"count":4,"type":"VEC3","componentType":5126,"min":[0.,0.,0.],"max":[1.,0.2,0.]},
            {"bufferView":0,"count":4,"type":"VEC2","componentType":5123,"byteOffset":12,"normalized":true},
            {"bufferView":1,"count":6,"type":"SCALAR","componentType":5121}]
    });
    Document { root, bin }
}

#[test]
fn span_is_in_world_mm_even_with_hierarchies_rotations_and_interleaving() {
    let d = plane();
    let m = measure(&d, 0).unwrap();
    let [u, v] = m.span().unwrap();
    assert!((u - 2000.).abs() < 0.001 && (v - 600.).abs() < 0.001);
    assert!((m.area_mm2 - 1.2e6).abs() < 0.5);
    assert_eq!(m.triangles, 2);
    assert_eq!(m.fit.unwrap().within_tolerance, 1.);
    assert!(report(&d, Some("unbound"), 0).is_err());
}
#[test]
fn all_instances_count_and_different_scales_block_auto() {
    let mut d = plane();
    d.root["nodes"]
        .as_array_mut()
        .unwrap()
        .push(json!({"mesh":0}));
    d.root["scenes"][0]["nodes"] = json!([0, 2]);
    let m = measure(&d, 0).unwrap();
    assert!(m.span().is_err());
    assert_eq!(m.draws, 2);
    assert!((m.fit.unwrap().within_tolerance - 6. / 7.).abs() < 1e-6);
}
#[test]
fn skew_escapes_axis_lengths_but_fails_principal_test() {
    let mut s = Stats::default();
    s.face(
        [DVec3::ZERO, DVec3::X, DVec3::new(0.8, 0.6, 0.)],
        Some([DVec2::ZERO, DVec2::X, DVec2::Y]),
    )
    .unwrap();
    let m = s.summary(0, None, 0, None);
    assert!(m.span().is_err());
    let f = m.fit.unwrap();
    assert_eq!(f.span_mm, [1., 1.]);
    assert!(f.p95_relative_error > 0.55);
}
#[test]
fn missing_collapsed_or_unmeasured_surface_is_never_silently_approved() {
    for i in 0..4 {
        let mut d = plane();
        match i {
            0 => {
                d.root["meshes"][0]["primitives"][0]["attributes"]
                    .as_object_mut()
                    .unwrap()
                    .remove("TEXCOORD_0");
            }
            1 => d.bin[28..32].fill(0),
            2 => d.root["scenes"][0]["nodes"] = json!([]),
            _ => d.bin[64..70].fill(0),
        }
        let m = measure(&d, 0).unwrap();
        assert!(!m.auto);
        if i < 2 {
            assert!(m.unmapped_mm2 > 0.)
        }
    }
}
#[test]
fn invalid_ranges_indices_and_cycles_return_errors() {
    for i in 0..5 {
        let mut d = plane();
        match i {
            0 => d.root["accessors"][0]["count"] = json!(0),
            1 => d.root["bufferViews"][1]["byteLength"] = json!(7),
            2 => d.root["nodes"][1]["children"] = json!([0]),
            3 => d.bin[67] = 4,
            _ => d.root["accessors"][1]["byteOffset"] = json!(15),
        }
        assert!(measure(&d, 0).is_err());
    }
}
#[test]
fn animation_of_parent_scale_requires_an_explicit_override() {
    let mut d = plane();
    d.root["animations"] = json!([{"channels":[{"sampler":0,"target":{"node":0,"path":"scale"}}],"samplers":[{"input":2,"output":0}]}]);
    assert!(measure(&d, 0).unwrap().span().is_err());
    d.root["animations"][0]["channels"][0]["target"]["path"] = json!("translation");
    assert!(measure(&d, 0).unwrap().span().is_ok());
}

#[test]
fn required_embedded_webp_does_not_get_rewritten() {
    let mut d = plane();
    d.root["images"] = json!([{"mimeType":"image/webp","bufferView":1}]);
    d.root["textures"] = json!([{"extensions":{"EXT_texture_webp":{"source":0}}}]);
    d.root["extensionsRequired"] = json!(["EXT_texture_webp"]);
    let before = d.root.clone();
    assert!(measure(&d, 0).unwrap().auto);
    assert_eq!(d.root, before);
    d.root["textures"][0]["extensions"]["EXT_texture_webp"]["source"] = json!(22);
    assert!(measure(&d, 0).is_err());
}

fn with_normals() -> Document {
    let mut d = plane();
    for _ in 0..4 {
        for x in [0f32, 0., 1.] {
            d.bin.extend(x.to_le_bytes())
        }
    }
    let view = d
        .push(
            "bufferViews",
            json!({"buffer":0,"byteLength":48,"byteOffset":72}),
        )
        .unwrap();
    let n = d
        .push(
            "accessors",
            json!({"bufferView":view,"count":4,"type":"VEC3","componentType":5126}),
        )
        .unwrap();
    d.root["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] = json!(n);
    d.root["buffers"][0]["byteLength"] = json!(d.bin.len());
    d
}

#[test]
fn project_second_channel_or_supply_absent_first_without_replacing_source() {
    for has_uv in [true, false] {
        let mut d = with_normals();
        if !has_uv {
            d.root["meshes"][0]["primitives"][0]["attributes"]
                .as_object_mut()
                .unwrap()
                .remove("TEXCOORD_0");
        }
        let original = d.bin.clone();
        let (channel, r) = projection::apply(&mut d, 0, 48.).unwrap();
        assert_eq!(channel, u32::from(has_uv));
        assert!(d.bin.starts_with(&original));
        assert_eq!(r["charts"][0]["output_vertices"], 4);
        assert!(
            r["measurement"]["fit"]["p95_relative_error"]
                .as_f64()
                .unwrap()
                < 1e-5
        );
        assert!(report(&d, None, channel).unwrap()["materials"][0]["auto"]
            .as_bool()
            .unwrap());
        if has_uv {
            assert!((measure(&d, 0).unwrap().span().unwrap()[0] - 2000.).abs() < 0.001)
        }
    }
}
#[test]
fn projection_rejects_instanced_scale_and_tangent_conflicts() {
    let mut d = with_normals();
    d.root["nodes"]
        .as_array_mut()
        .unwrap()
        .push(json!({"mesh":0}));
    d.root["scenes"][0]["nodes"] = json!([0, 2]);
    assert!(projection::apply(&mut d, 0, 30.).is_err());
    let mut d = with_normals();
    d.root["materials"][0]["extensions"] =
        json!({"KHR_materials_anisotropy":{"anisotropyStrength":1.}});
    assert!(projection::apply(&mut d, 0, 30.).is_err());
}
#[test]
fn matching_fold_phase_preserves_triangle_stream_and_source_uv() {
    let mut d = with_normals();
    // Lift the top right corner to force an extra panel.
    d.bin[56..60].copy_from_slice(&0.4f32.to_le_bytes());
    d.root["accessors"][0]["max"][2] = json!(0.4);
    let old = d.bin.clone();
    let (_, r) = projection::apply(&mut d, 0, 200.).unwrap();
    assert!(d.bin.starts_with(&old));
    let chart = &r["charts"][0];
    assert_eq!(chart["output_vertices"], 6);
    assert!(chart["phase_rms_tiles"].as_f64().unwrap() < 0.02);
    let doc = read::parse(&d).unwrap();
    let p = doc.meshes().next().unwrap().primitives().next().unwrap();
    let reader = p.reader(|_| Some(&d.bin));
    let uv = reader
        .read_tex_coords(0)
        .unwrap()
        .into_f32()
        .collect::<Vec<_>>();
    let values = reader
        .read_indices()
        .unwrap()
        .into_u32()
        .map(|i| uv[i as usize])
        .collect::<Vec<_>>();
    assert_eq!(
        values,
        [[0., 0.], [1., 0.], [0., 1.], [0., 1.], [1., 0.], [1., 1.]]
    );
    for t in reader.read_tangents().unwrap() {
        assert!((t[0].hypot(t[1]) - 1.).abs() < 0.001);
        assert_eq!(t[2], 0.);
    }
}

#[test]
fn finish_preflights_all_slots_rebuilds_and_detects_changes() {
    use crate::{bundle::sha, glb::finish};
    use std::fs;
    let dir = std::env::temp_dir().join(format!("bd-finish-test-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let src = dir.join("source.glb");
    let setup = dir.join("input.json");
    let out = dir.join("output");
    let mut d = with_normals();
    d.root["materials"]
        .as_array_mut()
        .unwrap()
        .push(json!({"name":"Surface with spaces / two"}));
    let mut second = d.root["meshes"][0]["primitives"][0].clone();
    second["material"] = json!(1);
    d.root["meshes"][0]["primitives"]
        .as_array_mut()
        .unwrap()
        .push(second);
    d.write_to(&src).unwrap();
    let input = fs::read(&src).unwrap();
    let hash = sha(&input);
    let mut r: Value = serde_json::from_str(include_str!("../../examples/selvedge.json")).unwrap();
    r["math"] = json!("portable-v1");
    let job = json!({"format":"bluedraft.material-setup","version":1,"input_sha256":hash,"resolution":128,"samples":1,"bindings":[
   {"material":"slab","panels":false,"detail_only":true,"normal_scale":0.73,"recipe":r},
   {"material":"Surface with spaces / two","panels":true,"detail_only":false,"normal_scale":0.7,"recipe":r}]});
    let save = |v: &Value| fs::write(&setup, serde_json::to_vec(v).unwrap()).unwrap();
    let make = || finish::run(&setup, Some(&src), Some(&out), Some(48), Some(4), false);
    for i in 0..7 {
        let mut z = job.clone();
        match i {
            0 => z["input_sha256"] = json!("wrong"),
            1 => z["bindings"][1]["material"] = json!("missing"),
            2 => z["bindings"][1]["normal_scale"] = json!(18),
            3 => z["bindings"][1]["material"] = json!("slab"),
            4 => z["bindings"][0]["recipe"]["math"] = json!("native"),
            5 => z["bindings"][0]["material_name"] = json!("typo"),
            _ => z["samples"] = json!(999),
        }
        save(&z);
        assert!(make().is_err());
        assert!(!out.exists());
    }
    save(&job);
    let info = finish::run(&setup, Some(&src), None, None, None, false).unwrap();
    assert_eq!(info["plates"], 1);
    assert!(!out.exists());
    let m = make().unwrap();
    assert_eq!(m["resolution"], 48);
    assert_eq!(m["settings"]["samples"], 4);
    assert_eq!(m["embedded_maps"], 3);
    assert!(make().is_err());
    let check = || finish::verify_run(&out, &src, false, None);
    assert!(finish::verify_run(&out, &src, true, Some(&out.join("report.json"))).is_ok());
    for file in [
        "plan.json",
        "report.json",
        "setup.json",
        "plate-01/roughness.png",
        "plate-01/recipe.json",
        "model.glb",
    ] {
        let path = out.join(file);
        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes[..bytes.len() - 4]).unwrap();
        assert!(check().is_err(), "{file} changed");
        fs::write(&path, &bytes).unwrap();
    }
    assert_eq!(m["output_sha256"], check().unwrap()["output_sha256"]);
    let mut wrong = m;
    wrong["output_sha256"] = json!("1234");
    save(&wrong);
    assert!(finish::verify_run(&out, &src, false, Some(&setup)).is_err());
    assert_eq!(fs::read(&src).unwrap(), input);
    fs::write(&src, b"bad").unwrap();
    assert!(check().is_err());
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn atlas_packs_and_preserves_original_attributes() {
    let mut d = with_normals();
    let before = d.bin.clone();
    let (channel, details, _) = projection::wrap(&mut d, 0, 90., 512).unwrap();
    assert_eq!(channel, 1);
    assert_eq!(details["atlas"]["charts"], 1);
    assert!(details["atlas"]["mapped_fraction"].as_f64().unwrap() > 0.2);
    assert!(d.bin.starts_with(&before));
    let doc = read::parse(&d).unwrap();
    let mesh = doc.meshes().next().unwrap();
    let p = mesh.primitives().next().unwrap();
    let reader = p.reader(|_| Some(&d.bin));
    for pair in reader.read_tex_coords(channel).unwrap().into_f32() {
        assert!(pair.into_iter().all(|q| q > 0.0 && q < 1.0));
    }
    assert!(projection::wrap(&mut with_normals(), 0, 90., 256).is_err());
}
