mod reference;
use super::*;
use job::Job;

fn load() -> Job {
    serde_json::from_value(json!({"format":"bluedraft.material-fit","version":1,
       "model":"unit.glb","photo":"swatch.jpg","node":0,"material":"ink"}))
    .unwrap()
}

fn fixture() -> Value {
    json!({"scenes":[{"nodes":[0,1]}],"nodes":[{"mesh":0},{"mesh":0}],
        "meshes":[{"primitives":[{"material":0}]}],"materials":[{"name":"ink",
        "pbrMetallicRoughness":{"metallicFactor":0,"baseColorTexture":{"index":1}}}]})
}

#[test]
fn rejects_ambiguous_or_unbounded_jobs() {
    let mut j = load();
    j.validate().unwrap();
    j.rounds = Some(4);
    assert!(j.validate().is_err());
    j.rounds = Some(3);
    j.polygon = Some(vec![[4, 4]; 5]);
    j.mask = Some("region.png".into());
    assert!(j.validate().is_err());
    j.polygon = None;
    j.direction = Some([0.; 3]);
    assert!(j.validate().is_err());
    let mut v = serde_json::to_value(load()).unwrap();
    v["script"] = json!("untrusted");
    assert!(serde_json::from_value::<Job>(v).is_err());
}

#[test]
fn protects_textures_alpha_and_heterogeneous_metal() {
    let mut j = load();
    let mut root = fixture();
    let target = Target::select(&j, &root).unwrap();
    assert!(target.locked);
    assert_eq!(target.users, 2);
    assert_eq!(target.part, Some(json!({"node":0,"source":"ink"})));
    assert_eq!(target.metallic, 0.);
    j.allow_recolor = true;
    assert!(!Target::select(&j, &root).unwrap().locked);
    for alpha in ["MASK", "BLEND"] {
        root["materials"][0]["alphaMode"] = json!(alpha);
        assert!(Target::select(&j, &root).unwrap().locked);
    }
    let pbr = &mut root["materials"][0]["pbrMetallicRoughness"];
    pbr["metallicRoughnessTexture"] = json!({"index":2});
    pbr["roughnessFactor"] = json!(1);
    assert_eq!(Target::select(&j, &root).unwrap().authored_roughness, None);
    root["materials"][0]["pbrMetallicRoughness"]["metallicFactor"] = json!(1.);
    assert!(Target::select(&j, &root).is_err());
}

#[test]
fn exact_node_and_slot_even_with_duplicate_names() {
    let mut j = load();
    let mut r = fixture();
    r["materials"]
        .as_array_mut()
        .unwrap()
        .push(json!({"name":"ink"}));
    assert!(Target::select(&j, &r).is_err());
    j.slot = Some(1);
    assert!(Target::select(&j, &r).is_err());
    j.slot = Some(0);
    let t = Target::select(&j, &r).unwrap();
    assert_eq!(t.binding, "ink [0] / #0");
    assert_eq!(t.part.unwrap()["slot"], 0);
    r["images"] = json!([{"uri":"https://example.invalid/foo.png"}]);
    assert!(Target::select(&j, &r).is_err());
}

fn pixels<F: Fn(usize, usize) -> [u8; 4]>(f: F) -> Image {
    pixels_at(96, f)
}
fn pixels_at<F: Fn(usize, usize) -> [u8; 4]>(side: usize, f: F) -> Image {
    let mut img = vec![];
    let mut bytes = Vec::new();
    for y in 0..side {
        for x in 0..side {
            bytes.extend_from_slice(&f(x, y))
        }
    }
    {
        let mut enc = ::png::Encoder::new(&mut img, side as u32, side as u32);
        enc.set_color(::png::ColorType::Rgba);
        enc.write_header()
            .unwrap()
            .write_image_data(&bytes)
            .unwrap();
    }
    Image::parse(&img).unwrap()
}
#[test]
fn outside_and_holdout_do_not_leak_into_search() {
    let source = pixels(|_, _| [60, 60, 60, 255]);
    let mask = pixels(|x, _| if x < 64 { [255; 4] } else { [0; 4] });
    let area = Area::new(&source, Some(&mask)).unwrap();
    let changed = pixels(|x, _| if x < 64 { [60, 60, 60, 255] } else { [255; 4] });
    assert!(source.outside(&changed, &area).unwrap().0 > 0);
    for split in [true, false] {
        let orig = area.sample(&source, split).unwrap();
        assert_eq!(
            orig.compare(&area.sample(&changed, split).unwrap()).total,
            0.
        );
    }
    let a = Area::new(&source, None).unwrap();
    // A 94-pixel interior uses blocks of 13. Brighten only validation cells.
    let edited = pixels(|x, y| {
        if ((x.saturating_sub(1) / 13) + 2 * (y.saturating_sub(1) / 13)) % 4 == 1 {
            [255; 4]
        } else {
            [60, 60, 60, 255]
        }
    });
    assert_eq!(
        a.sample(&source, false)
            .unwrap()
            .compare(&a.sample(&edited, false).unwrap())
            .total,
        0.
    );
    assert!(
        a.sample(&source, true)
            .unwrap()
            .compare(&a.sample(&edited, true).unwrap())
            .total
            > 20.
    );
    assert!(Area::new(&source, Some(&pixels(|_, _| [0; 4]))).is_err());
}

#[test]
fn bounded_family_search_is_editable_and_reproducible() {
    let source = pixels(|x, y| [30 + (x % 32) as u8, 120, 40 + (y % 10) as u8, 255]);
    let goal = Area::new(&source, None)
        .unwrap()
        .sample(&source, false)
        .unwrap();
    let run = || {
        search::search(&goal, false, 0., Some(0.43), 3, |h| {
            h.recipe.validate()?;
            assert!(!h.recipe.math.is_native());
            assert!(h
                .recipe
                .layers
                .iter()
                .all(|l| l.relief_mm.abs() <= 0.5 && l.weather.is_none()));
            let mut result = goal.clone();
            result.median_rgb[0] += f64::from(h.recipe.base.roughness) * 16.;
            Ok(result)
        })
        .unwrap()
    };
    let alloys = search::families(&goal, false, 0.72).unwrap();
    assert_eq!(alloys.len(), 3);
    for h in alloys {
        assert_eq!(h.recipe.base.metallic, 0.72);
        assert!(h
            .recipe
            .layers
            .iter()
            .all(|l| l.metallic.is_none() && l.relief_mm.abs() < 0.005))
    }
    let a = run();
    let b = run();
    assert!(a.len() <= 34);
    assert_eq!(search::ranked(&a).len(), 6);
    for (u, v) in a.iter().zip(&b) {
        assert!(u.parent.is_none_or(|p| p < u.id));
        assert_eq!(u.objective, v.objective);
        assert_eq!(pretty(&u.recipe).unwrap(), pretty(&v.recipe).unwrap());
    }
    assert!(a.iter().any(|t| t.pass == "refine"));
}

#[test]
fn abstain_on_regression_or_trivial_change_and_escape_html() {
    let mut data = json!({"reference_check":{"keep_source":false},"structure":{"keep_source":false},"primary":{"train":{"before":{"total":7},"after":{"total":2}},
        "holdout":{"before":{"total":5},"after":{"total":4.95}},"outside_pixels_over_one":0},
        "photo_train":{"clipped":0},"target":{"source":"</script><script>alert(1)</script>"},
        "changed":{"outside_pixels_over_one":0},"finalists":[{"objective":3.0},{"objective":3.9}]});
    review::summarize(&mut data);
    assert_eq!(data["decision"], "keep_source");
    data["primary"]["holdout"]["after"]["total"] = json!(2.0);
    review::summarize(&mut data);
    assert_eq!(data["decision"], "review_proposal");
    data["structure"]["keep_source"] = json!(true);
    data["structure"]["lost_structure"] = json!(true);
    review::summarize(&mut data);
    assert_eq!(data["decision"], "keep_source");
    data["structure"] = json!({"keep_source":false});
    data["changed"]["outside_pixels_over_one"] = json!(100);
    review::summarize(&mut data);
    assert_eq!(data["decision"], "keep_source");
    assert!(!review::html(&data).contains("<script>alert(1)"));
}

fn signature(img: &Image) -> spatial::Profiles {
    Area::new(img, None).unwrap().profiles(img).unwrap()
}

#[test]
fn broad_features_must_survive_both_rigs_and_both_partitions() {
    let patch = pixels_at(256, |x, y| {
        let p = (105.0 + 62.0 * ((x as f64 + (y as f64 * 0.08).cos() * 8.) * 0.09).sin()) as u8;
        [p, p, p, 255]
    });
    let broad = signature(&patch);
    let plain = signature(&pixels_at(256, |_, _| [100, 100, 100, 255]));
    let regressed = spatial::check(broad, [broad, plain], [broad, plain]);
    assert!(regressed.lost_structure && regressed.keep_source);
    assert!(!spatial::check(broad, [broad, plain], [broad, broad]).keep_source);
    assert!(!spatial::check(plain, [broad, plain], [broad, plain]).keep_source);
    let partial = [plain[0], broad[1]];
    assert!(!spatial::check(broad, [broad, partial], [broad, partial]).keep_source);
    let missing = spatial::check([None; 2], [broad, plain], [broad, plain]);
    assert!(!missing.enough_pairs && missing.keep_source);
}

#[test]
fn real_loom_pattern_requires_evidence_in_either_input() {
    use crate::surface::{render, srgb, Settings};
    let mut recipe: crate::recipe::Recipe =
        serde_json::from_str(include_str!("../../examples/selvedge.json")).unwrap();
    recipe.resolution = 128;
    let cloth = render(
        &recipe,
        &Settings {
            samples: 1,
            streamed: false,
            only: None,
        },
    )
    .unwrap();
    let tile = |offset: usize| {
        signature(&pixels_at(512, |x, y| {
            let [r, g, b] = cloth.pixels[(y % 128) * 128 + (x + offset) % 128]
                .albedo
                .map(srgb);
            [r, g, b, 255]
        }))
    };
    let fabric = tile(0);
    let shifted = tile(4);
    let uniform = signature(&pixels_at(512, |_, _| [110, 110, 110, 255]));
    let invented = spatial::check(uniform, [uniform, fabric], [uniform, shifted]);
    assert!(
        invented.keep_source && invented.added_repeat,
        "{invented:#?}"
    );
    assert!(!spatial::check(shifted, [uniform, fabric], [uniform, fabric]).keep_source);
    assert!(!spatial::check(fabric, [shifted, fabric], [shifted, shifted]).keep_source);
}

#[test]
fn spatial_profile_ignores_background_and_cannot_jump_across_holes() {
    let left = pixels_at(256, |x, _| if x % 6 == 0 { [0, 0, 0, 0] } else { [255; 4] });
    let area = Area::new(&left, None).unwrap();
    assert!(area.profiles(&left).unwrap()[0].is_none());
    let right = pixels_at(
        256,
        |x, _| if x > 184 { [255; 4] } else { [10, 10, 10, 255] },
    );
    let mask = pixels_at(256, |x, _| if x > 184 { [0; 4] } else { [255; 4] });
    let sig = Area::new(&right, Some(&mask))
        .unwrap()
        .profiles(&right)
        .unwrap();
    for s in sig {
        assert_eq!(s.unwrap().broad, 0.)
    }
}
