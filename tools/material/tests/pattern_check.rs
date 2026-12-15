//! Read-only comparison through the executable, including full-photo identity.
//! Fixtures vary the PNG encoding, crop, ID, scene lighting, and visible area.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, process::Command};

struct Case(PathBuf);
impl Drop for Case {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl Case {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bd-pattern-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn save(&self, name: &str, rgba: bool, pixel: impl Fn(u32, u32) -> u8) -> String {
        let mut png = vec![];
        let mut p = vec![];
        for y in 0..192 {
            for x in 0..192 {
                let l = pixel(x, y);
                if rgba {
                    p.extend([l, l, l, 254]);
                } else {
                    p.push(l);
                }
            }
        }
        let mut e = png::Encoder::new(&mut png, 192, 192);
        e.set_color(if rgba {
            png::ColorType::Rgba
        } else {
            png::ColorType::Grayscale
        });
        e.write_header().unwrap().write_image_data(&p).unwrap();
        fs::write(self.0.join(name), &png).unwrap();
        format!("{:x}", Sha256::digest(png))
    }
    fn run(&self, job: &Value) -> Result<Value, String> {
        let file = self.0.join("input.json");
        fs::write(&file, serde_json::to_vec(job).unwrap()).unwrap();
        let before = fs::read_dir(&self.0).unwrap().count();
        let out = Command::new(env!("CARGO_BIN_EXE_bluedraft-material"))
            .arg("check-pattern")
            .arg(&file)
            .output()
            .unwrap();
        assert_eq!(before, fs::read_dir(&self.0).unwrap().count());
        if out.status.success() {
            Ok(serde_json::from_slice(&out.stdout).unwrap())
        } else {
            assert!(out.stdout.is_empty());
            Err(String::from_utf8(out.stderr).unwrap())
        }
    }
}

fn pattern(x: u32, y: u32) -> u8 {
    (112. + 26. * (x as f64 * 0.78).cos() + 21. * (y as f64 * 0.78).sin()).round() as u8
}
fn paired(c: &Case) -> Value {
    let a = c.save("a.png", false, pattern);
    let b = c.save("b.png", false, |x, y| pattern(x + 1, y + 3) - 25);
    c.save("all.png", false, |_, _| 255);
    c.save("plain.png", false, |_, _| 75);
    json!({"format":"bluedraft.pattern-check","version":1,"observations":[
        {"image":"a.png","sample_id":"a","source_sha256":a,"mask":"all.png","crop":[0,0,178,178]},
        {"image":"b.png","sample_id":"b","source_sha256":b,"crop":[10,11,174,174]}
    ],"renders":[
        {"source":"plain.png","candidate":"a.png","mask":"all.png"},
        {"source":"plain.png","candidate":"b.png","mask":"all.png"}]})
}

#[test]
fn distinct_frames_stay_eligible_duplicate_id_frame_or_crop_abstains() {
    let case = Case::new();
    let job = paired(&case);
    let r = case.run(&job).unwrap();
    assert_eq!(r["decision"], "no_veto", "{}", r["reason_codes"]);
    assert_eq!(r["reason_codes"], json!([]));
    assert_eq!(r["distinct_samples"], 2);
    assert_eq!(
        r["observation_inputs"][1]["crop"],
        job["observations"][1]["crop"]
    );
    let duplicate = |job: &Value, code: &str| {
        let d = case.run(job).unwrap();
        assert_eq!(d["decision"], "keep_source");
        assert_eq!(d["distinct_samples"], 1);
        assert_eq!(d["reference_veto"], true);
        assert_eq!(d["observation_inputs"][1]["counted"], false);
        assert_eq!(d["reference_check"]["status"], "insufficient_evidence");
        assert!(d["reason_codes"].as_array().unwrap().contains(&json!(code)));
    };
    let mut reused = job.clone();
    reused["observations"][1]["sample_id"] = json!("a");
    duplicate(&reused, "duplicate_sample_id");

    let other = &mut reused["observations"][1];
    other["sample_id"] = json!("new-id");
    other["image"] = json!("again.png");
    other["source_sha256"] = json!(case.save("again.png", true, pattern));
    duplicate(&reused, "duplicate_source_frame");

    // A different container frame with the same selected RGB region.
    let other = &mut reused["observations"][1];
    other["crop"] = job["observations"][0]["crop"].clone();
    other["source_sha256"] = json!(case.save("again.png", false, |x, y| if x > 182 {
        0
    } else {
        pattern(x, y)
    }));
    duplicate(&reused, "duplicate_region");
}
#[test]
fn validate_provenance_and_pixel_support_before_returning_any_decision() {
    let case = Case::new();
    let job = paired(&case);
    for (key, value, reason) in [
        ("sample_id", Value::Null, "sample_id"),
        ("source_sha256", json!("bad"), "hash mismatch"),
        ("crop", json!([u32::MAX, 0, 80, 100]), "inside the PNG"),
        ("unknown", json!(true), "unknown field"),
    ] {
        let mut bad = job.clone();
        bad["observations"][1][key] = value;
        assert!(case.run(&bad).unwrap_err().contains(reason));
    }
    let mut changed = job.clone();
    changed["renders"][1]["mask"] = json!("plain.png");
    assert!(case.run(&changed).unwrap_err().contains("same pixels"));
    let mut blank = job;
    for rig in blank["renders"].as_array_mut().unwrap() {
        rig["candidate"] = json!("plain.png");
    }
    let r = case.run(&blank).unwrap();
    assert_eq!(r["decision"], "keep_source");
    assert_eq!(r["structure_veto"], false);
    assert_eq!(r["reference_veto"], true);
    assert_eq!(r["reason_codes"], json!(["missing_features"]));
    assert!(r["reference_check"]["candidate_missing"]
        .as_array()
        .unwrap()
        .contains(&json!("regular_spacing")));
}

#[test]
fn shape_gain_glints_and_a_single_light_cannot_substitute_for_surface_detail() {
    let c = Case::new();
    let original = paired(&c);
    let mut j = original.clone();
    j["renders"][0]["neutral"] = json!("plain.png");
    assert!(c.run(&j).unwrap_err().contains("both rigs"));
    j["renders"][1]["neutral"] = json!("plain.png");
    let ok = c.run(&j).unwrap();
    assert_eq!(ok["decision"], "no_veto");
    assert_eq!(ok["geometry_check"]["status"], "additional_detail");
    j["renders"][0]["neutral"] = json!("a.png");
    let one = c.run(&j).unwrap();
    assert_eq!(one["decision"], "keep_source");
    assert_eq!(
        one["geometry_check"]["status"],
        "inconsistent_finish_evidence"
    );
    for (k, name) in ["a.png", "b.png"].into_iter().enumerate() {
        let control = format!("control-{k}.png");
        c.save(&control, false, |x, y| {
            let l = if k == 0 {
                pattern(x, y)
            } else {
                pattern(x + 1, y + 3) - 25
            };
            if x < 18 && y < 32 {
                235
            } else {
                l / 2 + 34
            }
        });
        j["renders"][k]["neutral"] = json!(control);
        j["renders"][k]["source"] = json!(name);
    }
    let blank = c.run(&j).unwrap();
    assert_eq!(blank["decision"], "keep_source");
    assert_eq!(blank["geometry_veto"], true);
    assert_eq!(blank["reason_codes"], json!(["geometry_confounded"]));
    j["renders"][1]["neutral"] = json!("cut.png");
    let mut data = vec![];
    {
        let mut e = png::Encoder::new(&mut data, 192, 192);
        e.set_color(png::ColorType::Rgba);
        let mut pixels = vec![255; 192 * 192 * 4];
        pixels[(32 * 192 + 32) * 4 + 3] = 0;
        e.write_header().unwrap().write_image_data(&pixels).unwrap();
    }
    fs::write(c.0.join("cut.png"), data).unwrap();
    assert!(c.run(&j).unwrap_err().contains("neutral visibility"));
}

#[test]
fn scale_is_opt_in_and_invalid_or_uncertain_calibration_never_passes() {
    let c = Case::new();
    let mut j = paired(&c);
    assert!(c.run(&j).unwrap().get("scale_check").is_none());
    j["calibration"] = json!({"observation_px_per_mm":[[1.,1.]],"render_px_per_mm":[1.,1.]});
    assert!(c.run(&j).unwrap_err().contains("each observation"));
    j["calibration"]["observation_px_per_mm"] = json!([[1., 1.], [1., 1.]]);
    for range in [json!([1., 0.1]), json!([0., 1.]), json!([-1., 1.])] {
        j["calibration"]["render_px_per_mm"] = range;
        assert!(c.run(&j).unwrap_err().contains("px/mm"));
    }
    j["calibration"]["render_px_per_mm"] = json!([1., 4.]);
    let weak = c.run(&j).unwrap();
    assert_eq!(weak["scale_veto"], true);
    assert_eq!(weak["decision"], "keep_source");
    assert_eq!(weak["reason_codes"], json!(["unresolved_scale"]));
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn capture(c: &Case) -> Value {
    // A patterned fabric on the left and a smooth finish on the right.
    let dir = c.0.join("observations");
    fs::create_dir(&dir).unwrap();
    fs::write(c.0.join("object.glb"), b"pinned hash fixture").unwrap();
    let mut rgb = vec![];
    let mut mask = vec![];
    for y in 0..192 {
        for x in 0..192 {
            let v = if x < 96 { pattern(x, y) } else { 186 };
            rgb.extend([v, v, v]);
            mask.push(if (93..99).contains(&x) { 0 } else { 255 });
        }
    }
    let save = |name: &str, bytes: &[u8], color| {
        let mut data = vec![];
        let mut enc = png::Encoder::new(&mut data, 192, 192);
        enc.set_color(color);
        enc.write_header().unwrap().write_image_data(bytes).unwrap();
        fs::write(dir.join(name), &data).unwrap();
        hash(&data)
    };
    let rgb_hash = save("source.png", &rgb, png::ColorType::Rgb);
    save("mask.png", &mask, png::ColorType::Grayscale);
    let manifest = json!({
        "schema":"bluedraft.observations.v1","revision":hash(b"run"),"glb_sha256":hash(b"pinned hash fixture"),
        "frames":[{"sample_id":"sample","source_sha256":rgb_hash,"pose_revision":hash(b"pose"),
        "pose_status":"direct","crop":[4,4,184,184],"size":[192,192],"sample_grid":"upright_decoded",
        "crop_to_decoded":[[1,0,4],[0,1,4],[0,0,1]],"rgb_file":"source.png","mask_file":"mask.png",
        "mask8_sha256":hash(&mask),"rgb8_sha256":hash(&rgb)}]});
    fs::write(dir.join("index.json"), manifest.to_string()).unwrap();
    manifest
}

#[test]
fn region_pins_every_input_and_abstains_on_holes_mixed_and_smooth_patches() {
    let c = Case::new();
    let mut j = paired(&c);
    let manifest = capture(&c);
    let index = c.0.join("observations/index.json");
    let run = |args: &[&str]| {
        let r = Command::new(env!("CARGO_BIN_EXE_bluedraft-material"))
            .arg("select-region")
            .arg(&index)
            .args(["--sample", "sample"])
            .args(args)
            .output()
            .unwrap();
        if !r.status.success() {
            assert!(r.stdout.is_empty());
            return Err(String::from_utf8_lossy(&r.stderr).into_owned());
        }
        Ok(serde_json::from_slice::<Value>(&r.stdout).unwrap())
    };
    let auto = run(&[]).unwrap();
    assert_eq!(auto["status"], "choose_surface");
    let hole = run(&["--seed", "96", "88"]).unwrap();
    assert_eq!(hole["status"], "no_supported_region");
    assert!(run(&["--seed", "0", "0"]).unwrap_err().contains("outside"));
    let left = run(&["--seed", "48", "80"]).unwrap();
    let right = run(&["--seed", "148", "80"]).unwrap();
    for (r, x) in [(&left, 48), (&right, 148)] {
        let s = &r["suggestions"][0];
        let [l, t, w, h]: [u32; 4] =
            serde_json::from_value(s["observation"]["crop"].clone()).unwrap();
        assert!(l <= x && x < l + w && t <= 80 && 80 < t + h);
        assert!(l + w <= 93 || l >= 99);
        assert_eq!(s["pattern_ready"], x == 48);
    }
    j["observations"] = json!([left["suggestions"][0]["observation"]]);
    assert!(c.run(&j).unwrap_err().contains("neutral renders"));
    for r in j["renders"].as_array_mut().unwrap() {
        r["neutral"] = json!("plain.png");
    }
    let q = c.run(&j).unwrap();
    assert_eq!(q["observation_inputs"][0]["capture"], left["capture"]);
    assert_eq!(q["decision"], "no_veto", "{}", q["reason_codes"]);
    let mut pair = j.clone();
    pair["observations"] = json!([j["observations"][0], right["suggestions"][0]["observation"]]);
    let duplicate = c.run(&pair).unwrap();
    assert_eq!(duplicate["decision"], "keep_source");
    assert_eq!(duplicate["distinct_samples"], 1);
    let mut smooth = j.clone();
    smooth["observations"] = json!([right["suggestions"][0]["observation"]]);
    assert_eq!(c.run(&smooth).unwrap()["decision"], "keep_source");
    for key in [
        "revision",
        "pose_revision",
        "index_sha256",
        "mask_sha256",
        "glb_sha256",
    ] {
        let mut bad = j.clone();
        bad["observations"][0]["capture"][key] = json!(hash(b"stale"));
        assert!(c.run(&bad).unwrap_err().contains("identity"));
    }
    for (key, value) in [
        ("rgb_file", json!("../bad.png")),
        ("mask8_sha256", json!(hash(b"swapped"))),
        ("rgb8_sha256", json!(hash(b"swapped"))),
        ("crop_to_decoded", json!([[1, 0, 0], [0, 1, 0], [0, 0, 1]])),
        ("pose_status", json!("failed")),
    ] {
        let mut bad = manifest.clone();
        bad["frames"][0][key] = value;
        fs::write(&index, bad.to_string()).unwrap();
        assert!(run(&[]).is_err(), "{key}");
    }
    fs::write(&index, manifest.to_string()).unwrap();
    fs::write(c.0.join("object.glb"), b"another revision").unwrap();
    assert!(c.run(&j).unwrap_err().contains("GLB hash"));
}
