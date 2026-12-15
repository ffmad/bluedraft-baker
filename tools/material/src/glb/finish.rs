//! Turn a saved browser session into ordinary bundles and a reusable dress plan.
//! Slot names never become paths. Only report.json marks a completed export.
use super::*;
use crate::{bundle, recipe::Recipe, surface::Settings};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, io::Read};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Setup {
    format: String,
    version: u32,
    input_sha256: String,
    resolution: usize,
    samples: u8,
    bindings: Vec<Binding>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    material: String,
    part: Option<parts::Part>,
    panels: bool,
    #[serde(default)]
    wrap: bool,
    detail_only: bool,
    normal_scale: f32,
    recipe: Recipe,
}
struct Work {
    setup: Vec<u8>,
    resolution: usize,
    settings: Settings,
    plan: Vec<u8>,
    plates: Vec<(String, Recipe)>,
}

fn small_file(path: &Path) -> Result<Vec<u8>> {
    let m = fs::symlink_metadata(path).with_context(|| format!("opening {}", path.display()))?;
    ensure!(
        m.is_file() && m.len() <= 2 * 1024 * 1024,
        "expected a JSON file of at most two MiB"
    );
    Ok(fs::read(path)?)
}
fn hash_file(path: &Path) -> Result<String> {
    ensure!(
        fs::symlink_metadata(path)?.is_file(),
        "expected a regular file"
    );
    let mut digest = Sha256::new();
    let mut input = fs::File::open(path)?;
    let mut buf = [0u8; 65536];
    loop {
        let n = input.read(&mut buf)?;
        if n == 0 {
            break;
        }
        digest.update(&buf[..n]);
    }
    Ok(format!("{:x}", digest.finalize()))
}
fn fresh(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut f = fs::File::create_new(path)?;
    f.write_all(bytes)?;
    f.flush()?;
    Ok(())
}
fn prepare(
    raw: Vec<u8>,
    bytes: &[u8],
    res: Option<usize>,
    samples: Option<u8>,
    streamed: bool,
) -> Result<Work> {
    let job: Setup = serde_json::from_slice(&raw).context("reading the material setup")?;
    ensure!(
        job.format == "bluedraft.material-setup",
        "expected a model setup"
    );
    parts::check_version(
        job.version,
        job.bindings.iter().any(|b| b.part.is_some() || b.wrap),
        true,
    )?;
    ensure!(
        matches!(job.resolution, 128 | 256 | 512 | 1024) && matches!(job.samples, 1 | 4 | 16),
        "invalid browser quality settings"
    );
    ensure!(
        (1..=8).contains(&job.bindings.len()),
        "choose one to eight material slots"
    );
    let resolution = res.unwrap_or(job.resolution);
    let mut settings = Settings::for_tile(resolution, samples.unwrap_or(job.samples), None);
    settings.streamed |= streamed;
    ensure!(
        sha(bytes) == job.input_sha256,
        "this setup belongs to a different GLB"
    );
    let mut doc = Document::parse(bytes)?;
    ensure!(
        doc.root["scenes"].as_array().is_some_and(|a| a.len() == 1),
        "use one scene"
    );
    parts::prepare(
        &mut doc,
        job.bindings
            .iter()
            .filter_map(|b| Some((b.material.as_str(), b.part.as_ref()?))),
    )?;
    let mut names = BTreeSet::new();
    let mut bindings = Vec::new();
    let mut plates = Vec::new();
    let mut by_hash = BTreeMap::new();
    for bind in job.bindings {
        let mut r = bind.recipe;
        ensure!(!r.math.is_native(), "use a portable-v1 recipe from the lab");
        r.validate()?;
        r.resolution = resolution;
        r.validate()?;
        settings.validate(&r)?;
        ensure!(
            !bind.material.trim().is_empty() && names.insert(bind.material.clone()),
            "missing or repeated material"
        );
        ensure!(
            (0.0..=8.0).contains(&bind.normal_scale),
            "invalid normal strength"
        );
        let opt = Options {
            material: bind.material,
            span_mm: None,
            normal_scale: bind.normal_scale,
            detail_only: bind.detail_only,
        };
        // Check all material slots and their actual geometry before the first bake.
        let (idx, _) = doc
            .resolve_target(&opt, bind.panels)
            .with_context(|| format!("checking {}", opt.material))?;
        if bind.wrap {
            ensure!(bind.panels, "wrap requires panels");
            crate::metric::projection::wrap(
                &mut doc,
                idx,
                f64::from(r.tile_mm),
                resolution.max(512),
            )
            .with_context(|| format!("wrapping {}", opt.material))?;
        } else if bind.panels {
            crate::metric::projection::apply(&mut doc, idx, f64::from(r.tile_mm))
                .with_context(|| format!("panels for {}", opt.material))?;
        } else {
            crate::metric::measure(&doc, idx)?
                .span()
                .with_context(|| format!("measuring {}", opt.material))?;
        }
        let digest = sha(&bundle::json(&r)?);
        let folder = by_hash.entry(digest.clone()).or_insert_with(|| {
            let name = format!("plate-{:02}", plates.len() + 1);
            plates.push((name.clone(), r));
            name
        });
        let mut item = json!({"material":opt.material,"mapping":if bind.wrap{"wrap"}else if bind.panels{"panels"}else{"existing"},"bundle":folder,"normal_scale":opt.normal_scale,"detail_only":opt.detail_only,"recipe_sha256":digest});
        if let Some(p) = bind.part {
            item["part"] = json!(p);
        }
        bindings.push(item);
    }
    let plan = bundle::json(
        &json!({"format":"bluedraft.material-plan","version":job.version,"input_sha256":job.input_sha256,"bindings":bindings}),
    )?;
    Ok(Work {
        setup: raw,
        resolution,
        settings,
        plan,
        plates,
    })
}
fn summary(work: &Work) -> Result<Value> {
    let v: Value = serde_json::from_slice(&work.plan)?;
    Ok(
        json!({"format":"bluedraft.material-preflight","version":1,"input_sha256":v["input_sha256"],"resolution":work.resolution,"settings":work.settings,"plates":work.plates.len(),"bindings":v["bindings"],"written":false}),
    )
}
fn annotate(report: &mut Value, work: &Work, hash: &str, bytes: usize, plates: Vec<Value>) {
    report["format"] = json!("bluedraft.material-finish");
    report["setup_sha256"] = json!(sha(&work.setup));
    report["resolution"] = json!(work.resolution);
    report["settings"] = json!(work.settings);
    report["plates"] = Value::Array(plates);
    report["output_sha256"] = json!(hash);
    report["output_bytes"] = json!(bytes);
}
fn plate_hash(dir: &Path, name: &str) -> Result<Value> {
    Ok(
        json!({"folder":name,"manifest_sha256":sha(&small_file(&dir.join(name).join("manifest.json"))?)}),
    )
}
pub fn run(
    setup: &Path,
    input: Option<&Path>,
    out: Option<&Path>,
    res: Option<usize>,
    samples: Option<u8>,
    streamed: bool,
) -> Result<Value> {
    if let Some(dir) = out {
        ensure!(!dir.try_exists()?, "use a fresh output directory");
    }
    let study::Source { setup, model, .. } = if let Some(path) = input {
        study::Source {
            setup: small_file(setup)?,
            model: fs::read(path)?,
            view: Value::Null,
        }
    } else {
        study::open(setup)?
    };
    let work = prepare(setup, &model, res, samples, streamed)?;
    export(work, model, out, None)
}

/// The stdio client can only vary a snapshot from the operator. Never reopen
/// the original path. The optional portable file includes the same camera.
pub(crate) fn study_trial(
    setup: &Value,
    source: &study::Source,
    out: Option<&Path>,
) -> Result<Value> {
    let header = study::header(setup, &source.view)?;
    let work = prepare(serde_json::to_vec(setup)?, &source.model, None, None, false)?;
    if out.is_none() {
        return summary(&work);
    }
    export(work, source.model.clone(), out, Some(&header))
}

fn export(
    work: Work,
    model: Vec<u8>,
    out: Option<&Path>,
    study_header: Option<&[u8]>,
) -> Result<Value> {
    let Some(dir) = out else {
        return summary(&work);
    };
    if let Some(parent) = dir.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(dir).context("choose a new destination")?;
    if let Some(header) = study_header {
        let mut packed = fs::File::create_new(dir.join("study.bdmaterial"))?;
        packed.write_all(header)?;
        packed.write_all(&model)?;
        packed.flush()?;
    }
    let mut plates = Vec::new();
    fresh(&dir.join("setup.json"), &work.setup)?;
    for (name, r) in &work.plates {
        bundle::export(r, &work.settings, &dir.join(name))?;
        plates.push(plate_hash(dir, name)?);
    }
    let path = dir.join("plan.json");
    fresh(&path, &work.plan)?;
    let (doc, mut receipt) = plan::assemble(&path, model, &work.plan)?;
    let glb = dir.join("model.glb");
    let bytes = doc.write_to(&glb)?;
    annotate(&mut receipt, &work, &hash_file(&glb)?, bytes, plates);
    fresh(&dir.join("report.json"), &bundle::json(&receipt)?)?;
    Ok(receipt)
}

pub fn verify_run(
    dir: &Path,
    input: &Path,
    reproduce: bool,
    against: Option<&Path>,
) -> Result<Value> {
    let receipt: Value = serde_json::from_slice(&small_file(&dir.join("report.json"))?)?;
    ensure!(
        receipt["format"] == "bluedraft.material-finish" && receipt["version"] == 1,
        "expected a v1 finish report"
    );
    let settings: Settings = serde_json::from_value(receipt["settings"].clone())?;
    let res = serde_json::from_value(receipt["resolution"].clone())?;
    let saved = small_file(&dir.join("setup.json"))?;
    let model = if input
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("bdmaterial"))
    {
        let doc = study::open(input)?;
        ensure!(
            serde_json::from_slice::<Value>(&saved)?
                == serde_json::from_slice::<Value>(&doc.setup)?,
            "study differs from finished setup"
        );
        doc.model
    } else {
        fs::read(input)?
    };
    let work = prepare(
        saved,
        &model,
        Some(res),
        Some(settings.samples),
        settings.streamed,
    )?;
    let path = dir.join("plan.json");
    ensure!(small_file(&path)? == work.plan, "plan does not match setup");
    let mut plates = Vec::new();
    for (name, _) in &work.plates {
        let folder = dir.join(name);
        ensure!(
            fs::symlink_metadata(&folder)?.is_dir(),
            "invalid bundle path"
        );
        let m = bundle::verify(&folder, reproduce)?;
        ensure!(m.settings == work.settings, "mismatched plate settings");
        plates.push(plate_hash(dir, name)?);
    }
    let (mut doc, mut expected) = plan::assemble(&path, model, &work.plan)?;
    let (header, len) = doc.encoding()?;
    let mut hash = Sha256::new();
    doc.encode(&mut hash, &header, len)?;
    let digest = format!("{:x}", hash.finalize());
    annotate(&mut expected, &work, &digest, len, plates);
    ensure!(
        expected == receipt,
        "report does not match reconstructed model and bundles"
    );
    ensure!(
        hash_file(&dir.join("model.glb"))? == digest,
        "GLB differs from reconstruction"
    );
    if let Some(other) = against {
        let v: Value = serde_json::from_slice(&small_file(other)?)?;
        ensure!(
            v["version"] == 1
                && matches!(
                    v["format"].as_str(),
                    Some("bluedraft.material-finish" | "bluedraft.material-model-receipt")
                ),
            "unsupported reference report"
        );
        ensure!(
            v["input_sha256"] == receipt["input_sha256"]
                && v["output_sha256"] == digest
                && v["output_bytes"] == len,
            "model bytes differ from reference report"
        );
    }
    Ok(
        json!({"verified":true,"output_sha256":digest,"output_bytes":len,"reproduced_maps":reproduce,"checked_reference":against.is_some(),"plates":work.plates.len()}),
    )
}
