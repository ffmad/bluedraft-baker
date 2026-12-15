//! Private in-memory GLB path for the optional object-viewer worker.
//! No file names or free-form file data in recipe fields. Always rebuild
//! from the untouched source so replacement never stacks duplicate charts.
use super::{bundle, evaluate, glb, metric, Recipe, Settings, INPUT};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

const MIB: usize = 1024 * 1024;
const SOURCE_LIMIT: usize = 32 * MIB;
const MODEL_LIMIT: usize = 64 * MIB;
const REQUEST_LIMIT: usize = 2 * MIB;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    material: String,
    part: Option<glb::parts::Part>,
    recipe: Recipe,
    samples: u8,
    panels: bool,
    #[serde(default)]
    wrap: bool,
    detail_only: bool,
    normal_scale: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, tag = "mode", rename_all = "snake_case")]
enum Job {
    Measure,
    Dress { bindings: Vec<Binding> },
}

fn model(bytes: &[u8], out: &mut Vec<u8>) -> Result<Value> {
    let n = u32::from_le_bytes(
        bytes
            .get(..4)
            .context("missing request length")?
            .try_into()?,
    ) as usize;
    ensure!(
        (1..=REQUEST_LIMIT).contains(&n) && bytes.len() > n + 4,
        "invalid request length"
    );
    let job: Job = serde_json::from_slice(&bytes[4..4 + n])?;
    let input = &bytes[n + 4..];
    ensure!(
        input.len() <= SOURCE_LIMIT,
        "use the native CLI for inputs over 32 MiB"
    );
    let mut d = glb::Document::parse(input)?;
    ensure!(
        d.root
            .get("scenes")
            .and_then(Value::as_array)
            .is_some_and(|x| x.len() == 1),
        "the browser fits one GLB scene at a time"
    );
    ensure!(
        d.root
            .get("materials")
            .and_then(Value::as_array)
            .is_some_and(|x| x.len() <= 128),
        "the browser fits up to 128 materials"
    );
    let digest = bundle::sha(input);
    let Job::Dress { bindings } = job else {
        let mut report = metric::report(&d, None, 0)?;
        report["input_sha256"] = json!(digest);
        return Ok(report);
    };
    ensure!(
        (1..=8).contains(&bindings.len()),
        "choose one to eight materials"
    );
    glb::parts::prepare(
        &mut d,
        bindings
            .iter()
            .filter_map(|b| Some((b.material.as_str(), b.part.as_ref()?))),
    )?;
    ensure!(
        d.root["materials"]
            .as_array()
            .is_some_and(|v| v.len() <= 128),
        "use fewer than 129 materials including part slots"
    );
    let original = d.bin.len();
    let prefix = bundle::sha(&d.bin);
    let mut names = BTreeSet::new();
    let mut cache = glb::Embedded::default();
    let mut reports = Vec::new();
    for b in bindings {
        ensure!(
            !b.material.trim().is_empty() && names.insert(b.material.clone()),
            "empty or duplicate material"
        );
        let r = b.recipe;
        ensure!(!r.math.is_native(), "model output needs portable-v1");
        ensure!(
            r.resolution <= 1024,
            "use native dress for resolutions above 1024"
        );
        let settings = Settings::for_tile(r.resolution, b.samples, None);
        let mut files = BTreeMap::new();
        let manifest = bundle::emit_with(&r, &settings, None, |path, bytes| {
            if matches!(path, "normal.png" | "albedo.png" | "orm.png") {
                files.insert(path.to_owned(), bytes.to_vec());
            }
            Ok(())
        })?;
        let opts = glb::Options {
            material: b.material,
            detail_only: b.detail_only,
            normal_scale: b.normal_scale,
            span_mm: None,
        };
        let mut receipt = glb::apply_maps(
            &mut d,
            &mut cache,
            &manifest,
            &opts,
            b.panels,
            b.wrap,
            |k| files.remove(k).context("missing in-memory texture"),
        )
        .with_context(|| format!("fitting {}", opts.material))?;
        ensure!(d.bin.len() <= MODEL_LIMIT, "finished model exceeds 64 MiB");
        d.root["buffers"][0]["byteLength"] = json!(d.bin.len());
        receipt["resolution"] = json!(r.resolution);
        receipt["samples"] = json!(b.samples);
        receipt["recipe_name"] = json!(r.name);
        if let Some(part) = b.part {
            receipt["part"] = json!(part);
        }
        reports.push(receipt);
    }
    let delta = d.bin.len() - original;
    d.encode_in_memory(out, MODEL_LIMIT)?;
    Ok(
        json!({"format":"bluedraft.material-model-receipt","version":1,"bindings":reports,
        "input_sha256":digest,"output_sha256":bundle::sha(out),"output_bytes":out.len(),
        "original_bin_bytes":original,"original_bin_sha256":prefix,"bytes_added_to_bin":delta}),
    )
}

// SAFETY: Unique names in this WASM module, called sequentially by one worker.
#[unsafe(no_mangle)]
pub extern "C" fn prepare_model(n: usize) -> *mut u8 {
    INPUT.with_borrow_mut(|i| {
        i.clear();
        if !(5..=SOURCE_LIMIT + REQUEST_LIMIT + 4).contains(&n) {
            return std::ptr::null_mut();
        }
        i.resize(n, 0);
        i.as_mut_ptr()
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn evaluate_model() -> *const u8 {
    evaluate(model)
}
