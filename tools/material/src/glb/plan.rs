//! Non-destructive, all-or-nothing assembly finishing.
use super::*;
use serde::Deserialize;
use std::{
    collections::BTreeSet,
    path::{Component, PathBuf},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    format: String,
    version: u32,
    input_sha256: Option<String>,
    bindings: Vec<Assignment>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Assignment {
    material: String,
    part: Option<parts::Part>,
    bundle: PathBuf,
    recipe_sha256: Option<String>,
    #[serde(default)]
    mapping: Mapping,
    #[serde(default)]
    detail_only: bool,
    #[serde(default = "unit")]
    normal_scale: f32,
    #[serde(default = "automatic")]
    span_mm: Value,
}
#[derive(Default, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Mapping {
    #[default]
    Existing,
    Panels,
    Wrap,
}

fn unit() -> f32 {
    1.
}
fn automatic() -> Value {
    json!("auto")
}
fn span(value: &Value) -> Result<Option<[f64; 2]>> {
    if value == "auto" {
        return Ok(None);
    }
    let result = if let Some(n) = value.as_f64() {
        [n, n]
    } else {
        serde_json::from_value(value.clone()).context("span_mm needs auto, a number or [U,V]")?
    };
    ensure!(
        result.iter().all(|n| n.is_finite() && *n > 0. && *n < 1e9),
        "invalid span_mm"
    );
    Ok(Some(result))
}

pub fn run(plan_path: &Path, input: &Path, out: Option<&Path>) -> Result<Value> {
    let raw_plan = fs::read(plan_path).context("reading material plan")?;
    let (doc, mut report) = assemble(
        plan_path,
        fs::read(input).context("reading input GLB")?,
        &raw_plan,
    )?;
    report["written"] = json!(out.is_some());
    if let Some(destination) = out {
        report["output_bytes"] = json!(doc.write_to(destination)?);
    }
    Ok(report)
}

pub(super) fn assemble(
    plan_path: &Path,
    raw: Vec<u8>,
    raw_plan: &[u8],
) -> Result<(Document, Value)> {
    let plan: Plan = serde_json::from_slice(raw_plan)?;
    ensure!(
        plan.format == "bluedraft.material-plan",
        "unsupported material plan"
    );
    ensure!(
        (1..=256).contains(&plan.bindings.len()),
        "plan requires 1 to 256 bindings"
    );
    parts::check_version(
        plan.version,
        plan.bindings
            .iter()
            .any(|b| b.part.is_some() || b.mapping == Mapping::Wrap),
        plan.input_sha256.is_some(),
    )?;
    let digest = sha(&raw);
    ensure!(
        plan.input_sha256.is_none_or(|h| h == digest),
        "input GLB hash mismatch"
    );
    let mut d = Document::parse(&raw)?;
    drop(raw);
    parts::prepare(
        &mut d,
        plan.bindings
            .iter()
            .filter_map(|b| Some((b.material.as_str(), b.part.as_ref()?))),
    )?;
    let original = d.bin.len();
    let prefix = sha(&d.bin);
    let parent = plan_path
        .canonicalize()?
        .parent()
        .context("missing parent")?
        .to_owned();
    let mut names = BTreeSet::new();
    let mut cache = Embedded::default();
    let mut receipts = vec![];
    for item in plan.bindings {
        let name = &item.material;
        ensure!(
            !name.trim().is_empty() && names.insert(name.clone()),
            "empty or repeated material name {name:?}"
        );
        ensure!(
            item.bundle
                .components()
                .all(|c| matches!(c, Component::Normal(_) | Component::CurDir)),
            "bundle for {name:?} must be relative to plan directory without '..'"
        );
        let dir = parent
            .join(&item.bundle)
            .canonicalize()
            .with_context(|| format!("locating texture bundle for {name:?}"))?;
        ensure!(
            dir.starts_with(&parent) && dir.is_dir(),
            "bundle for {name:?} escapes the plan directory"
        );
        let project = item.mapping != Mapping::Existing;
        ensure!(
            !project || item.span_mm == "auto",
            "panels already provide physical scale, remove span_mm"
        );
        let opt = Options {
            material: name.clone(),
            span_mm: if project { None } else { span(&item.span_mm)? },
            normal_scale: item.normal_scale,
            detail_only: item.detail_only,
        };
        let mut receipt = apply(
            &mut d,
            &mut cache,
            &dir,
            &opt,
            project,
            item.mapping == Mapping::Wrap,
        )
        .with_context(|| format!("assigning {name:?}"))?;
        ensure!(
            item.recipe_sha256
                .is_none_or(|h| h == receipt["recipe_sha256"]),
            "recipe hash mismatch for {name:?}"
        );
        // Later auto-scale passes validate every buffer view, including new maps.
        d.root["buffers"][0]["byteLength"] = json!(d.bin.len());
        if let Some(part) = item.part {
            receipt["part"] = json!(part);
        }
        receipts.push(receipt);
    }
    let report = json!({"format":"bluedraft.material-plan-receipt","version":1,
        "plan_sha256":sha(raw_plan),"input_sha256":digest,"original_bin_sha256":prefix,
        "original_bin_bytes":original,"embedded_maps":cache.indices.len(),"bytes_added_to_bin":d.bin.len()-original,
        "bindings":receipts});
    Ok((d, report))
}
