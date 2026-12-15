//! Standalone, read-only comparison of prepared regions. Caller owns
//! registration and light provenance. Optional capture pins are rechecked
//! against local files. No scene loading or fitting.
use super::{evidence, job::read, score::frame::Frame, sha, spatial, Area, Image};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    format: String,
    version: u32,
    observations: Vec<Observation>,
    renders: [Rig; 2],
    calibration: Option<super::score::scale::Calibration>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    image: PathBuf,
    capture: Option<super::capture::Pin>,
    sample_id: Option<String>,
    source_sha256: Option<String>,
    crop: Option<[u32; 4]>,
    mask: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rig {
    source: PathBuf,
    candidate: PathBuf,
    neutral: Option<PathBuf>,
    mask: Option<PathBuf>,
}

pub fn check_pattern(path: &Path) -> Result<Value> {
    let start = Instant::now();
    let input = read(path, 1 << 20)?;
    let base = path.parent().context("missing job directory")?;
    let job: Job = serde_json::from_slice(&input).context("reading pattern job")?;
    ensure!(
        job.format == "bluedraft.pattern-check" && job.version == 1,
        "expected bluedraft.pattern-check v1"
    );
    ensure!(
        (1..=4).contains(&job.observations.len()),
        "supply one to four observations"
    );
    if let Some(c) = &job.calibration {
        c.validate(job.observations.len())?;
    }
    let mut scale_obs = vec![];
    let mut scale_rigs = [[super::score::scale::Trace::default(); 2]; 2];
    let paired = job.observations.len() > 1;
    let pinned = job.observations[0].capture.as_ref().map(|p| p.identity());
    ensure!(
        job.observations
            .iter()
            .all(|o| o.capture.as_ref().map(|p| p.identity()) == pinned),
        "do not mix captures, revisions or unpinned observations"
    );
    let from_capture = pinned.is_some();
    let mut records = vec![];
    let mut photos = vec![];
    let mut profiles = vec![];
    let mut seen_ids = BTreeSet::new();
    let mut seen_frames = BTreeSet::new();
    let mut seen_regions = BTreeSet::new();
    let mut problems = BTreeSet::new();
    let mut files = vec![];
    for (obs_index, p) in job.observations.into_iter().enumerate() {
        ensure!(!paired || (p.sample_id.is_some()&&p.source_sha256.is_some()),
          "multiple observations require a unique sample_id and a source_sha256 for each full PNG");
        ensure!(
            p.capture.is_none()
                || (p.sample_id.is_some()
                    && p.source_sha256.is_some()
                    && p.mask.is_some()
                    && p.crop.is_some()),
            "capture needs frame, mask, hash and crop"
        );
        let id = p.sample_id.unwrap_or_else(|| "single".into());
        ensure!(
            !id.trim().is_empty()
                && id.trim() == id
                && id.len() <= 256
                && !id.chars().any(char::is_control),
            "invalid sample_id"
        );
        let bytes = read(&base.join(&p.image), 32 << 20)?;
        let digest = sha(&bytes);
        ensure!(
            p.source_sha256.as_ref().is_none_or(|x| x == &digest),
            "observation hash mismatch for {id}"
        );
        let frame =
            Frame::decode(&bytes, p.crop).with_context(|| format!("reading observation {id}"))?;
        files.push(json!({"file":p.image,"sha256":digest}));
        let mut mask_hash = None;
        let mut mask = None;
        if let Some(path) = p.mask {
            let bytes = read(&base.join(&path), 32 << 20)?;
            let m = Frame::decode(&bytes, Some(frame.crop))?;
            ensure!(m.size == frame.size, "mask must cover the original frame");
            mask_hash = Some(sha(&bytes));
            files.push(json!({"file":path,"sha256":mask_hash}));
            mask = Some(m.region);
        }
        if let Some(pin) = &p.capture {
            pin.verify(base, &id, &digest, mask_hash.as_deref(), frame.crop)?;
        }
        let mut duplicate = vec![];
        if !seen_ids.insert(id.clone()) {
            duplicate.push("duplicate_sample_id");
        }
        if !seen_frames.insert(frame.pixels_sha256.clone()) {
            duplicate.push("duplicate_source_frame");
        }
        if !seen_regions.insert(frame.crop_sha256.clone()) {
            duplicate.push("duplicate_region");
        }
        let counted = duplicate.is_empty();
        records.push(json!({"sample_id":id,"source_sha256":digest,"source_px":frame.size,
            "frame_rgb_sha256":frame.pixels_sha256,"crop":frame.crop,"crop_rgb_sha256":frame.crop_sha256,
            "mask_sha256":mask_hash,"counted":counted,"issues":duplicate}));
        if let Some(pin) = p.capture {
            records.last_mut().unwrap()["capture"] = json!(pin);
        }
        if !counted {
            problems.extend(duplicate);
            continue;
        }
        let area = if from_capture {
            Area::for_capture(&frame.region, mask.as_ref())?
        } else {
            Area::for_pattern(&frame.region, mask.as_ref())?
        };
        let features = area.features(&frame.region)?;
        if from_capture {
            if !area.has_local_support(&frame.region) {
                problems.insert("weak_local_contrast");
            }
            if evidence::observed_in_region(&features).0.is_empty() {
                problems.insert("no_resolved_reference");
            }
        }
        if let Some(c) = &job.calibration {
            scale_obs.push(area.detail_scale(&frame.region, c.factor(Some(obs_index)))?);
        }
        photos.push(features);
        profiles.push(area.profiles(&frame.region)?);
    }
    let mut load = |p: &PathBuf| -> Result<Image> {
        let bytes = read(&base.join(p), 8 << 20)?;
        let img = Image::parse(&bytes).with_context(|| format!("reading {}", p.display()))?;
        files.push(json!({"file":p,"sha256":sha(&bytes)}));
        Ok(img)
    };
    let mut before: [super::features::Evidence; 2] = Default::default();
    let mut after: [super::features::Evidence; 2] = Default::default();
    let mut rigs = [[[None; 2]; 2]; 2];
    let mut footprint = None;
    let controlled = job.renders[0].neutral.is_some();
    ensure!(
        controlled == job.renders[1].neutral.is_some(),
        "supply a matching neutral for both rigs"
    );
    ensure!(
        !from_capture || controlled,
        "capture comparisons require two matched neutral renders"
    );
    let mut controls: [[super::score::geometry::Partition; 2]; 2] = Default::default();
    for (i, r) in job.renders.iter().enumerate() {
        let a = load(&r.source)?;
        let b = load(&r.candidate)?;
        let mask = r.mask.as_ref().map(&mut load).transpose()?;
        let mut area = Area::for_pattern(&a, mask.as_ref())?;
        if from_capture {
            area.balance_patch();
        }
        let dst = Area::for_pattern(&b, mask.as_ref())?;
        ensure!(
            area.same_support(&dst),
            "source and candidate visibility must match"
        );
        if let Some(first) = footprint.as_ref() {
            ensure!(
                area.same_support(first),
                "keep both rigs on the same pixels"
            )
        }
        if let Some(path) = &r.neutral {
            let control = load(path)?;
            ensure!(
                area.same_support(&Area::for_pattern(&control, mask.as_ref())?),
                "neutral visibility must match"
            );
            controls[i] = area.residual(&b, &control)?;
        }
        if let Some(c) = &job.calibration {
            scale_rigs[i] = area.detail_scale(&b, c.factor(None))?;
        }
        before[i] = area.features(&a)?;
        after[i] = area.features(&b)?;
        rigs[i] = [area.profiles(&a)?, area.profiles(&b)?];
        footprint = Some(area);
    }
    let mut assessment = evidence::check(photos, before, after);
    if !problems.is_empty() {
        assessment.status = "insufficient_evidence";
        assessment.keep_source = true;
        assessment.uncertainty.extend(problems);
    }
    let spatial = profiles
        .into_iter()
        .map(|p| spatial::check(p, rigs[0], rigs[1]).corroborate(&assessment))
        .collect::<Vec<_>>();
    let regression = spatial.iter().any(|s| s.keep_source);
    let reasons = super::review::reasons(&assessment, &spatial);
    let mut report = json!({"format":"bluedraft.pattern-report","version":1,"job_sha256":sha(&input),"files":files,
        "decision":if assessment.keep_source||regression{"keep_source"}else{"no_veto"},
        "observation_inputs":records,"distinct_samples":assessment.observations.len(),
        "reference_check":assessment,"reference_veto":assessment.keep_source,"structure_veto":regression,
        "reason_codes":reasons,"structure":spatial});
    if controlled {
        let attribution = super::score::geometry::assess(&assessment, controls);
        if attribution.keep_source {
            report["decision"] = json!("keep_source");
            report["reason_codes"]
                .as_array_mut()
                .unwrap()
                .push(json!(attribution.status));
        }
        report["geometry_veto"] = json!(attribution.keep_source);
        report["geometry_check"] = json!(attribution);
    }
    if let Some(c) = job.calibration {
        let scale = super::score::scale::assess(&c, scale_obs, scale_rigs);
        if scale.keep_source {
            report["decision"] = json!("keep_source");
            report["reason_codes"]
                .as_array_mut()
                .unwrap()
                .push(json!(scale.status));
        }
        report["calibration"] = json!(c);
        report["scale_veto"] = json!(scale.keep_source);
        report["scale_check"] = json!(scale);
    }
    report["elapsed_us"] = json!(start.elapsed().as_micros());
    Ok(report)
}
