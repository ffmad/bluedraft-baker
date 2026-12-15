//! Local photo-region to editable surface. The search may propose a material,
//! never apply it to the input. A completed job is identified by report.json.
mod capture;
pub use capture::select_region;
mod gpu;
mod job;
mod pattern;
pub use pattern::check_pattern;
mod review;
mod score;
mod search;
#[cfg(test)]
mod tests;

use crate::{
    bundle::{json as pretty, sha},
    glb::{finish, Document},
};
use anyhow::{ensure, Context, Result};
use gpu::{png, Stage};
use job::{read, Job, Target};
use score::{features, reference as evidence, spatial, Area, Image, Stats};
use search::{Hypothesis, Trial};
use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn save(dir: &Path, name: &str, bytes: &[u8]) -> Result<PathBuf> {
    let path = dir.join(name);
    fs::File::create_new(&path)?.write_all(bytes)?;
    Ok(path)
}

struct Session<'a> {
    job: &'a Job,
    target: &'a Target,
    sha: &'a str,
    source: &'a Path,
    tmp: &'a Path,
    view: Value,
    area: Area,
}
impl Session<'_> {
    fn render(
        &self,
        stage: &mut Stage,
        h: &Hypothesis,
        dir: &Path,
        quality: bool,
    ) -> Result<Value> {
        let (res, samples) = if quality {
            (self.job.resolution.unwrap_or(512), 4)
        } else {
            (128, 1)
        };
        let setup = self.target.setup(self.sha, h, res, samples);
        let setup_path = self.tmp.join("settings.json");
        fs::write(&setup_path, pretty(&setup)?)?;
        let receipt = finish::run(&setup_path, Some(self.source), Some(dir), None, None, false)
            .with_context(|| format!("finishing {}", h.recipe.name))?;
        let slot = receipt["bindings"][0]["material_index"]
            .as_u64()
            .context("missing binding")? as usize;
        let mut render =
            stage.send(
                self.job
                    .camera(&dir.join("model.glb"), slot, &self.view, quality),
            )?;
        render["slot"] = json!(slot);
        Ok(render)
    }
    fn probe(&self, stage: &mut Stage, h: &Hypothesis) -> Result<Stats> {
        let dir = self.tmp.join("trial");
        let r = self.render(stage, h, &dir, false)?;
        fs::remove_dir_all(dir)?;
        self.area
            .sample(&Image::parse(&png(&r["frames"][0])?)?, false)
    }

    // Always rescore the two leading families at delivery quality. Bake quality
    // affects fine grain, mipmaps and chart layout. Only the primary light and
    // the training blocks can influence selection.
    fn finalists(
        &self,
        stage: &mut Stage,
        trials: &mut Vec<Trial>,
        goal: &Stats,
        out: &Path,
    ) -> Result<(usize, Value, Vec<Value>)> {
        let mut results = Vec::new();
        for i in search::ranked(trials).into_iter().take(2) {
            let mut h = Hypothesis {
                recipe: trials[i].recipe.clone(),
                normal_scale: trials[i].normal_scale,
                parent: Some(i),
            };
            let mut variants = vec![];
            // Mip filtering can change the effective contrast substantially.
            // One additional residual step, now at the exact output quality.
            for pass in ["delivery", "polish"] {
                let start = Instant::now();
                let id = trials.len();
                let dir = self.tmp.join(format!("final-{id}"));
                let render = self.render(stage, &h, &dir, true)?;
                let stats = self
                    .area
                    .sample(&Image::parse(&png(&render["frames"][0])?)?, false)?;
                search::record(
                    trials,
                    h,
                    pass,
                    (self.job.resolution.unwrap_or(512), 4),
                    (goal, self.target.authored_roughness),
                    stats,
                    start.elapsed().as_millis(),
                );
                let t = &trials[id];
                let item = json!({"trial":id,"family":t.family,"score":t.score,"objective":t.objective,"stats":t.stats});
                variants.push((t.objective, id, dir, render, item));
                if pass == "polish" {
                    break;
                }
                h = t.next(goal, self.target.locked, 1, 0);
                if h.normal_scale == t.normal_scale && pretty(&h.recipe)? == pretty(&t.recipe)? {
                    break;
                }
            }
            variants.sort_by(|a, b| a.0.total_cmp(&b.0));
            results.push(variants.remove(0));
        }
        results.sort_by(|a, b| a.0.total_cmp(&b.0));
        let table = results.iter().map(|r| r.4.clone()).collect();
        let alt = &results[1];
        save(
            out,
            "alternative-setup.json",
            &fs::read(alt.2.join("setup.json"))?,
        )?;
        save(out, "alternative-primary.png", &png(&alt.3["frames"][0])?)?;
        save(out, "alternative-changed.png", &png(&alt.3["frames"][1])?)?;
        let (_, idx, dir, render, _) = results.remove(0);
        fs::rename(dir, out.join("proposal"))?;
        Ok((idx, render, table))
    }
}

struct Observation {
    goal: Stats,
    held: Stats,
    info: Value,
    profiles: spatial::Profiles,
    features: features::Evidence,
    feature_us: u128,
}

fn reference(
    job: &Job,
    input: &Path,
    tmp: &Path,
    out: &Path,
    gpu: &mut Stage,
) -> Result<Observation> {
    let photo = read(&input.join(&job.photo), 32 << 20)?;
    let digest = sha(&photo);
    ensure!(
        job.photo_sha256.as_ref().is_none_or(|x| x == &digest),
        "photograph changed"
    );
    ensure!(
        photo.starts_with(b"\xff\xd8\xff")
            || photo.starts_with(b"\x89PNG\r\n\x1a\n")
            || photo.get(8..12) == Some(b"WEBP"),
        "use a local JPEG, PNG or WebP photograph"
    );
    let mut files = vec![save(tmp, "image.bin", &photo)?];
    let mut mask_sha = None;
    if let Some(p) = &job.mask {
        let bytes = read(&input.join(p), 32 << 20)?;
        ensure!(
            bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
            "use a full-size PNG mask"
        );
        mask_sha = Some(sha(&bytes));
        files.push(save(tmp, "region.png", &bytes)?);
    }
    let v =
        gpu.send(json!({"kind":"photo","files":files,"crop":job.crop,"polygon":job.polygon}))?;
    let raw = png(&v["rgb"])?;
    let img = Image::parse(&raw)?;
    let mask = if v["mask"].is_string() {
        let bytes = png(&v["mask"])?;
        save(out, "reference-mask.png", &bytes)?;
        Some(Image::parse(&bytes)?)
    } else {
        None
    };
    let area = Area::new(&img, mask.as_ref())?;
    save(out, "crop.png", &raw)?;
    save(out, "sample.png", &area.cutout(&img)?)?;
    let info = json!({"sha256":digest,"mask_sha256":mask_sha,"source_px":v["size"],"crop":v["crop"],"polygon":job.polygon,
        "selection":if job.mask.is_some(){"mask"}else if job.polygon.is_some(){"polygon"}else if job.crop.is_some(){"crop"}else{"full photo"}});
    let t = Instant::now();
    let features = area.features(&img)?;
    let feature_us = t.elapsed().as_micros();
    Ok(Observation {
        goal: area.sample(&img, false)?,
        held: area.sample(&img, true)?,
        info,
        features,
        feature_us,
        profiles: area.profiles(&img)?,
    })
}

struct Measurement {
    primary: Value,
    changed: Value,
    structure: spatial::Guard,
    reference_check: evidence::Check,
    geometry_check: score::geometry::Attribution,
    feature_us: u128,
}
fn measure(
    area: &Area,
    out: &Path,
    before: &Value,
    after: &Value,
    neutral: &Value,
    photo: &Observation,
) -> Result<Measurement> {
    let mut rigs = vec![];
    let mut feature_us = photo.feature_us;
    let mut controls: [[score::geometry::Partition; 2]; 2] = Default::default();
    let mut source: [features::Evidence; 2] = Default::default();
    let mut candidate: [features::Evidence; 2] = Default::default();
    let (fit, held) = (&photo.goal, &photo.held);
    let mut profiles = [[[None; 2]; 2]; 2];
    for (i, rig) in ["primary", "changed"].iter().enumerate() {
        let mut images = vec![];
        for (tag, r) in [("before", before), ("after", after), ("neutral", neutral)] {
            let bytes = png(&r["frames"][i])?;
            save(out, &format!("{tag}-{rig}.png"), &bytes)?;
            images.push(Image::parse(&bytes)?);
        }
        profiles[i] = [area.profiles(&images[0])?, area.profiles(&images[1])?];
        let t = Instant::now();
        controls[i] = area.residual(&images[1], &images[2])?;
        source[i] = area.features(&images[0])?;
        candidate[i] = area.features(&images[1])?;
        feature_us += t.elapsed().as_micros();
        let (count, peak) = images[0].outside(&images[1], area)?;
        let a = area.sample(&images[0], false)?;
        let b = area.sample(&images[1], false)?;
        let mut info =
            json!({"outside_pixels_over_one":count,"outside_peak":peak,"before":a,"after":b});
        if i == 0 {
            let av = area.sample(&images[0], true)?;
            let bv = area.sample(&images[1], true)?;
            info["train"] = json!({"before":fit.compare(&a),"after":fit.compare(&b)});
            info["holdout"] = json!({"before":held.compare(&av),"after":held.compare(&bv),"before_stats":av,"after_stats":bv});
        }
        rigs.push(info);
    }
    let t = Instant::now();
    let reference_check = evidence::check(vec![photo.features], source, candidate);
    feature_us += t.elapsed().as_micros();
    Ok(Measurement {
        geometry_check: score::geometry::assess(&reference_check, controls),
        primary: rigs.remove(0),
        changed: rigs.remove(0),
        structure: spatial::check(photo.profiles, profiles[0], profiles[1])
            .corroborate(&reference_check),
        reference_check,
        feature_us,
    })
}

pub fn run(path: &Path, out: &Path) -> Result<Value> {
    let start = Instant::now();
    let bytes = read(path, 1024 * 1024)?;
    let job: Job = serde_json::from_slice(&bytes).context("reading material fit job")?;
    job.validate()?;
    let base = path.parent().context("job directory")?;
    let source = read(&base.join(&job.model), 32 << 20)?;
    let hash = sha(&source);
    ensure!(
        job.input_sha256.as_ref().is_none_or(|x| x == &hash),
        "GLB changed"
    );
    let src = Document::parse(&source)?;
    let target = Target::select(&job, &src.root)?;
    fs::create_dir(out).context("choose a new output directory in an existing folder")?;
    let out = out.canonicalize()?;
    let tmp = out.join(".work");
    fs::create_dir(&tmp)?;
    let scratch = Scratch(tmp);
    let tmp = &scratch.0;
    let file = save(tmp, "source.glb", &source)?;
    let mut gpu = Stage::open()?;
    let photo = reference(&job, base, tmp, &out, &mut gpu)?;
    let (goal, held, reference) = (&photo.goal, &photo.held, &photo.info);
    let before = gpu.send(job.camera(&file, target.slot, &Value::Null, true))?;
    let matte = png(&before["matte"])?;
    save(&out, "visible.png", &matte)?;
    let image = Image::parse(&png(&before["frames"][0])?)?;
    let area = Area::new(&image, Some(&Image::parse(&matte)?))?;
    area.sample(&image, true)?;
    let session = Session {
        job: &job,
        target: &target,
        source: &file,
        tmp,
        area,
        sha: &hash,
        view: before["view"].clone(),
    };
    let ready = start.elapsed().as_millis();
    let mut trials = search::search(
        goal,
        target.locked,
        target.metallic,
        target.authored_roughness,
        job.rounds.unwrap_or(2),
        |h| session.probe(&mut gpu, h),
    )?;
    let searched = start.elapsed().as_millis();
    let (idx, after, finalists) = session.finalists(&mut gpu, &mut trials, goal, &out)?;
    // Guard against stale per-frame light uniforms, transient PMREM uploads,
    // animation or any history dependence in the comparison renderer.
    let repeated = gpu.send(job.camera(&file, target.slot, &session.view, true))?;
    ensure!(
        repeated["frames"] == before["frames"] && repeated["matte"] == before["matte"],
        "baseline did not repeat exactly after the lighting sweep"
    );
    let control_start = Instant::now();
    let mut request = job.camera(&file, target.slot, &session.view, true);
    request["neutral"] = json!(true);
    let control = gpu.send(request)?;
    ensure!(
        control["view"] == before["view"]
            && control["matte"] == before["matte"]
            && control["targets"] == before["targets"],
        "geometry control changed the visible selection"
    );
    let control_ms = control_start.elapsed().as_millis();
    let device = gpu.info.clone();
    drop(gpu);
    let selected = start.elapsed().as_millis();
    let proposal = out.join("proposal");
    // The study is a local editable handoff, with the verbatim source,
    // resolved v2 setup and the camera at rest, never the supplied photograph.
    let setup: Value = serde_json::from_slice(&fs::read(proposal.join("setup.json"))?)?;
    let view = json!({"active":target.binding,"eye":session.view["eye"],"target":session.view["center"],"aspect":1.,
        "track":false,"solo":false,"clip":-1,"seconds":0,"preview":512});
    let mut data = crate::glb::study::header(&setup, &view)?;
    data.extend_from_slice(&source);
    let study = save(&out, "proposal.bdmaterial", &data)?;
    let verified = finish::verify_run(&proposal, &study, true, None)?;
    let receipt: Value = serde_json::from_slice(&fs::read(proposal.join("report.json"))?)?;
    let dst = Document::parse(&fs::read(proposal.join("model.glb"))?)?;
    let audit = target.audit(
        &src,
        &dst,
        after["slot"].as_u64().context("missing material index")? as usize,
    )?;
    ensure!(
        before["view"] == after["view"]
            && before["targets"] == after["targets"]
            && before["animations"] == after["animations"],
        "view or subject changed"
    );
    let area_after = Area::new(&image, Some(&Image::parse(&png(&after["matte"])?)?))?;
    let iou = session.area.intersection_over_union(&area_after);
    ensure!(iou >= 0.995, "selection changed after finishing");
    let Measurement {
        primary,
        changed,
        structure,
        reference_check,
        geometry_check,
        feature_us,
    } = measure(&session.area, &out, &before, &after, &control, &photo)?;
    let winner = &trials[idx];
    let mut metrics = json!({
        "format":"bluedraft.material-fit-report","version":1,"tool":env!("CARGO_PKG_VERSION"),"input_sha256":hash,"job_sha256":sha(&bytes),
        "reference":reference,"target":target,"output_slot":after["slot"],"view":before["view"],"gpu":device,
        "subject_primitives":before["targets"],"matte_iou":iou,"baseline_repeat_exact":true,"audit":audit,"verification":verified,
        "photo_train":goal,"photo_holdout":held,"primary":primary,"changed":changed,"structure":structure,"reference_check":reference_check,"feature_check_us":feature_us,
        "trials":trials,"finalists":finalists,"selected_trial":idx,"family":winner.family,
        "alternative_setup":"alternative-setup.json","study":"proposal.bdmaterial","study_sha256":sha(&data),"recipe":"proposal/plate-01/recipe.json","setup":"proposal/setup.json","model":"proposal/model.glb",
        "resolution":receipt["resolution"],"recipe_sha256":receipt["bindings"][0]["recipe_sha256"],
        "settings":{"rounds":job.rounds.unwrap_or(2),"zoom":job.zoom.unwrap_or(1.1),"direction":job.direction.unwrap_or([0.75,0.55,1.25]),"allow_recolor":job.allow_recolor},
        "metric":"appearance-v1","timings_ms":{"startup_reference_baseline":ready,"search":searched-ready,"finalists_and_close":selected-searched}
    });
    metrics["timings_ms"]["neutral_within_finalists_and_close"] = json!(control_ms);
    metrics["geometry_check"] = json!(geometry_check);
    metrics["geometry_veto"] = json!(geometry_check.keep_source);
    metrics["structure_veto"] = json!(structure.keep_source);
    metrics["reference_veto"] = json!(reference_check.keep_source);
    metrics["reason_codes"] = json!(review::reasons(
        &reference_check,
        std::slice::from_ref(&structure)
    ));
    review::summarize(&mut metrics);
    save(&out, "index.html", review::html(&metrics).as_bytes())?;
    let mut fingerprints = std::collections::BTreeMap::new();
    for name in [
        "index.html",
        "neutral-primary.png",
        "neutral-changed.png",
        "before-primary.png",
        "after-primary.png",
        "before-changed.png",
        "after-changed.png",
        "alternative-primary.png",
        "alternative-changed.png",
        "alternative-setup.json",
        "visible.png",
        "crop.png",
        "sample.png",
        "proposal/setup.json",
        "proposal/plate-01/recipe.json",
        "proposal/report.json",
    ] {
        fingerprints.insert(name, sha(&fs::read(out.join(name))?));
    }
    if out.join("reference-mask.png").exists() {
        fingerprints.insert(
            "reference-mask.png",
            sha(&fs::read(out.join("reference-mask.png"))?),
        );
    }
    metrics["evidence_sha256"] = json!(fingerprints);
    drop(scratch);
    let elapsed = start.elapsed().as_millis();
    metrics["timings_ms"]["verify_and_review"] = json!(elapsed - selected);
    metrics["timings_ms"]["total"] = json!(elapsed);
    save(&out, "report.json", &pretty(&metrics)?)?;
    Ok(
        json!({"report":out.join("report.json"),"review":out.join("index.html"),"study":study,"model":proposal.join("model.glb"),"recipe":proposal.join("plate-01/recipe.json"),
        "family":winner.family,"decision":metrics["decision"],"geometry_veto":geometry_check.keep_source,"geometry_status":geometry_check.status,"structure_veto":structure.keep_source,"reference_status":reference_check.status,"reference_veto":reference_check.keep_source,"reason_codes":metrics["reason_codes"],"missing_features":reference_check.candidate_missing,"feature_check_us":feature_us,"probes":trials.len(),"elapsed_ms":elapsed,
        "train":[primary["train"]["before"]["total"],primary["train"]["after"]["total"]],
        "holdout":[primary["holdout"]["before"]["total"],primary["holdout"]["after"]["total"]]}),
    )
}
