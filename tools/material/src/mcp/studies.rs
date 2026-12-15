//! Optional agent handoff for the one assembly chosen by the person running
//! this process. The client cannot name a source path, retarget assignments,
//! modify the input or bypass a trial by calling the export tool directly.
use super::*;
use crate::glb::{finish, study};
use std::collections::BTreeSet;

pub(super) struct Project {
    source: study::Source,
    setup: Value,
    preview: Option<Proposal>,
}

struct Proposal {
    key: String,
    setup: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Read {
    material: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Edit {
    material: String,
    preset: Option<String>,
    recipe: Option<Recipe>,
    seed: Option<u64>,
    normal_scale: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Trial {
    changes: Vec<Edit>,
    res: Option<usize>,
    samples: Option<u8>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Commit {
    output: String,
    review_sha256: String,
}

impl Project {
    pub(super) fn open(path: &Path, max_res: usize) -> Result<Self> {
        let source = study::open(path)?;
        let setup: Value = serde_json::from_slice(&source.setup)?;
        let wrap = setup["bindings"]
            .as_array()
            .is_some_and(|r| r.iter().any(|b| b["wrap"] == true));
        ensure!(
            max_res >= if wrap { 512 } else { 128 },
            "increase --max-res for this study (128 minimum, 512 with wrap)"
        );
        // Validate all references and bindings, but do not render anything.
        finish::study_trial(&setup, &source, None)?;
        Ok(Self {
            source,
            setup,
            preview: None,
        })
    }
    pub(super) fn tools(&self, host: &Host) -> Vec<Value> {
        let names = self.setup["bindings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b["material"].clone())
            .collect::<Vec<_>>();
        let m = json!({"type":"string","enum":names});
        let edit = json!({"type":"object","required":["material"],"additionalProperties":false,
    "properties":{"material":m,"preset":{"type":"string","enum":host.presets()},"recipe":{"type":"object"},"seed":{"type":"integer","minimum":0,"maximum":MAX_SEED},"normal_scale":{"type":"number","minimum":0,"maximum":8}}});
        let choices = [128, 256, 512, 1024]
            .into_iter()
            .filter(|n| *n <= host.max_res)
            .collect::<Vec<_>>();
        let samples = [1, 4, 16]
            .into_iter()
            .filter(|n| *n <= host.max_samples)
            .collect::<Vec<_>>();
        let describe = |name: &str,
                        description: &str,
                        properties: Value,
                        required: &[&str],
                        read: bool| {
            json!({
              "name":name,"description":description,"inputSchema":{"type":"object","properties":properties,"required":required,"additionalProperties":false},
              "annotations":{"readOnlyHint":read,"destructiveHint":false,"openWorldHint":false,"idempotentHint":read}
            })
        };
        vec![
     describe("material_study","List the assignments in the operator's single snapshot. Supply one exact material label to read its editable recipe. Does not return mesh or image bytes.",json!({"material":m}),&[],true),
     describe("material_try_finish","Review all proposed changes against the original study without writing. Supply each changed label once, with a preset OR complete recipe, or only seed or normal_scale. Latest trial replaces any previous proposal. No retargeting.",json!({"res":{"type":"integer","enum":choices},"samples":{"type":"integer","enum":samples},"changes":{"type":"array","items":edit,"maxItems":8}}),&["changes"],true),
     describe("material_finish","Bake only the latest successful proposal. Pass its exact review hash and a new workspace identifier. Includes a portable study with the original private GLB.",json!({"review_sha256":{"type":"string","pattern":"^[a-f0-9]{64}$"},"output":schema::id()}),&["output","review_sha256"],false)
   ]
    }
    fn describe(&self, arg: Read) -> Result<Value> {
        let mut result = Vec::new();
        for slot in self.setup["bindings"].as_array().unwrap() {
            let r = &slot["recipe"];
            let name = slot["material"].as_str().unwrap();
            if let Some(request) = arg.material.as_deref() {
                if request == name {
                    return Ok(json!({"binding":slot,"input_sha256":self.setup["input_sha256"]}));
                }
                continue;
            }
            result.push(json!({"material":name,"mapping": if slot["wrap"]==true{"wrap"}else if slot["panels"]==true{"panels"}else{"existing"},"part":slot["part"],"detail_only":slot["detail_only"],"normal_scale":slot["normal_scale"],"recipe":r["name"],"tile_mm":r["tile_mm"],"seed":r["seed"]}));
        }
        ensure!(arg.material.is_none(), "unknown study assignment");
        Ok(
            json!({"input_sha256":self.setup["input_sha256"],"bindings":result,
     "res":self.setup["resolution"],"samples":self.setup["samples"],"includes_original":true}),
        )
    }
    fn prepare(&self, host: &Host, trial: Trial) -> Result<(Proposal, Value)> {
        let mut setup = self.setup.clone();
        if let Some(n) = trial.res {
            setup["resolution"] = json!(n);
        }
        if let Some(n) = trial.samples {
            setup["samples"] = json!(n);
        }
        ensure!(
            setup["resolution"]
                .as_u64()
                .is_some_and(|v| v <= host.max_res as u64)
                && setup["samples"]
                    .as_u64()
                    .is_some_and(|v| v <= host.max_samples as u64),
            "study quality exceeds server limits, specify res and samples explicitly"
        );
        let mut seen = BTreeSet::new();
        ensure!(trial.changes.len() <= 8, "at most eight changes");
        let mut changed = Vec::new();
        let slots = setup["bindings"].as_array_mut().unwrap();
        for e in trial.changes {
            ensure!(
                seen.insert(e.material.clone()),
                "duplicate change for a material"
            );
            let b = slots
                .iter_mut()
                .find(|b| b["material"] == e.material)
                .context("unknown study assignment")?;
            let before = b.clone();
            ensure!(
                e.normal_scale.is_some()
                    || e.seed.is_some()
                    || e.preset.is_some()
                    || e.recipe.is_some(),
                "empty change"
            );
            let mut r = match (e.preset, e.recipe) {
                (None, None) => None,
                (Some(id), None) => Some(host.source(&id)?),
                (None, Some(r)) => Some(r),
                _ => bail!("choose a preset or inline recipe"),
            };
            if let Some(r) = r.as_mut() {
                r.math = crate::arithmetic::Arithmetic::PortableV1;
                r.validate()?;
                b["recipe"] = recipe_value(r)?;
            }
            if let Some(seed) = e.seed {
                b["recipe"]["seed"] = json!(seed);
            }
            if let Some(strength) = e.normal_scale {
                ensure!(
                    (0.0..=8.0).contains(&strength),
                    "normal_scale must be within 0 to 8"
                );
                b["normal_scale"] = json!(strength);
            }
            let summary = |v: &Value| -> Result<Value> {
                let r = &v["recipe"];
                Ok(
                    json!({"recipe":r["name"],"tile_mm":r["tile_mm"],"seed":r["seed"],"normal_scale":v["normal_scale"],"recipe_sha256":bundle::sha(&serde_json::to_vec(r)?)}),
                )
            };
            if before != *b {
                changed.push(json!({"material":e.material,"part":b["part"],"before":summary(&before)?,"after":summary(b)?}));
            }
        }
        let mut preview = finish::study_trial(&setup, &self.source, None)?;
        // The complete setup includes the pinned source digest. Bind the decision
        // to the saved view as well. No prompt, token or operator path is persisted.
        let key = bundle::sha(&study::header(&setup, &self.source.view)?);
        preview["review_sha256"] = json!(key);
        preview["changes"] = json!(changed);
        preview["includes_original"] = json!(true);
        Ok((Proposal { key, setup }, preview))
    }
}

impl Host {
    pub(super) fn study_call(&mut self, name: &str, args: Value) -> Result<Value> {
        let project = self.study.as_ref().context("start with --study")?;
        match name {
            "material_study" => project.describe(serde_json::from_value(args)?),
            "material_try_finish" => {
                self.study.as_mut().unwrap().preview = None;
                let project = self.study.as_ref().unwrap();
                let (proposal, result) = project.prepare(self, serde_json::from_value(args)?)?;
                self.study.as_mut().unwrap().preview = Some(proposal);
                Ok(result)
            }
            "material_finish" => {
                let confirm: Commit = serde_json::from_value(args)?;
                check_id(&confirm.output)?;
                let proposal = project
                    .preview
                    .as_ref()
                    .context("run material_try_finish first")?;
                ensure!(
                    proposal.key == confirm.review_sha256,
                    "stale review hash, use the latest material_try_finish"
                );
                let dir = self.root.join(confirm.output);
                ensure!(!dir.try_exists()?, "use a fresh output identifier");
                let receipt = finish::study_trial(&proposal.setup, &project.source, Some(&dir))?;
                let study = dir.join("study.bdmaterial");
                let check = finish::verify_run(&dir, &study, false, None)?;
                Ok(
                    json!({"review_sha256":proposal.key,"input_sha256":receipt["input_sha256"],
        "output_sha256":receipt["output_sha256"],"output_bytes":receipt["output_bytes"],
        "verified":check["verified"],"model":dir.join("model.glb"),"study":study,
        "report":dir.join("report.json"),"bindings":receipt["bindings"].as_array().map(|v|v.len())}),
                )
            }
            _ => bail!("unknown study operation"),
        }
    }
}
