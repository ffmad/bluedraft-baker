use super::search::Hypothesis;
use crate::glb::Document;
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Job {
    pub format: String,
    pub version: u32,
    pub model: PathBuf,
    pub photo: PathBuf,
    pub node: usize,
    pub material: String,
    pub slot: Option<usize>,
    pub input_sha256: Option<String>,
    pub photo_sha256: Option<String>,
    pub crop: Option<[u32; 4]>,
    pub polygon: Option<Vec<[u32; 2]>>,
    pub mask: Option<PathBuf>,
    pub direction: Option<[f64; 3]>,
    pub zoom: Option<f64>,
    #[serde(default)]
    pub allow_recolor: bool,
    #[serde(default)]
    pub detail_only: bool,
    pub use_roughness_prior: Option<bool>,
    pub resolution: Option<usize>,
    pub rounds: Option<u8>,
}

pub fn read(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let meta = fs::metadata(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        meta.is_file() && meta.len() > 0 && meta.len() <= limit,
        "missing or oversized input: {}",
        path.display()
    );
    Ok(fs::read(path)?)
}

impl Job {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.format == "bluedraft.material-fit" && self.version == 1,
            "expected bluedraft.material-fit v1"
        );
        ensure!(
            !self.material.trim().is_empty() && self.material.encode_utf16().count() <= 150,
            "choose an exact source material name up to 150 characters"
        );
        ensure!(
            self.mask.is_none() || self.polygon.is_none(),
            "use a full-frame mask or polygon, not both"
        );
        ensure!(
            self.polygon
                .as_ref()
                .is_none_or(|p| (3..=256).contains(&p.len())),
            "polygon requires 3..=256 points"
        );
        ensure!(
            self.direction.is_none_or(
                |v| v.iter().all(|f| f.abs() <= 10000.) && v.iter().any(|f| f.abs() > 1e-6)
            ),
            "choose a nonzero direction"
        );
        ensure!(
            (0.2..=4.).contains(&self.zoom.unwrap_or(1.)),
            "zoom must be between 0.2 and 4"
        );
        ensure!(
            matches!(self.resolution, None | Some(256 | 512 | 1024)),
            "choose resolution 256, 512 or 1024"
        );
        ensure!(
            (1..=3).contains(&self.rounds.unwrap_or(2)),
            "rounds must be 1, 2 or 3"
        );
        ensure!(
            !self.allow_recolor || !self.detail_only,
            "contradictory color policy"
        );
        Ok(())
    }
    pub fn camera(&self, glb: &Path, slot: usize, view: &Value, evidence: bool) -> Value {
        json!({"kind":"model","files":[glb],"node":self.node,"slot":slot,
            "direction":self.direction.unwrap_or([0.75,0.55,1.25]),"zoom":self.zoom.unwrap_or(1.1),
            "view":view,"size":576,"matte":evidence,"relight":evidence})
    }
}

#[derive(Serialize)]
pub struct Target {
    pub node: usize,
    pub slot: usize,
    pub source: String,
    pub binding: String,
    pub users: usize,
    pub part: Option<Value>,
    pub locked: bool,
    pub reason: &'static str,
    pub metallic: f32,
    pub authored_roughness: Option<f32>,
}

impl Target {
    pub fn select(j: &Job, root: &Value) -> Result<Self> {
        ensure!(
            root["scenes"].as_array().is_some_and(|a| a.len() == 1),
            "use one scene"
        );
        ensure!(
            !root["extensionsUsed"]
                .as_array()
                .is_some_and(|ext| ext.iter().any(|s| matches!(
                    s.as_str(),
                    Some(
                        "KHR_materials_variants"
                            | "KHR_animation_pointer"
                            | "EXT_mesh_gpu_instancing"
                            | "EXT_meshopt_compression"
                            | "KHR_draco_mesh_compression"
                    )
                ))),
            "expand variants, compressed or instanced sources before fitting"
        );
        ensure!(
            root["images"].as_array().is_none_or(|images| images
                .iter()
                .all(|im| im.get("uri").is_none() && im.get("bufferView").is_some())),
            "use embedded GLB images"
        );
        let mats = root["materials"].as_array().context("missing materials")?;
        let matches: Vec<usize> = mats
            .iter()
            .enumerate()
            .filter(|(_, m)| m["name"] == j.material)
            .map(|(i, _)| i)
            .collect();
        let repeated = matches.len() > 1;
        ensure!(!matches.is_empty(), "unknown material");
        ensure!(
            !repeated || j.slot.is_some(),
            "duplicate material names need a numeric slot"
        );
        let slot = j.slot.unwrap_or(matches[0]);
        ensure!(matches.contains(&slot), "material and slot disagree");
        let nodes = root["nodes"].as_array().context("missing nodes")?;
        let uses = |n: &Value| {
            n["mesh"].as_u64().is_some_and(|idx| {
                root["meshes"][idx as usize]["primitives"]
                    .as_array()
                    .is_some_and(|ps| ps.iter().any(|p| p["material"] == slot))
            })
        };
        ensure!(
            nodes.get(j.node).is_some_and(uses),
            "target node does not use that material"
        );
        let users = nodes.iter().filter(|n| uses(n)).count();
        let m = &mats[slot];
        let pbr = &m["pbrMetallicRoughness"];
        ensure!(
            m["extensions"].get("KHR_materials_unlit").is_none()
                && m["extensions"]
                    .get("KHR_materials_pbrSpecularGlossiness")
                    .is_none(),
            "standard metallic-roughness materials required"
        );
        ensure!(
            pbr.get("metallicRoughnessTexture").is_none()
                || pbr["metallicFactor"].as_f64() == Some(0.),
            "per-pixel metal masks require a separate protected binding"
        );
        // With a texture the factor is just a multiplier, not the authored finish.
        let authored_roughness = if pbr.get("metallicRoughnessTexture").is_some()
            || j.use_roughness_prior == Some(false)
        {
            None
        } else {
            pbr["roughnessFactor"].as_f64().map(|x| x as f32)
        };
        ensure!(
            authored_roughness.is_none_or(|v| (0.0..=1.0).contains(&v)),
            "invalid roughness factor"
        );
        let metallic = pbr["metallicFactor"].as_f64().unwrap_or(1.) as f32;
        ensure!((0.0..=1.0).contains(&metallic), "invalid metallic factor");
        let alpha = m["alphaMode"].as_str().unwrap_or("OPAQUE") != "OPAQUE"
            || pbr["baseColorFactor"][3].as_f64().unwrap_or(1.) < 1.;
        let textured = pbr.get("baseColorTexture").is_some();
        let (locked, reason) = if alpha {
            (true, "alpha protected")
        } else if j.detail_only {
            (true, "detail only requested")
        } else if textured && !j.allow_recolor {
            (true, "existing artwork protected")
        } else if textured {
            (false, "texture replacement explicitly enabled")
        } else {
            (false, "untextured surface")
        };
        let mut binding = j.material.clone();
        let part = if users > 1 || repeated {
            let mut part = json!({"source":j.material,"node":j.node});
            if repeated {
                binding.push_str(&format!(" [{slot}]"));
                part["slot"] = json!(slot);
            }
            binding.push_str(&format!(" / #{}", j.node));
            while mats.iter().any(|x| x["name"] == binding) {
                binding.push('_')
            }
            Some(part)
        } else {
            None
        };
        Ok(Self {
            node: j.node,
            slot,
            source: j.material.clone(),
            binding,
            users,
            part,
            locked,
            reason,
            metallic,
            authored_roughness,
        })
    }
    pub fn setup(&self, sha: &str, h: &Hypothesis, res: usize, samples: u8) -> Value {
        let mut item = json!({"material":self.binding,"wrap":true,"panels":true,"detail_only":self.locked,"normal_scale":h.normal_scale,"recipe":h.recipe});
        if let Some(part) = &self.part {
            item["part"] = part.clone()
        }
        json!({"format":"bluedraft.material-setup","version":2,"input_sha256":sha,
            "resolution":res,"samples":samples,"bindings":[item]})
    }

    /// Check exact node isolation in addition to the native finish verifier.
    pub fn audit(&self, src: &Document, dst: &Document, new_slot: usize) -> Result<Value> {
        let a = &src.root;
        let b = &dst.root;
        ensure!(
            dst.bin.starts_with(&src.bin),
            "source binary prefix changed"
        );
        for key in ["animations", "skins", "cameras", "scenes"] {
            ensure!(a[key] == b[key], "{key} changed")
        }
        for key in ["images", "textures", "accessors", "bufferViews", "samplers"] {
            if let Some(arr) = a[key].as_array() {
                ensure!(
                    b[key].as_array().is_some_and(|v| v.starts_with(arr)),
                    "source {key} changed"
                );
            }
        }
        for (i, mat) in a["materials"].as_array().unwrap().iter().enumerate() {
            if i != new_slot {
                ensure!(mat == &b["materials"][i], "material {i} changed")
            }
        }
        let src_nodes = a["nodes"].as_array().unwrap();
        ensure!(
            b["nodes"]
                .as_array()
                .is_some_and(|v| v.len() == src_nodes.len()),
            "node count changed"
        );
        for (i, n) in src_nodes.iter().enumerate() {
            if i == self.node {
                let mut selected = b["nodes"][i].clone();
                selected["mesh"] = n["mesh"].clone();
                ensure!(selected == *n, "target node changed");
            } else {
                ensure!(n == &b["nodes"][i], "node {i} changed");
                if let Some(mesh) = n["mesh"].as_u64() {
                    ensure!(
                        a["meshes"][mesh as usize] == b["meshes"][mesh as usize],
                        "another node's mesh changed"
                    )
                }
            }
        }
        let before = &a["materials"][self.slot];
        let after = &b["materials"][new_slot];
        for key in [
            "alphaMode",
            "alphaCutoff",
            "doubleSided",
            "extensions",
            "emissiveTexture",
            "emissiveFactor",
        ] {
            ensure!(before[key] == after[key], "protected {key} changed");
        }
        if self.locked {
            for key in ["baseColorTexture", "baseColorFactor"] {
                ensure!(
                    before["pbrMetallicRoughness"][key] == after["pbrMetallicRoughness"][key],
                    "protected {key} changed"
                );
            }
        }
        Ok(
            json!({"other_nodes_unchanged":src_nodes.len()-1,"clips_unchanged":a["animations"].as_array().map_or(0,Vec::len),"bin_prefix_verified":true,"images_preserved":a["images"].as_array().map_or(0,Vec::len),"alpha_preserved":true,"base_color_protected":self.locked}),
        )
    }
}
