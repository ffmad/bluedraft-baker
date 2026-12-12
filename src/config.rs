use crate::Job;
use anyhow::{bail, ensure, Context, Result};
use glam::Vec3;
use glob::{MatchOptions, Pattern};
use serde_json::{json, Value as V};

pub trait Options {
    fn num(&self, key: &str, default: f32) -> f32;
    fn usize(&self, key: &str, default: usize) -> usize;
    fn text<'a>(&'a self, key: &str, default: &'a str) -> &'a str;
    fn flag(&self, key: &str, default: bool) -> bool;
    fn items(&self) -> &[V];
    fn vec3(&self) -> Option<Vec3>;
    fn merge(&mut self, other: &V);
}
impl Options for V {
    fn num(&self, k: &str, d: f32) -> f32 {
        self[k].as_f64().map(|v| v as f32).unwrap_or(d)
    }
    fn usize(&self, k: &str, d: usize) -> usize {
        self[k]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(d)
    }
    fn text<'a>(&'a self, k: &str, d: &'a str) -> &'a str {
        self[k].as_str().unwrap_or(d)
    }
    fn flag(&self, k: &str, d: bool) -> bool {
        self[k].as_bool().unwrap_or(d)
    }
    fn items(&self) -> &[V] {
        self.as_array().map(Vec::as_slice).unwrap_or_default()
    }
    fn vec3(&self) -> Option<Vec3> {
        let a = self.as_array()?;
        let v = Vec3::new(
            a.first()?.as_f64()? as f32,
            a.get(1)?.as_f64()? as f32,
            a.get(2)?.as_f64()? as f32,
        );
        v.is_finite().then_some(v)
    }
    fn merge(&mut self, other: &V) {
        if let (Some(target), Some(map)) = (self.as_object_mut(), other.as_object()) {
            target.extend(map.clone());
        }
    }
}
pub fn patterns(v: &V) -> Result<Vec<Pattern>> {
    v.items()
        .iter()
        .map(|s| {
            Ok(Pattern::new(
                s.as_str().context("Expected a wildcard string")?,
            )?)
        })
        .collect()
}
pub fn matches(patterns: &[Pattern], name: &str) -> bool {
    patterns.iter().any(|p| {
        p.matches_with(
            name,
            MatchOptions {
                case_sensitive: false,
                ..Default::default()
            },
        )
    })
}
pub fn load(job: &Job) -> Result<V> {
    let raw = std::fs::read_to_string(&job.config)
        .with_context(|| format!("Reading {:?}", job.config))?;
    let mut cfg: V = if job
        .config
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"))
    {
        toml::from_str(&raw)?
    } else {
        serde_json::from_str(&raw)?
    };
    ensure!(cfg.is_object(), "Expected a JSON or TOML object");
    if cfg["preset"] == "industrial_clean" {
        let defaults = json!({"env_calibration":1.0,"dust":{"strength":0.0},"ao_scope":"cutaway","ao_sm_res":512,"macro_mottle":0.015});
        for (k, v) in defaults.as_object().unwrap() {
            if cfg.get(k).is_none() {
                cfg[k] = v.clone();
            }
        }
    }
    if let Some(n) = job.ao_dirs {
        cfg["ao_dirs"] = json!(n);
    }
    for k in [
        "atlas_groups",
        "layers",
        "split_patterns",
        "exclude_from_atlas",
        "decals",
        "interior_layers",
    ] {
        ensure!(cfg[k].is_null() || cfg[k].is_array(), "{k} must be a list");
    }
    if cfg["atlas_groups"].items().is_empty() {
        cfg["atlas_groups"] = json!([{"name":"main"}]);
    }
    for g in cfg["atlas_groups"].items() {
        ensure!(
            g.is_object() && (g["patterns"].is_null() || g["patterns"].is_array()),
            "Invalid atlas group"
        );
        if let Some(name) = g["name"].as_str() {
            ensure!(!name.contains(['/', '\\', '\0']), "Unsafe atlas name");
        }
        for key in ["size", "res"] {
            ensure!(
                g[key].is_null() || g[key].as_u64().is_some(),
                "{key} must be a positive integer"
            );
        }
    }
    for k in ["res", "ao_dirs", "ao_sm_res", "webp_quality"] {
        ensure!(
            cfg[k].is_null() || cfg[k].as_u64().is_some(),
            "{k} must be an integer"
        );
    }
    let (d, s) = (cfg.usize("ao_dirs", 48), cfg.usize("ao_sm_res", 280));
    ensure!(
        (1..=512).contains(&d)
            && (8..=4096).contains(&s)
            && d.max(32) as u64 * s as u64 * s as u64 <= 268435456,
        "Invalid or oversized AO settings"
    );
    ensure!(
        cfg.usize("webp_quality", 90) <= 100,
        "webp_quality must be 0..100"
    );
    ensure!(
        matches!(
            cfg.text("team_mask", "none"),
            "none" | "baseColorAlpha" | "splitZones"
        ),
        "Unsupported team_mask"
    );
    ensure!(
        matches!(cfg.text("group_mode", "single"), "single" | "layers"),
        "Unsupported group_mode"
    );
    if !job.no_webp && !cfg!(feature = "webp-quality") && cfg.get("webp_quality").is_some() {
        bail!("This lossless-only build has no adjustable WebP encoder");
    }
    Ok(cfg)
}
