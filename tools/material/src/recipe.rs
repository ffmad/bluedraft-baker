//! Physical surface description. Strict to catch misspelled parameters before a bake.
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const RECIPE_FORMAT: &str = "bluedraft.material-recipe";
pub const MANIFEST_FORMAT: &str = "bluedraft.material";
pub const MAX_SEED: u64 = (1u64 << 53) - 1; // Lossless in JS.

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub format: String,
    pub version: u32,
    pub name: String,
    #[serde(
        default,
        skip_serializing_if = "crate::arithmetic::Arithmetic::is_native"
    )]
    pub math: crate::arithmetic::Arithmetic,
    pub tile_mm: f32,
    pub seed: u64,
    pub resolution: usize,
    pub base: Base,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loom: Option<crate::loom::Loom>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timber: Option<crate::fields::timber::Timber>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<crate::fields::layout::Layout>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub imprints: BTreeMap<String, crate::fields::imprint::Set>,
    pub layers: Vec<Layer>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Base {
    pub albedo: String,
    pub roughness: f32,
    #[serde(default)]
    pub metallic: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub id: String,
    /// Share the same spatial seed between layers (e.g. clasts and rims).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_key: Option<String>,
    #[serde(default = "one")]
    pub opacity: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub albedo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metallic: Option<f32>,
    #[serde(default)]
    pub relief_mm: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<String>,
    #[serde(default)]
    pub invert_mask: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cutouts: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weather: Option<crate::weather::Weather>,
    pub field: Field,
}

fn zero(v: &f32) -> bool {
    *v == 0.
}
fn one() -> f32 {
    1.0
}
fn warp() -> f32 {
    0.18
}
fn octaves() -> u8 {
    4
}
fn default_high() -> f32 {
    1.0
}
fn twist() -> u8 {
    5
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Field {
    Uniform,
    /// Smooth fractal noise through a ramp. Low and high in normalized density.
    Noise {
        scale_mm: f32,
        #[serde(default = "octaves")]
        octaves: u8,
        #[serde(default)]
        low: f32,
        #[serde(default = "default_high")]
        high: f32,
        #[serde(default)]
        elongation: Option<[f32; 2]>,
        #[serde(default, skip_serializing_if = "zero")]
        warp: f32,
        /// Stepped interfaces between contiguous densities.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        terraces: Option<u8>,
    },
    /// Distorted boundaries between neighboring grains, or grain fill.
    Cells {
        scale_mm: f32,
        #[serde(default = "warp")]
        warp: f32,
        #[serde(default)]
        edge_mm: Option<f32>,
        #[serde(default)]
        edge_variation: f32,
        #[serde(default, skip_serializing_if = "zero")]
        edge_wear: f32,
    },
    /// Mineral seam centered on a distorted isocontour.
    Vein {
        scale_mm: f32,
        width_mm: f32,
        #[serde(default = "warp")]
        warp: f32,
        #[serde(default)]
        broken: f32,
    },
    /// Elliptical particles with a tapered cross section.
    Scatter {
        spacing_mm: f32,
        diameter_mm: f32,
        #[serde(default = "one")]
        aspect: f32,
        #[serde(default)]
        angle_deg: Option<f32>,
        #[serde(default)]
        spread_deg: f32,
    },
    /// An oriented, tapered stroke with optional secondary forks.
    Strand {
        spacing_mm: f32,
        length_mm: f32,
        width_mm: f32,
        #[serde(default)]
        angle_deg: Option<f32>,
        #[serde(default)]
        spread_deg: f32,
        #[serde(default)]
        bend: f32,
        #[serde(default)]
        jaggedness: f32,
        #[serde(default)]
        fork: f32,
    },
    /// Different projections share the same instance ids and profiles.
    Imprint {
        set: String,
        channel: crate::fields::imprint::Channel,
    },
    Timber {
        channel: crate::fields::timber::Channel,
    },
    Yarn {
        channel: crate::loom::Channel,
    },
    /// True alternating over/under yarn paths with twisted filament bundles.
    Weave {
        pitch_mm: f32,
        #[serde(default = "one")]
        fill: f32,
        #[serde(default = "twist")]
        strands: u8,
        #[serde(default)]
        twill: bool,
    },
}

pub fn check_id(s: &str) -> Result<()> {
    ensure!(
        !s.is_empty()
            && s.len() <= 64
            && s.as_bytes()[0].is_ascii_lowercase()
            && s.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-'),
        "use a lowercase ASCII id starting with a letter (up to 64 characters)"
    );
    ensure!(
        !matches!(s, "con" | "prn" | "aux" | "nul")
            && !(s.len() == 4
                && (s.starts_with("com") || s.starts_with("lpt"))
                && s.as_bytes()[3].is_ascii_digit()),
        "reserved id {s}"
    );
    Ok(())
}

/// Blend in linear light. Write sRGB only at the encoding boundary.
pub fn linear_rgb(hex: &str) -> Result<[f32; 3]> {
    linear_rgb_for(hex, Default::default())
}

pub fn linear_rgb_for(hex: &str, math: crate::arithmetic::Arithmetic) -> Result<[f32; 3]> {
    ensure!(
        hex.len() == 7 && hex.starts_with('#') && hex[1..].bytes().all(|c| c.is_ascii_hexdigit()),
        "expected #rrggbb, got {hex:?}"
    );
    let rgb = u32::from_str_radix(&hex[1..], 16)?;
    Ok([16, 8, 0].map(|shift| {
        let v = ((rgb >> shift) & 255) as f32 / 255.;
        if v <= 0.04045 {
            v / 12.92
        } else {
            math.pow((v + 0.055) / 1.055, 2.4)
        }
    }))
}

fn bound(field: &str, v: f32, lo: f32, hi: f32) -> Result<()> {
    ensure!(
        (lo..=hi).contains(&v),
        "{field} must be in {lo}..={hi}, got {v}"
    );
    Ok(())
}

impl Recipe {
    pub fn source_mm(&self) -> f32 {
        self.tile_mm / self.layout.map_or(1, |l| l.copies()) as f32
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.format == RECIPE_FORMAT && self.version == 1,
            "expected {RECIPE_FORMAT} version 1"
        );
        check_id(&self.name).context("invalid material name")?;
        bound("tile_mm", self.tile_mm, 0.01, 100000.)?;
        ensure!(
            self.seed <= MAX_SEED,
            "seed exceeds the exact JSON integer range"
        );
        ensure!(
            (16..=4096).contains(&self.resolution),
            "resolution must be in 16..=4096"
        );
        ensure!(self.layers.len() <= 32, "max 32 layers");
        linear_rgb(&self.base.albedo).context("base colour")?;
        bound("base.roughness", self.base.roughness, 0., 1.)?;
        bound("base.metallic", self.base.metallic, 0., 1.)?;
        if let Some(timber) = self.timber {
            timber.validate(self.source_mm())?;
            ensure!(
                !matches!(self.layout, Some(crate::fields::layout::Layout::Hex { .. })),
                "hex blending breaks long grain. Choose grid or grow"
            );
        }
        if let Some(loom) = self.loom {
            loom.validate()?;
        }
        if let Some(layout) = self.layout {
            layout.validate(self)?;
            bound("source tile", self.source_mm(), 0.01, 100000.)?;
        }
        ensure!(
            self.imprints.len() <= crate::fields::imprint::MAX_SETS,
            "at most 12 imprint sets"
        );
        for (id, spec) in &self.imprints {
            check_id(id)?;
            spec.validate(self.source_mm())
                .with_context(|| format!("imprint {id}"))?;
        }
        if let Some(first) = self.layers.iter().position(|l| l.weather.is_some()) {
            ensure!(first > 0, "weather needs an earlier substrate layer");
        }
        let mut ids = BTreeSet::new();
        for l in &self.layers {
            if let Field::Imprint { ref set, .. } = l.field {
                ensure!(
                    self.imprints.contains_key(set),
                    "unknown imprint set {set:?}"
                );
                ensure!(
                    l.field_key.is_none(),
                    "imprints use their set identifier as the spatial key"
                );
            }
            if matches!(l.field, Field::Timber { .. }) {
                ensure!(
                    self.timber.is_some() && l.field_key.is_none(),
                    "timber layers share a timber specification and do not take a field_key"
                );
            }
            if matches!(l.field, Field::Yarn { .. }) {
                ensure!(
                    self.loom.is_some(),
                    "yarn field requires a loom specification"
                );
            }
            check_id(&l.id).with_context(|| format!("layer {:?}", l.id))?;
            if let Some(m) = &l.mask {
                ensure!(
                    ids.contains(m),
                    "{}.mask must refer to an earlier layer (got {m})",
                    l.id
                );
            } else {
                ensure!(!l.invert_mask, "{}.invert_mask needs mask", l.id);
            }
            let mut seen = BTreeSet::new();
            for other in &l.cutouts {
                ensure!(
                    ids.contains(other) && seen.insert(other),
                    "{}.cutouts must reference distinct earlier layers (got {other})",
                    l.id
                );
            }
            ensure!(ids.insert(l.id.clone()), "duplicate layer id {}", l.id);
            l.validate(self.source_mm())
                .with_context(|| format!("layer {}", l.id))?;
        }
        Ok(())
    }
}

impl Layer {
    fn validate(&self, tile: f32) -> Result<()> {
        if let Some(c) = &self.albedo {
            linear_rgb(c)?;
        }
        if let Some(v) = self.roughness {
            bound("roughness", v, 0., 1.)?;
        }
        if let Some(v) = self.metallic {
            bound("metallic", v, 0., 1.)?;
        }
        if let Some(id) = &self.field_key {
            check_id(id).context("invalid field_key")?;
        }
        bound("relief_mm", self.relief_mm, -tile, tile)?;
        bound("opacity", self.opacity, 0., 1.)?;
        if let Some(w) = self.weather {
            w.validate(tile)?;
        }
        let length = |key, v| bound(key, v, tile / 65536., tile);
        match self.field {
            Field::Noise {
                scale_mm,
                octaves,
                low,
                high,
                elongation,
                warp,
                terraces,
            } => {
                bound("warp", warp, 0., 1.)?;
                if let Some(t) = terraces {
                    ensure!((2..=32).contains(&t), "terraces must be 2..=32");
                }
                length("scale_mm", scale_mm)?;
                ensure!((1..=8).contains(&octaves), "octaves must be in 1..=8");
                bound("low", low, 0., 1.)?;
                bound("high", high, 0., 1.)?;
                ensure!(high > low, "high must be greater than low");
                for ratio in elongation.unwrap_or([1., 1.]) {
                    bound("elongation", ratio, 1., 128.)?;
                }
            }
            Field::Cells {
                scale_mm,
                warp,
                edge_mm,
                edge_variation,
                edge_wear,
            } => {
                bound("edge_wear", edge_wear, 0., 1.)?;
                ensure!(
                    edge_wear == 0. || edge_mm.is_some(),
                    "edge_wear needs edge_mm"
                );
                length("scale_mm", scale_mm)?;
                bound("warp", warp, 0., 1.)?;
                bound("edge_variation", edge_variation, 0., 1.)?;
                ensure!(
                    edge_variation == 0. || edge_mm.is_some(),
                    "edge_variation needs edge_mm"
                );
                if let Some(w) = edge_mm {
                    length("edge_mm", w)?;
                    ensure!(w <= scale_mm, "edge_mm exceeds scale_mm");
                }
            }
            Field::Vein {
                scale_mm,
                width_mm,
                warp,
                broken,
            } => {
                length("scale_mm", scale_mm)?;
                length("width_mm", width_mm)?;
                ensure!(width_mm <= scale_mm, "width_mm exceeds scale_mm");
                bound("warp", warp, 0., 1.)?;
                bound("broken", broken, 0., 1.)?;
            }
            Field::Scatter {
                spacing_mm,
                diameter_mm,
                aspect,
                angle_deg,
                spread_deg,
            } => {
                length("spacing_mm", spacing_mm)?;
                length("diameter_mm", diameter_mm)?;
                ensure!(
                    diameter_mm <= spacing_mm * 1.5,
                    "diameter_mm must be at most 1.5 x spacing_mm"
                );
                bound("aspect", aspect, 0.01, 1.)?;
                if let Some(a) = angle_deg {
                    bound("angle_deg", a, -360., 360.)?;
                } else {
                    ensure!(spread_deg == 0., "spread_deg needs angle_deg");
                }
                bound("spread_deg", spread_deg, 0., 180.)?;
            }
            Field::Strand {
                spacing_mm,
                length_mm,
                width_mm,
                angle_deg,
                spread_deg,
                bend,
                jaggedness,
                fork,
            } => {
                length("spacing_mm", spacing_mm)?;
                length("length_mm", length_mm)?;
                length("width_mm", width_mm)?;
                ensure!(
                    length_mm <= 2. * spacing_mm,
                    "length_mm must be at most twice spacing_mm"
                );
                ensure!(
                    width_mm <= length_mm * 0.5,
                    "width_mm must be at most half length_mm"
                );
                if let Some(a) = angle_deg {
                    bound("angle_deg", a, -360., 360.)?;
                } else {
                    ensure!(spread_deg == 0., "spread_deg needs angle_deg");
                }
                bound("spread_deg", spread_deg, 0., 180.)?;
                bound("bend", bend, 0., 1.)?;
                bound("jaggedness", jaggedness, 0., 1.)?;
                bound("fork", fork, 0., 1.)?;
            }
            Field::Timber { .. } | Field::Yarn { .. } | Field::Imprint { .. } | Field::Uniform => {}
            Field::Weave {
                pitch_mm,
                fill,
                strands,
                twill,
            } => {
                length("pitch_mm", pitch_mm)?;
                ensure!(
                    pitch_mm <= tile / if twill { 4. } else { 2. },
                    "tile must fit a full weave repeat"
                );
                bound("fill", fill, 0.05, 1.)?;
                ensure!((1..=16).contains(&strands), "strands must be in 1..=16");
            }
        }
        Ok(())
    }
}
