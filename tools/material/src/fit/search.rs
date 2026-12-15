//! Bounded recipe search. No project, node or material names are provided to the optimizer.
use super::score::{Score, Stats};
use crate::{arithmetic::Arithmetic, recipe::Recipe};
use anyhow::{ensure, Result};
use serde::Serialize;

// Surface finishes only. A single exposure and unregistered crop can't
// justify structural damage, growth masks or deep displaced joints.
const BASES: [&str; 6] = [
    include_str!("../../examples/ash-glaze.json"),
    include_str!("../../examples/ink-velvet.json"),
    include_str!("../../examples/selvedge.json"),
    include_str!("../../examples/honey-oak.json"),
    include_str!("../../examples/breccia-cut.json"),
    include_str!("satin.json"),
];

// For conductors, retaining metallicity while swapping in cloth or stone
// can magnify shading artifacts. Use low-amplitude finishes in micrometres.
const METALS: [&str; 3] = [
    include_str!("alloy-satin.json"),
    include_str!("alloy-brushed.json"),
    include_str!("alloy-polish.json"),
];

#[derive(Clone, Debug, Serialize)]
pub struct Trial {
    pub id: usize,
    pub parent: Option<usize>,
    pub pass: &'static str,
    pub resolution: usize,
    pub samples: u8,
    pub family: String,
    pub base_rgb: String,
    pub roughness: f32,
    pub normal_scale: f32,
    pub stats: Stats,
    pub score: Score,
    pub objective: f64,
    pub elapsed_ms: u128,
    #[serde(skip)]
    pub recipe: Recipe,
}
#[derive(Clone)]
pub struct Hypothesis {
    pub recipe: Recipe,
    pub normal_scale: f32,
    pub parent: Option<usize>,
}

// Use a weak prior on an explicitly authored roughness. Don't let exposure
// or phone sensor grain turn a matte finish into specular relief. The
// unregularized appearance metric is still used for every before/after test.
pub fn objective(score: &Score, roughness: f32, prior: Option<f32>) -> f64 {
    let deviation = prior.map_or(0., |r| (f64::from(roughness - r).abs() - 0.08).max(0.));
    score.total + 64. * deviation.powi(2)
}
fn color(s: &str) -> [f64; 3] {
    // Only validated, built-in #rrggbb constants and their derivatives.
    [1, 3, 5].map(|i| f64::from(u8::from_str_radix(&s[i..i + 2], 16).unwrap()))
}
fn tint(s: &str, delta: [f64; 3], contrast: f64, pivot: [f64; 3]) -> String {
    let rgb = color(s);
    let c = |i: usize| {
        (pivot[i] + (rgb[i] - pivot[i]) * contrast + delta[i])
            .round()
            .clamp(1., 247.) as u8
    };
    format!("#{:02x}{:02x}{:02x}", c(0), c(1), c(2))
}
fn adjust(r: &mut Recipe, delta: [f64; 3], contrast: f64, rough_delta: f32) {
    // Contrast around an approximate layer mixture. Expanding around the
    // bottom layer alone systematically brightens dark multi-layer finishes.
    let mut center = color(&r.base.albedo);
    for layer in &r.layers {
        if let Some(c) = &layer.albedo {
            let overlay = color(c);
            let alpha = f64::from(layer.opacity) * 0.5;
            for i in 0..3 {
                center[i] += alpha * (overlay[i] - center[i]);
            }
        }
    }
    r.base.albedo = tint(&r.base.albedo, delta, contrast, center);
    r.base.roughness = (r.base.roughness + rough_delta).clamp(0.055, 0.985);
    for l in &mut r.layers {
        if let Some(c) = &mut l.albedo {
            *c = tint(c, delta, contrast, center)
        }
        l.roughness = l.roughness.map(|x| (x + rough_delta).clamp(0.055, 0.985));
    }
}

pub fn families(photo: &Stats, locked_color: bool, metal: f32) -> Result<Vec<Hypothesis>> {
    let library: &[&str] = if metal >= 0.5 { &METALS } else { &BASES };
    library
        .iter()
        .map(|bytes| {
            let mut recipe: Recipe = serde_json::from_str(bytes)?;
            recipe.math = Arithmetic::PortableV1;
            recipe.validate()?;
            ensure!(
                recipe
                    .layers
                    .iter()
                    .all(|l| l.weather.is_none() && l.relief_mm.abs() <= 0.5),
                "structural relief or weathering is outside the finish library"
            );
            // A single crop does not determine conductivity. Retain the source factor.
            recipe.base.metallic = metal;
            for l in &mut recipe.layers {
                l.metallic = None;
            }
            if !locked_color {
                let base = color(&recipe.base.albedo);
                let delta = std::array::from_fn(|i| photo.median_rgb[i] - base[i]);
                adjust(&mut recipe, delta, 1., 0.);
            }
            recipe.validate()?;
            Ok(Hypothesis {
                recipe,
                normal_scale: 1.,
                parent: None,
            })
        })
        .collect()
}

impl Trial {
    pub fn next(&self, goal: &Stats, locked_color: bool, round: u8, direction: i8) -> Hypothesis {
        let mut recipe = self.recipe.clone();
        let mut normal = self.normal_scale;
        let residual = std::array::from_fn(|i| {
            if locked_color {
                0.
            } else {
                ((goal.median_rgb[i] - self.stats.median_rgb[i]) * 0.85).clamp(-64., 64.)
            }
        });
        let mut contrast = 1.;
        let mut rough = 0.;
        if round > 0 {
            // Sample both sides. Specular highlights and surface grain can
            // produce similar residuals, so only accept measured improvement.
            let step = 0.16 / f32::from(round.max(1));
            rough = f32::from(direction) * step;
            // Fine noise can be in pigment or the sensor. Only let the
            // larger-scale contrast affect the height response.
            let coarse = (goal.texture[1] + 0.5) / (self.stats.texture[1] + 0.5);
            let fine = (goal.texture[0] + 0.5) / (self.stats.texture[0] + 0.5);
            contrast = (fine * coarse).powf(0.25).clamp(0.65, 1.5);
            normal = (normal * coarse.sqrt() as f32).clamp(0.15, 1.1);
        }
        adjust(&mut recipe, residual, contrast, rough);
        Hypothesis {
            recipe,
            normal_scale: normal,
            parent: Some(self.id),
        }
    }
}
pub fn record(
    set: &mut Vec<Trial>,
    h: Hypothesis,
    pass: &'static str,
    quality: (usize, u8),
    goal: (&Stats, Option<f32>),
    stats: Stats,
    elapsed_ms: u128,
) {
    let (photo, prior) = goal;
    let score = photo.compare(&stats);
    let recipe = h.recipe;
    set.push(Trial {
        id: set.len(),
        parent: h.parent,
        pass,
        resolution: quality.0,
        samples: quality.1,
        family: recipe.name.clone(),
        base_rgb: recipe.base.albedo.clone(),
        roughness: recipe.base.roughness,
        normal_scale: h.normal_scale,
        objective: objective(&score, recipe.base.roughness, prior),
        recipe,
        stats,
        score,
        elapsed_ms,
    });
}
pub fn ranked(trials: &[Trial]) -> Vec<usize> {
    let mut sorted: Vec<_> = (0..trials.len()).collect();
    sorted.sort_by(|&a, &b| trials[a].objective.total_cmp(&trials[b].objective));
    let mut names = std::collections::BTreeSet::new();
    sorted.retain(|&i| names.insert(&trials[i].family));
    sorted
}
/// Each family gets a color correction from its own measured residual before
/// shortlisting. Search at most two lineages. No validation data enters here.
pub fn search<F>(
    photo: &Stats,
    locked: bool,
    metallic: f32,
    prior: Option<f32>,
    rounds: u8,
    mut evaluate: F,
) -> Result<Vec<Trial>>
where
    F: FnMut(&Hypothesis) -> Result<Stats>,
{
    ensure!((1..=3).contains(&rounds), "rounds must be in 1..=3");
    let mut trials = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut run = |set: &mut Vec<Trial>, h: Hypothesis, pass| {
        if !seen.insert((h.normal_scale.to_bits(), serde_json::to_vec(&h.recipe)?)) {
            return Ok::<(), anyhow::Error>(());
        }
        h.recipe.validate()?;
        let start = std::time::Instant::now();
        let stats = evaluate(&h)?;
        record(
            set,
            h,
            pass,
            (128, 1),
            (photo, prior),
            stats,
            start.elapsed().as_millis(),
        );
        Ok(())
    };
    for seed in families(photo, locked, metallic)? {
        run(&mut trials, seed, "seed")?;
        if !locked {
            let adjusted = trials.last().unwrap().next(photo, locked, 0, 0);
            run(&mut trials, adjusted, "balance")?;
        }
    }
    // Correct the balance of the shortlist before trying larger changes in
    // relief or gloss. A single residual step can undershoot on dark surfaces.
    if !locked {
        for i in ranked(&trials).into_iter().take(4) {
            let candidate = trials[i].next(photo, locked, 0, 0);
            run(&mut trials, candidate, "balance")?;
        }
    }
    for n in 1..=rounds {
        for i in ranked(&trials).into_iter().take(2) {
            for d in [0, -1, 1] {
                let candidate = trials[i].next(photo, locked, n, d);
                run(&mut trials, candidate, "refine")?;
            }
        }
    }
    Ok(trials)
}
