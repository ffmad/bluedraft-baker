//! Measure the same primitive groups that will be emitted, before AO or raster work.
use crate::{
    atlas::{self, Chart},
    config,
    geometry::Part,
};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;

type Group = (String, usize, Vec<usize>);

pub fn prepare(parts: &[Part], groups: &[Group], cfg: &Value, inspect: bool) -> Result<Vec<Chart>> {
    let budget = cfg
        .get("max_density_ratio")
        .map(|v| {
            v.as_f64()
                .filter(|v| v.is_finite() && *v >= 1.)
                .context("max_density_ratio must be a finite number >= 1")
        })
        .transpose()?;
    let split = config::patterns(&cfg["split_patterns"])?;
    let mut charts = vec![Chart::default(); parts.len()];
    for balanced in [false, true] {
        let mut totals = BTreeMap::new();
        for (index, (_, n, ids)) in groups.iter().enumerate() {
            for (&id, chart) in ids.iter().zip(atlas::plan(parts, ids, *n, balanced)?) {
                charts[id] = chart;
                if inspect || budget.is_some() {
                    let p = &parts[id];
                    let layer = if cfg["group_mode"] == "layers" {
                        p.layer.as_str()
                    } else {
                        "root"
                    };
                    let name = if config::matches(&split, &p.name) {
                        p.name.as_str()
                    } else {
                        ""
                    };
                    let total = totals.entry((index, layer, name)).or_insert((0., 0.));
                    total.0 += chart.surface;
                    total.1 += chart.pixels;
                }
            }
        }
        if totals.is_empty() {
            if inspect {
                println!("{}", json!({"atlased_primitives":0}));
            }
            break;
        }
        let mut entries = Vec::new();
        for ((idx, layer, name), (area, pixels)) in totals {
            let density = (pixels / area).sqrt();
            ensure!(
                density.is_finite() && density > 0.,
                "Missing geometry or UV area for {layer}/{name}"
            );
            entries.push((density, format!("{layer}/{name}@{}", groups[idx].0)));
        }
        entries.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (lo, low) = entries.first().unwrap();
        let (hi, high) = entries.last().unwrap();
        let ratio = hi / lo;
        // Slight rounding of packed f32 UVs is inevitable. Final QA still uses the exact budget.
        let ok = budget.is_none_or(|limit| ratio <= limit * (1. + 1e-7));
        println!(
            "{}",
            json!({"stage":"density","balanced":balanced,"atlased_primitives":entries.len(),
             "ratio":ratio,"max_density_ratio":budget,"low":low,"high":high,"min_px_per_m":lo,
             "max_px_per_m":hi,"within_limit":ok})
        );
        if ok {
            break;
        }
        ensure!(!balanced,
            "Predicted density {ratio:.3}x exceeds {:.3}x ({low} vs {high}) before rasterization. Check atlas resolutions and style weights.",
            budget.unwrap());
    }
    Ok(charts)
}
