//! Look for *additional* resolved detail over the same mesh rendered matte.
//! Compare in render space only. The photograph is never subtracted pixelwise.
use super::{reference::Check, Area, Image};
use anyhow::Result;
use serde::Serialize;

#[derive(Clone, Copy, Default, Serialize, Debug)]
pub struct Partition {
    pub sites: usize,
    pub tiles: usize,
    pub supported_tiles: usize,
    pub median_residual: f64,
    pub median_fraction: f64,
}

#[derive(Serialize)]
pub struct Attribution {
    pub version: u8,
    pub status: &'static str,
    pub keep_source: bool,
    pub rigs: [[Partition; 2]; 2],
}

pub fn assess(check: &Check, rigs: [[Partition; 2]; 2]) -> Attribution {
    let all = || rigs.iter().flatten();
    let status = if check.observed.is_empty() {
        "no_resolved_reference"
    } else if all().any(|f| f.tiles < 3 || f.sites < 192) {
        "insufficient_control_support"
    } else if all().all(|f| 2 * f.supported_tiles >= f.tiles) {
        "additional_detail"
    } else if all().all(|f| 2 * f.supported_tiles < f.tiles) {
        "geometry_confounded"
    } else {
        "inconsistent_finish_evidence"
    };
    Attribution {
        version: 1,
        status,
        keep_source: !matches!(status, "additional_detail" | "no_resolved_reference"),
        rigs,
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.;
    }
    values.sort_unstable_by(f64::total_cmp);
    (values[values.len() / 2] + values[(values.len() - 1) / 2]) / 2.
}

impl Area {
    pub fn residual(&self, proposed: &Image, neutral: &Image) -> Result<[Partition; 2]> {
        self.check(proposed)?;
        self.check(neutral)?;
        let mut result = [Partition::default(); 2];
        for (k, p) in result.iter_mut().enumerate() {
            let mut residuals = Vec::new();
            let mut fractions = Vec::new();
            // Reject silhouette edges, holes and stencils that would leak into
            // the other partition. Never upsample or slide the control to fit.
            for y0 in (0..self.h).step_by(16) {
                for x0 in (0..self.w).step_by(16) {
                    let mut high = Vec::with_capacity(256);
                    for y in y0.max(2)..(y0 + 16).min(self.h.saturating_sub(2)) {
                        for x in x0.max(2)..(x0 + 16).min(self.w.saturating_sub(2)) {
                            let i = self.w * y + x;
                            if !self.inside[i] || self.fold[i] != (k == 1) {
                                continue;
                            }
                            let taps = [
                                i - 2,
                                i + 2,
                                i - 2 * self.w,
                                i + 2 * self.w,
                                i - 1 - self.w,
                                i + 1 + self.w,
                                i - 1 + self.w,
                                i + 1 - self.w,
                            ];
                            if taps
                                .iter()
                                .any(|&j| !self.inside[j] || self.fold[j] != self.fold[i])
                            {
                                continue;
                            }
                            let hp = |img: &Image| {
                                img.y(i) - taps.iter().map(|&j| img.y(j)).sum::<f64>() / 8.
                            };
                            high.push((hp(neutral), hp(proposed)));
                        }
                    }
                    if high.len() < 48 {
                        continue;
                    }
                    // A new offset or gain on a modeled indentation carries
                    // no additional pattern. Fit one gain per local tile.
                    let power: f64 = high.iter().map(|(a, _)| a * a).sum();
                    let cross: f64 = high.iter().map(|(a, b)| a * b).sum();
                    let gain = cross / power.max(1e-8);
                    let mut error = 0.;
                    let mut total = 0.;
                    let mut count = 0;
                    for &(a, b) in &high {
                        let r = (b - gain * a).abs();
                        // Winsorize so glints and isolated creases cannot
                        // promote a tile, then require broad support.
                        error += r.min(12.).powi(2);
                        total += b.abs().min(12.).powi(2);
                        count += usize::from(r >= 1.);
                    }
                    let rms = (error / high.len() as f64).sqrt();
                    let fraction = (error / total.max(1e-8)).min(1.);
                    p.tiles += 1;
                    p.sites += high.len();
                    p.supported_tiles +=
                        usize::from(rms >= 1.1 && fraction >= 0.15 && count * 5 >= high.len());
                    residuals.push(rms);
                    fractions.push(fraction);
                }
            }
            p.median_residual = median(residuals);
            p.median_fraction = median(fractions);
        }
        Ok(result)
    }
}
