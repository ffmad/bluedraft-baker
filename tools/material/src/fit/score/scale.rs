//! Physical comparison is opt-in. Measure the distance at which local
//! contrast reaches half of its peak, not the best autocorrelation lag
//! (which can be a harmonic). This is not a thread count or cell diameter.
use super::{Area, Image};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    pub observation_px_per_mm: Vec<[f64; 2]>,
    pub render_px_per_mm: [f64; 2],
}
impl Calibration {
    fn common_px_per_mm(&self) -> f64 {
        self.observation_px_per_mm
            .iter()
            .chain([&self.render_px_per_mm])
            .map(|[a, b]| (a * b).sqrt())
            .fold(f64::INFINITY, f64::min)
    }
    pub fn factor(&self, observation: Option<usize>) -> f64 {
        let [lo, hi] = observation
            .map(|i| self.observation_px_per_mm[i])
            .unwrap_or(self.render_px_per_mm);
        (lo * hi).sqrt() / self.common_px_per_mm()
    }
    pub fn validate(&self, n: usize) -> Result<()> {
        ensure!(
            self.observation_px_per_mm.len() == n,
            "supply a local scale interval for each observation"
        );
        for &[lo, hi] in self
            .observation_px_per_mm
            .iter()
            .chain([&self.render_px_per_mm])
        {
            ensure!(
                lo.is_finite() && hi.is_finite() && lo >= 1e-6 && hi <= 1e6 && hi >= lo,
                "invalid px/mm interval"
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Serialize, Default)]
pub struct Trace {
    radius_px: Option<f64>,
    broad_to_fine: Option<f64>,
    peak: f64,
    max_lag: usize,
    min_pairs: usize,
}
pub type Profile = [Trace; 2];

impl Area {
    // Compare the falloff between the *same physical bands* even when
    // both finishes have equal fine noise. The larger support must fit
    // entirely on this side of the fold and inside the visible material.
    fn broad_balance(&self, y: &[f64], factor: f64) -> [Option<f64>; 2] {
        use super::features::Integral;
        let mut empty = [None; 2];
        if factor > 3. || self.w.min(self.h) < 41 {
            return empty;
        }
        let integral = Integral::new(y, self.w);
        let tags: Vec<_> = self
            .inside
            .iter()
            .enumerate()
            .map(|(i, &inside)| {
                if inside {
                    if self.fold[i] {
                        1.
                    } else {
                        -1.
                    }
                } else {
                    0.
                }
            })
            .collect();
        let support = Integral::new(&tags, self.w);
        // Interpolate between whole-pixel box sizes at the denser sampling.
        let mut cache = [None; 31];
        let mut response = |r: usize| -> Option<[f64; 2]> {
            if let Some(v) = cache[r] {
                return Some(v);
            }
            let mut sums = [0.; 2];
            let mut n = [0usize; 2];
            let edge = 2 * r;
            if self.w.min(self.h) <= edge * 2 {
                return None;
            }
            for row in edge..self.h - edge {
                for col in edge..self.w - edge {
                    let i = row * self.w + col;
                    if support.mean(i, edge).abs() != 1. {
                        continue;
                    }
                    let k = self.fold[i] as usize;
                    let d = integral.mean(i, r - 1) - integral.mean(i, edge);
                    sums[k] += d.clamp(-64., 64.).powi(2);
                    n[k] += 1;
                }
            }
            if n.iter().any(|&c| c < 384) {
                return None;
            }
            let v = std::array::from_fn(|k| (sums[k] / n[k] as f64).sqrt());
            cache[r] = Some(v);
            Some(v)
        };
        let mut fine = [0.; 2];
        let mut broad = [0.; 2];
        for r in [2, 3, 8, 9, 10] {
            let pixel = r as f64 * factor;
            let Some(a) = response(pixel.floor() as usize) else {
                return empty;
            };
            let Some(b) = response(pixel.ceil() as usize) else {
                return empty;
            };
            for k in 0..2 {
                let v = a[k] + (b[k] - a[k]) * pixel.fract();
                if r < 4 {
                    fine[k] += v / 2.;
                } else {
                    broad[k] += v / 3.;
                }
            }
        }
        for k in 0..2 {
            if fine[k] >= 2. && broad[k] >= 0.75 {
                empty[k] = Some(broad[k] / fine[k]);
            }
        }
        empty
    }
    pub fn detail_scale(&self, image: &Image, factor: f64) -> Result<Profile> {
        self.check(image)?;
        let y: Vec<_> = (0..self.inside.len()).map(|i| image.y(i)).collect();
        let balance = self.broad_balance(&y, factor);
        let mut sums = [[0.; 16]; 2];
        let mut counts = [[0usize; 16]; 2];
        let limit = 16.min(self.block / 2);
        for (i, &inside) in self.inside.iter().enumerate() {
            if !inside {
                continue;
            }
            let k = self.fold[i] as usize;
            for stride in [1, self.w] {
                for lag in 1..=limit {
                    let (a, b) = (i - stride * lag, i + stride * lag);
                    // The excluded border and every intermediate step are
                    // checked before extending a ray. Never cross a hole.
                    if !(self.inside[a]
                        && self.inside[b]
                        && self.fold[a] == self.fold[i]
                        && self.fold[b] == self.fold[i])
                    {
                        break;
                    }
                    sums[k][lag - 1] += (y[i] - (y[a] + y[b]) * 0.5).abs().min(64.);
                    counts[k][lag - 1] += 1;
                }
            }
        }
        Ok(std::array::from_fn(|k| {
            let n = counts[k].iter().take_while(|&&c| c >= 192).count();
            let mut t = Trace {
                max_lag: n,
                broad_to_fine: balance[k],
                min_pairs: counts[k][..n].last().copied().unwrap_or(0),
                ..Default::default()
            };
            if n < 6 {
                return t;
            }
            let curve: Vec<_> = (0..n).map(|j| sums[k][j] / counts[k][j] as f64).collect();
            t.peak = curve.iter().copied().fold(0., f64::max);
            let half = t.peak / 2.;
            if t.peak < 3. || curve[0] >= half {
                return t;
            }
            // Require observations on both sides of the half-contrast point.
            for j in 1..n - 1 {
                if curve[j] >= half {
                    let r = j as f64 + (half - curve[j - 1]) / (curve[j] - curve[j - 1]);
                    if r * 1.75 <= n as f64 {
                        t.radius_px = Some(r);
                    }
                    break;
                }
            }
            t
        }))
    }
}

#[derive(Serialize)]
pub struct Check {
    pub metric: &'static str,
    pub status: &'static str,
    pub keep_source: bool,
    pub radius_status: &'static str,
    pub balance_status: &'static str,
    pub common_px_per_mm: f64,
    pub observation_mm: Vec<Option<[f64; 2]>>,
    pub candidate_mm: [Option<[f64; 2]>; 2],
    pub observed: Vec<Profile>,
    pub proposed: [Profile; 2],
}
fn interval(trace: Profile, [lo, hi]: [f64; 2]) -> Option<[f64; 2]> {
    let [Some(a), Some(b)] = trace.map(|t| t.radius_px) else {
        return None;
    };
    if hi / lo > 1.5 || a.max(b) / a.min(b) > 1.4 {
        return None;
    }
    // Include observed spread, local calibration uncertainty, the sampling
    // lattice and a small allowance for filtering in each image.
    Some([
        ((a.min(b) - 0.35) * 0.9) / hi,
        ((a.max(b) + 0.35) * 1.1) / lo,
    ])
}
fn classify(photo: &[Option<[f64; 2]>], dest: &[Option<[f64; 2]>]) -> &'static str {
    if photo.is_empty() || photo.iter().chain(dest).any(Option::is_none) {
        return "unresolved_scale";
    }
    let summary = |items: &[Option<[f64; 2]>]| {
        let lo = items.iter().flatten().map(|r| r[0]);
        let hi = items.iter().flatten().map(|r| r[1]);
        let consistent = lo.clone().fold(0., f64::max) <= hi.clone().fold(f64::INFINITY, f64::min);
        (
            consistent,
            lo.fold(f64::INFINITY, f64::min),
            hi.fold(0., f64::max),
        )
    };
    let (p_ok, p0, p1) = summary(photo);
    let (d_ok, d0, d1) = summary(dest);
    if !p_ok || !d_ok {
        "inconsistent_scale"
    } else if d0 > p1 {
        "coarser_than_reference"
    } else if d1 < p0 {
        "finer_than_reference"
    } else if photo
        .iter()
        .flatten()
        .all(|[a, b]| dest.iter().flatten().all(|[x, y]| x <= b && a <= y))
    {
        "overlapping_scale"
    } else {
        "inconsistent_scale"
    }
}
pub fn assess(c: &Calibration, observed: Vec<Profile>, proposed: [Profile; 2]) -> Check {
    let observation_mm: Vec<_> = observed
        .iter()
        .zip(&c.observation_px_per_mm)
        .map(|(&p, &s)| interval(p, s))
        .collect();
    let candidate_mm = proposed.map(|p| interval(p, c.render_px_per_mm));
    let radius_status = if observed.len() == c.observation_px_per_mm.len() {
        classify(&observation_mm, &candidate_mm)
    } else {
        "unresolved_scale"
    };
    let bounds = |profiles: &[Profile]| -> Option<[f64; 2]> {
        let (mut lo, mut hi) = (f64::INFINITY, 0_f64);
        for v in profiles.iter().flatten() {
            let ratio = v.broad_to_fine?;
            lo = lo.min(ratio);
            hi = hi.max(ratio);
        }
        Some([lo, hi])
    };
    let uncertainty = c
        .observation_px_per_mm
        .iter()
        .chain([&c.render_px_per_mm])
        .map(|[a, b]| b / a)
        .fold(1., f64::max);
    // Compare only unambiguous gaps across *every* region and both lights.
    let guard = 1.25 * uncertainty;
    let balance_status = match (bounds(&observed), bounds(&proposed)) {
        (Some([p, q]), Some([r, s])) if !observed.is_empty() && uncertainty <= 1.2 => {
            if r > guard * q {
                "excess_broad_contrast"
            } else if p > guard * s {
                "missing_broad_contrast"
            } else if s > guard * p || q > guard * r {
                "inconsistent_bands"
            } else {
                "comparable_bands"
            }
        }
        _ => "unresolved_bands",
    };
    let status = if radius_status == "overlapping_scale" && balance_status != "comparable_bands" {
        balance_status
    } else {
        radius_status
    };
    Check {
        radius_status,
        balance_status,
        common_px_per_mm: c.common_px_per_mm(),
        metric: "half_contrast_radius_and_bands_v1",
        status,
        keep_source: status != "overlapping_scale",
        observation_mm,
        candidate_mm,
        observed,
        proposed,
    }
}
