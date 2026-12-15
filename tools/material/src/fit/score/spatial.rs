//! A veto after candidate selection. Compare contrast across *distances*, not
//! absolute color. An area can have the correct grain yet lose its broad
//! features, or acquire a regular pattern absent from both inputs.
use super::{Area, Image};
use anyhow::Result;
use serde::Serialize;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Signature {
    pub max_lag: usize,
    pub min_pairs: usize,
    pub fine: f64,
    pub broad: f64,
    pub rise: f64,
    pub dip: f64,
    pub dip_lag: usize,
    pub dip_axis: &'static str,
    pub peak: f64,
}

// Ordered as the search and withheld blocks. Missing evidence must never
// look like agreement. No stencil crosses a mask edge, hole or fold boundary.
pub type Profiles = [Option<Signature>; 2];

impl Area {
    pub fn profiles(&self, image: &Image) -> Result<Profiles> {
        self.check(image)?;
        let luma: Vec<_> = (0..self.inside.len()).map(|i| image.y(i)).collect();
        let mut sums = [[[0.; 32]; 4]; 2];
        let mut counts = [[[0usize; 32]; 4]; 2];
        let limit = (self.block / 2).min(32);
        for (i, &inside) in self.inside.iter().enumerate() {
            if !inside {
                continue;
            }
            let fold = usize::from(self.fold[i]);
            for (axis, stride) in [1, self.w, self.w + 1, self.w - 1].into_iter().enumerate() {
                // The one-pixel excluded perimeter also terminates every row.
                for lag in 1..=limit {
                    let j = i + stride * lag;
                    if !self.inside[j] || self.fold[j] != self.fold[i] {
                        break;
                    }
                    sums[fold][axis][lag - 1] += (luma[j] - luma[i]).abs();
                    counts[fold][axis][lag - 1] += 1;
                }
            }
        }
        // Use the same lag range in both partitions. Long distances need enough
        // pairs even along the narrower dimension of the selected surface.
        let end = (0..limit)
            .take_while(|&k| counts.iter().flat_map(|c| &c[..2]).all(|a| a[k] >= 64))
            .count();
        if end < 8 {
            return Ok([None; 2]);
        }
        Ok(std::array::from_fn(|fold| {
            let curves = &mut sums[fold];
            let mut min_pairs = usize::MAX;
            // Twill and rotated grids can repeat on the bias while their
            // horizontal and vertical curves look entirely non-periodic.
            let mut supported = [true; 4];
            for (axis, row) in curves.iter_mut().enumerate() {
                if counts[fold][axis][end - 1] < 64 {
                    supported[axis] = false;
                    continue;
                }
                for (k, value) in row[..end].iter_mut().enumerate() {
                    let pairs = counts[fold][axis][k];
                    min_pairs = min_pairs.min(pairs);
                    *value /= pairs as f64;
                }
            }
            let mean = |start: usize, stop: usize| {
                curves[..2]
                    .iter()
                    .map(|axis| axis[start..stop].iter().sum::<f64>())
                    .sum::<f64>()
                    / (2 * (stop - start)) as f64
            };
            let fine = mean(0, 3);
            let broad = mean(end / 2 - 1, end);
            let mut s = Signature {
                max_lag: end,
                min_pairs,
                fine,
                broad,
                rise: broad - fine,
                dip: 0.,
                dip_lag: 0,
                dip_axis: "none",
                peak: 0.,
            };
            // A repeat produces a trough between two shoulders in the absolute
            // difference curve. Keep directions separate so the other axis
            // cannot hide it. Demand a rebound rather than a falling slope.
            for (axis, row) in curves.iter().enumerate() {
                if !supported[axis] {
                    continue;
                }
                let peak = |a: &[f64]| a.iter().copied().fold(0., f64::max);
                for k in 1..end - 1 {
                    let shoulder = peak(&row[..k]).min(peak(&row[k + 1..end]));
                    let dip = shoulder - row[k];
                    if dip > s.dip {
                        s.dip = dip;
                        s.dip_lag = k + 1;
                        s.dip_axis = ["x", "y", "down_right", "down_left"][axis];
                        s.peak = shoulder;
                    }
                }
            }
            Some(s)
        }))
    }
}

#[derive(Debug, Serialize)]
pub struct Guard {
    pub version: u8,
    pub enough_pairs: bool,
    pub lost_structure: bool,
    pub added_repeat: bool,
    pub corroborated_repeat: bool,
    pub keep_source: bool,
    pub photo: Profiles,
    pub primary: [Profiles; 2],
    pub changed: [Profiles; 2],
}

/// Require corroboration in each rig on both partitions. No preset
/// names, fixed broad/fine ratio or search feedback. One code value is the
/// quantization allowance when comparing two 8-bit appearance measurements.
pub fn check(photo: Profiles, primary: [Profiles; 2], changed: [Profiles; 2]) -> Guard {
    let rigs = [primary, changed];
    let enough_pairs = photo
        .iter()
        .chain(rigs.iter().flatten().flatten())
        .all(Option::is_some);
    let mut lost_structure = enough_pairs;
    let mut added_repeat = enough_pairs;
    if enough_pairs {
        let repeat = |s: Signature| s.dip / s.peak.max(1.);
        let supported = photo
            .iter()
            .chain(rigs.iter().flat_map(|rig| &rig[0]))
            .flatten()
            .map(|&s| repeat(s))
            .fold(0., f64::max);
        for [before, after] in rigs {
            for k in 0..2 {
                let (reference, old, new) =
                    (photo[k].unwrap(), before[k].unwrap(), after[k].unwrap());
                // A reduction alone can be a correction. Require a loss relative
                // to BOTH inputs and a worse match than the original.
                // A blank input has no broad structure to lose. Finer
                // repeating detail can give a negative rise on a valid fit.
                lost_structure &= old.rise.min(reference.rise) > 1.
                    && new.rise + 1. < old.rise.min(reference.rise)
                    && (new.rise - reference.rise).abs() > (old.rise - reference.rise).abs() + 1.;
                // A regular source (including woven cloth) is evidence in
                // favor of repetition. Normalize for changes in contrast.
                added_repeat &= new.dip > 1. + supported * new.peak;
            }
        }
    }
    Guard {
        version: 1,
        enough_pairs,
        lost_structure,
        added_repeat,
        corroborated_repeat: false,
        keep_source: !enough_pairs || lost_structure || added_repeat,
        photo,
        primary,
        changed,
    }
}

impl Guard {
    /// Resolve false repeat alarms when rotating or scaling a photographed
    /// weave. A peak on four fixed axes alone cannot distinguish a stronger
    /// repeat from one newly aligned with a sampling axis.
    pub fn corroborate(mut self, check: &super::reference::Check) -> Self {
        self.corroborated_repeat = check.confirmed_repeat();
        if self.corroborated_repeat {
            self.added_repeat = false;
            self.keep_source = !self.enough_pairs || self.lost_structure;
        }
        self
    }
}
