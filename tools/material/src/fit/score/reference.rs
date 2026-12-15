//! Compare resolved features with the observation even if *both* the old
//! surface and its proposed replacement are blank. Never feeds the search.
use super::features::{Band, Evidence, Repeat, Sample};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Feature {
    FineDetail,
    DirectionalContours,
    ConnectedRidges,
    RegularSpacing,
}
use Feature::*;
const FEATURES: [Feature; 4] = [
    FineDetail,
    DirectionalContours,
    ConnectedRidges,
    RegularSpacing,
];

#[derive(Debug, Serialize)]
pub struct Check {
    pub version: u8,
    pub status: &'static str,
    pub keep_source: bool,
    pub observed: Vec<Feature>,
    pub source_missing: Vec<Feature>,
    pub candidate_missing: Vec<Feature>,
    pub uncertainty: Vec<&'static str>,
    pub observations: Vec<Evidence>,
    pub source: [Evidence; 2],
    pub candidate: [Evidence; 2],
}

impl Check {
    pub fn confirmed_repeat(&self) -> bool {
        let strong = |p: &Evidence| has_both(p, RegularSpacing, true);
        if self.status != "no_veto"
            || !self.observed.contains(&RegularSpacing)
            || !self.observations.iter().all(strong)
            || !self.candidate.iter().all(strong)
        {
            return false;
        }
        // A worn repeat in the reference does not justify replacing it
        // with a perfect lattice. Correlation is 1 minus the normalized
        // squared residual at the shift. Preserve the spatial alarm when
        // that residual more than halves, even against the clearest photo.
        let photo = self
            .observations
            .iter()
            .flatten()
            .map(|s| s.repeat.correlation)
            .fold(0., f64::max);
        let candidate = self
            .candidate
            .iter()
            .flatten()
            .map(|s| s.repeat.correlation)
            .fold(1., f64::min);
        1. - candidate >= 0.5 * (1. - photo) || candidate - photo < 0.15
    }
}

fn coverage(s: &Sample) -> bool {
    s.bands[0].pixels >= 384 && s.bands[1].pixels >= 192 && s.clipped < 0.15
}

impl Band {
    fn reliable(self) -> bool {
        self.pixels >= 192 && self.distributed >= 0.60 && self.polarity_imbalance < 0.5
    }
    fn active(self, strong: bool) -> bool {
        self.reliable() && self.contrast >= if strong { 3. } else { 1.15 }
    }
    fn aligned(self, other: Band) -> bool {
        self.orientation[0] * other.orientation[0] + self.orientation[1] * other.orientation[1]
            > 0.64
    }
}

impl Sample {
    // Require detail at adjacent resolutions. A strong isolated contrast
    // spike is not a material feature. The wider support requirement is for
    // making a claim, the weaker one tests if that claim is contradicted.
    fn supports(&self, f: Feature, strong: bool) -> bool {
        let threshold = |claim, support| if strong { claim } else { support };
        let valid = |b: Band| b.active(strong);
        let active = self.bands.iter().filter(|&&b| valid(b)).count();
        match f {
            FineDetail => active >= if strong { 2 } else { 1 },
            DirectionalContours => self.bands.windows(2).any(|p| {
                let (a, b) = (p[0], p[1]);
                valid(a)
                    && valid(b)
                    && a.aligned(b)
                    && a.coherence.min(b.coherence) >= threshold(0.20, 0.12)
                    && (a.contours.max(b.contours) >= threshold(0.16, 0.10)
                        || a.coherence.min(b.coherence) >= threshold(0.25, 0.16))
            }),
            ConnectedRidges => self.bands.iter().any(|&b| {
                // A thinner image may break an established chain into
                // shorter segments. Never establish a ridge on those alone.
                let span = if strong {
                    b.contours
                } else {
                    (b.contours + b.short_contours) * 0.5
                };
                valid(b)
                    && span >= threshold(0.42, 0.21)
                    && (b.polarity_imbalance >= threshold(0.18, 0.06)
                        || span >= threshold(0.62, 0.36))
            }),
            RegularSpacing => {
                active >= 1
                    && self.repeat.correlation >= threshold(0.36, 0.23)
                    && self.repeat.recovery >= threshold(0.52, 0.32)
            }
        }
    }
}

// Do not treat a repeated specular highlight or a lack of resolution as
// evidence that the photographed surface has a particular pattern.
pub fn observed_in_region(e: &Evidence) -> (Vec<Feature>, Vec<&'static str>) {
    let mut warnings = Vec::new();
    for reason in e.iter().filter_map(quality) {
        if !warnings.contains(&reason) {
            warnings.push(reason);
        }
    }
    let features = if warnings.is_empty() {
        FEATURES
            .into_iter()
            .filter(|&f| has_both(e, f, true))
            .collect()
    } else {
        vec![]
    };
    (features, warnings)
}

fn quality(s: &Sample) -> Option<&'static str> {
    if s.highlight_share > 0.55 {
        return Some("highlights_dominate");
    }
    if !coverage(s) {
        return Some("insufficient_visible_area_or_exposure");
    }
    let [a, b, c] = s.bands;
    let peak = a.contrast.max(b.contrast).max(c.contrast);
    // At display precision a sub-code-value fine response, or a peak
    // below two code values across all scales, is too close to the
    // quantization floor to treat a lack of detected features as support.
    if peak < 2. || a.contrast < 1. {
        return Some("unresolved_detail");
    }
    if a.contrast < 0.24 * b.contrast.max(c.contrast) && !s.supports(RegularSpacing, true) {
        return Some("possible_defocus");
    }
    if !s.bands.iter().any(|b| b.reliable() && b.contrast >= 1.)
        && (peak > 3. || s.repeat.correlation > 0.35 || a.distributed < 0.10)
    {
        return Some("localized_highlights_or_low_support");
    }
    None
}

// Two ways to establish a repeat. Independently strong peaks can differ
// across a perspective gradient. For weaker peaks, test one displacement
// picked on the training fold at exactly the same scale and offset in the
// second fold. Unlike searching 24 directions, that is only one trial.
fn same_lag(e: &Evidence, [a, b]: [Repeat; 2]) -> bool {
    a.offset_px == b.offset_px
        && a.radius_px == b.radius_px
        && a.lag_px >= 3.
        && a.pairs >= 96
        && b.pairs >= 96
        && a.correlation.min(b.correlation) >= 0.20
        && a.recovery.min(b.recovery) >= 0.32
        && a.correlation.powi(2) * a.pairs as f64 >= 25.
        && b.correlation.powi(2) * b.pairs as f64 >= 9.
        && e.iter().all(|s| {
            s.bands
                .iter()
                .any(|b| b.radius_px == a.radius_px && b.reliable() && b.contrast >= 3.)
        })
}
fn has_both(e: &Evidence, f: Feature, strict: bool) -> bool {
    if !strict {
        return support_count(e, f) == 2;
    }
    e.iter().all(|s| s.supports(f, true))
        || (f == RegularSpacing
            && same_lag(e, e.map(|s| s.fixed_lag))
            && e.iter().all(|s| s.supports(f, false))
            && !line_dominated(e))
}

// Long streaks contribute many correlated pixel pairs. When the gradient
// has a dominant axis in both folds, a weak peak at one offset alone is
// insufficient. The ordinary strong repeat test still applies.
fn line_dominated(e: &Evidence) -> bool {
    let r = e[0].fixed_lag.radius_px;
    e[0].bands.into_iter().zip(e[1].bands).any(|(a, b)| {
        a.radius_px == r && b.radius_px == r && a.aligned(b) && a.coherence.min(b.coherence) >= 0.25
    })
}

// A repeat sampled more finely can become legible only at the next
// octave. Confirm a single displacement across both folds. This cannot
// establish a new repeat or waive an added-repeat veto.
fn coarse_support(e: &Evidence) -> bool {
    same_lag(e, e.map(|s| s.coarse_lag))
        && e.iter()
            .all(|s| s.coarse_lag.correlation >= 0.32 && s.coarse_lag.recovery >= 0.45)
}

// Supplement a known feature only. A strong direction at the same scale
// in both folds can back up one fold's multiscale response in a smaller
// view. Use the same test for a second observation and either render rig.
fn support_count(e: &Evidence, f: Feature) -> usize {
    let count = e.iter().filter(|s| s.supports(f, false)).count();
    match f {
        RegularSpacing if coarse_support(e) => 2,
        DirectionalContours if count == 1 && shared_axis(e, true) => 2,
        _ => count,
    }
}

// Small or sparsely marked surfaces may resolve a common direction at
// only one scale. Require agreement between disjoint partitions at that
// *same scale* within each photo. A different view can rotate and resize:
// evidence of direction in either light at any scale prevents abstention.
// This weaker observation cannot establish a missing-feature claim.
fn shared_axis(e: &Evidence, strong: bool) -> bool {
    e[0].bands.into_iter().zip(e[1].bands).any(|(a, b)| {
        a.active(strong)
            && b.active(strong)
            && a.aligned(b)
            && a.coherence.min(b.coherence) >= 0.12
            && (!strong
                || ((a.coherence + b.coherence) * 0.5 >= 0.20
                    && (a.contours.min(b.contours) >= 0.16
                        || a.coherence.min(b.coherence) >= 0.25)))
    })
}

// The broad outlines of an irregular surface can be replaced by finer grain
// without losing the generic FineDetail feature. We do not know mm per pixel.
// Allow the contrast peak to move one octave in either direction. Only flag
// a reversal across the whole measured range, well outside 8-bit noise, with
// connected structure at both wider scales. A resolved pattern can move
// across the whole range. Protect zoomed matches by accepting a ridge at
// *any* candidate scale, even if just one partition clearly retains it.
fn narrower_only(
    observed: &[Feature],
    observations: &[Evidence],
    candidate: &[Evidence; 2],
) -> bool {
    let weak_ridges = observed.contains(&ConnectedRidges)
        && !observed.contains(&RegularSpacing)
        && observations
            .iter()
            .flatten()
            .all(|s| s.bands[1..].iter().all(|b| b.contours >= 0.42))
        && !candidate
            .iter()
            .flatten()
            .any(|s| s.supports(ConnectedRidges, true));
    if observed != [FineDetail] && !weak_ridges {
        return false;
    }
    let rises = |[x, y, z]: [Band; 3]| {
        x.contrast < y.contrast && y.contrast < z.contrast && z.contrast - x.contrast > 2.
    };
    observations.iter().flatten().all(|s| {
        let [a, b, c] = s.bands;
        a.contrast >= 2.
            && rises([a, b, c])
            && [b, c]
                .iter()
                .all(|b| b.reliable() && b.contrast >= 3. && b.contours >= 0.16)
    }) && candidate.iter().flatten().all(|s| {
        let [a, b, c] = s.bands;
        [a, b, c].iter().all(|b| b.reliable()) && rises([c, b, a])
    })
}

// A row of irregular pits can look periodic after downsampling. Conversely,
// the lobes of a regular print can be traced as if they were natural ridges.
// Abstain only on a two-way contradiction repeated in every partition:
// balanced, strongly periodic variation versus strongly one-sided relief.
// Neither polarity nor a weak autocorrelation peak alone is a material ID.
fn conflicting_cues(observations: &[Evidence], candidate: &[Evidence; 2]) -> bool {
    // One lattice can have a narrow dark groove and balanced broad lobes.
    // The strongest peak can switch octaves across samples. Test the two
    // bands at like radii before inferring a contradiction across radii.
    let mut samples = observations.iter().chain(candidate).flatten();
    let shared_octaves = (0..2).all(|k| {
        let mut values = samples.clone().map(|s| s.bands[k]);
        values.clone().all(|b| b.active(true))
            && (values.clone().all(|b| b.polarity_imbalance < 0.18)
                || values.all(|b| b.polarity_imbalance >= 0.18))
    });
    if shared_octaves && samples.all(|s| s.supports(RegularSpacing, true)) {
        return false;
    }
    // Only read balance in the band from which the repeat was measured.
    // Shading in another band says nothing about the pattern at that lag.
    let periodic = |s: &Sample| {
        s.supports(RegularSpacing, true)
            && s.bands.iter().any(|b| {
                b.radius_px == s.repeat.radius_px
                    && b.reliable()
                    && b.contrast >= 1.15
                    && b.polarity_imbalance < 0.18
            })
    };
    let relief = |s: &Sample| {
        s.bands.iter().any(|b| {
            b.reliable()
                && b.contrast >= 3.
                && b.polarity_imbalance >= 0.18
                && b.short_contours >= 0.21
        })
    };
    let mut seen = observations.iter().flatten();
    let mut offered = candidate.iter().flatten();
    match (seen.clone().all(periodic), offered.clone().all(periodic)) {
        (true, false) => offered.all(relief),
        (false, true) => seen.all(relief),
        _ => false,
    }
}

pub fn check(
    observations: Vec<Evidence>,
    source: [Evidence; 2],
    candidate: [Evidence; 2],
) -> Check {
    let mut observed = vec![];
    let mut uncertainty = vec![];
    let mut candidate_missing = vec![];
    let mut source_missing = vec![];
    for reason in observations.iter().flatten().filter_map(quality) {
        if !uncertainty.contains(&reason) {
            uncertainty.push(reason)
        }
    }
    if observations.is_empty() {
        uncertainty.push("missing_reference")
    }
    if !candidate.iter().flatten().all(coverage) || !source.iter().flatten().all(coverage) {
        uncertainty.push("insufficient_render_support")
    }
    if candidate.iter().flatten().any(|s| s.highlight_share > 0.55) {
        uncertainty.push("render_highlights_dominate")
    }
    if uncertainty.is_empty() {
        for f in FEATURES {
            // Requiring agreement prevents isolated glints or a single
            // unusually sharp patch from acquiring a vote for both views.
            // A second, softer view can corroborate a feature. It cannot
            // silently erase a strong two-partition observation.
            if !observations.iter().any(|p| has_both(p, f, true)) {
                continue;
            }
            if !observations.iter().all(|p| has_both(p, f, false)) {
                if !uncertainty.contains(&"observation_disagreement") {
                    uncertainty.push("observation_disagreement");
                }
                continue;
            }
            observed.push(f);
            let support =
                |pair: &[Evidence; 2]| pair.iter().map(|e| support_count(e, f)).sum::<usize>();
            if support(&source) == 0 {
                source_missing.push(f);
            }
            let hits = support(&candidate);
            if hits == 0 {
                candidate_missing.push(f);
            } else if hits != 4 && !uncertainty.contains(&"inconsistent_render_support") {
                uncertainty.push("inconsistent_render_support")
            }
        }
    }
    // A small crop can resolve multiscale detail in only one partition.
    // Failure to corroborate it does not mean the surface is blank. Do
    // not elevate a lone single-band peak (e.g. a glint) to a pattern.
    if uncertainty.is_empty()
        && observed.is_empty()
        && observations
            .iter()
            .flatten()
            .any(|s| s.supports(FineDetail, true))
    {
        uncertainty.push("unconfirmed_reference_detail");
    }
    // Scale, defocus and lighting remain confounders. Withhold judgment
    // instead of reporting a proven absence of a specific structure.
    if uncertainty.is_empty()
        && candidate_missing.is_empty()
        && narrower_only(&observed, &observations, &candidate)
    {
        uncertainty.push("unconfirmed_broad_structure");
    }
    if uncertainty.is_empty()
        && candidate_missing.is_empty()
        && conflicting_cues(&observations, &candidate)
    {
        uncertainty.push("conflicting_pattern_cues");
    }
    if uncertainty.is_empty()
        && candidate_missing.is_empty()
        && observations.iter().all(|p| shared_axis(p, true))
        && !candidate.iter().any(|p| shared_axis(p, false))
    {
        uncertainty.push("unconfirmed_direction");
    }
    // A strong miss on both rigs remains a miss if another feature has
    // borderline support. No claim is made from an unreliable reference.
    let status = if !uncertainty.is_empty()
        && (candidate_missing.is_empty()
            || uncertainty
                .iter()
                .any(|s| *s != "inconsistent_render_support"))
    {
        "insufficient_evidence"
    } else if !candidate_missing.is_empty() {
        "missing_features"
    } else {
        "no_veto"
    };
    Check {
        version: 1,
        status,
        keep_source: status != "no_veto",
        observed,
        source_missing,
        candidate_missing,
        uncertainty,
        observations,
        source,
        candidate,
    }
}
