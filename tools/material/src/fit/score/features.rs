//! Reference evidence independent of any regression from an authored surface.
//! The photo and render can differ in pose, illumination and sampling. Never
//! compare raw pixels across them or assume that a featureless original is true.
use super::{Area, Image};
use anyhow::Result;
use serde::Serialize;

#[derive(Debug, Default, Clone, Copy, Serialize)]
pub struct Band {
    pub radius_px: usize,
    pub pixels: usize,
    /// Winsorized RMS of the band pass in 8-bit luma units.
    pub contrast: f64,
    /// Fraction of energy left after limiting rare high contrast responses.
    pub distributed: f64,
    /// Difference of eigenvalues of the gradient tensor over their sum.
    pub coherence: f64,
    /// Unit double-angle components, independent of edge polarity.
    pub orientation: [f64; 2],
    /// Fraction of one polarity in long, thin connected contours.
    pub contours: f64,
    /// Same polarity tails traced for one octave less. Support only.
    pub short_contours: f64,
    pub polarity_imbalance: f64,
}

#[derive(Debug, Default, Clone, Copy, Serialize)]
pub struct Repeat {
    pub lag_px: f64,
    pub offset_px: [i32; 2],
    pub radius_px: usize,
    pub pairs: usize,
    pub correlation: f64,
    pub recovery: f64,
}

#[derive(Debug, Default, Clone, Copy, Serialize)]
pub struct Sample {
    pub pixels: usize,
    pub clipped: f64,
    /// Share of variation carried by anomalously bright pixels.
    pub highlight_share: f64,
    pub bands: [Band; 3],
    pub repeat: Repeat,
    /// Training peak or the response to that exact lag on the other fold.
    pub fixed_lag: Repeat,
    /// Coarser recheck for a pattern observed in a lower-resolution view.
    pub coarse_lag: Repeat,
}

pub type Evidence = [Sample; 2];

fn quantile(mut a: Vec<f64>, q: f64) -> f64 {
    if a.is_empty() {
        return 0.;
    }
    let k = ((a.len() - 1) as f64 * q).round() as usize;
    *a.select_nth_unstable_by(k, f64::total_cmp).1
}

// One-pixel erosion of each partition with a zero border. Stop also at
// mask edges. No box filter, derivative or correlation can bridge a hole.
fn erode(v: &[u8], w: usize) -> Vec<u8> {
    v.iter()
        .enumerate()
        .map(|(i, &a)| {
            if a == 0 {
                return 0;
            }
            for row in [i - w, i, i + w] {
                if v[row - 1] != a || v[row] != a || v[row + 1] != a {
                    return 0;
                }
            }
            a
        })
        .collect()
}

pub(super) struct Integral {
    stride: usize,
    data: Vec<f64>,
}
impl Integral {
    pub(super) fn new(y: &[f64], w: usize) -> Self {
        let stride = w + 1;
        let mut data = vec![0.; stride * (y.len() / w + 1)];
        for (j, line) in y.chunks_exact(w).enumerate() {
            let mut sum = 0.;
            for (x, p) in line.iter().enumerate() {
                sum += p;
                let i = (j + 1) * stride + x + 1;
                data[i] = data[i - stride] + sum;
            }
        }
        Self { stride, data }
    }
    pub(super) fn mean(&self, i: usize, r: usize) -> f64 {
        let a = i + i / (self.stride - 1) - r * (self.stride + 1);
        let n = r * 2 + 1;
        let b = a + n * self.stride;
        let s = &self.data;
        (s[a] + s[b + n] - s[b] - s[a + n]) / (n * n) as f64
    }
}

impl Area {
    pub fn features(&self, img: &Image) -> Result<Evidence> {
        self.check(img)?;
        let w = self.w;
        let mut ev = Evidence::default();
        let mut mask = vec![0u8; self.inside.len()];
        let mut y = vec![0.; mask.len()];
        for (i, &inside) in self.inside.iter().enumerate() {
            if !inside {
                continue;
            }
            let k = self.fold[i] as usize;
            ev[k].pixels += 1;
            let l = img.y(i);
            // Treat isolated saturated pixels as censored observations.
            // Punching holes can erase every period in an otherwise usable
            // image and create a bias in the sign of the band pass.
            if !(3.0..=252.).contains(&l) {
                ev[k].clipped += 1.;
            }
            y[i] = l.clamp(3., 252.);
            mask[i] = (k + 1) as u8;
        }
        for (k, e) in ev.iter_mut().enumerate() {
            e.clipped /= e.pixels.max(1) as f64;
            let values: Vec<_> = mask
                .iter()
                .enumerate()
                .filter_map(|(i, &tag)| (tag as usize == k + 1).then_some(y[i]))
                .collect();
            let mid = quantile(values.clone(), 0.5);
            let range = quantile(values.clone(), 0.75) - quantile(values.clone(), 0.25);
            let gate = (mid + (range * 3.).max(32.)).max(175.);
            let (mut total, mut bright) = (0., 0.);
            for v in values {
                let e = (v - mid).powi(2);
                total += e;
                if v > gate {
                    bright += e;
                }
            }
            e.highlight_share = bright / total.max(1.);
        }
        let integral = Integral::new(&y, w);
        let mut residual = vec![0.; mask.len()];
        let mut sizes = [0; 2];
        for radius in 1..=8 {
            mask = erode(&mask, w);
            if ![2, 4, 8].contains(&radius) {
                continue;
            }
            let r = radius / 2;
            let mut sets: [Vec<usize>; 2] = Default::default();
            for (i, &tag) in mask.iter().enumerate() {
                if tag == 0 {
                    continue;
                }
                residual[i] = integral.mean(i, r - 1) - integral.mean(i, radius);
                sets[(tag - 1) as usize].push(i);
            }
            let mut peaks: [Vec<Repeat>; 2] = Default::default();
            for (k, indices) in sets.iter().enumerate() {
                let d = indices.len();
                if d < 64 {
                    continue;
                }
                let radius_px = r;
                let mut b = Band {
                    radius_px,
                    pixels: d,
                    ..Default::default()
                };
                let scale = quantile(indices.iter().map(|&i| residual[i].abs()).collect(), 0.75);
                let limit = (2.5 * scale).max(1.);
                let mut xx = 0.;
                let mut yy = 0.;
                let mut xy = 0.;
                let mut raw = 0.;
                let mut trimmed = 0.;
                let mut neg = 0.;
                for &i in indices {
                    let p = residual[i];
                    let a = p.clamp(-limit, limit);
                    raw += p * p;
                    trimmed += a * a;
                    neg += a.min(0.).powi(2);
                    let grad = |s| {
                        (integral.mean(i + s, r - 1) - integral.mean(i - s, r - 1))
                            .clamp(-limit, limit)
                    };
                    let dx = grad(r);
                    let dy = grad(r * w);
                    xx += dx * dx;
                    yy += dy * dy;
                    xy += dx * dy;
                    residual[i] = a;
                }
                b.contrast = (trimmed / d as f64).sqrt();
                b.distributed = trimmed / raw.max(1e-6);
                b.polarity_imbalance = (trimmed - 2. * neg).abs() / trimmed.max(1e-6);
                let v = (xx - yy).hypot(2. * xy);
                b.coherence = v / (xx + yy).max(1e-6);
                b.orientation = [(xx - yy) / v.max(1e-6), 2. * xy / v.max(1e-6)];
                if b.contrast > 0.75 {
                    (b.contours, b.short_contours) = contours(&residual, &mask, indices, w, r);
                    if r == 1 || d * 2 >= sizes[k] {
                        let peak =
                            repeat(&residual, &mask, indices, w, self.block, r, &mut peaks[k]);
                        if r < 4 && peak.recovery > ev[k].repeat.recovery {
                            ev[k].repeat = peak;
                        }
                    }
                }
                sizes[k] = d;
                ev[k].bands[r.ilog2() as usize] = b;
            }
            // Select direction, scale and lag on the training pixels only.
            // Re-test exactly one hypothesis on unseen pixels. This can
            // confirm a faint repeat without accepting unrelated maxima.
            // Only the support count, independent of pixel values, can
            // disqualify a lag when the validation blocks are too small.
            for (&train, &test) in peaks[0].iter().zip(&peaks[1]) {
                if test.pairs < 96 {
                    continue;
                }
                if r == 4 {
                    if train.strength() > ev[0].coarse_lag.strength() {
                        ev[0].coarse_lag = train;
                        ev[1].coarse_lag = test;
                    }
                } else if train.strength() > ev[0].fixed_lag.strength() {
                    ev[0].fixed_lag = train;
                    ev[1].fixed_lag = test;
                }
            }
        }
        Ok(ev)
    }
}

// Trace the upper and lower tails separately. A long diagonal chain should
// count, a bright square or a few isolated grains should contribute little.
fn contours(y: &[f64], mask: &[u8], indices: &[usize], w: usize, r: usize) -> (f64, f64) {
    let mut seen = vec![false; y.len()];
    let mut queue = Vec::new();
    let mut best = (0_f64, 0_f64);
    for sign in [-1., 1.] {
        let limit = quantile(indices.iter().map(|&i| y[i] * sign).collect(), 0.84).max(1.);
        let mut mass = 0.;
        let mut sum = 0.;
        let mut short = 0.;
        seen.fill(false);
        for &i in indices {
            if seen[i] || y[i] * sign < limit {
                continue;
            }
            seen[i] = true;
            queue.push(i);
            let (mut x0, mut y0, mut x1, mut y1) = (w, y.len() / w, 0, 0);
            let mut front = 0;
            while front < queue.len() {
                let j = queue[front];
                front += 1;
                x0 = x0.min(j % w);
                x1 = x1.max(j % w);
                y0 = y0.min(j / w);
                y1 = y1.max(j / w);
                for row in [j - w, j, j + w] {
                    for p in row - 1..=row + 1 {
                        if !seen[p] && mask[p] == mask[i] && y[p] * sign >= limit {
                            seen[p] = true;
                            queue.push(p)
                        }
                    }
                }
            }
            let n = queue.len() as f64;
            let span = (x1 - x0 + 1).max(y1 - y0 + 1);
            let part = n * (1. - n / (span * span) as f64);
            if span >= 7 * r {
                sum += part;
            }
            if span >= 4 * r {
                short += part;
            }
            mass += n;
            queue.clear()
        }
        if mass >= 64. {
            best.0 = best.0.max(sum / mass);
            best.1 = best.1.max(short / mass);
        }
    }
    best
}

impl Repeat {
    fn strength(self) -> f64 {
        if self.lag_px >= 3.
            && self.correlation >= 0.2
            && self.correlation.powi(2) * self.pairs as f64 >= 25.
        {
            self.correlation.min(self.recovery * 0.72)
        } else {
            0.
        }
    }
}
// Normalized autocorrelation on 24 axes. A peak has to rebound *after*
// the first trough. A continuous broad edge has no such evidence. Sample
// deterministically with jitter to avoid phase-locking to the texture.
fn repeat(
    y: &[f64],
    mask: &[u8],
    indices: &[usize],
    w: usize,
    block: usize,
    radius_px: usize,
    grid: &mut Vec<Repeat>,
) -> Repeat {
    const COUNT: usize = 32;
    let mut best = Repeat::default();
    let span = COUNT.min(3 * block / 4);
    if span < 4 {
        return best;
    }
    let mut state = 317_u32;
    let take = indices.len().min(1536);
    let anchors = (0..take)
        .map(|j| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let lo = j * indices.len() / take;
            let hi = (j + 1) * indices.len() / take;
            indices[lo + (state as usize % (hi - lo))]
        })
        .collect::<Vec<_>>();
    grid.resize(24 * span, Repeat::default());
    for a in 0..24 {
        let (dy, dx) = (std::f64::consts::PI * a as f64 / 24.).sin_cos();
        let steps: [_; COUNT] = std::array::from_fn(|k| {
            let x = (dx * (k + 1) as f64).round();
            let z = (dy * (k + 1) as f64).round();
            (x as isize + z as isize * w as isize, x.hypot(z))
        });
        let mut acc = [(0., 0., 0usize); COUNT];
        for &i in &anchors {
            let u = y[i];
            for k in 0..span {
                let j = i.wrapping_add_signed(steps[k].0);
                if mask[j] != mask[i] {
                    break;
                }
                let v = y[j];
                acc[k].0 += 2. * u * v;
                acc[k].1 += u * u + v * v;
                acc[k].2 += 1;
            }
        }
        let mut low = 1_f64;
        for k in 0..span {
            let (dot, norm, pairs) = acc[k];
            if pairs < 96 {
                break;
            }
            let cc = if norm < pairs as f64 { 0. } else { dot / norm };
            let recovery = cc - low;
            let peak = Repeat {
                lag_px: steps[k].1,
                offset_px: [
                    (dx * (k + 1) as f64).round() as i32,
                    (dy * (k + 1) as f64).round() as i32,
                ],
                radius_px,
                pairs,
                correlation: cc,
                recovery,
            };
            grid[a * span + k] = peak;
            if peak.strength() > best.strength() {
                best = peak;
            }
            low = low.min(cc)
        }
    }
    best
}
