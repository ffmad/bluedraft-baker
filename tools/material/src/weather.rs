//! Height-aware masks on the uncoated material. The first weathering
//! operation freezes a single substrate. Every later deposit refers to the
//! same relief, including in solo mode and across render-strip boundaries.
use crate::recipe::Recipe;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Feature {
    Height,
    Ridge,
    Hollow,
    Slope,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Weather {
    pub feature: Feature,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius_mm: Option<f32>,
    pub low_mm: f32,
    pub high_mm: f32,
}
impl Weather {
    pub fn validate(&self, tile: f32) -> Result<()> {
        let min = if matches!(self.feature, Feature::Height) {
            ensure!(self.radius_mm.is_none(), "height uses no probe radius");
            -tile * 32.
        } else {
            ensure!(
                self.radius_mm
                    .is_some_and(|r| (tile / 65536.0..=tile / 2.).contains(&r)),
                "radius_mm must be between tile/65536 and tile/2"
            );
            0.0
        };
        ensure!(
            self.low_mm >= min && self.low_mm < self.high_mm && self.high_mm <= tile * 32.,
            "low_mm and high_mm need an increasing range, nonnegative except for height"
        );
        Ok(())
    }
}

struct Probe {
    x: usize,
    y: usize,
    fx: f32,
    fy: f32,
}
impl Probe {
    fn new(i: usize, radius: f32, n: usize, math: crate::arithmetic::Arithmetic) -> Self {
        use std::f32::consts::PI;
        let theta = PI / 4. * i as f32 + if i >= 8 { PI / 8. } else { 0. };
        let r = radius * if i >= 8 { 0.5 } else { 1. };
        let (s, c) = math.sin_cos(theta);
        let (x, y) = (c * r, s * r);
        Self {
            x: (x.floor() as i32).rem_euclid(n as i32) as usize,
            y: (y.floor() as i32).rem_euclid(n as i32) as usize,
            fx: x - x.floor(),
            fy: y - y.floor(),
        }
    }
    fn value(&self, z: &[f32], n: usize, x: usize, y: usize) -> f32 {
        let wrap = |a| if a >= n { a - n } else { a };
        let a = wrap(x + self.x);
        let b = wrap(a + 1);
        let i = wrap(y + self.y);
        let j = wrap(i + 1);
        let line = |row| {
            let l = z[row * n + a];
            l + (z[row * n + b] - l) * self.fx
        };
        let base = line(i);
        base + (line(j) - base) * self.fy
    }
}

struct Mask {
    layer: usize,
    spec: Weather,
    probes: [Probe; 16],
}
#[derive(Default)]
pub struct Substrate {
    n: usize,
    samples: Vec<f32>,
    masks: Vec<Mask>,
}
impl Substrate {
    pub fn new(r: &Recipe, samples: Vec<f32>) -> Self {
        let n = r.resolution;
        debug_assert_eq!(samples.len(), n * n);
        let masks = r
            .layers
            .iter()
            .enumerate()
            .filter_map(|(layer, l)| {
                let spec = l.weather?;
                let radius = spec.radius_mm.unwrap_or(0.) * n as f32 / r.tile_mm;
                Some(Mask {
                    layer,
                    spec,
                    probes: std::array::from_fn(|i| Probe::new(i, radius, n, r.math)),
                })
            })
            .collect();
        Self { samples, n, masks }
    }
    pub fn weights(&self, x: usize, y: usize, weights: &mut [f32; 32]) {
        for mask in &self.masks {
            let center = self.samples[y * self.n + x];
            let w = mask.spec;
            let score = if matches!(w.feature, Feature::Height) {
                center
            } else {
                let mut sum = 0.;
                for p in &mask.probes {
                    let d = p.value(&self.samples, self.n, x, y) - center;
                    sum += if matches!(w.feature, Feature::Slope) {
                        d.abs()
                    } else {
                        d
                    };
                }
                if matches!(w.feature, Feature::Ridge) {
                    -sum / 16.
                } else {
                    sum / 16.
                }
            };
            let t = ((score - w.low_mm) / (w.high_mm - w.low_mm)).clamp(0., 1.);
            weights[mask.layer] = t * t * (3. - 2. * t);
        }
    }
}
