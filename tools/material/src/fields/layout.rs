//! Map a larger physical sheet onto a periodic source coordinate system.
//! A staggered triangular lattice gives each tile a hexagonal footprint.
//! Radial weights disappear smoothly before a site exits the neighbourhood.
//! No triangle-edge switch and no dependence on a neighbouring render strip.
use super::{
    hash,
    imprint::{Hit, MAX_SETS},
    lattice, unit, Compiled, Sampler,
};
use crate::recipe::{Field, Recipe};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Layout {
    Grid {
        copies: u8,
    },
    Hex {
        copies: u8,
        #[serde(default)]
        variant: u32,
        #[serde(default)]
        quarter_turns: bool,
    },
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(target_arch = "wasm32"), derive(clap::ValueEnum))]
pub enum Mode {
    Grid,
    Hex,
    Grow,
}

impl Layout {
    pub fn copies(&self) -> u8 {
        match self {
            Self::Grid { copies } | Self::Hex { copies, .. } => *copies,
        }
    }
    pub fn validate(&self, r: &Recipe) -> Result<()> {
        ensure!(
            (2..=16).contains(&self.copies()),
            "layout copies must be 2..16"
        );
        ensure!(
            r.loom.is_none(),
            "a physical loom has one integral thread grid"
        );
        if matches!(self, Self::Hex { .. }) {
            ensure!(
                !r.layers
                    .iter()
                    .any(|l| matches!(l.field, Field::Weave { .. })),
                "hex patches break continuous thread paths; use grid or grow"
            );
        }
        Ok(())
    }
}

pub fn expand(
    mut r: Recipe,
    copies: u8,
    mode: Mode,
    variant: u32,
    quarter_turns: bool,
) -> Result<Recipe> {
    ensure!(
        r.layout.is_none(),
        "start from a source recipe without a layout"
    );
    ensure!(
        r.loom.is_none(),
        "a physical loom has one integral thread grid"
    );
    ensure!(
        matches!(mode, Mode::Hex) || (!quarter_turns && variant == 0),
        "quarter-turns and variant only apply to hex"
    );
    ensure!((2..=16).contains(&copies), "copies must be 2..16");
    r.layout = match mode {
        Mode::Grid => Some(Layout::Grid { copies }),
        Mode::Hex => Some(Layout::Hex {
            copies,
            variant,
            quarter_turns,
        }),
        Mode::Grow => None,
    };
    r.tile_mm *= copies as f32;
    r.resolution = (r.resolution * copies as usize).min(4096);
    r.validate()?;
    Ok(r)
}

#[derive(Clone, Copy, Default, Debug)]
struct Tap {
    u: f32,
    v: f32,
    weight: f32,
}

#[derive(Clone, Copy)]
pub struct Taps {
    points: [Tap; 4],
    count: usize,
}
impl Taps {
    // Reduce integer sample coordinates before converting to f32 for an
    // aligned grid. This also preserves exact pixels for e.g. 3 copies of 191 px.
    pub fn at(layout: Option<Layout>, x: usize, y: usize, size: usize, inv: f32) -> Self {
        if let Some(Layout::Grid { copies }) = layout {
            let copies = usize::from(copies);
            if size.is_multiple_of(copies) {
                let span = size / copies;
                let unit = 1. / span as f32;
                return Self::one(
                    ((x % span) as f32 + 0.5) * unit,
                    ((y % span) as f32 + 0.5) * unit,
                );
            }
        }
        Self::new(layout, (x as f32 + 0.5) * inv, (y as f32 + 0.5) * inv)
    }
    fn new(layout: Option<Layout>, u: f32, v: f32) -> Self {
        match layout {
            None => Self::one(u, v),
            Some(Layout::Grid { copies }) => Self::one(u * copies as f32, v * copies as f32),
            Some(Layout::Hex {
                copies,
                variant,
                quarter_turns,
            }) => Self::hex(u, v, copies.into(), variant, quarter_turns),
        }
    }
    fn one(u: f32, v: f32) -> Self {
        Self {
            points: [Tap { u, v, weight: 1. }; 4],
            count: 1,
        }
    }
    fn hex(u: f32, v: f32, cols: i32, variant: u32, turns: bool) -> Self {
        // An even row count makes the stagger identical after wrapping the V axis.
        let rows = ((cols as f32 / 3.0_f32.sqrt()).round() as i32) * 2;
        let x = (u - u.floor()) * cols as f32;
        let y = (v - v.floor()) * rows as f32;
        let aspect = cols as f32 / rows as f32;
        let y0 = y.floor() as i32;
        let mut taps = Self {
            points: [Tap::default(); 4],
            count: 0,
        };
        let mut sum = 0.;
        // 0.745 covers every circumcentre. Across supported grids the minimum
        // row separation is 0.75 (3 columns), so the two nearest rows suffice.
        const R: f32 = 0.745;
        for j in y0..=y0 + 1 {
            let dy = (y - j as f32) * aspect;
            if dy.abs() >= R {
                continue;
            }
            let a = x - if j % 2 == 0 { 0. } else { 0.5 };
            let x0 = a.floor() as i32;
            for i in x0..=x0 + 1 {
                let dx = a - i as f32;
                let k = 1. - (dx * dx + dy * dy) / (R * R);
                if k <= 0. {
                    continue;
                }
                let weight = k * k * k;
                let seed = lattice(i.rem_euclid(cols), j.rem_euclid(rows), variant ^ 0xd6f04903);
                let (s, t) = match if turns { seed & 3 } else { 0 } {
                    0 => (dx, dy),
                    1 => (dy, -dx),
                    2 => (-dx, -dy),
                    _ => (-dy, dx),
                };
                taps.points[taps.count] = Tap {
                    u: s + unit(hash(seed ^ 2351)),
                    v: t + unit(hash(seed ^ 124810)),
                    weight,
                };
                sum += weight;
                taps.count += 1;
            }
        }
        debug_assert!(sum > 0.);
        for t in &mut taps.points[..taps.count] {
            t.weight /= sum;
        }
        taps
    }
    #[inline]
    pub fn layer(&self, source: &Sampler, cache: &mut SampleCache) -> f32 {
        if let Compiled::Timber(cut, channel) = source.field {
            debug_assert_eq!(self.count, 1);
            const CACHED: u16 = 1 << 15;
            if cache.valid & CACHED == 0 {
                let t = self.points[0];
                cache.cut = cut.sample(t.u, t.v);
                cache.valid |= CACHED;
            }
            return cache.cut.read(channel);
        }
        let Compiled::Imprint(ref projector, channel) = source.field else {
            return self.sample(source);
        };
        let id = projector.index;
        if cache.valid & (1 << id) == 0 {
            cache.hits[id] = projector.blended(
                self.points[..self.count]
                    .iter()
                    .map(|t| (t.u, t.v, t.weight)),
            );
            cache.valid |= 1 << id;
        }
        cache.hits[id].channel(channel)
    }
    #[inline]
    pub fn sample(&self, source: &Sampler) -> f32 {
        if self.count == 1 {
            let t = self.points[0];
            return source.sample(t.u, t.v);
        }
        let mut v = 0.;
        for t in &self.points[..self.count] {
            v += t.weight * source.sample(t.u, t.v)
        }
        v
    }
}

#[derive(Default)]
pub struct SampleCache {
    hits: [Hit; MAX_SETS],
    cut: super::timber::Slice,
    pub valid: u16,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn normalized_at_every_grid_parity_including_origin() {
        for copies in 2..=16 {
            for i in 0..201 {
                for j in 0..197 {
                    let taps = Taps::hex(i as f32 / 199., j as f32 / 193., copies, 42, true);
                    let weights = taps.points[..taps.count]
                        .iter()
                        .map(|t| t.weight)
                        .sum::<f32>();
                    assert!((weights - 1.).abs() < 0.000001);
                    assert!((1..=4).contains(&taps.count));
                }
            }
        }
    }
    #[test]
    fn hex_value_has_no_step_at_seams_or_neighbour_changes() {
        // A smooth signal isolates the patching algorithm from any sharp source edges.
        let value = |u, v, cols| {
            let taps = Taps::hex(u, v, cols, 919, true);
            use std::f32::consts::TAU;
            taps.points[..taps.count]
                .iter()
                .map(|t| t.weight * ((TAU * t.u).cos() + (TAU * t.v).sin()))
                .sum::<f32>()
        };
        for cols in [2, 3, 7, 12, 15, 16] {
            for i in 0..=512 {
                let t = i as f32 / 512.;
                for z in [0., 1., (i % cols) as f32 / cols as f32] {
                    for (u, v) in [(t, z), (z, t)] {
                        let h = 0.00001;
                        assert!((value(u + h, v, cols) - value(u - h, v, cols)).abs() < 0.017);
                        assert!((value(u, v + h, cols) - value(u, v - h, cols)).abs() < 0.017);
                        assert!((value(u + 1., v - 1., cols) - value(u, v, cols)).abs() < 0.0002);
                    }
                }
            }
        }
    }
}
