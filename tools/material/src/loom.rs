//! A periodic fabric model. Texture fields and the structural GLB both
//! evaluate the same cross sections. Units here are pitches in X/Z and
//! fractions of the fabric thickness in Y.
#[cfg(not(target_arch = "wasm32"))]
pub mod thread;
use crate::fields::seed_for;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Channel {
    Warp,
    Weft,
    Height,
    Filament,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Loom {
    #[serde(skip)]
    pub math: crate::arithmetic::Arithmetic,
    pub threads: u32,
    pub fill: f32,
    #[serde(default)]
    pub twill: bool,
    pub plies: u32,
    pub turns: u32,
    pub flute: f32,
}

const LIFT: f32 = 1.088;
const RADIUS: f32 = 0.5 / (1. + LIFT);

impl Loom {
    pub fn validate(self) -> Result<()> {
        let period = if self.twill { 4 } else { 2 };
        ensure!(
            (2..=256).contains(&self.threads) && self.threads.is_multiple_of(period),
            "loom threads must be 2..=256, a multiple of {period}"
        );
        ensure!(
            (0.15..=0.9).contains(&self.fill),
            "loom fill must be in 0.15..=0.9"
        );
        ensure!((1..=6).contains(&self.plies), "loom plies must be in 1..=6");
        ensure!(
            self.turns <= 2 * self.threads,
            "loom turns must be at most twice threads"
        );
        ensure!(
            (0.0..=0.22).contains(&self.flute),
            "loom flute must be in 0..=0.22"
        );
        Ok(())
    }
    fn over(self, warp: bool, line: i32, cross: i32) -> bool {
        let i = line + cross;
        warp == if self.twill {
            i.rem_euclid(4) < 2
        } else {
            i.rem_euclid(2) == 0
        }
    }
    fn centre(self, warp: bool, line: i32, along: f32) -> f32 {
        let cross = along.floor() as i32;
        let x = 2. * along.fract() - 1.;
        let upper = self.over(warp, line, cross);
        let next = if x < 0. { cross - 1 } else { cross + 1 };
        // A 2/2 float stays high across two crossings. Between opposing
        // crossings the quartic curve reaches mid-height with matching slope.
        let z = if self.twill && self.over(warp, line, next) == upper {
            1.
        } else {
            1. - x.powi(4)
        };
        0.5 + if upper { 1. } else { -1. } * LIFT * RADIUS * z
    }
    fn ridge(self, seed: u32, line: i32, warp: bool, across: f32, along: f32) -> f32 {
        let phase =
            ((seed ^ (line as u32).wrapping_mul(0x9e3779b9) ^ if warp { 1741 } else { 86771 })
                .wrapping_mul(0x85ebca6b)
                >> 8) as f32
                / 16777216.;
        let twist = along * self.turns as f32 / self.threads as f32;
        let w = (across * 0.5 + 0.5) * self.plies as f32 + if warp { twist } else { -twist };
        0.5 + 0.5 * self.math.cos((w + phase) * TAU)
    }
    /// Y centre, local vertical radius and brightness cue. Fluting only
    /// removes material. It cannot bring the yarns closer at a crossing.
    fn section(self, seed: u32, line: i32, warp: bool, across: f32, along: f32) -> (f32, f32, f32) {
        let ridge = self.ridge(seed, line, warp, across, along);
        let b = RADIUS * (1. - self.flute * (1. - ridge).powi(2));
        (self.centre(warp, line, along), b, ridge)
    }
    fn top(self, seed: u32, warp: bool, x: f32, z: f32) -> Option<(f32, f32)> {
        let (line, along) = if warp { (x, z) } else { (z, x) };
        let across = (2. * line.fract() - 1.) / self.fill;
        if across.abs() >= 1. {
            return None;
        }
        let (center, b, ridge) = self.section(seed, line as i32, warp, across, along);
        Some((center + b * (1. - across * across).sqrt(), ridge))
    }
    pub fn seed(seed: u64) -> u32 {
        seed_for(seed, "loom")
    }
    // Repaint the covered segments under an overcrossing with their own
    // thread's colour. Extend it to cell edges for the texture filter.
    pub fn undercoat(self, seed: u32, channel: Channel, u: f32, v: f32, axis: bool) -> f32 {
        match channel {
            Channel::Warp => u8::from(axis) as f32,
            Channel::Weft => u8::from(!axis) as f32,
            _ => {
                let (x, z) = (u * self.threads as f32, v * self.threads as f32);
                let (line, along) = if axis { (x, z) } else { (z, x) };
                let across = ((2. * line.fract() - 1.) / self.fill).clamp(-1., 1.);
                let (center, b, ridge) = self.section(seed, line as i32, axis, across, along);
                if channel == Channel::Height {
                    center + b * (1. - across * across).sqrt()
                } else {
                    ridge
                }
            }
        }
    }
    pub fn sample(self, seed: u32, channel: Channel, u: f32, v: f32) -> f32 {
        let x = u * self.threads as f32;
        let z = v * self.threads as f32;
        let warp = self.over(true, x as i32, z as i32);
        let hit = self
            .top(seed, warp, x, z)
            .map(|t| (warp, t))
            .or_else(|| self.top(seed, !warp, x, z).map(|t| (!warp, t)));
        let Some((warp, (y, ridge))) = hit else {
            return 0.;
        };
        match channel {
            Channel::Warp => u8::from(warp) as f32,
            Channel::Weft => u8::from(!warp) as f32,
            Channel::Height => y,
            Channel::Filament => ridge,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separated_at_max_fill_even_at_crossing_edges() {
        let mut spec = Loom {
            math: Default::default(),
            threads: 8,
            fill: 0.9,
            twill: false,
            plies: 4,
            turns: 8,
            flute: 0.,
        };
        for pattern in [false, true] {
            spec.twill = pattern;
            for line in 0..4 {
                for cross in 0..4 {
                    let over = if pattern {
                        (line + cross) % 4 < 2
                    } else {
                        (line + cross) % 2 == 0
                    };
                    for i in 0..=36 {
                        for j in 0..=36 {
                            let a = i as f32 / 18. - 1.;
                            let b = j as f32 / 18. - 1.;
                            let x = line as f32 + 0.5 + spec.fill * 0.5 * a;
                            let z = cross as f32 + 0.5 + spec.fill * 0.5 * b;
                            let warp = spec.centre(true, line, z);
                            let weft = spec.centre(false, cross, x);
                            assert_eq!(warp > weft, over);
                            let clearance = (warp - weft).abs()
                                - RADIUS * ((1. - a * a).sqrt() + (1. - b * b).sqrt());
                            assert!(clearance > 0.04, "{x} {z} {clearance}");
                            if a.abs() < 1. && b.abs() < 1. {
                                let y = spec.sample(1, Channel::Height, x / 8., z / 8.);
                                let top = if over {
                                    warp + RADIUS * (1. - a * a).sqrt()
                                } else {
                                    weft + RADIUS * (1. - b * b).sqrt()
                                };
                                assert!((y - top).abs() < 1e-5);
                            }
                        }
                    }
                }
            }
        }
    }
}
