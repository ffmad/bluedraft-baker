//! Correlated wood fibres on a periodic longitudinal cut.
//! U is along the board. Ring pitch, pore size and figure are in millimetres.
//! The same virtual saw cut drives every output, including the fibre deviation
//! around a knot. A single strip wraps in both directions. Multiple strips
//! carry distinct centres and a narrow blended meeting face.
use super::{hash, mix, noise, seed_for, smooth, unit, Arithmetic};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cut {
    Crown,
    Quarter,
    Mixed,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Timber {
    pub cut: Cut,
    pub boards: u8,
    pub ring_mm: f32,
    pub figure_mm: f32,
    pub pore_mm: f32,
    #[serde(default)]
    pub knot_mm: f32,
    #[serde(default)]
    pub along_v: bool,
}
impl Timber {
    pub fn validate(&self, tile: f32) -> Result<()> {
        ensure!((1..=32).contains(&self.boards), "choose one to 32 boards");
        let width = tile / self.boards as f32;
        ensure!(
            (tile / 4096.0..=width / 3.).contains(&self.ring_mm),
            "ring_mm needs 3 or more rings per board and at most 4096 per tile"
        );
        ensure!(
            (0.0..=width * 0.4).contains(&self.figure_mm),
            "figure_mm must fit within 40% of one board"
        );
        ensure!(
            (tile / 65536.0..=self.ring_mm).contains(&self.pore_mm),
            "pore_mm must be at least tile_mm / 65536 and at most ring_mm"
        );
        ensure!(
            (0.0..=width * 0.28).contains(&self.knot_mm),
            "knot_mm must fit within 28% of one board"
        );
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Channel {
    Ground,
    Latewood,
    Pores,
    Ray,
    Fibre,
    Knot,
    Join,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Slice {
    ground: f32,
    late: f32,
    pores: f32,
    ray: f32,
    fibre: f32,
    knot: f32,
    join: f32,
}
impl Slice {
    pub fn read(self, channel: Channel) -> f32 {
        match channel {
            Channel::Ground => self.ground,
            Channel::Latewood => self.late,
            Channel::Pores => self.pores,
            Channel::Ray => self.ray,
            Channel::Fibre => self.fibre,
            Channel::Knot => self.knot,
            Channel::Join => self.join,
        }
        .clamp(0., 1.)
    }
    fn blend(self, b: Self, f: f32) -> Self {
        Self {
            ground: mix(self.ground, b.ground, f),
            late: mix(self.late, b.late, f),
            pores: mix(self.pores, b.pores, f),
            ray: mix(self.ray, b.ray, f),
            fibre: mix(self.fibre, b.fibre, f),
            knot: mix(self.knot, b.knot, f),
            join: 0.,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Stock {
    spec: Timber,
    tile: f32,
    width: f32,
    px: f32,
    seed: u32,
    math: Arithmetic,
}
fn wrap(x: f32) -> f32 {
    x - x.floor()
}
fn centered(x: f32) -> f32 {
    x - (x + 0.5).floor()
}
impl Stock {
    pub fn new(spec: Timber, tile: f32, seed: u64, px: f32, math: Arithmetic) -> Self {
        Self {
            spec,
            tile,
            width: tile / spec.boards as f32,
            px: tile * px,
            seed: seed_for(seed, "timber"),
            math,
        }
    }
    pub fn sample(self, u: f32, v: f32) -> Slice {
        let (x, v) = if self.spec.along_v {
            (wrap(v), wrap(u))
        } else {
            (wrap(u), wrap(v))
        };
        let n = self.spec.boards as i32;
        let y = v * n as f32;
        let idx = y.floor() as i32;
        let t = wrap(y);
        let mut a = self.cut(idx % n, x, t);
        if n == 1 {
            return a;
        }
        let near = t.min(1. - t) * self.width;
        let transition = (0.19_f32).max(self.px * 0.75).min(self.width * 0.23);
        if near < transition {
            let (other, y) = if t < 0.5 {
                ((idx + n - 1) % n, t + 1.)
            } else {
                ((idx + 1) % n, t - 1.)
            };
            a = a.blend(
                self.cut(other, x, y),
                0.5 * (1. - smooth(0., transition, near)),
            );
            a.join = (1. - smooth(0., transition, near)) * (0.22 / transition).min(1.);
        }
        a
    }
    fn cut(self, idx: i32, u: f32, t: f32) -> Slice {
        let Timber {
            cut,
            boards,
            ring_mm,
            figure_mm,
            pore_mm,
            knot_mm,
            ..
        } = self.spec;
        let tile = self.tile;
        let width = self.width;
        let seed = hash(self.seed ^ (idx as u32).wrapping_mul(0x7c9bd6a1));
        let crown = match cut {
            Cut::Quarter => false,
            Cut::Crown => true,
            Cut::Mixed => unit(seed) > 0.53,
        };
        let x = u + unit(hash(seed ^ 0x52ad));
        let v = t / boards as f32;
        let rings = (tile / ring_mm).round();
        let repeats = |mm: f32| (tile / mm).round().clamp(1., 65536.) as i32;
        let mut knot = 0.;
        let mut skew = 0.;
        if knot_mm > 0. && unit(hash(seed ^ 919)) > 0.57 {
            let dx = centered(x - unit(hash(seed ^ 1))) * tile;
            let dy = centered(t - 0.2 - unit(hash(seed ^ 2)) * 0.6) * width;
            let radius = knot_mm * 0.5 * (0.49 + unit(hash(seed ^ 5)) * 0.51);
            let q = (dx * dx * 0.42 + dy * dy).sqrt() / radius.max(0.0001);
            if q < 3.4 {
                let irregular = q * (1. + 0.12 * noise(x, t, 19, 11, seed ^ 8));
                let feather = (self.px / radius.max(0.0001)).clamp(0.1, 0.8);
                let envelope = 1. - smooth(0.85 - feather, 1.05 + feather, irregular);
                knot = envelope
                    * (0.89
                        + 0.08 * self.math.cos(irregular * 23.)
                        + 0.15 * noise(x, t, 43, 31, seed ^ 80));
                // Compression close to the eye. Fibres flow around the shared centre.
                skew = dy * (1. - smooth(0., 3.4, q)) * 0.67;
            }
        }
        let n = boards as i32;
        let wander = noise(x, t + 0.4, n, 2, seed ^ 12)
            + 0.23 * noise(x, t + 0.2, 2 * n, 4, seed ^ 54)
            + 0.075 * noise(x, t, n * 5, 7, seed ^ 90);
        let scuff = noise(x, v, rings as i32 / 2 + 1, rings as i32, seed ^ 21);
        let axis = t * width - skew + figure_mm * wander * 0.48 + scuff * ring_mm * 0.018;
        let rad = if crown {
            // Curved growth shells intersecting a wandering, near-tangent plane.
            // A second smooth turn across the back makes the field periodic.
            let p = axis / width
                - if boards > 1 {
                    unit(hash(seed ^ 421)) * 1.46 - 0.23
                } else {
                    unit(hash(seed ^ 421))
                };
            let q = centered(p.abs() + 0.5);
            let a = if boards == 1 {
                (0.5 - q.abs()) * width
            } else {
                p.abs() * width
            };
            let depth = width * 0.12
                + figure_mm
                    * (0.87
                        + noise(x, 0.73, (n / 2).max(1), 2, seed ^ 0x3821) * 1.25
                        + noise(x, t, n * 3, 3, seed ^ 0x83) * 0.095);
            let inner = (a * a + depth * depth).sqrt();
            let tail = (width * 0.5 - a).max(0.);
            let eased =
                width * 0.5 + width * 0.032 - (tail * tail + (0.032 * width).powi(2)).sqrt();
            if boards == 1 {
                mix(inner, eased, smooth(0.23, 0.5, a / width))
            } else {
                inner
            }
        } else {
            axis
        };
        let base = rad / tile;
        let waves = (rings * 0.19).round().max(1.) as i32;
        let slow = noise(x, base, waves.min(6), waves, seed ^ 24) * 0.44;
        let year = base * rings
            + slow
            + noise(x, base, repeats(width * 0.37), rings as i32, seed ^ 22) * 0.105
            + unit(hash(seed ^ 23));
        // Correlate growth over multiple years, then vary each layer's width
        // and density. Fractional phase must cross year boundaries continuously.
        let idx = year.floor() as i32;
        let annual = |i: i32| unit(hash(seed ^ 0x86b ^ (i.rem_euclid(rings as i32) as u32)));
        let t0 = wrap(year);
        let variance = mix(annual(idx), annual(idx + 1), t0);
        let phase = year
            + 0.78 * (variance - 0.5)
            + noise(x, base, 2, (rings * 0.36).round() as i32, seed ^ 0x2384) * 0.41;
        let shade = unit(hash(seed ^ 0x843)) * 0.38;
        let tint = noise(
            x,
            base,
            3,
            (rings * 0.09).round().max(1.) as i32,
            seed ^ 0x82,
        );
        // Spring vessels, rays and long fibres retain their own widths through a growth arch.
        let wood = axis / tile;
        let pores = repeats(pore_mm * 1.75);
        let hair = noise(x, wood, ((pores + 3) / 7).max(1), pores, seed ^ 41);
        let d = centered(phase + hair * 0.042).abs();
        let fade = (self.px / ring_mm).clamp(0., 1.);
        let band = (1. - smooth(0.01, 0.163 + fade * 0.37, d)) * (0.40 + 0.61 * variance);
        let fib = noise(x, wood, (pores / 42).max(1), pores, seed ^ 33);
        let thread = noise(x, wood, (pores / 10).max(1), pores * 3, seed ^ 43);
        let width_fade = (self.px / pore_mm).clamp(0., 8.);
        let fine = 1. - smooth(1.2, 4.3, width_fade);
        let vessel = smooth(0.15, 0.49, hair + thread * 0.32);
        let spring = 1. - smooth(0.024, 0.28 + 0.21 * fade, centered(phase - 0.12).abs());
        let ray_point = noise(
            x,
            v,
            repeats(pore_mm * 6.),
            repeats(pore_mm * 2.1),
            seed ^ 37,
        );
        let ray = smooth(0.24, 0.48, ray_point)
            * smooth(
                -0.04,
                0.29,
                noise(x, v, repeats(21.), repeats(14.), seed ^ 71),
            );
        let fig = noise(x, base, (n / 2).max(1), repeats(1.3 * ring_mm), seed ^ 27);
        Slice {
            ground: 0.21
                + shade
                + fig * 0.36
                + 0.14 * tint
                + 0.09 * variance
                + noise(x, t, n * 2, 37, seed ^ 25) * 0.11
                + slow * 0.14,
            late: mix(
                band * (0.68 + 0.38 * fig + 0.28 * fib + 0.38 * hair),
                0.135,
                smooth(0.14, 0.8, fade),
            ) * (1. - knot),
            pores: mix(
                0.019,
                vessel * (0.14 + 0.86 * spring) * (1. - knot),
                1. - smooth(0.51, 3.1, width_fade),
            ),
            fibre: 0.49 + (0.95 * fib + 0.4 * thread + 0.23 * hair) * fine,
            ray: ray * if crown { 0.42 } else { 1. },
            knot,
            join: 0.,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const ALL: [Channel; 7] = [
        Channel::Ground,
        Channel::Latewood,
        Channel::Pores,
        Channel::Ray,
        Channel::Fibre,
        Channel::Knot,
        Channel::Join,
    ];
    fn spec(boards: u8, cut: Cut) -> Timber {
        Timber {
            boards,
            cut,
            ring_mm: 3.4,
            pore_mm: 0.42,
            figure_mm: 7.0,
            knot_mm: 5.0,
            along_v: false,
        }
    }
    #[test]
    fn every_timber_channel_rotates_and_limits_match_across_edges() {
        for mode in [Cut::Quarter, Cut::Crown, Cut::Mixed] {
            for n in [1, 3, 9] {
                let t = spec(n, mode);
                t.validate(380.).unwrap();
                let make = |spec| Stock::new(spec, 380., 4130, 1. / 2048., Arithmetic::PortableV1);
                let s = make(t);
                let r = make(Timber { along_v: true, ..t });
                for i in 0..127 {
                    let x = i as f32 / 128.;
                    let y = (i * 43 % 128) as f32 / 128.;
                    let sample = s.sample(x, y);
                    let rotated = r.sample(y, x);
                    let e = f32::EPSILON;
                    for (a, b) in [
                        (s.sample(x, 1. - e), s.sample(x, e)),
                        (s.sample(1. - e, x), s.sample(e, x)),
                    ] {
                        for c in ALL {
                            let va = a.read(c);
                            let vb = b.read(c);
                            assert!(
                                (va - vb).abs() < 0.008,
                                "{:?} {n} {:?} {x} {va} {vb}",
                                mode,
                                c
                            );
                            assert_eq!(sample.read(c), rotated.read(c));
                            assert!((0.0..=1.0).contains(&sample.read(c)));
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn joins_and_knots_can_be_disabled_and_limits_are_physical() {
        let t = spec(2, Cut::Mixed);
        for bad in [
            Timber { boards: 0, ..t },
            Timber { boards: 33, ..t },
            Timber { pore_mm: 0., ..t },
            Timber { ring_mm: 0.01, ..t },
            Timber { ring_mm: 100., ..t },
            Timber {
                figure_mm: 98.,
                ..t
            },
            Timber { knot_mm: 59., ..t },
        ] {
            assert!(bad.validate(380.).is_err());
        }
        let single = Stock::new(
            Timber {
                boards: 1,
                knot_mm: 0.,
                ..t
            },
            380.,
            44,
            1. / 512.,
            Arithmetic::Native,
        );
        let pair = Stock::new(t, 380., 44, 1. / 512., Arithmetic::Native);
        for y in [0., 0.25, 0.5, 0.75, 1.] {
            let a = single.sample(0.25, y);
            assert_eq!(a.knot, 0.);
            assert_eq!(a.join, 0.);
            assert_eq!(
                pair.sample(0.25, y).join > 0.,
                y == 0. || y == 0.5 || y == 1.
            );
        }
    }
}
