//! Project small solids or bent leaf blades onto a periodic surface.
//! The visible instance supplies every channel. Shared coordinates keep a
//! chip's accent, tint and profile together, even at overlaps and tile joins.
use super::{hash, mix, point, smooth, unit};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

pub const MAX_SETS: usize = 12;
fn density() -> f32 {
    1.
}
fn variation() -> f32 {
    0.48
}
fn roundness() -> f32 {
    0.45
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Set {
    pub shape: Shape,
    pub spacing_mm: f32,
    /// Maximum major-axis envelope before the per-instance scale.
    pub length_mm: f32,
    /// Width / length. Leaf stems are included in the length.
    pub aspect: f32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub separate: bool,
    #[serde(default = "density")]
    pub density: f32,
    #[serde(default = "variation")]
    pub variation: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub angle_deg: Option<f32>,
    #[serde(default)]
    pub spread_deg: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Shape {
    Pebble {
        #[serde(default = "roundness")]
        roundness: f32,
    },
    Leaf {
        #[serde(default)]
        bend: f32,
        #[serde(default)]
        curl: f32,
        #[serde(default)]
        tooth: f32,
    },
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Channel {
    Coverage,
    Interior,
    Profile,
    Tone,
    Rim,
    Vein,
}
#[derive(Clone, Copy, Default)]
pub struct Hit {
    pub cover: f32,
    pub profile: f32,
    pub tone: f32,
    pub rim: f32,
    pub vein: f32,
}
impl Hit {
    pub fn channel(self, c: Channel) -> f32 {
        match c {
            Channel::Coverage => self.cover,
            Channel::Interior => (self.cover - self.rim).max(0.),
            Channel::Profile => self.profile,
            Channel::Tone => self.tone,
            Channel::Rim => self.rim,
            Channel::Vein => self.vein,
        }
    }
    fn add(&mut self, v: Self, w: f32) {
        self.cover += v.cover * w;
        self.profile += v.profile * w;
        self.tone += v.tone * w;
        self.rim += v.rim * w;
        self.vein += v.vein * w;
    }
}
impl Set {
    pub fn validate(&self, tile: f32) -> Result<()> {
        let min = tile / 65536.;
        ensure!(
            (min..=tile * 0.5).contains(&self.spacing_mm),
            "spacing_mm must be between tile/65536 and tile/2"
        );
        ensure!(
            (min..=tile).contains(&self.length_mm) && self.length_mm <= 1.55 * self.spacing_mm,
            "length_mm must be positive and no greater than 1.55 × spacing_mm"
        );
        let n = (tile / self.spacing_mm).round();
        if self.separate {
            ensure!(
                matches!(self.shape, Shape::Pebble { .. }) && n <= 128.,
                "separate requires pebbles and at most 128 sites per axis"
            );
        }
        ensure!(
            self.length_mm * n / tile <= 1.65,
            "length_mm is too large for the rounded site spacing"
        );
        ensure!((0.12..=1.).contains(&self.aspect), "aspect must be 0.12..1");
        ensure!((0.0..=1.).contains(&self.density), "density must be 0..1");
        ensure!(
            (0.0..=0.95).contains(&self.variation),
            "variation must be 0..0.95"
        );
        if let Some(a) = self.angle_deg {
            ensure!(
                (-360.0..=360.).contains(&a),
                "angle_deg must be in -360..360"
            );
        } else {
            ensure!(self.spread_deg == 0., "spread_deg needs angle_deg");
        }
        ensure!(
            (0.0..=180.).contains(&self.spread_deg),
            "spread_deg must be in 0..180"
        );
        match self.shape {
            Shape::Pebble { roundness } => {
                ensure!((0.0..=1.).contains(&roundness), "roundness must be 0..1")
            }
            Shape::Leaf { bend, curl, tooth } => ensure!(
                [bend, curl, tooth].iter().all(|v| (0.0..=1.).contains(v)),
                "bend, curl and tooth must be 0..1"
            ),
        }
        Ok(())
    }
}

#[derive(Clone)]
pub struct Projector {
    math: crate::arithmetic::Arithmetic,
    pub index: usize,
    spec: Set,
    n: i32,
    seed: u32,
    radius: f32,
    pixel: f32,
    sites: Vec<Option<Site>>,
}
#[derive(Clone, Copy)]
struct Site {
    x: f32,
    y: f32,
    half: f32,
    s: f32,
    c: f32,
    seed: u32,
    scale: f32,
}
fn random(h: u32, k: u32) -> f32 {
    unit(hash(h ^ k))
}

impl Projector {
    pub fn new(
        index: usize,
        spec: Set,
        seed: u32,
        tile: f32,
        pixel: f32,
        math: crate::arithmetic::Arithmetic,
    ) -> Self {
        let n = (tile / spec.spacing_mm).round() as i32;
        let mut p = Self {
            math,
            index,
            spec,
            n,
            seed,
            radius: spec.length_mm * 0.5 * n as f32 / tile,
            pixel: pixel * n as f32,
            sites: Vec::new(),
        };
        // Bound allocation independently of the tile resolution. Sites denser
        // than this are cheap to evaluate on demand; packing is disallowed.
        if n <= 128 {
            let sites: Vec<_> = (0..n * n).map(|i| p.generate(i % n, i / n)).collect();
            p.sites = if spec.separate { p.pack(&sites) } else { sites };
        }
        p
    }
    fn slot(&self, x: i32, y: i32) -> usize {
        (x.rem_euclid(self.n) + self.n * y.rem_euclid(self.n)) as usize
    }
    fn site(&self, x: i32, y: i32) -> Option<Site> {
        if self.sites.is_empty() {
            return self.generate(x, y);
        }
        self.sites[self.slot(x, y)]
    }
    // Every pair shares the space between centres in proportion to their
    // original radii. Always consult immutable neighbours for order independence.
    // Offsets are unwrapped, even when both sites point at the same torus tile.
    fn pack(&self, sites: &[Option<Site>]) -> Vec<Option<Site>> {
        let mut out = sites.to_vec();
        for (i, entry) in out.iter_mut().enumerate() {
            let Some(site) = entry else {
                continue;
            };
            let (x, y) = (i as i32 % self.n, i as i32 / self.n);
            let mut cap = 1f32;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let Some(other) = sites[self.slot(x + dx, y + dy)] else {
                        continue;
                    };
                    let a = dx as f32 + other.x - site.x;
                    let b = dy as f32 + other.y - site.y;
                    cap = cap.min(0.974 * (a * a + b * b).sqrt() / (site.half + other.half));
                }
            }
            site.half *= cap;
            site.scale *= cap;
        }
        out
    }
    fn generate(&self, x: i32, y: i32) -> Option<Site> {
        let seed = point(x, y, self.n, self.seed);
        if unit(seed) >= self.spec.density {
            return None;
        }
        let theta = match self.spec.angle_deg {
            Some(a) => (a + (2. * random(seed, 0x709) - 1.) * self.spec.spread_deg).to_radians(),
            None => TAU * random(seed, 0x709),
        };
        let (s, c) = self.math.sin_cos(theta);
        let scale = 1. - self.spec.variation * random(seed, 0x3d8);
        Some(Site {
            x: 0.045 + 0.91 * random(seed, 0x2037),
            y: 0.045 + 0.91 * random(seed, 0x4043),
            half: self.radius * scale,
            seed,
            scale,
            s,
            c,
        })
    }
    pub fn sample(&self, u: f32, v: f32) -> Hit {
        let x = (u - u.floor()) * self.n as f32;
        let y = (v - v.floor()) * self.n as f32;
        let i = x.floor() as i32;
        let j = y.floor() as i32;
        let mut top = Hit::default();
        // The analytical support is clipped to one cell radius. This bound
        // keeps opposite-edge candidate sets identical for every tile size.
        let bound = (self.radius * 1.14 + self.pixel).min(1.);
        let mut rank = 0.;
        for b in j - 1..=j + 1 {
            let ey = ((y - b as f32 - 0.5).abs() - 0.455).max(0.);
            if ey > bound {
                continue;
            }
            for a in i - 1..=i + 1 {
                let ex = ((x - a as f32 - 0.5).abs() - 0.455).max(0.);
                if ex * ex + ey * ey > bound * bound {
                    continue;
                }
                let Some(site) = self.site(a, b) else {
                    continue;
                };
                let dx = (x - a as f32) - site.x;
                let dy = (y - b as f32) - site.y;
                let d2 = dx * dx + dy * dy;
                if d2 >= bound * bound
                    || d2 > 1.31 * site.half * site.half
                        && matches!(self.spec.shape, Shape::Pebble { .. })
                {
                    continue;
                }
                let aspect = self.spec.aspect
                    * (1. - self.spec.variation * 0.54 * random(site.seed, 0x0813));
                let along = (dx * site.c + dy * site.s) / site.half;
                let across = (dy * site.c - dx * site.s) / (site.half * aspect);
                let aa = (self.pixel / site.half * 0.6).clamp(0.00001, 0.12);
                let shape = match self.spec.shape {
                    Shape::Pebble { roundness } => {
                        self.pebble(along, across, site.seed, aa, roundness)
                    }
                    Shape::Leaf { bend, curl, tooth } => {
                        self.leaf(along, across, site.seed, aa, [bend, curl, tooth])
                    }
                };
                if shape.cover <= 0. {
                    continue;
                }
                // The root radius remains inside every site's search disk.
                // Ease any remaining antialias fringe at the support limit.
                let cover = shape.cover * (1. - smooth(bound * bound * 0.96, bound * bound, d2));
                let h = shape.profile * (0.12 + 0.88 * site.scale);
                let candidate = (h + 0.001) * cover;
                if candidate > rank {
                    top = Hit {
                        cover,
                        profile: h * cover,
                        tone: random(site.seed, 0x51813) * cover,
                        rim: shape.rim * cover,
                        vein: shape.vein * cover,
                    };
                    rank = candidate;
                }
            }
        }
        top
    }
    pub fn blended(&self, points: impl Iterator<Item = (f32, f32, f32)>) -> Hit {
        let mut h = Hit::default();
        for (u, v, w) in points {
            h.add(self.sample(u, v), w);
        }
        h
    }
}

impl Projector {
    fn pebble(&self, x: f32, y: f32, seed: u32, aa: f32, rounded: f32) -> Hit {
        let d = x * x + y * y;
        if d > 1.28 {
            return Hit::default();
        }
        let (mut a, mut b) = (x, y);
        let mut face = 1.0f32;
        let mut edge = 0.0f32;
        // Sloping fracture planes clip the cap. Each particle gets an independent
        // facet arrangement and a single mineral seam through the remaining shape.
        for j in 0..6 {
            let k = hash(seed ^ (0x2851 + j * 41));
            let f = a / (0.69 + unit(k) * 0.35);
            edge = edge.max(f);
            face = face.min(0.76 + random(k, 0x60) * 0.23 - a * (0.26 + random(k, 0x9a) * 0.52));
            (a, b) = (a * 0.5 + b * 0.8660254, b * 0.5 - a * 0.8660254);
        }
        let r = d.sqrt();
        let rim_dist = mix(edge.max(r), r, rounded);
        let cover = 1. - smooth(1. - aa, 1. + aa, rim_dist);
        let cap = (1. - rim_dist * rim_dist).max(0.).sqrt();
        let profile = mix(face.min(cap), cap, rounded).clamp(0., 1.);
        let seam = 0.64 * (2. * random(seed, 0x2451) - 1.);
        let line = (y - seam - 0.31 * x - 0.055 * self.math.sin(x * 7. + seam)).abs();
        let vein = if random(seed, 0x4951) > 0.66 {
            1. - smooth(0., 0.032 + aa, line)
        } else {
            0.
        };
        Hit {
            cover,
            profile,
            rim: smooth(0.69, 1., rim_dist),
            vein,
            ..Hit::default()
        }
    }

    fn leaf(&self, x: f32, y: f32, seed: u32, aa: f32, [bend, curl, tooth]: [f32; 3]) -> Hit {
        if x.abs() > 1. + aa {
            return Hit::default();
        }
        let side = (2. * random(seed, 0x876) - 1.) * bend;
        let center = side * (0.62 * x * x - 0.27);
        let v = y - center;
        let f = ((x + 0.74) / 1.74).clamp(0., 1.);
        let width = self.math.sin(PI * f).max(0.0).sqrt() * (1. - 0.56 * f);
        let teeth = (v.signum() * 0.5 + x * 9. + side * 0.9).rem_euclid(1.);
        let half_width = (width * (1. - tooth * 0.29 * (teeth - 0.5).abs() * 2.))
            .max(if x < 0.12 { 0.033 } else { 0. });
        let blade = 1. - smooth(half_width - aa, half_width + aa, v.abs());
        let cap = 1. - smooth(1. - aa, 1. + aa, x.abs());
        let cross = v.abs() / half_width.max(aa);
        let rib = 1. - smooth(0.005, 0.028 + aa, v.abs());
        let arc = (x - 0.27 * cross - 0.13 * cross * cross + 0.05 * v)
            * (3.1 + random(seed, 0x3026) * 3.3);
        let branch = 1. - smooth(0.015, 0.065 + aa * 2., (arc - arc.round()).abs());
        let vein = rib.max(branch * 0.73 * (1. - smooth(0.53, 0.95, cross)));
        let tip = f * f;
        let cup = cross.min(1.);
        // A height field cannot represent an undercut. Ease the blade back
        // into the bed at the lip and stem to avoid vertical "curtains".
        let turn = 0.44 + 0.36 * random(seed, 0x058);
        let taper = (1. - smooth(0.63, 1., cup)) * smooth(0., 0.15, f) * (1. - smooth(0.77, 1., f));
        let lift = (turn * cup * cup
            + 0.26 * tip
            + 0.26 * (1. - (2. * f - 1.).abs())
            + 0.05 * self.math.sin(x * 17. + side + v * 4.))
            * taper;
        let profile =
            (0.039 + 0.052 * vein + curl * lift + v * side * 0.07 * taper).clamp(0.02, 1.);
        Hit {
            cover: blade * cap,
            profile,
            rim: smooth(0.55, 1., cross),
            vein,
            ..Hit::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn packed(n: i32) -> Projector {
        let s = Set {
            shape: Shape::Pebble { roundness: 0.56 },
            spacing_mm: 1.,
            length_mm: 1.53,
            aspect: 1.,
            density: 1.,
            variation: 0.86,
            separate: true,
            angle_deg: None,
            spread_deg: 0.,
        };
        s.validate(n as f32).unwrap();
        Projector::new(0, s, 81, n as f32, 1. / 1024., Default::default())
    }
    #[test]
    fn separated_footprints_include_torus_neighbours() {
        for n in [2, 3, 9, 32, 128] {
            let p = packed(n);
            for y in 0..n {
                for x in 0..n {
                    let a = p.site(x, y).unwrap();
                    assert!(a.half > 0.);
                    for dy in -2..=2 {
                        for dx in -2..=2 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let b = p.site(x + dx, y + dy).unwrap();
                            let d = (dx as f32 + b.x - a.x).hypot(dy as f32 + b.y - a.y);
                            assert!(d > a.half + b.half);
                        }
                    }
                }
            }
        }
        assert!(packed(2).spec.validate(129.).is_err());
    }

    #[test]
    fn lookup_and_direct_evaluation_agree() {
        let mut a = packed(7).spec;
        a.separate = false;
        let p = Projector::new(0, a, 297, 7., 1. / 1024., Default::default());
        let mut raw = p.clone();
        raw.sites.clear();
        for i in 0..8000 {
            let (x, y) = (i as f32 / 770., (i * 139 % 7919) as f32 / 7919.);
            let hit = p.sample(x, y);
            assert_eq!(hit.profile, raw.sample(x, y).profile);
            for c in [hit.profile, hit.rim, hit.tone, hit.vein] {
                assert!((0.0..=hit.cover).contains(&c));
            }
        }
    }
}
