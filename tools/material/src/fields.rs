//! All fields are defined on a unit torus. Wrap the lattice addresses, never
//! the distance from the sample to the (possibly neighboring) feature.
pub mod imprint;
pub mod layout;
mod strand;
pub mod timber;
use crate::arithmetic::Arithmetic;
use crate::recipe::Field;
use std::f32::consts::{PI, TAU};
use strand::Strand;

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}

fn unit(v: u32) -> f32 {
    (v >> 8) as f32 / 16_777_216.0
}

pub fn seed_for(seed: u64, id: &str) -> u32 {
    id.bytes().fold(
        hash(seed as u32) ^ hash((seed >> 32) as u32 ^ 773),
        |n, b| hash(n ^ b as u32),
    )
}

pub fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let s = ((x - a) / (b - a)).clamp(0., 1.);
    s * s * (3. - 2. * s)
}

fn lattice(x: i32, y: i32, seed: u32) -> u32 {
    hash((x as u32).wrapping_mul(0x9e3779b9) ^ (y as u32).wrapping_mul(0x85928347) ^ seed)
}

fn point(x: i32, y: i32, n: i32, seed: u32) -> u32 {
    lattice(x.rem_euclid(n), y.rem_euclid(n), seed)
}

fn noise(u: f32, v: f32, nx: i32, ny: i32, seed: u32) -> f32 {
    let x = u * nx as f32;
    let y = v * ny as f32;
    let i = x.floor() as i32;
    let j = y.floor() as i32;
    let fx = x - i as f32;
    let fy = y - j as f32;
    let a = i.rem_euclid(nx);
    let b = j.rem_euclid(ny);
    let c = if a + 1 == nx { 0 } else { a + 1 };
    let d = if b + 1 == ny { 0 } else { b + 1 };
    let gradient = |i, j, x: f32, y: f32| {
        let h = lattice(i, j, seed);
        let dx = if h & 1 == 0 { x } else { -x };
        let dy = if h & 2 == 0 { y } else { -y };
        match (h >> 2) & 3 {
            0 => dx,
            1 => dy,
            _ => (dx + dy) * std::f32::consts::FRAC_1_SQRT_2,
        }
    };
    let fade = |t: f32| t * t * t * (t * (t * 6. - 15.) + 10.);
    let sx = fade(fx);
    let sy = fade(fy);
    mix(
        mix(gradient(a, b, fx, fy), gradient(c, b, fx - 1., fy), sx),
        mix(
            gradient(a, d, fx, fy - 1.),
            gradient(c, d, fx - 1., fy - 1.),
            sx,
        ),
        sy,
    )
}

fn fbm(u: f32, v: f32, mut nx: i32, mut ny: i32, seed: u32, octaves: u8, px: f32) -> f32 {
    let mut sum = 0.;
    let mut amp = 1.;
    let mut key = seed;
    for _ in 0..octaves {
        // Fade subpixel frequencies instead of aliasing them into the coarse map.
        let cutoff = (1.5 - nx.max(ny) as f32 * px * 1.65).clamp(0., 1.);
        if cutoff <= 0. {
            break;
        }
        sum += noise(u + unit(hash(key)), v + unit(hash(key ^ 128)), nx, ny, key) * amp * cutoff;
        amp *= 0.51;
        key = hash(key ^ 2597);
        nx *= 2;
        ny *= 2;
    }
    sum
}

fn distorted(u: f32, v: f32, warp: f32, n: i32, seed: u32, px: f32) -> (f32, f32) {
    if warp == 0. {
        return (u, v);
    }
    let freq = (n / 2).max(1);
    let amp = warp * 1.45 / n as f32;
    (
        u + fbm(u, v, freq, freq, seed ^ 101, 5, px) * amp,
        v + fbm(u, v, freq, freq, seed ^ 4171, 5, px) * amp,
    )
}

#[derive(Clone, Copy)]
struct Grain {
    edge: Option<f32>,
    variation: f32,
    wear: f32,
}
/// Distances to nearest and second-nearest sites. The search only visits
/// the outer ring if a site can actually improve the second distance.
fn cells(x: f32, y: f32, n: i32, seed: u32, g: Grain, px: f32) -> f32 {
    let Grain {
        edge,
        variation,
        wear,
    } = g;
    let i = x.floor() as i32;
    let j = y.floor() as i32;
    let mut best = (f32::MAX, 0.);
    let mut next = (f32::MAX, 0.);
    for b in j - 2..=j + 2 {
        let dy = ((b as f32 + 0.5 - y).abs() - 0.39).max(0.);
        if dy * dy >= next.0 {
            continue;
        }
        for a in i - 2..=i + 2 {
            let dx = ((a as f32 + 0.5 - x).abs() - 0.39).max(0.);
            if dx * dx + dy * dy >= next.0 {
                continue;
            }
            let h = point(a, b, n, seed);
            let rx = a as f32 + 0.11 + unit(h) * 0.78 - x;
            let ry = b as f32 + 0.11 + unit(hash(h ^ 6573)) * 0.78 - y;
            let d = rx * rx + ry * ry;
            if d >= next.0 {
                continue;
            }
            next = (d, unit(hash(h ^ 2153)));
            if d < best.0 {
                std::mem::swap(&mut best, &mut next);
            }
        }
    }
    let gap = next.0.sqrt() - best.0.sqrt();
    if let Some(w) = edge {
        // Keep the two banks of a fracture paired when the nearest cell changes.
        let diversity = if variation == 0. {
            1.
        } else {
            let width = mix(0.1, 1.4, smooth(0.03, 0.59, (best.1 - next.1).abs()));
            let patina = 1.
                + 0.72
                    * fbm(
                        x / n as f32,
                        y / n as f32,
                        4 * n,
                        4 * n,
                        seed ^ 14,
                        4,
                        px / n as f32,
                    );
            mix(1., width * patina.max(0.1), variation)
        };
        let mut w = w * diversity;
        // Weather only the fracture margins. Coordinates stay in the same
        // periodic lattice so changes in the nearest cell cannot split a seam.
        if wear > 0. && gap < w * 3.8 + px {
            let u = x / n as f32;
            let v = y / n as f32;
            let scale = px / n as f32;
            let mid = fbm(u, v, 13 * n, 13 * n, seed ^ 710, 4, scale);
            let fine = fbm(u, v, 63 * n, 63 * n, seed ^ 719, 4, scale);
            let bank = (1. + 1.15 * mid + 1.5 * fine).clamp(0.08, 2.45);
            w *= mix(1., bank, wear);
        }
        let r = w.max(px * 0.55);
        return (1. - smooth(0., r * 1.45, gap)) * (w / r) * diversity.min(1.);
    }
    mix(next.1, best.1, 0.5 + 0.5 * smooth(0., px.max(0.012), gap))
}

#[derive(Clone, Copy)]
struct Scatter {
    math: Arithmetic,
    diameter: f32,
    aspect: f32,
    angle_deg: Option<f32>,
    spread_deg: f32,
}

impl Scatter {
    fn sample(&self, x: f32, y: f32, n: i32, seed: u32, px: f32) -> f32 {
        let i = x.floor() as i32;
        let j = y.floor() as i32;
        let mut best = 0f32;
        let max_rad = self.diameter * 0.5;
        for b in j - 1..=j + 1 {
            for a in i - 1..=i + 1 {
                let h = point(a, b, n, seed);
                let rx = a as f32 + unit(h) - x;
                let ry = b as f32 + unit(hash(h ^ 8111)) - y;
                let rad = max_rad * (0.38 + 0.62 * unit(hash(h ^ 173)));
                if rx * rx + ry * ry > rad * rad {
                    continue;
                }
                let d = if self.aspect < 1. {
                    let rnd = unit(hash(h ^ 13));
                    let theta = if let Some(t) = self.angle_deg {
                        (t + (rnd * 2. - 1.) * self.spread_deg).to_radians()
                    } else {
                        PI * rnd
                    };
                    let (s, c) = self.math.sin_cos(theta);
                    let tx = rx * c + ry * s;
                    let ty = (ry * c - rx * s) / self.aspect.max(px / (2. * rad));
                    tx * tx + ty * ty
                } else {
                    rx * rx + ry * ry
                };
                let t = (1. - d / (rad * rad)).max(0.);
                let aa = (self.aspect * 2. * rad / px).min(1.);
                best = best
                    .max(t.sqrt() * smooth(0., 0.2, t) * aa * (0.57 + 0.43 * unit(hash(h ^ 35))));
            }
        }
        best
    }
}

#[derive(Clone, Copy)]
struct Weave {
    math: Arithmetic,
    fill: f32,
    strands: u8,
    twill: bool,
}

impl Weave {
    fn sample(&self, x: f32, y: f32, n: i32, seed: u32, px: f32) -> f32 {
        // A thread passes above and below transverse threads. Each thread
        // keeps a continuous fibre phase along its length, including at V=0.
        let yarn = |across: f32, along: f32, weft: bool| {
            let index = across.floor() as i32;
            let seed = hash(seed ^ index.rem_euclid(n) as u32 ^ if weft { 31 } else { 1729 });
            let t = across - index as f32 - 0.5;
            let off = (t * 2. / self.fill).abs();
            if off >= 1. {
                return 0.;
            }
            let above = if self.twill {
                self.math
                    .cos((along - 0.5 + index as f32) * PI * 0.5 - PI * 0.25)
            } else {
                self.math.cos((along - 0.5 + index as f32) * PI)
            } * if weft { -1. } else { 1. };
            let phase = unit(seed) + along * 0.5 + self.strands as f32 * t;
            let strand = self.math.cos(phase * TAU);
            let contrast = (1. - px * self.strands as f32 * 1.5).clamp(0., 1.);
            let bundle = 0.9 + contrast * 0.10 * strand;
            let cross = (1. - off * off).sqrt();
            let height = cross * (0.62 + 0.38 * above) * bundle;
            height * (0.86 + unit(hash(seed)) * 0.14)
        };
        yarn(x, y, false).max(yarn(y, x, true))
    }
}

#[derive(Clone)]
enum Compiled {
    Uniform,
    Noise {
        nx: i32,
        ny: i32,
        octaves: u8,
        low: f32,
        high: f32,
        warp: f32,
        terraces: Option<u8>,
    },
    Cells {
        warp: f32,
        g: Grain,
    },
    Vein {
        warp: f32,
        width: f32,
        broken: f32,
    },
    Scatter(Scatter),
    Strand(Strand),
    Imprint(imprint::Projector, imprint::Channel),
    Weave(Weave),
    Timber(timber::Stock, timber::Channel),
    Yarn(crate::loom::Loom, crate::loom::Channel, Option<bool>),
}

pub struct Sampler {
    field: Compiled,
    seed: u32,
    n: i32,
    px: f32,
}

impl Sampler {
    pub fn on_axis(mut self, axis: Option<bool>) -> Self {
        if let Compiled::Yarn(_, _, a) = &mut self.field {
            *a = axis;
        }
        self
    }
    pub fn for_layer(r: &crate::recipe::Recipe, l: &crate::recipe::Layer, res: usize) -> Self {
        if let Field::Timber { channel } = l.field {
            let px = r.layout.map_or(1, |a| a.copies()) as f32 / res as f32;
            let cut = timber::Stock::new(
                r.timber.expect("validated stock"),
                r.source_mm(),
                r.seed,
                px,
                r.math,
            );
            return Self {
                field: Compiled::Timber(cut, channel),
                seed: 0,
                n: 1,
                px,
            };
        }
        if let Field::Imprint { ref set, channel } = l.field {
            let seed = seed_for(r.seed, set);
            let px = r.layout.map_or(1, |a| a.copies()) as f32 / res as f32;
            let index = r
                .imprints
                .keys()
                .position(|k| k == set)
                .expect("validated imprint");
            let projector =
                imprint::Projector::new(index, r.imprints[set], seed, r.source_mm(), px, r.math);
            return Self {
                field: Compiled::Imprint(projector, channel),
                seed,
                n: 1,
                px,
            };
        }
        if let Field::Yarn { channel } = l.field {
            return Self {
                field: Compiled::Yarn(
                    crate::loom::Loom {
                        math: r.math,
                        ..r.loom.expect("validated loom")
                    },
                    channel,
                    None,
                ),
                seed: crate::loom::Loom::seed(r.seed),
                n: 1,
                px: 1. / res as f32,
            };
        }
        let mut s = Self::new(
            &l.field,
            seed_for(r.seed, l.field_key.as_ref().unwrap_or(&l.id)),
            r.source_mm(),
            res,
            r.math,
        );
        if let Some(layout) = r.layout {
            s.px = layout.copies() as f32 / res as f32;
        }
        s
    }
    pub fn new(field: &Field, seed: u32, tile: f32, res: usize, math: Arithmetic) -> Self {
        let mut n = 1;
        let repeats = |mm: f32| (tile / mm).round().max(1.) as i32;
        let field = match *field {
            Field::Uniform => Compiled::Uniform,
            Field::Noise {
                scale_mm,
                octaves,
                low,
                high,
                elongation,
                warp,
                terraces,
            } => {
                let [ax, ay] = elongation.unwrap_or([1., 1.]);
                Compiled::Noise {
                    nx: repeats(scale_mm * ax),
                    ny: repeats(scale_mm * ay),
                    octaves,
                    low,
                    high,
                    warp,
                    terraces,
                }
            }
            Field::Cells {
                scale_mm,
                warp,
                edge_mm,
                edge_variation,
                edge_wear,
            } => {
                n = repeats(scale_mm);
                Compiled::Cells {
                    warp,
                    g: Grain {
                        variation: edge_variation,
                        wear: edge_wear,
                        edge: edge_mm.map(|w| w * n as f32 / tile),
                    },
                }
            }
            Field::Vein {
                scale_mm,
                width_mm,
                warp,
                broken,
            } => {
                n = repeats(scale_mm);
                Compiled::Vein {
                    warp,
                    width: width_mm * n as f32 / tile,
                    broken,
                }
            }
            Field::Scatter {
                spacing_mm,
                diameter_mm,
                aspect,
                angle_deg,
                spread_deg,
            } => {
                n = repeats(spacing_mm);
                Compiled::Scatter(Scatter {
                    math,
                    diameter: (diameter_mm * n as f32 / tile).min(1.8),
                    aspect,
                    angle_deg,
                    spread_deg,
                })
            }
            Field::Strand {
                spacing_mm,
                length_mm,
                width_mm,
                angle_deg,
                spread_deg,
                bend,
                jaggedness,
                fork,
            } => {
                n = repeats(spacing_mm);
                let units = n as f32 / tile;
                Compiled::Strand(Strand {
                    math,
                    half_length: length_mm * units * 0.5,
                    radius: width_mm * units * 0.5,
                    angle_deg,
                    spread_deg,
                    bend,
                    jaggedness,
                    fork,
                })
            }
            Field::Timber { .. } => unreachable!("timber requires a saw cut"),
            Field::Imprint { .. } => unreachable!("imprint requires a set"),
            Field::Yarn { .. } => unreachable!("yarn requires the recipe loom"),
            Field::Weave {
                pitch_mm,
                fill,
                strands,
                twill,
            } => {
                let period = if twill { 4 } else { 2 };
                n = repeats(pitch_mm * period as f32) * period;
                Compiled::Weave(Weave {
                    math,
                    fill,
                    strands,
                    twill,
                })
            }
        };
        Self {
            field,
            seed,
            n,
            px: 1. / res as f32,
        }
    }
    pub fn sample(&self, u: f32, v: f32) -> f32 {
        // Reduce before multiplication and octave offsets to retain precision
        // for small features at and across the origin of repeated UVs.
        let u = u - u.floor();
        let v = v - v.floor();
        let Self {
            ref field,
            seed,
            n,
            px,
        } = *self;
        let freq = n as f32;
        let pitch = px * freq;
        match *field {
            Compiled::Uniform => 1.,
            Compiled::Timber(cut, channel) => cut.sample(u, v).read(channel),
            Compiled::Imprint(ref projector, channel) => projector.sample(u, v).channel(channel),
            Compiled::Noise {
                nx,
                ny,
                octaves,
                low,
                high,
                warp,
                terraces,
            } => {
                let (a, b) = distorted(u, v, warp, nx.max(ny), seed ^ 2399, px);
                let value = smooth(low, high, 0.5 + fbm(a, b, nx, ny, seed, octaves, px));
                if let Some(steps) = terraces {
                    let intervals = (steps - 1) as f32;
                    let coordinate = value * intervals;
                    let aa = (0.07 + px * nx.max(ny) as f32 * intervals * 0.45).min(0.5);
                    (coordinate.floor() + smooth(0.5 - aa, 0.5 + aa, coordinate.fract()))
                        / intervals
                } else {
                    value
                }
            }
            Compiled::Cells { warp, g } => {
                let (a, b) = distorted(u, v, warp, n, seed, px);
                cells(a * freq, b * freq, n, seed, g, pitch)
            }
            Compiled::Vein {
                warp,
                width,
                broken,
            } => {
                let (a, b) = distorted(u, v, warp, n, seed, px);
                let d = noise(a + unit(hash(seed)), b + unit(hash(seed ^ 5)), n, n, seed).abs();
                let w = width * 0.6 * (1. + noise(u, v, n * 2, n * 2, seed ^ 152) * 0.85);
                let r = w.max(pitch * 0.45);
                let continuity = if broken <= 0. {
                    1.
                } else {
                    smooth(
                        broken * 0.92 - 0.45,
                        broken * 0.92,
                        0.5 + fbm(u, v, n, n, seed ^ 234, 3, px),
                    )
                };
                (1. - smooth(0., r, d)) * w / r * continuity
            }
            Compiled::Scatter(s) => s.sample(u * freq, v * freq, n, seed, pitch),
            Compiled::Strand(s) => s.sample(u * freq, v * freq, n, seed, pitch),
            Compiled::Yarn(f, c, Some(axis)) => f.undercoat(seed, c, u, v, axis),
            Compiled::Yarn(f, c, None) => f.sample(seed, c, u, v),
            Compiled::Weave(w) => w.sample(u * freq, v * freq, n, seed, pitch),
        }
    }
}
