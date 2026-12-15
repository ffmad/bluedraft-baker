//! A periodic field of independently tapered strokes. A split branches off
//! the actual center line. This can paint infill, fibre, scratches and stems.
use super::{hash, mix, point, smooth, unit, TAU};

#[derive(Clone, Copy)]
pub(super) struct Strand {
    pub math: crate::arithmetic::Arithmetic,
    pub half_length: f32,
    pub radius: f32,
    pub angle_deg: Option<f32>,
    pub spread_deg: f32,
    pub bend: f32,
    pub jaggedness: f32,
    pub fork: f32,
}

fn broken_line(t: f32, key: u32) -> f32 {
    // Linear interpolation keeps angular, rather than sinusoidal, corners.
    let i = t.floor() as i32;
    let knot = |x: i32| 2. * unit(hash(key ^ (x as u32).wrapping_mul(0x9e3779b9))) - 1.;
    mix(knot(i), knot(i + 1), t - i as f32)
}
impl Strand {
    fn centerline(self, t: f32, key: u32, half: f32, pitch: f32) -> f32 {
        let arc = self.bend * (2. * unit(hash(key ^ 43)) - 1.) * 0.32 * (1. - t * t);
        let mut delta = arc;
        if self.jaggedness > 0. {
            for (freq, strength, salt) in [
                (4., 0.065, 1),
                (17., 0.018, 2),
                (83., 0.009, 3),
                (239., 0.003, 4),
            ] {
                let visibility = (1.4 - pitch * freq / half).clamp(0., 1.);
                if visibility <= 0. {
                    break;
                }
                delta +=
                    self.jaggedness * strength * visibility * broken_line(t * freq, key ^ salt);
            }
        }
        half * delta
    }
    fn section(self, t: f32, y: f32, radius: f32, pitch: f32, key: u32) -> f32 {
        let envelope = (1. - t * t).max(0.);
        let fray = if self.jaggedness == 0. {
            1.
        } else {
            let detail = (1.4 - pitch * 68. / self.half_length).clamp(0., 1.);
            1. + self.jaggedness
                * (0.5 * broken_line(t * 9., key ^ 254)
                    + 0.34 * detail * broken_line(t * 68., key ^ 424))
        };
        let radius = radius * fray * envelope.sqrt();
        let visible = radius.max(pitch * 0.52);
        let d = (y.abs() / visible).min(1.);
        (radius / visible) * (1. - d * d).sqrt() * (1. - smooth(0.66, 1., d))
    }
    pub fn sample(self, x: f32, y: f32, n: i32, seed: u32, pitch: f32) -> f32 {
        // Sub-pixel strands converge toward a mean value to suppress moiré.
        let mean = (self.half_length * self.radius * 1.45).min(1.);
        if pitch >= 1.5 {
            return mean;
        }
        let reach = self.half_length * 1.58 + (1.9 * self.radius).max(pitch * 0.52);
        let mut result = 0f32;
        for j in (y - reach).floor() as i32..=(y + reach).floor() as i32 {
            for i in (x - reach).floor() as i32..=(x + reach).floor() as i32 {
                let key = point(i, j, n, seed);
                let dx = x - i as f32 - unit(key);
                let dy = y - j as f32 - unit(hash(key ^ 524));
                let half = self.half_length * (0.57 + 0.43 * unit(hash(key ^ 337)));
                let radius = self.radius * (0.48 + 0.52 * unit(hash(key ^ 348)));
                let r = half * 1.58 + (1.9 * radius).max(pitch * 0.52);
                if dx * dx + dy * dy > r * r {
                    continue;
                }
                let angle = unit(hash(key ^ 372));
                let dir = if let Some(a) = self.angle_deg {
                    (a + self.spread_deg * (2. * angle - 1.)).to_radians()
                } else {
                    TAU * angle
                };
                let (s, c) = self.math.sin_cos(dir);
                let t = (dx * c + dy * s) / half;
                if t.abs() >= 1. {
                    continue;
                }
                let transverse = dy * c - dx * s;
                let y0 = self.centerline(t, key, half, pitch);
                let mut stroke = self.section(t, transverse - y0, radius, pitch, key);
                if self.fork > 0. && unit(hash(key ^ 925)) < self.fork {
                    let start = -0.57 + 0.72 * unit(hash(key ^ 231));
                    let extent = (1. - start) * (0.45 + 0.55 * unit(hash(key ^ 5211)));
                    let u = (t - start) / extent;
                    if (0.0..1.).contains(&u) {
                        let side = if key & 4 == 0 { 1. } else { -1. };
                        let d = 0.135 + unit(hash(key ^ 323)) * 0.28;
                        let branch = y0 + side * half * u * d;
                        stroke = stroke.max(self.section(
                            u,
                            transverse - branch,
                            radius * 0.71,
                            pitch,
                            key ^ 24,
                        ));
                    }
                }
                result = result.max(stroke * (0.72 + 0.28 * unit(hash(key ^ 611))));
            }
        }
        mix(result, mean, smooth(0.75, 1.5, pitch))
    }
}
