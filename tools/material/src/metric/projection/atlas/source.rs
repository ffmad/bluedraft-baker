use super::*;
use crate::{
    arithmetic::Arithmetic,
    surface::{quantize, srgb_for},
};
use std::io::Cursor;
pub(super) struct Tile {
    n: usize,
    pitch: f64,
    albedo: Vec<u8>,
    normals: Vec<u8>,
    orm: Vec<u8>,
    decode: [f64; 256],
}
impl Tile {
    pub(super) fn new(
        manifest: &Manifest,
        mut read: impl FnMut(&str) -> Result<Vec<u8>>,
    ) -> Result<Self> {
        let n = manifest.resolution;
        ensure!(
            (16..=4096).contains(&n),
            "wrap requires square RGB plates 16..4096"
        );
        let mut rgb = |role: &str| -> Result<Vec<u8>> {
            let map = manifest.maps.get(role).context("missing source map")?;
            let data = read(&map.path)?;
            ensure!(
                crate::bundle::sha(&data) == map.sha256,
                "map changed after verification"
            );
            let mut decoder = png::Decoder::new(Cursor::new(data)).read_info()?;
            let info = decoder.info();
            ensure!(
                info.width == n as u32
                    && info.height == n as u32
                    && info.bit_depth == png::BitDepth::Eight
                    && info.color_type == png::ColorType::Rgb,
                "invalid source RGB plate"
            );
            let mut v = vec![0u8; n * n * 3];
            decoder.next_frame(&mut v)?;
            decoder.finish()?;
            Ok(v)
        };
        let decode = std::array::from_fn(|i| {
            let a = i as f64 / 255.;
            if a <= 0.04045 {
                a / 12.92
            } else {
                libm::pow((a + 0.055) / 1.055, 2.4)
            }
        });
        Ok(Self {
            n,
            pitch: manifest.tile_mm as f64,
            albedo: rgb("albedo")?,
            normals: rgb("normal")?,
            orm: rgb("orm")?,
            decode,
        })
    }
    // For U increasing rightward and PNG rows increasing down, the input OpenGL
    // normal encodes (-dh/du,+dh/dv,1). Transfer slopes in physical rest space,
    // then encode them in the new glTF tangent basis.
    fn surface(&self, p: DVec3, normal: DVec3) -> [DVec3; 3] {
        let a = normal * normal;
        let weights = a * a;
        let weights = weights / weights.element_sum().max(1e-20);
        let p = p / self.pitch;
        let mut rgb = DVec3::ZERO;
        let mut orm = DVec3::ZERO;
        let mut slope = DVec3::ZERO;
        for (axis, u, v) in [(0, 2, 1), (1, 0, 2), (2, 0, 1)] {
            let factor = weights[axis];
            if factor < 1e-8 {
                continue;
            }
            let coord = |t: f64| {
                let q = (t - t.floor()) * self.n as f64 - 0.5;
                let f = q - q.floor();
                let i = (q.floor() as i64).rem_euclid(self.n as i64) as usize;
                [(i, 1. - f), ((i + 1) % self.n, f)]
            };
            let mut n = DVec3::ZERO;
            for (j, fy) in coord(p[v]) {
                for (i, fx) in coord(p[u]) {
                    let k = 3 * (j * self.n + i);
                    let w = fx * fy;
                    for c in 0..3 {
                        rgb[c] += factor * w * self.decode[self.albedo[k + c] as usize];
                        orm[c] += factor * w * (self.orm[k + c] as f64 / 255.);
                        n[c] += w * (self.normals[k + c] as f64 - 127.5);
                    }
                }
            }
            // Treat the 128/128 convention as neutral after bilinear filtering.
            slope[u] += factor * (n.x - 0.5) / n.z.max(3.);
            slope[v] -= factor * (n.y - 0.5) / n.z.max(3.);
        }
        [rgb, slope, orm]
    }
    pub(super) fn shade(&self, v: [Point; 3], w: DVec3) -> Pixel {
        let [a, b, c] = v;
        let interp = |x: DVec3, y: DVec3, z: DVec3| x * w.x + y * w.y + z * w.z;
        let p = interp(a.pos, b.pos, c.pos);
        let n = interp(a.normal, b.normal, c.normal)
            .try_normalize()
            .unwrap_or(a.normal);
        let t = interp(a.tangent, b.tangent, c.tangent);
        let t = (t - n * n.dot(t)).try_normalize().unwrap_or(a.tangent);
        let b = n.cross(t) * a.sign;
        let [rgb, s, orm] = self.surface(p, n);
        let tangent = DVec3::new(t.dot(s), b.dot(s), 1.).normalize();
        [
            rgb.to_array()
                .map(|x| srgb_for(x as f32, Arithmetic::PortableV1)),
            tangent.to_array().map(|v| quantize((0.5 + 0.5 * v) as f32)),
            orm.to_array().map(|x| quantize(x as f32)),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tile(n: [u8; 3]) -> Tile {
        Tile {
            n: 16,
            pitch: 10.0,
            albedo: [235, 135, 78].repeat(256),
            normals: n.repeat(256),
            orm: [255, 220, 60].repeat(256),
            decode: std::array::from_fn(|i| {
                let a = i as f64 / 255.;
                if a <= 0.04045 {
                    a / 12.92
                } else {
                    libm::pow((a + 0.055) / 1.055, 2.4)
                }
            }),
        }
    }
    #[test]
    fn preserve_colours_and_transform_slope_into_the_chart_frame() {
        let p = Point {
            normal: DVec3::Z,
            tangent: DVec3::X,
            sign: 1.,
            pos: DVec3::splat(-5.25),
            ..Point::default()
        };
        let a = tile([128, 128, 255]);
        let dst = a.shade([p; 3], DVec3::X);
        assert_eq!(dst, [[235, 135, 78], [128, 128, 255], [255, 220, 60]]);
        let bump = tile([194, 206, 236]);
        let x = bump.shade([p; 3], DVec3::X)[1];
        let rev = Point { sign: -1., ..p };
        let rev_y = bump.shade([rev; 3], DVec3::Y)[1];
        let rot = Point {
            tangent: DVec3::Y,
            ..p
        };
        let y = bump.shade([rot; 3], DVec3::Z)[1];
        assert!(x[0] > 128 && x[1] < 128 && rev_y[1] > 128);
        assert_eq!(x[1], y[0]);
        assert!(y[1] < 128);
        assert_eq!(x[2], y[2]);
    }
    #[test]
    fn smooth_crossing_is_independent_of_view_sign() {
        let src = tile([150, 108, 248]);
        let mut p = Point {
            normal: DVec3::new(1., 1., 0.).normalize(),
            tangent: DVec3::Z,
            sign: 1.,
            pos: DVec3::new(10.2, 12., 0.),
            ..Point::default()
        };
        let a = src.shade([p; 3], DVec3::Z);
        p.pos += DVec3::splat(10.);
        assert_eq!(src.shade([p; 3], DVec3::Y), a);
        p.normal = DVec3::new(-1., 1., 0.).normalize();
        let b = src.shade([p; 3], DVec3::X);
        assert_eq!(a[0], b[0]);
        assert_eq!(a[2], b[2]);
    }
}
