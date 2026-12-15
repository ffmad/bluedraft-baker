//! Rest-space triplanar transfer. Keep the length-preserving metric charts,
//! give them independent rectangles and evaluate one continuous field across
//! chart boundaries. The output has only ordinary glTF texture references.
mod pack;
mod paint;
mod source;
use super::*;
use crate::bundle::Manifest;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Default)]
pub(super) struct Point {
    group: usize,
    pos: DVec3,
    normal: DVec3,
    tangent: DVec3,
    sign: f64,
    uv: DVec2,
    offset: usize,
}
impl Point {
    pub(super) fn new(
        group: usize,
        world: DMat4,
        pos: DVec3,
        normal: DVec3,
        tangent: [f32; 4],
        uv: DVec2,
    ) -> Self {
        let n = world
            .inverse()
            .transpose()
            .transform_vector3(normal)
            .normalize_or_zero();
        let t = world
            .transform_vector3(DVec3::new(
                tangent[0] as f64,
                tangent[1] as f64,
                tangent[2] as f64,
            ))
            .normalize_or_zero();
        Self {
            group,
            pos,
            normal: n,
            tangent: t,
            sign: tangent[3] as f64 * world.determinant().signum(),
            uv,
            offset: 0,
        }
    }
}
#[derive(Default)]
struct Island {
    min: DVec2,
    max: DVec2,
    origin: [usize; 2],
    extent: [usize; 2],
    faces: Vec<[usize; 3]>,
}
impl Island {
    fn size(&self) -> DVec2 {
        self.max - self.min
    }
}
#[derive(Default)]
pub struct Atlas {
    groups: Vec<Island>,
    points: Vec<Point>,
    scale: f64,
    padding: usize,
    triangles: usize,
    area: f64,
}
impl Atlas {
    pub(super) fn collect(
        &mut self,
        mut verts: Vec<Point>,
        indices: &[u8],
        offset: usize,
        count: usize,
    ) -> Result<()> {
        ensure!(
            self.points.len() + verts.len() <= 600_000
                && self.triangles + indices.len() / 12 <= 450_000,
            "wrap needs at most 600k projected vertices and 450k triangles per material"
        );
        ensure!(
            self.groups.len() + count <= 16384,
            "too many patches for wrap"
        );
        let start = self.points.len();
        let base = self.groups.len();
        self.groups.resize_with(base + count, || Island {
            min: DVec2::splat(f64::INFINITY),
            max: DVec2::splat(f64::NEG_INFINITY),
            ..Island::default()
        });
        for (i, v) in verts.iter_mut().enumerate() {
            v.offset = offset + i * 8;
            v.group += base;
            let island = &mut self.groups[v.group];
            island.min = island.min.min(v.uv);
            island.max = island.max.max(v.uv);
            ensure!(
                v.normal.is_normalized()
                    && v.tangent.is_normalized()
                    && v.uv.is_finite()
                    && v.pos.is_finite(),
                "invalid surface frame"
            );
        }
        self.points.extend(verts);
        for face in indices.as_chunks::<12>().0 {
            let id = face.as_chunks::<4>().0;
            let tri = [id[0], id[1], id[2]].map(|a| start + u32::from_le_bytes(a) as usize);
            let [a, b, c] = tri.map(|v| self.points[v]);
            ensure!(
                a.group == b.group && a.group == c.group,
                "projection labels disagree"
            );
            let area = (b.uv - a.uv).perp_dot(c.uv - a.uv).abs() * 0.5;
            self.area += area;
            self.groups[a.group].faces.push(tri);
            self.triangles += 1;
        }
        Ok(())
    }
    pub fn layout(&mut self, doc: &mut Document, n: usize) -> Result<Value> {
        ensure!((512..=4096).contains(&n), "invalid atlas resolution");
        ensure!(
            self.area > 0. && self.area.is_finite(),
            "wrap needs nonzero surface area"
        );
        self.pack(n)?;
        let mut min_len: f64 = f64::INFINITY;
        let mut used = 0;
        for g in &self.groups {
            used += g.extent[0] * g.extent[1];
            min_len = min_len.min(g.size().min_element() * self.scale);
        }
        for p in &mut self.points {
            let g = &self.groups[p.group];
            p.uv = (p.uv - g.min) * self.scale
                + DVec2::new(
                    (g.origin[0] + self.padding) as f64,
                    (g.origin[1] + self.padding) as f64,
                )
                + DVec2::splat(0.5);
            let uv = (p.uv / n as f64).as_vec2();
            ensure!(
                uv.is_finite() && uv.min_element() >= 0. && uv.max_element() <= 1.,
                "invalid atlas UV"
            );
            doc.bin[p.offset..p.offset + 4].copy_from_slice(&uv.x.to_le_bytes());
            doc.bin[p.offset + 4..p.offset + 8].copy_from_slice(&uv.y.to_le_bytes());
        }
        Ok(
            json!({"resolution":n,"charts":self.groups.len(),"triangles":self.triangles,
            "padding_px":self.padding,"narrowest_chart_px":min_len,"pixels_per_mm":self.scale,
            "mapped_fraction":self.area*self.scale*self.scale/(n*n)as f64,"allocated_fraction":used as f64/(n*n)as f64}),
        )
    }
    pub fn maps(
        &self,
        manifest: &Manifest,
        n: usize,
        mut read: impl FnMut(&str) -> Result<Vec<u8>>,
    ) -> Result<(Value, BTreeMap<String, Vec<u8>>)> {
        let src = source::Tile::new(manifest, &mut read)?;
        let (raster, quality) = self.render(&src, n)?;
        let mut output = BTreeMap::new();
        for (idx, role) in ["albedo", "normal", "orm"].into_iter().enumerate() {
            let mut raw = Vec::with_capacity(n * n * 3);
            for s in &raster {
                raw.extend(s[idx]);
            }
            let mut out = vec![];
            {
                let mut enc = png::Encoder::new(&mut out, n as u32, n as u32);
                enc.set_color(png::ColorType::Rgb);
                enc.set_depth(png::BitDepth::Eight);
                if idx == 0 {
                    enc.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
                } else {
                    enc.set_source_gamma(png::ScaledFloat::new(1.));
                }
                enc.set_compression(png::Compression::Fast);
                let mut w = enc.write_header()?;
                w.write_image_data(&raw)?;
                w.finish()?;
            }
            output.insert(role.to_owned(), out);
        }
        Ok((quality, output))
    }
}
type Pixel = [[u8; 3]; 3];
