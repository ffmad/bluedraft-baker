//! UV fallback for unwrapped CAD and weighted, unrotated atlas placement.
use crate::geometry::{frame, Mesh, Part};
use anyhow::{bail, ensure, Result};
use glam::{DVec2, Vec2, Vec3};

pub fn box_uv(mesh: &Mesh) -> Result<Mesh> {
    let bases = [
        (Vec3::NEG_Z, Vec3::Y),
        (Vec3::Z, Vec3::Y),
        (Vec3::X, Vec3::NEG_Z),
        (Vec3::X, Vec3::Z),
        (Vec3::X, Vec3::Y),
        (Vec3::NEG_X, Vec3::Y),
    ];
    let mut axes: [Vec<_>; 6] = Default::default();
    for &f in &mesh.faces {
        let n = mesh.normal(f);
        let a = n.abs();
        let axis = if a.x >= a.y && a.x >= a.z {
            0
        } else if a.y >= a.z {
            1
        } else {
            2
        };
        axes[axis * 2 + (n[axis] < 0.) as usize].push(f);
    }
    let mut charts = Vec::new();
    for (faces, (u, v)) in axes.into_iter().zip(bases) {
        if faces.is_empty() {
            continue;
        }
        let mut m = mesh.sub(&faces);
        for vert in &mut m.verts {
            vert.uv = Vec2::new(vert.p.dot(u), -vert.p.dot(v));
            let n = vert.n;
            let a = if (u - n * u.dot(n)).length() < 1e-4 {
                v
            } else {
                u
            };
            vert.t = frame(n, a, -v);
        }
        let (lo, hi) = m.uv_bounds();
        for vert in &mut m.verts {
            vert.uv -= lo;
        }
        charts.push((m, (hi.as_dvec2() - lo.as_dvec2()).max(DVec2::splat(1e-4))));
    }
    // Six charts at most. Shelf-pack at a single scale so curved parts keep density.
    let mut order: Vec<_> = (0..charts.len()).collect();
    order.sort_by(|&a, &b| {
        charts[b]
            .1
            .max_element()
            .total_cmp(&charts[a].1.max_element())
    });
    let place = |scale: f64| -> Option<Vec<DVec2>> {
        let pad = 0.015;
        let mut xy = DVec2::splat(pad);
        let mut height: f64 = 0.;
        let mut starts = vec![DVec2::ZERO; charts.len()];
        for &i in &order {
            let size = charts[i].1 * scale;
            if size.max_element() + 2. * pad > 1. {
                return None;
            }
            if xy.x + size.x + pad > 1. {
                xy.x = pad;
                xy.y += height + pad;
                height = 0.;
            }
            if xy.y + size.y + pad > 1. {
                return None;
            }
            starts[i] = xy;
            xy.x += size.x + pad;
            height = height.max(size.y);
        }
        Some(starts)
    };
    let mut lo = 0f64;
    let mut hi = 1000.;
    for _ in 0..44 {
        let mid = (lo + hi) * 0.5;
        if place(mid).is_some() {
            lo = mid
        } else {
            hi = mid
        }
    }
    ensure!(lo > 0., "Unable to lay out box charts");
    let mut out = Mesh::default();
    let starts = place(lo).unwrap();
    for ((mut m, _), start) in charts.into_iter().zip(starts) {
        for vert in &mut m.verts {
            vert.uv = start.as_vec2() + vert.uv * lo as f32;
        }
        let offset = out.verts.len();
        out.verts.append(&mut m.verts);
        out.faces
            .extend(m.faces.into_iter().map(|f| f.map(|i| i + offset)));
    }
    Ok(out)
}

#[derive(Clone, Copy, Default, Debug)]
struct Rect {
    p: DVec2,
    size: DVec2,
}
impl Rect {
    fn end(self) -> DVec2 {
        self.p + self.size
    }
    fn contains(self, b: Rect) -> bool {
        self.p.cmple(b.p + 1e-7).all() && self.end().cmpge(b.end() - 1e-7).all()
    }
    fn split(self, a: DVec2, b: DVec2, out: &mut Vec<Self>) {
        let end = self.end();
        if a.cmpge(end - 1e-9).any() || b.cmple(self.p + 1e-9).any() {
            out.push(self);
            return;
        }
        for axis in 0..2 {
            if a[axis] > self.p[axis] + 1e-7 {
                let mut r = self;
                r.size[axis] = a[axis] - self.p[axis];
                out.push(r);
            }
            if b[axis] < end[axis] - 1e-7 {
                let mut r = self;
                r.p[axis] = b[axis];
                r.size[axis] = end[axis] - b[axis];
                out.push(r);
            }
        }
    }
}
fn rects(sizes: &[DVec2], order: &[usize], scale: f64, pad: f64, min: f64) -> Option<Vec<Rect>> {
    let mut free = vec![Rect {
        p: DVec2::splat(pad),
        size: DVec2::splat(1. - 2. * pad),
    }];
    let mut done = vec![Rect::default(); sizes.len()];
    for &id in order {
        let size = (sizes[id] * scale).max(DVec2::splat(min));
        if size.max_element() > 1. - 2. * pad {
            return None;
        }
        let mut best = [f64::INFINITY; 4];
        let mut point = None;
        for f in &free {
            let mut avail = f.size;
            for axis in 0..2 {
                if f.end()[axis] >= 1. - pad - 1e-7 {
                    avail[axis] += pad;
                }
            }
            if size.cmpgt(avail + 1e-9).any() {
                continue;
            }
            let r = avail - size;
            let score = [r.min_element(), r.max_element(), f.p.y, f.p.x];
            if score < best {
                best = score;
                point = Some(f.p);
            }
        }
        let p = point?;
        done[id] = Rect { p, size };
        let end = (p + (size + pad)).min(DVec2::splat(1. - pad));
        let mut fragments = Vec::with_capacity(free.len() + 4);
        for f in free.drain(..) {
            f.split(p, end, &mut fragments);
        }
        // Keep maximal free rectangles, retaining the first of identical entries.
        for (i, &a) in fragments.iter().enumerate() {
            if a.size.min_element() < min * 0.5 {
                continue;
            }
            if !fragments
                .iter()
                .enumerate()
                .any(|(j, &b)| i != j && b.contains(a) && (j < i || !a.contains(b)))
            {
                free.push(a);
            }
        }
    }
    Some(done)
}
fn layout(sizes: &[DVec2]) -> Result<Vec<Rect>> {
    let mut order: Vec<_> = (0..sizes.len()).collect();
    order.sort_by(|&a, &b| sizes[b].max_element().total_cmp(&sizes[a].max_element()));
    let (mut pad, mut min) = if sizes.len() <= 60 {
        (0.004, 0.012)
    } else {
        (0.0022, 0.007)
    };
    for _ in 0..12 {
        let (mut lo, mut hi) = (1e-4, 6.);
        let mut best = None;
        for _ in 0..34 {
            let scale = 0.5 * (lo + hi);
            if let Some(r) = rects(sizes, &order, scale, pad, min) {
                lo = scale;
                best = Some(r)
            } else {
                hi = scale
            }
        }
        if let Some(r) = best {
            return Ok(r);
        }
        pad = (pad * 0.5).max(0.001);
        min *= 0.5;
    }
    bail!("Too many parts or excessive weights for an atlas. Split the atlas group.")
}
pub fn pack(parts: &mut [Part], ids: &[usize]) -> Result<()> {
    let mut spans = Vec::new();
    let mut sizes = Vec::new();
    for &id in ids {
        let p = &parts[id];
        let (lo, hi) = p.mesh.uv_bounds();
        let d = (hi.as_dvec2() - lo.as_dvec2()).max(DVec2::splat(1e-5));
        spans.push((lo, d));
        let a = (d.x / d.y).clamp(0.12, 8.);
        let w = p.weight.max(1e-8);
        sizes.push(DVec2::new((w * a).sqrt(), (w / a).sqrt()));
    }
    for ((&id, (lo, d)), rect) in ids.iter().zip(spans).zip(layout(&sizes)?) {
        let scale = (rect.size / d).min_element() as f32;
        for v in &mut parts[id].mesh.verts {
            v.uv = rect.p.as_vec2() + (v.uv - lo) * scale;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn weighted_rectangles_are_disjoint() {
        let sizes: Vec<_> = (1..100)
            .map(|i| DVec2::new(0.1 / (i as f64).sqrt(), 0.012 * (i % 7 + 1) as f64))
            .collect();
        let r = layout(&sizes).unwrap();
        for (i, a) in r.iter().enumerate() {
            assert!(a.p.min_element() >= 0. && a.end().max_element() <= 1.000001);
            for b in &r[..i] {
                assert!(a.p.cmpge(b.end() - 1e-8).any() || b.p.cmpge(a.end() - 1e-8).any())
            }
        }
    }
}
