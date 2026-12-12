//! World-space geometry, UV coverage and Fibonacci shadow-map occlusion.
//! Raster order is stable at shared edges. Each shadow direction owns a depth
//! buffer and each texel accumulates directions in the same order on every CPU.
use crate::{
    config::Options,
    geometry::{bounds, Face, Part, Scene, Vertex},
};
use anyhow::{ensure, Result};
use glam::{Vec2, Vec3, Vec4};
use rayon::prelude::*;
use serde_json::Value as V;
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub struct Hit {
    pub p: Vec3,
    pub n: Vec3,
    pub t: Vec4,
    pub wear: f32,
    pub part: usize,
    pub pixel: usize,
    pub ao: f32,
    pub grime: f32,
}
impl Hit {
    pub fn project(&self, d: Vec3) -> Vec2 {
        let u = self.t.truncate();
        Vec2::new(u.dot(d), self.n.cross(u).dot(d) * self.t.w)
    }
}
pub const EMPTY: u32 = u32::MAX;
pub struct Samples {
    pub hits: Vec<Hit>,
    pub map: Vec<u32>,
    pub width: usize,
}

// The edge opposite each vertex gets a wear factor only for convex dihedrals.
// Welding by position joins the split UV and material boundaries.
fn convexity(parts: &[Part], ids: &[usize]) -> Vec<Vec3> {
    let (lo, hi) = bounds(
        ids.iter()
            .flat_map(|&i| parts[i].mesh.verts.iter().map(|v| v.p)),
    );
    let weld = ((hi - lo).length() * 0.00025).max(1e-5);
    let mut vertex = HashMap::new();
    let mut edges: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::new();
    let mut faces = Vec::new();
    for &id in ids {
        let m = &parts[id].mesh;
        let remap: Vec<_> = m
            .verts
            .iter()
            .map(|v| {
                let q = (v.p / weld).to_array().map(|x| x.round_ties_even() as i64);
                let next = vertex.len();
                *vertex.entry(q).or_insert(next)
            })
            .collect();
        for &face in &m.faces {
            let [a, b, c] = m.points(face);
            let fi = faces.len();
            faces.push(((b - a).cross(c - a).normalize_or_zero(), (a + b + c) / 3.));
            for k in 0..3 {
                let (x, y) = (remap[face[(k + 1) % 3]], remap[face[(k + 2) % 3]]);
                if x != y {
                    edges.entry((x.min(y), x.max(y))).or_default().push((fi, k));
                }
            }
        }
    }
    let mut wear = vec![Vec3::ZERO; faces.len()];
    for e in edges.values() {
        let [(i, a), (j, b)] = e[..] else { continue };
        let (n, p) = faces[i];
        let (m, q) = faces[j];
        let d = n.dot(m).clamp(-1., 1.);
        if d <= 0.96 && (q - p).dot(n) < -1e-6 {
            let v = ((d.acos() - 0.25) / 1.05).clamp(0., 1.);
            wear[i][a] = v;
            wear[j][b] = v;
        }
    }
    wear
}

fn triangle([a, b, c]: [Vec2; 3], n: usize, depth: bool, mut emit: impl FnMut(usize, Vec3)) {
    let mut dx = Vec2::new(b.y - c.y, c.y - a.y);
    let mut dy = Vec2::new(c.x - b.x, a.x - c.x);
    let den = dx.x * (a.x - c.x) + dy.x * (a.y - c.y);
    if den.abs() <= if depth { 0.02 } else { 1e-8 } {
        return;
    }
    dx *= den.recip();
    dy *= den.recip();
    let min = a.min(b).min(c).floor().as_uvec2();
    let max = a.max(b).max(c).ceil().as_uvec2();
    let limit = n - 1;
    let tolerance = if depth { -0.01 } else { -0.0001 };
    let start = dx * (min.x as f32 + 0.5 - c.x);
    for y in min.y as usize..=(max.y as usize).min(limit) {
        let mut w = start + dy * (y as f32 + 0.5 - c.y);
        for x in min.x as usize..=(max.x as usize).min(limit) {
            let bary = w.extend(1. - w.x - w.y);
            if bary.min_element() >= tolerance {
                emit(y * n + x, bary);
            }
            w += dx;
        }
    }
}
fn sample([a, b, c]: [Vertex; 3], w: Vec3, part: usize, pixel: usize, wear: f32) -> Hit {
    let p = a.p * w.x + b.p * w.y + c.p * w.z;
    let n = (a.n * w.x + b.n * w.y + c.n * w.z)
        .try_normalize()
        .unwrap_or(a.n);
    let t = (a.t * w.x + b.t * w.y + c.t * w.z).truncate();
    let t = (t - n * n.dot(t))
        .try_normalize()
        .unwrap_or(a.t.truncate())
        .extend(a.t.w);
    Hit {
        p,
        n,
        t,
        part,
        pixel,
        wear,
        ao: 1.,
        grime: 0.,
    }
}
pub fn rasterize(scene: &Scene, ids: &[usize], n: usize, cfg: &V) -> Result<Samples> {
    let mut scores = convexity(&scene.parts, ids).into_iter();
    let inv = cfg.num("wear_band", scene.diag * 0.014).max(1e-6).recip();
    // Mark coverage, then compact in raster order. Only covered texels need a Hit.
    let mut map = vec![EMPTY; n * n];
    let mut triangles = Vec::new();
    for &part in ids {
        let m = &scene.parts[part].mesh;
        for &f in &m.faces {
            let [a, b, c] = m.points(f);
            let h = Vec3::splat((b - a).cross(c - a).length())
                / Vec3::new(c.distance(b), a.distance(c), b.distance(a)).max(Vec3::splat(1e-9));
            let uv = f.map(|i| m.verts[i].uv * n as f32);
            triangles.push((part, f, h, scores.next().unwrap(), uv));
            triangle(uv, n, false, |p, _| map[p] = 0);
        }
    }
    let mut count = 0;
    for index in &mut map {
        if *index != EMPTY {
            *index = count;
            count += 1;
        }
    }
    ensure!(
        count > 0,
        "Atlas has no covered pixels. Check the input UVs and resolution."
    );
    let mut hits = vec![
        Hit {
            p: Vec3::ZERO,
            n: Vec3::Y,
            t: Vec4::X,
            part: 0,
            pixel: 0,
            wear: 0.,
            ao: 1.,
            grime: 0.
        };
        count as usize
    ];
    for (part, f, h, ec, uv) in triangles {
        let vs = f.map(|i| scene.parts[part].mesh.verts[i]);
        triangle(uv, n, false, |p, w| {
            let t = (Vec3::ONE - w.max(Vec3::ZERO) * h * inv).clamp(Vec3::ZERO, Vec3::ONE);
            let wear = (ec * t * t * (Vec3::splat(3.) - 2. * t)).max_element();
            hits[map[p] as usize] = sample(vs, w, part, p, wear);
        });
    }
    let interior: Vec<bool> = scene
        .parts
        .iter()
        .map(|p| {
            cfg["ao_scope"] == "smart_layers"
                && cfg["interior_layers"]
                    .items()
                    .iter()
                    .any(|k| k == &p.name || k == &p.layer)
        })
        .collect();
    for inside in [false, true] {
        if !ids.iter().any(|&i| interior[i] == inside) {
            continue;
        }
        let occluders = scene
            .parts
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (!inside || interior[i]).then_some(p));
        let count = cfg.usize("ao_dirs", 48);
        let count = if inside {
            count.saturating_sub(8).max(32)
        } else {
            count
        };
        let shadows = Shadows::build(occluders, cfg.usize("ao_sm_res", 280), count);
        hits.par_iter_mut()
            .filter(|h| interior[h.part] == inside)
            .for_each(|h| shadows.shade(h, !inside));
    }
    Ok(Samples {
        hits,
        map,
        width: n,
    })
}

struct View {
    axis: Vec3,
    u: Vec3,
    v: Vec3,
    z: Vec<f32>,
}
struct Shadows {
    views: Vec<View>,
    center: Vec3,
    radius: f32,
    n: usize,
    scale: f32,
}
impl Shadows {
    fn build<'a>(parts: impl Iterator<Item = &'a Part>, n: usize, count: usize) -> Self {
        let mut points = Vec::new();
        let mut faces: Vec<Face> = Vec::new();
        for part in parts {
            let start = points.len();
            faces.extend(part.mesh.faces.iter().map(|f| f.map(|i| i + start)));
            points.extend(part.mesh.verts.iter().map(|v| v.p));
        }
        let (lo, hi) = bounds(points.iter().copied());
        let center = (lo + hi) * 0.5;
        points.iter_mut().for_each(|p| *p -= center);
        let radius = (points.iter().map(|p| p.length()).fold(0., f32::max) * 1.04).max(0.001);
        let scale = (n - 4) as f32 / (2. * radius);
        let half = n as f32 * 0.5;
        let views = (0..count)
            .into_par_iter()
            .map(|i| {
                let y = 1. - (i as f64 + 0.5) / count as f64 * 1.25;
                let r = (1. - y * y).sqrt();
                let theta = std::f64::consts::PI * (3. - 5f64.sqrt()) * i as f64;
                let axis = Vec3::new((theta.cos() * r) as f32, y as f32, (theta.sin() * r) as f32)
                    .normalize();
                let up = if axis.y.abs() < 0.92 {
                    Vec3::Y
                } else {
                    Vec3::X
                };
                let u = up.cross(axis).normalize();
                let v = axis.cross(u);
                let projected: Vec<_> = points
                    .iter()
                    .map(|p| {
                        Vec3::new(
                            u.dot(*p) * scale + half,
                            v.dot(*p) * scale + half,
                            axis.dot(*p),
                        )
                    })
                    .collect();
                let mut z = vec![-1e9f32; n * n];
                for f in &faces {
                    let tri = f.map(|j| projected[j]);
                    let d = Vec3::from_array(tri.map(|p| p.z));
                    triangle(tri.map(|p| p.truncate()), n, true, |i, w| {
                        z[i] = z[i].max(w.dot(d))
                    });
                }
                View { axis, u, v, z }
            })
            .collect();
        Self {
            views,
            center,
            radius,
            n,
            scale,
        }
    }
    fn shade(&self, h: &mut Hit, ground: bool) {
        let b = (self.radius * 0.010).max(0.0022);
        let bias = (self.radius * 0.012).max(0.0028);
        let close = (self.radius * 0.075).max(0.024);
        let p = h.p - self.center + h.n * b;
        let index =
            |a: Vec3| ((a.dot(p) * self.scale + self.n as f32 * 0.5) as usize).min(self.n - 1);
        let (mut total, mut vis, mut dirt) = (0f32, 0f32, 0f32);
        for v in &self.views {
            let w = v.axis.dot(h.n);
            if w <= 0.08 {
                continue;
            }
            let mut dz = v.z[index(v.v) * self.n + index(v.u)] - p.dot(v.axis);
            let mut occ = dz > bias;
            if ground && v.axis.y < -0.05 {
                let d = -h.p.y / v.axis.y;
                if d > b {
                    occ |= d < self.radius * 0.35;
                    if d < close && (dz <= 0. || d < dz) {
                        dz = d;
                    }
                }
            }
            total += w;
            if !occ {
                vis += w
            }
            if dz > bias * 0.85 && dz < close {
                dirt += w
            }
        }
        total = total.max(1e-4);
        h.ao = (0.20 + 0.82 * (vis / total).clamp(0., 1.).powf(0.72)).min(1.);
        h.grime = (dirt / total * 1.65).min(1.);
    }
}
