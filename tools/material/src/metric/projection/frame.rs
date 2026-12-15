//! Low-stretch planar charts on the sphere of face normals. U follows
//! horizontal courses on upright surfaces. Long shared boundaries get
//! priority when matching the phase of the repeat between panels.
use super::{DMat4, DVec2, DVec3, Triangles};
use anyhow::{ensure, Context, Result};
use std::{
    collections::{BTreeMap, HashMap},
    f64::consts::TAU,
};

#[derive(Clone, Copy)]
pub(super) struct Panel {
    pub n: DVec3,
    u: DVec3,
    v: DVec3,
    phase: DVec2,
}
impl Panel {
    fn new(n: DVec3, u: DVec3) -> Self {
        Self {
            n,
            u,
            v: n.cross(u),
            phase: DVec2::ZERO,
        }
    }
    pub fn map(self, point: DVec3) -> DVec2 {
        DVec2::new(self.u.dot(point), self.v.dot(point)) + self.phase
    }
    // Gradients are covectors. Pull them back to object space before
    // computing the tangent in the existing vertex-normal plane.
    pub fn tangent(self, world: DMat4, normal: DVec3) -> Result<[f32; 4]> {
        let transform = world.transpose();
        let u = transform.transform_vector3(self.u);
        let v = transform.transform_vector3(self.v);
        let raw = v.cross(normal);
        let n = normal.try_normalize().context("zero vertex normal")?;
        let t = raw
            .try_normalize()
            .or_else(|| (u - n * u.dot(n)).try_normalize())
            .context("cannot construct a local tangent frame")?;
        let handed = if t.dot(u) < 0. { -1. } else { 1. };
        let tangent = (t * handed).extend(handed).as_vec4();
        ensure!(tangent.is_finite(), "invalid projected tangent");
        Ok(tangent.to_array())
    }
}

fn palette() -> Vec<Panel> {
    let mut panels = vec![
        Panel::new(DVec3::Y, DVec3::X),
        Panel::new(-DVec3::Y, DVec3::X),
    ];
    // Angular spacing below 25 degrees along each dimension. Even midway
    // between adjacent normals a projection retains over 95% of edge length.
    for j in -3i32..=3 {
        // Even one ulp can swap nearly identical cup wall charts in the atlas
        // packer. Use the same angle implementation on native and web targets.
        let (y, r) = libm::sincos(j as f64 * TAU / 16.);
        let n = [16, 16, 12, 8][j.unsigned_abs() as usize];
        for i in 0..n {
            let (s, c) = libm::sincos(i as f64 * TAU / n as f64);
            panels.push(Panel::new(
                DVec3::new(s * r, y, c * r),
                DVec3::new(c, 0., -s),
            ));
        }
    }
    panels
}
pub(super) struct Projection {
    pub layers: Vec<Panel>,
    pub labels: Vec<usize>,
    pub join_length: f64,
    pub phase_rms: f64,
}

fn choose(layers: &[Panel], n: DVec3) -> usize {
    let mut best = 0;
    let mut cosine = -2.;
    for (k, p) in layers.iter().enumerate() {
        let score = p.n.dot(n);
        if score > cosine {
            best = k;
            cosine = score
        }
    }
    best
}

#[derive(Default)]
struct Join {
    length: f64,
    midpoint_sum: DVec3,
    edges: Vec<(DVec3, DVec3, f64)>,
}
impl Join {
    fn add(&mut self, x: DVec3, y: DVec3, length: f64) {
        self.length += length;
        self.midpoint_sum += (x + y) * (0.5 * length);
        self.edges.push((x, y, length));
    }
    // Optimal 2D rotation followed by translation. Along a hard fold this
    // wraps the pattern across the crease instead of independently stamping
    // two adjacent faces. Local UV scale is invariant under the rotation.
    fn align(&self, source: Panel, to: &mut Panel, tile: f64) {
        let center = self.midpoint_sum / self.length;
        let mut cs = DVec2::ZERO;
        for &(a, b, length) in &self.edges {
            for p in [a, (a + b) * 0.5, b] {
                let delta = p - center;
                let x = to.map(delta) - to.phase;
                let y = source.map(delta) - source.phase;
                cs += DVec2::new(x.dot(y), x.perp_dot(y)) * length;
            }
        }
        if let Some(dir) = cs.try_normalize() {
            (to.u, to.v) = (to.u * dir.x - to.v * dir.y, to.u * dir.y + to.v * dir.x);
        }
        let shift = source.map(center) - to.map(center);
        to.phase += shift - (shift / tile).round() * tile;
    }
}

struct Groups(Vec<usize>);
impl Groups {
    fn new(n: usize) -> Self {
        Self((0..n).collect())
    }
    fn id(&mut self, mut i: usize) -> usize {
        while self.0[i] != i {
            self.0[i] = self.0[self.0[i]];
            i = self.0[i]
        }
        i
    }
    fn join(&mut self, a: usize, b: usize) -> bool {
        let i = self.id(a);
        let j = self.id(b);
        self.0[i.max(j)] = i.min(j);
        i != j
    }
}

pub(super) fn chart(geo: &Triangles, tile_mm: f64) -> Result<Projection> {
    let axes = palette();
    let mut original = Vec::with_capacity(geo.indices.len() / 3);
    let mut edges = HashMap::new();
    let mut links = vec![];
    let mut components = Groups::new(geo.indices.len() / 3);
    // A UV seam can already have split the source. Identify touching corners
    // by exact world position for phase fitting, without welding the mesh.
    let mut ids = HashMap::new();
    let key = geo
        .positions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let xyz = p.to_array().map(|v| if v == 0. { 0 } else { v.to_bits() });
            *ids.entry(xyz).or_insert(i)
        })
        .collect::<Vec<_>>();
    for (face, &tri) in geo.indices.as_chunks::<3>().0.iter().enumerate() {
        let [a, b, c] = tri.map(|i| geo.positions[i]);
        let normal = (b - a).cross(c - a);
        let label = choose(&axes, normal);
        let weight = normal.length();
        original.push((label, weight));
        if weight < 1e-15 {
            continue;
        }
        ensure!(
            normal.dot(axes[label].n) >= 0.94 * weight,
            "excessive projection angle"
        );
        let [x, y, z] = tri.map(|i| key[i]);
        for (i, j) in [(x, y), (y, z), (z, x)] {
            let edge = (i.min(j), i.max(j));
            if let Some(other) = edges.remove(&edge) {
                let other: usize = other;
                if original[other].0 == label {
                    components.join(face, other);
                } else {
                    links.push((face, other, i, j));
                }
            } else {
                edges.insert(edge, face);
            }
        }
    }
    let mut roots = HashMap::new();
    let mut layers = vec![];
    let mut areas = vec![];
    let mut labels = vec![];
    for (i, (panel, area)) in original.into_iter().enumerate() {
        let label = *roots.entry(components.id(i)).or_insert_with(|| {
            layers.push(axes[panel]);
            areas.push(0.);
            layers.len() - 1
        });
        labels.push(label);
        areas[label] += area;
    }
    // Fit a plane to the actual faces in each island. A uniformly tilted
    // flat panel then has unit stretch, even between palette directions.
    // Retain the original bounded frame if recentering harms an outlier.
    let mut sums = vec![DVec3::ZERO; layers.len()];
    let faces = geo
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .zip(&labels)
        .map(|(&tri, &id)| {
            let [a, b, c] = tri.map(|i| geo.positions[i]);
            (id, (b - a).cross(c - a))
        });
    for (i, n) in faces.clone() {
        sums[i] += n
    }
    for n in &mut sums {
        *n = n.normalize_or_zero()
    }
    for (i, n) in faces {
        if n.dot(sums[i]) < 0.95 * n.length() {
            sums[i] = DVec3::ZERO
        }
    }
    for (layer, n) in layers.iter_mut().zip(sums) {
        if n != DVec3::ZERO {
            *layer = Panel::new(n, (layer.u - layer.u.dot(n) * n).normalize());
        }
    }
    let mut joins = BTreeMap::new();
    for (face, other, i, j) in links {
        let a = labels[face];
        let b = labels[other];
        let x = geo.positions[i];
        let y = geo.positions[j];
        let length = x.distance(y);
        if length > 0. {
            joins
                .entry((a.min(b), a.max(b)))
                .or_insert_with(Join::default)
                .add(x, y, length);
        }
    }
    // Maximum length spanning forest. Disconnected panels sharing the same
    // orientation can now slide independently.
    let mut order = joins.iter().collect::<Vec<_>>();
    order.sort_by(|a, b| b.1.length.total_cmp(&a.1.length));
    let mut groups = Groups::new(layers.len());
    let mut tree = vec![vec![]; layers.len()];
    for (&(i, j), join) in order {
        if groups.join(i, j) {
            tree[i].push((j, join));
            tree[j].push((i, join))
        }
    }
    let mut sorted = (0..layers.len()).collect::<Vec<_>>();
    sorted.sort_by(|&a, &b| areas[b].total_cmp(&areas[a]));
    let mut seen = vec![false; layers.len()];
    for i in sorted {
        if seen[i] {
            continue;
        }
        seen[i] = true;
        let mut pending = vec![i];
        while let Some(from) = pending.pop() {
            for &(to, join) in &tree[from] {
                if seen[to] {
                    continue;
                }
                join.align(layers[from], &mut layers[to], tile_mm);
                seen[to] = true;
                pending.push(to);
            }
        }
    }
    let mut total = 0.;
    let mut squared = 0.;
    for ((i, j), join) in joins {
        for (x, y, length) in join.edges {
            for p in [x, (x + y) * 0.5, y] {
                let delta = (layers[i].map(p) - layers[j].map(p)) / tile_mm;
                squared += (delta - delta.round()).length_squared() * length / 3.;
            }
            total += length;
        }
    }
    Ok(Projection {
        layers,
        labels,
        join_length: total,
        phase_rms: if total > 0. {
            (squared / total).sqrt()
        } else {
            0.
        },
    })
}

impl Projection {
    /// The repeat path orients along shared edges. The atlas path can use the
    /// smallest oriented rectangle instead. Recompute tangents on these axes.
    pub(super) fn align_rectangles(&mut self, geo: &Triangles) {
        let mut groups = vec![Vec::new(); self.layers.len()];
        for (&i, &verts) in self.labels.iter().zip(geo.indices.as_chunks::<3>().0) {
            for src in verts {
                groups[i].push(self.layers[i].map(geo.positions[src]));
            }
        }
        let directions: [DVec2; 18] = std::array::from_fn(|i| {
            let (s, c) = libm::sincos(std::f64::consts::FRAC_PI_2 * i as f64 / 18.);
            DVec2::new(c, s)
        });
        for (panel, points) in self.layers.iter_mut().zip(groups) {
            let mut best = f64::INFINITY;
            let mut dir = DVec2::X;
            for d in directions {
                let mut min = DVec2::splat(f64::INFINITY);
                let mut max = -min;
                for p in &points {
                    let q = DVec2::new(d.dot(*p), d.perp_dot(*p));
                    min = min.min(q);
                    max = max.max(q);
                }
                let size = max - min;
                let score = size.x * size.y + size.length_squared() * 0.01;
                if score < best {
                    best = score;
                    dir = if size.x >= size.y {
                        d
                    } else {
                        DVec2::new(-d.y, d.x)
                    };
                }
            }
            *panel = Panel::new(panel.n, panel.u * dir.x + panel.v * dir.y);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn axes_are_orthonormal_and_projection_error_is_bounded() {
        let layers = palette();
        for k in 0..30000 {
            let y = (k as f64 + 0.5) / 15000. - 1.;
            let r = (1. - y * y).sqrt();
            let (s, c) = (k as f64 * 2.39996323).sin_cos();
            let n = DVec3::new(r * s, y, r * c);
            let best = layers[choose(&layers, n)];
            assert!(best.n.dot(n) > 0.95);
            assert!((best.u.cross(best.v) - best.n).length() < 1e-9);
        }
    }
    #[test]
    fn tangent_sign_accounts_for_reflection() {
        let p = Panel::new(DVec3::Z, DVec3::X);
        assert_eq!(
            p.tangent(DMat4::IDENTITY, DVec3::Z).unwrap(),
            [1., 0., 0., 1.]
        );
        let mat = DMat4::from_scale(DVec3::new(-2., 1., 3.));
        assert_eq!(p.tangent(mat, DVec3::Z).unwrap(), [-1., 0., 0., -1.]);
    }
}
