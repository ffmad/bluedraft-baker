//! World-space geometry, UV coverage and Fibonacci shadow-map occlusion.
//! Raster order is stable at shared edges. Each shadow direction owns a depth
//! buffer and each texel accumulates directions in the same order on every CPU.
//! Hot AO sample data (`AoSample`, 32 bytes) is separated from cold shading fields
//! (`ColdHit`) and shadow views are packed 4-wide into SoA `Vec4`s for SIMD dot products.
use crate::{
    config::Options,
    geometry::{bounds, Face, Part, Scene, Vertex},
    metal_ao::{AoBuffer, MetalShadows, MetalView},
};
use anyhow::{ensure, Result};
use glam::{Vec2, Vec3, Vec4};
use rayon::prelude::*;
use serde_json::Value as V;
use std::collections::HashMap;

/// Hot 32-byte AO sample (2 per 64-byte cache line) streamed exclusively by `Shadows::shade`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct AoSample {
    pub p: Vec3,
    pub ao: f32,
    pub n: Vec3,
    pub grime: f32,
}

const _: () = assert!(std::mem::size_of::<AoSample>() == 32);

/// Cold shading/decal fields kept separate from the AO pass to avoid cache-line waste.
#[derive(Clone, Copy)]
pub struct ColdHit {
    pub t: Vec4,
    pub wear: f32,
    pub part: usize,
    pub pixel: usize,
}

/// Combined view of one occupied texel for shading and decal passes.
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
    pub hot: AoBuffer,
    pub cold: Vec<ColdHit>,
    pub map: Vec<u32>,
    pub width: usize,
}
impl Samples {
    #[inline]
    pub fn len(&self) -> usize {
        self.hot.len()
    }
    #[inline]
    pub fn hit(&self, i: usize) -> Hit {
        let h = self.hot[i];
        let c = self.cold[i];
        Hit {
            p: h.p,
            n: h.n,
            t: c.t,
            wear: c.wear,
            part: c.part,
            pixel: c.pixel,
            ao: h.ao,
            grime: h.grime,
        }
    }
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

fn triangle_band(
    [a, b, c]: [Vec2; 3],
    n: usize,
    y_lo: usize,
    y_hi: usize,
    depth: bool,
    mut emit: impl FnMut(usize, Vec3),
) {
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
    let sy = (min.y as usize).max(y_lo);
    let ey = (max.y as usize).min(limit).min(y_hi);
    if sy > ey {
        return;
    }
    let tolerance = if depth { -0.01 } else { -0.0001 };
    let start = dx * (min.x as f32 + 0.5 - c.x);
    let ex = (max.x as usize).min(limit);
    for y in sy..=ey {
        let mut w = start + dy * (y as f32 + 0.5 - c.y);
        for x in min.x as usize..=ex {
            let bary = w.extend(1. - w.x - w.y);
            if bary.min_element() >= tolerance {
                emit(y * n + x, bary);
            }
            w += dx;
        }
    }
}

fn triangle([a, b, c]: [Vec2; 3], n: usize, depth: bool, emit: impl FnMut(usize, Vec3)) {
    triangle_band([a, b, c], n, 0, n - 1, depth, emit);
}
fn sample([a, b, c]: [Vertex; 3], w: Vec3, part: usize, pixel: usize, wear: f32) -> (AoSample, ColdHit) {
    let p = a.p * w.x + b.p * w.y + c.p * w.z;
    let n = (a.n * w.x + b.n * w.y + c.n * w.z)
        .try_normalize()
        .unwrap_or(a.n);
    let t = (a.t * w.x + b.t * w.y + c.t * w.z).truncate();
    let t = (t - n * n.dot(t))
        .try_normalize()
        .unwrap_or(a.t.truncate())
        .extend(a.t.w);
    (
        AoSample {
            p,
            ao: 1.,
            n,
            grime: 0.,
        },
        ColdHit {
            t,
            wear,
            part,
            pixel,
        },
    )
}
/// Cached per-scene shadow maps (index 0 = exterior occluders, index 1 = interior occluders)
/// reused across multiple atlases in the same bake without rebuilding 48 shadow maps per atlas.
#[derive(Default)]
pub struct ShadowCache {
    sets: [Option<ShadowSet>; 2],
}

enum ShadowSet {
    Metal(MetalShadows),
    Cpu(Shadows),
}

fn fibonacci_views(count: usize) -> Vec<MetalView> {
    (0..count)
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
            MetalView {
                axis: axis.to_array(),
                _pad0: 0.0,
                u: u.to_array(),
                _pad1: 0.0,
                v: v.to_array(),
                _pad2: 0.0,
            }
        })
        .collect()
}

fn build_shadow_set<'a>(
    parts: impl Iterator<Item = &'a Part>,
    n: usize,
    count: usize,
) -> ShadowSet {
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

    if crate::metal_ao::gpu_enabled() && points.len() <= u32::MAX as usize {
        let views = fibonacci_views(count);
        let mut indices = Vec::with_capacity(faces.len() * 3);
        for f in &faces {
            indices.push(f[0] as u32);
            indices.push(f[1] as u32);
            indices.push(f[2] as u32);
        }
        if let Some(ms) = MetalShadows::build(&points, &indices, &views, center, radius, n, scale) {
            return ShadowSet::Metal(ms);
        }
    }
    ShadowSet::Cpu(Shadows::build_from_centered(
        points, faces, center, radius, n, scale, count,
    ))
}

pub fn rasterize(
    scene: &Scene,
    ids: &[usize],
    n: usize,
    cfg: &V,
    cache: &mut ShadowCache,
) -> Result<Samples> {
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
    let mut scores = convexity(&scene.parts, ids).into_iter();
    let inv = cfg.num("wear_band", scene.diag * 0.014).max(1e-6).recip();
    // Row-strip tiled UV rasterization: triangles are binned into horizontal strips in exact
    // deterministic order (last triangle wins at shared edges) and rasterized in parallel with
    // zero atomics directly into the final `hot` (Unified Memory Metal buffer) and `cold` arrays.
    let mut triangles = Vec::new();
    const STRIP: usize = 64;
    let num_strips = n.div_ceil(STRIP);
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); num_strips];
    for &part in ids {
        let m = &scene.parts[part].mesh;
        for &f in &m.faces {
            let [a, b, c] = m.points(f);
            let h = Vec3::splat((b - a).cross(c - a).length())
                / Vec3::new(c.distance(b), a.distance(c), b.distance(a)).max(Vec3::splat(1e-9));
            let uv = f.map(|i| m.verts[i].uv * n as f32);
            let min_y = uv[0].y.min(uv[1].y).min(uv[2].y).floor().max(0.0) as usize;
            let max_y = (uv[0].y.max(uv[1].y).max(uv[2].y).ceil().max(0.0) as usize).min(n - 1);
            let ti = triangles.len();
            triangles.push((part, f, h, scores.next().unwrap(), uv));
            if min_y <= max_y {
                for strip in (min_y / STRIP)..=(max_y / STRIP) {
                    bins[strip].push(ti);
                }
            }
        }
    }
    let mut map = vec![EMPTY; n * n];
    // Pass 1: mark covered pixels per strip in parallel and count occupied pixels per strip.
    let strip_counts: Vec<u32> = map
        .par_chunks_mut(STRIP * n)
        .enumerate()
        .map(|(strip, slice)| {
            let y0 = strip * STRIP;
            let y1 = (y0 + slice.len() / n).saturating_sub(1);
            let base = y0 * n;
            for &ti in &bins[strip] {
                let (_, _, _, _, uv) = triangles[ti];
                triangle_band(uv, n, y0, y1, false, |p, _| slice[p - base] = 0);
            }
            let mut local = 0u32;
            for cell in slice.iter_mut() {
                if *cell != EMPTY {
                    *cell = local;
                    local += 1;
                }
            }
            local
        })
        .collect();
    let mut strip_offsets = Vec::with_capacity(num_strips);
    let mut count = 0u32;
    for &c in &strip_counts {
        strip_offsets.push(count);
        count += c;
    }
    ensure!(
        count > 0,
        "Atlas has no covered pixels. Check the input UVs and resolution."
    );
    // Kick off asynchronous GPU shadow-map rasterization right after Pass 1: by now
    // `metal_ao::warmup_async()` has already finished behind GLB load + convexity + Pass 1,
    // and the GPU renders all 48 shadow maps in parallel while CPU runs Pass 2.
    if crate::metal_ao::gpu_enabled() {
        for inside in [false, true] {
            if !ids.iter().any(|&i| interior[i] == inside) {
                continue;
            }
            let slot = usize::from(inside);
            cache.sets[slot].get_or_insert_with(|| {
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
                build_shadow_set(occluders, cfg.usize("ao_sm_res", 280), count)
            });
        }
    }
    // Pass 2: allocate final `hot` (zero-copy Metal shared buffer when GPU enabled) and `cold`
    // once, split into disjoint per-strip mutable slices, and write directly in parallel.
    let mut hot = AoBuffer::new(count as usize);
    let mut cold = vec![
        ColdHit {
            t: Vec4::X,
            wear: 0.,
            part: 0,
            pixel: 0,
        };
        count as usize
    ];
    {
        let mut hot_rem: &mut [AoSample] = &mut hot;
        let mut cold_rem: &mut [ColdHit] = &mut cold;
        let mut strip_slices: Vec<(&mut [AoSample], &mut [ColdHit])> =
            Vec::with_capacity(num_strips);
        for &c in &strip_counts {
            let (hs, hr) = hot_rem.split_at_mut(c as usize);
            let (cs, cr) = cold_rem.split_at_mut(c as usize);
            hot_rem = hr;
            cold_rem = cr;
            strip_slices.push((hs, cs));
        }
        map.par_chunks_mut(STRIP * n)
            .zip(strip_slices.into_par_iter())
            .enumerate()
            .for_each(|(strip, (slice, (l_hot, l_cold)))| {
                let cnt = l_hot.len();
                if cnt == 0 {
                    return;
                }
                let off = strip_offsets[strip];
                if off != 0 {
                    for cell in slice.iter_mut() {
                        if *cell != EMPTY {
                            *cell += off;
                        }
                    }
                }
                let y0 = strip * STRIP;
                let y1 = (y0 + slice.len() / n).saturating_sub(1);
                let base = y0 * n;
                for &ti in &bins[strip] {
                    let (part, f, h, ec, uv) = triangles[ti];
                    let vs = f.map(|i| scene.parts[part].mesh.verts[i]);
                    triangle_band(uv, n, y0, y1, false, |p, w| {
                        let t = (Vec3::ONE - w.max(Vec3::ZERO) * h * inv)
                            .clamp(Vec3::ZERO, Vec3::ONE);
                        let wear = (ec * t * t * (Vec3::splat(3.) - 2. * t)).max_element();
                        let lidx = (slice[p - base] - off) as usize;
                        let (ao_s, cold_s) = sample(vs, w, part, p, wear);
                        l_hot[lidx] = ao_s;
                        l_cold[lidx] = cold_s;
                    });
                }
            });
    }
    for inside in [false, true] {
        let any_this = ids.iter().any(|&i| interior[i] == inside);
        if !any_this {
            continue;
        }
        let all_this = ids.iter().all(|&i| interior[i] == inside);
        let slot = usize::from(inside);
        let shadow_set = cache.sets[slot].get_or_insert_with(|| {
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
            build_shadow_set(occluders, cfg.usize("ao_sm_res", 280), count)
        });

        let shaded_gpu = match shadow_set {
            ShadowSet::Metal(ms) => {
                if all_this {
                    ms.shade_buf(&mut hot, None, !inside)
                } else {
                    let active: Vec<u32> = (0..cold.len())
                        .into_par_iter()
                        .filter_map(|i| (interior[cold[i].part] == inside).then_some(i as u32))
                        .collect();
                    ms.shade_buf(&mut hot, Some(&active), !inside)
                }
            }
            ShadowSet::Cpu(_) => false,
        };

        if !shaded_gpu {
            let cpu_ref = match shadow_set {
                ShadowSet::Cpu(s) => s,
                ShadowSet::Metal(_) => {
                    // Runtime GPU fallback: rebuild CPU shadow set transparently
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
                    *shadow_set = ShadowSet::Cpu(Shadows::build(
                        occluders,
                        cfg.usize("ao_sm_res", 280),
                        count,
                    ));
                    match shadow_set {
                        ShadowSet::Cpu(s) => s,
                        ShadowSet::Metal(_) => unreachable!(),
                    }
                }
            };
            const AO_TILE: usize = 512;
            if all_this {
                // Stream strictly over packed 32-byte AoSample tiles without touching `cold`.
                hot.par_chunks_mut(AO_TILE)
                    .for_each(|tile| cpu_ref.shade_tile(tile, !inside));
            } else {
                hot.par_chunks_mut(AO_TILE)
                    .zip(cold.par_chunks(AO_TILE))
                    .for_each(|(h_tile, c_tile)| {
                        cpu_ref.shade_filtered_tile(h_tile, c_tile, &interior, inside, !inside);
                    });
            }
        }
    }
    Ok(Samples {
        hot,
        cold,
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
        Self::build_from_centered(points, faces, center, radius, n, scale, count)
    }

    fn build_from_centered(
        points: Vec<Vec3>,
        faces: Vec<Face>,
        center: Vec3,
        radius: f32,
        n: usize,
        scale: f32,
        count: usize,
    ) -> Self {
        let half = n as f32 * 0.5;
        let views: Vec<View> = (0..count)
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

    /// Shade a tile of up to 512 contiguous texels using a view-outer, 4-texel SIMD-inner loop.
    /// Adjacent UV texels share normals (~50% coherent 4-texel back-face skipping) and hit
    /// localized shadow-map cache lines while preserving exact per-texel view accumulation order.
    fn shade_tile(&self, tile: &mut [AoSample], ground: bool) {
        const MAX_TILE: usize = 512;
        debug_assert!(tile.len() <= MAX_TILE);
        let len = tile.len();
        if len == 0 {
            return;
        }
        let b = (self.radius * 0.010).max(0.0022);
        let mut px = [0f32; MAX_TILE];
        let mut py = [0f32; MAX_TILE];
        let mut pz = [0f32; MAX_TILE];
        let mut nx = [0f32; MAX_TILE];
        let mut ny = [0f32; MAX_TILE];
        let mut nz = [0f32; MAX_TILE];
        let mut hy = [0f32; MAX_TILE];
        for (i, h) in tile.iter().enumerate() {
            let p = h.p - self.center + h.n * b;
            px[i] = p.x;
            py[i] = p.y;
            pz[i] = p.z;
            nx[i] = h.n.x;
            ny[i] = h.n.y;
            nz[i] = h.n.z;
            hy[i] = h.p.y;
        }
        let mut total = [0f32; MAX_TILE];
        let mut vis = [0f32; MAX_TILE];
        let mut dirt = [0f32; MAX_TILE];
        self.accumulate_soa(
            len, ground, &px, &py, &pz, &nx, &ny, &nz, &hy, &mut total, &mut vis, &mut dirt,
        );
        for (i, h) in tile.iter_mut().enumerate() {
            let tot = total[i].max(1e-4);
            h.ao = (0.20 + 0.82 * (vis[i] / tot).clamp(0., 1.).powf(0.72)).min(1.);
            h.grime = (dirt[i] / tot * 1.65).min(1.);
        }
    }

    fn shade_filtered_tile(
        &self,
        h_tile: &mut [AoSample],
        c_tile: &[ColdHit],
        interior: &[bool],
        want_inside: bool,
        ground: bool,
    ) {
        const MAX_TILE: usize = 512;
        debug_assert!(h_tile.len() <= MAX_TILE);
        let b = (self.radius * 0.010).max(0.0022);
        let mut active_idx = [0u16; MAX_TILE];
        let mut px = [0f32; MAX_TILE];
        let mut py = [0f32; MAX_TILE];
        let mut pz = [0f32; MAX_TILE];
        let mut nx = [0f32; MAX_TILE];
        let mut ny = [0f32; MAX_TILE];
        let mut nz = [0f32; MAX_TILE];
        let mut hy = [0f32; MAX_TILE];
        let mut len = 0usize;
        for (i, (h, c)) in h_tile.iter().zip(c_tile).enumerate() {
            if interior[c.part] != want_inside {
                continue;
            }
            let p = h.p - self.center + h.n * b;
            active_idx[len] = i as u16;
            px[len] = p.x;
            py[len] = p.y;
            pz[len] = p.z;
            nx[len] = h.n.x;
            ny[len] = h.n.y;
            nz[len] = h.n.z;
            hy[len] = h.p.y;
            len += 1;
        }
        if len == 0 {
            return;
        }
        let mut total = [0f32; MAX_TILE];
        let mut vis = [0f32; MAX_TILE];
        let mut dirt = [0f32; MAX_TILE];
        self.accumulate_soa(
            len, ground, &px, &py, &pz, &nx, &ny, &nz, &hy, &mut total, &mut vis, &mut dirt,
        );
        for k in 0..len {
            let h = &mut h_tile[active_idx[k] as usize];
            let tot = total[k].max(1e-4);
            h.ao = (0.20 + 0.82 * (vis[k] / tot).clamp(0., 1.).powf(0.72)).min(1.);
            h.grime = (dirt[k] / tot * 1.65).min(1.);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_soa(
        &self,
        len: usize,
        ground: bool,
        px: &[f32],
        py: &[f32],
        pz: &[f32],
        nx: &[f32],
        ny: &[f32],
        nz: &[f32],
        hy: &[f32],
        total: &mut [f32],
        vis: &mut [f32],
        dirt: &mut [f32],
    ) {
        let b = (self.radius * 0.010).max(0.0022);
        let bias = (self.radius * 0.012).max(0.0028);
        let bias_dirt = bias * 0.85;
        let close = (self.radius * 0.075).max(0.024);
        let ground_cutoff = self.radius * 0.35;
        let scale = self.scale;
        let half = self.n as f32 * 0.5;
        let scale4 = Vec4::splat(scale);
        let half4 = Vec4::splat(half);
        let max_idx = self.n - 1;
        let n = self.n;

        for v in &self.views {
            let ax = Vec4::splat(v.axis.x);
            let ay = Vec4::splat(v.axis.y);
            let az = Vec4::splat(v.axis.z);
            let ux = Vec4::splat(v.u.x);
            let uy = Vec4::splat(v.u.y);
            let uz = Vec4::splat(v.u.z);
            let vx = Vec4::splat(v.v.x);
            let vy = Vec4::splat(v.v.y);
            let vz = Vec4::splat(v.v.z);
            let check_ground = ground && v.axis.y < -0.05;
            let zmap = v.z.as_slice();

            let mut i = 0usize;
            while i + 4 <= len {
                let w4 = Vec4::from_slice(&nx[i..i + 4]) * ax
                    + Vec4::from_slice(&ny[i..i + 4]) * ay
                    + Vec4::from_slice(&nz[i..i + 4]) * az;
                if w4.max_element() <= 0.08 {
                    i += 4;
                    continue;
                }
                let px4 = Vec4::from_slice(&px[i..i + 4]);
                let py4 = Vec4::from_slice(&py[i..i + 4]);
                let pz4 = Vec4::from_slice(&pz[i..i + 4]);
                let u4 = (px4 * ux + py4 * uy + pz4 * uz) * scale4 + half4;
                let v4 = (px4 * vx + py4 * vy + pz4 * vz) * scale4 + half4;
                let d4 = px4 * ax + py4 * ay + pz4 * az;
                let ws = w4.to_array();
                let us = u4.to_array();
                let vs = v4.to_array();
                let ds = d4.to_array();
                for lane in 0..4 {
                    let w = ws[lane];
                    if w <= 0.08 {
                        continue;
                    }
                    let idx = i + lane;
                    let iu = (us[lane] as usize).min(max_idx);
                    let iv = (vs[lane] as usize).min(max_idx);
                    let mut dz = zmap[iv * n + iu] - ds[lane];
                    let mut occ = dz > bias;
                    if check_ground {
                        let d = -hy[idx] / v.axis.y;
                        if d > b {
                            occ |= d < ground_cutoff;
                            if d < close && (dz <= 0. || d < dz) {
                                dz = d;
                            }
                        }
                    }
                    total[idx] += w;
                    if !occ {
                        vis[idx] += w;
                    }
                    if dz > bias_dirt && dz < close {
                        dirt[idx] += w;
                    }
                }
                i += 4;
            }
            while i < len {
                let w = nx[i] * v.axis.x + ny[i] * v.axis.y + nz[i] * v.axis.z;
                if w > 0.08 {
                    let u = (px[i] * v.u.x + py[i] * v.u.y + pz[i] * v.u.z) * scale + half;
                    let vv = (px[i] * v.v.x + py[i] * v.v.y + pz[i] * v.v.z) * scale + half;
                    let d_ax = px[i] * v.axis.x + py[i] * v.axis.y + pz[i] * v.axis.z;
                    let iu = (u as usize).min(max_idx);
                    let iv = (vv as usize).min(max_idx);
                    let mut dz = zmap[iv * n + iu] - d_ax;
                    let mut occ = dz > bias;
                    if check_ground {
                        let d = -hy[i] / v.axis.y;
                        if d > b {
                            occ |= d < ground_cutoff;
                            if d < close && (dz <= 0. || d < dz) {
                                dz = d;
                            }
                        }
                    }
                    total[i] += w;
                    if !occ {
                        vis[i] += w;
                    }
                    if dz > bias_dirt && dz < close {
                        dirt[i] += w;
                    }
                }
                i += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad_mesh(origin: Vec3, du: Vec3, dv: Vec3) -> (Vec<Vec3>, Vec<Face>) {
        let pts = vec![origin, origin + du, origin + du + dv, origin + dv];
        let faces = vec![[0, 1, 2], [0, 2, 3]];
        (pts, faces)
    }

    #[test]
    fn metal_ao_matches_cpu_shadows_unfiltered_and_filtered() {
        // Two parallel slabs: lower deck at y=0.05 occluded by an upper canopy at y=0.35.
        let (mut points, mut faces) =
            quad_mesh(Vec3::new(-0.5, 0.05, -0.5), Vec3::X, Vec3::Z);
        let (top_p, top_f) = quad_mesh(Vec3::new(-0.25, 0.35, -0.25), Vec3::X * 0.5, Vec3::Z * 0.5);
        let base = points.len();
        points.extend(top_p);
        faces.extend(top_f.into_iter().map(|f| f.map(|i| i + base)));

        let (lo, hi) = bounds(points.iter().copied());
        let center = (lo + hi) * 0.5;
        points.iter_mut().for_each(|p| *p -= center);
        let radius = (points.iter().map(|p| p.length()).fold(0., f32::max) * 1.04).max(0.001);
        let n = 160usize;
        let scale = (n - 4) as f32 / (2. * radius);
        let count = 32usize;

        let cpu = Shadows::build_from_centered(
            points.clone(),
            faces.clone(),
            center,
            radius,
            n,
            scale,
            count,
        );

        let mut base_samples = Vec::new();
        for iz in 0..12 {
            for ix in 0..12 {
                let x = -0.45 + (ix as f32 / 11.0) * 0.90;
                let z = -0.45 + (iz as f32 / 11.0) * 0.90;
                base_samples.push(AoSample {
                    p: Vec3::new(x, 0.05, z),
                    ao: 1.0,
                    n: Vec3::Y,
                    grime: 0.0,
                });
            }
        }
        // Add downward-facing canopy underside samples to exercise ground-plane occlusion too.
        for ix in 0..6 {
            let x = -0.2 + (ix as f32 / 5.0) * 0.4;
            base_samples.push(AoSample {
                p: Vec3::new(x, 0.34, 0.0),
                ao: 1.0,
                n: -Vec3::Y,
                grime: 0.0,
            });
        }

        for ground in [false, true] {
            let mut cpu_out = base_samples.clone();
            cpu.shade_tile(&mut cpu_out, ground);
            let min_ao = cpu_out.iter().map(|s| s.ao).fold(1.0f32, f32::min);
            let max_ao = cpu_out.iter().map(|s| s.ao).fold(0.0f32, f32::max);
            assert!(
                min_ao < 0.85 && max_ao > 0.92,
                "expected real occlusion contrast (min={min_ao}, max={max_ao})"
            );

            if !crate::metal_ao::gpu_enabled() {
                continue;
            }
            let views = fibonacci_views(count);
            let indices: Vec<u32> = faces
                .iter()
                .flat_map(|f| [f[0] as u32, f[1] as u32, f[2] as u32])
                .collect();
            let ms = MetalShadows::build(&points, &indices, &views, center, radius, n, scale)
                .expect("MetalShadows::build should succeed when gpu_enabled");

            // 1. Unfiltered zero-copy AoBuffer parity check.
            let mut gpu_buf = AoBuffer::new(base_samples.len());
            gpu_buf.copy_from_slice(&base_samples);
            assert!(ms.shade_buf(&mut gpu_buf, None, ground));

            let mean_ao: f32 = cpu_out
                .iter()
                .zip(gpu_buf.iter())
                .map(|(c, g)| (c.ao - g.ao).abs())
                .sum::<f32>()
                / cpu_out.len() as f32;
            let mean_grime: f32 = cpu_out
                .iter()
                .zip(gpu_buf.iter())
                .map(|(c, g)| (c.grime - g.grime).abs())
                .sum::<f32>()
                / cpu_out.len() as f32;
            assert!(
                mean_ao < 0.015 && mean_grime < 0.015,
                "Metal vs CPU AO drift too high (ground={ground}): mean_ao={mean_ao:.5}, mean_grime={mean_grime:.5}"
            );

            // 2. Filtered active_indices check: untouched indices must preserve sentinel values.
            let active: Vec<u32> = (0..base_samples.len() as u32)
                .filter(|i| i % 2 == 0)
                .collect();
            let mut filt_buf = AoBuffer::new(base_samples.len());
            for (i, dst) in filt_buf.iter_mut().enumerate() {
                *dst = base_samples[i];
                if i % 2 != 0 {
                    dst.ao = 0.777;
                    dst.grime = 0.333;
                }
            }
            assert!(ms.shade_buf(&mut filt_buf, Some(&active), ground));
            for (i, s) in filt_buf.iter().enumerate() {
                if i % 2 == 0 {
                    assert!(
                        (s.ao - gpu_buf[i].ao).abs() < 1e-6
                            && (s.grime - gpu_buf[i].grime).abs() < 1e-6,
                        "filtered active index {i} diverged from unfiltered Metal shade"
                    );
                } else {
                    assert_eq!(s.ao, 0.777, "inactive index {i} ao was clobbered");
                    assert_eq!(s.grime, 0.333, "inactive index {i} grime was clobbered");
                }
            }
        }
    }
}
