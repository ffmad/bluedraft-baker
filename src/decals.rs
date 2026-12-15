//! Embedded Sculta anchors and inline oriented boxes. A planar receiving
//! face can be assigned its own upright chart without adding a draw call.
use crate::{
    config::Options,
    geometry::{Part, Scene},
    raster::{Hit, Samples, EMPTY},
    shading::{normal, Color},
};
use anyhow::{ensure, Context, Result};
use glam::{Vec2, Vec3, Vec4};
use image::RgbaImage;
use rayon::prelude::*;
use serde_json::{json, Value as V};
use std::path::{Path, PathBuf};

pub struct Decal {
    name: String,
    file: PathBuf,
    part: Option<String>,
    layer: Option<String>,
    material: Option<String>,
    origin: Vec3,
    n: Vec3,
    right: Vec3,
    up: Vec3,
    size: Vec2,
    depth: f32,
    min_dot: f32,
    foil: bool,
    rough: f32,
    metal: f32,
    scuff: f32,
    density: Option<f64>,
}
impl Decal {
    fn matches(&self, p: &Part) -> bool {
        self.part.as_ref().is_none_or(|v| *v == p.name)
            && self.layer.as_ref().is_none_or(|v| *v == p.layer)
            && self.material.as_ref().is_none_or(|v| *v == p.mat_name)
    }
    pub fn metadata(&self) -> V {
        let mut meta = json!({"name":self.name,"part":self.part,"origin":self.origin.to_array().map(|v|(v as f64*1e6).round()/1e6)});
        if let Some(d) = self.density {
            meta["px_per_mm"] = json!((d * 100.).round() / 100.);
            meta["px_size"] = json!(self
                .size
                .to_array()
                .map(|x| (x as f64 * 1000. * d).round_ties_even() as u64));
        }
        meta
    }
    fn project(&self, p: Vec3) -> Vec2 {
        Vec2::new(p.dot(self.right), -p.dot(self.up)) / self.size
    }
}
pub fn load(scene: &Scene, cfg: &V, dir: &Path) -> Result<Vec<Decal>> {
    let anchors = scene.extras["sculta_decals"].items();
    let specs = cfg["decals"].items();
    let mut jobs = Vec::new();
    let mut consumed = vec![false; specs.len()];
    for a in anchors {
        if let Some((i, s)) = specs
            .iter()
            .enumerate()
            .rev()
            .find(|(_, s)| s["name"] == a["name"])
        {
            jobs.push((s, a, true));
            consumed[i] = true;
        }
    }
    for (i, s) in specs.iter().enumerate() {
        if !consumed[i] && !s["at"].is_null() {
            jobs.push((s, s, false));
        }
    }
    jobs.into_iter()
        .map(|(spec, a, embedded)| {
            let vector = |k: &str| {
                a[k].vec3()
                    .with_context(|| format!("Missing decal {k} in {}", spec["name"]))
            };
            let n = vector("normal")?
                .try_normalize()
                .context("Invalid decal normal")?;
            let v = vector("up")?;
            let up = (v - n * n.dot(v))
                .try_normalize()
                .context("Invalid decal up axis")?;
            let right = if embedded {
                vector("right")?
                    .try_normalize()
                    .context("Invalid decal right axis")?
            } else {
                up.cross(n).normalize()
            };
            let origin = vector(if embedded { "origin" } else { "at" })? - Vec3::Y * scene.y_shift;
            let size = &a["size"];
            let wh = Vec2::new(
                size[0].as_f64().unwrap_or(0.) as f32,
                size[1].as_f64().unwrap_or(0.) as f32,
            );
            ensure!(
                wh.min_element() > 0. && wh.is_finite(),
                "Decal size must be positive"
            );
            let depth = (size[2].as_f64().unwrap_or(0.03) as f32 * 0.5).max(scene.diag * 0.004);
            let target = |k: &str| {
                spec[k]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
            };
            let kind = spec.text("preset", spec.text("kind", "foil_sticker"));
            Ok(Decal {
                name: spec.text("name", "").into(),
                file: dir.join(spec["map"].as_str().context("Missing decal map")?),
                part: if spec.get("target_part").is_none() {
                    a["part"].as_str().map(str::to_owned)
                } else {
                    target("target_part")
                },
                layer: target("target_layer"),
                material: target("target_material"),
                origin,
                n,
                right,
                up,
                size: wh,
                depth,
                min_dot: spec.num("min_ndot", 0.55),
                foil: kind == "foil_sticker",
                rough: spec.num("roughness", 0.36),
                metal: spec.num("metallic", 0.04),
                scuff: spec.num("scuff", if kind == "silkscreen" { 0. } else { 0.10 }),
                density: None,
            })
        })
        .collect()
}

pub fn split(parts: Vec<Part>, jobs: &[Decal], diag: f32, boost: f32) -> Vec<Part> {
    let tol = (diag * 0.003).max(0.00025);
    let mut out = Vec::new();
    let mut count = 0;
    for part in parts {
        let mut groups: Vec<([i32; 4], Vec<&Decal>)> = vec![];
        for job in jobs
            .iter()
            .filter(|j| j.matches(&part) && !part.ecad() && !part.style.is_standalone())
        {
            let k = (job.n * 100.)
                .extend(job.origin.dot(job.n) * 10000.)
                .to_array()
                .map(|x| x.round_ties_even() as i32);
            if let Some(group) = groups.iter_mut().find(|g| g.0 == k) {
                group.1.push(job)
            } else {
                groups.push((k, vec![job]));
            }
        }
        if groups.is_empty() {
            out.push(part);
            continue;
        }
        let m = &part.mesh;
        let mut free = m.faces.clone();
        for (_, plane) in groups {
            let first = plane[0];
            let mut faces = vec![];
            let mut other = vec![];
            let (mut total, mut flat) = (0f64, 0f64);
            for &f in &free {
                let points = m.points(f);
                let face = m.normal(f);
                let dot = face.normalize_or_zero().dot(first.n);
                let inline = dot > 0.96
                    && points
                        .iter()
                        .all(|p| (*p - first.origin).dot(first.n).abs() <= tol);
                if inline {
                    faces.push(f)
                } else {
                    other.push(f)
                }
                if dot <= 0.55 {
                    continue;
                }
                let center = (points[0] + points[1] + points[2]) / 3.;
                for job in &plane {
                    let rel = center - job.origin;
                    if rel.dot(first.n).abs() <= job.depth
                        && job.project(rel).abs().max_element() <= 0.55
                    {
                        let area = face.length() as f64 * 0.5;
                        total += area;
                        if inline {
                            flat += area;
                        }
                    }
                }
            }
            if total <= 1e-9 || flat / total < 0.85 || faces.is_empty() {
                continue;
            }
            free = other;
            let mut chart = part.sub(&faces, boost);
            for v in &mut chart.mesh.verts {
                v.uv = Vec2::new(v.p.dot(first.right), -v.p.dot(first.up));
            }
            let (lo, hi) = chart.mesh.uv_bounds();
            let span = (hi - lo).max_element().max(1e-6);
            for v in &mut chart.mesh.verts {
                v.uv = (v.uv - lo) / span;
            }
            chart.mesh.tangents();
            out.push(chart);
            count += 1;
        }
        if free.len() == m.faces.len() {
            out.push(part)
        } else if !free.is_empty() {
            out.push(part.sub(&free, 1.));
        }
    }
    println!("Extracted {count} planar decal charts");
    out
}

struct PremulImage {
    w: usize,
    h: usize,
    pixels: Vec<Vec4>,
}
impl PremulImage {
    fn from_rgba(img: &RgbaImage) -> Self {
        let (w, h) = img.dimensions();
        let raw = img.as_raw();
        let pixels = raw
            .par_chunks_exact(4)
            .map(|p| {
                let c = Vec4::new(
                    p[0] as f32 / 255.,
                    p[1] as f32 / 255.,
                    p[2] as f32 / 255.,
                    p[3] as f32 / 255.,
                );
                (c.truncate() * c.w).extend(c.w)
            })
            .collect();
        Self {
            w: w as usize,
            h: h as usize,
            pixels,
        }
    }
    #[inline]
    fn sample(&self, uv: Vec2) -> Vec4 {
        let w = self.w;
        let h = self.h;
        let p = uv.clamp(Vec2::ZERO, Vec2::ONE) * Vec2::new((w - 1) as f32, (h - 1) as f32);
        let x = p.x as usize;
        let y = p.y as usize;
        let x1 = (x + 1).min(w - 1);
        let y1 = (y + 1).min(h - 1);
        let tx = p.x - p.x.floor();
        let ty = p.y - p.y.floor();
        let r0 = y * w;
        let r1 = y1 * w;
        let top = self.pixels[r0 + x].lerp(self.pixels[r0 + x1], tx);
        let bot = self.pixels[r1 + x].lerp(self.pixels[r1 + x1], tx);
        top.lerp(bot, ty)
    }
}
fn ssaa(im: &PremulImage, uv: Vec2, dx: Vec2, dy: Vec2) -> Vec4 {
    let mut sum = Vec4::ZERO;
    for y in [-0.375, -0.125, 0.125, 0.375] {
        for x in [-0.375, -0.125, 0.125, 0.375] {
            let p = uv + dx * x + dy * y;
            if p.min_element() >= 0. && p.max_element() <= 1. {
                sum += im.sample(p);
            }
        }
    }
    if sum.w < 0.0001 {
        return Vec4::ZERO;
    }
    (sum.truncate() / sum.w).extend(sum.w / 16.)
}

fn gradient(s: &Samples, h: &Hit, axis: usize) -> Option<Vec3> {
    let pos = h.pixel;
    let step = if axis == 0 { 1 } else { s.width };
    let neighbor = |idx: usize| {
        let k = *s.map.get(idx)?;
        if k == EMPTY {
            return None;
        }
        let ki = k as usize;
        (s.cold[ki].part == h.part).then_some(s.hot[ki].p)
    };
    let lo = if !(pos / step).is_multiple_of(s.width) {
        neighbor(pos - step)
    } else {
        None
    };
    let hi = if pos / step % s.width < s.width - 1 {
        neighbor(pos + step)
    } else {
        None
    };
    match (lo, hi) {
        (Some(a), Some(b)) => Some((b - a) * 0.5),
        (Some(a), None) => Some(h.p - a),
        (None, Some(b)) => Some(b - h.p),
        _ => None,
    }
}
fn median(d: &[Vec3]) -> Vec3 {
    if d.is_empty() {
        return Vec3::ZERO;
    }
    Vec3::from_array(std::array::from_fn(|axis| {
        let mut xs: Vec<_> = d.iter().map(|v| v[axis]).collect();
        let k = xs.len() / 2;
        let (left, m, _) = xs.select_nth_unstable_by(k, f32::total_cmp);
        if d.len().is_multiple_of(2) {
            (*m + left.iter().copied().fold(f32::NEG_INFINITY, f32::max)) * 0.5
        } else {
            *m
        }
    }))
}
fn blend(
    job: &Decal,
    img: &PremulImage,
    h: &Hit,
    color: &mut Color,
    uv: Vec2,
    dx: Vec2,
    dy: Vec2,
) -> bool {
    let c = ssaa(img, uv, dx, dy);
    let mut a = c.w;
    if job.scuff > 0. && color.fine > 0.62 {
        let edge = 1. - ((uv.min_element().min(1. - uv.max_element())) / 0.08).clamp(0., 1.);
        a = (a * (1. - job.scuff * (0.35 + 0.9 * edge) * 0.65)).clamp(0., 1.);
    }
    if a <= 0.01 {
        return false;
    }
    color.base = color.base.lerp(c.truncate(), a);
    color.mask *= 1. - a;
    let bump = Vec2::new(color.normal.x, color.normal.y);
    let slope = if job.foil {
        color.rough += (0.28 + 0.08 * color.fine - color.rough) * a;
        color.metal += (0.14 - color.metal) * a;
        let du = Vec2::X * (1.5 / img.w as f32);
        let dv = Vec2::Y * (1.5 / img.h as f32);
        let grad = |d| img.sample(uv - d).w - img.sample(uv + d).w;
        let lip = h.project((grad(du) * job.right - grad(dv) * job.up) * 0.55);
        let crinkle = (Vec2::new(color.med, color.fine) - Vec2::splat(0.5)) * (0.06 * a);
        (bump * (1. - 0.75 * a) + lip + crinkle).clamp(Vec2::splat(-0.75), Vec2::splat(0.75))
    } else {
        color.rough += (job.rough - color.rough) * a;
        color.metal += (job.metal - color.metal) * a;
        bump * (1. - 0.78 * a)
    };
    color.normal = normal(slope, 0.1);
    true
}
pub fn apply(
    jobs: &mut [Decal],
    scene: &Scene,
    ids: &[usize],
    s: &Samples,
    colors: &mut [Color],
    atlas: &str,
) -> Result<()> {
    // Identify matching decals for this atlas and decode + premultiply their images in parallel.
    let active_jobs: Vec<(usize, Vec<bool>)> = jobs
        .iter()
        .enumerate()
        .filter_map(|(ji, job)| {
            let mut allowed = vec![false; scene.parts.len()];
            for &id in ids {
                allowed[id] = job.matches(&scene.parts[id]);
            }
            allowed.contains(&true).then_some((ji, allowed))
        })
        .collect();
    if active_jobs.is_empty() {
        return Ok(());
    }
    let loaded: Vec<Result<PremulImage>> = active_jobs
        .par_iter()
        .map(|(ji, _)| {
            let img = image::open(&jobs[*ji].file)
                .with_context(|| format!("Loading decal {:?}", jobs[*ji].file))?
                .into_rgba8();
            Ok(PremulImage::from_rgba(&img))
        })
        .collect();
    let mut images = Vec::with_capacity(loaded.len());
    for res in loaded {
        images.push(res?);
    }

    for ((ji, allowed), img) in active_jobs.into_iter().zip(images) {
        let job = &mut jobs[ji];
        // Parallel candidate discovery preserves ascending texel index order (`collect` on IndexedParallelIterator).
        let candidates: Vec<(usize, Vec2)> = (0..s.len())
            .into_par_iter()
            .filter_map(|i| {
                if !allowed[s.cold[i].part] {
                    return None;
                }
                let h_ao = s.hot[i];
                let v = h_ao.p - job.origin;
                if h_ao.n.dot(job.n) <= job.min_dot || v.dot(job.n).abs() > job.depth {
                    return None;
                }
                let d = job.project(v);
                (d.abs().max_element() <= 0.52).then(|| (i, d + Vec2::splat(0.5)))
            })
            .collect();
        if candidates.is_empty() {
            continue;
        }
        let mut fallback = [Vec3::ZERO; 2];
        let mut step = 0.;
        for (axis, missing) in fallback.iter_mut().enumerate() {
            let good: Vec<Vec3> = candidates
                .par_iter()
                .filter_map(|&(i, _)| {
                    let h = s.hit(i);
                    gradient(s, &h, axis)
                })
                .collect();
            if good.len() < candidates.len() {
                *missing = median(&good);
            }
            step += if good.is_empty() {
                0.00005
            } else {
                const CHUNK: usize = 8192;
                let partial: Vec<f64> = good
                    .par_chunks(CHUNK)
                    .map(|ch| ch.iter().map(|v| v.length() as f64).sum::<f64>())
                    .collect();
                partial.into_iter().sum::<f64>() * 0.5 / good.len() as f64
            };
        }
        if step > 1e-7 {
            job.density = Some(0.001 / step);
        }
        // Safe chunk-parallel blending: `candidates` is strictly sorted by texel index `i`.
        const COLOR_CHUNK: usize = 16384;
        let job_ref: &Decal = &*job;
        let active: usize = colors
            .par_chunks_mut(COLOR_CHUNK)
            .enumerate()
            .map(|(ci, chunk)| {
                let lo = ci * COLOR_CHUNK;
                let hi = lo + chunk.len();
                let mut pos = candidates.partition_point(|&(i, _)| i < lo);
                let mut local = 0usize;
                while pos < candidates.len() && candidates[pos].0 < hi {
                    let (i, uv) = candidates[pos];
                    let h = s.hit(i);
                    let d = |axis| {
                        job_ref.project(gradient(s, &h, axis).unwrap_or(fallback[axis]))
                    };
                    if blend(job_ref, &img, &h, &mut chunk[i - lo], uv, d(0), d(1)) {
                        local += 1;
                    }
                    pos += 1;
                }
                local
            })
            .sum();
        println!(
            "  [{atlas}] {}: {active} texels at {:.2} px/mm",
            job.name,
            job.density.unwrap_or(0.)
        );
    }
    Ok(())
}
