use crate::{
    assets::{luminance, Library, Plate},
    config::Options,
    geometry::Scene,
    raster::{Hit, Samples},
};
use anyhow::{ensure, Context, Result};
use glam::{Vec2, Vec3};
use rayon::prelude::*;
use serde_json::{json, Value as V};

#[derive(Clone, PartialEq, Debug)]
pub struct Style {
    pub color: Vec3,
    pub has_base_override: bool,
    pub alpha: f32,
    pub alpha_mode: Option<String>,
    pub alpha_cutoff: Option<f32>,
    pub double_sided: Option<bool>,
    pub metal: f32,
    pub rough: f32,
    pub team: bool,
    pub emissive: Option<Vec3>,
    pub emissive_strength: Option<f32>,
    pub ior: Option<f32>,
    pub specular: Option<f32>,
    pub transmission: Option<f32>,
    pub thickness: Option<f32>,
    pub attenuation_distance: Option<f32>,
    pub attenuation_color: Option<Vec3>,
    pub clearcoat: Option<f32>,
    pub clearcoat_roughness: Option<f32>,
    pub direct_material: bool,
    pub base_color_map: Option<String>,
    pub orm_map: Option<String>,
    pub normal_map: Option<String>,
    pub emissive_map: Option<String>,
    pub uv_projection: V,
    pub wrap_s: Option<String>,
    pub wrap_t: Option<String>,
    pub weight: f64,
    pub grain: String,
    amp: f32,
    wear: f32,
    grime: f32,
    dust: f32,
    mottle: f32,
    center: Option<Vec3>,
    axis: String,
    range: Option<Vec2>,
    pub(crate) plate: V,
}
impl Style {
    pub fn is_standalone(&self) -> bool {
        self.direct_material
            || self.base_color_map.is_some()
            || self.orm_map.is_some()
            || self.normal_map.is_some()
            || self.emissive_map.is_some()
            || self.alpha < 0.999
            || self.alpha_mode.as_deref() == Some("BLEND")
            || self.transmission.is_some_and(|t| t > 0.0)
    }
}
fn srgb(c: Vec3) -> Vec3 {
    Vec3::from_array(c.clamp(Vec3::ZERO, Vec3::ONE).to_array().map(|x| {
        if x <= 0.0031308 {
            12.92 * x
        } else {
            1.055 * x.powf(1. / 2.4) - 0.055
        }
    }))
}
impl Style {
    pub fn resolve(name: &str, mat: &str, raw: &V, cfg: &V) -> Result<Self> {
        let styles = &cfg["styles"];
        let mut s = json!({});
        for key in [mat, name] {
            s.merge(&styles[key]);
        }
        if let Some(map) = cfg["part_styles"].as_object() {
            for (pat, v) in map {
                if glob::Pattern::new(pat)?.matches(name) {
                    if let Some(target) = v.as_str() {
                        ensure!(
                            styles[target].is_object(),
                            "Unknown style {target:?} for {name}"
                        );
                        s.merge(&styles[target]);
                    } else {
                        s.merge(v)
                    }
                }
            }
        }
        let pbr = &raw["pbrMetallicRoughness"];
        let clean = cfg["preset"] == "industrial_clean";
        let mut col = srgb(pbr["baseColorFactor"].vec3().unwrap_or(Vec3::splat(0.55)));
        let mut met = pbr.num("metallicFactor", 0.25);
        if cfg.num("env_calibration", 0.30) <= 0.45
            && !s.flag("raw_metallic", false)
            && s["metallic"].is_null()
            && met > 0.72
        {
            met = 0.5 + (met - 0.50) * 0.48;
            col = (col * 1.15 + Vec3::splat(0.04)).min(Vec3::splat(0.92));
        }
        let emissive = if s.get("emissive").is_some() {
            s["emissive"].vec3()
        } else {
            raw["emissiveFactor"]
                .vec3()
                .filter(|v| v.max_element() > 0.01)
                .map(srgb)
        };
        let weight = s["texel_weight"].as_f64().unwrap_or(1.);
        ensure!(
            weight.is_finite() && weight > 0.,
            "Invalid texel weight on {name}"
        );
        let opt_f32 = |k: &str| s[k].as_f64().map(|v| v as f32);
        let opt_str = |k: &str| s[k].as_str().filter(|v| !v.is_empty()).map(str::to_owned);
        let raw_alpha = pbr["baseColorFactor"]
            .as_array()
            .and_then(|a| a.get(3))
            .and_then(V::as_f64)
            .map(|v| v as f32)
            .unwrap_or(1.0);
        let alpha = opt_f32("alpha")
            .or_else(|| opt_f32("opacity"))
            .unwrap_or(raw_alpha);
        ensure!(
            alpha.is_finite() && (0.0..=1.0).contains(&alpha),
            "Invalid alpha on {name}"
        );
        let alpha_mode = opt_str("alpha_mode").or_else(|| {
            raw["alphaMode"]
                .as_str()
                .filter(|m| *m != "OPAQUE")
                .map(str::to_owned)
        });
        if let Some(m) = &alpha_mode {
            ensure!(
                matches!(m.as_str(), "OPAQUE" | "MASK" | "BLEND"),
                "Unsupported alpha_mode {m:?} on {name}"
            );
        }
        let ior = opt_f32("ior");
        if let Some(v) = ior {
            ensure!(v.is_finite() && v >= 1.0, "Invalid ior on {name}");
        }
        let emissive_strength = opt_f32("emissive_strength");
        if let Some(v) = emissive_strength {
            ensure!(
                v.is_finite() && v >= 0.0,
                "Invalid emissive_strength on {name}"
            );
        }
        let has_base_override = s["base_srgb"].vec3().is_some();
        Ok(Self {
            color: s["base_srgb"].vec3().unwrap_or(col),
            has_base_override,
            alpha,
            alpha_mode,
            alpha_cutoff: opt_f32("alpha_cutoff"),
            double_sided: s["double_sided"].as_bool(),
            metal: s.num("metallic", met),
            rough: s.num("roughness", pbr.num("roughnessFactor", 0.48)),
            grain: s
                .text("grain", if !clean && met > 0.5 { "cast" } else { "bead" })
                .into(),
            amp: s.num(
                "grain_amp",
                if clean {
                    0.022
                } else if met > 0.5 {
                    0.14
                } else {
                    0.09
                },
            ),
            wear: s.num(
                "wear",
                if clean {
                    0.03
                } else if met > 0.45 {
                    0.62
                } else {
                    0.28
                },
            ),
            grime: s.num("grime", if clean { 0. } else { 0.60 }),
            dust: s.num("dust", if clean { 0. } else { 1. }),
            mottle: s.num("macro_mottle", cfg.num("macro_mottle", 0.12)),
            team: s.flag("team_paint", false),
            emissive,
            emissive_strength,
            ior,
            specular: opt_f32("specular").or_else(|| opt_f32("specular_factor")),
            transmission: opt_f32("transmission"),
            thickness: opt_f32("thickness"),
            attenuation_distance: opt_f32("attenuation_distance"),
            attenuation_color: s["attenuation_color"].vec3(),
            clearcoat: opt_f32("clearcoat"),
            clearcoat_roughness: opt_f32("clearcoat_roughness"),
            direct_material: s.flag("direct_material", false),
            base_color_map: opt_str("base_color_map"),
            orm_map: opt_str("orm_map"),
            normal_map: opt_str("normal_map"),
            emissive_map: opt_str("emissive_map"),
            uv_projection: s["uv_projection"].clone(),
            wrap_s: opt_str("wrap_s"),
            wrap_t: opt_str("wrap_t"),
            weight,
            center: s["spun_center"].vec3(),
            axis: s.text("spun_axis", "y").into(),
            range: serde_json::from_value(s["fresnel_y"].clone())
                .context("Expected [min,max] for fresnel_y")?,
            plate: s["plate"].clone(),
        })
    }
}
#[inline(always)]
fn hash4(x: glam::UVec4) -> glam::Vec4 {
    let n = (x ^ (x >> 13u32)).wrapping_mul(glam::UVec4::splat(1274126177));
    ((n ^ (n >> 16u32)) & glam::UVec4::splat(0xffffff)).as_vec4() * (1. / 16777215.)
}
#[inline(always)]
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
#[inline(always)]
fn noise(p: Vec3) -> f32 {
    let f = p.floor();
    let g = p - f;
    let t = g * g * (Vec3::splat(3.) - g * 2.);
    const X: u32 = 374761393;
    const Y: u32 = 668265263;
    const Z: u32 = 2147483647;
    let seed = (f.x as i64 as u32)
        .wrapping_mul(X)
        .wrapping_add((f.y as i64 as u32).wrapping_mul(Y))
        .wrapping_add((f.z as i64 as u32).wrapping_mul(Z));
    let s0 = glam::UVec4::new(
        seed,
        seed.wrapping_add(Y),
        seed.wrapping_add(Z),
        seed.wrapping_add(Y).wrapping_add(Z),
    );
    let h0 = hash4(s0);
    let h1 = hash4(s0.wrapping_add(glam::UVec4::splat(X)));
    let lx = h0 + (h1 - h0) * t.x;
    let p0 = mix(lx.x, lx.y, t.y);
    let p1 = mix(lx.z, lx.w, t.y);
    mix(p0, p1, t.z)
}
pub struct Color {
    pub base: Vec3,
    pub mask: f32,
    pub rough: f32,
    pub metal: f32,
    pub normal: Vec3,
    pub emission: Vec3,
    pub med: f32,
    pub fine: f32,
}
pub fn normal(a: Vec2, min: f32) -> Vec3 {
    a.extend((1. - a.length_squared()).max(min).sqrt())
}
struct Surface<'a> {
    style: &'a Style,
    plate: Option<Plate>,
    center: Vec3,
    range: Vec2,
    mean: f32,
    grain_mean: f32,
}
struct Look {
    noise: f32,
    dust: f32,
    dust_color: Vec3,
}
fn saturate(c: Vec3) -> Vec3 {
    c.clamp(Vec3::ZERO, Vec3::ONE)
}
fn team_value(lum: f32, mean: f32) -> f32 {
    (lum / mean.max(0.15) * 0.78).clamp(0.15, 0.98)
}

impl Surface<'_> {
    fn paint(&self, h: &Hit, look: &Look) -> Color {
        let s = self.style;
        let p = h.p / look.noise;
        let (large, med, fine) = (noise(p * 10.), noise(p * 38.), noise(p * 155.));
        let up = h.n.y.clamp(0., 1.);
        let tone = 1. - s.mottle * 0.5 + s.mottle * large + s.mottle * 0.35 * (fine - 0.5);
        let mut base = saturate(s.color * tone);
        let mut rough =
            (s.rough + s.mottle * 0.65 * (med - 0.5) + 0.025 * (fine - 0.5)).clamp(0.05, 0.96);
        let mut metal = s.metal;
        let mut mask = if s.team { 1.0f32 } else { 0. };
        let mut slope = Vec2::ZERO;
        if let Some(plate) = &self.plate {
            let (albedo, plate_slope) = plate.sample_all(h, &mut rough);
            if let Some(mut color) = albedo {
                if s.team {
                    color = Vec3::splat(team_value(luminance(color), self.mean));
                }
                base = saturate(if plate.grain {
                    let ratio = luminance(color) / self.grain_mean.max(1e-3);
                    base * (1. + plate.blend * (ratio - 1.)).clamp(0.75, 1.25)
                } else {
                    base.lerp(color, plate.blend)
                });
            }
            slope += plate_slope;
        }
        if s.wear > 0. {
            let scratch = if med > 0.58 {
                let d = (noise(p * Vec3::new(16., 125., 16.)) - 0.5).abs();
                (1. - d / 0.03).max(0.)
            } else {
                0.
            };
            let edge = (h.wear * s.wear * (0.65 + 0.70 * med) * (0.75 + 0.35 * up)).clamp(0., 0.85);
            let wear = (edge + scratch * s.wear * 0.28).min(0.88);
            base = base.lerp(Vec3::new(0.76, 0.78, 0.81), wear);
            metal = mix(metal, 0.78, wear);
            rough = mix(rough, 0.25, wear);
            mask *= (1. - wear * 1.15).max(0.);
        }
        if s.grime > 0. {
            let gr = (h.grime * s.grime * (0.7 + 0.6 * fine)).clamp(0., 0.72);
            base = base.lerp(Vec3::new(0.05, 0.048, 0.045), gr);
            rough = (rough + gr * 0.28).clamp(0.06, 0.96);
            metal *= 1. - gr * 0.55;
            mask *= 1. - gr * 0.55;
        }
        if s.dust * look.dust > 0. && s.emissive.is_none() {
            let dust = (up * h.grime * s.dust * look.dust * (0.5 + med)).clamp(0., 0.30);
            base = base.lerp(look.dust_color, dust);
            rough = (rough + dust * 0.45).clamp(0.06, 0.96);
            mask *= 1. - dust * 0.85;
        }
        let mut emission = s.emissive.unwrap_or(Vec3::ZERO) * (0.85 + 0.15 * h.ao);
        match s.grain.as_str() {
            "bead" | "cast" => {
                let grad = |axis: Vec3| noise(p * 320. + axis * 0.3) - noise(p * 320. - axis * 0.3);
                slope += Vec2::new(grad(Vec3::X), grad(Vec3::Y)) * s.amp;
            }
            "spun" => {
                let v = h.p - self.center;
                let (u, w) = match s.axis.as_str() {
                    "y" => (Vec3::X, Vec3::Z),
                    "x" => (Vec3::Y, Vec3::Z),
                    _ => (Vec3::X, Vec3::Y),
                };
                let delta = Vec2::new(u.dot(v), w.dot(v));
                let radius = delta.length();
                let dir = (u * delta.x + w * delta.y) / radius.max(1e-5);
                slope += h.project(dir)
                    * (radius * std::f32::consts::TAU / (0.0014 * look.noise)).cos()
                    * s.amp;
                let band = 0.5 + 0.5 * (2. * delta.y.atan2(delta.x) - 0.7).cos();
                base = saturate(base * (0.76 + 0.34 * band));
                rough = 0.16 + 0.16 * (1. - band);
            }
            "brushed" => {
                let scale = match s.axis.as_str() {
                    "z" => Vec3::new(420., 420., 28.),
                    "y" => Vec3::new(420., 28., 420.),
                    _ => Vec3::new(28., 420., 420.),
                };
                let streak = noise(p * scale) - 0.5;
                let fine_s = noise(p * (scale * 2.1)) - 0.5;
                let v = (streak * 0.7 + fine_s * 0.3) * s.amp;
                base = saturate(base * (1.0 + v * 1.4));
                rough = (rough - v * 0.45).clamp(0.08, 0.92);
                let dir = match s.axis.as_str() {
                    "z" => Vec3::X,
                    "y" => Vec3::X,
                    _ => Vec3::Z,
                };
                slope += h.project(dir) * (streak * s.amp * 2.0);
            }
            "fresn" => {
                let fy = (h.p.y - self.range.x) / (self.range.y - self.range.x).max(1e-4);
                slope += h.project(Vec3::Y) * (fy * std::f32::consts::TAU * 6.).cos() * s.amp;
                let core = (1. - (fy - 0.42).abs() * 1.15).clamp(0.22, 1.);
                emission = Vec3::new(
                    0.84 + 0.16 * core,
                    0.03 + 0.20 * core.powf(2.6),
                    0.015 + 0.05 * core.powf(3.2),
                );
            }
            _ => {}
        }
        let normal = normal(slope.clamp(Vec2::splat(-0.78), Vec2::splat(0.78)), 0.08);
        Color {
            base,
            mask,
            metal,
            rough,
            normal,
            emission,
            fine,
            med,
        }
    }
}

pub fn shade(
    scene: &Scene,
    ids: &[usize],
    samples: &Samples,
    cfg: &V,
    lib: &mut Library,
) -> Result<Vec<Color>> {
    let look = Look {
        noise: cfg.num("noise_scale", scene.diag / 0.85).max(1e-5),
        dust: cfg["dust"].num("strength", 0.22),
        dust_color: cfg["dust"]["color"]
            .vec3()
            .unwrap_or(Vec3::new(0.62, 0.44, 0.30)),
    };
    let mut index = vec![0; scene.parts.len()];
    let mut groups: Vec<Surface> = vec![];
    for &id in ids {
        let style = &scene.parts[id].style;
        index[id] = if let Some(k) = groups.iter().position(|g| g.style == style) {
            k
        } else {
            groups.push(Surface {
                style,
                plate: lib.load(&style.plate)?,
                center: Vec3::ZERO,
                range: Vec2::ZERO,
                mean: 1.,
                grain_mean: 1.,
            });
            groups.len() - 1
        };
    }
    // Aggregate over a complete material, even when split across several meshes.
    // Skip the pre-pass entirely when no material group needs a computed center,
    // Fresnel height range, or plate luminance mean.
    let need_stats = groups.iter().any(|g| {
        (g.style.grain == "spun" && g.style.center.is_none())
            || (g.style.grain == "fresn" && g.style.range.is_none())
            || g.plate
                .as_ref()
                .is_some_and(|p| g.style.team || p.grain)
    });
    const STATS_CHUNK: usize = 16384;
    let total_samples = samples.len();
    let n_chunks = total_samples.div_ceil(STATS_CHUNK);
    if need_stats {
        let chunk_stats: Vec<Vec<(usize, glam::DVec3, f32, f32, f64)>> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let start = ci * STATS_CHUNK;
                let end = (start + STATS_CHUNK).min(total_samples);
                let mut local = vec![
                    (
                        0usize,
                        glam::DVec3::ZERO,
                        f32::INFINITY,
                        f32::NEG_INFINITY,
                        0f64,
                    );
                    groups.len()
                ];
                for i in start..end {
                    let h = samples.hot[i];
                    let k = index[samples.cold[i].part];
                    let s = &groups[k];
                    let acc = &mut local[k];
                    acc.0 += 1;
                    acc.1 += h.p.as_dvec3();
                    acc.2 = acc.2.min(h.p.y);
                    acc.3 = acc.3.max(h.p.y);
                    if let Some(p) = &s.plate {
                        if s.style.team || p.grain {
                            acc.4 += p.base_pn(h.p, h.n).map(luminance).unwrap_or(0.) as f64;
                        }
                    }
                }
                local
            })
            .collect();
        let mut stats = vec![
            (
                0usize,
                glam::DVec3::ZERO,
                f32::INFINITY,
                f32::NEG_INFINITY,
                0f64
            );
            groups.len()
        ];
        for local in chunk_stats {
            for (acc, loc) in stats.iter_mut().zip(local) {
                acc.0 += loc.0;
                acc.1 += loc.1;
                acc.2 = acc.2.min(loc.2);
                acc.3 = acc.3.max(loc.3);
                acc.4 += loc.4;
            }
        }
        let mut team_grain = false;
        for (s, &(count, sum, lo, hi, lum)) in groups.iter_mut().zip(&stats) {
            s.center = s
                .style
                .center
                .unwrap_or((sum / count.max(1) as f64).as_vec3());
            s.range = s.style.range.unwrap_or(Vec2::new(lo, hi));
            s.mean = (lum / count.max(1) as f64) as f32;
            s.grain_mean = s.mean;
            team_grain |= s.style.team && s.plate.as_ref().is_some_and(|p| p.grain);
        }
        if team_grain {
            let chunk_sums: Vec<Vec<f64>> = (0..n_chunks)
                .into_par_iter()
                .map(|ci| {
                    let start = ci * STATS_CHUNK;
                    let end = (start + STATS_CHUNK).min(total_samples);
                    let mut local = vec![0f64; groups.len()];
                    for i in start..end {
                        let gi = index[samples.cold[i].part];
                        let s = &groups[gi];
                        if s.style.team {
                            let h = samples.hot[i];
                            if let Some(c) = s
                                .plate
                                .as_ref()
                                .filter(|p| p.grain)
                                .and_then(|p| p.base_pn(h.p, h.n))
                            {
                                local[gi] += team_value(luminance(c), s.mean) as f64;
                            }
                        }
                    }
                    local
                })
                .collect();
            let mut sums = vec![0f64; groups.len()];
            for local in chunk_sums {
                for (dst, v) in sums.iter_mut().zip(local) {
                    *dst += v;
                }
            }
            for (i, s) in groups.iter_mut().enumerate() {
                if s.style.team {
                    s.grain_mean = (sums[i] / stats[i].0.max(1) as f64) as f32;
                }
            }
        }
    } else {
        for s in &mut groups {
            s.center = s.style.center.unwrap_or(Vec3::ZERO);
            s.range = s.style.range.unwrap_or(Vec2::ZERO);
        }
    }
    Ok((0..samples.len())
        .into_par_iter()
        .map(|i| {
            let h = samples.hit(i);
            groups[index[h.part]].paint(&h, &look)
        })
        .collect())
}
