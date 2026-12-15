//! Final maps, material assignments and glTF layout.
use crate::{
    config::{self, Options},
    decals::Decal,
    geometry::{bounds, Part, Scene, Vertex},
    raster::{Samples, EMPTY},
    shading::Color,
    Job,
};
use anyhow::{ensure, Context, Result};
use glam::{DMat4, Vec2, Vec3};
use image::{
    codecs::png::{CompressionType, FilterType, PngEncoder},
    ExtendedColorType, ImageEncoder,
};
use rayon::prelude::*;
use serde_json::{json, Value as V};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs,
    path::{Path, PathBuf},
};

pub struct Map {
    label: &'static str,
    w: u32,
    h: u32,
    channels: usize,
    pixels: Vec<u8>,
}
impl Map {
    fn new(label: &'static str, n: usize, channels: usize) -> Self {
        Self {
            label,
            w: n as u32,
            h: n as u32,
            channels,
            pixels: vec![0; n * n * channels],
        }
    }
    fn from_image(path: &Path) -> Result<Self> {
        let img = image::open(path).with_context(|| format!("Loading texture {:?}", path))?;
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        let has_alpha = rgba.pixels().any(|p| p[3] < 255);
        let (channels, pixels) = if has_alpha {
            (4, rgba.into_raw())
        } else {
            (3, img.to_rgb8().into_raw())
        };
        Ok(Self {
            label: "direct",
            w,
            h,
            channels,
            pixels,
        })
    }
    fn format(&self) -> ExtendedColorType {
        if self.channels == 3 {
            ExtendedColorType::Rgb8
        } else {
            ExtendedColorType::Rgba8
        }
    }
    fn png(&self) -> Result<Vec<u8>> {
        let mut data = Vec::new();
        PngEncoder::new_with_quality(&mut data, CompressionType::Fast, FilterType::Adaptive)
            .write_image(&self.pixels, self.w, self.h, self.format())?;
        Ok(data)
    }
    #[cfg(feature = "webp-quality")]
    fn webp(&self, q: f32) -> Result<Vec<u8>> {
        let encoder = if self.channels == 3 {
            webp::Encoder::from_rgb(&self.pixels, self.w, self.h)
        } else {
            webp::Encoder::from_rgba(&self.pixels, self.w, self.h)
        };
        Ok(encoder
            .encode_simple(false, q)
            .map_err(|e| anyhow::anyhow!("WebP encoding: {e:?}"))?
            .to_vec())
    }
    #[cfg(not(feature = "webp-quality"))]
    fn webp(&self, _q: f32) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        image::codecs::webp::WebPEncoder::new_lossless(&mut bytes).write_image(
            &self.pixels,
            self.w,
            self.h,
            self.format(),
        )?;
        Ok(bytes)
    }
}

// Exact bounded Euclidean dilation. Pick the closest covered pixel vertically
// in each column, then search just the 33 columns inside the bleed radius.
// Ties prefer smaller x, then y. Emission gets a narrower six-pixel gutter.
//
// Packed representation: `EMPTY` (u32::MAX) for uncovered pixels, otherwise
// `texel_id | (CLOSE_BIT if d <= 36 else 0)` — halves memory traffic vs `(u32, bool)`.
const CLOSE_BIT: u32 = 1 << 31;

fn nearest_packed(map: &[u32], n: usize) -> Vec<u32> {
    // Band-major layout (`BAND = 64` columns per band): each band is `n * 64` bytes (256 KB
    // at 4K), so both the vertical scan (reading contiguous 64-pixel rows of `map`) and the
    // horizontal 33-pixel search (reading contiguous slices of `vertical`) stay strictly L1/L2
    // cache-local with zero strided cache misses.
    const BAND: usize = 64;
    let n_bands = n.div_ceil(BAND);
    let mut vertical = vec![i8::MAX; n_bands * n * BAND];
    vertical
        .par_chunks_mut(n * BAND)
        .enumerate()
        .for_each(|(b, band)| {
            let x0 = b * BAND;
            let w = (n - x0).min(BAND);
            let mut prev = [i8::MAX; BAND];
            for y in 0..n {
                let m_row = &map[y * n + x0..y * n + x0 + w];
                let v_row = &mut band[y * BAND..y * BAND + w];
                for lx in 0..w {
                    let v = if m_row[lx] != EMPTY {
                        0
                    } else if prev[lx] < 16 {
                        prev[lx] + 1
                    } else {
                        i8::MAX
                    };
                    v_row[lx] = v;
                    prev[lx] = v;
                }
            }
            let mut next = [i8::MAX; BAND];
            for y in (0..n).rev() {
                let v_row = &mut band[y * BAND..y * BAND + w];
                for lx in 0..w {
                    let nx = next[lx];
                    let mut cur = v_row[lx];
                    if nx <= 0 && nx > -16 && 1 - nx < cur {
                        cur = nx - 1;
                        v_row[lx] = cur;
                    }
                    next[lx] = cur;
                }
            }
        });
    let mut out = vec![EMPTY; n * n];
    out.par_chunks_mut(n)
        .enumerate()
        .for_each(|(y, row_out)| {
            let row_base = y * n;
            let row_map = &map[row_base..row_base + n];
            for x in 0..n {
                let m = row_map[x];
                if m != EMPTY {
                    row_out[x] = m | CLOSE_BIT;
                    continue;
                }
                let x0 = x.saturating_sub(16);
                let x1 = (x + 16).min(n - 1);
                let (mut d, mut best_x, mut best_dy) = (257i32, 0usize, 0i32);
                let xi = x as i32;
                let b0 = x0 / BAND;
                let b1 = x1 / BAND;
                for b in b0..=b1 {
                    let bx = b * BAND;
                    let lo = x0.max(bx);
                    let hi = x1.min(bx + BAND - 1);
                    let v_slice = &vertical[(b * n + y) * BAND..];
                    for jx in lo..=hi {
                        let dy = v_slice[jx - bx] as i32;
                        if dy == i8::MAX as i32 {
                            continue;
                        }
                        let dx = jx as i32 - xi;
                        let sq = dx * dx + dy * dy;
                        if sq < d {
                            d = sq;
                            best_x = jx;
                            best_dy = dy;
                        }
                    }
                }
                if d < 257 {
                    let best = map[((y as i64 - best_dy as i64) as usize) * n + best_x];
                    row_out[x] = if d <= 36 { best | CLOSE_BIT } else { best };
                }
            }
        });
    out
}

#[cfg(test)]
fn nearest(map: &[u32], n: usize) -> Vec<(u32, bool)> {
    nearest_packed(map, n)
        .into_iter()
        .map(|raw| {
            if raw == EMPTY {
                (EMPTY, false)
            } else {
                (raw & !CLOSE_BIT, raw & CLOSE_BIT != 0)
            }
        })
        .collect()
}

fn byte(v: f32) -> u8 {
    (v * 255.).round_ties_even() as u8
}
pub fn maps(samples: Samples, colors: Vec<Color>, alpha: bool) -> Result<Vec<Map>> {
    let Samples {
        hot,
        cold: _,
        map,
        width: n,
    } = samples;
    let has_emission = colors.par_iter().any(|c| c.emission.max_element() > 0.);
    let texels: Vec<([u8; 4], [u8; 3], [u8; 3], [u8; 3])> = hot
        .par_iter()
        .zip(&colors)
        .map(|(h, c)| {
            (
                (c.base.extend(c.mask)).to_array().map(byte),
                (c.normal * 0.5 + Vec3::splat(0.5)).to_array().map(byte),
                [byte(h.ao), byte(c.rough), byte(c.metal)],
                c.emission
                    .to_array()
                    .map(|s| if s < 0.02 { 0 } else { byte(s) }),
            )
        })
        .collect();
    let indices = nearest_packed(&map, n);
    let mut result = vec![
        Map::new("basecolor", n, if alpha { 4 } else { 3 }),
        Map::new("normal", n, 3),
        Map::new("orm", n, 3),
    ];
    if has_emission {
        result.push(Map::new("emissive", n, 3));
    }
    result.par_iter_mut().enumerate().for_each(|(k, m)| {
        let ch = m.channels;
        let row_bytes = n * ch;
        m.pixels
            .par_chunks_mut(row_bytes)
            .zip(indices.par_chunks(n))
            .for_each(|(row_px, row_idx)| match k {
                0 => {
                    for (px, &raw) in row_px.chunks_exact_mut(ch).zip(row_idx) {
                        if raw != EMPTY {
                            let id = (raw & !CLOSE_BIT) as usize;
                            px.copy_from_slice(&texels[id].0[..ch]);
                        }
                    }
                }
                1 => {
                    for (px, &raw) in row_px.chunks_exact_mut(3).zip(row_idx) {
                        if raw == EMPTY {
                            px[2] = 255;
                        } else {
                            let id = (raw & !CLOSE_BIT) as usize;
                            px.copy_from_slice(&texels[id].1);
                        }
                    }
                }
                2 => {
                    for (px, &raw) in row_px.chunks_exact_mut(3).zip(row_idx) {
                        if raw == EMPTY {
                            px.copy_from_slice(&[255, 128, 0]);
                        } else {
                            let id = (raw & !CLOSE_BIT) as usize;
                            px.copy_from_slice(&texels[id].2);
                        }
                    }
                }
                _ => {
                    for (px, &raw) in row_px.chunks_exact_mut(3).zip(row_idx) {
                        if raw != EMPTY && (raw & CLOSE_BIT) != 0 {
                            let id = (raw & !CLOSE_BIT) as usize;
                            px.copy_from_slice(&texels[id].3);
                        }
                    }
                }
            });
    });
    Ok(result)
}

#[derive(Default)]
pub struct Builder {
    materials: Vec<V>,
    primary: Vec<Vec<u8>>,
    secondary: Vec<Vec<u8>>,
    tex_samplers: Vec<usize>,
    ext_images: HashMap<(PathBuf, usize), usize>,
    extensions_used: BTreeSet<String>,
}
fn material(cfg: &V, name: &str, base: usize, team: bool, emission: bool) -> V {
    let mut m = json!({"name":name,"doubleSided":cfg.flag("double_sided",false),
        "pbrMetallicRoughness":{"baseColorTexture":{"index":base},"metallicRoughnessTexture":{"index":base+2},"metallicFactor":1.0,"roughnessFactor":1.0},
        "normalTexture":{"index":base+1,"scale":1.0},"occlusionTexture":{"index":base+2,"strength":1.0}});
    if emission {
        m["emissiveTexture"] = json!({"index":base+3});
        m["emissiveFactor"] = json!([1., 1., 1.]);
    }
    if team {
        m["extras"] = json!({"wzPlayerMask":"baseColorAlpha"});
        if cfg["team_blend"] == "nativeGrainMerge" {
            m["extras"]["wzPlayerBlend"] = json!("nativeGrainMerge");
        }
        for (a, k) in [
            ("paint_gain", "wzPaintGain"),
            ("paint_power", "wzPaintPower"),
        ] {
            if cfg.num(a, 1.) != 1. {
                m["extras"][k] = cfg[a].clone();
            }
        }
    }
    m
}
pub enum AtlasMaps {
    Raw(Vec<Map>),
    Png(Vec<Vec<u8>>),
}
impl Builder {
    pub fn encoded(&self) -> &[Vec<u8>] {
        &self.primary
    }
    pub fn atlas(
        &mut self,
        job: &Job,
        cfg: &V,
        name: &str,
        ids: &[usize],
        parts: &mut [Part],
        maps: AtlasMaps,
    ) -> Result<()> {
        let has_emission = match &maps {
            AtlasMaps::Raw(v) => v.len() == 4,
            AtlasMaps::Png(v) => v.len() == 4,
        };
        let multiple = cfg["atlas_groups"].items().len() > 1;
        let suffix = if multiple {
            format!("_{name}")
        } else {
            String::new()
        };
        let label = format!("{}{}", cfg.text("material_name", "BakedPBR"), suffix);
        let (idx, tex) = (self.materials.len(), self.primary.len());
        let split = cfg["team_mask"] == "splitZones";
        if split {
            for (i, zone) in ["TEAM_PAINT", "FIXED_HARDWARE", "EMISSIVE"]
                .iter()
                .enumerate()
            {
                self.materials.push(material(
                    cfg,
                    &format!("{label}_{zone}"),
                    tex,
                    i == 0,
                    i == 2 && has_emission,
                ));
            }
        } else {
            self.materials.push(material(
                cfg,
                &label,
                tex,
                cfg["team_mask"] == "baseColorAlpha",
                has_emission,
            ));
        }
        for &i in ids {
            let p = &mut parts[i];
            p.material = idx
                + if !split {
                    0
                } else if p.style.emissive.is_some() || p.style.grain == "fresn" {
                    2
                } else if p.style.team {
                    0
                } else {
                    1
                };
        }
        let maps = match maps {
            AtlasMaps::Raw(v) => v,
            AtlasMaps::Png(v) => {
                for png in v {
                    self.primary.push(png);
                    self.tex_samplers.push(0);
                }
                return Ok(());
            }
        };
        if let Some(dir) = &job.qa_dir {
            fs::create_dir_all(dir)?;
        }
        let encoded: Vec<_> = maps
            .into_par_iter()
            .map(|m| -> Result<_> {
                let png = if job.no_webp || job.out_png.is_some() || job.qa_dir.is_some() {
                    m.png()?
                } else {
                    Vec::new()
                };
                if let Some(dir) = &job.qa_dir {
                    fs::write(dir.join(format!("{}{suffix}.png", m.label)), &png)?;
                }
                if job.no_webp {
                    let twin = job
                        .out_png
                        .as_ref()
                        .map(|_| png.clone())
                        .unwrap_or_default();
                    Ok((png, twin))
                } else {
                    Ok((m.webp(cfg.num("webp_quality", 90.))?, png))
                }
            })
            .collect::<Result<_>>()?;
        for (main, png) in encoded {
            self.primary.push(main);
            self.tex_samplers.push(0);
            if job.out_png.is_some() {
                self.secondary.push(png);
            }
        }
        Ok(())
    }
    fn embed_direct_map(
        &mut self,
        job: &Job,
        cfg: &V,
        dir: &Path,
        rel: &str,
        sampler: usize,
    ) -> Result<usize> {
        let path = dir.join(rel);
        let key = (path.clone(), sampler);
        if let Some(&idx) = self.ext_images.get(&key) {
            return Ok(idx);
        }
        let map = Map::from_image(&path)?;
        let png = if job.no_webp || job.out_png.is_some() {
            map.png()?
        } else {
            Vec::new()
        };
        let main = if job.no_webp {
            png.clone()
        } else {
            map.webp(cfg.num("webp_quality", 90.))?
        };
        let idx = self.primary.len();
        self.primary.push(main);
        self.tex_samplers.push(sampler);
        if job.out_png.is_some() {
            self.secondary.push(png);
        }
        self.ext_images.insert(key, idx);
        Ok(idx)
    }
    pub fn exclude(&mut self, job: &Job, cfg: &V, dir: &Path, p: &mut Part) -> Result<()> {
        if p.style.uv_projection.is_object() {
            apply_uv_projection(p)?;
        }
        p.material = self.materials.len();
        let style = p.style.clone();
        let proj_mode = style.uv_projection.text("mode", "");
        let wrap_s_repeat = style.wrap_s.as_deref() == Some("repeat") || proj_mode == "cylindrical";
        let wrap_t_repeat = style.wrap_t.as_deref() == Some("repeat");
        let sampler = match (wrap_s_repeat, wrap_t_repeat) {
            (false, false) => 0,
            (true, false) => 1,
            (true, true) => 2,
            (false, true) => 3,
        };
        let linear = Vec3::from_array(style.color.to_array().map(|x| x.clamp(0., 1.).powf(2.2)));
        let base_factor = if style.base_color_map.is_some() && !style.has_base_override {
            [1.0, 1.0, 1.0, style.alpha]
        } else {
            [linear.x, linear.y, linear.z, style.alpha]
        };
        let mut pbr = json!({
            "baseColorFactor": base_factor,
            "metallicFactor": if style.orm_map.is_some() { 1.0 } else { style.metal },
            "roughnessFactor": if style.orm_map.is_some() { 1.0 } else { style.rough }
        });
        if let Some(rel) = &style.base_color_map {
            let idx = self.embed_direct_map(job, cfg, dir, rel, sampler)?;
            pbr["baseColorTexture"] = json!({"index": idx});
        }
        let mut mat = json!({
            "name": format!("ExcludedPBR_{}", p.name),
            "doubleSided": style.double_sided.unwrap_or(cfg.flag("double_sided", false)),
            "pbrMetallicRoughness": pbr
        });
        if let Some(rel) = &style.orm_map {
            let idx = self.embed_direct_map(job, cfg, dir, rel, sampler)?;
            mat["pbrMetallicRoughness"]["metallicRoughnessTexture"] = json!({"index": idx});
            mat["occlusionTexture"] = json!({"index": idx, "strength": 1.0});
        }
        if let Some(rel) = &style.normal_map {
            let idx = self.embed_direct_map(job, cfg, dir, rel, sampler)?;
            mat["normalTexture"] = json!({"index": idx, "scale": 1.0});
        }
        if let Some(rel) = &style.emissive_map {
            let idx = self.embed_direct_map(job, cfg, dir, rel, sampler)?;
            mat["emissiveTexture"] = json!({"index": idx});
            let em = style
                .emissive
                .unwrap_or(Vec3::ONE)
                .clamp(Vec3::ZERO, Vec3::ONE);
            mat["emissiveFactor"] = json!(em);
        } else if let Some(em) = style.emissive {
            mat["emissiveFactor"] = json!(em.clamp(Vec3::ZERO, Vec3::ONE));
        }
        let alpha_mode = style
            .alpha_mode
            .as_deref()
            .or_else(|| (style.alpha < 0.999).then_some("BLEND"));
        if let Some(mode) = alpha_mode {
            if mode != "OPAQUE" {
                mat["alphaMode"] = json!(mode);
            }
            if mode == "MASK" {
                if let Some(cut) = style.alpha_cutoff {
                    mat["alphaCutoff"] = json!(cut);
                }
            }
        }
        let mut exts = serde_json::Map::new();
        if let Some(ior) = style.ior {
            exts.insert("KHR_materials_ior".into(), json!({"ior": ior}));
            self.extensions_used.insert("KHR_materials_ior".into());
        }
        if let Some(spec) = style.specular {
            exts.insert(
                "KHR_materials_specular".into(),
                json!({"specularFactor": spec}),
            );
            self.extensions_used.insert("KHR_materials_specular".into());
        }
        if let Some(tr) = style.transmission {
            exts.insert(
                "KHR_materials_transmission".into(),
                json!({"transmissionFactor": tr}),
            );
            self.extensions_used
                .insert("KHR_materials_transmission".into());
        }
        if style.thickness.is_some()
            || style.attenuation_distance.is_some()
            || style.attenuation_color.is_some()
        {
            let mut vol = serde_json::Map::new();
            if let Some(t) = style.thickness {
                vol.insert("thicknessFactor".into(), json!(t));
            }
            if let Some(d) = style.attenuation_distance {
                vol.insert("attenuationDistance".into(), json!(d));
            }
            if let Some(c) = style.attenuation_color {
                vol.insert(
                    "attenuationColor".into(),
                    json!(c.clamp(Vec3::ZERO, Vec3::ONE)),
                );
            }
            exts.insert("KHR_materials_volume".into(), V::Object(vol));
            self.extensions_used.insert("KHR_materials_volume".into());
        }
        if style.clearcoat.is_some() || style.clearcoat_roughness.is_some() {
            let mut cc = serde_json::Map::new();
            if let Some(f) = style.clearcoat {
                cc.insert("clearcoatFactor".into(), json!(f));
            }
            if let Some(r) = style.clearcoat_roughness {
                cc.insert("clearcoatRoughnessFactor".into(), json!(r));
            }
            exts.insert("KHR_materials_clearcoat".into(), V::Object(cc));
            self.extensions_used
                .insert("KHR_materials_clearcoat".into());
        }
        if let Some(es) = style.emissive_strength {
            exts.insert(
                "KHR_materials_emissive_strength".into(),
                json!({"emissiveStrength": es}),
            );
            self.extensions_used
                .insert("KHR_materials_emissive_strength".into());
        }
        if !exts.is_empty() {
            mat["extensions"] = V::Object(exts);
        }
        self.materials.push(mat);
        Ok(())
    }
    pub fn finish(self, job: &Job, cfg: &V, scene: &Scene, jobs: &[Decal]) -> Result<()> {
        let mut glb = Document::default();
        let roots = glb.groups(scene, cfg)?;
        let mut asset = json!({"version":"2.0","generator":concat!("bluedraft-baker ",env!("CARGO_PKG_VERSION"))});
        let mut extras = json!({});
        if cfg.flag("preserve_input_extras", false) {
            extras.merge(&scene.extras);
            extras.as_object_mut().unwrap().remove("sculta_decals");
        }
        if !jobs.is_empty() {
            extras["baked_decals"] = json!(jobs.iter().map(Decal::metadata).collect::<Vec<_>>());
        }
        set_extras(&mut asset, &extras);
        let mut doc = json!({"asset":asset,"scene":0,"scenes":[{"name":"Scene","nodes":roots}],"materials":self.materials});
        doc["nodes"] = V::Array(std::mem::take(&mut glb.nodes));
        doc["meshes"] = V::Array(std::mem::take(&mut glb.meshes));
        doc["accessors"] = V::Array(std::mem::take(&mut glb.accessors));
        if let Some(path) = &job.out_png {
            glb.write(
                path,
                doc.clone(),
                self.secondary,
                &self.tex_samplers,
                &self.extensions_used,
                false,
            )?;
        }
        glb.write(
            &job.output,
            doc,
            self.primary,
            &self.tex_samplers,
            &self.extensions_used,
            !job.no_webp,
        )
    }
}

fn apply_uv_projection(p: &mut Part) -> Result<()> {
    let proj = &p.style.uv_projection;
    let mode = proj.text("mode", "planar");
    let axis = proj.text("axis", "y");
    let (lo, hi) = bounds(p.mesh.verts.iter().map(|v| v.p));
    let mid = (lo + hi) * 0.5;
    let span = (hi - lo).max(Vec3::splat(1e-5));
    let vec2_opt = |k: &str| -> Option<Vec2> {
        let a = proj[k].as_array()?;
        Some(Vec2::new(
            a.first()?.as_f64()? as f32,
            a.get(1)?.as_f64()? as f32,
        ))
    };
    match mode {
        "planar" => {
            let (def_c, def_s) = match axis {
                "x" => (Vec2::new(mid.z, mid.y), Vec2::new(span.z, span.y)),
                "z" => (Vec2::new(mid.x, mid.y), Vec2::new(span.x, span.y)),
                _ => (Vec2::new(mid.x, mid.z), Vec2::new(span.x, span.z)),
            };
            let center = vec2_opt("center").unwrap_or(def_c);
            let size = vec2_opt("size").unwrap_or(def_s).max(Vec2::splat(1e-5));
            let normal_min = proj["normal_min"].as_f64().map(|v| v as f32);
            let border = vec2_opt("border_uv").unwrap_or(Vec2::splat(0.01));
            let flip_u = proj.flag("flip_u", false);
            let flip_v = proj.flag("flip_v", false);
            for v in &mut p.mesh.verts {
                let (a, b, ndot) = match axis {
                    "x" => (v.p.z, v.p.y, v.n.x),
                    "z" => (v.p.x, -v.p.y, v.n.z),
                    _ => (v.p.x, v.p.z, v.n.y),
                };
                if let Some(min_dot) = normal_min {
                    if ndot < min_dot {
                        v.uv = border;
                        continue;
                    }
                }
                let mut u = ((a - center.x) / size.x + 0.5).clamp(0.002, 0.998);
                let mut tv = ((b - center.y) / size.y + 0.5).clamp(0.002, 0.998);
                if flip_u {
                    u = 1.0 - u;
                }
                if flip_v {
                    tv = 1.0 - tv;
                }
                v.uv = Vec2::new(u, tv);
            }
        }
        "cylindrical" => {
            let (def_c, h_lo, h_span) = match axis {
                "x" => (Vec2::new(mid.y, mid.z), lo.x, span.x),
                "z" => (Vec2::new(mid.x, mid.y), lo.z, span.z),
                _ => (Vec2::new(mid.x, mid.z), lo.y, span.y),
            };
            let center = vec2_opt("center").unwrap_or(def_c);
            let phase = proj.num("phase_deg", 0.0).to_radians();
            let repeat = proj.num("repeat", 1.0);
            for v in &mut p.mesh.verts {
                let (dx, dz, h) = match axis {
                    "x" => (v.p.y - center.x, v.p.z - center.y, v.p.x),
                    "z" => (v.p.x - center.x, v.p.y - center.y, v.p.z),
                    _ => (v.p.x - center.x, v.p.z - center.y, v.p.y),
                };
                let ang = dz.atan2(dx) + phase;
                let u = (ang / std::f32::consts::TAU + 0.5) * repeat;
                let tv = ((h - h_lo) / h_span).clamp(0.0, 1.0);
                v.uv = Vec2::new(u, tv);
            }
        }
        other => anyhow::bail!("Unsupported uv_projection mode {other:?} on {}", p.name),
    }
    p.mesh.tangents();
    Ok(())
}

#[derive(Default)]
struct Document {
    nodes: Vec<V>,
    meshes: Vec<V>,
    views: Vec<V>,
    accessors: Vec<V>,
    data: Vec<u8>,
}
fn set_extras(obj: &mut V, extras: &V) {
    if !extras.is_null() && !extras.as_object().is_some_and(|o| o.is_empty()) {
        obj["extras"] = extras.clone();
    }
}
fn relative(v: Vertex, world: DMat4, inv: DMat4, mirror: bool) -> Vertex {
    let p = inv.transform_point3(v.p.as_dvec3()).as_vec3();
    let n = world
        .transpose()
        .transform_vector3(v.n.as_dvec3())
        .normalize()
        .as_vec3();
    let u = inv.transform_vector3(v.t.truncate().as_dvec3()).as_vec3();
    let t = (u - n * n.dot(u))
        .try_normalize()
        .unwrap_or_else(|| n.any_orthonormal_vector());
    Vertex {
        p,
        n,
        t: t.extend(if mirror { -v.t.w } else { v.t.w }),
        uv: v.uv,
    }
}
impl Document {
    fn view(&mut self, start: usize, target: Option<u32>) -> usize {
        let i = self.views.len();
        let mut view = json!({"buffer":0,"byteOffset":start,"byteLength":self.data.len()-start});
        if let Some(t) = target {
            view["target"] = json!(t);
        }
        self.views.push(view);
        while !self.data.len().is_multiple_of(4) {
            self.data.push(0);
        }
        i
    }
    fn attribute<const N: usize>(
        &mut self,
        verts: &[Vertex],
        f: impl Fn(&Vertex) -> [f32; N],
    ) -> usize {
        let start = self.data.len();
        for v in verts {
            for x in f(v) {
                self.data.extend(x.to_le_bytes());
            }
        }
        let view = self.view(start, Some(34962));
        self.accessors.push(json!({"bufferView":view,"componentType":5126,"count":verts.len(),"type":format!("VEC{N}")}));
        self.accessors.len() - 1
    }
    fn primitive(&mut self, material: usize, parts: &[&Part], world: DMat4) -> V {
        let inv = world.inverse();
        let mirror = world.determinant() < 0.;
        let mut vertices = vec![];
        let mut indices = vec![];
        for p in parts {
            let offset = vertices.len();
            vertices.extend(
                p.mesh
                    .verts
                    .iter()
                    .map(|&v| relative(v, world, inv, mirror)),
            );
            for &f in &p.mesh.faces {
                let mut i = f.map(|x| (x + offset) as u32);
                if mirror {
                    i.swap(1, 2);
                }
                indices.extend(i);
            }
        }
        let (lo, hi) = bounds(vertices.iter().map(|v| v.p));
        let pos = self.attribute(&vertices, |v| v.p.to_array());
        self.accessors[pos]["min"] = json!(lo);
        self.accessors[pos]["max"] = json!(hi);
        let n = self.attribute(&vertices, |v| v.n.to_array());
        let t = self.attribute(&vertices, |v| v.t.to_array());
        let uv = self.attribute(&vertices, |v| v.uv.to_array());
        let start = self.data.len();
        let small = vertices.len() < 65535;
        for &i in &indices {
            if small {
                self.data.extend((i as u16).to_le_bytes());
            } else {
                self.data.extend(i.to_le_bytes());
            }
        }
        let view = self.view(start, Some(34963));
        let idx = self.accessors.len();
        self.accessors.push(json!({"bufferView":view,"componentType":if small{5123}else{5125},"count":indices.len(),"type":"SCALAR"}));
        json!({"attributes":{"POSITION":pos,"NORMAL":n,"TANGENT":t,"TEXCOORD_0":uv},"indices":idx,"material":material})
    }
    fn node(&mut self, obj: V) -> usize {
        self.nodes.push(obj);
        self.nodes.len() - 1
    }
    fn mesh(&mut self, name: &str, parts: Vec<&Part>, frame: DMat4) -> V {
        let mut by_material: BTreeMap<usize, Vec<&Part>> = BTreeMap::new();
        for p in parts {
            by_material.entry(p.material).or_default().push(p);
        }
        let prims: Vec<_> = by_material
            .into_iter()
            .map(|(mat, parts)| self.primitive(mat, &parts, frame))
            .collect();
        let mesh = self.meshes.len();
        self.meshes.push(json!({"name":name,"primitives":prims}));
        json!({"name":name,"mesh":mesh})
    }

    fn groups(&mut self, scene: &Scene, cfg: &V) -> Result<Vec<usize>> {
        let layers = cfg["group_mode"] == "layers";
        let preserve = cfg.flag("preserve_layer_transforms", false);
        let extras = cfg.flag("preserve_input_extras", false);
        let split = config::patterns(&cfg["split_patterns"])?;
        let root = scene.root.as_ref();
        let root_xf = root.filter(|r| preserve && r.xf.as_object().is_some_and(|o| !o.is_empty()));
        let root_world = root_xf.map_or(DMat4::IDENTITY, |r| r.world);
        let mut root_extras = json!({});
        if let Some(r) = root.filter(|_| extras) {
            root_extras.merge(&r.extras);
        }
        root_extras.merge(&cfg["node_extras"]);
        let mut names = Vec::new();
        if layers {
            for name in cfg["layers"]
                .items()
                .iter()
                .filter_map(V::as_str)
                .chain(scene.parts.iter().map(|p| p.layer.as_str()))
            {
                if !names.contains(&name) {
                    names.push(name);
                }
            }
        } else {
            names.push(cfg.text("root_name", "baked_asset"));
        }
        let mut children = Vec::new();
        for name in names {
            let meta = scene.layers.get(name).filter(|_| layers);
            let frame = meta.filter(|_| preserve).map_or(root_world, |m| m.world);
            let mut main = Vec::new();
            let mut separate: Vec<(&str, Vec<&Part>)> = Vec::new();
            for p in scene
                .parts
                .iter()
                .filter(|p| !p.ecad() && (!layers || name == p.layer))
            {
                if !config::matches(&split, &p.name) {
                    main.push(p);
                } else if let Some((_, parts)) = separate.iter_mut().find(|(n, _)| *n == p.name) {
                    parts.push(p);
                } else {
                    separate.push((&p.name, vec![p]));
                }
            }
            if main.is_empty() && separate.is_empty() {
                continue;
            }
            let mut node = if separate.is_empty() {
                self.mesh(name, main, frame)
            } else {
                let mut ids = vec![];
                if !main.is_empty() {
                    let child = self.mesh(&format!("{name}_main"), main, frame);
                    ids.push(self.node(child));
                }
                for (key, parts) in separate {
                    let first = parts[0];
                    let mut child = self.mesh(key, parts, frame);
                    if extras {
                        set_extras(&mut child, &first.extras);
                    }
                    ids.push(self.node(child));
                }
                json!({"name":name,"children":ids})
            };
            if let Some(m) = meta {
                if extras {
                    set_extras(&mut node, &m.extras);
                }
                if preserve {
                    // Flatten intermediate parents without applying the root twice.
                    let local = root_world.inverse() * m.world;
                    if local.abs_diff_eq(crate::geometry::matrix(&m.xf)?, 1e-9) {
                        node.merge(&m.xf);
                    } else if !local.abs_diff_eq(DMat4::IDENTITY, 1e-9) {
                        node["matrix"] = json!(local);
                    }
                }
            }
            if !layers && root_xf.is_none() {
                set_extras(&mut node, &root_extras);
            }
            children.push(self.node(node));
        }
        ensure!(!children.is_empty(), "No drawable groups");
        if !layers && root_xf.is_none() {
            return Ok(children);
        }
        let mut wrapper = json!({"name":cfg.text("root_name",root.map_or("baked_asset",|r|&r.name)),"children":children});
        if let Some(m) = root_xf {
            wrapper.merge(&m.xf);
        }
        set_extras(&mut wrapper, &root_extras);
        Ok(vec![self.node(wrapper)])
    }

    fn write(
        &mut self,
        path: &Path,
        mut doc: V,
        images: Vec<Vec<u8>>,
        tex_samplers: &[usize],
        extensions_used: &BTreeSet<String>,
        webp: bool,
    ) -> Result<()> {
        use std::io::{BufWriter, Write};
        // Reuse the geometry between the optional PNG twin and the WebP build.
        let (len, count) = (self.data.len(), self.views.len());
        let mut used: BTreeSet<String> = extensions_used.clone();
        if !images.is_empty() {
            let max_sampler = tex_samplers.iter().copied().max().unwrap_or(0);
            let sampler_defs = [
                json!({"magFilter":9729,"minFilter":9987,"wrapS":33071,"wrapT":33071}),
                json!({"magFilter":9729,"minFilter":9987,"wrapS":10497,"wrapT":33071}),
                json!({"magFilter":9729,"minFilter":9987,"wrapS":10497,"wrapT":10497}),
                json!({"magFilter":9729,"minFilter":9987,"wrapS":33071,"wrapT":10497}),
            ];
            doc["samplers"] = json!(&sampler_defs[..=max_sampler]);
            doc["textures"] = json!([]);
            doc["images"] = json!([]);
            for (i, bytes) in images.into_iter().enumerate() {
                let start = self.data.len();
                self.data.extend(bytes);
                let view = self.view(start, None);
                doc["images"].as_array_mut().unwrap().push(
                    json!({"bufferView":view,"mimeType":if webp{"image/webp"}else{"image/png"}}),
                );
                let samp = tex_samplers.get(i).copied().unwrap_or(0);
                let texture = if webp {
                    json!({"sampler":samp,"extensions":{"EXT_texture_webp":{"source":i}}})
                } else {
                    json!({"sampler":samp,"source":i})
                };
                doc["textures"].as_array_mut().unwrap().push(texture);
            }
            if webp {
                used.insert("EXT_texture_webp".into());
                doc["extensionsRequired"] = json!(["EXT_texture_webp"]);
            }
        }
        if !used.is_empty() {
            doc["extensionsUsed"] = json!(used.into_iter().collect::<Vec<_>>());
        }
        doc["bufferViews"] = json!(self.views);
        doc["buffers"] = json!([{"byteLength":self.data.len()}]);
        let mut header = serde_json::to_vec(&doc)?;
        while !header.len().is_multiple_of(4) {
            header.push(b' ');
        }
        let total =
            u32::try_from(28 + header.len() + self.data.len()).context("GLB exceeds 4 GiB")?;
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }
        let mut file = BufWriter::new(
            fs::File::create(path).with_context(|| format!("Writing {}", path.display()))?,
        );
        for x in [0x46546C67, 2, total, header.len() as u32, 0x4E4F534A] {
            file.write_all(&x.to_le_bytes())?;
        }
        file.write_all(&header)?;
        file.write_all(&(self.data.len() as u32).to_le_bytes())?;
        file.write_all(b"BIN\0")?;
        file.write_all(&self.data)?;
        file.flush()?;
        self.data.truncate(len);
        self.views.truncate(count);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padding_uses_nearest_chart_and_separate_emission_cutoff() {
        let n = 40;
        let mut map = vec![EMPTY; n * n];
        map[n + 1] = 4;
        map[n + 7] = 10;
        map[n * 7 + 7] = 3;
        let lookup = nearest(&map, n);
        // Stable ties between equidistant charts, horizontal and vertical.
        assert_eq!(lookup[n + 4], (4, true));
        assert_eq!(lookup[n * 4 + 7], (10, true));
        assert_eq!(lookup[n * 6 + 5], (3, true));
        assert_eq!(lookup[n * 7 + 13], (3, true));
        assert_eq!(lookup[n * 7 + 14], (3, false));
        assert_eq!(lookup[n * 7 + 23], (3, false));
        assert_eq!(lookup[n * 8 + 23], (EMPTY, false));
        assert_eq!(lookup[n - 1], (EMPTY, false));
    }
}
