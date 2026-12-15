//! Material plates travel inside the binary. User-supplied maps continue
//! to resolve relative to the recipe directory.
use crate::config::Options;
use crate::raster::Hit;
use anyhow::{bail, ensure, Context, Result};
use glam::{Vec2, Vec3};
use image::RgbImage;
use serde_json::Value as V;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

pub const BUILTINS: [&str; 2] = ["micro_pbt_polymer", "beadblasted_magnesium"];
macro_rules! plates {
    ($name:literal) => {
        [
            include_bytes!(concat!("../assets/plates/", $name, "/albedo.png")).as_slice(),
            include_bytes!(concat!("../assets/plates/", $name, "/normal.png")).as_slice(),
            include_bytes!(concat!("../assets/plates/", $name, "/orm.png")).as_slice(),
        ]
    };
}
fn embedded(name: &str) -> Result<[&'static [u8]; 3]> {
    Ok(match name {
        "micro_pbt_polymer" => plates!("micro_pbt_polymer"),
        "beadblasted_magnesium" => plates!("beadblasted_magnesium"),
        _ => bail!("Unknown built-in material {name:?}"),
    })
}
pub struct Library<'a> {
    base: &'a Path,
    images: HashMap<PathBuf, Arc<RgbImage>>,
}
type Texture = Option<Arc<RgbImage>>;
pub struct Plate {
    pub albedo: Texture,
    pub(crate) normal: Texture,
    pub(crate) orm: Texture,
    pub grain: bool,
    pub blend: f32,
    tile: f32,
    normal_scale: f32,
    rough_blend: f32,
}
impl<'a> Library<'a> {
    pub fn new(base: &'a Path) -> Self {
        Self {
            base,
            images: HashMap::new(),
        }
    }
    pub fn load(&mut self, cfg: &V) -> Result<Option<Plate>> {
        if cfg.is_null() {
            return Ok(None);
        }
        ensure!(cfg.is_object(), "Expected a plate object");
        let mut sources: [Option<PathBuf>; 3] = Default::default();
        let mut builtin = None;
        if let Some(dir) = cfg["dir"].as_str() {
            let path = self.base.join(dir);
            let legacy = path.parent().is_some_and(|p| p.ends_with("baker/plates"));
            if let Some(n) = dir.strip_prefix("builtin:") {
                builtin = Some((n, embedded(n)?));
            } else if !path.is_dir() && legacy {
                let name = dir.rsplit('/').next().unwrap_or("");
                builtin = Some((name, embedded(name)?));
            } else {
                let mut entries: Vec<_> = std::fs::read_dir(&path)
                    .with_context(|| format!("Reading material {path:?}"))?
                    .collect::<std::io::Result<Vec<_>>>()?;
                entries.sort_by_key(|e| e.file_name());
                for entry in entries {
                    let file = entry.path();
                    let lo = entry.file_name().to_string_lossy().to_lowercase();
                    if !file.is_file()
                        || ![".png", ".jpg", ".jpeg", ".webp"]
                            .iter()
                            .any(|ext| lo.ends_with(ext))
                    {
                        continue;
                    }
                    for (idx, names) in [
                        &["albedo", "basecolor", "diffuse"][..],
                        &["normal", "nrm"],
                        &["orm", "metalrough", "roughness"],
                    ]
                    .iter()
                    .enumerate()
                    {
                        if sources[idx].is_none() && names.iter().any(|s| lo.contains(s)) {
                            sources[idx] = Some(file);
                            break;
                        }
                    }
                }
            }
        }
        let mut maps: [Texture; 3] = Default::default();
        for (i, channel) in ["albedo", "normal", "orm"].iter().enumerate() {
            let (key, bytes) = if let Some(path) = cfg[*channel].as_str() {
                (self.base.join(path), None)
            } else if let Some(path) = sources[i].take() {
                (path, None)
            } else if let Some((name, imgs)) = builtin {
                (
                    PathBuf::from(format!("builtin:{name}/{channel}")),
                    Some(imgs[i]),
                )
            } else {
                continue;
            };
            let texture = if let Some(map) = self.images.get(&key) {
                map.clone()
            } else {
                let im = if let Some(data) = bytes {
                    image::load_from_memory(data)?
                } else {
                    image::open(&key).with_context(|| format!("Loading material map {key:?}"))?
                };
                let texture = Arc::new(im.into_rgb8());
                self.images.insert(key, texture.clone());
                texture
            };
            maps[i] = Some(texture);
        }
        let [albedo, normal, orm] = maps;
        ensure!(
            albedo.is_some() || normal.is_some() || orm.is_some(),
            "No material maps found in {:?}",
            cfg["dir"]
        );
        Ok(Some(Plate {
            albedo,
            normal,
            orm,
            tile: cfg.num("tile_m", 0.85).max(0.001),
            blend: cfg.num("albedo_blend", 0.40),
            grain: cfg["albedo_mode"] == "grain_multiply",
            normal_scale: cfg.num("normal_scale", 0.50),
            rough_blend: cfg.num("rough_blend", 0.55),
        }))
    }
}

#[inline]
fn sample_coords(w: usize, h: usize, uv: Vec2) -> (usize, usize, usize, usize, f32, f32) {
    let p = (uv - uv.floor()) * Vec2::new(w as f32, h as f32);
    let mut x = p.x as usize;
    if x >= w {
        x %= w;
    }
    let mut y = p.y as usize;
    if y >= h {
        y %= h;
    }
    let x1 = if x + 1 < w { x + 1 } else { 0 };
    let y1 = if y + 1 < h { y + 1 } else { 0 };
    let t = p - p.floor();
    (x, y, x1, y1, t.x, t.y)
}

#[inline]
fn sample(im: &RgbImage, uv: Vec2) -> Vec3 {
    let w = im.width() as usize;
    let h = im.height() as usize;
    let (x, y, x1, y1, tx, ty) = sample_coords(w, h, uv);
    let raw = im.as_raw();
    let r0 = y * w;
    let r1 = y1 * w;
    let pixel = |idx3: usize| {
        Vec3::new(
            raw[idx3] as f32 / 255.,
            raw[idx3 + 1] as f32 / 255.,
            raw[idx3 + 2] as f32 / 255.,
        )
    };
    let row0 = pixel((r0 + x) * 3).lerp(pixel((r0 + x1) * 3), tx);
    let row1 = pixel((r1 + x) * 3).lerp(pixel((r1 + x1) * 3), tx);
    row0.lerp(row1, ty)
}

#[inline]
fn sample_g(im: &RgbImage, uv: Vec2) -> f32 {
    let w = im.width() as usize;
    let h = im.height() as usize;
    let (x, y, x1, y1, tx, ty) = sample_coords(w, h, uv);
    let raw = im.as_raw();
    let r0 = y * w;
    let r1 = y1 * w;
    let g00 = raw[(r0 + x) * 3 + 1] as f32 / 255.;
    let g10 = raw[(r0 + x1) * 3 + 1] as f32 / 255.;
    let g01 = raw[(r1 + x) * 3 + 1] as f32 / 255.;
    let g11 = raw[(r1 + x1) * 3 + 1] as f32 / 255.;
    let row0 = g00 + (g10 - g00) * tx;
    let row1 = g01 + (g11 - g01) * tx;
    row0 + (row1 - row0) * ty
}

pub fn luminance(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}
impl Plate {
    #[inline]
    fn tri_basis(&self, pos: Vec3, nrm: Vec3) -> ([Vec2; 3], Vec3) {
        let p = pos / self.tile;
        let w = nrm * nrm;
        let w = w * w;
        let w = w / w.element_sum().max(1e-6);
        (
            [
                Vec2::new(p.z, p.y),
                Vec2::new(p.x, p.z),
                Vec2::new(p.x, p.y),
            ],
            w,
        )
    }
    #[inline]
    fn tri_rgb(uvs: [Vec2; 3], w: Vec3, im: &RgbImage) -> Vec3 {
        let mut color = Vec3::ZERO;
        for axis in 0..3 {
            let wa = w[axis];
            if wa == 0. {
                continue;
            }
            color += wa * sample(im, uvs[axis]);
        }
        color
    }
    #[inline]
    fn tri_g(uvs: [Vec2; 3], w: Vec3, im: &RgbImage) -> f32 {
        let mut g = 0.0f32;
        for axis in 0..3 {
            let wa = w[axis];
            if wa == 0. {
                continue;
            }
            g += wa * sample_g(im, uvs[axis]);
        }
        g
    }
    #[inline]
    fn tri_normal(uvs: [Vec2; 3], w: Vec3, im: &RgbImage) -> Vec3 {
        let mut color = Vec3::ZERO;
        for axis in 0..3 {
            let wa = w[axis];
            if wa == 0. {
                continue;
            }
            let v = sample(im, uvs[axis]) * 2. - Vec3::ONE;
            color += wa
                * match axis {
                    0 => Vec3::new(0., v.y, v.x),
                    1 => Vec3::new(v.x, 0., v.y),
                    _ => Vec3::new(v.x, v.y, 0.),
                };
        }
        color
    }
    #[inline]
    pub fn base_pn(&self, pos: Vec3, nrm: Vec3) -> Option<Vec3> {
        let im = self.albedo.as_ref()?;
        let (uvs, w) = self.tri_basis(pos, nrm);
        Some(Self::tri_rgb(uvs, w, im))
    }
    #[inline]
    pub fn sample_all(&self, h: &Hit, rough: &mut f32) -> (Option<Vec3>, Vec2) {
        let (uvs, w) = self.tri_basis(h.p, h.n);
        let albedo = self.albedo.as_ref().map(|im| Self::tri_rgb(uvs, w, im));
        if let Some(orm) = &self.orm {
            *rough = (*rough * (1. - self.rough_blend)
                + self.rough_blend * Self::tri_g(uvs, w, orm))
            .clamp(0.06, 0.96);
        }
        let slope = self
            .normal
            .as_ref()
            .map(|im| h.project(Self::tri_normal(uvs, w, im) * self.normal_scale))
            .unwrap_or(Vec2::ZERO);
        (albedo, slope)
    }
}
