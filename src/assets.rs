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
    normal: Texture,
    orm: Texture,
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

fn sample(im: &RgbImage, uv: Vec2) -> Vec3 {
    let (w, h) = im.dimensions();
    let p = (uv - uv.floor()) * Vec2::new(w as f32, h as f32);
    let x = p.x as u32 % w;
    let y = p.y as u32 % h;
    let t = p - p.floor();
    let pixel = |a, b| Vec3::from_array(im.get_pixel(a, b).0.map(|v| v as f32 / 255.));
    let row = |b| pixel(x, b).lerp(pixel((x + 1) % w, b), t.x);
    row(y).lerp(row((y + 1) % h), t.y)
}
pub fn luminance(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}
impl Plate {
    fn tri(&self, h: &Hit, im: &RgbImage, normal: bool) -> Vec3 {
        let p = h.p / self.tile;
        let w = h.n * h.n;
        let w = w * w;
        let w = w / w.element_sum().max(1e-6);
        let mut color = Vec3::ZERO;
        for (axis, uv) in [
            Vec2::new(p.z, p.y),
            Vec2::new(p.x, p.z),
            Vec2::new(p.x, p.y),
        ]
        .into_iter()
        .enumerate()
        {
            if w[axis] == 0. {
                continue;
            }
            let s = sample(im, uv);
            color += w[axis]
                * if !normal {
                    s
                } else {
                    let v = s * 2. - Vec3::ONE;
                    match axis {
                        0 => Vec3::new(0., v.y, v.x),
                        1 => Vec3::new(v.x, 0., v.y),
                        _ => Vec3::new(v.x, v.y, 0.),
                    }
                };
        }
        color
    }
    pub fn base(&self, h: &Hit) -> Option<Vec3> {
        self.albedo.as_ref().map(|im| self.tri(h, im, false))
    }
    pub fn slopes(&self, h: &Hit, r: &mut f32) -> Vec2 {
        if let Some(orm) = &self.orm {
            *r = (*r * (1. - self.rough_blend) + self.rough_blend * self.tri(h, orm, false).y)
                .clamp(0.06, 0.96);
        }
        self.normal
            .as_ref()
            .map(|im| h.project(self.tri(h, im, true) * self.normal_scale))
            .unwrap_or(Vec2::ZERO)
    }
}
