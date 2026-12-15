//! Portable bundles. The manifest is the completion marker. Every path in it
//! is derived from a validated role or layer id, never used as a free path.
mod stream;
use crate::{
    recipe::{Recipe, MANIFEST_FORMAT},
    surface::{quantize, render, srgb_for, Settings, Surface},
};
use anyhow::{ensure, Context, Result};
use png::{BitDepth, ColorType};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, io::Cursor, path::Path};

pub fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
pub(crate) fn json<T: Serialize>(v: &T) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(v)?;
    bytes.push(b'\n');
    Ok(bytes)
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FileRef {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}
impl FileRef {
    fn new(path: &str, data: &[u8]) -> Self {
        Self {
            path: path.to_owned(),
            sha256: sha(data),
            bytes: data.len() as u64,
        }
    }
}
#[derive(Serialize, Deserialize, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Map {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    pub channels: String,
    pub color_space: String,
    pub bits_per_channel: u8,
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub format: String,
    pub version: u32,
    pub generator: String,
    pub name: String,
    pub tile_mm: f32,
    pub resolution: usize,
    pub seed: u64,
    pub recipe: FileRef,
    pub settings: Settings,
    pub normal_convention: String,
    pub height_range_mm: [f32; 2],
    pub maps: BTreeMap<String, Map>,
    pub masks: BTreeMap<String, Map>,
}

#[derive(Clone, Copy, Debug)]
enum Role<'a> {
    Albedo,
    Roughness,
    Normal,
    Height,
    Orm,
    Mask(usize, &'a str),
}

impl<'a> Role<'a> {
    fn name(self) -> &'a str {
        match self {
            Self::Albedo => "albedo",
            Self::Roughness => "roughness",
            Self::Normal => "normal",
            Self::Height => "height",
            Self::Orm => "orm",
            Self::Mask(_, id) => id,
        }
    }
    fn path(self) -> String {
        match self {
            Self::Mask(_, id) => format!("masks/{id}.png"),
            _ => format!("{}.png", self.name()),
        }
    }
    fn layout(self) -> (ColorType, BitDepth) {
        match self {
            Self::Height => (ColorType::Grayscale, BitDepth::Sixteen),
            Self::Roughness | Self::Mask(..) => (ColorType::Grayscale, BitDepth::Eight),
            _ => (ColorType::Rgb, BitDepth::Eight),
        }
    }
    fn describe(self, data: &[u8]) -> Map {
        self.with_digest(sha(data), data.len() as u64)
    }
    fn with_digest(self, sha256: String, bytes: u64) -> Map {
        Map {
            path: self.path(),
            sha256,
            bytes,
            channels: match self {
                Self::Albedo => "RGB",
                Self::Normal => "XYZ",
                Self::Orm => "occlusion=1,roughness,metallic",
                Self::Height => "height",
                Self::Roughness => "roughness",
                Self::Mask(..) => "coverage",
            }
            .to_owned(),
            color_space: if matches!(self, Self::Albedo) {
                "srgb"
            } else {
                "linear"
            }
            .to_owned(),
            bits_per_channel: self.layout().1 as u8,
        }
    }
    fn raw(self, s: &Surface, [lo, hi]: [f32; 2]) -> Vec<u8> {
        use rayon::prelude::*;
        let (color, bits) = self.layout();
        let width = color.samples() * (bits as usize / 8);
        let mut raw = vec![0u8; s.pixels.len() * width];
        raw.par_chunks_exact_mut(width)
            .enumerate()
            .for_each(|(i, out)| {
                let p = s.pixels[i];
                match self {
                    Self::Albedo => out.copy_from_slice(&p.albedo.map(|x| srgb_for(x, s.math))),
                    Self::Orm => {
                        out.copy_from_slice(&[255, quantize(p.roughness), quantize(p.metallic)])
                    }
                    Self::Normal => out.copy_from_slice(&s.normal(i)),
                    Self::Roughness => out[0] = quantize(p.roughness),
                    Self::Height => {
                        let h = height_u16(p.height, [lo, hi]);
                        out.copy_from_slice(&h.to_be_bytes());
                    }
                    Self::Mask(k, _) => out[0] = s.masks[i * s.stride + k],
                }
            });
        raw
    }
    fn writer<W: std::io::Write>(self, w: W, n: usize) -> Result<png::Writer<W>> {
        let (color, bits) = self.layout();
        let mut encoder = png::Encoder::new(w, n as u32, n as u32);
        encoder.set_color(color);
        encoder.set_depth(bits);
        if matches!(self, Self::Albedo) {
            encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        } else {
            encoder.set_source_gamma(png::ScaledFloat::new(1.0));
        }
        encoder.set_compression(png::Compression::Fast);
        Ok(encoder.write_header()?)
    }
    fn encode(self, s: &Surface, range: [f32; 2]) -> Result<Vec<u8>> {
        let raw = self.raw(s, range);
        let mut bytes = Vec::new();
        let mut writer = self.writer(&mut bytes, s.size)?;
        writer.write_image_data(&raw)?;
        writer.finish()?;
        Ok(bytes)
    }
}

pub fn dye_images(s: &Surface) -> Result<[Vec<u8>; 2]> {
    Ok([
        Role::Albedo.encode(s, [0., 0.])?,
        Role::Orm.encode(s, [0., 0.])?,
    ])
}

fn height_u16(value: f32, [lo, hi]: [f32; 2]) -> u16 {
    if hi > lo {
        ((value - lo) / (hi - lo) * 65535.).round() as u16
    } else {
        0
    }
}

fn roles(r: &Recipe) -> impl Iterator<Item = Role<'_>> {
    [
        Role::Albedo,
        Role::Normal,
        Role::Roughness,
        Role::Height,
        Role::Orm,
    ]
    .into_iter()
    .chain(
        r.layers
            .iter()
            .enumerate()
            .map(|(i, l)| Role::Mask(i, &l.id)),
    )
}

fn emit(r: &Recipe, settings: &Settings, dir: Option<&Path>) -> Result<Manifest> {
    let write = |name: &str, data: &[u8]| -> Result<()> {
        if let Some(dir) = dir {
            fs::write(dir.join(name), data).with_context(|| format!("writing {name}"))?;
        }
        Ok(())
    };
    emit_with(r, settings, dir, write)
}

pub(crate) fn emit_with(
    r: &Recipe,
    settings: &Settings,
    dir: Option<&Path>,
    mut write: impl FnMut(&str, &[u8]) -> Result<()>,
) -> Result<Manifest> {
    r.validate()?;
    settings.validate(r)?;
    let recipe = json(r)?;
    write("recipe.json", &recipe)?;
    let (height_range_mm, entries) = if settings.streamed {
        stream::emit(r, settings, dir)?
    } else {
        let s = render(r, settings)?;
        let range = s.height_range();
        let mut entries = Vec::new();
        for role in roles(r) {
            let data = role.encode(&s, range)?;
            write(&role.path(), &data)?;
            entries.push(role.describe(&data));
        }
        (range, entries)
    };
    let mut maps = BTreeMap::new();
    let mut masks = BTreeMap::new();
    for (role, entry) in roles(r).zip(entries) {
        let list = match role {
            Role::Mask(..) => &mut masks,
            _ => &mut maps,
        };
        list.insert(role.name().to_owned(), entry);
    }
    Ok(Manifest {
        format: MANIFEST_FORMAT.into(),
        version: 1,
        generator: format!("{} {}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION")),
        name: r.name.clone(),
        tile_mm: r.tile_mm,
        resolution: r.resolution,
        seed: r.seed,
        recipe: FileRef::new("recipe.json", &recipe),
        settings: settings.clone(),
        height_range_mm,
        normal_convention: "OpenGL +Y".into(),
        maps,
        masks,
    })
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn browser(
    r: &Recipe,
    settings: &Settings,
    pngs: bool,
    mut put: impl FnMut(&str, &[u8]) -> Result<()>,
) -> Result<[f32; 2]> {
    ensure!(!settings.streamed, "browser output must fit in memory");
    if pngs {
        let m = emit_with(r, settings, None, &mut put)?;
        put("manifest.json", &json(&m)?)?;
        Ok(m.height_range_mm)
    } else {
        let s = render(r, settings)?;
        let range = s.height_range();
        for role in roles(r) {
            put(&role.path(), &role.raw(&s, range))?;
        }
        Ok(range)
    }
}

/// Run through the same encoders and hash every byte, writing no files.
pub fn measure(r: &Recipe, settings: &Settings) -> Result<(Manifest, u64, String)> {
    let m = emit(r, settings, None)?;
    let doc = json(&m)?;
    let size = doc.len() as u64
        + m.recipe.bytes
        + m.maps
            .values()
            .chain(m.masks.values())
            .map(|m| m.bytes)
            .sum::<u64>();
    Ok((m, size, sha(&doc)))
}

pub fn export(r: &Recipe, settings: &Settings, dir: &Path) -> Result<Manifest> {
    r.validate()?;
    settings.validate(r)?;
    if let Some(p) = dir.parent() {
        fs::create_dir_all(p)?;
    }
    fs::create_dir(dir)
        .with_context(|| format!("choose a fresh output directory ({})", dir.display()))?;
    let save = || -> Result<Manifest> {
        if !r.layers.is_empty() {
            fs::create_dir(dir.join("masks"))?;
        }
        let m = emit(r, settings, Some(dir))?;
        fs::write(dir.join("manifest.tmp"), json(&m)?)?;
        fs::rename(dir.join("manifest.tmp"), dir.join("manifest.json"))?;
        Ok(m)
    };
    let result = save();
    if result.is_err() {
        // Only remove the files this attempt could have created.
        for role in roles(r) {
            let _ = fs::remove_file(dir.join(role.path()));
        }
        for name in ["recipe.json", "manifest.tmp"] {
            let _ = fs::remove_file(dir.join(name));
        }
        let _ = fs::remove_dir(dir.join("masks"));
        let _ = fs::remove_dir(dir);
    }
    result
}

fn file(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let meta = fs::symlink_metadata(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        meta.is_file() && meta.len() <= limit,
        "{} must be a regular file under {limit} bytes",
        path.display()
    );
    Ok(fs::read(path)?)
}

pub fn read_recipe(path: &Path) -> Result<Recipe> {
    let r: Recipe = serde_json::from_slice(&file(path, 1 << 20)?)
        .with_context(|| format!("parsing {}", path.display()))?;
    r.validate()?;
    Ok(r)
}

pub fn verify(dir: &Path, rerender: bool) -> Result<Manifest> {
    verify_with(dir, rerender, |_, _, _| Ok(()))
}

pub fn verify_with(
    dir: &Path,
    rerender: bool,
    mut visit: impl FnMut(&Recipe, &str, &[u8]) -> Result<()>,
) -> Result<Manifest> {
    verify_maps(dir, rerender, |r, _, name, raw| visit(r, name, raw))
}

/// A single integrity-checked read. Order is albedo → normal → roughness →
/// height → ORM → masks in recipe order. Callers must not publish until Ok.
pub fn verify_maps(
    dir: &Path,
    rerender: bool,
    mut visit: impl FnMut(&Recipe, &Manifest, &str, &[u8]) -> Result<()>,
) -> Result<Manifest> {
    let m: Manifest = serde_json::from_slice(&file(&dir.join("manifest.json"), 1 << 20)?)?;
    ensure!(
        m.format == MANIFEST_FORMAT && m.version == 1,
        "unsupported manifest"
    );
    let bytes = file(&dir.join("recipe.json"), 1 << 20)?;
    ensure!(
        m.recipe == FileRef::new("recipe.json", &bytes),
        "recipe path, length or SHA-256 mismatch"
    );
    let r: Recipe = serde_json::from_slice(&bytes)?;
    r.validate()?;
    m.settings.validate(&r)?;
    ensure!(
        m.name == r.name
            && m.seed == r.seed
            && m.tile_mm == r.tile_mm
            && m.resolution == r.resolution,
        "manifest/recipe mismatch"
    );
    ensure!(
        m.normal_convention == "OpenGL +Y",
        "incorrect normal convention"
    );
    ensure!(
        m.height_range_mm[0] <= m.height_range_mm[1],
        "invalid height range"
    );
    ensure!(
        m.maps.len() == 5 && m.masks.len() == r.layers.len(),
        "wrong map count"
    );
    if !r.layers.is_empty() {
        ensure!(
            fs::symlink_metadata(dir.join("masks"))?.is_dir(),
            "expected regular masks directory"
        );
    }
    let n = r.resolution;
    for role in roles(&r) {
        let entries = match role {
            Role::Mask(..) => &m.masks,
            _ => &m.maps,
        };
        let entry = entries
            .get(role.name())
            .with_context(|| format!("missing {}", role.path()))?;
        let data = file(&dir.join(role.path()), (4 * n * n + 65536) as u64)?;
        ensure!(
            *entry == role.describe(&data),
            "metadata or SHA-256 mismatch for {}",
            role.path()
        );
        let mut reader = png::Decoder::new(Cursor::new(&data)).read_info()?;
        let info = reader.info();
        ensure!(
            info.width == n as u32
                && info.height == n as u32
                && (info.color_type, info.bit_depth) == role.layout(),
            "incorrect layout for {}",
            role.path()
        );
        ensure!(info.animation_control.is_none(), "unexpected APNG");
        let mut raw = vec![0; reader.output_buffer_size().context("oversize PNG")?];
        reader.next_frame(&mut raw)?;
        reader.finish()?;
        visit(&r, &m, &entry.path, &raw)?;
    }
    if rerender {
        reproduce(&m, &r)?;
    }
    Ok(m)
}

pub fn reproduce(m: &Manifest, r: &Recipe) -> Result<()> {
    let mut fresh = emit(r, &m.settings, None)?;
    fresh.generator.clone_from(&m.generator);
    ensure!(
        fresh == *m,
        "re-generated maps or physical range differ from this bundle"
    );
    Ok(())
}
