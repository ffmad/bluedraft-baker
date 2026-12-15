//! Evaluate layer masks and the displacement field in millimetres.
use crate::arithmetic::Arithmetic;
use crate::fields::{
    layout::{SampleCache, Taps},
    mix, Sampler,
};
use crate::recipe::{linear_rgb_for, Recipe};
use crate::weather::Substrate;
use anyhow::{ensure, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Default)]
pub struct Texel {
    pub albedo: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub height: f32,
}

impl Texel {
    fn add(&mut self, p: Self) {
        for (a, b) in self.albedo.iter_mut().zip(p.albedo) {
            *a += b;
        }
        self.roughness += p.roughness;
        self.metallic += p.metallic;
        self.height += p.height;
    }
    fn averaged(self, weight: f32) -> Self {
        Self {
            albedo: self.albedo.map(|x| x * weight),
            roughness: self.roughness * weight,
            metallic: self.metallic * weight,
            height: self.height * weight,
        }
    }
}

pub fn quantize(x: f32) -> u8 {
    (x.clamp(0., 1.) * 255.).round() as u8
}
pub fn srgb(x: f32) -> u8 {
    srgb_for(x, Arithmetic::Native)
}
pub fn srgb_for(x: f32, math: Arithmetic) -> u8 {
    let srgb = if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * math.pow(x, 1. / 2.4) - 0.055
    };
    quantize(srgb)
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub samples: u8,
    /// Streaming is a lossless encoding option. Absent on initial bundles.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub streamed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub only: Option<String>,
}

impl Settings {
    pub fn for_tile(resolution: usize, samples: u8, only: Option<String>) -> Self {
        Self {
            samples,
            only,
            streamed: resolution > 1024,
        }
    }
    pub fn validate(&self, r: &Recipe) -> Result<()> {
        ensure!(
            matches!(self.samples, 1 | 4 | 16),
            "samples must be 1, 4 or 16"
        );
        if let Some(id) = &self.only {
            ensure!(
                r.layers.iter().any(|l| &l.id == id),
                "unknown solo layer {id}"
            );
        }
        Ok(())
    }
}

struct Prepared {
    field: Sampler,
    color: Option<[f32; 3]>,
    mask: Option<usize>,
    cutouts: Vec<usize>,
    active: bool,
}

pub struct Surface {
    pub math: Arithmetic,
    pub size: usize,
    pub pixels: Vec<Texel>,
    // Interleaved to keep evaluation independent between pixels.
    pub masks: Vec<u8>,
    pub stride: usize,
    pub pixel_mm: f32,
}

pub fn render(r: &Recipe, settings: &Settings) -> Result<Surface> {
    render_rows(r, settings, 0, r.resolution)
}

// Keep sampling in global coordinates. This makes a band exactly equal to
// the same rows of the full render, including odd sizes and supersampling.
pub fn render_rows(r: &Recipe, settings: &Settings, first: usize, rows: usize) -> Result<Surface> {
    evaluate(r, settings, first, rows, None, &substrate(r, settings)?)
}
pub fn dye(r: &Recipe, settings: &Settings, warp: bool) -> Result<Surface> {
    evaluate(
        r,
        settings,
        0,
        r.resolution,
        Some(warp),
        &substrate(r, settings)?,
    )
}
pub fn substrate(r: &Recipe, settings: &Settings) -> Result<Substrate> {
    let Some(index) = r.layers.iter().position(|l| l.weather.is_some()) else {
        return Ok(Substrate::default());
    };
    r.validate()?;
    settings.validate(r)?;
    let mut bed = r.clone();
    bed.layers.truncate(index);
    let mut opts = settings.clone();
    opts.only = None;
    let n = bed.resolution;
    let stride = (262144 / n).clamp(32, 128);
    let mut z = Vec::with_capacity(n * n);
    for start in (0..n).step_by(stride) {
        let band = evaluate(
            &bed,
            &opts,
            start,
            stride.min(n - start),
            None,
            &Substrate::default(),
        )?;
        z.extend(band.pixels.into_iter().map(|p| p.height));
    }
    Ok(Substrate::new(r, z))
}
pub(crate) fn evaluate(
    r: &Recipe,
    settings: &Settings,
    first: usize,
    rows: usize,
    axis: Option<bool>,
    bed: &Substrate,
) -> Result<Surface> {
    ensure!(
        first <= r.resolution && rows > 0 && rows <= r.resolution - first,
        "invalid strip extent"
    );
    r.validate()?;
    settings.validate(r)?;
    let size = r.resolution;
    let scale = (settings.samples as f32).sqrt() as usize;
    let weight = 1. / settings.samples as f32;
    let inv = 1. / (size * scale) as f32;
    let base = Texel {
        albedo: linear_rgb_for(&r.base.albedo, r.math)?,
        roughness: r.base.roughness,
        metallic: r.base.metallic,
        height: 0.,
    };
    let specs: Vec<Prepared> = r
        .layers
        .iter()
        .map(|l| {
            Ok(Prepared {
                field: Sampler::for_layer(r, l, size * scale).on_axis(axis),
                color: l
                    .albedo
                    .as_deref()
                    .map(|c| linear_rgb_for(c, r.math))
                    .transpose()?,
                mask: l
                    .mask
                    .as_ref()
                    .and_then(|id| r.layers.iter().position(|layer| &layer.id == id)),
                cutouts: l
                    .cutouts
                    .iter()
                    .map(|id| {
                        r.layers
                            .iter()
                            .position(|a| &a.id == id)
                            .expect("validated cutout")
                    })
                    .collect(),
                active: settings.only.as_ref().is_none_or(|id| id == &l.id),
            })
        })
        .collect::<Result<_>>()?;
    let stride = specs.len().max(1);
    let mut pixels = vec![Texel::default(); size * rows];
    let mut masks = vec![0; size * rows * stride];
    pixels
        .par_chunks_mut(size)
        .zip(masks.par_chunks_mut(stride * size))
        .enumerate()
        .for_each(|(offset, (row, mask_row))| {
            let y = first + offset;
            let mut cache = SampleCache::default();
            let mut exposure = [1.; 32];
            for (x, (dst, out)) in row.iter_mut().zip(mask_row.chunks_mut(stride)).enumerate() {
                bed.weights(x, y, &mut exposure);
                let mut sum = Texel::default();
                let mut amounts = [0f32; 32];
                let mut contributions = [0f32; 32];
                for j in 0..scale {
                    for i in 0..scale {
                        let mut p = base;
                        cache.valid = 0;
                        let taps =
                            Taps::at(r.layout, x * scale + i, y * scale + j, size * scale, inv);
                        for (k, (l, op)) in r.layers.iter().zip(&specs).enumerate() {
                            let mut gate = op.mask.map_or(1., |idx| {
                                if l.invert_mask {
                                    1. - amounts[idx]
                                } else {
                                    amounts[idx]
                                }
                            });
                            for &k in &op.cutouts {
                                gate *= 1. - amounts[k];
                            }
                            gate *= exposure[k];
                            let alpha = (taps.layer(&op.field, &mut cache).clamp(0., 1.) * gate)
                                * l.opacity;
                            amounts[k] = alpha;
                            contributions[k] += alpha;
                            if !op.active {
                                continue;
                            }
                            if let Some(color) = op.color {
                                for (v, c) in p.albedo.iter_mut().zip(color) {
                                    *v = mix(*v, c, alpha);
                                }
                            }
                            if let Some(rough) = l.roughness {
                                p.roughness = mix(p.roughness, rough, alpha);
                            }
                            if let Some(metal) = l.metallic {
                                p.metallic = mix(p.metallic, metal, alpha);
                            }
                            p.height += alpha * l.relief_mm;
                        }
                        sum.add(p);
                    }
                }
                *dst = sum.averaged(weight);
                for (value, amount) in out.iter_mut().zip(contributions) {
                    *value = quantize(amount * weight);
                }
            }
        });
    Ok(Surface {
        math: r.math,
        size,
        pixels,
        masks,
        stride,
        pixel_mm: r.tile_mm / size as f32,
    })
}

impl Surface {
    pub fn height_range(&self) -> [f32; 2] {
        self.pixels
            .iter()
            .fold([f32::INFINITY, f32::NEG_INFINITY], |[lo, hi], p| {
                [lo.min(p.height), hi.max(p.height)]
            })
    }
    pub fn normal(&self, i: usize) -> [u8; 3] {
        normal_at(self.size, self.pixel_mm, i, |idx| self.pixels[idx].height)
    }
}
pub fn normal_at(n: usize, pixel_mm: f32, i: usize, height: impl Fn(usize) -> f32) -> [u8; 3] {
    let left = if i.is_multiple_of(n) {
        i + n - 1
    } else {
        i - 1
    };
    let right = if (i + 1).is_multiple_of(n) {
        i + 1 - n
    } else {
        i + 1
    };
    let up = if i < n { i + n * n - n } else { i - n };
    let down = if i + n >= n * n { i + n - n * n } else { i + n };
    // PNG row index increases downwards. OpenGL tangent Y points up.
    let x = height(left) - height(right);
    let y = height(down) - height(up);
    let z = 2. * pixel_mm;
    let f = 0.5 / (x * x + y * y + z * z).sqrt();
    [x, y, z].map(|c| quantize(0.5 + c * f))
}
