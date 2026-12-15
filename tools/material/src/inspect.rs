//! Offline surface inspection. Embed only a bounded preview of the verified maps.
//! Raw fields are separate from exported masks to allow edits through a zero gate.
use crate::{
    audit,
    fields::Sampler,
    recipe::Recipe,
    surface::{quantize, srgb},
};
use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use flate2::{write::ZlibEncoder, Compression};
use rayon::prelude::*;
use std::{collections::BTreeMap, fs, io::Write, path::Path};

/// Deterministic box reduction. Each source pixel contributes once. Height stays
/// big-endian u16. sRGB colour is averaged as linear light, not as byte values.
pub(crate) fn reduce(raw: &[u8], path: &str, src: usize, dst: usize) -> Vec<u8> {
    if src == dst {
        return raw.to_vec();
    }
    let channels = raw.len() / (src * src);
    let height = path == "height.png";
    let albedo = path == "albedo.png";
    let linear: [f32; 256] = std::array::from_fn(|i| {
        let x = i as f32 / 255.;
        if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    });
    let mut out = vec![0; dst * dst * channels];
    out.par_chunks_exact_mut(dst * channels)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, data) in row.chunks_exact_mut(channels).enumerate() {
                let mut sum = [0f32; 3];
                let mut count = 0.;
                for j in y * src / dst..(y + 1) * src / dst {
                    for i in x * src / dst..(x + 1) * src / dst {
                        let p = &raw[(j * src + i) * channels..];
                        if height {
                            sum[0] += u16::from_be_bytes([p[0], p[1]]) as f32;
                        } else {
                            for k in 0..channels {
                                sum[k] += if albedo {
                                    linear[p[k] as usize]
                                } else {
                                    p[k] as f32
                                };
                            }
                        }
                        count += 1.;
                    }
                }
                if height {
                    data.copy_from_slice(&((sum[0] / count).round() as u16).to_be_bytes());
                } else {
                    for (slot, v) in data.iter_mut().zip(sum) {
                        *slot = if albedo {
                            srgb(v / count)
                        } else {
                            (v / count).round() as u8
                        };
                    }
                }
            }
        });
    out
}

fn field(r: &Recipe, k: usize, size: usize, samples: u8) -> Vec<u8> {
    // The inspector is a draft editor. A preview uses at most a 2x2 footprint.
    let scale = if samples == 1 && r.resolution == size {
        1
    } else {
        2
    };
    let l = &r.layers[k];
    let s = Sampler::for_layer(r, l, size * scale);
    let inv = 1. / (size * scale) as f32;
    (0..size * size)
        .into_par_iter()
        .map(|i| {
            let mut sum = 0.;
            for y in 0..scale {
                for x in 0..scale {
                    sum += crate::fields::layout::Taps::at(
                        r.layout,
                        i % size * scale + x,
                        i / size * scale + y,
                        size * scale,
                        inv,
                    )
                    .sample(&s)
                    .clamp(0., 1.);
                }
            }
            quantize(sum / (scale * scale) as f32)
        })
        .collect()
}

fn pack(raw: &[u8]) -> Result<String> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(raw)?;
    Ok(STANDARD.encode(enc.finish()?))
}

pub fn write(dir: &Path, out: &Path, limit: usize) -> Result<()> {
    ensure!(
        (16..=768).contains(&limit),
        "preview size must be 16..=768 px"
    );
    ensure!(
        out.extension().is_some_and(|s| s == "html"),
        "choose an .html output"
    );
    ensure!(!out.exists(), "choose a new file");
    let mut maps = BTreeMap::new();
    let mut recipe = None;
    let (m, audit) = audit::inspect_with(dir, |r, path, raw| {
        if recipe.is_none() {
            recipe = Some(r.clone());
        }
        if path != "roughness.png" {
            // ORM contains the same roughness bytes.
            let bytes = reduce(raw, path, r.resolution, r.resolution.min(limit));
            maps.insert(path.to_string(), pack(&bytes)?);
        }
        Ok(())
    })?;
    let r = recipe.context("empty bundle")?;
    let size = m.resolution.min(limit);
    for (idx, l) in r.layers.iter().enumerate() {
        maps.insert(
            format!("field/{}", l.id),
            pack(&field(&r, idx, size, m.settings.samples))?,
        );
    }
    // Serialize f32 values directly, avoiding long promoted f64 decimals in the editor.
    #[derive(serde::Serialize)]
    struct Payload {
        recipe: Recipe,
        source: String,
        audit: serde_json::Value,
        settings: crate::surface::Settings,
        height: [f32; 2],
        grid: usize,
        maps: BTreeMap<String, String>,
    }
    let payload = serde_json::to_string(&Payload {
        recipe: r,
        source: m.recipe.sha256,
        audit,
        settings: m.settings,
        height: m.height_range_mm,
        grid: size,
        maps,
    })?
    .replace('<', "\\u003c");
    let doc = include_str!("inspect.html")
        .replace("/* STYLE */", include_str!("inspect.css"))
        .replace("/* STUDIO */", include_str!("studio.js"))
        .replace("/* INSPECTOR */", include_str!("inspect.js"))
        .replace("/* DEPTH */", include_str!("relief.js"))
        .replace("/* WEATHER */", include_str!("weather.js"))
        .replace("/* DATA */", &payload);
    if let Some(p) = out.parent() {
        fs::create_dir_all(p)?;
    }
    let mut file = fs::File::create_new(out).context("choose a fresh .html file")?;
    if let Err(e) = file.write_all(doc.as_bytes()).and_then(|_| file.flush()) {
        drop(file);
        let _ = fs::remove_file(out);
        return Err(e.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reduction_preserves_physical_height_and_gamma() {
        let a = reduce(
            &[0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255],
            "albedo.png",
            2,
            1,
        );
        assert_eq!(a, [188, 188, 188]);
        let h = reduce(&[0, 1, 0, 2, 1, 1, 1, 2], "height.png", 2, 1);
        assert_eq!(h, [0, 130]);
        let m = reduce(&[0, 1, 254, 255], "masks/p.png", 2, 1);
        assert_eq!(m, [128]);
    }
}
