//! Independent, read-only measurements of final PNGs. Integrity and physical
//! contradictions can fail a bundle. Edge statistics are review hints only.
use crate::bundle;
use anyhow::{ensure, Result};
use serde_json::{json, Value};
use std::path::Path;

fn word(raw: &[u8], i: usize) -> u16 {
    u16::from_be_bytes([raw[2 * i], raw[2 * i + 1]])
}

#[derive(Default)]
struct Histogram {
    bins: Vec<u32>,
    sum: u64,
    sum2: u64,
    n: u64,
}
impl Histogram {
    fn new() -> Self {
        Self {
            bins: vec![0; 256],
            ..Default::default()
        }
    }
    fn add(&mut self, x: u8) {
        self.bins[x as usize] += 1;
        let x = u64::from(x);
        self.sum += x;
        self.sum2 += x * x;
        self.n += 1;
    }
    fn percentile(&self, p: u64) -> u8 {
        let mut count = 0;
        for (i, &n) in self.bins.iter().enumerate() {
            count += n as u64;
            if count > 0 && count * 100 >= p * self.n {
                return i as u8;
            }
        }
        255
    }
    fn describe(&self) -> Value {
        let n = self.n as f64;
        let mean = self.sum as f64 / n;
        json!({"mean":mean,"stddev":(self.sum2 as f64/n-mean*mean).max(0.).sqrt(),
        "min":self.percentile(0),"p05":self.percentile(5),"median":self.percentile(50),
        "p95":self.percentile(95),"max":self.percentile(100),
        "zero_fraction":self.bins[0] as f64/n,"full_fraction":self.bins[255] as f64/n})
    }
}

fn axis(cuts: &mut [u64], scale: f64) -> (Value, bool) {
    // Compare the join to ALL same-direction one-pixel steps. The two
    // outer columns are adjacent texel centers, not the same coordinate.
    let (join, interior) = cuts.split_first_mut().unwrap();
    let wrap = *join as f64 * scale;
    let mean = interior.iter().sum::<u64>() as f64 / (interior.len() as f64) * scale;
    interior.sort_unstable();
    let p99 = interior[((interior.len() - 1) * 99).div_ceil(100)] as f64 * scale;
    let review = wrap > (mean * 2.5).max(p99 * 1.25) + 1.;
    (
        json!({"join":wrap,"interior_mean":mean,"interior_p99":p99,"review":review}),
        review,
    )
}

fn steps(n: usize, levels: f64, delta: impl Fn(usize, usize) -> u64) -> (Value, bool) {
    let mut x = vec![0; n];
    let mut y = vec![0; n];
    for (row, b) in y.iter_mut().enumerate() {
        let north = ((row + n - 1) % n) * n;
        let mut west = row * n + n - 1;
        for (col, a) in x.iter_mut().enumerate() {
            let i = row * n + col;
            *a += delta(i, west);
            *b += delta(i, north + col);
            west = i;
        }
    }
    let scale = 255. / (levels * n as f64);
    let (u, ru) = axis(&mut x, scale);
    let (v, rv) = axis(&mut y, scale);
    (json!({"u":u,"v":v}), ru || rv)
}

fn edge_report(n: usize, path: &str, raw: &[u8]) -> (Value, bool) {
    if path == "height.png" {
        steps(n, 65535., |i, j| {
            u64::from(word(raw, i).abs_diff(word(raw, j)))
        })
    } else if raw.len() == n * n {
        steps(n, 255., |i, j| u64::from(raw[i].abs_diff(raw[j])))
    } else {
        steps(n, 765., |i, j| {
            (0..3)
                .map(|k| u64::from(raw[3 * i + k].abs_diff(raw[3 * j + k])))
                .sum()
        })
    }
}

fn normal_check(n: usize, tile: f64, span: f64, height: &[u8], normals: &[u8]) -> (Value, usize) {
    let pitch = tile / n as f64;
    let step = span / 65535.;
    // Half a u16 step at either endpoint. Unit vector normalization has
    // Lipschitz bound 1 for slopes before normalization with Z fixed at 1.
    let tolerance = 3f64.sqrt() / 255. + (step + span * 2e-6) / (2f64.sqrt() * pitch) + 2e-6;
    let mut peak = 0f64;
    let mut sum = 0f64;
    let mut bad = 0;
    let mut length = 0f64;
    let mut steep = 0;
    let mut flipped = 0;
    for (i, c) in normals.as_chunks::<3>().0.iter().enumerate() {
        let row = i / n;
        let col = i % n;
        let q = |x, y| f64::from(word(height, y * n + x));
        let dx = (q((col + n - 1) % n, row) - q((col + 1) % n, row)) * step / (pitch * 2.);
        // Image rows grow down. Positive tangent Y points up.
        let dy = (q(col, (row + 1) % n) - q(col, (row + n - 1) % n)) * step / (pitch * 2.);
        let len = (dx * dx + dy * dy + 1.).sqrt();
        let expected = [dx / len, dy / len, 1. / len];
        let observe = |channel: u8| f64::from(channel) / 127.5 - 1.;
        let v = [observe(c[0]), observe(c[1]), observe(c[2])];
        let length_delta = ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() - 1.).abs();
        length = length.max(length_delta);
        let err = |sign: f64| {
            ((v[0] - expected[0]).powi(2)
                + (v[1] * sign - expected[1]).powi(2)
                + (v[2] - expected[2]).powi(2))
            .sqrt()
        };
        let e = err(1.);
        if e > tolerance || length_delta > 3f64.sqrt() / 255. + 2e-6 || c[2] < 127 {
            bad += 1;
            if err(-1.) <= tolerance {
                flipped += 1;
            }
        }
        peak = peak.max(e);
        sum += e;
        if len > 2f64.sqrt() {
            steep += 1;
        }
    }
    (
        json!({"mean_vector_error":sum/(n*n) as f64,"max_vector_error":peak,
    "max_length_error":length,"vector_tolerance":tolerance,
    "out_of_bounds_texels":bad,"would_match_if_green_flipped":flipped,
    "steeper_than_45deg_fraction":steep as f64/(n*n) as f64,
    "limited_by_height_precision":tolerance>0.05}),
        bad,
    )
}

pub fn inspect(dir: &Path) -> Result<Value> {
    Ok(inspect_with(dir, |_, _, _| Ok(()))?.1)
}

pub fn inspect_with(
    dir: &Path,
    mut visit: impl FnMut(&crate::recipe::Recipe, &str, &[u8]) -> Result<()>,
) -> Result<(bundle::Manifest, Value)> {
    let mut errors = Vec::new();
    let mut review = Vec::new();
    let mut edges = json!({});
    let mut hist = json!({});
    let mut masks = json!({});
    let mut normal_data = vec![];
    let mut rough = vec![];
    let mut normal = json!({});
    let mut residual = vec![];
    let mut abs_sum = 0f64;
    let mut orm_bad = 0;
    let mut height_extrema = [u16::MAX, 0u16];
    let m = bundle::verify_maps(dir, false, |r, m, name, raw| {
        visit(r, name, raw)?;
        let n = m.resolution;
        let (edge, suspect) = edge_report(n, name, raw);
        edges[name] = edge;
        if suspect {
            review.push(format!("Inspect the tile join on {name}"));
        }
        match name {
            "albedo.png" => {
                let mut luma = Histogram::new();
                let mut rgb = [0u64; 3];
                for c in raw.as_chunks::<3>().0 {
                    for i in 0..3 {
                        rgb[i] += u64::from(c[i]);
                    }
                    luma.add(
                        ((2126 * c[0] as u32 + 7152 * c[1] as u32 + 722 * c[2] as u32 + 5000)
                            / 10000) as u8,
                    );
                }
                hist["albedo_mean_srgb"] = json!(rgb.map(|x| x as f64 / (n * n) as f64));
                hist["albedo_luma"] = luma.describe();
                hist["periodicity"] = crate::period::report(n, f64::from(m.tile_mm), raw);
            }
            "normal.png" => normal_data.extend_from_slice(raw),
            "roughness.png" => {
                rough.extend_from_slice(raw);
                let mut h = Histogram::new();
                for x in raw {
                    h.add(*x);
                }
                hist["roughness"] = h.describe();
            }
            "height.png" => {
                let [lo, hi] = m.height_range_mm.map(f64::from);
                ensure!(
                    lo.is_finite() && hi.is_finite(),
                    "non-finite physical range"
                );
                let (details, count) =
                    normal_check(n, f64::from(m.tile_mm), hi - lo, raw, &normal_data);
                normal = details;
                drop(std::mem::take(&mut normal_data));
                if count > 0 {
                    errors.push(format!(
                        "{count} normals disagree with height or have invalid length or Z"
                    ));
                }
                if normal["limited_by_height_precision"] == true {
                    review
                        .push("Height quantization permits large normal discrepancies".to_string());
                }
                residual.reserve_exact(n * n);
                for i in 0..n * n {
                    let h = word(raw, i);
                    height_extrema[0] = h.min(height_extrema[0]);
                    height_extrema[1] = h.max(height_extrema[1]);
                    residual.push((lo + f64::from(h) / 65535. * (hi - lo)) as f32);
                }
                if height_extrema != [0, if hi > lo { 65535 } else { 0 }] {
                    errors.push("Height encoding does not span the stated range".to_string());
                }
            }
            "orm.png" => {
                let mut h = Histogram::new();
                for (c, s) in raw.as_chunks::<3>().0.iter().zip(&rough) {
                    if c[0] != 255 || c[1] != *s {
                        orm_bad += 1;
                    }
                    h.add(c[2]);
                }
                hist["metallic"] = h.describe();
                drop(std::mem::take(&mut rough));
            }
            path => {
                let id = path.trim_start_matches("masks/").trim_end_matches(".png");
                let layer = r
                    .layers
                    .iter()
                    .find(|l| l.id == id)
                    .expect("verified mask id");
                let mut h = Histogram::new();
                let active = m.settings.only.as_deref().is_none_or(|key| key == id);
                let mut beyond = 0usize;
                for (x, mm) in raw.iter().zip(&mut residual) {
                    h.add(*x);
                    if f32::from(*x) > layer.opacity * 255. + 0.501 {
                        beyond += 1;
                    }
                    if active {
                        *mm -= f32::from(*x) / 255. * layer.relief_mm;
                    }
                }
                if beyond > 0 {
                    errors.push(format!(
                        "Mask {id} exceeds layer opacity at {beyond} texels"
                    ));
                }
                if active {
                    abs_sum += f64::from(layer.relief_mm.abs());
                }
                if active && layer.opacity > 0. && h.sum == 0 {
                    review.push(format!(
                        "Layer {id} vanishes at the selected resolution and settings"
                    ));
                }
                masks[id] = json!({"active":active,"mean_coverage":h.sum as f64/(n*n) as f64/255.,
                    "covered_texels":h.n-u64::from(h.bins[0]),"peak":h.percentile(100)});
            }
        }
        Ok(())
    })?;
    if orm_bad > 0 {
        errors.push(format!(
            "{orm_bad} packed ORM texels disagree with the white AO or roughness map"
        ));
    }
    // Quantization of each independent coverage channel plus height rounding,
    // with floating point slack for layer accumulation at up to 16 samples.
    let [lo, hi] = m.height_range_mm.map(f64::from);
    let tolerance = abs_sum * (0.5 / 255. + 1e-5) + (hi - lo) * 0.5 / 65535.;
    let peak = residual.iter().map(|x| x.abs() as f64).fold(0f64, f64::max);
    let count = residual
        .iter()
        .filter(|x| x.abs() as f64 > tolerance)
        .count();
    if count > 0 {
        errors.push(format!(
            "{count} heights disagree with the active layer masks"
        ));
    }
    let report = json!({"format":"bluedraft.material-audit","version":1,"name":m.name,
    "resolution":m.resolution,"tile_mm":m.tile_mm,"mm_per_pixel":m.tile_mm as f64/m.resolution as f64,
    "recipe_sha256":m.recipe.sha256,"settings":m.settings,
    "consistent":errors.is_empty(),"errors":errors,"review":review,"channels":hist,
    "height":{"physical_range_mm":m.height_range_mm,"raw_range":height_extrema,
        "max_mask_residual_mm":peak,"mask_tolerance_mm":tolerance,"out_of_bounds_texels":count},
    "normals":normal,"orm_mismatches":orm_bad,"masks":masks,"edges_8bit":edges});
    Ok((m, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compares_the_join_to_interior_steps_not_to_zero() {
        let mut gradient = vec![0; 64 * 64];
        for (i, p) in gradient.iter_mut().enumerate() {
            *p = (i % 64 * 4) as u8;
        }
        let (value, alarm) = edge_report(64, "roughness.png", &gradient);
        assert!(alarm && value["u"]["review"] == true && value["v"]["review"] == false);
        for (i, p) in gradient.iter_mut().enumerate() {
            *p = if i % 2 == 0 { 0 } else { 255 };
        }
        assert!(!edge_report(64, "roughness.png", &gradient).1);
    }
}
