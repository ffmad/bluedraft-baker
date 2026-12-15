//! Compare appearances without assuming matching pixels between the photo and
//! the camera. All channels are in display sRGB, 0..255. The two renders *do*
//! share a camera and a frozen visibility mask.
pub mod features;
pub mod frame;
pub mod geometry;
pub mod reference;
pub mod region;
pub mod scale;
pub mod spatial;
use anyhow::{ensure, Result};
use serde::Serialize;
use std::io::Cursor;

pub struct Image {
    w: usize,
    h: usize,
    pixels: Vec<[u8; 4]>,
}
impl Image {
    fn rgba(c: &[u8]) -> [u8; 4] {
        match c {
            [l] => [*l, *l, *l, 255],
            [l, a] => [*l, *l, *l, *a],
            _ => [c[0], c[1], c[2], *c.get(3).unwrap_or(&255)],
        }
    }
    pub fn parse(png: &[u8]) -> Result<Self> {
        let mut decoder = png::Decoder::new(Cursor::new(png));
        decoder.set_transformations(png::Transformations::EXPAND);
        let mut reader = decoder.read_info()?;
        let (w, h) = reader.info().size();
        ensure!(
            (3..=768).contains(&w) && (3..=768).contains(&h),
            "PNG size must be 3..768 on both axes"
        );
        let mut bytes = vec![0; w as usize * h as usize * 4];
        let info = reader.next_frame(&mut bytes)?;
        let channels = info.color_type.samples();
        ensure!(
            info.bit_depth == png::BitDepth::Eight && (1..=4).contains(&channels),
            "use 8-bit PNG pixels"
        );
        let pixels = bytes[..info.buffer_size()]
            .chunks_exact(channels)
            .map(Self::rgba)
            .collect();
        Ok(Self {
            w: w as usize,
            h: h as usize,
            pixels,
        })
    }
    fn y(&self, i: usize) -> f64 {
        let p = self.pixels[i];
        (f64::from(p[0]) * 0.2126 + f64::from(p[1]) * 0.7152 + f64::from(p[2]) * 0.0722).min(255.)
    }
    pub fn outside(&self, other: &Self, area: &Area) -> Result<(usize, u8)> {
        area.check(self)?;
        area.check(other)?;
        let mut peak = 0;
        let mut count = 0;
        for (i, p) in self.pixels.iter().enumerate() {
            if !area.outside[i] {
                continue;
            }
            let d = (0..3)
                .map(|c| p[c].abs_diff(other.pixels[i][c]))
                .max()
                .unwrap();
            peak = peak.max(d);
            if d > 1 {
                count += 1
            }
        }
        Ok((count, peak))
    }
}

/// Construct a fixed sampling grid once. The holdout contains whole blocks,
/// including all neighbors used to measure texture. Do not score antialiased
/// edges, neighboring faces, JPEG borders or the background.
pub struct Area {
    w: usize,
    h: usize,
    inside: Vec<bool>,
    outside: Vec<bool>,
    fold: Vec<bool>,
    block: usize,
    radii: [usize; 2],
}
impl Area {
    pub fn new(img: &Image, mask: Option<&Image>) -> Result<Self> {
        let area = Self::for_pattern(img, mask)?;
        ensure!(
            area.inside.iter().filter(|x| **x).count() >= 512,
            "insufficient visible surface (need 512 interior pixels). Check camera, crop or mask"
        );
        Ok(area)
    }
    // An empty but well formed observation yields an explicit abstention in
    // the read-only comparison. The fitter requires enough data to rank.
    pub fn for_pattern(img: &Image, mask: Option<&Image>) -> Result<Self> {
        let (w, h) = (img.w, img.h);
        ensure!(
            mask.is_none_or(|m| m.w == w && m.h == h),
            "mask dimensions differ"
        );
        let raw: Vec<bool> = (0..w * h)
            .map(|i| {
                img.pixels[i][3] >= 250
                    && mask.is_none_or(|m| m.pixels[i][3] >= 250 && m.y(i) >= 250.)
            })
            .collect();
        let mut bounds = [w, h, 0, 0];
        let mut inside = vec![false; w * h];
        let mut outside = vec![false; w * h];
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let neighbors =
                    (y - 1..=y + 1).flat_map(|v| (x - 1..=x + 1).map(move |u| v * w + u));
                if neighbors.clone().all(|j| raw[j]) {
                    bounds[0] = bounds[0].min(x);
                    bounds[1] = bounds[1].min(y);
                    bounds[2] = bounds[2].max(x);
                    bounds[3] = bounds[3].max(y);
                    inside[i] = true;
                } else if let Some(m) = mask {
                    outside[i] = neighbors.clone().all(|j| m.y(j) < 1.);
                }
            }
        }
        if bounds[0] == w {
            bounds = [0; 4];
        }
        let side = (bounds[2] - bounds[0] + 1).max(bounds[3] - bounds[1] + 1);
        let block = (side / 7).max(6);
        let fold = (0..w * h)
            .map(|i| {
                let x = (i % w).saturating_sub(bounds[0]) / block;
                let y = (i / w).saturating_sub(bounds[1]) / block;
                (x + 2 * y) % 4 == 1
            })
            .collect();
        Ok(Self {
            w,
            h,
            inside,
            outside,
            fold,
            block,
            radii: [1, (side / 66).clamp(2, 8)],
        })
    }
    fn check(&self, img: &Image) -> Result<()> {
        ensure!(
            (self.w, self.h) == (img.w, img.h),
            "image dimensions changed"
        );
        Ok(())
    }
    pub fn same_support(&self, other: &Self) -> bool {
        (self.w, self.h) == (other.w, other.h) && self.inside == other.inside
    }
    pub fn intersection_over_union(&self, other: &Self) -> f64 {
        let mut intersection = 0;
        let mut union = 0;
        for (a, b) in self.inside.iter().zip(&other.inside) {
            intersection += usize::from(*a && *b);
            union += usize::from(*a || *b);
        }
        intersection as f64 / union.max(1) as f64
    }
    pub fn cutout(&self, img: &Image) -> Result<Vec<u8>> {
        self.check(img)?;
        let mut pixels = vec![];
        for (p, inside) in img.pixels.iter().zip(&self.inside) {
            pixels.extend_from_slice(if *inside { p } else { &[0; 4] });
        }
        let mut buf = vec![];
        {
            let mut encoder = png::Encoder::new(&mut buf, self.w as u32, self.h as u32);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.write_header()?.write_image_data(&pixels)?;
        }
        Ok(buf)
    }
    pub fn sample(&self, img: &Image, validation: bool) -> Result<Stats> {
        self.check(img)?;
        let mut hist = [[0_u32; 256]; 4];
        let mut detail = [0.; 2];
        let mut pairs = [0_usize; 2];
        let mut count = 0;
        for (i, &valid) in self.inside.iter().enumerate() {
            if !valid || self.fold[i] != validation {
                continue;
            }
            count += 1;
            let y = img.y(i);
            for (channel, v) in hist[..3].iter_mut().zip(img.pixels[i]) {
                channel[v as usize] += 1
            }
            hist[3][y.round() as usize] += 1;
            for (k, &r) in self.radii.iter().enumerate() {
                for (dist, coord, lim) in
                    [(r, i % self.w, self.w), (r * self.w, i / self.w, self.h)]
                {
                    if coord < r || coord + r >= lim {
                        continue;
                    }
                    // Keep the entire stencil on one surface and in one partition.
                    let step = dist / r;
                    if (1..=r).all(|j| {
                        [i - step * j, i + step * j]
                            .iter()
                            .all(|&idx| self.inside[idx] && self.fold[idx] == validation)
                    }) {
                        detail[k] += (y - (img.y(i - dist) + img.y(i + dist)) * 0.5)
                            .abs()
                            .min(32.);
                        pairs[k] += 1;
                    }
                }
            }
        }
        ensure!(
            count >= 80 && pairs.iter().all(|&x| x >= 32),
            "too little interior in one sample partition. Use a larger region"
        );
        let q = |ch: usize, p: f64| {
            let limit = ((count - 1) as f64 * p).round() as usize;
            let mut sum = 0;
            for (v, &n) in hist[ch].iter().enumerate() {
                sum += n as usize;
                if sum > limit {
                    return v as f64;
                }
            }
            255.
        };
        Ok(Stats {
            pixels: count,
            median_rgb: [q(0, 0.5), q(1, 0.5), q(2, 0.5)],
            y: [0.05, 0.25, 0.5, 0.75, 0.95, 0.995].map(|p| q(3, p)),
            radii: self.radii,
            texture: std::array::from_fn(|i| detail[i] / pairs[i] as f64),
            clipped: (hist[3][0] + hist[3][255]) as f64 / count as f64,
        })
    }
}
#[derive(Debug, Clone, Serialize)]
pub struct Stats {
    pub pixels: usize,
    pub median_rgb: [f64; 3],
    pub y: [f64; 6],
    radii: [usize; 2],
    pub texture: [f64; 2],
    pub clipped: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Score {
    pub total: f64,
    pub tone: f64,
    pub contrast: f64,
    pub highlight: f64,
    pub texture: f64,
    pub grain_balance: f64,
}
impl Stats {
    pub fn compare(&self, other: &Self) -> Score {
        let tone = (0..3)
            .map(|i| (self.median_rgb[i] - other.median_rgb[i]).abs())
            .sum::<f64>()
            / 3.;
        let delta = |i: usize| ((self.y[i] - self.y[2]) - (other.y[i] - other.y[2])).abs();
        let contrast = (delta(0) + delta(1) + delta(3) + delta(4)) * 0.25;
        let highlight = delta(5);
        let texture = (0..2)
            .map(|i| {
                ((self.texture[i] + 1.) / (other.texture[i] + 1.))
                    .ln()
                    .abs()
            })
            .sum::<f64>()
            * 0.5;
        // Equal average contrast can describe fine nap or deep seams. Keep
        // the proportion at the pixel scale versus the patch scale as well.
        // The noise floor avoids unbounded leverage on featureless images.
        let grain = |s: &Self| ((s.texture[0] + 0.25) / (s.texture[1] + 0.25)).ln();
        let grain_balance = (grain(self) - grain(other)).abs();
        let total =
            tone * 0.55 + contrast * 0.25 + highlight * 0.10 + texture * 7. + grain_balance * 7.;
        Score {
            total,
            tone,
            contrast,
            highlight,
            texture,
            grain_balance,
        }
    }
}
