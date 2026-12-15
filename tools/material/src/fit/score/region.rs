//! Rank interior rectangles by local stationarity. This is a nonsemantic
//! suggestion on the original pixel grid. Never enlarge or repair a mask.
use super::{Area, Image};
use anyhow::{ensure, Result};
use serde::Serialize;

#[derive(Clone, Copy, Default)]
struct Tile {
    y: f64,
    u: f64,
    v: f64,
    detail: f64,
    clipped: u32,
}
#[derive(Serialize, Debug)]
pub struct Patch {
    pub crop: [u32; 4],
    pub luma_span: f64,
    pub chroma_span: f64,
    pub mean_luma: f64,
    pub texture: f64,
    pub detail_ratio: f64,
    pub clipped_fraction: f64,
    #[serde(skip)]
    chroma: [f64; 2],
    #[serde(skip)]
    rank: f64,
}
impl Patch {
    // Keep alternatives only when they differ materially in appearance.
    fn distinct(&self, other: &Self) -> bool {
        let [x, y, w, h] = self.crop;
        let [a, b, r, s] = other.crop;
        if x < a + r && a < x + w && y < b + s && b < y + h {
            return false;
        }
        (self.chroma[0] - other.chroma[0]).hypot(self.chroma[1] - other.chroma[1]) > 18.
            || (self.mean_luma - other.mean_luma).abs() > 42.
            || ((self.texture + 1.) / (other.texture + 1.)).ln().abs() > 1.1
    }
}

// A seven-block grid on 48px gives six-pixel blocks, too narrow to
// contain the radius-eight stencil. Use two disjoint contiguous halves
// for small, fully interior captures. Keep the minimum pair counts,
// original pixel pitch and reference feature thresholds unchanged.
impl Area {
    pub fn for_capture(img: &Image, mask: Option<&Image>) -> Result<Self> {
        let mut a = Self::for_pattern(img, mask)?;
        ensure!(
            a.inside.iter().filter(|&&v| v).count() == (a.w - 2) * (a.h - 2),
            "capture region must be inside the supplied mask"
        );
        ensure!(
            a.w.min(a.h) >= 48,
            "capture region must be at least 48px on both axes"
        );
        a.balance_patch();
        Ok(a)
    }

    pub fn balance_patch(&mut self) {
        let mut low = [self.w, self.h];
        let mut high = [0, 0];
        for (i, &inside) in self.inside.iter().enumerate() {
            if !inside {
                continue;
            }
            for (k, v) in [i % self.w, i / self.w].into_iter().enumerate() {
                low[k] = low[k].min(v);
                high[k] = high[k].max(v + 1);
            }
        }
        let w = high[0].saturating_sub(low[0]);
        let h = high[1].saturating_sub(low[1]);
        let long = w.max(h);
        if long < 112 && w.min(h) >= 46 {
            self.block = long / 2;
            for (i, f) in self.fold.iter_mut().enumerate() {
                *f = if w > h {
                    i % self.w >= low[0] + w / 2
                } else {
                    i / self.w >= low[1] + h / 2
                };
            }
        }
    }

    // Broad, smooth lighting gradients and lone edges can have strong
    // autocorrelation. Require local contrast across *both* partitions.
    pub fn has_local_support(&self, img: &Image) -> bool {
        let mut total = [0; 2];
        let mut count = [0; 2];
        for (i, &inside) in self.inside.iter().enumerate() {
            if !inside {
                continue;
            }
            let k = self.fold[i] as usize;
            let neighbors = [i - 1, i + 1, i + self.w, i - self.w];
            if neighbors
                .iter()
                .any(|&j| !self.inside[j] || self.fold[j] != self.fold[i])
            {
                continue;
            }
            let response =
                (img.y(i) - neighbors.iter().map(|&j| img.y(j)).sum::<f64>() * 0.25).abs();
            total[k] += 1;
            count[k] += usize::from(response >= 2.);
        }
        (0..2).all(|i| total[i] >= 384 && 4 * count[i] >= total[i])
    }
}
const STEP: usize = 8;
impl Image {
    fn tile(&self, area: &Area, x: usize, y: usize) -> Option<Tile> {
        let mut t = Tile::default();
        for v in y..y + STEP {
            for u in x..x + STEP {
                let i = self.w * v + u;
                if !area.inside[i] {
                    return None;
                }
                let [r, g, b, _] = self.pixels[i];
                let l = self.y(i);
                t.clipped += u32::from(!(6.0..=248.).contains(&l));
                t.y += l;
                t.u += f64::from(r) - f64::from(g);
                t.v += f64::from(b) - f64::from(g);
                t.detail += (l
                    - (self.y(i - 1) + self.y(i + 1) + self.y(i + self.w) + self.y(i - self.w))
                        * 0.25)
                    .abs()
                    .min(40.);
            }
        }
        let count = (STEP * STEP) as f64;
        Some(Tile {
            y: t.y / count,
            u: t.u / count,
            v: t.v / count,
            detail: t.detail / count,
            clipped: t.clipped,
        })
    }

    pub fn patch(&self, [x, y, w, h]: [u32; 4]) -> Image {
        let (x, y, w, h) = (x as usize, y as usize, w as usize, h as usize);
        let pixels = (y..y + h)
            .flat_map(|v| {
                self.pixels[v * self.w + x..v * self.w + x + w]
                    .iter()
                    .copied()
            })
            .collect();
        Image { w, h, pixels }
    }

    pub fn select_patches(&self, mask: &Image, seed: Option<[u32; 2]>) -> Result<Vec<Patch>> {
        let a = Area::for_pattern(self, Some(mask))?;
        let (cols, rows) = (self.w / STEP, self.h / STEP);
        if let Some([x, y]) = seed {
            ensure!(
                (x as usize) < self.w && (y as usize) < self.h,
                "seed outside capture crop"
            );
            if !a.inside[y as usize * self.w + x as usize] {
                return Ok(vec![]);
            }
        }
        let mut tiles = Vec::with_capacity(cols * rows);
        for y in 0..rows {
            for x in 0..cols {
                tiles.push(self.tile(&a, x * STEP, y * STEP));
            }
        }
        let mut options = Vec::new();
        for (w, h) in [
            (6, 6),
            (9, 6),
            (6, 9),
            (10, 10),
            (15, 7),
            (7, 15),
            (15, 11),
            (11, 15),
            (15, 15),
            (21, 15),
            (15, 21),
            (24, 24),
        ] {
            if cols < w || rows < h {
                continue;
            }
            for y in 0..=rows - h {
                for x in 0..=cols - w {
                    let distance = if let Some([u, v]) = seed {
                        let dx = ((u as f64 + 0.5) / STEP as f64 - x as f64) / w as f64 - 0.5;
                        let dy = ((v as f64 + 0.5) / STEP as f64 - y as f64) / h as f64 - 0.5;
                        if dx.abs().max(dy.abs()) > 0.31 {
                            continue;
                        }
                        dx.hypot(dy)
                    } else {
                        0.
                    };
                    let it = (y..y + h).flat_map(|v| &tiles[v * cols + x..v * cols + x + w]);
                    if let Some(candidate) =
                        rank(it, [x, y, w, h].map(|n| (n * STEP) as u32), distance)
                    {
                        options.push(candidate);
                    }
                }
            }
        }
        options.sort_by(|a, b| b.rank.total_cmp(&a.rank));
        let mut chosen = Vec::new();
        for p in options {
            if chosen.iter().all(|q| p.distinct(q)) {
                chosen.push(p);
                if seed.is_some() || chosen.len() == 3 {
                    break;
                }
            }
        }
        Ok(chosen)
    }
}

fn rank<'a>(
    tiles: impl Iterator<Item = &'a Option<Tile>>,
    crop: [u32; 4],
    distance: f64,
) -> Option<Patch> {
    let mut min = [f64::INFINITY; 4];
    let mut max = [f64::NEG_INFINITY; 4];
    let mut avg = [0.; 4];
    let mut clipped = 0;
    for entry in tiles {
        let t = (*entry)?;
        clipped += t.clipped;
        for (i, v) in [t.y, t.u, t.v, t.detail].into_iter().enumerate() {
            min[i] = min[i].min(v);
            max[i] = max[i].max(v);
            avg[i] += v;
        }
    }
    let pixels = (crop[2] * crop[3]) as f64;
    let [mean_luma, u, v, texture] = avg.map(|s| s * ((STEP * STEP) as f64) / pixels);
    let luma_span = max[0] - min[0];
    let chroma_span = (max[1] - min[1]).hypot(max[2] - min[2]);
    let detail_ratio = (max[3] + 1.) / (min[3] + 1.);
    let clipped_fraction = f64::from(clipped) / pixels;
    // A highly variable texture is acceptable if it is distributed, a
    // glint or one high-contrast border across an otherwise quiet slab isn't.
    if luma_span > 56. || chroma_span > 30. || detail_ratio > 4.5 || clipped_fraction > 0.025 {
        return None;
    }
    let rank = 0.75 * pixels.ln() + 0.50 * texture.min(8.).ln_1p()
        - luma_span / 48.
        - chroma_span / 24.
        - detail_ratio.ln()
        - 1.5 * distance
        - clipped_fraction * 12.;
    Some(Patch {
        crop,
        luma_span,
        chroma_span,
        mean_luma,
        texture,
        detail_ratio,
        clipped_fraction,
        chroma: [u, v],
        rank,
    })
}
