//! Identity is established before cropping or masking. A second rectangle,
//! alpha channel, PNG encoder or file name does not make another view.
use super::Image;
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::io::Cursor;

pub struct Frame {
    pub size: [u32; 2],
    pub crop: [u32; 4],
    pub pixels_sha256: String,
    pub crop_sha256: String,
    pub region: Image,
}
fn hasher(w: u32, h: u32) -> Sha256 {
    Sha256::new()
        .chain_update(w.to_be_bytes())
        .chain_update(h.to_be_bytes())
}
impl Frame {
    /// Stream rows. Only the chosen patch is retained. Coordinates are in
    /// the supplied, already oriented PNG pixel grid. Never resample here.
    pub fn decode(bytes: &[u8], crop: Option<[u32; 4]>) -> Result<Self> {
        Self::decode_plane(bytes, crop, None)
    }
    // Capture hashes are over the complete upright raw plane. Keep these
    // separate from dimension-tagged RGB identities used to deduplicate views.
    pub fn decode_plane(
        bytes: &[u8],
        crop: Option<[u32; 4]>,
        plane: Option<(&str, bool)>,
    ) -> Result<Self> {
        let mut decoder = png::Decoder::new(Cursor::new(bytes));
        decoder.set_transformations(png::Transformations::EXPAND);
        let mut reader = decoder.read_info()?;
        let info = reader.info();
        let (width, height) = info.size();
        ensure!(
            !info.interlaced && info.animation_control.is_none(),
            "use a static, non-interlaced PNG"
        );
        ensure!(
            width <= 16384 && height <= 16384 && u64::from(width) * u64::from(height) <= 48_000_000,
            "observation too large"
        );
        let (color, depth) = reader.output_color_type();
        ensure!(depth == png::BitDepth::Eight, "use 8-bit PNG pixels");
        let [x, y, w, h] = crop.unwrap_or([0, 0, width, height]);
        ensure!(
            (3..=768).contains(&w)
                && (3..=768).contains(&h)
                && x.checked_add(w).is_some_and(|end| end <= width)
                && y.checked_add(h).is_some_and(|end| end <= height),
            "choose a crop inside the PNG, 3..768 px on each axis"
        );
        let mut full = hasher(width, height);
        let mut area = hasher(w, h);
        let mut rgb = Vec::with_capacity(width as usize * 3);
        let mut pixels = Vec::with_capacity((w * h) as usize);
        let n = color.samples();
        let mut raw = Sha256::new();
        if let Some((_, mask)) = plane {
            ensure!(
                n == if mask { 1 } else { 3 },
                "expected upright RGB8 source and single-channel mask8"
            );
        }
        for line in 0..height {
            let row = reader.next_row()?.context("incomplete PNG")?;
            let data = row.data();
            ensure!(data.len() == n * width as usize, "short observation row");
            if plane.is_some() {
                raw.update(data);
            }
            rgb.clear();
            for pixel in data.chunks_exact(n) {
                rgb.extend_from_slice(&Image::rgba(pixel)[..3]);
            }
            full.update(&rgb);
            if (y..y + h).contains(&line) {
                area.update(&rgb[x as usize * 3..(x + w) as usize * 3]);
                pixels.extend(
                    data[x as usize * n..(x + w) as usize * n]
                        .chunks_exact(n)
                        .map(Image::rgba),
                );
            }
        }
        reader.finish()?;
        if let Some((expected, _)) = plane {
            ensure!(
                expected == format!("{:x}", raw.finalize()),
                "decoded capture plane hash mismatch"
            );
        }
        Ok(Self {
            size: [width, height],
            crop: [x, y, w, h],
            pixels_sha256: format!("{:x}", full.finalize()),
            crop_sha256: format!("{:x}", area.finalize()),
            region: Image {
                w: w as usize,
                h: h as usize,
                pixels,
            },
        })
    }
}
