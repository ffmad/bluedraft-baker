//! Lossless strip encoder. Keep a single full-size height array for range
//! and gradients, plus an uncoated profile for weathered recipes. Every
//! colour channel and mask is produced and discarded in bands.
use super::{height_u16, roles, Map, Recipe, Role, Settings};
use crate::surface::{evaluate, normal_at, substrate};
use anyhow::{Context, Result};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, BufWriter, Write},
    path::Path,
};

/// A sink and a real on-disk export use the same compression and hashes.
#[derive(Default)]
struct Capture {
    file: Option<BufWriter<File>>,
    hash: Sha256,
    len: u64,
}
impl Capture {
    fn new(dir: Option<&Path>, role: Role<'_>) -> Result<Self> {
        let file = dir
            .map(|folder| {
                File::create_new(folder.join(role.path()))
                    .map(BufWriter::new)
                    .with_context(|| format!("creating {}", role.path()))
            })
            .transpose()?;
        Ok(Self {
            file,
            ..Self::default()
        })
    }
    fn finish(mut self, role: Role<'_>) -> Result<Map> {
        self.flush()?;
        Ok(role.with_digest(format!("{:x}", self.hash.finalize()), self.len))
    }
}
impl Write for Capture {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        if let Some(file) = &mut self.file {
            file.write_all(b)?;
        }
        self.hash.update(b);
        self.len += b.len() as u64;
        Ok(b.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        if let Some(file) = &mut self.file {
            file.flush()?;
        }
        Ok(())
    }
}

pub(super) fn emit(
    r: &Recipe,
    settings: &Settings,
    dir: Option<&Path>,
) -> Result<([f32; 2], Vec<Map>)> {
    let n = r.resolution;
    let pitch = r.tile_mm / n as f32;
    let lanes: Vec<_> = roles(r).collect();
    let mut outputs = lanes
        .iter()
        .map(|&role| Capture::new(dir, role))
        .collect::<Result<Vec<_>>>()?;
    let mut writers = outputs
        .iter_mut()
        .zip(&lanes)
        .map(|(capture, &role)| role.writer(capture, n))
        .collect::<Result<Vec<_>>>()?;
    let mut encoders = writers
        .iter_mut()
        .map(|w| w.stream_writer())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut height = Vec::with_capacity(n * n);
    let mut range = [f32::INFINITY, f32::NEG_INFINITY];
    // About 5–15 MiB of working texels, depending on the layer count.
    let rows = (262144 / n).clamp(32, 128);
    let bed = substrate(r, settings)?;
    for start in (0..n).step_by(rows) {
        let band = evaluate(r, settings, start, rows.min(n - start), None, &bed)?;
        height.extend(band.pixels.iter().map(|p| p.height));
        let [lo, hi] = band.height_range();
        range = [range[0].min(lo), range[1].max(hi)];
        encoders
            .par_iter_mut()
            .zip(&lanes)
            .try_for_each(|(stream, &role)| -> Result<()> {
                if !matches!(role, Role::Height | Role::Normal) {
                    stream
                        .write_all(&role.raw(&band, range))
                        .with_context(|| format!("streaming {}", role.path()))?;
                }
                Ok(())
            })?;
    }
    for (stream, &role) in encoders.iter_mut().zip(&lanes) {
        let channels = match role {
            Role::Height => 2,
            Role::Normal => 3,
            _ => continue,
        };
        let mut buf = vec![0u8; rows * n * channels];
        for (strip, samples) in height.chunks(rows * n).enumerate() {
            let raw = &mut buf[..samples.len() * channels];
            raw.par_chunks_mut(channels)
                .enumerate()
                .for_each(|(i, pixel)| {
                    if matches!(role, Role::Normal) {
                        let absolute = strip * rows * n + i;
                        pixel.copy_from_slice(&normal_at(n, pitch, absolute, |p| height[p]));
                    } else {
                        pixel.copy_from_slice(&height_u16(samples[i], range).to_be_bytes());
                    }
                });
            stream.write_all(raw)?;
        }
    }
    // Flush all codecs, IEND chunks and user buffers explicitly. Drop alone
    // would lose errors from an interrupted write or full disk.
    for stream in encoders {
        stream.finish()?;
    }
    for writer in writers {
        writer.finish()?;
    }
    let maps = outputs
        .into_iter()
        .zip(lanes)
        .map(|(capture, role)| capture.finish(role))
        .collect::<Result<_>>()?;
    Ok((range, maps))
}
