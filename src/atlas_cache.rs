//! Optional trusted local cache for encoded texture sets. Each atlas group is
//! keyed by its own part meshes/charts/styles/plates plus only the occluder meshes
//! whose expanded AABB overlaps that group's AO neighborhood, so editing an unrelated
//! distant part preserves cache hits for untouched groups.
use crate::{
    assets::Library,
    atlas::Chart,
    config::Options,
    digest::{sha256_hex, Sha256},
    geometry::{bounds, Mesh, Scene},
    Job,
};
use anyhow::Result;
use glam::Vec3;
use rayon::prelude::*;
use serde_json::Value;

// Fixed-size leaves, in source order. Serial hashing of large GLBs and
// PNGs otherwise costs as much as a small atlas on a cache hit.
fn content(bytes: &[u8]) -> String {
    const LEAF: usize = 512 * 1024;
    let leaves: Vec<_> = bytes.par_chunks(LEAF).map(sha256_hex).collect();
    let mut h = Sha256::new();
    h.update(&(bytes.len() as u64).to_le_bytes());
    for digest in leaves {
        h.update(digest.as_bytes())
    }
    h.finish_hex()
}
use std::{collections::HashMap, fs, io::Write, path::PathBuf};

pub struct Cache {
    dir: PathBuf,
    common: String,
    part_hashes: Vec<String>,
    part_aabbs: Vec<(Vec3, Vec3)>,
}
pub struct Entry {
    path: PathBuf,
    key: String,
}
fn hash_field(h: &mut Sha256, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}
fn hash_mesh(mesh: &Mesh) -> String {
    let mut h = Sha256::new();
    h.update(&(mesh.verts.len() as u64).to_le_bytes());
    for v in &mesh.verts {
        for f in [
            v.p.x, v.p.y, v.p.z, v.n.x, v.n.y, v.n.z, v.t.x, v.t.y, v.t.z, v.t.w, v.uv.x, v.uv.y,
        ] {
            h.update(&f.to_bits().to_le_bytes());
        }
    }
    h.update(&(mesh.faces.len() as u64).to_le_bytes());
    for f in &mesh.faces {
        for &idx in f {
            h.update(&(idx as u64).to_le_bytes());
        }
    }
    h.finish_hex()
}
#[inline]
fn aabb_overlaps(a: (Vec3, Vec3), b: (Vec3, Vec3)) -> bool {
    a.0.x <= b.1.x
        && a.1.x >= b.0.x
        && a.0.y <= b.1.y
        && a.1.y >= b.0.y
        && a.0.z <= b.1.z
        && a.1.z >= b.0.z
}
impl Cache {
    pub fn open(job: &Job, cfg: &Value, scene: &Scene, no_decals: bool) -> Result<Option<Self>> {
        let Some(dir) = job
            .atlas_cache
            .clone()
            .or_else(|| std::env::var_os("BLUEDRAFT_BAKER_CACHE").map(PathBuf::from))
        else {
            return Ok(None);
        };
        // Decal QA and coverage are stateful across groups. Side-output
        // requests also need fresh map generation. Never skip those paths.
        if dir.as_os_str().is_empty()
            || !no_decals
            || job.qa_dir.is_some()
            || job.out_png.is_some()
            || !job.no_webp
        {
            println!("Atlas cache bypass (standalone PNG, no decals or side outputs only)");
            return Ok(None);
        }
        let mut shared = cfg.clone();
        // The fully resolved style of each part replaces these selectors.
        if let Some(v) = shared.as_object_mut() {
            v.shift_remove("styles");
            v.shift_remove("part_styles");
        }
        let mut h = Sha256::new();
        hash_field(&mut h, b"bd-atlas-2");
        hash_field(
            &mut h,
            content(&fs::read(std::env::current_exe()?)?).as_bytes(),
        );
        hash_field(&mut h, &scene.diag.to_bits().to_le_bytes());
        hash_field(&mut h, &serde_json::to_vec(&shared)?);
        let (part_hashes, part_aabbs): (Vec<_>, Vec<_>) = scene
            .parts
            .par_iter()
            .map(|p| {
                (
                    hash_mesh(&p.mesh),
                    bounds(p.mesh.verts.iter().map(|v| v.p)),
                )
            })
            .unzip();
        Ok(Some(Self {
            dir,
            common: h.finish_hex(),
            part_hashes,
            part_aabbs,
        }))
    }
    pub fn entry(
        &self,
        n: usize,
        ids: &[usize],
        scene: &Scene,
        charts: &[Chart],
        lib: &mut Library,
        cfg: &Value,
    ) -> Result<Entry> {
        let mut h = Sha256::new();
        hash_field(&mut h, self.common.as_bytes());
        hash_field(&mut h, &n.to_le_bytes());
        let mut in_group = vec![false; scene.parts.len()];
        let mut g_lo = Vec3::INFINITY;
        let mut g_hi = Vec3::NEG_INFINITY;
        let mut images = HashMap::new();
        for &id in ids {
            in_group[id] = true;
            g_lo = g_lo.min(self.part_aabbs[id].0);
            g_hi = g_hi.max(self.part_aabbs[id].1);
            let part = &scene.parts[id];
            let style = &part.style;
            hash_field(&mut h, &id.to_le_bytes());
            hash_field(&mut h, part.name.as_bytes());
            hash_field(&mut h, part.layer.as_bytes());
            hash_field(&mut h, self.part_hashes[id].as_bytes());
            hash_field(&mut h, format!("{:?}", charts[id]).as_bytes());
            hash_field(&mut h, format!("{style:?}").as_bytes());
            // Use the exact pixels resolved by the shader, including channels
            // discovered by directory scan and embedded material plates.
            if let Some(p) = lib.load(&style.plate)? {
                for ch in [p.albedo, p.normal, p.orm] {
                    if let Some(im) = ch {
                        let key = std::sync::Arc::as_ptr(&im);
                        let digest = images.entry(key).or_insert_with(|| content(im.as_raw()));
                        hash_field(&mut h, &im.width().to_le_bytes());
                        hash_field(&mut h, &im.height().to_le_bytes());
                        hash_field(&mut h, digest.as_bytes());
                    } else {
                        hash_field(&mut h, b"absent")
                    }
                }
            }
        }
        // Hash only external occluders whose AABB overlaps this group's expanded AO neighborhood
        // and that are eligible to occlude at least one part in this group.
        let interior: Vec<bool> = scene
            .parts
            .iter()
            .map(|p| {
                cfg["ao_scope"] == "smart_layers"
                    && cfg["interior_layers"]
                        .items()
                        .iter()
                        .any(|k| k == &p.name || k == &p.layer)
            })
            .collect();
        let has_exterior = ids.iter().any(|&i| !interior[i]);
        let ao_pad = Vec3::splat((scene.diag * 0.25).max(0.05));
        let expanded = (g_lo - ao_pad, g_hi + ao_pad);
        let mut occ_count = 0usize;
        for j in 0..scene.parts.len() {
            if in_group[j] {
                continue;
            }
            if !has_exterior && !interior[j] {
                continue;
            }
            if aabb_overlaps(expanded, self.part_aabbs[j]) {
                hash_field(&mut h, b"occ");
                hash_field(&mut h, scene.parts[j].name.as_bytes());
                hash_field(&mut h, scene.parts[j].layer.as_bytes());
                hash_field(&mut h, self.part_hashes[j].as_bytes());
                occ_count += 1;
            }
        }
        hash_field(&mut h, &occ_count.to_le_bytes());
        let key = h.finish_hex();
        Ok(Entry {
            path: self.dir.join(format!("{key}.bda")),
            key,
        })
    }
}
impl Entry {
    // A corrupt or interrupted file is just a miss. Validate the key and
    // digest before trusting a single length or allocating image buffers.
    pub fn read(&self) -> Option<Vec<Vec<u8>>> {
        let mut bytes = fs::read(&self.path).ok()?;
        if bytes.len() < 128 {
            return None;
        }
        let tail = bytes.split_off(bytes.len() - 64);
        if !bytes.starts_with(self.key.as_bytes()) || content(&bytes).as_bytes() != tail {
            return None;
        }
        let mut src = &bytes[64..];
        let mut out = Vec::new();
        while !src.is_empty() && out.len() < 4 {
            let n = u32::from_le_bytes(src.get(..4)?.try_into().ok()?) as usize;
            let png = src.get(4..4usize.checked_add(n)?)?;
            if !png.starts_with(b"\x89PNG\r\n\x1a\n") {
                return None;
            }
            out.push(png.to_owned());
            src = &src[4 + n..];
        }
        (src.is_empty() && out.len() >= 3).then_some(out)
    }
    pub fn save(&self, maps: &[Vec<u8>]) -> Result<()> {
        fs::create_dir_all(self.path.parent().unwrap())?;
        let tmp = self
            .path
            .with_extension(format!("{}.tmp", std::process::id()));
        let mut file = fs::File::create_new(&tmp)?;
        let result = (|| -> Result<()> {
            let mut payload =
                Vec::with_capacity(64 + 4 * maps.len() + maps.iter().map(Vec::len).sum::<usize>());
            payload.extend_from_slice(self.key.as_bytes());
            for png in maps {
                payload.extend_from_slice(&u32::try_from(png.len())?.to_le_bytes());
                payload.extend_from_slice(png);
            }
            file.write_all(&payload)?;
            file.write_all(content(&payload).as_bytes())?;
            drop(file);
            fs::rename(&tmp, &self.path)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chunked_digest_separates_fields() {
        let mut h = Sha256::new();
        h.update(b"a");
        h.update(b"bc");
        assert_eq!(
            h.finish_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let mut h = Sha256::new();
        let mut g = Sha256::new();
        for field in ["a", "bc"] {
            hash_field(&mut h, field.as_bytes());
        }
        for field in ["ab", "c"] {
            hash_field(&mut g, field.as_bytes());
        }
        assert_ne!(h.finish_hex(), g.finish_hex());
    }
}
