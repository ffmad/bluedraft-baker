//! Optional read-only binding to the reconstruction sidecar. No pose,
//! temporal inference, masks or geometry are ever written here.
use super::{evidence, job::read, score::frame::Frame, sha, Area};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Deserialize)]
struct Index {
    schema: String,
    revision: String,
    glb_sha256: String,
    frames: Vec<Sample>,
}
#[derive(Deserialize)]
struct Sample {
    sample_id: String,
    pose_status: String,
    pose_revision: String,
    sample_grid: String,
    size: [u32; 2],
    crop: [u32; 4],
    crop_to_decoded: [[f64; 3]; 3],
    rgb_file: String,
    mask_file: String,
    source_sha256: String,
    rgb8_sha256: String,
    mask8_sha256: String,
}
#[derive(Deserialize, Serialize, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
pub struct Pin {
    index: PathBuf,
    index_sha256: String,
    revision: String,
    glb_sha256: String,
    pose_revision: String,
    mask_sha256: String,
}
struct Capture {
    pin: Pin,
    sample: Sample,
    frame: Frame,
    mask: Frame,
    image_path: PathBuf,
    mask_path: PathBuf,
}
fn leaf(root: &Path, name: &str) -> Result<PathBuf> {
    ensure!(
        !name.is_empty() && Path::new(name).file_name() == Some(name.as_ref()),
        "capture expects a local file name"
    );
    let p = root.join(name);
    ensure!(!p.is_symlink(), "expected a regular local capture file");
    Ok(p)
}
fn open(path: &Path, id: &str) -> Result<Capture> {
    let index = path.canonicalize()?;
    let root = index.parent().context("missing observations directory")?;
    let bytes = read(&index, 4 << 20)?;
    let manifest: Index = serde_json::from_slice(&bytes)?;
    ensure!(
        manifest.schema == "bluedraft.observations.v1",
        "unsupported observation index"
    );
    let mut frames = manifest.frames.into_iter().filter(|s| s.sample_id == id);
    let sample = frames.next().context("sample absent from capture")?;
    ensure!(
        frames.next().is_none()
            && id.trim() == id
            && !id.is_empty()
            && id.len() <= 256
            && !id.chars().any(char::is_control),
        "ambiguous sample identity"
    );
    for d in [&manifest.revision, &sample.pose_revision] {
        ensure!(
            d.len() == 64 && d.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid capture revision"
        );
    }
    let model = leaf(
        root.parent().context("missing capture directory")?,
        "object.glb",
    )?;
    let glb_sha256 = sha(&read(&model, 128 << 20)?);
    ensure!(
        glb_sha256 == manifest.glb_sha256,
        "capture GLB hash mismatch"
    );
    let [x, y, _, _] = sample.crop;
    ensure!(
        sample.sample_grid == "upright_decoded"
            && sample.crop_to_decoded == [[1., 0., x as f64], [0., 1., y as f64], [0., 0., 1.]],
        "unsupported capture pixel transform"
    );
    ensure!(
        matches!(sample.pose_status.as_str(), "direct" | "recovered"),
        "unresolved capture pose"
    );
    let image_path = leaf(root, &sample.rgb_file)?;
    let mask_path = leaf(root, &sample.mask_file)?;
    let rgb = read(&image_path, 32 << 20)?;
    let matte = read(&mask_path, 32 << 20)?;
    ensure!(
        sha(&rgb) == sample.source_sha256,
        "capture source hash mismatch"
    );
    let frame = Frame::decode_plane(&rgb, Some(sample.crop), Some((&sample.rgb8_sha256, false)))
        .context("reading RGB8 plane")?;
    let mask = Frame::decode_plane(
        &matte,
        Some(sample.crop),
        Some((&sample.mask8_sha256, true)),
    )
    .context("reading mask8 plane")?;
    ensure!(
        frame.size == sample.size && mask.size == frame.size,
        "capture grid mismatch"
    );
    let pin = Pin {
        index,
        index_sha256: sha(&bytes),
        revision: manifest.revision,
        glb_sha256,
        pose_revision: sample.pose_revision.clone(),
        mask_sha256: sha(&matte),
    };
    Ok(Capture {
        pin,
        sample,
        frame,
        mask,
        image_path,
        mask_path,
    })
}

impl Pin {
    pub fn verify(
        &self,
        base: &Path,
        id: &str,
        hash: &str,
        mask_hash: Option<&str>,
        crop: [u32; 4],
    ) -> Result<()> {
        let mut c = open(&base.join(&self.index), id)?;
        // Pin content, not an absolute installation location.
        c.pin.index = self.index.clone();
        ensure!(
            self == &c.pin
                && c.sample.source_sha256 == hash
                && mask_hash == Some(&self.mask_sha256),
            "capture identity, pose or mask changed"
        );
        let [x, y, w, h] = crop;
        let [x0, y0, w0, h0] = c.sample.crop;
        ensure!(
            x >= x0 && y >= y0 && x + w <= x0 + w0 && y + h <= y0 + h0,
            "region exceeds the captured bounds"
        );
        Ok(())
    }
    pub fn identity(&self) -> &str {
        &self.index_sha256
    }
}

pub fn select_region(path: &Path, id: &str, seed: Option<[u32; 2]>) -> Result<Value> {
    let start = Instant::now();
    let c = open(path, id)?;
    let [x0, y0, w, h] = c.frame.crop;
    let local = if let Some([x, y]) = seed {
        ensure!(
            x >= x0 && y >= y0 && x < x0 + w && y < y0 + h,
            "seed outside capture crop"
        );
        Some([x - x0, y - y0])
    } else {
        None
    };
    let mut patches = c.frame.region.select_patches(&c.mask.region, local)?;
    let mut suggestions = Vec::new();
    for p in &mut patches {
        let patch = c.frame.region.patch(p.crop);
        let area = Area::for_capture(&patch, None)?;
        let features = area.features(&patch)?;
        let (observed, mut warnings) = evidence::observed_in_region(&features);
        if area.profiles(&patch)?.iter().any(Option::is_none) {
            warnings.push("insufficient_pairs");
        }
        if !area.has_local_support(&patch) {
            warnings.push("weak_local_contrast");
        }
        if observed.is_empty() {
            warnings.push("no_resolved_reference");
        }
        p.crop[0] += x0;
        p.crop[1] += y0;
        suggestions.push(json!({"observation":{"capture":c.pin,"sample_id":id,"image":c.image_path,"mask":c.mask_path,
            "source_sha256":c.sample.source_sha256,"crop":p.crop},"region":p,"observed":observed,
            "pattern_ready":warnings.is_empty(),"uncertainty":warnings}));
    }
    let status = match suggestions.len() {
        0 => "no_supported_region",
        1 => "review_patch",
        _ => "choose_surface",
    };
    Ok(
        json!({"format":"bluedraft.region-review","version":1,"status":status,"capture":c.pin,
        "sample_id":id,"pose_status":c.sample.pose_status,"seed":seed,"capture_crop":c.frame.crop,
        "source_sha256":c.sample.source_sha256,"rgb8_sha256":c.sample.rgb8_sha256,"mask8_sha256":c.sample.mask8_sha256,
        "suggestions":suggestions,"elapsed_us":start.elapsed().as_micros()}),
    )
}
