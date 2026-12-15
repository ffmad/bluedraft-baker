//! Explicit, bounded-distortion panel projection for relatively random,
//! seamless detail. The old channel still serves e.g. base art and cutouts.
pub mod atlas;
mod frame;
mod write;
use super::{read::Triangles, *};
use glam::DMat4;
use gltf::Semantic;
use std::collections::BTreeMap;

pub fn apply(d: &mut Document, index: usize, tile_mm: f64) -> Result<(u32, Value)> {
    build(d, index, tile_mm, None)
}
pub fn wrap(
    d: &mut Document,
    index: usize,
    tile_mm: f64,
    n: usize,
) -> Result<(u32, Value, atlas::Atlas)> {
    let mut atlas = atlas::Atlas::default();
    let (channel, mut details) = build(d, index, tile_mm, Some(&mut atlas))?;
    details["atlas"] = atlas.layout(d, n)?;
    Ok((channel, details, atlas))
}
fn build(
    d: &mut Document,
    index: usize,
    tile_mm: f64,
    mut capture: Option<&mut atlas::Atlas>,
) -> Result<(u32, Value)> {
    let doc = read::parse(d)?;
    let ext = &d.root["materials"][index]["extensions"];
    ensure!(
        ext.get("KHR_materials_anisotropy").is_none()
            && ext["KHR_materials_clearcoat"]
                .get("clearcoatNormalTexture")
                .is_none(),
        "other tangent-space material effects would be affected by panel projection"
    );
    let mut transforms = BTreeMap::new();
    for (node, world, changes) in read::scene(&doc)? {
        let Some(mesh) = node.mesh() else { continue };
        if !mesh
            .primitives()
            .any(|p| p.material().index() == Some(index))
        {
            continue;
        }
        ensure!(
            !changes
                && node.skin().is_none()
                && d.root["nodes"][node.index()]["extensions"]
                    .get("EXT_mesh_gpu_instancing")
                    .is_none(),
            "panel projection requires rigid transforms without GPU instancing"
        );
        if let Some(other) = transforms.insert(mesh.index(), world) {
            ensure!(
                congruent(world, other),
                "a shared mesh has incompatible scales across its instances"
            );
            transforms.insert(mesh.index(), other);
        }
    }
    let mut work = vec![];
    let mut channel = None;
    for mesh in doc.meshes() {
        for p in mesh
            .primitives()
            .filter(|p| p.material().index() == Some(index))
        {
            let mat = *transforms
                .get(&mesh.index())
                .context("a material user is outside the scene")?;
            let next = p
                .attributes()
                .filter_map(|(semantic, _)| match semantic {
                    Semantic::TexCoords(n) => Some(n),
                    _ => None,
                })
                .max()
                .map_or(0, |n| n.saturating_add(1));
            ensure!(
                next < 4 && channel.is_none_or(|c| c == next),
                "all target primitives need the same next free UV channel from 0 to 3"
            );
            channel = Some(next);
            work.push(write::Target {
                index: mesh.index(),
                primitive: p,
                world: mat,
            });
        }
    }
    let channel = channel.context("no primitives")?;
    let mut charts = vec![];
    for p in work {
        charts.push(p.apply(d, &doc, channel, tile_mm, capture.as_deref_mut())?);
    }
    d.root["buffers"][0]["byteLength"] = json!(d.bin.len());
    // Re-open the actual appended accessors and check scale, including float
    // quantization. The reference is the requested tile scale, not the fitted
    // median that could conceal a systematic error on the whole mesh.
    let row = read::collect(d, Some(index), channel, Some([tile_mm; 2]))?
        .pop()
        .context("missing result")?;
    row.span()?;
    let fit = row.fit.as_ref().context("no fit")?;
    ensure!(
        fit.p95_relative_error < 0.075 && fit.within_tolerance >= 0.9999,
        "projected UVs fell outside the physical scale budget"
    );
    Ok((channel, json!({"charts":charts,"measurement":row})))
}

fn congruent(a: DMat4, b: DMat4) -> bool {
    let relative = b * a.inverse();
    super::read::similarity(relative) && (relative.x_axis.truncate().length() - 1.).abs() < 1e-5
}
