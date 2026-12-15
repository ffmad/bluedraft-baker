//! Reindex by (source vertex, panel) and append only. Refuse data that
//! requires vertex remapping outside a primitive or cannot be preserved.
use super::*;
use glam::Vec3;
use gltf::{
    accessor::{DataType, Dimensions},
    Semantic,
};
use std::collections::HashMap;

fn append(
    d: &mut Document,
    mut accessor: Value,
    bytes: &[u8],
    stride: Option<usize>,
) -> Result<usize> {
    let offset = d.bin.len();
    d.bin.extend(bytes);
    d.bin.resize(d.bin.len().next_multiple_of(4), 0);
    let mut view = json!({"buffer":0,"byteOffset":offset,"byteLength":bytes.len(),
        "target":if stride.is_some(){34962}else{34963}});
    if let Some(stride) = stride {
        view["byteStride"] = json!(stride);
    }
    let id = d.push("bufferViews", view)?;
    accessor["bufferView"] = json!(id);
    accessor["byteOffset"] = json!(0);
    d.push("accessors", accessor)
}

fn duplicate(
    d: &mut Document,
    doc: &gltf::Document,
    index: usize,
    order: &[usize],
    vertices: usize,
) -> Result<usize> {
    let a = doc
        .accessors()
        .nth(index)
        .context("invalid vertex accessor")?;
    read::check(&a)?;
    ensure!(
        a.count() == vertices,
        "different vertex counts in primitive"
    );
    let view = a.view().context("no vertex buffer")?;
    let off = view.offset() + a.offset();
    let size = a.size();
    ensure!(
        (1..=16).contains(&size),
        "only scalar and vector vertex attributes supported"
    );
    let step = view.stride().unwrap_or(size);
    let stride = size.next_multiple_of(4);
    let mut bytes = vec![0u8; order.len() * stride];
    for (&src, row) in order.iter().zip(bytes.chunks_exact_mut(stride)) {
        let pos = off + src * step;
        row[..size].copy_from_slice(&d.bin[pos..pos + size]);
    }
    let mut meta = d.root["accessors"][index].clone();
    ensure!(
        meta.get("extensions").is_none(),
        "vertex attribute has extension data"
    );
    meta["count"] = json!(order.len());
    append(d, meta, &bytes, Some(stride))
}

pub(super) struct Target<'a> {
    pub index: usize,
    pub primitive: gltf::Primitive<'a>,
    pub world: DMat4,
}
impl Target<'_> {
    pub fn apply(
        &self,
        d: &mut Document,
        doc: &gltf::Document,
        channel: u32,
        tile_mm: f64,
        capture: Option<&mut atlas::Atlas>,
    ) -> Result<Value> {
        let world = self.world;
        let p = &self.primitive;
        let path = (self.index, p.index());
        let mut prim = d.root["meshes"][path.0]["primitives"][path.1].clone();
        ensure!(
            p.mode() == gltf::mesh::Mode::Triangles
                && p.morph_targets().next().is_none()
                && prim.get("extensions").is_none(),
            "projection requires plain rigid triangle lists"
        );
        let norm = p.get(&Semantic::Normals).context("missing normals")?;
        read::check(&norm)?;
        ensure!(
            norm.data_type() == DataType::F32 && norm.dimensions() == Dimensions::Vec3,
            "use floating-point vertex normals"
        );
        let normals = p
            .reader(|_| Some(&d.bin))
            .read_normals()
            .context("invalid normals")?
            .map(|n| Vec3::from(n).as_dvec3())
            .collect::<Vec<_>>();
        let mut geo = read::triangles(p, world, &d.bin)?;
        ensure!(
            normals.len() == geo.positions.len(),
            "mismatched normal count"
        );
        ensure!(
            geo.indices.len() <= 3_000_000,
            "panel projection capped at one million triangles per primitive"
        );
        // Remove large absolute translations before conversion to f32 UVs.
        let origin = geo.positions[geo.indices[0]];
        for p in &mut geo.positions {
            *p -= origin;
        }
        let mut chart = frame::chart(&geo, tile_mm)?;
        if capture.is_some() {
            chart.align_rectangles(&geo);
        }
        let mut used = BTreeSet::new();
        let mut order = Vec::new();
        let mut vertex_map = HashMap::new();
        let mut uv = Vec::new();
        let mut tangents = Vec::new();
        let mut points = vec![];
        let mut indices = Vec::with_capacity(geo.indices.len() * 4);
        for (&src, &face) in geo
            .indices
            .iter()
            .zip(chart.labels.iter().flat_map(|x| [x; 3]))
        {
            let panel = chart.layers[face];
            used.insert(face);
            let id = match vertex_map.entry((src, face)) {
                std::collections::hash_map::Entry::Occupied(v) => *v.get(),
                std::collections::hash_map::Entry::Vacant(v) => {
                    let idx = order.len() as u32;
                    order.push(src);
                    let values = (panel.map(geo.positions[src]) / tile_mm).as_vec2();
                    ensure!(
                        values.is_finite() && values.abs().max_element() < 65536.,
                        "insufficient UV precision at this scale"
                    );
                    for f in values.to_array() {
                        uv.extend(f.to_le_bytes())
                    }
                    let tangent = panel.tangent(world, normals[src])?;
                    if capture.is_some() {
                        points.push(atlas::Point::new(
                            face,
                            world,
                            geo.positions[src] + origin,
                            normals[src],
                            tangent,
                            panel.map(geo.positions[src]),
                        ));
                    }
                    for f in tangent {
                        tangents.extend(f.to_le_bytes())
                    }
                    v.insert(idx);
                    idx
                }
            };
            indices.extend(id.to_le_bytes());
        }
        let attrs = prim["attributes"]
            .as_object_mut()
            .context("invalid primitive")?;
        ensure!(
            attrs
                .keys()
                .all(|s| !s.starts_with("JOINTS_") && !s.starts_with("WEIGHTS_")),
            "projection on skinned attributes is unsupported"
        );
        // Keep all source vertices, including unused extrema when min/max
        // metadata exists. Unreferenced rows may have no legitimate normal.
        let mut retained = vec![false; geo.positions.len()];
        for &src in &order {
            retained[src] = true
        }
        for (i, &used) in retained.iter().enumerate() {
            if !used {
                order.push(i);
                uv.extend([0u8; 8]);
                let n = normals[i].try_normalize().context("zero normal")?;
                for f in n.any_orthonormal_vector().as_vec3().extend(1.).to_array() {
                    tangents.extend(f.to_le_bytes())
                }
            }
        }
        let original = geo.positions.len();
        if order.len() != original || !order.iter().copied().eq(0..original) {
            for (name, value) in attrs.iter_mut() {
                if name == "TANGENT" {
                    continue;
                }
                let id = value.as_u64().context("invalid vertex accessor")? as usize;
                *value = json!(duplicate(d, doc, id, &order, original)?);
            }
        }
        let meta = |kind: &str| json!({"componentType":5126,"type":kind,"count":order.len()});
        let transfer = capture.is_some();
        if let Some(layout) = capture {
            layout.collect(points, &indices, d.bin.len(), chart.layers.len())?;
        }
        let coords = append(d, meta("VEC2"), &uv, Some(8))?;
        let tangent = append(d, meta("VEC4"), &tangents, Some(16))?;
        attrs.insert(format!("TEXCOORD_{channel}"), json!(coords));
        attrs.insert("TANGENT".into(), json!(tangent));
        let idx = append(
            d,
            json!({"componentType":5125,"type":"SCALAR","count":geo.indices.len()}),
            &indices,
            None,
        )?;
        prim["indices"] = json!(idx);
        d.root["meshes"][path.0]["primitives"][path.1] = prim;
        Ok(
            json!({"mesh":path.0,"primitive":path.1,"triangles":geo.indices.len()/3,
            "input_vertices":original,"output_vertices":order.len(),"panels":used.len(),
            "joined_edge_mm":chart.join_length,"phase_rms_tiles":if transfer{None}else{Some(chart.phase_rms)}}),
        )
    }
}
