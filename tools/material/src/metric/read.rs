use super::*;
use glam::{DMat4, Mat4, Vec2, Vec3};
use gltf::{
    accessor::{DataType as Ty, Dimensions as Dim},
    mesh::{Mode, Primitive, Semantic},
    Accessor,
};
use std::collections::BTreeMap;

pub(super) fn parse(d: &Document) -> Result<gltf::Document> {
    let root = &d.root;
    let bound = root["buffers"][0]["byteLength"]
        .as_u64()
        .context("missing buffer length")?;
    for view in root["bufferViews"]
        .as_array()
        .context("missing buffer views")?
    {
        ensure!(
            view["extensions"].get("EXT_meshopt_compression").is_none()
                && view["extensions"].get("KHR_meshopt_compression").is_none(),
            "use an uncompressed GLB for scale analysis"
        );
        ensure!(
            view["byteOffset"]
                .as_u64()
                .unwrap_or(0)
                .checked_add(view["byteLength"].as_u64().context("buffer length")?)
                .is_some_and(|n| n <= bound),
            "truncated buffer view"
        );
    }
    // The gltf crate doesn't register the image codecs commonly emitted by
    // Baker. Validate a geometry-only view with those image indices promoted
    // to ordinary source references. Keep the actual material graph verbatim.
    let mut geometry = root.clone();
    let codecs = ["EXT_texture_webp", "KHR_texture_basisu", "EXT_texture_avif"];
    if let Some(required) = geometry
        .get_mut("extensionsRequired")
        .and_then(Value::as_array_mut)
    {
        required.retain(|v| !v.as_str().is_some_and(|s| codecs.contains(&s)));
    }
    if let Some(textures) = geometry.get_mut("textures").and_then(Value::as_array_mut) {
        for tex in textures {
            if tex.get("source").is_none() {
                if let Some(id) = codecs
                    .iter()
                    .find_map(|&k| tex["extensions"][k]["source"].as_u64())
                {
                    tex["source"] = json!(id)
                }
            }
        }
    }
    let doc = gltf::Document::from_json(serde_json::from_value(geometry)?)?;
    ensure!(
        doc.scenes().len() == 1,
        "UV auto-scale requires exactly one scene"
    );
    Ok(doc)
}
pub(super) fn check(a: &Accessor<'_>) -> Result<()> {
    ensure!(
        a.count() > 0 && a.sparse().is_none(),
        "non-empty, dense accessors required for geometry and UVs"
    );
    let view = a.view().context("no buffer view")?;
    let stride = view.stride().unwrap_or_else(|| a.size());
    ensure!(
        stride >= a.size()
            && (a.count() - 1)
                .checked_mul(stride)
                .and_then(|n| n.checked_add(a.offset()))
                .and_then(|n| n.checked_add(a.size()))
                .is_some_and(|n| n <= view.length()),
        "invalid accessor range or stride"
    );
    Ok(())
}

pub(super) struct Triangles {
    pub positions: Vec<DVec3>,
    pub indices: Vec<usize>,
}
pub(super) fn triangles(p: &Primitive<'_>, world: DMat4, data: &[u8]) -> Result<Triangles> {
    let positions = p.get(&Semantic::Positions).context("missing positions")?;
    check(&positions)?;
    ensure!(
        positions.data_type() == Ty::F32 && positions.dimensions() == Dim::Vec3,
        "use floating-point positions"
    );
    let reader = p.reader(|_| Some(data));
    let ps = reader
        .read_positions()
        .context("invalid positions")?
        .map(|v| world.transform_point3(Vec3::from(v).as_dvec3()) * 1000.)
        .collect::<Vec<_>>();
    ensure!(ps.iter().all(|p| p.is_finite()), "non-finite position");
    let idx: Vec<usize> = if let Some(i) = p.indices() {
        check(&i)?;
        ensure!(
            i.dimensions() == Dim::Scalar && matches!(i.data_type(), Ty::U8 | Ty::U16 | Ty::U32),
            "invalid triangle index encoding"
        );
        reader
            .read_indices()
            .context("invalid indices")?
            .into_u32()
            .map(|x| x as usize)
            .collect()
    } else {
        (0..ps.len()).collect()
    };
    ensure!(
        idx.len().is_multiple_of(3) && idx.iter().all(|&i| i < ps.len()),
        "invalid triangle indices"
    );

    Ok(Triangles {
        positions: ps,
        indices: idx,
    })
}
fn add(s: &mut Stats, p: Primitive<'_>, world: DMat4, data: &[u8], channel: u32) -> Result<()> {
    let Triangles {
        positions: ps,
        indices: idx,
    } = triangles(&p, world, data)?;
    let reader = p.reader(|_| Some(data));
    let ts = if let Some(t) = p.get(&Semantic::TexCoords(channel)) {
        check(&t)?;
        ensure!(
            t.dimensions() == Dim::Vec2
                && (t.data_type() == Ty::F32
                    || (t.normalized() && matches!(t.data_type(), Ty::U8 | Ty::U16))),
            "invalid TEXCOORD encoding"
        );
        let v = reader
            .read_tex_coords(channel)
            .context("invalid TEXCOORD")?
            .into_f32()
            .map(|v| Vec2::from(v).as_dvec2())
            .collect::<Vec<_>>();
        ensure!(
            v.len() == ps.len() && v.iter().all(|uv| uv.is_finite()),
            "invalid UV coordinates"
        );
        Some(v)
    } else {
        None
    };

    for tri in idx.as_chunks::<3>().0 {
        s.face(tri.map(|i| ps[i]), ts.as_ref().map(|t| tri.map(|i| t[i])))?;
    }
    Ok(())
}
pub(super) fn similarity(m: DMat4) -> bool {
    let [a, b, c] = [
        m.x_axis.truncate(),
        m.y_axis.truncate(),
        m.z_axis.truncate(),
    ];
    let eps = a.length_squared() * 1e-5;
    (a.length_squared() - b.length_squared()).abs() < eps
        && (a.length_squared() - c.length_squared()).abs() < eps
        && a.dot(b).abs() < eps
        && a.dot(c).abs() < eps
        && b.dot(c).abs() < eps
}
pub(super) fn scene(doc: &gltf::Document) -> Result<Vec<(gltf::Node<'_>, DMat4, bool)>> {
    let mut visits = Vec::new();
    let mut dynamic = BTreeSet::new();
    let mut rotating = BTreeSet::new();
    for channel in doc.animations().flat_map(|a| a.channels()) {
        use gltf::animation::Property;
        let target = channel.target();
        match target.property() {
            Property::Scale | Property::MorphTargetWeights => {
                dynamic.insert(target.node().index());
            }
            Property::Rotation => {
                rotating.insert(target.node().index());
            }
            Property::Translation => {}
        }
    }
    let mut seen = BTreeSet::new();
    let mut stack = doc
        .scenes()
        .next()
        .context("no scene")?
        .nodes()
        .map(|n| (n, DMat4::IDENTITY, false))
        .collect::<Vec<_>>();
    while let Some((node, parent, moving_scale)) = stack.pop() {
        let index = node.index();
        ensure!(seen.insert(index), "cycle or repeated scene node {index}");
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix()).as_dmat4();
        ensure!(
            world.is_finite() && world.determinant() != 0.,
            "invalid transform on node {index}"
        );
        let changes = moving_scale
            || dynamic.contains(&index)
            || (rotating.contains(&index) && !similarity(parent));
        stack.extend(node.children().map(|n| (n, world, changes)));

        visits.push((node, world, changes));
    }
    Ok(visits)
}
pub(super) fn collect(
    d: &Document,
    idx: Option<usize>,
    channel: u32,
    check_span: Option<[f64; 2]>,
) -> Result<Vec<Measurement>> {
    let doc = parse(d)?;
    let mut stats = BTreeMap::<usize, (usize, Stats)>::new();
    for m in doc
        .materials()
        .filter_map(|m| m.index())
        .filter(|&i| idx.is_none_or(|n| n == i))
    {
        stats.insert(m, (0, Stats::default()));
    }
    for mesh in doc.meshes() {
        for p in mesh.primitives() {
            if let Some((count, _)) = p.material().index().and_then(|i| stats.get_mut(&i)) {
                *count += 1
            }
        }
    }
    for (node, world, changes) in scene(&doc)? {
        let index = node.index();
        let Some(mesh) = node.mesh() else { continue };
        for p in mesh.primitives() {
            let Some((_, s)) = p.material().index().and_then(|i| stats.get_mut(&i)) else {
                continue;
            };
            s.draws += 1;
            s.primitives.insert((mesh.index(), p.index()));
            s.nodes.insert(index);
            if changes || node.skin().is_some() || p.morph_targets().next().is_some() {
                s.issue("non-rigid or animated scale; rest measurement only")
            }
            if d.root["nodes"][index]["extensions"]
                .get("EXT_mesh_gpu_instancing")
                .is_some()
            {
                s.issue("expand GPU instances first");
                continue;
            }
            if p.mode() != Mode::Triangles {
                s.issue("requires triangle lists");
                continue;
            }
            if d.root["meshes"][mesh.index()]["primitives"][p.index()]["extensions"]
                .get("KHR_draco_mesh_compression")
                .is_some()
            {
                s.issue("decompress Draco geometry first");
                continue;
            }
            let n = p
                .indices()
                .or_else(|| p.get(&Semantic::Positions))
                .context("missing positions")?
                .count();
            ensure!(
                n / 3 <= 4_000_000usize.saturating_sub(s.count),
                "UV analysis capped at four million triangles per material"
            );
            add(s, p, world, &d.bin, channel).with_context(|| format!("node {index}"))?;
        }
    }
    Ok(stats
        .into_iter()
        .map(|(i, (count, s))| {
            s.summary(
                i,
                d.root["materials"][i]["name"].as_str(),
                count,
                check_span,
            )
        })
        .collect())
}
