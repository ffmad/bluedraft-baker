//! Read uncompressed static geometry in world space. Bake against one shared
//! coordinate system, then restore the requested local pivots on export.
use crate::{atlas, config::Options, shading::Style};
use anyhow::{ensure, Context, Result};
use glam::{DMat4, DQuat, DVec3, Vec2, Vec3, Vec4};
use serde_json::{json, Value as V};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};
#[derive(Clone, Copy, Default)]
pub struct Vertex {
    pub p: Vec3,
    pub n: Vec3,
    pub t: Vec4,
    pub uv: Vec2,
}
pub type Face = [usize; 3];
#[derive(Default)]
pub struct Mesh {
    pub verts: Vec<Vertex>,
    pub faces: Vec<Face>,
}

#[derive(Clone)]
pub struct Meta {
    pub name: String,
    pub xf: V,
    pub extras: V,
    pub world: DMat4,
}
impl Meta {
    fn new(node: &V, name: &str, world: DMat4) -> Self {
        let mut xf = json!({});
        for k in ["translation", "rotation", "scale", "matrix"] {
            if let Some(v) = node.get(k) {
                xf[k] = v.clone();
            }
        }
        Self {
            name: name.into(),
            xf,
            extras: node["extras"].clone(),
            world,
        }
    }
}
pub struct Scene {
    pub parts: Vec<Part>,
    pub root: Option<Meta>,
    pub layers: HashMap<String, Meta>,
    pub extras: V,
    pub y_shift: f32,
    pub diag: f32,
}
pub struct Part {
    pub name: String,
    pub layer: String,
    pub mat_name: String,
    pub extras: V,
    pub mesh: Mesh,
    pub style: Style,
    pub weight: f64,
    pub material: usize,
}
impl Part {
    pub fn ecad(&self) -> bool {
        self.extras.flag("bluedraft_ecad", false)
    }
    pub fn sub(&self, faces: &[Face], boost: f32) -> Self {
        let mesh = self.mesh.sub(faces);
        let weight = mesh.area().max(1e-5) * self.style.weight * boost as f64;
        Self {
            name: self.name.clone(),
            layer: self.layer.clone(),
            mat_name: self.mat_name.clone(),
            extras: self.extras.clone(),
            mesh,
            style: self.style.clone(),
            weight,
            material: 0,
        }
    }
}
pub fn bounds(points: impl Iterator<Item = Vec3>) -> (Vec3, Vec3) {
    points.fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| {
        (a.min(p), b.max(p))
    })
}
pub fn frame(n: Vec3, t: Vec3, b: Vec3) -> Vec4 {
    let u = (t - n * n.dot(t))
        .try_normalize()
        .unwrap_or_else(|| n.any_orthonormal_vector());
    u.extend(if n.cross(u).dot(b) < 0.0 { -1.0 } else { 1.0 })
}
// Match the pairwise summation of float32 CAD triangle areas. Equal weights
// otherwise break ties differently in the stable atlas packer.
fn sum(a: &[f32]) -> f32 {
    if a.len() <= 7 {
        return a.iter().sum();
    }
    if a.len() <= 128 {
        let (chunks, rest) = a.as_chunks::<8>();
        let mut v = [0f32; 8];
        for chunk in chunks {
            for i in 0..8 {
                v[i] += chunk[i];
            }
        }
        return rest.iter().fold(
            ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7])),
            |s, x| s + x,
        );
    }
    let k = (a.len() / 16) * 8;
    sum(&a[..k]) + sum(&a[k..])
}
impl Mesh {
    pub fn points(&self, face: Face) -> [Vec3; 3] {
        face.map(|i| self.verts[i].p)
    }
    pub fn normal(&self, face: Face) -> Vec3 {
        let [a, b, c] = self.points(face);
        (b - a).cross(c - a)
    }
    pub fn area(&self) -> f64 {
        let values: Vec<_> = self
            .faces
            .iter()
            .map(|&f| self.normal(f).length())
            .collect();
        0.5 * sum(&values) as f64
    }
    pub fn sub(&self, faces: &[Face]) -> Mesh {
        let mut map = vec![usize::MAX; self.verts.len()];
        for &i in faces.iter().flatten() {
            map[i] = 0;
        }
        let mut verts = vec![];
        for (i, index) in map.iter_mut().enumerate() {
            if *index == 0 {
                *index = verts.len();
                verts.push(self.verts[i]);
            }
        }
        Mesh {
            verts,
            faces: faces.iter().map(|f| f.map(|i| map[i])).collect(),
        }
    }
    pub fn uv_bounds(&self) -> (Vec2, Vec2) {
        self.verts
            .iter()
            .fold((Vec2::INFINITY, Vec2::NEG_INFINITY), |(a, b), v| {
                (a.min(v.uv), b.max(v.uv))
            })
    }
    pub fn tangents(&mut self) {
        let mut acc = vec![(DVec3::ZERO, DVec3::ZERO); self.verts.len()];
        for &face in &self.faces {
            let [a, b, c] = face.map(|i| self.verts[i]);
            let (u, v) = (b.uv - a.uv, c.uv - a.uv);
            let det = u.perp_dot(v);
            if det.abs() <= 1e-12 {
                continue;
            }
            let (x, y) = (b.p - a.p, c.p - a.p);
            let t = (x * v.y - y * u.y) / det;
            let b = (y * u.x - x * v.x) / det;
            for i in face {
                acc[i].0 += t.as_dvec3();
                acc[i].1 += b.as_dvec3();
            }
        }
        for (v, (t, b)) in self.verts.iter_mut().zip(acc) {
            let n = v.n.as_dvec3();
            let ortho = t - n * t.dot(n);
            let axis = if v.n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            let tangent = if ortho.length() < 1e-6 {
                axis.cross(v.n).normalize()
            } else {
                ortho.normalize().as_vec3()
            };
            v.t = tangent.extend(if v.n.cross(tangent).as_dvec3().dot(b) >= 0.0 {
                1.0
            } else {
                -1.0
            });
        }
    }
}
pub fn matrix(node: &V) -> Result<DMat4> {
    if !node["matrix"].is_null() {
        return Ok(serde_json::from_value(node["matrix"].clone())?);
    }
    let vec = |k: &str, d: DVec3| -> Result<DVec3> {
        Ok(if node[k].is_null() {
            d
        } else {
            serde_json::from_value(node[k].clone())?
        })
    };
    let q: DQuat = if node["rotation"].is_null() {
        DQuat::IDENTITY
    } else {
        serde_json::from_value(node["rotation"].clone())?
    };
    Ok(DMat4::from_scale_rotation_translation(
        vec("scale", DVec3::ONE)?,
        q.normalize(),
        vec("translation", DVec3::ZERO)?,
    ))
}
fn extract(prim: &gltf::Primitive<'_>, blob: &[u8], world: DMat4) -> Result<Mesh> {
    ensure!(
        prim.mode() == gltf::mesh::Mode::Triangles && prim.morph_targets().next().is_none(),
        "Expected static triangles"
    );
    let reader = prim.reader(|_| Some(blob));
    let mut verts: Vec<_> = reader
        .read_positions()
        .context("Missing positions")?
        .map(|p| Vertex {
            p: world.transform_point3(Vec3::from(p).as_dvec3()).as_vec3(),
            ..Default::default()
        })
        .collect();
    ensure!(
        !verts.is_empty() && verts.iter().all(|v| v.p.is_finite()),
        "Invalid positions"
    );
    let idx: Vec<usize> = match reader.read_indices() {
        Some(idx) => idx.into_u32().map(|v| v as usize).collect(),
        None => (0..verts.len()).collect(),
    };
    ensure!(
        !idx.is_empty() && idx.len().is_multiple_of(3) && idx.iter().all(|&i| i < verts.len()),
        "Invalid triangle indices"
    );
    let mirrored = world.determinant() < 0.0;
    let faces: Vec<_> = idx
        .as_chunks::<3>()
        .0
        .iter()
        .map(|i| {
            if mirrored {
                [i[0], i[2], i[1]]
            } else {
                [i[0], i[1], i[2]]
            }
        })
        .collect();
    if let Some(ns) = reader.read_normals() {
        ensure!(ns.len() == verts.len(), "Mismatched normals");
        let m = world.inverse().transpose();
        for (v, n) in verts.iter_mut().zip(ns) {
            v.n = m
                .transform_vector3(Vec3::from(n).as_dvec3())
                .normalize_or_zero()
                .as_vec3();
        }
    } else {
        for &[a, b, c] in &faces {
            let n = (verts[b].p - verts[a].p)
                .cross(verts[c].p - verts[a].p)
                .normalize_or_zero();
            for i in [a, b, c] {
                verts[i].n += n;
            }
        }
    }
    for v in &mut verts {
        v.n = v.n.try_normalize().unwrap_or(Vec3::Y);
    }
    let mut mesh = Mesh { verts, faces };
    if let Some(uv) = reader.read_tex_coords(0) {
        let uv = uv.into_f32();
        ensure!(uv.len() == mesh.verts.len(), "Mismatched UV coordinates");
        for (v, t) in mesh.verts.iter_mut().zip(uv) {
            v.uv = t.into();
            ensure!(v.uv.is_finite(), "Invalid UV");
        }
        if let Some(tan) = reader.read_tangents() {
            ensure!(tan.len() == mesh.verts.len(), "Mismatched tangents");
            for (v, t) in mesh.verts.iter_mut().zip(tan) {
                let t = Vec4::from_array(t);
                let u = world.transform_vector3(t.truncate().as_dvec3()).as_vec3();
                v.t = (u - v.n * u.dot(v.n))
                    .try_normalize()
                    .unwrap_or_else(|| v.n.any_orthonormal_vector())
                    .extend(if mirrored { -t.w } else { t.w });
            }
        } else {
            mesh.tangents();
        }
    } else {
        mesh = atlas::box_uv(&mesh)?;
    }
    Ok(mesh)
}
pub fn load(path: &Path, cfg: &V) -> Result<Scene> {
    let bytes = std::fs::read(path).with_context(|| format!("Reading {path:?}"))?;
    let glb = gltf::binary::Glb::from_slice(&bytes)?;
    let raw: V = serde_json::from_slice(&glb.json)?;
    let blob = glb.bin.context("Missing GLB binary chunk")?;
    ensure!(
        raw["buffers"].items().len() == 1
            && raw["buffers"][0]["uri"].is_null()
            && raw["buffers"][0].usize("byteLength", usize::MAX) <= blob.len(),
        "Supply one embedded GLB buffer"
    );
    for view in raw["bufferViews"].items() {
        ensure!(
            view["extensions"]["EXT_meshopt_compression"].is_null(),
            "Decompress Meshopt before baking"
        );
        ensure!(
            view.usize("byteOffset", 0)
                .checked_add(view.usize("byteLength", usize::MAX))
                .is_some_and(|n| n <= blob.len()),
            "Truncated GLB buffer view"
        );
    }
    // Index and view validation is especially important for malformed GLBs. The
    // glTF readers assume a non-empty accessor when computing the final stride.
    for accessor in raw["accessors"].items() {
        ensure!(accessor.usize("count", 0) > 0, "Empty accessor");
    }
    let doc = gltf::Document::from_json(serde_json::from_slice(&glb.json)?)?;
    let roots: Vec<_> = doc
        .default_scene()
        .or_else(|| doc.scenes().next())
        .context("Missing scene")?
        .nodes()
        .collect();
    let mut scene = Scene {
        parts: vec![],
        root: None,
        layers: HashMap::new(),
        extras: raw["asset"]["extras"].clone(),
        y_shift: 0.,
        diag: 0.,
    };
    let single = roots.len() == 1;
    let mut seen = HashSet::new();
    let mut todo: Vec<_> = roots
        .into_iter()
        .rev()
        .map(|n| (n, DMat4::IDENTITY, None::<String>, true))
        .collect();
    let layers = cfg["layers"].items();
    while let Some((node, parent, current, is_root)) = todo.pop() {
        let i = node.index();
        ensure!(seen.insert(i), "Repeated scene node {i}");
        let nd = &raw["nodes"][i];
        let name = node
            .name()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("node_{i}"));
        let world = parent * matrix(nd)?;
        ensure!(
            world.is_finite() && world.determinant() != 0.,
            "Non-invertible transform on {name}"
        );
        ensure!(node.skin().is_none(), "Bake before skinning: {name}");
        ensure!(
            nd["extensions"]["EXT_mesh_gpu_instancing"].is_null(),
            "Expand GPU instances before baking: {name}"
        );
        if is_root && single {
            scene.root = Some(Meta::new(nd, &name, world));
        }
        let auto = layers.is_empty()
            && current.is_none()
            && nd.get("children").is_some()
            && node.mesh().is_none()
            && !(single && is_root);
        let layer = if cfg["group_mode"] == "layers" && (auto || layers.iter().any(|k| k == &name))
        {
            scene
                .layers
                .insert(name.clone(), Meta::new(nd, &name, world));
            Some(name.clone())
        } else {
            current
        };
        if let Some(mesh) = node.mesh() {
            for prim in mesh.primitives() {
                let mat = prim.material();
                let material = mat
                    .index()
                    .map(|k| &raw["materials"][k])
                    .unwrap_or(&V::Null);
                let mat_name = mat.name().map(str::to_owned).unwrap_or_else(|| {
                    format!(
                        "mat_{}",
                        mat.index().map_or("None".into(), |i| i.to_string())
                    )
                });
                let style = Style::resolve(&name, &mat_name, material, cfg)?;
                let mesh =
                    extract(&prim, &blob, world).with_context(|| format!("Reading {name}"))?;
                let weight = mesh.area().max(1e-5) * style.weight;
                scene.parts.push(Part {
                    name: name.clone(),
                    layer: layer
                        .clone()
                        .unwrap_or_else(|| cfg.text("root_name", "baked_asset").into()),
                    mat_name,
                    extras: nd["extras"].clone(),
                    style,
                    weight,
                    mesh,
                    material: 0,
                });
            }
        }
        let children: Vec<_> = node.children().collect();
        todo.extend(
            children
                .into_iter()
                .rev()
                .map(|n| (n, world, layer.clone(), false)),
        );
    }
    ensure!(!scene.parts.is_empty(), "No mesh instances in input");
    let (min, max) = bounds(
        scene
            .parts
            .iter()
            .flat_map(|p| p.mesh.verts.iter().map(|v| v.p)),
    );
    scene.diag = (max - min).length().max(1e-4);
    if !cfg.flag("preserve_layer_transforms", false) && cfg.flag("ground_y0", true) {
        scene.y_shift = min.y;
    }
    for part in &mut scene.parts {
        let verts = &mut part.mesh.verts;
        for v in &mut *verts {
            v.p.y -= scene.y_shift;
        }
        if cfg.flag("cull_underside", false)
            && verts.iter().all(|v| v.p.y < 0.02)
            && verts.iter().map(|v| v.n.y).sum::<f32>() < -0.85 * verts.len() as f32
        {
            part.weight *= 0.08;
        }
    }
    Ok(scene)
}
