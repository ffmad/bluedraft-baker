//! Structural specimen of the loom itself. Cross-sections are fluted ellipses.
//! Caps close each cut end. Separate warp and weft textures continue the
//! correct dye below visible crossings. Only the core provides displacement.
use super::{Channel, Loom};
use crate::{
    bundle,
    glb::Document,
    recipe::{Field, Layer, Recipe},
    specimen::Patch,
};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{f32::consts::TAU, path::Path};

// Keep ring spacing small enough that linearizing over/under crossings
// consumes only a small fraction of the design clearance.
const STEPS: usize = 16;

fn primary(r: &Recipe, channel: Channel) -> Result<&Layer> {
    let mut list = r
        .layers
        .iter()
        .filter(|l| matches!(l.field,Field::Yarn{channel:c} if c==channel));
    let layer = list
        .next()
        .with_context(|| format!("loom needs a {channel:?} layer"))?;
    ensure!(list.next().is_none(), "ambiguous {channel:?} layer");
    ensure!(
        layer.mask.is_none()
            && layer.opacity == 1.
            && layer.cutouts.is_empty()
            && layer.weather.is_none(),
        "structural {channel:?} layer must be unmasked and opaque"
    );
    Ok(layer)
}

struct Geometry {
    model: Loom,
    seed: u32,
    cells: usize,
    sides: usize,
    pitch: f32,
    thickness: f32,
}
impl Geometry {
    fn new(r: &Recipe, limit: Option<usize>) -> Result<Self> {
        let mut model = r.loom.context("recipe has no structural loom")?;
        model.math = r.math;
        let cells = limit.unwrap_or((model.threads as usize).min(12));
        ensure!(
            (1..=24).contains(&cells) && cells <= model.threads as usize,
            "use 1..=24 threads within the source tile"
        );
        let sides = 32.max(model.plies as usize * 12);
        let total = 2 * cells * ((STEPS * cells + 3) * sides + 2);
        ensure!(
            total <= 750_000,
            "specimen exceeds 750,000 vertices, decrease --threads"
        );
        let pitch = r.tile_mm / model.threads as f32;
        let height = primary(r, Channel::Height)?;
        ensure!(
            (0.01 * pitch..=1.6 * pitch).contains(&height.relief_mm),
            "the height layer needs physical relief between 0.01 and 1.6 thread pitches"
        );
        Ok(Self {
            model,
            seed: Loom::seed(r.seed),
            cells,
            sides,
            pitch: pitch * 0.001,
            thickness: height.relief_mm * 0.001,
        })
    }
    fn vertex(&self, line: usize, warp: bool, along: f32, theta: f32) -> [f32; 3] {
        let (s, c) = theta.sin_cos();
        let (centre, b, _) = self.model.section(self.seed, line as i32, warp, c, along);
        let half = self.cells as f32 * 0.5;
        let p = (line as f32 + 0.5 + self.model.fill * 0.5 * c - half) * self.pitch;
        let t = (along - half) * self.pitch;
        let h = (centre + s * b) * self.thickness;
        if warp {
            [p, h, t]
        } else {
            [t, h, p]
        }
    }
    fn make(&self, warp: bool) -> Patch {
        let mut patch = Patch::default();
        let m = self.sides;
        let last = STEPS * self.cells;
        for line in 0..self.cells {
            let first = patch.positions.len();
            for k in 0..=last {
                let ring = first + k * m;
                let t = k as f32 / STEPS as f32;
                for j in 0..m {
                    let theta = j as f32 * TAU / m as f32;
                    let get = |t, theta| self.vertex(line, warp, t, theta);
                    let p = get(t, theta);
                    patch.positions.push(p);
                    // Flat cut boundaries have separate vertices below. The
                    // yarn's tangent continues through the slice, even at t=0.
                    let delta = 1. / 512.;
                    let a = get(t, theta + delta);
                    let b = get(t, theta - delta);
                    let seam = if t == 0. {
                        self.model.threads as f32
                    } else {
                        t
                    };
                    let dy = get(t + delta, theta)[1] - get(seam - delta, theta)[1];
                    let tangent = [
                        a[usize::from(!warp) * 2] - b[usize::from(!warp) * 2],
                        a[1] - b[1],
                    ];
                    let mut normal = [
                        tangent[1],
                        -tangent[0],
                        tangent[0] * dy / (2. * delta * self.pitch),
                    ];
                    if !warp {
                        normal.swap(0, 2);
                    }
                    let norm = normal[0].hypot(normal[1]).hypot(normal[2]);
                    patch.normals.push(normal.map(|x| x / norm));
                    if k == last {
                        continue;
                    }
                    let a = (ring + j) as u32;
                    let b = (ring + (j + 1) % m) as u32;
                    let c = a + m as u32;
                    let d = b + m as u32;
                    patch.indices.extend(if warp {
                        [a, b, c, b, d, c]
                    } else {
                        [a, c, b, b, c, d]
                    });
                }
            }
            for end in [false, true] {
                let ring = first + if end { last * m } else { 0 };
                let p = patch.positions[ring];
                let q = patch.positions[ring + m / 2];
                let base = patch.positions.len() as u32;
                let sign = if end { 1. } else { -1. };
                let n = if warp { [0., 0., sign] } else { [sign, 0., 0.] };
                patch
                    .positions
                    .push(std::array::from_fn(|k| (p[k] + q[k]) * 0.5));
                patch.normals.push(n);
                for j in 0..m {
                    patch.positions.push(patch.positions[ring + j]);
                    patch.normals.push(n);
                    let a = base + 1 + j as u32;
                    let b = base + 1 + ((j + 1) % m) as u32;
                    patch.indices.extend(if end == warp {
                        [base, a, b]
                    } else {
                        [base, b, a]
                    });
                }
            }
        }
        let side = self.model.threads as f32 * self.pitch;
        let offset = self.cells as f32 / (2. * self.model.threads as f32);
        patch.uv = patch
            .positions
            .iter()
            .map(|[x, _, z]| [x / side + offset, z / side + offset])
            .collect();
        patch
    }
}

pub fn export(dir: &Path, out: &Path, threads: Option<usize>, limit: u8) -> Result<Value> {
    ensure!(
        out.extension().is_some_and(|x| x == "glb") && !out.exists(),
        "choose a fresh .glb output"
    );
    let mut description = None;
    let m = bundle::verify_with(dir, false, |r, _, _| {
        description.get_or_insert_with(|| r.clone());
        Ok(())
    })?;
    ensure!(
        m.settings.only.is_none(),
        "use the full recipe to export threads"
    );
    let r = description.context("missing recipe")?;
    let grid = Geometry::new(&r, threads)?;
    let mut doc = Document {
        root: json!({
            "asset":{"version":"2.0","generator":concat!("bluedraft-material ",env!("CARGO_PKG_VERSION"))},
            "buffers":[{}],"scene":0,"scenes":[{"nodes":[0,1]}]
        }),
        bin: vec![],
    };
    let mut dye = r.clone();
    dye.resolution = dye.resolution.min(1024);
    let mut settings = m.settings.clone();
    settings.samples = settings.samples.min(4).min(limit);
    let sampler = doc.push(
        "samplers",
        json!({"magFilter":9729,"minFilter":9987,"wrapS":10497,"wrapT":10497}),
    )?;
    let mut triangles = 0;
    for (name, channel) in [("Warp", Channel::Warp), ("Weft", Channel::Weft)] {
        let layer = primary(&r, channel)?;
        ensure!(
            layer.albedo.is_some(),
            "provide a dye colour on warp and weft"
        );
        let surface = crate::surface::dye(&dye, &settings, channel == Channel::Warp)?;
        let [colour, orm] = bundle::dye_images(&surface)?;
        let base = doc.texture(&colour, &format!("{name} dye"), sampler)?;
        let packed = doc.texture(&orm, &format!("{name} finish"), sampler)?;
        let mat = doc.push(
            "materials",
            json!({"name":name,"pbrMetallicRoughness":{
                "baseColorTexture":{"index":base}, "metallicRoughnessTexture":{"index":packed}
            }}),
        )?;
        let shape = grid.make(channel == Channel::Warp);
        let primitive = shape.append(&mut doc, mat)?;
        triangles += shape.indices.len() / 3;
        let mesh = doc.push("meshes", json!({"name":name,"primitives":[primitive]}))?;
        doc.push("nodes", json!({"name":name,"mesh":mesh}))?;
    }
    let coats: Vec<_> = r
        .layers
        .iter()
        .filter(|l| {
            l.relief_mm != 0.
                && !matches!(
                    l.field,
                    Field::Yarn {
                        channel: Channel::Height
                    }
                )
        })
        .map(|l| &l.id)
        .collect();
    let mut receipt = json!({"format":"bluedraft.material-loom","version":1,
      "recipe_sha256":m.recipe.sha256,"name":m.name,"threads_per_side":grid.cells,
      "pitch_mm":r.tile_mm/grid.model.threads as f32, "yarn_width_mm":grid.model.fill*r.tile_mm/grid.model.threads as f32,
      "cut_size_mm":grid.cells as f32*r.tile_mm/grid.model.threads as f32,
      "thickness_envelope_mm":primary(&r,Channel::Height)?.relief_mm,
      "triangles":triangles,"geometry":grid.model, "omitted_relief_layers":coats,"dye_resolution":dye.resolution,"dye_samples":settings.samples,
      "axial_steps_per_crossing":STEPS,"radial_steps":grid.sides,"structure_only":false});
    doc.root["scenes"][0]["extras"] = json!({"bluedraft":receipt});
    receipt["output_bytes"] = json!(doc.write_to(out)?);
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn source() -> Recipe {
        serde_json::from_str(include_str!("../../examples/selvedge.json")).unwrap()
    }
    #[test]
    fn strict_geometry_and_dye_dependencies() {
        let mut r = source();
        r.loom.as_mut().unwrap().threads = 14;
        assert!(r.validate().is_err());
        r.loom.as_mut().unwrap().twill = false;
        assert!(r.validate().is_ok());
        r.loom = None;
        assert!(r.validate().is_err());
        let mut r = source();
        let g = Geometry::new(&r, Some(4)).unwrap();
        let s = crate::surface::Settings::for_tile(32, 4, None);
        r.layers.truncate(3);
        r.resolution = 32;
        for warp in [true, false] {
            let a = crate::surface::dye(&r, &s, warp).unwrap();
            let layer = &r.layers[usize::from(!warp)];
            let expected = crate::recipe::linear_rgb(layer.albedo.as_ref().unwrap()).unwrap();
            assert!(a.pixels.iter().all(|p| p
                .albedo
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 1e-6)));
            let mesh = g.make(warp);
            assert_eq!(mesh.positions.len(), mesh.uv.len());
            assert!(mesh
                .normals
                .iter()
                .all(|n| (n[0].hypot(n[1]).hypot(n[2]) - 1.).abs() < 1e-5));
        }
        r.layers[2].cutouts = vec!["warp".to_string()];
        assert!(Geometry::new(&r, None).is_err());
        r.layers[2].cutouts.clear();
        r.layers[2].weather = Some(crate::weather::Weather {
            feature: crate::weather::Feature::Height,
            low_mm: 0.,
            high_mm: 1.,
            radius_mm: None,
        });
        assert!(Geometry::new(&r, None).is_err());
        r.layers[2].weather = None;
        r.layers[2].opacity = 0.75;
        assert!(Geometry::new(&r, None).is_err());
    }
    #[test]
    fn closed_thread_winding_and_exact_repeat_with_plain_and_twill() {
        for twill in [true, false] {
            let mut r = source();
            let model = r.loom.as_mut().unwrap();
            model.threads = 4;
            model.twill = twill;
            model.fill = 0.9;
            model.flute = 0.22;
            model.turns = 7;
            let g = Geometry::new(&r, Some(4)).unwrap();
            for warp in [true, false] {
                let mesh = g.make(warp);
                let mut edges = std::collections::BTreeMap::new();
                let key = |i: u32| mesh.positions[i as usize].map(f32::to_bits);
                for tri in mesh.indices.as_chunks::<3>().0 {
                    for j in 0..3 {
                        let a = key(tri[j]);
                        let b = key(tri[(j + 1) % 3]);
                        assert_ne!(a, b);
                        edges.entry((a.min(b), a.max(b))).or_insert([0, 0])[usize::from(a > b)] +=
                            1;
                    }
                    let [a, b, c] = tri.map(|i| mesh.positions[i as usize]);
                    let sub = |u: [f32; 3]| [u[0] - a[0], u[1] - a[1], u[2] - a[2]];
                    let p = sub(b);
                    let q = sub(c);
                    let cross = [
                        p[1] * q[2] - p[2] * q[1],
                        p[2] * q[0] - p[0] * q[2],
                        p[0] * q[1] - p[1] * q[0],
                    ];
                    let align: f32 = tri
                        .iter()
                        .map(|&idx| {
                            mesh.normals[idx as usize]
                                .iter()
                                .zip(cross)
                                .map(|(n, d)| n * d)
                                .sum::<f32>()
                        })
                        .sum();
                    assert!(align > 0., "wrong orientation {tri:?}");
                }
                assert!(edges.values().all(|&pair| pair == [1, 1]));
                for j in 0..g.sides {
                    let a = g.vertex(0, warp, 0., j as f32 * TAU / g.sides as f32);
                    let b = g.vertex(0, warp, 4., j as f32 * TAU / g.sides as f32);
                    assert!((a[1] - b[1]).abs() < 1e-8);
                }
            }
        }
    }
}
