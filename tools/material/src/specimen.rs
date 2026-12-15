//! Convert a height tile into a displaced specimen. Topology is a closed
//! volume after welding position duplicates at the hard perimeter edges.
//! Geometry alone supplies top normals, avoiding a second copy of the slope.
use crate::{audit, bundle, glb::Document};
use anyhow::{ensure, Result};
use serde_json::{json, Value};
use std::{fs, path::Path};

pub struct Options {
    pub segments: usize,
    pub backing_mm: f64,
    pub exaggerate: f64,
    pub window_mm: Option<[f64; 4]>,
}
struct Sheet {
    n: usize,
    tile: f64,
    step: f64,
    low: f64,
    heights: Vec<u16>,
}
impl Sheet {
    /// Linear filtering in the units of the exported PNG, sampled at pixel
    /// centres. Reduce to the torus before arithmetic at opposite edges.
    fn sample(&self, x: f64, z: f64) -> f64 {
        let coord = |x: f64| {
            let f = x.rem_euclid(self.tile) * self.n as f64 / self.tile - 0.5;
            let lo = (f.floor() as isize).rem_euclid(self.n as isize) as usize;
            (lo, (lo + 1) % self.n, f - f.floor())
        };
        let (x0, x1, fx) = coord(x);
        let (z0, z1, fz) = coord(z);
        let tex = |x, z| f64::from(self.heights[z * self.n + x]);
        let row = |z| tex(x0, z) * (1. - fx) + tex(x1, z) * fx;
        (row(z0) * (1. - fz) + row(z1) * fz) * self.step + self.low
    }
    fn grid(&self, opt: &Options) -> Result<Grid> {
        let [x0, z0, width, depth] = opt.window_mm.unwrap_or([0., 0., self.tile, self.tile]);
        ensure!(
            x0.is_finite()
                && x0.abs() <= self.tile * 8.
                && z0.is_finite()
                && z0.abs() <= self.tile * 8.,
            "window X and Y must be within eight repeats of the origin"
        );
        ensure!(
            [width, depth]
                .iter()
                .all(|v| v.is_finite() && *v >= self.tile / 65536. && *v <= self.tile * 4.),
            "window width and depth must be positive, at least 1/65536 and at most 4 times tile_mm"
        );
        let cuts = |w: f64| (opt.segments as f64 * w / width.max(depth)).round().max(1.) as usize;
        let (nx, nz) = (cuts(width), cuts(depth));
        let (dx, dz) = (width / nx as f64, depth / nz as f64);
        let total = (nx + 3) * (nz + 3);
        let mut y = vec![0.; total];
        let pitch = self.tile / self.n as f64;
        // Bounded box integration reduces shimmer on meshes coarser than the
        // height field. The one-cell halo keeps normals continuous on repeats.
        let samples = |d: f64| ((d / pitch).round() as usize).clamp(1, 8);
        let (sx, sz) = (samples(dx), samples(dz));
        let integrated = |x: f64, z: f64| {
            let mut sum = 0.;
            for j in 0..sz {
                let pz = z + ((j as f64 + 0.5) / sz as f64 - 0.5) * dz;
                for i in 0..sx {
                    let px = x + ((i as f64 + 0.5) / sx as f64 - 0.5) * dx;
                    sum += self.sample(px, pz);
                }
            }
            sum / (sx * sz) as f64
        };
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for z in 0..=nz + 2 {
            for x in 0..=nx + 2 {
                let h = integrated(x0 + (x as f64 - 1.) * dx, z0 + (z as f64 - 1.) * dz);
                y[z * (nx + 3) + x] = h;
                if x > 0 && x <= nx + 1 && z > 0 && z <= nz + 1 {
                    lo = lo.min(h);
                    hi = hi.max(h);
                }
            }
        }
        let mut grid = Grid {
            nx,
            nz,
            width,
            depth,
            window: [x0, z0, width, depth],
            heights: [lo, hi],
            supersample: [sx, sz],
            ..Grid::default()
        };
        let gain = opt.exaggerate;
        // Raise the lowest sampled point above the bottom by exactly the
        // requested backing. The input range is retained in GLB extras.
        for z in 0..=nz {
            for x in 0..=nx {
                let i = (z + 1) * (nx + 3) + x + 1;
                let dhdx = gain * (y[i + 1] - y[i - 1]) / (2. * dx);
                let dhdz = gain * (y[i + nx + 3] - y[i - nx - 3]) / (2. * dz);
                let norm = (1. + dhdx * dhdx + dhdz * dhdz).sqrt();
                let h = opt.backing_mm + (y[i] - lo) * gain;
                grid.top.positions.push([
                    (x as f64 * dx - width * 0.5) as f32 * 0.001,
                    h as f32 * 0.001,
                    (z as f64 * dz - depth * 0.5) as f32 * 0.001,
                ]);
                grid.top
                    .normals
                    .push([-dhdx, 1., -dhdz].map(|c| (c / norm) as f32));
                grid.top.uv.push([
                    ((x0 + x as f64 * dx) / self.tile) as f32,
                    ((z0 + z as f64 * dz) / self.tile) as f32,
                ]);
            }
        }
        grid.close();
        Ok(grid)
    }
}

#[derive(Default)]
pub(crate) struct Patch {
    pub(crate) positions: Vec<[f32; 3]>,
    pub(crate) normals: Vec<[f32; 3]>,
    pub(crate) uv: Vec<[f32; 2]>,
    pub(crate) indices: Vec<u32>,
}

#[derive(Default)]
struct Grid {
    nx: usize,
    nz: usize,
    width: f64,
    depth: f64,
    window: [f64; 4],
    heights: [f64; 2],
    supersample: [usize; 2],
    top: Patch,
    back: Patch,
}
impl Grid {
    fn close(&mut self) {
        let (nx, nz) = (self.nx, self.nz);
        let stride = nx + 1;
        let relief = |i: u32| self.top.positions[i as usize][1];
        for z in 0..nz {
            for x in 0..nx {
                let a = (z * stride + x) as u32;
                let b = a + 1;
                let c = a + stride as u32;
                let d = c + 1;
                // Prefer the diagonal with the smaller height discontinuity.
                self.top.indices.extend(
                    if (relief(a) - relief(d)).abs() < (relief(b) - relief(c)).abs() {
                        [a, c, d, a, d, b]
                    } else {
                        [a, c, b, b, c, d]
                    },
                );
            }
        }
        let mut perimeter = Vec::with_capacity(2 * (nx + nz));
        let mut side = |start: usize, step: isize, count: usize, normal: [f32; 3]| {
            for i in 0..=count {
                let idx = (start as isize + i as isize * step) as usize;
                let p = self.top.positions[idx];
                let base = [p[0], 0., p[2]];
                let a = self.back.positions.len() as u32;
                self.back.positions.extend([p, base]);
                self.back.normals.extend([normal, normal]);
                if i < count {
                    perimeter.push(base);
                    self.back
                        .indices
                        .extend([a, a + 2, a + 1, a + 2, a + 3, a + 1]);
                }
            }
        };
        side(0, 1, nx, [0., 0., -1.]);
        side(nx, stride as isize, nz, [1., 0., 0.]);
        side(nz * stride + nx, -1, nx, [0., 0., 1.]);
        side(nz * stride, -(stride as isize), nz, [-1., 0., 0.]);
        let center = self.back.positions.len() as u32;
        self.back.positions.push([0.; 3]);
        self.back.normals.push([0., -1., 0.]);
        let n = perimeter.len() as u32;
        for (i, p) in perimeter.into_iter().enumerate() {
            self.back.positions.push(p);
            self.back.normals.push([0., -1., 0.]);
            self.back.indices.extend([
                center,
                center + i as u32 + 1,
                center + (i as u32 + 1) % n + 1,
            ]);
        }
    }
}

fn attribute<const N: usize>(
    doc: &mut Document,
    values: &[[f32; N]],
    bounds: bool,
) -> Result<usize> {
    let offset = doc.bin.len();
    let mut lo = [f32::INFINITY; N];
    let mut hi = [f32::NEG_INFINITY; N];
    for item in values {
        for (k, x) in item.iter().enumerate() {
            doc.bin.extend(x.to_le_bytes());
            lo[k] = lo[k].min(*x);
            hi[k] = hi[k].max(*x);
        }
    }
    let view = doc.push(
        "bufferViews",
        json!({"buffer":0,"byteOffset":offset,"byteLength":doc.bin.len()-offset,"target":34962}),
    )?;
    let mut item = json!({"bufferView":view,"count":values.len(),"componentType":5126,"type":format!("VEC{N}")});
    if bounds {
        item["min"] = json!(lo.as_slice());
        item["max"] = json!(hi.as_slice());
    }
    doc.push("accessors", item)
}
impl Patch {
    pub(crate) fn append(&self, doc: &mut Document, material: usize) -> Result<Value> {
        let mut attrs = json!({"POSITION":attribute(doc,&self.positions,true)?,"NORMAL":attribute(doc,&self.normals,false)?});
        if !self.uv.is_empty() {
            attrs["TEXCOORD_0"] = json!(attribute(doc, &self.uv, false)?);
        }
        let offset = doc.bin.len();
        for &i in &self.indices {
            doc.bin.extend(i.to_le_bytes());
        }
        let view=doc.push("bufferViews",json!({"buffer":0,"byteOffset":offset,"byteLength":doc.bin.len()-offset,"target":34963}))?;
        let index=doc.push("accessors",json!({"bufferView":view,"count":self.indices.len(),"componentType":5125,"type":"SCALAR"}))?;
        Ok(json!({"attributes":attrs,"indices":index,"material":material}))
    }
}

pub fn export(dir: &Path, out: &Path, opt: &Options) -> Result<Value> {
    ensure!(
        (4..=512).contains(&opt.segments),
        "segments must be 4..=512"
    );
    ensure!(
        (0.001..=10000.).contains(&opt.backing_mm),
        "backing must be 0.001..=10000 mm"
    );
    ensure!(
        (0.01..=1000.).contains(&opt.exaggerate),
        "exaggeration must be 0.01..=1000"
    );
    ensure!(
        out.extension().is_some_and(|e| e == "glb"),
        "choose a .glb output"
    );
    ensure!(!out.exists(), "choose a new GLB path");
    let mut heights = Vec::new();
    let (m, report) = audit::inspect_with(dir, |_, name, raw| {
        if name == "height.png" {
            heights.extend(
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(u16::from_be_bytes),
            );
        }
        Ok(())
    })?;
    ensure!(
        report["consistent"] == true,
        "inconsistent material, inspect audit before exporting"
    );
    let [lo, hi] = m.height_range_mm.map(f64::from);
    let sheet = Sheet {
        n: m.resolution,
        tile: f64::from(m.tile_mm),
        step: (hi - lo) / 65535.,
        low: lo,
        heights,
    };
    let mesh = sheet.grid(opt)?;
    let receipt = json!({"format":"bluedraft.material-specimen","version":1,"name":m.name,
        "recipe_sha256":m.recipe.sha256, "source_height_sha256":m.maps["height"].sha256,
        "tile_mm":m.tile_mm,"window_mm":mesh.window,"backing_mm":opt.backing_mm,
        "exaggeration":opt.exaggerate,"source_range_mm":m.height_range_mm,
        "sampled_range_mm":mesh.heights,"size_mm":[mesh.width,opt.backing_mm+(mesh.heights[1]-mesh.heights[0])*opt.exaggerate,mesh.depth],
        "geometry_grid":[mesh.nx,mesh.nz],"filter_samples":mesh.supersample,
        "triangles":(mesh.top.indices.len()+mesh.back.indices.len())/3,
        "review":report["review"],"normal_source":"height geometry","backing":"display only"});
    let mut doc = Document {
        root: json!({
            "asset":{"version":"2.0","generator":concat!("bluedraft-material ",env!("CARGO_PKG_VERSION"))},
            "buffers":[{}],"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":m.name,"mesh":0,"extras":{"bluedraft":receipt}}],
            "samplers":[{"magFilter":9729,"minFilter":9987,"wrapS":10497,"wrapT":10497}]
        }),
        bin: vec![],
    };
    let mut load = |id: &str| -> Result<usize> {
        let map = &m.maps[id];
        let png = fs::read(dir.join(&map.path))?;
        ensure!(bundle::sha(&png) == map.sha256, "source image changed");
        doc.texture(&png, &format!("{}.{id}", m.name), 0)
    };
    let albedo = load("albedo")?;
    let orm = load("orm")?;
    doc.root["materials"] = json!([
        {"name":m.name,"pbrMetallicRoughness":{"baseColorTexture":{"index":albedo},"metallicRoughnessTexture":{"index":orm}}},
        {"name":"Display backing","pbrMetallicRoughness":{"baseColorFactor":[0.078,0.081,0.087,1],"roughnessFactor":0.68,"metallicFactor":0}}
    ]);
    let top = mesh.top.append(&mut doc, 0)?;
    let backing = mesh.back.append(&mut doc, 1)?;
    doc.root["meshes"] = json!([{"name":m.name,"primitives":[top,backing]}]);
    let length = doc.write_to(out)?;
    let mut result = receipt;
    result["output_bytes"] = json!(length);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    fn check_closed(mesh: &Grid) -> f64 {
        let mut edges = BTreeMap::new();
        let mut volume = 0.;
        for patch in [&mesh.top, &mesh.back] {
            for tri in patch.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| patch.positions[i as usize].map(f64::from));
                let cross = |x: [f64; 3], y: [f64; 3]| {
                    [
                        x[1] * y[2] - x[2] * y[1],
                        x[2] * y[0] - x[0] * y[2],
                        x[0] * y[1] - x[1] * y[0],
                    ]
                };
                let dot = |x: [f64; 3], y: [f64; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
                let minus = |x: [f64; 3], y: [f64; 3]| [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
                let face = cross(minus(b, a), minus(c, a));
                if std::ptr::eq(patch, &mesh.top) {
                    assert!(face[1] > 0.);
                } else {
                    assert!(dot(face, patch.normals[tri[0] as usize].map(f64::from)) > 0.);
                }
                volume += dot(a, cross(b, c)) / 6.;
                let key = |i: u32| patch.positions[i as usize].map(f32::to_bits);
                for j in 0..3 {
                    let x = key(tri[j]);
                    let y = key(tri[(j + 1) % 3]);
                    let pair = edges.entry((x.min(y), x.max(y))).or_insert([0, 0]);
                    pair[usize::from(x > y)] += 1;
                }
            }
        }
        assert!(edges.values().all(|&e| e == [1, 1]));
        assert!(volume > 0.);
        volume * 1e9
    }
    #[test]
    fn grid_topology_ccw_millimetres_and_slice_crossing_join() {
        let mut sheet = Sheet {
            n: 4,
            tile: 4.,
            step: 1. / 16.,
            low: -0.5,
            heights: vec![0; 16],
        };
        let mut opt = Options {
            segments: 12,
            backing_mm: 2.,
            exaggerate: 1.,
            window_mm: Some([3., 1., 3., 0.5]),
        };
        let flat = sheet.grid(&opt).unwrap();
        assert_eq!((flat.nx, flat.nz), (12, 2));
        let vol = check_closed(&flat);
        assert!((vol - 3.).abs() < 1e-5);
        sheet.heights[0] = 16;
        assert_eq!(sheet.sample(0.5, 0.5), 0.5);
        assert_eq!(sheet.sample(0., 0.5), 0.);
        assert_eq!(sheet.sample(-3.5, 4.5), 0.5);
        assert_eq!(sheet.sample(0., 0.), -0.25);
        opt.segments = 8;
        opt.window_mm = Some([0.5, 0.5, 4., 4.]);
        let mesh = sheet.grid(&opt).unwrap();
        assert_eq!(mesh.heights, [-0.5, 0.5]);
        assert!((mesh.top.positions[0][1] - 0.003).abs() < 1e-7);
        for i in 0..9 {
            assert_eq!(mesh.top.positions[i][1], mesh.top.positions[i + 72][1]);
            assert_eq!(mesh.top.normals[i], mesh.top.normals[i + 72]);
            assert_eq!(mesh.top.normals[i * 9], mesh.top.normals[i * 9 + 8]);
        }
        let v = check_closed(&mesh);
        assert!(v > 32. && v < 35.);
        opt.exaggerate = 5.;
        let exaggerated = sheet.grid(&opt).unwrap();
        assert!((exaggerated.top.positions[0][1] - 0.007).abs() < 1e-7);
        assert!((check_closed(&exaggerated) - 32. - 5. * (v - 32.)).abs() < 1e-4);
        opt.window_mm = Some([0., 0., -4., 4.]);
        assert!(sheet.grid(&opt).is_err());
    }
}
