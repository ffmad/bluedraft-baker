//! Append a set of repeatable maps to an already UV-mapped GLB, leaving the
//! original binary data, primitive assignments, animation and hierarchy intact.
//! No external resources are loaded and the output must be a fresh path.
#[cfg(not(target_arch = "wasm32"))]
pub mod finish;
pub mod parts;
pub mod plan;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod study;
use crate::bundle::{sha, verify};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::{fs, io::Write, path::Path};

pub struct Options {
    pub material: String,
    pub span_mm: Option<[f64; 2]>,
    pub normal_scale: f32,
    pub detail_only: bool,
}
pub fn parse_span(s: &str) -> Result<[f64; 2]> {
    let values: Vec<f64> = s
        .split(',')
        .map(|v| v.trim().parse())
        .collect::<Result<_, _>>()?;
    ensure!(
        (1..=2).contains(&values.len())
            && values.iter().all(|v| v.is_finite() && *v > 0. && *v < 1e9),
        "use --span-mm U,V or --span-mm N with positive millimetres"
    );
    Ok([values[0], *values.last().unwrap()])
}

pub struct Document {
    pub root: Value,
    pub bin: Vec<u8>,
}

fn u32le(src: &[u8], off: usize) -> Result<usize> {
    let b = src.get(off..off + 4).context("truncated GLB field")?;
    Ok(u32::from_le_bytes(b.try_into()?) as usize)
}
fn chunk<'a>(src: &'a [u8], off: usize, tag: &[u8; 4]) -> Result<&'a [u8]> {
    let n = u32le(src, off)?;
    ensure!(
        src.get(off + 4..off + 8) == Some(tag.as_slice()),
        "unexpected GLB chunk"
    );
    ensure!(n.is_multiple_of(4), "unaligned chunk");
    let start = off.checked_add(8).context("GLB offset overflow")?;
    src.get(start..start.checked_add(n).context("GLB chunk overflow")?)
        .context("truncated GLB chunk")
}
fn pad(bytes: &mut Vec<u8>, filler: u8) {
    bytes.resize(bytes.len().next_multiple_of(4), filler);
}

impl Document {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.starts_with(b"glTF") && u32le(bytes, 4)? == 2 && u32le(bytes, 8)? == bytes.len(),
            "expected a complete binary glTF 2.0 file"
        );
        let header = chunk(bytes, 12, b"JSON")?;
        let root: Value = serde_json::from_slice(header)?;
        let bin = chunk(bytes, 20 + header.len(), b"BIN\0")?;
        ensure!(
            bytes.len() == 28 + header.len() + bin.len(),
            "extra GLB chunks cannot be safely preserved"
        );
        let buffers = root["buffers"].as_array().context("missing buffers")?;
        ensure!(
            root["asset"]["version"] == "2.0"
                && buffers.len() == 1
                && buffers[0].get("uri").is_none(),
            "only self-contained GLB 2.0 with one buffer is supported"
        );
        let declared = buffers[0]["byteLength"]
            .as_u64()
            .context("missing buffer length")?;
        ensure!(
            declared <= bin.len() as u64 && bin.len() as u64 - declared <= 3,
            "buffer length disagrees with BIN chunk"
        );
        for key in [
            "bufferViews",
            "textures",
            "samplers",
            "images",
            "extensionsUsed",
            "extensionsRequired",
        ] {
            ensure!(
                root.get(key).is_none_or(Value::is_array),
                "{key} must be an array"
            );
        }
        if let Some(images) = root["images"].as_array() {
            ensure!(
                images.iter().all(|image| image.get("uri").is_none()),
                "external image URIs are not supported"
            );
        }
        Ok(Self {
            root,
            bin: bin.to_vec(),
        })
    }

    pub(crate) fn push(&mut self, key: &str, v: Value) -> Result<usize> {
        let array = self
            .root
            .as_object_mut()
            .context("expected object")?
            .entry(key)
            .or_insert_with(|| json!([]))
            .as_array_mut()
            .context("expected array")?;
        array.push(v);
        Ok(array.len() - 1)
    }

    pub(crate) fn material_index(&self, name: &str) -> Result<usize> {
        let list = self.root["materials"]
            .as_array()
            .context("missing materials")?;
        let mut ids = list
            .iter()
            .enumerate()
            .filter(|(_, m)| m["name"] == name)
            .map(|(i, _)| i);
        let idx = ids.next().context("no material with that exact name")?;
        ensure!(ids.next().is_none(), "material name is ambiguous");
        Ok(idx)
    }
    fn resolve_target(&self, opt: &Options, project: bool) -> Result<(usize, usize)> {
        let idx = self.material_index(&opt.material)?;
        let m = &self.root["materials"][idx];
        ensure!(
            m.get("pbrMetallicRoughness").is_none_or(Value::is_object),
            "invalid PBR descriptor"
        );
        ensure!(
            m["extensions"].get("KHR_materials_unlit").is_none()
                && m["extensions"]
                    .get("KHR_materials_pbrSpecularGlossiness")
                    .is_none(),
            "requires a metallic-roughness material"
        );
        if let Some(alpha) = m["alphaMode"].as_str() {
            ensure!(
                alpha == "OPAQUE" || opt.detail_only,
                "alpha materials require --detail-only to retain opacity"
            );
        }
        let mut users = 0;
        for mesh in self.root["meshes"].as_array().context("no meshes")? {
            for p in mesh["primitives"]
                .as_array()
                .context("invalid primitives")?
            {
                if p["material"].as_u64() != Some(idx as u64) {
                    continue;
                }
                ensure!(
                    project || p["attributes"]["TEXCOORD_0"].is_u64(),
                    "target primitive needs existing TEXCOORD_0"
                );
                ensure!(
                    p["attributes"]["NORMAL"].is_u64(),
                    "target primitive needs vertex normals"
                );
                users += 1;
            }
        }
        ensure!(users > 0, "no primitive uses material {}", opt.material);
        Ok((idx, users))
    }

    pub(crate) fn texture(&mut self, data: &[u8], label: &str, sampler: usize) -> Result<usize> {
        let offset = self.bin.len();
        self.bin.extend_from_slice(data);
        pad(&mut self.bin, 0);
        let view = self.push(
            "bufferViews",
            json!({"buffer":0,"byteOffset":offset,"byteLength":data.len()}),
        )?;
        let source = self.push(
            "images",
            json!({"name":label,"mimeType":"image/png","bufferView":view}),
        )?;
        let index = self.push(
            "textures",
            json!({"sampler":sampler,"source":source,"name":label}),
        )?;
        Ok(index)
    }

    fn encoding(&mut self) -> Result<(Vec<u8>, usize)> {
        self.root["buffers"][0]["byteLength"] = json!(self.bin.len());
        let mut header = serde_json::to_vec(&self.root)?;
        pad(&mut header, b' ');
        let length = 28 + header.len() + self.bin.len();
        ensure!(length <= u32::MAX as usize, "GLB exceeds 4 GiB");
        Ok((header, length))
    }
    fn encode(&self, mut file: impl Write, header: &[u8], length: usize) -> std::io::Result<()> {
        file.write_all(b"glTF\x02\x00\x00\x00")?;
        file.write_all(&(length as u32).to_le_bytes())?;
        for (tag, data) in [(b"JSON", header), (b"BIN\0", self.bin.as_slice())] {
            file.write_all(&(data.len() as u32).to_le_bytes())?;
            file.write_all(tag)?;
            file.write_all(data)?;
        }
        file.flush()
    }
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn encode_in_memory(mut self, out: &mut Vec<u8>, max: usize) -> Result<()> {
        let (header, length) = self.encoding()?;
        ensure!(length <= max, "finished GLB exceeds browser export limit");
        out.reserve(length);
        self.encode(out, &header, length)?;
        Ok(())
    }
    pub(crate) fn write_to(mut self, path: &Path) -> Result<usize> {
        let (header, length) = self.encoding()?;
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .with_context(|| format!("choose a new output GLB path, got {}", path.display()))?;
        if let Err(err) = self.encode(&mut file, &header, length) {
            drop(file);
            let _ = fs::remove_file(path);
            return Err(err.into());
        }
        Ok(length)
    }
}

#[derive(Default)]
pub(crate) struct Embedded {
    sampler: Option<usize>,
    // Bindings can share encoded images but have different repeat counts.
    indices: BTreeMap<(String, String), usize>,
}

fn apply(
    d: &mut Document,
    cache: &mut Embedded,
    dir: &Path,
    opt: &Options,
    project: bool,
    wrapped: bool,
) -> Result<Value> {
    let manifest = verify(dir, false)?;
    apply_maps(d, cache, &manifest, opt, project, wrapped, |p| {
        Ok(fs::read(dir.join(p))?)
    })
}

pub(crate) fn apply_maps(
    d: &mut Document,
    cache: &mut Embedded,
    manifest: &crate::bundle::Manifest,
    opt: &Options,
    project: bool,
    wrapped: bool,
    mut read: impl FnMut(&str) -> Result<Vec<u8>>,
) -> Result<Value> {
    ensure!(
        (0.0..=8.0).contains(&opt.normal_scale),
        "normal-scale must be in [0,8]"
    );
    let (idx, users) = d.resolve_target(opt, project)?;
    let mut measurement = None;
    ensure!(!wrapped || project, "wrap requires a metric projection");
    let mut remapped = BTreeMap::new();
    let (channel, panels) = if wrapped {
        let size = manifest.resolution.max(512);
        let (ch, mut values, atlas) =
            crate::metric::projection::wrap(d, idx, f64::from(manifest.tile_mm), size)?;
        let (stats, maps) = atlas.maps(manifest, size, &mut read)?;
        values["atlas"]["raster"] = stats;
        values["atlas"]["maps"] = json!(maps
            .iter()
            .map(|(name, data)| (name, sha(data)))
            .collect::<BTreeMap<_, _>>());
        remapped = maps;
        (ch, Some(values))
    } else if project {
        let (ch, values) = crate::metric::projection::apply(d, idx, f64::from(manifest.tile_mm))?;
        (ch, Some(values))
    } else {
        (0, None)
    };
    let span_mm = if project {
        [f64::from(manifest.tile_mm); 2]
    } else {
        match opt.span_mm {
            Some(span) => span,
            None => {
                let row = crate::metric::measure(d, idx)?;
                let span = row.span()?;
                measurement = Some(row);
                span
            }
        }
    };
    let scale = span_mm.map(|x| x / f64::from(manifest.tile_mm));
    let sampler = match cache.sampler {
        Some(n) => n,
        None => {
            let n = d.push(
                "samplers",
                json!({"magFilter":9729,"minFilter":9987,"wrapS":10497,"wrapT":10497}),
            )?;
            cache.sampler = Some(n);
            n
        }
    };
    let mut load = |role: &str| -> Result<Value> {
        let map = &manifest.maps[role];
        let hash = remapped
            .get(role)
            .map(|bytes| sha(bytes))
            .unwrap_or_else(|| map.sha256.clone());
        let key = (role.to_owned(), hash);
        let index = if let Some(&id) = cache.indices.get(&key) {
            id
        } else {
            let data = if wrapped {
                remapped.remove(role).context("missing atlas role")?
            } else {
                read(&map.path)?
            };
            ensure!(sha(&data) == key.1, "{role} changed after verification");
            let id = d.texture(&data, &format!("{}.{role}", manifest.name), sampler)?;
            cache.indices.insert(key, id);
            id
        };
        if project {
            Ok(json!({"index":index,"texCoord":channel}))
        } else {
            Ok(json!({"index":index,"extensions":{"KHR_texture_transform":{"scale":scale}}}))
        }
    };
    let mut normal = load("normal")?;
    normal["scale"] = json!(opt.normal_scale);
    let orm = load("orm")?;
    let albedo = if opt.detail_only {
        None
    } else {
        Some(load("albedo")?)
    };
    let m = &mut d.root["materials"][idx];
    m["normalTexture"] = normal;
    let pbr = &mut m["pbrMetallicRoughness"];
    if let Some(texture) = albedo {
        pbr["baseColorFactor"] = json!([1, 1, 1, 1]);
        pbr["baseColorTexture"] = texture;
    }
    pbr["metallicRoughnessTexture"] = orm;
    pbr["roughnessFactor"] = json!(1);
    pbr["metallicFactor"] = json!(1);
    let ext = json!("KHR_texture_transform");
    if !project
        && !d.root["extensionsUsed"]
            .as_array()
            .is_some_and(|a| a.contains(&ext))
    {
        d.push("extensionsUsed", ext)?;
    }
    Ok(
        json!({"material":opt.material,"material_index":idx,"primitives":users,"tile_mm":manifest.tile_mm,
        "uv_repeat":scale,"span_mm":span_mm,"uv_channel":channel,"panels":panels,"measurement":measurement,"recipe_sha256":manifest.recipe.sha256,
        "detail_only":opt.detail_only,"normal_scale":opt.normal_scale}),
    )
}

pub fn bind(dir: &Path, input: &Path, out: &Path, opt: &Options) -> Result<Value> {
    let mut d = Document::parse(&fs::read(input).context("reading input GLB")?)?;
    let mut report = json!({"original_bin_bytes":d.bin.len(),"original_bin_sha256":sha(&d.bin)});
    let props = apply(&mut d, &mut Embedded::default(), dir, opt, false, false)?;
    report
        .as_object_mut()
        .unwrap()
        .extend(props.as_object().unwrap().clone());
    report["output_bytes"] = json!(d.write_to(out)?);
    Ok(report)
}
