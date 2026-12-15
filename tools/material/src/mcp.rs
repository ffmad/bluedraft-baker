//! Local MCP adapter. No network transport, launcher edits or shell execution.
//! The operator supplies a trusted local output directory, not the client.
use crate::{
    bundle, inspect,
    recipe::{check_id, Recipe, MAX_SEED},
    schema,
    surface::Settings,
};
use anyhow::{bail, ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    fs,
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
};

mod studies;
const REVISIONS: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const MAX_LINE: u64 = 1024 * 1024;
const PRESETS: &[(&str, &str)] = &[
    ("ash-glaze", include_str!("../examples/ash-glaze.json")),
    ("breccia-cut", include_str!("../examples/breccia-cut.json")),
    ("breccia", include_str!("../examples/breccia.json")),
    ("riverbed", include_str!("../examples/riverbed.json")),
    (
        "weathered-flagstone",
        include_str!("../examples/weathered-flagstone.json"),
    ),
    ("old-brass", include_str!("../examples/old-brass.json")),
    ("leaf-fall", include_str!("../examples/leaf-fall.json")),
    ("selvedge", include_str!("../examples/selvedge.json")),
    ("ink-velvet", include_str!("../examples/ink-velvet.json")),
    ("honey-oak", include_str!("../examples/honey-oak.json")),
];
// Round-trip through the recipe's own JSON serializer so f32 inputs such as
// 0.64 keep their authored precision on the wire.
fn recipe_value(r: &Recipe) -> Result<Value> {
    Ok(serde_json::from_slice(&serde_json::to_vec(r)?)?)
}
struct Host {
    root: PathBuf,
    max_res: usize,
    max_samples: u8,
    study: Option<studies::Project>,
}
impl Host {
    fn presets(&self) -> Vec<&str> {
        PRESETS.iter().map(|p| p.0).collect()
    }
    fn source(&self, id: &str) -> Result<Recipe> {
        let (_, s) = PRESETS
            .iter()
            .find(|p| p.0 == id)
            .with_context(|| format!("unknown preset {id:?}, use material_catalog"))?;
        let r: Recipe = serde_json::from_str(s)?;
        r.validate()?;
        Ok(r)
    }
    fn input(&self, id: &str) -> Result<PathBuf> {
        check_id(id)?;
        let dir = self.root.join(id);
        ensure!(
            fs::symlink_metadata(&dir)?.is_dir(),
            "expected an existing bundle directory directly under the workspace"
        );
        let r = bundle::read_recipe(&dir.join("recipe.json"))?;
        ensure!(
            r.resolution <= self.max_res,
            "bundle exceeds the server limit of {} px",
            self.max_res
        );
        Ok(dir)
    }
    fn tools(&self) -> Vec<Value> {
        let tool = |name: &str,
                    description: &str,
                    properties: Value,
                    required: &[&str],
                    read: bool| {
            json!({"name":name,"description":description,
             "inputSchema":{"type":"object","properties":properties,"required":required,"additionalProperties":false},
             "annotations":{"readOnlyHint":read,"destructiveHint":false,"openWorldHint":false,"idempotentHint":read}})
        };
        let preset = json!({"type":"string","enum":self.presets()});
        let recipe = json!({"type":"object","description":"Inline bluedraft.material-recipe v1. Use material_recipe for editable examples and the full schema."});
        let res = json!({"type":"integer","minimum":16,"maximum":self.max_res});
        let size = json!({"type":"integer","minimum":16,"maximum":768});
        let samples: Vec<u8> = [1, 4, 16]
            .into_iter()
            .filter(|&v| v <= self.max_samples)
            .collect();
        let mut render = json!({"preset":preset,"recipe":recipe,"res":res,"seed":{"type":"integer","minimum":0,"maximum":MAX_SEED},
            "samples":{"type":"integer","enum":samples},"only":schema::id(),"through":schema::id()});
        let check = render.clone();
        render["output"] = schema::id();
        let mut tools=vec![
          tool("material_catalog","List local editable material presets, workspace limits and the physical map contract.",json!({}),&[],true),
          tool("material_recipe","Read one bundled preset or one verified local bundle recipe. With no arguments, returns the full JSON Schema.",json!({"preset":preset,"bundle":schema::id()}),&[],true),
          tool("material_check","Validate exactly one preset or inline recipe. Optional res, seed and samples override inputs. Choose only or through, never both.",check,&[],true),
          tool("material_render","Generate a new tile in an unused workspace child. Pass exactly one preset or inline recipe. Optional res, seed, samples and one of only or through.",render,&["output"],false),
          tool("material_loom","Export physical interlaced warp and weft from a full loom bundle as a new GLB. Threads per side defaults to 12 or one tile, whichever is smaller.",json!({"bundle":schema::id(),"output":schema::id(),"threads":{"type":"integer","minimum":1,"maximum":24}}),&["bundle","output"],false),
          tool("material_specimen","Create a new displaced GLB with a display backing. Grid and crop are optional. window_mm is X,Y,width,depth. Set exaggerate only for diagnostic use.",json!({"bundle":schema::id(),"output":schema::id(),"segments":{"type":"integer","minimum":4,"maximum":512},"window_mm":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4},"backing_mm":{"type":"number","minimum":0.001,"maximum":10000},"exaggerate":{"type":"number","minimum":0.01,"maximum":1000}}),&["bundle","output"],false),
          tool("material_audit","Read final PNGs and check tangent normals against physical height, mask coverage, packed roughness and seam statistics.",json!({"bundle":schema::id()}),&["bundle"],true),
          tool("material_verify","Check bundle metadata, layouts and hashes. Set reproduce for a fresh comparison, subject to server limits.",json!({"bundle":schema::id(),"reproduce":{"type":"boolean"}}),&["bundle"],true),
          tool("material_view","Read a verified map as a square PNG. Use mask with a layer id or choose a channel. Height is linear gray for display only.",json!({"bundle":schema::id(),"channel":{"type":"string","enum":["albedo","normal","roughness","height","orm"]},"mask":schema::id(),"size":size}),&["bundle"],true),
          tool("material_inspect","Write a new standalone HTML surface inspector, lighting, relief profile and draft editor. Output is a fresh id without the .html extension.",json!({"bundle":schema::id(),"output":schema::id(),"size":size}),&["bundle","output"],false)
        ];
        if let Some(project) = &self.study {
            tools.extend(project.tools(self));
        }
        tools
    }

    fn prepare(&self, arg: Build) -> Result<(Recipe, Settings)> {
        let mut r = match (arg.preset, arg.recipe) {
            (Some(id), None) => self.source(&id)?,
            (None, Some(r)) => r,
            _ => bail!("provide exactly one preset or recipe"),
        };
        r.validate()?;
        ensure!(
            arg.only.is_none() || arg.through.is_none(),
            "choose only or through"
        );
        if let Some(id) = arg.through {
            let index = r
                .layers
                .iter()
                .position(|l| l.id == id)
                .context("unknown layer for through")?;
            r.layers.truncate(index + 1);
        }
        if let Some(res) = arg.res {
            r.resolution = res;
        }
        if let Some(seed) = arg.seed {
            r.seed = seed;
        }
        r.validate()?;
        let settings = Settings::for_tile(r.resolution, arg.samples.unwrap_or(1), arg.only);
        settings.validate(&r)?;
        ensure!(
            r.resolution <= self.max_res,
            "set res to at most {} on this server",
            self.max_res
        );
        ensure!(
            settings.samples <= self.max_samples,
            "set samples to at most {} on this server",
            self.max_samples
        );
        Ok((r, settings))
    }
    fn call(&mut self, name: &str, args: Value) -> Result<Reply> {
        let plain = |x| {
            Ok(Reply {
                value: x,
                image: None,
            })
        };
        match name {
            "material_catalog" => {
                let _: Empty = serde_json::from_value(args)?;
                plain(
                    json!({"presets":self.presets(),"workspace":self.root,"max_res":self.max_res,"max_samples":self.max_samples,
                "format":"bluedraft.material","version":1,"channels":{"albedo":"sRGB RGB8","normal":"linear RGB8 OpenGL +Y","height":"linear u16 in height_range_mm","roughness":"linear u8","orm":"1,roughness,metallic","masks":"linear u8 coverage"},
                "steps":["material_recipe","material_check","material_render","material_view","material_inspect","material_verify","material_audit","material_specimen","material_loom"]}),
                )
            }
            "material_recipe" => {
                let arg: Open = serde_json::from_value(args)?;
                match (arg.preset, arg.bundle) {
                    (None, None) => plain(schema::recipe()),
                    (Some(id), None) => plain(json!({"recipe":recipe_value(&self.source(&id)?)?})),
                    (None, Some(id)) => {
                        let dir = self.input(&id)?;
                        let m = bundle::verify(&dir, false)?;
                        let r = bundle::read_recipe(&dir.join("recipe.json"))?;
                        plain(
                            json!({"recipe":recipe_value(&r)?,"settings":m.settings,"recipe_sha256":m.recipe.sha256}),
                        )
                    }
                    _ => bail!("choose one preset or bundle"),
                }
            }
            "material_check" | "material_render" => {
                let arg: Build = serde_json::from_value(args)?;
                let out = arg.output.clone();
                let (r, s) = self.prepare(arg)?;
                if name == "material_check" {
                    ensure!(out.is_none(), "output is for material_render only");
                    return plain(
                        json!({"valid":true,"name":r.name,"layer_ids":r.layers.iter().map(|l|&l.id).collect::<Vec<_>>(),
                    "resolution":r.resolution,"tile_mm":r.tile_mm,"mm_per_pixel":r.tile_mm/r.resolution as f32,"settings":s,"seed":r.seed}),
                    );
                }
                let id = out.context("provide a fresh output identifier")?;
                check_id(&id)?;
                let dir = self.root.join(&id);
                let m = bundle::export(&r, &s, &dir)?;
                plain(summary(&id, &dir, &m, false))
            }
            "material_loom" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Input {
                    bundle: String,
                    output: String,
                    threads: Option<usize>,
                }
                let arg: Input = serde_json::from_value(args)?;
                check_id(&arg.output)?;
                let dir = self.input(&arg.bundle)?;
                let path = self.root.join(format!("{}.glb", arg.output));
                let mut receipt =
                    crate::loom::thread::export(&dir, &path, arg.threads, self.max_samples)?;
                receipt["glb"] = json!(path);
                plain(receipt)
            }
            "material_specimen" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Input {
                    bundle: String,
                    output: String,
                    segments: Option<usize>,
                    window_mm: Option<[f64; 4]>,
                    backing_mm: Option<f64>,
                    exaggerate: Option<f64>,
                }
                let arg: Input = serde_json::from_value(args)?;
                check_id(&arg.output)?;
                let dir = self.input(&arg.bundle)?;
                let path = self.root.join(format!("{}.glb", arg.output));
                let mut receipt = crate::specimen::export(
                    &dir,
                    &path,
                    &crate::specimen::Options {
                        segments: arg.segments.unwrap_or(128),
                        window_mm: arg.window_mm,
                        backing_mm: arg.backing_mm.unwrap_or(1.),
                        exaggerate: arg.exaggerate.unwrap_or(1.),
                    },
                )?;
                receipt["glb"] = json!(path);
                plain(receipt)
            }
            "material_audit" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Input {
                    bundle: String,
                }
                let arg: Input = serde_json::from_value(args)?;
                plain(crate::audit::inspect(&self.input(&arg.bundle)?)?)
            }
            "material_verify" => {
                let arg: Verify = serde_json::from_value(args)?;
                let dir = self.input(&arg.bundle)?;
                let m = bundle::verify(&dir, false)?;
                if arg.reproduce {
                    ensure!(
                        m.settings.samples <= self.max_samples,
                        "bundle exceeds this server's sample limit"
                    );
                    bundle::reproduce(&m, &bundle::read_recipe(&dir.join("recipe.json"))?)?;
                }
                let mut v = summary(&arg.bundle, &dir, &m, arg.reproduce);
                v["verified"] = json!(true);
                plain(v)
            }
            "material_inspect" => {
                let arg: Inspect = serde_json::from_value(args)?;
                check_id(&arg.output)?;
                let dir = self.input(&arg.bundle)?;
                let path = self.root.join(format!("{}.html", arg.output));
                inspect::write(&dir, &path, arg.size.unwrap_or(384))?;
                plain(
                    json!({"html":path,"bundle":arg.bundle,"draft":"Re-render downloaded recipes to confirm fine detail."}),
                )
            }
            "material_view" => {
                let arg: View = serde_json::from_value(args)?;
                let dir = self.input(&arg.bundle)?;
                view(arg, &dir)
            }
            "material_study" | "material_try_finish" | "material_finish"
                if self.study.is_some() =>
            {
                plain(self.study_call(name, args)?)
            }
            _ => bail!("unknown tool"),
        }
    }
}
fn summary(id: &str, dir: &Path, m: &bundle::Manifest, reproduced: bool) -> Value {
    json!({"bundle":id,"manifest":dir.join("manifest.json"),"recipe_sha256":m.recipe.sha256,
        "seed":m.seed,"tile_mm":m.tile_mm,"resolution":m.resolution,"height_range_mm":m.height_range_mm,
        "masks":m.masks.len(),"settings":m.settings,"reproduced":reproduced})
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Empty {}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Open {
    preset: Option<String>,
    bundle: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Build {
    recipe: Option<Recipe>,
    preset: Option<String>,
    output: Option<String>,
    res: Option<usize>,
    seed: Option<u64>,
    samples: Option<u8>,
    only: Option<String>,
    through: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Inspect {
    bundle: String,
    output: String,
    size: Option<usize>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct View {
    bundle: String,
    channel: Option<String>,
    mask: Option<String>,
    size: Option<usize>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Verify {
    bundle: String,
    #[serde(default)]
    reproduce: bool,
}
struct Reply {
    value: Value,
    image: Option<Vec<u8>>,
}

fn view(arg: View, dir: &Path) -> Result<Reply> {
    let size = arg.size.unwrap_or(256);
    ensure!((16..=768).contains(&size), "size must be in 16..=768");
    let wanted = match (arg.channel, arg.mask) {
        (None, Some(mask)) => {
            check_id(&mask)?;
            format!("masks/{mask}.png")
        }
        (Some(_), Some(_)) => bail!("choose either channel or mask"),
        (ch, None) => {
            let ch = ch.as_deref().unwrap_or("albedo");
            ensure!(
                matches!(ch, "albedo" | "height" | "normal" | "roughness" | "orm"),
                "unsupported channel"
            );
            format!("{ch}.png")
        }
    };
    let mut image = None;
    let m = bundle::verify_with(dir, false, |r, path, raw| {
        if path != wanted {
            return Ok(());
        }
        let n = r.resolution.min(size);
        let mut data = inspect::reduce(raw, path, r.resolution, n);
        if path == "height.png" {
            data = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| ((u16::from_be_bytes([p[0], p[1]]) as u32 + 128) / 257) as u8)
                .collect();
        }
        let mut buf = vec![];
        {
            let mut enc = png::Encoder::new(&mut buf, n as u32, n as u32);
            enc.set_color(if data.len() == n * n {
                png::ColorType::Grayscale
            } else {
                png::ColorType::Rgb
            });
            enc.set_depth(png::BitDepth::Eight);
            if path == "albedo.png" {
                enc.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
            }
            enc.write_header()?.write_image_data(&data)?;
        }
        image = Some(buf);
        Ok(())
    })?;
    let image = image.context("unknown layer mask")?;
    Ok(Reply {
        value: json!({"map":wanted,"preview_px":m.resolution.min(size),"source_px":m.resolution,"height_range_mm":m.height_range_mm,"bundle":arg.bundle}),
        image: Some(image),
    })
}

fn error(id: &Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
}
struct Session {
    host: Host,
    revision: Option<&'static str>,
    ready: bool,
}

impl Session {
    fn handle(&mut self, request: &Value) -> Option<Value> {
        let id = &request["id"];
        let fail = |code, msg: &str| Some(error(id, code, msg));
        let result = |v: Value| Some(json!({"jsonrpc":"2.0","id":id,"result":v}));
        let method = request["method"].as_str();
        if !request.is_object() || request["jsonrpc"] != "2.0" || method.is_none() {
            return Some(error(&Value::Null, -32600, "Invalid JSON-RPC request"));
        }
        let method = method.unwrap_or_default();
        if request.get("id").is_none() {
            if method == "notifications/initialized" && self.revision.is_some() {
                self.ready = true;
            }
            return None;
        }
        if !(id.is_i64() || id.is_u64() || id.is_string()) {
            return Some(error(
                &Value::Null,
                -32600,
                "Request id must be an integer or string",
            ));
        }
        if request.get("params").is_some_and(|v| !v.is_object()) {
            return fail(-32602, "params must be an object");
        }
        let params = &request["params"];
        match method {
            "initialize" => {
                if self.revision.is_some() {
                    return fail(-32600, "Already initialized");
                }
                let Some(version) = params["protocolVersion"].as_str() else {
                    return fail(-32602, "Provide protocolVersion");
                };
                let revision = REVISIONS
                    .iter()
                    .copied()
                    .find(|v| *v == version)
                    .unwrap_or(REVISIONS[0]);
                self.revision = Some(revision);
                result(
                    json!({"protocolVersion":revision,"capabilities":{"tools":{"listChanged":false}},
                "serverInfo":{"name":env!("CARGO_PKG_NAME"),"version":env!("CARGO_PKG_VERSION")},
                "instructions":"Start with material_catalog. Use a fresh workspace id per render. Inspect images from material_view, then verify before use. No live assets will be replaced."}),
                )
            }
            "ping" => result(json!({})),
            _ if !self.ready => fail(
                -32002,
                "Complete initialize and notifications/initialized first",
            ),
            "tools/list" => {
                let mut tools = self.host.tools();
                if self.revision == Some("2024-11-05") {
                    for t in &mut tools {
                        t.as_object_mut().unwrap().remove("annotations");
                    }
                }
                result(json!({"tools":tools}))
            }
            "tools/call" => {
                let Some(name) = params["name"].as_str() else {
                    return fail(-32602, "Provide tool name");
                };
                if !self.host.tools().iter().any(|t| t["name"] == name) {
                    return fail(-32602, "Unknown tool");
                }
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                if !args.is_object() {
                    return fail(-32602, "arguments must be an object");
                }
                match self.host.call(name, args) {
                    Ok(Reply { value, image }) => {
                        let mut items = vec![json!({"type":"text","text":value.to_string()})];
                        if let Some(bytes) = image {
                            items.push(json!({"type":"image","mimeType":"image/png","data":STANDARD.encode(bytes)}));
                        }
                        let mut v = json!({"content":items,"isError":false});
                        if self.revision.is_some_and(|r| r >= "2025-06-18") {
                            v["structuredContent"] = value;
                        }
                        result(v)
                    }
                    Err(e) => result(
                        json!({"content":[{"type":"text","text":format!("{e:#}")}],"isError":true}),
                    ),
                }
            }
            _ => fail(-32601, "Method not found"),
        }
    }
    fn run(&mut self, mut reader: impl BufRead, mut writer: impl Write) -> Result<()> {
        let mut line = Vec::with_capacity(16384);
        loop {
            line.clear();
            let read = reader
                .by_ref()
                .take(MAX_LINE + 1)
                .read_until(b'\n', &mut line)?;
            if read == 0 {
                break;
            }
            let output = if read as u64 > MAX_LINE {
                if line.last() != Some(&b'\n') {
                    reader.skip_until(b'\n')?;
                }
                Some(error(&Value::Null, -32600, "Message exceeds 1 MiB"))
            } else {
                match serde_json::from_slice::<Value>(&line) {
                    Ok(v) => self.handle(&v),
                    Err(_) => Some(error(&Value::Null, -32700, "Parse error")),
                }
            };
            if let Some(message) = output {
                serde_json::to_writer(&mut writer, &message)?;
                writeln!(writer)?;
                writer.flush()?;
            }
        }
        Ok(())
    }
}

pub fn serve(root: PathBuf, max_res: usize, max_samples: u8, study: Option<&Path>) -> Result<()> {
    ensure!(
        (16..=4096).contains(&max_res),
        "max-res must be in 16..=4096"
    );
    ensure!(
        matches!(max_samples, 1 | 4 | 16),
        "max-samples must be 1, 4 or 16"
    );
    ensure!(
        fs::symlink_metadata(&root)
            .context("create a dedicated workspace first")?
            .is_dir(),
        "root must be an existing regular directory"
    );
    let root = root.canonicalize()?;
    ensure!(
        root.parent().is_some(),
        "choose a dedicated output directory"
    );
    let mut session = Session {
        host: Host {
            root,
            max_res,
            max_samples,
            study: study
                .map(|path| studies::Project::open(path, max_res))
                .transpose()?,
        },
        revision: None,
        ready: false,
    };
    session.run(io::stdin().lock(), io::stdout().lock())
}
