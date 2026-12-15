mod arithmetic;
mod audit;
mod bundle;
mod fields;
mod fit;
mod glb;
mod inspect;
mod loom;
mod mcp;
mod metric;
mod period;
mod recipe;
mod schema;
mod specimen;
mod surface;
#[cfg(test)]
mod tests;
mod weather;

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Fit editable procedural materials from a local photo on one GLB node with WebGPU.
    Fit {
        /// Path to a bluedraft.material-fit v1 JSON file.
        job: PathBuf,
        /// New output directory. Source files are never updated.
        #[arg(long, short)]
        out: PathBuf,
    },
    /// Compare observed features with prepared PNG regions. No fitting or rendering.
    CheckPattern {
        /// Local bluedraft.pattern-check v1 job. Prints a JSON decision to stdout.
        job: PathBuf,
    },
    /// Suggest an interior sample from a frozen observations/index.json without writing files.
    SelectRegion {
        index: PathBuf,
        #[arg(long)]
        sample: String,
        /// Keep this pixel near the center (x y in the full upright source).
        #[arg(long, num_args=2, value_names=["X","Y"])]
        seed: Option<Vec<u32>>,
    },
    /// Print the recipe's JSON Schema for editors and agents.
    Schema,
    /// Start a local, newline-delimited MCP stdio server. No network access.
    Mcp {
        /// Pre-existing dedicated output directory (no automatic client registration).
        #[arg(long)]
        root: PathBuf,
        /// Bound the resolution of MCP renders, including verify --reproduce.
        #[arg(long, default_value_t = 1024)]
        max_res: usize,
        /// Highest sample count allowed via MCP (1, 4 or 16).
        #[arg(long, default_value_t = 4)]
        max_samples: u8,
        /// Opt in to editing the finishes of this single local .bdmaterial study.
        #[arg(long)]
        study: Option<PathBuf>,
    },
    /// Print a recipe covering a larger square. Scales resolution up to the 4096 cap.
    Expand {
        recipe: PathBuf,
        #[arg(long)]
        copies: u8,
        /// Fresh procedural area, ordered repeats, or a staggered blend.
        #[arg(long, value_enum, default_value = "grow")]
        mode: fields::layout::Mode,
        /// Allow quarter rotations on isotropic hex samples.
        #[arg(long)]
        quarter_turns: bool,
        /// Select a different hex arrangement independently of the layer seed.
        #[arg(long, default_value_t = 0)]
        variant: u32,
    },
    /// Check a JSON recipe, including mask dependencies and units.
    Check { recipe: PathBuf },
    /// Generate a new material bundle in an unused directory.
    Render {
        recipe: PathBuf,
        #[arg(long, short, required_unless_present = "measure")]
        out: Option<PathBuf>,
        /// Record portable-v1 arithmetic for browser / native reproduction.
        #[arg(long)]
        portable: bool,
        /// Run the full encoder and report exact bundle size and hash without writing.
        #[arg(long, conflicts_with = "out")]
        measure: bool,
        /// Stream strips even for small tiles. Automatically used above 1024 px.
        #[arg(long)]
        low_memory: bool,
        /// Override square map resolution (16 to 4096).
        #[arg(long)]
        res: Option<usize>,
        /// Override the deterministic seed for this variant.
        #[arg(long)]
        seed: Option<u64>,
        /// Stratified samples per texel (1, 4, 16).
        #[arg(long, default_value_t = 1)]
        samples: u8,
        /// Solo a layer on the base. Its upstream masks still apply.
        #[arg(long)]
        only: Option<String>,
        /// Export the stack only through this layer.
        #[arg(long, conflicts_with = "only")]
        through: Option<String>,
    },
    /// Check metadata, paths, PNG layouts and SHA-256 hashes.
    Verify {
        dir: PathBuf,
        /// Re-render from the effective recipe and compare all digests.
        #[arg(long)]
        reproduce: bool,
    },
    /// Check channel agreement and measure possible seams and lost detail.
    Audit { dir: PathBuf },
    /// Make an offline surface, layer and relief inspector for a verified bundle.
    Inspect {
        dir: PathBuf,
        /// Fresh local .html file. The result works offline with no server.
        #[arg(long, short)]
        out: PathBuf,
        /// Maximum embedded preview resolution. Full source resolution is retained in recipe exports.
        #[arg(long, default_value_t = 512)]
        size: usize,
    },
    /// Export the warp and weft as separate solid yarns. Requires a loom recipe.
    Loom {
        dir: PathBuf,
        #[arg(long, short)]
        out: PathBuf,
        /// Number of threads per direction, default one tile up to 12.
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Export a displaced GLB with real dimensions and an artificial flat backing.
    Specimen {
        dir: PathBuf,
        #[arg(long, short)]
        out: PathBuf,
        /// Grid intervals on the longer side.
        #[arg(long, default_value_t = 128)]
        segments: usize,
        /// Display backing below the lowest sampled point.
        #[arg(long, default_value_t = 1.)]
        backing_mm: f64,
        /// Vertical magnification. 1 keeps physical relief.
        #[arg(long, default_value_t = 1.)]
        exaggerate: f64,
        /// X,Y,width,depth from the upper-left corner. May cross tile joins.
        #[arg(long, value_delimiter = ',', allow_negative_numbers = true)]
        window_mm: Option<Vec<f64>>,
    },
    /// Measure physical UV density and single-scale fit on a GLB at rest.
    Uv {
        input: PathBuf,
        #[arg(long)]
        material: Option<String>,
        #[arg(long, default_value_t = 0)]
        channel: u32,
    },
    /// Apply a plan of material assignments to one GLB. Omit --out to preflight.
    Dress {
        plan: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long, short)]
        out: Option<PathBuf>,
    },
    /// Bake an offline study (.bdmaterial) or setup JSON with --input source.glb.
    Finish {
        setup: PathBuf,
        /// Original GLB for a separate setup file. Omit for a study.
        #[arg(long)]
        input: Option<PathBuf>,
        /// Omit for preflight without baking or writing files.
        #[arg(long, short)]
        out: Option<PathBuf>,
        /// Override the recipe tile resolution for all surfaces, 16 to 4096.
        #[arg(long)]
        res: Option<usize>,
        #[arg(long)]
        samples: Option<u8>,
        /// Stream tiles in bands. Pixel values are unchanged, PNG encoding can differ.
        #[arg(long)]
        low_memory: bool,
    },
    /// Reassemble in memory and check the exact output bytes against the source and setup.
    VerifyFinish {
        dir: PathBuf,
        #[arg(long)]
        input: PathBuf,
        /// Also rerender every map, including masks.
        #[arg(long)]
        reproduce: bool,
        /// Check the GLB digest against an external lab or native report.
        #[arg(long)]
        against: Option<PathBuf>,
    },
    /// Attach a verified plate to one existing material in a copy of a textured GLB.
    Bind {
        dir: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long, short)]
        out: PathBuf,
        /// Unique glTF material name. This applies to all its users.
        #[arg(long)]
        material: String,
        /// Millimetres covered by one unit of the existing UVs, U,V, a single value, or auto.
        #[arg(long)]
        span_mm: String,
        /// Keep the existing baseColor map and tint, replacing just normal and MR.
        #[arg(long)]
        detail_only: bool,
        #[arg(long, default_value_t = 1.)]
        normal_scale: f32,
    },
    /// Print an existing Baker style for this verified plate to stdout.
    Style {
        dir: PathBuf,
        /// Name of the GLB node or material to style.
        #[arg(long)]
        target: String,
        /// Material directory relative to the eventual Baker config.
        #[arg(long)]
        relative: Option<String>,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Fit { job, out } => {
            println!("{}", serde_json::to_string_pretty(&fit::run(&job, &out)?)?)
        }
        Command::CheckPattern { job } => println!(
            "{}",
            serde_json::to_string_pretty(&fit::check_pattern(&job)?)?
        ),
        Command::SelectRegion {
            index,
            sample,
            seed,
        } => println!(
            "{}",
            serde_json::to_string_pretty(&fit::select_region(
                &index,
                &sample,
                seed.map(|v| [v[0], v[1]])
            )?)?
        ),
        Command::Schema => println!("{}", serde_json::to_string_pretty(&schema::recipe())?),
        Command::Mcp {
            root,
            max_res,
            max_samples,
            study,
        } => mcp::serve(root, max_res, max_samples, study.as_deref())?,
        Command::Expand {
            recipe,
            copies,
            mode,
            quarter_turns,
            variant,
        } => {
            let r = fields::layout::expand(
                bundle::read_recipe(&recipe)?,
                copies,
                mode,
                variant,
                quarter_turns,
            )?;
            println!("{}", serde_json::to_string_pretty(&r)?);
        }
        Command::Check { recipe } => {
            let r = bundle::read_recipe(&recipe)?;
            println!(
                "{} · {} mm · {} px · {} layers",
                r.name,
                r.tile_mm,
                r.resolution,
                r.layers.len()
            );
        }
        Command::Render {
            recipe,
            out,
            res,
            seed,
            samples,
            only,
            through,
            portable,
            measure,
            low_memory,
        } => {
            let start = std::time::Instant::now();
            let mut r = bundle::read_recipe(&recipe)?;
            if portable {
                r.math = arithmetic::Arithmetic::PortableV1;
            }
            if let Some(n) = res {
                r.resolution = n;
            }
            if let Some(s) = seed {
                r.seed = s;
            }
            if let Some(id) = through {
                let idx = r
                    .layers
                    .iter()
                    .position(|l| l.id == id)
                    .ok_or_else(|| anyhow::anyhow!("unknown layer {id}"))?;
                r.layers.truncate(idx + 1);
            }
            let mut settings = surface::Settings::for_tile(r.resolution, samples, only);
            settings.streamed |= low_memory;
            if measure {
                let (m, bytes, digest) = bundle::measure(&r, &settings)?;
                let receipt = serde_json::json!({
                   "material":m.name,"resolution":m.resolution,"tile_mm":m.tile_mm,
                   "pngs":m.maps.len()+m.masks.len(),"settings":m.settings,
                   "manifest_sha256":digest,"bundle_bytes":bytes,"height_range_mm":m.height_range_mm,
                   "elapsed_ms":start.elapsed().as_millis(),"threads":rayon::current_num_threads(),
                   "wrote_files":false
                });
                println!("{}", serde_json::to_string_pretty(&receipt)?);
                return Ok(());
            }
            let out = out.ok_or_else(|| anyhow::anyhow!("choose --out or --measure"))?;
            let manifest = bundle::export(&r, &settings, &out)?;
            println!(
                "{} · {} mm · {} px · {} masks · {}",
                manifest.name,
                manifest.tile_mm,
                manifest.resolution,
                manifest.masks.len(),
                out.join("manifest.json").display()
            );
        }
        Command::Verify { dir, reproduce } => {
            let m = bundle::verify(&dir, reproduce)?;
            println!(
                "Verified {} · {} PNGs · {}",
                m.name,
                m.maps.len() + m.masks.len(),
                if reproduce {
                    "reproduced"
                } else {
                    "hashes and layout"
                }
            );
        }
        Command::Audit { dir } => {
            let report = audit::inspect(&dir)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            anyhow::ensure!(
                report["consistent"] == true,
                "material contradictions found"
            );
        }
        Command::Inspect { dir, out, size } => {
            inspect::write(&dir, &out, size)?;
            println!("Surface inspector · {}", out.display());
        }
        Command::Loom { dir, out, threads } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&loom::thread::export(&dir, &out, threads, 4)?)?
            );
        }
        Command::Specimen {
            dir,
            out,
            segments,
            backing_mm,
            exaggerate,
            window_mm,
        } => {
            let window_mm = window_mm
                .map(|v| {
                    v.try_into()
                        .map_err(|_| anyhow::anyhow!("--window-mm needs X,Y,width,depth"))
                })
                .transpose()?;
            let info = specimen::export(
                &dir,
                &out,
                &specimen::Options {
                    segments,
                    backing_mm,
                    exaggerate,
                    window_mm,
                },
            )?;
            println!("{}", serde_json::to_string_pretty(&info)?);
        }
        Command::Uv {
            input,
            material,
            channel,
        } => {
            let d = glb::Document::parse(&std::fs::read(input)?)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&metric::report(&d, material.as_deref(), channel)?)?
            );
        }
        Command::Dress { plan, input, out } => {
            let result = glb::plan::run(&plan, &input, out.as_deref())?;
            println!("{}", serde_json::to_string_pretty(&result)?);
        }
        Command::Finish {
            setup,
            input,
            out,
            res,
            samples,
            low_memory,
        } => {
            let result = glb::finish::run(
                &setup,
                input.as_deref(),
                out.as_deref(),
                res,
                samples,
                low_memory,
            )?;
            println!("{}", serde_json::to_string_pretty(&result)?);
        }
        Command::VerifyFinish {
            dir,
            input,
            reproduce,
            against,
        } => {
            let result = glb::finish::verify_run(&dir, &input, reproduce, against.as_deref())?;
            println!("{}", serde_json::to_string_pretty(&result)?);
        }
        Command::Bind {
            dir,
            input,
            out,
            material,
            span_mm,
            detail_only,
            normal_scale,
        } => {
            let opt = glb::Options {
                material,
                span_mm: if span_mm == "auto" {
                    None
                } else {
                    Some(glb::parse_span(&span_mm)?)
                },
                detail_only,
                normal_scale,
            };
            let report = glb::bind(&dir, &input, &out, &opt)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::Style {
            dir,
            target,
            relative,
        } => {
            let m = bundle::verify(&dir, false)?;
            let recipe = bundle::read_recipe(&dir.join("recipe.json"))?;
            anyhow::ensure!(
                m.tile_mm >= 1.0,
                "Baker clamps repeats under 1 mm. Use bind for smaller tiles."
            );
            let dir = match relative {
                Some(path) => path,
                None => dir.canonicalize()?.to_string_lossy().into_owned(),
            };
            let config = serde_json::json!({"preset":"industrial_clean","styles":{ (target):{
                "metallic":recipe.base.metallic,
                "plate":{"dir":dir,"tile_m":f64::from(m.tile_mm)/1000.0,"albedo_blend":1.0,"rough_blend":1.0,"normal_scale":1.0}
            }}});
            println!("{}", serde_json::to_string_pretty(&config)?);
        }
    }
    Ok(())
}
