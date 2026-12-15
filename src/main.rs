//! Native material and decal baker (CPU + Apple Metal GPU AO). No runtime interpreter or compiler.
#![deny(unsafe_code)]
mod assets;
mod atlas;
mod atlas_cache;
mod config;
mod decals;
mod density;
mod digest;
mod geometry;
mod metal_ao;
mod output;
mod raster;
mod shading;

use anyhow::{ensure, Context, Result};
use clap::{Parser, Subcommand};
use config::Options;
use serde_json::json;
use std::{path::PathBuf, time::Instant};

#[derive(Parser)]
#[command(version, about = "BlueDraft PBR atlas and decal baker")]
struct Cli {
    #[command(subcommand)]
    command: Action,
}
#[derive(Subcommand)]
enum Action {
    /// Report the compiled baker and codecs.
    Doctor {
        #[arg(long)]
        json: bool,
    },
    /// Bake a trusted local recipe against an uncompressed glTF 2.0 binary.
    Bake(Job),
}
#[derive(clap::Args)]
struct Job {
    #[arg(long = "in", visible_alias = "input")]
    input: PathBuf,
    #[arg(long = "config", visible_alias = "materials")]
    config: PathBuf,
    #[arg(long = "out", visible_alias = "output")]
    output: PathBuf,
    #[arg(long)]
    out_png: Option<PathBuf>,
    #[arg(long)]
    no_webp: bool,
    /// Only pack and check atlas density. The output path is never written.
    #[arg(long)]
    density_only: bool,
    /// Override resolution for every atlas, including groups with their own resolution.
    #[arg(long = "res", visible_alias = "resolution")]
    res: Option<usize>,
    #[arg(long)]
    ao_dirs: Option<usize>,
    #[arg(long)]
    qa_dir: Option<PathBuf>,
    /// Reuse PNG atlases for local iterations. Also BLUEDRAFT_BAKER_CACHE.
    #[arg(long)]
    atlas_cache: Option<PathBuf>,
}

fn main() -> Result<()> {
    let mut args: Vec<_> = std::env::args_os().collect();
    // Also accept the original flag-only invocation.
    if args.get(1).is_some_and(|a| {
        a.to_string_lossy().starts_with('-')
            && !["--help", "-h", "--version", "-V"].contains(&a.to_string_lossy().as_ref())
    }) {
        args.insert(1, "bake".into());
    }
    match Cli::parse_from(args).command {
        Action::Doctor { .. } => {
            println!(
                "{}",
                json!({"ready":true,"version":env!("CARGO_PKG_VERSION"),"kernel":"rust",
                "metal_ao":metal_ao::gpu_enabled(),
                "webp":true,"webp_quality":cfg!(feature="webp-quality"),"plates":assets::BUILTINS,
                "threads":rayon::current_num_threads()})
            );
            Ok(())
        }
        Action::Bake(job) => run(job),
    }
}
fn run(job: Job) -> Result<()> {
    let now = Instant::now();
    if !job.density_only {
        metal_ao::warmup_async();
    }
    ensure!(
        job.out_png.as_ref() != Some(&job.output),
        "Use separate output paths for --out and --out-png"
    );
    let cfg = config::load(&job)?;
    let dir = job
        .config
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    let input = std::fs::read(&job.input).with_context(|| format!("Reading {:?}", job.input))?;
    let mut scene = geometry::load(&input, &cfg)?;
    let mut jobs = decals::load(&scene, &cfg, dir)?;
    let triangles = scene
        .parts
        .iter()
        .map(|p| p.mesh.faces.len())
        .sum::<usize>();
    let mut plates = assets::Library::new(dir);
    if cfg.flag("planar_decal_uv", true) && !jobs.is_empty() {
        scene.parts = decals::split(
            scene.parts,
            &jobs,
            scene.diag,
            cfg.num("decal_face_boost", 4.5),
        );
    }
    let mut output = output::Builder::default();
    let mut excluded = Vec::new();
    let groups = cfg["atlas_groups"].items();
    let mut sets = vec![Vec::new(); groups.len()];
    let excludes = config::patterns(&cfg["exclude_from_atlas"])?;
    let patterns: Vec<_> = groups
        .iter()
        .map(|g| {
            if g["patterns"].is_null() {
                Ok(vec![glob::Pattern::new("*")?])
            } else {
                config::patterns(&g["patterns"])
            }
        })
        .collect::<Result<_>>()?;
    for (i, p) in scene.parts.iter().enumerate() {
        if p.ecad() {
            continue;
        }
        if config::matches(&excludes, &p.name) || p.style.is_standalone() {
            excluded.push(i);
            continue;
        }
        let group = patterns
            .iter()
            .position(|list| config::matches(list, &p.name))
            .unwrap_or(sets.len() - 1);
        sets[group].push(i);
    }
    let mut plans = Vec::new();
    for (index, ids) in sets.into_iter().enumerate() {
        if ids.is_empty() {
            continue;
        }
        let group = &groups[index];
        let name = group["name"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("atlas_{index}"));
        let n = job
            .res
            .unwrap_or(group.usize("res", group.usize("size", cfg.usize("res", 2048))));
        ensure!(
            (16..=8192).contains(&n),
            "Atlas resolution {n} out of range (16..8192)"
        );
        plans.push((name, n, ids));
    }
    ensure!(
        !plans.is_empty() || !excluded.is_empty(),
        "No bakeable geometry in scene"
    );
    let charts = density::prepare(&scene.parts, &plans, &cfg, job.density_only)?;
    if job.density_only {
        return Ok(());
    }
    let cache = atlas_cache::Cache::open(&job, &cfg, &scene, jobs.is_empty())?;
    drop(input);
    let atlas_count = plans.len();
    let mut shadow_cache = raster::ShadowCache::default();
    for (name, n, ids) in plans {
        let ids = &ids;
        println!("Atlas '{name}' ({n}px): parts={}", ids.len());
        for &id in ids {
            charts[id].apply(&mut scene.parts[id]);
        }
        let entry = cache
            .as_ref()
            .map(|c| c.entry(n, ids, &scene, &charts, &mut plates, &cfg))
            .transpose()?;
        if let Some(pngs) = entry.as_ref().and_then(|e| e.read()) {
            output.atlas(
                &job,
                &cfg,
                &name,
                ids,
                &mut scene.parts,
                output::AtlasMaps::Png(pngs),
            )?;
            println!("  Atlas cache hit");
            continue;
        }
        let samples = raster::rasterize(&scene, ids, n, &cfg, &mut shadow_cache)?;
        println!("  Rasterized {} occupied texels", samples.len());
        let mut colors = shading::shade(&scene, ids, &samples, &cfg, &mut plates)?;
        decals::apply(&mut jobs, &scene, ids, &samples, &mut colors, &name)?;
        let maps = output::maps(samples, colors, cfg.text("team_mask", "none") != "none")?;
        let begin = output.encoded().len();
        output.atlas(
            &job,
            &cfg,
            &name,
            ids,
            &mut scene.parts,
            output::AtlasMaps::Raw(maps),
        )?;
        if let Some(entry) = entry {
            if let Err(e) = entry.save(&output.encoded()[begin..]) {
                eprintln!("Cache write skipped: {e}");
            }
        }
    }
    for id in &excluded {
        output.exclude(&job, &cfg, dir, &mut scene.parts[*id])?;
    }
    output.finish(&job, &cfg, &scene, &jobs)?;
    println!(
        "DONE in {:.3}s | atlases={atlas_count} | excluded={} | tris={triangles} | out={} bytes",
        now.elapsed().as_secs_f32(),
        excluded.len(),
        std::fs::metadata(job.output)?.len()
    );
    Ok(())
}
