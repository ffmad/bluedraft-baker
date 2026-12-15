//! Private single-worker ABI. Same recipe validation, rasterizer and file encoders
//! as the CLI. No JS imports, path arguments, host calls or raw pointer access inside Rust.
#![cfg(target_arch = "wasm32")]
#![allow(dead_code)]
#![deny(unsafe_op_in_unsafe_fn)]
mod arithmetic;
mod bundle;
mod fields;
#[cfg(feature = "models")]
mod glb;
mod loom;
#[cfg(feature = "models")]
mod metric;
mod recipe;
mod surface;
mod weather;
#[cfg(feature = "models")]
mod web_model;
use anyhow::{ensure, Result};
use recipe::Recipe;
use serde::Deserialize;
use serde_json::json;
use std::cell::RefCell;
use surface::Settings;
thread_local! {
    static INPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static OUTPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    recipe: Recipe,
    samples: u8,
    mode: Mode,
    #[serde(default)]
    only: Option<String>,
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Check,
    Preview,
    Bundle,
}

fn run_request(bytes: &[u8], out: &mut Vec<u8>) -> Result<serde_json::Value> {
    let Request {
        recipe: r,
        samples,
        mode,
        only,
    } = serde_json::from_slice(bytes)?;
    r.validate()?;
    ensure!(
        !r.math.is_native(),
        "choose portable-v1 math for browser output"
    );
    let n = r.resolution;
    let settings = Settings::for_tile(n, samples, only);
    settings.validate(&r)?;
    if matches!(mode, Mode::Check) {
        return Ok(json!({"valid":true}));
    }
    ensure!(n <= 1024, "export above 1024 px with the native CLI");
    let mut files = Vec::new();
    let range = bundle::browser(&r, &settings, matches!(mode, Mode::Bundle), |path, data| {
        let offset = out.len();
        ensure!(
            offset + data.len() <= 64 * 1024 * 1024,
            "material exceeds browser memory budget"
        );
        files.push(json!({"path":path,"offset":offset,"size":data.len()}));
        out.extend_from_slice(data);
        Ok(())
    })?;
    Ok(json!({"files":files,"height_range_mm":range,"size":n}))
}

// The caller copies inputs immediately and reads the result before reuse.
// A length-suffixed trailer keeps the large map bytes stationary.
// SAFETY: These three names are unique to this isolated WASM module.
#[unsafe(no_mangle)]
pub extern "C" fn prepare(n: usize) -> *mut u8 {
    INPUT.with_borrow_mut(|i| {
        i.clear();
        if !(1..=1_048_576).contains(&n) {
            return std::ptr::null_mut();
        }
        i.resize(n, 0);
        i.as_mut_ptr()
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn evaluate_request() -> *const u8 {
    evaluate(run_request)
}

fn evaluate(run: impl FnOnce(&[u8], &mut Vec<u8>) -> Result<serde_json::Value>) -> *const u8 {
    OUTPUT.with_borrow_mut(|out| {
        out.clear();
        let result = INPUT.with_borrow(|bytes| run(bytes, out));
        let metadata = result.unwrap_or_else(|e| {
            out.clear();
            json!({"error":format!("{e:#}")})
        });
        let trailer = metadata.to_string();
        out.extend_from_slice(trailer.as_bytes());
        out.extend_from_slice(&(trailer.len() as u32).to_le_bytes());
        out.as_ptr()
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn result_len() -> usize {
    OUTPUT.with_borrow(Vec::len)
}
