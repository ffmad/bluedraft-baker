//! Rest-pose, area-weighted UV scale estimates. A shared material gets a
//! single transform across *all* of its draw calls, including instances.
pub mod projection;
mod read;
#[cfg(test)]
mod tests;

use crate::glb::Document;
use anyhow::{ensure, Context, Result};
use glam::{DVec2, DVec3};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeSet;

const MAX_ERROR: f64 = 0.2;
const COVERAGE: f64 = 0.95;
#[derive(Clone, Copy)]
struct Face {
    area: f64,
    u: f64,
    v: f64,
    cosine: f64,
    mirrored: bool,
}
impl Face {
    // Extreme stretch factors for an arbitrary pattern direction. Two edges
    // may both have unit length while the angle between them is collapsed.
    fn error(self, scale: [f64; 2]) -> f64 {
        let u = self.u / scale[0];
        let v = self.v / scale[1];
        let disc = (u * u - v * v).hypot(2. * u * v * self.cosine);
        let max = ((u * u + v * v + disc) * 0.5).sqrt();
        let min = u * v * (1. - self.cosine * self.cosine).max(0.).sqrt() / max;
        (max - 1.).abs().max((1. - min).abs())
    }
}

#[derive(Default)]
struct Stats {
    issues: BTreeSet<String>,
    faces: Vec<Face>,
    miss_area: f64,
    primitives: BTreeSet<(usize, usize)>,
    draws: usize,
    count: usize,
    nodes: BTreeSet<usize>,
    degenerate: usize,
}
impl Stats {
    fn issue(&mut self, s: &str) {
        self.issues.insert(s.to_string());
    }
    fn face(&mut self, p: [DVec3; 3], tex: Option<[DVec2; 3]>) -> Result<()> {
        self.count += 1;
        // Products of metre positions and UVs are evaluated in f64.
        let a = p[1] - p[0];
        let b = p[2] - p[0];
        let area = a.cross(b).length() * 0.5;
        ensure!(area.is_finite(), "invalid position or scale");
        if area <= 1e-15 {
            self.degenerate += 1;
            return Ok(());
        }
        let Some(uv) = tex else {
            self.issue("missing UV channel");
            self.miss_area += area;
            return Ok(());
        };
        let s = uv[1] - uv[0];
        let t = uv[2] - uv[0];
        let det = s.perp_dot(t);
        if det.abs() <= 1e-20 {
            self.issue("collapsed UV triangles");
            self.miss_area += area;
            return Ok(());
        }
        let du = (a * t.y - b * s.y) / det;
        let dv = (b * s.x - a * t.x) / det;
        let u = du.length();
        let v = dv.length();
        let cosine = (du.dot(dv) / (u * v)).abs();
        ensure!(
            cosine.is_finite() && u.max(v) < 1e30,
            "unstable UV derivatives"
        );
        self.faces.push(Face {
            area,
            u,
            v,
            cosine: cosine.min(1.),
            mirrored: det < 0.,
        });
        Ok(())
    }
    fn summary(
        mut self,
        index: usize,
        name: Option<&str>,
        primitives: usize,
        check_span: Option<[f64; 2]>,
    ) -> Measurement {
        if self.primitives.len() != primitives {
            self.issue("a user is outside the scene")
        }
        if self.faces.is_empty() {
            self.issue("no measurable surface")
        }
        let area: f64 = self.faces.iter().map(|f| f.area).sum();
        let total = area + self.miss_area;
        let mut fit = None;
        if !self.faces.is_empty() {
            let u = quantiles(&mut self.faces, area, |f| f.u);
            let v = quantiles(&mut self.faces, area, |f| f.v);
            let span_mm = check_span.unwrap_or([u[1], v[1]]);
            if span_mm.iter().any(|x| !(1e-6..1e9).contains(x)) {
                self.issue("implausible physical scale")
            }
            let e = quantiles(&mut self.faces, area, |f| f.error(span_mm));
            let share = |predicate: &dyn Fn(Face) -> bool| {
                self.faces
                    .iter()
                    .filter(|&&f| predicate(f))
                    .map(|f| f.area)
                    .sum::<f64>()
                    / total
            };
            let within = share(&|f| f.error(span_mm) <= MAX_ERROR + 1e-9);
            let mirror = share(&|f| f.mirrored);
            fit = Some(Fit {
                span_mm,
                u_mm_p10_50_90_95: u,
                v_mm_p10_50_90_95: v,
                within_tolerance: within.min(1.),
                p95_relative_error: e[3],
                negative_uv_area_fraction: mirror.clamp(0., 1.).abs(),
            });
            if within + 1e-10 < COVERAGE {
                self.issue("a single UV scale would stretch this surface")
            }
        }
        Measurement {
            index,
            name: name.map(str::to_owned),
            draws: self.draws,
            triangles: self.count,
            zero_area_triangles: self.degenerate,
            nodes: self.nodes,
            area_mm2: total,
            unmapped_mm2: self.miss_area,
            auto: self.issues.is_empty(),
            issues: self.issues,
            fit,
        }
    }
}
fn quantiles(faces: &mut [Face], area: f64, property: impl Fn(Face) -> f64) -> [f64; 4] {
    faces.sort_unstable_by(|a, b| property(*a).total_cmp(&property(*b)));
    let mut index = 0;
    let mut cumulative = faces[0].area;
    [0.1, 0.5, 0.9, 0.95].map(|fraction| {
        while cumulative < fraction * area && index + 1 < faces.len() {
            index += 1;
            cumulative += faces[index].area
        }
        property(faces[index])
    })
}
#[derive(Serialize)]
struct Fit {
    span_mm: [f64; 2],
    u_mm_p10_50_90_95: [f64; 4],
    v_mm_p10_50_90_95: [f64; 4],
    within_tolerance: f64,
    p95_relative_error: f64,
    negative_uv_area_fraction: f64,
}
#[derive(Serialize)]
pub struct Measurement {
    index: usize,
    name: Option<String>,
    nodes: BTreeSet<usize>,
    draws: usize,
    triangles: usize,
    zero_area_triangles: usize,
    area_mm2: f64,
    unmapped_mm2: f64,
    fit: Option<Fit>,
    auto: bool,
    issues: BTreeSet<String>,
}
impl Measurement {
    pub fn span(&self) -> Result<[f64; 2]> {
        ensure!(self.auto,"cannot auto-scale {:?} ({}) — run uv for coverage, or supply a deliberate --span-mm U,V override",
            self.name.as_deref().unwrap_or("(unnamed)"),self.issues.iter().cloned().collect::<Vec<_>>().join(", "));
        Ok(self.fit.as_ref().context("no scale")?.span_mm)
    }
}

pub fn measure(d: &Document, idx: usize) -> Result<Measurement> {
    read::collect(d, Some(idx), 0, None)?
        .pop()
        .context("unknown material")
}
pub fn report(d: &Document, name: Option<&str>, channel: u32) -> Result<Value> {
    let idx = if let Some(n) = name {
        Some(d.material_index(n)?)
    } else {
        None
    };
    ensure!(channel < 8, "UV channel outside supported range (0..=7)");
    let rows = read::collect(d, idx, channel, None)?;
    Ok(
        json!({"format":"bluedraft.material-uv","version":1,"pose":"rest","uv_set":channel,
        "max_relative_error":MAX_ERROR,"required_area_fraction":COVERAGE,"materials":rows}),
    )
}
