use super::source::Tile;
use super::*;
use std::collections::VecDeque;
#[derive(Clone, Copy)]
struct Mark {
    tri: u32,
    error: f32,
}
fn coords(v: [Point; 3], q: DVec2) -> Option<DVec3> {
    let [a, b, c] = v.map(|x| x.uv);
    let r = b - a;
    let s = c - a;
    let d = r.perp_dot(s);
    if d.abs() < 1e-12 {
        return None;
    }
    let t = (q - a).perp_dot(s) / d;
    let w = r.perp_dot(q - a) / d;
    Some(DVec3::new(1. - t - w, t, w))
}
fn closest(v: [Point; 3], q: DVec2) -> (f64, DVec3) {
    let mut cost = f64::INFINITY;
    let mut weights = DVec3::X;
    for (a, b) in [(0, 1), (1, 2), (2, 0)] {
        let edge = v[b].uv - v[a].uv;
        let t = ((q - v[a].uv).dot(edge) / edge.length_squared().max(1e-24)).clamp(0., 1.);
        let d = q.distance_squared(v[a].uv + t * edge);
        if d < cost {
            cost = d;
            weights = DVec3::ZERO;
            weights[a] = 1. - t;
            weights[b] = t;
        }
    }
    (cost, weights)
}
impl Atlas {
    pub(super) fn render(&self, src: &Tile, n: usize) -> Result<(Vec<Pixel>, Value)> {
        let mut out = vec![[[0; 3]; 3]; n * n];
        let mut valid = vec![false; n * n];
        let mut body = 0usize;
        let mut overlap = 0usize;
        let mut max_work = 160_000_000usize;
        let mut unresolved = 0usize;
        for g in &self.groups {
            let [x0, y0] = g.origin;
            let [w, h] = g.extent;
            let xy = |i: usize| DVec2::new((x0 + i % w) as f64 + 0.5, (y0 + i / w) as f64 + 0.5);
            let index = |i: usize| (y0 + i / w) * n + x0 + i % w;
            let mut cells = vec![
                Mark {
                    tri: u32::MAX,
                    error: f32::INFINITY
                };
                w * h
            ];
            for (id, t) in g.faces.iter().enumerate() {
                let vs = t.map(|v| self.points[v]);
                let [a, b, c] = vs.map(|v| v.uv);
                let min = a.min(b).min(c) - DVec2::splat(1.55);
                let max = a.max(b).max(c) + DVec2::splat(1.55);
                let x1 = (min.x.floor() as usize).saturating_sub(x0).min(w);
                let x2 = (max.x.ceil() as usize).saturating_sub(x0).min(w);
                let y1 = (min.y.floor() as usize).saturating_sub(y0).min(h);
                let y2 = (max.y.ceil() as usize).saturating_sub(y0).min(h);
                max_work = max_work
                    .checked_sub((x2 - x1) * (y2 - y1))
                    .context("excessive chart overlap, select fewer surfaces")?;
                for y in y1..y2 {
                    for x in x1..x2 {
                        let i = y * w + x;
                        let q = xy(i);
                        let inside = coords(vs, q).is_some_and(|a| a.min_element() >= -1e-10);
                        let prev = &mut cells[i];
                        if inside && prev.error == 0. {
                            let old = g.faces[prev.tri as usize].map(|j| self.points[j]);
                            if coords(old, q).is_some_and(|a| a.min_element() > 1e-5)
                                && coords(vs, q).is_some_and(|a| a.min_element() > 1e-5)
                            {
                                overlap += 1
                            }
                        }
                        if prev.error == 0. {
                            continue;
                        }
                        let d = if inside { 0. } else { closest(vs, q).0 };
                        if d <= 2.3 && d < prev.error as f64 {
                            *prev = Mark {
                                tri: id as u32,
                                error: d as f32,
                            };
                        }
                    }
                }
            }
            let mut todo = VecDeque::new();
            let mut core = 0;
            for (i, cell) in cells.iter().enumerate() {
                if cell.tri == u32::MAX {
                    continue;
                }
                let v = g.faces[cell.tri as usize].map(|j| self.points[j]);
                let q = xy(i);
                // Up to one texel of linear extension keeps bilinear samples along
                // the join centred. Thin slivers clamp to their nearest edge.
                let bary = coords(v, q)
                    .filter(|w| w.min_element() >= -0.65 && w.max_element() <= 1.65)
                    .unwrap_or_else(|| closest(v, q).1);
                let j = index(i);
                out[j] = src.shade(v, bary);
                valid[j] = true;
                if cell.error == 0. {
                    body += 1;
                    core += 1;
                } else {
                    todo.push_back(i)
                }
            }
            if core == 0 {
                unresolved += 1
            }
            ensure!(core > 0 || !todo.is_empty(), "empty projected patch");
            drop(cells);
            // Grow guard bands one chart at a time. No chart can grow over another.
            while let Some(i) = todo.pop_front() {
                let mut copy = |k| {
                    let next = index(k);
                    if !valid[next] {
                        out[next] = out[index(i)];
                        valid[next] = true;
                        todo.push_back(k);
                    }
                };
                if i % w > 0 {
                    copy(i - 1)
                }
                if i % w + 1 < w {
                    copy(i + 1)
                }
                if i >= w {
                    copy(i - w)
                }
                if i + w < w * h {
                    copy(i + w)
                }
            }
        }
        // Extend into spare shelf space so the far mips do not darken at edges.
        ensure!(
            body > 0 && overlap == 0,
            "wrap requires nonoverlapping charts, found {overlap} shared interior texels"
        );
        let mut last = usize::MAX;
        for row in 0..n {
            let span = row * n..(row + 1) * n;
            if let Some(first) = valid[span.clone()].iter().position(|a| *a) {
                let mut k = row * n + first;
                for i in span {
                    if valid[i] {
                        k = i;
                    } else {
                        out[i] = out[k];
                    }
                }
                last = row;
            } else if last != usize::MAX {
                out.copy_within(last * n..(last + 1) * n, row * n);
            }
        }
        Ok((
            out,
            json!({"covered_pixels":body,"overlap_pixels":overlap,"subpixel_charts":unresolved}),
        ))
    }
}
