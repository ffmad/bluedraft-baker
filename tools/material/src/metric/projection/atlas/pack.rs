//! Stable shelf packing at one common texel density. Binary search positions
//! the largest working scale. Never resize one panel to fill the remainder.
use super::*;
impl Atlas {
    pub(super) fn pack(&mut self, n: usize) -> Result<()> {
        let mut order = (0..self.groups.len()).collect::<Vec<_>>();
        order.sort_by(|&a, &b| {
            let u = self.groups[a].size();
            let v = self.groups[b].size();
            v.y.total_cmp(&u.y).then(v.x.total_cmp(&u.x))
        });
        for pad in [(n / 180).clamp(3, 12), (n / 256).clamp(2, 8), 2] {
            let ceiling = n as f64 / self.area.sqrt();
            if !self.fits(n, pad, 0., &order) {
                continue;
            }
            let (mut lo, mut hi) = (0., ceiling);
            for _ in 0..22 {
                let mid = (lo + hi) * 0.5;
                if self.fits(n, pad, mid, &order) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            if lo < ceiling * 0.33 && pad > 2 {
                continue;
            }
            ensure!(
                lo > 0. && self.fits(n, pad, lo, &order),
                "cannot pack projections"
            );
            self.scale = lo;
            self.padding = pad;
            return Ok(());
        }
        anyhow::bail!("too many charts for this atlas, increase resolution or choose one part")
    }
    fn fits(&mut self, n: usize, pad: usize, k: f64, order: &[usize]) -> bool {
        let mut shelves: Vec<[usize; 3]> = vec![];
        let mut bottom = 0;
        for &i in order {
            let g = &mut self.groups[i];
            let size = g.size() * k;
            if !size.is_finite() || size.max_element() > n as f64 {
                return false;
            }
            let x = size.x.ceil() as usize + 2 * pad + 1;
            let y = size.y.ceil() as usize + 2 * pad + 1;
            if x > n || y > n {
                return false;
            }
            let fit = shelves
                .iter_mut()
                .rev()
                .find(|row| row[2] >= y && row[0] + x <= n);
            if let Some(row) = fit {
                g.origin = [row[0], row[1]];
                row[0] += x;
            } else {
                if bottom + y > n {
                    return false;
                }
                g.origin = [0, bottom];
                shelves.push([x, bottom, y]);
                bottom += y;
            }
            g.extent = [x, y];
        }
        true
    }
}
