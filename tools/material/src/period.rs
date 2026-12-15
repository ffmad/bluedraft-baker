//! Advisory texture periodicity. Measure luminance with wrapped translations.
//! Sample at most 65,536 deterministic positions, using all for small maps.
//! A correlation of one can be desirable (planks, warp and weft, etc.).
use serde_json::{json, Value};
#[derive(Default)]
struct Acc {
    xx: i64,
    xy: i64,
    yy: i64,
    x: i64,
    y: i64,
    abs: i64,
}
impl Acc {
    fn add(&mut self, x: i64, y: i64) {
        self.x += x;
        self.y += y;
        self.xx += x * x;
        self.xy += x * y;
        self.yy += y * y;
        self.abs += (x - y).abs();
    }
    fn score(&self, samples: usize) -> Value {
        let n = samples as i128;
        let center =
            |s: i64, x: i64, y: i64| (i128::from(s) * n - i128::from(x) * i128::from(y)) as f64;
        let denom = (center(self.xx, self.x, self.x) * center(self.yy, self.y, self.y)).sqrt();
        let rho = (denom > 0.).then(|| (center(self.xy, self.x, self.y) / denom).clamp(-1., 1.));
        json!({"correlation":rho,"mean_absolute_y_delta":self.abs as f64/samples as f64/10_000.})
    }
}
pub fn report(n: usize, tile: f64, rgb: &[u8]) -> Value {
    let samples = (n * n).min(65536);
    // Exact integer coefficients keep constant surfaces from accumulating
    // a nonzero variance. Shifts are in texels, never interpolated.
    let y = |i: usize| {
        i64::from(rgb[3 * i]) * 2126
            + i64::from(rgb[3 * i + 1]) * 7152
            + i64::from(rgb[3 * i + 2]) * 722
    };
    let stride = if samples == n * n {
        1
    } else {
        // Advance a full-period additive sequence for a wide sampling of rows/columns.
        let mut k = (((n * n) as f64 * 0.618_033_988_75) as usize) | 1;
        fn gcd(a: usize, b: usize) -> usize {
            if b == 0 {
                a
            } else {
                gcd(b, a % b)
            }
        }
        while gcd(k, n * n) != 1 {
            k += 2
        }
        k
    };
    let mut results = vec![];
    for copies in 2..=16.min(n / 4) {
        let shift = (n + copies / 2) / copies;
        let (mut u, mut v) = (Acc::default(), Acc::default());
        let mut index = 0;
        for _ in 0..samples {
            let l = y(index);
            u.add(l, y(index / n * n + (index % n + shift) % n));
            v.add(l, y((index + shift * n) % (n * n)));
            index = (index + stride) % (n * n);
        }
        results.push(
            json!({"copies":copies,"shift_px":shift,"shift_mm":shift as f64*tile/n as f64,
            "u":u.score(samples),"v":v.score(samples)}),
        );
    }
    json!({"samples":samples,"method":"Pearson correlation of wrapped display luma Y′ at nearest texel translations. Null for constant samples.","translations":results})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn detects_repeat_direction_and_constant_fields() {
        let n = 128;
        let mut bytes = vec![42u8; n * n * 3];
        let a = report(n, 1280., &bytes);
        assert!(a["translations"][0]["v"]["correlation"].is_null());
        for (i, c) in bytes.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            c.fill(((i % n % 32) * 4 + i / n) as u8);
        }
        let a = report(n, 1280., &bytes);
        let p = &a["translations"][2];
        assert_eq!(p["shift_mm"], 320.);
        assert_eq!(p["u"]["correlation"], 1.);
        assert!(p["v"]["correlation"].as_f64().unwrap() < 0.6);
        assert_eq!(p["u"]["mean_absolute_y_delta"], 0.);
    }
}
