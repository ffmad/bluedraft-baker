//! Exercise the actual masked pixel path. Neither names nor preset IDs
//! enter the decision. Values here are display luminance, not reflectance.
use super::*;
use evidence::Feature::{ConnectedRidges, RegularSpacing};
use features::Evidence;
use std::f64::consts::TAU;
fn field(f: impl Fn(usize, usize) -> f64) -> Image {
    patch(224, f)
}
fn patch(size: usize, f: impl Fn(usize, usize) -> f64) -> Image {
    pixels_at(size, |x, y| {
        let y = f(x, y).round().clamp(0., 255.) as u8;
        [y, y, y, 255]
    })
}
fn measure(i: &Image) -> Evidence {
    Area::for_pattern(i, None).unwrap().features(i).unwrap()
}
fn noise(x: usize, y: usize) -> f64 {
    let mut a = (x as u32).wrapping_mul(381241) ^ (y as u32).wrapping_mul(272341);
    a ^= a >> 16;
    a = a.wrapping_mul(0x7feb352d);
    a ^= a >> 15;
    a = a.wrapping_mul(0x846ca68b);
    a ^= a >> 16;
    (a as f64 / u32::MAX as f64) - 0.5
}

// Distance gap to two nearest jittered sites. This is deliberately
// unrelated to the actual recipe generator or the candidate search.
fn cells(spacing: f64, wid: f64) -> Image {
    field(|x, y| cell_value(x, y, spacing, wid))
}
fn cell_value(x: usize, y: usize, spacing: f64, wid: f64) -> f64 {
    let a = x as f64 / spacing;
    let b = y as f64 / spacing;
    let mut p = 10.;
    let mut q = 20.;
    for j in -2..=2 {
        for k in -2..=2 {
            let ix = a.floor() as isize + j;
            let iy = b.floor() as isize + k;
            let cx = ix as f64 + 0.5 + noise((ix + 8) as usize, (iy + 8) as usize) * 0.86;
            let cy = iy as f64 + 0.5 + noise((iy + 18) as usize, (ix + 28) as usize) * 0.86;
            let d = (a - cx).hypot(b - cy);
            if d < p {
                q = p;
                p = d
            } else if d < q {
                q = d
            }
        }
    }
    120. + 14. * noise(x, y) - 63. * (-((q - p) / wid).powi(2)).exp()
}
fn weave(period: f64, angle: f64) -> Image {
    let (s, c) = angle.sin_cos();
    field(|x, y| {
        let a = x as f64 * TAU / period;
        let b = y as f64 * TAU / period;
        118. + 22. * (a * c - b * s).sin() + 28. * (a * s + b * c).cos() + noise(x, y) * 12.
    })
}

#[test]
fn cell_boundaries_missing_even_from_a_blank_start() {
    let photo = measure(&cells(18., 0.15));
    let blank = measure(&field(|_, _| 100.));
    let grain = measure(&field(|x, y| 100. + 52. * noise(x, y)));
    for alt in [grain, blank] {
        let report = evidence::check(vec![photo], [blank; 2], [alt; 2]);
        assert_eq!(report.status, "missing_features");
        assert!(report.source_missing.contains(&ConnectedRidges));
        assert!(report.candidate_missing.contains(&ConnectedRidges));
        assert!(report.keep_source);
        assert_eq!(review::reasons(&report, &[]), vec!["missing_features"]);
    }
    assert!(!evidence::check(vec![photo], [blank; 2], [photo; 2]).keep_source);
}

#[test]
fn weave_can_rotate_and_change_scale_but_needs_repeat_in_both_lights() {
    let a = measure(&weave(13., 0.41));
    let b = measure(&weave(8., 1.2));
    let blank = measure(&field(|_, _| 100.));
    let ok = evidence::check(vec![a], [blank; 2], [a, b]);
    assert!(ok.confirmed_repeat(), "{:?}", ok.uncertainty);
    let mixed = evidence::check(vec![a], [blank; 2], [b, blank]);
    assert_eq!(mixed.status, "insufficient_evidence");
    assert!(mixed.uncertainty.contains(&"inconsistent_render_support"));
    let mut soft = b;
    for s in &mut soft {
        s.repeat.correlation = 0.33;
        s.repeat.recovery = 0.48;
    }
    let miss = evidence::check(vec![a, soft], [blank; 2], [blank; 2]);
    assert!(miss.candidate_missing.contains(&RegularSpacing));
    let grain = measure(&field(|x, y| 100. + 52. * noise(x, y)));
    let ambiguous = evidence::check(vec![a, grain], [blank; 2], [a; 2]);
    assert!(ambiguous.keep_source && !ambiguous.confirmed_repeat());
    assert!(ambiguous.uncertainty.contains(&"observation_disagreement"));
}

#[test]
fn a_repeat_needs_confirmation_at_the_same_offset_or_two_strong_peaks() {
    // Moderate responses alone cannot exonerate a proposed new pattern.
    // Derive the observations from real pixel measurements and then vary
    // only the lag response so this branch has an unambiguous contract.
    let cloth = measure(&weave(13., 0.41));
    let mut worn = cloth;
    for s in &mut worn {
        s.repeat.correlation = 0.32;
        s.repeat.recovery = 0.48;
        s.fixed_lag.correlation = 0.28;
        s.fixed_lag.recovery = 0.44;
    }
    let blank = measure(&field(|_, _| 110.));
    let ok = evidence::check(vec![worn], [blank; 2], [worn; 2]);
    assert!(ok.confirmed_repeat());
    let too_regular = evidence::check(vec![worn], [blank; 2], [cloth; 2]);
    assert!(!too_regular.confirmed_repeat());
    let mut wrong = worn;
    wrong[1].fixed_lag.offset_px[1] += 1;
    assert!(!evidence::check(vec![wrong], [blank; 2], [worn; 2]).confirmed_repeat());
}

#[test]
fn a_change_of_sampling_can_swap_visible_ridges_and_spacing() {
    // Box-filter a jittered relief by two using a separable tent.
    // The complete cells have traceable grooves. The smaller image
    // retains the spacing but the grooves break into shorter segments.
    let relief = |x, y| cell_value(x, y, 12., 0.13).round();
    let full = measure(&patch(288, relief));
    let half = measure(&patch(144, |x, y| {
        let mut g = 0.;
        for (j, b) in [1., 3., 3., 1.].iter().enumerate() {
            for (i, a) in [1., 3., 3., 1.].iter().enumerate() {
                let px = |v: usize, o: usize| (v * 2 + o).saturating_sub(1).min(287);
                g += a * b * relief(px(x, i), px(y, j));
            }
        }
        4. + g / 64.
    }));
    let blank = measure(&field(|_, _| 95.));
    for (image, view, feature) in [(full, half, ConnectedRidges), (half, full, RegularSpacing)] {
        let q = evidence::check(vec![image], [blank; 2], [view; 2]);
        assert!(q.observed.contains(&feature));
        assert!(!q.keep_source, "{q:?}");
        assert!(evidence::check(vec![image], [blank; 2], [blank; 2]).keep_source);
    }
    let paired = evidence::check(vec![full, half], [blank; 2], [full; 2]);
    assert!(!paired.keep_source);
    assert!(paired.observed.contains(&RegularSpacing));
    // Confirming the training displacement at a different offset does not count.
    let mut shifted = full;
    shifted[1].coarse_lag.offset_px[0] += 1;
    assert!(evidence::check(vec![half], [blank; 2], [shifted; 2]).keep_source);
    let regular = measure(&weave(10., 0.42));
    let conflicting = evidence::check(vec![regular], [blank; 2], [full; 2]);
    assert!(
        conflicting.keep_source
            && conflicting
                .uncertainty
                .contains(&"conflicting_pattern_cues")
    );
}

#[test]
fn fine_detail_does_not_prove_that_broader_structure_survived() {
    // Distorted patches and fine pores. Both a wrong cell grain and this
    // observation contain fine detail. The broader outlines matter too.
    let observed = measure(&patch(512, |x, y| {
        let (u, v) = (x as f64 / 14., y as f64 / 14.);
        let (i, j) = (u.floor() as usize, v.floor() as usize);
        let mix = |a: f64, b: f64, t: f64| a + (b - a) * t * t * (3. - 2. * t);
        let row = |k| mix(noise(i, k), noise(i + 1, k), u.fract());
        let p = mix(row(j), row(j + 1), v.fract());
        115. + 36. * (4.5 * p).tanh() + 10. * noise(x, y)
    }));
    let blank = measure(&field(|_, _| 95.));
    let narrow = measure(&cells(8., 0.11));
    let q = evidence::check(vec![observed], [blank; 2], [narrow; 2]);
    assert_eq!(q.status, "insufficient_evidence");
    assert!(q.candidate_missing.is_empty());
    assert!(q.uncertainty.contains(&"unconfirmed_broad_structure"));
    assert!(q.keep_source);
    assert!(!evidence::check(vec![observed], [blank; 2], [observed; 2]).keep_source);
}

#[test]
fn corroborated_direction_survives_a_quarter_turn_but_not_scrambling() {
    // Random streaks broken into lengths, no periodic signal. The same
    // surface rotated by 90 degrees should not acquire or lose a repeat.
    let blank = measure(&field(|_, _| 100.));
    let isotropic = measure(&field(|x, y| 100. + 52. * noise(x, y)));
    for width in [1, 6, 18] {
        let stripes = |x, y| 125. + 42. * noise(x, y) + 40. * noise(x / width, y / 96 + 301);
        let a = measure(&field(stripes));
        let b = measure(&field(|x, y| stripes(y, x)));
        let r = evidence::check(vec![a], [blank; 2], [b; 2]);
        assert!(!r.keep_source, "{width} {:?}", r.uncertainty);
        assert!(!r.observed.contains(&RegularSpacing));
        let scrambled = evidence::check(vec![a], [blank; 2], [isotropic; 2]);
        assert!(scrambled.keep_source);
        if width == 18 {
            assert_eq!(scrambled.uncertainty, ["unconfirmed_direction"]);
        }
    }
    // Strong regular spacing remains detectable even along a single axis.
    let true_repeat = measure(&field(|x, y| {
        105. + 38. * (x as f64 * TAU / 13.).sin() + 4. * noise(x, y)
    }));
    let r = evidence::check(vec![true_repeat], [blank; 2], [isotropic; 2]);
    assert!(r.candidate_missing.contains(&RegularSpacing));
}

#[test]
fn a_single_resolved_partition_cannot_clear_a_blank_replacement() {
    let clear = measure(&cells(18., 0.15));
    let faint = measure(&field(|x, y| 120. + 10. * noise(x, y)));
    let blank = measure(&field(|_, _| 100.));
    // Mix partitions to model a small or partly obscured print. Their
    // individual measurements are from real pixel paths, without a
    // dependency on a particular block size or which fold came first.
    // A lone correlation peak on a smooth patch is a different case.
    // It cannot establish detail across multiple scales by itself.
    let mut single = faint;
    single[1].repeat.correlation = 0.55;
    single[1].repeat.recovery = 0.70;
    single[1].bands[2].contrast = 4.;
    assert!(!evidence::check(vec![single], [blank; 2], [blank; 2]).keep_source);
    for photo in [[clear[0], faint[1]], [faint[0], clear[1]]] {
        let r = evidence::check(vec![photo], [blank; 2], [blank; 2]);
        assert!(r.keep_source && r.observed.is_empty() && r.candidate_missing.is_empty());
        assert_eq!(r.status, "insufficient_evidence");
        assert_eq!(r.uncertainty, ["unconfirmed_reference_detail"]);
    }
}

#[test]
fn broad_contours_require_more_than_short_fragments_when_scale_evidence_reverses() {
    // Controlled band summaries isolate the difference between supporting
    // a known feature and actually recognizing it at the new scale.
    let mut wide = measure(&cells(20., 0.14));
    for sample in &mut wide {
        sample.repeat = Default::default();
        for (b, contrast) in sample.bands.iter_mut().zip([3., 7., 11.]) {
            b.contrast = contrast;
            b.contours = 0.76;
            b.short_contours = 0.91;
            b.polarity_imbalance = 0.08;
            b.distributed = 0.85;
            b.coherence = 0.1;
        }
    }
    let mut fragments = wide;
    for sample in &mut fragments {
        for (b, contrast) in sample.bands.iter_mut().zip([11., 7., 3.]) {
            b.contrast = contrast;
            b.contours = 0.17;
            b.short_contours = 0.58;
        }
    }
    let compare = |p| evidence::check(vec![wide], [wide; 2], [p; 2]);
    let r = compare(fragments);
    assert!(r.observed.contains(&ConnectedRidges));
    assert!(r.keep_source && r.candidate_missing.is_empty());
    assert_eq!(r.uncertainty, ["unconfirmed_broad_structure"]);
    // A genuine rescale can move the same clear contour into the fine band.
    for s in &mut fragments {
        s.bands[0].contours = 0.74;
        s.bands[0].short_contours = 0.93;
    }
    assert!(!compare(fragments).keep_source);
}

#[test]
fn weak_coverage_clipping_blur_and_glints_abstain() {
    let blank = measure(&field(|_, _| 100.));
    let highlights = field(|x, y| {
        if x % 12 < 2 && y % 12 < 2 {
            240.
        } else {
            50. + noise(x, y) * 8.
        }
    });
    let defocused = field(|x, y| 105. + 55. * ((x as f64 + y as f64) / 30.).sin());
    let clipped = field(|x, y| {
        if x > 100 {
            255.
        } else {
            90. + noise(x, y) * 24.
        }
    });
    let stripes = pixels_at(224, |x, y| {
        [80, 130, 80, if x % 12 < 4 || y % 12 < 3 { 0 } else { 255 }]
    });
    let faint =
        field(|x, y| 30. + 2. * (x as f64 * 0.7 + y as f64 * 0.22).cos() + noise(x, y) * 2.);
    for weak in [highlights, defocused, clipped, stripes, faint] {
        let report = evidence::check(vec![measure(&weak)], [blank; 2], [blank; 2]);
        assert!(report.keep_source && report.observed.is_empty());
        assert_eq!(report.status, "insufficient_evidence");
    }
}

#[test]
fn no_energy_from_mask_holes_or_outside_colors() {
    let mask = pixels_at(224, |x, y| {
        if x % 44 < 5 || y % 50 < 6 {
            [0; 4]
        } else {
            [255; 4]
        }
    });
    let same = field(|_, _| 90.);
    let varying = field(|x, y| {
        if x % 44 < 5 || y % 50 < 6 {
            166. + 140. * noise(x, y)
        } else {
            90.
        }
    });
    let area = Area::for_pattern(&same, Some(&mask)).unwrap();
    assert_eq!(
        json!(area.features(&same).unwrap()),
        json!(area.features(&varying).unwrap())
    );
    let tiny = pixels_at(3, |_, _| [10; 4]);
    assert_eq!(measure(&tiny)[0].pixels, 0);
}

#[test]
fn calibrated_scale_separates_enlargement_from_a_closer_camera() {
    use score::scale::{assess, Calibration};
    let test = |zoom: f64, coarse: f64| {
        let calibration = Calibration {
            observation_px_per_mm: vec![[6., 6.]],
            render_px_per_mm: [6. * zoom; 2],
        };
        let field = |z: f64, s: f64, exposure: f64| {
            let img = patch((384. * z) as usize, |x, y| {
                let u = x as f64 / (s * z);
                let v = y as f64 / (s * z);
                114. + exposure * (21. * (TAU * u / 13.).sin() + 18. * (TAU * v / 17.).cos())
            });
            Area::for_pattern(&img, None)
                .unwrap()
                .detail_scale(&img, z)
                .unwrap()
        };
        let report = assess(
            &calibration,
            vec![field(1., 1., 1.)],
            [field(zoom, coarse, 0.9), field(zoom, coarse, 1.18)],
        );
        report.status
    };
    assert_eq!(test(1., 1.), "overlapping_scale");
    assert_eq!(test(1.5, 1.), "overlapping_scale");
    assert_eq!(test(1., 2.5), "coarser_than_reference");
}
#[test]
fn broad_pattern_loss_can_veto_equal_fine_radius() {
    use score::scale::{assess, Calibration};
    let c = Calibration {
        observation_px_per_mm: vec![[8., 8.]],
        render_px_per_mm: [8., 8.],
    };
    let sample = |broad: f64| {
        let i = patch(384, |x, y| {
            114. + 22. * (TAU * x as f64 / 10.).sin() + broad * (TAU * y as f64 / 41.).cos()
        });
        Area::for_pattern(&i, None)
            .unwrap()
            .detail_scale(&i, 1.)
            .unwrap()
    };
    let observed = sample(11.);
    let candidate = sample(3.);
    let result = assess(&c, vec![observed], [candidate; 2]);
    assert_eq!(result.radius_status, "overlapping_scale");
    assert_eq!(result.status, "missing_broad_contrast");
}
