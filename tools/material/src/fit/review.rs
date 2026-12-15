use serde_json::{json, Value};
pub fn reasons(
    check: &super::evidence::Check,
    guards: &[super::spatial::Guard],
) -> Vec<&'static str> {
    let mut codes = vec![];
    if guards.iter().any(|g| !g.enough_pairs) {
        codes.push("insufficient_pairs")
    }
    if guards.iter().any(|g| g.lost_structure) {
        codes.push("lost_structure")
    }
    if guards.iter().any(|g| g.added_repeat) {
        codes.push("added_repeat")
    }
    if check.keep_source {
        codes.push(check.status);
        codes.extend(&check.uncertainty)
    }
    codes
}

pub fn summarize(v: &mut Value) {
    let cost = |split: &str, side: &str| v["primary"][split][side]["total"].as_f64().unwrap();
    let delta = cost("train", "before") - cost("train", "after");
    let test_delta = cost("holdout", "before") - cost("holdout", "after");
    let gap = v["finalists"][1]["objective"].as_f64().unwrap()
        - v["finalists"][0]["objective"].as_f64().unwrap();
    let isolated = v["primary"]["outside_pixels_over_one"] == 0
        && v["changed"]["outside_pixels_over_one"] == 0;
    let mut warnings = vec![
        "One exposure cannot separate illumination, color, roughness and relief.",
        "The second light tests appearance only. No second-light reference was supplied.",
    ];
    let close = gap < 1.0_f64.max(0.15 * v["finalists"][0]["objective"].as_f64().unwrap());
    let structure = &v["structure"];
    if structure["enough_pairs"] == false {
        warnings.push("Too little connected surface for the pattern check. Keep the original and try a larger selection.")
    }
    if structure["lost_structure"] == true {
        warnings.push("The candidate loses broad features present in the photo and the original under both lights. Keep the original.")
    }
    if structure["added_repeat"] == true {
        warnings.push("The candidate introduces a stronger repeating pattern than either input supports. Keep the original.")
    }
    let check = &v["reference_check"];
    if check["status"] == "missing_features" {
        warnings.push("The reference contains features missing under both lights. The starting surface may also lack them.");
    }
    if check["status"] == "insufficient_evidence" {
        warnings.push("Pattern evidence is inconclusive. Check focus, exposure, mask and scale or supply another view.");
    }
    if close {
        warnings.push(
            "Two candidate finishes score similarly. Inspect the alternative before choosing.",
        );
    }
    if v["target"]["metallic"].as_f64().is_some_and(|m| m >= 0.5) {
        warnings.push("The mesh identifies a metallic surface. The search used three metal finishes. Directional reflections remain approximate.")
    }
    if !isolated {
        warnings.push("Pixels outside the selected area changed. Inspect both light comparisons.")
    }
    if v["target"]["locked"] == true {
        warnings.push("The original base color is locked. Recipe color is not applied.")
    }
    if v["photo_train"]["clipped"].as_f64().unwrap() > 0.01 {
        warnings.push("More than 1% of the source sample is clipped.")
    }
    if delta < 1. || test_delta < 1. {
        warnings.push(
            "The improvement is below one point on one or both partitions. Keep the original.",
        )
    }
    if v["target"]["authored_roughness"].is_number() {
        warnings.push("The mesh's authored roughness guided the ranking.")
    }
    let confounded = v["geometry_veto"] == true;
    if confounded {
        warnings.push("The proposed finish does not consistently add detail beyond the shape alone. Compare the neutral control under both lights.");
    }
    let attribution = v["geometry_check"]["status"].clone();
    let deny = confounded || structure["keep_source"] != false || check["keep_source"] != false;
    if let Some(codes) = v["reason_codes"].as_array_mut() {
        if confounded {
            codes.push(attribution);
        }
        if !isolated {
            codes.push(json!("other_pixels_changed"))
        }
        if delta < 1. || test_delta < 1. {
            codes.push(json!("insufficient_improvement"))
        }
    }
    v["decision"] = json!(if deny || !isolated || delta < 1. || test_delta < 1. {
        "keep_source"
    } else {
        "review_proposal"
    });
    v["uncertainty"] = json!({"runner_up_gap":gap,"close_ranking":close,"notes":warnings});
}
pub fn html(v: &Value) -> String {
    // Data-only JSON in a raw text element. All user strings enter via textContent.
    include_str!("review.html").replace("__REPORT__", &v.to_string().replace('<', r"\u003c"))
}
