//! Bind one original material on one scene node. Remap JSON references before
//! computing UV footprints. Never move a node, touch a transform or copy vertex data.
use super::Document;
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Part {
    pub node: usize,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<usize>,
}
pub fn check_version(version: u32, scoped: bool, pinned: bool) -> Result<()> {
    ensure!(
        matches!((version, scoped), (1, false) | (2, true)),
        "use version 2 for part or wrap finishes and version 1 for ordinary materials"
    );
    ensure!(
        !scoped || pinned,
        "part and wrap selections require an exact input_sha256"
    );
    Ok(())
}
pub fn prepare<'a>(
    doc: &mut Document,
    choices: impl Iterator<Item = (&'a str, &'a Part)>,
) -> Result<()> {
    let choices: Vec<_> = choices.collect();
    if choices.is_empty() {
        return Ok(());
    }
    ensure!(choices.len() <= 128, "at most 128 part selections");
    let root = &mut doc.root;
    ensure!(
        root["scenes"].as_array().is_some_and(|v| v.len() == 1),
        "isolated parts require one scene"
    );
    for ext in root["extensionsUsed"].as_array().into_iter().flatten() {
        ensure!(
            !matches!(
                ext.as_str(),
                Some(
                    "KHR_materials_variants" | "KHR_animation_pointer" | "EXT_mesh_gpu_instancing"
                )
            ),
            "part isolation requires expanded meshes with ordinary material assignments"
        );
    }
    let mut visible = BTreeSet::new();
    let mut stack: Vec<usize> = serde_json::from_value(root["scenes"][0]["nodes"].clone())
        .context("missing scene nodes")?;
    while let Some(i) = stack.pop() {
        ensure!(
            visible.insert(i),
            "scene hierarchy contains a repeated node"
        );
        let node = root["nodes"].get(i).context("unknown node in scene")?;
        if let Some(children) = node.get("children") {
            stack.extend(serde_json::from_value::<Vec<usize>>(children.clone())?);
        }
    }
    let mut counts = BTreeMap::<usize, usize>::new();
    for node in root["nodes"].as_array().context("missing nodes")? {
        if let Some(mesh) = node["mesh"].as_u64() {
            *counts.entry(usize::try_from(mesh)?).or_default() += 1;
        }
    }
    let base = root["materials"]
        .as_array()
        .context("missing materials")?
        .len();
    let mut seen = BTreeSet::new();
    let mut remaps = BTreeMap::<usize, Vec<(usize, usize)>>::new();
    let mut budget: usize = 0;
    for (name, part) in choices {
        ensure!(
            visible.contains(&part.node),
            "part node {} is not in the active scene",
            part.node
        );
        ensure!(
            !name.trim().is_empty() && name.len() <= 1024 && !part.source.trim().is_empty(),
            "missing or overlong part name"
        );
        let list = root["materials"].as_array().context("missing materials")?;
        ensure!(
            !list.iter().any(|m| m["name"] == name),
            "part name collides with an existing material"
        );
        let mut found = list[..base]
            .iter()
            .enumerate()
            .filter(|(i, m)| part.slot.is_none_or(|slot| slot == *i) && m["name"] == part.source);
        let (idx, src) = found
            .next()
            .context("part references an unknown source material")?;
        ensure!(found.next().is_none(), "ambiguous source material");
        ensure!(seen.insert((part.node, idx)), "duplicate part and surface");
        let mut extra = src.clone();
        extra["name"] = json!(name);
        budget += serde_json::to_vec(&extra)?.len();
        ensure!(
            budget <= 4 * 1024 * 1024,
            "part declarations exceed four MiB"
        );
        remaps.entry(part.node).or_default().push((idx, list.len()));
        root["materials"]
            .as_array_mut()
            .context("missing materials")?
            .push(extra);
    }
    for (node, items) in remaps {
        let index = usize::try_from(
            root["nodes"][node]["mesh"]
                .as_u64()
                .context("selected part does not have a mesh")?,
        )?;
        let users = counts.get_mut(&index).context("unknown mesh")?;
        let meshes = root["meshes"].as_array_mut().context("missing meshes")?;
        let base_mesh = meshes.get(index).context("missing part mesh")?;
        let dest = if *users > 1 {
            budget += serde_json::to_vec(base_mesh)?.len();
            ensure!(
                budget <= 4 * 1024 * 1024,
                "part declarations exceed four MiB"
            );
            meshes.push(base_mesh.clone());
            meshes.len() - 1
        } else {
            index
        };
        *users -= 1;
        let prims = meshes[dest]["primitives"]
            .as_array_mut()
            .context("missing part primitives")?;
        for (old, new) in items {
            let mut count = 0;
            for p in prims
                .iter_mut()
                .filter(|p| p["material"].as_u64() == Some(old as u64))
            {
                ensure!(
                    p["extensions"].get("KHR_materials_variants").is_none(),
                    "material variants cannot be isolated"
                );
                p["material"] = json!(new);
                count += 1;
            }
            ensure!(
                count > 0,
                "node {node} does not use the chosen source material"
            );
        }
        root["nodes"][node]["mesh"] = json!(dest);
    }
    // Unused materials are legal in GLB. A fully split surface cannot also
    // receive a default finish. resolve_target catches this before baking.
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn asset() -> Document {
        Document {
            bin: vec![1, 2, 3],
            root: json!({
            "materials":[{"name":"ash","alphaMode":"MASK","extras":{"role":"leaf"}},{"name":"steel"}],
            "nodes":[{"mesh":0,"translation":[0,0,5]},{"mesh":0,"name":"copy"},{"mesh":0}],
            "scenes":[{"nodes":[0,1]}],
            "meshes":[{"primitives":[{"material":0},{"material":1},{"material":0}]}]}),
        }
    }
    fn part(node: usize, src: &str) -> Part {
        Part {
            node,
            source: src.to_owned(),
            slot: None,
        }
    }
    #[test]
    fn one_local_declaration_for_two_edits_on_an_instanced_mesh() {
        let mut doc = asset();
        let before = doc.root.clone();
        prepare(
            &mut doc,
            [("repaint", &part(0, "ash")), ("patina", &part(0, "steel"))].into_iter(),
        )
        .unwrap();
        assert_eq!(doc.root["meshes"].as_array().unwrap().len(), 2);
        assert_eq!(
            doc.root["nodes"][0],
            json!({"mesh":1,"translation":[0,0,5]})
        );
        for i in [1, 2] {
            assert_eq!(doc.root["nodes"][i], before["nodes"][i]);
        }
        assert_eq!(doc.root["meshes"][0], before["meshes"][0]);
        assert_eq!(
            doc.root["meshes"][1]["primitives"],
            json!([{"material":2},{"material":3},{"material":2}])
        );
        assert_eq!(
            doc.root["materials"][2]["extras"],
            before["materials"][0]["extras"]
        );
        assert_eq!(doc.root["materials"][2]["alphaMode"], "MASK");
        assert_eq!(doc.bin, vec![1, 2, 3]);
    }
    #[test]
    fn all_instances_distinct_and_no_orphaned_mesh() {
        let mut doc = asset();
        doc.root["nodes"].as_array_mut().unwrap().pop();
        prepare(
            &mut doc,
            [("r", &part(1, "ash")), ("l", &part(0, "ash"))].into_iter(),
        )
        .unwrap();
        assert_eq!(doc.root["meshes"].as_array().unwrap().len(), 2);
        for (i, mat) in [(0, 3), (1, 2)] {
            let mesh = doc.root["nodes"][i]["mesh"].as_u64().unwrap() as usize;
            assert_eq!(doc.root["meshes"][mesh]["primitives"][2]["material"], mat);
            assert_eq!(doc.root["meshes"][mesh]["primitives"][1]["material"], 1);
        }
    }
    #[test]
    fn repeated_label_requires_matching_index_and_surface() {
        let mut doc = asset();
        doc.root["materials"][1]["name"] = json!("ash");
        assert!(prepare(&mut doc, [("a", &part(0, "ash"))].into_iter()).is_err());
        let named = Part {
            slot: Some(1),
            ..part(0, "ash")
        };
        prepare(&mut doc, [("right", &named)].into_iter()).unwrap();
        assert_eq!(
            doc.root["meshes"][1]["primitives"],
            json!([{"material":0},{"material":2},{"material":0}])
        );
        assert!(prepare(&mut asset(), [("wrong", &named)].into_iter()).is_err());
    }
    #[test]
    fn no_stale_cross_scene_chained_or_conflicting_selections() {
        assert!(check_version(1, true, true).is_err());
        assert!(check_version(2, true, false).is_err());
        assert!(check_version(2, false, true).is_err());
        for (name, p) in [
            ("a", part(2, "ash")),
            ("a", part(3, "ash")),
            ("a", part(0, "temp")),
            ("ash", part(0, "steel")),
        ] {
            assert!(prepare(&mut asset(), [(name, &p)].into_iter()).is_err());
        }
        for p in [part(0, "ash"), part(1, "copy")] {
            assert!(prepare(
                &mut asset(),
                [("copy", &part(0, "ash")), ("new", &p)].into_iter()
            )
            .is_err());
        }
        for name in [
            "KHR_materials_variants",
            "KHR_animation_pointer",
            "EXT_mesh_gpu_instancing",
        ] {
            let mut doc = asset();
            doc.root["extensionsUsed"] = json!([name]);
            assert!(prepare(&mut doc, [("a", &part(0, "ash"))].into_iter()).is_err());
        }
        let mut doc = asset();
        doc.root["nodes"][0]["children"] = json!([0]);
        assert!(prepare(&mut doc, [("a", &part(0, "ash"))].into_iter()).is_err());
    }
}
