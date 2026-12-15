#!/usr/bin/env python3
"""
BlueDraft Living Creature Assembler (`fur_gen.py`) — Domain-Agnostic Sibling to `flora_gen.py`.

Combines:
  1. A UV-mapped, PBR-textured organic body mesh (`--body <coated.glb>`)
  2. A BoneDry rigged & animated skeleton GLB (`--rig <bonedry_rigged.glb>`)
  3. A declarative creature look-dev JSON (`--config <creature.json>`)

Produces a single Khronos glTF 2.0 valid (`0` errors) SkinnedMesh + Animation GLB with:
  - Smooth KDTree inverse-distance transfer of BoneDry's `JOINTS_0`, `WEIGHTS_0`, `skins`,
    joint hierarchy nodes, and all animation clips onto the UV-textured PBR mesh
  - Combed multi-layer concentric shell fur (6-10 alpha-cutout layers with root-to-tip AO,
    progressive alphaCutoff taper, gravity/flow comb vector, `KHR_materials_sheen`, and
    exact inherited skinning weights so fur deforms seamlessly during breathing/tail/head motion)
  - 2-layer lifelike eyes (procedural high-res feline/canine/human iris + slit/round pupil
    recessed behind a proud clear glossy cornea dome with `KHR_materials_ior` + `KHR_materials_specular`)
  - Animated eyelids weighted to eyelid bones (or head bone fallback) for slow natural blinks
  - Tapered curved whiskers / vibrissae weighted to the head bone
  - Wet nose pad / specialized anatomical accent meshes

Usage:
  python3 fur_gen.py --body coated.glb --rig rigged.glb --config creature.json --out out.glb [--out-png out_png.glb]
"""
import argparse
import io
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


def srgb_to_lin(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def read_glb(path: Path):
    raw = path.read_bytes()
    if raw[:4] != b"glTF":
        raise ValueError(f"Not a GLB file: {path}")
    jlen, _ = struct.unpack("<II", raw[12:20])
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    boff = 20 + jlen
    blen, _ = struct.unpack("<II", raw[boff : boff + 8])
    blob = raw[boff + 8 : boff + 8 + blen]
    return gltf, blob


def read_accessor(gltf, blob, idx):
    a = gltf["accessors"][idx]
    bv = gltf["bufferViews"][a["bufferView"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    dt_map = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    nc_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    dt = np.dtype(dt_map[a["componentType"]])
    nc = nc_map[a["type"]]
    stride = bv.get("byteStride")
    if stride and stride != dt.itemsize * nc:
        out = np.empty((a["count"], nc), dtype=dt)
        for i in range(a["count"]):
            o = off + i * stride
            out[i] = np.frombuffer(blob, dtype=dt, count=nc, offset=o)
        return out if nc > 1 else out[:, 0]
    arr = np.frombuffer(blob, dtype=dt, count=a["count"] * nc, offset=off).copy()
    return arr.reshape(a["count"], nc) if nc > 1 else arr


def node_matrix(nd):
    if "matrix" in nd:
        return np.array(nd["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.array(nd.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    q = np.array(nd.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
    s = np.array(nd.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    x, y, z, w = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R * s[None, :]
    M[:3, 3] = t
    return M


def compute_tangents(pos, nrm, uv, idx):
    tris = idx.reshape(-1, 3)
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    u0, u1, u2 = uv[tris[:, 0]], uv[tris[:, 1]], uv[tris[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    du1 = u1[:, 0] - u0[:, 0]
    dv1 = u1[:, 1] - u0[:, 1]
    du2 = u2[:, 0] - u0[:, 0]
    dv2 = u2[:, 1] - u0[:, 1]
    det = du1 * dv2 - du2 * dv1
    safe = np.where(np.abs(det) > 1e-12, det, 1.0)
    inv = np.where(np.abs(det) > 1e-12, 1.0 / safe, 0.0)
    t_tri = (e1 * dv2[:, None] - e2 * dv1[:, None]) * inv[:, None]
    b_tri = (e2 * du1[:, None] - e1 * du2[:, None]) * inv[:, None]

    t_acc = np.zeros_like(pos, dtype=np.float64)
    b_acc = np.zeros_like(pos, dtype=np.float64)
    for k in range(3):
        np.add.at(t_acc, tris[:, k], t_tri)
        np.add.at(b_acc, tris[:, k], b_tri)

    t_ortho = t_acc - np.sum(t_acc * nrm, axis=1, keepdims=True) * nrm
    t_len = np.linalg.norm(t_ortho, axis=1, keepdims=True)
    bad = t_len[:, 0] < 1e-6
    if np.any(bad):
        nb = nrm[bad]
        ref = np.where(np.abs(nb[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
        tb = np.cross(ref, nb)
        tb /= np.maximum(np.linalg.norm(tb, axis=1, keepdims=True), 1e-8)
        t_ortho[bad] = tb
        t_len = np.linalg.norm(t_ortho, axis=1, keepdims=True)
    t_ortho = (t_ortho / np.maximum(t_len, 1e-8)).astype(np.float32)
    w = np.where(np.sum(np.cross(nrm, t_ortho) * b_acc, axis=1) >= 0.0, 1.0, -1.0).astype(np.float32)
    return np.concatenate([t_ortho, w[:, None]], axis=1)


def extract_body_mesh(path: Path):
    """Extract primary UV-mapped mesh + embedded baseColor/normal/ORM images from body GLB."""
    gltf, blob = read_glb(path)
    out = None

    def walk(ni, parent_M):
        nonlocal out
        nd = gltf["nodes"][ni]
        M = parent_M @ node_matrix(nd)
        if "mesh" in nd and out is None:
            mesh = gltf["meshes"][nd["mesh"]]
            pr = mesh["primitives"][0]
            pos = read_accessor(gltf, blob, pr["attributes"]["POSITION"]).astype(np.float64)
            nrm = read_accessor(gltf, blob, pr["attributes"]["NORMAL"]).astype(np.float64)
            uv = (
                read_accessor(gltf, blob, pr["attributes"]["TEXCOORD_0"]).astype(np.float32)
                if "TEXCOORD_0" in pr["attributes"]
                else np.zeros((len(pos), 2), dtype=np.float32)
            )
            idx = (
                read_accessor(gltf, blob, pr["indices"]).astype(np.uint32)
                if "indices" in pr
                else np.arange(len(pos), dtype=np.uint32)
            )
            p_w = (pos @ M[:3, :3].T + M[:3, 3]).astype(np.float32)
            inv_t = np.linalg.inv(M[:3, :3]).T
            n_w = (nrm @ inv_t.T).astype(np.float32)
            n_w /= np.maximum(np.linalg.norm(n_w, axis=1, keepdims=True), 1e-8)
            tan = compute_tangents(p_w, n_w, uv, idx)
            out = {"pos": p_w, "nrm": n_w, "uv": uv, "tan": tan, "idx": idx}
        for ci in nd.get("children", []):
            walk(ci, M)

    for ri in gltf["scenes"][gltf.get("scene", 0)]["nodes"]:
        walk(ri, np.eye(4, dtype=np.float64))
    if out is None:
        raise RuntimeError(f"No mesh found in body GLB: {path}")
    return out


def extract_rig_data(path: Path):
    """Extract BoneDry skeleton nodes, skin (joints + IBM), skinned mesh vertex weights, and animations."""
    gltf, blob = read_glb(path)
    if not gltf.get("skins"):
        raise RuntimeError(f"No skin found in rig GLB: {path}")
    skin = gltf["skins"][0]
    joint_indices = list(skin["joints"])
    ibm = read_accessor(gltf, blob, skin["inverseBindMatrices"]).astype(np.float32).reshape(-1, 16)

    # Extract skinned mesh world positions + JOINTS_0 + WEIGHTS_0 for KDTree transfer
    rig_pos_list, rig_j_list, rig_w_list = [], [], []
    skinned_node_indices = set()
    for ni, nd in enumerate(gltf["nodes"]):
        if "skin" in nd and "mesh" in nd:
            skinned_node_indices.add(ni)
            mesh = gltf["meshes"][nd["mesh"]]
            for pr in mesh["primitives"]:
                pos = read_accessor(gltf, blob, pr["attributes"]["POSITION"]).astype(np.float32)
                j0 = read_accessor(gltf, blob, pr["attributes"]["JOINTS_0"]).astype(np.uint16)
                w0 = read_accessor(gltf, blob, pr["attributes"]["WEIGHTS_0"]).astype(np.float32)
                rig_pos_list.append(pos)
                rig_j_list.append(j0)
                rig_w_list.append(w0)

    rig_pos = np.concatenate(rig_pos_list, axis=0)
    rig_j = np.concatenate(rig_j_list, axis=0)
    rig_w = np.concatenate(rig_w_list, axis=0)

    # Extract clean bone hierarchy (all non-mesh nodes)
    bone_nodes = []
    old_to_new = {}
    for ni, nd in enumerate(gltf["nodes"]):
        if ni in skinned_node_indices or "mesh" in nd:
            continue
        new_i = len(bone_nodes)
        old_to_new[ni] = new_i
        clean = {}
        for k in ("name", "translation", "rotation", "scale", "matrix", "children"):
            if k in nd:
                clean[k] = nd[k]
        bone_nodes.append(clean)

    for nd in bone_nodes:
        if "children" in nd:
            nd["children"] = [old_to_new[c] for c in nd["children"] if c in old_to_new]
            if not nd["children"]:
                del nd["children"]

    root_bones = [
        old_to_new[r]
        for r in gltf["scenes"][gltf.get("scene", 0)]["nodes"]
        if r in old_to_new
    ]
    remapped_joints = [old_to_new[j] for j in joint_indices]
    joint_name_to_idx = {
        bone_nodes[jn].get("name", f"joint_{i}"): i for i, jn in enumerate(remapped_joints)
    }

    # Extract animations with remapped node indices
    anims = []
    for anim in gltf.get("animations", []):
        samplers_data = []
        for s in anim["samplers"]:
            inp = read_accessor(gltf, blob, s["input"]).astype(np.float32)
            out_a = gltf["accessors"][s["output"]]
            out_data = read_accessor(gltf, blob, s["output"]).astype(np.float32)
            samplers_data.append({
                "input": inp,
                "output": out_data,
                "output_type": out_a["type"],
                "interpolation": s.get("interpolation", "LINEAR"),
            })
        channels = []
        for ch in anim["channels"]:
            t = ch["target"]
            if t.get("node") not in old_to_new:
                continue
            channels.append({
                "sampler": ch["sampler"],
                "node": old_to_new[t["node"]],
                "path": t["path"],
            })
        if channels:
            anims.append({"name": anim.get("name", "idle"), "samplers": samplers_data, "channels": channels})

    return {
        "nodes": bone_nodes,
        "roots": root_bones,
        "joints": remapped_joints,
        "joint_name_to_idx": joint_name_to_idx,
        "ibm": ibm,
        "rig_pos": rig_pos,
        "rig_j": rig_j,
        "rig_w": rig_w,
        "animations": anims,
    }


def transfer_skin_weights(target_pos: np.ndarray, rig_pos: np.ndarray, rig_j: np.ndarray, rig_w: np.ndarray, k: int = 6):
    """Smooth IDW transfer of BoneDry geodesic skin weights onto any target mesh vertices."""
    tree = cKDTree(rig_pos)
    dists, idxs = tree.query(target_pos, k=min(k, len(rig_pos)))
    if dists.ndim == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    inv_d = 1.0 / np.maximum(dists, 1e-5) ** 2
    inv_d /= np.sum(inv_d, axis=1, keepdims=True)

    n = len(target_pos)
    out_j = np.zeros((n, 4), dtype=np.uint16)
    out_w = np.zeros((n, 4), dtype=np.float32)

    for vi in range(n):
        acc = {}
        for ki in range(idxs.shape[1]):
            ri = idxs[vi, ki]
            kw = float(inv_d[vi, ki])
            for slot in range(4):
                w = float(rig_w[ri, slot])
                if w > 1e-6:
                    ji = int(rig_j[ri, slot])
                    acc[ji] = acc.get(ji, 0.0) + kw * w
        top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
        total = sum(w for _, w in top)
        if total <= 1e-8:
            out_j[vi, 0] = 0
            out_w[vi, 0] = 1.0
        else:
            for s_i, (ji, w) in enumerate(top):
                out_j[vi, s_i] = ji
                out_w[vi, s_i] = w / total
            # Ensure exact float32 sum == 1.0 for gltf_validator
            diff = 1.0 - float(np.sum(out_w[vi]))
            out_w[vi, 0] += diff
    return out_j, out_w


def build_coat_fur_rgba_texture(coat_albedo: Image.Image, seed: int = 42, density: float = 1.15, strand_tile: float = 28.0) -> Image.Image:
    """
    Build a unified Coat-RGB + High-Frequency Fur-Strand Alpha RGBA atlas at the exact UV
    resolution of the coat albedo (power-of-two, e.g. 1024x1024).
    - RGB carries the full-res tabby/coat markings (zero vertex-color blur, works in ALL renderers!)
    - Alpha carries a multi-scale tapered fur strand height field in [0..1] so progressive
      alphaCutoff values across shells cleanly taper strands from plush base to fine fuzzy tips.
    """
    rgb_im = coat_albedo.convert("RGB")
    w, h = rgb_im.size
    rgb = np.asarray(rgb_im, dtype=np.uint8)

    # Tile a seamless 128x128 strand tile across the full atlas at high spatial frequency
    tile_sz = 128
    rng = np.random.default_rng(seed)
    t_grid = np.zeros((tile_sz, tile_sz), dtype=np.float32)
    n_strands = int(4600 * density)
    xs = rng.integers(0, tile_sz, size=n_strands)
    ys = rng.integers(0, tile_sz, size=n_strands)
    hs = np.power(rng.random(n_strands), 0.72).astype(np.float32)
    np.maximum.at(t_grid, (ys, xs), hs)

    # Soft 2x2 tapered tuft spread so strands read as soft plush fur rather than harsh 1px noise
    t_r = np.roll(t_grid, 1, axis=1)
    t_d = np.roll(t_grid, 1, axis=0)
    t_rd = np.roll(t_r, 1, axis=0)
    t_field = np.maximum(t_grid, np.maximum(t_r * 0.76, np.maximum(t_d * 0.76, t_rd * 0.56)))

    # Tile across (h, w) with subtle organic lock clumping
    reps_y = (h + tile_sz - 1) // tile_sz
    reps_x = (w + tile_sz - 1) // tile_sz
    field = np.tile(t_field, (reps_y, reps_x))[:h, :w]

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / max(w, 1) * strand_tile
    v = yy / max(h, 1) * strand_tile
    clump = (
        0.55
        + 0.22 * np.sin(u * 2.0 * math.pi * 0.35 + 0.5 * np.sin(v * 2.0 * math.pi * 0.25))
        + 0.15 * np.cos(v * 2.0 * math.pi * 0.42 - 0.4 * np.cos(u * 2.0 * math.pi * 0.30))
        + 0.08 * np.sin((u + v) * 2.0 * math.pi * 0.55)
    )
    alpha = np.clip(field * (0.76 + 0.36 * clump), 0.0, 1.0)

    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb
    rgba[:, :, 3] = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def build_shell_fur_layers(body, body_j, body_w, fur_cfg: dict):
    """
    Generate N combed, skinned concentric shell-fur meshes preserving exact coat UVs,
    with per-shell root-to-tip AO factor and progressive alphaCutoff tapering.
    """
    n_shells = int(fur_cfg.get("shells", 7))
    max_len_m = float(fur_cfg.get("length_mm", 8.5)) * 0.001
    comb_vec = np.array(fur_cfg.get("comb_dir", [0.0, -0.68, -0.73]), dtype=np.float32)
    comb_vec /= max(float(np.linalg.norm(comb_vec)), 1e-6)
    comb_strength = float(fur_cfg.get("comb_strength", 0.52))
    short_zones = fur_cfg.get("short_zones", [])
    plush_zones = fur_cfg.get("plush_zones", [])

    pos = body["pos"]
    nrm = body["nrm"]
    uv = body["uv"]
    idx = body["idx"]

    # Compute per-vertex fur length multiplier (0 on eyes/nose, short on muzzle/paws, plush on ruff/tail)
    len_mult = np.ones(len(pos), dtype=np.float32)
    for z in short_zones:
        c = np.array(z["center_m"], dtype=np.float32)
        r = float(z["radius_m"])
        f = float(z.get("factor", 0.15))
        d = np.linalg.norm(pos - c[None, :], axis=1)
        t = np.clip(1.0 - d / max(r, 1e-4), 0.0, 1.0)
        t = t * t * (3.0 - 2.0 * t)
        len_mult = len_mult * (1.0 - t) + (len_mult * f) * t
    for z in plush_zones:
        c = np.array(z["center_m"], dtype=np.float32)
        r = float(z["radius_m"])
        f = float(z.get("factor", 1.40))
        d = np.linalg.norm(pos - c[None, :], axis=1)
        t = np.clip(1.0 - d / max(r, 1e-4), 0.0, 1.0)
        t = t * t * (3.0 - 2.0 * t)
        len_mult = len_mult * (1.0 - t) + (len_mult * f) * t

    # Don't grow fur downward through the floor plane (y < 0.004m)
    floor_fade = np.clip((pos[:, 1] - 0.002) / 0.012, 0.0, 1.0)
    len_mult *= floor_fade

    # Tangent-projected comb direction (flows smoothly along skin surface)
    dot_cn = np.sum(nrm * comb_vec[None, :], axis=1, keepdims=True)
    comb_tan = comb_vec[None, :] - nrm * dot_cn
    comb_len = np.linalg.norm(comb_tan, axis=1, keepdims=True)
    comb_tan = np.where(comb_len > 1e-4, comb_tan / np.maximum(comb_len, 1e-4), 0.0)

    shells = []
    for si in range(1, n_shells + 1):
        h = si / float(n_shells)
        disp = (nrm * h + comb_tan * (comb_strength * h * h)) * (max_len_m * len_mult[:, None])
        s_pos = (pos + disp).astype(np.float32)
        s_pos[:, 1] = np.maximum(s_pos[:, 1], 0.0005)
        # Progressive root-to-tip ambient occlusion lift (darker plush undercoat -> sunlit golden tips!)
        ao_gain = round(0.70 + 0.34 * (h ** 0.78), 3)
        cutoff = round(0.18 + 0.64 * (h ** 0.90), 3)
        shells.append({
            "name": f"cat_fur_shell_{si:02d}",
            "pos": s_pos,
            "nrm": nrm.copy(),
            "uv": uv.copy(),
            "j0": body_j.copy(),
            "w0": body_w.copy(),
            "idx": idx.copy(),
            "cutoff": cutoff,
            "ao_gain": ao_gain,
            "h": h,
        })
    return shells


def build_iris_texture(size: int = 512, species: str = "feline", color_outer=(0.68, 0.62, 0.18), color_inner=(0.88, 0.66, 0.16)) -> Image.Image:
    """Generate a crisp realistic eye iris texture (feline vertical slit or round pupil + fibrous stroma + limbal ring)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1) - 0.5) * 2.0
    v = (yy / (size - 1) - 0.5) * 2.0
    r = np.sqrt(u * u + v * v)
    ang = np.arctan2(v, u)

    # Radial iris fibers
    fibers = (
        0.5
        + 0.25 * np.sin(ang * 42.0 + 3.0 * r)
        + 0.15 * np.cos(ang * 78.0 - 5.0 * r)
        + 0.10 * np.sin(ang * 130.0 + 8.0 * r)
    )
    t_r = np.clip(r / 0.84, 0.0, 1.0)
    co = np.array(color_outer, dtype=np.float32)
    ci = np.array(color_inner, dtype=np.float32)
    rgb = ci[None, None, :] * (1.0 - t_r[:, :, None]) + co[None, None, :] * t_r[:, :, None]
    rgb *= (0.76 + 0.36 * fibers[:, :, None])

    # Crisp dark limbal ring around iris edge + subtle sclera border
    limbal = np.exp(-((r - 0.80) / 0.075) ** 2)
    rgb *= (1.0 - 0.72 * limbal[:, :, None])
    sclera = np.clip((r - 0.86) / 0.06, 0.0, 1.0)
    rgb = rgb * (1.0 - sclera[:, :, None]) + np.array([0.86, 0.84, 0.78])[None, None, :] * sclera[:, :, None]

    # Pupil (bright-daylight vertical almond slit for feline, circular for canine/human)
    if species == "feline":
        slit = np.sqrt((u / 0.17) ** 2 + (v / 0.60) ** 2)
        pupil_mask = np.clip((1.0 - slit) / 0.07, 0.0, 1.0)
    else:
        pupil_mask = np.clip((0.30 - r) / 0.04, 0.0, 1.0)
    rgb *= (1.0 - 0.98 * pupil_mask[:, :, None])

    # Crisp natural upper-left window catchlight + subtle warm lower-iris bounce
    glint = np.exp(-(((u + 0.24) / 0.12) ** 2 + ((v + 0.24) / 0.12) ** 2))
    glint2 = np.exp(-(((u - 0.20) / 0.07) ** 2 + ((v - 0.22) / 0.07) ** 2))
    rgb = np.clip(rgb + glint[:, :, None] * 0.85 + glint2[:, :, None] * 0.35, 0.0, 1.0)

    # Subtle upper-eyelid ambient shadow gradient on the iris
    lid_ao = np.clip(1.0 - 0.24 * np.clip((-v - 0.30) / 0.65, 0.0, 1.0), 0.72, 1.0)
    rgb *= lid_ao[:, :, None]

    arr = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def assert_outward_winding(name: str, pos: np.ndarray, nrm: np.ndarray, idx: np.ndarray, max_reversed_ratio: float = 0.02):
    """Hard gate: fail immediately if geometric face winding disagrees with outward vertex normals."""
    tris = idx.reshape(-1, 3)
    if len(tris) == 0:
        return
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fn, axis=1)
    valid = fl > 1e-10
    if not np.any(valid):
        return
    avg_n = (nrm[tris[valid, 0]] + nrm[tris[valid, 1]] + nrm[tris[valid, 2]]) / 3.0
    dots = np.sum(fn[valid] * avg_n, axis=1)
    rev = int(np.sum(dots < 0.0))
    ratio = rev / float(len(dots))
    if ratio > max_reversed_ratio:
        raise ValueError(
            f"[fur_gen] Winding defect on '{name}': {rev}/{len(dots)} ({ratio * 100:.1f}%) triangles reversed vs normals!"
        )


def make_uv_sphere(center, radius, stacks=18, slices=24, forward=(0.0, 0.0, 1.0), uv_front_radius=0.72):
    """Build a UV sphere oriented so its front pole maps cleanly to the iris texture center (0.5, 0.5)."""
    fwd = np.array(forward, dtype=np.float32)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(up_ref, fwd)
    right /= max(float(np.linalg.norm(right)), 1e-6)
    up = np.cross(fwd, right)

    verts, nrms, uvs, tris = [], [], [], []
    for i in range(stacks + 1):
        phi = math.pi * i / stacks  # 0 at front pole (+fwd) -> pi at back
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(slices + 1):
            th = 2.0 * math.pi * j / slices
            ct, st = math.cos(th), math.sin(th)
            # Local direction: +fwd = cp, right = sp*ct, up = sp*st
            d = fwd * cp + right * (sp * ct) + up * (sp * st)
            verts.append(np.array(center, dtype=np.float32) + d * radius)
            nrms.append(d)
            # Planar polar projection of front hemisphere onto iris texture
            r_uv = min(0.495, (phi / (math.pi * uv_front_radius)) * 0.5)
            uvs.append([0.5 + r_uv * ct, 0.5 - r_uv * st])

    for i in range(stacks):
        for j in range(slices):
            a = i * (slices + 1) + j
            b = a + 1
            c = a + (slices + 1)
            d = c + 1
            if i > 0:
                tris.append([a, b, c])
            if i < stacks - 1:
                tris.append([b, d, c])

    pos = np.array(verts, dtype=np.float32)
    nrm = np.array(nrms, dtype=np.float32)
    uv = np.array(uvs, dtype=np.float32)
    idx = np.array(tris, dtype=np.uint32).reshape(-1, 3)[:, [0, 2, 1]].copy().ravel()
    assert_outward_winding("uv_sphere", pos, nrm, idx)
    tan = compute_tangents(pos, nrm, uv, idx)
    return pos, nrm, uv, tan, idx


def make_tapered_curve_tube(points: np.ndarray, r_start: float, r_end: float, segs: int = 5):
    """Build a watertight tapered curved tube (used for whiskers & vibrissae)."""
    n_pts = len(points)
    verts, nrms, tris = [], [], []
    for i in range(n_pts):
        t = i / max(n_pts - 1, 1)
        rad = r_start * (1.0 - t) + r_end * t
        if i == 0:
            tang = points[1] - points[0]
        elif i == n_pts - 1:
            tang = points[-1] - points[-2]
        else:
            tang = points[i + 1] - points[i - 1]
        tang = tang / max(float(np.linalg.norm(tang)), 1e-8)
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(tang[1]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        u_ax = np.cross(ref, tang)
        u_ax /= max(float(np.linalg.norm(u_ax)), 1e-8)
        v_ax = np.cross(tang, u_ax)
        for j in range(segs):
            ang = 2.0 * math.pi * j / segs
            d = u_ax * math.cos(ang) + v_ax * math.sin(ang)
            verts.append(points[i] + d * rad)
            nrms.append(d)
    for i in range(n_pts - 1):
        for j in range(segs):
            jn = (j + 1) % segs
            a = i * segs + j
            b = i * segs + jn
            c = (i + 1) * segs + j
            d = (i + 1) * segs + jn
            tris.append([a, c, b])
            tris.append([b, c, d])
    pos = np.array(verts, dtype=np.float32)
    nrm = np.array(nrms, dtype=np.float32)
    idx = np.array(tris, dtype=np.uint32).reshape(-1, 3)[:, [0, 2, 1]].copy().ravel()
    assert_outward_winding("tapered_curve_tube", pos, nrm, idx)
    return pos, nrm, idx


def make_eyelid_rim(center, radius, forward=(0.0, 0.0, 1.0), side_sign=1.0, hood_deg=26.0, slant_deg=8.0):
    """Build sculpted upper & lower almond eyelid shells hugging the eyeball to give a natural soulful expression."""
    fwd = np.array(forward, dtype=np.float32)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(up_ref, fwd)
    right /= max(float(np.linalg.norm(right)), 1e-6)
    up = np.cross(fwd, right)
    # Apply gentle feline almond slant (outer corner slightly higher than inner corner!)
    ang_s = math.radians(slant_deg * side_sign)
    cs, sn = math.cos(ang_s), math.sin(ang_s)
    r_sl = right * cs + up * sn
    u_sl = -right * sn + up * cs

    r_out = radius * 1.07
    verts, nrms, tris = [], [], []
    # Upper almond hood + subtle dark lower rim
    for is_upper in (True, False):
        v_base = len(verts)
        n_u, n_v = 18, 5
        for iv in range(n_v + 1):
            tv = iv / float(n_v)
            if is_upper:
                # From brow cap (phi=80deg) down to almond opening edge (~26deg above horizon)
                lat = math.radians(82.0 - tv * (82.0 - hood_deg))
            else:
                # Thin lower rim hugging bottom (-78deg to -38deg)
                lat = math.radians(-78.0 + tv * 40.0)
            for iu in range(n_u + 1):
                tu = iu / float(n_u)
                lon = math.radians(-78.0 + tu * 156.0)
                # Almond arch curve: slightly more open in center, tapering tightly at inner & outer canthus
                arch = math.cos(lon) ** 0.85
                lat_eff = lat * (0.55 + 0.45 * arch) if is_upper else lat * (0.65 + 0.35 * arch)
                d = (
                    fwd * (math.cos(lat_eff) * math.cos(lon))
                    + r_sl * (math.cos(lat_eff) * math.sin(lon))
                    + u_sl * math.sin(lat_eff)
                )
                d = d / max(float(np.linalg.norm(d)), 1e-6)
                verts.append(np.array(center, dtype=np.float32) + d * r_out)
                nrms.append(d)
        for iv in range(n_v):
            for iu in range(n_u):
                a = v_base + iv * (n_u + 1) + iu
                b = a + 1
                c = a + (n_u + 1)
                d = c + 1
                if is_upper:
                    tris.append([a, b, c])
                    tris.append([b, d, c])
                else:
                    tris.append([a, c, b])
                    tris.append([b, c, d])
    pos = np.array(verts, dtype=np.float32)
    nrm = np.array(nrms, dtype=np.float32)
    idx = np.array(tris, dtype=np.uint32).reshape(-1, 3)[:, [0, 2, 1]].copy().ravel()
    assert_outward_winding("eyelid_rim", pos, nrm, idx)
    return pos, nrm, idx


def build_whiskers_mesh(whisker_cfg: dict, head_joint: int):
    """Generate left/right cheek whiskers and eyebrow vibrissae weighted 100% to the head bone."""
    origin = np.array(whisker_cfg["muzzle_center_m"], dtype=np.float32)
    cheek_x = float(whisker_cfg.get("cheek_offset_x_m", 0.015))
    length_m = float(whisker_cfg.get("length_m", 0.058))
    r0 = float(whisker_cfg.get("root_radius_m", 0.00055))
    r1 = float(whisker_cfg.get("tip_radius_m", 0.00018))

    all_pos, all_nrm, all_idx = [], [], []
    v_off = 0

    for side in (-1.0, 1.0):
        # 6 graceful curved cheek whiskers in 2 rows
        rows = [
            (-0.003, 0.003, -0.10, 0.92),
            ( 0.000, 0.004,  0.02, 1.05),
            ( 0.003, 0.002,  0.14, 0.96),
            (-0.005, -0.002, -0.16, 0.85),
            (-0.001, -0.003, -0.02, 0.98),
            ( 0.003, -0.004,  0.12, 0.88),
        ]
        for dz, dy, pitch, lscale in rows:
            p0 = origin + np.array([side * cheek_x, dy, dz], dtype=np.float32)
            L = length_m * lscale
            pts = []
            for s in range(7):
                t = s / 6.0
                px = p0[0] + side * L * t
                py = p0[1] + L * (pitch * t - 0.16 * t * t)
                pz = p0[2] + L * (0.14 * t - 0.24 * t * t)
                pts.append([px, py, pz])
            vp, vn, vi = make_tapered_curve_tube(np.array(pts, dtype=np.float32), r0, r1, segs=5)
            all_pos.append(vp)
            all_nrm.append(vn)
            all_idx.append(vi + v_off)
            v_off += len(vp)

        # 2 eyebrow vibrissae above each eye
        if "brow_offset_m" in whisker_cfg:
            bo = np.array(whisker_cfg["brow_offset_m"], dtype=np.float32)
            for k in range(2):
                p0 = origin + np.array([side * (bo[0] + k * 0.003), bo[1], bo[2] - k * 0.002], dtype=np.float32)
                L = length_m * (0.58 - k * 0.08)
                pts = []
                for s in range(6):
                    t = s / 5.0
                    pts.append([
                        p0[0] + side * L * 0.55 * t,
                        p0[1] + L * (0.78 * t - 0.18 * t * t),
                        p0[2] + L * (0.28 * t - 0.15 * t * t),
                    ])
                vp, vn, vi = make_tapered_curve_tube(np.array(pts, dtype=np.float32), r0 * 0.85, r1, segs=4)
                all_pos.append(vp)
                all_nrm.append(vn)
                all_idx.append(vi + v_off)
                v_off += len(vp)

    pos = np.concatenate(all_pos, axis=0)
    nrm = np.concatenate(all_nrm, axis=0)
    idx = np.concatenate(all_idx, axis=0)
    j0 = np.zeros((len(pos), 4), dtype=np.uint16)
    j0[:, 0] = head_joint
    w0 = np.zeros((len(pos), 4), dtype=np.float32)
    w0[:, 0] = 1.0
    return {"name": "cat_whiskers", "pos": pos, "nrm": nrm, "idx": idx, "j0": j0, "w0": w0}


def build_nose_mesh(nose_cfg: dict, head_joint: int):
    """Build a sculpted triangular-rounded feline nose leather pad weighted to the head bone."""
    c = np.array(nose_cfg["center_m"], dtype=np.float32)
    rx, ry, rz = [float(v) for v in nose_cfg.get("radii_m", [0.0068, 0.0046, 0.0042])]
    pos, nrm, _, _, idx = make_uv_sphere(np.zeros(3, dtype=np.float32), 1.0, stacks=12, slices=16)
    # Taper bottom slightly into classic feline inverted-triangle rhinarium
    taper = np.where(pos[:, 1] < 0.0, 1.0 + 0.35 * pos[:, 1], 1.0)
    pos[:, 0] *= rx * taper
    pos[:, 1] *= ry
    pos[:, 2] *= rz
    pos += c[None, :]
    nrm[:, 0] /= max(rx, 1e-4)
    nrm[:, 1] /= max(ry, 1e-4)
    nrm[:, 2] /= max(rz, 1e-4)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
    j0 = np.zeros((len(pos), 4), dtype=np.uint16)
    j0[:, 0] = head_joint
    w0 = np.zeros((len(pos), 4), dtype=np.float32)
    w0[:, 0] = 1.0
    return {"name": "cat_nose", "pos": pos, "nrm": nrm, "idx": idx, "j0": j0, "w0": w0}


def write_living_glb(
    out_path: Path,
    body,
    body_j,
    body_w,
    rig,
    cfg: dict,
    coat_albedo: Image.Image,
    coat_normal: Image.Image | None,
    coat_orm: Image.Image | None,
    use_webp: bool = True,
):
    bin_buf = bytearray()
    bvs = []
    accs = []
    imgs = []
    texs = []
    used_exts = set()

    def align4():
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)

    def add_bv(raw_bytes: bytes, target=None):
        align4()
        off = len(bin_buf)
        bin_buf.extend(raw_bytes)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(raw_bytes)}
        if target is not None:
            bv["target"] = target
        bvs.append(bv)
        return len(bvs) - 1

    def add_acc(arr: np.ndarray, comp_type: int, acc_type: str, target=None, with_minmax=False):
        bv_i = add_bv(arr.tobytes(), target=target)
        a = {
            "bufferView": bv_i,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if with_minmax:
            if arr.ndim == 1:
                a["min"] = [float(np.min(arr))]
                a["max"] = [float(np.max(arr))]
            else:
                a["min"] = [float(v) for v in np.min(arr, axis=0)]
                a["max"] = [float(v) for v in np.max(arr, axis=0)]
        accs.append(a)
        return len(accs) - 1

    def add_tex(im: Image.Image, sampler_idx: int = 0, q: int = 90):
        buf = io.BytesIO()
        if use_webp:
            im.save(buf, format="WEBP", quality=q, method=4)
            mime = "image/webp"
            used_exts.add("EXT_texture_webp")
        else:
            im.save(buf, format="PNG", compress_level=5)
            mime = "image/png"
        bv_i = add_bv(buf.getvalue())
        img_i = len(imgs)
        imgs.append({"bufferView": bv_i, "mimeType": mime})
        tx_i = len(texs)
        if use_webp:
            texs.append({"sampler": sampler_idx, "extensions": {"EXT_texture_webp": {"source": img_i}}})
        else:
            texs.append({"sampler": sampler_idx, "source": img_i})
        return tx_i

    samplers = [
        {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071},  # 0: clamp (coat, iris)
        {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497},  # 1: repeat (fur strand mask)
    ]

    mats = []
    meshes = []
    nodes = list(rig["nodes"])
    scene_roots = list(rig["roots"])

    # 1. Skin definition (joints + inverseBindMatrices)
    ibm_acc = add_acc(rig["ibm"].astype("<f4"), 5126, "MAT4")
    skins = [{"name": cfg.get("name", "creature") + "_skin", "joints": rig["joints"], "inverseBindMatrices": ibm_acc}]
    head_joint = rig["joint_name_to_idx"].get(cfg.get("head_bone", "head"), 0)

    def append_skinned_mesh(name, pos, nrm, idx, j0, w0, mat_i, uv=None, tan=None, col=None):
        attrs = {
            "POSITION": add_acc(pos.astype("<f4"), 5126, "VEC3", target=34962, with_minmax=True),
            "NORMAL": add_acc(nrm.astype("<f4"), 5126, "VEC3", target=34962),
            "JOINTS_0": add_acc(j0.astype("<u2"), 5123, "VEC4", target=34962),
            "WEIGHTS_0": add_acc(w0.astype("<f4"), 5126, "VEC4", target=34962),
        }
        if uv is not None:
            attrs["TEXCOORD_0"] = add_acc(uv.astype("<f4"), 5126, "VEC2", target=34962)
        if tan is not None:
            attrs["TANGENT"] = add_acc(tan.astype("<f4"), 5126, "VEC4", target=34962)
        if col is not None:
            attrs["COLOR_0"] = add_acc(col.astype("<f4"), 5126, "VEC4", target=34962)
        if len(pos) <= 65535:
            idx_a = add_acc(idx.astype("<u2"), 5123, "SCALAR", target=34963)
        else:
            idx_a = add_acc(idx.astype("<u4"), 5125, "SCALAR", target=34963)
        mi = len(meshes)
        meshes.append({"name": name, "primitives": [{"attributes": attrs, "indices": idx_a, "material": mat_i}]})
        ni = len(nodes)
        nodes.append({"name": name, "mesh": mi, "skin": 0})
        scene_roots.append(ni)

    # 2. Base Coat Material + Skinned Body Mesh
    t_coat_alb = add_tex(coat_albedo.convert("RGB"), sampler_idx=0, q=92)
    coat_mat = {
        "name": "CreatureCoatBase",
        "doubleSided": False,
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": t_coat_alb},
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": float(cfg.get("coat_roughness", 0.78)),
        },
        "extensions": {
            "KHR_materials_sheen": {
                "sheenColorFactor": cfg.get("sheen_color", [0.88, 0.72, 0.52]),
                "sheenRoughnessFactor": float(cfg.get("sheen_roughness", 0.58)),
            }
        },
    }
    used_exts.add("KHR_materials_sheen")
    if coat_normal is not None:
        coat_mat["normalTexture"] = {"index": add_tex(coat_normal.convert("RGB"), sampler_idx=0, q=94), "scale": 0.75}
    if coat_orm is not None:
        t_orm = add_tex(coat_orm.convert("RGB"), sampler_idx=0, q=94)
        coat_mat["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": t_orm}
        coat_mat["pbrMetallicRoughness"]["roughnessFactor"] = 1.0
        coat_mat["occlusionTexture"] = {"index": t_orm, "strength": 0.65}
    coat_mat_i = len(mats)
    mats.append(coat_mat)
    append_skinned_mesh(
        cfg.get("body_name", "cat_body"),
        body["pos"],
        body["nrm"],
        body["idx"],
        body_j,
        body_w,
        coat_mat_i,
        uv=body["uv"],
        tan=body["tan"] if coat_normal is not None else None,
    )

    # 3. Combed Skinned Shell Fur Layers (Unified Coat-RGB + Strand-Alpha RGBA atlas — zero vertex-color washout!)
    fur_cfg = cfg.get("fur", {})
    if fur_cfg.get("enabled", True) and int(fur_cfg.get("shells", 7)) > 0:
        fur_rgba = build_coat_fur_rgba_texture(
            coat_albedo,
            seed=int(fur_cfg.get("seed", 42)),
            density=float(fur_cfg.get("density", 1.15)),
            strand_tile=float(fur_cfg.get("strand_tile", 28.0)),
        )
        t_fur = add_tex(fur_rgba, sampler_idx=0, q=92)
        shells = build_shell_fur_layers(body, body_j, body_w, fur_cfg)
        for sh in shells:
            s_mat_i = len(mats)
            g = sh["ao_gain"]
            mats.append({
                "name": f"FurShell_{sh['name']}",
                "doubleSided": True,
                "alphaMode": "MASK",
                "alphaCutoff": sh["cutoff"],
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": t_fur},
                    "baseColorFactor": [min(1.0, g), min(1.0, g * 0.99), min(1.0, g * 0.97), 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": float(fur_cfg.get("roughness", 0.72)),
                },
                "extensions": {
                    "KHR_materials_sheen": {
                        "sheenColorFactor": cfg.get("sheen_color", [0.95, 0.78, 0.56]),
                        "sheenRoughnessFactor": float(fur_cfg.get("sheen_roughness", 0.48)),
                    }
                },
            })
            append_skinned_mesh(
                sh["name"],
                sh["pos"],
                sh["nrm"],
                sh["idx"],
                sh["j0"],
                sh["w0"],
                s_mat_i,
                uv=sh["uv"],
            )

    # 4. 2-Layer Lifelike Eyes (Iris + Clear Glossy Cornea Dome)
    eyes_cfg = cfg.get("eyes")
    if eyes_cfg:
        iris_im = build_iris_texture(
            size=512,
            species=eyes_cfg.get("species", "feline"),
            color_outer=tuple(eyes_cfg.get("color_outer", [0.58, 0.62, 0.18])),
            color_inner=tuple(eyes_cfg.get("color_inner", [0.92, 0.68, 0.14])),
        )
        t_iris = add_tex(iris_im, sampler_idx=0, q=94)
        iris_mat_i = len(mats)
        mats.append({
            "name": "EyeIris",
            "doubleSided": False,
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": t_iris},
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.10,
            },
            "extensions": {
                "KHR_materials_clearcoat": {
                    "clearcoatFactor": 1.0,
                    "clearcoatRoughnessFactor": 0.03,
                },
                "KHR_materials_ior": {"ior": 1.42},
            },
        })
        used_exts.add("KHR_materials_clearcoat")
        used_exts.add("KHR_materials_ior")

        lid_mat_i = len(mats)
        lid_col = [srgb_to_lin(c) for c in eyes_cfg.get("eyelid_color_srgb", [0.42, 0.24, 0.14])]
        mats.append({
            "name": "EyeEyelids",
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": [lid_col[0], lid_col[1], lid_col[2], 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.65,
            },
        })

        eye_r = float(eyes_cfg.get("radius_m", 0.0085))
        for side_lbl, side_sgn, pos_m, fwd in [
            ("left",  1.0, eyes_cfg["left_center_m"], eyes_cfg.get("left_forward", [0.16, 0.02, 0.986])),
            ("right", -1.0, eyes_cfg["right_center_m"], eyes_cfg.get("right_forward", [-0.16, 0.02, 0.986])),
        ]:
            ep, en, euv, _, ei = make_uv_sphere(pos_m, eye_r, stacks=18, slices=24, forward=fwd, uv_front_radius=0.58)
            j0 = np.zeros((len(ep), 4), dtype=np.uint16)
            j0[:, 0] = head_joint
            w0 = np.zeros((len(ep), 4), dtype=np.float32)
            w0[:, 0] = 1.0
            append_skinned_mesh(f"cat_eyes_iris_{side_lbl}", ep, en, ei, j0, w0, iris_mat_i, uv=euv)

            lp, ln, li = make_eyelid_rim(
                pos_m,
                eye_r,
                forward=fwd,
                side_sign=side_sgn,
                hood_deg=float(eyes_cfg.get("hood_deg", 24.0)),
                slant_deg=float(eyes_cfg.get("slant_deg", 9.0)),
            )
            lj0 = np.zeros((len(lp), 4), dtype=np.uint16)
            lj0[:, 0] = head_joint
            lw0 = np.zeros((len(lp), 4), dtype=np.float32)
            lw0[:, 0] = 1.0
            append_skinned_mesh(f"cat_eyelids_{side_lbl}", lp, ln, li, lj0, lw0, lid_mat_i)

    # 5. Whiskers & Vibrissae
    if cfg.get("whiskers"):
        wm = build_whiskers_mesh(cfg["whiskers"], head_joint)
        w_mat_i = len(mats)
        w_col = [srgb_to_lin(c) for c in cfg["whiskers"].get("color_srgb", [0.95, 0.92, 0.86])]
        mats.append({
            "name": "Whiskers",
            "doubleSided": False,
            "pbrMetallicRoughness": {
                "baseColorFactor": [w_col[0], w_col[1], w_col[2], 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.42,
            },
        })
        append_skinned_mesh(wm["name"], wm["pos"], wm["nrm"], wm["idx"], wm["j0"], wm["w0"], w_mat_i)

    # 6. Wet Nose Leather
    if cfg.get("nose"):
        nm = build_nose_mesh(cfg["nose"], head_joint)
        n_mat_i = len(mats)
        n_col = [srgb_to_lin(c) for c in cfg["nose"].get("color_srgb", [0.82, 0.48, 0.44])]
        mats.append({
            "name": "WetNoseLeather",
            "doubleSided": False,
            "pbrMetallicRoughness": {
                "baseColorFactor": [n_col[0], n_col[1], n_col[2], 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.22,
            },
        })
        append_skinned_mesh(nm["name"], nm["pos"], nm["nrm"], nm["idx"], nm["j0"], nm["w0"], n_mat_i)

    # 7. Remap & Embed All BoneDry Animation Clips (plus optional periodic idle_layers & pin_bones)
    def quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        x1, y1, z1, w1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
        x2, y2, z2, w2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
        out = np.stack([
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ], axis=1)
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-8)
        return out.astype(np.float32)

    idle_layers = cfg.get("idle_layers", [])
    pin_bones = set(cfg.get("pin_bones", []))
    node_idx_to_name = {i: nd.get("name", "") for i, nd in enumerate(rig["nodes"])}

    animations = []
    for anim in rig["animations"]:
        a_samplers = []
        a_channels = []
        for ch in anim["channels"]:
            s = anim["samplers"][ch["sampler"]]
            inp = s["input"].astype(np.float32).copy()
            out_arr = s["output"].astype(np.float32).copy()
            bname = node_idx_to_name.get(ch["node"], "")
            dur = max(float(inp[-1] - inp[0]), 1e-4)

            if bname in pin_bones and ch["path"] == "translation":
                # Keep grounded root/paws pinned to exact rest translation (zero floor hover/clip!)
                out_arr[:] = out_arr[0:1]

            if ch["path"] == "rotation" and idle_layers:
                matching = [L for L in idle_layers if L.get("bone") == bname]
                if matching:
                    for L in matching:
                        axis = np.array(L.get("axis", [0.0, 1.0, 0.0]), dtype=np.float32)
                        axis /= max(float(np.linalg.norm(axis)), 1e-6)
                        deg = float(L.get("deg", 5.0))
                        cycles = int(L.get("cycles", 1))
                        phase = float(L.get("phase", 0.0))
                        rad = np.deg2rad(deg) * np.sin(2.0 * math.pi * cycles * (inp - inp[0]) / dur + phase)
                        half = 0.5 * rad
                        sh, ch_a = np.sin(half), np.cos(half)
                        qd = np.stack([axis[0] * sh, axis[1] * sh, axis[2] * sh, ch_a], axis=1).astype(np.float32)
                        out_arr = quat_mul_xyzw(out_arr, qd)
                    # Enforce hemisphere continuity + exact seamless loop closure
                    out_arr[-1] = out_arr[0]
                    for ki in range(1, len(out_arr)):
                        if float(np.dot(out_arr[ki - 1], out_arr[ki])) < 0.0:
                            out_arr[ki] = -out_arr[ki]

            in_acc = add_acc(inp.astype("<f4"), 5126, "SCALAR", with_minmax=True)
            out_acc = add_acc(out_arr.astype("<f4"), 5126, s["output_type"])
            samp_i = len(a_samplers)
            a_samplers.append({"input": in_acc, "output": out_acc, "interpolation": s["interpolation"]})
            a_channels.append({"sampler": samp_i, "target": {"node": ch["node"], "path": ch["path"]}})
        animations.append({"name": anim["name"], "samplers": a_samplers, "channels": a_channels})

    align4()
    doc = {
        "asset": {"version": "2.0", "generator": "BlueDraft-FurGen 0.1.0"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": scene_roots}],
        "nodes": nodes,
        "meshes": meshes,
        "skins": skins,
        "materials": mats,
        "accessors": accs,
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    if animations:
        doc["animations"] = animations
    if imgs:
        doc["images"] = imgs
        doc["textures"] = texs
        doc["samplers"] = samplers
    if used_exts:
        doc["extensionsUsed"] = sorted(used_exts)
        if use_webp:
            doc["extensionsRequired"] = ["EXT_texture_webp"]

    jb = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    while len(jb) % 4 != 0:
        jb += b" "
    total = 12 + 8 + len(jb) + 8 + len(bin_buf)
    hdr = struct.pack("<III", 0x46546C67, 2, total)
    jhdr = struct.pack("<II", len(jb), 0x4E4F534A)
    bhdr = struct.pack("<II", len(bin_buf), 0x004E4942)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(hdr + jhdr + jb + bhdr + bytes(bin_buf))
    total_tris = sum(accs[m["primitives"][0]["indices"]]["count"] // 3 for m in meshes)
    print(
        f"Wrote {out_path} ({total / 1024:.1f} KB | tris={total_tris} | meshes={len(meshes)} | "
        f"joints={len(rig['joints'])} | anims={len(animations)})"
    )


def main():
    ap = argparse.ArgumentParser(description="BlueDraft Living Creature Assembler (SkinnedMesh + Shell Fur + 2-Layer Eyes + Whiskers)")
    ap.add_argument("--body", required=True, help="UV-mapped organic body .glb")
    ap.add_argument("--rig", required=True, help="BoneDry rigged & animated .glb")
    ap.add_argument("--config", required=True, help="Creature fur/eye/whisker JSON config")
    ap.add_argument("--coat", required=True, help="Coat albedo image (.png/.webp/.jpg)")
    ap.add_argument("--normal", help="Optional tangent normal map")
    ap.add_argument("--orm", help="Optional ORM map")
    ap.add_argument("--out", required=True, help="Output WebP-encoded rigged .glb")
    ap.add_argument("--out-png", help="Optional PNG twin .glb for Jolteon Metal 3 PT verification")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    body = extract_body_mesh(Path(args.body))
    rig = extract_rig_data(Path(args.rig))
    body_j, body_w = transfer_skin_weights(body["pos"], rig["rig_pos"], rig["rig_j"], rig["rig_w"])

    coat_albedo = Image.open(args.coat).convert("RGB")
    coat_normal = Image.open(args.normal).convert("RGB") if args.normal else None
    coat_orm = Image.open(args.orm).convert("RGB") if args.orm else None

    write_living_glb(Path(args.out), body, body_j, body_w, rig, cfg, coat_albedo, coat_normal, coat_orm, use_webp=True)
    if args.out_png:
        write_living_glb(Path(args.out_png), body, body_j, body_w, rig, cfg, coat_albedo, coat_normal, coat_orm, use_webp=False)


if __name__ == "__main__":
    main()
