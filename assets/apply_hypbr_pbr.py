#!/usr/bin/env python3
"""
Apply physically calibrated seamless hypbr PBR materials (albedo + OpenGL normal + glTF ORM)
with exact real-world meter directional box-UV projection + MikkTSpace tangents onto a Sculta
uncompressed GLB, hoisting all meshes into clean flat top-level nodes compatible with
BlueDraft Registry (`decodeAsset`, `rectangularTop`, room `solids`) and Khronos glTF 2.0!

Usage:
  python3 apply_hypbr_pbr.py --in raw.glb --config materials.json --out out.glb [--out-png out_png.glb]
"""
import argparse
import io
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance


def read_glb(path: Path):
    raw = path.read_bytes()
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
    dt = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
    nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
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


def directional_box_uv(pos, nrm, idx, tile_u=1.0, tile_v=1.0, grain_axis="x", uv_rot_deg=0.0):
    """Per-triangle face-normal box projection in world meters with controlled wood-grain axis.
    Preserves exact vertex welding and triangle topology!"""
    tris = idx.reshape(-1, 3)
    # Split per-triangle vertices so sharp corners get distortion-free planar UVs
    # while keeping flat coplanar faces crisp (vertex positions stay exact for watertightness).
    p_flat = pos[tris.ravel()].astype(np.float32)
    n_flat = nrm[tris.ravel()].astype(np.float32)
    t_idx = np.arange(len(p_flat), dtype=np.uint32)

    v0, v1, v2 = p_flat[0::3], p_flat[1::3], p_flat[2::3]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_abs = np.abs(fn)
    dom = np.argmax(fn_abs, axis=1)  # 0=X, 1=Y, 2=Z
    dom_v = np.repeat(dom, 3)

    x, y, z = p_flat[:, 0], p_flat[:, 1], p_flat[:, 2]
    u = np.empty_like(x)
    v = np.empty_like(x)

    if grain_axis == "y":
        # Vertical grain (legs, vertical stiles): u runs along Y!
        m0 = dom_v == 0  # YZ face
        u[m0] = y[m0]; v[m0] = z[m0]
        m1 = dom_v == 1  # XZ end grain
        u[m1] = x[m1]; v[m1] = z[m1]
        m2 = dom_v == 2  # XY face
        u[m2] = y[m2]; v[m2] = x[m2]
    elif grain_axis == "z":
        # Grain runs along Z (end rails, west wall)
        m0 = dom_v == 0  # YZ face -> u=Z, v=Y
        u[m0] = z[m0]; v[m0] = y[m0]
        m1 = dom_v == 1  # XZ face -> u=Z, v=X
        u[m1] = z[m1]; v[m1] = x[m1]
        m2 = dom_v == 2  # XY face -> u=X, v=Y
        u[m2] = x[m2]; v[m2] = y[m2]
    else:
        # Default "x": horizontal grain along X (tabletop, floor planks, shelf, backsplash, north wall)
        m0 = dom_v == 0  # YZ face -> u=Z, v=Y
        u[m0] = z[m0]; v[m0] = y[m0]
        m1 = dom_v == 1  # XZ face -> u=X, v=Z
        u[m1] = x[m1]; v[m1] = z[m1]
        m2 = dom_v == 2  # XY face -> u=X, v=Y
        u[m2] = x[m2]; v[m2] = y[m2]

    if abs(uv_rot_deg) > 1e-4:
        rad = math.radians(uv_rot_deg)
        c, s = math.cos(rad), math.sin(rad)
        u, v = u * c - v * s, u * s + v * c

    u = u / max(float(tile_u), 1e-4)
    v = v / max(float(tile_v), 1e-4)
    uv = np.stack([u, v], axis=1).astype(np.float32)

    # Weld identical (pos, nrm, uv) tuples to keep mesh compact and glTF-clean
    q = np.concatenate([
        np.round(p_flat * 1e5).astype(np.int64),
        np.round(n_flat * 1e4).astype(np.int64),
        np.round(uv * 1e4).astype(np.int64),
    ], axis=1)
    _, uniq_i, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    # Preserve deterministic order
    order = np.argsort(uniq_i)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    sel = uniq_i[order]
    return p_flat[sel], n_flat[sel], uv[sel], remap[inv].astype(np.uint32)


def compute_tangents(pos, nrm, uv, idx):
    tris = idx.reshape(-1, 3)
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    u0, u1, u2 = uv[tris[:, 0]], uv[tris[:, 1]], uv[tris[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    du1 = u1[:, 0] - u0[:, 0]; dv1 = u1[:, 1] - u0[:, 1]
    du2 = u2[:, 0] - u0[:, 0]; dv2 = u2[:, 1] - u0[:, 1]
    det = du1 * dv2 - du2 * dv1
    inv = np.where(np.abs(det) > 1e-12, 1.0 / np.where(np.abs(det) > 1e-12, det, 1.0), 0.0)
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


def load_hypbr_textures(plate_dir: Path, tint_srgb=None, saturation=1.0, brightness=1.0, contrast=1.0, rough_scale=1.0, rough_bias=0.0, metal_override=None, max_dim=512):
    """Load seamless hypbr albedo_delit, normal, orm and apply calibrated sRGB/PBR adjustments."""
    alb_im = Image.open(plate_dir / "albedo_delit.webp").convert("RGB")
    nrm_im = Image.open(plate_dir / "normal.webp").convert("RGB")
    orm_im = Image.open(plate_dir / "orm.webp").convert("RGB")
    if max(alb_im.size) > max_dim:
        alb_im = alb_im.resize((max_dim, max_dim), Image.Resampling.LANCZOS)
        nrm_im = nrm_im.resize((max_dim, max_dim), Image.Resampling.LANCZOS)
        orm_im = orm_im.resize((max_dim, max_dim), Image.Resampling.LANCZOS)

    if abs(contrast - 1.0) > 1e-3:
        alb_im = ImageEnhance.Contrast(alb_im).enhance(contrast)
    if abs(saturation - 1.0) > 1e-3:
        alb_im = ImageEnhance.Color(alb_im).enhance(saturation)
    if abs(brightness - 1.0) > 1e-3:
        alb_im = ImageEnhance.Brightness(alb_im).enhance(brightness)
    if tint_srgb is not None:
        arr = np.asarray(alb_im, dtype=np.float32) / 255.0
        tint = np.array(tint_srgb, dtype=np.float32)[None, None, :]
        arr = np.clip(arr * tint, 0.0, 1.0)
        alb_im = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), "RGB")

    oarr = np.asarray(orm_im, dtype=np.float32) / 255.0
    # G = roughness, B = metallic
    oarr[:, :, 1] = np.clip(oarr[:, :, 1] * float(rough_scale) + float(rough_bias), 0.04, 0.98)
    if metal_override is not None:
        oarr[:, :, 2] = float(metal_override)
    orm_im = Image.fromarray((oarr * 255.0 + 0.5).astype(np.uint8), "RGB")
    return alb_im, nrm_im, orm_im


def srgb_to_lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def encode_img(im: Image.Image, fmt: str, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    if fmt == "webp":
        im.save(buf, format="WEBP", quality=quality, method=4)
    else:
        im.save(buf, format="PNG", compress_level=6)
    return buf.getvalue()


def write_glb(out_path: Path, parts, materials_cfg, plates_root: Path, use_webp: bool, flora_nodes=None):
    bin_buf = bytearray()
    bvs = []
    accs = []
    imgs = []
    texs = []
    mats = []
    samplers = [
        {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497},  # 0: repeat
        {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071},  # 1: clamp (sprite atlas)
    ]

    def add_bv(data: bytes, target=None):
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        bv = {"buffer": 0, "byteOffset": len(bin_buf), "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        bin_buf.extend(data)
        bvs.append(bv)
        return len(bvs) - 1

    def add_acc(arr: np.ndarray, ctype: int, atype: str, target=None, with_minmax=False):
        bv = add_bv(np.ascontiguousarray(arr).tobytes(), target=target)
        a = {"bufferView": bv, "componentType": ctype, "count": len(arr), "type": atype}
        if with_minmax and len(arr) > 0:
            a["min"] = [float(x) for x in arr.min(axis=0)]
            a["max"] = [float(x) for x in arr.max(axis=0)]
        accs.append(a)
        return len(accs) - 1

    mime = "image/webp" if use_webp else "image/png"
    fmt = "webp" if use_webp else "png"

    def add_tex(im: Image.Image, q: int = 92, sampler_idx: int = 0):
        bv = add_bv(encode_img(im, fmt, quality=q))
        img_i = len(imgs)
        imgs.append({"bufferView": bv, "mimeType": mime})
        tex_i = len(texs)
        if use_webp:
            texs.append({"sampler": sampler_idx, "extensions": {"EXT_texture_webp": {"source": img_i}}})
        else:
            texs.append({"sampler": sampler_idx, "source": img_i})
        return tex_i

    # Build glTF materials (deduplicated by mat_key)
    mat_idx_map = {}
    plate_tex_cache = {}
    used_exts = set()
    if use_webp:
        used_exts.add("EXT_texture_webp")

    for mkey, mspec in materials_cfg.items():
        mat_idx_map[mkey] = len(mats)
        pbr = {}
        mat_obj = {"name": mkey, "doubleSided": bool(mspec.get("doubleSided", False))}
        if "plate" in mspec:
            pkey = json.dumps({
                "plate": mspec["plate"],
                "tint": mspec.get("tint"),
                "sat": mspec.get("saturation", 1.0),
                "bri": mspec.get("brightness", 1.0),
                "con": mspec.get("contrast", 1.0),
                "rs": mspec.get("rough_scale", 1.0),
                "rb": mspec.get("rough_bias", 0.0),
                "mo": mspec.get("metal_override"),
            }, sort_keys=True)
            if pkey not in plate_tex_cache:
                pdir = plates_root / mspec["plate"]
                alb, nrm, orm = load_hypbr_textures(
                    pdir,
                    tint_srgb=mspec.get("tint"),
                    saturation=mspec.get("saturation", 1.0),
                    brightness=mspec.get("brightness", 1.0),
                    contrast=mspec.get("contrast", 1.0),
                    rough_scale=mspec.get("rough_scale", 1.0),
                    rough_bias=mspec.get("rough_bias", 0.0),
                    metal_override=mspec.get("metal_override"),
                    max_dim=int(mspec.get("max_dim", 512)),
                )
                t_alb = add_tex(alb, q=92)
                t_nrm = add_tex(nrm, q=96)
                t_orm = add_tex(orm, q=96)
                plate_tex_cache[pkey] = (t_alb, t_nrm, t_orm)
            t_alb, t_nrm, t_orm = plate_tex_cache[pkey]
            pbr["baseColorTexture"] = {"index": t_alb}
            pbr["baseColorFactor"] = [1.0, 1.0, 1.0, float(mspec.get("alpha", 1.0))]
            pbr["metallicRoughnessTexture"] = {"index": t_orm}
            pbr["metallicFactor"] = float(mspec.get("metallicFactor", 1.0))
            pbr["roughnessFactor"] = float(mspec.get("roughnessFactor", 1.0))
            mat_obj["normalTexture"] = {"index": t_nrm, "scale": float(mspec.get("normal_scale", 0.65))}
            mat_obj["occlusionTexture"] = {"index": t_orm, "strength": float(mspec.get("ao_strength", 0.55))}
        else:
            col = mspec.get("color_srgb", [0.8, 0.8, 0.8])
            lin = [srgb_to_lin(float(c)) for c in col[:3]]
            pbr["baseColorFactor"] = [lin[0], lin[1], lin[2], float(mspec.get("alpha", 1.0))]
            pbr["metallicFactor"] = float(mspec.get("metallic", 0.0))
            pbr["roughnessFactor"] = float(mspec.get("roughness", 0.5))
        if mspec.get("alphaMode"):
            mat_obj["alphaMode"] = mspec["alphaMode"]
        if mspec.get("emissive"):
            mat_obj["emissiveFactor"] = [float(c) for c in mspec["emissive"][:3]]
        mat_obj["pbrMetallicRoughness"] = pbr
        mats.append(mat_obj)

    meshes = []
    nodes = []
    for p in parts:
        mspec = materials_cfg[p["mat_key"]]
        pos_a = add_acc(p["pos"].astype("<f4"), 5126, "VEC3", target=34962, with_minmax=True)
        nrm_a = add_acc(p["nrm"].astype("<f4"), 5126, "VEC3", target=34962)
        attrs = {"POSITION": pos_a, "NORMAL": nrm_a}
        if "plate" in mspec:
            uv_a = add_acc(p["uv"].astype("<f4"), 5126, "VEC2", target=34962)
            tan_a = add_acc(p["tan"].astype("<f4"), 5126, "VEC4", target=34962)
            attrs["TEXCOORD_0"] = uv_a
            attrs["TANGENT"] = tan_a
        idx = p["idx"]
        if len(p["pos"]) <= 65535:
            idx_a = add_acc(idx.astype("<u2"), 5123, "SCALAR", target=34963)
        else:
            idx_a = add_acc(idx.astype("<u4"), 5125, "SCALAR", target=34963)
        mi = len(meshes)
        meshes.append({
            "name": p["name"],
            "primitives": [{"attributes": attrs, "indices": idx_a, "material": mat_idx_map[p["mat_key"]]}],
        })
        nodes.append({"name": p["name"], "mesh": mi})

    # Embed optional flat top-level 3-layer NB3 botanical nodes (from flora_gen.py)!
    for fn in flora_nodes or []:
        fm = fn["mesh"]
        if fm is None:
            continue
        fms = fn["mat"]
        f_mat_i = len(mats)
        fpbr = {}
        fmat_obj = {"name": fms["name"], "doubleSided": bool(fms.get("doubleSided", False))}
        if "atlas_dir" in fms:
            adir = Path(fms["atlas_dir"])
            alb_im = Image.open(adir / "albedo_alpha.png").convert("RGBA")
            nrm_im = Image.open(adir / "normal.png").convert("RGB")
            orm_im = Image.open(adir / "orm.png").convert("RGB")
            max_dim = int(fms.get("max_dim", 1024))
            if max(alb_im.size) > max_dim:
                alb_im = alb_im.resize((max_dim, max_dim), Image.Resampling.LANCZOS)
                nrm_im = nrm_im.resize((max_dim, max_dim), Image.Resampling.LANCZOS)
                orm_im = orm_im.resize((max_dim, max_dim), Image.Resampling.LANCZOS)
            t_alb = add_tex(alb_im, q=92, sampler_idx=1)
            t_nrm = add_tex(nrm_im, q=95, sampler_idx=1)
            t_orm = add_tex(orm_im, q=95, sampler_idx=1)
            fpbr["baseColorTexture"] = {"index": t_alb}
            fpbr["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
            fpbr["metallicRoughnessTexture"] = {"index": t_orm}
            fpbr["metallicFactor"] = 0.0
            fpbr["roughnessFactor"] = 1.0
            fmat_obj["normalTexture"] = {"index": t_nrm, "scale": float(fms.get("normal_scale", 0.65))}
            fmat_obj["occlusionTexture"] = {"index": t_orm, "strength": float(fms.get("ao_strength", 0.42))}
            fmat_obj["alphaMode"] = "MASK"
            fmat_obj["alphaCutoff"] = float(fms.get("alphaCutoff", 0.45))
        elif "bark_dir" in fms:
            bdir = Path(fms["bark_dir"])
            balb = Image.open(bdir / "albedo_delit.webp").convert("RGB")
            if abs(float(fms.get("bark_contrast", 1.0)) - 1.0) > 1e-3:
                balb = ImageEnhance.Contrast(balb).enhance(float(fms["bark_contrast"]))
            if abs(float(fms.get("bark_saturation", 1.0)) - 1.0) > 1e-3:
                balb = ImageEnhance.Color(balb).enhance(float(fms["bark_saturation"]))
            if abs(float(fms.get("bark_brightness", 1.0)) - 1.0) > 1e-3:
                balb = ImageEnhance.Brightness(balb).enhance(float(fms["bark_brightness"]))
            if fms.get("bark_tint"):
                arr = np.asarray(balb, dtype=np.float32) / 255.0
                arr = np.clip(arr * np.array(fms["bark_tint"], dtype=np.float32)[None, None, :], 0.0, 1.0)
                balb = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), "RGB")
            t_alb = add_tex(balb, q=92, sampler_idx=0)
            t_nrm = add_tex(Image.open(bdir / "normal.webp").convert("RGB"), q=95, sampler_idx=0)
            t_orm = add_tex(Image.open(bdir / "orm.webp").convert("RGB"), q=95, sampler_idx=0)
            fpbr["baseColorTexture"] = {"index": t_alb}
            fpbr["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
            fpbr["metallicRoughnessTexture"] = {"index": t_orm}
            fpbr["metallicFactor"] = 0.0
            fpbr["roughnessFactor"] = 1.0
            fmat_obj["normalTexture"] = {"index": t_nrm, "scale": float(fms.get("normal_scale", 0.78))}
            fmat_obj["occlusionTexture"] = {"index": t_orm, "strength": float(fms.get("ao_strength", 0.60))}
        else:
            col_srgb = fms.get("color_srgb", [0.24, 0.42, 0.19])
            fpbr["baseColorFactor"] = [srgb_to_lin(col_srgb[0]), srgb_to_lin(col_srgb[1]), srgb_to_lin(col_srgb[2]), 1.0]
            fpbr["metallicFactor"] = 0.0
            fpbr["roughnessFactor"] = float(fms.get("roughness", 0.68))
        fmat_obj["pbrMetallicRoughness"] = fpbr
        mats.append(fmat_obj)

        pos_a = add_acc(fm["pos"].astype("<f4"), 5126, "VEC3", target=34962, with_minmax=True)
        nrm_a = add_acc(fm["nrm"].astype("<f4"), 5126, "VEC3", target=34962)
        col_a = add_acc(fm["col"].astype("<f4"), 5126, "VEC4", target=34962)
        fattrs = {"POSITION": pos_a, "NORMAL": nrm_a, "COLOR_0": col_a}
        if "atlas_dir" in fms or "bark_dir" in fms:
            fattrs["TEXCOORD_0"] = add_acc(fm["uv"].astype("<f4"), 5126, "VEC2", target=34962)
            fattrs["TANGENT"] = add_acc(fm["tan"].astype("<f4"), 5126, "VEC4", target=34962)
        fidx = fm["idx"]
        fidx_a = add_acc(fidx.astype("<u2"), 5123, "SCALAR", target=34963) if len(fm["pos"]) <= 65535 else add_acc(fidx.astype("<u4"), 5125, "SCALAR", target=34963)
        fmi = len(meshes)
        meshes.append({"name": fn["name"], "primitives": [{"attributes": fattrs, "indices": fidx_a, "material": f_mat_i}]})
        nodes.append({"name": fn["name"], "mesh": fmi})

    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)
    g = {
        "asset": {"version": "2.0", "generator": "BlueDraft-HypbrPBR"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": mats,
        "accessors": accs,
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    if imgs:
        g["images"] = imgs
        g["textures"] = texs
        g["samplers"] = samplers
    if used_exts:
        g["extensionsUsed"] = sorted(used_exts)
        if use_webp:
            g["extensionsRequired"] = ["EXT_texture_webp"]

    jb = json.dumps(g, separators=(",", ":")).encode("utf-8")
    while len(jb) % 4 != 0:
        jb += b" "
    total = 12 + 8 + len(jb) + 8 + len(bin_buf)
    header = struct.pack("<III", 0x46546C67, 2, total)
    jhdr = struct.pack("<II", len(jb), 0x4E4F534A)
    bhdr = struct.pack("<II", len(bin_buf), 0x004E4942)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + jhdr + jb + bhdr + bytes(bin_buf))
    print(f"Wrote {out_path} ({total / 1024:.1f} KB, nodes={len(nodes)}, mats={len(mats)}, imgs={len(imgs)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_glb", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-png", help="Optional uncompressed PNG GLB for Jolteon Metal 3 QA")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text())
    plates_root = (cfg_path.parent / cfg.get("plates_dir", "../../baker/plates/paris")).resolve()
    gltf, blob = read_glb(Path(args.in_glb))

    # Extract all leaf meshes in world space
    extracted = []
    def walk(ni, parent_M):
        nd = gltf["nodes"][ni]
        M = parent_M @ node_matrix(nd)
        if "mesh" in nd:
            mesh = gltf["meshes"][nd["mesh"]]
            nname = nd.get("name") or mesh.get("name") or f"part_{ni}"
            for pi, pr in enumerate(mesh["primitives"]):
                pos = read_accessor(gltf, blob, pr["attributes"]["POSITION"]).astype(np.float64)
                nrm = read_accessor(gltf, blob, pr["attributes"]["NORMAL"]).astype(np.float64)
                idx = read_accessor(gltf, blob, pr["indices"]).astype(np.uint32) if "indices" in pr else np.arange(len(pos), dtype=np.uint32)
                p_w = (pos @ M[:3, :3].T + M[:3, 3]).astype(np.float32)
                inv_t = np.linalg.inv(M[:3, :3]).T
                n_w = (nrm @ inv_t.T).astype(np.float32)
                n_w /= np.maximum(np.linalg.norm(n_w, axis=1, keepdims=True), 1e-8)
                mat_name = gltf["materials"][pr["material"]].get("name", "") if "material" in pr else ""
                extracted.append({"name": nname if pi == 0 else f"{nname}_{pi}", "mat_name": mat_name, "pos": p_w, "nrm": n_w, "idx": idx})
        for ci in nd.get("children", []):
            walk(ci, M)

    for ri in gltf["scenes"][gltf.get("scene", 0)]["nodes"]:
        walk(ri, np.eye(4, dtype=np.float64))

    # Match each part to its material config rule (optionally dropping replaced placeholder CAD parts!)
    import fnmatch
    materials_cfg = cfg["materials"]
    rules = cfg["rules"]
    drop_patterns = cfg.get("drop_parts", [])
    out_parts = []
    for it in extracted:
        if any(fnmatch.fnmatch(it["name"], dp) for dp in drop_patterns):
            continue
        matched = None
        for r in rules:
            p_pat = r.get("part")
            m_pat = r.get("mat")
            if p_pat and not fnmatch.fnmatch(it["name"], p_pat):
                continue
            if m_pat and not fnmatch.fnmatch(it["mat_name"], m_pat):
                continue
            matched = r
            break
        if matched is None:
            raise RuntimeError(f"No material rule matched part={it['name']} mat={it['mat_name']}")
        mkey = matched["material"]
        mspec = materials_cfg[mkey]
        tile_u = float(matched.get("tile_u", mspec.get("tile_u", 1.0)))
        tile_v = float(matched.get("tile_v", mspec.get("tile_v", 1.0)))
        grain_axis = matched.get("grain_axis", mspec.get("grain_axis", "x"))
        uv_rot = float(matched.get("uv_rot_deg", mspec.get("uv_rot_deg", 0.0)))

        if matched.get("keep_exact_tris"):
            # Preserve exact vertex/triangle topology (e.g. for registry rectangularTop floor/tabletop check!)
            pos_o = it["pos"]
            nrm_o = it["nrm"]
            idx_o = it["idx"]
            x, y, z = pos_o[:, 0], pos_o[:, 1], pos_o[:, 2]
            if grain_axis == "y":
                uv_o = np.stack([y / tile_u, x / tile_v], axis=1).astype(np.float32)
            elif grain_axis == "z":
                uv_o = np.stack([z / tile_u, x / tile_v], axis=1).astype(np.float32)
            else:
                uv_o = np.stack([x / tile_u, z / tile_v], axis=1).astype(np.float32)
        else:
            pos_o, nrm_o, uv_o, idx_o = directional_box_uv(
                it["pos"], it["nrm"], it["idx"], tile_u=tile_u, tile_v=tile_v, grain_axis=grain_axis, uv_rot_deg=uv_rot
            )
        tan_o = compute_tangents(pos_o, nrm_o, uv_o, idx_o)
        out_parts.append({
            "name": it["name"],
            "mat_key": mkey,
            "pos": pos_o,
            "nrm": nrm_o,
            "uv": uv_o,
            "tan": tan_o,
            "idx": idx_o,
        })

    # Generate optional 3-layer NB3 botanical flora nodes declared in materials.json!
    flora_nodes = []
    if cfg.get("flora"):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from flora_gen import generate_flora_nodes
        for fspec in cfg["flora"]:
            flora_nodes.extend(generate_flora_nodes(fspec, cfg_path.parent))

    # Optional grouping into clean named solid nodes (if specified)
    write_glb(Path(args.out), out_parts, materials_cfg, plates_root, use_webp=True, flora_nodes=flora_nodes)
    if args.out_png:
        write_glb(Path(args.out_png), out_parts, materials_cfg, plates_root, use_webp=False, flora_nodes=flora_nodes)


if __name__ == "__main__":
    main()
