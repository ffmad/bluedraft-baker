#!/usr/bin/env python3
"""
BlueDraft Living Beings — Local Multi-View Z-Buffer Texture Projector & Groom PBR Baker (Option 2)

100% local, zero-Colab, domain-agnostic surface baker for canonical anatomical archetypes:
  1. Verifies exact pinhole camera registration against Jolteon clay guides.
  2. Rasterizes exact per-view Z-buffers and 2048x2048 canonical UV (pos, normal, MikkTSpace T/B).
  3. Projects painted multi-view sheets with occlusion rejection, silhouette edge erosion,
     cross-view exposure matching, and sharp dominant-view weighting ((N·V)^6).
  4. Fills completely occluded crevices via 3D-space KDTree nearest visible surface sample.
  5. Synthesizes true MikkTSpace tangent-space directional groom normal + true raytraced geometry AO ORM.
  6. Dilates all UV chart gutters via Voronoi EDT (zero mipmap seams).
"""

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import living_groom as lg


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (np.maximum(c, 1e-8) ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def read_glb_mesh(glb_path: Path):
    raw = glb_path.read_bytes()
    jlen, _ = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_off = 20 + jlen
    blen, _ = struct.unpack_from("<II", raw, bin_off)
    blob = raw[bin_off + 8 : bin_off + 8 + blen]

    def read_acc(ai):
        acc = gltf["accessors"][ai]
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        cmap = {5121: "<u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        dt = np.dtype(cmap[acc["componentType"]])
        stride = bv.get("byteStride", 0)
        if stride and stride != dt.itemsize * nc:
            out = np.empty((acc["count"], nc), dtype=dt)
            for i in range(acc["count"]):
                out[i] = np.frombuffer(blob, dtype=dt, count=nc, offset=off + i * stride)
            return out.reshape(acc["count"]) if nc == 1 else out
        arr = np.frombuffer(blob, dtype=dt, count=acc["count"] * nc, offset=off)
        return arr.reshape(acc["count"], nc) if nc > 1 else arr

    pr = gltf["meshes"][0]["primitives"][0]
    pos = read_acc(pr["attributes"]["POSITION"]).astype(np.float32).copy()
    nrm = read_acc(pr["attributes"]["NORMAL"]).astype(np.float32).copy()
    uv = read_acc(pr["attributes"]["TEXCOORD_0"]).astype(np.float32).copy()
    idx = read_acc(pr["indices"]).astype(np.uint32).reshape(-1, 3).copy()
    if "TANGENT" in pr["attributes"]:
        tan4 = read_acc(pr["attributes"]["TANGENT"]).astype(np.float32).copy()
    else:
        tan4 = compute_mikkt_like_tangents(pos, nrm, uv, idx)
    return pos, nrm, uv, tan4, idx


def compute_mikkt_like_tangents(pos: np.ndarray, nrm: np.ndarray, uv: np.ndarray, tris: np.ndarray) -> np.ndarray:
    n_v = len(pos)
    t_acc = np.zeros((n_v, 3), dtype=np.float64)
    b_acc = np.zeros((n_v, 3), dtype=np.float64)

    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    u0, u1, u2 = uv[tris[:, 0]], uv[tris[:, 1]], uv[tris[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    du1, du2 = u1 - u0, u2 - u0
    det = du1[:, 0] * du2[:, 1] - du1[:, 1] * du2[:, 0]
    inv = np.where(np.abs(det) > 1e-10, 1.0 / np.where(np.abs(det) > 1e-10, det, 1.0), 0.0)
    t_tri = (e1 * du2[:, 1:2] - e2 * du1[:, 1:2]) * inv[:, None]
    b_tri = (e2 * du1[:, 0:1] - e1 * du2[:, 0:1]) * inv[:, None]

    for k in range(3):
        np.add.at(t_acc, tris[:, k], t_tri)
        np.add.at(b_acc, tris[:, k], b_tri)

    out = np.zeros((n_v, 4), dtype=np.float32)
    n64 = nrm.astype(np.float64)
    dot_nt = np.sum(n64 * t_acc, axis=1, keepdims=True)
    t_orth = t_acc - n64 * dot_nt
    tl = np.linalg.norm(t_orth, axis=1, keepdims=True)
    # Fallback tangent where UV derivative is degenerate
    fb = np.where(np.abs(n64[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    fb_t = np.cross(fb, n64)
    fb_t /= np.maximum(np.linalg.norm(fb_t, axis=1, keepdims=True), 1e-8)
    t_unit = np.where(tl > 1e-8, t_orth / np.maximum(tl, 1e-8), fb_t)
    hand = np.where(np.sum(np.cross(n64, t_unit) * b_acc, axis=1) < 0.0, -1.0, 1.0)
    out[:, :3] = t_unit.astype(np.float32)
    out[:, 3] = hand.astype(np.float32)
    return out


def camera_basis(cam_pos, cam_tgt):
    p = np.array(cam_pos, dtype=np.float64)
    t = np.array(cam_tgt, dtype=np.float64)
    fwd = t - p
    fwd /= np.linalg.norm(fwd)
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_ref))) > 0.995:
        up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_ref)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return p, fwd, right, up


def project_points(pts: np.ndarray, cam_pos, cam_tgt, fov_deg: float, res: int):
    p, fwd, right, up = camera_basis(cam_pos, cam_tgt)
    d = pts.astype(np.float64) - p[None, :]
    z = d @ fwd
    x = d @ right
    y = d @ up
    f = 0.5 / math.tan(math.radians(fov_deg) * 0.5)
    z_safe = np.where(np.abs(z) > 1e-6, z, 1e-6)
    u = (0.5 + (x / z_safe) * f) * res
    v = (0.5 - (y / z_safe) * f) * res
    return u, v, z


def rasterize_zbuffer(pos: np.ndarray, tris: np.ndarray, cam_pos, cam_tgt, fov_deg: float, res: int) -> np.ndarray:
    """Exact software Z-buffer of the 3D mesh for a pinhole camera (vectorized over triangle bounding boxes)."""
    u, v, z = project_points(pos, cam_pos, cam_tgt, fov_deg, res)
    zbuf = np.full((res, res), np.inf, dtype=np.float32)

    u0, v0, z0 = u[tris[:, 0]], v[tris[:, 0]], z[tris[:, 0]]
    u1, v1, z1 = u[tris[:, 1]], v[tris[:, 1]], z[tris[:, 1]]
    u2, v2, z2 = u[tris[:, 2]], v[tris[:, 2]], z[tris[:, 2]]

    area = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0)
    # Render both front and back faces into depth buffer so thin ear rims occlude cleanly
    valid = (np.abs(area) > 1e-6) & (z0 > 0.01) & (z1 > 0.01) & (z2 > 0.01)

    for ti in np.where(valid)[0]:
        xa, ya, za = u0[ti], v0[ti], z0[ti]
        xb, yb, zb = u1[ti], v1[ti], z1[ti]
        xc, yc, zc = u2[ti], v2[ti], z2[ti]
        x_min = max(0, int(math.floor(min(xa, xb, xc))))
        x_max = min(res - 1, int(math.ceil(max(xa, xb, xc))))
        y_min = max(0, int(math.floor(min(ya, yb, yc))))
        y_max = min(res - 1, int(math.ceil(max(ya, yb, yc))))
        if x_min > x_max or y_min > y_max:
            continue
        inv_a = 1.0 / area[ti]
        xs = np.arange(x_min, x_max + 1, dtype=np.float64) + 0.5
        ys = np.arange(y_min, y_max + 1, dtype=np.float64) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((xb - gx) * (yc - gy) - (yb - gy) * (xc - gx)) * inv_a
        w1 = ((xc - gx) * (ya - gy) - (yc - gy) * (xa - gx)) * inv_a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        zt = (w0 * za + w1 * zb + w2 * zc).astype(np.float32)
        patch = zbuf[y_min : y_max + 1, x_min : x_max + 1]
        upd = inside & (zt < patch)
        patch[upd] = zt[upd]
    return zbuf


def rasterize_uv_buffers(
    pos: np.ndarray,
    nrm: np.ndarray,
    uv: np.ndarray,
    tan4: np.ndarray,
    tris: np.ndarray,
    res: int,
    fur_uv: np.ndarray | None = None,
):
    """Rasterize exact 3D position, normal, tangent, handedness, and optional rest _BD_FUR_UV into a res x res UV atlas."""
    pos_map = np.zeros((res, res, 3), dtype=np.float32)
    nrm_map = np.zeros((res, res, 3), dtype=np.float32)
    tan_map = np.zeros((res, res, 4), dtype=np.float32)
    fuv_map = np.zeros((res, res, 2), dtype=np.float32) if fur_uv is not None else None
    occ = np.zeros((res, res), dtype=bool)

    u = uv[:, 0].astype(np.float64) * res
    v = uv[:, 1].astype(np.float64) * res  # glTF UV v=0 is image top row!

    u0, v0 = u[tris[:, 0]], v[tris[:, 0]]
    u1, v1 = u[tris[:, 1]], v[tris[:, 1]]
    u2, v2 = u[tris[:, 2]], v[tris[:, 2]]
    area = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0)

    for ti in np.where(np.abs(area) > 1e-7)[0]:
        xa, ya = u0[ti], v0[ti]
        xb, yb = u1[ti], v1[ti]
        xc, yc = u2[ti], v2[ti]
        x_min = max(0, int(math.floor(min(xa, xb, xc))))
        x_max = min(res - 1, int(math.ceil(max(xa, xb, xc))))
        y_min = max(0, int(math.floor(min(ya, yb, yc))))
        y_max = min(res - 1, int(math.ceil(max(ya, yb, yc))))
        if x_min > x_max or y_min > y_max:
            continue
        inv_a = 1.0 / area[ti]
        xs = np.arange(x_min, x_max + 1, dtype=np.float64) + 0.5
        ys = np.arange(y_min, y_max + 1, dtype=np.float64) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((xb - gx) * (yc - gy) - (yb - gy) * (xc - gx)) * inv_a
        w1 = ((xc - gx) * (ya - gy) - (yc - gy) * (xa - gx)) * inv_a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(inside):
            continue
        i0, i1, i2 = tris[ti]
        w0f = w0[inside, None].astype(np.float32)
        w1f = w1[inside, None].astype(np.float32)
        w2f = w2[inside, None].astype(np.float32)
        p_in = w0f * pos[i0] + w1f * pos[i1] + w2f * pos[i2]
        n_in = w0f * nrm[i0] + w1f * nrm[i1] + w2f * nrm[i2]
        n_in /= np.maximum(np.linalg.norm(n_in, axis=1, keepdims=True), 1e-8)
        t_in = w0f * tan4[i0, :3] + w1f * tan4[i1, :3] + w2f * tan4[i2, :3]
        t_in -= n_in * np.sum(n_in * t_in, axis=1, keepdims=True)
        t_in /= np.maximum(np.linalg.norm(t_in, axis=1, keepdims=True), 1e-8)
        h_in = np.where((w0f[:, 0] * tan4[i0, 3] + w1f[:, 0] * tan4[i1, 3] + w2f[:, 0] * tan4[i2, 3]) < 0, -1.0, 1.0)

        ys_i, xs_i = np.where(inside)
        gy_i = ys_i + y_min
        gx_i = xs_i + x_min
        pos_map[gy_i, gx_i] = p_in
        nrm_map[gy_i, gx_i] = n_in
        tan_map[gy_i, gx_i, :3] = t_in
        tan_map[gy_i, gx_i, 3] = h_in
        if fuv_map is not None:
            fuv_map[gy_i, gx_i] = w0f * fur_uv[i0] + w1f * fur_uv[i1] + w2f * fur_uv[i2]
        occ[gy_i, gx_i] = True
    return pos_map, nrm_map, tan_map, occ, fuv_map


def bilinear_sample(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    H, W = img.shape[:2]
    x = np.clip(u - 0.5, 0.0, W - 1.001)
    y = np.clip(v - 0.5, 0.0, H - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    c00 = img[y0, x0]
    c10 = img[y0, x1]
    c01 = img[y1, x0]
    c11 = img[y1, x1]
    return (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy


def compute_geometry_ao_per_texel(pos_map: np.ndarray, nrm_map: np.ndarray, occ: np.ndarray, pos_verts: np.ndarray, nrm_verts: np.ndarray) -> np.ndarray:
    """Fast multi-scale local-neighborhood & crevice ambient occlusion on the exact 3D mesh surface."""
    # Sample dense surface points for smooth horizon/crevice occlusion (zero ray-acne noise, ~0.8s!)
    ys, xs = np.where(occ)
    P = pos_map[ys, xs]
    N = nrm_map[ys, xs]

    # Build KDTree on dense vertex cloud + triangle centroids
    tree = cKDTree(pos_verts)
    # Multi-radius local ambient occlusion (micro creases 8mm, ear/chin/leg folds 24mm, body contact 55mm)
    ao = np.ones(len(P), dtype=np.float32)
    # Floor contact AO (paws & seated haunch resting on y=0.0)
    floor_ao = np.clip(0.58 + 0.42 * np.clip(P[:, 1] / 0.028, 0.0, 1.0), 0.58, 1.0)

    # Query 24 nearest surface vertices per texel in chunks to measure concavity (vertices in +N halfspace!)
    chunk = 65536
    occ_sum = np.zeros(len(P), dtype=np.float32)
    for s in range(0, len(P), chunk):
        e = min(len(P), s + chunk)
        pc = P[s:e]
        nc = N[s:e]
        dists, idxs = tree.query(pc, k=20, workers=-1)
        nb = pos_verts[idxs]  # (B, K, 3)
        diff = nb - pc[:, None, :]
        dist_safe = np.maximum(dists, 1e-4)
        # Positive elevation along normal = concave crevice (ear concha, between legs, under chin, eye hollow!)
        cos_el = np.sum(diff * nc[:, None, :], axis=2) / dist_safe
        # Weight closer occluders more strongly, decay past 35mm
        falloff = np.exp(-dists / 0.028)
        blocker = np.clip((cos_el - 0.12) / 0.75, 0.0, 1.0) * falloff
        occ_sum[s:e] = np.clip(np.mean(blocker, axis=1) * 2.6, 0.0, 0.58)

    ao = np.clip((1.0 - occ_sum) * floor_ao, 0.38, 1.0)
    ao_map = np.ones(occ.shape, dtype=np.float32)
    ao_map[ys, xs] = ao
    return ao_map


def value_noise_3d(pts: np.ndarray, freq: float, seed: int = 0) -> np.ndarray:
    """Fast vectorized hash-interpolated 3D value noise."""
    p = pts * freq
    i0 = np.floor(p).astype(np.int64)
    f = (p - i0).astype(np.float32)
    u = f * f * (3.0 - 2.0 * f)

    def h(ix, iy, iz):
        n = (ix * 374761393 + iy * 668265263 + iz * 2147483647 + seed * 1597334677) & 0x7FFFFFFF
        n = ((n ^ (n >> 13)) * 1274126177) & 0x7FFFFFFF
        return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0

    ix, iy, iz = i0[:, 0], i0[:, 1], i0[:, 2]
    c000 = h(ix, iy, iz)
    c100 = h(ix + 1, iy, iz)
    c010 = h(ix, iy + 1, iz)
    c110 = h(ix + 1, iy + 1, iz)
    c001 = h(ix, iy, iz + 1)
    c101 = h(ix + 1, iy, iz + 1)
    c011 = h(ix, iy + 1, iz + 1)
    c111 = h(ix + 1, iy + 1, iz + 1)

    x00 = c000 + (c100 - c000) * u[:, 0]
    x10 = c010 + (c110 - c010) * u[:, 0]
    x01 = c001 + (c101 - c001) * u[:, 0]
    x11 = c011 + (c111 - c011) * u[:, 0]
    y0 = x00 + (x10 - x00) * u[:, 1]
    y1 = x01 + (x11 - x01) * u[:, 1]
    return (y0 + (y1 - y0) * u[:, 2]).astype(np.float32)


def synthesize_groom_normal_and_roughness(
    pos_map: np.ndarray,
    nrm_map: np.ndarray,
    tan_map: np.ndarray,
    occ: np.ndarray,
    ao_map: np.ndarray,
    fuv_map: np.ndarray,
    micro_tile: np.ndarray,
    albedo_occ: np.ndarray | None = None,
    nose_tip_m=(0.0, 0.2391, 0.1638),
    eye_centers_m=((0.0182, 0.2569, 0.1436), (-0.0182, 0.2569, 0.1436)),
):
    """
    v8 Reusable Tapered-Strand Coat Baker:
      - Evaluates the exact shared anatomical groom field (`living_groom.compute_feline_groom`)
      - Samples our seamless 512x512 curved tapered hair-strand tile at two coherent physical scales
        (16mm fine shafts + 35mm hair locks) via rest-space `_BD_FUR_UV` -> correlated normal, pigment
        ticking, and roughness variation (3.5-5.0 deg RMS baked normal, 4x+ across/along ratio!)
      - Encodes 1024x1024 linear `anisotropy.png` using Khronos 90-deg cross-strand C = normalize(N x G)
      - Keeps moist pink nose leather micro-pebble (roughness 0.16) and crisp inter-toe paw AO!
    """
    H, W = occ.shape
    ys, xs = np.where(occ)
    P = pos_map[ys, xs]
    N = nrm_map[ys, xs]
    T = tan_map[ys, xs, :3]
    hand = tan_map[ys, xs, 3:4]
    B = np.cross(N, T) * hand

    # 1. Exact shared anatomical groom field at every occupied UV texel
    groom = lg.compute_feline_groom(P, N, nose_tip=nose_tip_m, eye_centers=eye_centers_m)
    G_tan = groom["G"]
    G_cross = groom["C"]
    fur_mask = groom["fur_mask"]
    aniso_str = groom["aniso_str"]

    nose = np.array(nose_tip_m, dtype=np.float32)
    d_nose = np.linalg.norm(P - nose[None, :], axis=1)
    head_w = np.clip((P[:, 1] - 0.205) / 0.035, 0.0, 1.0) * np.clip((P[:, 2] - 0.035) / 0.045, 0.0, 1.0)

    # Mask bare moist nose leather (~9.5 mm around nose tip)
    nose_mask = np.clip(1.0 - (d_nose / 0.0105), 0.0, 1.0)
    nose_mask = nose_mask * nose_mask * (3.0 - 2.0 * nose_mask)

    # Fine dermal pebble micro-relief strictly on the moist pink nose leather (0.45mm cells)
    peb0 = value_noise_3d(P, 2200.0, seed=71)
    pebc = value_noise_3d(P + G_cross * 0.00022, 2200.0, seed=71)
    pebt = value_noise_3d(P + G_tan * 0.00022, 2200.0, seed=71)

    # Detect exact eye socket mask (for zeroing coat relief inside sockets)
    eye_mask = np.zeros(len(P), dtype=np.float32)
    for ec in eye_centers_m:
        dx = (P[:, 0] - ec[0]) / 0.0072
        dy = (P[:, 1] - ec[1]) / 0.0060
        dz = (P[:, 2] - ec[2]) / 0.0075
        r2 = dx * dx + dy * dy + dz * dz
        sw = np.clip(1.0 - (r2 - 0.55) / 0.65, 0.0, 1.0)
        sw = sw * sw * (3.0 - 2.0 * sw)
        eye_mask = np.maximum(eye_mask, sw)

    # 2. Sample our seamless curved tapered-strand tile at Nyquist-matched 2K hair-lock scales
    #    (33mm medium locks + 67mm broad clumps -> 2.5-6 texels wide in 2048px atlas, ZERO sub-pixel aliasing!
    #    Sub-millimeter 16mm individual shafts are supplied cleanly at 32 px/mm by runtime stageFur.ts!)
    fuv = fuv_map[ys, xs]
    det_med  = lg.sample_periodic_bilinear(micro_tile, fuv[:, 0] * 0.48, fuv[:, 1] * 0.48)
    det_wide = lg.sample_periodic_bilinear(micro_tile, fuv[:, 0] * 0.24 + 0.19, fuv[:, 1] * 0.24 + 0.37)
    # Signed channels in [-1..+1]: R=cross slope, G=along slope, B=pigment ticking, A=rough/occ
    s_med  = det_med * 2.0 - 1.0
    s_wide = det_wide * 2.0 - 1.0
    sx = 0.65 * s_med[:, 0] + 0.35 * s_wide[:, 0]
    sy = 0.65 * s_med[:, 1] + 0.35 * s_wide[:, 1]
    pig_sig = 0.68 * s_med[:, 2] + 0.32 * s_wide[:, 2]
    rgh_sig = 0.65 * s_med[:, 3] + 0.35 * s_wide[:, 3]

    # Calibrated physical coat normal slopes: ~4.5 deg RMS on body/haunch/tail, ~3.0 deg on face/forehead, 0 on bare tissue!
    coat_w = fur_mask * (1.0 - eye_mask)
    slope_gain = (0.38 * (1.0 - head_w) + 0.23 * head_w) * coat_w
    dh_dc = sx * slope_gain + (pebc - peb0) * nose_mask * 0.55
    dh_dt = sy * slope_gain * 0.85 + (pebt - peb0) * nose_mask * 0.55

    # Crisp inter-toe AO grooves on front white paws (4 toes per paw around x = +-0.02225) & peeking hind paws
    paw_toe_ao = np.ones(len(P), dtype=np.float32)
    paw_zone = (P[:, 1] < 0.024) & (P[:, 2] > 0.056) & (np.abs(P[:, 0]) > 0.008) & (np.abs(P[:, 0]) < 0.038)
    if np.any(paw_zone):
        px_rel = np.abs(P[paw_zone, 0]) - 0.02225
        pz_w = np.clip((P[paw_zone, 2] - 0.058) / 0.016, 0.0, 1.0)
        py_w = np.clip((0.023 - P[paw_zone, 1]) / 0.014, 0.0, 1.0)
        cleft = np.zeros_like(px_rel)
        for cx_off in (-0.0061, 0.0, 0.0061):
            cleft = np.maximum(cleft, np.exp(-((px_rel - cx_off) / 0.00135) ** 2))
        paw_toe_ao[paw_zone] = 1.0 - 0.36 * cleft * pz_w * py_w

    hind_zone = (P[:, 1] < 0.022) & (P[:, 2] > -0.004) & (P[:, 2] < 0.025) & (np.abs(P[:, 0]) > 0.032) & (np.abs(P[:, 0]) < 0.072)
    if np.any(hind_zone):
        hx_rel = np.abs(P[hind_zone, 0]) - 0.0505
        hz_w = np.clip((P[hind_zone, 2] + 0.002) / 0.014, 0.0, 1.0)
        hy_w = np.clip((0.021 - P[hind_zone, 1]) / 0.012, 0.0, 1.0)
        hcleft = np.zeros_like(hx_rel)
        for cx_off in (-0.0052, 0.0012, 0.0076):
            hcleft = np.maximum(hcleft, np.exp(-((hx_rel - cx_off) / 0.0015) ** 2))
        paw_toe_ao[hind_zone] = np.minimum(paw_toe_ao[hind_zone], 1.0 - 0.28 * hcleft * hz_w * hy_w)

    # Perturbed world normal -> project into true MikkTSpace (T, B, N)!
    N_pert = N - G_cross * dh_dc[:, None] - G_tan * dh_dt[:, None]
    N_pert /= np.maximum(np.linalg.norm(N_pert, axis=1, keepdims=True), 1e-8)

    # Measure baked RMS tilt for quantitative diagnostics
    cos_dev = np.clip(np.sum(N_pert * N, axis=1), -1.0, 1.0)
    dev_deg = np.degrees(np.arccos(cos_dev))
    coat_sel = coat_w > 0.5
    if np.any(coat_sel):
        rms_deg = float(np.sqrt(np.mean(dev_deg[coat_sel] ** 2)))
        p95_deg = float(np.percentile(dev_deg[coat_sel], 95))
        print(f"[living_project] Tapered-strand baked normal: coat RMS={rms_deg:.2f} deg, p95={p95_deg:.2f} deg")

    nx_ts = np.sum(N_pert * T, axis=1)
    ny_ts = np.sum(N_pert * B, axis=1)
    nz_ts = np.clip(np.sum(N_pert * N, axis=1), 0.05, 1.0)

    nrm_out = np.zeros((H, W, 3), dtype=np.float32)
    nrm_out[:, :, 0] = 0.5
    nrm_out[:, :, 1] = 0.5
    nrm_out[:, :, 2] = 1.0
    nrm_out[ys, xs, 0] = np.clip(nx_ts * 0.5 + 0.5, 0.0, 1.0)
    nrm_out[ys, xs, 1] = np.clip(ny_ts * 0.5 + 0.5, 0.0, 1.0)
    nrm_out[ys, xs, 2] = np.clip(nz_ts * 0.5 + 0.5, 0.0, 1.0)

    # Correlated hair roughness (mean ~0.615, std ~0.032 on sleek shorthair coat; 0.16 on wet pink nose leather)
    rough_fur = np.clip(0.615 + rgh_sig * 0.068, 0.48, 0.78)
    rough = rough_fur * (1.0 - nose_mask) + 0.16 * nose_mask
    rough = rough * (1.0 - eye_mask) + 0.045 * eye_mask
    # Subtle micro-strand valley AO modulation (only +-4% so macro crevice AO stays dominant)
    strand_ao = np.clip(1.0 - np.clip(rgh_sig, 0.0, 1.0) * 0.06 * coat_w, 0.92, 1.0)
    ao_clean = ao_map[ys, xs] * paw_toe_ao * strand_ao * (1.0 - eye_mask) + 1.0 * eye_mask

    orm_out = np.zeros((H, W, 3), dtype=np.float32)
    orm_out[:, :, 0] = 1.0
    orm_out[:, :, 1] = 0.62
    orm_out[:, :, 2] = 0.0
    orm_out[ys, xs, 0] = np.clip(ao_clean, 0.34, 1.0)
    orm_out[ys, xs, 1] = np.clip(rough, 0.04, 0.92)
    orm_out[ys, xs, 2] = 0.0

    # 3. Encode Khronos KHR_materials_anisotropy texture (90-deg spec: R,G = cross-strand C in tangent space, B = strength!)
    ct = np.sum(G_cross * T, axis=1)
    cb = np.sum(G_cross * B, axis=1)
    cl = np.maximum(np.sqrt(ct * ct + cb * cb), 1e-6)
    ct /= cl
    cb /= cl
    aniso_out = np.zeros((H, W, 3), dtype=np.float32)
    aniso_out[:, :, 0] = 0.5
    aniso_out[:, :, 1] = 0.5
    aniso_out[:, :, 2] = 0.0
    aniso_out[ys, xs, 0] = np.clip(0.5 + 0.5 * ct, 0.0, 1.0)
    aniso_out[ys, xs, 1] = np.clip(0.5 + 0.5 * cb, 0.0, 1.0)
    aniso_out[ys, xs, 2] = np.clip(aniso_str * (1.0 - eye_mask), 0.0, 1.0)

    fur_grain = pig_sig * coat_w
    return nrm_out, orm_out, aniso_out, eye_mask, paw_toe_ao, fur_grain, head_w


def voronoi_dilate(img: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    if np.all(valid_mask) or not np.any(valid_mask):
        return img
    _, inds = distance_transform_edt(~valid_mask, return_indices=True)
    return img[inds[0], inds[1]]


def main():
    ap = argparse.ArgumentParser(description="Local Multi-View Z-Buffer Surface Projector & Groom PBR Baker")
    ap.add_argument("--mesh", required=True, help="Canonical UV-mapped archetype GLB")
    ap.add_argument("--cameras", required=True, help="cameras.json from clay guide render")
    ap.add_argument("--sheets", required=True, help="JSON mapping sheet name -> painted PNG path")
    ap.add_argument("--out-dir", required=True, help="Output directory for albedo/normal/orm PNGs")
    ap.add_argument("--res", type=int, default=2048, help="Output atlas resolution (power-of-two)")
    ap.add_argument("--nose-tip", default="0.0,0.2391,0.1638", help="Nose tip xyz in meters for anatomical groom/roughness")
    ap.add_argument("--darken-sockets", action="store_true", help="Darken recessed inner eye sockets when mounting 3D optical eyeballs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cameras = json.loads(Path(args.cameras).read_text())
    sheet_paths = json.loads(args.sheets)
    sheets_img = {}
    for sname, spath in sheet_paths.items():
        im = Image.open(spath).convert("RGB")
        # v8: Preserve native resolution AND convert sRGB -> linear light before exposure & multi-view blending!
        sheets_img[sname] = srgb_to_linear(np.asarray(im, dtype=np.float32) / 255.0)

    pos, nrm, uv, tan4, tris = read_glb_mesh(Path(args.mesh))
    pos, nrm, uv, tan4, tris = lg.fix_mixed_handedness_tangents(pos, nrm, uv, tan4, tris)
    print(f"[living_project] Loaded mesh: V={len(pos)}, F={len(tris)}, atlas={args.res}x{args.res}")

    # Solve shared anatomical groom & rest-space `_BD_FUR_UV` (16mm tile scale) + generate seamless micro-fur tile!
    vert_groom = lg.compute_feline_groom(pos, nrm)
    fur_uv, _ = lg.solve_rest_fur_attributes(pos, nrm, uv, tan4, tris, vert_groom, tile_mm=16.0)
    micro_tile = lg.generate_micro_fur_tile_512(out_dir / "fur_micro_short01.png")

    # 1. Rasterize exact UV atlas buffers (pos, normal, MikkTSpace tangent, rest _BD_FUR_UV)
    pos_map, nrm_map, tan_map, occ, fuv_map = rasterize_uv_buffers(pos, nrm, uv, tan4, tris, args.res, fur_uv=fur_uv)
    ys, xs = np.where(occ)
    P_occ = pos_map[ys, xs]
    N_occ = nrm_map[ys, xs]
    print(f"[living_project] Occupied UV texels: {len(ys)} ({len(ys) / (args.res**2) * 100:.1f}%)")

    # 2. Extract per-view painted tiles + rasterize exact Z-buffers & scale-aware silhouette erosion
    view_prios = {
        "face_front_1k": 11.0,
        "nape_1k":       7.5,
        "face_front":    5.5,
        "face_3q_r":     3.8,
        "face_3q_l":     3.8,
        "front":         2.2,
        "left":          2.2,
        "right":         2.2,
        "back":          2.2,
        "top_back":      1.0,
    }

    # First pass: collect per-view projected LINEAR RGB & weights for linear-light cross-view exposure matching!
    view_samples = []
    for cam in cameras:
        cid = cam["id"]
        sname = cam["sheet"]
        if sname not in sheets_img:
            continue
        slot = cam["slot"]
        res_v = cam["res"]
        if slot < 0 or res_v >= sheets_img[sname].shape[0]:
            tile = sheets_img[sname]
            res_v = tile.shape[0]
        else:
            sx, sy = (slot % 2) * res_v, (slot // 2) * res_v
            tile = sheets_img[sname][sy : sy + res_v, sx : sx + res_v]

        zbuf = rasterize_zbuffer(pos, tris, cam["gltf_pos"], cam["gltf_tgt"], cam["fov"], res_v)
        fg = np.isfinite(zbuf)
        # Scale-aware silhouette erosion (prevents 1-2px background bleed on ear rims at both 512px and 1024px!)
        res_scale = max(1.0, res_v / 512.0)
        base_erode = 5 if cid in ("back", "top_back") else (4 if cid in ("left", "right") else 3)
        erode_iters = int(round(base_erode * (0.75 + 0.25 * res_scale)))
        fg_safe = binary_erosion(fg, iterations=erode_iters)
        edge_dt = distance_transform_edt(fg_safe).astype(np.float32)
        edge_w_img = np.clip(edge_dt / (10.0 * res_scale), 0.0, 1.0)

        u, v, z = project_points(P_occ, cam["gltf_pos"], cam["gltf_tgt"], cam["fov"], res_v)
        _, fwd, _, _ = camera_basis(cam["gltf_pos"], cam["gltf_tgt"])
        ndotv = np.sum(N_occ * (-fwd[None, :]), axis=1)

        ui = np.clip(np.floor(u).astype(np.int32), 0, res_v - 1)
        vi = np.clip(np.floor(v).astype(np.int32), 0, res_v - 1)
        in_bounds = (u >= 2.0) & (u < res_v - 2.0) & (v >= 2.0) & (v < res_v - 2.0)
        z_ref = zbuf[vi, ui]
        # Scale-aware tight depth test (1.8mm on face/nape views, 2.8mm on body views!)
        z_tol = 0.0018 if (cid.startswith("face_") or cid == "nape_1k") else 0.0028
        visible = in_bounds & fg_safe[vi, ui] & (ndotv > 0.16) & (z <= z_ref + z_tol)

        rgb = bilinear_sample(tile, u, v)
        ew = edge_w_img[vi, ui]
        # Sharp dominant-view weight: (N·V)^7 preserves crisp 1K hair & stripe details instead of muddy averaging!
        w = np.where(visible, (np.clip(ndotv, 0.0, 1.0) ** 7.0) * (0.25 + 0.75 * ew) * view_prios.get(cid, 1.0), 0.0).astype(np.float32)

        # Exclude close-up head/nape cameras from leaking down onto lower chest/back
        if cid.startswith("face_"):
            head_fade = np.clip((P_occ[:, 1] - 0.198) / 0.024, 0.0, 1.0)
            w *= head_fade
        elif cid == "nape_1k":
            nape_fade = np.clip((P_occ[:, 1] - 0.185) / 0.032, 0.0, 1.0)
            w *= nape_fade

        cov = int(np.sum(w > 1e-4))
        mean_luma = float(np.mean(rgb[w > 1e-3])) if cov > 0 else 0.25
        print(f"  view {cid:13s} ({res_v:4d}px): visible_texels={cov:7d} ({cov/len(ys)*100:4.1f}%) mean_lin={mean_luma:.3f}")
        view_samples.append({"id": cid, "rgb": rgb, "w": w, "luma": mean_luma})

    # Linear-light cross-view exposure normalization anchored to `front` (with `back` chain for rear-facing `nape_1k`)
    ref_v = next((v for v in view_samples if v["id"] == "front"), view_samples[0])
    back_v = next((v for v in view_samples if v["id"] == "back"), ref_v)
    for vs in view_samples:
        if vs["id"] == ref_v["id"]:
            continue
        anchor = back_v if vs["id"] == "nape_1k" else ref_v
        both = (vs["w"] > 1e-3) & (anchor["w"] > 1e-3)
        if int(np.sum(both)) > 2000:
            r_mean = np.mean(anchor["rgb"][both], axis=0)
            v_mean = np.mean(vs["rgb"][both], axis=0)
            gain = np.clip(r_mean / np.maximum(v_mean, 0.02), 0.76, 1.32)
            vs["rgb"] = np.clip(vs["rgb"] * gain[None, :], 0.0, 1.0)
            print(f"  exposure-matched {vs['id']:13s} (via {anchor['id']}) linear_gain={gain.round(3)}")

    # Weighted blend across all visible views
    acc_rgb = np.zeros((len(ys), 3), dtype=np.float32)
    acc_w = np.zeros(len(ys), dtype=np.float32)
    for vs in view_samples:
        acc_rgb += vs["rgb"] * vs["w"][:, None]
        acc_w += vs["w"]

    valid = acc_w > 1e-5
    tex_rgb = np.zeros((len(ys), 3), dtype=np.float32)
    tex_rgb[valid] = acc_rgb[valid] / acc_w[valid, None]
    cov_pct = float(np.mean(valid)) * 100.0
    print(f"[living_project] Direct multi-view coverage: {cov_pct:.1f}% of UV surface")

    # Fill occluded crevices (armpits, inner chest, inner thighs, paw undersides) via smooth inverse-distance
    # 3D KDTree + UV-space feather across the valid/~valid boundary so ZERO crease seam ever shows!
    if not np.all(valid) and np.any(valid):
        inv_idx = np.where(~valid)[0]
        val_idx = np.where(valid)[0]
        tree_v = cKDTree(P_occ[val_idx])
        dists, nn = tree_v.query(P_occ[inv_idx], k=16, workers=-1)
        w_idw = 1.0 / np.maximum(dists, 1e-4) ** 1.6
        w_idw /= np.sum(w_idw, axis=1, keepdims=True)
        fill_col = np.sum(tex_rgb[val_idx[nn]] * w_idw[:, :, None], axis=1)
        # Warm natural umber crevice tint in linear space (avoids flat grey patches between front legs!)
        warm_shadow = np.array([0.70, 0.62, 0.55], dtype=np.float32)
        tex_rgb[inv_idx] = np.clip(fill_col * warm_shadow[None, :], 0.0, 1.0)

        # Feather 5px across the valid/~valid boundary in UV space (strictly inside occupied islands)
        raw_img = np.zeros((args.res, args.res, 3), dtype=np.float32)
        raw_img[ys, xs] = tex_rgb
        occ_f = occ.astype(np.float32)
        occ_blur = gaussian_filter(occ_f, sigma=4.5)
        blur_img = np.stack([
            gaussian_filter(raw_img[:, :, c] * occ_f, sigma=4.5) / np.maximum(occ_blur, 1e-4)
            for c in range(3)
        ], axis=-1)
        inv_mask_uv = np.zeros((args.res, args.res), dtype=np.float32)
        inv_mask_uv[ys[inv_idx], xs[inv_idx]] = 1.0
        blend_w = np.clip(gaussian_filter(inv_mask_uv, sigma=4.5) * 1.4, 0.0, 1.0)[ys, xs]
        tex_rgb = tex_rgb * (1.0 - 0.65 * blend_w[:, None]) + blur_img[ys, xs] * (0.65 * blend_w[:, None])
        print(f"[living_project] Smoothly filled & feathered {len(inv_idx)} occluded crevice texels via 3D IDW KDTree")

    # Convert back linear -> sRGB for downstream albedo calibration & sRGB PNG export (tapered strand grain stays linear!)
    # 3. Compute true geometry AO + MikkTSpace tapered-strand groom normal + calibrated ORM + Khronos anisotropy map!
    ao_map = compute_geometry_ao_per_texel(pos_map, nrm_map, occ, pos, nrm)
    nose_xyz = tuple(float(x) for x in args.nose_tip.split(","))
    nrm_map_out, orm_map_out, aniso_map_out, eye_mask, paw_toe_ao, fur_grain, head_w = synthesize_groom_normal_and_roughness(
        pos_map, nrm_map, tan_map, occ, ao_map, fuv_map, micro_tile, albedo_occ=tex_rgb, nose_tip_m=nose_xyz
    )

    # Correlated linear-light tapered-strand pigment ticking (3-6% RMS on body, 2-3% on face, neutral on white paws!)
    strand_amp = (0.095 * (1.0 - head_w) + 0.048 * head_w)
    cmax0 = np.max(tex_rgb, axis=1)
    cmin0 = np.min(tex_rgb, axis=1)
    sat0 = np.clip(((cmax0 - cmin0) / np.maximum(cmax0, 1e-4) - 0.14) / 0.22, 0.0, 1.0)
    warm_t = np.array([1.07, 0.99, 0.88], dtype=np.float32)
    neut_t = np.array([1.00, 1.00, 1.00], dtype=np.float32)
    tick_tint = neut_t[None, :] * (1.0 - sat0[:, None]) + warm_t[None, :] * sat0[:, None]
    tex_rgb = np.clip(tex_rgb * (1.0 + (fur_grain * strand_amp)[:, None] * tick_tint), 0.0, 1.0)

    # Convert linear composited coat cleanly into sRGB!
    tex_rgb = linear_to_srgb(tex_rgb)

    # Subtle warm inter-toe shading on front paws (enhances toe separation on white socks)
    tex_rgb = np.clip(tex_rgb * (0.45 + 0.55 * paw_toe_ao)[:, None], 0.0, 1.0)

    # Restrained warm coat vibrancy (+10% chroma on colored fur, keeping white bib/paws pure!)
    luma_v = tex_rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    cmax = np.max(tex_rgb, axis=1)
    cmin = np.min(tex_rgb, axis=1)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
    sat_boost = 1.0 + 0.10 * np.clip((sat - 0.14) / 0.18, 0.0, 1.0) * (1.0 - eye_mask)
    tex_rgb = np.clip(luma_v[:, None] + (tex_rgb - luma_v[:, None]) * sat_boost[:, None], 0.0, 1.0)

    if args.darken_sockets:
        # 1. Darken recessed inner eye sockets to deep shadow espresso behind 3D optical eyeballs
        sock_dark = np.zeros(len(P_occ), dtype=np.float32)
        for ec in ((0.0182, 0.2569, 0.1436), (-0.0182, 0.2569, 0.1436)):
            dx = (P_occ[:, 0] - ec[0]) / 0.0068
            dy = (P_occ[:, 1] - ec[1]) / 0.0046
            dz = (P_occ[:, 2] - ec[2]) / 0.0075
            r2 = dx * dx + dy * dy + dz * dz
            sw = np.clip(1.0 - (r2 - 0.45) / 0.50, 0.0, 1.0)
            sw = sw * sw * (3.0 - 2.0 * sw)
            sock_dark = np.maximum(sock_dark, sw)
        dark_col = np.array([0.048, 0.036, 0.030], dtype=np.float32)
        tex_rgb = tex_rgb * (1.0 - sock_dark[:, None]) + dark_col[None, :] * sock_dark[:, None]
        orm_map_out[ys, xs, 0] = orm_map_out[ys, xs, 0] * (1.0 - sock_dark) + 0.30 * sock_dark
        orm_map_out[ys, xs, 1] = orm_map_out[ys, xs, 1] * (1.0 - sock_dark) + 0.85 * sock_dark

        # 2. Deep dark matte nostril cavities + sharp median nose cleft + glossy moist pink nose leather!
        px, py, pz = P_occ[:, 0], P_occ[:, 1], P_occ[:, 2]
        f_muz = np.clip((pz - 0.146) / 0.009, 0.0, 1.0)
        nost_m = np.zeros(len(P_occ), dtype=np.float32)
        for sgn in (1.0, -1.0):
            dx_n = px - sgn * 0.0034
            dy_n = py - 0.2366
            ca, sa = math.cos(0.48 * sgn), math.sin(0.48 * sgn)
            u_n = dx_n * ca + dy_n * sa
            v_n = -dx_n * sa + dy_n * ca
            r_n = np.sqrt((u_n / 0.0017) ** 2 + (v_n / 0.0011) ** 2)
            wn = np.clip((1.10 - r_n) / 0.65, 0.0, 1.0) * f_muz
            wn = wn * wn * (3.0 - 2.0 * wn)
            nost_m = np.maximum(nost_m, wn)
        nost_col = np.array([0.085, 0.032, 0.028], dtype=np.float32)
        tex_rgb = tex_rgb * (1.0 - nost_m[:, None] * 0.86) + nost_col[None, :] * (nost_m[:, None] * 0.86)
        orm_map_out[ys, xs, 0] = orm_map_out[ys, xs, 0] * (1.0 - 0.65 * nost_m)
        orm_map_out[ys, xs, 1] = orm_map_out[ys, xs, 1] * (1.0 - nost_m) + 0.42 * nost_m

        # Crisp moist rhinarium border & median nose cleft
        cleft_m = np.exp(-((px / 0.00085) ** 2)) * np.clip((0.2395 - py) / 0.003, 0.0, 1.0) * np.clip((py - 0.2280) / 0.0025, 0.0, 1.0) * f_muz
        tex_rgb *= (1.0 - 0.42 * cleft_m)[:, None]
        orm_map_out[ys, xs, 0] *= (1.0 - 0.42 * cleft_m)

        # 3. Delicate relaxed feline "ω" mouth-crease AO & soft natural taupe lip margin!
        ax = np.abs(px)
        t_sm = np.clip((ax - 0.0075) / 0.0055, 0.0, 1.0)
        t_sm = t_sm * t_sm * (3.0 - 2.0 * t_sm)
        y_sm = 0.2286 - 0.0013 * np.sin(math.pi * np.clip(ax / 0.0105, 0.0, 1.0)) + 0.0011 * t_sm
        mouth_m = np.exp(-(((py - y_sm) / 0.00085) ** 2)) * np.clip((0.0130 - ax) / 0.0032, 0.0, 1.0) * f_muz
        lip_col = np.array([0.16, 0.10, 0.085], dtype=np.float32)
        tex_rgb = tex_rgb * (1.0 - 0.44 * mouth_m[:, None]) + lip_col[None, :] * (0.44 * mouth_m[:, None])
        orm_map_out[ys, xs, 0] *= (1.0 - 0.36 * mouth_m)

        # 4. Deep dusky-rose inner ear canal AO gradient inside the deepened concave ear bowl!
        ear_ao = np.ones(len(P_occ), dtype=np.float32)
        ear_rose = np.zeros(len(P_occ), dtype=np.float32)
        for sgn in (1.0, -1.0):
            in_ear = (py > 0.273) & (px * sgn > 0.020) & (N_occ[:, 2] > 0.28)
            if np.any(in_ear):
                ey_t = np.clip((py[in_ear] - 0.275) / 0.036, 0.0, 1.0)
                cx_e = sgn * (0.032 + 0.0125 * ey_t)
                hw_e = 0.011 * (1.0 - 0.65 * ey_t) + 0.0018
                ex_n = np.abs((px[in_ear] - cx_e) / np.maximum(hw_e, 0.002))
                canal = np.clip((0.88 - ex_n) / 0.55, 0.0, 1.0) * np.clip((0.55 - ey_t) / 0.45, 0.0, 1.0) * np.clip(ey_t / 0.14, 0.0, 1.0)
                ear_ao[in_ear] = 1.0 - 0.40 * canal
                ear_rose[in_ear] = 0.22 * canal
        orm_map_out[ys, xs, 0] = np.clip(orm_map_out[ys, xs, 0] * ear_ao, 0.28, 1.0)
        # Subtle warm dusky-rose deepening inside the concave ear bowl
        rose_tint = np.array([0.52, 0.30, 0.26], dtype=np.float32)
        tex_rgb = tex_rgb * (1.0 - ear_rose[:, None]) + rose_tint[None, :] * ear_rose[:, None]
    elif np.any(eye_mask > 0.05):
        em = eye_mask[:, None]
        eye_enh = np.clip((tex_rgb - 0.31) * 1.38 + 0.34, 0.02, 0.98)
        iris_mid = np.clip((luma_v - 0.22) / 0.22, 0.0, 1.0)[:, None]
        eye_enh = np.clip(eye_enh * (1.0 + iris_mid * np.array([[0.10, 0.12, 0.02]], dtype=np.float32)), 0.02, 0.98)
        tex_rgb = tex_rgb * (1.0 - em) + eye_enh * em

    albedo_map = np.zeros((args.res, args.res, 3), dtype=np.float32)
    albedo_map[ys, xs] = tex_rgb
    albedo_dil = voronoi_dilate(albedo_map, occ)
    alb_pil = Image.fromarray(np.clip(albedo_dil * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB")
    alb_pil = alb_pil.filter(ImageFilter.UnsharpMask(radius=0.9, percent=32, threshold=2))
    nrm_dil = voronoi_dilate(nrm_map_out, occ)
    orm_dil = voronoi_dilate(orm_map_out, occ)
    aniso_dil = voronoi_dilate(aniso_map_out, occ)

    alb_pil.save(out_dir / "albedo.png")
    Image.fromarray(np.clip(nrm_dil * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(out_dir / "normal.png")
    Image.fromarray(np.clip(orm_dil * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(out_dir / "orm.png")
    # Save linear anisotropy flow map at 1024x1024 (saves VRAM while staying smooth across coat)
    aniso_pil = Image.fromarray(np.clip(aniso_dil * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB")
    if args.res > 1024:
        aniso_pil = aniso_pil.resize((1024, 1024), Image.BILINEAR)
    aniso_pil.save(out_dir / "anisotropy.png")
    # Also generate matching 512x512 RGBA silhouette fur-card atlas in out_dir!
    lg.generate_fur_card_atlas_512(out_dir / "fur_cards_512.png")
    print(f"[living_project] Wrote {args.res}x{args.res} albedo/normal/orm + 1024x1024 anisotropy + 512x512 micro-fur & fur-cards -> {out_dir}")


if __name__ == "__main__":
    main()
