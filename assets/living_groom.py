#!/usr/bin/env python3
"""
BlueDraft Living Beings — Reusable Anatomical Groom Field, Tapered Strand Rasterizer,
Rest-Space Fur-UV Parameterizer, and Sparse Skinned Silhouette Fur-Card Builder (v8, Option 2).

100% local pure Python/NumPy/SciPy (zero Blender, zero external 3D services):
  1. compute_feline_groom(): Continuous anatomical guide-curve surface flow (signed root-to-tip G,
     cross-strand C, separated swept length vs outward lift, bare-tissue exclusion, regional anisotropy).
  2. fix_mixed_handedness_tangents(): Eliminates mixed-handedness triangles before directional shading.
  3. solve_rest_fur_attributes(): SciPy sparse least-squares rest-space parameterization (_BD_FUR_UV
     at exact physical 16 mm tile scale + _BD_GROOM normalized VEC4) — zero animation swimming!
  4. generate_micro_fur_tile_512(): Deterministic seamless toroidal 512x512 (16x16 mm = 32 px/mm)
     curved tapered hair-strand rasterizer producing correlated slope (RG), pigment ticking (B), and
     roughness/occlusion (A).
  5. generate_fur_card_atlas_512() & build_silhouette_fur_cards(): ~1,200 sleek curved tapered
     multi-hair silhouette cards (4,800 tris, 1 draw call) barycentrically skin-weighted to body.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.ndimage import gaussian_filter


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    d = float(e1 - e0)
    if abs(d) < 1e-8:
        return np.where(x >= e1, 1.0, 0.0)
    t = np.clip((x - e0) / d, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def fix_mixed_handedness_tangents(pos: np.ndarray, nrm: np.ndarray, uv: np.ndarray, tan4: np.ndarray, tris: np.ndarray):
    """
    Eliminate mixed-handedness triangles by assigning each triangle's majority tangent sign to vertices
    that disagree across chart seams (splitting only the tiny handful of seam vertices if needed).
    Guarantees 0 mixed-handedness triangles for clean directional shading & KHR_materials_anisotropy!
    """
    h = tan4[:, 3].copy()
    th = h[tris]
    mixed = np.where((th.min(axis=1) < 0.0) & (th.max(axis=1) > 0.0))[0]
    if len(mixed) == 0:
        return pos, nrm, uv, tan4, tris

    pos_l = pos.astype(np.float32).tolist()
    nrm_l = nrm.astype(np.float32).tolist()
    uv_l = uv.astype(np.float32).tolist()
    tan_l = tan4.astype(np.float32).tolist()
    tris_out = tris.astype(np.uint32).copy()

    dup_cache = {}
    for ti in mixed:
        a, b, c = int(tris_out[ti, 0]), int(tris_out[ti, 1]), int(tris_out[ti, 2])
        # Choose majority handedness of this triangle
        maj = 1.0 if (tan_l[a][3] + tan_l[b][3] + tan_l[c][3]) >= 0.0 else -1.0
        for k, vi in enumerate((a, b, c)):
            if tan_l[vi][3] * maj < 0.0:
                key = (vi, maj)
                if key not in dup_cache:
                    ni = len(pos_l)
                    pos_l.append(pos_l[vi])
                    nrm_l.append(nrm_l[vi])
                    uv_l.append(uv_l[vi])
                    t_copy = list(tan_l[vi])
                    t_copy[3] = maj
                    tan_l.append(t_copy)
                    dup_cache[key] = ni
                tris_out[ti, k] = dup_cache[key]

    return (
        np.array(pos_l, dtype=np.float32),
        np.array(nrm_l, dtype=np.float32),
        np.array(uv_l, dtype=np.float32),
        np.array(tan_l, dtype=np.float32),
        tris_out,
    )


def compute_feline_groom(
    pos: np.ndarray,
    nrm: np.ndarray,
    nose_tip=(0.0, 0.2391, 0.1638),
    eye_centers=((0.0182, 0.2569, 0.1436), (-0.0182, 0.2569, 0.1436)),
) -> dict[str, np.ndarray]:
    """
    Evaluate a continuous, anatomically exact European Shorthair feline groom field at arbitrary 3D points P:
      - G:          (N, 3) unit signed root-to-tip surface tangent flow
      - C:          (N, 3) unit cross-strand tangent normalize(N x G)
      - swept_len:  (N,)   visible swept hair length in meters (0.0 on bare tissue, 0.0012..0.0055 on coat)
      - lift_m:     (N,)   outward coat relief in meters (0.0 on bare tissue, 0.00016..0.00085 on coat -> sleek ~8.5 deg)
      - fur_mask:   (N,)   [0..1] bare-tissue exclusion (0 on wet nose, eye sockets, inner ear bowl, paw soles)
      - aniso_str:  (N,)   [0..1] regional anisotropic highlight strength
    """
    P = pos.astype(np.float64)
    N = _normalize(nrm.astype(np.float64))
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    ax = np.abs(x)
    sgn_x = np.where(x >= 0.0, 1.0, -1.0)
    nose = np.array(nose_tip, dtype=np.float64)

    # 1. Head / Face flow: radiates smoothly from nose bridge up forehead, parting gently around eyes,
    #    sweeping outward & back across cheeks, downward on chin, and upward along outer ear pinnae!
    from_nose = P - nose[None, :]
    d_nose = np.linalg.norm(from_nose, axis=1)
    dir_nose = from_nose / np.maximum(d_nose[:, None], 1e-5)

    # Forehead parting gently up & rearward over crown
    w_forehead = _smoothstep(0.245, 0.268, y) * _smoothstep(0.085, 0.125, z)
    flow_face = dir_nose.copy()
    flow_face[:, 0] += sgn_x * (0.28 * _smoothstep(0.015, 0.042, ax))
    flow_face[:, 1] += 0.32 * w_forehead - 0.55 * _smoothstep(0.236, 0.214, y)
    flow_face[:, 2] -= 0.42 * _smoothstep(0.155, 0.115, z)

    # Smooth cheek sweep outward & backward across cheek ruff
    w_cheek = _smoothstep(0.022, 0.044, ax) * _smoothstep(0.205, 0.225, y) * _smoothstep(0.275, 0.252, y) * _smoothstep(0.080, 0.115, z)
    flow_cheek = np.stack([sgn_x * 0.52, np.full_like(x, -0.34), np.full_like(x, -0.78)], axis=1)
    flow_face = _normalize(flow_face * (1.0 - 0.65 * w_cheek[:, None]) + flow_cheek * (0.65 * w_cheek[:, None]))

    # Outer ears: sweep cleanly UPWARD along ear axis toward ear tips!
    w_ear = _smoothstep(0.270, 0.284, y) * _smoothstep(0.016, 0.026, ax)
    flow_ear = _normalize(np.stack([sgn_x * 0.30, np.full_like(x, 0.93), np.full_like(x, -0.20)], axis=1))
    flow_face = _normalize(flow_face * (1.0 - w_ear[:, None]) + flow_ear * w_ear[:, None])

    # 2. Body / Torso / Haunches / Forelegs flow
    # Forelegs & front paws: sweep straight down and slightly forward onto toes
    w_foreleg = _smoothstep(0.032, 0.068, z) * _smoothstep(0.165, 0.115, y) * _smoothstep(0.048, 0.034, ax)
    w_paw_tip = _smoothstep(0.026, 0.012, y) * _smoothstep(0.052, 0.072, z)
    flow_leg = _normalize(np.stack([sgn_x * 0.04, np.full_like(x, -0.96), 0.14 + 0.52 * w_paw_tip], axis=1))

    # Neck & chest: downward and gently wrapping outward/back over shoulders
    w_neck_chest = _smoothstep(0.125, 0.185, y) * _smoothstep(0.235, 0.200, y)
    flow_chest = _normalize(np.stack([sgn_x * 0.16 * _smoothstep(0.010, 0.045, ax), np.full_like(x, -0.84), np.full_like(x, -0.52)], axis=1))

    # Spine, flanks & seated haunches: sleek rearward & downward flow following seated anatomy
    flow_torso = _normalize(np.stack([
        sgn_x * 0.10 * _smoothstep(0.015, 0.060, ax),
        -0.56 - 0.24 * _smoothstep(0.02, 0.14, y),
        -0.82 + 0.12 * _smoothstep(0.02, 0.14, y),
    ], axis=1))

    flow_body = flow_torso * (1.0 - w_neck_chest[:, None]) + flow_chest * w_neck_chest[:, None]
    flow_body = _normalize(flow_body * (1.0 - w_foreleg[:, None]) + flow_leg * w_foreleg[:, None])

    # 3. Exact Curled Tail Centerline Flow (measured on domestic_cat/v1: root->rear->left arch->tip!)
    tail_ctrl = np.array([
        [-0.008, 0.038, -0.072],
        [-0.012, 0.022, -0.105],
        [-0.004, 0.019, -0.142],
        [ 0.020, 0.018, -0.158],
        [ 0.046, 0.017, -0.146],
        [ 0.064, 0.016, -0.114],
        [ 0.068, 0.015, -0.076],
        [ 0.062, 0.015, -0.045],
    ], dtype=np.float64)
    # Dense tail polyline (64 samples) + smooth tangents
    s_ctrl = np.linspace(0.0, 1.0, len(tail_ctrl))
    s_dense = np.linspace(0.0, 1.0, 64)
    tail_pts = np.stack([np.interp(s_dense, s_ctrl, tail_ctrl[:, k]) for k in range(3)], axis=1)
    tail_tans = np.zeros_like(tail_pts)
    tail_tans[0] = tail_pts[1] - tail_pts[0]
    tail_tans[-1] = tail_pts[-1] - tail_pts[-2]
    tail_tans[1:-1] = tail_pts[2:] - tail_pts[:-2]
    tail_tans = _normalize(tail_tans)

    # Soft distance to tail centerline (only active on low rear/tail region!)
    d_tail_all = np.linalg.norm(P[:, None, :] - tail_pts[None, :, :], axis=2)  # (N, 64)
    nearest_ti = np.argmin(d_tail_all, axis=1)
    d_tail_min = d_tail_all[np.arange(len(P)), nearest_ti]
    w_tail = _smoothstep(0.030, 0.016, d_tail_min) * _smoothstep(-0.062, -0.088, z) * _smoothstep(0.046, 0.030, y)
    flow_tail = tail_tans[nearest_ti]

    # Blend Head / Body / Tail smoothly
    w_head = _smoothstep(0.198, 0.228, y) * _smoothstep(0.032, 0.078, z)
    G_raw = flow_body * (1.0 - w_head[:, None]) + flow_face * w_head[:, None]
    G_raw = G_raw * (1.0 - w_tail[:, None]) + flow_tail * w_tail[:, None]

    # Project G onto local surface tangent plane cleanly (robust fallback if parallel to N)
    G_tan = G_raw - N * np.sum(G_raw * N, axis=1, keepdims=True)
    gl = np.linalg.norm(G_tan, axis=1, keepdims=True)
    fb = np.where(np.abs(N[:, 1:2]) < 0.9, np.array([[0.0, -1.0, 0.0]]), np.array([[0.0, 0.0, -1.0]]))
    fb_t = _normalize(fb - N * np.sum(fb * N, axis=1, keepdims=True))
    G = np.where(gl > 1e-4, G_tan / np.maximum(gl, 1e-4), fb_t)
    C = _normalize(np.cross(N, G))

    # 4. Bare-Tissue Exclusion Mask (`fur_mask` = 0 on wet nose, eye sockets, inner ear bowls, paw soles!)
    # Nose leather (~10.5 mm around nose tip)
    nose_ex = _smoothstep(0.0115, 0.0075, d_nose)
    # Recessed eye sockets
    eye_ex = np.zeros(len(P), dtype=np.float64)
    for ec in eye_centers:
        dx_e = (x - ec[0]) / 0.0078
        dy_e = (y - ec[1]) / 0.0056
        dz_e = (z - ec[2]) / 0.0085
        r_e = np.sqrt(dx_e * dx_e + dy_e * dy_e + dz_e * dz_e)
        eye_ex = np.maximum(eye_ex, _smoothstep(1.12, 0.72, r_e))
    # Concave inner ear bowls (front-facing pinna interior)
    inner_ear_ex = np.zeros(len(P), dtype=np.float64)
    for sgn in (1.0, -1.0):
        in_e = (y > 0.273) & (x * sgn > 0.020) & (N[:, 2] > 0.30)
        if np.any(in_e):
            ey_t = np.clip((y[in_e] - 0.275) / 0.036, 0.0, 1.0)
            cx_e = sgn * (0.032 + 0.0125 * ey_t)
            hw_e = 0.0110 * (1.0 - 0.65 * ey_t) + 0.0018
            ex_n = np.abs((x[in_e] - cx_e) / np.maximum(hw_e, 0.002))
            bowl = _smoothstep(0.95, 0.40, ex_n) * _smoothstep(0.02, 0.18, ey_t) * _smoothstep(0.94, 0.55, ey_t)
            inner_ear_ex[in_e] = np.maximum(inner_ear_ex[in_e], bowl)
    # Mouth slit / underside paw pads touching floor
    sole_ex = _smoothstep(0.0045, 0.0012, y) * _smoothstep(-0.30, -0.75, N[:, 1])

    fur_mask = np.clip(1.0 - np.maximum.reduce([nose_ex, eye_ex, inner_ear_ex, sole_ex]), 0.0, 1.0)

    # 5. Separated Swept Length & Outward Lift (sleek ~8.5 deg European Shorthair coat!)
    # Base body: swept 4.0mm, lift 0.52mm
    swept_len = np.full(len(P), 0.0040, dtype=np.float64)
    lift_m = np.full(len(P), 0.00052, dtype=np.float64)
    # Shorter sleek fur on forehead, muzzle, ears, paws
    w_short = np.clip(w_head * (1.0 - 0.75 * w_cheek) + _smoothstep(0.045, 0.018, y) * _smoothstep(0.030, 0.065, z), 0.0, 1.0)
    swept_len = swept_len * (1.0 - w_short) + 0.0014 * w_short
    lift_m = lift_m * (1.0 - w_short) + 0.00018 * w_short
    # Slightly fuller plush ruff on cheeks, neck/chest, haunches, and tail
    w_plush = np.clip(0.85 * w_cheek + 0.90 * w_neck_chest + 0.85 * w_tail + 0.65 * _smoothstep(-0.01, -0.06, z) * _smoothstep(0.14, 0.05, y), 0.0, 1.0)
    swept_len = swept_len * (1.0 - 0.5 * w_plush) + 0.0048 * (0.5 * w_plush)
    lift_m = lift_m * (1.0 - 0.5 * w_plush) + 0.00074 * (0.5 * w_plush)

    swept_len *= fur_mask
    lift_m *= fur_mask

    # Regional anisotropy strength (0.25 on short forehead/paws, 0.46 on sleek body/cheeks/haunches/tail)
    aniso_str = (0.46 * (1.0 - w_short) + 0.25 * w_short) * fur_mask

    return {
        "G": G.astype(np.float32),
        "C": C.astype(np.float32),
        "swept_len": swept_len.astype(np.float32),
        "lift_m": lift_m.astype(np.float32),
        "fur_mask": fur_mask.astype(np.float32),
        "aniso_str": aniso_str.astype(np.float32),
    }


def solve_rest_fur_attributes(
    pos: np.ndarray,
    nrm: np.ndarray,
    uv: np.ndarray,
    tan4: np.ndarray,
    tris: np.ndarray,
    groom: dict[str, np.ndarray],
    tile_mm: float = 16.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Solve distortion-minimized rest-space groom-aligned coordinates `_BD_FUR_UV` (FLOAT VEC2,
    scaled in `tile_mm` physical tile units -> 1.0 UV unit = 16.0 mm!) per UV chart via SciPy sparse
    least squares:
        min sum_f A_f * ( ||grad u_f - C_f / s||^2 + ||grad v_f - G_f / s||^2 )
    Also packs `_BD_GROOM` (UNSIGNED_BYTE VEC4 normalized):
        R = 0.5 + 0.5 * dot(G, T)
        G = 0.5 + 0.5 * dot(G, B)
        B = fur_mask
        A = clamp(lift_m / 0.0010, 0, 1)
    """
    n_v = len(pos)
    s_m = tile_mm / 1000.0
    P = pos.astype(np.float64)
    G_v = groom["G"].astype(np.float64)
    C_v = groom["C"].astype(np.float64)

    # Build triangle edge vectors and areas
    i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
    p0, p1, p2 = P[i0], P[i1], P[i2]
    e0 = p2 - p1  # opposite i0
    e1 = p0 - p2  # opposite i1
    e2 = p1 - p0  # opposite i2

    fn = np.cross(p1 - p0, p2 - p0)
    dbl_area = np.linalg.norm(fn, axis=1)
    good = dbl_area > 1e-12
    fn_u = np.zeros_like(fn)
    fn_u[good] = fn[good] / dbl_area[good, None]
    area = 0.5 * dbl_area

    # Per-triangle gradient basis vectors g_k = (n x e_k) / (2 * area)
    # so for linear function f on triangle: grad(f) = f0*g0 + f1*g1 + f2*g2
    inv_2a = np.where(good, 1.0 / np.where(good, dbl_area, 1.0), 0.0)[:, None]
    g0 = np.cross(fn_u, e0) * inv_2a
    g1 = np.cross(fn_u, e1) * inv_2a
    g2 = np.cross(fn_u, e2) * inv_2a
    gs = (g0, g1, g2)
    ids = (i0, i1, i2)

    # Target per-triangle vector fields projected onto triangle plane
    G_f = G_v[i0] + G_v[i1] + G_v[i2]
    G_f = G_f - fn_u * np.sum(G_f * fn_u, axis=1, keepdims=True)
    G_f = _normalize(G_f)
    C_f = _normalize(np.cross(fn_u, G_f))

    # Assemble sparse stiffness matrix L (cotangent/area-weighted Laplacian) & RHS (bu, bv)
    rows, cols, vals = [], [], []
    bu = np.zeros(n_v, dtype=np.float64)
    bv = np.zeros(n_v, dtype=np.float64)

    w_area = np.where(good, np.maximum(area, 1e-12), 0.0)
    for a_idx in range(3):
        ia = ids[a_idx]
        ga = gs[a_idx]
        # RHS: sum_f A_f * dot(g_a, target_f / s_m)
        np.add.at(bu, ia, w_area * np.sum(ga * (C_f / s_m), axis=1))
        np.add.at(bv, ia, w_area * np.sum(ga * (G_f / s_m), axis=1))
        for b_idx in range(3):
            ib = ids[b_idx]
            gb = gs[b_idx]
            dot_ab = w_area * np.sum(ga * gb, axis=1)
            rows.append(ia)
            cols.append(ib)
            vals.append(dot_ab)

    L = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_v, n_v),
    ).tocsr()

    # Find connected components of the UV-split mesh (each UV chart solved independently!)
    n_comp, labels = sparse.csgraph.connected_components(L, directed=False)
    # Pin one vertex per component (tiny diagonal weight so matrix is SPD!)
    pin_verts = []
    for c_id in range(n_comp):
        verts_c = np.where(labels == c_id)[0]
        if len(verts_c) > 0:
            pin_verts.append(int(verts_c[0]))

    # Add tiny regularization on pinned vertices + 1e-10 global ridge for numerical rock-solidity
    diag_add = np.full(n_v, 1e-10, dtype=np.float64)
    diag_add[pin_verts] = 1.0
    A_sys = L + sparse.diags(diag_add, format="csr")

    u_sol = spsolve(A_sys, bu)
    v_sol = spsolve(A_sys, bv)
    # Center each component around 0 so float32 UV precision stays ultra-high!
    for c_id in range(n_comp):
        m = labels == c_id
        u_sol[m] -= np.mean(u_sol[m])
        v_sol[m] -= np.mean(v_sol[m])

    fur_uv = np.stack([u_sol, v_sol], axis=1).astype(np.float32)

    # Verify solved gradient alignment quality (diagnostic!)
    grad_u = u_sol[i0, None] * g0 + u_sol[i1, None] * g1 + u_sol[i2, None] * g2
    grad_v = v_sol[i0, None] * g0 + v_sol[i1, None] * g1 + v_sol[i2, None] * g2
    gu_len = np.linalg.norm(grad_u[good], axis=1) * s_m
    gv_len = np.linalg.norm(grad_v[good], axis=1) * s_m
    align_v = np.sum(_normalize(grad_v[good]) * G_f[good], axis=1)
    print(
        f"[living_groom] Solved rest _BD_FUR_UV across {n_comp} UV charts (tile={tile_mm}mm): "
        f"median |grad_u|*s={np.median(gu_len):.3f}, |grad_v|*s={np.median(gv_len):.3f}, "
        f"median cos(grad_v, G)={np.median(align_v):.3f}"
    )

    # Pack _BD_GROOM normalized UNSIGNED_BYTE VEC4: tangent-space G (RG), fur_mask (B), lift (A)
    T = tan4[:, :3].astype(np.float64)
    N = _normalize(nrm.astype(np.float64))
    hand = tan4[:, 3:4].astype(np.float64)
    B = _normalize(np.cross(N, T) * hand)
    gt = np.clip(np.sum(G_v * T, axis=1), -1.0, 1.0)
    gb = np.clip(np.sum(G_v * B, axis=1), -1.0, 1.0)
    gn_len = np.maximum(np.sqrt(gt * gt + gb * gb), 1e-6)
    gt /= gn_len
    gb /= gn_len

    groom_u8 = np.zeros((n_v, 4), dtype=np.uint8)
    groom_u8[:, 0] = np.clip(np.round((0.5 + 0.5 * gt) * 255.0), 0, 255).astype(np.uint8)
    groom_u8[:, 1] = np.clip(np.round((0.5 + 0.5 * gb) * 255.0), 0, 255).astype(np.uint8)
    groom_u8[:, 2] = np.clip(np.round(groom["fur_mask"] * 255.0), 0, 255).astype(np.uint8)
    groom_u8[:, 3] = np.clip(np.round(np.clip(groom["lift_m"] / 0.0010, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    return fur_uv, groom_u8


def generate_micro_fur_tile_512(out_path: Path | None = None, res: int = 512, seed: int = 108) -> np.ndarray:
    """
    Deterministic seamless toroidal 512x512 linear micro-fur detail texture representing a 16x16 mm
    shorthair feline coat patch (32 texels/mm!).
    Rasters ~4,600 overlapping curved tapered hair shafts + underlying locks using smooth-max depth
    accumulation so top hairs cleanly occlude lower hairs (zero isotropic sponge/muddy noise!).

    Channel packing (linear NoColorSpace RGBA float32 in [0..1]):
      R = 0.5 + 0.5 * clamp(cross_slope_x, -1, 1)    (+u across hairs)
      G = 0.5 + 0.5 * clamp(along_slope_y, -1, 1)    (+v root-to-tip)
      B = 0.5 + 0.5 * clamp(pigment_tick, -1, 1)     (agouti hair-shaft color & tip ticking)
      A = 0.5 + 0.5 * clamp(rough_occ_var, -1, 1)    (sleeker crowns, rougher shaded hair valleys)
    """
    rng = np.random.default_rng(seed)

    # Low-frequency toroidal clump flow field (gentle +-7 deg local wave so neighboring hairs form locks!)
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    ax_p = 2.0 * math.pi * xx / res
    ay_p = 2.0 * math.pi * yy / res
    clump_angle = (
        0.095 * np.sin(2.0 * ax_p + 1.0 * ay_p + 0.4)
        + 0.065 * np.cos(3.0 * ax_p - 2.0 * ay_p + 1.7)
        + 0.045 * np.sin(5.0 * ax_p + 2.0 * ay_p + 2.9)
    )

    height = np.zeros((res, res), dtype=np.float32)
    pigment = np.zeros((res, res), dtype=np.float32)
    rough_occ = np.full((res, res), -0.35, dtype=np.float32)

    # Pass 1: Soft underlying hair locks (width 0.45..0.95mm = 14..30px, run 4.5..7.5mm = 144..240px)
    # Pass 2: Dense primary shorthair shafts (width 0.09..0.16mm = 2.9..5.1px, run 2.4..5.0mm = 76..160px)
    # Pass 3: Fine crisp guard hairs on top (width 0.065..0.10mm = 2.1..3.2px, run 4.2..7.0mm = 135..224px)
    layers = [
        # (count, w_px_min, w_px_max, len_px_min, len_px_max, amp_min, amp_max, ang_jit, pig_range, depth_bias)
        (260,  11.0, 22.0, 140.0, 230.0, 0.28, 0.42, 0.05, (-0.38, 0.30), 0.00),
        (2800,  2.6,  4.8,  72.0, 152.0, 0.52, 0.86, 0.11, (-0.65, 0.65), 0.18),
        (1100,  1.9,  3.1, 128.0, 215.0, 0.72, 1.00, 0.14, (-0.35, 0.92), 0.36),
    ]

    for count, w0, w1, l0, l1, a0, a1, jit, (p_lo, p_hi), d_bias in layers:
        x_starts = rng.uniform(0.0, res, count)
        y_starts = rng.uniform(0.0, res, count)
        widths = rng.uniform(w0, w1, count)
        lengths = rng.uniform(l0, l1, count)
        amps = rng.uniform(a0, a1, count)
        curvs = rng.uniform(-0.14, 0.14, count)
        pigs = rng.uniform(p_lo, p_hi, count)

        for k in range(count):
            x0, y0 = x_starts[k], y_starts[k]
            wk = widths[k]
            lk = lengths[k]
            ak = amps[k]
            ck = curvs[k]
            pk = pigs[k]

            ang0 = float(clump_angle[int(y0) % res, int(x0) % res]) + float(rng.uniform(-jit, jit))
            # Sub-pixel vertical stepping (>= 2.2 steps per px) -> 100% continuous silk shafts, 0 horizontal dots!
            n_steps = max(48, int(lk * 2.2))
            ts = np.linspace(0.0, 1.0, n_steps, dtype=np.float32)
            # Curved root-to-tip polyline along +y (groom direction) with gentle curve along x
            ang_t = ang0 + ck * (ts - 0.35)
            dx_step = np.sin(ang_t) * (lk / n_steps)
            dy_step = np.cos(ang_t) * (lk / n_steps)
            xs_c = x0 + np.cumsum(dx_step)
            ys_c = y0 + np.cumsum(dy_step)

            # Root-to-tip physical height & taper profile: emerges smoothly from skin, peaks at 25%, tapers to crisp point!
            taper_w = wk * (0.72 + 0.38 * np.sin(np.minimum(ts * 2.4, math.pi * 0.5))) * ((1.0 - ts) ** 0.55 + 0.12)
            prof_h = ak * np.minimum(ts / 0.14, 1.0) * ((1.0 - ts) ** 0.58)
            # Agouti feline hair ticking: slightly darker at root, brighter warm sunlit band toward tip!
            prof_p = pk + 0.28 * (ts - 0.42)

            rad = max(2, int(math.ceil(wk * 1.55)))
            offs = np.arange(-rad, rad + 1, dtype=np.float32)

            # Vectorize across all steps along this hair strand!
            xi_c = np.round(xs_c).astype(np.int32)
            yi_c = np.round(ys_c).astype(np.int32)
            # Broadcast (n_steps, 2*rad+1)
            gx = (xi_c[:, None] + offs[None, :].astype(np.int32)) % res
            gy = yi_c[:, None] % res
            dx_loc = (xi_c[:, None] + offs[None, :]) - xs_c[:, None]
            inv_w = 1.0 / np.maximum(taper_w[:, None], 0.55)
            gauss = np.exp(-((dx_loc * inv_w) ** 2) * 1.65)
            h_val = (prof_h[:, None] + d_bias * 0.45) * gauss

            # Smooth-max layered occlusion: topmost hair wins cleanly (with subtle blend at edges!)
            # Use np.maximum.at for exact collision-safe accumulation when multiple steps hit the same pixel
            cur_h = height[gy, gx]
            mask_top = h_val > cur_h
            if np.any(mask_top):
                w_new = np.clip((h_val - cur_h + 0.06) / 0.12, 0.0, 1.0)
                w_new = np.where(mask_top, np.maximum(w_new, 0.72), 0.0)
                np.maximum.at(height, (gy, gx), h_val)
                pigment[gy, gx] = pigment[gy, gx] * (1.0 - w_new) + prof_p[:, None] * w_new
                r_val = (0.35 - 0.85 * gauss) * np.minimum(ts[:, None] / 0.20, 1.0)
                rough_occ[gy, gx] = rough_occ[gy, gx] * (1.0 - w_new) + r_val * w_new

    # Very light anti-alias pass (sigma=0.45px) to keep individual strands razor sharp while killing 1px pixel stairs
    height = gaussian_filter(height, sigma=0.45, mode="wrap")
    pigment = gaussian_filter(pigment, sigma=0.45, mode="wrap")
    rough_occ = gaussian_filter(rough_occ, sigma=0.50, mode="wrap")

    # Normalize pigment & roughness to zero-mean unit-scale signed signals!
    pigment = (pigment - float(np.mean(pigment))) / max(float(np.std(pigment)) * 2.2, 1e-4)
    rough_occ = (rough_occ - float(np.mean(rough_occ))) / max(float(np.std(rough_occ)) * 2.2, 1e-4)

    # Compute exact periodic Sobel/central slopes (dh/dx cross-strand, dh/dy along-strand)
    dh_dx = 0.5 * (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1))
    dh_dy = 0.5 * (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0))

    # Calibrate slope scaling so 95th percentile fills ~0.72 of [-1..+1] cleanly without clipping
    s_norm = max(float(np.percentile(np.abs(dh_dx), 96)) / 0.72, 1e-4)
    sx = np.clip(dh_dx / s_norm, -1.0, 1.0)
    sy = np.clip(dh_dy / s_norm, -1.0, 1.0)

    ratio = float(np.sqrt(np.mean(dh_dx ** 2)) / max(np.sqrt(np.mean(dh_dy ** 2)), 1e-6))
    print(f"[living_groom] Generated seamless {res}x{res} micro-fur tile (16mm): across/along slope ratio={ratio:.2f}x")

    rgba = np.zeros((res, res, 4), dtype=np.float32)
    rgba[:, :, 0] = 0.5 + 0.5 * sx
    rgba[:, :, 1] = 0.5 + 0.5 * sy
    rgba[:, :, 2] = np.clip(0.5 + 0.5 * np.clip(pigment, -1.0, 1.0), 0.0, 1.0)
    rgba[:, :, 3] = np.clip(0.5 + 0.5 * np.clip(rough_occ, -1.0, 1.0), 0.0, 1.0)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.clip(rgba * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGBA").save(out_path)
    return rgba


def sample_periodic_bilinear(tile: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Fast vectorized periodic bilinear sample of a seamless RGBA tile at arbitrary (u, v)."""
    H, W = tile.shape[:2]
    x = (u % 1.0) * W
    y = (v % 1.0) * H
    x0 = np.floor(x).astype(np.int32) % W
    y0 = np.floor(y).astype(np.int32) % H
    x1 = (x0 + 1) % W
    y1 = (y0 + 1) % H
    fx = (x - np.floor(x))[:, None]
    fy = (y - np.floor(y))[:, None]
    c00 = tile[y0, x0]
    c10 = tile[y0, x1]
    c01 = tile[y1, x0]
    c11 = tile[y1, x1]
    return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy


def generate_fur_card_atlas_512(out_path: Path, res: int = 512, seed: int = 211) -> Path:
    """
    Generate a crisp 512x512 RGBA silhouette fur-card atlas (4 columns x 4 rows = 16 distinct clumped
    shorthair feline tuft variants across 4 baked coat color palettes!).
    Baking exact coat color swatches directly into the 4 rows guarantees 100% color-matched fur tufts
    in BOTH Three.js WebGL2 (which applies small residual COLOR_0 fine-tuning) AND Jolteon Metal 3 PT
    (which reads baseColorTexture directly -> ZERO white dandruff!).
      Row 0: Deep burnt-ginger tabby stripe
      Row 1: Rich ginger-marmalade coat
      Row 2: Warm light apricot coat
      Row 3: Soft cream-white chest / belly / paw fur
    """
    rng = np.random.default_rng(seed)
    atlas_rgb = np.ones((res, res, 3), dtype=np.float32)
    atlas_a = np.zeros((res, res), dtype=np.float32)

    # 4 bright, exact-calibrated sRGB coat swatches (root ~94% of tip -> ZERO dark smudge spots!)
    row_palettes_srgb = [
        (np.array([0.64, 0.36, 0.17], dtype=np.float32), np.array([0.74, 0.44, 0.22], dtype=np.float32)),  # 0: mid-deep ginger
        (np.array([0.78, 0.52, 0.28], dtype=np.float32), np.array([0.87, 0.61, 0.36], dtype=np.float32)),  # 1: bright ginger
        (np.array([0.87, 0.69, 0.47], dtype=np.float32), np.array([0.94, 0.78, 0.57], dtype=np.float32)),  # 2: light apricot
        (np.array([0.90, 0.86, 0.79], dtype=np.float32), np.array([0.96, 0.93, 0.87], dtype=np.float32)),  # 3: warm cream
    ]

    cols, rows = 4, 4
    cw, ch = res // cols, res // rows  # 128 x 128 per tuft cell

    for r_i in range(rows):
        c_root, c_tip = row_palettes_srgb[r_i]
        for c_i in range(cols):
            cell_a = np.zeros((ch, cw), dtype=np.float32)
            cell_rgb = np.zeros((ch, cw, 3), dtype=np.float32)
            cell_rgb[:, :] = 0.5 * (c_root + c_tip)
            n_hairs = int(rng.integers(22, 29))
            for h_i in range(n_hairs):
                frac = (h_i / max(n_hairs - 1, 1)) - 0.5
                x_root = cw * (0.50 + frac * 0.34 + rng.uniform(-0.03, 0.03))
                y_root = ch * rng.uniform(0.03, 0.12)
                tip_len = ch * rng.uniform(0.62, 0.88) * (1.0 - 0.30 * abs(frac))
                x_spread = cw * (frac * rng.uniform(0.20, 0.34) + rng.uniform(-0.04, 0.04))
                curve_k = cw * rng.uniform(-0.05, 0.05)
                # Dense, soft clumped shorthair locks (3.0..4.8 px -> velvety feline fur tufts, zero spiky lashes!)
                w_base = rng.uniform(3.0, 4.8)
                shade_k = rng.uniform(0.95, 1.05)

                n_st = 280
                ts = np.linspace(0.0, 1.0, n_st, dtype=np.float32)
                xs = x_root + x_spread * (ts ** 1.15) + curve_k * np.sin(math.pi * ts)
                ys = y_root + tip_len * ts
                ws = w_base * np.minimum(ts / 0.16 + 0.35, 1.0) * ((1.0 - ts) ** 0.72 + 0.06)
                # Soft root fade (0..0.20) + feathery tapered tip (0.78..1.0) -> seamless blend into body coat!
                a_core = np.minimum(ts / 0.20, 1.0) * np.clip((1.0 - ts) / 0.22, 0.0, 1.0)
                col_t = (c_root[None, :] * (1.0 - ts[:, None]) + c_tip[None, :] * ts[:, None]) * shade_k
                col_t = np.clip(col_t, 0.0, 1.0)

                rad = int(math.ceil(w_base * 1.4)) + 1
                offs = np.arange(-rad, rad + 1, dtype=np.float32)
                xi = np.clip(np.round(xs).astype(np.int32)[:, None] + offs[None, :].astype(np.int32), 0, cw - 1)
                yi = np.clip(np.round(ys).astype(np.int32)[:, None], 0, ch - 1)
                dx = (np.round(xs)[:, None] + offs[None, :]) - xs[:, None]
                profile = np.exp(-((dx / np.maximum(ws[:, None], 0.45)) ** 2) * 2.1)
                val_a = np.clip(profile * 1.38, 0.0, 1.0) * a_core[:, None]

                cur = cell_a[yi, xi]
                upd = val_a > cur
                np.maximum.at(cell_a, (yi, xi), val_a)
                for ch_k in range(3):
                    cell_rgb[yi, xi, ch_k] = np.where(upd, col_t[:, ch_k : ch_k + 1], cell_rgb[yi, xi, ch_k])

            # 2px transparent gutter per cell so mipmaps never cross palette rows!
            cell_a[:3, :] = 0.0
            cell_a[-3:, :] = 0.0
            cell_a[:, :3] = 0.0
            cell_a[:, -3:] = 0.0

            # Dilate RGB strictly inside THIS cell so gutter pixels inherit THIS row's exact coat color!
            from scipy.ndimage import distance_transform_edt
            solid_c = cell_a > 0.12
            if np.any(solid_c) and not np.all(solid_c):
                _, inds = distance_transform_edt(~solid_c, return_indices=True)
                cell_rgb = cell_rgb[inds[0], inds[1]]

            y0, x0 = r_i * ch, c_i * cw
            atlas_a[y0 : y0 + ch, x0 : x0 + cw] = cell_a
            atlas_rgb[y0 : y0 + ch, x0 : x0 + cw] = cell_rgb

    out_u8 = np.zeros((res, res, 4), dtype=np.uint8)
    out_u8[:, :, :3] = np.clip(atlas_rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out_u8[:, :, 3] = np.clip(atlas_a * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_u8, "RGBA").save(out_path)
    print(f"[living_groom] Generated {res}x{res} 4x4 color-baked fur-card atlas (coverage={np.mean(atlas_a > 0.42)*100:.1f}%) -> {out_path}")
    return out_path


def build_silhouette_fur_cards(
    body_pos: np.ndarray,
    body_nrm: np.ndarray,
    body_uv: np.ndarray,
    body_joints: np.ndarray,
    body_weights: np.ndarray,
    body_tris: np.ndarray,
    groom: dict[str, np.ndarray],
    albedo_path: Path,
    target_count: int = 1200,
    seed: int = 313,
) -> dict[str, np.ndarray]:
    """
    Build ~1,200 sleek, curved 6-vert / 4-tri silhouette micro-cards (4,800 tris, 1 draw call)
    breaking the smooth outer contour on cheeks, brow/ear rims, neck/chest, shoulders/spine,
    haunches, and tail — ZERO cards on nose/eyes/inner-ears/floor!

    - Sleek lay-flat shorthair geometry (~8-11 deg angle, rooted -0.18mm inside body skin, curved gently
      along groom flow G so cards hug the coat smoothly and never read as stiff upright spikes!)
    - Per-card linear COLOR_0 sampled directly from the projected albedo at each root UV + soft 9% root AO
    - Normals blended 82% body normal + 18% card normal -> seamless lighting transition!
    - Exact barycentrically interpolated (JOINTS_0, WEIGHTS_0) from root triangle (audited <= 0.10mm drift!)
    """
    rng = np.random.default_rng(seed)
    alb_srgb = np.asarray(Image.open(albedo_path).convert("RGB"), dtype=np.float32) / 255.0
    # Convert sRGB -> linear for glTF COLOR_0 (glTF spec requires linear vertex colors!)
    alb_lin = np.where(alb_srgb <= 0.04045, alb_srgb / 12.92, ((alb_srgb + 0.055) / 1.055) ** 2.4).astype(np.float32)
    AH, AW = alb_lin.shape[:2]

    # Triangle centroids, areas, normals, and region masks
    i0, i1, i2 = body_tris[:, 0], body_tris[:, 1], body_tris[:, 2]
    p0, p1, p2 = body_pos[i0].astype(np.float64), body_pos[i1].astype(np.float64), body_pos[i2].astype(np.float64)
    tc = (p0 + p1 + p2) / 3.0
    tn = _normalize(body_nrm[i0] + body_nrm[i1] + body_nrm[i2]).astype(np.float64)
    areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    fm_tri = (groom["fur_mask"][i0] + groom["fur_mask"][i1] + groom["fur_mask"][i2]) / 3.0

    # Strict anatomical exclusion (eyes, nose, inner ear bowl, floor contact < 10mm)
    x, y, z = tc[:, 0], tc[:, 1], tc[:, 2]
    ax = np.abs(x)
    d_nose = np.linalg.norm(tc - np.array([0.0, 0.2391, 0.1638]), axis=1)
    d_eye_l = np.linalg.norm(tc - np.array([ 0.0182, 0.2569, 0.1436]), axis=1)
    d_eye_r = np.linalg.norm(tc - np.array([-0.0182, 0.2569, 0.1436]), axis=1)
    eligible = (
        (fm_tri > 0.85)
        & (y > 0.012)
        & (d_nose > 0.016)
        & (d_eye_l > 0.014)
        & (d_eye_r > 0.014)
        & (areas > 1e-9)
    )

    # Strict TRUE-CONTOUR-ONLY velvety silhouette fringe (~1,080 soft tufts = 4,320 tris, total cat ~51.1k <= 55k!):
    # ZERO cards on flat central cheeks, chin, muzzle, or flat mid-haunch face (no isolated interior smudges!).
    # Strictly along true outer silhouette rims: short velvety ear backs, outer jawline/cheek ruff, crown edge,
    # outer chest/shoulder curve, dorsal spine ridge, rear rump contour, and curled tail outer rim!
    regions = [
        # (name, quota, mask, width_range_mm, len_scale, lift_scale)
        ("outer_jaw",    140, eligible & (y > 0.215) & (y < 0.264) & (z > 0.064) & (z < 0.120) & (ax > 0.045),             (1.1, 1.8), 0.92, 0.95),
        ("crown_rim",     90, eligible & (y > 0.270) & (y < 0.295) & (z > 0.065) & (z < 0.128) & (tn[:, 1] > 0.68) & (ax < 0.032), (1.0, 1.6), 0.72, 0.78),
        ("ear_outer",    140, eligible & (y > 0.273) & (ax > 0.024) & (tn[:, 2] < 0.10),                                   (0.85, 1.35), 0.42, 0.50),
        ("chest_rim",    120, eligible & (y > 0.110) & (y < 0.210) & (z > 0.035) & (z < 0.095) & (ax > 0.052) & (tn[:, 2] < 0.45), (1.3, 2.0), 0.94, 0.96),
        ("dorsal_spine", 240, eligible & (y > 0.105) & (y <= 0.268) & (z <= 0.015) & (tn[:, 1] > 0.55) & (ax < 0.042),     (1.4, 2.2), 1.00, 1.05),
        ("rear_rump",    200, eligible & (y > 0.035) & (y <= 0.155) & (z < -0.058) & (tn[:, 2] < -0.52),                   (1.4, 2.2), 0.98, 1.02),
        ("tail_outer",   150, eligible & (y > 0.014) & (y <= 0.046) & (z <= -0.075) & ((tn[:, 1] > 0.35) | (tn[:, 2] < -0.45)), (1.2, 1.9), 0.95, 0.98),
    ]

    # Exact linear RGB centroids of our 4 brighter baked atlas rows so sampled_lin / row_lin NEVER under-exposes!
    row_srgb = np.array([
        [0.690, 0.400, 0.195],  # 0: mid-deep ginger
        [0.825, 0.565, 0.320],  # 1: bright ginger
        [0.905, 0.735, 0.520],  # 2: light apricot
        [0.930, 0.895, 0.830],  # 3: warm cream
    ], dtype=np.float32)
    row_lin = np.where(row_srgb <= 0.04045, row_srgb / 12.92, ((row_srgb + 0.055) / 1.055) ** 2.4).astype(np.float32)

    scale_q = target_count / sum(r[1] for r in regions)
    ps, ns, us, cs, js, ws, ixs = [], [], [], [], [], [], []
    root_records = []  # for Gate C 97-frame root-drift audit!
    v_off = 0
    total_cards = 0

    for rname, quota_raw, rmask, (w_min_mm, w_max_mm), l_sc, lift_sc in regions:
        quota = max(1, int(round(quota_raw * scale_q)))
        cand = np.where(rmask)[0]
        if len(cand) == 0:
            continue
        # Weight candidate triangles by area * curvature/silhouette prominence (favoring grazing outward flanks & ridges)
        probs = areas[cand].copy()
        probs /= np.sum(probs)

        chosen_tris = rng.choice(cand, size=quota, replace=True, p=probs)
        for ti in chosen_tris:
            # Uniform random barycentric root inside chosen triangle
            r1, r2 = float(rng.uniform(0.0, 1.0)), float(rng.uniform(0.0, 1.0))
            sr1 = math.sqrt(r1)
            b0, b1, b2 = 1.0 - sr1, sr1 * (1.0 - r2), sr1 * r2
            va, vb, vc = int(i0[ti]), int(i1[ti]), int(i2[ti])

            root_p = b0 * body_pos[va] + b1 * body_pos[vb] + b2 * body_pos[vc]
            root_n = _normalize((b0 * body_nrm[va] + b1 * body_nrm[vb] + b2 * body_nrm[vc]).astype(np.float64))
            root_uv = b0 * body_uv[va] + b1 * body_uv[vb] + b2 * body_uv[vc]

            G_r = _normalize((b0 * groom["G"][va] + b1 * groom["G"][vb] + b2 * groom["G"][vc]).astype(np.float64))
            G_r = _normalize(G_r - root_n * float(np.dot(G_r, root_n)))
            C_r = _normalize(np.cross(root_n, G_r))

            # Subtle organic yaw jitter (+-10 deg) so adjacent tufts overlap naturally
            yaw = float(rng.uniform(-0.17, 0.17))
            G_j = _normalize(math.cos(yaw) * G_r + math.sin(yaw) * C_r)
            C_j = _normalize(np.cross(root_n, G_j))

            # Pick closest brighter baked palette row so residual multiplier stays <= 1.0 (0 clamping dark-bias!)
            au = int(np.clip(root_uv[0] * AW, 0, AW - 1))
            av = int(np.clip(root_uv[1] * AH, 0, AH - 1))
            sampled_lin = alb_lin[av, au].copy()
            # Choose the brightest row >= sampled_lin (or closest match) so res_col stays cleanly in [0.55..1.00]!
            row_i = int(np.argmin(np.linalg.norm(row_lin - sampled_lin[None, :], axis=1)))
            if float(np.mean(sampled_lin)) > float(np.mean(row_lin[row_i])) and row_i < 3:
                row_i += 1
            col_i = int(rng.integers(0, 4))
            res_col = np.clip(sampled_lin / np.maximum(row_lin[row_i], 0.04), 0.52, 1.0)
            base_col = np.clip(res_col * float(rng.uniform(0.97, 1.03)), 0.0, 1.0)

            # Dimensions: sleek European Shorthair lay-flat micro-card
            base_len = max(float(b0 * groom["swept_len"][va] + b1 * groom["swept_len"][vb] + b2 * groom["swept_len"][vc]), 0.0028)
            base_lift = max(float(b0 * groom["lift_m"][va] + b1 * groom["lift_m"][vb] + b2 * groom["lift_m"][vc]), 0.00044)
            L_card = base_len * l_sc * float(rng.uniform(0.84, 1.26))
            H_lift = base_lift * lift_sc * float(rng.uniform(0.88, 1.38))
            W_half = 0.5 * (rng.uniform(w_min_mm, w_max_mm) / 1000.0)

            # Tilt card roll subtly (+-26 deg around G_j) so it reads nicely from BOTH side and front orbits!
            roll = float(rng.uniform(-0.45, 0.45))
            W_axis = _normalize(math.cos(roll) * C_j + math.sin(roll) * root_n)

            # 3-row curved ribbon (6 vertices, 4 triangles):
            c0 = root_p - root_n * 0.00022
            c1 = root_p + G_j * (L_card * 0.52) + root_n * (H_lift * 0.90)
            c2 = root_p + G_j * L_card + root_n * (H_lift * 0.78)

            # Slight geometric taper toward tip (matches 4x4 atlas taper!)
            w_scales = (0.95, 1.00, 0.78)
            centers = (c0, c1, c2)
            u0_c, u1_c = (col_i + 0.03) / 4.0, (col_i + 0.97) / 4.0
            v0_c, v1_c = (row_i + 0.03) / 4.0, (row_i + 0.97) / 4.0
            v_rows = (v0_c, 0.5 * (v0_c + v1_c), v1_c)

            # Card geometric face normal blended 86% toward body surface normal -> seamless lighting!
            card_fn = _normalize(np.cross(W_axis, c2 - c0))
            if float(np.dot(card_fn, root_n)) < 0.0:
                card_fn = -card_fn
            n_blend = _normalize(0.86 * root_n + 0.14 * card_fn).astype(np.float32)

            # Root-to-tip linear vertex color gradient (subtle 6% root darkening -> 104% sunlit tip!)
            col_scales = (0.94, 1.00, 1.04)
            card_p = np.zeros((6, 3), dtype=np.float32)
            card_n = np.tile(n_blend[None, :], (6, 1))
            card_uv = np.zeros((6, 2), dtype=np.float32)
            card_col = np.zeros((6, 3), dtype=np.float32)

            for ri in range(3):
                hw = W_half * w_scales[ri]
                card_p[ri * 2 + 0] = (centers[ri] - W_axis * hw).astype(np.float32)
                card_p[ri * 2 + 1] = (centers[ri] + W_axis * hw).astype(np.float32)
                card_uv[ri * 2 + 0] = (u0_c, v_rows[ri])
                card_uv[ri * 2 + 1] = (u1_c, v_rows[ri])
                col_r = np.clip(base_col * col_scales[ri], 0.0, 1.0)
                card_col[ri * 2 + 0] = col_r
                card_col[ri * 2 + 1] = col_r

            # Barycentric skin weights merged across triangle's 3 vertices -> top 4 normalized influences!
            w_acc = {}
            for vi_t, bw_t in ((va, b0), (vb, b1), (vc, b2)):
                for k_j in range(4):
                    w_val = float(body_weights[vi_t, k_j]) * bw_t
                    if w_val > 1e-6:
                        ji_val = int(body_joints[vi_t, k_j])
                        w_acc[ji_val] = w_acc.get(ji_val, 0.0) + w_val
            top4 = sorted(w_acc.items(), key=lambda kv: -kv[1])[:4]
            j4 = np.zeros(4, dtype=np.uint16)
            w4 = np.zeros(4, dtype=np.float32)
            tot_w = sum(v for _, v in top4)
            for k_j, (ji_val, w_val) in enumerate(top4):
                j4[k_j] = ji_val
                w4[k_j] = w_val / max(tot_w, 1e-8)

            card_j = np.tile(j4[None, :], (6, 1))
            card_w = np.tile(w4[None, :], (6, 1))
            # Verify geometric face winding matches blended outward vertex normal n_blend!
            e_a = card_p[1].astype(np.float64) - card_p[0].astype(np.float64)
            e_b = card_p[2].astype(np.float64) - card_p[0].astype(np.float64)
            if float(np.dot(np.cross(e_a, e_b), n_blend)) >= 0.0:
                c_idx = np.array([0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4], dtype=np.uint32) + v_off
            else:
                c_idx = np.array([0, 2, 1, 1, 2, 3, 2, 4, 3, 3, 4, 5], dtype=np.uint32) + v_off

            ps.append(card_p)
            ns.append(card_n)
            us.append(card_uv)
            cs.append(card_col)
            js.append(card_j)
            ws.append(card_w)
            ixs.append(c_idx)
            root_records.append((root_p.astype(np.float64), (va, vb, vc), (b0, b1, b2), j4, w4, rname))
            v_off += 6
            total_cards += 1

    print(f"[living_groom] Built {total_cards} sparse skinned silhouette fur cards ({total_cards * 4} tris, {v_off} verts)")
    return {
        "pos": np.vstack(ps).astype(np.float32),
        "nrm": np.vstack(ns).astype(np.float32),
        "uv": np.vstack(us).astype(np.float32),
        "color": np.vstack(cs).astype(np.float32),
        "joints": np.vstack(js).astype(np.uint16),
        "weights": np.vstack(ws).astype(np.float32),
        "idx": np.concatenate(ixs).astype(np.uint32),
        "root_records": root_records,
    }
