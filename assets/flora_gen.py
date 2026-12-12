#!/usr/bin/env python3
"""
Domain-Agnostic Parametric 3-Layer Botanical Generator (Herbs, Flowers, Vines, Shrubs & Trees).

Implements the BlueDraft Botanical Engineering Standard (`global/patterns/botanical-assets`):
  - L0: Optional container soil mound / flared root buttress
  - L1: Continuous tapered 3D cubic Bezier stems, catenary vines, petioles, or multi-level branching tree trunks/limbs/twigs
        with seamless cylindrical UVs and hypbr bark/stem PBR
  - L2: Multi-segment curved, V-cupped, drooping botanical leaf/frond/floret cards anchored precisely at each sprite's
        measured (u_anchor, v_anchor) from an NB3 Voronoi-dilated sprite atlas (`atlas.json`), placed with 137.508 deg
        golden-angle phyllotaxis, base-to-tip age scaling, spherical/canopy vertex-normal transfer, and baked COLOR_0 AO!

Supported generic archetypes:
  - bouquet        (cut radiating stems + multi-layered 3D floral cluster domes + lower serrated foliage)
  - rosette        (radiating curved herb/fern/succulent sprigs from a soil crown)
  - trailing_vine  (crowned + gravity-draped catenary vines with upward tip curl + petioles + leaves)
  - shrub          (2-level woody/green branching with broad curved fronds)
  - tree           (3-4 level parametric trunk -> boughs -> limbs -> twigs with bark PBR + compound twig canopy cards)

Outputs strictly valid glTF 2.0 GLBs (WebP production + optional PNG for Jolteon Metal 3 QA), flat top-level leaf nodes
compatible with BlueDraft Registry `decodeAsset`, `gltf_validator` (0 errors, 0 warnings), and BoneDry `tree_rig`.

Usage:
  python3 flora_gen.py --spec plant.flora.json --out plant.glb [--out-png plant_png.glb]
"""
import argparse
import io
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

GOLDEN_ANGLE = math.radians(137.50776405)


# ---------------- Math & Geometry Primitives (glTF Y-up, meters) ----------------

def norm3(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


def bezier_eval(p0, p1, p2, p3, t: float) -> np.ndarray:
    u = 1.0 - t
    return (u * u * u) * p0 + 3.0 * (u * u * t) * p1 + 3.0 * (u * t * t) * p2 + (t * t * t) * p3


def bezier_deriv(p0, p1, p2, p3, t: float) -> np.ndarray:
    u = 1.0 - t
    return 3.0 * (u * u) * (p1 - p0) + 6.0 * (u * t) * (p2 - p1) + 3.0 * (t * t) * (p3 - p2)


class MeshBuilder:
    def __init__(self):
        self.pos = []
        self.nrm = []
        self.uv = []
        self.col = []
        self.idx = []
        self.vcount = 0

    def add_mesh(self, pos, nrm, uv, idx, col=None):
        n = len(pos)
        if n == 0:
            return
        self.pos.append(np.asarray(pos, dtype=np.float32))
        self.nrm.append(np.asarray(nrm, dtype=np.float32))
        self.uv.append(np.asarray(uv, dtype=np.float32))
        if col is None:
            self.col.append(np.ones((n, 4), dtype=np.float32))
        else:
            self.col.append(np.asarray(col, dtype=np.float32))
        self.idx.append(np.asarray(idx, dtype=np.uint32) + self.vcount)
        self.vcount += n

    def finalize(self):
        if not self.pos:
            return None
        pos = np.concatenate(self.pos, axis=0)
        nrm = np.concatenate(self.nrm, axis=0)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
        uv = np.concatenate(self.uv, axis=0)
        col = np.clip(np.concatenate(self.col, axis=0), 0.0, 1.0)
        idx = np.concatenate(self.idx, axis=0)
        tan = compute_tangents(pos, nrm, uv, idx)
        return {"pos": pos, "nrm": nrm, "uv": uv, "col": col, "tan": tan, "idx": idx}


def compute_tangents(pos, nrm, uv, idx):
    tris = idx.reshape(-1, 3)
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    u0, u1, u2 = uv[tris[:, 0]], uv[tris[:, 1]], uv[tris[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    du1, dv1 = u1[:, 0] - u0[:, 0], u1[:, 1] - u0[:, 1]
    du2, dv2 = u2[:, 0] - u0[:, 0], u2[:, 1] - u0[:, 1]
    det = du1 * dv2 - du2 * dv1
    safe_det = np.where(np.abs(det) > 1e-12, det, 1.0)
    inv = np.where(np.abs(det) > 1e-12, 1.0 / safe_det, 0.0)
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


def add_tapered_tube(
    mb: MeshBuilder,
    pts: list[np.ndarray],
    radii: list[float],
    sides: int = 8,
    uv_v_scale: float = 2.0,
    uv_u_scale: float = 1.0,
    flare_lobes: int = 0,
    flare_amp: float = 0.0,
    color_base=(1.0, 1.0, 1.0),
    color_tip=(1.0, 1.0, 1.0),
    cap_tip: bool = True,
):
    """Add a smooth parallel-transport tapered curved stem/vine/branch tube."""
    n_rings = len(pts)
    if n_rings < 2:
        return
    # Compute parallel-transport frames along polyline
    tangents = []
    for i in range(n_rings):
        if i == 0:
            t = norm3(pts[1] - pts[0])
        elif i == n_rings - 1:
            t = norm3(pts[-1] - pts[-2])
        else:
            t = norm3(pts[i + 1] - pts[i - 1])
        tangents.append(t)

    t0 = tangents[0]
    ref = np.array([1.0, 0.0, 0.0]) if abs(t0[0]) < 0.85 else np.array([0.0, 0.0, 1.0])
    side_u = norm3(np.cross(ref, t0))
    side_v = norm3(np.cross(t0, side_u))
    frames = [(side_u, side_v)]
    for i in range(1, n_rings):
        ti = tangents[i]
        u_prev = frames[-1][0]
        u_cur = u_prev - np.dot(u_prev, ti) * ti
        if np.linalg.norm(u_cur) < 1e-6:
            ref = np.array([1.0, 0.0, 0.0]) if abs(ti[0]) < 0.85 else np.array([0.0, 0.0, 1.0])
            u_cur = np.cross(ref, ti)
        u_cur = norm3(u_cur)
        v_cur = norm3(np.cross(ti, u_cur))
        frames.append((u_cur, v_cur))

    arc_len = 0.0
    pos_list, nrm_list, uv_list, col_list = [], [], [], []
    cols_per_ring = sides + 1
    for i in range(n_rings):
        if i > 0:
            arc_len += float(np.linalg.norm(pts[i] - pts[i - 1]))
        frac = i / (n_rings - 1)
        u_vec, v_vec = frames[i]
        r_base = radii[i]
        c_rgb = [color_base[k] * (1.0 - frac) + color_tip[k] * frac for k in range(3)]
        for s in range(cols_per_ring):
            ang = 2.0 * math.pi * (s / sides)
            r = r_base
            if flare_lobes > 0 and frac < 0.28:
                f = (1.0 - frac / 0.28) ** 2
                r *= 1.0 + flare_amp * f * (0.5 + 0.5 * math.cos(flare_lobes * ang + 0.4))
            dir_r = math.cos(ang) * u_vec + math.sin(ang) * v_vec
            pos_list.append(pts[i] + r * dir_r)
            nrm_list.append(dir_r)
            uv_list.append([(s / sides) * uv_u_scale, arc_len * uv_v_scale])
            col_list.append([c_rgb[0], c_rgb[1], c_rgb[2], 1.0])

    idx = []
    for i in range(n_rings - 1):
        r0 = i * cols_per_ring
        r1 = (i + 1) * cols_per_ring
        for s in range(sides):
            a, b, c, d = r0 + s, r0 + s + 1, r1 + s, r1 + s + 1
            idx.extend([a, b, d, a, d, c])

    if cap_tip and radii[-1] > 1e-5:
        tip_i = len(pos_list)
        pos_list.append(pts[-1] + tangents[-1] * radii[-1] * 0.6)
        nrm_list.append(tangents[-1])
        uv_list.append([0.5, arc_len * uv_v_scale])
        col_list.append([color_tip[0], color_tip[1], color_tip[2], 1.0])
        r_last = (n_rings - 1) * cols_per_ring
        for s in range(sides):
            idx.extend([r_last + s, r_last + s + 1, tip_i])

    mb.add_mesh(pos_list, nrm_list, uv_list, idx, col_list)


def add_soil_mound(mb: MeshBuilder, center, radius: float, height: float, segs: int = 18):
    """Add a subtle organic domed potting-soil disc inside a pot/planter."""
    cx, cy, cz = center
    pos_list = [[cx, cy + height, cz]]
    nrm_list = [[0.0, 1.0, 0.0]]
    uv_list = [[0.5, 0.5]]
    col_list = [[0.22, 0.16, 0.11, 1.0]]
    rings = [0.55, 1.0]
    for ri, rf in enumerate(rings):
        y_off = height * (1.0 - rf * rf * 0.85)
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            x = cx + radius * rf * math.cos(a)
            z = cz + radius * rf * math.sin(a)
            pos_list.append([x, cy + y_off, z])
            nrm_list.append(norm3(np.array([math.cos(a) * 0.25 * rf, 1.0, math.sin(a) * 0.25 * rf])))
            uv_list.append([0.5 + 0.45 * rf * math.cos(a), 0.5 + 0.45 * rf * math.sin(a)])
            dark = 0.85 if ri == 1 else 1.0
            col_list.append([0.22 * dark, 0.16 * dark, 0.11 * dark, 1.0])
    idx = []
    for s in range(segs):
        sn = (s + 1) % segs
        idx.extend([0, 1 + sn, 1 + s])
        idx.extend([1 + s, 1 + sn, 1 + segs + sn, 1 + s, 1 + segs + sn, 1 + segs + s])
    mb.add_mesh(pos_list, nrm_list, uv_list, idx, col_list)


def add_curved_card(
    mb: MeshBuilder,
    sprite: dict,
    anchor_pos: np.ndarray,
    forward_dir: np.ndarray,
    up_hint: np.ndarray,
    length: float,
    arch: float = 0.22,
    cup: float = 0.12,
    twist_rad: float = 0.0,
    segs_l: int = 3,
    segs_w: int = 2,
    crown_center: np.ndarray | None = None,
    crown_normal_blend: float = 0.65,
    tint_rgb=(1.0, 1.0, 1.0),
    base_ao: float = 0.82,
    radial_dome: float = 0.0,
):
    """
    Build a bent, V-cupped, arched botanical leaf/frond/floret card anchored cleanly at sprite['anchor_norm'].
    forward_dir points from stem base toward leaf tip; up_hint points roughly normal to the leaf's upper surface.
    """
    fwd = norm3(forward_dir)
    right = np.cross(fwd, up_hint)
    if np.linalg.norm(right) < 1e-6:
        alt = np.array([1.0, 0.0, 0.0]) if abs(fwd[0]) < 0.85 else np.array([0.0, 0.0, 1.0])
        right = np.cross(fwd, alt)
    right = norm3(right)
    up = norm3(np.cross(right, fwd))

    u0, v0, u1, v1 = sprite["uv_rect"]
    aspect = float(sprite["aspect"])
    ax_norm, ay_norm = sprite["anchor_norm"]  # ax in [0,1], ay up from bottom [0,1]
    width = length * aspect

    grid_pos = np.zeros((segs_l + 1, segs_w + 1, 3), dtype=np.float64)
    grid_uv = np.zeros((segs_l + 1, segs_w + 1, 2), dtype=np.float32)

    for j in range(segs_l + 1):
        t = j / segs_l  # 0 at bottom (stem), 1 at top (tip)
        # Rotate right/up gently along length for organic twist
        tw = twist_rad * (t - ay_norm)
        ct, st = math.cos(tw), math.sin(tw)
        r_loc = ct * right + st * up
        u_loc = -st * right + ct * up

        l_coord = (t - ay_norm) * length
        # Midrib arch: rises gently near base, droops toward tip
        arch_z = math.sin(t * math.pi) * arch * length - (t * t) * (arch * 0.65) * length

        for i in range(segs_w + 1):
            s = i / segs_w  # 0 left, 1 right
            w_coord = (s - ax_norm) * width
            # Subtle V-cup along midrib (edges curve slightly up or down)
            sx = (s - 0.5) * 2.0
            cup_z = (sx * sx) * cup * width * (0.35 + 0.65 * math.sin(t * math.pi))
            # Optional spherical petal dome for radial floral clusters (hydrangeas!)
            dome_z = 0.0
            if radial_dome > 0.0:
                rx = (s - 0.5) * 2.0
                ry = (t - 0.5) * 2.0
                r2 = min(1.0, rx * rx + ry * ry)
                dome_z = (1.0 - r2) * radial_dome * length

            p = anchor_pos + fwd * l_coord + r_loc * w_coord + u_loc * (arch_z + cup_z + dome_z)
            grid_pos[j, i] = p
            # glTF V=0 is image top (v0), V=1 is image bottom (v1); t=0 is bottom (v1), t=1 is top (v0)
            grid_uv[j, i, 0] = u0 + s * (u1 - u0)
            grid_uv[j, i, 1] = v1 + t * (v0 - v1)

    # Compute local geometric normals + blend toward spherical crown normal for volumetric botanical shading!
    pos_flat = grid_pos.reshape(-1, 3)
    uv_flat = grid_uv.reshape(-1, 2)
    idx = []
    n_acc = np.zeros_like(pos_flat)
    stride = segs_w + 1
    for j in range(segs_l):
        for i in range(segs_w):
            a = j * stride + i
            b = a + 1
            c = a + stride
            d = c + 1
            idx.extend([a, b, d, a, d, c])
            for tri in ((a, b, d), (a, d, c)):
                fn = np.cross(pos_flat[tri[1]] - pos_flat[tri[0]], pos_flat[tri[2]] - pos_flat[tri[0]])
                for vi in tri:
                    n_acc[vi] += fn

    # Ensure geometric normals face roughly along `up`
    if np.mean(n_acc @ up) < 0.0:
        n_acc = -n_acc
    n_geo = n_acc / np.maximum(np.linalg.norm(n_acc, axis=1, keepdims=True), 1e-8)

    if crown_center is not None and crown_normal_blend > 0.0:
        out_dir = pos_flat - crown_center[None, :]
        out_dir = out_dir / np.maximum(np.linalg.norm(out_dir, axis=1, keepdims=True), 1e-8)
        n_final = n_geo * (1.0 - crown_normal_blend) + out_dir * crown_normal_blend
        n_final = n_final / np.maximum(np.linalg.norm(n_final, axis=1, keepdims=True), 1e-8)
    else:
        n_final = n_geo

    # Per-vertex AO (darker near stem base / crown core, brighter at sunlit tip!)
    cols = np.ones((len(pos_flat), 4), dtype=np.float32)
    for j in range(segs_l + 1):
        t = j / segs_l
        ao = base_ao + (1.0 - base_ao) * (t ** 0.75)
        for i in range(segs_w + 1):
            vi = j * stride + i
            cols[vi, 0] = tint_rgb[0] * ao
            cols[vi, 1] = tint_rgb[1] * ao
            cols[vi, 2] = tint_rgb[2] * ao

    mb.add_mesh(pos_flat, n_final, uv_flat, idx, cols)


# ---------------- 5 Generic Botanical Archetypes ----------------

def srgb_to_lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def build_trailing_vine(spec: dict, atlas: dict, rng: np.random.Generator):
    """Pothos / Ivy / Philodendron: soil mound + lush crown & cascading catenary vines + petioles + curved heart leaves."""
    soil_mb = MeshBuilder()
    stem_mb = MeshBuilder()
    leaf_mb = MeshBuilder()
    sprites = atlas["sprites"]
    mature = [s for s in sprites if s["row"] == 0] or sprites
    young = [s for s in sprites if s["row"] == 1] or sprites

    pot_r = float(spec.get("pot_radius_m", 0.092))
    soil_y = float(spec.get("soil_y_m", 0.145))
    pot_rim_y = float(spec.get("pot_rim_y_m", 0.168))
    cascade_dir = norm3(np.array(spec.get("cascade_dir", [0.0, 0.0, 1.0]), dtype=np.float64))  # +Z front toward viewer!
    cascade_side = norm3(np.cross(np.array([0.0, 1.0, 0.0]), cascade_dir))
    leaf_scale = float(spec.get("leaf_scale_m", 0.135))

    # L0: subtle dark potting soil mound inside planter
    add_soil_mound(soil_mb, (0.0, soil_y, 0.0), pot_r * 0.92, 0.016, segs=16)
    crown_center = np.array([0.0, pot_rim_y + 0.11, 0.04], dtype=np.float64)

    # 1. Dense upright & arching crown stems (full bushy dome overflowing the terracotta pot!)
    n_crown = int(spec.get("crown_stems", 32))
    for i in range(n_crown):
        ang = i * GOLDEN_ANGLE + rng.uniform(-0.18, 0.18)
        r0 = pot_r * rng.uniform(0.08, 0.72)
        rad_dir = np.array([math.cos(ang), 0.0, math.sin(ang)])
        p0 = np.array([rad_dir[0] * r0, soil_y + 0.004, rad_dir[2] * r0])
        h_stem = rng.uniform(0.10, 0.28)
        spread = rng.uniform(0.09, 0.28)
        p1 = p0 + np.array([0.0, h_stem * 0.68, 0.0]) + rad_dir * (spread * 0.22)
        p2 = p0 + np.array([0.0, h_stem * 1.04, 0.0]) + rad_dir * (spread * 0.70)
        p3 = p0 + np.array([0.0, h_stem * 0.76, 0.0]) + rad_dir * spread
        pts = [bezier_eval(p0, p1, p2, p3, k / 6.0) for k in range(7)]
        rads = [0.0038 * (1.0 - 0.55 * (k / 6.0)) for k in range(7)]
        add_tapered_tube(stem_mb, pts, rads, sides=5, color_base=(0.76, 0.78, 0.74), color_tip=(1.0, 1.0, 0.96))

        # Attach 2-3 mature/young leaves directly to stem nodes!
        for t_node in (0.55, 0.80, 1.0):
            if t_node < 0.70 and i % 3 == 0:
                continue
            pos = bezier_eval(p0, p1, p2, p3, t_node)
            tang = norm3(bezier_deriv(p0, p1, p2, p3, t_node))
            side_jit = rng.uniform(-0.42, 0.42)
            leaf_fwd = norm3(tang * 0.42 + rad_dir * 0.78 + np.array([0.0, -0.20 + (1.0 - t_node) * 0.38, 0.0]) + np.cross(np.array([0.0, 1.0, 0.0]), rad_dir) * side_jit)
            sp = mature[int(rng.integers(0, len(mature)))] if t_node < 0.88 else young[int(rng.integers(0, len(young)))]
            llen = leaf_scale * rng.uniform(0.88, 1.22) * (1.08 - 0.20 * t_node)
            tint = (rng.uniform(0.92, 1.08), rng.uniform(0.94, 1.08), rng.uniform(0.88, 1.02))
            add_curved_card(
                leaf_mb, sp, pos, leaf_fwd, np.array([0.0, 1.0, 0.0]), llen,
                arch=rng.uniform(0.18, 0.28), cup=rng.uniform(0.08, 0.16), twist_rad=rng.uniform(-0.22, 0.22),
                crown_center=crown_center, crown_normal_blend=0.62, tint_rgb=tint, base_ao=0.76,
            )

    # 2. Cascading trailing vines draping naturally over the front & sides of the planter!
    vines_cfg = spec.get("vines", [
        {"offset_side": -0.22, "drop": 0.34, "out": 0.15, "leaves": 10},
        {"offset_side": -0.12, "drop": 0.48, "out": 0.16, "leaves": 13},
        {"offset_side": -0.02, "drop": 0.56, "out": 0.17, "leaves": 15},
        {"offset_side":  0.08, "drop": 0.46, "out": 0.16, "leaves": 12},
        {"offset_side":  0.18, "drop": 0.36, "out": 0.15, "leaves": 10},
        {"offset_side":  0.25, "drop": 0.28, "out": 0.15, "leaves": 8},
    ])
    for vi, vc in enumerate(vines_cfg):
        off_s = float(vc["offset_side"])
        drop = float(vc["drop"])
        out_d = float(vc["out"])
        n_leaves = int(vc["leaves"])
        rim_dir = norm3(cascade_dir * 0.85 + cascade_side * (off_s * 3.8))
        p0 = np.array([rim_dir[0] * pot_r * 0.45, soil_y + 0.01, rim_dir[2] * pot_r * 0.45])
        p_rim = np.array([rim_dir[0] * (pot_r + 0.024), pot_rim_y + 0.030, rim_dir[2] * (pot_r + 0.024)]) + cascade_side * (off_s * 0.35)
        p_mid = p_rim + cascade_dir * (out_d * 0.72) + cascade_side * (off_s * 0.78 + rng.uniform(-0.028, 0.028)) + np.array([0.0, -drop * 0.48, 0.0])
        p_end = p_rim + cascade_dir * (out_d * 0.98) + cascade_side * (off_s * 1.05 + rng.uniform(-0.035, 0.035)) + np.array([0.0, -drop, 0.0])

        pts = []
        for k in range(5):
            t = k / 4.0
            c1 = p0 + np.array([0.0, 0.055, 0.0])
            c2 = p_rim + np.array([0.0, 0.025, 0.0]) - rim_dir * 0.02
            pts.append(bezier_eval(p0, c1, c2, p_rim, t))
        for k in range(1, 13):
            t = k / 12.0
            c1 = p_rim + cascade_dir * (out_d * 0.65) + np.array([0.0, -0.02, 0.0])
            c2 = p_mid + np.array([0.0, -drop * 0.35, 0.0]) + cascade_dir * 0.03
            p = bezier_eval(p_rim, c1, c2, p_end, t)
            p = p + cascade_side * (math.sin(t * 6.0 + vi * 1.3) * 0.020) + cascade_dir * ((t ** 3) * 0.024)
            pts.append(p)

        rads = [0.0034 * (1.0 - 0.56 * (k / (len(pts) - 1))) for k in range(len(pts))]
        add_tapered_tube(stem_mb, pts, rads, sides=5, color_base=(0.76, 0.78, 0.74), color_tip=(1.0, 1.0, 0.96))

        for li in range(n_leaves):
            u = 0.20 + (li / max(n_leaves - 1, 1)) * 0.78
            fidx = u * (len(pts) - 1)
            i0 = min(int(fidx), len(pts) - 2)
            frac = fidx - i0
            node_p = pts[i0] * (1.0 - frac) + pts[i0 + 1] * frac
            vine_t = norm3(pts[i0 + 1] - pts[i0])

            side_sign = 1.0 if (li + vi) % 2 == 0 else -1.0
            pet_dir = norm3(cascade_dir * 0.62 + cascade_side * (side_sign * 0.65) + np.array([0.0, -0.18, 0.0]))
            pet_len = rng.uniform(0.014, 0.024) * (1.05 - 0.28 * u)
            pet_end = node_p + pet_dir * pet_len
            add_tapered_tube(stem_mb, [node_p, node_p + pet_dir * pet_len * 0.5 + np.array([0.0, 0.004, 0.0]), pet_end],
                             [0.0017, 0.0014, 0.0011], sides=4, color_base=(0.82, 0.84, 0.80), color_tip=(1.0, 1.0, 0.96))

            leaf_fwd = norm3(vine_t * 0.48 + cascade_dir * 0.56 + cascade_side * (side_sign * 0.42) + np.array([0.0, -0.32, 0.0]))
            up_hint = norm3(cascade_dir * 0.78 + np.array([0.0, 0.62, 0.0]))
            sp = mature[int(rng.integers(0, len(mature)))] if u < 0.52 else young[int(rng.integers(0, len(young)))]
            llen = leaf_scale * (1.08 - 0.44 * u) * rng.uniform(0.90, 1.14)
            tint = (0.94 + 0.12 * u, 0.96 + 0.10 * u, 0.90 + 0.06 * u)
            add_curved_card(
                leaf_mb, sp, pet_end, leaf_fwd, up_hint, llen,
                arch=rng.uniform(0.16, 0.26), cup=rng.uniform(0.08, 0.14), twist_rad=rng.uniform(-0.22, 0.22),
                crown_center=crown_center, crown_normal_blend=0.52, tint_rgb=tint, base_ao=0.84,
            )

    return soil_mb.finalize(), stem_mb.finalize(), leaf_mb.finalize()


def build_bouquet(spec: dict, atlas: dict, rng: np.random.Generator):
    """Cut flower bouquet (Hydrangeas / Roses): radiating curved stems + serrated lower leaves + 3D multi-layered floret domes!"""
    stem_mb = MeshBuilder()
    foliage_mb = MeshBuilder()
    sprites = atlas["sprites"]
    flowers = [s for s in sprites if s["row"] == 0] or sprites
    leaves = [s for s in sprites if s["row"] == 1] or sprites

    neck_y = float(spec.get("vase_neck_y_m", 0.165))
    neck_r = float(spec.get("vase_neck_r_m", 0.056))
    bloom_scale = float(spec.get("bloom_scale_m", 0.135))
    leaf_scale = float(spec.get("leaf_scale_m", 0.145))

    crown_center = np.array([0.0, neck_y + 0.10, 0.0], dtype=np.float64)

    # 1. Lush radiating collar of serrated dark-green hydrangea leaves fanning out of the vase neck!
    n_leaves = int(spec.get("leaf_count", 14))
    for i in range(n_leaves):
        ang = i * GOLDEN_ANGLE + rng.uniform(-0.15, 0.15)
        rad = np.array([math.cos(ang), 0.0, math.sin(ang)])
        p0 = np.array([rad[0] * neck_r * 0.45, neck_y - 0.05, rad[2] * neck_r * 0.45])
        splay_r = neck_r + rng.uniform(0.035, 0.085)
        h_leaf = rng.uniform(0.02, 0.095)
        p1 = p0 + np.array([0.0, 0.06, 0.0]) + rad * 0.02
        p2 = np.array([rad[0] * splay_r * 0.78, neck_y + h_leaf + 0.015, rad[2] * splay_r * 0.78])
        p3 = np.array([rad[0] * splay_r, neck_y + h_leaf, rad[2] * splay_r])
        pts = [bezier_eval(p0, p1, p2, p3, k / 5.0) for k in range(6)]
        add_tapered_tube(stem_mb, pts, [0.0038 * (1.0 - 0.4 * k / 5.0) for k in range(6)], sides=5,
                         color_base=(0.20, 0.36, 0.15), color_tip=(0.28, 0.46, 0.20))

        leaf_fwd = norm3(rad * 0.88 + np.array([0.0, 0.28 - (i % 3) * 0.24, 0.0]))
        sp = leaves[i % len(leaves)]
        llen = leaf_scale * rng.uniform(0.86, 1.16)
        tint = (rng.uniform(0.90, 1.06), rng.uniform(0.92, 1.06), rng.uniform(0.88, 1.02))
        add_curved_card(
            foliage_mb, sp, p3, leaf_fwd, np.array([0.0, 1.0, 0.0]), llen,
            arch=rng.uniform(0.22, 0.32), cup=rng.uniform(0.10, 0.18), twist_rad=rng.uniform(-0.18, 0.18),
            crown_center=crown_center, crown_normal_blend=0.58, tint_rgb=tint, base_ao=0.76,
        )

    # 2. Multi-head sculptural 3D hydrangea blooms on arched woody-green stems!
    # Each bloom is a 3D crossed-cupped cluster of 4 overlapping floret cluster cards (NOT a sphere, NOT a flat sticker!)
    bloom_specs = spec.get("blooms", [
        {"dx":  0.00, "dy": 0.185, "dz":  0.01, "scale": 1.12},
        {"dx": -0.095, "dy": 0.135, "dz":  0.03, "scale": 1.04},
        {"dx":  0.095, "dy": 0.130, "dz":  0.025, "scale": 1.02},
        {"dx": -0.045, "dy": 0.145, "dz": -0.065, "scale": 0.96},
        {"dx":  0.055, "dy": 0.140, "dz": -0.060, "scale": 0.94},
        {"dx":  0.00, "dy": 0.105, "dz":  0.085, "scale": 0.96},
    ])
    for bi, bs in enumerate(bloom_specs):
        bx, by, bz = float(bs["dx"]), neck_y + float(bs["dy"]), float(bs["dz"])
        sc = float(bs["scale"]) * bloom_scale
        p0 = np.array([bx * 0.20, neck_y - 0.06, bz * 0.20])
        p3 = np.array([bx, by - sc * 0.18, bz])
        p1 = p0 + np.array([bx * 0.18, 0.08, bz * 0.18])
        p2 = p3 + np.array([-bx * 0.10, -0.05, -bz * 0.10])
        pts = [bezier_eval(p0, p1, p2, p3, k / 5.0) for k in range(6)]
        add_tapered_tube(stem_mb, pts, [0.0046 * (1.0 - 0.3 * k / 5.0) for k in range(6)], sides=5,
                         color_base=(0.24, 0.40, 0.18), color_tip=(0.32, 0.50, 0.24))

        head_center = np.array([bx, by, bz], dtype=np.float64)
        out_dir = norm3(head_center - np.array([0.0, neck_y, 0.0]))
        # 5 domed overlapping floral cluster cards forming a full volumetric 3D hydrangea pompom from ALL angles!
        orientations = [
            (out_dir, np.array([0.0, 1.0, 0.0]), 0.0),
            (norm3(out_dir + np.array([0.65, 0.25, 0.45])), np.array([0.0, 1.0, 0.0]), 0.9),
            (norm3(out_dir + np.array([-0.65, 0.20, 0.45])), np.array([0.0, 1.0, 0.0]), 1.9),
            (norm3(out_dir + np.array([0.25, 0.35, -0.75])), np.array([0.0, 1.0, 0.0]), 2.8),
            (norm3(out_dir + np.array([-0.25, -0.35, 0.75])), np.array([0.0, 1.0, 0.0]), 3.9),
        ]
        for oi, (n_face, ref_u, rot_a) in enumerate(orientations):
            sp = flowers[(bi + oi) % len(flowers)]
            # Construct card tangent frame whose normal faces `n_face`
            r_ax = norm3(np.cross(ref_u, n_face)) if np.linalg.norm(np.cross(ref_u, n_face)) > 1e-5 else np.array([1.0, 0.0, 0.0])
            f_ax = norm3(np.cross(n_face, r_ax))
            # Rotate f_ax inside the plane by rot_a
            f_rot = math.cos(rot_a) * f_ax + math.sin(rot_a) * r_ax
            # Slight offset outward along n_face so layered petal clusters create deep lush 3D volume
            c_pos = head_center + n_face * (sc * (0.14 if oi > 0 else 0.22))
            tint = (rng.uniform(0.95, 1.04), rng.uniform(0.95, 1.04), rng.uniform(0.92, 1.02))
            add_curved_card(
                foliage_mb, sp, c_pos, f_rot, n_face, sc * (1.02 if oi == 0 else 0.88),
                arch=0.04, cup=-0.06, segs_l=3, segs_w=3,
                crown_center=head_center - np.array([0.0, 0.04, 0.0]), crown_normal_blend=0.72,
                tint_rgb=tint, base_ao=0.88, radial_dome=0.22,
            )

    return None, stem_mb.finalize(), foliage_mb.finalize()


def build_rosette(spec: dict, atlas: dict, rng: np.random.Generator):
    """Culinary herbs / ferns / bushy potted plants: soil + radiating arching stems + feathery curved herb sprig cards."""
    soil_mb = MeshBuilder()
    stem_mb = MeshBuilder()
    foliage_mb = MeshBuilder()
    sprites = atlas["sprites"]
    row0 = [s for s in sprites if s["row"] == 0] or sprites  # rosemary
    row1 = [s for s in sprites if s["row"] == 1] or sprites  # flat-leaf parsley / culinary herb

    pot_r = float(spec.get("pot_radius_m", 0.078))
    soil_y = float(spec.get("soil_y_m", 0.132))
    sprig_h = float(spec.get("sprig_scale_m", 0.22))
    n_sprigs = int(spec.get("sprig_count", 28))
    mix_row1_ratio = float(spec.get("row1_ratio", 0.58))

    add_soil_mound(soil_mb, (0.0, soil_y, 0.0), pot_r * 0.90, 0.015, segs=16)
    crown_center = np.array([0.0, soil_y + sprig_h * 0.45, 0.0], dtype=np.float64)

    for i in range(n_sprigs):
        frac = i / max(n_sprigs - 1, 1)
        ang = i * GOLDEN_ANGLE + rng.uniform(-0.14, 0.14)
        rad_r = pot_r * 0.72 * math.sqrt(frac)
        rad_dir = np.array([math.cos(ang), 0.0, math.sin(ang)])
        base_p = np.array([rad_dir[0] * rad_r, soil_y + 0.008, rad_dir[2] * rad_r])

        splay = 0.18 + 0.68 * frac + rng.uniform(-0.08, 0.08)
        fwd = norm3(np.array([0.0, 1.0, 0.0]) + rad_dir * splay)
        up_hint = norm3(rad_dir * 0.7 + np.cross(np.array([0.0, 1.0, 0.0]), rad_dir) * rng.uniform(-0.9, 0.9))

        stem_top = base_p + fwd * 0.032
        add_tapered_tube(stem_mb, [base_p - np.array([0.0, 0.01, 0.0]), stem_top], [0.0024, 0.0016], sides=4,
                         color_base=(0.76, 0.78, 0.74), color_tip=(1.0, 1.0, 0.96))

        use_row1 = rng.random() < mix_row1_ratio
        pool = row1 if use_row1 else row0
        sp = pool[int(rng.integers(0, len(pool)))]
        llen = sprig_h * (1.10 - 0.34 * frac) * rng.uniform(0.88, 1.14)
        tint = (rng.uniform(0.90, 1.10), rng.uniform(0.94, 1.10), rng.uniform(0.86, 1.04))
        add_curved_card(
            foliage_mb, sp, base_p + fwd * 0.008, fwd, up_hint, llen,
            arch=rng.uniform(0.14, 0.28) * (0.6 + 0.8 * frac), cup=rng.uniform(0.06, 0.14),
            twist_rad=rng.uniform(-0.35, 0.35), segs_l=3, segs_w=2,
            crown_center=crown_center, crown_normal_blend=0.58, tint_rgb=tint, base_ao=0.72 + 0.14 * frac,
        )

    return soil_mb.finalize(), stem_mb.finalize(), foliage_mb.finalize()


def build_tree_or_shrub(spec: dict, atlas: dict, rng: np.random.Generator):
    """
    Parametric Multi-Level Branching Tree or Shrub (Weber-Penn inspired):
      Trunk (root flare + organic curve) -> Primary Boughs -> Secondary Limbs -> Tertiary Twigs -> Compound Twig Canopy Cards!
    """
    bark_mb = MeshBuilder()
    canopy_mb = MeshBuilder()
    sprites = atlas["sprites"]

    height = float(spec.get("height_m", 4.6))
    trunk_r = float(spec.get("trunk_radius_m", 0.18))
    levels = int(spec.get("levels", 3))  # 2 for shrub, 3 for hero tree
    bough_count = int(spec.get("boughs", 6))
    limbs_per_bough = int(spec.get("limbs_per_bough", 4))
    twigs_per_limb = int(spec.get("twigs_per_limb", 3))
    card_scale = float(spec.get("card_scale_m", 0.82))
    crown_center = np.array([0.0, height * 0.66, 0.0], dtype=np.float64)

    # 1. Main Trunk (flared root buttress -> gently sinuous trunk -> upper fork)
    trunk_top_y = height * float(spec.get("trunk_height_ratio", 0.56))
    lean_x = rng.uniform(-0.08, 0.08) * height
    lean_z = rng.uniform(-0.08, 0.08) * height
    t_p0 = np.array([0.0, 0.0, 0.0])
    t_p1 = np.array([lean_x * 0.35, trunk_top_y * 0.35, lean_z * 0.35])
    t_p2 = np.array([-lean_x * 0.25, trunk_top_y * 0.72, lean_z * 0.55])
    t_p3 = np.array([lean_x * 0.15, trunk_top_y, lean_z * 0.25])

    trunk_pts = [bezier_eval(t_p0, t_p1, t_p2, t_p3, k / 10.0) for k in range(11)]
    trunk_rads = [trunk_r * ((1.0 - 0.58 * (k / 10.0)) ** 0.85) for k in range(11)]
    add_tapered_tube(
        bark_mb, trunk_pts, trunk_rads, sides=12, uv_v_scale=1.1, uv_u_scale=1.5,
        flare_lobes=5, flare_amp=0.38, color_base=(0.82, 0.80, 0.78), color_tip=(0.95, 0.94, 0.92),
    )

    twig_anchors = []  # (pos, dir, scale_factor, height_norm)

    # 2. Primary Boughs branching with golden-angle phyllotaxis along upper trunk!
    bough_start_t = float(spec.get("bough_start_t", 0.54))
    for bi in range(bough_count):
        bt = bough_start_t + (bi / max(bough_count - 1, 1)) * (1.0 - bough_start_t)
        b_start = bezier_eval(t_p0, t_p1, t_p2, t_p3, bt)
        b_r0 = trunk_r * (1.0 - 0.52 * bt) * (0.58 if bi < bough_count - 1 else 0.54)
        az = bi * GOLDEN_ANGLE + rng.uniform(-0.22, 0.22)
        # Lower boughs splay wider; top central leader rises steeper!
        elev = math.radians(rng.uniform(28.0, 44.0) + bt * 24.0)
        b_len = height * rng.uniform(0.36, 0.48) * (1.12 - 0.30 * bt)
        b_dir = np.array([math.cos(az) * math.cos(elev), math.sin(elev), math.sin(az) * math.cos(elev)])

        bp1 = b_start + b_dir * (b_len * 0.38) + np.array([0.0, b_len * 0.08, 0.0])
        bp2 = b_start + b_dir * (b_len * 0.74) + np.array([0.0, b_len * 0.14, 0.0])
        bp3 = b_start + b_dir * b_len + np.array([0.0, b_len * 0.04, 0.0])
        b_pts = [bezier_eval(b_start, bp1, bp2, bp3, k / 7.0) for k in range(8)]
        b_rads = [b_r0 * (1.0 - 0.68 * (k / 7.0)) for k in range(8)]
        add_tapered_tube(bark_mb, b_pts, b_rads, sides=8, uv_v_scale=1.5, uv_u_scale=1.0,
                         color_base=(0.88, 0.86, 0.84), color_tip=(0.98, 0.96, 0.94))

        # 3. Secondary Limbs along each Primary Bough
        for li in range(limbs_per_bough):
            lt = 0.32 + (li / max(limbs_per_bough - 1, 1)) * 0.66
            l_start = bezier_eval(b_start, bp1, bp2, bp3, lt)
            b_tang = norm3(bezier_deriv(b_start, bp1, bp2, bp3, lt))
            l_r0 = b_r0 * (1.0 - 0.62 * lt) * 0.56
            side_sign = 1.0 if (li + bi) % 2 == 0 else -1.0
            lat_axis = norm3(np.cross(np.array([0.0, 1.0, 0.0]), b_tang))
            l_dir = norm3(b_tang * 0.65 + lat_axis * (side_sign * rng.uniform(0.45, 0.72)) + np.array([0.0, rng.uniform(0.18, 0.45), 0.0]))
            l_len = b_len * rng.uniform(0.42, 0.62) * (1.10 - 0.35 * lt)
            lp1 = l_start + l_dir * (l_len * 0.45) + np.array([0.0, l_len * 0.08, 0.0])
            lp2 = l_start + l_dir * (l_len * 0.82) + np.array([0.0, l_len * 0.06, 0.0])
            lp3 = l_start + l_dir * l_len + np.array([0.0, -l_len * 0.04, 0.0])
            l_pts = [bezier_eval(l_start, lp1, lp2, lp3, k / 5.0) for k in range(6)]
            l_rads = [l_r0 * (1.0 - 0.72 * (k / 5.0)) for k in range(6)]
            add_tapered_tube(bark_mb, l_pts, l_rads, sides=6, uv_v_scale=2.0, uv_u_scale=0.8)

            # Anchor foliage cluster at limb tip + tertiary twigs
            twig_anchors.append((lp3, l_dir, 1.05, float(lp3[1] / height)))
            if levels >= 3:
                for ti in range(twigs_per_limb):
                    tt = 0.38 + (ti / max(twigs_per_limb - 1, 1)) * 0.60
                    tw_start = bezier_eval(l_start, lp1, lp2, lp3, tt)
                    l_tang = norm3(bezier_deriv(l_start, lp1, lp2, lp3, tt))
                    tw_side = 1.0 if (ti + li) % 2 == 0 else -1.0
                    tw_lat = norm3(np.cross(np.array([0.0, 1.0, 0.0]), l_tang))
                    tw_dir = norm3(l_tang * 0.55 + tw_lat * (tw_side * rng.uniform(0.45, 0.80)) + np.array([0.0, rng.uniform(0.10, 0.48), 0.0]))
                    tw_len = l_len * rng.uniform(0.36, 0.56)
                    tw_end = tw_start + tw_dir * tw_len
                    add_tapered_tube(bark_mb, [tw_start, tw_start + tw_dir * tw_len * 0.5 + np.array([0.0, 0.03, 0.0]), tw_end],
                                     [max(l_r0 * 0.35, 0.008), max(l_r0 * 0.22, 0.005), 0.004], sides=4)
                    twig_anchors.append((tw_end, tw_dir, rng.uniform(0.84, 1.14), float(tw_end[1] / height)))
                    twig_anchors.append((tw_start + tw_dir * tw_len * 0.55, norm3(tw_dir + np.array([0.0, 0.35, 0.0])), rng.uniform(0.76, 1.02), float(tw_start[1] / height)))

    # 4. Populate volumetric L2 compound leaf-twig cluster cards at every twig anchor (crossed pairs for 3D fullness!)
    cards_per_anchor = int(spec.get("cards_per_anchor", 3))
    for ai, (apos, adir, sc_f, h_norm) in enumerate(twig_anchors):
        out_rad = norm3(apos - crown_center)
        for ci in range(cards_per_anchor):
            sp = sprites[(ai + ci) % len(sprites)]
            # Fan 3 curved twig clusters smoothly around each twig tip at 120deg-ish roll/yaw offsets
            phi = ci * GOLDEN_ANGLE + ai * 0.7
            lat = norm3(np.cross(np.array([0.0, 1.0, 0.0]), adir)) if abs(adir[1]) < 0.95 else np.array([1.0, 0.0, 0.0])
            ortho = norm3(np.cross(adir, lat))
            card_fwd = norm3(adir * 0.55 + out_rad * 0.45 + (math.cos(phi) * lat + math.sin(phi) * ortho) * 0.45)
            up_hint = norm3(out_rad * 0.65 + np.array([0.0, 0.60, 0.0]) + math.sin(phi) * lat * 0.40)

            llen = card_scale * sc_f * rng.uniform(0.85, 1.15)
            # Sunlit canopy color gradient: warmer brighter golden-green at top/outer crown, deeper emerald underneath
            dist_out = min(1.0, float(np.linalg.norm(apos - crown_center)) / max(height * 0.42, 0.5))
            sun_lift = 0.80 + 0.26 * np.clip(h_norm * 0.65 + dist_out * 0.35, 0.0, 1.0)
            tint = (
                sun_lift * rng.uniform(0.95, 1.08),
                sun_lift * rng.uniform(0.96, 1.06),
                sun_lift * rng.uniform(0.88, 1.00),
            )
            add_curved_card(
                canopy_mb, sp, apos, card_fwd, up_hint, llen,
                arch=rng.uniform(0.14, 0.26), cup=rng.uniform(0.08, 0.16), twist_rad=rng.uniform(-0.28, 0.28),
                segs_l=3, segs_w=2, crown_center=crown_center, crown_normal_blend=0.72,
                tint_rgb=tint, base_ao=0.74,
            )

    return None, bark_mb.finalize(), canopy_mb.finalize()


def add_palmate_fan(
    leaf_mb: MeshBuilder,
    sprites: list[dict],
    tip_pos: np.ndarray,
    petiole_dir: np.ndarray,
    leaflet_count: int,
    base_len: float,
    crown_center: np.ndarray,
    rng: np.random.Generator,
    droop_rad: float = 0.42,
    tint_rgb=(1.0, 1.0, 1.0),
):
    """
    Build a true 3D palmate compound umbrella fan (5-7 individual curved lanceolate leaflets radiating from one petiole tip!).
    Works agnostically for Pachira aquatica (Money Tree), Schefflera, Horse Chestnut, Japanese Maple, Lupines, etc.
    """
    # Establish an umbrella plane tilted gently toward the petiole's outward arc
    out_horiz = norm3(np.array([petiole_dir[0], 0.0, petiole_dir[2]], dtype=np.float64))
    if np.linalg.norm(np.array([petiole_dir[0], 0.0, petiole_dir[2]])) < 1e-4:
        out_horiz = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    # Normal of the palmate hub tilts slightly outward toward room light
    hub_up = norm3(np.array([0.0, 1.0, 0.0]) * 0.84 + out_horiz * 0.42)
    hub_right = norm3(np.cross(out_horiz, hub_up))
    hub_fwd = norm3(np.cross(hub_up, hub_right))

    # Arrange leaflets around the palmate hub: central leaflets longest pointing outward, flanking leaflets slightly shorter
    for li in range(leaflet_count):
        if leaflet_count == 5:
            # Classic 5-hand Pachira arrangement: wide front fan + 2 rear-side flanking leaflets
            ang = math.radians([-138.0, -72.0, 0.0, 72.0, 138.0][li]) + rng.uniform(-0.10, 0.10)
            size_w = [0.70, 0.92, 1.08, 0.92, 0.70][li]
        elif leaflet_count == 6:
            ang = math.radians([-148.0, -90.0, -32.0, 32.0, 90.0, 148.0][li]) + rng.uniform(-0.08, 0.08)
            size_w = [0.68, 0.88, 1.05, 1.05, 0.88, 0.68][li]
        else:
            # 7 leaflets radiating cleanly 360 deg
            ang = (2.0 * math.pi * li / leaflet_count) + rng.uniform(-0.08, 0.08)
            # Slightly larger on the outward side (cos(ang) > 0)
            size_w = 0.76 + 0.30 * (0.5 + 0.5 * math.cos(ang))

        rad_plane = math.cos(ang) * hub_fwd + math.sin(ang) * hub_right
        # Leaflets arch slightly upward right at the hub then droop gracefully like an umbrella!
        drop = droop_rad + rng.uniform(-0.12, 0.14)
        l_fwd = norm3(rad_plane * math.cos(drop) - hub_up * math.sin(drop))
        l_up = norm3(hub_up * math.cos(drop) + rad_plane * math.sin(drop))

        sp = sprites[int(rng.integers(0, len(sprites)))]
        llen = base_len * size_w * rng.uniform(0.92, 1.08)
        ltint = (
            tint_rgb[0] * rng.uniform(0.94, 1.06),
            tint_rgb[1] * rng.uniform(0.95, 1.05),
            tint_rgb[2] * rng.uniform(0.92, 1.04),
        )
        # Anchor each leaflet squarely inside the palmate petiole hub (zero center gap!)
        anchor = tip_pos - rad_plane * 0.002
        add_curved_card(
            leaf_mb, sp, anchor, l_fwd, l_up, llen,
            arch=rng.uniform(0.20, 0.30), cup=rng.uniform(0.06, 0.12), twist_rad=rng.uniform(-0.14, 0.14),
            segs_l=4, segs_w=2, crown_center=crown_center, crown_normal_blend=0.52,
            tint_rgb=ltint, base_ao=0.82,
        )


def build_indoor_tree(spec: dict, atlas: dict, rng: np.random.Generator):
    """
    Sculptural curved-trunk indoor tree (Ficus benghalensis 'Audrey', Ficus lyrata, Olive, Bonsai):
      L0 soil + optional fallen senescing leaves -> L1 sculptural S-curved woody trunk & spreading branches + petioles ->
      L2 individual broad curved leaves anchored cleanly at every petiole tip!
    """
    soil_mb = MeshBuilder()
    bark_mb = MeshBuilder()
    petiole_mb = MeshBuilder()
    leaf_mb = MeshBuilder()
    sprites = atlas["sprites"]
    mature = [s for s in sprites if s["row"] == 0] or sprites
    mid_age = [s for s in sprites if s["row"] == 1 and s["col"] < 2] or mature
    fallen_pool = [s for s in sprites if s["row"] == 1 and s["col"] == 2] or mid_age

    soil_y = float(spec.get("soil_y_m", 0.200))
    pot_r = float(spec.get("pot_radius_m", 0.108))
    add_soil_mound(soil_mb, (0.0, soil_y, 0.0), pot_r, 0.016, segs=18)

    # 1. Sculptural S-curved woody main trunk (matching real Banyan / Ficus Audrey natural bend!)
    trunk_ctrl = [
        np.array(p, dtype=np.float64)
        for p in spec.get("trunk_ctrl", [
            [0.00, soil_y - 0.02, 0.00],
            [-0.08, soil_y + 0.26, 0.06],
            [0.05, soil_y + 0.62, -0.02],
            [-0.02, soil_y + 0.98, 0.03],
        ])
    ]
    trunk_r0 = float(spec.get("trunk_radius_m", 0.0175))
    trunk_r1 = float(spec.get("trunk_tip_radius_m", 0.0075))
    n_t = 18
    t_pts = [bezier_eval(*trunk_ctrl, k / (n_t - 1)) for k in range(n_t)]
    # Add subtle natural Ficus node-ring swellings along the trunk!
    t_rads = [
        (trunk_r0 * (1.0 - k / (n_t - 1)) + trunk_r1 * (k / (n_t - 1))) * (1.0 + 0.04 * math.sin(k * 2.6))
        for k in range(n_t)
    ]
    add_tapered_tube(bark_mb, t_pts, t_rads, sides=10, uv_v_scale=2.2, uv_u_scale=1.0, flare_lobes=3, flare_amp=0.14)

    crown_center = np.array([0.0, soil_y + 0.68, 0.04], dtype=np.float64)
    leaf_scale = float(spec.get("leaf_scale_m", 0.175))

    def attach_audrey_leaf(
        node_p: np.ndarray,
        out_dir: np.ndarray,
        scale_f: float,
        young_prob: float = 0.25,
        pitch_bias: float = -0.10,
        senescing: bool = False,
    ):
        """Attach a short pale-green petiole + broad velvety oval leaf directly to a woody branch node."""
        # Broad oval leaf tilts outward & subtly downward so face + bold herringbone veins read clearly!
        l_fwd = norm3(out_dir * 0.88 + np.array([0.0, pitch_bias + rng.uniform(-0.22, 0.16), 0.0]))
        l_up = norm3(np.array([0.0, 1.0, 0.0]) * 0.74 + out_dir * 0.44)
        # Seat petiole cleanly 9mm into the leaf sprite's stem base so macro closeups never show an air gap!
        pet_len = rng.uniform(0.030, 0.048) * scale_f
        p_dir = norm3(out_dir + np.array([0.0, rng.uniform(0.08, 0.28), 0.0]))
        p_mid = node_p + p_dir * (pet_len * 0.55) + np.array([0.0, 0.005, 0.0])
        p_end = node_p + p_dir * pet_len
        p_seat = p_end + l_fwd * 0.012
        add_tapered_tube(petiole_mb, [node_p, p_mid, p_end, p_seat], [0.0029, 0.0024, 0.0020, 0.0014], sides=5)
        if senescing:
            sp = mid_age[int(rng.integers(0, len(mid_age)))]
            tint = (rng.uniform(1.06, 1.14), rng.uniform(1.00, 1.08), rng.uniform(0.52, 0.66))
        else:
            sp = mid_age[int(rng.integers(0, len(mid_age)))] if rng.random() < young_prob else mature[int(rng.integers(0, len(mature)))]
            tint = (rng.uniform(0.90, 1.02), rng.uniform(0.92, 1.03), rng.uniform(0.88, 0.99))
        llen = leaf_scale * scale_f * rng.uniform(0.88, 1.14)
        add_curved_card(
            leaf_mb, sp, p_end, l_fwd, l_up, llen,
            arch=rng.uniform(0.15, 0.25), cup=rng.uniform(0.10, 0.18), twist_rad=rng.uniform(-0.18, 0.18),
            segs_l=4, segs_w=3, crown_center=crown_center, crown_normal_blend=0.36,
            tint_rgb=tint, base_ao=0.84,
        )

    # 2. Asymmetric spreading woody branches (matching Photos 1, 4 & 5!)
    branches = spec.get("branches", [
        # Small low sprout right above soil pot (visible in Photo 1 & 5!)
        {"t": 0.14, "dir": [0.55, 0.40, 0.72], "len": 0.07, "leaves": 2, "scale": 0.62, "droop": 0.05},
        # Lower-left sweeping branch with cluster of broad leaves
        {"t": 0.34, "dir": [-0.88, 0.24, 0.42], "len": 0.36, "leaves": 7, "scale": 0.96, "droop": 0.16},
        # Mid-front drooping branch (iconic front cluster with broad oval leaves in Photo 4!)
        {"t": 0.44, "dir": [0.16, 0.16, 0.96], "len": 0.25, "leaves": 6, "scale": 0.98, "droop": 0.20, "pitch": -0.26, "senesce_last": True},
        # Lower-right subtle counter-branch
        {"t": 0.48, "dir": [0.78, 0.28, 0.46], "len": 0.26, "leaves": 5, "scale": 0.88, "droop": 0.12},
        # Mid-left long reaching woody branch (iconic silhouette in Photo 1 & 5!)
        {"t": 0.57, "dir": [-0.84, 0.38, -0.24], "len": 0.44, "leaves": 8, "scale": 1.04, "droop": 0.14},
        # Mid-right reaching branch
        {"t": 0.65, "dir": [0.80, 0.42, 0.50], "len": 0.34, "leaves": 7, "scale": 1.00, "droop": 0.10},
        # Upper-left crown branch
        {"t": 0.79, "dir": [-0.62, 0.58, 0.44], "len": 0.32, "leaves": 7, "scale": 1.06, "droop": 0.08},
        # Upper-back-right crown branch
        {"t": 0.87, "dir": [0.56, 0.64, -0.45], "len": 0.28, "leaves": 6, "scale": 0.98, "droop": 0.06},
        # Apical crown leader tuft
        {"t": 0.97, "dir": [0.05, 0.94, 0.24], "len": 0.20, "leaves": 8, "scale": 1.10, "droop": 0.04, "pitch": 0.06},
    ])
    for bi, br in enumerate(branches):
        bt = float(br["t"])
        b_start = bezier_eval(*trunk_ctrl, bt)
        b_dir = norm3(np.array(br["dir"], dtype=np.float64))
        b_len = float(br["len"])
        droop = float(br.get("droop", 0.10))
        pitch_b = float(br.get("pitch", -0.10))
        senesce_last = bool(br.get("senesce_last", False))
        b_r0 = (trunk_r0 * (1.0 - bt) + trunk_r1 * bt) * 0.66
        b_r1 = max(b_r0 * 0.42, 0.0034)

        bp1 = b_start + b_dir * (b_len * 0.38) + np.array([0.0, b_len * 0.06, 0.0])
        bp2 = b_start + b_dir * (b_len * 0.74) + np.array([0.0, b_len * (0.04 - droop * 0.5), 0.0])
        bp3 = b_start + b_dir * b_len + np.array([0.0, -b_len * droop, 0.0])
        b_pts = [bezier_eval(b_start, bp1, bp2, bp3, k / 6.0) for k in range(7)]
        b_rads = [b_r0 * (1.0 - k / 6.0) + b_r1 * (k / 6.0) for k in range(7)]
        add_tapered_tube(bark_mb, b_pts, b_rads, sides=7, uv_v_scale=3.0, uv_u_scale=1.0)

        # Attach broad velvety leaves in organic 3D spiral phyllotaxis clustered toward outer branch (NOT a flat fern ladder!)
        n_l = int(br["leaves"])
        sc = float(br.get("scale", 1.0))
        lat = norm3(np.cross(np.array([0.0, 1.0, 0.0]), b_dir)) if abs(b_dir[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
        ortho = norm3(np.cross(b_dir, lat))
        for li in range(n_l):
            # Cluster leaves naturally toward outer 58% of branch with subtle irregular spacing
            frac_l = (li / max(n_l - 1, 1)) if n_l > 1 else 1.0
            u = min(1.0, 0.40 + (frac_l ** 0.85) * 0.60 + rng.uniform(-0.04, 0.04))
            node_p = bezier_eval(b_start, bp1, bp2, bp3, u)
            tang = norm3(bezier_deriv(b_start, bp1, bp2, bp3, u))
            phi = li * GOLDEN_ANGLE + bi * 1.7 + rng.uniform(-0.25, 0.25)
            radial_b = math.cos(phi) * lat + math.sin(phi) * ortho
            if li == n_l - 1:
                out_d = norm3(tang * 0.78 + radial_b * 0.30 + np.array([0.0, 0.14, 0.0]))
            else:
                # 3D spiral around branch, biased slightly upward/outward toward light
                out_d = norm3(tang * 0.38 + radial_b * 0.78 + np.array([0.0, rng.uniform(0.02, 0.36), 0.0]))
            is_sen = senesce_last and (li == n_l - 1)
            attach_audrey_leaf(
                node_p, out_d, sc * (0.88 + 0.26 * frac_l),
                young_prob=0.34 if u > 0.78 else 0.16,
                pitch_bias=pitch_b + rng.uniform(-0.12, 0.12),
                senescing=is_sen,
            )

    # Also attach 7 direct trunk-node leaves along mid-to-upper trunk (leaving lower S-bend cleanly visible!)
    for ti, tu in enumerate((0.46, 0.56, 0.65, 0.73, 0.81, 0.88, 0.94)):
        np_t = bezier_eval(*trunk_ctrl, tu)
        ang = ti * GOLDEN_ANGLE + 0.4
        attach_audrey_leaf(np_t, norm3(np.array([math.cos(ang), 0.14, math.sin(ang)])), 0.98, young_prob=0.28, pitch_bias=-0.06)

    # 3. Realistic fallen curling yellow/dry Audrey leaves resting strictly inside the pot rim (zero pot-wall poke-through!)
    n_fallen = int(spec.get("fallen_leaves", 6))
    for fi in range(n_fallen):
        ang = fi * GOLDEN_ANGLE + rng.uniform(-0.22, 0.22)
        rr = pot_r * rng.uniform(0.22, 0.44)
        fp = np.array([math.cos(ang) * rr, soil_y + 0.015 + fi * 0.0028, math.sin(ang) * rr])
        # Orient tangentially around the trunk so leaf stays completely inside the nursery pot cylinder!
        tang_yaw = ang + math.pi * 0.5 + rng.uniform(-0.45, 0.45)
        f_fwd = np.array([math.cos(tang_yaw), rng.uniform(0.04, 0.14), math.sin(tang_yaw)])
        f_up = norm3(np.array([rng.uniform(-0.22, 0.22), 1.0, rng.uniform(-0.22, 0.22)]))
        sp = fallen_pool[fi % len(fallen_pool)]
        flen = min(pot_r * 0.82, rng.uniform(0.072, 0.094))
        v_start = len(leaf_mb.pos)
        add_curved_card(
            leaf_mb, sp, fp, f_fwd, f_up, flen,
            arch=rng.uniform(-0.20, 0.22), cup=rng.uniform(0.18, 0.28), twist_rad=rng.uniform(-0.22, 0.22),
            segs_l=3, segs_w=2, crown_center=None, crown_normal_blend=0.0,
            tint_rgb=(rng.uniform(0.92, 1.04), rng.uniform(0.86, 1.00), rng.uniform(0.74, 0.90)), base_ao=0.86,
        )
        # Hard cylindrical containment inside nursery pot inner wall (pot_r * 0.88)
        p_arr = leaf_mb.pos[v_start]
        rad_xz = np.sqrt(p_arr[:, 0] ** 2 + p_arr[:, 2] ** 2)
        max_r = pot_r * 0.86
        over = rad_xz > max_r
        if np.any(over):
            scale_r = max_r / rad_xz[over]
            p_arr[over, 0] *= scale_r
            p_arr[over, 2] *= scale_r
            p_arr[over, 1] += (rad_xz[over] - max_r) * 0.35  # natural gentle curl up against inner pot wall!

    return soil_mb.finalize(), bark_mb.finalize(), petiole_mb.finalize(), leaf_mb.finalize()


def build_braided_palmate(spec: dict, atlas: dict, rng: np.random.Generator):
    """
    Braided-trunk palmate tropical houseplant (Pachira aquatica / Money Tree, braided Schefflera):
      L0 soil -> L1 genuine multi-strand 3D helical braided woody trunk + long slender arching green petioles ->
      L2 true 3D 5-to-7-leaflet palmate umbrella compound leaf fans at every petiole tip + lower juvenile shoots!
    """
    soil_mb = MeshBuilder()
    bark_mb = MeshBuilder()
    petiole_mb = MeshBuilder()
    leaf_mb = MeshBuilder()
    sprites = atlas["sprites"]
    mature = [s for s in sprites if s["row"] == 0] or sprites
    young = [s for s in sprites if s["row"] == 1] or sprites

    soil_y = float(spec.get("soil_y_m", 0.180))
    pot_r = float(spec.get("pot_radius_m", 0.084))
    braid_h = float(spec.get("braid_height_m", 0.44))
    n_strands = int(spec.get("braid_strands", 5))
    braid_turns = float(spec.get("braid_turns", 1.75))
    braid_r_base = float(spec.get("braid_radius_base_m", 0.030))
    braid_r_top = float(spec.get("braid_radius_top_m", 0.022))
    strand_r0 = float(spec.get("strand_radius_base_m", 0.0145))
    strand_r1 = float(spec.get("strand_radius_top_m", 0.0085))

    add_soil_mound(soil_mb, (0.0, soil_y, 0.0), pot_r, 0.014, segs=18)

    # 1. Genuine 3D Multi-Strand Helical Braided Woody Trunk (snug over/under weave + swollen root collars!)
    n_steps = 28
    strand_tops = []
    for k in range(n_strands):
        phase = 2.0 * math.pi * k / n_strands
        pts = []
        rads = []
        for s in range(n_steps):
            t = s / (n_steps - 1)
            y = soil_y - 0.015 + t * (braid_h + 0.015)
            # Natural looser helical plait with alternating over-under radial modulation
            theta = phase + t * braid_turns * 2.0 * math.pi
            r_env = braid_r_base * (1.0 - t) + braid_r_top * t
            # Flared swollen trunk root collars right above soil + natural spread at top woody crown stubs
            if t < 0.16:
                r_env *= 1.0 + 0.24 * ((1.0 - t / 0.16) ** 2)
            elif t > 0.78:
                r_env *= 1.0 + 0.52 * (((t - 0.78) / 0.22) ** 1.8)
            weave = 1.0 + 0.16 * math.sin(theta * 2.0 + k * 1.4)
            x = r_env * weave * math.cos(theta)
            z = r_env * weave * math.sin(theta)
            pts.append(np.array([x, y, z], dtype=np.float64))
            r_s = (strand_r0 * (1.0 - t) + strand_r1 * t) * (1.16 if t < 0.14 else 1.0)
            rads.append(r_s)
        add_tapered_tube(bark_mb, pts, rads, sides=9, uv_v_scale=2.2, uv_u_scale=1.0,
                         color_base=(0.82, 0.80, 0.76), color_tip=(0.98, 0.96, 0.92))
        strand_tops.append((pts[-1], norm3(pts[-1] - pts[-3])))

    crown_y = soil_y + braid_h
    crown_center = np.array([0.0, crown_y + 0.24, 0.0], dtype=np.float64)

    # 2. Upper canopy: lush arching green shoots/petioles + 5-to-7-leaflet palmate umbrella fans!
    n_fronds = int(spec.get("frond_count", 26))
    leaflet_len = float(spec.get("leaflet_scale_m", 0.220))
    for i in range(n_fronds):
        frac = i / max(n_fronds - 1, 1)
        st_pos, _ = strand_tops[i % len(strand_tops)]
        ang = i * GOLDEN_ANGLE + rng.uniform(-0.18, 0.18)
        rad = np.array([math.cos(ang), 0.0, math.sin(ang)])

        # Multi-tiered umbrella canopy: tall upright central crowns + airy mid fronds + sweeping outer shoots!
        is_sweeping = (i >= n_fronds - 4)
        is_tall_crown = (i < 5)
        if is_sweeping:
            # Long graceful sweeping outer petioles (matching Photo 3's right-draping fronds!)
            tier_h = rng.uniform(0.18, 0.34)
            tier_r = rng.uniform(0.36, 0.52)
        elif is_tall_crown:
            # Taller airy central shoots breaking up the umbrella dome cleanly!
            tier_h = rng.uniform(0.48, 0.66)
            tier_r = rng.uniform(0.10, 0.26)
        else:
            tier_h = rng.uniform(0.18, 0.50) * (0.60 + 0.55 * (1.0 - frac * 0.40))
            tier_r = rng.uniform(0.16, 0.40) * (0.48 + 0.64 * frac)

        p0 = st_pos + np.array([0.0, -0.02 + rng.uniform(-0.02, 0.03), 0.0])
        p1 = p0 + np.array([0.0, tier_h * 0.72, 0.0]) + rad * (tier_r * 0.24)
        p2 = p0 + np.array([0.0, tier_h * 1.08, 0.0]) + rad * (tier_r * 0.70)
        p3 = p0 + np.array([0.0, tier_h * (0.64 if is_sweeping else 0.84), 0.0]) + rad * tier_r

        p_pts = [bezier_eval(p0, p1, p2, p3, k / 7.0) for k in range(8)]
        p_rads = [0.0040 * (1.0 - 0.50 * (k / 7.0)) for k in range(8)]
        add_tapered_tube(petiole_mb, p_pts, p_rads, sides=5)

        tip_dir = norm3(p3 - p0)
        n_lf = 5 if rng.random() < 0.52 else (6 if rng.random() < 0.65 else 7)
        pool = young if tier_h > 0.38 else mature
        sc = leaflet_len * rng.uniform(0.86, 1.16) * (1.04 - 0.14 * frac)
        # Rich deep tropical emerald green
        tint = (rng.uniform(0.86, 0.98), rng.uniform(0.90, 1.02), rng.uniform(0.84, 0.96))
        add_palmate_fan(
            leaf_mb, pool, p3, tip_dir, n_lf, sc, crown_center, rng,
            droop_rad=rng.uniform(0.34, 0.54), tint_rgb=tint,
        )

    # 3. Delicate lower juvenile 5-leaflet shoots sprouting directly from lower-mid braided trunk (iconic detail in Photo 2!)
    n_lower = int(spec.get("lower_shoots", 9))
    for ji in range(n_lower):
        ang = ji * GOLDEN_ANGLE + 0.85
        rad = np.array([math.cos(ang), 0.0, math.sin(ang)])
        jy = soil_y + braid_h * rng.uniform(0.18, 0.76)
        p0 = np.array([rad[0] * braid_r_base * 0.82, jy, rad[2] * braid_r_base * 0.82])
        s_len = rng.uniform(0.10, 0.21)
        p1 = p0 + rad * (s_len * 0.45) + np.array([0.0, 0.032, 0.0])
        p2 = p0 + rad * (s_len * 0.82) + np.array([0.0, 0.012, 0.0])
        p3 = p0 + rad * s_len + np.array([0.0, -0.025, 0.0])
        p_pts = [bezier_eval(p0, p1, p2, p3, k / 5.0) for k in range(6)]
        add_tapered_tube(petiole_mb, p_pts, [0.0024 * (1.0 - 0.45 * k / 5.0) for k in range(6)], sides=4)

        add_palmate_fan(
            leaf_mb, young, p3, norm3(p3 - p0), 5, leaflet_len * rng.uniform(0.42, 0.64),
            crown_center, rng, droop_rad=rng.uniform(0.24, 0.40),
            tint_rgb=(rng.uniform(0.88, 1.00), rng.uniform(0.92, 1.04), rng.uniform(0.86, 0.98)),
        )

    return soil_mb.finalize(), bark_mb.finalize(), petiole_mb.finalize(), leaf_mb.finalize()


# ---------------- glTF 2.0 Writer (WebP + PNG QA, MASK foliage + Bark/Stem PBR) ----------------

def encode_im(im: Image.Image, fmt: str, q: int = 92) -> bytes:
    buf = io.BytesIO()
    if fmt == "webp":
        im.save(buf, format="WEBP", quality=q, method=4)
    else:
        im.save(buf, format="PNG", compress_level=6)
    return buf.getvalue()


def write_flora_glb(
    out_path: Path,
    nodes_data: list[dict],
    use_webp: bool = True,
):
    """
    Write flat top-level glTF 2.0 GLB with RGBA alpha-MASK foliage, COLOR_0 vertex AO/tints,
    tangent-space normals, and ORM textures. Verified 0 errors / 0 warnings in gltf_validator.
    """
    bin_buf = bytearray()
    bvs, accs, imgs, texs, mats, meshes, nodes = [], [], [], [], [], [], []
    samplers = [
        {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497},  # repeat (bark)
        {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071},  # clamp (atlas)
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
    used_exts = {"EXT_texture_webp"} if use_webp else set()

    def add_tex(im: Image.Image, sampler_idx: int, q: int = 92):
        bv = add_bv(encode_im(im, fmt, q=q))
        img_i = len(imgs)
        imgs.append({"bufferView": bv, "mimeType": mime})
        tex_i = len(texs)
        if use_webp:
            texs.append({"sampler": sampler_idx, "extensions": {"EXT_texture_webp": {"source": img_i}}})
        else:
            texs.append({"sampler": sampler_idx, "source": img_i})
        return tex_i

    for nd in nodes_data:
        m = nd["mesh"]
        if m is None:
            continue
        ms = nd["mat"]
        mat_i = len(mats)
        pbr = {}
        mat_obj = {"name": ms["name"], "doubleSided": bool(ms.get("doubleSided", False))}
        if "atlas_dir" in ms:
            adir = Path(ms["atlas_dir"])
            alb_im = Image.open(adir / "albedo_alpha.png").convert("RGBA")
            nrm_im = Image.open(adir / "normal.png").convert("RGB")
            orm_im = Image.open(adir / "orm.png").convert("RGB")
            max_dim = int(ms.get("max_dim", 1024))
            if max(alb_im.size) > max_dim:
                alb_im = alb_im.resize((max_dim, max_dim), Image.Resampling.LANCZOS)
                nrm_im = nrm_im.resize((max_dim, max_dim), Image.Resampling.LANCZOS)
                orm_im = orm_im.resize((max_dim, max_dim), Image.Resampling.LANCZOS)
            t_alb = add_tex(alb_im, 1, q=92)
            t_nrm = add_tex(nrm_im, 1, q=95)
            t_orm = add_tex(orm_im, 1, q=95)
            pbr["baseColorTexture"] = {"index": t_alb}
            pbr["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
            pbr["metallicRoughnessTexture"] = {"index": t_orm}
            pbr["metallicFactor"] = 0.0
            pbr["roughnessFactor"] = 1.0
            mat_obj["normalTexture"] = {"index": t_nrm, "scale": float(ms.get("normal_scale", 0.65))}
            mat_obj["occlusionTexture"] = {"index": t_orm, "strength": float(ms.get("ao_strength", 0.45))}
            mat_obj["alphaMode"] = "MASK"
            mat_obj["alphaCutoff"] = float(ms.get("alphaCutoff", 0.45))
        elif "bark_dir" in ms:
            bdir = Path(ms["bark_dir"])
            alb_im = Image.open(bdir / "albedo_delit.webp").convert("RGB")
            nrm_im = Image.open(bdir / "normal.webp").convert("RGB")
            orm_im = Image.open(bdir / "orm.webp").convert("RGB")
            if abs(float(ms.get("bark_contrast", 1.0)) - 1.0) > 1e-3:
                alb_im = ImageEnhance.Contrast(alb_im).enhance(float(ms["bark_contrast"]))
            if abs(float(ms.get("bark_saturation", 1.0)) - 1.0) > 1e-3:
                alb_im = ImageEnhance.Color(alb_im).enhance(float(ms["bark_saturation"]))
            if abs(float(ms.get("bark_brightness", 1.0)) - 1.0) > 1e-3:
                alb_im = ImageEnhance.Brightness(alb_im).enhance(float(ms["bark_brightness"]))
            if ms.get("bark_tint"):
                arr = np.asarray(alb_im, dtype=np.float32) / 255.0
                arr = np.clip(arr * np.array(ms["bark_tint"], dtype=np.float32)[None, None, :], 0.0, 1.0)
                alb_im = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), "RGB")
            t_alb = add_tex(alb_im, 0, q=92)
            t_nrm = add_tex(nrm_im, 0, q=95)
            t_orm = add_tex(orm_im, 0, q=95)
            pbr["baseColorTexture"] = {"index": t_alb}
            pbr["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
            pbr["metallicRoughnessTexture"] = {"index": t_orm}
            pbr["metallicFactor"] = 0.0
            pbr["roughnessFactor"] = 1.0
            mat_obj["normalTexture"] = {"index": t_nrm, "scale": float(ms.get("normal_scale", 0.75))}
            mat_obj["occlusionTexture"] = {"index": t_orm, "strength": float(ms.get("ao_strength", 0.60))}
        else:
            # Explicit linear baseColorFactor (works cleanly in BOTH Jolteon PT AND Three.js WebGL2!)
            col_srgb = ms.get("color_srgb", [0.24, 0.42, 0.19])
            pbr["baseColorFactor"] = [srgb_to_lin(col_srgb[0]), srgb_to_lin(col_srgb[1]), srgb_to_lin(col_srgb[2]), 1.0]
            pbr["metallicFactor"] = 0.0
            pbr["roughnessFactor"] = float(ms.get("roughness", 0.68))

        mat_obj["pbrMetallicRoughness"] = pbr
        mats.append(mat_obj)

        pos_a = add_acc(m["pos"].astype("<f4"), 5126, "VEC3", target=34962, with_minmax=True)
        nrm_a = add_acc(m["nrm"].astype("<f4"), 5126, "VEC3", target=34962)
        col_a = add_acc(m["col"].astype("<f4"), 5126, "VEC4", target=34962)
        attrs = {"POSITION": pos_a, "NORMAL": nrm_a, "COLOR_0": col_a}
        if "atlas_dir" in ms or "bark_dir" in ms:
            uv_a = add_acc(m["uv"].astype("<f4"), 5126, "VEC2", target=34962)
            tan_a = add_acc(m["tan"].astype("<f4"), 5126, "VEC4", target=34962)
            attrs["TEXCOORD_0"] = uv_a
            attrs["TANGENT"] = tan_a

        idx = m["idx"]
        idx_a = add_acc(idx.astype("<u2"), 5123, "SCALAR", target=34963) if len(m["pos"]) <= 65535 else add_acc(idx.astype("<u4"), 5125, "SCALAR", target=34963)
        mi = len(meshes)
        meshes.append({"name": nd["name"], "primitives": [{"attributes": attrs, "indices": idx_a, "material": mat_i}]})
        nodes.append({"name": nd["name"], "mesh": mi})

    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)
    g = {
        "asset": {"version": "2.0", "generator": "BlueDraft-FloraGen"},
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(jb), 0x4E4F534A)
        + jb
        + struct.pack("<II", len(bin_buf), 0x004E4942)
        + bytes(bin_buf)
    )
    tris = sum(len(n["mesh"]["idx"]) // 3 for n in nodes_data if n["mesh"] is not None)
    print(f"Wrote {out_path} ({total / 1024:.1f} KB, nodes={len(nodes)}, tris={tris})")


def generate_flora_nodes(spec: dict, base_dir: Path):
    """Build (optional soil, stem/bark, foliage) flat top-level nodes for a declarative botanical spec."""
    atlas_dir = (base_dir / spec["atlas"]).resolve()
    atlas = json.loads((atlas_dir / "atlas.json").read_text())
    rng = np.random.default_rng(int(spec.get("seed", 42)))
    archetype = spec["archetype"]
    name_prefix = spec.get("name", archetype)

    m_petiole = None
    if archetype == "trailing_vine":
        m_soil, m_stem, m_leaf = build_trailing_vine(spec, atlas, rng)
    elif archetype == "bouquet":
        m_soil, m_stem, m_leaf = build_bouquet(spec, atlas, rng)
    elif archetype == "rosette":
        m_soil, m_stem, m_leaf = build_rosette(spec, atlas, rng)
    elif archetype in ("tree", "shrub"):
        m_soil, m_stem, m_leaf = build_tree_or_shrub(spec, atlas, rng)
    elif archetype == "indoor_tree":
        m_soil, m_stem, m_petiole, m_leaf = build_indoor_tree(spec, atlas, rng)
    elif archetype == "braided_palmate":
        m_soil, m_stem, m_petiole, m_leaf = build_braided_palmate(spec, atlas, rng)
    else:
        raise ValueError(f"Unknown botanical archetype: {archetype}")

    off = np.array(spec.get("offset_m", [0.0, 0.0, 0.0]), dtype=np.float32)
    clip_min_z = spec.get("clip_min_z_m")
    for m in (m_soil, m_stem, m_petiole, m_leaf):
        if m is None:
            continue
        if np.any(off != 0.0):
            m["pos"] = m["pos"] + off[None, :]
        # Wall-aware phototropic clamp: keep shelf plants cleanly in front of interior walls (never piercing drywall!)
        if clip_min_z is not None:
            z_lim = float(clip_min_z)
            behind = m["pos"][:, 2] < z_lim
            if np.any(behind):
                excess = z_lim - m["pos"][behind, 2]
                m["pos"][behind, 2] = z_lim + np.minimum(excess * 0.15, 0.015)
                m["pos"][behind, 1] += excess * 0.25

    stem_mat = {
        "name": f"{name_prefix}_stems",
        "color_srgb": spec.get("stem_color_srgb", [0.24, 0.42, 0.19]),
        "roughness": 0.68,
    }
    if "bark" in spec:
        stem_mat["bark_dir"] = str((base_dir / spec["bark"]).resolve())
        stem_mat["normal_scale"] = float(spec.get("bark_normal_scale", 0.78))
        stem_mat["ao_strength"] = float(spec.get("bark_ao_strength", 0.62))
        if "bark_tint" in spec:
            stem_mat["bark_tint"] = spec["bark_tint"]
        if "bark_brightness" in spec:
            stem_mat["bark_brightness"] = spec["bark_brightness"]
        if "bark_contrast" in spec:
            stem_mat["bark_contrast"] = spec["bark_contrast"]
        if "bark_saturation" in spec:
            stem_mat["bark_saturation"] = spec["bark_saturation"]

    leaf_mat = {
        "name": f"{name_prefix}_foliage",
        "atlas_dir": str(atlas_dir),
        "doubleSided": True,
        "alphaCutoff": float(spec.get("alpha_cutoff", 0.45)),
        "normal_scale": float(spec.get("leaf_normal_scale", 0.65)),
        "ao_strength": float(spec.get("leaf_ao_strength", 0.42)),
        "max_dim": int(spec.get("atlas_max_dim", 1024)),
    }
    out = []
    if m_soil is not None and spec.get("include_soil", True):
        m_soil["col"][:, :3] = 1.0
        out.append({
            "name": f"{name_prefix}_soil",
            "mesh": m_soil,
            "mat": {"name": f"{name_prefix}_soil", "color_srgb": [0.16, 0.12, 0.08], "roughness": 0.92},
        })
    if m_stem is not None and "bark" not in spec:
        m_stem["col"][:, :3] = np.clip(m_stem["col"][:, :3], 0.72, 1.0)
    out.append({"name": f"{name_prefix}_stems", "mesh": m_stem, "mat": stem_mat})
    if m_petiole is not None:
        m_petiole["col"][:, :3] = 1.0
        out.append({
            "name": f"{name_prefix}_petioles",
            "mesh": m_petiole,
            "mat": {
                "name": f"{name_prefix}_petioles",
                "color_srgb": spec.get("petiole_color_srgb", [0.36, 0.52, 0.22]),
                "roughness": 0.56,
            },
        })
    out.append({"name": f"{name_prefix}_foliage", "mesh": m_leaf, "mat": leaf_mat})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="JSON botanical spec file")
    ap.add_argument("--out", required=True, help="Output WebP glTF 2.0 GLB")
    ap.add_argument("--out-png", help="Optional uncompressed PNG GLB for Jolteon Metal 3 QA")
    args = ap.parse_args()

    spec_path = Path(args.spec).resolve()
    spec = json.loads(spec_path.read_text())
    nodes_data = generate_flora_nodes(spec, spec_path.parent)
    write_flora_glb(Path(args.out), nodes_data, use_webp=True)
    if args.out_png:
        write_flora_glb(Path(args.out_png), nodes_data, use_webp=False)


if __name__ == "__main__":
    main()
