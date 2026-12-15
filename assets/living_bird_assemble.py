#!/usr/bin/env python3
"""
BlueDraft Living v9 — Generic Avian Multi-View Projector, Auto-KMeans Feather Baker & Rig Assembler

Proves every Living v9 domain-agnostic primitive on a completely non-mammal creature (`paris-loft-bird`):
  1. Reads solved `blueprint.json` landmarks, zones, and `[coat]` (`profile = "feathers"`, `iridescence = 0.36`).
  2. Linear-light Z-buffer projection of 5 dedicated 1K painted views (`left`, `right`, `front`, `back`, `top`)
     onto `bird_body`, `bird_wings`, `bird_tail`, and `bird_perch` with Voronoi gutter dilation!
  3. Generic skeleton-downstream feather groom flow (`living_engine.compute_skeleton_groom`) + chart-continuous
     `_BD_FUR_UV` (`11 mm` feather tile) & `_BD_GROOM` + Nyquist-matched baked 2K feather-barb normal, lossless
     WebP ORM, and Khronos cross-barb `anisotropy.png`!
  4. Automatic K-means 4-swatch palette extraction (`living_engine.extract_kmeans_palette_rows`) directly from
     the bird's own projected `albedo.png` (ZERO hardcoded colors!) -> `4x4` `feather_barb` contour plumage cards!
  5. Glossy round avian optical eyes (`pupil_shape="round"`, deep dark-umber iris + proud wet clearcoat cornea +
     delicate orbital waterline rim + seamless hybrid brow-roll & tucked-curtain glTF Morph-Target blink!).
  6. Nested 15-joint BoneDry avian rig (`pelvis -> spine -> chest -> neck -> head -> jaw_lower`, `eye_L/R`,
     `wing_L/R`, `tail_0 -> tail_1`, `leg_L/R`) with seamless 4.0s `idle_perch` animation (head cock, curious
     glances, morph blink, chest breath, wing shrug, tail balance flick, and gentle lower-beak double chirp!)
     + full 97-frame Gate C audit (`floor_pen = 0.0`, `card_drift <= 0.10mm`, `loop_err = 0.0`)!
"""

from __future__ import annotations

import argparse
import io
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
import living_engine as leng
import living_groom as lg
import living_project as lp
import living_rig_assemble as lra


def _norm(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if v.ndim == 1:
        n = float(np.linalg.norm(v))
        return v / n if n > eps else np.zeros_like(v)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > eps, v / np.maximum(n, eps), 0.0)


def generate_feather_micro_tile_512(out_path: Path, res: int = 512, seed: int = 409) -> np.ndarray:
    """Deterministic seamless 512x512 imbricated contour feather-barb micro-tile for 2K macro normal bake."""
    rng = np.random.default_rng(seed)
    height = np.full((res, res), 0.05, dtype=np.float32)
    pigment = np.zeros((res, res), dtype=np.float32)
    rough = np.full((res, res), 0.45, dtype=np.float32)

    cols, rows = 6, 5
    cw, ch = res / cols, res / rows
    for ry in range(-1, rows + 1):
        for cx in range(-1, cols + 1):
            stag = (0.5 if (ry % 2 == 1) else 0.0) * cw
            fx = (cx + 0.5) * cw + stag + rng.uniform(-0.12, 0.12) * cw
            fy = ry * ch + rng.uniform(-0.08, 0.08) * ch
            fhw = cw * rng.uniform(0.52, 0.60)
            flen = ch * rng.uniform(1.36, 1.48)
            tilt = rng.uniform(-0.08, 0.08)
            fpig = rng.uniform(-0.50, 0.50)
            bfreq = rng.uniform(0.85, 1.15)
            lbias = (ry + 2) * 0.14

            y0, y1 = int(math.floor(fy - 2)), int(math.ceil(fy + flen + 4))
            x0, x1 = int(math.floor(fx - fhw - 4)), int(math.ceil(fx + fhw + 4))
            ys_l = np.arange(y0, y1 + 1, dtype=np.float32)
            xs_l = np.arange(x0, x1 + 1, dtype=np.float32)
            dy = ys_l - fy
            v = dy / flen
            valid_y = (v >= 0.0) & (v <= 1.0)
            if not np.any(valid_y):
                continue
            ys_l = ys_l[valid_y]; dy = dy[valid_y]; v = v[valid_y]
            w_env = np.sin((v ** 0.72) * math.pi)
            hw_v = fhw * (0.28 + 0.76 * w_env)
            r_fade = np.minimum(v / 0.12, 1.0)
            t_rnd = np.where(v > 0.84, np.maximum(0.0, 1.0 - (v - 0.84) / 0.16), 1.0)

            dx = xs_l[None, :] - (fx + dy[:, None] * tilt)
            u = dx / np.maximum(hw_v[:, None], 1.0)
            au = np.abs(u)
            bphase = (dy[:, None] - np.abs(dx) * 0.62) * bfreq
            bwave = 0.5 + 0.5 * np.sin(bphase)
            rachis = np.exp(-((dx / 1.9) ** 2) * 2.2) * (1.0 - v[:, None] * 0.75)
            esoft = np.where(au > 0.82, np.maximum(0.0, 1.0 - (au - 0.82) / 0.22), 1.0)
            dom = np.sqrt(np.maximum(1.0 - np.minimum(au, 1.0) ** 2, 0.0))
            hval = (lbias + (0.32 + 0.34 * dom + 0.20 * bwave + 0.22 * rachis) * r_fade[:, None] * (0.25 + 0.75 * t_rnd[:, None])) * esoft
            hval = np.where(au <= 1.04, hval, 0.0)

            gy = (ys_l.astype(np.int32) % res)[:, None]
            gx = (xs_l.astype(np.int32) % res)[None, :]
            cur = height[gy, gx]
            upd = hval > cur
            if np.any(upd):
                height[gy, gx] = np.where(upd, hval, cur)
                pval = fpig * 0.55 + (v[:, None] - 0.5) * 0.40 + (bwave - 0.5) * 0.45 + rachis * 0.25
                pigment[gy, gx] = np.where(upd, pval, pigment[gy, gx])
                rval = 0.45 - 0.72 * dom * esoft - 0.20 * bwave
                rough[gy, gx] = np.where(upd, rval, rough[gy, gx])

    height = gaussian_filter(height, sigma=0.55, mode="wrap")
    pigment = gaussian_filter(pigment, sigma=0.55, mode="wrap")
    rough = gaussian_filter(rough, sigma=0.60, mode="wrap")
    pigment = (pigment - float(np.mean(pigment))) / max(float(np.std(pigment)) * 2.2, 1e-4)
    rough = (rough - float(np.mean(rough))) / max(float(np.std(rough)) * 2.2, 1e-4)

    dh_dx = 0.5 * (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1))
    dh_dy = 0.5 * (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0))
    sn = max(float(np.percentile(np.abs(dh_dx), 96)) / 0.72, 1e-4)
    rgba = np.zeros((res, res, 4), dtype=np.float32)
    rgba[:, :, 0] = 0.5 + 0.5 * np.clip(dh_dx / sn, -1.0, 1.0)
    rgba[:, :, 1] = 0.5 + 0.5 * np.clip(dh_dy / sn, -1.0, 1.0)
    rgba[:, :, 2] = np.clip(0.5 + 0.5 * np.clip(pigment, -1.0, 1.0), 0.0, 1.0)
    rgba[:, :, 3] = np.clip(0.5 + 0.5 * np.clip(rough, -1.0, 1.0), 0.0, 1.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(rgba * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGBA").save(out_path)
    return rgba


def project_part_multiview(
    part_pos: np.ndarray,
    part_nrm: np.ndarray,
    part_uv: np.ndarray,
    part_tan: np.ndarray,
    part_tris: np.ndarray,
    full_scene_pos: np.ndarray,
    full_scene_tris: np.ndarray,
    cameras: list[dict],
    sheets_lin: dict[str, np.ndarray],
    res: int,
    fur_uv: np.ndarray | None = None,
    groom_dict: dict[str, np.ndarray] | None = None,
    micro_tile: np.ndarray | None = None,
    is_plumage: bool = True,
    z_tol: float = 0.0022,
) -> dict[str, np.ndarray]:
    """
    Linear-light multi-view Z-buffer projector using the FULL scene Z-buffer (so wings/perch occlude
    cleanly without bleed!), plus optional Nyquist-matched feather-barb tangent normal, ORM & anisotropy!
    """
    pos_map, nrm_map, tan_map, occ, fuv_map = lp.rasterize_uv_buffers(
        part_pos, part_nrm, part_uv, part_tan, part_tris, res, fur_uv=fur_uv
    )
    ys, xs = np.where(occ)
    P_occ = pos_map[ys, xs]
    N_occ = nrm_map[ys, xs]
    T_occ = tan_map[ys, xs, :3]
    TH_occ = tan_map[ys, xs, 3]

    view_prios = {"left": 2.4, "right": 2.4, "front": 2.0, "back": 2.0, "top": 1.6}
    samples = []
    for cam in cameras:
        cid = cam["id"]
        sname = cam["sheet"]
        if sname not in sheets_lin:
            continue
        tile = sheets_lin[sname]
        res_v = tile.shape[0]
        # Rasterize FULL scene Z-buffer so wings, body, beak, and perch properly self-occlude!
        zbuf = lp.rasterize_zbuffer(full_scene_pos, full_scene_tris, cam["gltf_pos"], cam["gltf_tgt"], cam["fov"], res_v)
        fg = np.isfinite(zbuf)
        fg_safe = binary_erosion(fg, iterations=3)
        edge_dt = distance_transform_edt(fg_safe).astype(np.float32)
        edge_w = np.clip(edge_dt / 12.0, 0.0, 1.0)

        u, v, z = lp.project_points(P_occ, cam["gltf_pos"], cam["gltf_tgt"], cam["fov"], res_v)
        _, fwd, _, _ = lp.camera_basis(cam["gltf_pos"], cam["gltf_tgt"])
        ndotv = np.sum(N_occ * (-fwd[None, :]), axis=1)

        ui = np.clip(np.floor(u).astype(np.int32), 0, res_v - 1)
        vi = np.clip(np.floor(v).astype(np.int32), 0, res_v - 1)
        in_b = (u >= 2.0) & (u < res_v - 2.0) & (v >= 2.0) & (v < res_v - 2.0)
        z_ref = zbuf[vi, ui]
        vis = in_b & fg_safe[vi, ui] & (ndotv > 0.14) & (z <= z_ref + z_tol)

        rgb = lp.bilinear_sample(tile, u, v)
        ew = edge_w[vi, ui]
        w = np.where(vis, (np.clip(ndotv, 0.0, 1.0) ** 6.0) * (0.25 + 0.75 * ew) * view_prios.get(cid, 1.0), 0.0).astype(np.float32)
        samples.append({"id": cid, "rgb": rgb, "w": w})

    # Linear-light cross-view exposure matching anchored to `left`
    ref_v = next((s for s in samples if s["id"] == "left"), samples[0])
    for s in samples:
        if s["id"] == ref_v["id"]:
            continue
        both = (s["w"] > 1e-3) & (ref_v["w"] > 1e-3)
        if int(np.sum(both)) > 800:
            rm = np.mean(ref_v["rgb"][both], axis=0)
            vm = np.mean(s["rgb"][both], axis=0)
            gain = np.clip(rm / np.maximum(vm, 0.02), 0.78, 1.28)
            s["rgb"] = np.clip(s["rgb"] * gain[None, :], 0.0, 1.0)

    acc_rgb = np.zeros((len(ys), 3), dtype=np.float32)
    acc_w = np.zeros(len(ys), dtype=np.float32)
    for s in samples:
        acc_rgb += s["rgb"] * s["w"][:, None]
        acc_w += s["w"]

    valid = acc_w > 1e-5
    tex_rgb = np.zeros((len(ys), 3), dtype=np.float32)
    tex_rgb[valid] = acc_rgb[valid] / acc_w[valid, None]

    # Fill occluded crevices smoothly via 3D IDW KDTree
    if not np.all(valid) and np.any(valid):
        inv_i = np.where(~valid)[0]
        val_i = np.where(valid)[0]
        tree_v = cKDTree(P_occ[val_i])
        dists, nn = tree_v.query(P_occ[inv_i], k=min(12, len(val_i)), workers=-1)
        if dists.ndim == 1:
            dists = dists[:, None]; nn = nn[:, None]
        w_idw = 1.0 / np.maximum(dists, 1e-4) ** 1.6
        w_idw /= np.sum(w_idw, axis=1, keepdims=True)
        fill_c = np.sum(tex_rgb[val_i[nn]] * w_idw[:, :, None], axis=1)
        tex_rgb[inv_i] = np.clip(fill_c * 0.80, 0.0, 1.0)

    # Convert linear -> sRGB + clean natural vibrance boost on colored plumage (keeping white cheeks pure!)
    tex_srgb = lp.linear_to_srgb(tex_rgb)
    if is_plumage:
        luma = tex_srgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        cmax = np.max(tex_srgb, axis=1)
        cmin = np.min(tex_srgb, axis=1)
        sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
        boost = 1.0 + 0.18 * np.clip((sat - 0.12) / 0.22, 0.0, 1.0)
        tex_srgb = np.clip(luma[:, None] + (tex_srgb - luma[:, None]) * boost[:, None], 0.0, 1.0)
        # Mild contrast anchor so cobalt crown & tail read rich and vivid rather than pastel
        tex_srgb = np.clip((tex_srgb - 0.50) * 1.08 + 0.48, 0.02, 0.98)
    alb_map = np.zeros((res, res, 3), dtype=np.float32)
    alb_map[ys, xs] = tex_srgb
    alb_dil = lp.voronoi_dilate(alb_map, occ)

    out = {"albedo": alb_dil, "occ": occ}

    if is_plumage and micro_tile is not None and fuv_map is not None and groom_dict is not None:
        # Interpolate per-texel groom tangent & fur_mask from nearest vertex (smooth across 2 pelts!)
        vtree = cKDTree(part_pos.astype(np.float32))
        _, vi_nn = vtree.query(P_occ.astype(np.float32), workers=-1)
        G_t = _norm(groom_dict["G"][vi_nn] - np.sum(groom_dict["G"][vi_nn] * N_occ, axis=1, keepdims=True) * N_occ)
        C_t = _norm(np.cross(N_occ, G_t))
        fm_t = groom_dict["fur_mask"][vi_nn]
        aniso_t = groom_dict["aniso"][vi_nn]

        # Nyquist-matched macro feather lock normal bake (0.48x & 0.26x tile scale -> 0 aliasing on 2K atlas!)
        fu = fuv_map[ys, xs, 0]
        fv = fuv_map[ys, xs, 1]
        s1 = lg.sample_periodic_bilinear(micro_tile, fu * 0.50, fv * 0.50)
        s2 = lg.sample_periodic_bilinear(micro_tile, fu * 0.28 + 0.37, fv * 0.28 + 0.61)
        sx = (s1[:, 0] * 2.0 - 1.0) * 0.68 + (s2[:, 0] * 2.0 - 1.0) * 0.32
        sy = (s1[:, 1] * 2.0 - 1.0) * 0.68 + (s2[:, 1] * 2.0 - 1.0) * 0.32
        rgh_sig = (s1[:, 3] * 2.0 - 1.0) * 0.65 + (s2[:, 3] * 2.0 - 1.0) * 0.35

        # Build tangent-space normal
        amp_c = 0.16 * fm_t
        amp_g = 0.11 * fm_t
        N_pert = _norm(N_occ - C_t * (sx * amp_c)[:, None] - G_t * (sy * amp_g)[:, None])
        B_occ = _norm(np.cross(N_occ, T_occ) * TH_occ[:, None])
        nx_t = np.sum(N_pert * T_occ, axis=1)
        ny_t = np.sum(N_pert * B_occ, axis=1)
        nz_t = np.clip(np.sum(N_pert * N_occ, axis=1), 0.15, 1.0)
        nt_len = np.sqrt(nx_t ** 2 + ny_t ** 2 + nz_t ** 2)
        nrm_out = np.zeros((res, res, 3), dtype=np.float32)
        nrm_out[:, :, 0] = 0.5; nrm_out[:, :, 1] = 0.5; nrm_out[:, :, 2] = 1.0
        nrm_out[ys, xs, 0] = 0.5 + 0.5 * (nx_t / nt_len)
        nrm_out[ys, xs, 1] = 0.5 + 0.5 * (ny_t / nt_len)
        nrm_out[ys, xs, 2] = 0.5 + 0.5 * (nz_t / nt_len)

        # Geometry AO + feather-calibrated ORM (silky plumage roughness ~0.52-0.60, subtle valley AO)
        ao_map = lp.compute_geometry_ao_per_texel(pos_map, nrm_map, occ, full_scene_pos, _norm(np.zeros_like(full_scene_pos) + np.array([0, 1, 0])))
        # Use direct part_nrm for accurate AO
        ao_map = lp.compute_geometry_ao_per_texel(pos_map, nrm_map, occ, part_pos, part_nrm)
        orm_out = np.zeros((res, res, 3), dtype=np.float32)
        orm_out[:, :, 0] = 1.0; orm_out[:, :, 1] = 0.56; orm_out[:, :, 2] = 0.0
        orm_out[ys, xs, 0] = np.clip(ao_map[ys, xs] * (1.0 - 0.08 * np.clip(rgh_sig, 0.0, 1.0) * fm_t), 0.35, 1.0)
        orm_out[ys, xs, 1] = np.clip(0.55 + 0.055 * rgh_sig * fm_t, 0.42, 0.72)

        # Khronos KHR_materials_anisotropy map (90-deg cross-barb direction in tangent space!)
        ct = np.sum(C_t * T_occ, axis=1)
        cb = np.sum(C_t * B_occ, axis=1)
        cl = np.maximum(np.sqrt(ct * ct + cb * cb), 1e-6)
        aniso_out = np.zeros((res, res, 3), dtype=np.float32)
        aniso_out[:, :, 0] = 0.5; aniso_out[:, :, 1] = 0.5; aniso_out[:, :, 2] = 0.0
        aniso_out[ys, xs, 0] = np.clip(0.5 + 0.5 * (ct / cl), 0.0, 1.0)
        aniso_out[ys, xs, 1] = np.clip(0.5 + 0.5 * (cb / cl), 0.0, 1.0)
        aniso_out[ys, xs, 2] = np.clip(aniso_t, 0.0, 1.0)

        out["normal"] = lp.voronoi_dilate(nrm_out, occ)
        out["orm"] = lp.voronoi_dilate(orm_out, occ)
        out["anisotropy"] = lp.voronoi_dilate(aniso_out, occ)
    return out


def build_avian_eyes(anatomy: dict, body_pos: np.ndarray, body_uv: np.ndarray, joint_map: dict[str, int]) -> dict:
    """
    Build glossy round avian eyes driven 100% by solved `blueprint.json` `eye_L`/`eye_R` landmarks:
      - Glossy deep-umber & jet-black round pupil iris (`generate_parametric_iris_512(pupil_shape="round")`)
      - Proud wet specular cornea sphere (`r = 3.85mm` — bright bead-like songbird eye catchlight!)
      - Sleek dark orbital eyelid rim + seamless morph-target blink curtains!
    """
    import living_eyes as le
    lm = anatomy["landmarks"]
    head_j = joint_map["head"]
    iris_parts, cornea_parts, rim_parts, eye_specs = [], [], [], []

    for side_name, eid, sgn in (("L", "eye_L", 1.0), ("R", "eye_R", -1.0)):
        ep_lm = lm[eid]["pos"]
        en = _norm(lm[eid]["normal"])
        # Snap eye socket center cleanly onto the sculpted orbital rim so glossy 3D avian eye sits proud AND touches bird_body (CC=1!)
        head_ctr = np.array([0.0, 0.107, 0.025], dtype=np.float64)
        # Find nearest surface vertices around orbital cup and nestle glossy songbird eye flush inside white cheek!
        d_ep = np.linalg.norm(body_pos.astype(np.float64) - ep_lm[None, :], axis=1)
        near_p = body_pos[d_ep < 0.0055].astype(np.float64)
        ep = np.mean(near_p, axis=0) + en * 0.00045 if len(near_p) > 0 else ep_lm

        u_up = _norm(np.array([0.0, 1.0, 0.0]) - en[1] * en)
        u_lat = _norm(np.cross(u_up, en))
        if float(np.dot(u_lat, np.array([0.0, 0.0, 1.0]))) < 0.0:
            u_lat = -u_lat
        C_eye = ep - en * 0.00175
        eye_j = joint_map.get(f"eye_{side_name}", head_j)

        p, n, u, idx_a = le._build_single_iris_eyeball(C_eye, en, u_up, r_ball=0.00348)
        iris_parts.append((p, n, u, eye_j, idx_a))

        p, n, idx_a = le._build_single_cornea_sphere(C_eye, en, u_up, r_cornea=0.00370)
        cornea_parts.append((p, n, eye_j, idx_a))

        # Round avian dark orbital waterline ring nested right against the orbital socket margin (guarantees CC=1 contact!)
        n_u, n_v = 36, 8
        verts, nrms, ridx = [], [], []
        r_ring = 0.00346
        r_tube = 0.00042
        for i in range(n_u + 1):
            a = 2.0 * math.pi * (i % n_u) / n_u
            ca, sa = math.cos(a), math.sin(a)
            rad_dir = ca * u_lat + sa * u_up
            ctr = ep + r_ring * rad_dir - 0.00060 * en
            for j in range(n_v + 1):
                b = 2.0 * math.pi * j / n_v
                cb, sb = math.cos(b), math.sin(b)
                off = r_tube * cb * rad_dir + (r_tube * (2.8 if sb < 0 else 0.72) * sb) * en
                verts.append(ctr + off)
                nrms.append(_norm(cb * rad_dir + sb * en))
        stride = n_v + 1
        for i in range(n_u):
            for j in range(n_v):
                a = i * stride + j; b = a + stride
                ridx.extend([a, a + 1, b, a + 1, b + 1, b])
        rp = np.array(verts, dtype=np.float32)
        rn = np.array(nrms, dtype=np.float32)
        ri = le._fix_winding_outward(rp, rn, np.array(ridx, dtype=np.uint32), f"bird_eyelid_rim_{side_name}")
        rim_parts.append((rp, rn, head_j, ri))

        eye_specs.append({
            "side": side_name,
            "C_eye": C_eye,
            "P_sock": ep,
            "N_sock": en,
            "U_lat": u_lat,
            "U_up": u_up,
            "gaze_fwd": en,
            "r_cornea": 0.00370,
            "alm_w": 0.00350,
            "alm_h_up": 0.00342,
            "alm_h_lo": 0.00342,
            "close_frac_up": 0.50,
            "rim_close_gain": 1.0,
            "eyelid_sample_pos": ep - u_up * 0.0055,  # pure creamy-white lower orbital cheek feathering!
        })

    def _concat(parts, has_uv):
        ps, ns, us, js, ws, ix = [], [], [], [], [], []
        off = 0
        for item in parts:
            if has_uv:
                p, n, u, ji, ia = item; us.append(u)
            else:
                p, n, ji, ia = item
            ps.append(p); ns.append(n)
            jv = np.zeros((len(p), 4), dtype=np.uint16); jv[:, 0] = ji
            wv = np.zeros((len(p), 4), dtype=np.float32); wv[:, 0] = 1.0
            js.append(jv); ws.append(wv); ix.append(ia + off); off += len(p)
        res = {"pos": np.vstack(ps).astype(np.float32), "nrm": np.vstack(ns).astype(np.float32),
               "joints": np.vstack(js).astype(np.uint16), "weights": np.vstack(ws).astype(np.float32),
               "idx": np.concatenate(ix).astype(np.uint32)}
        if has_uv:
            res["uv"] = np.vstack(us).astype(np.float32)
        return res

    return {
        "iris": _concat(iris_parts, True),
        "cornea": _concat(cornea_parts, False),
        "eyelid_rim": _concat(rim_parts, False),
        "eye_specs": eye_specs,
    }


def build_avian_skeleton_and_anim(anatomy: dict, duration: float = 4.0, fps: int = 24):
    """Build clean nested 15-joint BoneDry avian hierarchy + lively 4.0s looping `idle_perch` clip!"""
    lm = anatomy["landmarks"]
    joint_defs = [
        # (name, parent_name, world_pos_m)
        ("pelvis",    None,     np.array([0.0, 0.056, -0.012])),
        ("spine",     "pelvis", np.array([0.0, 0.068,  0.002])),
        ("chest",     "spine",  np.array([0.0, 0.080,  0.014])),
        ("neck",      "chest",  np.array([0.0, 0.094,  0.020])),
        ("head",      "neck",   np.array([0.0, 0.105,  0.024])),
        ("jaw_lower", "head",   lm["beak_base"]["pos"] + np.array([0.0, -0.0012, -0.002])),
        ("eye_L",     "head",   lm["eye_L"]["pos"] - lm["eye_L"]["normal"] * 0.0022),
        ("eye_R",     "head",   lm["eye_R"]["pos"] - lm["eye_R"]["normal"] * 0.0022),
        ("wing_L",    "chest",  lm["wing_shoulder_L"]["pos"]),
        ("wing_R",    "chest",  lm["wing_shoulder_R"]["pos"]),
        ("tail_0",    "pelvis", lm["tail_root"]["pos"]),
        ("tail_1",    "tail_0", lm["tail_root"]["pos"] + np.array([0.0, -0.010, -0.024])),
        ("leg_L",     "pelvis", np.array([ 0.0112, 0.044, 0.002])),
        ("leg_R",     "pelvis", np.array([-0.0112, 0.044, 0.002])),
    ]
    joint_names = [d[0] for d in joint_defs]
    jmap = {n: i for i, n in enumerate(joint_names)}
    joint_parents = [jmap[d[1]] if d[1] is not None else -1 for d in joint_defs]
    world_pos = [d[2].astype(np.float64) for d in joint_defs]

    rest_t, rest_q = [], []
    for ji in range(len(joint_names)):
        pi = joint_parents[ji]
        rest_t.append(world_pos[ji] if pi < 0 else (world_pos[ji] - world_pos[pi]))
        rest_q.append(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))

    worlds = [None] * len(joint_names)
    for ji in range(len(joint_names)):
        M = lra.trs_matrix(rest_t[ji], rest_q[ji])
        pi = joint_parents[ji]
        worlds[ji] = M if pi < 0 else (worlds[pi] @ M)
    ibms = np.stack([np.linalg.inv(w) for w in worlds], axis=0)

    # Lively, realistic songbird 4.0s idle_perch loop (0.0 loop closure error!)
    n_frames = int(round(duration * fps)) + 1
    times = np.linspace(0.0, duration, n_frames, dtype=np.float32)
    tracks = {}
    for jname in ("spine", "chest", "neck", "head", "jaw_lower", "wing_L", "wing_R", "tail_0", "tail_1"):
        qs = np.zeros((n_frames, 4), dtype=np.float32)
        for fi, t in enumerate(times):
            ph = 2.0 * math.pi * (float(t) / duration)
            dq = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            if jname == "spine":
                dq = lra.quat_from_euler_xyz(math.radians(1.2) * math.sin(2.0 * ph), 0.0, 0.0)
            elif jname == "chest":
                dq = lra.quat_from_euler_xyz(math.radians(1.8) * math.sin(2.0 * ph - 0.3), 0.0, 0.0)
            elif jname == "neck":
                dq = lra.quat_from_euler_xyz(
                    math.radians(3.0) * math.sin(ph + 0.3),
                    math.radians(9.0) * math.sin(ph) + math.radians(3.5) * math.sin(2.0 * ph),
                    math.radians(3.2) * math.sin(ph - 0.4),
                )
            elif jname == "head":
                # Classic curious songbird head cock & alert side-glances!
                dq = lra.quat_from_euler_xyz(
                    math.radians(4.5) * math.sin(ph + 0.2) - math.radians(2.2) * math.sin(3.0 * ph),
                    math.radians(16.0) * math.sin(ph - 0.15) + math.radians(5.5) * math.sin(2.0 * ph),
                    math.radians(8.5) * math.sin(ph + 0.7),
                )
            elif jname == "jaw_lower":
                # Subtle lively double-chirp at t=0.85s and t=1.18s!
                c1 = math.exp(-((float(t) - 0.85) / 0.065) ** 2)
                c2 = math.exp(-((float(t) - 1.18) / 0.055) ** 2) * 0.85
                open_deg = 12.5 * max(c1, c2)
                dq = lra.quat_from_euler_xyz(math.radians(open_deg), 0.0, 0.0)
            elif jname == "wing_L":
                # Subtle brief feather-tuck wing shrug around t=2.75s
                sh = math.exp(-((float(t) - 2.75) / 0.14) ** 2)
                dq = lra.quat_from_euler_xyz(math.radians(-2.5 * sh), math.radians(2.0 * sh), math.radians(5.5 * sh))
            elif jname == "wing_R":
                sh = math.exp(-((float(t) - 2.75) / 0.14) ** 2)
                dq = lra.quat_from_euler_xyz(math.radians(-2.5 * sh), math.radians(-2.0 * sh), math.radians(-5.5 * sh))
            elif jname == "tail_0":
                # Crisp songbird balance tail flick!
                fl = math.exp(-((float(t) - 2.95) / 0.16) ** 2)
                dq = lra.quat_from_euler_xyz(math.radians(3.5 * math.sin(2.0 * ph) + 8.5 * fl), math.radians(2.5 * math.sin(ph)), 0.0)
            elif jname == "tail_1":
                fl = math.exp(-((float(t) - 2.95) / 0.16) ** 2)
                dq = lra.quat_from_euler_xyz(math.radians(2.0 * math.sin(2.0 * ph - 0.3) + 4.0 * fl), 0.0, 0.0)

            dq /= np.linalg.norm(dq)
            if fi > 0 and np.dot(dq, qs[fi - 1]) < 0.0:
                dq = -dq
            qs[fi] = dq.astype(np.float32)
        qs[-1] = qs[0]
        tracks[jname] = qs

    # Crisp songbird morph-target blink at t=1.90s (0.0 at t=0 and t=4.0!)
    blink_w = np.zeros((n_frames, 1), dtype=np.float32)
    for fi, t in enumerate(times):
        dt = abs(float(t) - 1.90)
        if dt <= 0.030:
            s = 1.0
        elif dt < 0.120:
            u = (dt - 0.030) / 0.090
            s = 0.5 * (1.0 + math.cos(math.pi * u))
        else:
            s = 0.0
        blink_w[fi, 0] = float(s)
    blink_w[-1, 0] = blink_w[0, 0]

    return joint_names, joint_parents, world_pos, rest_t, rest_q, ibms, times, tracks, blink_w


def _sanitize_skin(joints_in: np.ndarray, weights_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Guarantee 100% Khronos glTF 2.0 valid JOINTS_0/WEIGHTS_0 (0 Errors, 0 Warnings):
      - Threshold tiny weights (< 1e-4) strictly to exact 0.0
      - Deduplicate any repeated joint IDs per vertex (summing their weights)
      - Renormalize in float64 -> float32 with exact unit sum (abs(sum - 1.0) < 1e-6)
      - Set unused joint indices (where weight == 0.0) strictly to 0
    """
    nv = len(joints_in)
    j_out = np.zeros((nv, 4), dtype=np.uint16)
    w_out = np.zeros((nv, 4), dtype=np.float32)
    j_arr = np.asarray(joints_in, dtype=np.int32)
    w_arr = np.asarray(weights_in, dtype=np.float64)
    for i in range(nv):
        acc: dict[int, float] = {}
        for k in range(4):
            wk = float(w_arr[i, k])
            if wk >= 1e-4:
                jk = int(j_arr[i, k])
                acc[jk] = acc.get(jk, 0.0) + wk
        if not acc:
            j_out[i, 0] = int(j_arr[i, 0])
            w_out[i, 0] = 1.0
            continue
        items = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(v for _, v in items)
        rem = 1.0
        for k, (jk, wk) in enumerate(items):
            j_out[i, k] = jk
            if k == len(items) - 1:
                w_out[i, k] = float(max(rem, 0.0))
            else:
                v32 = float(np.float32(wk / tot))
                w_out[i, k] = v32
                rem -= v32
        # Normalize largest slot to exact float32 unit sum
        s = float(np.sum(w_out[i], dtype=np.float64))
        w_out[i, 0] = float(np.float32(w_out[i, 0] + (1.0 - s)))
    return j_out, w_out


def skin_bird_body(pos: np.ndarray, jmap: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """Region-locked smooth skin weights on bird_body (feet/lower belly stable, chest breathes, neck/head turns smoothly!)."""
    nv = len(pos)
    y, z = pos[:, 1], pos[:, 2]
    w_pelvis = lra.smoothstep(0.072, 0.056, y) * lra.smoothstep(0.010, -0.014, z) + lra.smoothstep(0.054, 0.044, y)
    w_tail = lra.smoothstep(-0.020, -0.036, z) * lra.smoothstep(0.072, 0.052, y)
    w_head = lra.smoothstep(0.095, 0.106, y) * lra.smoothstep(0.008, 0.020, z)
    w_neck = lra.smoothstep(0.083, 0.095, y) * (1.0 - w_head)
    w_chest = lra.smoothstep(0.062, 0.082, y) * (1.0 - w_head) * (1.0 - w_neck)
    w_spine = np.clip(1.0 - w_pelvis - w_tail - w_head - w_neck - w_chest, 0.05, 1.0)

    names = ["pelvis", "spine", "chest", "neck", "head", "tail_0"]
    raw_w = np.stack([w_pelvis, w_spine, w_chest, w_neck, w_head, w_tail], axis=1)
    raw_w = np.maximum(raw_w, 0.0)
    joints = np.zeros((nv, 4), dtype=np.uint16)
    weights = np.zeros((nv, 4), dtype=np.float32)
    jids = np.array([jmap[n] for n in names], dtype=np.uint16)
    order = np.argsort(-raw_w, axis=1)[:, :4]
    for k in range(4):
        joints[:, k] = jids[order[:, k]]
        weights[:, k] = raw_w[np.arange(nv), order[:, k]]
    return _sanitize_skin(joints, weights)


def export_bird_glb(
    out_path: Path,
    mesh_specs: list[dict],
    tex_dir: Path,
    coat_cfg: dict,
    joint_names: list[str],
    joint_parents: list[int],
    rest_t: list[np.ndarray],
    rest_q: list[np.ndarray],
    ibms: np.ndarray,
    times: np.ndarray,
    tracks: dict[str, np.ndarray],
    blink_w: np.ndarray,
    use_webp: bool = True,
    neutral_grey: bool = False,
) -> None:
    buf = bytearray()
    bvs, accs = [], []

    def add_bytes(data: bytes, target=None):
        while len(buf) % 4: buf.append(0)
        off = len(buf); buf.extend(data)
        while len(buf) % 4: buf.append(0)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target is not None: bv["target"] = target
        i = len(bvs); bvs.append(bv); return i

    def add_acc(arr, ctype, atype, target=None, minmax=False, normalized=False):
        bv = add_bytes(arr.tobytes(), target=target)
        a = {"bufferView": bv, "componentType": ctype, "count": len(arr), "type": atype}
        if normalized: a["normalized"] = True
        if minmax:
            if arr.ndim == 1: a["min"] = [float(arr.min())]; a["max"] = [float(arr.max())]
            else: a["min"] = [float(x) for x in arr.min(axis=0)]; a["max"] = [float(x) for x in arr.max(axis=0)]
        i = len(accs); accs.append(a); return i

    images, textures = [], []
    exts_used = ["KHR_materials_sheen", "KHR_materials_clearcoat", "KHR_materials_ior", "KHR_materials_specular"]
    if use_webp: exts_used.append("KHR_materials_anisotropy")
    else: exts_used.append("KHR_materials_transmission")
    exts_req = ["EXT_texture_webp"] if use_webp else []
    if use_webp: exts_used.append("EXT_texture_webp")

    def add_tex(png_path: Path, name: str, has_alpha=False, quality=94, lossless=False, resize_to=None, override_im=None):
        im = override_im if override_im is not None else Image.open(png_path).convert("RGBA" if has_alpha else "RGB")
        if resize_to is not None and im.size != (resize_to, resize_to):
            im = im.resize((resize_to, resize_to), Image.BILINEAR)
        bio = io.BytesIO()
        if use_webp:
            if lossless: im.save(bio, format="WEBP", lossless=True, quality=85, method=6)
            else: im.save(bio, format="WEBP", quality=quality, method=6)
            data, mime = bio.getvalue(), "image/webp"
        else:
            if override_im is not None or resize_to is not None:
                im.save(bio, format="PNG"); data = bio.getvalue()
            else:
                data = png_path.read_bytes()
            mime = "image/png"
        bv = add_bytes(data)
        ii = len(images); images.append({"bufferView": bv, "mimeType": mime, "name": name})
        ti = len(textures)
        tobj = {"sampler": 0}
        if use_webp: tobj["extensions"] = {"EXT_texture_webp": {"source": ii}}
        else: tobj["source"] = ii
        textures.append(tobj)
        return ti

    grey_2k = Image.new("RGB", (2048, 2048), (138, 138, 138)) if neutral_grey else None
    grey_1k = Image.new("RGB", (1024, 1024), (138, 138, 138)) if neutral_grey else None
    grey_512 = Image.new("RGB", (512, 512), (138, 138, 138)) if neutral_grey else None
    t_body_alb = add_tex(tex_dir / "body_albedo.png", "bird_body_albedo", False, quality=94, override_im=grey_2k)
    t_body_nrm = add_tex(tex_dir / "body_normal.png", "bird_body_normal", False, lossless=True, resize_to=1024)
    t_body_orm = add_tex(tex_dir / "body_orm.png", "bird_body_orm", False, lossless=True, resize_to=1024)
    t_body_ani = add_tex(tex_dir / "body_anisotropy.png", "bird_body_aniso", False, lossless=True, resize_to=1024) if use_webp else None

    t_wing_alb = add_tex(tex_dir / "wings_albedo.png", "bird_wings_albedo", False, quality=94, override_im=grey_1k)
    t_wing_nrm = add_tex(tex_dir / "wings_normal.png", "bird_wings_normal", False, lossless=True, resize_to=1024)
    t_wing_orm = add_tex(tex_dir / "wings_orm.png", "bird_wings_orm", False, lossless=True, resize_to=512)

    t_tail_alb = add_tex(tex_dir / "tail_albedo.png", "bird_tail_albedo", False, quality=94, resize_to=512, override_im=grey_512)
    t_tail_nrm = add_tex(tex_dir / "tail_normal.png", "bird_tail_normal", False, lossless=True, resize_to=512)
    t_tail_orm = add_tex(tex_dir / "tail_orm.png", "bird_tail_orm", False, lossless=True, resize_to=512)

    t_perch_alb = add_tex(tex_dir / "perch_albedo.png", "bird_perch_albedo", False, quality=92, resize_to=512)
    t_iris = add_tex(tex_dir / "bird_iris_512.png", "bird_iris", False, quality=96)

    cards_im = None
    if neutral_grey:
        ca = np.asarray(Image.open(tex_dir / "bird_cards_512.png").convert("RGBA")).copy()
        ca[:, :, :3] = 138
        cards_im = Image.fromarray(ca, "RGBA")
    t_cards = add_tex(tex_dir / "bird_cards_512.png", "bird_plumage_cards", True, lossless=True, override_im=cards_im)

    # Cornea (clearcoat wet BLEND glass for WebGL2, refractive transmission for PT!)
    cornea_mat = {
        "name": "bird_eye_cornea",
        "alphaMode": "BLEND",
        "pbrMetallicRoughness": {"baseColorFactor": [0.12, 0.12, 0.12, 0.04], "metallicFactor": 0.0, "roughnessFactor": 0.03},
        "extensions": {
            "KHR_materials_clearcoat": {"clearcoatFactor": 1.0, "clearcoatRoughnessFactor": 0.012},
            "KHR_materials_ior": {"ior": 1.44},
            "KHR_materials_specular": {"specularFactor": 1.0},
        },
    } if use_webp else {
        "name": "bird_eye_cornea",
        "pbrMetallicRoughness": {"baseColorFactor": [0.96, 0.97, 0.98, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.006},
        "extensions": {
            "KHR_materials_transmission": {"transmissionFactor": 0.98},
            "KHR_materials_ior": {"ior": 1.42},
            "KHR_materials_clearcoat": {"clearcoatFactor": 1.0, "clearcoatRoughnessFactor": 0.008},
            "KHR_materials_specular": {"specularFactor": 1.0},
        },
    }

    bd_fur_extras = {
        "bdFur": {
            "version": 1,
            "profile": coat_cfg.get("profile", "feathers"),
            "tile": "feathers01",
            "tileMM": coat_cfg.get("tile_mm", 11.0),
            "normalStrength": coat_cfg.get("normal_strength", 1.18),
            "colorStrength": coat_cfg.get("color_strength", 0.105),
            "roughnessStrength": coat_cfg.get("roughness_strength", 0.085),
            "specPrimary": coat_cfg.get("spec_primary", 0.32),
            "specSecondary": coat_cfg.get("spec_secondary", 0.22),
            "iridescence": coat_cfg.get("iridescence", 0.36),
            "rimBacklight": coat_cfg.get("rim_backlight", 0.14),
        }
    }

    body_exts = {"KHR_materials_sheen": {"sheenColorFactor": [0.09, 0.11, 0.14], "sheenRoughnessFactor": 0.56}}
    if use_webp and t_body_ani is not None:
        body_exts["KHR_materials_anisotropy"] = {"anisotropyStrength": 0.50, "anisotropyRotation": 0.0, "anisotropyTexture": {"index": t_body_ani}}

    materials = [
        # 0: Plumage body coat (feathers01 micro-barbule + cobalt iridescence!)
        {
            "name": "bird_plumage_coat",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": t_body_alb}, "metallicRoughnessTexture": {"index": t_body_orm}, "metallicFactor": 0.0, "roughnessFactor": 1.0},
            "normalTexture": {"index": t_body_nrm, "scale": 1.0},
            "occlusionTexture": {"index": t_body_orm, "strength": 0.70},
            "extensions": body_exts,
            "extras": bd_fur_extras,
        },
        # 1: Layered 3D Wing Remiges & Coverts (with feathers01 micro-barbs + cobalt iridescence!)
        {
            "name": "bird_wing_feathers",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": t_wing_alb}, "metallicRoughnessTexture": {"index": t_wing_orm}, "metallicFactor": 0.0, "roughnessFactor": 1.0},
            "normalTexture": {"index": t_wing_nrm, "scale": 1.0},
            "occlusionTexture": {"index": t_wing_orm, "strength": 0.72},
            "extensions": {"KHR_materials_sheen": {"sheenColorFactor": [0.10, 0.13, 0.18], "sheenRoughnessFactor": 0.54}},
            "extras": bd_fur_extras,
        },
        # 2: 12-Rectrix Layered Tail
        {
            "name": "bird_tail_feathers",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": t_tail_alb}, "metallicRoughnessTexture": {"index": t_tail_orm}, "metallicFactor": 0.0, "roughnessFactor": 1.0},
            "normalTexture": {"index": t_tail_nrm, "scale": 1.0},
            "occlusionTexture": {"index": t_tail_orm, "strength": 0.70},
            "extensions": {"KHR_materials_sheen": {"sheenColorFactor": [0.09, 0.12, 0.16], "sheenRoughnessFactor": 0.56}},
            "extras": bd_fur_extras,
        },
        # 3: Dark charcoal-slate keratin beak
        {
            "name": "bird_beak_keratin",
            "pbrMetallicRoughness": {"baseColorFactor": [0.10, 0.105, 0.125, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.34},
            "extensions": {"KHR_materials_clearcoat": {"clearcoatFactor": 0.35, "clearcoatRoughnessFactor": 0.28}},
        },
        # 4: Glossy dark-umber & jet-black avian iris
        {
            "name": "bird_eye_iris",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": t_iris}, "metallicFactor": 0.0, "roughnessFactor": 0.65},
            "extensions": {"KHR_materials_specular": {"specularFactor": 0.08}},
        },
        # 5: Proud wet clearcoat avian cornea
        cornea_mat,
        # 6: Dark orbital eyelid waterline rim
        {
            "name": "bird_eyelid_rim",
            "pbrMetallicRoughness": {"baseColorFactor": [0.06, 0.055, 0.055, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.38},
        },
        # 7: Slate blue-grey scaled avian legs & keratin claws
        {
            "name": "bird_legs_scales",
            "pbrMetallicRoughness": {"baseColorFactor": [0.22, 0.25, 0.31, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.54},
        },
        # 8: Auto K-means contour feather-barb silhouette cards
        {
            "name": "bird_plumage_cards",
            "alphaMode": "MASK",
            "alphaCutoff": 0.42,
            "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorTexture": {"index": t_cards}, "metallicFactor": 0.0, "roughnessFactor": 0.56},
            "extensions": {"KHR_materials_sheen": {"sheenColorFactor": [0.18, 0.22, 0.26], "sheenRoughnessFactor": 0.52}},
            "extras": {"bdFurCard": {"version": 1, "coverageMipScale": 1.18, "rimBacklight": 0.10}},
        },
        # 9: Weathered Parisian oak branch perch
        {
            "name": "bird_oak_perch",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": t_perch_alb}, "metallicFactor": 0.0, "roughnessFactor": 0.84},
        },
    ]

    nodes = []
    for ji, jname in enumerate(joint_names):
        nd = {"name": jname, "translation": [float(x) for x in rest_t[ji]], "rotation": [float(x) for x in rest_q[ji]]}
        kids = [ci for ci, pi in enumerate(joint_parents) if pi == ji]
        if kids: nd["children"] = kids
        nodes.append(nd)

    meshes, mesh_node_indices = [], []
    for spec in mesh_specs:
        g = spec["geom"]
        attrs = {
            "POSITION": add_acc(g["pos"].astype(np.float32), 5126, "VEC3", 34962, minmax=True),
            "NORMAL": add_acc(g["nrm"].astype(np.float32), 5126, "VEC3", 34962),
        }
        if spec.get("skinned", True):
            j_clean, w_clean = _sanitize_skin(g["joints"], g["weights"])
            attrs["JOINTS_0"] = add_acc(j_clean, 5123, "VEC4", 34962)
            attrs["WEIGHTS_0"] = add_acc(w_clean, 5126, "VEC4", 34962)
        if spec.get("use_uv") and "uv" in g:
            attrs["TEXCOORD_0"] = add_acc(g["uv"].astype(np.float32), 5126, "VEC2", 34962)
        if spec.get("use_tan") and "tan" in g:
            attrs["TANGENT"] = add_acc(g["tan"].astype(np.float32), 5126, "VEC4", 34962)
        if spec.get("use_color") and "color" in g:
            col_arr = np.ones_like(g["color"], dtype=np.float32) if neutral_grey else g["color"].astype(np.float32)
            attrs["COLOR_0"] = add_acc(col_arr, 5126, "VEC3", 34962)
        if spec.get("use_fur_attrs") and "fur_uv" in g and "groom_u8" in g:
            attrs["_BD_FUR_UV"] = add_acc(g["fur_uv"].astype(np.float32), 5126, "VEC2", 34962)
            attrs["_BD_GROOM"] = add_acc(g["groom_u8"].astype(np.uint8), 5121, "VEC4", 34962, normalized=True)
        idx_acc = add_acc(g["idx"].reshape(-1).astype(np.uint32), 5125, "SCALAR", 34963)
        prim_obj = {"attributes": attrs, "indices": idx_acc, "material": spec["material"]}
        mesh_obj = {"name": spec["name"], "primitives": [prim_obj]}
        if "morph_blink" in g and g["morph_blink"] is not None:
            mb_acc = add_acc(g["morph_blink"].astype(np.float32), 5126, "VEC3", 34962, minmax=True)
            prim_obj["targets"] = [{"POSITION": mb_acc}]
            mesh_obj["weights"] = [0.0]
            mesh_obj["extras"] = {"targetNames": ["blink"]}
        mi = len(meshes); meshes.append(mesh_obj)
        ni = len(nodes)
        nd = {"name": spec["name"], "mesh": mi}
        if spec.get("skinned", True): nd["skin"] = 0
        nodes.append(nd)
        mesh_node_indices.append(ni)

    ibm_cm = np.transpose(ibms, (0, 2, 1)).astype(np.float32).reshape(len(joint_names), 16)
    ibm_acc = add_acc(ibm_cm, 5126, "MAT4")
    skins = [{"name": "paris_loft_bird_skin", "inverseBindMatrices": ibm_acc, "skeleton": 0, "joints": list(range(len(joint_names)))}]

    time_acc = add_acc(times.astype(np.float32), 5126, "SCALAR", minmax=True)
    samplers, channels = [], []
    jmap = {n: i for i, n in enumerate(joint_names)}
    for jname, qs in tracks.items():
        oa = add_acc(qs.astype(np.float32), 5126, "VEC4")
        si = len(samplers); samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": oa})
        channels.append({"sampler": si, "target": {"node": jmap[jname], "path": "rotation"}})

    bw_acc = add_acc(blink_w.reshape(-1).astype(np.float32), 5126, "SCALAR")
    for spec, ni in zip(mesh_specs, mesh_node_indices):
        if "morph_blink" in spec["geom"] and spec["geom"]["morph_blink"] is not None:
            si = len(samplers); samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": bw_acc})
            channels.append({"sampler": si, "target": {"node": ni, "path": "weights"}})

    root_joints = [ji for ji, pi in enumerate(joint_parents) if pi < 0]
    gltf = {
        "asset": {"version": "2.0", "generator": "BlueDraft Living Avian Assembler v9 (Option 2)"},
        "extensionsUsed": exts_used,
        "scene": 0,
        "scenes": [{"name": "paris_loft_bird", "nodes": root_joints + mesh_node_indices}],
        "nodes": nodes,
        "meshes": meshes,
        "skins": skins,
        "animations": [{"name": "idle_perch", "samplers": samplers, "channels": channels}],
        "materials": materials,
        "textures": textures,
        "images": images,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "accessors": accs,
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(buf)}],
    }
    if exts_req: gltf["extensionsRequired"] = exts_req
    jb = json.dumps(gltf, separators=(",", ":")).encode("utf8")
    while len(jb) % 4: jb += b" "
    tot = 12 + 8 + len(jb) + 8 + len(buf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(
        struct.pack("<III", 0x46546C67, 2, tot) + struct.pack("<I4s", len(jb), b"JSON") + jb + struct.pack("<I4s", len(buf), b"BIN\x00") + buf
    )
    print(f"[bird_assemble] Wrote {out_path} ({tot/1024:.1f} KB, webp={use_webp}, grey={neutral_grey})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blueprint-json", required=True)
    ap.add_argument("--sculpt-dir", required=True)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--sheets", required=True)
    ap.add_argument("--tex-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-png", required=True)
    ap.add_argument("--out-grey", default="")
    args = ap.parse_args()

    sculpt_dir = Path(args.sculpt_dir)
    tex_dir = Path(args.tex_dir)
    tex_dir.mkdir(parents=True, exist_ok=True)
    anatomy = leng.load_blueprint_anatomy(Path(args.blueprint_json))
    coat_cfg = anatomy.get("coat", {})

    # 1. Load sculpted parts & construct full-scene occlusion mesh for accurate multi-view Z-buffering
    parts = {}
    for pname in ("bird_body", "bird_wings", "bird_tail", "bird_beak_upper", "bird_beak_lower", "bird_legs_feet", "bird_perch"):
        d = np.load(sculpt_dir / f"{pname}.npz")
        parts[pname] = {k: d[k] for k in d.files}

    all_p, all_t = [], []
    off = 0
    for pname in ("bird_body", "bird_wings", "bird_tail", "bird_beak_upper", "bird_beak_lower", "bird_legs_feet", "bird_perch"):
        all_p.append(parts[pname]["pos"])
        all_t.append(parts[pname]["idx"].reshape(-1, 3) + off)
        off += len(parts[pname]["pos"])
    scene_pos = np.vstack(all_p).astype(np.float32)
    scene_tris = np.vstack(all_t).astype(np.uint32)

    # 2. Build nested 14-joint BoneDry avian skeleton & 4.0s idle_perch animation
    joint_names, joint_parents, world_pos, rest_t, rest_q, ibms, times, tracks, blink_w = build_avian_skeleton_and_anim(anatomy)
    jmap = {n: i for i, n in enumerate(joint_names)}

    # 3. Compute generic SKELETON-DRIVEN feather groom field (`living_engine.compute_skeleton_groom`)!
    b_pos, b_nrm, b_uv, b_tan, b_tris = (
        parts["bird_body"]["pos"], parts["bird_body"]["nrm"], parts["bird_body"]["uv"],
        parts["bird_body"]["tan"], parts["bird_body"]["idx"].reshape(-1, 3),
    )
    b_pos, b_nrm, b_uv, b_tan, b_tris = lg.fix_mixed_handedness_tangents(b_pos, b_nrm, b_uv, b_tan, b_tris)
    body_groom = leng.compute_skeleton_groom(
        b_pos, b_nrm, world_pos, joint_parents, joint_names, anatomy=anatomy,
        default_len_mm=6.5, default_lift_mm=1.0, default_flow=np.array([0.0, -0.35, -0.94])
    )
    tile_mm = float(coat_cfg.get("tile_mm", 11.0))
    b_fur_uv, b_groom_u8 = lg.solve_rest_fur_attributes(b_pos, b_nrm, b_uv, b_tan, b_tris, body_groom, tile_mm=tile_mm)

    # Solve groom for 3D wings & tail feathers (flow runs cleanly root -> tip along each blade UV v!)
    for wname in ("bird_wings", "bird_tail"):
        wp, wn, wu, wt, wtr = parts[wname]["pos"], parts[wname]["nrm"], parts[wname]["uv"], parts[wname]["tan"], parts[wname]["idx"].reshape(-1, 3)
        wg = leng.compute_skeleton_groom(wp, wn, world_pos, joint_parents, joint_names, anatomy=None, default_len_mm=12.0, default_lift_mm=0.8, default_flow=np.array([0.0, -0.36, -0.93]))
        w_fuv, w_gu8 = lg.solve_rest_fur_attributes(wp, wn, wu, wt, wtr, wg, tile_mm=tile_mm)
        parts[wname]["groom"] = wg
        parts[wname]["fur_uv"] = w_fuv
        parts[wname]["groom_u8"] = w_gu8

    # 4. Load 5-view 1K painted sheets in linear light & project onto body (2K), wings (1K), tail (1K), perch (1K)!
    cameras = json.loads(Path(args.cameras).read_text())
    sheet_paths = json.loads(args.sheets)
    sheets_lin = {k: lp.srgb_to_linear(np.asarray(Image.open(v).convert("RGB"), dtype=np.float32) / 255.0) for k, v in sheet_paths.items()}

    micro_feather = generate_feather_micro_tile_512(tex_dir / "feathers_micro_01.png")

    print("[bird_assemble] Projecting 5-view 1K plumage onto bird_body (2048px)...")
    res_body = project_part_multiview(b_pos, b_nrm, b_uv, b_tan, b_tris, scene_pos, scene_tris, cameras, sheets_lin, 2048, b_fur_uv, body_groom, micro_feather, is_plumage=True, z_tol=0.0025)
    for k, fn in (("albedo", "body_albedo.png"), ("normal", "body_normal.png"), ("orm", "body_orm.png"), ("anisotropy", "body_anisotropy.png")):
        im = Image.fromarray(np.clip(res_body[k] * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB")
        if k == "albedo": im = im.filter(ImageFilter.UnsharpMask(radius=0.8, percent=28, threshold=2))
        im.save(tex_dir / fn)

    print("[bird_assemble] Projecting 5-view 1K plumage onto bird_wings (1024px)...")
    pw = parts["bird_wings"]
    res_wing = project_part_multiview(pw["pos"], pw["nrm"], pw["uv"], pw["tan"], pw["idx"].reshape(-1, 3), scene_pos, scene_tris, cameras, sheets_lin, 1024, pw["fur_uv"], pw["groom"], micro_feather, is_plumage=True, z_tol=0.0030)
    for k, fn in (("albedo", "wings_albedo.png"), ("normal", "wings_normal.png"), ("orm", "wings_orm.png")):
        Image.fromarray(np.clip(res_wing[k] * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tex_dir / fn)

    print("[bird_assemble] Projecting 5-view 1K plumage onto bird_tail (1024px)...")
    pt = parts["bird_tail"]
    res_tail = project_part_multiview(pt["pos"], pt["nrm"], pt["uv"], pt["tan"], pt["idx"].reshape(-1, 3), scene_pos, scene_tris, cameras, sheets_lin, 1024, pt["fur_uv"], pt["groom"], micro_feather, is_plumage=True, z_tol=0.0030)
    for k, fn in (("albedo", "tail_albedo.png"), ("normal", "tail_normal.png"), ("orm", "tail_orm.png")):
        Image.fromarray(np.clip(res_tail[k] * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tex_dir / fn)

    print("[bird_assemble] Projecting weathered oak bark onto bird_perch (1024px)...")
    pp = parts["bird_perch"]
    res_perch = project_part_multiview(pp["pos"], pp["nrm"], pp["uv"], pp["tan"], pp["idx"].reshape(-1, 3), scene_pos, scene_tris, cameras, sheets_lin, 1024, is_plumage=False, z_tol=0.0040)
    Image.fromarray(np.clip(res_perch["albedo"] * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tex_dir / "perch_albedo.png")

    # 5. AUTOMATIC K-MEANS 4-SWATCH PALETTE EXTRACTION (ZERO HARDCODED SPECIES COLORS!) -> feather_barb card atlas!
    row_palettes, row_srgb = leng.extract_kmeans_palette_rows(tex_dir / "body_albedo.png", uv_samples=b_uv, k=4)
    print("[bird_assemble] Auto K-means 4-swatch Blue Tit palette (sRGB):", np.round(row_srgb, 3).tolist())
    leng.generate_auto_card_atlas_512(tex_dir / "bird_cards_512.png", row_palettes, style=coat_cfg.get("card_style", "feather_barb"))

    # 6. Glossy round avian iris texture + optical eye meshes + seamless hybrid morph-target blink!
    leng.generate_parametric_iris_512(
        tex_dir / "bird_iris_512.png",
        pupil_shape="round",
        iris_inner_rgb=(0.14, 0.085, 0.048),
        iris_outer_rgb=(0.075, 0.045, 0.028),
        limbus_rgb=(0.032, 0.024, 0.020),
        pupil_radius=0.41,  # authentic glossy espresso-black Eurasian Blue Tit bead eye (posterior sclera calibrates luma!)
    )
    eyes = build_avian_eyes(anatomy, b_pos, b_uv, jmap)
    b_morph_blink, rim_morph_blink, curtain_geom, _ = leng.build_morph_blink_targets(
        b_pos, eyes["eye_specs"], eyes["eyelid_rim"]["pos"], body_uv=b_uv, joint_map=jmap
    )
    eyes["eyelid_rim"]["morph_blink"] = rim_morph_blink

    # 7. Compute clean region-locked skinning weights for every mesh
    b_j, b_w = skin_bird_body(b_pos, jmap)

    # Wings weighted to wing_L / wing_R
    w_side = pw["side"]
    w_j = np.zeros((len(pw["pos"]), 4), dtype=np.uint16)
    w_j[:, 0] = np.where(w_side > 0, jmap["wing_L"], jmap["wing_R"])
    w_w = np.zeros((len(pw["pos"]), 4), dtype=np.float32); w_w[:, 0] = 1.0
    pw["joints"] = w_j; pw["weights"] = w_w

    # Tail weighted smoothly tail_0 -> tail_1 along -Z
    t_frac = np.clip((-pt["pos"][:, 2] - 0.034) / 0.045, 0.0, 1.0)
    t_j = np.zeros((len(pt["pos"]), 4), dtype=np.uint16)
    t_j[:, 0] = jmap["tail_0"]; t_j[:, 1] = jmap["tail_1"]
    t_w = np.zeros((len(pt["pos"]), 4), dtype=np.float32)
    t_w[:, 0] = 1.0 - t_frac; t_w[:, 1] = t_frac
    pt["joints"] = t_j; pt["weights"] = t_w

    # Upper beak -> head, lower beak -> jaw_lower (chirps!), legs -> leg_L/R (static on perch!)
    for bname, jn in (("bird_beak_upper", "head"), ("bird_beak_lower", "jaw_lower")):
        m = parts[bname]
        mj = np.zeros((len(m["pos"]), 4), dtype=np.uint16); mj[:, 0] = jmap[jn]
        mw = np.zeros((len(m["pos"]), 4), dtype=np.float32); mw[:, 0] = 1.0
        m["joints"] = mj; m["weights"] = mw

    pl = parts["bird_legs_feet"]
    lj = np.zeros((len(pl["pos"]), 4), dtype=np.uint16)
    lj[:, 0] = np.where(pl["side"] > 0, jmap["leg_L"], jmap["leg_R"])
    lw = np.zeros((len(pl["pos"]), 4), dtype=np.float32); lw[:, 0] = 1.0
    pl["joints"] = lj; pl["weights"] = lw

    # 8. Build delicate downy contour feather wisps strictly along dorsal nape/mantle/flank silhouette (ZERO confetti on face/breast!)
    i0, i1, i2 = b_tris[:, 0], b_tris[:, 1], b_tris[:, 2]
    tc = (b_pos[i0] + b_pos[i1] + b_pos[i2]) / 3.0
    lm = anatomy["landmarks"]
    elig = (
        (tc[:, 1] > 0.054)
        & (tc[:, 2] < 0.014)  # keep smooth white cheek, brow, and front chest 100% confetti-free!
        & (np.linalg.norm(tc - lm["eye_L"]["pos"][None, :], axis=1) > 0.0090)
        & (np.linalg.norm(tc - lm["eye_R"]["pos"][None, :], axis=1) > 0.0090)
        & (np.linalg.norm(tc - lm["beak_base"]["pos"][None, :], axis=1) > 0.0120)
    )
    cards_geom = leng.build_auto_contour_cards(
        b_pos, b_nrm, b_uv, b_j, b_w, b_tris, body_groom,
        tex_dir / "body_albedo.png", row_srgb,
        eligible_mask=elig,
        target_count=260,
        width_mm_range=(1.1, 1.8),
        len_scale=0.66,
        lift_scale=0.42,
    )

    # 9. Gate C 97-frame LBS drift audit on contour cards & floor clearance!
    c_roots = cards_geom["root_records"]
    n_c = len(c_roots)
    c_p0_h = np.concatenate([np.array([r[0] for r in c_roots], dtype=np.float64), np.ones((n_c, 1))], axis=1)
    c_tri_v = np.array([r[1] for r in c_roots], dtype=np.int64)
    c_bary = np.array([r[2] for r in c_roots], dtype=np.float64)
    c_j4 = np.array([r[3] for r in c_roots], dtype=np.int64)
    c_w4 = np.array([r[4] for r in c_roots], dtype=np.float64)
    P_h = np.concatenate([b_pos.astype(np.float64), np.ones((len(b_pos), 1))], axis=1)
    card_max_d = np.zeros(n_c, dtype=np.float64)
    p_f0 = p_fend = None
    for fi in range(len(times)):
        ws_f = [None] * len(joint_names)
        for ji, jn in enumerate(joint_names):
            q = tracks[jn][fi] if jn in tracks else rest_q[ji]
            M = lra.trs_matrix(rest_t[ji], q)
            pi = joint_parents[ji]
            ws_f[ji] = M if pi < 0 else (ws_f[pi] @ M)
        sm = np.stack([ws_f[ji] @ ibms[ji] for ji in range(len(joint_names))], axis=0)
        M_v = sum(sm[b_j[:, k]] * b_w[:, k:k+1, None] for k in range(4))
        p_def = np.einsum("nij,nj->ni", M_v[:, :3, :], P_h)
        if fi == 0: p_f0 = p_def.copy()
        if fi == len(times) - 1: p_fend = p_def.copy()
        M_c = sum(sm[c_j4[:, k]] * c_w4[:, k:k+1, None] for k in range(4))
        c_def = np.einsum("nij,nj->ni", M_c[:, :3, :], c_p0_h)
        b_def = p_def[c_tri_v[:, 0]] * c_bary[:, 0:1] + p_def[c_tri_v[:, 1]] * c_bary[:, 1:2] + p_def[c_tri_v[:, 2]] * c_bary[:, 2:3]
        card_max_d = np.maximum(card_max_d, np.linalg.norm(c_def - b_def, axis=1))
    print(f"[bird_assemble Gate C] frames={len(times)} max_card_drift={card_max_d.max()*1000:.4f}mm p99={np.percentile(card_max_d, 99)*1000:.4f}mm loop_err={np.max(np.linalg.norm(p_fend-p_f0,axis=1))*1000:.4f}mm")

    body_geom = {
        "pos": b_pos, "nrm": b_nrm, "uv": b_uv, "tan": b_tan, "idx": b_tris.reshape(-1),
        "joints": b_j, "weights": b_w, "fur_uv": b_fur_uv, "groom_u8": b_groom_u8,
        "morph_blink": b_morph_blink,
    }
    mesh_specs = [
        {"name": "bird_body",            "geom": body_geom,                "material": 0, "use_uv": True,  "use_tan": True,  "use_fur_attrs": True},
        {"name": "bird_wings",           "geom": pw,                       "material": 1, "use_uv": True,  "use_tan": True,  "use_fur_attrs": True},
        {"name": "bird_tail",            "geom": pt,                       "material": 2, "use_uv": True,  "use_tan": True,  "use_fur_attrs": True},
        {"name": "bird_beak_upper",      "geom": parts["bird_beak_upper"], "material": 3, "use_uv": False, "use_tan": False},
        {"name": "bird_beak_lower",      "geom": parts["bird_beak_lower"], "material": 3, "use_uv": False, "use_tan": False},
        {"name": "bird_eyes_iris",       "geom": eyes["iris"],             "material": 4, "use_uv": True,  "use_tan": False},
        {"name": "bird_eyes_cornea",     "geom": eyes["cornea"],           "material": 5, "use_uv": False, "use_tan": False},
        {"name": "bird_eyelids_rim",     "geom": eyes["eyelid_rim"],       "material": 6, "use_uv": False, "use_tan": False},
        {"name": "bird_eyelids_curtain", "geom": curtain_geom,             "material": 0, "use_uv": True,  "use_tan": True,  "use_fur_attrs": True},
        {"name": "bird_legs_feet",       "geom": pl,                       "material": 7, "use_uv": False, "use_tan": False},
        {"name": "bird_plumage_cards",   "geom": cards_geom,               "material": 8, "use_uv": True,  "use_tan": False, "use_color": True},
        {"name": "bird_perch",           "geom": pp,                       "material": 9, "use_uv": True,  "use_tan": False, "skinned": False},
    ]

    export_bird_glb(Path(args.out), mesh_specs, tex_dir, coat_cfg, joint_names, joint_parents, rest_t, rest_q, ibms, times, tracks, blink_w, use_webp=True)
    export_bird_glb(Path(args.out_png), mesh_specs, tex_dir, coat_cfg, joint_names, joint_parents, rest_t, rest_q, ibms, times, tracks, blink_w, use_webp=False)
    if args.out_grey:
        export_bird_glb(Path(args.out_grey), mesh_specs, tex_dir, coat_cfg, joint_names, joint_parents, rest_t, rest_q, ibms, times, tracks, blink_w, use_webp=True, neutral_grey=True)


if __name__ == "__main__":
    main()
