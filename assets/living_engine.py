#!/usr/bin/env python3
"""
BlueDraft Living Engine v9 (100% Domain-Agnostic, Option 2 Local)

Reusable anatomical living-creature engine shared across mammals, birds, reptiles, and characters:
  - Declarative `blueprint.json` landmark / zone / coat loader (zero species-hardcoded coordinates)
  - Generic skeleton-downstream groom flow solver (`compute_skeleton_groom`)
  - Automatic K-means 4-swatch coat/plumage palette extraction from projected `albedo.png`
  - Auto-palette 4x4 RGBA contour card atlas generator (`fur_tuft` & `feather_barb` styles)
  - Seamless spherical-glide glTF Morph-Target (`TARGETS`) blink generator (zero cornea poke-through!)
  - Generalized `optic_eye` builder (`vertical_slit` | `round` | `horizontal_bar`, recessed caruncle, wet meniscus)
  - Whisker / filament follicle micro-AO albedo stamper
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

import living_groom as lg


def _normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if v.ndim == 1:
        n = float(np.linalg.norm(v))
        return v / n if n > eps else np.zeros_like(v)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > eps, v / np.maximum(n, eps), 0.0)


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def load_blueprint_anatomy(bp_json_path: Path) -> dict[str, Any]:
    """Load solved landmarks, zones, coat config, and envelope in meters from `blueprint.json`."""
    data = json.loads(Path(bp_json_path).read_text())
    units = str(data.get("units", "mm")).lower()
    to_m = 0.001 if units == "mm" else (0.01 if units == "cm" else 1.0)

    landmarks = {}
    for lm in data.get("landmarks", []):
        landmarks[lm["id"]] = {
            "id": lm["id"],
            "kind": lm.get("kind", "anchor"),
            "pos": np.array(lm["pos"], dtype=np.float64) * to_m,
            "normal": _normalize(lm["normal"]) if lm.get("normal") is not None else None,
            "radius": float(lm["radius"]) * to_m if lm.get("radius") is not None else None,
            "mirrored_from": lm.get("mirrored_from"),
        }

    zones = []
    for z in data.get("zones", []):
        zones.append({
            "id": z["id"],
            "kind": z.get("kind", "coat"),
            "landmarks": list(z.get("landmarks", [])),
            "pos": np.array(z["pos"], dtype=np.float64) * to_m if z.get("pos") is not None else None,
            "size": np.array(z["size"], dtype=np.float64) * to_m if z.get("size") is not None else None,
            "radius": float(z["radius"]) * to_m if z.get("radius") is not None else None,
            "coat_mask": z.get("coat_mask"),
            "length_mm": z.get("length_mm"),
            "lift_mm": z.get("lift_mm"),
        })

    return {
        "name": data.get("name", "creature"),
        "units": units,
        "to_m": to_m,
        "envelope": data.get("envelope", {}),
        "landmarks": landmarks,
        "zones": zones,
        "coat": data.get("coat") or {},
    }


def compute_skeleton_groom(
    pos: np.ndarray,
    nrm: np.ndarray,
    joint_world: list[np.ndarray],
    joint_parents: list[int],
    joint_names: list[str],
    anatomy: dict[str, Any] | None = None,
    default_len_mm: float = 10.0,
    default_lift_mm: float = 1.6,
    default_flow: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """
    Generic skeleton-downstream bio-surface tangent flow solver for ANY rigged vertebrate
    (mammals, birds, reptiles, fish). Projects smooth bone-segment directions onto the surface
    tangent plane and applies declarative `[[zones]]` bare-tissue exclusions & length overrides.
    """
    P = np.asarray(pos, dtype=np.float64)
    N = _normalize(np.asarray(nrm, dtype=np.float64))
    nv = len(P)

    # Build oriented bone segments (parent -> child) with natural coat sweep direction:
    # spine/tail/limbs sweep parent -> child (or backward along spine); head sweeps snout -> crown/back!
    segs_a, segs_b, segs_dir, segs_w = [], [], [], []
    for ji, p_idx in enumerate(joint_parents):
        if p_idx < 0:
            continue
        jn = joint_names[ji].lower()
        # Skip eye/eyelid/jaw internal rig joints when computing exterior coat flow
        if any(k in jn for k in ("eye", "lid", "jaw", "beak")):
            continue
        pa = np.asarray(joint_world[p_idx], dtype=np.float64)
        pb = np.asarray(joint_world[ji], dtype=np.float64)
        dv = pb - pa
        blen = float(np.linalg.norm(dv))
        if blen < 1e-4:
            continue
        bdir = dv / blen
        # Coat/feathers sweep FROM head/chest DOWNWARD and BACKWARD toward tail/wingtips/feet!
        if any(k in jn for k in ("neck", "head", "chest", "spine")):
            # Torso/neck bones run pelvis->head (+Y/+Z), whereas coat flows head->pelvis (-bdir)!
            flow_d = -bdir
            w = 1.35
        else:
            # Tail, wings, shoulders, forelegs, hindlegs sweep proximal -> distal (+bdir)!
            flow_d = bdir
            w = 1.15
        segs_a.append(pa)
        segs_b.append(pb)
        segs_dir.append(flow_d)
        segs_w.append(w)

    if len(segs_a) == 0:
        G_raw = np.tile(np.array([0.0, -0.35, -0.94], dtype=np.float64), (nv, 1))
    else:
        G_raw = np.zeros((nv, 3), dtype=np.float64)
        W_acc = np.zeros(nv, dtype=np.float64)
        # Characteristic scale from mesh bounding box
        span = float(np.max(P.max(axis=0) - P.min(axis=0)))
        sigma = max(span * 0.14, 0.012)
        inv2s2 = 1.0 / (2.0 * sigma * sigma)
        for pa, pb, fdir, bw in zip(segs_a, segs_b, segs_dir, segs_w):
            ab = pb - pa
            ab2 = max(float(np.dot(ab, ab)), 1e-9)
            t = np.clip(((P - pa[None, :]) @ ab) / ab2, 0.0, 1.0)
            closest = pa[None, :] + t[:, None] * ab[None, :]
            d2 = np.sum((P - closest) ** 2, axis=1)
            w = bw * np.exp(-d2 * inv2s2) + 1e-4 / (d2 + sigma * sigma)
            G_raw += w[:, None] * fdir[None, :]
            W_acc += w
        G_raw /= np.maximum(W_acc[:, None], 1e-9)
        if default_flow is not None:
            df = _normalize(np.asarray(default_flow, dtype=np.float64))
            G_raw = 0.72 * _normalize(G_raw) + 0.28 * df[None, :]

    # Project cleanly onto surface tangent plane
    G = G_raw - np.sum(G_raw * N, axis=1, keepdims=True) * N
    gn = np.linalg.norm(G, axis=1, keepdims=True)
    fallback = np.cross(N, np.array([1.0, 0.0, 0.0], dtype=np.float64)[None, :])
    fb_n = np.linalg.norm(fallback, axis=1, keepdims=True)
    fallback = np.where(fb_n > 1e-5, fallback / np.maximum(fb_n, 1e-5), np.array([0.0, 0.0, -1.0]))
    G = np.where(gn > 1e-5, G / np.maximum(gn, 1e-5), fallback)
    C = _normalize(np.cross(N, G))

    fur_mask = np.ones(nv, dtype=np.float64)
    swept_len = np.full(nv, default_len_mm / 1000.0, dtype=np.float64)
    lift_m = np.full(nv, default_lift_mm / 1000.0, dtype=np.float64)
    aniso = np.full(nv, 0.56, dtype=np.float64)

    # Apply declarative [[zones]] from solved blueprint.json (bare skin, keratin beak/claws, eye sockets, long plumage!)
    if anatomy:
        lm_map = anatomy.get("landmarks", {})
        for z in anatomy.get("zones", []):
            z_w = np.zeros(nv, dtype=np.float64)
            z_rad = z.get("radius")
            if z.get("landmarks"):
                for lid in z["landmarks"]:
                    if lid in lm_map:
                        lp = lm_map[lid]["pos"]
                        r = z_rad if z_rad is not None else (lm_map[lid].get("radius") or 0.008)
                        d = np.linalg.norm(P - lp[None, :], axis=1)
                        z_w = np.maximum(z_w, _smoothstep(r * 1.18, r * 0.72, d))
            elif z.get("pos") is not None and z.get("size") is not None:
                zp = z["pos"]
                hs = z["size"] * 0.5
                q = np.abs(P - zp[None, :]) / np.maximum(hs[None, :], 1e-5)
                d_box = np.max(q, axis=1)
                z_w = np.maximum(z_w, _smoothstep(1.12, 0.85, d_box))
            elif z.get("pos") is not None and z_rad is not None:
                d = np.linalg.norm(P - z["pos"][None, :], axis=1)
                z_w = np.maximum(z_w, _smoothstep(z_rad * 1.18, z_rad * 0.72, d))

            if z.get("coat_mask") is not None:
                cm = float(z["coat_mask"])
                fur_mask = fur_mask * (1.0 - z_w) + cm * z_w
            if z.get("length_mm") is not None:
                swept_len = swept_len * (1.0 - z_w) + (float(z["length_mm"]) / 1000.0) * z_w
            if z.get("lift_mm") is not None:
                lift_m = lift_m * (1.0 - z_w) + (float(z["lift_mm"]) / 1000.0) * z_w

    fur_mask = np.clip(fur_mask, 0.0, 1.0)
    aniso = np.clip(aniso * (0.15 + 0.85 * fur_mask), 0.0, 0.85)
    return {
        "G": G.astype(np.float32),
        "C": C.astype(np.float32),
        "fur_mask": fur_mask.astype(np.float32),
        "swept_len": swept_len.astype(np.float32),
        "lift_m": lift_m.astype(np.float32),
        "aniso": aniso.astype(np.float32),
    }


def extract_kmeans_palette_rows(
    albedo_path: Path,
    uv_samples: np.ndarray | None = None,
    k: int = 4,
    seed: int = 42,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """
    Automatically extract `k=4` bright sRGB coat/plumage swatch rows from the asset's projected
    `albedo.png` via pure-NumPy K-means++, sorted by luminance so ANY animal colorway (ginger tabby,
    blue tit, red fox, husky, green parrot) automatically builds exact color-matched silhouette cards!
    Returns `(row_palettes_srgb, row_srgb_centroids)`.
    """
    im = np.asarray(Image.open(albedo_path).convert("RGB"), dtype=np.float32) / 255.0
    H, W = im.shape[:2]
    if uv_samples is not None and len(uv_samples) > 0:
        us = np.clip((uv_samples[:, 0] * W).astype(np.int32), 0, W - 1)
        vs = np.clip((uv_samples[:, 1] * H).astype(np.int32), 0, H - 1)
        pts = im[vs, us]
    else:
        pts = im[::4, ::4].reshape(-1, 3)

    # Filter out near-black padding texels so K-means focuses strictly on real painted coat colors
    luma = 0.2126 * pts[:, 0] + 0.7152 * pts[:, 1] + 0.0722 * pts[:, 2]
    pts = pts[luma > 0.08]
    if len(pts) < k * 4:
        pts = im[::8, ::8].reshape(-1, 3)

    rng = np.random.default_rng(seed)
    if len(pts) > 8000:
        pts = pts[rng.choice(len(pts), size=8000, replace=False)]

    # K-means++ initialization
    centers = np.zeros((k, 3), dtype=np.float32)
    centers[0] = pts[int(rng.integers(0, len(pts)))]
    for ci in range(1, k):
        d2 = np.min(np.sum((pts[:, None, :] - centers[None, :ci, :]) ** 2, axis=2), axis=1)
        probs = d2 / max(float(np.sum(d2)), 1e-8)
        centers[ci] = pts[int(rng.choice(len(pts), p=probs))]

    for _ in range(20):
        dists = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        for ci in range(k):
            m = labels == ci
            if np.any(m):
                centers[ci] = np.mean(pts[m], axis=0)

    # Sort swatches dark -> bright and slightly lift (+6%) so WebGL2 residual COLOR_0 stays <= 1.0 cleanly!
    c_luma = 0.2126 * centers[:, 0] + 0.7152 * centers[:, 1] + 0.0722 * centers[:, 2]
    order = np.argsort(c_luma)
    centers = np.clip(centers[order] * 1.06 + 0.02, 0.06, 0.96).astype(np.float32)

    palettes = []
    for ci in range(k):
        c_mid = centers[ci]
        c_root = np.clip(c_mid * 0.93, 0.05, 0.94).astype(np.float32)
        c_tip = np.clip(c_mid * 1.05 + 0.02, 0.08, 0.98).astype(np.float32)
        palettes.append((c_root, c_tip))
    return palettes, centers


def generate_auto_card_atlas_512(
    out_path: Path,
    row_palettes_srgb: list[tuple[np.ndarray, np.ndarray]],
    style: str = "fur_tuft",
    res: int = 512,
    seed: int = 211,
) -> Path:
    """
    Generate a crisp 512x512 RGBA 4x4 color-baked silhouette card atlas for either:
      - `style="fur_tuft"`     : dense soft shorthair/longhair mammal locks
      - `style="feather_barb"` : delicate contour plumage feather tips with central rachis & angled barbs
    """
    rng = np.random.default_rng(seed)
    atlas_rgb = np.ones((res, res, 3), dtype=np.float32)
    atlas_a = np.zeros((res, res), dtype=np.float32)

    cols, rows = 4, len(row_palettes_srgb)
    cw, ch = res // cols, res // rows

    for r_i in range(rows):
        c_root, c_tip = row_palettes_srgb[r_i]
        for c_i in range(cols):
            cell_a = np.zeros((ch, cw), dtype=np.float32)
            cell_rgb = np.zeros((ch, cw, 3), dtype=np.float32)
            cell_rgb[:, :] = 0.5 * (c_root + c_tip)

            if style == "feather_barb":
                # Delicate airy plumulaceous downy feather wisps (fine V-angled separated barbs — ZERO solid oval confetti!)
                yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
                v = (yy - ch * 0.05) / (ch * 0.88)
                u = (xx - cw * 0.50) / (cw * 0.34)
                tilt = float(rng.uniform(-0.07, 0.07))
                u = u - tilt * v
                au = np.abs(u)
                # Tapered downy contour feather silhouette envelope (soft narrow tip)
                w_env = np.sin(np.clip(v, 0.0, 1.0) ** 0.82 * math.pi) * (1.0 - 0.25 * np.clip(v, 0.0, 1.0))
                w_lim = 0.14 + 0.78 * w_env
                u_norm = au / np.maximum(w_lim, 0.06)

                # Separated fine V-angled feather barbs radiating from slender rachis (gives airy plumage fuzz!)
                freq = float(rng.uniform(0.72, 0.92))
                phase = (yy - np.abs(xx - cw * 0.50) * 0.75) * freq + float(rng.uniform(0, 6.28))
                barb = np.clip(0.5 + 0.5 * np.sin(phase), 0.0, 1.0) ** 1.35
                # Fine barb gaps increase smoothly from spine to feathered outer fringe!
                barb_mask = (1.0 - 0.55 * np.clip(u_norm, 0.0, 1.0)) + 0.55 * np.clip(u_norm, 0.0, 1.0) * barb
                # Extra feathery notch breaks along outer vane so edges read as soft individual barbs
                notch = 0.72 + 0.28 * np.sin(v * 26.0 + float(rng.uniform(0, 6.28)))
                root_fade = np.clip(v / 0.22, 0.0, 1.0)
                tip_fade = np.clip((1.0 - v) / 0.24, 0.0, 1.0)
                vane_a = np.clip((1.00 - u_norm) / 0.26, 0.0, 1.0) * root_fade * tip_fade * barb_mask * notch
                cell_a = np.clip(vane_a * 1.12, 0.0, 1.0) * ((v >= 0.0) & (v <= 1.0))

                rachis = np.exp(-((xx - cw * 0.50) / 1.4) ** 2 * 2.2) * (1.0 - np.clip(v, 0.0, 1.0) * 0.80)
                t_col = np.clip(v, 0.0, 1.0)[:, :, None]
                base_c = c_root[None, None, :] * (1.0 - t_col) + c_tip[None, None, :] * t_col
                mod = (0.96 + 0.10 * barb + 0.06 * rachis)[:, :, None]
                cell_rgb = np.clip(base_c * mod, 0.0, 1.0)
            else:
                # Plush clumped mammal fur lock
                n_hairs = int(rng.integers(22, 29))
                for h_i in range(n_hairs):
                    frac = (h_i / max(n_hairs - 1, 1)) - 0.5
                    x_root = cw * (0.50 + frac * 0.34 + rng.uniform(-0.03, 0.03))
                    y_root = ch * rng.uniform(0.03, 0.12)
                    tip_len = ch * rng.uniform(0.62, 0.88) * (1.0 - 0.30 * abs(frac))
                    x_spread = cw * (frac * rng.uniform(0.20, 0.34) + rng.uniform(-0.04, 0.04))
                    curve_k = cw * rng.uniform(-0.05, 0.05)
                    w_base = rng.uniform(3.0, 4.8)
                    shade_k = rng.uniform(0.95, 1.05)

                    n_st = 280
                    ts = np.linspace(0.0, 1.0, n_st, dtype=np.float32)
                    xs = x_root + x_spread * (ts ** 1.15) + curve_k * np.sin(math.pi * ts)
                    ys = y_root + tip_len * ts
                    ws = w_base * np.minimum(ts / 0.16 + 0.35, 1.0) * ((1.0 - ts) ** 0.72 + 0.06)
                    a_core = np.minimum(ts / 0.20, 1.0) * np.clip((1.0 - ts) / 0.22, 0.0, 1.0)
                    col_t = np.clip((c_root[None, :] * (1.0 - ts[:, None]) + c_tip[None, :] * ts[:, None]) * shade_k, 0.0, 1.0)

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

            # 3px gutter + per-cell EDT RGB dilation so mipmaps never bleed between swatches!
            cell_a[:3, :] = 0.0; cell_a[-3:, :] = 0.0; cell_a[:, :3] = 0.0; cell_a[:, -3:] = 0.0
            solid = cell_a > 0.12
            if np.any(solid) and not np.all(solid):
                _, inds = distance_transform_edt(~solid, return_indices=True)
                cell_rgb = cell_rgb[inds[0], inds[1]]

            y0, x0 = r_i * ch, c_i * cw
            atlas_a[y0 : y0 + ch, x0 : x0 + cw] = cell_a
            atlas_rgb[y0 : y0 + ch, x0 : x0 + cw] = cell_rgb

    out_u8 = np.zeros((res, res, 4), dtype=np.uint8)
    out_u8[:, :, :3] = np.clip(atlas_rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out_u8[:, :, 3] = np.clip(atlas_a * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_u8, "RGBA").save(out_path)
    print(f"[living_engine] Generated {res}x{res} 4x4 auto-palette '{style}' atlas (coverage={np.mean(atlas_a > 0.42)*100:.1f}%) -> {out_path}")
    return out_path


def build_auto_contour_cards(
    body_pos: np.ndarray,
    body_nrm: np.ndarray,
    body_uv: np.ndarray,
    body_joints: np.ndarray,
    body_weights: np.ndarray,
    body_tris: np.ndarray,
    groom: dict[str, np.ndarray],
    albedo_path: Path,
    row_srgb: np.ndarray,
    eligible_mask: np.ndarray | None = None,
    target_count: int = 600,
    width_mm_range: tuple[float, float] = (1.6, 2.8),
    len_scale: float = 0.95,
    lift_scale: float = 0.95,
    seed: int = 313,
) -> dict[str, np.ndarray]:
    """
    Curvature/contour-driven silhouette card placement for ANY animal (fur tufts or contour feathers).
    Automatically picks outward-grazing ridge triangles (avoiding flat interior faces) and assigns
    each card to its closest bright K-means palette row with exact barycentric skinning!
    """
    rng = np.random.default_rng(seed)
    alb_srgb = np.asarray(Image.open(albedo_path).convert("RGB"), dtype=np.float32) / 255.0
    alb_lin = np.where(alb_srgb <= 0.04045, alb_srgb / 12.92, ((alb_srgb + 0.055) / 1.055) ** 2.4).astype(np.float32)
    AH, AW = alb_lin.shape[:2]
    row_lin = np.where(row_srgb <= 0.04045, row_srgb / 12.92, ((row_srgb + 0.055) / 1.055) ** 2.4).astype(np.float32)

    i0, i1, i2 = body_tris[:, 0], body_tris[:, 1], body_tris[:, 2]
    p0, p1, p2 = body_pos[i0].astype(np.float64), body_pos[i1].astype(np.float64), body_pos[i2].astype(np.float64)
    tc = (p0 + p1 + p2) / 3.0
    tn = _normalize(body_nrm[i0] + body_nrm[i1] + body_nrm[i2]).astype(np.float64)
    areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    fm_tri = (groom["fur_mask"][i0] + groom["fur_mask"][i1] + groom["fur_mask"][i2]) / 3.0

    # Favor true silhouette contours: dorsal ridge (+Y), flanks (|nx|), rear (-Z), and exclude flat front (+Z) stickers!
    sil_weight = np.maximum.reduce([
        np.clip(tn[:, 1] - 0.35, 0.0, 1.0) * 1.4,
        np.clip(-tn[:, 2] - 0.35, 0.0, 1.0) * 1.2,
        np.clip(np.abs(tn[:, 0]) - 0.55, 0.0, 1.0) * 0.9,
    ])
    mask = (fm_tri > 0.85) & (areas > 1e-10) & (sil_weight > 0.12) & (tn[:, 2] < 0.45)
    if eligible_mask is not None:
        mask &= eligible_mask

    cand = np.where(mask)[0]
    if len(cand) == 0:
        raise RuntimeError("No eligible silhouette triangles for auto contour cards")

    probs = areas[cand] * sil_weight[cand]
    probs /= np.sum(probs)
    chosen_tris = rng.choice(cand, size=target_count, replace=True, p=probs)

    ps, ns, us, cs, js, ws, ixs = [], [], [], [], [], [], []
    root_records = []
    v_off = 0

    for ti in chosen_tris:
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

        yaw = float(rng.uniform(-0.15, 0.15))
        G_j = _normalize(math.cos(yaw) * G_r + math.sin(yaw) * C_r)
        C_j = _normalize(np.cross(root_n, G_j))

        au = int(np.clip(root_uv[0] * AW, 0, AW - 1))
        av = int(np.clip(root_uv[1] * AH, 0, AH - 1))
        sampled_lin = alb_lin[av, au].copy()
        # Pick closest HUE-LOCKED K-means palette row (prioritize chromaticity so sky-blue crown NEVER jumps to olive mantle!)
        s_chr = sampled_lin / max(float(np.sum(sampled_lin)), 1e-4)
        r_chr = row_lin / np.maximum(np.sum(row_lin, axis=1, keepdims=True), 1e-4)
        dist_col = 0.55 * np.linalg.norm(row_lin - sampled_lin[None, :], axis=1) + 2.20 * np.linalg.norm(r_chr - s_chr[None, :], axis=1)
        row_i = int(np.argmin(dist_col))
        col_i = int(rng.integers(0, 4))
        res_col = np.clip(sampled_lin / np.maximum(row_lin[row_i], 0.04), 0.55, 1.0)
        base_col = np.clip(res_col * float(rng.uniform(0.97, 1.03)), 0.0, 1.0)

        base_len = max(float(b0 * groom["swept_len"][va] + b1 * groom["swept_len"][vb] + b2 * groom["swept_len"][vc]), 0.0025)
        base_lift = max(float(b0 * groom["lift_m"][va] + b1 * groom["lift_m"][vb] + b2 * groom["lift_m"][vc]), 0.00040)
        L_card = base_len * len_scale * float(rng.uniform(0.84, 1.22))
        H_lift = base_lift * lift_scale * float(rng.uniform(0.85, 1.30))
        W_half = 0.5 * (rng.uniform(width_mm_range[0], width_mm_range[1]) / 1000.0)

        roll = float(rng.uniform(-0.42, 0.42))
        W_axis = _normalize(math.cos(roll) * C_j + math.sin(roll) * root_n)

        c0 = root_p - root_n * 0.00018
        c1 = root_p + G_j * (L_card * 0.52) + root_n * (H_lift * 0.88)
        c2 = root_p + G_j * L_card + root_n * (H_lift * 0.72)

        w_scales = (0.94, 1.00, 0.76)
        centers = (c0, c1, c2)
        u0_c, u1_c = (col_i + 0.03) / 4.0, (col_i + 0.97) / 4.0
        v0_c, v1_c = (row_i + 0.03) / float(len(row_lin)), (row_i + 0.97) / float(len(row_lin))
        v_rows = (v0_c, 0.5 * (v0_c + v1_c), v1_c)

        card_fn = _normalize(np.cross(W_axis, c2 - c0))
        if float(np.dot(card_fn, root_n)) < 0.0:
            card_fn = -card_fn
        n_blend = _normalize(0.88 * root_n + 0.12 * card_fn).astype(np.float32)

        verts_c, uvs_c, cols_c = [], [], []
        ao_rows = (0.95, 1.00, 1.03)
        for ri in range(3):
            hw = W_half * w_scales[ri]
            verts_c.append(centers[ri] - W_axis * hw)
            verts_c.append(centers[ri] + W_axis * hw)
            uvs_c.append([u0_c, v_rows[ri]])
            uvs_c.append([u1_c, v_rows[ri]])
            col_r = np.clip(base_col * ao_rows[ri], 0.0, 1.0).astype(np.float32)
            cols_c.append(col_r)
            cols_c.append(col_r)

        # Barycentric skin weights (top 4 influences renormalized!)
        jw_acc: dict[int, float] = {}
        for vi, bi in ((va, b0), (vb, b1), (vc, b2)):
            for k in range(4):
                wk = float(body_weights[vi, k]) * bi
                if wk > 1e-7:
                    jk = int(body_joints[vi, k])
                    jw_acc[jk] = jw_acc.get(jk, 0.0) + wk
        top4 = sorted(jw_acc.items(), key=lambda kv: -kv[1])[:4]
        j4 = np.zeros(4, dtype=np.uint16)
        w4 = np.zeros(4, dtype=np.float32)
        tot_w = sum(v for _, v in top4)
        for k, (jk, wk) in enumerate(top4):
            j4[k] = jk
            w4[k] = wk / max(tot_w, 1e-8)

        vc_arr = np.array(verts_c, dtype=np.float32)
        e_a = (vc_arr[1] - vc_arr[0]).astype(np.float64)
        e_b = (vc_arr[2] - vc_arr[0]).astype(np.float64)
        if float(np.dot(np.cross(e_a, e_b), n_blend.astype(np.float64))) >= 0.0:
            idx_c = np.array([0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4], dtype=np.uint32) + v_off
        else:
            idx_c = np.array([0, 2, 1, 1, 2, 3, 2, 4, 3, 3, 4, 5], dtype=np.uint32) + v_off

        ps.append(vc_arr)
        ns.append(np.tile(n_blend[None, :], (6, 1)))
        us.append(np.array(uvs_c, dtype=np.float32))
        cs.append(np.array(cols_c, dtype=np.float32))
        js.append(np.tile(j4[None, :], (6, 1)))
        ws.append(np.tile(w4[None, :], (6, 1)))
        ixs.append(idx_c)
        root_records.append((root_p.astype(np.float64), (va, vb, vc), (b0, b1, b2), j4.copy(), w4.copy()))
        v_off += 6

    print(f"[living_engine] Built {len(root_records)} auto-contour silhouette cards ({len(root_records)*4} tris)")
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


def build_morph_blink_targets(
    body_pos: np.ndarray,
    eye_specs: list[dict[str, Any]],
    rim_pos: np.ndarray | None = None,
    body_uv: np.ndarray | None = None,
    joint_map: dict[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any] | None, dict[str, float]]:
    """
    AAA-style hybrid seamless Morph-Target (`TARGETS`) blink system:
      1. Organic orbital brow-hood roll & lower-cheek lift directly on `body_pos` (strictly exterior
         `r_alm >= 1.04`, so ZERO dark recessed socket triangles ever stretch across the eyeball!).
      2. Matching almond-slit closure morph on `rim_pos` (dark waterline seals cleanly into a curved line).
      3. Tucked furred upper/lower eyelid curtains (`curtain_geom`) folded invisibly inside the orbital
         hood at `w = 0.0` and unfolding seamlessly over the convex cornea dome (`r_cornea + 0.36mm`) to
         kiss the closed waterline at `w = 1.0` — ZERO eggshell cutout border, ZERO black spikes, ZERO gap!
    """
    P = np.asarray(body_pos, dtype=np.float64)
    delta_body = np.zeros_like(P)
    delta_rim = np.zeros((len(rim_pos), 3), dtype=np.float64) if rim_pos is not None else None
    min_clear_mm = 999.0

    # 1. Gentle organic brow-hood descent & lower-cheek cushion lift strictly on exterior skin (r_alm >= 1.04)
    for es in eye_specs:
        P_sock = np.asarray(es["P_sock"], dtype=np.float64)
        N_sock = _normalize(es["N_sock"])
        U_lat = _normalize(es["U_lat"])
        U_up = _normalize(es["U_up"])
        alm_w = float(es["alm_w"])
        alm_hu = float(es["alm_h_up"])
        alm_hl = float(es["alm_h_lo"])

        rel_s = P - P_sock[None, :]
        du = rel_s @ U_lat
        dv = rel_s @ U_up
        dn = rel_s @ N_sock
        ah = np.where(dv >= 0.0, alm_hu, alm_hl)
        r_alm = np.sqrt((du / alm_w) ** 2 + (dv / ah) ** 2)

        in_front = (dn > -0.0020) & (dn < 0.0085)
        # Strictly outside the recessed pocket (r_alm >= 1.04) -> ZERO dark pocket stretching!
        rim_guard = _smoothstep(1.02, 1.14, r_alm)
        outer_fade = _smoothstep(2.15, 1.20, r_alm)
        u_norm = np.clip(np.abs(du) / (alm_w * 1.15), 0.0, 1.0)
        arch = np.sqrt(np.maximum(1.0 - u_norm ** 2, 0.0))
        w_hood = np.where(in_front & (r_alm > 1.02) & (r_alm < 2.15), rim_guard * outer_fade * arch, 0.0)

        act = np.where(w_hood > 1e-4)[0]
        if len(act) > 0:
            is_up = dv[act] >= 0.0
            # Upper brow hood rolls softly down -1.8mm; lower cushion lifts +0.9mm
            shift_y = np.where(is_up, -0.0018, 0.0009) * w_hood[act]
            shift_n = np.where(is_up, 0.00045, 0.00025) * w_hood[act]
            delta_body[act] += U_up[None, :] * shift_y[:, None] + N_sock[None, :] * shift_n[:, None]

    # 2. Matching smooth almond-slit closure morph on dark waterline `rim_pos`
    if rim_pos is not None:
        R = np.asarray(rim_pos, dtype=np.float64)
        for es in eye_specs:
            C_eye = np.asarray(es["C_eye"], dtype=np.float64)
            P_sock = np.asarray(es["P_sock"], dtype=np.float64)
            N_sock = _normalize(es["N_sock"])
            U_lat = _normalize(es["U_lat"])
            U_up = _normalize(es["U_up"])
            r_safe = float(es["r_cornea"]) + 0.00068
            alm_w = float(es["alm_w"])
            alm_hu = float(es["alm_h_up"])
            alm_hl = float(es["alm_h_lo"])
            close_up = float(es.get("close_frac_up", 0.72))

            rel_s = R - P_sock[None, :]
            du = rel_s @ U_lat
            dv = rel_s @ U_up
            dn = rel_s @ N_sock
            ah = np.where(dv >= 0.0, alm_hu, alm_hl)
            r_alm = np.sqrt((du / alm_w) ** 2 + (dv / ah) ** 2)
            act = np.where((r_alm < 1.65) & (dn > -0.0065) & (dn < 0.0085))[0]
            if len(act) == 0:
                continue
            u_f = np.clip(du[act] / alm_w, -1.0, 1.0)
            dv_base_meet = (1.0 - 2.0 * close_up) * 0.5 * (alm_hu + alm_hl)
            dv_meet = dv_base_meet - 0.14 * alm_hl * (1.0 - u_f ** 2)
            close_gain = float(es.get("rim_close_gain", 0.94))
            p0_a = R[act]
            p1_a = p0_a + U_up[None, :] * ((dv_meet - dv[act]) * close_gain)[:, None]
            # Keep waterline gliding cleanly outside convex cornea dome!
            rel_e = p1_a - C_eye[None, :]
            d_e = np.linalg.norm(rel_e, axis=1)
            p1_a = np.where((d_e < r_safe)[:, None], C_eye[None, :] + _normalize(rel_e) * r_safe, p1_a)
            delta_rim[act] += (p1_a - p0_a)

    # 3. Seamless tucked furred upper & lower eyelid curtains (folded invisibly under brow/cheek at w=0,
    #    unfolding smoothly across the convex cornea dome at w=1 with zero cutout edge or black seam!)
    curtain_geom = None
    if body_uv is not None and joint_map is not None:
        brow_mask = (P[:, 1] > float(np.mean([e["P_sock"][1] for e in eye_specs])) + 0.006)
        brow_tree = cKDTree(P[brow_mask].astype(np.float32))
        brow_uv = body_uv[brow_mask]
        head_j = joint_map.get("head", 0)

        c_ps, c_ns, c_us, c_ts, c_ms, c_js, c_ws, c_ixs = [], [], [], [], [], [], [], []
        v_off = 0
        for es in eye_specs:
            C_eye = np.asarray(es["C_eye"], dtype=np.float64)
            P_sock = np.asarray(es["P_sock"], dtype=np.float64)
            N_sock = _normalize(es["N_sock"])
            U_lat = _normalize(es["U_lat"])
            U_up = _normalize(es["U_up"])
            r_curt = float(es["r_cornea"]) + 0.00040
            alm_w = float(es["alm_w"]) * 1.16
            alm_hu = float(es["alm_h_up"]) * 1.24
            alm_hl = float(es["alm_h_lo"]) * 1.18
            close_up = float(es.get("close_frac_up", 0.72))
            dv_base_meet = (1.0 - 2.0 * close_up) * 0.5 * (float(es["alm_h_up"]) + float(es["alm_h_lo"]))

            # Sample clean orbital feather/fur UV (explicit species override or directly above mid socket scaled to eye size!)
            if "eyelid_sample_pos" in es:
                s_pt = np.asarray(es["eyelid_sample_pos"], dtype=np.float32)
                all_tree = cKDTree(P.astype(np.float32))
                _, bi = all_tree.query(s_pt)
                uv_c = body_uv[bi]
            else:
                brow_off_y = max(0.0040, alm_hu * 1.45)
                _, bi = brow_tree.query((P_sock + U_up * brow_off_y + U_lat * (alm_w * 0.20)).astype(np.float32))
                uv_c = brow_uv[bi]

            # Build upper curtain (is_upper=True) + lower curtain (is_upper=False)
            for is_upper in (True, False):
                n_u, n_v = 24, 10
                p0_list, p1_list, n_list, uv_list, idx_list = [], [], [], [], []
                for iv in range(n_v + 1):
                    tv = iv / n_v  # 0 = anchored deeply inside rolled orbital hood, 1 = leading lash edge
                    for iu in range(n_u + 1):
                        tu = (iu / n_u) * 2.0 - 1.0  # -1..+1 across almond width
                        arch = math.sqrt(max(1.0 - (tu * 0.96) ** 2, 0.0))
                        du_pt = tu * alm_w
                        dv_meet_pt = dv_base_meet - 0.14 * float(es["alm_h_lo"]) * (1.0 - tu * tu)

                        if is_upper:
                            # Anchor tucked slightly INSIDE the upper orbital hood so ZERO seam step ever appears!
                            dv_anchor_open = alm_hu * (0.28 + 0.85 * arch)
                            dv_edge_open = dv_anchor_open - 0.0005 * arch  # folded tight under hood at w=0!
                            dv_anchor_closed = dv_anchor_open - 0.0006 * arch
                            dv_edge_closed = dv_meet_pt - 0.00045 * arch  # crisp overlap past slit -> 0 crescent gap!
                        else:
                            dv_anchor_open = -alm_hl * (0.28 + 0.88 * arch)
                            dv_edge_open = dv_anchor_open + 0.0004 * arch
                            dv_anchor_closed = dv_anchor_open + 0.0003 * arch
                            dv_edge_closed = dv_meet_pt + 0.00045 * arch

                        dv0 = dv_anchor_open * (1.0 - tv) + dv_edge_open * tv
                        dv1 = dv_anchor_closed * (1.0 - tv) + dv_edge_closed * tv

                        # Map (du_pt, dv) onto convex cornea shell at w=1, and tucked cleanly BEHIND socket hood at w=0!
                        def _on_shell(du_v, dv_v, tuck_back):
                            # Approximate ray from C_eye through socket plane point
                            raw = P_sock + du_v * U_lat + dv_v * U_up + 0.0020 * N_sock
                            d_dir = _normalize(raw - C_eye)
                            # Extra +0.42mm bow along N_sock on mid-curtain so linear morph chord at w=0.5 clears cornea!
                            r_use = r_curt - tuck_back
                            return C_eye + d_dir * r_use, d_dir

                        # At w=0, tuck cleanly behind the orbital hood margin scaled to r_cornea
                        # (cat r=10.6mm -> 0.95mm; small bird r=4.08mm -> 0.60mm -> kisses eyeball for CC=1 AND stays 100% invisible when open!)
                        tuck_open = min(0.00095, 0.00040 + float(es["r_cornea"]) * 0.050)
                        pt0, n0_v = _on_shell(du_pt, dv0, tuck_back=tuck_open)
                        # At w=1, tuck leading edge slightly behind closed dark waterline slit (r_cornea + 0.42mm vs rim +0.68mm)
                        # while mid-curtain bows smoothly (+0.32mm) so w=0.5 clears cornea AND closed lash slit stays crisp!
                        bow = min(0.00032, float(es["r_cornea"]) * 0.065) * math.sin(tv * math.pi) * arch
                        pt1, n1_v = _on_shell(du_pt, dv1, tuck_back=-bow)

                        # Smooth blend of outward normal (matches surrounding brow/cheek lighting seamlessly!)
                        n_sm = _normalize(0.42 * n1_v + 0.58 * N_sock)
                        p0_list.append(pt0)
                        p1_list.append(pt1)
                        n_list.append(n_sm)
                        # Uniform brow UV scaled cleanly to body texel density (~3.4 px/mm -> 0 verify-tex P1!)
                        uv_list.append([
                            float(np.clip(uv_c[0] + tu * 0.0045, 0.01, 0.99)),
                            float(np.clip(uv_c[1] + (tv - 0.5) * (0.0014 if is_upper else -0.0010), 0.01, 0.99)),
                        ])

                stride = n_u + 1
                for iv in range(n_v):
                    for iu in range(n_u):
                        a = iv * stride + iu
                        b = a + stride
                        if is_upper:
                            idx_list.extend([a, b, a + 1, a + 1, b, b + 1])
                        else:
                            idx_list.extend([a, a + 1, b, a + 1, b + 1, b])

                p0_a = np.array(p0_list, dtype=np.float32)
                p1_a = np.array(p1_list, dtype=np.float32)
                n_a = np.array(n_list, dtype=np.float32)
                uv_a = np.array(uv_list, dtype=np.float32)
                idx_a = np.array(idx_list, dtype=np.uint32)
                # Ensure strictly outward geometric winding at closed pose (where eyelid is visible!)
                t_tri = idx_a.reshape(-1, 3)
                fn = np.cross(p1_a[t_tri[:, 1]] - p1_a[t_tri[:, 0]], p1_a[t_tri[:, 2]] - p1_a[t_tri[:, 0]])
                an = n_a[t_tri[:, 0]] + n_a[t_tri[:, 1]] + n_a[t_tri[:, 2]]
                if float(np.sum(np.sum(fn * an, axis=1))) < 0.0:
                    idx_a = t_tri[:, [0, 2, 1]].reshape(-1).astype(np.uint32)

                # Verify cornea clearance across w in [0.5, 0.75, 1.0]
                for w_chk in (0.50, 0.75, 1.0):
                    pm = p0_a.astype(np.float64) * (1.0 - w_chk) + p1_a.astype(np.float64) * w_chk
                    dm = np.linalg.norm(pm - C_eye[None, :], axis=1)
                    min_clear_mm = min(min_clear_mm, float(np.min(dm - float(es["r_cornea"]))) * 1000.0)

                # Compute tangents from closed pose (when UV is stretched naturally!)
                import living_project as lp
                tan_a = lp.compute_mikkt_like_tangents(p1_a, n_a, uv_a, idx_a.reshape(-1, 3))

                jv = np.zeros((len(p0_a), 4), dtype=np.uint16); jv[:, 0] = head_j
                wv = np.zeros((len(p0_a), 4), dtype=np.float32); wv[:, 0] = 1.0
                c_ps.append(p0_a); c_ns.append(n_a); c_us.append(uv_a); c_ts.append(tan_a)
                c_ms.append((p1_a - p0_a).astype(np.float32))
                c_js.append(jv); c_ws.append(wv); c_ixs.append(idx_a + v_off)
                v_off += len(p0_a)

        c_pos = np.vstack(c_ps).astype(np.float32)
        c_uv = np.vstack(c_us).astype(np.float32)
        c_g = np.zeros((len(c_pos), 4), dtype=np.uint8)
        c_g[:, 0] = 128; c_g[:, 1] = 255; c_g[:, 2] = 185; c_g[:, 3] = 25
        curtain_geom = {
            "pos": c_pos,
            "nrm": np.vstack(c_ns).astype(np.float32),
            "uv": c_uv,
            "tan": np.vstack(c_ts).astype(np.float32),
            "idx": np.concatenate(c_ixs).astype(np.uint32),
            "joints": np.vstack(c_js).astype(np.uint16),
            "weights": np.vstack(c_ws).astype(np.float32),
            "fur_uv": (c_uv * 22.0).astype(np.float32),
            "groom_u8": c_g,
            "morph_blink": np.vstack(c_ms).astype(np.float32),
        }

    stats = {
        "body_active_verts": int(np.sum(np.linalg.norm(delta_body, axis=1) > 1e-6)),
        "body_max_disp_mm": round(float(np.max(np.linalg.norm(delta_body, axis=1))) * 1000.0, 3),
        "min_cornea_clearance_mm": round(min_clear_mm if min_clear_mm < 900 else 0.0, 3),
    }
    print("[living_engine] Built hybrid brow-roll + tucked-curtain morph blink:", stats)
    return delta_body.astype(np.float32), (delta_rim.astype(np.float32) if delta_rim is not None else None), curtain_geom, stats


def stamp_follicle_ao(
    albedo_path: Path,
    root_uvs: np.ndarray,
    radius_px: float = 3.2,
    darkness: float = 0.24,
) -> None:
    """Stamp subtle organic dark hair-follicle micro-AO pits right at whisker/vibrissae root UVs."""
    im = np.asarray(Image.open(albedo_path).convert("RGB"), dtype=np.float32)
    H, W = im.shape[:2]
    rad = int(math.ceil(radius_px * 2.4))
    yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1].astype(np.float32)
    kern = np.exp(-((xx ** 2 + yy ** 2) / (2.0 * (radius_px ** 2))))
    for uv in root_uvs:
        cx = int(round(float(uv[0]) * (W - 1)))
        cy = int(round(float(uv[1]) * (H - 1)))
        x0, x1 = max(0, cx - rad), min(W, cx + rad + 1)
        y0, y1 = max(0, cy - rad), min(H, cy + rad + 1)
        kx0, ky0 = x0 - (cx - rad), y0 - (cy - rad)
        k_sub = kern[ky0 : ky0 + (y1 - y0), kx0 : kx0 + (x1 - x0)]
        im[y0:y1, x0:x1] *= (1.0 - darkness * k_sub[:, :, None])
    Image.fromarray(np.clip(im + 0.5, 0, 255).astype(np.uint8), "RGB").save(albedo_path)
    print(f"[living_engine] Stamped {len(root_uvs)} follicle micro-AO pits into {albedo_path.name}")


def generate_parametric_iris_512(
    out_path: Path,
    pupil_shape: str = "round",
    iris_inner_rgb: tuple[float, float, float] = (0.28, 0.17, 0.08),
    iris_outer_rgb: tuple[float, float, float] = (0.10, 0.06, 0.03),
    limbus_rgb: tuple[float, float, float] = (0.04, 0.03, 0.025),
    pupil_radius: float = 0.34,
    res: int = 512,
) -> Path:
    """
    Generate a 512x512 fibrous iris texture supporting ANY vertebrate pupil shape:
      - `vertical_slit` (cat, fox, gecko)
      - `round` (birds, dogs, humans, primates)
      - `horizontal_bar` (goats, sheep, horses, octopuses)
    """
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    u = (xx / (res - 1.0)) * 2.0 - 1.0
    v = (yy / (res - 1.0)) * 2.0 - 1.0
    r = np.sqrt(u * u + v * v)
    ang = np.arctan2(v, u)

    # Radial iris stroma fibers (visible iris occupies r <= 0.58 on _build_single_iris_eyeball; r > 0.65 is hidden posterior sclera!)
    fibers = (
        0.50 * np.sin(ang * 44.0 + r * 5.0)
        + 0.30 * np.sin(ang * 89.0 - r * 9.0 + 1.4)
        + 0.20 * np.cos(ang * 143.0 + r * 14.0 + 2.7)
    )
    fibers = 0.5 + 0.5 * fibers
    r_limbus = 0.58
    t_r = np.clip((r - pupil_radius) / max(r_limbus - pupil_radius, 0.08), 0.0, 1.0)

    c_in = np.array(iris_inner_rgb, dtype=np.float32)
    c_out = np.array(iris_outer_rgb, dtype=np.float32)
    c_lim = np.array(limbus_rgb, dtype=np.float32)
    c_sclera = np.array([0.56, 0.52, 0.47], dtype=np.float32)

    rgb = c_in[None, None, :] * (1.0 - t_r[:, :, None]) + c_out[None, None, :] * t_r[:, :, None]
    rgb *= (0.82 + 0.36 * fibers)[:, :, None]
    # Dark limbal ring around r=0.54..0.63, transitioning to warm posterior sclera hidden inside socket (r > 0.65)
    w_lim = (_smoothstep(0.50, 0.58, r) * (1.0 - _smoothstep(0.62, 0.70, r)))[:, :, None]
    rgb = rgb * (1.0 - w_lim) + c_lim[None, None, :] * w_lim
    w_scl = _smoothstep(0.62, 0.72, r)[:, :, None]
    rgb = rgb * (1.0 - w_scl) + c_sclera[None, None, :] * w_scl

    # Pupil mask
    if pupil_shape == "vertical_slit":
        p_d = np.sqrt((u / (pupil_radius * 0.42)) ** 2 + (v / (pupil_radius * 1.45)) ** 2)
    elif pupil_shape == "horizontal_bar":
        p_d = np.sqrt((u / (pupil_radius * 1.45)) ** 2 + (v / (pupil_radius * 0.48)) ** 2)
    else:
        p_d = r / max(pupil_radius, 0.05)

    w_pupil = _smoothstep(1.04, 0.90, p_d)[:, :, None]
    rgb = rgb * (1.0 - w_pupil) + np.array([0.008, 0.008, 0.010], dtype=np.float32)[None, None, :] * w_pupil

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(out_path)
    return out_path
