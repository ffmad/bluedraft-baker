#!/usr/bin/env python3
"""
Reusable Nano Banana 3 Botanical Sprite Atlas Processor (Herbs, Flowers, Vines, Shrubs & Trees).

Takes an orthographic chroma-magenta (#FF00FF) NB3 botanical specimen grid, performs
color-accurate green/white/brown-preserving alpha segmentation + magenta edge despill +
SciPy exact Euclidean Distance Transform (Voronoi) RGB edge dilation, extracts botanical
vein tangent-space OpenGL normal maps, waxy-to-matte ORM, and chlorophyll thickness maps,
and measures exact per-sprite UV rectangles & stem attachment anchor points in atlas.json.

Usage:
  python3 build_flora_atlas.py --in raw.jpg --rows 2 --cols 3 --out-dir baker/plates/flora/pothos \
      [--row-modes stem,stem] [--size 1024] [--rough-min 0.44] [--rough-max 0.70]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import binary_erosion, binary_fill_holes, distance_transform_edt, gaussian_filter, label


def segment_chroma_magenta(rgb_u8: np.ndarray):
    """Segment botanical subjects (green leaves, brown stems, cream/white petals) cleanly off magenta chroma."""
    rgb = rgb_u8.astype(np.float32) / 255.0
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    # Sample border pixels to find exact generated chroma key color
    border = np.concatenate([rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], axis=0)
    # Filter border pixels that look magenta-ish (min(R,B) - G > 0.25)
    m_border = np.minimum(border[:, 0], border[:, 2]) - border[:, 1]
    key = np.median(border[m_border > 0.25], axis=0) if np.any(m_border > 0.25) else np.array([1.0, 0.0, 1.0], dtype=np.float32)

    # Magenta excess: near +1.0 on magenta background, <= 0.0 on green leaves, brown twigs, AND white/cream flowers!
    mag_excess = np.minimum(r, b) - g
    key_dist = np.linalg.norm(rgb - key[None, None, :], axis=2)

    # Combine magenta excess and distance to key for sharp edge transition
    # Background pixels have high mag_excess (> 0.14) and small key_dist (< 0.65)
    bg_score = np.clip((mag_excess - 0.04) / 0.18, 0.0, 1.0) * np.clip((0.76 - key_dist) / 0.35, 0.0, 1.0)
    alpha = 1.0 - bg_score
    alpha = np.clip((alpha - 0.26) / 0.56, 0.0, 1.0)

    # Remove tiny stray dust speckles (< 60 px) while keeping fine stems/leaves intact
    solid = alpha > 0.45
    labeled, n = label(solid)
    if n > 0:
        counts = np.bincount(labeled.ravel())
        keep = counts >= 60
        keep[0] = False
        solid_clean = keep[labeled]
        alpha = np.where(solid_clean | (alpha > 0.5), alpha, 0.0)
        # Tiny interior pinholes inside petals/leaves
        filled = binary_fill_holes(alpha > 0.45)
        alpha = np.where(filled & (alpha < 0.45) & (mag_excess < 0.20), 1.0, alpha)

    # Magenta despill on foreground & boundary pixels
    despilled = rgb.copy()
    spill = np.maximum(0.0, np.minimum(r, b) - np.maximum(g, 0.02))
    edge_band = (alpha > 0.02) & (alpha < 0.99)
    spill_mask = np.where(edge_band, spill, np.maximum(0.0, spill - 0.03) * 0.90)
    despilled[:, :, 0] = np.clip(r - spill_mask * 1.0, 0.0, 1.0)
    despilled[:, :, 2] = np.clip(b - spill_mask * 1.0, 0.0, 1.0)

    # Exact Voronoi RGB edge dilation from core interior opaque pixels (eroded by 2px to strip all JPEG chroma bleed!)
    core = alpha > 0.80
    core_eroded = binary_erosion(core, iterations=2)
    seed_mask = core_eroded if np.any(core_eroded) else core
    _, nearest_idx = distance_transform_edt(~seed_mask, return_indices=True)
    dilated = despilled[nearest_idx[0], nearest_idx[1]]

    # Use clean despilled RGB inside solid core, Voronoi-dilated RGB across edges & transparent gutter
    out_rgb = np.where(seed_mask[:, :, None], despilled, dilated)
    return out_rgb, alpha, key


def build_vein_normal_and_maps(rgb: np.ndarray, alpha: np.ndarray, rough_min=0.44, rough_max=0.70):
    """Synthesize tangent-space OpenGL (+Y) botanical vein normal map, calibrated ORM, and SSS thickness."""
    # Relative luminance for high-frequency vein/petal micro-relief
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]

    # High-pass botanical vein extraction (captures midribs, lateral veins, petal folds without macro shading)
    blur_wide = gaussian_filter(lum, sigma=7.0)
    blur_fine = gaussian_filter(lum, sigma=0.9)
    height = (blur_fine - blur_wide) * 1.85 + lum * 0.25

    # Fade height smoothly to flat outside the leaf alpha mask so edges never pick up alpha-step spikes
    mask_soft = gaussian_filter((alpha > 0.5).astype(np.float32), sigma=1.5)
    height = height * mask_soft

    # Tangent-space derivatives (OpenGL +Y up: gy inverted because image y grows downward)
    gx = np.gradient(height, axis=1) * 5.2
    gy = -np.gradient(height, axis=0) * 5.2
    nz = np.ones_like(gx)
    norm_len = np.sqrt(gx * gx + gy * gy + nz * nz)
    nx = (-gx / norm_len) * 0.5 + 0.5
    ny = (-gy / norm_len) * 0.5 + 0.5
    nz = (nz / norm_len) * 0.5 + 0.5
    normal_rgb = np.stack([nx, ny, nz], axis=2)

    # ORM: R = micro-AO (darkened slightly in deep veins/folds), G = waxy-matte roughness, B = 0.0 (dielectric!)
    ao = np.clip(0.86 + (blur_fine - blur_wide) * 1.15, 0.55, 1.0)
    # Brighter / greener waxy blades slightly smoother; darker stems / petal edges slightly matter
    greenness = np.clip(rgb[:, :, 1] - 0.5 * (rgb[:, :, 0] + rgb[:, :, 2]), 0.0, 0.6)
    rough = np.clip(rough_max - greenness * (rough_max - rough_min) * 2.2 - (blur_fine - blur_wide) * 0.25, rough_min, rough_max)
    metal = np.zeros_like(ao)
    orm_rgb = np.stack([ao, rough, metal], axis=2)

    # Thickness / chlorophyll translucency (high on thin blades/petals, low on dark stems & thick midribs)
    thickness = np.clip(0.55 + lum * 0.45 - np.abs(blur_fine - blur_wide) * 1.4, 0.18, 0.95) * (alpha > 0.25)
    return normal_rgb, orm_rgb, thickness


def segment_specimens(alpha: np.ndarray, rows: int, cols: int):
    """
    Segment botanical specimens by connected components instead of rigid grid lines.
    Prevents tall leaves/stems that cross h/rows from being sliced into adjacent cells!
    Returns (spec_map [H,W] with 1..N specimen IDs, ordered_ids list of (row, col, cid)).
    """
    h, w = alpha.shape
    solid = alpha > 0.45
    labeled, n = label(solid)
    if n == 0:
        return np.zeros((h, w), dtype=np.int32), []

    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    expected = rows * cols
    min_major = max(500, int(0.0008 * h * w))

    # Pick up to `expected` largest components exceeding min_major
    cand = [int(cid) for cid in np.argsort(counts)[::-1] if counts[cid] >= min_major]
    major_ids = cand[:expected]
    if not major_ids:
        return np.zeros((h, w), dtype=np.int32), []

    major_mask = np.isin(labeled, major_ids)
    spec_map = np.where(major_mask, labeled, 0).astype(np.int32)

    # Merge nearby satellite bits (e.g., detached hydrangea outer petals / fine stipules) within <= 20px of a major specimen
    minor_ids = [int(cid) for cid in range(1, n + 1) if cid not in major_ids and counts[cid] >= 40]
    if minor_ids:
        dist, nearest_idx = distance_transform_edt(~major_mask, return_indices=True)
        max_merge_px = max(14.0, 0.018 * min(h, w))
        for cid in minor_ids:
            m = labeled == cid
            ys, xs = np.where(m)
            min_d = float(dist[ys, xs].min())
            if min_d <= max_merge_px:
                best_k = int(np.argmin(dist[ys, xs]))
                ny, nx = int(nearest_idx[0, ys[best_k], xs[best_k]]), int(nearest_idx[1, ys[best_k], xs[best_k]])
                target_cid = int(spec_map[ny, nx])
                spec_map[m] = target_cid

    # Compute centroid of each specimen and group cleanly into `rows` horizontal bands, sorted left->right
    comps = []
    for cid in major_ids:
        ys, xs = np.where(spec_map == cid)
        if len(xs) < 80:
            continue
        comps.append((cid, float(ys.mean()), float(xs.mean())))

    comps.sort(key=lambda item: item[1])  # top to bottom by centroid Y
    ordered = []
    idx = 0
    for r in range(rows):
        remaining = len(comps) - idx
        remaining_rows = rows - r
        take = min(cols, max(1, int(round(remaining / remaining_rows)))) if remaining > 0 else 0
        band = sorted(comps[idx : idx + take], key=lambda item: item[2])  # left to right by centroid X
        idx += take
        for c, (cid, _, _) in enumerate(band):
            ordered.append((r, c, cid))
    return spec_map, ordered


def maybe_repack_overlapping_specimens(
    rgb_dilated: np.ndarray,
    alpha: np.ndarray,
    spec_map: np.ndarray,
    ordered: list[tuple[int, int, int]],
    rows: int,
    cols: int,
):
    """
    If any specimen's padded AABB touches another specimen's pixels, isolate every specimen cleanly
    and repack onto a guaranteed non-overlapping rows x cols padded canvas, then re-run Voronoi RGB dilation.
    """
    h, w = alpha.shape
    pad = 4
    needs_repack = False
    for _, _, cid in ordered:
        ys, xs = np.where(spec_map == cid)
        by0, by1 = max(0, int(ys.min()) - pad), min(h - 1, int(ys.max()) + pad)
        bx0, bx1 = max(0, int(xs.min()) - pad), min(w - 1, int(xs.max()) + pad)
        patch = spec_map[by0 : by1 + 1, bx0 : bx1 + 1]
        if np.any((patch != 0) & (patch != cid)):
            needs_repack = True
            break

    if not needs_repack:
        # Still zero out stray unmerged dust pixels in alpha
        alpha_clean = np.where(spec_map > 0, alpha, 0.0)
        return rgb_dilated, alpha_clean, spec_map, False

    cell_h = h // rows
    cell_w = w // cols
    margin = max(10, int(0.014 * min(h, w)))
    new_rgb = np.zeros_like(rgb_dilated)
    new_alpha = np.zeros_like(alpha)
    new_spec = np.zeros_like(spec_map)

    for r, c, cid in ordered:
        ys, xs = np.where(spec_map == cid)
        by0, by1 = max(0, int(ys.min()) - 2), min(h - 1, int(ys.max()) + 2)
        bx0, bx1 = max(0, int(xs.min()) - 2), min(w - 1, int(xs.max()) + 2)
        mask_crop = (spec_map[by0 : by1 + 1, bx0 : bx1 + 1] == cid)
        # Keep 2px soft alpha feather strictly around this specimen only
        dist_self = distance_transform_edt(~mask_crop)
        a_crop = np.where(dist_self <= 2.5, alpha[by0 : by1 + 1, bx0 : bx1 + 1], 0.0)
        rgb_crop = rgb_dilated[by0 : by1 + 1, bx0 : bx1 + 1]

        ch, cw = a_crop.shape
        avail_h = cell_h - 2 * margin
        avail_w = cell_w - 2 * margin
        scale = min(1.0, avail_w / max(cw, 1), avail_h / max(ch, 1))
        tw = max(1, int(round(cw * scale)))
        th = max(1, int(round(ch * scale)))

        if scale < 0.999:
            rgba_c = np.concatenate([
                np.clip(rgb_crop * 255.0 + 0.5, 0, 255).astype(np.uint8),
                np.clip(a_crop * 255.0 + 0.5, 0, 255).astype(np.uint8)[:, :, None],
            ], axis=2)
            im_c = Image.fromarray(rgba_c, "RGBA").resize((tw, th), Image.Resampling.LANCZOS)
            arr_c = np.asarray(im_c, dtype=np.float32) / 255.0
            rgb_r = arr_c[:, :, :3]
            a_r = arr_c[:, :, 3]
        else:
            rgb_r = rgb_crop
            a_r = a_crop

        y0 = r * cell_h + (cell_h - th) // 2
        x0 = c * cell_w + (cell_w - tw) // 2
        new_rgb[y0 : y0 + th, x0 : x0 + tw] = rgb_r
        new_alpha[y0 : y0 + th, x0 : x0 + tw] = a_r
        new_spec[y0 : y0 + th, x0 : x0 + tw] = np.where(a_r > 0.45, cid, 0)

    # Re-run exact Voronoi RGB dilation on the repacked atlas so mipmap gutters stay 100% halo-free!
    core = new_alpha > 0.72
    core_eroded = binary_erosion(core, iterations=1)
    seed_mask = core_eroded if np.any(core_eroded) else core
    _, nearest_idx = distance_transform_edt(~seed_mask, return_indices=True)
    new_rgb = np.where(seed_mask[:, :, None], new_rgb, new_rgb[nearest_idx[0], nearest_idx[1]])
    return new_rgb, new_alpha, new_spec, True


def measure_sprites(alpha: np.ndarray, spec_map: np.ndarray, ordered: list[tuple[int, int, int]], row_modes: list[str]):
    """Detect exact non-overlapping UV bounding box and stem/center anchor for every connected specimen."""
    h, w = alpha.shape
    sprites = []
    pad = 4
    for r, c, cid in ordered:
        mode = row_modes[min(r, len(row_modes) - 1)]
        ys, xs = np.where(spec_map == cid)
        if len(xs) < 80:
            continue
        bx0 = max(0, int(xs.min()) - pad)
        bx1 = min(w - 1, int(xs.max()) + pad)
        by0 = max(0, int(ys.min()) - pad)
        by1 = min(h - 1, int(ys.max()) + pad)

        bw = max(bx1 - bx0 + 1, 1)
        bh = max(by1 - by0 + 1, 1)

        if mode == "radial":
            ax = (bx0 + bx1) * 0.5
            ay = (by0 + by1) * 0.5
        else:
            # Upright leaf / sprig / twig: anchor strictly at THIS specimen's bottom stem centroid (bottom 8% strip)
            strip_y0 = max(by0, by1 - max(int(bh * 0.08), 5))
            strip = spec_map[strip_y0 : by1 + 1, bx0 : bx1 + 1] == cid
            _, sxs = np.where(strip)
            ax = bx0 + float(np.median(sxs)) if len(sxs) > 0 else (bx0 + bx1) * 0.5
            ay = float(by1 - 2)

        sprites.append({
            "id": f"r{r}_c{c}",
            "row": r,
            "col": c,
            "mode": mode,
            # glTF UV origin is top-left (0, 0) -> bottom-right (1, 1)
            "uv_rect": [round(bx0 / w, 5), round(by0 / h, 5), round((bx1 + 1) / w, 5), round((by1 + 1) / h, 5)],
            "anchor_uv": [round((ax + 0.5) / w, 5), round((ay + 0.5) / h, 5)],
            "anchor_norm": [round((ax - bx0) / bw, 4), round((by1 - ay) / bh, 4)],  # x in [0,1], y up from bottom
            "aspect": round(bw / bh, 4),
            "px_size": [int(bw), int(bh)],
        })
    return sprites


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_img", required=True)
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--row-modes", default="stem,stem", help="Comma-separated per-row anchor mode: stem|radial")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--rough-min", type=float, default=0.44)
    ap.add_argument("--rough-max", type=float, default=0.70)
    ap.add_argument("--brightness", type=float, default=1.0)
    ap.add_argument("--saturation", type=float, default=1.0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    row_modes = [m.strip() for m in args.row_modes.split(",") if m.strip()]

    raw_im = Image.open(args.in_img).convert("RGB")
    if raw_im.size != (args.size, args.size):
        raw_im = raw_im.resize((args.size, args.size), Image.Resampling.LANCZOS)
    raw_u8 = np.asarray(raw_im, dtype=np.uint8)

    rgb_dilated, alpha, key = segment_chroma_magenta(raw_u8)
    spec_map, ordered = segment_specimens(alpha, args.rows, args.cols)
    rgb_dilated, alpha, spec_map, repacked = maybe_repack_overlapping_specimens(
        rgb_dilated, alpha, spec_map, ordered, args.rows, args.cols
    )
    if abs(args.saturation - 1.0) > 1e-3 or abs(args.brightness - 1.0) > 1e-3:
        lum = 0.2126 * rgb_dilated[:, :, 0:1] + 0.7152 * rgb_dilated[:, :, 1:2] + 0.0722 * rgb_dilated[:, :, 2:3]
        rgb_dilated = np.clip((lum + (rgb_dilated - lum) * args.saturation) * args.brightness, 0.0, 1.0)
    nrm, orm, thick = build_vein_normal_and_maps(rgb_dilated, alpha, args.rough_min, args.rough_max)
    sprites = measure_sprites(alpha, spec_map, ordered, row_modes)

    # Save RGBA albedo_alpha (Voronoi-dilated RGB + clean alpha!)
    rgba_u8 = np.concatenate([
        np.clip(rgb_dilated * 255.0 + 0.5, 0, 255).astype(np.uint8),
        np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)[:, :, None],
    ], axis=2)
    alb_im = Image.fromarray(rgba_u8, "RGBA")
    nrm_im = Image.fromarray(np.clip(nrm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB")
    orm_im = Image.fromarray(np.clip(orm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB")
    thk_im = Image.fromarray(np.clip(thick * 255.0 + 0.5, 0, 255).astype(np.uint8), "L")

    alb_im.save(out_dir / "albedo_alpha.webp", "WEBP", quality=92, method=4)
    alb_im.save(out_dir / "albedo_alpha.png", "PNG", compress_level=6)
    nrm_im.save(out_dir / "normal.webp", "WEBP", quality=96, method=4)
    nrm_im.save(out_dir / "normal.png", "PNG", compress_level=6)
    orm_im.save(out_dir / "orm.webp", "WEBP", quality=96, method=4)
    orm_im.save(out_dir / "orm.png", "PNG", compress_level=6)
    thk_im.save(out_dir / "thickness.webp", "WEBP", quality=90, method=4)
    raw_im.save(out_dir / "source_chroma.png", "PNG")

    meta = {
        "species": out_dir.name,
        "size": args.size,
        "rows": args.rows,
        "cols": args.cols,
        "detected_chroma_key": [round(float(x), 4) for x in key],
        "opaque_coverage": round(float(np.mean(alpha > 0.45)), 4),
        "sprites": sprites,
    }
    (out_dir / "atlas.json").write_text(json.dumps(meta, indent=2) + "\n")

    # Build 2x2 visual QA sheet (512px per tile = 1024x1024)
    T = 512
    sheet = Image.new("RGB", (T * 2, T * 2), (14, 24, 38))
    sheet.paste(raw_im.resize((T, T), Image.Resampling.LANCZOS), (0, 0))

    # Composite cutout on dark blueprint navy (checks white/magenta halo!)
    dark_bg = Image.new("RGBA", (args.size, args.size), (11, 34, 61, 255))
    dark_comp = Image.alpha_composite(dark_bg, alb_im).convert("RGB")
    # Draw sprite bounding boxes + anchor dots on dark composite
    dd = ImageDraw.Draw(dark_comp)
    for sp in sprites:
        u0, v0, u1, v1 = sp["uv_rect"]
        au, av = sp["anchor_uv"]
        dd.rectangle([u0 * args.size, v0 * args.size, u1 * args.size, v1 * args.size], outline=(96, 200, 255), width=2)
        dd.ellipse([au * args.size - 6, av * args.size - 6, au * args.size + 6, av * args.size + 6], fill=(255, 210, 60))
    sheet.paste(dark_comp.resize((T, T), Image.Resampling.LANCZOS), (T, 0))

    # Composite cutout on bright warm plaster (checks dark halo & white petal visibility!)
    light_bg = Image.new("RGBA", (args.size, args.size), (242, 236, 224, 255))
    light_comp = Image.alpha_composite(light_bg, alb_im).convert("RGB")
    sheet.paste(light_comp.resize((T, T), Image.Resampling.LANCZOS), (0, T))

    # Vein normal map
    sheet.paste(nrm_im.resize((T, T), Image.Resampling.LANCZOS), (T, T))
    sheet.save(out_dir / "audit_sheet.png")
    print(f"Processed {out_dir.name}: sprites={len(sprites)}, repacked={repacked}, coverage={meta['opaque_coverage']:.1%}, key={meta['detected_chroma_key']}")


if __name__ == "__main__":
    main()
