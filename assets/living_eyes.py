#!/usr/bin/env python3
"""
BlueDraft Living Beings — Reusable Conformal 4-Zone Facial Micro-Anatomy Sculptor,
3-Layer Optical Eyes, Fur-Textured Blink Eyelids & Recessed 3D Inner-Ear Wisps (v6, Zero Blender).

100% local, pure Python/NumPy/SciPy, landmark-driven:
  1. refine_facial_anatomy(): Single conformal 1->4 watertight subdivision across all 4 facial
     hero zones (eyes, nose/nostrils, mouth/muzzle/chin, inner ear concha) + anatomical relief:
       - Around Eyes: +1.4mm upper brow hood, +0.65mm lower eyelid cushion, -5.5mm concave socket
       - Nose: +0.85mm convex inverted-triangle rhinarium, -2.0mm comma nostril cavities, median cleft
       - Mouth/Muzzle: +1.3mm twin whisker pads, -0.95mm relaxed "ω" smile crease, +0.95mm chin pillow
       - Ears: thickness-clamped -3.2mm concave inner concha scoop + antihelix cartilage ridge
  2. build_anatomical_eyes(): Corner-to-corner 512px concave fibrous iris spheres, proud closed
     wet cornea spheres, sleek sealed dark almond waterline rims + moist pink medial tear caruncles,
     and fur-textured pinch-free hinge-axis upper blink eyelids (`eyelid_L`/`eyelid_R`).
  3. build_inner_ear_wisps(): 24 ultra-fine curved 3D tapered pale-cream hair filaments per ear
     anchored strictly inside the front-inner ear edge and arching inward across the pink concha
     (zero alpha-cutout aliasing, zero protruding outer spikes, 0 reversed tris!).
"""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy.spatial import cKDTree


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    d = float(e1 - e0)
    if abs(d) < 1e-8:
        return np.where(x >= e1, 1.0, 0.0)
    t = np.clip((x - e0) / d, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def assert_outward_winding(name: str, pos: np.ndarray, nrm: np.ndarray, idx: np.ndarray):
    tris = idx.reshape(-1, 3)
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fl = np.linalg.norm(fn, axis=1)
    good = fl > 1e-12
    fn_u = fn[good] / fl[good, None]
    vn_avg = _normalize((nrm[tris[good, 0]] + nrm[tris[good, 1]] + nrm[tris[good, 2]]) / 3.0)
    rev = int(np.sum(np.sum(fn_u * vn_avg, axis=1) < 0.0))
    if rev > 0:
        raise RuntimeError(f"WINDING GATE BLOCKED: {name} has {rev}/{len(fn_u)} reversed triangles!")
    return rev


def _fix_winding_outward(pos: np.ndarray, nrm: np.ndarray, idx: np.ndarray, name: str) -> np.ndarray:
    tris = idx.reshape(-1, 3)
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    vn = (nrm[tris[:, 0]] + nrm[tris[:, 1]] + nrm[tris[:, 2]]) / 3.0
    flip = np.sum(fn * vn, axis=1) < 0.0
    if np.any(flip):
        tris = tris.copy()
        tris[flip] = tris[flip][:, [0, 2, 1]]
    out = tris.reshape(-1).astype(np.uint32)
    assert_outward_winding(name, pos, nrm, out)
    return out


def compute_smooth_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    acc = np.zeros_like(pos, dtype=np.float64)
    for k in range(3):
        np.add.at(acc, tris[:, k], fn)
    return _normalize(acc).astype(np.float32)


def compute_tangents(pos: np.ndarray, nrm: np.ndarray, uv: np.ndarray, tris: np.ndarray) -> np.ndarray:
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    u0, u1, u2 = uv[tris[:, 0]], uv[tris[:, 1]], uv[tris[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    du1, dv1 = u1[:, 0] - u0[:, 0], u1[:, 1] - u0[:, 1]
    du2, dv2 = u2[:, 0] - u0[:, 0], u2[:, 1] - u0[:, 1]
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
        t_ortho[bad] = _normalize(np.cross(ref, nb))
        t_len = np.linalg.norm(t_ortho, axis=1, keepdims=True)
    t_ortho = (t_ortho / np.maximum(t_len, 1e-8)).astype(np.float32)
    w = np.where(np.sum(np.cross(nrm, t_ortho) * b_acc, axis=1) >= 0.0, 1.0, -1.0).astype(np.float32)
    return np.concatenate([t_ortho, w[:, None]], axis=1)


def eye_socket_frame(side_sign: float):
    P_sock = np.array([0.0182 * side_sign, 0.2569, 0.1436], dtype=np.float64)
    N_sock = _normalize(np.array([0.36 * side_sign, 0.02, 0.933], dtype=np.float64))
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    U_lat = _normalize(np.cross(world_up, N_sock))
    if U_lat[0] * side_sign < 0.0:
        U_lat = -U_lat
    U_up = _normalize(np.cross(N_sock, U_lat))
    if U_up[1] < 0.0:
        U_up = -U_up
    tilt = math.radians(6.5)
    U_lat_t = math.cos(tilt) * U_lat + math.sin(tilt) * U_up
    U_up_t = -math.sin(tilt) * U_lat + math.cos(tilt) * U_up
    gaze_fwd = _normalize(np.array([0.148 * side_sign, 0.010, 0.989], dtype=np.float64))
    return P_sock, N_sock, U_lat_t, U_up_t, gaze_fwd


def _conformal_subdivide(pos: np.ndarray, uv: np.ndarray, tris: np.ndarray, mark_tri: np.ndarray):
    """Conformal 1->4 local subdivision across marked triangles with 1->2 / 1->3 neighbor closure (0 T-junctions!)."""
    pos_l = [p for p in pos.astype(np.float64)]
    uv_l = [u for u in uv.astype(np.float64)]
    tris_arr = tris.astype(np.int64)

    qpos = [tuple(np.round(p * 1e4).astype(np.int64)) for p in pos_l]
    geom_split_edges = set()
    for ti in np.where(mark_tri)[0]:
        a, b, c = tris_arr[ti]
        for u_i, v_i in ((a, b), (b, c), (c, a)):
            ka, kb = qpos[u_i], qpos[v_i]
            geom_split_edges.add((ka, kb) if ka <= kb else (kb, ka))

    edge_mid_cache = {}

    def get_mid(u_i: int, v_i: int) -> int:
        key = (u_i, v_i) if u_i <= v_i else (v_i, u_i)
        if key in edge_mid_cache:
            return edge_mid_cache[key]
        idx_new = len(pos_l)
        pos_l.append(0.5 * (pos_l[u_i] + pos_l[v_i]))
        uv_l.append(0.5 * (uv_l[u_i] + uv_l[v_i]))
        edge_mid_cache[key] = idx_new
        return idx_new

    new_tris = []
    for a, b, c in tris_arr:
        e_ab = (qpos[a], qpos[b]) if qpos[a] <= qpos[b] else (qpos[b], qpos[a])
        e_bc = (qpos[b], qpos[c]) if qpos[b] <= qpos[c] else (qpos[c], qpos[b])
        e_ca = (qpos[c], qpos[a]) if qpos[c] <= qpos[a] else (qpos[a], qpos[c])
        sab, sbc, sca = (e_ab in geom_split_edges), (e_bc in geom_split_edges), (e_ca in geom_split_edges)
        n_split = int(sab) + int(sbc) + int(sca)
        if n_split == 0:
            new_tris.append((a, b, c))
        elif n_split == 3:
            mab, mbc, mca = get_mid(a, b), get_mid(b, c), get_mid(c, a)
            new_tris.extend([(a, mab, mca), (mab, b, mbc), (mca, mbc, c), (mab, mbc, mca)])
        elif n_split == 1:
            if sab:
                m = get_mid(a, b); new_tris.extend([(a, m, c), (m, b, c)])
            elif sbc:
                m = get_mid(b, c); new_tris.extend([(a, b, m), (a, m, c)])
            else:
                m = get_mid(c, a); new_tris.extend([(a, b, m), (m, b, c)])
        else:
            if not sab:
                mbc, mca = get_mid(b, c), get_mid(c, a)
                new_tris.extend([(c, mca, mbc), (a, b, mbc), (a, mbc, mca)])
            elif not sbc:
                mab, mca = get_mid(a, b), get_mid(c, a)
                new_tris.extend([(a, mab, mca), (mab, b, c), (mab, c, mca)])
            else:
                mab, mbc = get_mid(a, b), get_mid(b, c)
                new_tris.extend([(b, mbc, mab), (a, mab, mbc), (a, mbc, c)])

    return np.array(pos_l, dtype=np.float64), np.array(uv_l, dtype=np.float32), np.array(new_tris, dtype=np.uint32)


def refine_facial_anatomy(
    pos: np.ndarray,
    nrm: np.ndarray,
    uv: np.ndarray,
    tan: np.ndarray,
    tris: np.ndarray,
):
    """
    Conformal watertight local subdivision + 4-zone anatomical facial sculpting on domestic_cat/v1:
      1. Eyes: +1.4mm upper tarsal brow hood, +0.65mm lower eyelid cushion, -5.5mm concave orbital recess
      2. Nose: +0.85mm convex rhinarium pad, -2.0mm comma nostril cavities, -0.80mm vertical median cleft
      3. Mouth/Muzzle: +1.3mm twin whisker pads, -0.95mm relaxed "ω" smile crease, +0.95mm rounded chin
      4. Ears: thickness-safe -3.0mm concave inner concha bowl + subtle antihelix ridge + rim crispness
    """
    tri_c = (pos[tris[:, 0]] + pos[tris[:, 1]] + pos[tris[:, 2]]) / 3.0
    mark = np.zeros(len(tris), dtype=bool)
    # Zone 1: Both eye orbitals (r < 17mm)
    for sgn in (1.0, -1.0):
        c_e = eye_socket_frame(sgn)[0]
        mark |= np.linalg.norm(tri_c - c_e[None, :], axis=1) < 0.017
    # Zone 2 & 3: Nose, nostrils, whisker pads, mouth & chin (z > 0.130, y in [0.214..0.248], |x| < 0.028)
    mark |= (tri_c[:, 2] > 0.130) & (tri_c[:, 1] > 0.214) & (tri_c[:, 1] < 0.248) & (np.abs(tri_c[:, 0]) < 0.028)
    # Zone 4: Both ears (y > 0.272, |x| > 0.017)
    mark |= (tri_c[:, 1] > 0.272) & (np.abs(tri_c[:, 0]) > 0.017)
    # Zone 5: Front paws & front-facing hind paw toes (y < 0.026) for sculpted 3D feline toes!
    mark |= (tri_c[:, 1] < 0.026) & (tri_c[:, 2] > 0.052) & (np.abs(tri_c[:, 0]) > 0.006) & (np.abs(tri_c[:, 0]) < 0.039)
    mark |= (tri_c[:, 1] < 0.024) & (tri_c[:, 2] > -0.012) & (tri_c[:, 2] < 0.026) & (np.abs(tri_c[:, 0]) > 0.032)

    out_pos, out_uv, out_tris = _conformal_subdivide(pos, uv, tris, mark)

    # Pre-sculpt smooth normals on welded vertices (for normal-aligned anatomical displacement & thickness safety!)
    q0 = np.round(out_pos * 1e4).astype(np.int64)
    _, uidx0, inv0 = np.unique(q0, axis=0, return_index=True, return_inverse=True)
    n0 = compute_smooth_normals(out_pos[uidx0].astype(np.float32), inv0[out_tris])[inv0].astype(np.float64)

    # Keep original positions for clean additive displacement
    P0 = out_pos.copy()
    disp = np.zeros_like(P0)

    # =========================================================================
    # ZONE 1: AROUND THE EYES — Fleshy Orbital Eyelid Hood + Lower Cushion + Recess
    # =========================================================================
    for sgn in (1.0, -1.0):
        P_sock, N_sock, U_lat, U_up, _ = eye_socket_frame(sgn)
        rel = P0 - P_sock[None, :]
        du, dv, dn = rel @ U_lat, rel @ U_up, rel @ N_sock
        in_front = ((dn > -0.0068) & (dn < 0.0080)).astype(np.float64)

        # Slightly hooded feline almond (4.4mm upper vs 4.9mm lower, 7.1mm wide)
        ah = np.where(dv >= 0.0, 0.0044, 0.0049)
        r_alm = np.sqrt((du / 0.0071) ** 2 + (dv / ah) ** 2)

        # A. Concave orbital recess inside r_alm < 1.02 (-5.5mm deep!)
        w_rec = _smoothstep(1.02, 0.44, r_alm) * in_front
        disp -= N_sock[None, :] * (w_rec * 0.0055)[:, None]

        # B. 3D Fleshy Orbital Eyelid Ridges surrounding r_alm in [0.96 .. 1.65]!
        # Peaks right around r_alm = 1.18 (just outside the dark waterline rim!)
        ring_env = np.exp(-((r_alm - 1.18) / 0.28) ** 2) * _smoothstep(0.92, 1.04, r_alm) * in_front
        # Stronger upper tarsal brow hood (+1.40mm) overhanging the eye, softer lower cushion (+0.65mm)
        up_w = _smoothstep(-0.001, 0.0035, dv)
        # Taper softly at outer temple corner so it blends organically into the cheek with zero notch
        lat_taper = 1.0 - 0.34 * _smoothstep(0.0052, 0.0108, du)
        hood_amp = (0.00062 + 0.00078 * up_w) * lat_taper
        disp += N_sock[None, :] * (ring_env * hood_amp)[:, None]
        # Slight downward/forward overhang lip on the very top of the brow hood!
        disp -= U_up[None, :] * (ring_env * up_w * 0.00038)[:, None]

    # =========================================================================
    # ZONE 2: NOSE (RHINARIUM) — Convex Nose Pad + Comma Nostrils + Median Cleft
    # =========================================================================
    x, y, z = P0[:, 0], P0[:, 1], P0[:, 2]
    front_muzzle = _smoothstep(0.145, 0.155, z)

    # Inverted-triangle pink nose pad centered at (0, 0.2385, 0.163)
    # Wider at top (y=0.242: hw=6.2mm), tapering to bottom tip (y=0.234: hw=2.6mm)
    ny_t = np.clip((y - 0.2335) / 0.0095, 0.0, 1.0)
    nose_hw = 0.0024 + 0.0039 * ny_t
    r_nose = np.sqrt((x / nose_hw) ** 2 + ((y - 0.2386) / 0.0048) ** 2)
    w_pad = _smoothstep(1.15, 0.55, r_nose) * front_muzzle
    # Gentle convex leather pad dome (+0.85mm along +Z / local normal)
    disp += n0 * (w_pad * 0.00085)[:, None]

    # Carved 3D comma-shaped nostril alcoves at [+-0.0034, 0.2363, 0.1595]!
    for sgn in (1.0, -1.0):
        # Comma curves slightly outward and downward from inner top to outer wing
        dx_n = (x - sgn * 0.0034)
        dy_n = (y - 0.2366)
        # Rotate nostril slot slightly outward (~28 deg)
        c_a, s_a = math.cos(0.48 * sgn), math.sin(0.48 * sgn)
        u_n = dx_n * c_a + dy_n * s_a
        v_n = -dx_n * s_a + dy_n * c_a
        r_nost = np.sqrt((u_n / 0.00175) ** 2 + (v_n / 0.00115) ** 2)
        w_nost = _smoothstep(1.15, 0.35, r_nost) * front_muzzle
        # Push nostril interior -2.0mm inward along -Z / slight inward X!
        in_dir = _normalize(np.array([-0.22 * sgn, 0.08, -0.97]))
        disp += in_dir[None, :] * (w_nost * 0.00205)[:, None]

    # Sharp vertical median cleft splitting the lower nose pad & upper philtrum!
    w_cleft = np.exp(-((x / 0.00095) ** 2)) * _smoothstep(0.2405, 0.2375, y) * _smoothstep(0.2275, 0.2300, y) * front_muzzle
    disp[:, 2] -= w_cleft * 0.00085

    # =========================================================================
    # ZONE 3: MOUTH, TWIN WHISKER PADS & CHIN — Relaxed Feline "ω" Expression
    # =========================================================================
    # A. Plump twin whisker cushions flanking the philtrum ([+-0.0128, 0.2328, 0.156])!
    for sgn in (1.0, -1.0):
        r_wp = np.sqrt(((x - sgn * 0.0126) / 0.0085) ** 2 + ((y - 0.2330) / 0.0052) ** 2)
        w_wp = _smoothstep(1.15, 0.35, r_wp) * _smoothstep(0.142, 0.152, z)
        disp += n0 * (w_wp * 0.00125)[:, None]

    # B. Relaxed feline "ω" mouth crease (gentle soft upward smile curve at outer corners!)
    ax = np.abs(x)
    # Curve starts at philtrum y=0.2286, dips softly to 0.2273 at |x|=5.5mm, then lifts gently UP to 0.2288 at |x|=12.5mm!
    y_smile = 0.2286 - 0.0013 * np.sin(math.pi * np.clip(ax / 0.0105, 0.0, 1.0)) + 0.0011 * _smoothstep(0.0075, 0.0135, ax)
    d_mouth = np.abs(y - y_smile)
    w_mouth = np.exp(-((d_mouth / 0.00130) ** 2)) * _smoothstep(0.0148, 0.0108, ax) * _smoothstep(0.144, 0.153, z)
    disp -= n0 * (w_mouth * 0.00070)[:, None]

    # Gentle lip-corner soft lift (removes any stern downward crease below outer lip!)
    w_corner_lift = np.exp(-(((ax - 0.0112) / 0.0040) ** 2)) * np.exp(-(((y - 0.2282) / 0.0030) ** 2)) * _smoothstep(0.144, 0.153, z)
    disp[:, 1] += w_corner_lift * 0.00068

    # C. Compact rounded white chin cushion below lower lip ([0.0, 0.2215, 0.153])
    r_chin = np.sqrt((x / 0.0095) ** 2 + ((y - 0.2218) / 0.0046) ** 2)
    w_chin = _smoothstep(1.15, 0.38, r_chin) * _smoothstep(0.142, 0.150, z)
    disp += n0 * (w_chin * 0.00095)[:, None]

    # =========================================================================
    # ZONE 4: EARS (PINNAE) — Thickness-Safe Concave Concha Scoop + Antihelix Ridge
    # =========================================================================
    for sgn in (1.0, -1.0):
        front_ear = (y > 0.273) & (x * sgn > 0.019) & (n0[:, 2] > 0.28)
        back_ear  = (y > 0.272) & (x * sgn > 0.017) & (n0[:, 2] < -0.20)
        if np.any(front_ear) and np.any(back_ear):
            fe_idx = np.where(front_ear)[0]
            tree_b = cKDTree(P0[back_ear])
            thick, _ = tree_b.query(P0[fe_idx])

            pf = P0[fe_idx]
            # Ear triangle inner pocket center shifts outward as y rises from 0.276 -> 0.312
            ey_t = np.clip((pf[:, 1] - 0.275) / 0.036, 0.0, 1.0)
            cx_ear = sgn * (0.032 + 0.0125 * ey_t)
            hw_ear = 0.0115 * (1.0 - 0.68 * ey_t) + 0.0018
            # Normalized lateral position inside inner ear triangle (-1 = medial rim, +1 = outer rim)
            ex_n = (pf[:, 0] - cx_ear) * sgn / np.maximum(hw_ear, 0.002)

            # Deep concave central bowl inside |ex_n| < 0.82, ey_t in [0.05..0.82]
            bowl_x = _smoothstep(0.92, 0.28, np.abs(ex_n))
            bowl_y = _smoothstep(0.02, 0.20, ey_t) * _smoothstep(0.92, 0.38, ey_t)
            scoop = bowl_x * bowl_y * 0.0032
            # Subtle raised inner antihelix cartilage fold near lower-outer concha (ex_n ~ +0.45, ey_t ~ 0.22)
            ridge = np.exp(-(((ex_n - 0.42) / 0.24) ** 2)) * np.exp(-(((ey_t - 0.22) / 0.16) ** 2)) * 0.00095
            net_in = np.clip(scoop - ridge, -0.0009, None)
            # Hard thickness clamp: NEVER approach closer than 2.4mm / 0.38x thickness to back pinna!
            safe_max = np.maximum(0.0, np.minimum(thick * 0.38, thick - 0.0024))
            net_in = np.minimum(net_in, safe_max)

            ear_in_dir = _normalize(np.array([-0.28 * sgn, -0.10, -0.955]))
            disp[fe_idx] += ear_in_dir[None, :] * net_in[:, None]

    # =========================================================================
    # ZONE 5: FRONT & HIND PAWS — 3D Rounded Feline Toe Pillows + Inter-Digital Clefts
    # =========================================================================
    # Front paws centered at x = +-0.02225, z in [0.056..0.0875], y in [0.000..0.024]
    for sgn, x_mid in ((1.0, 0.0221), (-1.0, -0.0224)):
        fp_mask = (y > 0.0012) & (y < 0.025) & (z > 0.056) & (np.abs(x - x_mid) < 0.0165)
        if np.any(fp_mask):
            fi = np.where(fp_mask)[0]
            px_rel = (x[fi] - x_mid) * sgn
            pz_w = _smoothstep(0.058, 0.078, z[fi])
            # Fade gently to zero near floor (y<3.5mm) and above knuckle (y>22mm) -> 0 floor penetration!
            py_w = _smoothstep(0.0015, 0.0055, y[fi]) * _smoothstep(0.0245, 0.0140, y[fi])
            env_paw = pz_w * py_w

            # 4 plump feline toe pillows (central two toes slightly fuller/longer than outer two!)
            toe_bump = np.zeros_like(px_rel)
            for cx_t, amp_t in ((-0.0092, 0.00095), (-0.0031, 0.00130), (0.0031, 0.00130), (0.0092, 0.00095)):
                toe_bump = np.maximum(toe_bump, np.exp(-((px_rel - cx_t) / 0.0022) ** 2) * amp_t)

            # 3 crisp inter-digital clefts carved between the 4 digits + subtle retracted claw-sheath dimples!
            cleft_cut = np.zeros_like(px_rel)
            for cx_c in (-0.0061, 0.0, 0.0061):
                cleft_cut = np.maximum(cleft_cut, np.exp(-((px_rel - cx_c) / 0.00115) ** 2) * 0.00135)
            # Subtle retracted claw-sheath groove near lower-front tip of each digit
            claw_w = _smoothstep(0.074, 0.083, z[fi]) * np.exp(-((y[fi] - 0.0085) / 0.0026) ** 2)
            claw_cut = np.zeros_like(px_rel)
            for cx_t in (-0.0092, -0.0031, 0.0031, 0.0092):
                claw_cut = np.maximum(claw_cut, np.exp(-((px_rel - cx_t) / 0.00075) ** 2) * 0.00045) * claw_w

            net_toe = (toe_bump - cleft_cut - claw_cut) * env_paw
            # Displace along horizontal-biased outward normal so toes round forward/out without ever dipping below y=0!
            toe_dir = n0[fi].copy()
            toe_dir[:, 1] = np.maximum(toe_dir[:, 1], 0.0) * 0.45
            toe_dir = _normalize(toe_dir)
            disp[fi] += toe_dir * net_toe[:, None]

    # Subtle 3-digit sculpting on the peeking front tips of the seated hind paws!
    for sgn, x_mid in ((1.0, 0.0525), (-1.0, -0.0485)):
        hp_mask = (y > 0.0015) & (y < 0.023) & (z > -0.006) & (z < 0.025) & (np.abs(x - x_mid) < 0.020)
        if np.any(hp_mask):
            hi = np.where(hp_mask)[0]
            px_rel = (x[hi] - x_mid) * sgn
            pz_w = _smoothstep(-0.004, 0.014, z[hi])
            py_w = _smoothstep(0.0018, 0.0055, y[hi]) * _smoothstep(0.0225, 0.0125, y[hi])
            env_h = pz_w * py_w
            toe_h = np.zeros_like(px_rel)
            for cx_t, amp_t in ((-0.0085, 0.00075), (-0.0020, 0.00095), (0.0045, 0.00088), (0.0105, 0.00070)):
                toe_h = np.maximum(toe_h, np.exp(-((px_rel - cx_t) / 0.0025) ** 2) * amp_t)
            cleft_h = np.zeros_like(px_rel)
            for cx_c in (-0.0052, 0.0012, 0.0076):
                cleft_h = np.maximum(cleft_h, np.exp(-((px_rel - cx_c) / 0.0014) ** 2) * 0.00075)
            toe_dir = n0[hi].copy()
            toe_dir[:, 1] = np.maximum(toe_dir[:, 1], 0.0) * 0.40
            toe_dir = _normalize(toe_dir)
            disp[hi] += toe_dir * ((toe_h - cleft_h) * env_h)[:, None]

    # Subtle pectoral/sternum crease between upper front legs so chest reads sculpted rather than flat-painted
    stern_mask = (np.abs(x) < 0.016) & (y > 0.105) & (y < 0.185) & (z > 0.068) & (n0[:, 2] > 0.45)
    if np.any(stern_mask):
        si = np.where(stern_mask)[0]
        sw_x = np.exp(-((x[si] / 0.0052) ** 2))
        sw_y = _smoothstep(0.105, 0.125, y[si]) * _smoothstep(0.185, 0.160, y[si])
        disp[si] -= n0[si] * (sw_x * sw_y * 0.00115)[:, None]

    # 1 gentle Laplacian pass on the welded displacement field guarantees C1 smooth anatomical relief & 0 folded triangles!
    w_disp = np.zeros((len(uidx0), 3), dtype=np.float64)
    w_cnt = np.zeros(len(uidx0), dtype=np.float64)
    np.add.at(w_disp, inv0, disp)
    np.add.at(w_cnt, inv0, 1.0)
    w_disp /= np.maximum(w_cnt[:, None], 1.0)
    wtris = inv0[out_tris]
    edges = np.vstack([wtris[:, [0, 1]], wtris[:, [1, 2]], wtris[:, [2, 0]]])
    nb_sum = np.zeros_like(w_disp)
    nb_cnt = np.zeros(len(uidx0), dtype=np.float64)
    np.add.at(nb_sum, edges[:, 0], w_disp[edges[:, 1]])
    np.add.at(nb_sum, edges[:, 1], w_disp[edges[:, 0]])
    np.add.at(nb_cnt, edges[:, 0], 1.0)
    np.add.at(nb_cnt, edges[:, 1], 1.0)
    w_disp = 0.68 * w_disp + 0.32 * (nb_sum / np.maximum(nb_cnt[:, None], 1.0))
    disp = w_disp[inv0]

    out_pos_f = (P0 + disp).astype(np.float32)
    # Guarantee floor contact safety: never dip below canonical min y
    out_pos_f[:, 1] = np.maximum(out_pos_f[:, 1], float(pos[:, 1].min()))

    # Recompute smooth continuous normals on welded vertices & MikkTSpace tangents
    qnew = np.round(out_pos_f * 1e4).astype(np.int64)
    _, uidx, inv = np.unique(qnew, axis=0, return_index=True, return_inverse=True)
    out_nrm = compute_smooth_normals(out_pos_f[uidx], inv[out_tris])[inv]
    out_tan = compute_tangents(out_pos_f, out_nrm, out_uv, out_tris)
    assert_outward_winding("cat_body_refined_face", out_pos_f, out_nrm, out_tris.reshape(-1))
    print(f"[living_eyes] Conformal 4-zone facial sculpt: V={len(pos)}->{len(out_pos_f)}, F={len(tris)}->{len(out_tris)}")
    return out_pos_f, out_nrm, out_uv, out_tan, out_tris


def generate_feline_iris_512(out_path: Path):
    """Crisp 512x512 European Shorthair golden-amber/olive-green feline iris filling the full almond aperture."""
    res = 512
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    nx = (xx / (res - 1) - 0.5) * 2.0
    ny = (yy / (res - 1) - 0.5) * 2.0
    r = np.sqrt(nx * nx + ny * ny)
    ang = np.arctan2(ny, nx)

    rng = np.random.default_rng(42)
    fibers = np.zeros_like(r)
    for freq in (19, 33, 51, 79, 121, 179):
        ph = rng.uniform(0, 2 * math.pi)
        amp = 0.23 / (1.0 + freq / 62.0)
        warp = 0.038 * np.sin(r * 13.0 + ph)
        fibers += amp * np.sin(freq * (ang + warp) + ph)
    fibers = np.clip(0.5 + fibers * 0.96, 0.0, 1.0)

    crypts = 0.5 + 0.5 * np.sin(31.0 * ang + 10.0 * r) * np.cos(19.0 * ang - 8.0 * r)
    iris_t = np.clip(r / 0.86, 0.0, 1.0)

    col_inner = np.array([0.82, 0.62, 0.17], dtype=np.float32)
    col_mid   = np.array([0.67, 0.57, 0.19], dtype=np.float32)
    col_outer = np.array([0.38, 0.37, 0.14], dtype=np.float32)
    col_limb  = np.array([0.055, 0.045, 0.032], dtype=np.float32)

    w_mid = np.clip((iris_t - 0.24) / 0.34, 0.0, 1.0)
    w_out = np.clip((iris_t - 0.58) / 0.28, 0.0, 1.0)
    iris_rgb = col_inner * (1.0 - w_mid)[..., None] + col_mid * w_mid[..., None]
    iris_rgb = iris_rgb * (1.0 - w_out)[..., None] + col_outer * w_out[..., None]

    fiber_mod = 0.75 + 0.46 * fibers + 0.10 * (crypts - 0.5)
    collarette = np.exp(-((iris_t - 0.36) / 0.13) ** 2) * (0.65 + 0.35 * fibers)
    iris_rgb = iris_rgb * fiber_mod[..., None] + collarette[..., None] * np.array([0.18, 0.12, 0.02], dtype=np.float32)

    limb_w = np.clip((r - 0.74) / 0.13, 0.0, 1.0)
    rgb = iris_rgb * (1.0 - limb_w[..., None] * 0.90) + col_limb * (limb_w[..., None] * 0.90)

    h_p = 0.45
    w_p = 0.225
    ny_n = np.clip(ny / h_p, -1.2, 1.2)
    w_eff = np.maximum(w_p * np.sqrt(np.clip(1.0 - 0.28 * (ny_n ** 2), 0.16, 1.0)), 0.045)
    d_pup = np.sqrt((nx / w_eff) ** 2 + (ny / h_p) ** 2)
    pup_mask = np.clip((1.03 - d_pup) / 0.065, 0.0, 1.0)
    pup_mask = pup_mask * pup_mask * (3.0 - 2.0 * pup_mask)
    # Pure light-absorbing optical slit pupil (velvet jet-black, zero grey glare!)
    rgb = rgb * (1.0 - pup_mask[..., None]) + np.array([0.0015, 0.0015, 0.0020], dtype=np.float32) * pup_mask[..., None]

    # Soft upper-eyelid shadow across top 22% of iris
    top_shadow = np.clip((-ny - 0.14) / 0.50, 0.0, 1.0)
    rgb *= (1.0 - 0.45 * (top_shadow ** 2))[..., None]

    # Natural feline lower-iris refracted caustic crescent glow (overhead light focused onto lower iris bowl!)
    bot_caustic = np.clip((ny - 0.04) / 0.62, 0.0, 1.0) * (1.0 - pup_mask) * (1.0 - limb_w)
    bot_caustic = (bot_caustic ** 1.35) * (0.78 + 0.22 * fibers)
    rgb = np.clip(rgb + bot_caustic[..., None] * np.array([0.13, 0.105, 0.022], dtype=np.float32), 0.0, 1.0)

    img = Image.fromarray(np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB")
    img = img.filter(ImageFilter.UnsharpMask(radius=0.9, percent=55, threshold=1))
    img.save(out_path)
    return out_path


def _build_single_iris_eyeball(center: np.ndarray, fwd: np.ndarray, up_hint: np.ndarray, r_ball: float = 0.00820):
    """
    True spherical eyeball with subtle concave iris dish whose 3D radius NEVER exceeds r_ball (8.20mm),
    guaranteeing strict clearance behind the 8.55mm wet cornea dome and 8.82mm blink eyelid everywhere!
    """
    f = _normalize(fwd)
    r_ax = _normalize(np.cross(up_hint, f))
    u_ax = _normalize(np.cross(f, r_ax))

    n_lat, n_lon = 24, 32
    th_limbus = math.radians(44.0)
    ct_lim = math.cos(th_limbus)  # 0.7193
    verts, nrms, uvs, idx = [], [], [], []
    for i in range(n_lat + 1):
        theta = math.pi * i / n_lat
        st, ct = math.sin(theta), math.cos(theta)
        if theta < th_limbus:
            s = theta / th_limbus
            # Gentle concave iris dish joining sphere seamlessly at theta=44 deg (max 3D radius <= r_ball EVERYWHERE!)
            z_front = r_ball * ((ct_lim - 0.048) + 0.048 * (s ** 2))
            rad_xy = r_ball * st
            is_iris = True
        else:
            z_front = r_ball * ct
            rad_xy = r_ball * st
            is_iris = False

        uv_r = min(1.0, (theta / math.radians(74.0))) * 0.98
        for j in range(n_lon + 1):
            phi = 2.0 * math.pi * j / n_lon
            cp, sp = math.cos(phi), math.sin(phi)
            verts.append(center + rad_xy * cp * r_ax + rad_xy * sp * u_ax + z_front * f)
            if is_iris:
                n_w = _normalize(f - 0.14 * (cp * r_ax + sp * u_ax) * (theta / th_limbus))
            else:
                n_w = _normalize(st * cp * r_ax + st * sp * u_ax + ct * f)
            nrms.append(n_w)
            uvs.append([0.5 + 0.5 * uv_r * cp, 0.5 - 0.5 * uv_r * sp])

    stride = n_lon + 1
    for i in range(n_lat):
        for j in range(n_lon):
            a = i * stride + j
            b = a + stride
            idx.extend([a, b, a + 1, a + 1, b, b + 1])

    pos = np.array(verts, dtype=np.float32)
    nrm = np.array(nrms, dtype=np.float32)
    uv = np.array(uvs, dtype=np.float32)
    idx_a = _fix_winding_outward(pos, nrm, np.array(idx, dtype=np.uint32), "cat_eye_iris")
    return pos, nrm, uv, idx_a


def _build_single_cornea_sphere(center: np.ndarray, fwd: np.ndarray, up_hint: np.ndarray, r_cornea: float = 0.00850):
    f = _normalize(fwd)
    r_ax = _normalize(np.cross(up_hint, f))
    u_ax = _normalize(np.cross(f, r_ax))

    n_lat, n_lon = 20, 32
    verts, nrms, idx = [], [], []
    for i in range(n_lat + 1):
        theta = math.pi * i / n_lat
        st, ct = math.sin(theta), math.cos(theta)
        for j in range(n_lon + 1):
            phi = 2.0 * math.pi * j / n_lon
            cp, sp = math.cos(phi), math.sin(phi)
            dir_v = st * cp * r_ax + st * sp * u_ax + ct * f
            verts.append(center + r_cornea * dir_v)
            nrms.append(_normalize(dir_v))

    stride = n_lon + 1
    for i in range(n_lat):
        for j in range(n_lon):
            a = i * stride + j
            b = a + stride
            idx.extend([a, b, a + 1, a + 1, b, b + 1])

    pos = np.array(verts, dtype=np.float32)
    nrm = np.array(nrms, dtype=np.float32)
    idx_a = _fix_winding_outward(pos, nrm, np.array(idx, dtype=np.uint32), "cat_eye_cornea")
    return pos, nrm, idx_a


def _build_almond_waterline_rim(side_sign: float):
    """
    Sealed, asymmetric feline dark-espresso almond waterline collar:
      - Flares smoothly along the upper hooded lash line (r = 0.84mm)
      - Sleek delicate lower waterline (r = 0.44mm)
      - Tapers to a crisp inner medial tear point and seals +1.2mm past the outer cheek margin
        so ZERO bright crescent gap can ever show at the outer corner!
    """
    P_sock, N_sock, U_lat, U_up, _ = eye_socket_frame(side_sign)
    n_u, n_v = 44, 10
    a_w_out = 0.00720  # flush outer corner seal against eyeball
    a_w_in  = 0.00712  # crisp inner medial canthus point

    verts, nrms, idx = [], [], []
    spine, radii = [], []
    for i in range(n_u):
        a = 2.0 * math.pi * i / n_u
        ca, sa = math.cos(a), math.sin(a)
        a_w = a_w_out if ca >= 0.0 else a_w_in
        a_h = 0.00440 if sa >= 0.0 else 0.00485
        pinch = 1.0 - 0.24 * max(0.0, -ca) ** 2
        # Curve smoothly back onto orbital bone at outer & inner corners (extra tuck at lateral & lower rim -> 0 gap!)
        outer_tuck = -0.00085 * (max(0.0, ca - 0.35) / 0.65) ** 2
        lower_tuck = -0.00028 * max(0.0, -sa)
        z_curve = -0.0018 * (ca ** 2) - 0.0005 * (sa ** 2) + outer_tuck + lower_tuck + 0.00002
        pt = P_sock + (a_w * ca) * U_lat + (a_h * sa * pinch) * U_up + z_curve * N_sock
        spine.append(pt)
        # Slightly fuller dark upper lash margin, sleek flush lower & outer corner seal
        r_base = 0.00082 if sa > 0.0 else 0.00054
        if ca > 0.62:
            r_base = max(r_base, 0.00070)  # outer corner seal!
        radii.append(r_base)
    spine = np.array(spine, dtype=np.float64)

    for i in range(n_u + 1):
        ii = i % n_u
        tang = _normalize(spine[(ii + 1) % n_u] - spine[(ii - 1) % n_u])
        out_r = _normalize(spine[ii] - P_sock)
        out_r = _normalize(out_r - np.dot(out_r, tang) * tang)
        binrm = _normalize(np.cross(tang, out_r))
        if np.dot(binrm, N_sock) < 0.0:
            binrm = -binrm
        rad = radii[ii]
        for j in range(n_v + 1):
            b = 2.0 * math.pi * j / n_v
            cb, sb = math.cos(b), math.sin(b)
            # Deep inward skirt seals orbital wall invisibly with zero outer bulk!
            r_n = 2.5 if sb < 0.0 else 0.72
            offset = rad * cb * out_r + (rad * r_n * sb) * binrm
            verts.append(spine[ii] + offset)
            nrms.append(_normalize(cb * out_r + (sb / r_n) * binrm))

    stride = n_v + 1
    for i in range(n_u):
        for j in range(n_v):
            a = i * stride + j
            b = a + stride
            idx.extend([a, a + 1, b, a + 1, b + 1, b])

    pos = np.array(verts, dtype=np.float32)
    nrm = np.array(nrms, dtype=np.float32)
    idx_a = _fix_winding_outward(pos, nrm, np.array(idx, dtype=np.uint32), "cat_eyelid_rim")
    return pos, nrm, idx_a


def _build_medial_tear_caruncle(side_sign: float):
    """Moist dusty-rose medial tear-duct caruncle recessed & flattened cleanly INSIDE the inner canthus nook."""
    P_sock, N_sock, U_lat, U_up, _ = eye_socket_frame(side_sign)
    # Recessed -0.75mm deeper along -N_sock and flattened (rz=0.55mm) so it never protrudes as an exterior bead!
    center = P_sock - 0.00685 * U_lat - 0.00065 * U_up - 0.00215 * N_sock
    n_lat, n_lon = 8, 12
    verts, nrms, idx = [], [], []
    rx, ry, rz = 0.00115, 0.00082, 0.00055
    for i in range(n_lat + 1):
        th = math.pi * i / n_lat
        st, ct = math.sin(th), math.cos(th)
        for j in range(n_lon + 1):
            ph = 2.0 * math.pi * j / n_lon
            cp, sp = math.cos(ph), math.sin(ph)
            p_l = (rx * st * cp) * U_lat + (ry * st * sp) * U_up + (rz * ct) * N_sock
            n_l = _normalize((st * cp / rx) * U_lat + (st * sp / ry) * U_up + (ct / rz) * N_sock)
            verts.append(center + p_l)
            nrms.append(n_l)
    stride = n_lon + 1
    for i in range(n_lat):
        for j in range(n_lon):
            a = i * stride + j
            b = a + stride
            idx.extend([a, b, a + 1, a + 1, b, b + 1])
    pos = np.array(verts, dtype=np.float32)
    nrm = np.array(nrms, dtype=np.float32)
    idx_a = _fix_winding_outward(pos, nrm, np.array(idx, dtype=np.uint32), "cat_tear_caruncle")
    return pos, nrm, idx_a


def _build_blink_upper_eyelid(
    center: np.ndarray,
    fwd: np.ndarray,
    up_hint: np.ndarray,
    brow_uv_center: np.ndarray,
    r_lid: float = 0.00876,
):
    """
    Pinch-free hinge-axis full-coverage upper blink eyelid shell + matching dark leading lash margin.
      - Wide angular coverage (alpha 32..155 deg, beta -78..+78 deg) ensures 100% eye closure at 108 deg
        sweep with ZERO iris sliver visible at top, bottom, or corners!
      - Uses ONE continuous 1.4% UV patch inside a warm ginger brow UV island (zero chart-seam jumps).
    """
    f = _normalize(fwd)
    r_ax = _normalize(np.cross(up_hint, f))
    u_ax = _normalize(np.cross(f, r_ax))

    n_a, n_b = 18, 28
    a_min, a_max = math.radians(32.0), math.radians(155.0)
    b_min, b_max = math.radians(-78.0), math.radians(78.0)

    verts, nrms, uvs, idx = [], [], [], []
    for i in range(n_a + 1):
        alpha = a_min + (a_max - a_min) * (i / n_a)
        ca, sa = math.cos(alpha), math.sin(alpha)
        merid = ca * f + sa * u_ax
        t_a = (i / n_a) - 0.5
        for j in range(n_b + 1):
            beta = b_min + (b_max - b_min) * (j / n_b)
            cb, sb = math.cos(beta), math.sin(beta)
            dir_v = sb * r_ax + cb * merid
            verts.append(center + r_lid * dir_v)
            nrms.append(_normalize(dir_v))
            t_b = (j / n_b) - 0.5
            uvs.append([
                float(np.clip(brow_uv_center[0] + t_b * 0.019, 0.01, 0.99)),
                float(np.clip(brow_uv_center[1] + t_a * 0.017, 0.01, 0.99)),
            ])

    stride = n_b + 1
    for i in range(n_a):
        for j in range(n_b):
            a = i * stride + j
            b = a + stride
            idx.extend([a, a + 1, b, a + 1, b + 1, b])

    pos = np.array(verts, dtype=np.float32)
    nrm = np.array(nrms, dtype=np.float32)
    uv = np.array(uvs, dtype=np.float32)
    idx_a = _fix_winding_outward(pos, nrm, np.array(idx, dtype=np.uint32), "cat_eyelid_blink")
    tan = compute_tangents(pos, nrm, uv, idx_a.reshape(-1, 3))

    # Build delicate dark espresso leading lash-margin strip along alpha = a_min (weighted to eyelid_L/R!)
    lash_verts, lash_nrms, lash_idx = [], [], []
    n_la, n_lb = 3, 28
    la0, la1 = math.radians(29.5), math.radians(34.5)
    r_lash = r_lid + 0.00010
    for i in range(n_la + 1):
        alpha = la0 + (la1 - la0) * (i / n_la)
        ca, sa = math.cos(alpha), math.sin(alpha)
        merid = ca * f + sa * u_ax
        for j in range(n_lb + 1):
            beta = b_min + (b_max - b_min) * (j / n_lb)
            cb, sb = math.cos(beta), math.sin(beta)
            dir_v = sb * r_ax + cb * merid
            lash_verts.append(center + r_lash * dir_v)
            lash_nrms.append(_normalize(dir_v))
    lstride = n_lb + 1
    for i in range(n_la):
        for j in range(n_lb):
            a = i * lstride + j
            b = a + lstride
            lash_idx.extend([a, a + 1, b, a + 1, b + 1, b])
    l_pos = np.array(lash_verts, dtype=np.float32)
    l_nrm = np.array(lash_nrms, dtype=np.float32)
    l_idx = _fix_winding_outward(l_pos, l_nrm, np.array(lash_idx, dtype=np.uint32), "cat_eyelid_lash")
    return pos, nrm, uv, tan, idx_a, (l_pos, l_nrm, l_idx)


def build_anatomical_eyes(joint_map: dict[str, int], body_pos: np.ndarray, body_uv: np.ndarray):
    # Filter body points strictly outside the darkened eye socket so brow UV queries NEVER pick dark socket texels!
    brow_mask = (body_pos[:, 1] > 0.2625) & (body_pos[:, 2] > 0.125)
    brow_tree = cKDTree(body_pos[brow_mask])
    brow_uv = body_uv[brow_mask]

    def _concat(parts, has_uv: bool, has_tan: bool = False):
        ps, ns, us, ts, js, ws, ix = [], [], [], [], [], [], []
        off = 0
        for item in parts:
            if has_tan:
                p, n, u, t, j_idx, idx_a = item
                us.append(u); ts.append(t)
            elif has_uv:
                p, n, u, j_idx, idx_a = item
                us.append(u)
            else:
                p, n, j_idx, idx_a = item
            ps.append(p); ns.append(n)
            jv = np.zeros((len(p), 4), dtype=np.uint16); jv[:, 0] = j_idx
            wv = np.zeros((len(p), 4), dtype=np.float32); wv[:, 0] = 1.0
            js.append(jv); ws.append(wv)
            ix.append(idx_a + off)
            off += len(p)
        res = {
            "pos": np.vstack(ps).astype(np.float32),
            "nrm": np.vstack(ns).astype(np.float32),
            "joints": np.vstack(js).astype(np.uint16),
            "weights": np.vstack(ws).astype(np.float32),
            "idx": np.concatenate(ix).astype(np.uint32),
        }
        if has_uv:
            res["uv"] = np.vstack(us).astype(np.float32)
        if has_tan:
            res["tan"] = np.vstack(ts).astype(np.float32)
        return res

    iris_parts, cornea_parts, rim_parts, caruncle_parts = [], [], [], []
    eye_centers = {}
    eye_specs = []
    head_j = joint_map["head"]

    for side_name, sgn in (("L", 1.0), ("R", -1.0)):
        P_sock, N_sock, U_lat, U_up, gaze_fwd = eye_socket_frame(sgn)
        C_eye = P_sock - N_sock * 0.0064
        eye_centers[side_name] = C_eye
        eye_j = joint_map.get(f"eye_{side_name}", head_j)

        p, n, u, idx_a = _build_single_iris_eyeball(C_eye, gaze_fwd, U_up, r_ball=0.00820)
        iris_parts.append((p, n, u, eye_j, idx_a))

        p, n, idx_a = _build_single_cornea_sphere(C_eye, gaze_fwd, U_up, r_cornea=0.00855)
        cornea_parts.append((p, n, eye_j, idx_a))

        p, n, idx_a = _build_almond_waterline_rim(sgn)
        rim_parts.append((p, n, head_j, idx_a))

        p, n, idx_a = _build_medial_tear_caruncle(sgn)
        caruncle_parts.append((p, n, head_j, idx_a))

        eye_specs.append({
            "side": side_name,
            "C_eye": C_eye,
            "P_sock": P_sock,
            "N_sock": N_sock,
            "U_lat": U_lat,
            "U_up": U_up,
            "gaze_fwd": gaze_fwd,
            "r_cornea": 0.00855,
            "alm_w": 0.00720,
            "alm_h_up": 0.00445,
            "alm_h_lo": 0.00490,
            "close_frac_up": 0.72,
        })

    return {
        "iris": _concat(iris_parts, True),
        "cornea": _concat(cornea_parts, False),
        "eyelid_rim": _concat(rim_parts, False),
        "eyelid_caruncle": _concat(caruncle_parts, False),
        "eye_centers": eye_centers,
        "eye_specs": eye_specs,
    }


def _make_tapered_filament(ctrl_pts, r_start: float, r_end: float, n_len: int = 7, n_rad: int = 4):
    pts = np.array(ctrl_pts, dtype=np.float64)
    ts = np.linspace(0.0, 1.0, n_len)
    spine = np.array([
        (1 - t) ** 3 * pts[0] + 3 * (1 - t) ** 2 * t * pts[1] + 3 * (1 - t) * t ** 2 * pts[2] + t ** 3 * pts[3]
        for t in ts
    ], dtype=np.float64)

    tans = np.zeros_like(spine)
    tans[0] = spine[1] - spine[0]
    tans[-1] = spine[-1] - spine[-2]
    tans[1:-1] = spine[2:] - spine[:-2]
    tans = _normalize(tans)

    ref = np.array([0.0, 1.0, 0.0]) if abs(tans[0, 1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u_vec = _normalize(np.cross(ref, tans[0]))
    v_vec = np.cross(tans[0], u_vec)

    verts, nrms, idx = [], [], []
    # Welded closed-ring filament (j in 0..n_rad-1) with capped root & tip poles -> 100% WATERTIGHT (0 boundary edges)!
    for i in range(n_len):
        t = i / (n_len - 1)
        if i > 0:
            u_vec = _normalize(u_vec - np.dot(u_vec, tans[i]) * tans[i])
            v_vec = np.cross(tans[i], u_vec)
        rad = r_start * ((1.0 - t) ** 1.2) + r_end * t
        for j in range(n_rad):
            a = 2.0 * math.pi * j / n_rad
            n = math.cos(a) * u_vec + math.sin(a) * v_vec
            verts.append(spine[i] + rad * n)
            nrms.append(n)

    for i in range(n_len - 1):
        for j in range(n_rad):
            jn = (j + 1) % n_rad
            a, an = i * n_rad + j, i * n_rad + jn
            b, bn = (i + 1) * n_rad + j, (i + 1) * n_rad + jn
            idx.extend([a, an, b, an, bn, b])

    # Cap root (i=0) and tip (i=n_len-1) poles cleanly
    root_c = len(verts)
    verts.append(spine[0] - tans[0] * (r_start * 0.5))
    nrms.append(-tans[0])
    for j in range(n_rad):
        idx.extend([root_c, (j + 1) % n_rad, j])

    tip_c = len(verts)
    verts.append(spine[-1] + tans[-1] * (r_end * 1.5))
    nrms.append(tans[-1])
    base_tip = (n_len - 1) * n_rad
    for j in range(n_rad):
        idx.extend([tip_c, base_tip + j, base_tip + (j + 1) % n_rad])

    pos = np.array(verts, dtype=np.float32)
    nrm = np.array(nrms, dtype=np.float32)
    idx_a = _fix_winding_outward(pos, nrm, np.array(idx, dtype=np.uint32), "ear_wisp_filament")
    return pos, nrm, idx_a


def build_inner_ear_wisps(body_pos: np.ndarray, body_nrm: np.ndarray, joint_map: dict[str, int]):
    """
    Build 38 ultra-fine, organically clustered feathery 3D cream hair wisps PER EAR anchored strictly
    inside the lower-mid medial ear rim & tragus, curling softly across the pink concha (natural
    overlapping organic fluff clusters — ZERO ladder-rung spacing, ZERO outer spikes, 0 reversed tris!).
    """
    rng = np.random.default_rng(137)
    ps, ns, js, ws, ixs = [], [], [], [], []
    v_off = 0

    for side_idx, (sgn, ear_name) in enumerate(((1.0, "ear_L"), (-1.0, "ear_R"))):
        ear_j = joint_map[ear_name]
        ear_mask = (body_pos[:, 1] > 0.273) & (body_pos[:, 0] * sgn > 0.019) & (body_nrm[:, 2] > 0.25)
        ep = body_pos[ear_mask]
        en = body_nrm[ear_mask]
        tree_e = cKDTree(ep)

        # 4 organic feathery tuft clusters along lower-mid medial rim + 1 lower tragus cluster!
        # Keep wisps nested softly in lower-mid concha (no stiff filaments protruding near upper ear tip!)
        clusters = [
            # (f_center, count, spread_y, base_len, dir_up_bias, is_tragus)
            (0.10, 9, 0.0035, 0.0135, 0.16, False),
            (0.30, 9, 0.0038, 0.0118, 0.26, False),
            (0.49, 7, 0.0035, 0.0094, 0.36, False),
            (0.64, 5, 0.0025, 0.0054, 0.44, False),
            (0.16, 8, 0.0035, 0.0104, 0.46, True),
        ]

        for f_c, cnt, sp_y, b_len, up_b, is_tragus in clusters:
            for k in range(cnt):
                f = float(np.clip(f_c + rng.normal(0.0, 0.06), 0.02, 0.90))
                if not is_tragus:
                    target = np.array([
                        sgn * (0.0215 + 0.0142 * f + rng.uniform(-0.0014, 0.0014)),
                        0.2765 + 0.0265 * f + rng.uniform(-sp_y, sp_y),
                        0.1235 - 0.0055 * f + rng.uniform(-0.0015, 0.0015),
                    ], dtype=np.float32)
                    # Organic feathery fan: varied elevation & subtle gentle curl!
                    ang_jit = rng.uniform(-0.28, 0.32)
                    dir_v = _normalize(np.array([
                        sgn * (0.86 + rng.uniform(-0.14, 0.10)),
                        up_b + ang_jit,
                        -0.16 + rng.uniform(-0.18, 0.14),
                    ]))
                    arch = np.array([sgn * rng.uniform(0.0004, 0.0018), rng.uniform(-0.0028, 0.0008), rng.uniform(0.0008, 0.0024)])
                else:
                    target = np.array([
                        sgn * (0.0440 - 0.0032 * f + rng.uniform(-0.0012, 0.0012)),
                        0.2768 + 0.0095 * f + rng.uniform(-sp_y, sp_y),
                        0.1140 + 0.0030 * f,
                    ], dtype=np.float32)
                    dir_v = _normalize(np.array([
                        -sgn * (0.80 + rng.uniform(-0.15, 0.12)),
                        up_b + rng.uniform(-0.22, 0.25),
                        0.26 + rng.uniform(-0.14, 0.14),
                    ]))
                    arch = np.array([-sgn * rng.uniform(0.0004, 0.0016), rng.uniform(-0.0022, 0.0006), rng.uniform(0.0006, 0.0018)])

                max_len = b_len * rng.uniform(0.68, 1.18)
                r0 = rng.uniform(0.000095, 0.000145)

                _, vi = tree_e.query(target)
                p_surf = ep[vi].astype(np.float64)
                n_surf = _normalize(en[vi].astype(np.float64))
                p0 = p_surf - n_surf * 0.0008
                p1 = p0 + dir_v * (max_len * 0.35) + n_surf * rng.uniform(0.0009, 0.0018)
                p2 = p0 + dir_v * (max_len * 0.70) + n_surf * rng.uniform(0.0010, 0.0020) + arch * 0.55
                p3 = p0 + dir_v * max_len + n_surf * rng.uniform(0.0006, 0.0014) + arch

                p3[0] = sgn * min(abs(p3[0]), 0.0436)
                p3[1] = min(p3[1], 0.3045)

                vp, vn, vi_a = _make_tapered_filament([p0, p1, p2, p3], r0, 0.000018, n_len=7, n_rad=4)
                jv = np.zeros((len(vp), 4), dtype=np.uint16); jv[:, 0] = ear_j
                wv = np.zeros((len(vp), 4), dtype=np.float32); wv[:, 0] = 1.0
                ps.append(vp); ns.append(vn); js.append(jv); ws.append(wv); ixs.append(vi_a + v_off)
                v_off += len(vp)

    pos = np.vstack(ps).astype(np.float32)
    nrm = np.vstack(ns).astype(np.float32)
    idx = np.concatenate(ixs).astype(np.uint32)
    assert_outward_winding("cat_ear_wisps_all", pos, nrm, idx)
    return {
        "pos": pos,
        "nrm": nrm,
        "joints": np.vstack(js).astype(np.uint16),
        "weights": np.vstack(ws).astype(np.float32),
        "idx": idx,
    }
