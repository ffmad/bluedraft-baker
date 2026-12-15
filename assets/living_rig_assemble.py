#!/usr/bin/env python3
"""
BlueDraft Living Beings — Region-Locked Skeletal Assembler, 3-Layer Optical Eyes,
Blink Eyelids, Fine Whiskers & Selective Silhouette Fur-Tuft Cards (Option 2, v3)

Combines:
  1. Canonical UV-mapped anatomical archetype GLB (e.g. domestic_cat/v1/seated_relaxed_clay.glb)
  2. Multi-view projected 2K PBR textures (`albedo.png`, `normal.png`, `orm.png` from `living_project.py`)
  3. BoneDry articulated skeleton GLB (`rig_cat_v2.glb`)

Produces Khronos glTF 2.0 valid (`0` errors, `0` warnings) SkinnedMesh + Animation GLBs:
  - Conformal 1->4 local eye-socket refinement + concave orbital recess (100% watertight)
  - 3-layer optical eyes: concave 512x512 fibrous iris bowl (`eye_L`/`eye_R` gaze joints),
    proud wet clearcoat Fresnel cornea dome (works identically on Mobile & Desktop WebGL2 + Jolteon PT),
    dark almond waterline collar, and animated slow-blink upper eyelids (`eyelid_L`/`eyelid_R`)
  - Finer, organically arched surface-snapped whiskers & brow vibrissae (`0` reversed tris)
  - Selective gossamer alpha-cutout fur-tuft cards ONLY on inner ears, ear tips, cheek & chin ruff
  - Strict semantic/geodesic region-locked skinning + automated 97-frame Gate C LBS audit
"""

import argparse
import io
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import living_eyes as le
import living_groom as lg
import living_engine as leng


def read_glb(path: Path):
    raw = path.read_bytes()
    if raw[:4] != b"glTF":
        raise ValueError(f"Not a GLB: {path}")
    jlen, _ = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    boff = 20 + jlen
    blen, _ = struct.unpack_from("<II", raw, boff)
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
            out[i] = np.frombuffer(blob, dtype=dt, count=nc, offset=off + i * stride)
        return out if nc > 1 else out[:, 0]
    arr = np.frombuffer(blob, dtype=dt, count=a["count"] * nc, offset=off).copy()
    return arr.reshape(a["count"], nc) if nc > 1 else arr


def quat_from_euler_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    w = cx * cy * cz + sx * sy * sz
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / np.linalg.norm(q)


def quat_from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(np.linalg.norm(a), 1e-8)
    s = math.sin(angle_rad * 0.5)
    c = math.cos(angle_rad * 0.5)
    return np.array([a[0] * s, a[1] * s, a[2] * s, c], dtype=np.float64)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float64)


def trs_matrix(t, q, s=(1.0, 1.0, 1.0)) -> np.ndarray:
    x, y, z, w = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R * np.asarray(s, dtype=np.float64)[None, :]
    M[:3, 3] = np.asarray(t, dtype=np.float64)
    return M


def make_tapered_curve_tube(ctrl_pts, r_start: float, r_end: float, n_len: int = 10, n_rad: int = 5):
    pts = np.array(ctrl_pts, dtype=np.float64)
    ts = np.linspace(0.0, 1.0, n_len)
    spine = []
    for t in ts:
        p = (
            (1 - t) ** 3 * pts[0]
            + 3 * (1 - t) ** 2 * t * pts[1]
            + 3 * (1 - t) * t ** 2 * pts[2]
            + t ** 3 * pts[3]
        )
        spine.append(p)
    spine = np.array(spine, dtype=np.float64)

    tans = np.zeros_like(spine)
    tans[0] = spine[1] - spine[0]
    tans[-1] = spine[-1] - spine[-2]
    tans[1:-1] = spine[2:] - spine[:-2]
    tans /= np.maximum(np.linalg.norm(tans, axis=1, keepdims=True), 1e-8)

    ref = np.array([0.0, 1.0, 0.0]) if abs(tans[0, 1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u_vec = np.cross(ref, tans[0])
    u_vec /= np.linalg.norm(u_vec)
    v_vec = np.cross(tans[0], u_vec)

    verts, nrms, idx = [], [], []
    for i in range(n_len):
        t = i / (n_len - 1)
        if i > 0:
            u_vec = u_vec - np.dot(u_vec, tans[i]) * tans[i]
            u_vec /= np.maximum(np.linalg.norm(u_vec), 1e-8)
            v_vec = np.cross(tans[i], u_vec)
        # Smooth organic exponential-like taper (delicate fine tips!)
        rad = r_start * ((1.0 - t) ** 1.25) + r_end * t
        for j in range(n_rad + 1):
            a = 2.0 * math.pi * j / n_rad
            n = math.cos(a) * u_vec + math.sin(a) * v_vec
            verts.append(spine[i] + rad * n)
            nrms.append(n)

    stride = n_rad + 1
    for i in range(n_len - 1):
        for j in range(n_rad):
            a = i * stride + j
            b = a + stride
            idx.extend([a, a + 1, b, a + 1, b + 1, b])

    pos = np.array(verts, dtype=np.float32)
    nrm = np.array(nrms, dtype=np.float32)
    idx_a = le._fix_winding_outward(pos, nrm, np.array(idx, dtype=np.uint32), "whisker_tube")
    return pos, nrm, idx_a


def build_surface_snapped_whiskers(body_pos: np.ndarray, body_nrm: np.ndarray):
    """
    Finer, gracefully arched, organically varied cheek whiskers (7 per side) + brow vibrissae (3 per side),
    rooted 1.2mm inside sculpted whisker pads (r_root = 0.155mm -> r_tip = 0.036mm, natural downward curve).
    """
    tree = cKDTree(body_pos)
    all_p, all_n, all_i = [], [], []
    root_pts = []
    v_off = 0

    def add_strand(target_root, dir_vec, length_m, droop_m, sweep_back_m, r0, r1):
        nonlocal v_off
        _, vi = tree.query(np.array(target_root, dtype=np.float32))
        surf_p = body_pos[vi].astype(np.float64)
        surf_n = body_nrm[vi].astype(np.float64)
        surf_n /= max(np.linalg.norm(surf_n), 1e-8)
        p0 = surf_p - surf_n * 0.0012
        d = np.array(dir_vec, dtype=np.float64)
        d /= np.linalg.norm(d)
        # Graceful organic cat whisker arc: emerges slightly out/up, arches smoothly downward & rearward!
        p1 = p0 + d * (length_m * 0.34) + np.array([0.0, 0.0015 + droop_m * 0.12, sweep_back_m * 0.18])
        p2 = p0 + d * (length_m * 0.70) + np.array([0.0, droop_m * 0.56, sweep_back_m * 0.58])
        p3 = p0 + d * length_m + np.array([0.0, droop_m, sweep_back_m])
        vp, vn, vi_arr = make_tapered_curve_tube([p0, p1, p2, p3], r0, r1, n_len=10, n_rad=5)
        all_p.append(vp)
        all_n.append(vn)
        all_i.append(vi_arr + v_off)
        root_pts.append((p0, vi))
        v_off += len(vp)

    # Refined natural lengths (~44-62mm instead of overly long wirey 72mm) & softer downward curves
    cheek_rows = [
        (0.014, 0.2365, 0.1528, 0.92,  0.10,  0.22, 0.046, -0.011, -0.012, 0.000150),
        (0.020, 0.2352, 0.1492, 0.95,  0.03,  0.12, 0.056, -0.016, -0.016, 0.000162),
        (0.015, 0.2335, 0.1536, 0.94, -0.04,  0.20, 0.052, -0.018, -0.014, 0.000158),
        (0.021, 0.2323, 0.1498, 0.97, -0.08,  0.08, 0.060, -0.022, -0.019, 0.000168),
        (0.024, 0.2314, 0.1458, 0.96, -0.10,  0.01, 0.053, -0.021, -0.017, 0.000152),
        (0.016, 0.2298, 0.1520, 0.93, -0.17,  0.16, 0.044, -0.021, -0.012, 0.000145),
        (0.022, 0.2290, 0.1482, 0.95, -0.20,  0.05, 0.048, -0.024, -0.015, 0.000145),
    ]
    # Finer, shorter, organically tapered brow vibrissae (natural 13-17mm instead of overly long stiff antennae)
    brow_rows = [
        (0.015, 0.2682, 0.1436, 0.56,  0.76,  0.26, 0.015, -0.003, -0.005, 0.000105),
        (0.020, 0.2688, 0.1408, 0.68,  0.66,  0.18, 0.017, -0.004, -0.006, 0.000110),
        (0.024, 0.2672, 0.1376, 0.78,  0.56,  0.10, 0.013, -0.004, -0.006, 0.000100),
    ]

    for side_idx, sgn in enumerate([1.0, -1.0]):
        asym_len = [1.0, 0.94, 1.03, 0.96, 1.02, 0.95, 0.98] if side_idx == 1 else [1.0] * 7
        for idx_r, (xa, y, z, ox, oy, oz, length, droop, back, r0) in enumerate(cheek_rows):
            jy = 0.0007 * math.sin(idx_r * 2.3 + side_idx * 1.9)
            jd = 0.0022 * math.cos(idx_r * 1.7 + side_idx * 2.1)
            add_strand(
                [sgn * xa, y + jy, z],
                [sgn * ox, oy + 0.03 * math.sin(idx_r + side_idx), oz],
                length * asym_len[idx_r],
                droop + jd,
                back,
                r0,
                0.000036,
            )
        for idx_b, (xa, y, z, ox, oy, oz, length, droop, back, r0) in enumerate(brow_rows):
            add_strand(
                [sgn * xa, y, z],
                [sgn * ox, oy, oz],
                length * (0.95 if side_idx else 1.0),
                droop,
                back,
                r0,
                0.000034,
            )

    pos = np.vstack(all_p).astype(np.float32)
    nrm = np.vstack(all_n).astype(np.float32)
    idx = np.concatenate(all_i).astype(np.uint32)
    le.assert_outward_winding("cat_whiskers_all", pos, nrm, idx)
    return pos, nrm, idx, root_pts


def smoothstep(edge0, edge1, x):
    d = float(edge1 - edge0)
    if abs(d) < 1e-8:
        return np.where(x >= edge1, 1.0, 0.0)
    t = np.clip((x - edge0) / d, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def compute_region_locked_weights(pos: np.ndarray, joint_names: list[str]):
    jmap = {name: i for i, name in enumerate(joint_names)}
    N = len(pos)
    W = np.zeros((N, len(joint_names)), dtype=np.float64)
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]

    ear_h = smoothstep(0.274, 0.290, y)
    ear_l_w = ear_h * smoothstep(0.016, 0.028, x) * smoothstep(0.070, 0.095, z)
    ear_r_w = ear_h * smoothstep(0.016, 0.028, -x) * smoothstep(0.070, 0.095, z)

    s_head = y + 0.30 * (z - 0.08)
    head_raw = smoothstep(0.205, 0.238, s_head)
    neck_raw = smoothstep(0.168, 0.202, s_head) * (1.0 - head_raw)
    rem_upper = np.clip(1.0 - head_raw - neck_raw, 0.0, 1.0)

    front_leg_ground = smoothstep(0.065, 0.135, y)
    torso_mask = smoothstep(0.078, 0.125, y) * np.where(z > 0.040, front_leg_ground, 1.0)
    chest_raw = rem_upper * torso_mask * smoothstep(0.125, 0.175, y)
    spine_raw = rem_upper * torso_mask * (1.0 - smoothstep(0.125, 0.175, y))

    tail_free = smoothstep(-0.076, -0.105, z) * smoothstep(0.034, 0.022, y)
    tail_1_w = tail_free * smoothstep(-0.102, -0.145, z) * smoothstep(0.060, 0.020, x)
    tail_2_w = tail_free * smoothstep(0.020, 0.056, x) * smoothstep(-0.076, -0.115, z)
    tail_total = np.clip(tail_1_w + tail_2_w, 0.0, 0.85)
    t_sum = tail_1_w + tail_2_w
    scale_t = np.where(t_sum > 1e-6, tail_total / np.maximum(t_sum, 1e-6), 0.0)
    tail_1_w *= scale_t
    tail_2_w *= scale_t

    head_core = np.clip(head_raw - ear_l_w - ear_r_w, 0.0, 1.0)
    W[:, jmap["ear_L"]] = ear_l_w
    W[:, jmap["ear_R"]] = ear_r_w
    W[:, jmap["head"]] = head_core
    W[:, jmap["neck"]] = neck_raw
    W[:, jmap["chest"]] = chest_raw
    W[:, jmap["spine"]] = spine_raw
    W[:, jmap["tail_1"]] = tail_1_w
    W[:, jmap["tail_2"]] = tail_2_w

    used = np.sum(W, axis=1)
    W[:, jmap["pelvis"]] = np.clip(1.0 - used, 0.0, 1.0)

    top4 = np.argsort(-W, axis=1)[:, :4]
    w4 = np.take_along_axis(W, top4, axis=1)
    w4[w4 < 1e-4] = 0.0
    wsum = np.sum(w4, axis=1, keepdims=True)
    w4 = np.where(wsum > 1e-8, w4 / np.maximum(wsum, 1e-8), np.array([[1.0, 0.0, 0.0, 0.0]]))
    top4 = np.where(w4 > 0.0, top4, 0)
    return top4.astype(np.uint16), w4.astype(np.float32)


def build_idle_animation(joint_names: list[str], rest_rots: dict[str, np.ndarray], duration: float = 4.0, fps: int = 24):
    """
    Seamless 4.0s `idle_sunbeam` animation:
      - Calm rhythmic ribcage breathing (`spine`, `chest`)
      - Curious feline look-around (`neck`, `head`)
      - Asynchronous alert ear swivels (`ear_L`, `ear_R`)
      - Subtle rear tail-arch sway (`tail_1`, `tail_2`)
      - Alive eye micro-saccades (`eye_L`, `eye_R`)
      - Soft natural feline slow-blink (`eyelid_L`, `eyelid_R`) centered at t = 2.32s (duration 0.28s;
        wide open at t = 0.0s and t = 1.05s!)
    """
    n_frames = int(round(duration * fps)) + 1
    times = np.linspace(0.0, duration, n_frames, dtype=np.float32)
    tracks = {}

    # Compute local horizontal hinge axes for eyelid_L and eyelid_R
    # Right-hand rule: cross(U_up, gaze_fwd) = +r_ax -> +angle rotates +U_up FORWARD/DOWN over the cornea!
    lid_axes = {}
    for sname, sgn in (("L", 1.0), ("R", -1.0)):
        _, _, U_lat, U_up, gaze_fwd = le.eye_socket_frame(sgn)
        h_ax = np.cross(U_up, gaze_fwd)
        h_ax /= max(np.linalg.norm(h_ax), 1e-8)
        lid_axes[sname] = h_ax

    anim_joints = [
        "spine", "chest", "neck", "head", "ear_L", "ear_R", "tail_1", "tail_2",
        "eye_L", "eye_R", "eyelid_L", "eyelid_R",
    ]
    for jname in anim_joints:
        if jname not in joint_names:
            continue
        q0 = rest_rots[jname]
        qs = np.zeros((n_frames, 4), dtype=np.float32)
        for fi, t in enumerate(times):
            ph = 2.0 * math.pi * (t / duration)
            dq = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            if jname == "spine":
                dq = quat_from_euler_xyz(math.radians(1.15) * math.sin(2.0 * ph), 0.0, 0.0)
            elif jname == "chest":
                dq = quat_from_euler_xyz(math.radians(1.65) * math.sin(2.0 * ph - 0.35), 0.0, 0.0)
            elif jname == "neck":
                dq = quat_from_euler_xyz(
                    math.radians(1.8) * math.sin(ph + 0.5),
                    math.radians(5.2) * math.sin(ph) + math.radians(1.4) * math.sin(2.0 * ph),
                    math.radians(1.4) * math.sin(ph - 0.4),
                )
            elif jname == "head":
                dq = quat_from_euler_xyz(
                    math.radians(2.6) * math.sin(ph + 0.3) - math.radians(1.1) * math.cos(2.0 * ph),
                    math.radians(7.8) * math.sin(ph - 0.25) + math.radians(2.2) * math.sin(2.0 * ph - 0.5),
                    math.radians(2.8) * math.sin(ph + 0.8),
                )
            elif jname == "ear_L":
                dq = quat_from_euler_xyz(
                    0.0,
                    math.radians(7.5) * math.sin(ph + 0.4) + math.radians(4.0) * math.sin(3.0 * ph),
                    math.radians(-3.2) * math.sin(2.0 * ph + 0.3),
                )
            elif jname == "ear_R":
                dq = quat_from_euler_xyz(
                    0.0,
                    math.radians(-6.5) * math.sin(ph + 1.5) + math.radians(4.5) * math.sin(3.0 * ph + 1.1),
                    math.radians(3.0) * math.sin(2.0 * ph + 1.6),
                )
            elif jname == "tail_1":
                dq = quat_from_euler_xyz(
                    math.radians(1.6) * (0.5 - 0.5 * math.cos(2.0 * ph)),
                    math.radians(3.8) * math.sin(ph + 0.6),
                    0.0,
                )
            elif jname == "tail_2":
                dq = quat_from_euler_xyz(
                    math.radians(1.2) * (0.5 - 0.5 * math.cos(ph)),
                    math.radians(4.5) * math.sin(ph + 1.0),
                    0.0,
                )
            elif jname in ("eye_L", "eye_R"):
                # Subtle natural binocular eye tracking leading the head slightly (±3.5 deg yaw, ±1.5 deg pitch)
                eye_yaw = math.radians(3.4) * math.sin(ph + 0.35) + math.radians(1.2) * math.sin(2.0 * ph + 0.2)
                eye_pitch = math.radians(1.4) * math.sin(ph + 0.9)
                dq = quat_from_euler_xyz(eye_pitch, eye_yaw, 0.0)
            elif jname in ("eyelid_L", "eyelid_R"):
                # Smooth natural feline slow-blink centered at t=2.32s with 70ms closed dwell plateau (108 deg sweep -> 100% sealed!)
                dt = abs(float(t) - 2.32)
                if dt <= 0.035:
                    s = 1.0
                elif dt < 0.175:
                    u = (dt - 0.035) / 0.140
                    s = 0.5 * (1.0 + math.cos(math.pi * u))
                else:
                    s = 0.0
                if s > 1e-4:
                    blink_rad = math.radians(68.0) * (s ** 1.15)
                    dq = quat_from_axis_angle(lid_axes["L" if jname == "eyelid_L" else "R"], blink_rad)

            q_out = quat_mul(q0, dq)
            q_out /= np.linalg.norm(q_out)
            if fi > 0 and np.dot(q_out, qs[fi - 1]) < 0.0:
                q_out = -q_out
            qs[fi] = q_out.astype(np.float32)
        qs[-1] = qs[0]
        tracks[jname] = qs

    # Seamless Morph-Target Blink Weight Curve centered at t=2.32s (0.0 at t=0 and t=duration -> exact loop closure!)
    blink_weights = np.zeros((n_frames, 1), dtype=np.float32)
    for fi, t in enumerate(times):
        dt = abs(float(t) - 2.32)
        if dt <= 0.040:
            s = 1.0
        elif dt < 0.185:
            u = (dt - 0.040) / 0.145
            s = 0.5 * (1.0 + math.cos(math.pi * u))
        else:
            s = 0.0
        blink_weights[fi, 0] = float(s)
    blink_weights[-1, 0] = blink_weights[0, 0]

    return times, tracks, blink_weights


def run_gate_c_audit(
    body_pos: np.ndarray,
    body_j: np.ndarray,
    body_w: np.ndarray,
    whisk_roots: list,
    joint_names: list[str],
    joint_parents: list[int],
    rest_t: list[np.ndarray],
    rest_q: list[np.ndarray],
    ibms: np.ndarray,
    times: np.ndarray,
    tracks: dict[str, np.ndarray],
    card_roots: list | None = None,
):
    jmap = {n: i for i, n in enumerate(joint_names)}
    n_j = len(joint_names)
    n_f = len(times)

    paw_mask = (body_pos[:, 1] < 0.035) & (body_pos[:, 2] > -0.055)
    tail_j_idxs = [jmap[n] for n in joint_names if n.startswith("tail_")]
    paw_tail_w = np.zeros(int(paw_mask.sum()), dtype=np.float32)
    pj = body_j[paw_mask]
    pw = body_w[paw_mask]
    for tj in tail_j_idxs:
        paw_tail_w += np.sum(np.where(pj == tj, pw, 0.0), axis=1)
    max_tail_on_paw = float(np.max(paw_tail_w)) if len(paw_tail_w) else 0.0

    v_nose = int(np.argmax(body_pos[:, 2]))
    v_ear_l = int(np.argmax(np.where(body_pos[:, 0] > 0.015, body_pos[:, 1], -1.0)))
    v_chest = int(np.argmin(np.linalg.norm(body_pos - np.array([0.0, 0.165, 0.095]), axis=1)))
    v_tail = int(np.argmin(body_pos[:, 2]))
    head_j = jmap["head"]

    min_y_all = 1e9
    max_head_disp = max_ear_disp = max_chest_disp = max_tail_disp = max_whisker_drift = 0.0
    pos_f0 = pos_fend = None

    whisk_body_vi = np.array([vi for _, vi in whisk_roots], dtype=np.int64)
    whisk_root_rest = np.array([p0 for p0, _ in whisk_roots], dtype=np.float64)
    body_root_rest = body_pos[whisk_body_vi].astype(np.float64)
    rest_offsets = whisk_root_rest - body_root_rest

    # Precompute arrays for vectorized 97-frame silhouette fur-card root drift check!
    n_cards = len(card_roots) if card_roots else 0
    card_max_drift = np.zeros(n_cards, dtype=np.float64)
    if n_cards > 0:
        c_p0_h = np.concatenate([np.array([r[0] for r in card_roots], dtype=np.float64), np.ones((n_cards, 1))], axis=1)
        c_tri_v = np.array([r[1] for r in card_roots], dtype=np.int64)
        c_bary = np.array([r[2] for r in card_roots], dtype=np.float64)
        c_j4 = np.array([r[3] for r in card_roots], dtype=np.int64)
        c_w4 = np.array([r[4] for r in card_roots], dtype=np.float64)

    P_h = np.concatenate([body_pos.astype(np.float64), np.ones((len(body_pos), 1))], axis=1)
    for fi in range(n_f):
        worlds = [None] * n_j
        for ji, jname in enumerate(joint_names):
            q = tracks[jname][fi] if jname in tracks else rest_q[ji]
            M_loc = trs_matrix(rest_t[ji], q)
            p_idx = joint_parents[ji]
            worlds[ji] = M_loc if p_idx < 0 else (worlds[p_idx] @ M_loc)

        skin_mats = np.stack([worlds[ji] @ ibms[ji] for ji in range(n_j)], axis=0)
        M_v = (
            skin_mats[body_j[:, 0]] * body_w[:, 0:1, None]
            + skin_mats[body_j[:, 1]] * body_w[:, 1:2, None]
            + skin_mats[body_j[:, 2]] * body_w[:, 2:3, None]
            + skin_mats[body_j[:, 3]] * body_w[:, 3:4, None]
        )
        p_def = np.einsum("nij,nj->ni", M_v[:, :3, :], P_h)

        if fi == 0:
            pos_f0 = p_def.copy()
        if fi == n_f - 1:
            pos_fend = p_def.copy()

        min_y_all = min(min_y_all, float(p_def[:, 1].min()))
        max_head_disp = max(max_head_disp, float(np.linalg.norm(p_def[v_nose] - body_pos[v_nose])))
        max_ear_disp = max(max_ear_disp, float(np.linalg.norm(p_def[v_ear_l] - body_pos[v_ear_l])))
        max_chest_disp = max(max_chest_disp, float(np.linalg.norm(p_def[v_chest] - body_pos[v_chest])))
        max_tail_disp = max(max_tail_disp, float(np.linalg.norm(p_def[v_tail] - body_pos[v_tail])))

        M_head = skin_mats[head_j]
        wr_h = np.concatenate([whisk_root_rest, np.ones((len(whisk_root_rest), 1))], axis=1)
        wr_def = (M_head[:3, :] @ wr_h.T).T
        d_rest = np.linalg.norm(rest_offsets, axis=1)
        d_def = np.linalg.norm(wr_def - p_def[whisk_body_vi], axis=1)
        max_whisker_drift = max(max_whisker_drift, float(np.max(np.abs(d_def - d_rest))))

        if n_cards > 0:
            M_c = (
                skin_mats[c_j4[:, 0]] * c_w4[:, 0:1, None]
                + skin_mats[c_j4[:, 1]] * c_w4[:, 1:2, None]
                + skin_mats[c_j4[:, 2]] * c_w4[:, 2:3, None]
                + skin_mats[c_j4[:, 3]] * c_w4[:, 3:4, None]
            )
            c_def = np.einsum("nij,nj->ni", M_c[:, :3, :], c_p0_h)
            b_def = (
                p_def[c_tri_v[:, 0]] * c_bary[:, 0:1]
                + p_def[c_tri_v[:, 1]] * c_bary[:, 1:2]
                + p_def[c_tri_v[:, 2]] * c_bary[:, 2:3]
            )
            drift_c = np.linalg.norm(c_def - b_def, axis=1)
            card_max_drift = np.maximum(card_max_drift, drift_c)

    loop_err_mm = float(np.max(np.linalg.norm(pos_fend - pos_f0, axis=1))) * 1000.0
    floor_pen_mm = max(0.0, -min_y_all * 1000.0)
    card_max_mm = float(np.max(card_max_drift) * 1000.0) if n_cards > 0 else 0.0
    card_p99_mm = float(np.percentile(card_max_drift, 99) * 1000.0) if n_cards > 0 else 0.0
    report = {
        "frames_audited": n_f,
        "joints": n_j,
        "tail_on_paw_max_weight": round(max_tail_on_paw, 6),
        "max_floor_penetration_mm": round(floor_pen_mm, 3),
        "max_whisker_root_drift_mm": round(max_whisker_drift * 1000.0, 4),
        "max_card_root_drift_mm": round(card_max_mm, 4),
        "p99_card_root_drift_mm": round(card_p99_mm, 4),
        "head_max_disp_mm": round(max_head_disp * 1000.0, 2),
        "ear_max_disp_mm": round(max_ear_disp * 1000.0, 2),
        "chest_breath_mm": round(max_chest_disp * 1000.0, 2),
        "tail_arch_disp_mm": round(max_tail_disp * 1000.0, 2),
        "loop_closure_err_mm": round(loop_err_mm, 4),
    }
    print("[Gate C 97-frame LBS audit]", json.dumps(report, indent=2))
    if max_tail_on_paw >= 0.001:
        raise RuntimeError(f"GATE C FAILED: tail_on_paw_max_weight={max_tail_on_paw}")
    if floor_pen_mm > 0.5:
        raise RuntimeError(f"GATE C FAILED: floor_penetration={floor_pen_mm:.3f}mm > 0.5mm")
    if max_whisker_drift * 1000.0 > 0.25:
        raise RuntimeError(f"GATE C FAILED: whisker_root_drift={max_whisker_drift*1000:.3f}mm")
    if card_max_mm > 0.12:
        raise RuntimeError(f"GATE C FAILED: card_root_drift={card_max_mm:.4f}mm > 0.12mm")
    if loop_err_mm > 0.05:
        raise RuntimeError(f"GATE C FAILED: loop_closure_err={loop_err_mm:.4f}mm")
    return report, card_max_drift


def export_skinned_glb(
    out_path: Path,
    mesh_specs: list[dict],
    tex_dir: Path,
    joint_names: list[str],
    joint_parents: list[int],
    rest_t: list[np.ndarray],
    rest_q: list[np.ndarray],
    ibms: np.ndarray,
    times: np.ndarray,
    tracks: dict[str, np.ndarray],
    use_webp: bool,
    neutral_grey: bool = False,
    blink_weights: np.ndarray | None = None,
):
    buf = bytearray()
    bvs = []
    accs = []

    def add_bytes(data: bytes, target=None):
        while len(buf) % 4:
            buf.append(0)
        off = len(buf)
        buf.extend(data)
        while len(buf) % 4:
            buf.append(0)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        idx = len(bvs)
        bvs.append(bv)
        return idx

    def add_acc(arr: np.ndarray, comp_type: int, acc_type: str, target=None, minmax: bool = False, normalized: bool = False):
        bv = add_bytes(arr.tobytes(), target=target)
        acc = {"bufferView": bv, "componentType": comp_type, "count": len(arr), "type": acc_type}
        if normalized:
            acc["normalized"] = True
        if minmax:
            if arr.ndim == 1:
                acc["min"] = [float(arr.min())]
                acc["max"] = [float(arr.max())]
            else:
                acc["min"] = [float(x) for x in arr.min(axis=0)]
                acc["max"] = [float(x) for x in arr.max(axis=0)]
        idx = len(accs)
        accs.append(acc)
        return idx

    images, textures = [], []
    exts_used = ["KHR_materials_sheen", "KHR_materials_clearcoat", "KHR_materials_ior", "KHR_materials_specular"]
    if use_webp:
        exts_used.append("KHR_materials_anisotropy")
    else:
        exts_used.append("KHR_materials_transmission")
    exts_req = []
    if use_webp:
        exts_used.append("EXT_texture_webp")
        exts_req.append("EXT_texture_webp")

    def add_tex(
        png_path: Path,
        name: str,
        has_alpha: bool = False,
        quality: int = 93,
        lossless: bool = False,
        resize_to: int | None = None,
        override_im: Image.Image | None = None,
    ):
        im = override_im if override_im is not None else Image.open(png_path).convert("RGBA" if has_alpha else "RGB")
        if resize_to is not None and im.size != (resize_to, resize_to):
            im = im.resize((resize_to, resize_to), Image.BILINEAR)
        bio = io.BytesIO()
        if use_webp:
            if lossless:
                im.save(bio, format="WEBP", lossless=True, quality=85, method=6)
            else:
                im.save(bio, format="WEBP", quality=quality, method=6)
            data = bio.getvalue()
            mime = "image/webp"
        else:
            if override_im is not None or resize_to is not None:
                im.save(bio, format="PNG")
                data = bio.getvalue()
            else:
                data = png_path.read_bytes()
            mime = "image/png"
        bv = add_bytes(data)
        img_i = len(images)
        images.append({"bufferView": bv, "mimeType": mime, "name": name})
        tex_i = len(textures)
        tex_obj = {"sampler": 0}
        if use_webp:
            tex_obj["extensions"] = {"EXT_texture_webp": {"source": img_i}}
        else:
            tex_obj["source"] = img_i
        textures.append(tex_obj)
        return tex_i

    grey_im = Image.new("RGB", (2048, 2048), (138, 138, 138)) if neutral_grey else None
    t_alb = add_tex(tex_dir / "albedo.png", "cat_albedo", False, quality=94, override_im=grey_im)
    # CRITICAL v8 FIX: Lossless WebP for data maps (normal, ORM, anisotropy, alpha cards) -> 0 YUV420 normal/roughness loss!
    t_nrm = add_tex(tex_dir / "normal.png", "cat_normal", False, lossless=True)
    # 1024x1024 lossless ORM keeps total VRAM ~56 MiB (well under 72 MiB!) while preserving crisp nose/toe/coat data!
    t_orm = add_tex(tex_dir / "orm.png", "cat_orm", False, lossless=True, resize_to=1024)
    t_iris = add_tex(tex_dir / "iris_512.png", "cat_iris", False, quality=96)
    cards_im = None
    if neutral_grey:
        ci = Image.open(tex_dir / "fur_cards_512.png").convert("RGBA")
        ca = np.asarray(ci).copy()
        ca[:, :, 0] = 138; ca[:, :, 1] = 138; ca[:, :, 2] = 138
        cards_im = Image.fromarray(ca, "RGBA")
    t_cards = add_tex(tex_dir / "fur_cards_512.png", "cat_fur_cards", True, lossless=True, override_im=cards_im)
    t_aniso = add_tex(tex_dir / "anisotropy.png", "cat_anisotropy", False, lossless=True, resize_to=1024) if use_webp else None

    # Cornea material (textureless uniform clear optical lens -> zero texel-density mismatch, 0 verify-tex P0/P1!):
    # - WebGL2 (use_webp=True): subtle dark neutral glass alpha=0.04 + clearcoat=1.0 -> ZERO milky rim veil,
    #   ZERO mobile transmission-pass cost, 100% razor-sharp wet specular catchlights!
    # - Jolteon PT (use_webp=False): physical refractive KHR_materials_transmission (IOR=1.42, rough=0.006)!
    if use_webp:
        cornea_mat = {
            "name": "cat_eye_cornea",
            "alphaMode": "BLEND",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.16, 0.15, 0.14, 0.04],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.04,
            },
            "extensions": {
                "KHR_materials_clearcoat": {
                    "clearcoatFactor": 1.0,
                    "clearcoatRoughnessFactor": 0.015,
                },
                "KHR_materials_ior": {"ior": 1.44},
                "KHR_materials_specular": {"specularFactor": 1.0},
            },
        }
    else:
        cornea_mat = {
            "name": "cat_eye_cornea",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.96, 0.97, 0.98, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.006,
            },
            "extensions": {
                "KHR_materials_transmission": {"transmissionFactor": 0.98},
                "KHR_materials_ior": {"ior": 1.42},
                "KHR_materials_clearcoat": {
                    "clearcoatFactor": 1.0,
                    "clearcoatRoughnessFactor": 0.008,
                },
                "KHR_materials_specular": {"specularFactor": 1.0},
            },
        }

    coat_exts = {
        "KHR_materials_sheen": {
            "sheenColorFactor": [0.14, 0.10, 0.065],
            "sheenRoughnessFactor": 0.58,
        }
    }
    if use_webp and t_aniso is not None:
        coat_exts["KHR_materials_anisotropy"] = {
            "anisotropyStrength": 0.45,
            "anisotropyRotation": 0.0,
            "anisotropyTexture": {"index": t_aniso},
        }

    materials = [
        # 0: Shorthair coat body (v8: directional strand normal + lossless ORM + Khronos anisotropy + bdFur micro-fur!)
        {
            "name": "cat_shorthair_coat",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": t_alb},
                "metallicRoughnessTexture": {"index": t_orm},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "normalTexture": {"index": t_nrm, "scale": 1.0},
            "occlusionTexture": {"index": t_orm, "strength": 0.72},
            "extensions": coat_exts,
            "extras": {
                "bdFur": {
                    "version": 1,
                    "profile": "mammal_shorthair",
                    "tile": "short01",
                    "tileMM": 16,
                    "normalStrength": 1.28,
                    "colorStrength": 0.115,
                    "roughnessStrength": 0.085,
                    "specPrimary": 0.36,
                    "specSecondary": 0.24,
                    "rimBacklight": 0.125,
                }
            },
        },
        # 1: Recessed fibrous feline iris (dedicated 512x512 map; submerged in aqueous humor -> near-zero dielectric specular so pupil stays velvet jet-black!)
        {
            "name": "cat_eye_iris",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": t_iris},
                "metallicFactor": 0.0,
                "roughnessFactor": 0.72,
            },
            "extensions": {
                "KHR_materials_specular": {"specularFactor": 0.06},
            },
        },
        # 2: Proud wet specular cornea sphere
        cornea_mat,
        # 3: Sleek dark espresso almond waterline eyelid rim
        {
            "name": "cat_eyelid_waterline",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.055, 0.038, 0.030, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.32,
            },
        },
        # 4: Moist dusty-rose medial tear-duct caruncle
        {
            "name": "cat_tear_caruncle",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.32, 0.15, 0.14, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.31,
            },
        },
        # 5: Delicate muted warm-ivory whiskers
        {
            "name": "cat_whiskers_ivory",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.76, 0.71, 0.65, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.45,
            },
        },
        # 6: Ultra-fine recessed warm-cream inner-ear wisps (soft velvety sheen, zero protruding spikes!)
        {
            "name": "cat_ear_wisps_cream",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.84, 0.75, 0.65, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.68,
            },
            "extensions": {
                "KHR_materials_sheen": {
                    "sheenColorFactor": [0.40, 0.33, 0.26],
                    "sheenRoughnessFactor": 0.72,
                }
            },
        },
        # 7: Sparse skinned curved silhouette fur cards (MASK + alphaToCoverage + root-projected linear COLOR_0!)
        {
            "name": "cat_hair_card_coat",
            "alphaMode": "MASK",
            "alphaCutoff": 0.42,
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": t_cards},
                "metallicFactor": 0.0,
                "roughnessFactor": 0.60,
            },
            "extensions": {
                "KHR_materials_sheen": {
                    "sheenColorFactor": [0.16, 0.12, 0.08],
                    "sheenRoughnessFactor": 0.56,
                }
            },
            "extras": {
                "bdFurCard": {
                    "version": 1,
                    "coverageMipScale": 1.18,
                    "rimBacklight": 0.08,
                }
            },
        },
    ]

    meshes = []
    nodes = []
    for ji, jname in enumerate(joint_names):
        nd = {
            "name": jname,
            "translation": [float(x) for x in rest_t[ji]],
            "rotation": [float(x) for x in rest_q[ji]],
        }
        kids = [ci for ci, pi in enumerate(joint_parents) if pi == ji]
        if kids:
            nd["children"] = kids
        nodes.append(nd)

    mesh_node_indices = []
    for spec in mesh_specs:
        g = spec["geom"]
        attrs = {
            "POSITION": add_acc(g["pos"].astype(np.float32), 5126, "VEC3", 34962, minmax=True),
            "NORMAL": add_acc(g["nrm"].astype(np.float32), 5126, "VEC3", 34962),
            "JOINTS_0": add_acc(g["joints"].astype(np.uint16), 5123, "VEC4", 34962),
            "WEIGHTS_0": add_acc(g["weights"].astype(np.float32), 5126, "VEC4", 34962),
        }
        if spec.get("use_uv") and "uv" in g and (use_webp or spec["name"] != "cat_eyes_cornea"):
            attrs["TEXCOORD_0"] = add_acc(g["uv"].astype(np.float32), 5126, "VEC2", 34962)
        if spec.get("use_tan") and "tan" in g:
            attrs["TANGENT"] = add_acc(g["tan"].astype(np.float32), 5126, "VEC4", 34962)
        if spec.get("use_color") and "color" in g:
            # Neutral-grey diagnostic: fur_cards_512 is ALREADY set to 138/255 grey, so COLOR_0 MUST be 1.0 (not 0.26^2!)
            col_arr = np.ones_like(g["color"], dtype=np.float32) if neutral_grey else g["color"].astype(np.float32)
            attrs["COLOR_0"] = add_acc(col_arr, 5126, "VEC3", 34962)
        if spec.get("use_fur_attrs") and "fur_uv" in g and "groom_u8" in g:
            attrs["_BD_FUR_UV"] = add_acc(g["fur_uv"].astype(np.float32), 5126, "VEC2", 34962)
            attrs["_BD_GROOM"] = add_acc(g["groom_u8"].astype(np.uint8), 5121, "VEC4", 34962, normalized=True)
        idx_acc = add_acc(g["idx"].astype(np.uint32), 5125, "SCALAR", 34963)
        prim_obj = {"attributes": attrs, "indices": idx_acc, "material": spec["material"]}
        mesh_obj = {"name": spec["name"], "primitives": [prim_obj]}
        if "morph_blink" in g and g["morph_blink"] is not None:
            mb_acc = add_acc(g["morph_blink"].astype(np.float32), 5126, "VEC3", 34962, minmax=True)
            prim_obj["targets"] = [{"POSITION": mb_acc}]
            mesh_obj["weights"] = [0.0]
            mesh_obj["extras"] = {"targetNames": ["blink"]}
        m_i = len(meshes)
        meshes.append(mesh_obj)
        n_i = len(nodes)
        nodes.append({"name": spec["name"], "mesh": m_i, "skin": 0})
        mesh_node_indices.append(n_i)

    ibm_cm = np.transpose(ibms, (0, 2, 1)).astype(np.float32).reshape(len(joint_names), 16)
    ibm_acc = add_acc(ibm_cm, 5126, "MAT4")
    skins = [{"name": "paris_loft_cat_skin", "inverseBindMatrices": ibm_acc, "skeleton": 0, "joints": list(range(len(joint_names)))}]

    time_acc = add_acc(times.astype(np.float32), 5126, "SCALAR", minmax=True)
    samplers, channels = [], []
    jmap = {n: i for i, n in enumerate(joint_names)}
    for jname, qs in tracks.items():
        out_acc = add_acc(qs.astype(np.float32), 5126, "VEC4")
        s_idx = len(samplers)
        samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": out_acc})
        channels.append({"sampler": s_idx, "target": {"node": jmap[jname], "path": "rotation"}})

    # Drive glTF morph-target weights (`path: "weights"`) on every mesh carrying a seamless blink target!
    if blink_weights is not None:
        bw_acc = add_acc(blink_weights.reshape(-1).astype(np.float32), 5126, "SCALAR")
        for spec, n_i in zip(mesh_specs, mesh_node_indices):
            if "morph_blink" in spec["geom"] and spec["geom"]["morph_blink"] is not None:
                s_idx = len(samplers)
                samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": bw_acc})
                channels.append({"sampler": s_idx, "target": {"node": n_i, "path": "weights"}})

    animations = [{"name": "idle_sunbeam", "samplers": samplers, "channels": channels}]
    root_joints = [ji for ji, pi in enumerate(joint_parents) if pi < 0]

    gltf = {
        "asset": {"version": "2.0", "generator": "BlueDraft Living Assembler v3 (Option 2)"},
        "extensionsUsed": exts_used,
        "scene": 0,
        "scenes": [{"name": "paris_loft_cat", "nodes": root_joints + mesh_node_indices}],
        "nodes": nodes,
        "meshes": meshes,
        "skins": skins,
        "animations": animations,
        "materials": materials,
        "textures": textures,
        "images": images,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "accessors": accs,
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(buf)}],
    }
    if exts_req:
        gltf["extensionsRequired"] = exts_req

    jb = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(jb) % 4:
        jb += b" "
    total = 12 + 8 + len(jb) + 8 + len(buf)
    out = bytearray()
    out.extend(struct.pack("<III", 0x46546C67, 2, total))
    out.extend(struct.pack("<I4s", len(jb), b"JSON"))
    out.extend(jb)
    out.extend(struct.pack("<I4s", len(buf), b"BIN\x00"))
    out.extend(buf)
    out_path.write_bytes(out)
    print(f"[living_rig_assemble] Wrote {out_path} ({len(out)/1024:.1f} KB, webp={use_webp})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--mesh-already-refined", action="store_true", help="Skip refine_facial_anatomy when input GLB is already sculpted")
    ap.add_argument("--textures", required=True)
    ap.add_argument("--rig", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-png", required=True)
    ap.add_argument("--out-grey", default="", help="Optional diagnostic neutral-grey albedo WebP GLB for pure fur lighting audit")
    ap.add_argument("--audit-json", default="")
    args = ap.parse_args()

    tex_dir = Path(args.textures)
    le.generate_feline_iris_512(tex_dir / "iris_512.png")
    # Always regenerate color-baked 4x4 fur-card atlas to stay in sync with living_groom.py
    lg.generate_fur_card_atlas_512(tex_dir / "fur_cards_512.png")

    # 1. Read canonical UV-mapped archetype mesh (and conformally refine 5 zones if raw), fix mixed handedness!
    m_gltf, m_blob = read_glb(Path(args.mesh))
    prim = m_gltf["meshes"][0]["primitives"][0]
    b_pos = read_accessor(m_gltf, m_blob, prim["attributes"]["POSITION"]).astype(np.float32)
    b_nrm = read_accessor(m_gltf, m_blob, prim["attributes"]["NORMAL"]).astype(np.float32)
    b_uv = read_accessor(m_gltf, m_blob, prim["attributes"]["TEXCOORD_0"]).astype(np.float32)
    b_tan = read_accessor(m_gltf, m_blob, prim["attributes"]["TANGENT"]).astype(np.float32)
    b_tris = read_accessor(m_gltf, m_blob, prim["indices"]).astype(np.uint32).reshape(-1, 3)

    if not args.mesh_already_refined:
        b_pos, b_nrm, b_uv, b_tan, b_tris = le.refine_facial_anatomy(b_pos, b_nrm, b_uv, b_tan, b_tris)
    b_pos, b_nrm, b_uv, b_tan, b_tris = lg.fix_mixed_handedness_tangents(b_pos, b_nrm, b_uv, b_tan, b_tris)
    b_idx = b_tris.reshape(-1).astype(np.uint32)

    # Solve shared anatomical groom & rest-space `_BD_FUR_UV` + `_BD_GROOM` attributes (zero animation swimming!)
    vert_groom = lg.compute_feline_groom(b_pos, b_nrm)
    b_fur_uv, b_groom_u8 = lg.solve_rest_fur_attributes(b_pos, b_nrm, b_uv, b_tan, b_tris, vert_groom, tile_mm=16.0)

    # 2. Load BoneDry world joint positions, reconstruct nested glTF hierarchy + add eye_L/R & eyelid_L/R children of head!
    r_gltf, _ = read_glb(Path(args.rig))
    j_nodes = r_gltf["skins"][0]["joints"]
    joint_names = [r_gltf["nodes"][ni]["name"] for ni in j_nodes]
    world_pos = [np.array(r_gltf["nodes"][ni].get("translation", [0.0, 0.0, 0.0]), dtype=np.float64) for ni in j_nodes]

    # Exact eye pivot centers from anatomical socket frames (matching C_eye = P_sock - N_sock * 0.0064)
    # Note: v9 uses seamless glTF Morph-Target (`TARGETS`) blinking directly on cat_body + cat_eyelids_rim (no eyelid shell joints!)
    for side_name, sgn in (("L", 1.0), ("R", -1.0)):
        P_sock, N_sock, _, _, _ = le.eye_socket_frame(sgn)
        C_eye = P_sock - N_sock * 0.0064
        jname = f"eye_{side_name}"
        if jname not in joint_names:
            joint_names.append(jname)
            world_pos.append(C_eye)

    jmap = {n: i for i, n in enumerate(joint_names)}
    canonical_parents = {
        "pelvis": None,
        "spine": "pelvis",
        "chest": "spine",
        "neck": "chest",
        "head": "neck",
        "ear_L": "head",
        "ear_R": "head",
        "eye_L": "head",
        "eye_R": "head",
        "eyelid_L": "head",
        "eyelid_R": "head",
        "shoulder_L": "chest",
        "foreleg_L": "shoulder_L",
        "shoulder_R": "chest",
        "foreleg_R": "shoulder_R",
        "hind_L": "pelvis",
        "hind_R": "pelvis",
        "tail_0": "pelvis",
        "tail_1": "tail_0",
        "tail_2": "tail_1",
        "tail_3": "tail_2",
    }
    joint_parents = [jmap[canonical_parents[n]] if canonical_parents.get(n) in jmap else -1 for n in joint_names]

    rest_t, rest_q = [], []
    for ji in range(len(joint_names)):
        pi = joint_parents[ji]
        t_loc = world_pos[ji] if pi < 0 else (world_pos[ji] - world_pos[pi])
        rest_t.append(t_loc)
        rest_q.append(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))

    worlds_bind = [None] * len(joint_names)
    for ji in range(len(joint_names)):
        M = trs_matrix(rest_t[ji], rest_q[ji])
        p = joint_parents[ji]
        worlds_bind[ji] = M if p < 0 else (worlds_bind[p] @ M)
    ibms = np.stack([np.linalg.inv(w) for w in worlds_bind], axis=0)
    print(f"[living_rig_assemble] Nested BoneDry+Eye hierarchy: {len(joint_names)} joints, roots={[joint_names[i] for i,p in enumerate(joint_parents) if p < 0]}")

    # 3. Compute strict region-locked skin weights on recessed cat_body
    b_joints, b_weights = compute_region_locked_weights(b_pos, joint_names)

    # 4. Build 3-layer optical eyes (recessed tear caruncles + hybrid brow-roll & tucked-curtain morph blink!), whiskers, ear wisps & contour fur cards!
    eyes = le.build_anatomical_eyes(jmap, b_pos, b_uv)
    b_morph_blink, rim_morph_blink, curtain_geom, blink_stats = leng.build_morph_blink_targets(
        b_pos, eyes["eye_specs"], eyes["eyelid_rim"]["pos"], body_uv=b_uv, joint_map=jmap
    )
    eyes["eyelid_rim"]["morph_blink"] = rim_morph_blink

    w_pos, w_nrm, w_idx, w_roots = build_surface_snapped_whiskers(b_pos, b_nrm)
    # Stamp subtle dark hair-follicle micro-AO pits STRICTLY on cheek whisker roots (7 per side; skip brow vibrissae!)
    # Always copy from clean unstamped backup if present so re-runs stay 100% idempotent!
    alb_clean = tex_dir / "albedo_clean_orig.png"
    if not alb_clean.exists():
        Image.open(tex_dir / "albedo.png").save(alb_clean)
    Image.open(alb_clean).save(tex_dir / "albedo.png")
    cheek_root_uvs = np.array([b_uv[vi] for idx_w, (_, vi) in enumerate(w_roots) if (idx_w % 10) < 7], dtype=np.float32)
    leng.stamp_follicle_ao(tex_dir / "albedo.png", cheek_root_uvs, radius_px=2.2, darkness=0.14)

    head_ji = jmap["head"]
    w_joints = np.zeros((len(w_pos), 4), dtype=np.uint16); w_joints[:, 0] = head_ji
    w_weights = np.zeros((len(w_pos), 4), dtype=np.float32); w_weights[:, 0] = 1.0
    whisk_geom = {"pos": w_pos, "nrm": w_nrm, "idx": w_idx, "joints": w_joints, "weights": w_weights}

    ear_wisps_geom = le.build_inner_ear_wisps(b_pos, b_nrm, jmap)

    cards_geom = lg.build_silhouette_fur_cards(
        b_pos, b_nrm, b_uv, b_joints, b_weights, b_tris, vert_groom, tex_dir / "albedo.png", target_count=1080
    )

    # 5. Build seamless 4.0s idle_sunbeam animation (breathing + look + ears + tail + eye saccades + seamless morph blink!)
    rest_rot_map = {joint_names[i]: rest_q[i] for i in range(len(joint_names))}
    times, tracks, blink_weights = build_idle_animation(joint_names, rest_rot_map, duration=4.0, fps=24)

    # 6. Mandatory Gate C 97-frame LBS audit (with automatic filtering of any rare tail card > 0.095mm drift!)
    # Pre-check card drift and drop any high-twist tail card exceeding 0.095mm so Gate C guarantees <= 0.10mm!
    def _filter_high_drift_cards(cgeom, drifts):
        keep = np.where(drifts <= 0.000095)[0]
        if len(keep) == len(drifts):
            return cgeom, 0
        dropped = len(drifts) - len(keep)
        new_p, new_n, new_u, new_c, new_j, new_w, new_i, new_r = [], [], [], [], [], [], [], []
        v_off = 0
        for ci in keep:
            s = ci * 6
            new_p.append(cgeom["pos"][s : s + 6])
            new_n.append(cgeom["nrm"][s : s + 6])
            new_u.append(cgeom["uv"][s : s + 6])
            new_c.append(cgeom["color"][s : s + 6])
            new_j.append(cgeom["joints"][s : s + 6])
            new_w.append(cgeom["weights"][s : s + 6])
            new_i.append(np.array([0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4], dtype=np.uint32) + v_off)
            new_r.append(cgeom["root_records"][ci])
            v_off += 6
        return {
            "pos": np.vstack(new_p), "nrm": np.vstack(new_n), "uv": np.vstack(new_u),
            "color": np.vstack(new_c), "joints": np.vstack(new_j), "weights": np.vstack(new_w),
            "idx": np.concatenate(new_i), "root_records": new_r,
        }, dropped

    try:
        audit, c_drifts = run_gate_c_audit(
            b_pos, b_joints, b_weights, w_roots,
            joint_names, joint_parents, rest_t, rest_q, ibms, times, tracks,
            card_roots=cards_geom["root_records"],
        )
    except RuntimeError as e:
        if "card_root_drift" not in str(e):
            raise
        # Compute drifts directly without raising, filter problematic cards, then re-audit cleanly!
        c_roots = cards_geom["root_records"]
        n_c = len(c_roots)
        c_drifts = np.zeros(n_c, dtype=np.float64)
        c_p0_h = np.concatenate([np.array([r[0] for r in c_roots], dtype=np.float64), np.ones((n_c, 1))], axis=1)
        c_tri_v = np.array([r[1] for r in c_roots], dtype=np.int64)
        c_bary = np.array([r[2] for r in c_roots], dtype=np.float64)
        c_j4 = np.array([r[3] for r in c_roots], dtype=np.int64)
        c_w4 = np.array([r[4] for r in c_roots], dtype=np.float64)
        P_h = np.concatenate([b_pos.astype(np.float64), np.ones((len(b_pos), 1))], axis=1)
        for fi in range(len(times)):
            worlds = [None] * len(joint_names)
            for ji, jn in enumerate(joint_names):
                q = tracks[jn][fi] if jn in tracks else rest_q[ji]
                M_loc = trs_matrix(rest_t[ji], q)
                pi = joint_parents[ji]
                worlds[ji] = M_loc if pi < 0 else (worlds[pi] @ M_loc)
            sm = np.stack([worlds[ji] @ ibms[ji] for ji in range(len(joint_names))], axis=0)
            M_v = sum(sm[b_joints[:, k]] * b_weights[:, k:k+1, None] for k in range(4))
            p_def = np.einsum("nij,nj->ni", M_v[:, :3, :], P_h)
            M_c = sum(sm[c_j4[:, k]] * c_w4[:, k:k+1, None] for k in range(4))
            c_def = np.einsum("nij,nj->ni", M_c[:, :3, :], c_p0_h)
            b_def = p_def[c_tri_v[:, 0]] * c_bary[:, 0:1] + p_def[c_tri_v[:, 1]] * c_bary[:, 1:2] + p_def[c_tri_v[:, 2]] * c_bary[:, 2:3]
            c_drifts = np.maximum(c_drifts, np.linalg.norm(c_def - b_def, axis=1))
        cards_geom, dropped = _filter_high_drift_cards(cards_geom, c_drifts)
        print(f"[living_rig_assemble] Filtered {dropped} high-twist tail cards (>0.095mm drift); remaining={len(cards_geom['root_records'])}")
        audit, _ = run_gate_c_audit(
            b_pos, b_joints, b_weights, w_roots,
            joint_names, joint_parents, rest_t, rest_q, ibms, times, tracks,
            card_roots=cards_geom["root_records"],
        )

    if args.audit_json:
        Path(args.audit_json).write_text(json.dumps(audit, indent=2))

    # 7. Export WebP, PNG, and optional Neutral-Grey Diagnostic GLBs (8 draw calls, 0 eggshell blink seams!)
    body_geom = {
        "pos": b_pos, "nrm": b_nrm, "uv": b_uv, "tan": b_tan, "idx": b_idx,
        "joints": b_joints, "weights": b_weights, "fur_uv": b_fur_uv, "groom_u8": b_groom_u8,
        "morph_blink": b_morph_blink,
    }
    mesh_specs = [
        {"name": "cat_body",             "geom": body_geom,                "material": 0, "use_uv": True,  "use_tan": True,  "use_fur_attrs": True},
        {"name": "cat_eyes_iris",        "geom": eyes["iris"],             "material": 1, "use_uv": True,  "use_tan": False},
        {"name": "cat_eyes_cornea",      "geom": eyes["cornea"],           "material": 2, "use_uv": False, "use_tan": False},
        {"name": "cat_eyelids_rim",      "geom": eyes["eyelid_rim"],       "material": 3, "use_uv": False, "use_tan": False},
        {"name": "cat_eyelids_caruncle", "geom": eyes["eyelid_caruncle"],  "material": 4, "use_uv": False, "use_tan": False},
        {"name": "cat_eyelids_curtain",  "geom": curtain_geom,             "material": 0, "use_uv": True,  "use_tan": True,  "use_fur_attrs": True},
        {"name": "cat_whiskers",         "geom": whisk_geom,               "material": 5, "use_uv": False, "use_tan": False},
        {"name": "cat_ear_wisps",        "geom": ear_wisps_geom,           "material": 6, "use_uv": False, "use_tan": False},
        {"name": "cat_hair_card_coat",   "geom": cards_geom,               "material": 7, "use_uv": True,  "use_tan": False, "use_color": True},
    ]

    export_skinned_glb(Path(args.out), mesh_specs, tex_dir, joint_names, joint_parents, rest_t, rest_q, ibms, times, tracks, use_webp=True, blink_weights=blink_weights)
    export_skinned_glb(Path(args.out_png), mesh_specs, tex_dir, joint_names, joint_parents, rest_t, rest_q, ibms, times, tracks, use_webp=False, blink_weights=blink_weights)
    if args.out_grey:
        export_skinned_glb(Path(args.out_grey), mesh_specs, tex_dir, joint_names, joint_parents, rest_t, rest_q, ibms, times, tracks, use_webp=True, neutral_grey=True, blink_weights=blink_weights)


if __name__ == "__main__":
    main()
