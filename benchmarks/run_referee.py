#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 RustEDA contributors
"""Clean-room black-box external 3D EM referee runner (AWS Palace + Gmsh).

Reads a canonical `rustemx.scene.v1` JSON, generates a conformal 3D tetrahedral
mesh via black-box `gmsh`, invokes black-box AWS `palace` (`$RUSTEMX_PALACE` or
`palace` on `$PATH`), converts `port-S.csv` to Touchstone `.sNp`, and records
same-host wall-clock time, peak RSS, and physical invariant checks.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

NM_TO_M = 1.0e-9


def find_palace() -> str:
    env = os.environ.get("RUSTEMX_PALACE", "").strip()
    if env and Path(env).is_file():
        return env
    found = shutil.which("palace")
    if found:
        return found
    # Relative local tool install inside superproject .work (no hardcoded user paths)
    repo_root = Path(__file__).resolve().parents[3]
    local = repo_root / ".work/referee-tools/palace/bin/palace"
    if local.is_file():
        return str(local)
    raise FileNotFoundError(
        "AWS Palace binary not found. Set $RUSTEMX_PALACE or place `palace` on $PATH."
    )


def find_gmsh() -> str:
    found = shutil.which("gmsh")
    if not found:
        raise FileNotFoundError("gmsh binary not found on $PATH.")
    return found


def eval_eps_r_and_tand(model: dict, freq_hz: float) -> tuple[float, float, float]:
    kind = model.get("kind", "constant")
    if kind == "constant":
        return (
            float(model.get("eps_r", 1.0)),
            float(model.get("tan_delta", 0.0)),
            float(model.get("sigma_s_per_m", 0.0)),
        )
    if kind == "djordjevic_sarkar":
        eps_ref = float(model["eps_r_ref"])
        td_ref = float(model["tan_delta_ref"])
        f_ref = float(model["f_ref_hz"])
        f_lo = float(model.get("f_low_hz", 1e4))
        f_hi = float(model.get("f_high_hz", 1e12))
        sigma = float(model.get("sigma_s_per_m", 0.0))
        if td_ref == 0.0:
            return eps_ref, 0.0, sigma
        denom = math.log(f_hi / f_lo)

        def kern(f: float) -> tuple[float, float]:
            re = 0.5 * math.log((f_hi * f_hi + f * f) / (f_lo * f_lo + f * f)) / denom
            im = (math.atan(f / f_hi) - math.atan(f / f_lo)) / denom
            return re, im

        lr, li = kern(f_ref)
        de = (eps_ref * td_ref) / max(-li, 1e-30)
        e_inf = eps_ref - de * lr
        fr, fi = kern(max(freq_hz, 1.0))
        eps_r = e_inf + de * fr
        tand = max(0.0, (-de * fi) / max(eps_r, 1.0))
        return eps_r, tand, sigma
    return 1.0, 0.0, 0.0


def build_gmsh_and_palace(
    scene: dict,
    work_dir: Path,
    f_start_ghz: float,
    f_stop_ghz: float,
    n_samples: int,
    mesh_scale: float = 1.0,
    order: int = 1,
) -> tuple[Path, Path]:
    stack = scene["stackup"]
    is_ic = stack["domain"] == "ic"
    # Choose OpenCASCADE modeling unit L0: 1 um for IC, 1 mm for PCB.
    l0_m = 1.0e-6 if is_ic else 1.0e-3
    nm_to_u = NM_TO_M / l0_m

    # Compute horizontal bounding box of all conductors + ports
    xs: list[float] = []
    ys: list[float] = []
    for c in scene["conductors"]:
        for pt in c["polygon"]["outer"]:
            xs.append(pt["x"] * nm_to_u)
            ys.append(pt["y"] * nm_to_u)
    for p in scene["ports"]:
        xs.append(p["positive"]["center_nm"]["x"] * nm_to_u)
        ys.append(p["positive"]["center_nm"]["y"] * nm_to_u)

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    span_x = max(x_max - x_min, 1e-3)
    span_y = max(y_max - y_min, 1e-3)
    span = max(span_x, span_y)

    # Detect clean single-conductor 2-port microstrip over PEC (ports flush on x_min and x_max
    # propagating along -X / +X with ONLY ONE non-bottom conductor crossing the port plane!)
    # Multi-conductor CPW/GCPW/4L transitions MUST use LumpedPorts so Mode 1 isn't a slotline mode.
    bottom_is_pec_pre = stack.get("bottom_boundary") == "perfect_electric_conductor"
    use_waveports = False
    if bottom_is_pec_pre and len(scene["ports"]) == 2 and not scene.get("vias"):
        p1, p2 = scene["ports"][0], scene["ports"][1]
        x1 = p1["positive"]["center_nm"]["x"] * nm_to_u
        x2 = p2["positive"]["center_nm"]["x"] * nm_to_u
        c1 = math.cos(math.radians(float(p1["positive"].get("direction_deg", 0.0))))
        c2 = math.cos(math.radians(float(p2["positive"].get("direction_deg", 0.0))))
        non_bot_conds = [
            c for c in scene["conductors"]
            if next((cl["z_bottom_nm"] for cl in stack["conductors"] if cl["name"] == c["layer"]), 0) >= 0
        ]
        # Count how many non-bottom conductors intersect each port plane (x_min and x_max):
        # WavePort is exact whenever each port plane crosses exactly ONE single microstrip/pad conductor!
        touch_xmin = sum(
            1 for c in non_bot_conds
            if min(pt["x"] * nm_to_u for pt in c["polygon"]["outer"]) <= x_min + 1.0e-3 * span
        )
        touch_xmax = sum(
            1 for c in non_bot_conds
            if max(pt["x"] * nm_to_u for pt in c["polygon"]["outer"]) >= x_max - 1.0e-3 * span
        )
        if (
            touch_xmin == 1
            and touch_xmax == 1
            and abs(x1 - x_min) <= 1.0e-4 * span
            and abs(x2 - x_max) <= 1.0e-4 * span
            and c1 < -0.9
            and c2 > 0.9
        ):
            use_waveports = True

    # Air box lateral padding: flush on X when using WavePorts; padded when using LumpedPorts.
    pad_x = 0.25 * span if is_ic else 0.15 * span
    pad_y = 0.40 * span if is_ic else 0.25 * span
    bx0 = x_min if use_waveports else (x_min - pad_x)
    bx1 = x_max if use_waveports else (x_max + pad_x)
    by0, by1 = y_min - pad_y, y_max + pad_y

    # Clamp dielectric vertical extents so huge 5mm air layers don't bloat mesh unnecessarily
    diels = stack["dielectrics"]
    cond_map = {c["name"]: c for c in stack["conductors"]}
    max_cond_z = max((c["z_bottom_nm"] + c["thickness_nm"]) * nm_to_u for c in stack["conductors"])
    min_cond_z = min(c["z_bottom_nm"] * nm_to_u for c in stack["conductors"])
    air_top_cap = max_cond_z + (0.6 * span if is_ic else max(2.0, 0.25 * span))
    air_bot_cap = min_cond_z - (0.3 * span if is_ic else max(1.0, 0.15 * span))

    # Build active dielectric slabs
    slabs: list[dict] = []
    f_mid_hz = 0.5 * (f_start_ghz + f_stop_ghz) * 1.0e9
    for d in diels:
        zb = d["z_bottom_nm"] * nm_to_u
        zt = d["z_top_nm"] * nm_to_u
        eps_r, tand, sigma = eval_eps_r_and_tand(d["model"], f_mid_hz)
        if eps_r <= 1.001 and sigma == 0.0:
            if zt > air_top_cap:
                zt = air_top_cap
            if zb < air_bot_cap:
                zb = air_bot_cap
        if zt - zb <= 1.0e-5 * span:
            continue
        # Skip ultra-thin PCB solder mask films (< 2e-3 * span, e.g. 10 um on a 15 mm board) in
        # tetrahedral FEM to prevent 1:1500 degenerate sliver tetrahedra in Gmsh/MFEM.
        if not is_ic and "mask" in d["name"].lower() and (zt - zb) < 2.0e-3 * span:
            continue
        if slabs and abs(zb - slabs[-1]["zt"]) > 1.0e-6:
            # Close any tiny skipped solder-mask gap by extending the air slab flush to dielectric top
            if eps_r <= 1.001 and sigma == 0.0:
                zb = slabs[-1]["zt"]
            else:
                slabs[-1]["zt"] = zb
        slabs.append({
            "name": d["name"],
            "zb": zb,
            "zt": zt,
            "eps_r": eps_r,
            "tand": tand,
            "sigma": sigma,
        })

    # Ensure there is an air box above the highest conductor
    z_bot_dom = slabs[0]["zb"]
    z_top_dom = slabs[-1]["zt"]

    def layer_z_sheet(layer_name: str) -> float:
        cl = cond_map[layer_name]
        # Place bottom-side copper (z_bottom < 0, e.g. B.Cu) at its top dielectric interface (z=0),
        # and upper layers at their bottom dielectric interface so dielectric thickness H is exact.
        if cl["z_bottom_nm"] < 0:
            return (cl["z_bottom_nm"] + cl["thickness_nm"]) * nm_to_u
        return cl["z_bottom_nm"] * nm_to_u

    # Determine available reference ground plane elevations for vertical edge/lumped ports
    plane_layers = [c for c in stack["conductors"] if c["role"] == "plane"]
    plane_z_list = [layer_z_sheet(c["name"]) for c in plane_layers]

    def nearest_ref_z(z_sig: float) -> float:
        cands = [zp for zp in plane_z_list if abs(zp - z_sig) > 1e-4]
        if cands:
            return min(cands, key=lambda zp: abs(zp - z_sig))
        return z_bot_dom

    # Construct Gmsh OpenCASCADE .geo script
    geo: list[str] = [
        'SetFactory("OpenCASCADE");',
        "Geometry.OCCBooleanPreserveNumbering = 0;",
        "Mesh.MshFileVersion = 2.2;",
        "Mesh.Algorithm = 6;",
        "Mesh.Algorithm3D = 1;",
    ]
    # Mesh sizing: fine on conductors/ports, coarser in outer air
    min_port_w = min(p["positive"]["width_nm"] * nm_to_u for p in scene["ports"])
    lc_fine = (span / 28.0) * mesh_scale
    lc_coarse = (span / 6.0) * mesh_scale
    if not is_ic:
        # Resolve PCB trace width and substrate height cleanly for quadratic FEM
        lc_fine = min(lc_fine, max(min_port_w * 0.35, 0.10) * mesh_scale)
        lc_coarse = min(lc_coarse, 1.2 * mesh_scale)
    else:
        # Resolve IC trace widths and 4-6 um gaps cleanly on metal while keeping outer air coarse!
        lc_fine = min(lc_fine, max(min_port_w * 0.55, 3.5) * mesh_scale)
        lc_coarse = min(lc_coarse, max(span / 4.5, 35.0) * mesh_scale)

    geo.append(f"Mesh.CharacteristicLengthMin = {lc_fine * 0.4:.6g};")
    geo.append(f"Mesh.CharacteristicLengthMax = {lc_coarse:.6g};")

    # 1. Create dielectric volume boxes
    vol_ids: list[int] = []
    next_id = 1
    for i, slab in enumerate(slabs):
        vid = next_id
        next_id += 1
        dz = slab["zt"] - slab["zb"]
        geo.append(
            f"Box({vid}) = {{{bx0:.6g}, {by0:.6g}, {slab['zb']:.6g}, "
            f"{bx1 - bx0:.6g}, {by1 - by0:.6g}, {dz:.6g}}};"
        )
        vol_ids.append(vid)

    # 2. Create 2D planar conductor sheets at each layer's interface elevation
    pt_id = 1000
    line_id = 10000
    loop_id = 50000
    surf_id = 100000

    cond_surfs_by_layer: dict[str, list[int]] = {}
    cond_meta: list[tuple[int, str, float]] = []

    def add_planar_poly(pts_xy: list[tuple[float, float]], z_val: float,
                        holes_xy: list[list[tuple[float, float]]] | None = None) -> int:
        nonlocal pt_id, line_id, loop_id, surf_id

        def add_ring(ring: list[tuple[float, float]]) -> int:
            nonlocal pt_id, line_id, loop_id
            cleaned: list[tuple[float, float]] = []
            for x, y in ring:
                if not cleaned or math.hypot(x - cleaned[-1][0], y - cleaned[-1][1]) > 1.0e-5 * span:
                    cleaned.append((x, y))
            if len(cleaned) > 1 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) <= 1.0e-5 * span:
                cleaned.pop()
            pids = []
            for x, y in cleaned:
                pt_id += 1
                geo.append(f"Point({pt_id}) = {{{x:.6g}, {y:.6g}, {z_val:.6g}, {lc_fine:.6g}}};")
                pids.append(pt_id)
            lids = []
            for k in range(len(pids)):
                line_id += 1
                geo.append(f"Line({line_id}) = {{{pids[k]}, {pids[(k + 1) % len(pids)]}}};")
                lids.append(line_id)
            loop_id += 1
            geo.append(f"Curve Loop({loop_id}) = {{{', '.join(map(str, lids))}}};")
            return loop_id

        outer_loop = add_ring(pts_xy)
        loops = [outer_loop]
        for h in (holes_xy or []):
            if len(h) >= 3:
                loops.append(add_ring(h))
        surf_id += 1
        geo.append(f"Plane Surface({surf_id}) = {{{', '.join(map(str, loops))}}};")
        return surf_id

    # (layer_z_sheet defined above)

    def split_keyhole_ring(ring: list[tuple[float, float]]) -> list[list[tuple[float, float]]]:
        """Decompose KiCad keyhole-slit rings into disjoint non-self-touching (outer, holes)."""
        tol = 1.0e-5 * span

        def same_pt(a: tuple[float, float], b: tuple[float, float]) -> bool:
            return math.hypot(a[0] - b[0], a[1] - b[1]) <= tol

        def clean(r: list[tuple[float, float]]) -> list[tuple[float, float]]:
            out: list[tuple[float, float]] = []
            for pt in r:
                if not out or not same_pt(pt, out[-1]):
                    out.append(pt)
            while len(out) > 1 and same_pt(out[0], out[-1]):
                out.pop()
            return out

        def ring_area(r: list[tuple[float, float]]) -> float:
            if len(r) < 3:
                return 0.0
            s = 0.0
            for k in range(len(r)):
                x0, y0 = r[k]
                x1, y1 = r[(k + 1) % len(r)]
                s += x0 * y1 - x1 * y0
            return 0.5 * abs(s)

        acc: list[list[tuple[float, float]]] = []

        def recurse(r: list[tuple[float, float]]) -> None:
            v = clean(r)
            m = len(v)
            if m < 3:
                return
            for a in range(m):
                a1 = (a + 1) % m
                for b in range(a + 2, m):
                    b1 = (b + 1) % m
                    if b1 == a:
                        continue
                    if same_pt(v[a], v[b1]) and same_pt(v[a1], v[b]):
                        r1 = v[: a + 1] + (v[b + 2 :] if b + 2 <= m else [])
                        r2 = v[a + 1 : b]
                        recurse(r1)
                        recurse(r2)
                        return
            for a in range(m):
                for b in range(a + 2, m):
                    if same_pt(v[a], v[b]) and (m - (b - a)) >= 3 and (b - a) >= 3:
                        recurse(v[:a] + v[b:])
                        recurse(v[a:b])
                        return
            if ring_area(v) > 1.0e-12:
                acc.append(v)

        recurse(ring)
        acc.sort(key=ring_area, reverse=True)
        return acc

    for shape in scene["conductors"]:
        lname = shape["layer"]
        z_sheet = layer_z_sheet(lname)
        raw_outer = [(p["x"] * nm_to_u, p["y"] * nm_to_u) for p in shape["polygon"]["outer"]]
        holes = [[(p["x"] * nm_to_u, p["y"] * nm_to_u) for p in h] for h in shape["polygon"].get("holes", [])]
        parts = split_keyhole_ring(raw_outer)
        if not parts:
            continue
        outer = parts[0]
        holes.extend(parts[1:])
        sid = add_planar_poly(outer, z_sheet, holes)
        cond_surfs_by_layer.setdefault(lname, []).append(sid)
        cond_meta.append((sid, lname, z_sheet))

    # 3. Create vertical via sheets (cross-prism sheets for clean 2D-embedded FEM conductance)
    via_surfs: list[int] = []
    for via in scene.get("vias", []):
        cx = via["center_nm"]["x"] * nm_to_u
        cy = via["center_nm"]["y"] * nm_to_u
        r = max(via["radius_nm"] * nm_to_u, lc_fine * 0.25)
        z0 = layer_z_sheet(via["lower_layer"])
        z1 = layer_z_sheet(via["upper_layer"])
        if abs(z1 - z0) < 1e-6:
            continue
        zlo, zhi = min(z0, z1), max(z0, z1)
        # Model via barrel cleanly as a square prism of 4 vertical faces (perimeter = 2*pi*r -> side = pi*r/2)
        hs = 0.5 * (0.5 * math.pi * r)
        corners = [(cx - hs, cy - hs), (cx + hs, cy - hs), (cx + hs, cy + hs), (cx - hs, cy + hs)]
        for k in range(4):
            ax, ay = corners[k]
            bx, by = corners[(k + 1) % 4]
            pts3 = [(ax, ay, zlo), (bx, by, zlo), (bx, by, zhi), (ax, ay, zhi)]
            pids = []
            for x, y, z in pts3:
                pt_id += 1
                geo.append(f"Point({pt_id}) = {{{x:.6g}, {y:.6g}, {z:.6g}, {lc_fine:.6g}}};")
                pids.append(pt_id)
            lids = []
            for m in range(4):
                line_id += 1
                geo.append(f"Line({line_id}) = {{{pids[m]}, {pids[(m + 1) % 4]}}};")
                lids.append(line_id)
            loop_id += 1
            geo.append(f"Curve Loop({loop_id}) = {{{', '.join(map(str, lids))}}};")
            surf_id += 1
            geo.append(f"Plane Surface({surf_id}) = {{{loop_id}}};")
            via_surfs.append(surf_id)

    # 3b. Create 3D JEDEC bondwire arch surfaces (square-prism equivalent-perimeter wire segments,
    # matching the exact cubic Bezier polyline in rustemx-geom::BondwireArch::sample_polyline_m!).
    bw_surfs: list[int] = []
    bw_boxes: list[tuple[float, float, float, float, float, float]] = []
    for bw in scene.get("bondwires", []):
        p0 = [bw["start_nm"]["x"] * nm_to_u, bw["start_nm"]["y"] * nm_to_u, bw["start_nm"]["z"] * nm_to_u]
        p3 = [bw["end_nm"]["x"] * nm_to_u, bw["end_nm"]["y"] * nm_to_u, bw["end_nm"]["z"] * nm_to_u]
        h_u = bw["loop_height_nm"] * nm_to_u
        r_u = max(bw["radius_nm"] * nm_to_u, lc_fine * 0.25)
        segs = max(int(bw.get("segments", 4)), 3)
        z_peak = max(p0[2], p3[2]) + h_u
        p1 = [p0[0] + 0.15 * (p3[0] - p0[0]), p0[1] + 0.15 * (p3[1] - p0[1]), z_peak + 0.15 * h_u]
        p2 = [p0[0] + 0.65 * (p3[0] - p0[0]), p0[1] + 0.65 * (p3[1] - p0[1]), z_peak]
        poly3: list[tuple[float, float, float]] = []
        for si in range(segs + 1):
            t = si / segs
            u = 1.0 - t
            b0, b1, b2, b3 = u**3, 3*u*u*t, 3*u*t*t, t**3
            poly3.append((
                b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
                b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
                b0 * p0[2] + b1 * p1[2] + b2 * p2[2] + b3 * p3[2],
            ))
        # Equivalent-perimeter ribbon/prism strip (side = pi*r/2 -> half-width hs = pi*r/4)
        hs = 0.25 * math.pi * r_u
        for si in range(segs):
            a = poly3[si]
            b = poly3[si + 1]
            dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
            seg_l = math.sqrt(dx * dx + dy * dy + dz * dz)
            if seg_l < 1e-9:
                continue
            tx, ty, tz = dx / seg_l, dy / seg_l, dz / seg_l
            # Lateral vector u_lat perpendicular to wire tangent in XY, plus normal v_n = t x u_lat
            lat_n = math.hypot(tx, ty)
            if lat_n > 1e-6:
                ux, uy, uz = -ty / lat_n, tx / lat_n, 0.0
            else:
                ux, uy, uz = 1.0, 0.0, 0.0
            vx = ty * uz - tz * uy
            vy = tz * ux - tx * uz
            vz = tx * uy - ty * ux
            # 4 corners at ends a and b (with tiny overlap 0.5*hs along tangent so joints stitch cleanly)
            o = 0.35 * hs if si > 0 else 0.0
            e = 0.35 * hs if si < segs - 1 else 0.0
            aa = (a[0] - o * tx, a[1] - o * ty, a[2] - o * tz)
            bb = (b[0] + e * tx, b[1] + e * ty, b[2] + e * tz)
            offs = [(-hs, -hs), (hs, -hs), (hs, hs), (-hs, hs)]
            ring_a = [(aa[0] + su * ux + sv * vx, aa[1] + su * uy + sv * vy, aa[2] + su * uz + sv * vz) for su, sv in offs]
            ring_b = [(bb[0] + su * ux + sv * vx, bb[1] + su * uy + sv * vy, bb[2] + su * uz + sv * vz) for su, sv in offs]
            for fk in range(4):
                fk2 = (fk + 1) % 4
                pts3 = [ring_a[fk], ring_a[fk2], ring_b[fk2], ring_b[fk]]
                pids = []
                for x, y, z in pts3:
                    pt_id += 1
                    geo.append(f"Point({pt_id}) = {{{x:.6g}, {y:.6g}, {z:.6g}, {lc_fine:.6g}}};")
                    pids.append(pt_id)
                lids = []
                for m in range(4):
                    line_id += 1
                    geo.append(f"Line({line_id}) = {{{pids[m]}, {pids[(m + 1) % 4]}}};")
                    lids.append(line_id)
                loop_id += 1
                geo.append(f"Curve Loop({loop_id}) = {{{', '.join(map(str, lids))}}};")
                surf_id += 1
                geo.append(f"Plane Surface({surf_id}) = {{{loop_id}}};")
                bw_surfs.append(surf_id)
                bw_boxes.append((
                    min(p[0] for p in pts3), max(p[0] for p in pts3),
                    min(p[1] for p in pts3), max(p[1] for p in pts3),
                    min(p[2] for p in pts3), max(p[2] for p in pts3),
                ))

    # 4. Create LumpedPort vertical (or delta-gap) sheets (skipped when using WavePorts on s_xmin/s_xmax!)
    port_surfs: list[tuple[int, int, str, float, tuple[float, float, float, float, float, float]]] = []
    for port in ([] if use_waveports else scene["ports"]):
        pidx = int(port["index"])
        z0_ohm = float(port.get("z0_ohm", 50.0))
        pos = port["positive"]
        px = pos["center_nm"]["x"] * nm_to_u
        py = pos["center_nm"]["y"] * nm_to_u
        pw = max(pos["width_nm"] * nm_to_u, lc_fine * 0.5)
        z_sig = layer_z_sheet(pos["layer"])
        ang = math.radians(float(pos.get("direction_deg", 0.0)))
        # Transverse tangent vector perpendicular to propagation direction
        tx, ty = -math.sin(ang), math.cos(ang)

        if port.get("negative") is not None:
            neg = port["negative"]
            nx = neg["center_nm"]["x"] * nm_to_u
            ny = neg["center_nm"]["y"] * nm_to_u
            z_neg = layer_z_sheet(neg["layer"])
            if abs(z_sig - z_neg) < 1e-6:
                # Planar horizontal delta-gap port sheet between positive and negative pads
                dx, dy = nx - px, ny - py
                dist = max(math.hypot(dx, dy), 1e-4)
                ux, uy = -dy / dist * (0.5 * pw), dx / dist * (0.5 * pw)
                pts3 = [
                    (px - ux, py - uy, z_sig),
                    (px + ux, py + uy, z_sig),
                    (nx + ux, ny + uy, z_sig),
                    (nx - ux, ny - uy, z_sig),
                ]
                direction = "+X" if abs(dx) >= abs(dy) else "+Y"
                bbox = (
                    min(p[0] for p in pts3), max(p[0] for p in pts3),
                    min(p[1] for p in pts3), max(p[1] for p in pts3),
                    z_sig - 1e-4, z_sig + 1e-4,
                )
            else:
                zlo, zhi = min(z_sig, z_neg), max(z_sig, z_neg)
                pts3 = [
                    (px - 0.5 * pw * tx, py - 0.5 * pw * ty, zlo),
                    (px + 0.5 * pw * tx, py + 0.5 * pw * ty, zlo),
                    (px + 0.5 * pw * tx, py + 0.5 * pw * ty, zhi),
                    (px - 0.5 * pw * tx, py - 0.5 * pw * ty, zhi),
                ]
                direction = "+Z" if z_sig >= z_neg else "-Z"
                bbox = (
                    min(p[0] for p in pts3), max(p[0] for p in pts3),
                    min(p[1] for p in pts3), max(p[1] for p in pts3),
                    zlo, zhi,
                )
        else:
            # Vertical lumped port from nearest reference ground plane to signal z_sig
            z_ref = nearest_ref_z(z_sig)
            if abs(z_sig - z_ref) < 1e-5:
                z_ref = z_bot_dom
            zlo, zhi = min(z_sig, z_ref), max(z_sig, z_ref)
            pts3 = [
                (px - 0.5 * pw * tx, py - 0.5 * pw * ty, zlo),
                (px + 0.5 * pw * tx, py + 0.5 * pw * ty, zlo),
                (px + 0.5 * pw * tx, py + 0.5 * pw * ty, zhi),
                (px - 0.5 * pw * tx, py - 0.5 * pw * ty, zhi),
            ]
            direction = "+Z" if z_sig >= z_ref else "-Z"
            bbox = (
                min(p[0] for p in pts3), max(p[0] for p in pts3),
                min(p[1] for p in pts3), max(p[1] for p in pts3),
                zlo, zhi,
            )

        pids = []
        for x, y, z in pts3:
            pt_id += 1
            geo.append(f"Point({pt_id}) = {{{x:.6g}, {y:.6g}, {z:.6g}, {lc_fine:.6g}}};")
            pids.append(pt_id)
        lids = []
        for m in range(4):
            line_id += 1
            geo.append(f"Line({line_id}) = {{{pids[m]}, {pids[(m + 1) % 4]}}};")
            lids.append(line_id)
        loop_id += 1
        geo.append(f"Curve Loop({loop_id}) = {{{', '.join(map(str, lids))}}};")
        surf_id += 1
        geo.append(f"Plane Surface({surf_id}) = {{{loop_id}}};")
        port_surfs.append((pidx, surf_id, direction, z0_ohm, bbox))

    # 5. Merge overlapping polygons per conductor layer ONLY when shapes actually overlap,
    # keeping track of connected-component bounding boxes so post-fragment tagging never misses
    # a merged surface!
    slab_interfaces = {slab["zb"] for slab in slabs} | {slab["zt"] for slab in slabs}
    merged_cond_surfs: list[str] = []
    layer_query_boxes: dict[str, list[tuple[float, float, float, float]]] = {}
    for li, (lname, sids) in enumerate(cond_surfs_by_layer.items()):
        shapes_on = [s for s in scene["conductors"] if s["layer"] == lname]
        boxes = []
        for sh in shapes_on:
            pts = sh["polygon"]["outer"]
            boxes.append((
                min(p["x"] for p in pts) * nm_to_u,
                max(p["x"] for p in pts) * nm_to_u,
                min(p["y"] for p in pts) * nm_to_u,
                max(p["y"] for p in pts) * nm_to_u,
            ))
        # Union-find connected components of overlapping bounding boxes
        n_sh = len(sids)
        parent = list(range(n_sh))
        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i in range(n_sh):
            ax0, ax1, ay0, ay1 = boxes[i]
            for j in range(i + 1, n_sh):
                bx0_, bx1_, by0_, by1_ = boxes[j]
                if ax0 <= bx1_ + 1e-6 and ax1 >= bx0_ - 1e-6 and ay0 <= by1_ + 1e-6 and ay1 >= by0_ - 1e-6:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj
        comps: dict[int, list[int]] = {}
        for i in range(n_sh):
            comps.setdefault(find(i), []).append(i)
        qboxes: list[tuple[float, float, float, float]] = []
        for ci, idxs in enumerate(comps.values()):
            if len(idxs) == 1:
                merged_cond_surfs.append(str(sids[idxs[0]]))
                qboxes.append(boxes[idxs[0]])
            else:
                head_s = sids[idxs[0]]
                tail_s = ", ".join(str(sids[k]) for k in idxs[1:])
                geo.append(
                    f"u_cond_{li}_{ci}[] = BooleanUnion{{ Surface{{{head_s}}}; Delete; }}"
                    f"{{ Surface{{{tail_s}}}; Delete; }};"
                )
                merged_cond_surfs.append(f"u_cond_{li}_{ci}[]")
                qboxes.append((
                    min(boxes[k][0] for k in idxs),
                    max(boxes[k][1] for k in idxs),
                    min(boxes[k][2] for k in idxs),
                    max(boxes[k][3] for k in idxs),
                ))
        layer_query_boxes[lname] = qboxes

    all_surf_refs = merged_cond_surfs + [str(s) for s in via_surfs] + [str(s) for s in bw_surfs] + [str(p[1]) for p in port_surfs]
    geo.append(
        f"BooleanFragments{{ Volume{{{', '.join(map(str, vol_ids))}}}; Delete; }}"
        f"{{ Surface{{{', '.join(all_surf_refs)}}}; Delete; }}"
    )
    geo.append("Coherence;")

    # 6. Tag Physical Volumes and Physical Surfaces cleanly using bounding-box queries!
    eps_tol = max(1.0e-4 * span, 1.0e-4)
    # Volumes by dielectric slab z-range
    for i, slab in enumerate(slabs):
        attr = i + 1
        geo.append(
            f"v_{attr}[] = Volume In BoundingBox {{"
            f"{bx0 - eps_tol:.6g}, {by0 - eps_tol:.6g}, {slab['zb'] - eps_tol:.6g}, "
            f"{bx1 + eps_tol:.6g}, {by1 + eps_tol:.6g}, {slab['zt'] + eps_tol:.6g}}};"
        )
        geo.append(f"Physical Volume({attr}) = {{v_{attr}[]}};")

    # Outer domain boundary surfaces (Absorbing + optional bottom PEC)
    geo.append(
        f"s_xmin[] = Surface In BoundingBox {{{bx0 - eps_tol:.6g}, {by0 - eps_tol:.6g}, {z_bot_dom - eps_tol:.6g}, "
        f"{bx0 + eps_tol:.6g}, {by1 + eps_tol:.6g}, {z_top_dom + eps_tol:.6g}}};"
    )
    geo.append(
        f"s_xmax[] = Surface In BoundingBox {{{bx1 - eps_tol:.6g}, {by0 - eps_tol:.6g}, {z_bot_dom - eps_tol:.6g}, "
        f"{bx1 + eps_tol:.6g}, {by1 + eps_tol:.6g}, {z_top_dom + eps_tol:.6g}}};"
    )
    geo.append(
        f"s_ymin[] = Surface In BoundingBox {{{bx0 - eps_tol:.6g}, {by0 - eps_tol:.6g}, {z_bot_dom - eps_tol:.6g}, "
        f"{bx1 + eps_tol:.6g}, {by0 + eps_tol:.6g}, {z_top_dom + eps_tol:.6g}}};"
    )
    geo.append(
        f"s_ymax[] = Surface In BoundingBox {{{bx0 - eps_tol:.6g}, {by1 - eps_tol:.6g}, {z_bot_dom - eps_tol:.6g}, "
        f"{bx1 + eps_tol:.6g}, {by1 + eps_tol:.6g}, {z_top_dom + eps_tol:.6g}}};"
    )
    geo.append(
        f"s_ztop[] = Surface In BoundingBox {{{bx0 - eps_tol:.6g}, {by0 - eps_tol:.6g}, {z_top_dom - eps_tol:.6g}, "
        f"{bx1 + eps_tol:.6g}, {by1 + eps_tol:.6g}, {z_top_dom + eps_tol:.6g}}};"
    )
    geo.append(
        f"s_zbot[] = Surface In BoundingBox {{{bx0 - eps_tol:.6g}, {by0 - eps_tol:.6g}, {z_bot_dom - eps_tol:.6g}, "
        f"{bx1 + eps_tol:.6g}, {by1 + eps_tol:.6g}, {z_bot_dom + eps_tol:.6g}}};"
    )

    # Tag Port surfaces FIRST (attr 100 + port_index), then tag Absorbing / PEC outer walls.
    port_attr_names: list[str] = []
    bottom_is_pec = stack.get("bottom_boundary") == "perfect_electric_conductor"
    abs_attr = 200
    pec_bot_attr = 201
    if use_waveports:
        geo.append("Physical Surface(101) = {s_xmin[]};")
        geo.append("Physical Surface(102) = {s_xmax[]};")
        if bottom_is_pec:
            geo.append(f"Physical Surface({abs_attr}) = {{s_ymin[], s_ymax[], s_ztop[]}};")
            geo.append(f"Physical Surface({pec_bot_attr}) = {{s_zbot[]}};")
        else:
            geo.append(f"Physical Surface({abs_attr}) = {{s_ymin[], s_ymax[], s_ztop[], s_zbot[]}};")
    else:
        for pidx, _, _, _, (px0, px1, py0, py1, pz0, pz1) in port_surfs:
            pattr = 100 + pidx
            t = max(eps_tol, 1e-4)
            geo.append(
                f"s_port_{pidx}[] = Surface In BoundingBox {{"
                f"{px0 - t:.6g}, {py0 - t:.6g}, {pz0 - t:.6g}, "
                f"{px1 + t:.6g}, {py1 + t:.6g}, {pz1 + t:.6g}}};"
            )
            geo.append(f"Physical Surface({pattr}) = {{s_port_{pidx}[]}};")
            port_attr_names.append(f"s_port_{pidx}[]")

        for pname in port_attr_names:
            geo.append(f"s_xmin[] -= {{{pname}}};")
            geo.append(f"s_xmax[] -= {{{pname}}};")
            geo.append(f"s_ymin[] -= {{{pname}}};")
            geo.append(f"s_ymax[] -= {{{pname}}};")

        if bottom_is_pec:
            geo.append(f"Physical Surface({abs_attr}) = {{s_xmin[], s_xmax[], s_ymin[], s_ymax[], s_ztop[]}};")
            geo.append(f"Physical Surface({pec_bot_attr}) = {{s_zbot[]}};")
        else:
            geo.append(f"Physical Surface({abs_attr}) = {{s_xmin[], s_xmax[], s_ymin[], s_ymax[], s_ztop[], s_zbot[]}};")

    # Tag conductor surfaces per layer (attr 300 + layer_idx), guaranteeing strictly disjoint sets!
    cond_layers_present: list[tuple[int, dict]] = []
    assigned_surf_lists: list[str] = ["s_xmin[]", "s_xmax[]", "s_ymin[]", "s_ymax[]", "s_ztop[]", "s_zbot[]"]
    assigned_surf_lists.extend(port_attr_names)
    for li, cl in enumerate(stack["conductors"]):
        lname = cl["name"]
        shapes_on = [s for s in scene["conductors"] if s["layer"] == lname]
        if not shapes_on:
            continue
        cattr = 300 + li
        z_sheet = layer_z_sheet(lname)
        geo.append(f"s_cond_{li}[] = {{}};")
        on_slab_iface = any(abs(z_sheet - zi) < 2.0 * eps_tol for zi in slab_interfaces)
        qboxes = layer_query_boxes.get(lname, [])
        if not on_slab_iface:
            # Strictly interior dielectric elevation: every horizontal surface at z_sheet belongs to this layer!
            if not (bottom_is_pec and abs(z_sheet - z_bot_dom) < eps_tol):
                geo.append(
                    f"s_cond_{li}[] = Surface In BoundingBox {{"
                    f"{bx0 - eps_tol:.6g}, {by0 - eps_tol:.6g}, {z_sheet - eps_tol:.6g}, "
                    f"{bx1 + eps_tol:.6g}, {by1 + eps_tol:.6g}, {z_sheet + eps_tol:.6g}}};"
                )
        else:
            for si, (sx0, sx1, sy0, sy1) in enumerate(qboxes):
                if bottom_is_pec and abs(z_sheet - z_bot_dom) < eps_tol:
                    continue
                geo.append(
                    f"s_c_{li}_{si}[] = Surface In BoundingBox {{"
                    f"{sx0 - eps_tol:.6g}, {sy0 - eps_tol:.6g}, {z_sheet - eps_tol:.6g}, "
                    f"{sx1 + eps_tol:.6g}, {sy1 + eps_tol:.6g}, {z_sheet + eps_tol:.6g}}};"
                )
                geo.append(f"s_cond_{li}[] += {{s_c_{li}_{si}[]}};")
        # Exclude any interior polygon holes (e.g. GND plane via antipads) from conductor surface set!
        for si, sh in enumerate(shapes_on):
            for hi, hole in enumerate(sh["polygon"].get("holes", [])):
                if len(hole) < 3:
                    continue
                hx0 = min(p["x"] for p in hole) * nm_to_u
                hx1 = max(p["x"] for p in hole) * nm_to_u
                hy0 = min(p["y"] for p in hole) * nm_to_u
                hy1 = max(p["y"] for p in hole) * nm_to_u
                geo.append(
                    f"s_hole_{li}_{si}_{hi}[] = Surface In BoundingBox {{"
                    f"{hx0 - eps_tol:.6g}, {hy0 - eps_tol:.6g}, {z_sheet - eps_tol:.6g}, "
                    f"{hx1 + eps_tol:.6g}, {hy1 + eps_tol:.6g}, {z_sheet + eps_tol:.6g}}};"
                )
                geo.append(f"s_cond_{li}[] -= {{s_hole_{li}_{si}_{hi}[]}};")
        for prev_name in assigned_surf_lists:
            geo.append(f"s_cond_{li}[] -= {{{prev_name}}};")
        geo.append(f"If (#s_cond_{li}[] > 0)")
        geo.append(f"  Physical Surface({cattr}) = {{s_cond_{li}[]}};")
        geo.append(f"  Characteristic Length {{ PointsOf{{ Surface{{s_cond_{li}[]}}; }} }} = {lc_fine:.6g};")
        geo.append("EndIf")
        assigned_surf_lists.append(f"s_cond_{li}[]")
        cond_layers_present.append((cattr, cl))

    # Tag vias (attr 400), subtracting all already-assigned boundary/conductor/port surfaces!
    via_attr = 400
    if via_surfs:
        geo.append("s_vias[] = {};")
        for vi, via in enumerate(scene.get("vias", [])):
            cx = via["center_nm"]["x"] * nm_to_u
            cy = via["center_nm"]["y"] * nm_to_u
            r = max(via["radius_nm"] * nm_to_u, lc_fine * 0.25)
            hs = 0.5 * (0.5 * math.pi * r) + eps_tol
            z0 = layer_z_sheet(via["lower_layer"])
            z1 = layer_z_sheet(via["upper_layer"])
            zlo, zhi = min(z0, z1), max(z0, z1)
            geo.append(
                f"s_v_{vi}[] = Surface In BoundingBox {{"
                f"{cx - hs:.6g}, {cy - hs:.6g}, {zlo - eps_tol:.6g}, "
                f"{cx + hs:.6g}, {cy + hs:.6g}, {zhi + eps_tol:.6g}}};"
            )
            geo.append(f"s_vias[] += {{s_v_{vi}[]}};")
        for prev_name in assigned_surf_lists:
            geo.append(f"s_vias[] -= {{{prev_name}}};")
        geo.append("If (#s_vias[] > 0)")
        geo.append(f"  Physical Surface({via_attr}) = {{s_vias[]}};")
        geo.append("EndIf")
        assigned_surf_lists.append("s_vias[]")

    bw_attr = 401
    if bw_surfs:
        geo.append("s_bw[] = {};")
        for bi, (x0_, x1_, y0_, y1_, z0_, z1_) in enumerate(bw_boxes):
            geo.append(
                f"s_bw_{bi}[] = Surface In BoundingBox {{"
                f"{x0_ - eps_tol:.6g}, {y0_ - eps_tol:.6g}, {z0_ - eps_tol:.6g}, "
                f"{x1_ + eps_tol:.6g}, {y1_ + eps_tol:.6g}, {z1_ + eps_tol:.6g}}};"
            )
            geo.append(f"s_bw[] += {{s_bw_{bi}[]}};")
        for prev_name in assigned_surf_lists:
            geo.append(f"s_bw[] -= {{{prev_name}}};")
        geo.append("If (#s_bw[] > 0)")
        geo.append(f"  Physical Surface({bw_attr}) = {{s_bw[]}};")
        geo.append("EndIf")

    geo_path = work_dir / "scene.geo"
    msh_path = work_dir / "scene.msh"
    geo_path.write_text("\n".join(geo) + "\n")

    # Run gmsh black-box to generate tetrahedral mesh
    gmsh_bin = find_gmsh()
    res = subprocess.run(
        [gmsh_bin, "-3", "-format", "msh2", "-v", "2", "-o", str(msh_path), str(geo_path)],
        capture_output=True, text=True, check=False,
    )
    if res.returncode != 0 or not msh_path.is_file():
        raise RuntimeError(f"gmsh failed (rc={res.returncode}):\n{res.stdout[-1500:]}\n{res.stderr[-1500:]}")

    # Inspect which Physical Surface IDs actually appeared in mesh.msh so Palace never references empty attrs
    present_surfs = parse_msh2_physical_ids(msh_path)

    # Build Palace Driven config JSON (Schema 6.0.0)
    materials = []
    for i, slab in enumerate(slabs):
        mat: dict = {
            "Attributes": [i + 1],
            "Permittivity": slab["eps_r"],
            "Permeability": 1.0,
        }
        if slab["tand"] > 0.0:
            mat["LossTan"] = slab["tand"]
        if slab["sigma"] > 0.0:
            mat["Conductivity"] = slab["sigma"]
        materials.append(mat)

    boundaries: dict = {
        "Absorbing": {"Attributes": [abs_attr], "Order": 1},
    }
    pec_attrs: list[int] = []
    if bottom_is_pec and pec_bot_attr in present_surfs:
        pec_attrs.append(pec_bot_attr)

    def effective_rough_sigma(cl: dict, freq_hz: float) -> float:
        sigma = float(cl["sigma_s_per_m"])
        rm = cl.get("roughness") or {"kind": "smooth"}
        kind = rm.get("kind", "smooth")
        if kind == "smooth" or freq_hz <= 0.0:
            return sigma
        mu0 = 4.0e-7 * math.pi
        delta = math.sqrt(2.0 / (2.0 * math.pi * freq_hz * mu0 * sigma))
        k_r = 1.0
        if kind == "huray_snowball":
            a = float(rm.get("snowball_radius_um", 0.5)) * 1.0e-6
            sr = float(rm.get("surface_ratio", 1.5))
            if a > 0.0 and sr > 0.0:
                x = delta / a
                denom = 1.0 + x + 0.5 * x * x
                k_r = 1.0 + (3.0 / 2.0) * sr / denom
        elif kind == "hammerstad":
            rq = float(rm.get("rq_um", 0.5)) * 1.0e-6
            if rq > 0.0:
                k_r = 1.0 + (2.0 / math.pi) * math.atan(1.4 * (rq / delta) ** 2)
        return sigma / (k_r * k_r)

    conductivities = []
    for cattr, cl in cond_layers_present:
        if cattr in present_surfs:
            conductivities.append({
                "Attributes": [cattr],
                "Conductivity": effective_rough_sigma(cl, f_mid_hz),
                # Palace Boundaries.Conductivity.Thickness is specified in mesh units (L0 meters).
                "Thickness": float(cl["thickness_nm"]) * nm_to_u,
            })
    if via_attr in present_surfs:
        # Model IC vias with finite tungsten conductivity (or copper for PCB) so DC/RF resistance matches!
        vias_cfg = stack.get("vias", [])
        via_sigma = float(vias_cfg[-1]["sigma_s_per_m"]) if vias_cfg else 3.14e6
        via_t_u = (0.5 * nm_to_u * 1000.0) if is_ic else (25.0 * nm_to_u * 1000.0)
        conductivities.append({
            "Attributes": [via_attr],
            "Conductivity": via_sigma,
            "Thickness": via_t_u,
        })
    if bw_attr in present_surfs:
        bws_cfg = scene.get("bondwires", [])
        bw_sigma = float(bws_cfg[0].get("sigma_s_per_m", 4.1e7)) if bws_cfg else 4.1e7
        bw_t_u = (2.0 * float(bws_cfg[0]["radius_nm"]) * nm_to_u) if bws_cfg else (25.0 * nm_to_u * 1000.0)
        conductivities.append({
            "Attributes": [bw_attr],
            "Conductivity": bw_sigma,
            "Thickness": bw_t_u,
        })
    if pec_attrs:
        boundaries["PEC"] = {"Attributes": pec_attrs}
    if conductivities:
        boundaries["Conductivity"] = conductivities

    if use_waveports:
        boundaries["WavePort"] = [
            {"Index": 1, "Attributes": [101], "Mode": 1, "Excitation": 1},
            {"Index": 2, "Attributes": [102], "Mode": 1, "Excitation": 2},
        ]
    else:
        lumped_ports = []
        for pidx, _, direction, z0_ohm, _ in port_surfs:
            pattr = 100 + pidx
            if pattr not in present_surfs:
                raise RuntimeError(f"Port {pidx} (surface attr {pattr}) disappeared during Gmsh fragmenting!")
            lumped_ports.append({
                "Index": pidx,
                "Attributes": [pattr],
                "R": z0_ohm,
                "Excitation": pidx,
                "Direction": direction,
            })
        boundaries["LumpedPort"] = lumped_ports

    postpro_dir = work_dir / "postpro"
    cfg = {
        "Problem": {
            "Type": "Driven",
            "Verbose": 1,
            "Output": str(postpro_dir),
        },
        "Model": {
            "Mesh": str(msh_path),
            "L0": l0_m,
        },
        "Domains": {
            "Materials": materials,
        },
        "Boundaries": boundaries,
        "Solver": {
            "Order": order,
            "Driven": {
                "Samples": [
                    {
                        "Type": "Linear",
                        "MinFreq": f_start_ghz,
                        "MaxFreq": f_stop_ghz,
                        "NSample": n_samples,
                    }
                ]
            },
            "Linear": {
                "Type": "SuperLU",
                "Tol": 1.0e-12,
                "MaxIts": 200,
            },
        },
    }
    cfg_path = work_dir / "palace.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    return msh_path, cfg_path


def parse_msh2_physical_ids(msh_path: Path) -> set[int]:
    ids: set[int] = set()
    in_elem = False
    with msh_path.open() as fh:
        for line in fh:
            s = line.strip()
            if s == "$Elements":
                in_elem = True
                next(fh, None)  # skip count
                continue
            if s == "$EndElements":
                break
            if in_elem:
                parts = s.split()
                if len(parts) >= 5:
                    ids.add(int(parts[3]))
    return ids


def parse_palace_port_s_csv(csv_path: Path, n_ports: int) -> tuple[list[float], list[list[list[complex]]]]:
    """Parses Palace `port-S.csv` into `(freqs_ghz, s_matrices[f][i][j])`."""
    with csv_path.open() as fh:
        reader = csv.reader(fh)
        header = [h.strip() for h in next(reader)]
        # Map columns like `|S[1][1]| (dB)` and `arg(S[1][1]) (deg)`
        mag_cols: dict[tuple[int, int], int] = {}
        ang_cols: dict[tuple[int, int], int] = {}
        for idx, col in enumerate(header):
            m_mag = re.search(r"\|S\[(\d+)\]\[(\d+)\]\|\s*\(dB\)", col)
            if m_mag:
                mag_cols[(int(m_mag.group(1)), int(m_mag.group(2)))] = idx
            m_ang = re.search(r"arg\(S\[(\d+)\]\[(\d+)\]\)\s*\(deg\.?\)", col)
            if m_ang:
                ang_cols[(int(m_ang.group(1)), int(m_ang.group(2)))] = idx

        freqs_ghz: list[float] = []
        s_mats: list[list[list[complex]]] = []
        for row in reader:
            if not row or not row[0].strip():
                continue
            freqs_ghz.append(float(row[0]))
            mat = [[0j for _ in range(n_ports)] for _ in range(n_ports)]
            for i in range(1, n_ports + 1):
                for j in range(1, n_ports + 1):
                    if (i, j) in mag_cols and (i, j) in ang_cols:
                        db = float(row[mag_cols[(i, j)]])
                        deg = float(row[ang_cols[(i, j)]])
                        mag = 10.0 ** (db / 20.0)
                        rad = math.radians(deg)
                        mat[i - 1][j - 1] = complex(mag * math.cos(rad), mag * math.sin(rad))
            s_mats.append(mat)
    return freqs_ghz, s_mats


def write_touchstone(out_path: Path, freqs_ghz: list[float], s_mats: list[list[list[complex]]], z0: float = 50.0) -> None:
    n = len(s_mats[0]) if s_mats else 0
    lines = [
        "! Generated by RustEMX Black-Box AWS Palace Referee Runner",
        f"# GHZ S RI R {z0:.6f}",
    ]
    for f, m in zip(freqs_ghz, s_mats):
        if n == 2:
            order = [(0, 0), (1, 0), (0, 1), (1, 1)]
            vals = " ".join(f"{m[r][c].real:.12e} {m[r][c].imag:.12e}" for r, c in order)
            lines.append(f"{f:.9f} {vals}")
        else:
            for r in range(n):
                prefix = f"{f:.9f}" if r == 0 else "            "
                vals = " ".join(f"{m[r][c].real:.12e} {m[r][c].imag:.12e}" for c in range(n))
                lines.append(f"{prefix} {vals}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def run_palace_referee(
    scene_path: Path,
    out_snp: Path,
    f_start_ghz: float,
    f_stop_ghz: float,
    n_samples: int,
    np_ranks: int = 4,
    mesh_scale: float = 1.0,
    order: int = 1,
) -> dict:
    scene = json.loads(scene_path.read_text())
    n_ports = len(scene["ports"])
    palace_bin = find_palace()

    with tempfile.TemporaryDirectory(prefix="rustemx_palace_") as tmp:
        work_dir = Path(tmp)
        t_mesh_0 = time.perf_counter()
        msh_path, cfg_path = build_gmsh_and_palace(
            scene, work_dir, f_start_ghz, f_stop_ghz, n_samples, mesh_scale=mesh_scale, order=order
        )
        mesh_s = time.perf_counter() - t_mesh_0

        t_solve_0 = time.perf_counter()
        # Use macOS /usr/bin/time -l to capture peak RSS cleanly
        cmd = ["/usr/bin/time", "-l", palace_bin, "-np", str(np_ranks), str(cfg_path)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        solve_s = time.perf_counter() - t_solve_0
        if res.returncode != 0:
            raise RuntimeError(
                f"Palace failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}"
            )
        m_rss = re.search(r"(\d+)\s+maximum resident set size", res.stderr)
        peak_rss_mib = (int(m_rss.group(1)) / (1024.0 * 1024.0)) if m_rss else None

        csv_path = work_dir / "postpro" / "port-S.csv"
        if not csv_path.is_file():
            raise RuntimeError(f"Palace completed without generating {csv_path}")

        freqs_ghz, s_mats = parse_palace_port_s_csv(csv_path, n_ports)
        z0 = float(scene["ports"][0].get("z0_ohm", 50.0))
        write_touchstone(out_snp, freqs_ghz, s_mats, z0=z0)

    return {
        "scene": scene["name"],
        "referee": "aws-palace",
        "np": np_ranks,
        "order": order,
        "num_ports": n_ports,
        "f_start_ghz": f_start_ghz,
        "f_stop_ghz": f_stop_ghz,
        "n_samples": len(freqs_ghz),
        "mesh_wall_s": round(mesh_s, 4),
        "solve_wall_s": round(solve_s, 4),
        "total_wall_s": round(mesh_s + solve_s, 4),
        "peak_rss_mib": round(peak_rss_mib, 2) if peak_rss_mib is not None else None,
        "out_snp": str(out_snp),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", type=Path, help="Input rustemx.scene.v1 JSON file")
    ap.add_argument("--out", type=Path, required=True, help="Output Touchstone .sNp path")
    ap.add_argument("--f-start-ghz", type=float, default=1.0)
    ap.add_argument("--f-stop-ghz", type=float, default=30.0)
    ap.add_argument("--n-samples", type=int, default=11)
    ap.add_argument("--np", type=int, default=4, help="MPI ranks for Palace")
    ap.add_argument("--mesh-scale", type=float, default=1.0)
    ap.add_argument("--order", type=int, default=2, help="FEM basis order (1 or 2)")
    args = ap.parse_args()

    receipt = run_palace_referee(
        args.scene, args.out, args.f_start_ghz, args.f_stop_ghz,
        args.n_samples, np_ranks=args.np, mesh_scale=args.mesh_scale, order=args.order,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
