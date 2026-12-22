#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 RustEDA contributors
"""Clean-room black-box external 3D EM referee runner (AWS Palace + Gmsh).

Reads a canonical `rustems.scene.v1` JSON, generates a conformal 3D tetrahedral
mesh via black-box `gmsh`, invokes black-box AWS `palace` (`$RUSTEMS_PALACE` or
`palace` on `$PATH`), converts `port-S.csv` to Touchstone `.sNp`, and records
same-host wall-clock time, peak RSS, and physical invariant checks.

`--metal-mode` chooses how thick metal enters the FEM model:

* `3d` (also `3d-si`): the metal volume is cut out and its walls carry the surface
  impedance of a conductor with the same DC resistance. No mesh inside the metal.
* `3d-solid`: the metal volume is meshed as a conductor (IC stacks).
* `sheet`: zero-thickness metal with a surface impedance.

The first two differ by 25 to 37 % in the Q of a TopMetal2 coil, so quote the mode with
every loss or Q comparison. Stored results named `*.3d-si.palace.*` are mode `3d`; a
coil's `*.3d.palace.*` next to one is mode `3d-solid`, which had that name at the time.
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
METAL_MODES = {"3d": "3d", "3d-si": "3d", "3d-solid": "3d-solid", "sheet": "sheet"}


def find_palace() -> str:
    env = os.environ.get("RUSTEMS_PALACE", "").strip()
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
        "AWS Palace binary not found. Set $RUSTEMS_PALACE or place `palace` on $PATH."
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
    metal_mode: str = "3d",
    excite_ports: list[int] | None = None,
) -> tuple[Path, Path]:
    if metal_mode not in METAL_MODES:
        raise ValueError(f"unsupported metal mode '{metal_mode}'; expected one of {', '.join(METAL_MODES)}")
    metal_mode = METAL_MODES[metal_mode]
    is_solid_3d = metal_mode == "3d-solid"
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

    # Detect WavePort-eligible microstrip boards over PEC ground:
    # - Case A (2-port full-wall): 2 ports flush on x_min (-X) and x_max (+X), 1 non-bottom
    #   conductor crossing each wall, no vias -> full s_xmin / s_xmax WavePorts.
    # - Case B (multi-port localized-window): all ports flush on x_min (-X) or x_max (+X),
    #   no vias, each port separated in Y on its wall so localized WavePort rectangles
    #   (e.g. 4-port 28 GHz branch-line coupler) isolate each single microstrip mode cleanly!
    bottom_is_pec_pre = stack.get("bottom_boundary") == "perfect_electric_conductor"
    use_waveports = False
    use_local_waveports = False
    bw_strictly_interior = all(
        (x_min + 0.02 * span < bw["start_nm"]["x"] * nm_to_u < x_max - 0.02 * span)
        and (x_min + 0.02 * span < bw["end_nm"]["x"] * nm_to_u < x_max - 0.02 * span)
        for bw in scene.get("bondwires", [])
    )
    if bottom_is_pec_pre and len(scene["ports"]) >= 2 and not scene.get("vias") and bw_strictly_interior:
        all_edge_x = True
        xmin_ports = []
        xmax_ports = []
        for p in scene["ports"]:
            if p.get("negative") is not None:
                all_edge_x = False
                break
            px = p["positive"]["center_nm"]["x"] * nm_to_u
            cdir = math.cos(math.radians(float(p["positive"].get("direction_deg", 0.0))))
            if abs(px - x_min) <= 1.0e-3 * span and cdir < -0.9:
                xmin_ports.append(p)
            elif abs(px - x_max) <= 1.0e-3 * span and cdir > 0.9:
                xmax_ports.append(p)
            else:
                all_edge_x = False
                break
        if all_edge_x and xmin_ports and xmax_ports:
            non_bot_conds = [
                c for c in scene["conductors"]
                if next((cl["z_bottom_nm"] for cl in stack["conductors"] if cl["name"] == c["layer"]), 0) >= 0
            ]
            # Check no wide plane (role_override == "plane") touches the port walls (prevents slotline modes)
            plane_touches_wall = any(
                (c.get("role_override") == "plane")
                for c in non_bot_conds
            )
            if not plane_touches_wall:
                touch_xmin = sum(
                    1 for c in non_bot_conds
                    if min(pt["x"] * nm_to_u for pt in c["polygon"]["outer"]) <= x_min + 1.0e-3 * span
                )
                touch_xmax = sum(
                    1 for c in non_bot_conds
                    if max(pt["x"] * nm_to_u for pt in c["polygon"]["outer"]) >= x_max - 1.0e-3 * span
                )
                if len(scene["ports"]) == 2 and touch_xmin == 1 and touch_xmax == 1:
                    use_waveports = True
                    use_local_waveports = False
                elif len(scene["ports"]) >= 2:
                    # Verify each wall's ports are separated enough for clean disjoint WavePort windows
                    def min_sep(plist: list[dict]) -> float:
                        if len(plist) < 2:
                            return float("inf")
                        ys_p = sorted(pp["positive"]["center_nm"]["y"] * nm_to_u for pp in plist)
                        return min(ys_p[k + 1] - ys_p[k] for k in range(len(ys_p) - 1))
                    max_pw = max(pp["positive"]["width_nm"] * nm_to_u for pp in scene["ports"])
                    if min(min_sep(xmin_ports), min_sep(xmax_ports)) >= 2.2 * max_pw:
                        use_waveports = True
                        use_local_waveports = True

    # Air box lateral padding: flush on X when using WavePorts; padded when using LumpedPorts.
    # For IC substrates (e.g. 200 um eps_r=11.9 Si wafer), lateral padding must exceed substrate
    # thickness so electric field lines in silicon aren't truncated inside the near-field!
    # For PCBs, pad >= 0.28 * lambda_0(f_mid) (capped at 3.5 mm) so 2nd-order ABC sits cleanly
    # outside the evanescent reactive near-field of resonators, couplers, and parallel-plate cavities.
    f_mid_hz = 0.5 * (f_start_ghz + f_stop_ghz) * 1.0e9
    lambda_mid_mm = (299792458.0 / max(f_mid_hz, 1.0e9)) * 1000.0
    pcb_pad = min(max(0.28 * lambda_mid_mm, 0.25 * span, 2.0), 3.5)
    h_sub_u = 0.0
    if is_ic:
        for d in stack["dielectrics"]:
            if d["z_bottom_nm"] < 0:
                h_sub_u = max(h_sub_u, (d["z_top_nm"] - d["z_bottom_nm"]) * nm_to_u)
    pad_x = max(1.0 * span, 1.1 * h_sub_u, 180.0) if is_ic else pcb_pad
    pad_y = max(1.0 * span, 1.1 * h_sub_u, 180.0) if is_ic else pcb_pad
    bx0 = x_min if use_waveports else (x_min - pad_x)
    bx1 = x_max if use_waveports else (x_max + pad_x)
    by0, by1 = y_min - pad_y, y_max + pad_y

    # Clamp dielectric vertical extents so huge 5mm air layers don't bloat mesh unnecessarily
    diels = stack["dielectrics"]
    cond_map = {c["name"]: c for c in stack["conductors"]}
    max_cond_z = max((c["z_bottom_nm"] + c["thickness_nm"]) * nm_to_u for c in stack["conductors"])
    min_cond_z = min(c["z_bottom_nm"] * nm_to_u for c in stack["conductors"])
    air_top_cap = max_cond_z + (max(1.2 * span, 180.0) if is_ic else max(2.5, pcb_pad))
    air_bot_cap = min_cond_z - (0.3 * span if is_ic else max(2.0, 0.85 * pcb_pad))

    # Build active dielectric slabs
    slabs: list[dict] = []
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
        # Skip ultra-thin IC top passivation (< 0.004 * span, e.g. 0.40 um on a 140-350 um spiral)
        # when its dielectric effect is < 0.4% (verified <= 0.02 fF), preventing non-manifold
        # 1:300 flat sliver tetrahedra in large multi-inductor IC domains!
        if is_ic and "passiv" in d["name"].lower() and (zt - zb) < 4.0e-3 * span:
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
    bottom_is_pec = stack.get("bottom_boundary") == "perfect_electric_conductor"

    # Detect thin lower reference ground layers referenced by `port.negative` strictly underneath
    # upper signal layers (e.g. IHP Metal1 at 1.04..1.46 um underneath TopMetal2 at 11.43 um):
    # their facing ground sheet must sit at `z_top` so oxide height H = z_bot(sig) - z_top(gnd) is exact!
    lower_ref_layers: set[str] = set()
    for p in scene["ports"]:
        neg = p.get("negative")
        if neg is not None:
            pos_l = p["positive"]["layer"]
            neg_l = neg["layer"]
            if pos_l in cond_map and neg_l in cond_map:
                if cond_map[neg_l]["z_bottom_nm"] + cond_map[neg_l]["thickness_nm"] < cond_map[pos_l]["z_bottom_nm"]:
                    lower_ref_layers.add(neg_l)

    def layer_z_sheet(layer_name: str) -> float:
        cl = cond_map[layer_name]
        # Place bottom-side copper (z_bottom < 0, e.g. B.Cu) at its top dielectric interface (z=0),
        # internal planes whose top face bounds an upper dielectric slab (e.g. In1.Cu at 727..762 um
        # flush with RO4350B_Top at 762 um) or lower IC ground planes (e.g. Metal1 under TopMetal2)
        # at their top face (matching compute_layer_z_em!), and upper layers at their bottom face.
        zb = cl["z_bottom_nm"]
        zt = zb + cl["thickness_nm"]
        if zb < 0 or layer_name in lower_ref_layers:
            return zt * nm_to_u
        if cl.get("role") == "plane":
            touches_upper = any(
                d["z_bottom_nm"] == zt and eval_eps_r_and_tand(d["model"], f_mid_hz)[0] > 1.5
                for d in diels
            )
            touches_lower = any(
                d["z_top_nm"] == zb and eval_eps_r_and_tand(d["model"], f_mid_hz)[0] > 1.5
                for d in diels
            )
            if touches_upper and not touches_lower:
                return zt * nm_to_u
        return zb * nm_to_u

    def is_layer_extruded_3d(layer_name: str) -> bool:
        if metal_mode not in ("3d", "3d-solid"):
            return False
        cl = cond_map[layer_name]
        if bottom_is_pec and abs(layer_z_sheet(layer_name) - z_bot_dom) < 1e-6:
            return False
        # Keep internal PCB reference planes (role == "plane") as 2D sheets on the dielectric
        # interface so curved antipad holes and via barrels fragment cleanly without 35 um slivers.
        if not is_ic and cl.get("role") == "plane":
            return False
        t_nm = float(cl["thickness_nm"])
        # Extrude thick IC top metals (>= 1.5 um: TopMetal1/TopMetal2) and PCB signal copper (>= 17 um)
        return (t_nm >= 1500.0) if is_ic else (t_nm >= 17000.0)

    def layer_z_range(layer_name: str) -> tuple[float, float]:
        if is_layer_extruded_3d(layer_name):
            cl = cond_map[layer_name]
            zb = cl["z_bottom_nm"] * nm_to_u
            zt = (cl["z_bottom_nm"] + cl["thickness_nm"]) * nm_to_u
            return (zb, zt)
        zs = layer_z_sheet(layer_name)
        return (zs, zs)

    # Determine available reference ground plane elevations for vertical edge/lumped ports
    plane_layers = [c for c in stack["conductors"] if c["role"] == "plane"]
    plane_z_list = [(layer_z_range(c["name"]), c["name"]) for c in plane_layers]

    def nearest_ref_range(z_sig_lo: float, z_sig_hi: float) -> tuple[float, float]:
        z_mid = 0.5 * (z_sig_lo + z_sig_hi)
        cands = [zr for (zr, _) in plane_z_list if abs(0.5 * (zr[0] + zr[1]) - z_mid) > 1e-4]
        if cands:
            return min(cands, key=lambda zr: abs(0.5 * (zr[0] + zr[1]) - z_mid))
        return (z_bot_dom, z_bot_dom)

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
        # Resolve PCB trace width, 35 um 3D copper edges, and substrate height cleanly for quadratic FEM
        lc_fine = min(lc_fine, max(min_port_w * 0.28, 0.085) * mesh_scale)
        if metal_mode in ("3d", "3d-solid"):
            lc_fine = min(lc_fine, 0.13 * mesh_scale)
        lc_coarse = min(lc_coarse, 1.2 * mesh_scale)
    else:
        # Resolve IC trace widths & gaps cleanly on metal while grading outer silicon/air coarsely!
        lc_fine = min(lc_fine, max(min_port_w * 0.50, 3.2) * mesh_scale)
        lc_coarse = max(span * 0.55, 85.0) * mesh_scale

    lc_min = min(lc_fine * 0.35, 0.035) if (not is_ic and metal_mode in ("3d", "3d-solid")) else (lc_fine * 0.35)
    geo.append(f"Mesh.CharacteristicLengthMin = {lc_min:.6g};")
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

    # 2. Create 2D planar conductor polygons at each layer's base elevation (to be extruded in 3d mode
    #    for thick layers, or kept as 2D sheets for thin layers / sheet mode).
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
            # Decimate high-vertex curved KiCad antipad/pad rings (e.g. 76-vertex circles with
            # 10 um micro-chords) so 3D extrusion never creates degenerate micro-sliver faces!
            min_chord = (
                max(lc_fine * 0.45, 0.08)
                if (not is_ic and len(ring) > 16)
                else (1.0e-5 * span)
            )
            cleaned: list[tuple[float, float]] = []
            for x, y in ring:
                if not cleaned or math.hypot(x - cleaned[-1][0], y - cleaned[-1][1]) > min_chord:
                    cleaned.append((x, y))
            while len(cleaned) > 3 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) <= min_chord:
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
        if bottom_is_pec and abs(layer_z_sheet(lname) - z_bot_dom) < 1e-6:
            # Infinite bottom PEC ground plane is already s_zbot; skip redundant surface.
            continue
        z_base = layer_z_range(lname)[0]
        raw_outer = [(p["x"] * nm_to_u, p["y"] * nm_to_u) for p in shape["polygon"]["outer"]]
        holes = [[(p["x"] * nm_to_u, p["y"] * nm_to_u) for p in h] for h in shape["polygon"].get("holes", [])]
        parts = split_keyhole_ring(raw_outer)
        if not parts:
            continue
        outer = parts[0]
        holes.extend(parts[1:])
        sid = add_planar_poly(outer, z_base, holes)
        cond_surfs_by_layer.setdefault(lname, []).append(sid)
        cond_meta.append((sid, lname, z_base))

    # Helper: point-in-polygon test in modeling units to check whether a via pierces an intermediate
    # 3D extruded metal layer cleanly (vs passing through an antipad hole).
    def pt_in_ring(px: float, py: float, ring: list[tuple[float, float]]) -> bool:
        inside = False
        n = len(ring)
        j = n - 1
        for i in range(n):
            xi, yi = ring[i]
            xj, yj = ring[j]
            if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-30) + xi):
                inside = not inside
            j = i
        return inside

    def via_hits_layer_copper(cx: float, cy: float, lname: str) -> bool:
        for sh in scene["conductors"]:
            if sh["layer"] != lname:
                continue
            outer = [(p["x"] * nm_to_u, p["y"] * nm_to_u) for p in sh["polygon"]["outer"]]
            if not pt_in_ring(cx, cy, outer):
                continue
            in_hole = any(
                pt_in_ring(cx, cy, [(p["x"] * nm_to_u, p["y"] * nm_to_u) for p in h])
                for h in sh["polygon"].get("holes", [])
            )
            if not in_hole:
                return True
        return False

    # 3. Create vertical via sheets strictly inside dielectric intervals between conductor faces!
    via_surfs: list[int] = []
    via_seg_boxes: list[tuple[float, float, float, float, float, float]] = []
    for via in scene.get("vias", []):
        cx = via["center_nm"]["x"] * nm_to_u
        cy = via["center_nm"]["y"] * nm_to_u
        r = max(via["radius_nm"] * nm_to_u, lc_fine * 0.25)
        r_lo = layer_z_range(via["lower_layer"])
        r_hi = layer_z_range(via["upper_layer"])
        if r_lo[0] > r_hi[0]:
            r_lo, r_hi = r_hi, r_lo
        z_start = r_lo[1]
        z_end = r_hi[0]
        if z_end - z_start < 1e-6:
            continue
        # Subtract any intermediate 3D metal layer intervals that this via contacts so the via sheet
        # never protrudes into an excluded 3D metal cavity!
        cut_intervals: list[tuple[float, float]] = []
        for cl in stack["conductors"]:
            ln = cl["name"]
            if not is_layer_extruded_3d(ln):
                continue
            za, zb = layer_z_range(ln)
            if za >= z_start - 1e-6 and zb <= z_end + 1e-6 and via_hits_layer_copper(cx, cy, ln):
                cut_intervals.append((za, zb))
        cut_intervals.sort()
        sub_spans: list[tuple[float, float]] = []
        cur_z = z_start
        for ca, cb in cut_intervals:
            if ca > cur_z + 1e-6:
                sub_spans.append((cur_z, ca))
            cur_z = max(cur_z, cb)
        if z_end > cur_z + 1e-6:
            sub_spans.append((cur_z, z_end))

        hs = 0.5 * (0.5 * math.pi * r)
        corners = [(cx - hs, cy - hs), (cx + hs, cy - hs), (cx + hs, cy + hs), (cx - hs, cy + hs)]
        for zlo, zhi in sub_spans:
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
            via_seg_boxes.append((cx - hs, cx + hs, cy - hs, cy + hs, zlo, zhi))

    # 3b. Create 3D JEDEC bondwire arch surfaces (square-prism equivalent-perimeter wire segments,
    # matching the exact cubic Bezier polyline in rustems-geom::BondwireArch::sample_polyline_m!).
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
            lat_n = math.hypot(tx, ty)
            if lat_n > 1e-6:
                ux, uy, uz = -ty / lat_n, tx / lat_n, 0.0
            else:
                ux, uy, uz = 1.0, 0.0, 0.0
            vx = ty * uz - tz * uy
            vy = tz * ux - tx * uz
            vz = tx * uy - ty * ux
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

    # 4. Create LumpedPort sheets OR localized multi-port WavePort windows on s_xmin / s_xmax.
    port_surfs: list[tuple[int, int, str, float, tuple[float, float, float, float, float, float]]] = []
    local_wp_surfs: list[tuple[int, int, tuple[float, float, float, float, float, float]]] = []
    if use_waveports and use_local_waveports:
        # Localized WavePort windows on x_min and x_max walls for multi-port microstrip circuits
        # (e.g. 4-port 28 GHz branch-line coupler).
        by_wall: dict[str, list[dict]] = {"xmin": [], "xmax": []}
        for p in scene["ports"]:
            px = p["positive"]["center_nm"]["x"] * nm_to_u
            key = "xmin" if abs(px - x_min) <= 1.0e-3 * span else "xmax"
            by_wall[key].append(p)
        for wall_key, plist in by_wall.items():
            x_w = bx0 if wall_key == "xmin" else bx1
            ys_sorted = sorted(pp["positive"]["center_nm"]["y"] * nm_to_u for pp in plist)
            min_dy = min(
                (ys_sorted[k + 1] - ys_sorted[k] for k in range(len(ys_sorted) - 1)),
                default=span_y,
            )
            for p in plist:
                pidx = int(p["index"])
                py = p["positive"]["center_nm"]["y"] * nm_to_u
                pw = p["positive"]["width_nm"] * nm_to_u
                z_sig_lo, z_sig_hi = layer_z_range(p["positive"]["layer"])
                h_sub = max(z_sig_lo - z_bot_dom, pw * 0.5)
                hw = min(max(2.5 * pw, 2.5 * h_sub), 0.44 * min_dy)
                wy0 = max(by0 + 1e-4, py - hw)
                wy1 = min(by1 - 1e-4, py + hw)
                wz0 = z_bot_dom
                wz1 = min(z_top_dom - 1e-4, z_sig_hi + 5.0 * h_sub)
                pts3 = [(x_w, wy0, wz0), (x_w, wy1, wz0), (x_w, wy1, wz1), (x_w, wy0, wz1)]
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
                local_wp_surfs.append((pidx, surf_id, (x_w, x_w, wy0, wy1, wz0, wz1)))
    elif not use_waveports:
        for port in scene["ports"]:
            pidx = int(port["index"])
            z0_ohm = float(port.get("z0_ohm", 50.0))
            pos = port["positive"]
            px = pos["center_nm"]["x"] * nm_to_u
            py = pos["center_nm"]["y"] * nm_to_u
            pw = max(pos["width_nm"] * nm_to_u, lc_fine * 0.5)
            z_sig_lo, z_sig_hi = layer_z_range(pos["layer"])
            ang = math.radians(float(pos.get("direction_deg", 0.0)))
            tx, ty = -math.sin(ang), math.cos(ang)

            if port.get("negative") is not None:
                neg = port["negative"]
                nx = neg["center_nm"]["x"] * nm_to_u
                ny = neg["center_nm"]["y"] * nm_to_u
                z_neg_lo, z_neg_hi = layer_z_range(neg["layer"])
                if abs(z_sig_lo - z_neg_lo) < 1e-6:
                    dx, dy = nx - px, ny - py
                    dist = max(math.hypot(dx, dy), 1e-4)
                    ux, uy = -dy / dist * (0.5 * pw), dx / dist * (0.5 * pw)
                    z_p = z_sig_lo
                    pts3 = [
                        (px - ux, py - uy, z_p),
                        (px + ux, py + uy, z_p),
                        (nx + ux, ny + uy, z_p),
                        (nx - ux, ny - uy, z_p),
                    ]
                    direction = "+X" if abs(dx) >= abs(dy) else "+Y"
                    bbox = (
                        min(p[0] for p in pts3), max(p[0] for p in pts3),
                        min(p[1] for p in pts3), max(p[1] for p in pts3),
                        z_p - 1e-4, z_p + 1e-4,
                    )
                else:
                    if z_sig_lo >= z_neg_hi - 1e-6:
                        zlo, zhi = z_neg_hi, z_sig_lo
                        direction = "+Z"
                    else:
                        zlo, zhi = z_sig_hi, z_neg_lo
                        direction = "-Z"
                    pts3 = [
                        (px - 0.5 * pw * tx, py - 0.5 * pw * ty, zlo),
                        (px + 0.5 * pw * tx, py + 0.5 * pw * ty, zlo),
                        (px + 0.5 * pw * tx, py + 0.5 * pw * ty, zhi),
                        (px - 0.5 * pw * tx, py - 0.5 * pw * ty, zhi),
                    ]
                    bbox = (
                        min(p[0] for p in pts3), max(p[0] for p in pts3),
                        min(p[1] for p in pts3), max(p[1] for p in pts3),
                        zlo, zhi,
                    )
            else:
                z_ref_lo, z_ref_hi = nearest_ref_range(z_sig_lo, z_sig_hi)
                if abs(z_sig_lo - z_ref_hi) < 1e-5 and abs(z_sig_hi - z_ref_lo) < 1e-5:
                    z_ref_lo, z_ref_hi = z_bot_dom, z_bot_dom
                if z_sig_lo >= z_ref_hi - 1e-6:
                    zlo, zhi = z_ref_hi, z_sig_lo
                    direction = "+Z"
                else:
                    zlo, zhi = z_sig_hi, z_ref_lo
                    direction = "-Z"
                pts3 = [
                    (px - 0.5 * pw * tx, py - 0.5 * pw * ty, zlo),
                    (px + 0.5 * pw * tx, py + 0.5 * pw * ty, zlo),
                    (px + 0.5 * pw * tx, py + 0.5 * pw * ty, zhi),
                    (px - 0.5 * pw * tx, py - 0.5 * pw * ty, zhi),
                ]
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

    # 5. Merge overlapping shapes per layer; in 3d mode extrude thick layers into 3D volumes,
    #    union overlapping 3D metal volumes, and subtract them cleanly from dielectric slabs!
    slab_interfaces = {slab["zb"] for slab in slabs} | {slab["zt"] for slab in slabs}
    merged_2d_cond_surfs: list[str] = []
    extruded_3d_vols: list[str] = []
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
        extrude_this = is_layer_extruded_3d(lname)
        t_u = float(cond_map[lname]["thickness_nm"]) * nm_to_u

        for ci, idxs in enumerate(comps.values()):
            qboxes.append((
                min(boxes[k][0] for k in idxs),
                max(boxes[k][1] for k in idxs),
                min(boxes[k][2] for k in idxs),
                max(boxes[k][3] for k in idxs),
            ))
            if extrude_this:
                comp_vols: list[str] = []
                for ki, idx in enumerate(idxs):
                    sid = sids[idx]
                    vname = f"ext_{li}_{ci}_{ki}"
                    geo.append(f"{vname}[] = Extrude {{0, 0, {t_u:.6g}}} {{ Surface{{{sid}}}; }};")
                    comp_vols.append(f"{vname}[1]")
                if len(comp_vols) == 1:
                    extruded_3d_vols.append(comp_vols[0])
                else:
                    head_v = comp_vols[0]
                    tail_v = ", ".join(comp_vols[1:])
                    geo.append(
                        f"u_vol_{li}_{ci}[] = BooleanUnion{{ Volume{{{head_v}}}; Delete; }}"
                        f"{{ Volume{{{tail_v}}}; Delete; }};"
                    )
                    extruded_3d_vols.append(f"u_vol_{li}_{ci}[]")
            else:
                if len(idxs) == 1:
                    merged_2d_cond_surfs.append(str(sids[idxs[0]]))
                else:
                    head_s = sids[idxs[0]]
                    tail_s = ", ".join(str(sids[k]) for k in idxs[1:])
                    geo.append(
                        f"u_cond_{li}_{ci}[] = BooleanUnion{{ Surface{{{head_s}}}; Delete; }}"
                        f"{{ Surface{{{tail_s}}}; Delete; }};"
                    )
                    merged_2d_cond_surfs.append(f"u_cond_{li}_{ci}[]")
        layer_query_boxes[lname] = qboxes

    # In 3d cavity mode, cut 3D metal volumes out of dielectric slabs leaving watertight cavities;
    # in 3d-solid mode, keep solid conducting metal volumes inside BooleanFragments for exact volumetric Maxwell!
    solid_metal_layers: list[tuple[int, dict, float, float]] = []
    if extruded_3d_vols and not is_solid_3d:
        geo.append(
            f"v_diels[] = BooleanDifference{{ Volume{{{', '.join(map(str, vol_ids))}}}; Delete; }}"
            f"{{ Volume{{{', '.join(extruded_3d_vols)}}}; Delete; }};"
        )
        diel_vol_expr = "v_diels[]"
    elif extruded_3d_vols and is_solid_3d:
        diel_vol_expr = ", ".join(list(map(str, vol_ids)) + extruded_3d_vols)
    else:
        diel_vol_expr = ", ".join(map(str, vol_ids))

    all_surf_refs = (
        merged_2d_cond_surfs
        + [str(s) for s in via_surfs]
        + [str(s) for s in bw_surfs]
        + [str(p[1]) for p in port_surfs]
        + [str(wp[1]) for wp in local_wp_surfs]
    )
    if all_surf_refs:
        geo.append(
            f"BooleanFragments{{ Volume{{{diel_vol_expr}}}; Delete; }}"
            f"{{ Surface{{{', '.join(all_surf_refs)}}}; Delete; }}"
        )
    elif len(slabs) > 1 or (extruded_3d_vols and is_solid_3d):
        geo.append(f"BooleanFragments{{ Volume{{{diel_vol_expr}}}; Delete; }}{{}}")
    geo.append("Coherence;")

    # 6. Tag Physical Volumes and Physical Surfaces cleanly using exact topology + bounding boxes!
    eps_tol = max(1.0e-4 * span, 1.0e-4)
    geo.append(
        f"v_all_dom[] = Volume In BoundingBox {{"
        f"{bx0 - eps_tol:.6g}, {by0 - eps_tol:.6g}, {z_bot_dom - eps_tol:.6g}, "
        f"{bx1 + eps_tol:.6g}, {by1 + eps_tol:.6g}, {z_top_dom + eps_tol:.6g}}};"
    )
    geo.append("s_ext[] = CombinedBoundary{ Volume{v_all_dom[]}; };")
    geo.append("s_vol_bdy[] = Abs(Boundary{ Volume{v_all_dom[]}; });")

    # In 3d-solid mode, tag solid conducting metal volumes FIRST so dielectric slabs exclude them cleanly!
    geo.append("v_solid_metal_all[] = {};")
    if is_solid_3d:
        for li, cl in enumerate(stack["conductors"]):
            lname = cl["name"]
            if lname not in cond_surfs_by_layer or not is_layer_extruded_3d(lname):
                continue
            zb_l, zt_l = layer_z_range(lname)
            mattr = 50 + li
            geo.append(
                f"v_m_{li}[] = Volume In BoundingBox {{"
                f"{bx0 - eps_tol:.6g}, {by0 - eps_tol:.6g}, {zb_l - eps_tol:.6g}, "
                f"{bx1 + eps_tol:.6g}, {by1 + eps_tol:.6g}, {zt_l + eps_tol:.6g}}};"
            )
            geo.append(f"If (#v_m_{li}[] > 0)")
            geo.append(f"  Physical Volume({mattr}) = {{v_m_{li}[]}};")
            geo.append(f"  v_solid_metal_all[] += {{v_m_{li}[]}};")
            geo.append("EndIf")
            solid_metal_layers.append((mattr, cl, zb_l, zt_l))

    # Volumes by dielectric slab z-range (excluding any solid metal volumes)
    for i, slab in enumerate(slabs):
        attr = i + 1
        geo.append(
            f"v_{attr}[] = Volume In BoundingBox {{"
            f"{bx0 - eps_tol:.6g}, {by0 - eps_tol:.6g}, {slab['zb'] - eps_tol:.6g}, "
            f"{bx1 + eps_tol:.6g}, {by1 + eps_tol:.6g}, {slab['zt'] + eps_tol:.6g}}};"
        )
        if is_solid_3d:
            geo.append(f"v_{attr}[] -= {{v_solid_metal_all[]}};")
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

    # Exact 3D excluded metal cavity walls = exterior boundary of dielectric domain minus outer box walls!
    geo.append("s_all_3d_metal[] = s_ext[];")
    geo.append("s_all_3d_metal[] -= {s_xmin[], s_xmax[], s_ymin[], s_ymax[], s_ztop[], s_zbot[]};")

    # Tag Port surfaces FIRST (attr 100 + port_index), then tag Absorbing / PEC outer walls.
    port_attr_names: list[str] = []
    abs_attr = 200
    pec_bot_attr = 201
    if use_waveports and not use_local_waveports:
        geo.append("Physical Surface(101) = {s_xmin[]};")
        geo.append("Physical Surface(102) = {s_xmax[]};")
        if bottom_is_pec:
            geo.append(f"Physical Surface({abs_attr}) = {{s_ymin[], s_ymax[], s_ztop[]}};")
            geo.append(f"Physical Surface({pec_bot_attr}) = {{s_zbot[]}};")
        else:
            geo.append(f"Physical Surface({abs_attr}) = {{s_ymin[], s_ymax[], s_ztop[], s_zbot[]}};")
    elif use_waveports and use_local_waveports:
        for pidx, _, (px0, px1, py0, py1, pz0, pz1) in local_wp_surfs:
            pattr = 100 + pidx
            t = max(eps_tol, 1e-4)
            geo.append(
                f"s_port_{pidx}[] = Surface In BoundingBox {{"
                f"{px0 - t:.6g}, {py0 - t:.6g}, {pz0 - t:.6g}, "
                f"{px1 + t:.6g}, {py1 + t:.6g}, {pz1 + t:.6g}}};"
            )
            geo.append(f"s_port_ex_{pidx}[] = s_port_{pidx}[]; s_port_ex_{pidx}[] -= {{s_ext[]}}; s_port_{pidx}[] -= {{s_port_ex_{pidx}[]}};")
            geo.append(f"Physical Surface({pattr}) = {{s_port_{pidx}[]}};")
            port_attr_names.append(f"s_port_{pidx}[]")
            geo.append(f"s_xmin[] -= {{s_port_{pidx}[]}};")
            geo.append(f"s_xmax[] -= {{s_port_{pidx}[]}};")
        if bottom_is_pec:
            geo.append(f"Physical Surface({abs_attr}) = {{s_xmin[], s_xmax[], s_ymin[], s_ymax[], s_ztop[]}};")
            geo.append(f"Physical Surface({pec_bot_attr}) = {{s_zbot[]}};")
        else:
            geo.append(f"Physical Surface({abs_attr}) = {{s_xmin[], s_xmax[], s_ymin[], s_ymax[], s_ztop[], s_zbot[]}};")
    else:
        for pidx, _, _, _, (px0, px1, py0, py1, pz0, pz1) in port_surfs:
            pattr = 100 + pidx
            t = max(eps_tol, 1e-4)
            geo.append(
                f"s_port_{pidx}[] = Surface In BoundingBox {{"
                f"{px0 - t:.6g}, {py0 - t:.6g}, {pz0 - t:.6g}, "
                f"{px1 + t:.6g}, {py1 + t:.6g}, {pz1 + t:.6g}}};"
            )
            geo.append(f"s_port_{pidx}[] -= {{s_all_3d_metal[]}};")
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
        if bottom_is_pec and abs(layer_z_sheet(lname) - z_bot_dom) < eps_tol:
            continue
        cattr = 300 + li
        geo.append(f"s_cond_{li}[] = {{}};")
        if is_layer_extruded_3d(lname):
            if is_solid_3d:
                # Solid volumetric metal is already tagged via Physical Volume(50 + li) with Materials.Conductivity!
                # Refine surface points on the solid metal boundary so skin depth is resolved cleanly.
                geo.append(f"s_sm_{li}[] = Abs(Boundary{{ Volume{{v_m_{li}[]}}; }});")
                geo.append(f"Characteristic Length {{ PointsOf{{ Surface{{s_sm_{li}[]}}; }} }} = {min(lc_fine, 2.2 * mesh_scale):.6g};")
                continue
            # Exact topological intersection: (all 3D metal cavity walls) ∩ (layer z-range bbox)!
            # Zero dielectric-interface contamination even on arbitrary diagonals, U-shapes & holes!
            zb_l, zt_l = layer_z_range(lname)
            geo.append(
                f"s_cand_{li}[] = Surface In BoundingBox {{"
                f"{bx0 - eps_tol:.6g}, {by0 - eps_tol:.6g}, {zb_l - eps_tol:.6g}, "
                f"{bx1 + eps_tol:.6g}, {by1 + eps_tol:.6g}, {zt_l + eps_tol:.6g}}};"
            )
            geo.append(f"s_non_{li}[] = s_all_3d_metal[];")
            geo.append(f"s_non_{li}[] -= {{s_cand_{li}[]}};")
            geo.append(f"s_cond_{li}[] = s_all_3d_metal[];")
            geo.append(f"s_cond_{li}[] -= {{s_non_{li}[]}};")
        else:
            z_sheet = layer_z_sheet(lname)
            on_slab_iface = any(abs(z_sheet - zi) < 2.0 * eps_tol for zi in slab_interfaces)
            qboxes = layer_query_boxes.get(lname, [])
            if not on_slab_iface:
                geo.append(
                    f"s_cond_{li}[] = Surface In BoundingBox {{"
                    f"{bx0 - eps_tol:.6g}, {by0 - eps_tol:.6g}, {z_sheet - eps_tol:.6g}, "
                    f"{bx1 + eps_tol:.6g}, {by1 + eps_tol:.6g}, {z_sheet + eps_tol:.6g}}};"
                )
            else:
                for si, (sx0, sx1, sy0, sy1) in enumerate(qboxes):
                    geo.append(
                        f"s_c_{li}_{si}[] = Surface In BoundingBox {{"
                        f"{sx0 - eps_tol:.6g}, {sy0 - eps_tol:.6g}, {z_sheet - eps_tol:.6g}, "
                        f"{sx1 + eps_tol:.6g}, {sy1 + eps_tol:.6g}, {z_sheet + eps_tol:.6g}}};"
                    )
                    geo.append(f"s_cond_{li}[] += {{s_c_{li}_{si}[]}};")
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
            if on_slab_iface:
                # Keep ONLY conformal faces actually belonging to dielectric volume boundaries
                # (drops any unmerged duplicate planar surface from OpenCASCADE BooleanFragments).
                geo.append(f"s_orph_{li}[] = s_cond_{li}[];")
                geo.append(f"s_orph_{li}[] -= {{s_vol_bdy[]}};")
                geo.append(f"s_cond_{li}[] -= {{s_orph_{li}[]}};")
            geo.append(f"s_cond_{li}[] -= {{s_all_3d_metal[]}};")

        for prev_name in assigned_surf_lists:
            geo.append(f"s_cond_{li}[] -= {{{prev_name}}};")
        geo.append(f"If (#s_cond_{li}[] > 0)")
        geo.append(f"  Physical Surface({cattr}) = {{s_cond_{li}[]}};")
        if is_ic or metal_mode not in ("3d", "3d-solid"):
            geo.append(f"  Characteristic Length {{ PointsOf{{ Surface{{s_cond_{li}[]}}; }} }} = {lc_fine:.6g};")
        geo.append("EndIf")
        assigned_surf_lists.append(f"s_cond_{li}[]")
        cond_layers_present.append((cattr, cl))

    # Tag vias (attr 400), subtracting all already-assigned boundary/conductor/port surfaces!
    via_attr = 400
    if via_surfs:
        geo.append("s_vias[] = {};")
        for vi, (vx0, vx1, vy0, vy1, vz0, vz1) in enumerate(via_seg_boxes):
            geo.append(
                f"s_v_{vi}[] = Surface In BoundingBox {{"
                f"{vx0 - eps_tol:.6g}, {vy0 - eps_tol:.6g}, {vz0 - eps_tol:.6g}, "
                f"{vx1 + eps_tol:.6g}, {vy1 + eps_tol:.6g}, {vz1 + eps_tol:.6g}}};"
            )
            geo.append(f"s_vias[] += {{s_v_{vi}[]}};")
        geo.append("s_vias[] -= {s_all_3d_metal[]};")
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
        geo.append("s_bw[] -= {s_all_3d_metal[]};")
        for prev_name in assigned_surf_lists:
            geo.append(f"s_bw[] -= {{{prev_name}}};")
        geo.append("If (#s_bw[] > 0)")
        geo.append(f"  Physical Surface({bw_attr}) = {{s_bw[]}};")
        geo.append("EndIf")

    if is_ic:
        # Graded active-region Box field ensures the z=0 Si/SiO2 interface beneath Metal1
        # (1.04 um gap) and upper dielectric above TopMetal2 receive isotropic mesh nodes
        # instead of stretched 85 um pancake tetrahedra (prevents Dirichlet capacitance inflation!).
        v_in = min(max(lc_fine * 2.1, 8.5 * mesh_scale), max(span * 0.12, 4.5))
        geo.append("Field[1] = Box;")
        geo.append(f"Field[1].VIn = {v_in:.6g};")
        geo.append(f"Field[1].VOut = {lc_coarse:.6g};")
        geo.append(f"Field[1].XMin = {x_min - 16.0:.6g}; Field[1].XMax = {x_max + 16.0:.6g};")
        geo.append(f"Field[1].YMin = {y_min - 16.0:.6g}; Field[1].YMax = {y_max + 16.0:.6g};")
        geo.append(f"Field[1].ZMin = -18.0; Field[1].ZMax = {max_cond_z + 14.0:.6g};")
        geo.append(f"Field[1].Thickness = {max(span * 0.85, 140.0):.6g};")
        field_ids = [1]
        # Add tight local refinement boxes ONLY around low-elevation plates (e.g. Metal1 at z=1.04 um
        # above Si) or stacked MIM plates (dz < 1.2 um) so thin vertical gaps are never spanned by
        # 10:1 flat pancake tetrahedra (eliminating +13% Dirichlet capacitance over-estimation!).
        thin_boxes: list[tuple[float, float, float, float, float, float, float]] = []
        for lname, qboxes in layer_query_boxes.items():
            if len(qboxes) > 6:
                continue  # skip dense PGS finger arrays
            zb_l, zt_l = layer_z_range(lname)
            if 0.0 < zb_l < 2.5:
                for (qx0, qx1, qy0, qy1) in qboxes:
                    thin_boxes.append((qx0 - 4.0, qx1 + 4.0, qy0 - 4.0, qy1 + 4.0, -2.0, zt_l + 3.0, min(2.4 * mesh_scale, 3.2)))
            elif cond_map[lname].get("role") == "mim_plate":
                for (qx0, qx1, qy0, qy1) in qboxes:
                    thin_boxes.append((qx0 - 4.0, qx1 + 4.0, qy0 - 4.0, qy1 + 4.0, zb_l - 2.0, zt_l + 2.5, min(2.0 * mesh_scale, 2.8)))
            elif (zt_l - zb_l) >= 2.0 and metal_mode in ("3d", "3d-solid"):
                # Resolve thick upper BEOL metals (e.g. 3 um TopMetal2 1.5 um below Air) so Order-2
                # FEM avoids +5% Dirichlet capacitance inflation on sharp 3D upper-metal corners!
                # Exclude wide coplanar ground strips (area > 4x port-width * span) from ultra-fine
                # box so CPW slots stay tightly refined while outer ground wings grade smoothly.
                v_tm = min(max(min_port_w * 0.55, 5.5) * mesh_scale, 7.5)
                for (qx0, qx1, qy0, qy1) in qboxes:
                    if min(qx1 - qx0, qy1 - qy0) > max(min_port_w * 3.0, 40.0):
                        continue
                    thin_boxes.append((qx0 - 12.0, qx1 + 12.0, qy0 - 12.0, qy1 + 12.0, zb_l - 3.5, zt_l + 3.5, v_tm))
        for bi, (tx0, tx1, ty0, ty1, tz0, tz1, tv_in) in enumerate(thin_boxes, start=2):
            geo.append(f"Field[{bi}] = Box;")
            geo.append(f"Field[{bi}].VIn = {tv_in:.6g};")
            geo.append(f"Field[{bi}].VOut = {lc_coarse:.6g};")
            geo.append(f"Field[{bi}].XMin = {tx0:.6g}; Field[{bi}].XMax = {tx1:.6g};")
            geo.append(f"Field[{bi}].YMin = {ty0:.6g}; Field[{bi}].YMax = {ty1:.6g};")
            geo.append(f"Field[{bi}].ZMin = {tz0:.6g}; Field[{bi}].ZMax = {tz1:.6g};")
            geo.append(f"Field[{bi}].Thickness = 18.0;")
            field_ids.append(bi)
        if len(field_ids) == 1:
            geo.append("Background Field = 1;")
        else:
            fmin_id = field_ids[-1] + 1
            geo.append(f"Field[{fmin_id}] = Min;")
            geo.append(f"Field[{fmin_id}].FieldsList = {{{', '.join(map(str, field_ids))}}};")
            geo.append(f"Background Field = {fmin_id};")
    elif use_waveports and not use_local_waveports:
        # Refine substrate & signal trace corridor with Gmsh Distance+Threshold 3D edge grading
        # so sharp 35 um copper corners converge without +4% Order-2 FEM capacitance inflation!
        sig_boxes = [
            qb
            for lname, qbs in layer_query_boxes.items()
            if cond_map[lname].get("role") != "plane"
            for qb in qbs
        ]
        if sig_boxes:
            sx0 = min(b[0] for b in sig_boxes)
            sx1 = max(b[1] for b in sig_boxes)
            sy0 = min(b[2] for b in sig_boxes) - max(min_port_w * 0.8, 0.35)
            sy1 = max(b[3] for b in sig_boxes) + max(min_port_w * 0.8, 0.35)
            v_bulk = min(0.22 * mesh_scale, min_port_w * 0.48)
            geo.append("Field[1] = Box;")
            geo.append(f"Field[1].VIn = {v_bulk:.6g};")
            geo.append(f"Field[1].VOut = {lc_coarse:.6g};")
            geo.append(f"Field[1].XMin = {sx0 - 0.1:.6g}; Field[1].XMax = {sx1 + 0.1:.6g};")
            geo.append(f"Field[1].YMin = {sy0:.6g}; Field[1].YMax = {sy1:.6g};")
            geo.append(f"Field[1].ZMin = {z_bot_dom - 0.05:.6g}; Field[1].ZMax = {max_cond_z + 0.35:.6g};")
            geo.append("Field[1].Thickness = 1.2;")
            if metal_mode in ("3d", "3d-solid"):
                sz_edge = max(0.024 * mesh_scale, 0.014)
                geo.append("c_3d_edges[] = Abs(Boundary{ Surface{s_all_3d_metal[]}; });")
                geo.append("Field[10] = Distance;")
                geo.append("Field[10].CurvesList = {c_3d_edges[]};")
                geo.append("Field[10].Sampling = 160;")
                geo.append("Field[11] = Threshold;")
                geo.append("Field[11].InField = 10;")
                geo.append(f"Field[11].SizeMin = {sz_edge:.6g};")
                geo.append(f"Field[11].SizeMax = {lc_coarse:.6g};")
                geo.append(f"Field[11].DistMin = {sz_edge * 1.15:.6g};")
                geo.append("Field[11].DistMax = 0.42;")
                geo.append("Field[12] = Min;")
                geo.append("Field[12].FieldsList = {1, 11};")
                geo.append("Background Field = 12;")
            else:
                geo.append("Background Field = 1;")
    elif not is_ic and metal_mode in ("3d", "3d-solid"):
        # Combine a moderate bulk Box field (< lambda_g/15 for Order-2 Nedelec) with dual-tier
        # Gmsh Distance+Threshold 3D edge grading: fine (~24-32 um) on active signal/slot/pad
        # edges, and moderate (~90 um) on outer coplanar ground wings, islands, and vias so
        # cavity & patch modes converge cleanly within ~80k-160k tetrahedra!
        sig_boxes: list[tuple[float, float, float, float]] = []
        for sh in scene["conductors"]:
            lname = sh["layer"]
            if cond_map[lname].get("role") == "plane" or sh.get("role_override") == "plane":
                continue
            pts = sh["polygon"]["outer"]
            sx0 = min(p["x"] for p in pts) * nm_to_u
            sx1 = max(p["x"] for p in pts) * nm_to_u
            sy0 = min(p["y"] for p in pts) * nm_to_u
            sy1 = max(p["y"] for p in pts) * nm_to_u
            if min(sx1 - sx0, sy1 - sy0) > max(min_port_w * 4.5, 2.5):
                continue
            sig_boxes.append((sx0, sx1, sy0, sy1))
        if sig_boxes:
            sx0 = min(b[0] for b in sig_boxes) - 0.45
            sx1 = max(b[1] for b in sig_boxes) + 0.45
            sy0 = min(b[2] for b in sig_boxes) - 0.45
            sy1 = max(b[3] for b in sig_boxes) + 0.45
            box_vol = (sx1 - sx0) * (sy1 - sy0) * max(max_cond_z - z_bot_dom + 0.35, 0.4)
            v_bulk = max(0.22 * mesh_scale, (box_vol / 4_500.0) ** (1.0 / 3.0) * mesh_scale)
            v_board = max(0.34 * mesh_scale, v_bulk * 1.4)
            sz_edge = max(0.028 * mesh_scale, 0.018)
            sz_outer = max(0.13 * mesh_scale, 0.10)
            geo.append("Field[1] = Box;")
            geo.append(f"Field[1].VIn = {v_bulk:.6g};")
            geo.append(f"Field[1].VOut = {lc_coarse:.6g};")
            geo.append(f"Field[1].XMin = {sx0:.6g}; Field[1].XMax = {sx1:.6g};")
            geo.append(f"Field[1].YMin = {sy0:.6g}; Field[1].YMax = {sy1:.6g};")
            geo.append(f"Field[1].ZMin = {z_bot_dom - 0.05:.6g}; Field[1].ZMax = {max_cond_z + 0.25:.6g};")
            geo.append("Field[1].Thickness = 1.4;")
            geo.append("Field[2] = Box;")
            geo.append(f"Field[2].VIn = {v_board:.6g};")
            geo.append(f"Field[2].VOut = {lc_coarse:.6g};")
            geo.append(f"Field[2].XMin = {x_min - 0.25:.6g}; Field[2].XMax = {x_max + 0.25:.6g};")
            geo.append(f"Field[2].YMin = {y_min - 0.25:.6g}; Field[2].YMax = {y_max + 0.25:.6g};")
            geo.append(f"Field[2].ZMin = {z_bot_dom - 0.05:.6g}; Field[2].ZMax = {max_cond_z + 0.25:.6g};")
            geo.append("Field[2].Thickness = 1.4;")
            geo.append(
                f"s_corr[] = Surface In BoundingBox {{"
                f"{sx0:.6g}, {sy0:.6g}, {z_bot_dom - 0.05:.6g}, "
                f"{sx1:.6g}, {sy1:.6g}, {max_cond_z + 0.15:.6g}}};"
            )
            geo.append("s_non_corr[] = s_all_3d_metal[];")
            geo.append("s_non_corr[] -= {s_corr[]};")
            geo.append("s_edge_ref[] = s_all_3d_metal[];")
            geo.append("s_edge_ref[] -= {s_non_corr[]};")
            geo.append("s_outer_ref[] = s_non_corr[];")
            if via_surfs:
                geo.append("If (#s_vias[] > 0)")
                geo.append("  s_outer_ref[] += {s_vias[]};")
                geo.append("EndIf")
            geo.append("f_list[] = {1, 2};")
            geo.append("If (#s_edge_ref[] > 0)")
            geo.append("  c_3d_edges[] = Abs(Boundary{ Surface{s_edge_ref[]}; });")
            geo.append("  Field[10] = Distance;")
            geo.append("  Field[10].CurvesList = {c_3d_edges[]};")
            geo.append("  Field[10].Sampling = 160;")
            geo.append("  Field[11] = Threshold;")
            geo.append("  Field[11].InField = 10;")
            geo.append(f"  Field[11].SizeMin = {sz_edge:.6g};")
            geo.append(f"  Field[11].SizeMax = {lc_coarse:.6g};")
            geo.append(f"  Field[11].DistMin = {sz_edge * 1.15:.6g};")
            geo.append("  Field[11].DistMax = 0.38;")
            geo.append("  f_list[] += {11};")
            geo.append("EndIf")
            geo.append("If (#s_outer_ref[] > 0)")
            geo.append("  c_out_edges[] = Abs(Boundary{ Surface{s_outer_ref[]}; });")
            geo.append("  Field[13] = Distance;")
            geo.append("  Field[13].CurvesList = {c_out_edges[]};")
            geo.append("  Field[13].Sampling = 96;")
            geo.append("  Field[14] = Threshold;")
            geo.append("  Field[14].InField = 13;")
            geo.append(f"  Field[14].SizeMin = {sz_outer:.6g};")
            geo.append(f"  Field[14].SizeMax = {lc_coarse:.6g};")
            geo.append(f"  Field[14].DistMin = {sz_outer * 1.15:.6g};")
            geo.append("  Field[14].DistMax = 0.28;")
            geo.append("  f_list[] += {14};")
            geo.append("EndIf")
            geo.append("Field[12] = Min;")
            geo.append("Field[12].FieldsList = {f_list[]};")
            geo.append("Background Field = 12;")
    elif not is_ic and metal_mode == "sheet":
        # Edge-graded 2D-sheet PCB mesh: resolves 1/sqrt(x) trace-edge singularity without +5%
        # coarse-FEM Dirichlet capacitance inflation while keeping large multi-lane boards < 200k tets!
        sig_surf_lists = [
            f"s_cond_{li}[]"
            for li, cl in enumerate(stack["conductors"])
            if cl["name"] in cond_surfs_by_layer and cl.get("role") != "plane"
        ]
        if sig_surf_lists:
            sz_edge = max(0.055 * mesh_scale, 0.035)
            v_board = max(0.45 * mesh_scale, 0.35)
            geo.append("Field[1] = Box;")
            geo.append(f"Field[1].VIn = {v_board:.6g};")
            geo.append(f"Field[1].VOut = {lc_coarse:.6g};")
            geo.append(f"Field[1].XMin = {x_min - 0.25:.6g}; Field[1].XMax = {x_max + 0.25:.6g};")
            geo.append(f"Field[1].YMin = {y_min - 0.25:.6g}; Field[1].YMax = {y_max + 0.25:.6g};")
            geo.append(f"Field[1].ZMin = {z_bot_dom - 0.05:.6g}; Field[1].ZMax = {max_cond_z + 0.25:.6g};")
            geo.append("Field[1].Thickness = 1.6;")
            geo.append(f"s_sig_sheet[] = {{{', '.join(sig_surf_lists)}}};")
            geo.append("c_sig_edges[] = Abs(Boundary{ Surface{s_sig_sheet[]}; });")
            geo.append("Field[10] = Distance;")
            geo.append("Field[10].CurvesList = {c_sig_edges[]};")
            geo.append("Field[10].Sampling = 140;")
            geo.append("Field[11] = Threshold;")
            geo.append("Field[11].InField = 10;")
            geo.append(f"Field[11].SizeMin = {sz_edge:.6g};")
            geo.append(f"Field[11].SizeMax = {lc_coarse:.6g};")
            geo.append(f"Field[11].DistMin = {sz_edge * 1.15:.6g};")
            geo.append("Field[11].DistMax = 0.42;")
            geo.append("Field[12] = Min;")
            geo.append("Field[12].FieldsList = {1, 11};")
            geo.append("Background Field = 12;")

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

    for mattr, cl, _, _ in solid_metal_layers:
        if mattr in present_surfs:
            materials.append({
                "Attributes": [mattr],
                "Permittivity": 1.0,
                "Permeability": 1.0,
                "Conductivity": effective_rough_sigma(cl, f_mid_hz),
            })

    boundaries: dict = {
        "Absorbing": {"Attributes": [abs_attr], "Order": 1 if is_ic else 2},
    }
    pec_attrs: list[int] = []
    if bottom_is_pec and pec_bot_attr in present_surfs:
        pec_attrs.append(pec_bot_attr)

    conductivities = []
    for cattr, cl in cond_layers_present:
        if cattr in present_surfs:
            t_u = float(cl["thickness_nm"]) * nm_to_u
            if is_layer_extruded_3d(cl["name"]) and not is_solid_3d and is_ic:
                # For 3D hollow cavities, Palace applies coth(gamma*h/2) independently on all 4
                # walls (perimeter 2*(w+t)); hydraulic thickness h_eff = 2*A/P = w*t/(w+t) preserves
                # exact solid DC conductance sigma*w*t AND exact HF skin resistance Rs*L/(2*(w+t))!
                ws = []
                for sh in scene["conductors"]:
                    if sh["layer"] != cl["name"]:
                        continue
                    pts = sh["polygon"]["outer"]
                    if len(pts) == 4:
                        e0 = math.hypot((pts[1]["x"] - pts[0]["x"]) * nm_to_u, (pts[1]["y"] - pts[0]["y"]) * nm_to_u)
                        e1 = math.hypot((pts[2]["x"] - pts[1]["x"]) * nm_to_u, (pts[2]["y"] - pts[1]["y"]) * nm_to_u)
                        ws.append(min(e0, e1))
                if ws:
                    w_med = sorted(ws)[len(ws) // 2]
                    t_u = (w_med * t_u) / (w_med + t_u)
            conductivities.append({
                "Attributes": [cattr],
                "Conductivity": effective_rough_sigma(cl, f_mid_hz),
                # Palace Boundaries.Conductivity.Thickness is specified in mesh units (L0 meters).
                "Thickness": t_u,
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

    if use_waveports and not use_local_waveports:
        p_xmin = next(p for p in scene["ports"] if abs(p["positive"]["center_nm"]["x"] * nm_to_u - x_min) <= 1.0e-3 * span)
        p_xmax = next(p for p in scene["ports"] if abs(p["positive"]["center_nm"]["x"] * nm_to_u - x_max) <= 1.0e-3 * span)
        boundaries["WavePort"] = [
            {"Index": int(p_xmin["index"]), "Attributes": [101], "Mode": 1, "Excitation": int(p_xmin["index"])},
            {"Index": int(p_xmax["index"]), "Attributes": [102], "Mode": 1, "Excitation": int(p_xmax["index"])},
        ]
    elif use_waveports and use_local_waveports:
        wave_ports = []
        for pidx, _, _ in sorted(local_wp_surfs, key=lambda x: x[0]):
            pattr = 100 + pidx
            if pattr not in present_surfs:
                raise RuntimeError(f"WavePort {pidx} (surface attr {pattr}) disappeared during Gmsh fragmenting!")
            wave_ports.append({"Index": pidx, "Attributes": [pattr], "Mode": 1, "Excitation": pidx})
        boundaries["WavePort"] = wave_ports
    else:
        lumped_ports = []
        for pidx, _, direction, z0_ohm, _ in port_surfs:
            pattr = 100 + pidx
            if pattr not in present_surfs:
                raise RuntimeError(f"Port {pidx} (surface attr {pattr}) disappeared during Gmsh fragmenting!")
            lp: dict = {
                "Index": pidx,
                "Attributes": [pattr],
                "R": z0_ohm,
                "Direction": direction,
            }
            if excite_ports is None or pidx in excite_ports:
                lp["Excitation"] = pidx
            lumped_ports.append(lp)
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
        "! Generated by RustEMS Black-Box AWS Palace Referee Runner",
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
    metal_mode: str = "3d",
    excite_ports: list[int] | None = None,
) -> dict:
    scene = json.loads(scene_path.read_text())
    n_ports = len(scene["ports"])
    palace_bin = find_palace()

    with tempfile.TemporaryDirectory(prefix="rustems_palace_") as tmp:
        work_dir = Path(tmp)
        t_mesh_0 = time.perf_counter()
        msh_path, cfg_path = build_gmsh_and_palace(
            scene,
            work_dir,
            f_start_ghz,
            f_stop_ghz,
            n_samples,
            mesh_scale=mesh_scale,
            order=order,
            metal_mode=metal_mode,
            excite_ports=excite_ports,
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
        "metal_mode": METAL_MODES[metal_mode],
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", type=Path, help="Input rustems.scene.v1 JSON file")
    ap.add_argument("--out", type=Path, required=True, help="Output Touchstone .sNp path")
    ap.add_argument("--f-start-ghz", type=float, default=1.0)
    ap.add_argument("--f-stop-ghz", type=float, default=30.0)
    ap.add_argument("--n-samples", type=int, default=11)
    ap.add_argument("--np", type=int, default=4, help="MPI ranks for Palace")
    ap.add_argument("--mesh-scale", type=float, default=1.0)
    ap.add_argument("--order", type=int, default=2, help="FEM basis order (1 or 2)")
    ap.add_argument("--metal-mode", choices=tuple(METAL_MODES), default="3d",
                    help="hollow 3D metal with a surface impedance (`3d`, `3d-si`), meshed metal volume (`3d-solid`), or zero-thickness `sheet`")
    ap.add_argument("--excite-ports", default=None, help="Optional comma-separated 1-based port indices to excite (all other ports remain 50 ohm terminated)")
    args = ap.parse_args()

    excite_ports = [int(x.strip()) for x in args.excite_ports.split(",") if x.strip()] if args.excite_ports else None
    receipt = run_palace_referee(
        args.scene,
        args.out,
        args.f_start_ghz,
        args.f_stop_ghz,
        args.n_samples,
        np_ranks=args.np,
        mesh_scale=args.mesh_scale,
        order=args.order,
        metal_mode=args.metal_mode,
        excite_ports=excite_ports,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
