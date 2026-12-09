#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 RustEDA contributors
"""Deterministic generator for the RustEMS Phase 0/1 golden benchmark corpus:
  - fixtures/stackups/*.json (all 6 embedded IC & PCB stackups)
  - fixtures/analytical/*.scene.json (5 closed-form analytical fixtures)
  - fixtures/ic/*.gds + ihp_bondwire_pad.scene.json (6 IHP SG13G2 passives + bondwire)
  - fixtures/pcb/*.kicad_pcb + *.ports.json (4 DRC-clean KiCad RF PCBs + 4 hostile controls)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"


# ---------------------------------------------------------------------------
# Minimal clean-room binary GDSII encoder (1 nm DBU, 0.001 um user unit)
# ---------------------------------------------------------------------------
def _encode_gds_real8(val: float) -> bytes:
    if val == 0.0:
        return b"\x00" * 8
    neg = val < 0.0
    v = abs(val)
    exp = 0
    while v >= 1.0:
        v /= 16.0
        exp += 1
    while v < 1.0 / 16.0:
        v *= 16.0
        exp -= 1
    mant = int(round(v * (1 << 56)))
    b0 = ((exp + 64) & 0x7F) | (0x80 if neg else 0)
    return bytes([b0]) + mant.to_bytes(7, "big")


def _gds_rec(code: int, payload: bytes = b"") -> bytes:
    return struct.pack(">HH", 4 + len(payload), code) + payload


def _gds_ascii(code: int, text: str) -> bytes:
    raw = text.encode("ascii")
    if len(raw) % 2 == 1:
        raw += b"\x00"
    return _gds_rec(code, raw)


def write_gds(path: Path, cell: str, polys: list[tuple[int, int, list[tuple[int, int]]]],
              texts: list[tuple[int, int, int, int, str]]) -> None:
    out = bytearray()
    out += _gds_rec(0x0002, struct.pack(">h", 600))
    out += _gds_rec(0x0102, b"\x00" * 24)
    out += _gds_ascii(0x0206, cell)
    out += _gds_rec(0x0305, _encode_gds_real8(1e-3) + _encode_gds_real8(1e-9))
    out += _gds_rec(0x0502, b"\x00" * 24)
    out += _gds_ascii(0x0606, cell)
    for layer, dtype, pts in polys:
        out += _gds_rec(0x0800)
        out += _gds_rec(0x0D02, struct.pack(">h", layer))
        out += _gds_rec(0x0E02, struct.pack(">h", dtype))
        closed = list(pts)
        if closed[0] != closed[-1]:
            closed.append(closed[0])
        xy = b"".join(struct.pack(">ii", int(x), int(y)) for x, y in closed)
        out += _gds_rec(0x1003, xy)
        out += _gds_rec(0x1100)
    for layer, ttype, x, y, text in texts:
        out += _gds_rec(0x0C00)
        out += _gds_rec(0x0D02, struct.pack(">h", layer))
        out += _gds_rec(0x1602, struct.pack(">h", ttype))
        out += _gds_rec(0x1003, struct.pack(">ii", int(x), int(y)))
        out += _gds_ascii(0x1906, text)
        out += _gds_rec(0x1100)
    out += _gds_rec(0x0700)
    out += _gds_rec(0x0400)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))


def rect_pts(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def thick_segment_poly(x0: float, y0: float, x1: float, y1: float, w: float) -> list[tuple[int, int]]:
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    nx, ny = -dy / L * (0.5 * w), dx / L * (0.5 * w)
    # Slight miter overlap extension (0.35 * w) ensures clean manifold corners without gaps
    ext = 0.25 * w
    ux, uy = dx / L * ext, dy / L * ext
    return [
        (int(round(x0 - ux + nx)), int(round(y0 - uy + ny))),
        (int(round(x1 + ux + nx)), int(round(y1 + uy + ny))),
        (int(round(x1 + ux - nx)), int(round(y1 + uy - ny))),
        (int(round(x0 - ux - nx)), int(round(y0 - uy - ny))),
    ]


def octagonal_ring_segments(radius_nm: float, w_nm: float, gap_bottom_nm: float = 0.0) -> list[list[tuple[int, int]]]:
    """Generates an 8-sided regular octagonal turn centered at (0,0) with circumradius radius_nm."""
    # Vertices at angles 22.5 + k*45 deg, ordered starting from bottom-right of gap
    verts = []
    for k in range(8):
        ang = math.radians(-67.5 + k * 45.0)
        verts.append((radius_nm * math.cos(ang), radius_nm * math.sin(ang)))
    segs = []
    # Side 0..6 are continuous around right -> top -> left -> bottom-left
    for k in range(7):
        segs.append(thick_segment_poly(verts[k][0], verts[k][1], verts[k + 1][0], verts[k + 1][1], w_nm))
    if gap_bottom_nm <= 0.0:
        segs.append(thick_segment_poly(verts[7][0], verts[7][1], verts[0][0], verts[0][1], w_nm))
    else:
        # Bottom edge split by port gap around x = 0
        y_bot = verts[0][1]
        segs.append(thick_segment_poly(verts[7][0], y_bot, -0.5 * gap_bottom_nm, y_bot, w_nm))
        segs.append(thick_segment_poly(0.5 * gap_bottom_nm, y_bot, verts[0][0], y_bot, w_nm))
    return segs


# ---------------------------------------------------------------------------
# Stackup JSON generators (aligned identically with rustems-stack presets)
# ---------------------------------------------------------------------------
def make_ihp_stackup() -> dict:
    return {
        "schema": "rustems.stackup.v1",
        "name": "ihp-sg13g2",
        "domain": "ic",
        "bottom_boundary": "perfect_electric_conductor",
        "top_boundary": "open_half_space",
        "dielectrics": [
            {"name": "SiSubstrate", "z_bottom_nm": -200000, "z_top_nm": 0,
             "model": {"kind": "constant", "eps_r": 11.9, "tan_delta": 0.0, "sigma_s_per_m": 2.0}},
            {"name": "SiO2", "z_bottom_nm": 0, "z_top_nm": 15730,
             "model": {"kind": "constant", "eps_r": 4.1, "tan_delta": 0.0005, "sigma_s_per_m": 0.0}},
            {"name": "Passivation", "z_bottom_nm": 15730, "z_top_nm": 16130,
             "model": {"kind": "constant", "eps_r": 6.6, "tan_delta": 0.001, "sigma_s_per_m": 0.0}},
            {"name": "Air", "z_bottom_nm": 16130, "z_top_nm": 500000,
             "model": {"kind": "constant", "eps_r": 1.0, "tan_delta": 0.0, "sigma_s_per_m": 0.0}},
        ],
        "conductors": [
            {"name": "Metal1", "role": "signal", "z_bottom_nm": 1040, "thickness_nm": 420,
             "sigma_s_per_m": 2.164502e7, "roughness": {"kind": "smooth"},
             "gds_drawing": [{"layer": 8, "datatype": 0}], "gds_label": [{"layer": 8, "datatype": 1}]},
            {"name": "Metal5", "role": "signal", "z_bottom_nm": 5090, "thickness_nm": 490,
             "sigma_s_per_m": 2.319109e7, "roughness": {"kind": "smooth"},
             "gds_drawing": [{"layer": 67, "datatype": 0}], "gds_label": [{"layer": 67, "datatype": 1}]},
            {"name": "MIM", "role": "mim_plate", "z_bottom_nm": 5604, "thickness_nm": 150,
             "sigma_s_per_m": 6.666667e6, "roughness": {"kind": "smooth"},
             "gds_drawing": [{"layer": 36, "datatype": 0}], "gds_label": []},
            {"name": "TopMetal1", "role": "signal", "z_bottom_nm": 6430, "thickness_nm": 2000,
             "sigma_s_per_m": 2.777778e7, "roughness": {"kind": "smooth"},
             "gds_drawing": [{"layer": 126, "datatype": 0}], "gds_label": [{"layer": 126, "datatype": 1}]},
            {"name": "TopMetal2", "role": "signal", "z_bottom_nm": 11230, "thickness_nm": 3000,
             "sigma_s_per_m": 3.030303e7, "roughness": {"kind": "smooth"},
             "gds_drawing": [{"layer": 134, "datatype": 0}], "gds_label": [{"layer": 134, "datatype": 1}]},
        ],
        "vias": [
            {"name": "Vmim", "lower_layer": "MIM", "upper_layer": "TopMetal1",
             "z_bottom_nm": 5754, "thickness_nm": 676, "sigma_s_per_m": 1.74e6,
             "resistance_ohm_per_cut": 2.2, "gds_cut": [{"layer": 129, "datatype": 0}]},
            {"name": "TopVia1", "lower_layer": "Metal5", "upper_layer": "TopMetal1",
             "z_bottom_nm": 5580, "thickness_nm": 850, "sigma_s_per_m": 2.19e6,
             "resistance_ohm_per_cut": 2.2, "gds_cut": [{"layer": 125, "datatype": 0}]},
            {"name": "TopVia2", "lower_layer": "TopMetal1", "upper_layer": "TopMetal2",
             "z_bottom_nm": 8430, "thickness_nm": 2800, "sigma_s_per_m": 3.14e6,
             "resistance_ohm_per_cut": 1.1, "gds_cut": [{"layer": 133, "datatype": 0}]},
        ],
    }


def make_ro4350b_2l_stackup() -> dict:
    return {
        "schema": "rustems.stackup.v1",
        "name": "ro4350b-2l",
        "domain": "pcb",
        "bottom_boundary": "perfect_electric_conductor",
        "top_boundary": "open_half_space",
        "dielectrics": [
            {"name": "RO4350B_Core", "z_bottom_nm": 0, "z_top_nm": 254000,
             "model": {"kind": "djordjevic_sarkar", "eps_r_ref": 3.66, "tan_delta_ref": 0.0037,
                       "f_ref_hz": 10e9, "f_low_hz": 1e4, "f_high_hz": 1e12, "sigma_s_per_m": 0.0}},
            {"name": "Air", "z_bottom_nm": 254000, "z_top_nm": 5000000,
             "model": {"kind": "constant", "eps_r": 1.0, "tan_delta": 0.0, "sigma_s_per_m": 0.0}},
        ],
        "conductors": [
            {"name": "B.Cu", "role": "plane", "z_bottom_nm": -35000, "thickness_nm": 35000,
             "sigma_s_per_m": 5.8e7, "roughness": {"kind": "huray_snowball", "snowball_radius_um": 0.5, "surface_ratio": 1.5},
             "kicad_name": "B.Cu"},
            {"name": "F.Cu", "role": "signal", "z_bottom_nm": 254000, "thickness_nm": 35000,
             "sigma_s_per_m": 5.8e7, "roughness": {"kind": "huray_snowball", "snowball_radius_um": 0.5, "surface_ratio": 1.5},
             "kicad_name": "F.Cu"},
        ],
        "vias": [
            {"name": "ThruVia", "lower_layer": "B.Cu", "upper_layer": "F.Cu",
             "z_bottom_nm": 0, "thickness_nm": 254000, "sigma_s_per_m": 5.8e7},
        ],
    }


def make_ro4350b_4l_stackup() -> dict:
    return {
        "schema": "rustems.stackup.v1",
        "name": "ro4350b-4l",
        "domain": "pcb",
        "bottom_boundary": "open_half_space",
        "top_boundary": "open_half_space",
        "dielectrics": [
            {"name": "AirBottom", "z_bottom_nm": -5000000, "z_top_nm": 0,
             "model": {"kind": "constant", "eps_r": 1.0, "tan_delta": 0.0, "sigma_s_per_m": 0.0}},
            {"name": "RO4350B_Bot", "z_bottom_nm": 0, "z_top_nm": 254000,
             "model": {"kind": "djordjevic_sarkar", "eps_r_ref": 3.66, "tan_delta_ref": 0.0037,
                       "f_ref_hz": 10e9, "f_low_hz": 1e4, "f_high_hz": 1e12, "sigma_s_per_m": 0.0}},
            {"name": "RO4450F_Mid", "z_bottom_nm": 254000, "z_top_nm": 762000,
             "model": {"kind": "djordjevic_sarkar", "eps_r_ref": 3.52, "tan_delta_ref": 0.0040,
                       "f_ref_hz": 10e9, "f_low_hz": 1e4, "f_high_hz": 1e12, "sigma_s_per_m": 0.0}},
            {"name": "RO4350B_Top", "z_bottom_nm": 762000, "z_top_nm": 1016000,
             "model": {"kind": "djordjevic_sarkar", "eps_r_ref": 3.66, "tan_delta_ref": 0.0037,
                       "f_ref_hz": 10e9, "f_low_hz": 1e4, "f_high_hz": 1e12, "sigma_s_per_m": 0.0}},
            {"name": "AirTop", "z_bottom_nm": 1016000, "z_top_nm": 6000000,
             "model": {"kind": "constant", "eps_r": 1.0, "tan_delta": 0.0, "sigma_s_per_m": 0.0}},
        ],
        "conductors": [
            {"name": "B.Cu", "role": "signal", "z_bottom_nm": -35000, "thickness_nm": 35000,
             "sigma_s_per_m": 5.8e7, "roughness": {"kind": "huray_snowball", "snowball_radius_um": 0.5, "surface_ratio": 1.5},
             "kicad_name": "B.Cu"},
            {"name": "In2.Cu", "role": "plane", "z_bottom_nm": 254000, "thickness_nm": 35000,
             "sigma_s_per_m": 5.8e7, "roughness": {"kind": "huray_snowball", "snowball_radius_um": 0.5, "surface_ratio": 1.5},
             "kicad_name": "In2.Cu"},
            {"name": "In1.Cu", "role": "plane", "z_bottom_nm": 727000, "thickness_nm": 35000,
             "sigma_s_per_m": 5.8e7, "roughness": {"kind": "huray_snowball", "snowball_radius_um": 0.5, "surface_ratio": 1.5},
             "kicad_name": "In1.Cu"},
            {"name": "F.Cu", "role": "signal", "z_bottom_nm": 1016000, "thickness_nm": 35000,
             "sigma_s_per_m": 5.8e7, "roughness": {"kind": "huray_snowball", "snowball_radius_um": 0.5, "surface_ratio": 1.5},
             "kicad_name": "F.Cu"},
        ],
        "vias": [
            {"name": "ThruVia", "lower_layer": "B.Cu", "upper_layer": "F.Cu",
             "z_bottom_nm": 0, "thickness_nm": 1016000, "sigma_s_per_m": 5.8e7},
        ],
    }


def poly_json(pts: list[tuple[int, int]], holes: list[list[tuple[int, int]]] | None = None) -> dict:
    return {
        "outer": [{"x": int(x), "y": int(y)} for x, y in pts],
        "holes": [[{"x": int(x), "y": int(y)} for x, y in h] for h in (holes or [])],
    }


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


# ---------------------------------------------------------------------------
# 1. Analytical fixtures (5)
# ---------------------------------------------------------------------------
def generate_analytical_fixtures() -> None:
    d = FIXTURES / "analytical"
    ro2 = make_ro4350b_2l_stackup()
    ro4 = make_ro4350b_4l_stackup()
    ihp = make_ihp_stackup()

    # 1. 50 Ohm microstrip (10 mil RO4350B, W=0.52 mm, L=10 mm)
    write_json(d / "microstrip_50ohm_ro4350b.scene.json", {
        "schema": "rustems.scene.v1",
        "name": "microstrip_50ohm_ro4350b",
        "source": "synthetic",
        "stackup": ro2,
        "conductors": [
            {"id": 1, "net": "GND", "layer": "B.Cu", "polygon": poly_json(rect_pts(0, -3000000, 10000000, 3000000))},
            {"id": 2, "net": "RF", "layer": "F.Cu", "polygon": poly_json(rect_pts(0, -260000, 10000000, 260000)), "param_tag": "signal_trace"},
        ],
        "vias": [], "bondwires": [],
        "ports": [
            {"index": 1, "name": "P1", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"layer": "F.Cu", "center_nm": {"x": 0, "y": 0}, "width_nm": 520000, "direction_deg": 180.0, "net": "RF"}},
            {"index": 2, "name": "P2", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"layer": "F.Cu", "center_nm": {"x": 10000000, "y": 0}, "width_nm": 520000, "direction_deg": 0.0, "net": "RF"}},
        ],
    })

    # 2. 50 Ohm GCPW + stitching via fence (10 mil RO4350B, W=0.40 mm, G=0.20 mm, L=10 mm)
    vias = []
    vid = 1
    for ix in range(1, 10):
        x = ix * 1000000
        for sy in (-800000, 800000):
            vias.append({"id": vid, "net": "GND", "center_nm": {"x": x, "y": sy}, "radius_nm": 150000,
                         "lower_layer": "B.Cu", "upper_layer": "F.Cu"})
            vid += 1
    write_json(d / "gcpw_50ohm_ro4350b.scene.json", {
        "schema": "rustems.scene.v1",
        "name": "gcpw_50ohm_ro4350b",
        "source": "synthetic",
        "stackup": ro2,
        "conductors": [
            {"id": 1, "net": "GND", "layer": "B.Cu", "polygon": poly_json(rect_pts(0, -3000000, 10000000, 3000000))},
            {"id": 2, "net": "RF", "layer": "F.Cu", "polygon": poly_json(rect_pts(0, -200000, 10000000, 200000)), "param_tag": "signal_trace"},
            {"id": 3, "net": "GND", "layer": "F.Cu", "polygon": poly_json(rect_pts(0, 400000, 10000000, 3000000)), "role_override": "plane"},
            {"id": 4, "net": "GND", "layer": "F.Cu", "polygon": poly_json(rect_pts(0, -3000000, 10000000, -400000)), "role_override": "plane"},
        ],
        "vias": vias, "bondwires": [],
        "ports": [
            {"index": 1, "name": "P1", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"layer": "F.Cu", "center_nm": {"x": 0, "y": 0}, "width_nm": 400000, "direction_deg": 180.0, "net": "RF"}},
            {"index": 2, "name": "P2", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"layer": "F.Cu", "center_nm": {"x": 10000000, "y": 0}, "width_nm": 400000, "direction_deg": 0.0, "net": "RF"}},
        ],
    })

    # 3. Single-turn octagonal loop (R=50 um, W=6 um on TopMetal2)
    segs = octagonal_ring_segments(50000.0, 6000.0, gap_bottom_nm=12000.0)
    conds = [{"id": i + 1, "net": "LOOP", "layer": "TopMetal2", "polygon": poly_json(s)} for i, s in enumerate(segs)]
    y_bot = int(round(-50000.0 * math.sin(math.radians(67.5))))
    write_json(d / "loop_1turn_octagonal.scene.json", {
        "schema": "rustems.scene.v1",
        "name": "loop_1turn_octagonal",
        "source": "synthetic",
        "stackup": ihp,
        "conductors": conds,
        "vias": [], "bondwires": [],
        "ports": [
            {"index": 1, "name": "P1", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"layer": "TopMetal2", "center_nm": {"x": -6000, "y": y_bot}, "width_nm": 6000, "direction_deg": 0.0, "net": "LOOP"}},
            {"index": 2, "name": "P2", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"layer": "TopMetal2", "center_nm": {"x": 6000, "y": y_bot}, "width_nm": 6000, "direction_deg": 180.0, "net": "LOOP"}},
        ],
    })

    # 4. Parallel-plate MIM cap (20x20 um^2, MIM over Metal5)
    write_json(d / "mim_cap_20x20um.scene.json", {
        "schema": "rustems.scene.v1",
        "name": "mim_cap_20x20um",
        "source": "synthetic",
        "stackup": ihp,
        "conductors": [
            {"id": 1, "net": "BOT", "layer": "Metal5", "polygon": poly_json(rect_pts(-12000, -10000, 12000, 10000))},
            {"id": 2, "net": "TOP", "layer": "MIM", "polygon": poly_json(rect_pts(-10000, -10000, 10000, 10000))},
        ],
        "vias": [], "bondwires": [],
        "ports": [
            {"index": 1, "name": "P1", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"layer": "MIM", "center_nm": {"x": -10000, "y": 0}, "width_nm": 20000, "direction_deg": 180.0, "net": "TOP"}},
            {"index": 2, "name": "P2", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"layer": "Metal5", "center_nm": {"x": 12000, "y": 0}, "width_nm": 20000, "direction_deg": 0.0, "net": "BOT"}},
        ],
    })

    # 5. Cylindrical via (4L RO4350B, H=1.016 mm, R=0.15 mm)
    hole = [(int(round(450000 * math.cos(2 * math.pi * k / 12))), int(round(450000 * math.sin(2 * math.pi * k / 12)))) for k in range(12)]
    write_json(d / "via_cylindrical_ro4350b.scene.json", {
        "schema": "rustems.scene.v1",
        "name": "via_cylindrical_ro4350b",
        "source": "synthetic",
        "stackup": ro4,
        "conductors": [
            {"id": 1, "net": "SIG", "layer": "F.Cu", "polygon": poly_json(rect_pts(-2000000, -260000, 260000, 260000))},
            {"id": 2, "net": "GND", "layer": "In1.Cu", "polygon": poly_json(rect_pts(-2000000, -2000000, 2000000, 2000000), [hole])},
            {"id": 3, "net": "GND", "layer": "In2.Cu", "polygon": poly_json(rect_pts(-2000000, -2000000, 2000000, 2000000), [hole])},
            {"id": 4, "net": "SIG", "layer": "B.Cu", "polygon": poly_json(rect_pts(-260000, -260000, 2000000, 260000))},
        ],
        "vias": [
            {"id": 1, "net": "SIG", "center_nm": {"x": 0, "y": 0}, "radius_nm": 150000, "lower_layer": "B.Cu", "upper_layer": "F.Cu"},
            {"id": 2, "net": "GND", "center_nm": {"x": 0, "y": 800000}, "radius_nm": 150000, "lower_layer": "In2.Cu", "upper_layer": "In1.Cu"},
            {"id": 3, "net": "GND", "center_nm": {"x": 0, "y": -800000}, "radius_nm": 150000, "lower_layer": "In2.Cu", "upper_layer": "In1.Cu"},
        ],
        "bondwires": [],
        "ports": [
            {"index": 1, "name": "P1", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"layer": "F.Cu", "center_nm": {"x": -2000000, "y": 0}, "width_nm": 520000, "direction_deg": 180.0, "net": "SIG"}},
            {"index": 2, "name": "P2", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"layer": "B.Cu", "center_nm": {"x": 2000000, "y": 0}, "width_nm": 520000, "direction_deg": 0.0, "net": "SIG"}},
        ],
    })


# ---------------------------------------------------------------------------
# 2. IHP SG13G2 IC RF passive GDSII fixtures (6 GDS + 1 bondwire scene)
# ---------------------------------------------------------------------------
def generate_ic_fixtures() -> None:
    d = FIXTURES / "ic"
    d.mkdir(parents=True, exist_ok=True)
    L_M1, L_M5, L_MIM, L_TM1, L_TM2 = 8, 67, 36, 126, 134
    V_MIM, V_TV1, V_TV2 = 129, 125, 133

    def make_port_entry(name: str, pos_layer: str, x_nm: int, y_nm: int, w_nm: int,
                        direction_deg: float, neg_layer: str = "Metal1") -> dict:
        return {
            "name": name,
            "kind": "edge",
            "z0_ohm": 50.0,
            "positive": {
                "mode": "coordinate",
                "layer": pos_layer,
                "x_mm": x_nm * 1e-6,
                "y_mm": y_nm * 1e-6,
                "width_mm": w_nm * 1e-6,
                "direction_deg": direction_deg,
                "net": name,
            },
            "negative": {
                "mode": "coordinate",
                "layer": neg_layer,
                "x_mm": x_nm * 1e-6,
                "y_mm": y_nm * 1e-6,
                "width_mm": w_nm * 1e-6,
                "direction_deg": direction_deg,
                "net": "GND_REF",
            },
        }

    # 1. 1-turn octagonal spiral inductor on TopMetal2 (D_out=120 um, W=8 um) + Metal1 GSG ref bar
    segs1 = octagonal_ring_segments(60000.0, 8000.0, gap_bottom_nm=16000.0)
    y_bot1 = int(round(-60000.0 * math.sin(math.radians(67.5))))
    y_p1 = y_bot1 - 30000
    polys1 = [(L_TM2, 0, s) for s in segs1]
    polys1.append((L_TM2, 0, rect_pts(-12000, y_p1, -4000, y_bot1)))
    polys1.append((L_TM2, 0, rect_pts(4000, y_p1, 12000, y_bot1)))
    polys1.append((L_M1, 0, rect_pts(-24000, y_p1 - 6000, 24000, y_p1 + 6000)))
    texts1 = [
        (L_TM2, 1, -8000, y_p1, "P1"),
        (L_TM2, 1, 8000, y_p1, "P2"),
    ]
    write_gds(d / "ihp_ind_1turn_oct.gds", "ihp_ind_1turn_oct", polys1, texts1)
    write_json(d / "ihp_ind_1turn_oct.ports.json", {
        "schema": "rustems.ports.v1",
        "ports": [
            make_port_entry("P1", "TopMetal2", -8000, y_p1, 8000, 270.0),
            make_port_entry("P2", "TopMetal2", 8000, y_p1, 8000, 270.0),
        ],
    })

    # 2. 3-turn octagonal spiral inductor on TopMetal2 + TopMetal1 underpass + TopVia2 + Metal1 GSG bar
    def build_3turn_polys() -> tuple[list[tuple[int, int, list[tuple[int, int]]]], list[tuple[int, int, int, int, str]], dict]:
        w, sp = 6000.0, 6000.0
        pitch = w + sp
        n_turns = 3
        r_outer = 100000.0
        polys: list[tuple[int, int, list[tuple[int, int]]]] = []
        # True continuous 3-turn octagonal spiral: each turn steps inward cleanly across the
        # bottom edge from bottom-left of turn k to bottom-right of turn k+1 (zero self-shorting!).
        radii = [r_outer - k * pitch for k in range(n_turns)]
        ring_verts = []
        for r in radii:
            verts = [(r * math.cos(math.radians(-67.5 + j * 45.0)),
                      r * math.sin(math.radians(-67.5 + j * 45.0))) for j in range(8)]
            ring_verts.append(verts)
        for k in range(n_turns):
            v = ring_verts[k]
            for j in range(7):
                polys.append((L_TM2, 0, thick_segment_poly(v[j][0], v[j][1], v[j + 1][0], v[j + 1][1], w)))
            if k < n_turns - 1:
                vn = ring_verts[k + 1]
                polys.append((L_TM2, 0, thick_segment_poly(v[7][0], v[7][1], vn[0][0], vn[0][1], w)))
        x_in, y_in = ring_verts[-1][7]
        x_out_r, y_out = ring_verts[0][0]
        x_p1 = int(round(x_out_r))
        x_p2 = int(round(x_in))
        y_port = int(round(y_out - 35000.0))
        polys.append((L_TM2, 0, rect_pts(x_p1 - 3000, y_port, x_p1 + 3000, int(round(y_out)))))
        polys.append((L_TM1, 0, rect_pts(x_p2 - 3000, y_port, x_p2 + 3000, int(round(y_in)) + 3000)))
        polys.append((V_TV2, 0, rect_pts(x_p2 - 2000, int(round(y_in)) - 2000, x_p2 + 2000, int(round(y_in)) + 2000)))
        # On-wafer Metal1 GSG local ground bar directly under P1 & P2 probe launch
        polys.append((L_M1, 0, rect_pts(min(x_p1, x_p2) - 16000, y_port - 6000, max(x_p1, x_p2) + 16000, y_port + 6000)))
        texts = [
            (L_TM2, 1, x_p1, y_port, "P1"),
            (L_TM1, 1, x_p2, y_port, "P2"),
        ]
        pmap = {
            "schema": "rustems.ports.v1",
            "ports": [
                make_port_entry("P1", "TopMetal2", x_p1, y_port, 6000, 270.0),
                make_port_entry("P2", "TopMetal1", x_p2, y_port, 6000, 270.0),
            ],
        }
        return polys, texts, pmap

    p3, t3, pm3 = build_3turn_polys()
    write_gds(d / "ihp_ind_3turn_oct.gds", "ihp_ind_3turn_oct", p3, t3)
    write_json(d / "ihp_ind_3turn_oct.ports.json", pm3)

    # 3. 3-turn spiral inductor WITH Metal1 Patterned Ground Shield (PGS)
    p3_pgs = list(p3)
    for y_slot in range(-80000, 85000, 16000):
        p3_pgs.append((L_M1, 0, rect_pts(-95000, y_slot - 3000, -6000, y_slot + 3000)))
        p3_pgs.append((L_M1, 0, rect_pts(6000, y_slot - 3000, 95000, y_slot + 3000)))
    p3_pgs.append((L_M1, 0, rect_pts(-98000, -85000, -92000, 85000)))
    p3_pgs.append((L_M1, 0, rect_pts(92000, -85000, 98000, 85000)))
    write_gds(d / "ihp_ind_3turn_pgs.gds", "ihp_ind_3turn_pgs", p3_pgs, t3)
    write_json(d / "ihp_ind_3turn_pgs.ports.json", pm3)

    # 4. 1:1 Stacked RF Transformer / Balun (TopMetal2 primary + TopMetal1 secondary) + Metal1 GSG bars
    polys_xf = []
    for s in octagonal_ring_segments(70000.0, 8000.0, gap_bottom_nm=18000.0):
        polys_xf.append((L_TM2, 0, s))
    for s in octagonal_ring_segments(70000.0, 8000.0, gap_bottom_nm=18000.0):
        polys_xf.append((L_TM1, 0, [(-x, -y) for x, y in s]))
    yb = int(round(-70000.0 * math.sin(math.radians(67.5))))
    yt = -yb
    yp_bot = yb - 25000
    yp_top = yt + 25000
    polys_xf.append((L_TM2, 0, rect_pts(-13000, yp_bot, -5000, yb)))
    polys_xf.append((L_TM2, 0, rect_pts(5000, yp_bot, 13000, yb)))
    polys_xf.append((L_TM1, 0, rect_pts(-13000, yt, -5000, yp_top)))
    polys_xf.append((L_TM1, 0, rect_pts(5000, yt, 13000, yp_top)))
    polys_xf.append((L_M1, 0, rect_pts(-24000, yp_bot - 6000, 24000, yp_bot + 6000)))
    polys_xf.append((L_M1, 0, rect_pts(-24000, yp_top - 6000, 24000, yp_top + 6000)))
    texts_xf = [
        (L_TM2, 1, -9000, yp_bot, "P1"),
        (L_TM2, 1, 9000, yp_bot, "P2"),
        (L_TM1, 1, -9000, yp_top, "P3"),
        (L_TM1, 1, 9000, yp_top, "P4"),
    ]
    write_gds(d / "ihp_xfmr_1to1_balun.gds", "ihp_xfmr_1to1_balun", polys_xf, texts_xf)
    write_json(d / "ihp_xfmr_1to1_balun.ports.json", {
        "schema": "rustems.ports.v1",
        "ports": [
            make_port_entry("P1", "TopMetal2", -9000, yp_bot, 8000, 270.0),
            make_port_entry("P2", "TopMetal2", 9000, yp_bot, 8000, 270.0),
            make_port_entry("P3", "TopMetal1", -9000, yp_top, 8000, 90.0),
            make_port_entry("P4", "TopMetal1", 9000, yp_top, 8000, 90.0),
        ],
    })

    # 5. 50 Ohm TopMetal2 CPW line (L=400 um, W=12 um, G=6 um, side GND strips + Metal1 ground straps)
    polys_cpw = [
        (L_TM2, 0, rect_pts(0, -6000, 400000, 6000)),        # Signal
        (L_TM2, 0, rect_pts(0, 12000, 400000, 52000)),       # +Y GND
        (L_TM2, 0, rect_pts(0, -52000, 400000, -12000)),     # -Y GND
        (L_M1, 0, rect_pts(0, -52000, 400000, 52000)),       # Metal1 grounded microstrip/GCPW reference
    ]
    texts_cpw = [
        (L_TM2, 1, 0, 0, "P1"),
        (L_TM2, 1, 400000, 0, "P2"),
    ]
    write_gds(d / "ihp_cpw_50ohm_tm2.gds", "ihp_cpw_50ohm_tm2", polys_cpw, texts_cpw)
    write_json(d / "ihp_cpw_50ohm_tm2.ports.json", {
        "schema": "rustems.ports.v1",
        "ports": [
            make_port_entry("P1", "TopMetal2", 0, 0, 12000, 180.0),
            make_port_entry("P2", "TopMetal2", 400000, 0, 12000, 0.0),
        ],
    })

    # 6. RF MIM capacitor (20x20 um^2 MIM over Metal5 + TopMetal1 feed + Vmim/TopVia1 + Metal1 GSG ref)
    polys_mim = [
        (L_M5, 0, rect_pts(-12000, -12000, 26000, 12000)),
        (L_MIM, 0, rect_pts(-10000, -10000, 10000, 10000)),
        (L_TM1, 0, rect_pts(-26000, -8000, 8000, 8000)),
        (V_MIM, 0, rect_pts(-2000, -2000, 2000, 2000)),
        (V_TV1, 0, rect_pts(18000, -2000, 22000, 2000)),
        (L_TM1, 0, rect_pts(16000, -8000, 30000, 8000)),
        (L_M1, 0, rect_pts(-32000, -16000, 36000, 16000)),
    ]
    texts_mim = [
        (L_TM1, 1, -26000, 0, "P1"),
        (L_TM1, 1, 30000, 0, "P2"),
    ]
    write_gds(d / "ihp_rfcmim_cap.gds", "ihp_rfcmim_cap", polys_mim, texts_mim)
    write_json(d / "ihp_rfcmim_cap.ports.json", {
        "schema": "rustems.ports.v1",
        "ports": [
            make_port_entry("P1", "TopMetal1", -26000, 0, 16000, 180.0),
            make_port_entry("P2", "TopMetal1", 30000, 0, 16000, 0.0),
        ],
    })

    # 7. 3D Bondwire arch landing on TopMetal2 pad
    ihp = make_ihp_stackup()
    write_json(d / "ihp_bondwire_pad.scene.json", {
        "schema": "rustems.scene.v1",
        "name": "ihp_bondwire_pad",
        "source": "synthetic",
        "stackup": ihp,
        "conductors": [
            {"id": 1, "net": "RF", "layer": "TopMetal2", "polygon": poly_json(rect_pts(-35000, -35000, 35000, 35000))},
            {"id": 2, "net": "RF", "layer": "TopMetal2", "polygon": poly_json(rect_pts(465000, -35000, 535000, 35000))},
        ],
        "vias": [],
        "bondwires": [
            {"id": 1, "net": "RF",
             "start_nm": {"x": 0, "y": 0, "z": 14230},
             "end_nm": {"x": 500000, "y": 0, "z": 14230},
             "loop_height_nm": 150000, "radius_nm": 12500, "sigma_s_per_m": 4.1e7, "segments": 8},
        ],
        "ports": [
            {"index": 1, "name": "P1", "kind": "cob_bondwire", "z0_ohm": 50.0,
             "positive": {"layer": "TopMetal2", "center_nm": {"x": -35000, "y": 0}, "width_nm": 70000, "direction_deg": 180.0, "net": "RF"}},
            {"index": 2, "name": "P2", "kind": "cob_bondwire", "z0_ohm": 50.0,
             "positive": {"layer": "TopMetal2", "center_nm": {"x": 535000, "y": 0}, "width_nm": 70000, "direction_deg": 0.0, "net": "RF"}},
        ],
    })


# ---------------------------------------------------------------------------
# 3. KiCad 8/9/10 .kicad_pcb RF fixtures (DRC-clean + hostile controls)
# ---------------------------------------------------------------------------
def _u() -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"rustems-{_u.counter}"))


_u.counter = 0


def next_uuid() -> str:
    _u.counter += 1
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"rustems-pcb-{_u.counter}"))


def kicad_edge_cuts_rect(x0: float, y0: float, x1: float, y1: float) -> str:
    segs = [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]
    lines = []
    for ax, ay, bx, by in segs:
        lines.append(
            f'  (gr_line (start {ax:.4f} {ay:.4f}) (end {bx:.4f} {by:.4f}) '
            f'(stroke (width 0.1) (type solid)) (layer "Edge.Cuts") (uuid "{next_uuid()}"))'
        )
    return "\n".join(lines)


def kicad_zone(net_id: int, net_name: str, layer: str, x0: float, y0: float, x1: float, y1: float,
               clearance: float = 0.20, fill: bool = True) -> str:
    pts = f"(xy {x0:.4f} {y0:.4f}) (xy {x1:.4f} {y0:.4f}) (xy {x1:.4f} {y1:.4f}) (xy {x0:.4f} {y1:.4f})"
    filled_block = ""
    if fill:
        filled_block = f'\n    (filled_polygon (layer "{layer}") (pts {pts}))'
    return f"""  (zone (net {net_id}) (net_name "{net_name}") (layer "{layer}") (uuid "{next_uuid()}") (hatch edge 0.5)
    (connect_pads yes (clearance {clearance:.4f}))
    (min_thickness 0.15)
    (fill yes (thermal_gap 0.25) (thermal_bridge_width 0.25))
    (polygon (pts {pts})){filled_block}
  )"""


def kicad_stackup_2l_ro4350b() -> str:
    return """    (stackup
      (layer "F.SilkS" (type "Top Silk Screen"))
      (layer "F.Paste" (type "Top Solder Paste"))
      (layer "F.Mask" (type "Top Solder Mask") (thickness 0.01) (epsilon_r 3.3) (loss_tangent 0.02))
      (layer "F.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 1" (type "core") (thickness 0.254) (material "RO4350B") (epsilon_r 3.66) (loss_tangent 0.0037))
      (layer "B.Cu" (type "copper") (thickness 0.035))
      (layer "B.Mask" (type "Bottom Solder Mask") (thickness 0.01) (epsilon_r 3.3) (loss_tangent 0.02))
      (layer "B.Paste" (type "Bottom Solder Paste"))
      (layer "B.SilkS" (type "Bottom Silk Screen"))
      (copper_finish "ENIG")
      (dielectric_constraints yes)
    )"""


def kicad_stackup_4l_ro4350b() -> str:
    return """    (stackup
      (layer "F.SilkS" (type "Top Silk Screen"))
      (layer "F.Mask" (type "Top Solder Mask") (thickness 0.01) (epsilon_r 3.3) (loss_tangent 0.02))
      (layer "F.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 1" (type "core") (thickness 0.254) (material "RO4350B") (epsilon_r 3.66) (loss_tangent 0.0037))
      (layer "In1.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 2" (type "prepreg") (thickness 0.508) (material "RO4450F") (epsilon_r 3.52) (loss_tangent 0.0040))
      (layer "In2.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 3" (type "core") (thickness 0.254) (material "RO4350B") (epsilon_r 3.66) (loss_tangent 0.0037))
      (layer "B.Cu" (type "copper") (thickness 0.035))
      (layer "B.Mask" (type "Bottom Solder Mask") (thickness 0.01) (epsilon_r 3.3) (loss_tangent 0.02))
      (layer "B.SilkS" (type "Bottom Silk Screen"))
      (copper_finish "ENIG")
      (dielectric_constraints yes)
    )"""


def kicad_layers_2l() -> str:
    return """  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (36 "B.SilkS" user "B.Silkscreen")
    (37 "F.SilkS" user "F.Silkscreen")
    (38 "B.Mask" user)
    (39 "F.Mask" user)
    (40 "Dwgs.User" user "User.Drawings")
    (41 "Cmts.User" user "User.Comments")
    (44 "Edge.Cuts" user)
    (46 "B.CrtYd" user "B.Courtyard")
    (47 "F.CrtYd" user "F.Courtyard")
    (48 "B.Fab" user)
    (49 "F.Fab" user)
    (50 "User.1" user)
  )"""


def kicad_layers_4l() -> str:
    return """  (layers
    (0 "F.Cu" signal)
    (1 "In1.Cu" power)
    (2 "In2.Cu" power)
    (31 "B.Cu" signal)
    (36 "B.SilkS" user "B.Silkscreen")
    (37 "F.SilkS" user "F.Silkscreen")
    (38 "B.Mask" user)
    (39 "F.Mask" user)
    (40 "Dwgs.User" user "User.Drawings")
    (41 "Cmts.User" user "User.Comments")
    (44 "Edge.Cuts" user)
    (46 "B.CrtYd" user "B.Courtyard")
    (47 "F.CrtYd" user "F.Courtyard")
    (48 "B.Fab" user)
    (49 "F.Fab" user)
    (50 "User.1" user)
  )"""


def kicad_smd_pad_fp(ref: str, x: float, y: float, w: float, h: float, net_id: int, net_name: str,
                     layer: str = "F.Cu") -> str:
    mask = "F.Mask" if layer == "F.Cu" else "B.Mask"
    silk = "F.SilkS" if layer == "F.Cu" else "B.SilkS"
    return f"""  (footprint "RustEMS:RF_Pad" (layer "{layer}") (uuid "{next_uuid()}")
    (at {x:.4f} {y:.4f})
    (property "Reference" "{ref}" (at 0 -1.5 0) (layer "{silk}") (hide yes) (uuid "{next_uuid()}")
      (effects (font (size 0.8 0.8) (thickness 0.12))))
    (property "Value" "RF_PORT" (at 0 1.5 0) (layer "{silk}") (hide yes) (uuid "{next_uuid()}")
      (effects (font (size 0.8 0.8) (thickness 0.12))))
    (pad "1" smd rect (at 0 0) (size {w:.4f} {h:.4f}) (layers "{layer}" "{mask}")
      (net {net_id} "{net_name}") (uuid "{next_uuid()}"))
  )"""


def kicad_0201_fp(ref: str, x: float, y: float, net1: tuple[int, str], net2: tuple[int, str]) -> str:
    return f"""  (footprint "RustEMS:C_0201" (layer "F.Cu") (uuid "{next_uuid()}")
    (at {x:.4f} {y:.4f})
    (property "Reference" "{ref}" (at 0 -1.2 0) (layer "F.SilkS") (hide yes) (uuid "{next_uuid()}")
      (effects (font (size 0.6 0.6) (thickness 0.1))))
    (property "Value" "100nF" (at 0 1.2 0) (layer "F.SilkS") (hide yes) (uuid "{next_uuid()}")
      (effects (font (size 0.6 0.6) (thickness 0.1))))
    (pad "1" smd rect (at -0.35 0) (size 0.30 0.35) (layers "F.Cu" "F.Mask")
      (net {net1[0]} "{net1[1]}") (uuid "{next_uuid()}"))
    (pad "2" smd rect (at 0.35 0) (size 0.30 0.35) (layers "F.Cu" "F.Mask")
      (net {net2[0]} "{net2[1]}") (uuid "{next_uuid()}"))
  )"""


def generate_pcb_fixtures() -> list[Path]:
    d = FIXTURES / "pcb"
    d.mkdir(parents=True, exist_ok=True)
    valid_boards: list[Path] = []

    # Board 1: 2-layer RO4350B 50 Ohm microstrip thru + 50 Ohm GCPW with stitching via fence
    vias_b1 = []
    for ix in range(1, 10):
        x = 5.0 + ix * 1.0
        for y in (1.9, 4.1):
            vias_b1.append(
                f'  (via (at {x:.4f} {y:.4f}) (size 0.6000) (drill 0.3000) (layers "F.Cu" "B.Cu") (net 1) (uuid "{next_uuid()}"))'
            )
    b1 = f"""(kicad_pcb (version 20240108) (generator "rustems_gen") (generator_version "0.1")
  (general (thickness 0.324))
  (paper "A4")
{kicad_layers_2l()}
  (setup
{kicad_stackup_2l_ro4350b()}
    (pad_to_mask_clearance 0.05)
    (pcbplotparams (layerselection 0x00010fc_ffffffff) (plot_on_all_layers_selection 0x0000000_00000000))
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "RF_GCPW")
  (net 3 "RF_MS")
{kicad_edge_cuts_rect(0.0, 0.0, 20.0, 12.0)}
{kicad_smd_pad_fp("J1", 5.0, 3.0, 0.40, 0.40, 2, "RF_GCPW")}
{kicad_smd_pad_fp("J2", 15.0, 3.0, 0.40, 0.40, 2, "RF_GCPW")}
{kicad_smd_pad_fp("J3", 5.0, 9.0, 0.52, 0.52, 3, "RF_MS")}
{kicad_smd_pad_fp("J4", 15.0, 9.0, 0.52, 0.52, 3, "RF_MS")}
  (segment (start 5.0000 3.0000) (end 15.0000 3.0000) (width 0.4000) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start 5.0000 9.0000) (end 15.0000 9.0000) (width 0.5200) (layer "F.Cu") (net 3) (uuid "{next_uuid()}"))
{chr(10).join(vias_b1)}
{kicad_zone(1, "GND", "F.Cu", 1.0, 0.8, 19.0, 5.2, clearance=0.20)}
{kicad_zone(1, "GND", "B.Cu", 0.5, 0.5, 19.5, 11.5, clearance=0.20)}
  (gr_line (start 5.0000 2.8000) (end 5.0000 3.2000) (stroke (width 0.05) (type solid)) (layer "User.1") (uuid "{next_uuid()}"))
  (gr_line (start 15.0000 2.8000) (end 15.0000 3.2000) (stroke (width 0.05) (type solid)) (layer "User.1") (uuid "{next_uuid()}"))
)
"""
    p_b1 = d / "ro4350b_2l_microstrip_gcpw.kicad_pcb"
    p_b1.write_text(b1)
    valid_boards.append(p_b1)
    write_json(d / "ro4350b_2l_microstrip_gcpw.ports.json", {
        "schema": "rustems.ports.v1",
        "ports": [
            {"name": "P1_GCPW", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"mode": "kicad_pad", "footprint": "J1", "pad": "1", "direction_deg": 180.0}},
            {"name": "P2_GCPW", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"mode": "kicad_pad", "footprint": "J2", "pad": "1", "direction_deg": 0.0}},
        ],
    })

    # Board 2: 4-layer RO4350B signal-to-signal via transition with GND antipads
    b2 = f"""(kicad_pcb (version 20240108) (generator "rustems_gen") (generator_version "0.1")
  (general (thickness 1.156))
  (paper "A4")
{kicad_layers_4l()}
  (setup
{kicad_stackup_4l_ro4350b()}
    (pad_to_mask_clearance 0.05)
    (pcbplotparams (layerselection 0x00010fc_ffffffff) (plot_on_all_layers_selection 0x0000000_00000000))
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "RF_VIA")
{kicad_edge_cuts_rect(0.0, 0.0, 16.0, 10.0)}
{kicad_smd_pad_fp("J1", 3.0, 5.0, 0.52, 0.52, 2, "RF_VIA", layer="F.Cu")}
{kicad_smd_pad_fp("J2", 13.0, 5.0, 0.52, 0.52, 2, "RF_VIA", layer="B.Cu")}
  (segment (start 3.0000 5.0000) (end 8.0000 5.0000) (width 0.5200) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start 8.0000 5.0000) (end 13.0000 5.0000) (width 0.5200) (layer "B.Cu") (net 2) (uuid "{next_uuid()}"))
  (via (at 8.0000 5.0000) (size 0.6000) (drill 0.3000) (layers "F.Cu" "B.Cu") (net 2) (uuid "{next_uuid()}"))
  (via (at 8.0000 3.6000) (size 0.6000) (drill 0.3000) (layers "F.Cu" "B.Cu") (net 1) (uuid "{next_uuid()}"))
  (via (at 8.0000 6.4000) (size 0.6000) (drill 0.3000) (layers "F.Cu" "B.Cu") (net 1) (uuid "{next_uuid()}"))
{kicad_zone(1, "GND", "In1.Cu", 0.5, 0.5, 15.5, 9.5, clearance=0.35)}
{kicad_zone(1, "GND", "In2.Cu", 0.5, 0.5, 15.5, 9.5, clearance=0.35)}
)
"""
    p_b2 = d / "ro4350b_4l_via_transition.kicad_pcb"
    p_b2.write_text(b2)
    valid_boards.append(p_b2)
    write_json(d / "ro4350b_4l_via_transition.ports.json", {
        "schema": "rustems.ports.v1",
        "ports": [
            {"name": "P1_TOP", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"mode": "kicad_pad", "footprint": "J1", "pad": "1", "direction_deg": 180.0}},
            {"name": "P2_BOT", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"mode": "kicad_pad", "footprint": "J2", "pad": "1", "direction_deg": 0.0}},
        ],
    })

    # Board 3: 2-layer RO4350B edge-coupled 100 Ohm differential pair / coupler with curved arcs
    r_arc = 1.5
    s45 = r_arc * (1.0 - math.sqrt(0.5))
    c45 = r_arc * math.sqrt(0.5)
    b3 = f"""(kicad_pcb (version 20240108) (generator "rustems_gen") (generator_version "0.1")
  (general (thickness 0.324))
  (paper "A4")
{kicad_layers_2l()}
  (setup
{kicad_stackup_2l_ro4350b()}
    (pad_to_mask_clearance 0.05)
    (pcbplotparams (layerselection 0x00010fc_ffffffff) (plot_on_all_layers_selection 0x0000000_00000000))
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "DIFF_P")
  (net 3 "DIFF_N")
{kicad_edge_cuts_rect(0.0, 0.0, 20.0, 12.0)}
{kicad_smd_pad_fp("J1", 3.0, 4.0, 0.42, 0.42, 2, "DIFF_P")}
{kicad_smd_pad_fp("J2", 17.0, 4.0, 0.42, 0.42, 2, "DIFF_P")}
{kicad_smd_pad_fp("J3", 3.0, 8.0, 0.42, 0.42, 3, "DIFF_N")}
{kicad_smd_pad_fp("J4", 17.0, 8.0, 0.42, 0.42, 3, "DIFF_N")}
  (segment (start 3.0000 4.0000) (end 5.0000 4.0000) (width 0.4200) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (arc (start 5.0000 4.0000) (mid {5.0 + c45:.4f} {4.0 + s45:.4f}) (end 6.5000 5.5000) (width 0.4200) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start 6.5000 5.5000) (end 13.5000 5.5000) (width 0.4200) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (arc (start 13.5000 5.5000) (mid {15.0 - c45:.4f} {4.0 + s45:.4f}) (end 15.0000 4.0000) (width 0.4200) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start 15.0000 4.0000) (end 17.0000 4.0000) (width 0.4200) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start 3.0000 8.0000) (end 5.0000 8.0000) (width 0.4200) (layer "F.Cu") (net 3) (uuid "{next_uuid()}"))
  (arc (start 5.0000 8.0000) (mid {5.0 + c45:.4f} {8.0 - s45:.4f}) (end 6.5000 6.5000) (width 0.4200) (layer "F.Cu") (net 3) (uuid "{next_uuid()}"))
  (segment (start 6.5000 6.5000) (end 13.5000 6.5000) (width 0.4200) (layer "F.Cu") (net 3) (uuid "{next_uuid()}"))
  (arc (start 13.5000 6.5000) (mid {15.0 - c45:.4f} {8.0 - s45:.4f}) (end 15.0000 8.0000) (width 0.4200) (layer "F.Cu") (net 3) (uuid "{next_uuid()}"))
  (segment (start 15.0000 8.0000) (end 17.0000 8.0000) (width 0.4200) (layer "F.Cu") (net 3) (uuid "{next_uuid()}"))
{kicad_zone(1, "GND", "B.Cu", 0.5, 0.5, 19.5, 11.5, clearance=0.20)}
)
"""
    p_b3 = d / "ro4350b_2l_diff_coupler.kicad_pcb"
    p_b3.write_text(b3)
    valid_boards.append(p_b3)
    write_json(d / "ro4350b_2l_diff_coupler.ports.json", {
        "schema": "rustems.ports.v1",
        "ports": [
            {"name": "P1", "kind": "edge", "z0_ohm": 50.0, "positive": {"mode": "kicad_pad", "footprint": "J1", "pad": "1", "direction_deg": 180.0}},
            {"name": "P2", "kind": "edge", "z0_ohm": 50.0, "positive": {"mode": "kicad_pad", "footprint": "J2", "pad": "1", "direction_deg": 0.0}},
            {"name": "P3", "kind": "edge", "z0_ohm": 50.0, "positive": {"mode": "kicad_pad", "footprint": "J3", "pad": "1", "direction_deg": 180.0}},
            {"name": "P4", "kind": "edge", "z0_ohm": 50.0, "positive": {"mode": "kicad_pad", "footprint": "J4", "pad": "1", "direction_deg": 0.0}},
        ],
    })

    # Board 4: 4-layer 28 GHz COB RFIC evaluation launch (GCPW -> bondwire pad + 0201 cap + VDD island)
    vias_b4 = []
    for ix in range(1, 7):
        x = 2.5 + ix * 1.0
        for y in (4.9, 7.1):
            vias_b4.append(
                f'  (via (at {x:.4f} {y:.4f}) (size 0.6000) (drill 0.3000) (layers "F.Cu" "B.Cu") (net 1) (uuid "{next_uuid()}"))'
            )
    b4 = f"""(kicad_pcb (version 20240108) (generator "rustems_gen") (generator_version "0.1")
  (general (thickness 1.156))
  (paper "A4")
{kicad_layers_4l()}
  (setup
{kicad_stackup_4l_ro4350b()}
    (pad_to_mask_clearance 0.05)
    (pcbplotparams (layerselection 0x00010fc_ffffffff) (plot_on_all_layers_selection 0x0000000_00000000))
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "RF_LAUNCH")
  (net 3 "VDD_RF")
{kicad_edge_cuts_rect(0.0, 0.0, 16.0, 12.0)}
{kicad_smd_pad_fp("J1", 2.5, 6.0, 0.40, 0.40, 2, "RF_LAUNCH")}
{kicad_smd_pad_fp("U1", 9.5, 6.0, 0.30, 0.30, 2, "RF_LAUNCH")}
{kicad_0201_fp("C1", 9.5, 9.2, (3, "VDD_RF"), (1, "GND"))}
  (segment (start 2.5000 6.0000) (end 9.5000 6.0000) (width 0.4000) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start 9.5000 6.0000) (end 9.5000 7.2000) (width 0.3500) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start 5.0000 9.2000) (end 9.1500 9.2000) (width 0.5000) (layer "F.Cu") (net 3) (uuid "{next_uuid()}"))
  (segment (start 9.8500 9.2000) (end 10.4000 9.2000) (width 0.3500) (layer "F.Cu") (net 1) (uuid "{next_uuid()}"))
  (via (at 10.4000 9.2000) (size 0.6000) (drill 0.3000) (layers "F.Cu" "B.Cu") (net 1) (uuid "{next_uuid()}"))
{chr(10).join(vias_b4)}
{kicad_zone(1, "GND", "F.Cu", 1.0, 1.0, 15.0, 11.0, clearance=0.22)}
{kicad_zone(1, "GND", "In1.Cu", 0.5, 0.5, 15.5, 11.5, clearance=0.25)}
{kicad_zone(3, "VDD_RF", "In2.Cu", 4.0, 8.0, 11.0, 11.0, clearance=0.25)}
{kicad_zone(1, "GND", "B.Cu", 0.5, 0.5, 15.5, 11.5, clearance=0.25)}
)
"""
    p_b4 = d / "ro4350b_4l_28ghz_cob_launch.kicad_pcb"
    p_b4.write_text(b4)
    valid_boards.append(p_b4)
    write_json(d / "ro4350b_4l_28ghz_cob_launch.ports.json", {
        "schema": "rustems.ports.v1",
        "ports": [
            {"name": "P1_292MM", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"mode": "kicad_pad", "footprint": "J1", "pad": "1", "direction_deg": 180.0}},
            {"name": "P2_COB_BW", "kind": "cob_bondwire", "z0_ohm": 50.0,
             "positive": {"mode": "kicad_pad", "footprint": "U1", "pad": "1", "direction_deg": 0.0}},
            {"name": "P3_C1_CAP", "kind": "delta_gap", "z0_ohm": 50.0,
             "positive": {"mode": "kicad_pad", "footprint": "C1", "pad": "1", "direction_deg": 0.0},
             "negative": {"mode": "kicad_pad", "footprint": "C1", "pad": "2", "direction_deg": 180.0}},
        ],
    })

    # Hostile / negative KiCad controls
    hd = d / "hostile"
    hd.mkdir(parents=True, exist_ok=True)
    # 1. Unfilled copper zone (missing filled_polygon)
    (hd / "unfilled_zone.kicad_pcb").write_text(f"""(kicad_pcb (version 20240108)
{kicad_layers_2l()}
  (setup
{kicad_stackup_2l_ro4350b()}
  )
  (net 1 "GND")
{kicad_zone(1, "GND", "B.Cu", 0.0, 0.0, 10.0, 10.0, fill=False)}
)
""")
    # 2. Missing dielectric epsilon_r
    (hd / "missing_eps_r.kicad_pcb").write_text(f"""(kicad_pcb (version 20240108)
{kicad_layers_2l()}
  (setup
    (stackup
      (layer "F.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 1" (type "core") (thickness 0.254) (material "UNKNOWN"))
      (layer "B.Cu" (type "copper") (thickness 0.035))
    )
  )
)
""")
    # 3. Malformed S-expr
    (hd / "malformed_sexpr.kicad_pcb").write_text("(kicad_pcb (version 20240108) (segment (start 0 0)\n")
    # 4. Unknown copper graphic primitive
    (hd / "unknown_primitive.kicad_pcb").write_text(f"""(kicad_pcb (version 20240108)
{kicad_layers_2l()}
  (setup
{kicad_stackup_2l_ro4350b()}
  )
  (gr_rect (start 0 0) (end 5 5) (layer "F.Cu"))
)
""")
    return valid_boards


def generate_stackup_files() -> None:
    d = FIXTURES / "stackups"
    write_json(d / "ihp-sg13g2.json", make_ihp_stackup())
    write_json(d / "ro4350b-2l.json", make_ro4350b_2l_stackup())
    write_json(d / "ro4350b-4l.json", make_ro4350b_4l_stackup())


def run_kicad_drc_and_fill(boards: list[Path]) -> None:
    for board in boards:
        report = board.with_suffix(".drc.json")
        cmd = [
            "kicad-cli", "pcb", "drc",
            "--refill-zones", "--save-board",
            "--format", "json",
            "--severity-error",
            "--exit-code-violations",
            "-o", str(report),
            str(board),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        data = json.loads(report.read_text()) if report.is_file() else {}
        viols = data.get("violations", [])
        unconn = data.get("unconnected_items", [])
        report.unlink(missing_ok=True)
        print(f"kicad-cli drc {board.name}: rc={res.returncode}, violations={len(viols)}, unconnected={len(unconn)}")
        if viols:
            for v in viols[:5]:
                print("  VIOLATION:", v.get("type"), v.get("description"))
        if res.returncode != 0:
            raise SystemExit(f"KiCad DRC failed on {board.name} (rc={res.returncode})")


def main() -> int:
    generate_stackup_files()
    generate_analytical_fixtures()
    generate_ic_fixtures()
    boards = generate_pcb_fixtures()
    run_kicad_drc_and_fill(boards)
    print("All golden fixtures generated and verified cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
