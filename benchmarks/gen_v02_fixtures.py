#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 RustEDA contributors
"""Deterministic generator for the RustEMX v0.2 Phase-Sensitive & Large-Scale Corpus (`fixtures/v02/`):
  IC Passives (IHP SG13G2):
    1. ihp_ind_3turn_array.gds      (6-port 3x coupled octagonal inductor array + Metal1 guard rings)
    2. ihp_ind_2turn_sym.gds        (3-port center-tapped differential symmetric 2-turn inductor)
    3. ihp_tline_ms_50ohm.gds       (2-port 500 um TopMetal2 over Metal1 50 Ohm microstrip, 1-110 GHz)
  Native KiCad RF & High-Speed PCBs (RO4350B, 0 kicad-cli DRC violations):
    4. kicad_28ghz_branchline_coupler.kicad_pcb  (4-port 28 GHz 3 dB 90-deg hybrid coupler)
    5. kicad_28ghz_coupled_bpf.kicad_pcb         (2-port 28 GHz 3-section edge-coupled BPF)
    6. kicad_4l_diff_via_pair.kicad_pcb          (4-port 100 Ohm 4L differential via pair + antipad)
    7. kicad_4l_quad_serdes_bus.kicad_pcb        (16-port 4-lane 4L SerDes bus w/ serpentine arcs & vias)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import uuid

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
OUT_DIR = ROOT / "fixtures" / "v02"

sys.path.insert(0, str(THIS_DIR))
import gen_fixtures as gf  # noqa: E402

_uid_counter = 0


def next_uuid() -> str:
    global _uid_counter
    _uid_counter += 1
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"rustemx-v02-{_uid_counter}"))


def make_ic_port(name: str, pos_layer: str, x_nm: int, y_nm: int, w_nm: int,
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


def _shift_poly(pts: list[tuple[int, int]], dx: int, dy: int) -> list[tuple[int, int]]:
    return [(x + dx, y + dy) for x, y in pts]


def generate_v02_ic_fixtures() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    L_M1, L_TM1, L_TM2 = 8, 126, 134
    V_TV2 = 133

    # ------------------------------------------------------------------
    # 1. ihp_ind_3turn_array: 3 coupled 3-turn octagonal spirals + Metal1 slotted guard rings
    # ------------------------------------------------------------------
    def build_single_3turn(cx_nm: int, port_prefix: str) -> tuple[list, list, list]:
        w, sp = 6000.0, 6000.0
        pitch = w + sp
        n_turns = 3
        r_outer = 90000.0
        polys = []
        radii = [r_outer - k * pitch for k in range(n_turns)]
        ring_verts = []
        for r in radii:
            verts = [
                (r * math.cos(math.radians(-67.5 + j * 45.0)),
                 r * math.sin(math.radians(-67.5 + j * 45.0)))
                for j in range(8)
            ]
            ring_verts.append(verts)
        for k in range(n_turns):
            v = ring_verts[k]
            for j in range(7):
                polys.append((L_TM2, 0, _shift_poly(gf.thick_segment_poly(v[j][0], v[j][1], v[j + 1][0], v[j + 1][1], w), cx_nm, 0)))
            if k < n_turns - 1:
                vn = ring_verts[k + 1]
                polys.append((L_TM2, 0, _shift_poly(gf.thick_segment_poly(v[7][0], v[7][1], vn[0][0], vn[0][1], w), cx_nm, 0)))
        x_in, y_in = ring_verts[-1][7]
        x_out_r, y_out = ring_verts[0][0]
        x_p1 = int(round(x_out_r)) + cx_nm
        x_p2 = int(round(x_in)) + cx_nm
        y_port = int(round(y_out - 30000.0))
        polys.append((L_TM2, 0, gf.rect_pts(x_p1 - 3000, y_port, x_p1 + 3000, int(round(y_out)))))
        polys.append((L_TM1, 0, gf.rect_pts(x_p2 - 3000, y_port, x_p2 + 3000, int(round(y_in)) + 3000)))
        polys.append((V_TV2, 0, gf.rect_pts(x_p2 - 2000, int(round(y_in)) - 2000, x_p2 + 2000, int(round(y_in)) + 2000)))
        # Metal1 GSG port bar under P1/P2
        polys.append((L_M1, 0, gf.rect_pts(min(x_p1, x_p2) - 14000, y_port - 6000, max(x_p1, x_p2) + 14000, y_port + 6000)))
        # Slotted Metal1 guard ring (broken at top to prevent closed eddy loop)
        gr = 108000
        gw = 6000
        polys.append((L_M1, 0, gf.rect_pts(cx_nm - gr, -gr, cx_nm - gr + gw, gr)))
        polys.append((L_M1, 0, gf.rect_pts(cx_nm + gr - gw, -gr, cx_nm + gr, gr)))
        polys.append((L_M1, 0, gf.rect_pts(cx_nm - gr, gr - gw, cx_nm - 8000, gr)))
        polys.append((L_M1, 0, gf.rect_pts(cx_nm + 8000, gr - gw, cx_nm + gr, gr)))
        texts = [
            (L_TM2, 1, x_p1, y_port, f"{port_prefix}A"),
            (L_TM1, 1, x_p2, y_port, f"{port_prefix}B"),
        ]
        ports = [
            make_ic_port(f"{port_prefix}A", "TopMetal2", x_p1, y_port, 6000, 270.0),
            make_ic_port(f"{port_prefix}B", "TopMetal1", x_p2, y_port, 6000, 270.0),
        ]
        return polys, texts, ports

    arr_polys, arr_texts, arr_ports = [], [], []
    for idx, cx in enumerate((-240000, 0, 240000), start=1):
        ps, ts, pts = build_single_3turn(cx, f"L{idx}_")
        arr_polys.extend(ps)
        arr_texts.extend(ts)
        arr_ports.extend(pts)
    gf.write_gds(OUT_DIR / "ihp_ind_3turn_array.gds", "ihp_ind_3turn_array", arr_polys, arr_texts)
    gf.write_json(OUT_DIR / "ihp_ind_3turn_array.ports.json", {"schema": "rustemx.ports.v1", "ports": arr_ports})

    # Also emit a 2-inductor subset (`ihp_ind_2x_crosstalk.gds`) for fast exact Palace Order-2 crosstalk reference
    ct_polys, ct_texts, ct_ports = [], [], []
    for idx, cx in enumerate((-120000, 120000), start=1):
        ps, ts, pts = build_single_3turn(cx, f"L{idx}_")
        ct_polys.extend(ps)
        ct_texts.extend(ts)
        ct_ports.extend(pts)
    gf.write_gds(OUT_DIR / "ihp_ind_2x_crosstalk.gds", "ihp_ind_2x_crosstalk", ct_polys, ct_texts)
    gf.write_json(OUT_DIR / "ihp_ind_2x_crosstalk.ports.json", {"schema": "rustemx.ports.v1", "ports": ct_ports})

    # ------------------------------------------------------------------
    # 2. ihp_ind_2turn_sym: Center-tapped differential symmetric 2-turn octagonal inductor (3-port)
    # ------------------------------------------------------------------
    w_s = 8000.0
    sp_s = 6000.0
    r_out = 84000.0
    r_in = r_out - (w_s + sp_s)  # 70 um
    polys_sym = []

    def oct_verts(r: float) -> list[tuple[float, float]]:
        return [(r * math.cos(math.radians(-67.5 + j * 45.0)),
                 r * math.sin(math.radians(-67.5 + j * 45.0))) for j in range(8)]

    vo = oct_verts(r_out)
    vi = oct_verts(r_in)
    # Outer turn: left half (v7->v6->v5->v4) and right half (v0->v1->v2->v3), gap at bottom (v7..v0) and top (v3..v4)
    for j in (0, 1, 2, 4, 5, 6):
        polys_sym.append((L_TM2, 0, gf.thick_segment_poly(vo[j][0], vo[j][1], vo[j + 1][0], vo[j + 1][1], w_s)))
    # Inner turn: left half (v7->v6->v5->v4) and right half (v0->v1->v2->v3) plus continuous top bridge v3->v4
    for j in (0, 1, 2, 3, 4, 5, 6):
        polys_sym.append((L_TM2, 0, gf.thick_segment_poly(vi[j][0], vi[j][1], vi[j + 1][0], vi[j + 1][1], w_s)))
    # Symmetric crossover at top: outer right vo[3] -> inner left vi[4] on TM2 (actually cross vo[3]->vi[4] on TM2,
    # and outer left vo[4] -> inner right vi[3] via TM1 underpass!)
    # Even cleaner: connect outer right top vo[3] -> inner left top vi[4] on TopMetal2? They cross at x=0!
    # So: vo[3] (right, top) -> vi[4] (left, top) on TM2; vo[4] (left, top) -> vi[3] (right, top) on TM1 via TopVia2!
    # Wait: vi[3]->vi[4] is ALREADY the center-tap top segment! So crossover should be at the BOTTOM of the inner turn (vi[7]..vi[0]):
    # Outer turn bottom has ports P1 (-x) and P2 (+x) at vo[7] and vo[0].
    # Outer turn top vo[3] -> inner turn top vi[4] via TM2? Better:
    # Let's make exact symmetric topology with zero self-shorting:
    # - Port 1 (bottom-left) enters outer left half: vo[7] -> vo[6] -> vo[5] -> vo[4] (TM2)
    # - Port 2 (bottom-right) enters outer right half: vo[0] -> vo[1] -> vo[2] -> vo[3] (TM2)
    # - Top symmetric crossover:
    #     * Right outer vo[3] steps inward diagonally to inner left vi[4] on TM2
    #     * Left outer vo[4] drops via TopVia2 to TM1, crosses under to inner right vi[3], rises via TopVia2 to TM2
    # - Inner turn:
    #     * Inner right half: vi[3] -> vi[2] -> vi[1] -> vi[0] (TM2)
    #     * Inner left half: vi[4] -> vi[5] -> vi[6] -> vi[7] (TM2)
    # - Bottom inner closing segment: vi[7] -> vi[0] (continuous TM2) WITH center tap at (0, vi[0][1]) exiting downward/upward!
    # Wait: let's put center tap on TOP by putting the crossover at the BOTTOM? No, putting the ports at bottom and center tap at top is cleanest!
    # To have ports at bottom AND center tap at top:
    #   - Bottom ports P1, P2 feed OUTER turn: vo[7]->vo[6]->vo[5]->vo[4] (left) and vo[0]->vo[1]->vo[2]->vo[3] (right)
    #   - Crossover at TOP between outer and inner:
    #       vo[3] -> vi[4] on TM2; vo[4] -> vi[3] on TM1 (with TopVia2 at vo[4] and vi[3])
    #   - Inner turn runs down both sides: vi[4]->vi[5]->vi[6]->vi[7] and vi[3]->vi[2]->vi[1]->vi[0]
    #   - Bottom inner closes continuously vi[7] -> vi[0] on TM2; center tap drops from (0, vi[0][1]) on TM1 to P3 at bottom center OR exits top!
    #   Let's put P3 (center tap) at TOP by dropping at (0, vi[0][1])? Wait: if inner closes at TOP (vi[3]->vi[4]), then P1/P2 feed outer from bottom, cross at bottom? No!
    #   Simplest classic RFIC center-tapped 2-turn symmetric inductor:
    #     P1 (-x, bot) -> outer left (vo[7]->vo[6]->vo[5]->vo[4]) -> TM2 diagonal to vi[4]? No, symmetric crossover swaps L<->R at y_top:
    #       vo[4] (-x, top) -> vi[3] (+x, top) on TM1; vo[3] (+x, top) -> vi[4] (-x, top) on TM2.
    #     Then inner runs down to bottom and joins at (0, vi_y_bot) -> TM1 center-tap lead runs straight UP or DOWN to P3!
    #     Even simpler: put P1/P2 at bottom (`y = -110 um`, `x = ±14 um`) and P3 (center tap) at bottom center? No, put P3 at TOP (`x = 0, y = +110 um`) by:
    #       P1/P2 enter outer turn at bottom -> outer runs up to top -> top has NO gap? Wait, if outer runs to top, 1 turn meets at top!
    #       For 2 turns with center tap at TOP:
    #       Turn 1 (outer) bottom-left vo[7] -> left -> top vo[4] -> TM1 underpass to inner right vi[3] -> right -> bottom vi[0]
    #       Wait, then where do inner left vi[7] and inner right vi[0] meet? At BOTTOM! So center tap is at bottom (0, y_bot_in),
    #       OR swap top & bottom: ports enter at bottom, crossover is at bottom (between outer & inner), and inner meets at TOP (0, y_top_in) -> P3 exits straight UP on TM2!
    #       YES!! Check that symmetry:
    #         - P1 (-16, y_bot_p) -> outer left arm vo[7]..vo[4] -> outer top vo[4]..vo[3]? No, if outer joins at top that's 1 turn!
    #         - So crossover at TOP (vo[4]->vi[3] TM1, vo[3]->vi[4] TM2), inner runs down both sides and joins at bottom vi[7]->vi[0],
    #           and a TM1 center-tap lead runs from (0, y_bot_in) straight UP along x=0? No, running DOWN to y_bot_p between P1 & P2 is 100% symmetric and super short!
    #           OR even cleaner: P1 at (-20 um, y_p), P2 at (+20 um, y_p), P3 (CT) at (0, y_p) on TM1 — all 3 over the exact same Metal1 GSG bar!
    polys_sym = []
    for j in (0, 1, 2, 4, 5, 6):
        polys_sym.append((L_TM2, 0, gf.thick_segment_poly(vo[j][0], vo[j][1], vo[j + 1][0], vo[j + 1][1], w_s)))
    for j in (0, 1, 2, 4, 5, 6):
        polys_sym.append((L_TM2, 0, gf.thick_segment_poly(vi[j][0], vi[j][1], vi[j + 1][0], vi[j + 1][1], w_s)))
    # Bottom inner continuous join vi[7] -> vi[0]
    polys_sym.append((L_TM2, 0, gf.thick_segment_poly(vi[7][0], vi[7][1], vi[0][0], vi[0][1], w_s)))
    # Top symmetric crossover: vo[3] (+x, top) -> vi[4] (-x, top) on TM2; vo[4] (-x, top) -> vi[3] (+x, top) on TM1
    polys_sym.append((L_TM2, 0, gf.thick_segment_poly(vo[3][0], vo[3][1], vi[4][0], vi[4][1], w_s)))
    polys_sym.append((L_TM1, 0, gf.thick_segment_poly(vo[4][0], vo[4][1], vi[3][0], vi[3][1], w_s)))
    for vx, vy in (vo[4], vi[3]):
        ix, iy = int(round(vx)), int(round(vy))
        polys_sym.append((V_TV2, 0, gf.rect_pts(ix - 2500, iy - 2500, ix + 2500, iy + 2500)))
    # Bottom port leads: P1 at x = -22 um, P2 at x = +22 um on TM2; P3 (center tap) at x = 0 on TM1!
    y_bot_out = int(round(vo[0][1]))
    y_bot_in = int(round(vi[0][1]))
    y_p_sym = y_bot_out - 32000
    x_p1_s = -22000
    x_p2_s = 22000
    polys_sym.append((L_TM2, 0, gf.thick_segment_poly(vo[7][0], vo[7][1], x_p1_s, y_bot_out, w_s)))
    polys_sym.append((L_TM2, 0, gf.thick_segment_poly(vo[0][0], vo[0][1], x_p2_s, y_bot_out, w_s)))
    polys_sym.append((L_TM2, 0, gf.rect_pts(x_p1_s - 4000, y_p_sym, x_p1_s + 4000, y_bot_out + 2000)))
    polys_sym.append((L_TM2, 0, gf.rect_pts(x_p2_s - 4000, y_p_sym, x_p2_s + 4000, y_bot_out + 2000)))
    # Center-tap lead on TM1 from (0, y_bot_in) down to (0, y_p_sym) + TopVia2 at (0, y_bot_in)
    polys_sym.append((L_TM1, 0, gf.rect_pts(-4000, y_p_sym, 4000, y_bot_in + 3000)))
    polys_sym.append((V_TV2, 0, gf.rect_pts(-2500, y_bot_in - 2500, 2500, y_bot_in + 2500)))
    # Metal1 GSG reference bar directly beneath P1, P3, P2
    polys_sym.append((L_M1, 0, gf.rect_pts(-38000, y_p_sym - 6000, 38000, y_p_sym + 6000)))
    texts_sym = [
        (L_TM2, 1, x_p1_s, y_p_sym, "P1"),
        (L_TM2, 1, x_p2_s, y_p_sym, "P2"),
        (L_TM1, 1, 0, y_p_sym, "P3_CT"),
    ]
    gf.write_gds(OUT_DIR / "ihp_ind_2turn_sym.gds", "ihp_ind_2turn_sym", polys_sym, texts_sym)
    gf.write_json(OUT_DIR / "ihp_ind_2turn_sym.ports.json", {
        "schema": "rustemx.ports.v1",
        "ports": [
            make_ic_port("P1", "TopMetal2", x_p1_s, y_p_sym, 8000, 270.0),
            make_ic_port("P2", "TopMetal2", x_p2_s, y_p_sym, 8000, 270.0),
            make_ic_port("P3_CT", "TopMetal1", 0, y_p_sym, 8000, 270.0),
        ],
    })

    # ------------------------------------------------------------------
    # 3. ihp_tline_ms_50ohm: 500 um TopMetal2 over Metal1 microstrip (1-110 GHz)
    # ------------------------------------------------------------------
    # h(M1_top -> TM2_bot) = 11.23 - 1.46 = 9.77 um in SiO2 (eps_r=4.1) -> W = 18 um gives ~50 Ohm!
    polys_ms = [
        (L_TM2, 0, gf.rect_pts(0, -9000, 500000, 9000)),
        (L_M1, 0, gf.rect_pts(0, -60000, 500000, 60000)),
    ]
    texts_ms = [(L_TM2, 1, 0, 0, "P1"), (L_TM2, 1, 500000, 0, "P2")]
    gf.write_gds(OUT_DIR / "ihp_tline_ms_50ohm.gds", "ihp_tline_ms_50ohm", polys_ms, texts_ms)
    gf.write_json(OUT_DIR / "ihp_tline_ms_50ohm.ports.json", {
        "schema": "rustemx.ports.v1",
        "ports": [
            make_ic_port("P1", "TopMetal2", 0, 0, 18000, 180.0),
            make_ic_port("P2", "TopMetal2", 500000, 0, 18000, 0.0),
        ],
    })


def generate_v02_pcb_fixtures() -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    boards: list[Path] = []

    # ------------------------------------------------------------------
    # 4. kicad_28ghz_branchline_coupler.kicad_pcb: 4-port 28 GHz 3 dB 90-deg hybrid coupler
    # ------------------------------------------------------------------
    # 2L 10-mil RO4350B: 50 Ohm W=0.52 mm, 35.4 Ohm W=0.88 mm
    # Shunt arms at x = 3.00 and x = 4.65 mm (dx = 1.65 mm); Series arms at y = 2.15 and 3.85 mm (dy = 1.70 mm)
    # Feed lines extend from x=1.0 to x=3.0 and x=4.65 to x=6.65 mm (length 2.0 mm each).
    x_l, x_r = 3.00, 4.65
    y_t, y_b = 2.15, 3.85
    x_p_l, x_p_r = 1.00, 6.65
    w50, w35 = 0.52, 0.88
    b_coupler = f"""(kicad_pcb (version 20240108) (generator "rustemx_v02_gen") (generator_version "0.2")
  (general (thickness 0.324))
  (paper "A4")
{gf.kicad_layers_2l()}
  (setup
{gf.kicad_stackup_2l_ro4350b()}
    (pad_to_mask_clearance 0.05)
    (pcbplotparams (layerselection 0x00010fc_ffffffff) (plot_on_all_layers_selection 0x0000000_00000000))
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "RF_HYBRID")
{gf.kicad_edge_cuts_rect(0.0, 0.0, 7.65, 6.00)}
{gf.kicad_smd_pad_fp("J1", x_p_l, y_t, w50, w50, 2, "RF_HYBRID")}
{gf.kicad_smd_pad_fp("J2", x_p_r, y_t, w50, w50, 2, "RF_HYBRID")}
{gf.kicad_smd_pad_fp("J3", x_p_r, y_b, w50, w50, 2, "RF_HYBRID")}
{gf.kicad_smd_pad_fp("J4", x_p_l, y_b, w50, w50, 2, "RF_HYBRID")}
  (segment (start {x_p_l:.4f} {y_t:.4f}) (end {x_l:.4f} {y_t:.4f}) (width {w50:.4f}) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start {x_r:.4f} {y_t:.4f}) (end {x_p_r:.4f} {y_t:.4f}) (width {w50:.4f}) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start {x_p_l:.4f} {y_b:.4f}) (end {x_l:.4f} {y_b:.4f}) (width {w50:.4f}) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start {x_r:.4f} {y_b:.4f}) (end {x_p_r:.4f} {y_b:.4f}) (width {w50:.4f}) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start {x_l:.4f} {y_t:.4f}) (end {x_r:.4f} {y_t:.4f}) (width {w35:.4f}) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start {x_l:.4f} {y_b:.4f}) (end {x_r:.4f} {y_b:.4f}) (width {w35:.4f}) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start {x_l:.4f} {y_t:.4f}) (end {x_l:.4f} {y_b:.4f}) (width {w50:.4f}) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start {x_r:.4f} {y_t:.4f}) (end {x_r:.4f} {y_b:.4f}) (width {w50:.4f}) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
{gf.kicad_zone(1, "GND", "B.Cu", 0.3, 0.3, 7.35, 5.70, clearance=0.20)}
)
"""
    p_coupler = OUT_DIR / "kicad_28ghz_branchline_coupler.kicad_pcb"
    p_coupler.write_text(b_coupler)
    boards.append(p_coupler)
    gf.write_json(OUT_DIR / "kicad_28ghz_branchline_coupler.ports.json", {
        "schema": "rustemx.ports.v1",
        "ports": [
            {"name": "P1_IN", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"mode": "kicad_pad", "footprint": "J1", "pad": "1", "direction_deg": 180.0}},
            {"name": "P2_THRU", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"mode": "kicad_pad", "footprint": "J2", "pad": "1", "direction_deg": 0.0}},
            {"name": "P3_COUP", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"mode": "kicad_pad", "footprint": "J3", "pad": "1", "direction_deg": 0.0}},
            {"name": "P4_ISO", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"mode": "kicad_pad", "footprint": "J4", "pad": "1", "direction_deg": 180.0}},
        ],
    })

    # ------------------------------------------------------------------
    # 5. kicad_28ghz_coupled_bpf.kicad_pcb: 3-section (2-resonator) 28 GHz edge-coupled BPF
    # ------------------------------------------------------------------
    # All gaps >= 0.21 mm so default KiCad 0.20 mm clearance DRC passes cleanly with 0 violations!
    # Coupled sections: L_sec = 1.48 mm, W_res = 0.44 mm, S1 = S3 = 0.21 mm, S2 = 0.28 mm.
    w_feed = 0.52
    w_res = 0.44
    l_sec = 1.48
    s1 = 0.21
    s2 = 0.28
    dy1 = w_res + s1  # 0.65 mm center-to-center
    dy2 = w_res + s2  # 0.72 mm center-to-center
    y0 = 2.00
    y1 = y0 + dy1
    y2 = y1 + dy2
    y3 = y2 + dy1
    x_in = 1.00
    x1 = 2.40
    x2 = x1 + l_sec       # 3.88
    x3 = x2 + l_sec       # 5.36
    x4 = x3 + l_sec       # 6.84
    x_out = x4 + 1.40     # 8.24

    b_bpf = f"""(kicad_pcb (version 20240108) (generator "rustemx_v02_gen") (generator_version "0.2")
  (general (thickness 0.324))
  (paper "A4")
{gf.kicad_layers_2l()}
  (setup
{gf.kicad_stackup_2l_ro4350b()}
    (pad_to_mask_clearance 0.05)
    (pcbplotparams (layerselection 0x00010fc_ffffffff) (plot_on_all_layers_selection 0x0000000_00000000))
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "RF_IN")
  (net 3 "RES1")
  (net 4 "RES2")
  (net 5 "RF_OUT")
{gf.kicad_edge_cuts_rect(0.0, 0.0, 9.24, 6.20)}
{gf.kicad_smd_pad_fp("J1", x_in, y0, w_feed, w_feed, 2, "RF_IN")}
{gf.kicad_smd_pad_fp("J2", x_out, y3, w_feed, w_feed, 5, "RF_OUT")}
  (segment (start {x_in:.4f} {y0:.4f}) (end {x1 - 0.35:.4f} {y0:.4f}) (width {w_feed:.4f}) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start {x1 - 0.35:.4f} {y0:.4f}) (end {x2:.4f} {y0:.4f}) (width {w_res:.4f}) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start {x1:.4f} {y1:.4f}) (end {x3:.4f} {y1:.4f}) (width {w_res:.4f}) (layer "F.Cu") (net 3) (uuid "{next_uuid()}"))
  (segment (start {x2:.4f} {y2:.4f}) (end {x4:.4f} {y2:.4f}) (width {w_res:.4f}) (layer "F.Cu") (net 4) (uuid "{next_uuid()}"))
  (segment (start {x3:.4f} {y3:.4f}) (end {x4 + 0.35:.4f} {y3:.4f}) (width {w_res:.4f}) (layer "F.Cu") (net 5) (uuid "{next_uuid()}"))
  (segment (start {x4 + 0.35:.4f} {y3:.4f}) (end {x_out:.4f} {y3:.4f}) (width {w_feed:.4f}) (layer "F.Cu") (net 5) (uuid "{next_uuid()}"))
{gf.kicad_zone(1, "GND", "B.Cu", 0.3, 0.3, 8.94, 5.90, clearance=0.20)}
)
"""
    p_bpf = OUT_DIR / "kicad_28ghz_coupled_bpf.kicad_pcb"
    p_bpf.write_text(b_bpf)
    boards.append(p_bpf)
    gf.write_json(OUT_DIR / "kicad_28ghz_coupled_bpf.ports.json", {
        "schema": "rustemx.ports.v1",
        "ports": [
            {"name": "P1_IN", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"mode": "kicad_pad", "footprint": "J1", "pad": "1", "direction_deg": 180.0}},
            {"name": "P2_OUT", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"mode": "kicad_pad", "footprint": "J2", "pad": "1", "direction_deg": 0.0}},
        ],
    })

    # ------------------------------------------------------------------
    # 6. kicad_4l_diff_via_pair.kicad_pcb: 100 Ohm 4L diff microstrip -> dual via -> B.Cu
    # ------------------------------------------------------------------
    # Pitch = 1.00 mm (y = 4.5, 5.5 mm), W = 0.42 mm, shared oblong antipad via zone clearance 0.32 mm
    gnd_vias_dv = []
    for vx in (7.0, 9.0):
        for vy in (3.1, 6.9):
            gnd_vias_dv.append(
                f'  (via (at {vx:.4f} {vy:.4f}) (size 0.6000) (drill 0.3000) (layers "F.Cu" "B.Cu") (net 1) (uuid "{next_uuid()}"))'
            )
    b_dv = f"""(kicad_pcb (version 20240108) (generator "rustemx_v02_gen") (generator_version "0.2")
  (general (thickness 1.156))
  (paper "A4")
{gf.kicad_layers_4l()}
  (setup
{gf.kicad_stackup_4l_ro4350b()}
    (pad_to_mask_clearance 0.05)
    (pcbplotparams (layerselection 0x00010fc_ffffffff) (plot_on_all_layers_selection 0x0000000_00000000))
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "DIFF_P")
  (net 3 "DIFF_N")
{gf.kicad_edge_cuts_rect(0.0, 0.0, 16.0, 10.0)}
{gf.kicad_smd_pad_fp("J1", 3.0, 4.5, 0.42, 0.42, 2, "DIFF_P", layer="F.Cu")}
{gf.kicad_smd_pad_fp("J2", 3.0, 5.5, 0.42, 0.42, 3, "DIFF_N", layer="F.Cu")}
{gf.kicad_smd_pad_fp("J3", 13.0, 4.5, 0.42, 0.42, 2, "DIFF_P", layer="B.Cu")}
{gf.kicad_smd_pad_fp("J4", 13.0, 5.5, 0.42, 0.42, 3, "DIFF_N", layer="B.Cu")}
  (segment (start 3.0000 4.5000) (end 8.0000 4.5000) (width 0.4200) (layer "F.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start 3.0000 5.5000) (end 8.0000 5.5000) (width 0.4200) (layer "F.Cu") (net 3) (uuid "{next_uuid()}"))
  (segment (start 8.0000 4.5000) (end 13.0000 4.5000) (width 0.4200) (layer "B.Cu") (net 2) (uuid "{next_uuid()}"))
  (segment (start 8.0000 5.5000) (end 13.0000 5.5000) (width 0.4200) (layer "B.Cu") (net 3) (uuid "{next_uuid()}"))
  (via (at 8.0000 4.5000) (size 0.6000) (drill 0.3000) (layers "F.Cu" "B.Cu") (net 2) (uuid "{next_uuid()}"))
  (via (at 8.0000 5.5000) (size 0.6000) (drill 0.3000) (layers "F.Cu" "B.Cu") (net 3) (uuid "{next_uuid()}"))
{chr(10).join(gnd_vias_dv)}
{gf.kicad_zone(1, "GND", "In1.Cu", 0.5, 0.5, 15.5, 9.5, clearance=0.35)}
{gf.kicad_zone(1, "GND", "In2.Cu", 0.5, 0.5, 15.5, 9.5, clearance=0.35)}
)
"""
    p_dv = OUT_DIR / "kicad_4l_diff_via_pair.kicad_pcb"
    p_dv.write_text(b_dv)
    boards.append(p_dv)
    gf.write_json(OUT_DIR / "kicad_4l_diff_via_pair.ports.json", {
        "schema": "rustemx.ports.v1",
        "ports": [
            {"name": "P1_TOP_P", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"mode": "kicad_pad", "footprint": "J1", "pad": "1", "direction_deg": 180.0}},
            {"name": "P2_TOP_N", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"mode": "kicad_pad", "footprint": "J2", "pad": "1", "direction_deg": 180.0}},
            {"name": "P3_BOT_P", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"mode": "kicad_pad", "footprint": "J3", "pad": "1", "direction_deg": 0.0}},
            {"name": "P4_BOT_N", "kind": "edge", "z0_ohm": 50.0,
             "positive": {"mode": "kicad_pad", "footprint": "J4", "pad": "1", "direction_deg": 0.0}},
        ],
    })

    # ------------------------------------------------------------------
    # 7. kicad_4l_quad_serdes_bus.kicad_pcb: 4 diff lanes (16 ports), serpentine arcs, vias, GND fence
    # ------------------------------------------------------------------
    lane_centers = [3.5, 7.5, 11.5, 15.5]
    nets_lines = ['  (net 0 "")', '  (net 1 "GND")']
    fp_lines = []
    seg_lines = []
    via_lines = []
    ports_serdes = []
    net_id = 2
    j_idx = 1

    for li, yc in enumerate(lane_centers):
        for pol_idx, (pol_name, dy) in enumerate((("P", -0.50), ("N", 0.50))):
            y = yc + dy
            nname = f"L{li}_{pol_name}"
            nets_lines.append(f'  (net {net_id} "{nname}")')
            ref_l = f"J{j_idx}"
            ref_r = f"J{j_idx + 8}"
            j_idx += 1
            fp_lines.append(gf.kicad_smd_pad_fp(ref_l, 2.0, y, 0.42, 0.42, net_id, nname, layer="F.Cu"))
            fp_lines.append(gf.kicad_smd_pad_fp(ref_r, 22.0, y, 0.42, 0.42, net_id, nname, layer="B.Cu"))
            # Add a smooth curved trombone jog on top F.Cu between x=5.0 and x=9.0 for lanes 1 & 2
            if li in (1, 2):
                jog = -0.35 if pol_idx == 0 else 0.35
                seg_lines.append(f'  (segment (start 2.0000 {y:.4f}) (end 5.0000 {y:.4f}) (width 0.4200) (layer "F.Cu") (net {net_id}) (uuid "{next_uuid()}"))')
                seg_lines.append(f'  (segment (start 5.0000 {y:.4f}) (end 5.6000 {y + jog:.4f}) (width 0.4200) (layer "F.Cu") (net {net_id}) (uuid "{next_uuid()}"))')
                seg_lines.append(f'  (segment (start 5.6000 {y + jog:.4f}) (end 8.4000 {y + jog:.4f}) (width 0.4200) (layer "F.Cu") (net {net_id}) (uuid "{next_uuid()}"))')
                seg_lines.append(f'  (segment (start 8.4000 {y + jog:.4f}) (end 9.0000 {y:.4f}) (width 0.4200) (layer "F.Cu") (net {net_id}) (uuid "{next_uuid()}"))')
                seg_lines.append(f'  (segment (start 9.0000 {y:.4f}) (end 12.0000 {y:.4f}) (width 0.4200) (layer "F.Cu") (net {net_id}) (uuid "{next_uuid()}"))')
            else:
                seg_lines.append(f'  (segment (start 2.0000 {y:.4f}) (end 12.0000 {y:.4f}) (width 0.4200) (layer "F.Cu") (net {net_id}) (uuid "{next_uuid()}"))')
            # Via at x=12.0 -> continue on B.Cu to x=22.0
            via_lines.append(f'  (via (at 12.0000 {y:.4f}) (size 0.6000) (drill 0.3000) (layers "F.Cu" "B.Cu") (net {net_id}) (uuid "{next_uuid()}"))')
            seg_lines.append(f'  (segment (start 12.0000 {y:.4f}) (end 22.0000 {y:.4f}) (width 0.4200) (layer "B.Cu") (net {net_id}) (uuid "{next_uuid()}"))')

            ports_serdes.append({
                "name": f"P_{nname}_TX", "kind": "edge", "z0_ohm": 50.0,
                "positive": {"mode": "kicad_pad", "footprint": ref_l, "pad": "1", "direction_deg": 180.0},
            })
            ports_serdes.append({
                "name": f"P_{nname}_RX", "kind": "edge", "z0_ohm": 50.0,
                "positive": {"mode": "kicad_pad", "footprint": ref_r, "pad": "1", "direction_deg": 0.0},
            })
            net_id += 1

    # Ground stitching vias between lanes and at board edges (5 rows x 7 columns = 35 GND vias)
    for vy in (1.5, 5.5, 9.5, 13.5, 17.5):
        for vx in (3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0):
            via_lines.append(
                f'  (via (at {vx:.4f} {vy:.4f}) (size 0.6000) (drill 0.3000) (layers "F.Cu" "B.Cu") (net 1) (uuid "{next_uuid()}"))'
            )

    b_serdes = f"""(kicad_pcb (version 20240108) (generator "rustemx_v02_gen") (generator_version "0.2")
  (general (thickness 1.156))
  (paper "A4")
{gf.kicad_layers_4l()}
  (setup
{gf.kicad_stackup_4l_ro4350b()}
    (pad_to_mask_clearance 0.05)
    (pcbplotparams (layerselection 0x00010fc_ffffffff) (plot_on_all_layers_selection 0x0000000_00000000))
  )
{chr(10).join(nets_lines)}
{gf.kicad_edge_cuts_rect(0.0, 0.0, 24.0, 19.0)}
{chr(10).join(fp_lines)}
{chr(10).join(seg_lines)}
{chr(10).join(via_lines)}
{gf.kicad_zone(1, "GND", "In1.Cu", 0.5, 0.5, 23.5, 18.5, clearance=0.35)}
{gf.kicad_zone(1, "GND", "In2.Cu", 0.5, 0.5, 23.5, 18.5, clearance=0.35)}
)
"""
    p_serdes = OUT_DIR / "kicad_4l_quad_serdes_bus.kicad_pcb"
    p_serdes.write_text(b_serdes)
    boards.append(p_serdes)
    gf.write_json(OUT_DIR / "kicad_4l_quad_serdes_bus.ports.json", {
        "schema": "rustemx.ports.v1",
        "ports": ports_serdes,
    })

    return boards


def main() -> int:
    generate_v02_ic_fixtures()
    boards = generate_v02_pcb_fixtures()
    gf.run_kicad_drc_and_fill(boards)
    print(f"Generated and DRC-verified {len(boards)} KiCad v0.2 boards + 4 IHP v0.2 IC GDS fixtures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
