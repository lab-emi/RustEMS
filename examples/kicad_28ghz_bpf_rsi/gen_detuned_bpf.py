#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 RustEDA contributors
"""Generate the intentionally detuned 28 GHz 3-resonator Rogers RO4350B edge-coupled BPF `.kicad_pcb`."""
from __future__ import annotations

import json
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent

# Deterministic UUIDs for surgical `rustemx backannotate` (`SetSegmentGeometry` / `SetFootprintPos`)
UUIDS = {
    "feed_in": "11111111-2800-4000-8000-000000000001",
    "c0":      "11111111-2800-4000-8000-000000000002",
    "res1":    "11111111-2800-4000-8000-000000000003",
    "res2":    "11111111-2800-4000-8000-000000000004",
    "res3":    "11111111-2800-4000-8000-000000000005",
    "c3":      "11111111-2800-4000-8000-000000000006",
    "feed_out":"11111111-2800-4000-8000-000000000007",
    "j1_fp":   "22222222-2800-4000-8000-000000000001",
    "j1_pad":  "22222222-2800-4000-8000-000000000002",
    "j2_fp":   "22222222-2800-4000-8000-000000000003",
    "j2_pad":  "22222222-2800-4000-8000-000000000004",
    "zone":    "33333333-2800-4000-8000-000000000001",
}

# Intentionally detuned starting design (f0 ~ 25.5 GHz, IL > 4.5 dB, RL < 7 dB)
DETUNED_PARAMS = {
    "l1_mm": 1.64,
    "l2_mm": 1.66,
    "w1_mm": 0.46,
    "wr1_mm": 0.48,
    "wr2_mm": 0.50,
    "s1_mm": 0.22,
    "s2_mm": 0.42,
}


def compute_layout(p: dict[str, float]) -> dict:
    """Compute symmetric 3-resonator (4-coupled-section) parallel coupled-line coordinates in mm."""
    l1 = float(p["l1_mm"])
    l2 = float(p["l2_mm"])
    w1 = float(p["w1_mm"])
    wr1 = float(p["wr1_mm"])
    wr2 = float(p["wr2_mm"])
    s1 = float(p["s1_mm"])
    s2 = float(p["s2_mm"])

    x_j1 = 0.80
    x_s0 = 1.60
    x_s1 = x_s0 + l1
    x_s2 = x_s1 + l2
    x_s3 = x_s2 + l2
    x_s4 = x_s3 + l1
    x_j2 = x_s4 + 0.80

    y0 = 1.80
    y1 = y0 + 0.5 * (w1 + wr1) + s1
    y2 = y1 + 0.5 * (wr1 + wr2) + s2
    y3 = y2 + 0.5 * (wr2 + wr1) + s2
    y4 = y3 + 0.5 * (wr1 + w1) + s1

    x_step = 0.35
    return {
        "j1": (x_j1, y0),
        "j2": (x_j2, y4),
        "segments": [
            ("feed_in",  "RF_IN",  x_j1,          y0, x_s0 - x_step, y0, 0.52),
            ("c0",       "RF_IN",  x_s0 - x_step, y0, x_s1,          y0, w1),
            ("res1",     "RES1",   x_s0,          y1, x_s2,          y1, wr1),
            ("res2",     "RES2",   x_s1,          y2, x_s3,          y2, wr2),
            ("res3",     "RES3",   x_s2,          y3, x_s4,          y3, wr1),
            ("c3",       "RF_OUT", x_s3,          y4, x_s4 + x_step, y4, w1),
            ("feed_out", "RF_OUT", x_s4 + x_step, y4, x_j2,          y4, 0.52),
        ],
    }


def make_backannotate_ops(p: dict[str, float]) -> list[dict]:
    """Emit exact `KicadEditOp` list for `rustemx backannotate`."""
    lay = compute_layout(p)
    ops: list[dict] = []
    for key, net, x0, y0, x1, y1, w in lay["segments"]:
        ops.append({
            "op": "set_segment_geometry",
            "net": net,
            "uuid": UUIDS[key],
            "layer": "F.Cu",
            "start_x_mm": round(x0, 5),
            "start_y_mm": round(y0, 5),
            "end_x_mm": round(x1, 5),
            "end_y_mm": round(y1, 5),
            "width_mm": round(w, 5),
        })
    ops.append({
        "op": "set_footprint_pos",
        "reference": "J2",
        "x_mm": round(lay["j2"][0], 5),
        "y_mm": round(lay["j2"][1], 5),
    })
    return ops


def render_kicad_pcb(p: dict[str, float]) -> str:
    lay = compute_layout(p)
    j1x, j1y = lay["j1"]
    j2x, j2y = lay["j2"]
    bx, by = 10.6, 8.2

    seg_blocks = []
    for key, net, x0, y0, x1, y1, w in lay["segments"]:
        seg_blocks.append(f"""\t(segment
\t\t(start {x0:.5f} {y0:.5f})
\t\t(end {x1:.5f} {y1:.5f})
\t\t(width {w:.5f})
\t\t(layer "F.Cu")
\t\t(net "{net}")
\t\t(uuid "{UUIDS[key]}")
\t)""")
    segs_str = "\n".join(seg_blocks)

    return f"""(kicad_pcb
\t(version 20260206)
\t(generator "pcbnew")
\t(generator_version "10.0")
\t(general
\t\t(thickness 0.324)
\t\t(legacy_teardrops no)
\t)
\t(paper "A4")
\t(layers
\t\t(0 "F.Cu" signal)
\t\t(2 "B.Cu" signal)
\t\t(5 "F.SilkS" user "F.Silkscreen")
\t\t(7 "B.SilkS" user "B.Silkscreen")
\t\t(1 "F.Mask" user)
\t\t(3 "B.Mask" user)
\t\t(25 "Edge.Cuts" user)
\t\t(31 "F.CrtYd" user "F.Courtyard")
\t\t(35 "F.Fab" user)
\t)
\t(setup
\t\t(stackup
\t\t\t(layer "F.Cu"
\t\t\t\t(type "copper")
\t\t\t\t(thickness 0.035)
\t\t\t)
\t\t\t(layer "dielectric 1"
\t\t\t\t(type "core")
\t\t\t\t(thickness 0.254)
\t\t\t\t(material "RO4350B")
\t\t\t\t(epsilon_r 3.66)
\t\t\t\t(loss_tangent 0.0037)
\t\t\t)
\t\t\t(layer "B.Cu"
\t\t\t\t(type "copper")
\t\t\t\t(thickness 0.035)
\t\t\t)
\t\t\t(copper_finish "ENIG")
\t\t\t(dielectric_constraints yes)
\t\t)
\t\t(pad_to_mask_clearance 0.05)
\t\t(allow_soldermask_bridges_in_footprints no)
\t)
\t(net 0 "")
\t(net 1 "GND")
\t(net 2 "RF_IN")
\t(net 3 "RES1")
\t(net 4 "RES2")
\t(net 5 "RES3")
\t(net 6 "RF_OUT")
\t(footprint "RustEMX:RF_Pad"
\t\t(layer "F.Cu")
\t\t(uuid "{UUIDS['j1_fp']}")
\t\t(at {j1x:.5f} {j1y:.5f})
\t\t(property "Reference" "J1"
\t\t\t(at 0 -1.2 0)
\t\t\t(layer "F.SilkS")
\t\t\t(hide yes)
\t\t\t(uuid "22222222-2800-4000-8000-000000000011")
\t\t\t(effects (font (size 0.8 0.8) (thickness 0.12)))
\t\t)
\t\t(property "Value" "RF_PORT"
\t\t\t(at 0 1.2 0)
\t\t\t(layer "F.SilkS")
\t\t\t(hide yes)
\t\t\t(uuid "22222222-2800-4000-8000-000000000012")
\t\t\t(effects (font (size 0.8 0.8) (thickness 0.12)))
\t\t)
\t\t(pad "1" smd rect
\t\t\t(at 0 0)
\t\t\t(size 0.52 0.52)
\t\t\t(layers "F.Cu" "F.Mask")
\t\t\t(net 2 "RF_IN")
\t\t\t(uuid "{UUIDS['j1_pad']}")
\t\t)
\t)
\t(footprint "RustEMX:RF_Pad"
\t\t(layer "F.Cu")
\t\t(uuid "{UUIDS['j2_fp']}")
\t\t(at {j2x:.5f} {j2y:.5f})
\t\t(property "Reference" "J2"
\t\t\t(at 0 -1.2 0)
\t\t\t(layer "F.SilkS")
\t\t\t(hide yes)
\t\t\t(uuid "22222222-2800-4000-8000-000000000021")
\t\t\t(effects (font (size 0.8 0.8) (thickness 0.12)))
\t\t)
\t\t(property "Value" "RF_PORT"
\t\t\t(at 0 1.2 0)
\t\t\t(layer "F.SilkS")
\t\t\t(hide yes)
\t\t\t(uuid "22222222-2800-4000-8000-000000000022")
\t\t\t(effects (font (size 0.8 0.8) (thickness 0.12)))
\t\t)
\t\t(pad "1" smd rect
\t\t\t(at 0 0)
\t\t\t(size 0.52 0.52)
\t\t\t(layers "F.Cu" "F.Mask")
\t\t\t(net 6 "RF_OUT")
\t\t\t(uuid "{UUIDS['j2_pad']}")
\t\t)
\t)
\t(gr_line (start 0 0) (end {bx} 0) (stroke (width 0.1) (type solid)) (layer "Edge.Cuts") (uuid "44444444-2800-4000-8000-000000000001"))
\t(gr_line (start {bx} 0) (end {bx} {by}) (stroke (width 0.1) (type solid)) (layer "Edge.Cuts") (uuid "44444444-2800-4000-8000-000000000002"))
\t(gr_line (start {bx} {by}) (end 0 {by}) (stroke (width 0.1) (type solid)) (layer "Edge.Cuts") (uuid "44444444-2800-4000-8000-000000000003"))
\t(gr_line (start 0 {by}) (end 0 0) (stroke (width 0.1) (type solid)) (layer "Edge.Cuts") (uuid "44444444-2800-4000-8000-000000000004"))
{segs_str}
\t(zone
\t\t(net 1)
\t\t(net_name "GND")
\t\t(layer "B.Cu")
\t\t(uuid "{UUIDS['zone']}")
\t\t(hatch edge 0.5)
\t\t(connect_pads yes (clearance 0.2))
\t\t(min_thickness 0.15)
\t\t(fill yes (thermal_gap 0.25) (thermal_bridge_width 0.25) (island_removal_mode 0))
\t\t(polygon
\t\t\t(pts (xy 0.3 0.3) (xy {bx - 0.3:.2f} 0.3) (xy {bx - 0.3:.2f} {by - 0.3:.2f}) (xy 0.3 {by - 0.3:.2f}))
\t\t)
\t\t(filled_polygon
\t\t\t(layer "B.Cu")
\t\t\t(pts (xy 0.3 0.3) (xy {bx - 0.3:.2f} 0.3) (xy {bx - 0.3:.2f} {by - 0.3:.2f}) (xy 0.3 {by - 0.3:.2f}))
\t\t)
\t)
)
"""


def write_rf_kicad_pro(path: Path) -> None:
    """Write standard Rogers RO4350B mmWave RF fab rules (0.08 mm min clearance/track)."""
    path.write_text(json.dumps({
        "board": {
            "design_settings": {
                "rule_severities": {
                    "track_dangling": "ignore",
                    "isolated_copper": "ignore",
                    "lib_footprint_issues": "ignore",
                },
                "rules": {
                    "min_clearance": 0.08,
                    "min_track_width": 0.08,
                    "min_copper_edge_clearance": 0.20,
                },
            }
        },
        "net_settings": {
            "classes": [
                {
                    "name": "Default",
                    "clearance": 0.08,
                    "track_width": 0.20,
                }
            ]
        },
    }, indent=2) + "\n")


def write_ports_json(path: Path) -> None:
    path.write_text(json.dumps({
        "schema": "rustemx.ports.v1",
        "ports": [
            {
                "name": "P1_IN",
                "kind": "edge",
                "z0_ohm": 50.0,
                "positive": {
                    "mode": "kicad_pad",
                    "footprint": "J1",
                    "pad": "1",
                    "direction_deg": 180.0,
                },
            },
            {
                "name": "P2_OUT",
                "kind": "edge",
                "z0_ohm": 50.0,
                "positive": {
                    "mode": "kicad_pad",
                    "footprint": "J2",
                    "pad": "1",
                    "direction_deg": 0.0,
                },
            },
        ],
    }, indent=2) + "\n")


def main() -> int:
    pcb_p = THIS_DIR / "bpf_28ghz_detuned.kicad_pcb"
    pro_p = THIS_DIR / "bpf_28ghz_detuned.kicad_pro"
    ports_p = THIS_DIR / "bpf_28ghz.ports.json"
    pcb_p.write_text(render_kicad_pcb(DETUNED_PARAMS))
    write_rf_kicad_pro(pro_p)
    write_ports_json(ports_p)
    print(f"Wrote {pcb_p.name}, {pro_p.name}, {ports_p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
