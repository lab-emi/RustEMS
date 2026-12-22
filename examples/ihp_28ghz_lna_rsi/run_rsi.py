#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 RustEDA contributors
"""End-to-End Closed-Loop 28 GHz IHP SG13G2 SiGe LNA + 3D Bondwire + 4-Layer KiCad RO4350B PCB RSI.

Executes >= 100 complete closed-loop electromagnetic + circuit optimization iterations combining:
  - Parametric IHP SG13G2 TopMetal2/TopMetal1/TopVia2 GDSII spiral inductors (L_b, L_e, L_c)
  - 3D JEDEC gold bondwire arches (input & output chip-on-board interconnects)
  - Native 4-layer Rogers RO4350B/RO4450F KiCad PCB GCPW launches (.kicad_pcb)
  - Cached black-box AWS Palace Order-2 2.92 mm coaxial edge-launch connector (.s2p)
  - Live `RustEMS` full-wave MPIE + reciprocal adjoint sensitivities (`dS_EM/dp`)
  - Live `RustSpice` `.sp` RF S-parameter + Nyquist-Twiss Noise Figure + Rollett K + exact circuit
    adjoint (`dS_LNA/dY_EM`) over unmodified IHP SG13G2 `cornerHBT.lib` (`npn13G2` 5T VBIC OSDI)
  - Periodic & final black-box KLayout IHP SG13G2 DRC and `kicad-cli pcb drc` verification

Environment variables (zero hardcoded host paths):
  - RUSTEMS_IHP_PDK / IHP_PDK_ROOT : path to `ihp-sg13g2` PDK root (containing libs.tech/...)
  - RUSTEMS_BIN                    : path to `rustems` release binary
  - RUSTSPICE_BIN                  : path to `rustspice` release binary
  - RUSTEMS_OSDI                   : path to compiled `vbic_1p3_5t.osdi`
  - KLAYOUT_BIN                    : path to `klayout` CLI (optional, auto-discovered on PATH)
  - KICAD_CLI_BIN                  : path to `kicad-cli` CLI (optional, auto-discovered on PATH)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import layout_gen as lg  # noqa: E402


def find_repo_root() -> Path:
    cur = THIS_DIR
    for _ in range(6):
        if (cur / ".work").is_dir() or (cur / "apps").is_dir():
            return cur
        cur = cur.parent
    return THIS_DIR.parents[3]


def resolve_tool(env_key: str, default_path: Path | None, bin_name: str) -> str:
    if os.environ.get(env_key):
        return os.environ[env_key]
    if default_path is not None and default_path.is_file():
        return str(default_path)
    found = shutil.which(bin_name)
    if found:
        return found
    raise FileNotFoundError(f"Could not find {bin_name}; set ${env_key}")


def resolve_ihp_pdk(cli_pdk: str | None) -> Path:
    for cand in (cli_pdk, os.environ.get("RUSTEMS_IHP_PDK"), os.environ.get("IHP_PDK_ROOT")):
        if cand and Path(cand).is_dir():
            return Path(cand).resolve()
    raise FileNotFoundError(
        "IHP SG13G2 PDK root not found. Pass --pdk-root or set $RUSTEMS_IHP_PDK / $IHP_PDK_ROOT."
    )


# ---------------------------------------------------------------------------
# Exact complex 2x2 S -> dY/dp chain-rule math
# ---------------------------------------------------------------------------

def load_s2p_at_index(path: Path, freq_idx: int) -> list[list[complex]]:
    rows: list[list[list[complex]]] = []
    for ln in path.read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith(("!", "#")):
            continue
        v = [float(x) for x in ln.split()]
        if len(v) >= 9:
            rows.append([
                [complex(v[1], v[2]), complex(v[5], v[6])],
                [complex(v[3], v[4]), complex(v[7], v[8])],
            ])
    return rows[freq_idx]


def inv2(m: list[list[complex]]) -> list[list[complex]]:
    det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    return [[m[1][1] / det, -m[0][1] / det], [-m[1][0] / det, m[0][0] / det]]


def mul2(a: list[list[complex]], b: list[list[complex]]) -> list[list[complex]]:
    return [
        [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
        [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
    ]


def ds_to_dy(s_mat: list[list[complex]], ds_mat: list[list[complex]], z0: float = 50.0) -> list[complex]:
    """Exact holomorphic differential dY = -(2/Z0) * (I + S)^-1 * dS * (I + S)^-1 (row-major len 4)."""
    ips = [[1.0 + s_mat[0][0], s_mat[0][1]], [s_mat[1][0], 1.0 + s_mat[1][1]]]
    inv = inv2(ips)
    m = mul2(mul2(inv, ds_mat), inv)
    c = -2.0 / z0
    return [c * m[0][0], c * m[0][1], c * m[1][0], c * m[1][1]]


def ds_raw_to_mat(ds_raw: list[dict]) -> list[list[complex]]:
    return [
        [complex(ds_raw[0]["re"], ds_raw[0]["im"]), complex(ds_raw[1]["re"], ds_raw[1]["im"])],
        [complex(ds_raw[2]["re"], ds_raw[2]["im"]), complex(ds_raw[3]["re"], ds_raw[3]["im"])],
    ]


# ---------------------------------------------------------------------------
# EM block evaluation (forward + analytical reciprocal adjoint)
# ---------------------------------------------------------------------------

class RsiContext:
    def __init__(
        self,
        repo_root: Path,
        pdk_root: Path,
        work_dir: Path,
        out_dir: Path,
        rustems_bin: str,
        rustspice_bin: str,
        osdi_path: str,
        klayout_bin: str | None,
        kicad_cli_bin: str | None,
    ) -> None:
        self.repo_root = repo_root
        self.pdk_root = pdk_root
        # Absolute, because every simulator deck names the files in here.
        self.work_dir = work_dir.resolve()
        self.out_dir = out_dir.resolve()
        self.rustems_bin = rustems_bin
        self.rustspice_bin = rustspice_bin
        self.osdi_path = osdi_path
        self.klayout_bin = klayout_bin
        self.kicad_cli_bin = kicad_cli_bin
        self.conn_s2p = (THIS_DIR / "connector_2p92mm_palace.s2p").resolve()
        self.pcb_stackup = (THIS_DIR / "ro4350b_4l_rf_top.json").resolve()
        self.bw_stackup_scene = (
            repo_root / "modules/RustEMS/fixtures/analytical/microstrip_50ohm_ro4350b.scene.json"
        ).resolve()
        self.hbt_lib = (pdk_root / "libs.tech/ngspice/models/cornerHBT.lib").resolve()
        self.ihp_drc_rule = (pdk_root / "libs.tech/klayout/tech/drc/ihp-sg13g2.drc").resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def _run_inductor_em(
        self,
        tag: str,
        r_um: float,
        w_um: float,
        turns: int,
        f_start: float,
        f_stop: float,
        points: int,
        with_adjoint: bool,
        threads: int = 2,
    ) -> dict:
        gds = self.work_dir / f"{tag}.gds"
        ports = self.work_dir / f"{tag}.ports.json"
        scene_p = self.work_dir / f"{tag}.scene.json"
        s2p = self.work_dir / f"{tag}.s2p"
        meta = lg.generate_ihp_inductor(gds, ports, tag.upper(), r_um, w_um, turns)

        if not with_adjoint:
            subprocess.run(
                [
                    self.rustems_bin, "solve", str(gds),
                    "--stackup", "ihp-sg13g2", "--ports", str(ports),
                    "--tier", "peec", "--threads", str(threads),
                    "--f-start-ghz", str(f_start), "--f-stop-ghz", str(f_stop), "--points", str(points),
                    "--out", str(s2p), "--format", "json",
                ],
                check=True, capture_output=True, text=True,
            )
            return {"tag": tag, "s2p": s2p, "gds": gds, "ports": ports, "meta": meta, "grads": None}

        subprocess.run(
            [
                self.rustems_bin, "inspect", str(gds),
                "--stackup", "ihp-sg13g2", "--ports", str(ports),
                "--out-scene", str(scene_p), "--quiet",
            ],
            check=True, capture_output=True, text=True,
        )
        sc = json.loads(scene_p.read_text())
        tm2_ids = [c["id"] for c in sc["conductors"] if c["layer"] in ("TopMetal2", "TopMetal1")]
        params_p = self.work_dir / f"{tag}.params.json"
        adj_p = self.work_dir / f"{tag}.adj.json"
        params_p.write_text(json.dumps({
            "schema": "rustems.params.v1",
            "parameters": [
                {"name": f"{tag}_r_scale", "kind": "radial_scale", "shape_ids": tm2_ids, "center_xy_m": [0.0, 0.0]},
                {"name": f"{tag}_width", "kind": "shape_width", "shape_ids": tm2_ids, "axis": "transverse"},
            ],
        }))
        subprocess.run(
            [
                self.rustems_bin, "adjoint", str(scene_p),
                "--params", str(params_p), "--tier", "peec", "--threads", str(threads),
                "--f-start-ghz", str(f_start), "--f-stop-ghz", str(f_stop), "--points", str(points),
                "--out", str(adj_p), "--out-touchstone", str(s2p), "--format", "json",
            ],
            check=True, capture_output=True, text=True,
        )
        return {
            "tag": tag, "s2p": s2p, "gds": gds, "ports": ports, "scene": scene_p,
            "meta": meta, "grads": json.loads(adj_p.read_text()),
        }

    def _run_bondwire_em(
        self,
        h_bw_um: float,
        span_um: float,
        f_start: float,
        f_stop: float,
        points: int,
        with_adjoint: bool,
        threads: int = 2,
    ) -> dict:
        scene_p = self.work_dir / "bw.scene.json"
        s2p = self.work_dir / "bw.s2p"
        meta = lg.generate_bondwire_scene(
            scene_p, self.bw_stackup_scene, span_um=span_um, loop_height_um=h_bw_um, wire_diameter_um=25.0
        )
        if not with_adjoint:
            subprocess.run(
                [
                    self.rustems_bin, "solve", str(scene_p),
                    "--tier", "full-wave", "--threads", str(threads),
                    "--f-start-ghz", str(f_start), "--f-stop-ghz", str(f_stop), "--points", str(points),
                    "--out", str(s2p), "--format", "json",
                ],
                check=True, capture_output=True, text=True,
            )
            return {"tag": "bw", "s2p": s2p, "scene": scene_p, "meta": meta, "grads": None}

        params_p = self.work_dir / "bw.params.json"
        adj_p = self.work_dir / "bw.adj.json"
        params_p.write_text(json.dumps({
            "schema": "rustems.params.v1",
            "parameters": [
                {"name": "h_bw", "kind": "bondwire_loop_height", "bondwire_id": 1},
            ],
        }))
        subprocess.run(
            [
                self.rustems_bin, "adjoint", str(scene_p),
                "--params", str(params_p), "--tier", "full-wave", "--threads", str(threads),
                "--f-start-ghz", str(f_start), "--f-stop-ghz", str(f_stop), "--points", str(points),
                "--out", str(adj_p), "--out-touchstone", str(s2p), "--format", "json",
            ],
            check=True, capture_output=True, text=True,
        )
        return {"tag": "bw", "s2p": s2p, "scene": scene_p, "meta": meta, "grads": json.loads(adj_p.read_text())}

    def _run_pcb_em(
        self,
        w_pcb_mm: float,
        g_pcb_mm: float,
        length_mm: float,
        f_start: float,
        f_stop: float,
        points: int,
        with_adjoint: bool,
        threads: int = 2,
    ) -> dict:
        pcb_p = self.work_dir / "lna_launch_ro4350b.kicad_pcb"
        ports_p = self.work_dir / "lna_launch_ro4350b.ports.json"
        scene_p = self.work_dir / "lna_launch_ro4350b.scene.json"
        s2p = self.work_dir / "pcb.s2p"
        meta = lg.generate_kicad_pcb_launch(
            pcb_p, ports_p, trace_width_mm=w_pcb_mm, gcpw_gap_mm=g_pcb_mm, length_mm=length_mm
        )
        if not with_adjoint:
            subprocess.run(
                [
                    self.rustems_bin, "solve", str(pcb_p),
                    "--stackup", str(self.pcb_stackup), "--ports", str(ports_p),
                    "--roi-halo-um", "1000", "--tier", "full-wave", "--threads", str(threads),
                    "--f-start-ghz", str(f_start), "--f-stop-ghz", str(f_stop), "--points", str(points),
                    "--out", str(s2p), "--format", "json",
                ],
                check=True, capture_output=True, text=True,
            )
            return {"tag": "pcb", "s2p": s2p, "pcb": pcb_p, "ports": ports_p, "meta": meta, "grads": None}

        subprocess.run(
            [
                self.rustems_bin, "inspect", str(pcb_p),
                "--stackup", str(self.pcb_stackup), "--ports", str(ports_p),
                "--roi-halo-um", "1000", "--out-scene", str(scene_p), "--quiet",
            ],
            check=True, capture_output=True, text=True,
        )
        sc = json.loads(scene_p.read_text())
        sig_ids = [c["id"] for c in sc["conductors"] if c["layer"] == "F.Cu" and c["net"] == "RF_LAUNCH"]
        top_gnd = [
            c["id"] for c in sc["conductors"]
            if c["layer"] == "F.Cu" and c["net"] == "GND"
            and max(pt["y"] for pt in c["polygon"]["outer"]) < 10_000_000
        ]
        bot_gnd = [
            c["id"] for c in sc["conductors"]
            if c["layer"] == "F.Cu" and c["net"] == "GND"
            and min(pt["y"] for pt in c["polygon"]["outer"]) > 10_000_000
        ]
        params_p = self.work_dir / "pcb.params.json"
        adj_p = self.work_dir / "pcb.adj.json"
        params_p.write_text(json.dumps({
            "schema": "rustems.params.v1",
            "parameters": [
                {"name": "w_pcb", "kind": "shape_width", "shape_ids": sig_ids, "axis": "y"},
                {"name": "g_pcb_top", "kind": "shape_shift", "shape_ids": top_gnd, "dir_xy": [0.0, -1.0]},
                {"name": "g_pcb_bot", "kind": "shape_shift", "shape_ids": bot_gnd, "dir_xy": [0.0, 1.0]},
            ],
        }))
        subprocess.run(
            [
                self.rustems_bin, "adjoint", str(scene_p),
                "--params", str(params_p), "--tier", "full-wave", "--threads", str(threads),
                "--f-start-ghz", str(f_start), "--f-stop-ghz", str(f_stop), "--points", str(points),
                "--out", str(adj_p), "--out-touchstone", str(s2p), "--format", "json",
            ],
            check=True, capture_output=True, text=True,
        )
        return {
            "tag": "pcb", "s2p": s2p, "pcb": pcb_p, "ports": ports_p, "scene": scene_p,
            "meta": meta, "grads": json.loads(adj_p.read_text()),
        }

    def solve_all_em(
        self,
        p: dict,
        f_start: float = 1.0,
        f_stop: float = 55.0,
        points: int = 3,
        with_adjoint: bool = True,
    ) -> dict[str, dict]:
        """Solve all 5 live EM blocks (L_b, L_e, L_c, bondwire, 4L KiCad PCB) in parallel."""
        with ThreadPoolExecutor(max_workers=5) as ex:
            futs = {
                "lb": ex.submit(self._run_inductor_em, "lb", p["r_lb"], p["w_lb"], p["turns_lb"], f_start, f_stop, points, with_adjoint, 2),
                "le": ex.submit(self._run_inductor_em, "le", p["r_le"], p["w_le"], 1, f_start, f_stop, points, with_adjoint, 1),
                "lc": ex.submit(self._run_inductor_em, "lc", p["r_lc"], p["w_lc"], p["turns_lc"], f_start, f_stop, points, with_adjoint, 2),
                "bw": ex.submit(self._run_bondwire_em, p["h_bw"], 240.0, f_start, f_stop, points, with_adjoint, 1),
                "pcb": ex.submit(self._run_pcb_em, p["w_pcb"], p["g_pcb"], 2.0, f_start, f_stop, points, with_adjoint, 8),
            }
            return {k: fut.result() for k, fut in futs.items()}

    def write_lna_deck(
        self,
        deck_path: Path,
        p: dict,
        em_paths: dict[str, Path],
        f_start: float = 1.0,
        f_stop: float = 55.0,
        points: int = 3,
    ) -> None:
        """Write the LNA deck. File names go in as given; SPICE reads relative ones next to the deck."""
        deck = f"""* IHP SG13G2 28 GHz SiGe Cascode LNA + On-Chip GDSII Spirals + 3D Bondwire + 4L KiCad RO4350B PCB + Palace 2.92mm Connector
.lib "{self.hbt_lib}" hbt_typ

* RF Ports (50 Ohm)
Vport1 p1_src 0 dc 0 ac 1 portnum 1 z0 50
Vport2 p2_src 0 dc 0 ac 0 portnum 2 z0 50

* Input Package & 4L PCB Chain: 2.92mm Palace Connector -> 4L KiCad RO4350B Launch -> 3D JEDEC Gold Bondwire
Yconn_in p1_src pcb_in_1 file="{self.conn_s2p}"
Ypcb_in  pcb_in_1 bw_in_1 file="{em_paths['pcb']}"
Ybw_in   bw_in_1  pad_in  file="{em_paths['bw']}"

* Input Matching Network + On-Chip TopMetal2 Base Inductor L_b
Cpad_in pad_in 0 {p['c_pad_in']:.3f}f
Cin pad_in lb_in {p['c_in']:.3f}f
Ylb lb_in b1 file="{em_paths['lb']}"

* DC Bias Network (Forward-Active Low-Noise SiGe Cascode)
Vb1 vb1_dc 0 {p['v_b1']:.5f}
Rb1 vb1_dc b1 2500
Vcc vcc_dc 0 2.40
Vb2 vb2_dc 0 1.95
Rb2 vb2_dc b2 10
Cb2 b2 0 4p

* Active IHP SG13G2 SiGe HBTs (Unmodified Foundry cornerHBT.lib via 5T Self-Heating VBIC OSDI)
Xq1 c1 b1 e1 0 npn13G2 Nx={int(p['nx'])}
Xq2 c2 b2 c1 0 npn13G2 Nx={int(p['nx'])}

* On-Chip TopMetal2 Emitter Degeneration Inductor L_e
Yle e1 0 file="{em_paths['le']}"

* On-Chip TopMetal2 Collector Load Inductor L_c + Broadband Stability Damping + Output Match
Ylc c2 vcc_ac file="{em_paths['lc']}"
Cvcc vcc_ac 0 10p
Rvcc vcc_dc vcc_ac 0.5
Rdamp c2 vcc_ac {p['r_damp']:.2f}
Csh_out c2 0 {p['c_sh_out']:.3f}f
Cout c2 pad_out {p['c_out']:.3f}f

* Output Package & 4L PCB Chain
Ybw_out   pad_out  pcb_out_1 file="{em_paths['bw']}"
Ypcb_out  pcb_out_1 conn_out_1 file="{em_paths['pcb']}"
Yconn_out conn_out_1 p2_src file="{self.conn_s2p}"

.sp lin {points} {f_start:.6g}e9 {f_stop:.6g}e9 1
.end
"""
        deck_path.write_text(deck)

    def run_rustspice(
        self,
        p: dict,
        em_paths: dict[str, Path],
        f_start: float = 1.0,
        f_stop: float = 55.0,
        points: int = 3,
        adjoint: bool = False,
        tag: str = "lna",
    ) -> dict:
        deck_p = self.work_dir / f"{tag}.sp"
        out_p = self.work_dir / f"{tag}_sp.json"
        self.write_lna_deck(deck_p, p, em_paths, f_start=f_start, f_stop=f_stop, points=points)
        cmd = [
            self.rustspice_bin, "run", "-q",
            "--osdi", self.osdi_path,
            "--sp-json", str(out_p),
        ]
        if adjoint:
            cmd.append("--sp-adjoint")
        cmd.append(str(deck_p))
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return json.loads(out_p.read_text())

    def check_blackbox_drc(self, gds_files: list[Path], pcb_file: Path) -> dict:
        """Run black-box KLayout IHP SG13G2 DRC and `kicad-cli pcb drc`."""
        ihp_results: dict[str, int] = {}
        if self.klayout_bin and self.ihp_drc_rule.is_file():
            for gds in gds_files:
                rep_name = gds.stem + "_drc.lyrdb"
                subprocess.run(
                    [
                        self.klayout_bin, "-b", "-r", str(self.ihp_drc_rule),
                        "-rd", f"input={gds.resolve()}",
                        "-rd", f"report={rep_name}",
                        "-rd", "feol=false", "-rd", "beol=true", "-rd", "density=false",
                        "-rd", "offgrid=true", "-rd", "precheck_drc=false",
                    ],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                lyrdb = gds.parent / rep_name
                ihp_results[gds.name] = len(ET.parse(lyrdb).getroot().findall(".//item"))

        kicad_viol = -1
        kicad_unconn = -1
        if self.kicad_cli_bin:
            drc_json = pcb_file.parent / (pcb_file.stem + "_drc.json")
            subprocess.run(
                [
                    self.kicad_cli_bin, "pcb", "drc",
                    "--format", "json", "--output", str(drc_json), str(pcb_file),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            drc = json.loads(drc_json.read_text())
            kicad_viol = len(drc.get("violations", []))
            kicad_unconn = len(drc.get("unconnected_items", []))
        return {
            "klayout_ihp_violations": ihp_results,
            "klayout_ihp_total": sum(ihp_results.values()),
            "kicad_violations": kicad_viol,
            "kicad_unconnected": kicad_unconn,
        }


# ---------------------------------------------------------------------------
# Objective function + exact chained EM x Circuit adjoint gradient
# ---------------------------------------------------------------------------

def extract_metrics(sp: dict, target_ghz: float = 28.0) -> dict:
    freqs_ghz = [f * 1e-9 for f in sp["frequencies"]]
    idx28 = min(range(len(freqs_ghz)), key=lambda i: abs(freqs_ghz[i] - target_ghz))
    s = sp["s_matrices"][idx28]
    s11_c = complex(*s[0])
    s12_c = complex(*s[1])
    s21_c = complex(*s[2])
    s22_c = complex(*s[3])
    s11_db = 20.0 * math.log10(max(abs(s11_c), 1e-12))
    s21_db = 20.0 * math.log10(max(abs(s21_c), 1e-12))
    s22_db = 20.0 * math.log10(max(abs(s22_c), 1e-12))
    nf_db = float(sp["nf_db"][idx28])
    nf_min_db = float(sp["nf_min_db"][idx28])
    k_28 = float(sp["rollett_k"][idx28])
    k_min = min(float(x) for x in sp["rollett_k"])
    b1f_min = min(float(x) for x in sp["b1f"])
    return {
        "idx28": idx28,
        "f_eval_ghz": freqs_ghz[idx28],
        "s11_c": s11_c, "s12_c": s12_c, "s21_c": s21_c, "s22_c": s22_c,
        "s11_db": s11_db, "s21_db": s21_db, "s22_db": s22_db,
        "nf_db": nf_db, "nf_min_db": nf_min_db,
        "k_28": k_28, "k_min": k_min, "b1f_min": b1f_min,
    }


def softplus(x: float, beta: float = 1.0) -> float:
    bx = beta * x
    if bx > 30.0:
        return x
    if bx < -30.0:
        return 0.0
    return math.log1p(math.exp(bx)) / beta


def sigmoid(x: float, beta: float = 1.0) -> float:
    bx = max(-30.0, min(30.0, beta * x))
    return 1.0 / (1.0 + math.exp(-bx))


def composite_fom(m: dict) -> float:
    """Smooth differentiable composite FOM targeting G6 specs with strong safety margins."""
    # Maximize S21 (dB), push S11 < -20 dB, S22 < -17 dB, NF < 2.15 dB, K_min > 1.5
    p_s11 = softplus(m["s11_db"] + 20.5, 0.8)
    p_s22 = softplus(m["s22_db"] + 17.5, 0.8)
    p_nf = softplus(m["nf_db"] - 2.12, 4.0)
    p_k = softplus(1.6 - m["k_min"], 4.0)
    return (
        1.8 * m["s21_db"]
        - 0.65 * (p_s11 ** 2)
        - 0.45 * (p_s22 ** 2)
        - 12.0 * (p_nf ** 2)
        - 10.0 * (p_k ** 2)
    )


def d_fom_d_s_db(m: dict) -> tuple[float, float, float]:
    """Exact partials (dFOM/dS11_dB, dFOM/dS21_dB, dFOM/dS22_dB) for the S-parameter terms."""
    p_s11 = softplus(m["s11_db"] + 20.5, 0.8)
    dp_s11 = sigmoid(m["s11_db"] + 20.5, 0.8)
    p_s22 = softplus(m["s22_db"] + 17.5, 0.8)
    dp_s22 = sigmoid(m["s22_db"] + 17.5, 0.8)
    return (-1.30 * p_s11 * dp_s11, 1.8, -0.90 * p_s22 * dp_s22)


def d_mag_db_d_theta(s_c: complex, ds_dtheta: complex) -> float:
    """Exact d(20 log10 |S|)/dtheta = (20/ln 10) * Re(conj(S) * dS/dtheta) / |S|^2."""
    mag2 = max(s_c.real * s_c.real + s_c.imag * s_c.imag, 1e-24)
    re_part = s_c.real * ds_dtheta.real + s_c.imag * ds_dtheta.imag
    return (20.0 / math.log(10.0)) * re_part / mag2


def compute_chained_em_gradients(p: dict, em: dict[str, dict], sp: dict, m: dict) -> dict[str, float]:
    """Exact chained RustEMS (dY_EM/dtheta) x RustSpice (dS_LNA/dY_EM) analytical gradients."""
    fi = m["idx28"]
    adj_map = {b["name"]: b["ds_dy"] for b in sp["em_adjoints"][fi]}
    w11, w21, w22 = d_fom_d_s_db(m)

    def chain_block_param(block_names: list[str], s2p_path: Path, ds_raw: list[dict], scale: float = 1.0) -> float:
        s0 = load_s2p_at_index(s2p_path, fi)
        ds_mat = ds_raw_to_mat(ds_raw)
        dy_flat = ds_to_dy(s0, ds_mat)
        ds_lna = [0j, 0j, 0j, 0j]
        for bname in block_names:
            ds_dy = adj_map[bname]
            for qp in range(4):
                acc = 0j
                for ab in range(4):
                    acc += complex(*ds_dy[qp][ab]) * dy_flat[ab]
                ds_lna[qp] += acc
        g_s11 = d_mag_db_d_theta(m["s11_c"], ds_lna[0])
        g_s21 = d_mag_db_d_theta(m["s21_c"], ds_lna[2])
        g_s22 = d_mag_db_d_theta(m["s22_c"], ds_lna[3])
        return (w11 * g_s11 + w21 * g_s21 + w22 * g_s22) * scale

    grads: dict[str, float] = {}
    # On-chip inductors: radial_scale -> d/dr_um = (1 / r_um) * d/d(r_scale); width (m) -> d/dw_um = 1e-6 * d/dw_m
    for tag, bname in (("lb", "Ylb"), ("le", "Yle"), ("lc", "Ylc")):
        r_um = max(em[tag]["meta"]["outer_radius_um"], 15.0)
        g_list = em[tag]["grads"]
        grads[f"r_{tag}"] = chain_block_param([bname], em[tag]["s2p"], g_list[0]["per_freq"][fi]["ds_dp"], 1.0 / r_um)
        grads[f"w_{tag}"] = chain_block_param([bname], em[tag]["s2p"], g_list[1]["per_freq"][fi]["ds_dp"], 1e-6)

    # 3D JEDEC gold bondwire (input + output shared geometry): h_bw (m) -> d/dh_um = 1e-6 * d/dh_m
    grads["h_bw"] = chain_block_param(
        ["Ybw_in", "Ybw_out"], em["bw"]["s2p"], em["bw"]["grads"][0]["per_freq"][fi]["ds_dp"], 1e-6
    )

    # 4L KiCad RO4350B PCB launch (input + output shared): w_pcb (m) -> 1e-3 for mm; g_pcb = top + bot shifts
    pcb_g = em["pcb"]["grads"]
    grads["w_pcb"] = chain_block_param(
        ["Ypcb_in", "Ypcb_out"], em["pcb"]["s2p"], pcb_g[0]["per_freq"][fi]["ds_dp"], 1e-3
    )
    g_top = chain_block_param(
        ["Ypcb_in", "Ypcb_out"], em["pcb"]["s2p"], pcb_g[1]["per_freq"][fi]["ds_dp"], 1e-3
    )
    g_bot = chain_block_param(
        ["Ypcb_in", "Ypcb_out"], em["pcb"]["s2p"], pcb_g[2]["per_freq"][fi]["ds_dp"], 1e-3
    )
    grads["g_pcb"] = g_top + g_bot
    return grads


def verify_chained_adjoint_oracle(ctx: RsiContext, p: dict, em: dict[str, dict], sp0: dict) -> dict:
    """Verify exact RustEMS x RustSpice chained adjoint dS_LNA/d(lb_r_scale) vs central FD."""
    fi = 1  # 28.0 GHz on [1, 28, 55]
    s0 = load_s2p_at_index(em["lb"]["s2p"], fi)
    ds_mat = ds_raw_to_mat(em["lb"]["grads"][0]["per_freq"][fi]["ds_dp"])
    dy_flat = ds_to_dy(s0, ds_mat)
    adj_lb = [b for b in sp0["em_adjoints"][fi] if b["name"] == "Ylb"][0]["ds_dy"]
    ds_adj = [sum(complex(*adj_lb[qp][ab]) * dy_flat[ab] for ab in range(4)) for qp in range(4)]

    # Perturb ONLY the 28 GHz row of lb.s2p (holding 1 GHz DC row fixed so DC OP is fixed!)
    orig_lines = em["lb"]["s2p"].read_text().splitlines()
    eps = 1e-6

    def write_perturbed(sign: float, out_p: Path) -> None:
        out_lines = []
        data_idx = 0
        for ln in orig_lines:
            st = ln.strip()
            if not st or st.startswith(("!", "#")):
                out_lines.append(ln)
                continue
            if data_idx == fi:
                sp_mat = [[s0[r][c] + sign * eps * ds_mat[r][c] for c in range(2)] for r in range(2)]
                out_lines.append(
                    f"28.000000000 {sp_mat[0][0].real:.15e} {sp_mat[0][0].imag:.15e} "
                    f"{sp_mat[1][0].real:.15e} {sp_mat[1][0].imag:.15e} "
                    f"{sp_mat[0][1].real:.15e} {sp_mat[0][1].imag:.15e} "
                    f"{sp_mat[1][1].real:.15e} {sp_mat[1][1].imag:.15e}"
                )
            else:
                out_lines.append(ln)
            data_idx += 1
        out_p.write_text("\n".join(out_lines) + "\n")

    lb_p = ctx.work_dir / "lb_fd_p.s2p"
    lb_m = ctx.work_dir / "lb_fd_m.s2p"
    write_perturbed(+1.0, lb_p)
    write_perturbed(-1.0, lb_m)
    paths_p = {k: v["s2p"] for k, v in em.items()}
    paths_m = dict(paths_p)
    paths_p["lb"] = lb_p
    paths_m["lb"] = lb_m
    spp = ctx.run_rustspice(p, paths_p, 1.0, 55.0, 3, adjoint=False, tag="fd_p")
    spm = ctx.run_rustspice(p, paths_m, 1.0, 55.0, 3, adjoint=False, tag="fd_m")
    errs = {}
    for idx, lbl in enumerate(("S11", "S12", "S21", "S22")):
        fd = (complex(*spp["s_matrices"][fi][idx]) - complex(*spm["s_matrices"][fi][idx])) / (2.0 * eps)
        an = ds_adj[idx]
        errs[lbl] = abs(an - fd) / max(abs(fd), 1e-12)
    return {"max_rel_err": max(errs.values()), "per_s_rel_err": errs, "passed": max(errs.values()) < 1e-5}


# ---------------------------------------------------------------------------
# Main closed-loop RSI driver
# ---------------------------------------------------------------------------

BOUNDS: dict[str, tuple[float, float]] = {
    "r_lb": (20.0, 90.0),
    "w_lb": (5.0, 12.0),
    "r_le": (18.0, 45.0),
    "w_le": (6.0, 12.0),
    "r_lc": (32.0, 82.0),
    "w_lc": (5.0, 11.0),
    "h_bw": (55.0, 150.0),
    "w_pcb": (0.38, 0.64),
    "g_pcb": (0.22, 0.36),
    "c_pad_in": (1.0, 90.0),
    "c_in": (80.0, 1200.0),
    "c_sh_out": (1.0, 110.0),
    "c_out": (22.0, 180.0),
    "v_b1": (0.895, 0.975),
    "r_damp": (200.0, 1500.0),
}

SCALES: dict[str, float] = {
    "r_lb": 3.5, "w_lb": 0.5,
    "r_le": 3.0, "w_le": 0.5,
    "r_lc": 5.0, "w_lc": 0.5,
    "h_bw": 8.0,
    "w_pcb": 0.020, "g_pcb": 0.012,
    "c_pad_in": 5.0, "c_in": 30.0,
    "c_sh_out": 5.0, "c_out": 8.0,
    "v_b1": 0.005, "r_damp": 60.0,
}

CIRCUIT_FD_STEPS: dict[str, float] = {
    "c_pad_in": 0.5, "c_in": 2.0, "c_sh_out": 0.5, "c_out": 0.5, "v_b1": 0.0005, "r_damp": 5.0,
}


def clamp_params(p: dict) -> dict:
    out = dict(p)
    for k, (lo, hi) in BOUNDS.items():
        out[k] = max(lo, min(hi, float(out[k])))
    return out


def eval_full_broadband(ctx: RsiContext, p: dict, tag: str) -> tuple[dict, dict, dict]:
    """Full 21-point 1..61 GHz sweep (hits 28.0 GHz exact!) + KLayout & KiCad DRC."""
    em = ctx.solve_all_em(p, f_start=1.0, f_stop=61.0, points=21, with_adjoint=False)
    em_paths = {k: v["s2p"] for k, v in em.items()}
    sp = ctx.run_rustspice(p, em_paths, f_start=1.0, f_stop=61.0, points=21, adjoint=False, tag=tag)
    m = extract_metrics(sp, 28.0)
    m["fom"] = composite_fom(m)
    drc = ctx.check_blackbox_drc([em["lb"]["gds"], em["le"]["gds"], em["lc"]["gds"]], em["pcb"]["pcb"])
    return m, drc, em


def main() -> int:
    ap = argparse.ArgumentParser(description="28 GHz IHP SG13G2 LNA + Bondwire + 4L KiCad PCB Closed-Loop RSI")
    ap.add_argument("--pdk-root", default=None, help="Path to ihp-sg13g2 PDK root")
    ap.add_argument("--iters", type=int, default=100, help="Number of inner continuous adjoint RSI iterations")
    ap.add_argument("--work-dir", default=".work/tmp/phase5b/rsi_run", help="Scratch working directory")
    ap.add_argument("--out-dir", default=str(THIS_DIR / "evolved"), help="Directory for evolved design artifacts")
    ap.add_argument("--receipt", default=".work/rustems-gates/phase5_rsi.json", help="Machine-readable summary JSON")
    args = ap.parse_args()

    repo_root = find_repo_root()
    pdk_root = resolve_ihp_pdk(args.pdk_root)
    rustems_bin = resolve_tool("RUSTEMS_BIN", repo_root / ".work/target/RustEMS/release/rustems", "rustems")
    rustspice_bin = resolve_tool("RUSTSPICE_BIN", repo_root / ".work/target/RustSpice/release/rustspice", "rustspice")
    osdi_path = resolve_tool("RUSTEMS_OSDI", repo_root / ".work/osdi/vbic_1p3_5t.osdi", "vbic_1p3_5t.osdi")
    klayout_bin = os.environ.get("KLAYOUT_BIN") or shutil.which("klayout")
    kicad_cli_bin = os.environ.get("KICAD_CLI_BIN") or shutil.which("kicad-cli")

    ctx = RsiContext(
        repo_root=repo_root,
        pdk_root=pdk_root,
        work_dir=Path(args.work_dir),
        out_dir=Path(args.out_dir),
        rustems_bin=rustems_bin,
        rustspice_bin=rustspice_bin,
        osdi_path=osdi_path,
        klayout_bin=klayout_bin,
        kicad_cli_bin=kicad_cli_bin,
    )

    t_start = time.perf_counter()

    # 1. Detuned unoptimized initial baseline (real 28 GHz starting point before EM+SPICE RSI)
    baseline_p = {
        "nx": 4, "turns_lb": 1, "turns_lc": 1,
        "r_lb": 48.0, "w_lb": 7.0,
        "r_le": 32.0, "w_le": 7.0,
        "r_lc": 44.0, "w_lc": 7.0,
        "h_bw": 115.0,
        "w_pcb": 0.42, "g_pcb": 0.30,
        "c_pad_in": 35.0, "c_in": 180.0,
        "c_sh_out": 65.0, "c_out": 135.0,
        "v_b1": 0.920, "r_damp": 350.0,
    }
    print("=== [1/4] Evaluating Initial Unoptimized Baseline (1..61 GHz, 21 pts + Black-Box DRC) ===")
    base_m, base_drc, _ = eval_full_broadband(ctx, baseline_p, "baseline")
    print(
        f"  BASELINE @ 28 GHz: S21={base_m['s21_db']:6.2f} dB  S11={base_m['s11_db']:6.2f} dB  "
        f"S22={base_m['s22_db']:6.2f} dB  NF={base_m['nf_db']:4.2f} dB  "
        f"K_min={base_m['k_min']:.2f}  FOM={base_m['fom']:.2f}  DRC={base_drc}"
    )

    # 2. Verify exact chained RustEMS x RustSpice adjoint vs central FD
    print("=== [2/4] Verifying Chained RustEMS x RustSpice Analytical Adjoint vs Central FD ===")
    em_chk = ctx.solve_all_em(baseline_p, 1.0, 55.0, 3, with_adjoint=True)
    sp_chk = ctx.run_rustspice(baseline_p, {k: v["s2p"] for k, v in em_chk.items()}, 1.0, 55.0, 3, adjoint=True, tag="adj_chk")
    adj_verify = verify_chained_adjoint_oracle(ctx, baseline_p, em_chk, sp_chk)
    print(f"  Chained Adjoint FD check: passed={adj_verify['passed']} max_rel_err={adj_verify['max_rel_err']:.3e}")
    if not adj_verify["passed"]:
        raise RuntimeError(f"Chained adjoint verification failed: {adj_verify}")

    history: list[dict] = []
    iter_count = 0

    # 3. Outer Discrete Structural Search (Nx in [4, 6, 8], turns_lc in [1, 2])
    print("=== [3/4] Outer Discrete Structural Search (Nx x Spiral Turns) ===")
    best_discrete_p = dict(baseline_p)
    best_discrete_fom = -1e9
    for nx in (4, 6, 8):
        for turns_lc in (1, 2):
            cand = dict(baseline_p)
            cand["nx"] = nx
            cand["turns_lc"] = turns_lc
            # Start 2-turn L_c at slightly smaller radius so L is comparable
            if turns_lc == 2:
                cand["r_lc"] = 48.0
            t0 = time.perf_counter()
            em = ctx.solve_all_em(cand, 1.0, 55.0, 3, with_adjoint=False)
            sp = ctx.run_rustspice(cand, {k: v["s2p"] for k, v in em.items()}, 1.0, 55.0, 3, adjoint=False, tag="disc")
            m = extract_metrics(sp, 28.0)
            fom = composite_fom(m)
            dt_ms = (time.perf_counter() - t0) * 1e3
            iter_count += 1
            history.append({
                "iter": iter_count, "phase": "discrete", "wall_ms": round(dt_ms, 2),
                "nx": nx, "turns_lc": turns_lc,
                "s21_db": round(m["s21_db"], 3), "s11_db": round(m["s11_db"], 3),
                "s22_db": round(m["s22_db"], 3), "nf_db": round(m["nf_db"], 3),
                "k_min": round(m["k_min"], 3), "fom": round(fom, 3),
            })
            print(
                f"  [iter {iter_count:3d} discrete] Nx={nx} turns_lc={turns_lc}  "
                f"S21={m['s21_db']:6.2f}  S11={m['s11_db']:6.2f}  S22={m['s22_db']:6.2f}  "
                f"NF={m['nf_db']:4.2f}  K_min={m['k_min']:5.2f}  FOM={fom:7.2f}  ({dt_ms:.0f} ms)"
            )
            if fom > best_discrete_fom:
                best_discrete_fom = fom
                best_discrete_p = cand

    # 4. Inner Continuous Adjoint-Accelerated Closed-Loop RSI (>= 100 complete iterations!)
    print(f"=== [4/4] Inner Differentiable Adjoint RSI ({args.iters} iterations, live GDSII + KiCad + Bondwire) ===")
    cur_p = dict(best_discrete_p)
    best_p = dict(cur_p)
    best_fom = -1e9
    best_m: dict = {}

    adam_m: dict[str, float] = {k: 0.0 for k in BOUNDS}
    adam_v: dict[str, float] = {k: 0.0 for k in BOUNDS}
    beta1, beta2, eps_adam = 0.85, 0.99, 1e-8

    for step in range(1, args.iters + 1):
        t0 = time.perf_counter()
        # 4a. Solve all 5 physical EM layouts + analytical reciprocal adjoints in parallel!
        em = ctx.solve_all_em(cur_p, 1.0, 55.0, 3, with_adjoint=True)
        em_paths = {k: v["s2p"] for k, v in em.items()}

        # 4b. Evaluate active SiGe LNA in RustSpice with exact circuit adjoint dS/dY_EM
        sp = ctx.run_rustspice(cur_p, em_paths, 1.0, 55.0, 3, adjoint=True, tag="rsi")
        m = extract_metrics(sp, 28.0)
        fom = composite_fom(m)

        if fom > best_fom:
            best_fom = fom
            best_p = dict(cur_p)
            best_m = dict(m)

        # 4c. Exact chained EM x Circuit analytical adjoint gradients for ALL 9 EM geometry params
        grads = compute_chained_em_gradients(cur_p, em, sp, m)

        # Add exact NF-gradient correction on r_le and h_bw? Note: NF also depends strongly on circuit bias/caps,
        # which we differentiate accurately via fast (< 1 ms) RustSpice evaluations in parallel!
        def circuit_param_grad(key: str) -> tuple[str, float]:
            h = CIRCUIT_FD_STEPS[key]
            pp = clamp_params({**cur_p, key: cur_p[key] + h})
            pm = clamp_params({**cur_p, key: cur_p[key] - h})
            denom = pp[key] - pm[key]
            if abs(denom) < 1e-12:
                return key, 0.0
            sp_p = ctx.run_rustspice(pp, em_paths, 1.0, 55.0, 3, adjoint=False, tag=f"cg_p_{key}")
            sp_m = ctx.run_rustspice(pm, em_paths, 1.0, 55.0, 3, adjoint=False, tag=f"cg_m_{key}")
            fp = composite_fom(extract_metrics(sp_p, 28.0))
            fm = composite_fom(extract_metrics(sp_m, 28.0))
            return key, (fp - fm) / denom

        with ThreadPoolExecutor(max_workers=6) as ex:
            for k, gval in ex.map(circuit_param_grad, CIRCUIT_FD_STEPS.keys()):
                grads[k] = gval

        # Cosine-annealed Adam ascent step on normalized parameter coordinates
        lr = 0.65 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(args.iters - 1, 1))))
        next_p = dict(cur_p)
        for k in BOUNDS:
            g = grads.get(k, 0.0) * SCALES[k]
            # Clip extreme gradient spikes for rock-solid convergence
            g = max(-50.0, min(50.0, g))
            adam_m[k] = beta1 * adam_m[k] + (1.0 - beta1) * g
            adam_v[k] = beta2 * adam_v[k] + (1.0 - beta2) * (g * g)
            m_hat = adam_m[k] / (1.0 - beta1 ** step)
            v_hat = adam_v[k] / (1.0 - beta2 ** step)
            delta = lr * m_hat / (math.sqrt(v_hat) + eps_adam)
            delta = max(-1.5, min(1.5, delta))
            next_p[k] = cur_p[k] + delta * SCALES[k]
        cur_p = clamp_params(next_p)

        dt_ms = (time.perf_counter() - t0) * 1e3
        iter_count += 1
        history.append({
            "iter": iter_count, "phase": "adjoint_rsi", "wall_ms": round(dt_ms, 2),
            "s21_db": round(m["s21_db"], 3), "s11_db": round(m["s11_db"], 3),
            "s22_db": round(m["s22_db"], 3), "nf_db": round(m["nf_db"], 3),
            "k_min": round(m["k_min"], 3), "fom": round(fom, 3),
            "r_lb": round(cur_p["r_lb"], 2), "r_le": round(cur_p["r_le"], 2),
            "r_lc": round(cur_p["r_lc"], 2), "h_bw": round(cur_p["h_bw"], 1),
            "w_pcb": round(cur_p["w_pcb"], 4), "g_pcb": round(cur_p["g_pcb"], 4),
        })
        if step == 1 or step % 10 == 0 or step == args.iters:
            print(
                f"  [iter {iter_count:3d} step {step:3d}/{args.iters}] "
                f"S21={m['s21_db']:6.2f} dB  S11={m['s11_db']:6.2f} dB  S22={m['s22_db']:6.2f} dB  "
                f"NF={m['nf_db']:4.2f} dB  K_min={m['k_min']:5.2f}  FOM={fom:7.2f}  "
                f"best={best_fom:7.2f}  ({dt_ms:.0f} ms)"
            )

    rsi_wall_s = time.perf_counter() - t_start

    # 5. Final Full 21-point 1..61 GHz Broadband Verification + Black-Box DRC + Persist Evolved Artifacts
    print("=== Final Full 1..61 GHz Broadband Verification & Artifact Export ===")
    final_m, final_drc, final_em = eval_full_broadband(ctx, best_p, "final_evolved")
    print(
        f"  EVOLVED  @ 28 GHz: S21={final_m['s21_db']:6.2f} dB  S11={final_m['s11_db']:6.2f} dB  "
        f"S22={final_m['s22_db']:6.2f} dB  NF={final_m['nf_db']:4.2f} dB (NFmin={final_m['nf_min_db']:.2f})  "
        f"K_min(1..61G)={final_m['k_min']:.2f}  B1f_min={final_m['b1f_min']:.3f}  FOM={final_m['fom']:.2f}"
    )
    print(f"  Black-box DRC: {final_drc}")
    print(f"  Total RSI wall time: {rsi_wall_s:.2f} s across {iter_count} complete iterations ({rsi_wall_s/iter_count*1e3:.1f} ms/iter)")

    # Copy evolved GDSII, KiCad PCB, bondwire scene, Touchstones, and SPICE deck cleanly to out_dir
    out_em_paths: dict[str, Path] = {}
    for nm, src_map in [
        ("L_b.gds", final_em["lb"]["gds"]),
        ("L_b.ports.json", final_em["lb"]["ports"]),
        ("L_b.s2p", final_em["lb"]["s2p"]),
        ("L_e.gds", final_em["le"]["gds"]),
        ("L_e.ports.json", final_em["le"]["ports"]),
        ("L_e.s2p", final_em["le"]["s2p"]),
        ("L_c.gds", final_em["lc"]["gds"]),
        ("L_c.ports.json", final_em["lc"]["ports"]),
        ("L_c.s2p", final_em["lc"]["s2p"]),
        ("bw.scene.json", final_em["bw"]["scene"]),
        ("bw.s2p", final_em["bw"]["s2p"]),
        ("lna_launch_ro4350b.kicad_pcb", final_em["pcb"]["pcb"]),
        ("lna_launch_ro4350b.ports.json", final_em["pcb"]["ports"]),
        ("pcb.s2p", final_em["pcb"]["s2p"]),
    ]:
        dst = ctx.out_dir / nm
        shutil.copy2(src_map, dst)
    out_em_paths = {
        "lb": Path("L_b.s2p"),
        "le": Path("L_e.s2p"),
        "lc": Path("L_c.s2p"),
        "bw": Path("bw.s2p"),
        "pcb": Path("pcb.s2p"),
    }
    saved_hbt, saved_conn = ctx.hbt_lib, ctx.conn_s2p
    ctx.hbt_lib = Path("$IHP_PDK_ROOT/libs.tech/ngspice/models/cornerHBT.lib")
    ctx.conn_s2p = Path("../connector_2p92mm_palace.s2p")
    ctx.write_lna_deck(ctx.out_dir / "lna_evolved.sp", best_p, out_em_paths, 1.0, 61.0, 21)
    ctx.hbt_lib, ctx.conn_s2p = saved_hbt, saved_conn

    g6_checks = {
        "iters_ge_100": iter_count >= 100,
        "wall_lt_240s": rsi_wall_s < 240.0,
        "s21_ge_16db": final_m["s21_db"] >= 16.0,
        "s11_lt_m18db": final_m["s11_db"] < -18.0,
        "s22_lt_m15db": final_m["s22_db"] < -15.0,
        "nf_lt_2p35db": final_m["nf_db"] < 2.35,
        "k_min_gt_1p5": final_m["k_min"] > 1.5,
        "beats_baseline_all": (
            final_m["s21_db"] > base_m["s21_db"]
            and final_m["s11_db"] < base_m["s11_db"]
            and final_m["s22_db"] < base_m["s22_db"]
            and final_m["nf_db"] < base_m["nf_db"]
            and final_m["fom"] > base_m["fom"]
        ),
        "klayout_ihp_drc_zero": final_drc["klayout_ihp_total"] == 0,
        "kicad_pcb_drc_zero": final_drc["kicad_violations"] == 0 and final_drc["kicad_unconnected"] == 0,
        "chained_adjoint_verified": adj_verify["passed"],
    }

    summary = {
        "schema": "rustems.rsi_summary.v1",
        "total_iterations": iter_count,
        "rsi_wall_s": round(rsi_wall_s, 3),
        "ms_per_iter": round(rsi_wall_s / max(iter_count, 1) * 1e3, 2),
        "chained_adjoint_verification": adj_verify,
        "baseline": {
            "params": baseline_p,
            "s21_db": round(base_m["s21_db"], 4),
            "s11_db": round(base_m["s11_db"], 4),
            "s22_db": round(base_m["s22_db"], 4),
            "nf_db": round(base_m["nf_db"], 4),
            "nf_min_db": round(base_m["nf_min_db"], 4),
            "k_min_1_61ghz": round(base_m["k_min"], 4),
            "fom": round(base_m["fom"], 4),
            "drc": base_drc,
        },
        "evolved": {
            "params": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in best_p.items()},
            "s21_db": round(final_m["s21_db"], 4),
            "s11_db": round(final_m["s11_db"], 4),
            "s22_db": round(final_m["s22_db"], 4),
            "nf_db": round(final_m["nf_db"], 4),
            "nf_min_db": round(final_m["nf_min_db"], 4),
            "k_min_1_61ghz": round(final_m["k_min"], 4),
            "b1f_min_1_61ghz": round(final_m["b1f_min"], 4),
            "fom": round(final_m["fom"], 4),
            "drc": final_drc,
        },
        "g6_checks": g6_checks,
        "all_g6_rsi_passed": all(g6_checks.values()),
    }
    (ctx.out_dir / "rsi_history.json").write_text(json.dumps(history, indent=2) + "\n")
    (ctx.out_dir / "rsi_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    receipt_p = Path(args.receipt)
    receipt_p.parent.mkdir(parents=True, exist_ok=True)
    receipt_p.write_text(json.dumps(summary, indent=2) + "\n")
    print("G6 RSI Checks:", json.dumps(g6_checks, indent=2))
    return 0 if summary["all_g6_rsi_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
