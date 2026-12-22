#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 RustEDA contributors
"""Same-host benchmark campaign for RustEMS v0.2.

Wall times, unknowns, invariants, accuracy, GPU speedup and determinism are
measured while the script runs. Accuracy is the difference between those solves
and stored S-parameters of AWS Palace (`run_referee.py`, Order 2), which are kept
outside git in `.work/rustems-v02-referee`; without them it is `null`. The
end-to-end design loops and their external signoff take hours, so their numbers
are copied from the receipts those flows wrote.

`sources` in the receipt says for every section whether it is `live` or `cached`,
and which file a cached value came from.

    run_m6_v02_campaign.py                          all sections, about 8 minutes
    run_m6_v02_campaign.py --sections ic,metal-lu   only these
    run_m6_v02_campaign.py --use-cache              stored numbers for the slow parts
    run_m6_v02_campaign.py --out FILE               also the way to refresh a tracked receipt
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile

import harness as h
from harness import HarnessError, Network

FIX = h.MOD / "fixtures"
LNA = h.MOD / "examples" / "ihp_28ghz_lna_rsi"
BPF = h.MOD / "examples" / "kicad_28ghz_bpf_rsi"
IHP = ["--stackup", "ihp-sg13g2"]
SECTIONS = ("ic", "distributed", "afs", "lna", "pfft", "metal-lu", "determinism")


def layout(path: Path, stackup: str) -> list[str]:
    ports = path.parent / (path.name.split(".")[0] + ".ports.json")
    return [str(path), "--stackup", stackup, "--ports", str(ports)]


def gds(name: str, folder: str = "ic") -> list[str]:
    return layout(FIX / folder / f"{name}.gds", "ihp-sg13g2")


def pcb(name: str, stackup: str = "ro4350b-2l") -> list[str]:
    return layout(FIX / "v02" / f"{name}.kicad_pcb", stackup)


LAUNCH = [*layout(LNA / "evolved" / "lna_launch_ro4350b.kicad_pcb", str(LNA / "ro4350b_4l_rf_top.json")),
          "--roi-halo-um", "1000"]

# Palace runs per metal model. The two models differ by 25 to 37 % in the Q of the same
# coil, so an error only means something together with the model it refers to. The names
# are the `--metal-mode` values of run_referee.py, checked by running both modes again;
# the coil files called `.3d.` are from when that name meant solid metal. The 3-turn coils
# have no usable `3d-si` run: theirs predates the thickness correction and is 22 % low in R.
COILS = [
    ("ihp_ind_1turn_oct", gds("ihp_ind_1turn_oct"), (1, 40, 7),
     {"3d-solid": "ihp_ind_1turn_oct.3d.palace.s2p", "3d-si": "ihp_ind_1turn_oct.3d-si.palace.s2p"}),
    ("ihp_ind_3turn_oct", gds("ihp_ind_3turn_oct"), (1, 30, 11), {"3d-solid": "ihp_ind_3turn_oct.3d.palace.s2p"}),
    ("ihp_ind_3turn_pgs", gds("ihp_ind_3turn_pgs"), (1, 30, 11), {"3d-solid": "ihp_ind_3turn_pgs.3d.palace.s2p"}),
    ("ihp_ind_2turn_sym", gds("ihp_ind_2turn_sym", "v02"), (1, 40, 9),
     {"3d-solid": "ihp_ind_2turn_sym.3d.palace.s3p", "3d-si": "ihp_ind_2turn_sym.3d-si.palace.s3p"}),
    ("ihp_xfmr_1to1_balun", gds("ihp_xfmr_1to1_balun"), (1, 60, 9),
     {"3d-solid": "ihp_xfmr_1to1_balun.3d.palace.s4p", "3d-si": "ihp_xfmr_1to1_balun.3d-si.palace.s4p"}),
]
CAPACITOR = ("ihp_rfcmim_cap", gds("ihp_rfcmim_cap"), (1, 60, 9), {"3d-si": "ihp_rfcmim_cap.3d.palace.s2p"})

# The via pair is cropped like the scene its Palace run used. The launch is that scene:
# the evolved board of the LNA example is a later layout with no broadband Palace run.
DISTRIBUTED = [
    ("microstrip_50ohm_ro4350b", [str(FIX / "analytical" / "microstrip_50ohm_ro4350b.scene.json")], (1, 40, 9)),
    ("ihp_cpw_50ohm_tm2", gds("ihp_cpw_50ohm_tm2"), (1, 110, 11)),
    ("ihp_tline_ms_50ohm", gds("ihp_tline_ms_50ohm", "v02"), (1, 110, 11)),
    ("kicad_28ghz_branchline_coupler", pcb("kicad_28ghz_branchline_coupler"), (20, 36, 9)),
    ("kicad_28ghz_coupled_bpf", pcb("kicad_28ghz_coupled_bpf"), (20, 36, 17)),
    ("lna_launch_ro4350b_rftop", "scene", (1, 40, 12)),
    ("kicad_4l_diff_via_pair", [*pcb("kicad_4l_diff_via_pair", "ro4350b-4l"), "--roi-halo-um", "1500"], (1, 40, 9)),
]

AFS = [
    ("ihp_ind_1turn_oct_201pt", gds("ihp_ind_1turn_oct"), 1.5),
    ("ihp_tline_ms_50ohm_201pt", gds("ihp_tline_ms_50ohm", "v02"), 1.5),
    ("microstrip_50ohm_ro4350b_201pt", [str(FIX / "analytical" / "microstrip_50ohm_ro4350b.scene.json")], 5.0),
    ("lna_launch_ro4350b_201pt", LAUNCH, 5.0),
]

LNA_BLOCKS = [
    ("ihp_lna_lb_oct", "L_b", layout(LNA / "evolved" / "L_b.gds", "ihp-sg13g2"), "peec", "lb"),
    ("ihp_lna_lc_oct", "L_c", layout(LNA / "evolved" / "L_c.gds", "ihp-sg13g2"), "peec", "lc"),
    ("ihp_lna_le_loop", "L_e", layout(LNA / "evolved" / "L_e.gds", "ihp-sg13g2"), "peec", "le"),
    ("jedec4_gold_bondwire", "bw", [str(LNA / "evolved" / "bw.scene.json")], "full-wave", "bw"),
    ("kicad_4l_ro4350b_launch", "pcb", LAUNCH, "full-wave", "pcb"),
]

# Published with v0.1; that version is not run here.
V01 = {
    "ihp_ind_1turn_oct_q_err_pct": 18.1,
    "ihp_ind_3turn_oct_q_err_pct": 30.8,
    "ihp_ind_3turn_oct_srf_err_pct": 20.4,
    "microstrip_ro4350b_phase_err_deg": 7.3,
    "ihp_cpw_110ghz_phase_err_deg": 23.4,
    "lna_signoff_delta_s21_db": 0.396,
    "lna_signoff_palace_s21_db": 15.31,
    "metal_gpu_max_speedup_vs_cpu": 1.89,
}


class Campaign:
    def __init__(self, args: argparse.Namespace, tmp: Path):
        self.binary = h.rustems_binary(args.bin)
        self.referee = h.Stored("v02-referee", args.referee)
        self.gates = h.Stored("v02-gates", args.gates)
        self.use_cache = args.use_cache
        self.tmp = tmp
        self.sources: dict = {}
        self.failures: list[str] = []
        self.palace_runs = (self.gates.json("phase0_referee.json") or {}).get("cases", {})

    # ---- inputs

    def cached(self, section: str, name: str, key: str) -> dict:
        """A stored section for `--use-cache`, recorded as such."""
        stored = self.gates.json(name)
        if stored is None:
            raise HarnessError(f"--use-cache: no stored {name}; gate results: {self.gates}")
        self.sources[section] = {"cached": name, "recorded_at": stored.get("timestamp_utc")}
        return stored[key]

    def palace(self, name: str) -> Network | None:
        path = self.referee.file(name)
        return Network(path) if path else None

    def referee_scene(self, name: str) -> list[str] | None:
        """The stored layout of a Palace run."""
        scene = self.referee.scene(name, self.tmp)
        return [str(scene)] if scene else None

    # ---- solves

    def command(self, args: list[str], tier: str, sweep: tuple, out: Path, *extra: str) -> list[str]:
        f0, f1, points = sweep
        return [str(self.binary), "solve", *args, "--tier", tier, "--f-start-ghz", str(f0), "--f-stop-ghz", str(f1),
                "--points", str(points), "--out", str(out), "--format", "json", *extra]

    def facts(self, name: str, env: dict) -> dict:
        payload, device = env["payload"], env["device"]
        if not payload["invariants"]["passed"]:
            self.failures.append(f"{name}: physical invariants failed")
        return {
            "num_branches": payload["num_branches"],
            "gpu_used": device["gpu_used"],
            "gpu_attribution": device["gpu_kernel_attribution"],
            "invariants_passed": payload["invariants"]["passed"],
            "max_singular_value": round(payload["invariants"]["max_singular_value"], 6),
        }

    def solve(self, name: str, args: list[str], tier: str, sweep: tuple, reps: int, *extra: str) -> tuple[dict, Network]:
        """Timed solve: the receipt row and the S-parameters of its last run."""
        out = self.tmp / f"{name}.snp"
        wall_ms, env = h.timed(self.command(args, tier, sweep, out, *extra), reps)
        row = {"f_range_ghz": list(sweep[:2]), "points": sweep[2], "rustems_wall_ms": wall_ms, **self.facts(name, env)}
        stored = self.palace_runs.get(name, {})
        if stored.get("total_wall_s"):
            row["palace_order2_wall_s"] = round(stored["total_wall_s"], 2)
            row["palace_mpi_ranks"] = stored["np"]
            row["speedup_vs_palace_order2"] = round(stored["total_wall_s"] * 1000.0 / wall_ms, 1)
        return row, Network(out, env["payload"]["num_ports"])

    def on_grid_of(self, reference: Network, swept: Network, name: str, args: list[str], tier: str) -> Network:
        """The sweep itself if it has the reference's frequencies, otherwise a solve at those."""
        if len(h.shared_points(swept, reference)) == len(reference.freqs):
            return swept
        out = self.tmp / f"{name}.grid.snp"
        h.run(self.command(args, tier, (reference.freqs[0], reference.freqs[-1], len(reference.freqs)), out))
        net = Network(out, reference.ports)
        if len(h.shared_points(net, reference)) != len(reference.freqs):
            raise HarnessError(f"{reference.path}: its frequencies are not evenly spaced")
        return net

    def deviation(self, net: Network, reference: Network) -> dict:
        return {
            "reference": reference.path.name,
            "f_range_ghz": [reference.freqs[0], reference.freqs[-1]],
            "points": len(reference.freqs),
            "max_ds_le_60ghz": round(h.max_ds(net, reference, 60.0), 5),
            "max_ds": round(h.max_ds(net, reference), 5),
        }

    # ---- sections

    def ic(self) -> dict:
        rows = {}
        for name, args, sweep, files in [*COILS, CAPACITOR]:
            row, swept = self.solve(name, args, "peec", sweep, 3)
            row["vs_palace"] = {}
            for model, file in files.items():
                reference = self.palace(file)
                if reference is None:
                    row["vs_palace"][model] = None
                    continue
                net = self.on_grid_of(reference, swept, name, args, "peec")
                cell = self.deviation(net, reference)
                if name != CAPACITOR[0]:
                    ours, theirs = h.coil_metrics(net), h.coil_metrics(reference)
                    for key, value in ours.items():
                        cell.update({key: value, f"{key}_palace": theirs[key],
                                     f"d_{key.rsplit('_', 1)[0]}_pct": h.percent(value, theirs[key])})
                row["vs_palace"][model] = cell
            rows[name] = row
            cells = [f"{m}: dS {c['max_ds_le_60ghz']:.4f}" + (f" dQ {c['d_q_pct']:+.1f}%" if "d_q_pct" in c else "")
                     for m, c in row["vs_palace"].items() if c]
            print(f"  [IC  ] {name:22s} {row['rustems_wall_ms']:8.1f} ms Nb={row['num_branches']:5d} | {', '.join(cells) or 'no referee files'}")
        return rows

    def distributed(self) -> dict:
        rows = {}
        for name, args, sweep in DISTRIBUTED:
            if args == "scene":
                args = self.referee_scene(name)
                if args is None:
                    rows[name] = None
                    continue
            suffix = 4 if name in ("kicad_28ghz_branchline_coupler", "kicad_4l_diff_via_pair") else 2
            slow = name == "kicad_4l_diff_via_pair"
            if slow and self.use_cache:
                stored = self.cached("distributed_rwg_mpie.kicad_4l_diff_via_pair", "phase2.json", "fixtures_vs_3d_palace_order2")[name]
                rows[name] = {"source": "cached", **stored}
                continue
            row, net = self.solve(name, args, "full-wave", sweep, 1 if slow else 2)
            row["vs_palace"] = {"3d-si": None}
            reference = self.palace(f"{name}.v2conv.3d.palace.s{suffix}p")
            if reference is not None:
                net = self.on_grid_of(reference, net, name, args, "full-wave")
                cell = self.deviation(net, reference)
                if name == "kicad_4l_diff_via_pair":
                    cell.update(via_pair_metrics(net, reference))
                else:
                    cell["max_phase_le_60ghz_deg"] = round(h.max_phase_deg(net, reference, 60.0), 3)
                    cell["max_phase_deg"] = round(h.max_phase_deg(net, reference), 3)
                if name in ("microstrip_50ohm_ro4350b", "ihp_cpw_50ohm_tm2", "ihp_tline_ms_50ohm"):
                    cell["max_z0_err_le_30ghz_pct"] = round(h.max_line_z0_error_pct(net, reference, 30.0), 3)
                    cell["max_z0_err_pct"] = round(h.max_line_z0_error_pct(net, reference), 3)
                elif name == "kicad_28ghz_branchline_coupler":
                    cell.update(coupler_metrics(net, reference, 28.0))
                elif name == "kicad_28ghz_coupled_bpf":
                    cell.update(filter_metrics(net, reference))
                row["vs_palace"]["3d-si"] = cell
            rows[name] = row
            cell = row["vs_palace"]["3d-si"]
            print(f"  [RWG ] {name:30s} {row['rustems_wall_ms']:9.1f} ms Nb={row['num_branches']:5d} | "
                  + (f"dS {cell['max_ds_le_60ghz']:.4f}" if cell else "no referee file"))
        return rows

    def afs(self) -> dict:
        rows = {}
        for name, args, budget_s in AFS:
            out = self.tmp / f"{name}.s2p"
            wall_ms, env = h.timed(self.command(args, "full-wave", (1, 40, 201), out, "--afs"), 2)
            wall_s = round(wall_ms / 1000.0, 3)
            rows[name] = {
                "points": 201,
                "actual_freq_solves": env["payload"]["actual_freq_solves"],
                "rustems_wall_s": wall_s,
                "budget_s": budget_s,
                "under_budget": wall_s <= budget_s,
                **self.facts(name, env),
            }
            print(f"  [AFS ] {name:32s} {wall_s:6.3f} s, {rows[name]['actual_freq_solves']}/201 solves, budget {budget_s} s")
        return rows

    def lna(self) -> dict:
        blocks = h.load_json(LNA / "evolved" / "signoff_receipt.json")["palace_blocks"]
        rows = {}
        for name, stem, args, tier, key in LNA_BLOCKS:
            row, net = self.solve(name, args, tier, (1, 55, 3), 3)
            run = blocks[key]
            moved = round(h.max_ds(net, Network(LNA / "evolved" / f"{stem}.s2p")), 6)
            rows[name] = {
                "tier": tier,
                **row,
                "signoff": {
                    "source": "cached",
                    "palace_metal_mode": run.get("metal_mode"),
                    "palace_order2_wall_s": round(run["total_wall_s"], 2),
                    "palace_mpi_ranks": run.get("np"),
                    "speedup_vs_palace_order2": round(run["total_wall_s"] * 1000.0 / row["rustems_wall_ms"], 1),
                    "ds11_28ghz": run["ds11_28ghz"],
                    "ds21_28ghz": run["ds21_28ghz"],
                    # How far today's solver is from the solution those two were taken from.
                    "max_ds_now_vs_signoff_solution": moved,
                },
            }
            print(f"  [LNA ] {name:24s} {row['rustems_wall_ms']:8.1f} ms Nb={row['num_branches']:5d} | moved {moved} since signoff")
        return rows

    def pfft(self) -> dict:
        bus = pcb("kicad_4l_quad_serdes_bus", "ro4350b-4l")
        one_s, one_rss, one = h.once_with_rss(self.command(bus, "full-wave", (5, 5, 1), self.tmp / "bus1.snp"))
        afs_s, afs_rss, afs = h.once_with_rss(self.command(bus, "full-wave", (1, 10, 51), self.tmp / "bus51.snp", "--afs"))
        one_facts, afs_facts = self.facts("SerDes bus, 5 GHz", one), self.facts("SerDes bus, 51 points", afs)
        section = {
            "kicad_4l_quad_serdes_bus": {
                "num_ports": one["payload"]["num_ports"],
                "num_branches_5ghz": one_facts["num_branches"],
                "num_branches_10ghz_afs": afs_facts["num_branches"],
                "iterative_pfft_used": one["payload"]["iterative_pfft_used"],
                "single_freq_5ghz_wall_s": one_s,
                "single_freq_rss_mib": one_rss,
                "afs_51pt_1_10ghz_wall_s": afs_s,
                "afs_51pt_actual_solves": afs["payload"]["actual_freq_solves"],
                "afs_51pt_rss_mib": afs_rss,
                "invariants_passed": one_facts["invariants_passed"] and afs_facts["invariants_passed"],
                "gpu_used": one_facts["gpu_used"] or afs_facts["gpu_used"],
                "gpu_attribution": one_facts["gpu_attribution"],
            }
        }
        print(f"  [pFFT] 16-port bus: {one_s:.2f} s at 5 GHz, {afs_s:.2f} s for 51 points")
        if self.use_cache:
            for key in ("dense_vs_pfft_3k", "ihp_ind_3turn_array"):
                section[key] = {"source": "cached", **self.cached(f"large_scale_stratified_pfft.{key}", "phase3.json", key)}
            return section
        section["two_lane_bus_vs_palace"] = self.two_lanes()
        section["ihp_ind_3turn_array"] = self.coil_array()
        section["dense_vs_pfft_3k"] = self.dense_parity()
        return section

    def two_lanes(self) -> dict | None:
        """Two lanes of the bus against a Palace run that drove the first lane, ports 1 to 4."""
        args, reference = self.referee_scene("quad_serdes_2lane"), self.palace("quad_serdes_2lane.edge.sheet.palace.s8p")
        if args is None or reference is None:
            return None
        out = self.tmp / "two_lanes.s8p"
        env = h.json_of(h.run(self.command(args, "full-wave", (reference.freqs[0], reference.freqs[-1], len(reference.freqs)), out)))
        net = Network(out)
        row = {
            "reference": reference.path.name,
            "palace_metal_mode": "sheet",
            "freqs_ghz": reference.freqs,
            "driven_ports": [c + 1 for c in h.driven_ports(reference)],
            **self.facts("two bus lanes", env),
            "max_ds_same_lane": round(h.max_ds(net, reference, into=[0, 1, 2, 3]), 5),
            "max_ds_adjacent_lane": round(h.max_ds(net, reference, into=[4, 5, 6, 7]), 5),
        }
        print(f"  [pFFT] two lanes vs Palace: same lane dS {row['max_ds_same_lane']:.4f}, adjacent lane dS {row['max_ds_adjacent_lane']:.4f}")
        return row

    def coil_array(self) -> dict:
        out = self.tmp / "array.s6p"
        wall_s, rss, env = h.once_with_rss(self.command(gds("ihp_ind_3turn_array", "v02"), "peec", (1, 30, 5), out))
        row = {"num_ports": env["payload"]["num_ports"], "points": 5, "wall_s": wall_s, "peak_rss_mib": rss,
               **self.facts("ihp_ind_3turn_array", env), "crosstalk_2x_vs_palace": None}
        reference = self.palace("ihp_ind_2x_crosstalk.3d.palace.s4p")
        if reference is not None:
            pair = self.tmp / "pair.s4p"
            sweep = (reference.freqs[0], reference.freqs[-1], len(reference.freqs))
            h.run(self.command(gds("ihp_ind_2x_crosstalk", "v02"), "peec", sweep, pair))
            net = Network(pair)
            worst = {
                f"s{q + 1}1_max_err_db": round(max(
                    abs(20.0 * math.log10(abs(net.s[i][q][0]) / abs(reference.s[j][q][0])))
                    for i, j in h.shared_points(net, reference)), 3)
                for q in (2, 3)
            }
            row["crosstalk_2x_vs_palace"] = {"reference": reference.path.name, "points": len(reference.freqs), **worst}
        print(f"  [PEEC] 3-coil array: {wall_s:.2f} s, {rss} MiB")
        return row

    def dense_parity(self) -> dict:
        text = self.cargo_test("rwg_pfft_3000_unknowns_matches_dense_lu_below_1e4")
        m = re.search(r"nb=(\d+), f=20GHz\): max\|dS\|=(\S+) passive=(\w+) sv=([\d.]+)", text)
        if not m:
            raise HarnessError("the dense-parity test printed no result line")
        max_ds = float(m.group(2))
        print(f"  [pFFT] dense LU parity at 20 GHz, Nb={m.group(1)}: {max_ds:.2e}")
        return {"nb": int(m.group(1)), "freq_ghz": 20.0, "max_ds": max_ds, "max_sv": float(m.group(4)), "below_1e4": max_ds < 1e-4}

    def cargo_test(self, name: str) -> str:
        target = self.binary.parents[1] if self.binary.parent.name == "release" else h.WORK / "target" / "RustEMS"
        res = h.run(
            ["cargo", "test", "--release", "--offline", "-p", "rustems-solver", "--lib", "--", name, "--include-ignored", "--nocapture"],
            cwd=h.MOD, env={**os.environ, "CARGO_TARGET_DIR": str(target)},
        )
        return res.stdout + res.stderr

    def metal_lu(self) -> dict:
        """Batched complex LU, GPU against CPU, medians of three runs of the solver's own benchmark."""
        if self.use_cache:
            return {"source": "cached", **self.cached("apple_m6_metal_batched_lu", "phase3.json", "apple_m6_metal_batched_lu")}
        line = re.compile(r"METAL_BATCH_BENCH n=(\d+) batch=(\d+) cpu_ms=([\d.]+) gpu_ms=([\d.]+) speedup=[\d.]+x "
                          r"max_rel_err=(\S+) max_res=(\S+) gpu_used=(\w+)")
        runs = [line.findall(self.cargo_test("benchmark_metal_batched_lu_vs_12t_cpu")) for _ in range(3)]
        if not all(runs):
            raise HarnessError("the Metal LU benchmark printed no result lines")
        rows = []
        for same in zip(*runs):
            cpu, gpu = (round(statistics.median(float(r[k]) for r in same), 2) for k in (2, 3))
            batch = int(same[0][1])
            rows.append({
                "n": int(same[0][0]), "batch": batch,
                "cpu_ms": cpu, "gpu_ms": gpu, "speedup": round(cpu / gpu, 2),
                # The CPU solver runs each matrix of the batch on one thread.
                "cpu_threads": min(batch, os.cpu_count() or batch),
                "max_rel_err": max(float(r[4]) for r in same),
                "max_res": max(float(r[5]) for r in same),
                "gpu_used": all(r[6] == "true" for r in same),
            })
            print(f"  [GPU ] LU n={rows[-1]['n']} x{batch}: {cpu} ms CPU, {gpu} ms GPU, {rows[-1]['speedup']}x")
        gpu_used = all(r["gpu_used"] for r in rows)
        best, error = max(r["speedup"] for r in rows), max(r["max_rel_err"] for r in rows)
        return {
            "source": "live",
            "cases": rows,
            "max_speedup_vs_cpu": best,
            "max_rel_err": error,
            "gpu_used": gpu_used,
            "gpu_attribution": "Apple Metal GPU batched complex LU + f64 iterative refinement" if gpu_used else "0% GPU",
            "meets_v2_g3_gate": gpu_used and best >= 2.5 and error <= 1e-11,
        }

    def determinism(self) -> dict:
        rows = {}
        for name, args, tier, sweep, extra in [
            ("peec_ihp_ind_1turn_oct_30pt", gds("ihp_ind_1turn_oct"), "peec", (1, 30, 30), []),
            ("rwg_dense_kicad_28ghz_coupled_bpf", pcb("kicad_28ghz_coupled_bpf"), "full-wave", (24, 32, 3), []),
            ("rwg_pfft_gcpw_50ohm_ro4350b", [str(FIX / "analytical" / "gcpw_50ohm_ro4350b.scene.json")], "full-wave",
             (10, 28, 2), ["--linear-mode", "iterative-fast"]),
        ]:
            hashes, wall_ms = {}, {}
            for label, threads, device in [("1T_auto", 1, "auto"), ("4T_auto", 4, "auto"), ("12T_auto", 12, "auto"), ("12T_cpu", 12, "cpu")]:
                out = self.tmp / f"{name}.{label}.s2p"
                cmd = self.command(args, tier, sweep, out, *extra, "--threads", str(threads), "--device", device)
                wall_ms[label], _ = h.timed(cmd, 1)
                hashes[label] = h.sha256_file(out)
            exact = len(set(hashes.values())) == 1
            if not exact:
                self.failures.append(f"{name}: results depend on the thread count or device: {hashes}")
            rows[name] = {"bit_exact_1t_4t_12t_cpu": exact, "sha256": hashes["12T_auto"], "wall_ms": wall_ms}
            print(f"  [DET ] {name:34s} bit_exact={exact} {hashes['12T_auto'][:16]}")
        return rows

    # ---- copied from other flows

    def vf_and_calibration(self) -> dict | None:
        stored = self.gates.json("phase4.json")
        if stored is None:
            self.sources["phase4_vf_and_sim2real"] = None
            return None
        self.sources["phase4_vf_and_sim2real"] = {"cached": "phase4.json", "recorded_at": stored.get("timestamp_utc")}
        fits = stored["hamiltonian_vf_and_100ns_tran"]["cases"].values()
        cal = stored["sim2real_ihp_vna_calibration"]
        rms = [v["rms_error_db"] for v in fits]
        return {
            "hamiltonian_vf_cases_total": len(rms),
            "hamiltonian_vf_all_passive": all(v["hamiltonian_passive"] and v["imag_eig_count"] == 0 for v in fits),
            "hamiltonian_vf_all_100ns_tran_stable": all(v["tran_100ns"]["stable_100ns"] for v in fits),
            "hamiltonian_vf_rms_db_range": [round(min(rms), 2), round(max(rms), 2)],
            "sparse_grid_guard_verified": stored["hamiltonian_vf_and_100ns_tran"]["sparse_grid_guard"]["ems_vf_sparse_grid_emitted"],
            "sim2real_ihp_vna_calibration": {
                "wall_s": cal["wall_s"],
                "iterations": cal["iterations"],
                "train_frequencies": cal["train_frequencies"],
                "holdout_frequencies": cal["holdout_frequencies"],
                "holdout_rms_before": round(cal["holdout_rms_before"], 5),
                "holdout_rms_after": round(cal["holdout_rms_after"], 5),
                "holdout_rms_reduction_pct": round(cal["holdout_rms_reduction_pct"], 2),
                "all_passed": cal["all_passed"] and stored["all_phase4_passed"],
            },
        }

    def lna_signoff(self) -> dict:
        path = LNA / "evolved" / "signoff_receipt.json"
        d = h.load_json(path)
        self.sources["ihp_28ghz_lna_rsi_signoff"] = {"cached": str(path.relative_to(h.MOD))}
        rsi, cmp = d["rsi"], d["lna_28ghz_comparison"]
        return {
            "total_iterations": rsi["total_iterations"],
            "rsi_wall_s": rsi["rsi_wall_s"],
            "ms_per_iter": rsi["ms_per_iter"],
            "chained_adjoint_max_rel_err": rsi["chained_adjoint_verification"]["max_rel_err"],
            "r_damp_evolved_ohm": rsi["evolved"]["params"]["r_damp"],
            "baseline": {k: rsi["baseline"][k] for k in ("s21_db", "s11_db", "s22_db", "nf_db", "k_min_1_61ghz")},
            "evolved_rustems_rustspice": cmp["rustems_plus_rustspice"],
            "signoff_palace_3d_solid_rustspice": cmp["palace_plus_rustspice"],
            "signoff_palace_3d_solid_ngspice47": cmp["palace_plus_ngspice47"],
            **{k: v for k, v in cmp.items() if k.startswith("abs_delta_")},
            "external_drc": d["external_drc"],
            "vf_hamiltonian_passive": d["signoff_checks"]["vf_hamiltonian_passive"],
            "all_phase5_passed": d["all_phase5_passed"],
        }

    def bpf_signoff(self) -> dict:
        path = BPF / "evolved" / "bpf_signoff_receipt.json"
        d = h.load_json(path)
        self.sources["kicad_28ghz_bpf_rsi_signoff"] = {"cached": str(path.relative_to(h.MOD))}
        rsi, fit = d["rsi"], d["vector_fit"]
        return {
            "total_iterations": rsi["total_iterations"],
            "rsi_wall_s": rsi["rsi_wall_s"],
            "ms_per_iter": rsi["ms_per_iter"],
            "baseline_metrics": rsi["baseline"]["metrics"],
            "rustems_evolved_metrics": d["rustems_evolved_metrics"],
            "palace_3d_order2_metrics": d["palace_3d_order2_metrics"],
            "palace_3d_order2_wall_s": d["palace_meta"]["total_wall_s"],
            "abs_delta_f0_ghz": d["abs_delta_f0_ghz"],
            "abs_delta_s21_28ghz_db": d["abs_delta_s21_28ghz_db"],
            "external_drc": d["external_drc"],
            "vector_fit": {"rms_error_db": round(fit["rms_error_db"], 2),
                           **{k: fit[k] for k in ("poles", "hamiltonian_passive", "imag_eig_count")}},
            "rustspice_verify": d["rustspice_verify"],
            "all_passed": d["all_passed"],
        }


# ------------------------------------------------------- figures of merit


def db(x: complex) -> float:
    return 20.0 * math.log10(abs(x))


def coupler_metrics(a: Network, b: Network, f_ghz: float) -> dict:
    """Balance of the through and coupled outputs, ports 2 and 3."""
    i, j = next(p for p in h.shared_points(a, b) if abs(a.freqs[p[0]] - f_ghz) < 1e-6)
    ratio = [net.s[k][1][0] / net.s[k][2][0] for net, k in ((a, i), (b, j))]
    phase = math.degrees(math.atan2((ratio[0] / ratio[1]).imag, (ratio[0] / ratio[1]).real))
    return {"amp_balance_err_28ghz_db": round(abs(db(ratio[0]) - db(ratio[1])), 3), "phase_diff_err_28ghz_deg": round(abs(phase), 3)}


def filter_metrics(a: Network, b: Network) -> dict:
    """Frequency and loss of the best transmission; the sweep step limits how finely `f0` is known."""
    peak = [max(zip(net.freqs, net.s), key=lambda p: abs(p[1][1][0])) for net in (a, b)]
    return {
        "f0_ghz": peak[0][0], "f0_ghz_palace": peak[1][0], "f0_step_ghz": round(a.freqs[1] - a.freqs[0], 6),
        "il_err_db": round(abs(db(peak[0][1][1][0]) - db(peak[1][1][1][0])), 3),
    }


def via_pair_metrics(a: Network, b: Network) -> dict:
    """Differential through response from ports 1 and 2 to ports 3 and 4."""

    def sdd21(s: list) -> complex:
        return 0.5 * (s[2][0] - s[2][1] - s[3][0] + s[3][1])

    def skew_ps(net: Network, k: int) -> float:
        r = net.s[k][2][0] / net.s[k][3][1]
        return abs(math.atan2(r.imag, r.real)) / (2.0 * math.pi * net.freqs[k]) * 1e3

    def worst(limit: float) -> float:
        return round(max(abs(sdd21(a.s[i]) - sdd21(b.s[j])) for i, j in h.shared_points(a, b, limit)), 5)

    low = h.shared_points(a, b, 20.5)
    return {
        "max_dsdd21_le_20p5ghz": worst(20.5),
        "max_dsdd21": worst(math.inf),
        "skew_le_20p5ghz_ps": round(max(skew_ps(a, i) for i, _ in low), 4),
        "skew_le_20p5ghz_ps_palace": round(max(skew_ps(b, j) for _, j in low), 4),
    }


def highlights(receipt: dict) -> dict:
    """v0.1 figures next to this run's; `null` where the section or the referee is missing."""

    def get(*path):
        value = receipt
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        return value

    ic, rwg = "ic_passives_3d_peec", "distributed_rwg_mpie"
    now = {
        "ihp_ind_1turn_oct_q_err_pct": {m: get(ic, "ihp_ind_1turn_oct", "vs_palace", m, "d_q_pct") for m in ("3d-solid", "3d-si")},
        "ihp_ind_3turn_oct_q_err_pct": {"3d-solid": get(ic, "ihp_ind_3turn_oct", "vs_palace", "3d-solid", "d_q_pct")},
        "ihp_ind_3turn_oct_srf_err_pct": {"3d-solid": get(ic, "ihp_ind_3turn_oct", "vs_palace", "3d-solid", "d_srf_pct")},
        "microstrip_ro4350b_phase_err_deg": get(rwg, "microstrip_50ohm_ro4350b", "vs_palace", "3d-si", "max_phase_deg"),
        "ihp_cpw_110ghz_phase_err_deg": get(rwg, "ihp_cpw_50ohm_tm2", "vs_palace", "3d-si", "max_phase_deg"),
        "lna_signoff_delta_s21_db": get("ihp_28ghz_lna_rsi_signoff", "abs_delta_s21_ems_vs_palace_ngspice_db"),
        "lna_signoff_palace_s21_db": get("ihp_28ghz_lna_rsi_signoff", "signoff_palace_3d_solid_ngspice47", "s21_db"),
        "metal_gpu_max_speedup_vs_cpu": get("apple_m6_metal_batched_lu", "max_speedup_vs_cpu"),
    }
    return {key: {"v01_published": old, "v02": now[key]} for key, old in V01.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", help="release `rustems` binary (default: $RUSTEMS_BIN, then the usual build directories)")
    ap.add_argument("--referee", help="directory of the stored Palace runs")
    ap.add_argument("--gates", help="directory of the stored phase results")
    ap.add_argument("--sections", default=",".join(SECTIONS), help="comma-separated subset of: " + ", ".join(SECTIONS))
    ap.add_argument("--use-cache", action="store_true", help="take the slow parts from the stored phase results, marked as cached")
    ap.add_argument("--out", type=Path, action="append", help="receipt to write; repeatable (default: a dated file in .work/bench-runs)")
    args = ap.parse_args(argv)
    sections = [s.strip() for s in args.sections.split(",") if s.strip()]
    unknown = sorted(set(sections) - set(SECTIONS))
    if unknown or not sections:
        ap.error(f"unknown section {', '.join(unknown) or '(none)'}; choose from {', '.join(SECTIONS)}")
    outputs = args.out or [h.WORK / "bench-runs" / f"rustems-v02-{h.today()}.json"]

    with tempfile.TemporaryDirectory(prefix="rustems-v02-") as tmp:
        run = Campaign(args, Path(tmp))
        host = h.host()
        print(f"RustEMS v0.2 campaign: {run.binary} on {host['cpu']}, load {host['load_average_1min']}")
        print(f"referee data: {run.referee}")
        receipt: dict = {
            "schema": "rustems.apple-m6-v02-benchmark.v1",
            "version": "0.2.0",
            "date": h.today(),
            "host": host,
            "binary": h.binary_facts(run.binary),
            "method": {
                "wall_time": "process wall time, median after one warm-up; 3 runs (ic, lna), 2 (distributed, afs), 1 (via pair, pfft, determinism)",
                "threads": "all logical cores for RustEMS; Palace used `palace_mpi_ranks` MPI ranks",
                "palace": "stored AWS Palace v0.20.0 Order-2 runs. `3d-solid` meshes the metal volume, `3d-si` puts a surface impedance on hollow metal",
                "palace_wall_times": "from earlier runs of the same scenes, not always the run used for the accuracy",
            },
        }
        for section, key, measure in (
            ("ic", "ic_passives_3d_peec", run.ic),
            ("distributed", "distributed_rwg_mpie", run.distributed),
            ("afs", "afs_201pt_aaa", run.afs),
            ("lna", "lna_5blocks_vs_palace_o2", run.lna),
            ("pfft", "large_scale_stratified_pfft", run.pfft),
            ("metal-lu", "apple_m6_metal_batched_lu", run.metal_lu),
            ("determinism", "determinism_1t_4t_12t_cpu", run.determinism),
        ):
            if section in sections:
                receipt[key] = measure()
                run.sources.setdefault(key, "live")
        receipt["phase4_vf_and_sim2real"] = run.vf_and_calibration()
        receipt["ihp_28ghz_lna_rsi_signoff"] = run.lna_signoff()
        receipt["kicad_28ghz_bpf_rsi_signoff"] = run.bpf_signoff()
        receipt["v01_vs_v02_highlights"] = highlights(receipt)
        receipt["sections_not_run"] = [s for s in SECTIONS if s not in sections]
        receipt["sources"] = run.sources
        receipt["failures"] = run.failures
        h.write_receipt(receipt, outputs)
        for failure in run.failures:
            print(f"FAILED: {failure}", file=sys.stderr)
        return 1 if run.failures else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except HarnessError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
