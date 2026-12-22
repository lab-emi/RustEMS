#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 RustEDA contributors
"""The v0.1 benchmark case list, run with whatever `rustems` release build is found.

The tracked v0.1 receipt (`apple_m6_results.json`) belongs to the v0.1 solver and the
layouts of that time. This script measures the same cases with the current build, so its
result says how that build does on them; to repeat v0.1 itself, check out its commit and
pass that binary with --bin. `binary` in the receipt names the build that was measured.

Accuracy is measured against stored AWS Palace S-parameters in `.work/rustems-referee`
at the frequencies of those files, and is `null` without them. Values from the stored
gate results and from the LNA signoff are listed under `sources` as cached.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

import harness as h
from harness import HarnessError, Network

FIX = h.MOD / "fixtures"
LNA = h.MOD / "examples" / "ihp_28ghz_lna_rsi"
GCPW = [str(FIX / "analytical" / "gcpw_50ohm_ro4350b.scene.json")]


def gds(path: Path) -> list[str]:
    return [str(path), "--stackup", "ihp-sg13g2", "--ports", str(path.with_suffix(".ports.json"))]


PASSIVES = [
    ("ihp_ind_1turn_oct", "peec", (1, 40, 7), "s2p"),
    ("ihp_ind_3turn_oct", "peec", (1, 30, 11), "s2p"),
    ("ihp_xfmr_1to1_balun", "peec", (1, 60, 9), "s4p"),
    ("ihp_rfcmim_cap", "peec", (1, 60, 9), "s2p"),
    ("ihp_cpw_50ohm_tm2", "full-wave", (1, 110, 11), "s2p"),
]
BOARD = LNA / "evolved" / "lna_launch_ro4350b.kicad_pcb"
BLOCKS = [
    ("ihp_lna_lb_oct", "lb", gds(LNA / "evolved" / "L_b.gds")),
    ("ihp_lna_lc_oct", "lc", gds(LNA / "evolved" / "L_c.gds")),
    ("ihp_lna_le_loop", "le", gds(LNA / "evolved" / "L_e.gds")),
    ("jedec4_gold_bondwire", "bw", [str(LNA / "evolved" / "bw.scene.json")]),
    ("kicad_4l_ro4350b_launch", "pcb", [
        str(BOARD), "--stackup", str(LNA / "ro4350b_4l_rf_top.json"),
        "--ports", str(BOARD.with_suffix(".ports.json")), "--roi-halo-um", "1000"]),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", help="release `rustems` binary (default: $RUSTEMS_BIN, then the usual build directories)")
    ap.add_argument("--referee", help="directory of the stored Palace runs")
    ap.add_argument("--gates", help="directory of the stored gate results")
    ap.add_argument("--out", type=Path, action="append", help="receipt to write; repeatable (default: a dated file in .work/bench-runs)")
    args = ap.parse_args(argv)

    binary = h.rustems_binary(args.bin)
    referee, gates = h.Stored("referee", args.referee), h.Stored("gates", args.gates)
    palace_runs = (gates.json("phase0_referee.json") or {}).get("cases", {})
    adjoint = gates.json("phase4.json")
    signoff = h.load_json(LNA / "evolved" / "signoff_receipt.json")
    host, failures = h.host(), []
    print(f"v0.1 case list: {binary} on {host['cpu']}, load {host['load_average_1min']}")
    print(f"referee data: {referee}")

    with tempfile.TemporaryDirectory(prefix="rustems-v01-") as tmp:

        def command(layout: list[str], tier: str, sweep: tuple, out: str, *extra: str) -> list[str]:
            f0, f1, points = sweep
            return [str(binary), "solve", *layout, "--tier", tier, "--f-start-ghz", str(f0), "--f-stop-ghz", str(f1),
                    "--points", str(points), "--out", str(Path(tmp) / out), "--format", "json", *extra]

        def solve(name: str, layout: list[str], tier: str, sweep: tuple, *extra: str) -> tuple[dict, dict]:
            wall_ms, env = h.timed(command(layout, tier, sweep, f"{name}.snp", *extra))
            payload, device = env["payload"], env["device"]
            if not payload["invariants"]["passed"]:
                failures.append(f"{name}: physical invariants failed")
            row = {
                "tier": tier,
                "f_range_ghz": list(sweep[:2]),
                "points": sweep[2],
                "num_nodes": payload["num_nodes"],
                "num_branches": payload["num_branches"],
                "rustems_wall_ms": wall_ms,
                "gpu_used": device["gpu_used"],
                "gpu_attribution": device["gpu_kernel_attribution"],
                "invariants_passed": payload["invariants"]["passed"],
            }
            return row, payload

        def against_palace(row: dict, seconds: float | None, order: int, ranks: int | None) -> None:
            if seconds:
                row[f"palace_order{order}_wall_s"] = round(seconds, 3)
                row["palace_mpi_ranks"] = ranks
                row[f"speedup_vs_palace_order{order}"] = round(seconds * 1000.0 / row["rustems_wall_ms"], 1)

        def show(kind: str, name: str, row: dict, note: str = "") -> None:
            print(f"  [{kind}] {name:26s} {row['rustems_wall_ms']:9.1f} ms Nb={row['num_branches']:5d} GPU={row['gpu_used']} {note}")

        cases: dict[str, dict] = {}
        for name, tier, sweep, suffix in PASSIVES:
            layout = gds(FIX / "ic" / f"{name}.gds")
            row, _ = solve(name, layout, tier, sweep)
            row["max_ds_le_20ghz_vs_palace"] = None
            stored = referee.file(f"{name}.palace.{suffix}")
            if stored is not None:
                reference = Network(stored)
                grid = (reference.freqs[0], reference.freqs[-1], len(reference.freqs))
                h.run(command(layout, tier, grid, f"{name}.grid.snp"))
                ours = Network(Path(tmp) / f"{name}.grid.snp", reference.ports)
                row["max_ds_le_20ghz_vs_palace"] = round(h.max_ds(ours, reference, 20.0), 5)
                row["max_ds_vs_palace"] = round(h.max_ds(ours, reference), 5)
                row["points_compared"] = len(h.shared_points(ours, reference))
            run = palace_runs.get(name, {})
            against_palace(row, run.get("total_wall_s"), run.get("order", 1), run.get("np"))
            cases[name] = row
            show("IC ", name, row, f"dS<=20GHz {row['max_ds_le_20ghz_vs_palace']}")

        for name, key, layout in BLOCKS:
            row, _ = solve(name, layout, "full-wave", (1, 55, 3))
            run = signoff["palace_blocks"][key]
            against_palace(row, run["total_wall_s"], 2, run.get("np"))
            cases[name] = row
            show("O2 ", name, row)

        row, payload = solve("afs", [str(FIX / "analytical" / "microstrip_50ohm_ro4350b.scene.json")], "full-wave", (1, 40, 201), "--afs")
        row["actual_freq_solves"] = payload["actual_freq_solves"]
        cases["microstrip_ro4350b_afs201"] = row
        show("AFS", "microstrip_ro4350b_afs201", row, f"{payload['actual_freq_solves']}/201 solves")

        row, _ = solve("gcpw", GCPW, "full-wave", (1, 40, 9), "--device", "auto")
        run = palace_runs.get("gcpw_50ohm_ro4350b", {})
        against_palace(row, run.get("total_wall_s"), run.get("order", 2), run.get("np"))
        cases["gcpw_50ohm_ro4350b_9pt"] = row
        show("PCB", "gcpw_50ohm_ro4350b", row)

        cpu, _ = solve("gcpw_cpu", GCPW, "full-wave", (40, 40, 1), "--device", "cpu", "--linear-mode", "dense-lu")
        gpu, _ = solve("gcpw_gpu", GCPW, "full-wave", (40, 40, 1), "--device", "metal", "--linear-mode", "dense-lu", "--gpu-crossover", "768")
        difference = h.max_ds(Network(Path(tmp) / "gcpw_gpu.snp", 2), Network(Path(tmp) / "gcpw_cpu.snp", 2))
        metal = {
            "case": "gcpw_50ohm_ro4350b_single_freq_40ghz",
            "num_branches": gpu["num_branches"],
            "points": 1,
            "freq_ghz": 40.0,
            "cpu_wall_ms": cpu["rustems_wall_ms"],
            "metal_gpu_wall_ms": gpu["rustems_wall_ms"],
            "metal_vs_cpu_speedup": round(cpu["rustems_wall_ms"] / gpu["rustems_wall_ms"], 2),
            "gpu_used": gpu["gpu_used"],
            "gpu_attribution": gpu["gpu_attribution"],
            "max_abs_s_diff_gpu_vs_cpu": difference,
            "invariants_passed": gpu["invariants_passed"],
        }
        print(f"  [GPU] one dense solve: {metal['cpu_wall_ms']} ms CPU, {metal['metal_gpu_wall_ms']} ms with Metal, GPU used: {metal['gpu_used']}")

        hashes, times = {}, {}
        for label, threads, device in [("1T_auto", 1, "auto"), ("4T_auto", 4, "auto"), ("12T_auto", 12, "auto"), ("12T_cpu", 12, "cpu")]:
            cmd = command(gds(FIX / "ic" / "ihp_ind_1turn_oct.gds"), "peec", (1, 30, 30), f"{label}.s2p",
                          "--threads", str(threads), "--device", device)
            times[label], _ = h.timed(cmd, 2)
            hashes[label] = h.sha256_file(Path(tmp) / f"{label}.s2p")
        exact = len(set(hashes.values())) == 1
        if not exact:
            failures.append(f"results depend on the thread count or device: {hashes}")
        print(f"  [DET] bit_exact={exact} {times}")

    rsi, cmp = signoff["rsi"], signoff["lna_28ghz_comparison"]
    receipt = {
        "schema": "rustems.apple-m6-benchmark.v1",
        "date": h.today(),
        "host": host,
        "binary": h.binary_facts(binary),
        "cases": cases,
        "metal_gpu_dense_lu": metal,
        "determinism_30pt_ihp_ind_1turn": {"hashes": hashes, "wall_ms": times, "bit_exact_1t_4t_12t_cpu": exact},
        "adjoint_and_sim2real": adjoint and {
            "cli_5param_max_rel_err": max(e["max_s_rel_err"] for e in adjoint["cli_adjoint_verify_fd"]["fd_verification"]),
            "unit_10param_fd_under_1e_5": adjoint["unit_tests_10param_fd_under_1e_5"],
            "unit_20param_overhead_under_15pct": adjoint["unit_tests_20param_overhead_under_15pct"],
            "sim2real_4param_under_20_iters": adjoint["unit_tests_sim2real_4param_under_20_iters"],
        },
        "ihp_28ghz_lna_rsi_signoff": {
            "total_iterations": rsi["total_iterations"],
            "rsi_wall_s": rsi["rsi_wall_s"],
            "ms_per_iter": rsi["ms_per_iter"],
            "chained_adjoint_max_rel_err": rsi["chained_adjoint_verification"]["max_rel_err"],
            "baseline_28ghz": {k: rsi["baseline"][k] for k in ("s21_db", "s11_db", "s22_db", "nf_db")},
            "evolved_rustems_rustspice_28ghz": cmp["rustems_plus_rustspice"],
            "evolved_palace_rustspice_28ghz": cmp["palace_plus_rustspice"],
            "evolved_palace_ngspice47_28ghz": cmp["palace_plus_ngspice47"],
            **{k: v for k, v in cmp.items() if k.startswith("abs_delta_")},
            "klayout_ihp_drc_total": sum(signoff["external_drc"]["klayout_ihp_sg13g2"].values()),
            "kicad_pcb_drc_violations": signoff["external_drc"]["kicad_cli_violations"],
            "kicad_pcb_unconnected": signoff["external_drc"]["kicad_cli_unconnected"],
            "all_phase5_passed": signoff["all_phase5_passed"],
        },
        "sources": {
            "cases": "live; Palace wall times cached from phase0_referee.json and the LNA signoff receipt",
            "metal_gpu_dense_lu": "live",
            "determinism_30pt_ihp_ind_1turn": "live",
            "adjoint_and_sim2real": adjoint and {"cached": "phase4.json"},
            "ihp_28ghz_lna_rsi_signoff": {"cached": "examples/ihp_28ghz_lna_rsi/evolved/signoff_receipt.json"},
        },
        "failures": failures,
    }
    h.write_receipt(receipt, args.out or [h.WORK / "bench-runs" / f"rustems-v01-cases-{h.today()}.json"])
    for failure in failures:
        print(f"FAILED: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except HarnessError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
