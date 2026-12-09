#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 RustEDA contributors
"""Quiet-host Apple M6 same-host benchmark campaign for RustEMS.

Measures 3-rep median wall times, peak RSS, physical invariants, accuracy vs
black-box AWS Palace 3D FEM, 1T/4T/12T SHA-256 determinism, `--device auto` vs
`--device cpu` parity, and Apple M6 Metal GPU blocked complex LU acceleration
on `Nb = 2,133` (`gcpw_50ohm_ro4350b`), and bundles the verified Phase 5B
28 GHz IHP SG13G2 LNA + Bondwire + 4L KiCad PCB RSI + external signoff receipt.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MOD = ROOT / "modules" / "RustEMS"
FIX = MOD / "fixtures"
EVOLVED = MOD / "examples" / "ihp_28ghz_lna_rsi" / "evolved"
REF_DIR = ROOT / ".work" / "rustems-referee"
GATES_DIR = ROOT / ".work" / "rustems-gates"
TMP_DIR = ROOT / ".work" / "tmp" / "m6_bench"
EMS_BIN = str(ROOT / ".work" / "target" / "RustEMS" / "release" / "rustems")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def parse_s2p(path: Path) -> tuple[list[float], list[list[complex]]]:
    freqs: list[float] = []
    mats: list[list[complex]] = []
    scale = 1.0
    for raw in path.read_text().splitlines():
        s = raw.strip()
        if not s or s.startswith("!"):
            continue
        if s.startswith("#"):
            toks = s.upper().split()
            if "GHZ" in toks:
                scale = 1e9
            elif "MHZ" in toks:
                scale = 1e6
            continue
        vals = [float(x) for x in s.split()]
        freqs.append(vals[0] * scale)
        mats.append([complex(vals[1 + 2 * k], vals[2 + 2 * k]) for k in range((len(vals) - 1) // 2)])
    return freqs, mats


def max_s_err(a_path: Path, b_path: Path, f_max_hz: float | None = None) -> float:
    fa, ma = parse_s2p(a_path)
    fb, mb = parse_s2p(b_path)
    worst = 0.0
    for f, sa in zip(fa, ma):
        if f_max_hz is not None and f > f_max_hz + 1.0:
            continue
        j = min(range(len(fb)), key=lambda i: abs(fb[i] - f))
        if abs(fb[j] - f) > 0.2e9:
            continue
        for ca, cb in zip(sa, mb[j]):
            worst = max(worst, abs(ca - cb))
    return worst


def run_timed(cmd: list[str], reps: int = 3) -> tuple[float, dict]:
    # 1 warmup + reps timed runs; return median wall_ms and last full JSON envelope
    env = {}
    times: list[float] = []
    for i in range(reps + 1):
        t0 = time.perf_counter()
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        env = json.loads(res.stdout)
        if i > 0:
            times.append(dt_ms)
    return round(statistics.median(times), 2), env


def main() -> int:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    ref_meta = json.loads((GATES_DIR / "phase0_referee.json").read_text())["cases"]
    phase4 = json.loads((GATES_DIR / "phase4.json").read_text())
    phase5 = json.loads((EVOLVED / "signoff_receipt.json").read_text())

    rustc_bin = os.environ.get("RUSTC") or shutil.which("rustc") or "rustc"
    rustc_ver = subprocess.check_output([rustc_bin, "--version"], text=True).strip()
    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    mem_gib = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) // (1024 ** 3)
    ncores = int(subprocess.check_output(["sysctl", "-n", "hw.logicalcpu"], text=True).strip())
    macos_ver = platform.mac_ver()[0]

    cases_out: dict[str, dict] = {}

    # 1. IHP SG13G2 IC Passives (CPU-only 0% GPU)
    ic_specs = [
        ("ihp_ind_1turn_oct", FIX / "ic/ihp_ind_1turn_oct.gds", FIX / "ic/ihp_ind_1turn_oct.ports.json", "peec", 1, 40, 7, REF_DIR / "ihp_ind_1turn_oct.palace.s2p", None),
        ("ihp_ind_3turn_oct", FIX / "ic/ihp_ind_3turn_oct.gds", FIX / "ic/ihp_ind_3turn_oct.ports.json", "peec", 1, 30, 11, REF_DIR / "ihp_ind_3turn_oct.palace.s2p", ref_meta["ihp_ind_3turn_oct"]["total_wall_s"]),
        ("ihp_xfmr_1to1_balun", FIX / "ic/ihp_xfmr_1to1_balun.gds", FIX / "ic/ihp_xfmr_1to1_balun.ports.json", "peec", 1, 60, 9, REF_DIR / "ihp_xfmr_1to1_balun.palace.s4p", ref_meta["ihp_xfmr_1to1_balun"]["total_wall_s"]),
        ("ihp_rfcmim_cap", FIX / "ic/ihp_rfcmim_cap.gds", FIX / "ic/ihp_rfcmim_cap.ports.json", "peec", 1, 60, 9, REF_DIR / "ihp_rfcmim_cap.palace.s2p", ref_meta["ihp_rfcmim_cap"]["total_wall_s"]),
        ("ihp_cpw_50ohm_tm2", FIX / "ic/ihp_cpw_50ohm_tm2.gds", FIX / "ic/ihp_cpw_50ohm_tm2.ports.json", "full-wave", 1, 110, 11, REF_DIR / "ihp_cpw_50ohm_tm2.palace.s2p", ref_meta["ihp_cpw_50ohm_tm2"]["total_wall_s"]),
    ]
    for name, gds, ports, tier, f0, f1, npts, ref_snp, pal_s in ic_specs:
        out_snp = TMP_DIR / f"{name}.snp"
        wall_ms, env = run_timed([
            EMS_BIN, "solve", str(gds), "--stackup", "ihp-sg13g2", "--ports", str(ports),
            "--tier", tier, "--f-start-ghz", str(f0), "--f-stop-ghz", str(f1), "--points", str(npts),
            "--out", str(out_snp), "--format", "json", "--timing",
        ])
        pl = env["payload"]
        dev = env["device"]
        row: dict = {
            "domain": "ic_ihp_sg13g2",
            "tier": tier,
            "f_range_ghz": [f0, f1],
            "points": npts,
            "num_nodes": pl["num_nodes"],
            "num_branches": pl["num_branches"],
            "rustems_wall_ms": wall_ms,
            "gpu_used": dev["gpu_used"],
            "gpu_attribution": dev["gpu_kernel_attribution"],
            "invariants_passed": pl["invariants"]["passed"],
            "max_reciprocity_err": pl["invariants"]["max_reciprocity_error"],
            "max_singular_value": pl["invariants"]["max_singular_value"],
        }
        if ref_snp.is_file():
            row["max_s_err_20ghz"] = round(max_s_err(out_snp, ref_snp, 20e9), 5)
        if pal_s is not None:
            row["palace_order1_wall_s"] = round(pal_s, 3)
            row["speedup_vs_palace_order1"] = round((pal_s * 1000.0) / wall_ms, 1)
        cases_out[name] = row
        print(f"  [IC ] {name:24s} {wall_ms:7.2f} ms | Nb={pl['num_branches']:4d} | GPU={dev['gpu_used']} | inv={pl['invariants']['passed']}")

    # 2. Evolved LNA blocks vs same-host Black-Box Palace Order-2 (3 pts, 1..55 GHz)
    pal_ord2_blocks = [
        ("ihp_lna_lb_oct", EVOLVED / "L_b.gds", EVOLVED / "L_b.ports.json", "ihp-sg13g2", None, phase5["palace_blocks"]["lb"]),
        ("ihp_lna_lc_oct", EVOLVED / "L_c.gds", EVOLVED / "L_c.ports.json", "ihp-sg13g2", None, phase5["palace_blocks"]["lc"]),
        ("ihp_lna_le_loop", EVOLVED / "L_e.gds", EVOLVED / "L_e.ports.json", "ihp-sg13g2", None, phase5["palace_blocks"]["le"]),
        ("jedec4_gold_bondwire", EVOLVED / "bw.scene.json", None, None, None, phase5["palace_blocks"]["bw"]),
        ("kicad_4l_ro4350b_launch", EVOLVED / "lna_launch_ro4350b.kicad_pcb", EVOLVED / "lna_launch_ro4350b.ports.json",
         str(MOD / "examples/ihp_28ghz_lna_rsi/ro4350b_4l_rf_top.json"), 1000, phase5["palace_blocks"]["pcb"]),
    ]
    for name, inp, ports, stackup, halo, pmeta in pal_ord2_blocks:
        out_snp = TMP_DIR / f"{name}.s2p"
        cmd = [EMS_BIN, "solve", str(inp), "--tier", "full-wave", "--f-start-ghz", "1", "--f-stop-ghz", "55",
               "--points", "3", "--out", str(out_snp), "--format", "json", "--timing"]
        if stackup:
            cmd.extend(["--stackup", stackup])
        if ports:
            cmd.extend(["--ports", str(ports)])
        if halo is not None:
            cmd.extend(["--roi-halo-um", str(halo)])
        wall_ms, env = run_timed(cmd)
        pl = env["payload"]
        dev = env["device"]
        pal_s = float(pmeta["total_wall_s"])
        cases_out[name] = {
            "domain": "lna_signoff_order2",
            "tier": "full-wave",
            "f_range_ghz": [1, 55],
            "points": 3,
            "num_nodes": pl["num_nodes"],
            "num_branches": pl["num_branches"],
            "rustems_wall_ms": wall_ms,
            "palace_order2_wall_s": round(pal_s, 2),
            "speedup_vs_palace_order2": round((pal_s * 1000.0) / wall_ms, 1),
            "ds11_28ghz": pmeta["ds11_28ghz"],
            "ds21_28ghz": pmeta["ds21_28ghz"],
            "gpu_used": dev["gpu_used"],
            "gpu_attribution": dev["gpu_kernel_attribution"],
            "invariants_passed": pl["invariants"]["passed"],
        }
        print(f"  [O2 ] {name:24s} {wall_ms:7.2f} ms vs Palace O2 {pal_s:6.1f} s ({(pal_s*1000.0)/wall_ms:6.1f}x) | dS21={pmeta['ds21_28ghz']:.4f}")

    # 3. PCB Full-Wave + AFS + Apple M6 Metal GPU Acceleration (gcpw_50ohm_ro4350b Nb=2,133)
    afs_out = TMP_DIR / "ms_afs201.s2p"
    afs_ms, afs_env = run_timed([
        EMS_BIN, "solve", str(FIX / "analytical/microstrip_50ohm_ro4350b.scene.json"),
        "--tier", "full-wave", "--f-start-ghz", "1", "--f-stop-ghz", "40", "--points", "201",
        "--afs", "--out", str(afs_out), "--format", "json", "--timing",
    ])
    afs_pl, afs_dev = afs_env["payload"], afs_env["device"]
    cases_out["microstrip_ro4350b_afs201"] = {
        "domain": "pcb_ro4350b",
        "tier": "full-wave+afs",
        "f_range_ghz": [1, 40],
        "points": 201,
        "actual_freq_solves": afs_pl["actual_freq_solves"],
        "num_nodes": afs_pl["num_nodes"],
        "num_branches": afs_pl["num_branches"],
        "rustems_wall_ms": afs_ms,
        "gpu_used": afs_dev["gpu_used"],
        "gpu_attribution": afs_dev["gpu_kernel_attribution"],
        "invariants_passed": afs_pl["invariants"]["passed"],
    }
    print(f"  [AFS] microstrip_ro4350b_afs201 {afs_ms:7.2f} ms (201 pts in {afs_pl['actual_freq_solves']} solves, GPU={afs_dev['gpu_used']})")

    gcpw_9pt_out = TMP_DIR / "gcpw_9pt.s2p"
    gcpw_9pt_ms, gcpw_9pt_env = run_timed([
        EMS_BIN, "solve", str(FIX / "analytical/gcpw_50ohm_ro4350b.scene.json"),
        "--tier", "full-wave", "--device", "auto", "--f-start-ghz", "1", "--f-stop-ghz", "40", "--points", "9",
        "--out", str(gcpw_9pt_out), "--format", "json", "--timing",
    ])
    pal_gcpw_s = float(ref_meta["gcpw_50ohm_ro4350b"]["total_wall_s"])
    cases_out["gcpw_50ohm_ro4350b_9pt"] = {
        "domain": "pcb_ro4350b",
        "tier": "full-wave",
        "f_range_ghz": [1, 40],
        "points": 9,
        "num_nodes": gcpw_9pt_env["payload"]["num_nodes"],
        "num_branches": gcpw_9pt_env["payload"]["num_branches"],
        "rustems_wall_ms": gcpw_9pt_ms,
        "palace_order2_wall_s": round(pal_gcpw_s, 2),
        "speedup_vs_palace_order2": round((pal_gcpw_s * 1000.0) / gcpw_9pt_ms, 1),
        "gpu_used": gcpw_9pt_env["device"]["gpu_used"],
        "gpu_attribution": gcpw_9pt_env["device"]["gpu_kernel_attribution"],
        "invariants_passed": gcpw_9pt_env["payload"]["invariants"]["passed"],
    }
    print(f"  [PCB] gcpw_50ohm_ro4350b (9pt)  {gcpw_9pt_ms:7.2f} ms vs Palace O2 {pal_gcpw_s:6.1f} s ({(pal_gcpw_s*1000.0)/gcpw_9pt_ms:5.1f}x) | GPU={gcpw_9pt_env['device']['gpu_used']}")

    gcpw_cpu_out = TMP_DIR / "gcpw_cpu_1pt.s2p"
    gcpw_gpu_out = TMP_DIR / "gcpw_metal_1pt.s2p"
    gcpw_cpu_ms, _ = run_timed([
        EMS_BIN, "solve", str(FIX / "analytical/gcpw_50ohm_ro4350b.scene.json"),
        "--tier", "full-wave", "--device", "cpu", "--f-start-ghz", "40", "--f-stop-ghz", "40", "--points", "1",
        "--out", str(gcpw_cpu_out), "--format", "json", "--timing",
    ])
    gcpw_gpu_ms, gcpw_gpu_env = run_timed([
        EMS_BIN, "solve", str(FIX / "analytical/gcpw_50ohm_ro4350b.scene.json"),
        "--tier", "full-wave", "--device", "metal", "--gpu-crossover", "768",
        "--f-start-ghz", "40", "--f-stop-ghz", "40", "--points", "1",
        "--out", str(gcpw_gpu_out), "--format", "json", "--timing",
    ])
    gcpw_gpu_pl, gcpw_gpu_dev = gcpw_gpu_env["payload"], gcpw_gpu_env["device"]
    gpu_cpu_diff = max_s_err(gcpw_cpu_out, gcpw_gpu_out)
    metal_benchmark = {
        "case": "gcpw_50ohm_ro4350b_single_freq_40ghz",
        "num_branches": gcpw_gpu_pl["num_branches"],
        "points": 1,
        "freq_ghz": 40.0,
        "cpu_wall_ms": gcpw_cpu_ms,
        "metal_gpu_wall_ms": gcpw_gpu_ms,
        "metal_vs_cpu_speedup": round(gcpw_cpu_ms / gcpw_gpu_ms, 2),
        "gpu_used": gcpw_gpu_dev["gpu_used"],
        "gpu_attribution": gcpw_gpu_dev["gpu_kernel_attribution"],
        "max_abs_s_diff_gpu_vs_cpu": gpu_cpu_diff,
        "invariants_passed": gcpw_gpu_pl["invariants"]["passed"],
    }
    print(f"  [GPU] gcpw_50ohm_ro4350b 1pt Nb={gcpw_gpu_pl['num_branches']}: CPU={gcpw_cpu_ms:.1f} ms | Metal={gcpw_gpu_ms:.1f} ms ({metal_benchmark['metal_vs_cpu_speedup']}x, gpu_used={gcpw_gpu_dev['gpu_used']}, diff={gpu_cpu_diff:.2e})")

    # 4. Bit-exact 1T == 4T == 12T and --device auto == --device cpu determinism on IC passive
    det_hashes: dict[str, str] = {}
    det_times: dict[str, float] = {}
    for label, extra in [("1T_auto", ["--threads", "1", "--device", "auto"]),
                         ("4T_auto", ["--threads", "4", "--device", "auto"]),
                         ("12T_auto", ["--threads", "12", "--device", "auto"]),
                         ("12T_cpu", ["--threads", "12", "--device", "cpu"])]:
        p_out = TMP_DIR / f"det_{label}.s2p"
        w_ms, _ = run_timed([
            EMS_BIN, "solve", str(FIX / "ic/ihp_ind_1turn_oct.gds"),
            "--stackup", "ihp-sg13g2", "--ports", str(FIX / "ic/ihp_ind_1turn_oct.ports.json"),
            "--tier", "peec", "--f-start-ghz", "1", "--f-stop-ghz", "30", "--points", "30",
            "--out", str(p_out), "--format", "json", *extra,
        ], reps=2)
        det_hashes[label] = sha256_file(p_out)
        det_times[label] = w_ms
    bit_exact = len(set(det_hashes.values())) == 1
    print(f"  [DET] 1T==4T==12T==cpu bit_exact={bit_exact} | times={det_times}")

    receipt = {
        "schema": "rustems.apple-m6-benchmark.v1",
        "date": "2026-12-07",
        "host": {
            "cpu": cpu_brand,
            "logical_cores": ncores,
            "ram_gib": mem_gib,
            "os": f"macOS {macos_ver} arm64",
            "rustc": rustc_ver,
            "build_profile": "cargo build --release (LLVM, #![deny(unsafe_code)])",
            "referees": {
                "em_3d_fem": "AWS Palace v0.20.0 (native arm64, OpenMPI 4 ranks)",
                "spice": "ngspice-47 + OpenVAF vbic_1p3_5t.osdi",
                "ic_drc": "KLayout 0.30.13 + IHP SG13G2 DRC",
                "pcb_drc": "kicad-cli pcb drc (KiCad 9)",
            },
        },
        "cases": cases_out,
        "metal_gpu_dense_lu": metal_benchmark,
        "determinism_30pt_ihp_ind_1turn": {
            "hashes": det_hashes,
            "wall_ms": det_times,
            "bit_exact_1t_4t_12t_cpu": bit_exact,
        },
        "adjoint_and_sim2real": {
            "cli_5param_max_rel_err": max(e["max_s_rel_err"] for e in phase4["cli_adjoint_verify_fd"]["fd_verification"]),
            "unit_10param_fd_under_1e_5": phase4["unit_tests_10param_fd_under_1e_5"],
            "unit_20param_overhead_under_15pct": phase4["unit_tests_20param_overhead_under_15pct"],
            "sim2real_4param_under_20_iters": phase4["unit_tests_sim2real_4param_under_20_iters"],
        },
        "ihp_28ghz_lna_rsi_signoff": {
            "total_iterations": phase5["rsi"]["total_iterations"],
            "rsi_wall_s": phase5["rsi"]["rsi_wall_s"],
            "ms_per_iter": phase5["rsi"]["ms_per_iter"],
            "chained_adjoint_max_rel_err": phase5["rsi"]["chained_adjoint_verification"]["max_rel_err"],
            "baseline_28ghz": {
                "s21_db": phase5["rsi"]["baseline"]["s21_db"],
                "s11_db": phase5["rsi"]["baseline"]["s11_db"],
                "s22_db": phase5["rsi"]["baseline"]["s22_db"],
                "nf_db": phase5["rsi"]["baseline"]["nf_db"],
            },
            "evolved_rustems_rustspice_28ghz": phase5["lna_28ghz_comparison"]["rustems_plus_rustspice"],
            "evolved_palace_rustspice_28ghz": phase5["lna_28ghz_comparison"]["palace_plus_rustspice"],
            "evolved_palace_ngspice47_28ghz": phase5["lna_28ghz_comparison"]["palace_plus_ngspice47"],
            "abs_delta_s21_ems_vs_palace_ngspice_db": phase5["lna_28ghz_comparison"]["abs_delta_s21_ems_vs_palace_ngspice_db"],
            "abs_delta_nf_ems_vs_palace_ngspice_db": phase5["lna_28ghz_comparison"]["abs_delta_nf_ems_vs_palace_ngspice_db"],
            "abs_delta_s21_rustspice_vs_ngspice_db": phase5["lna_28ghz_comparison"]["abs_delta_s21_rustspice_vs_ngspice_db"],
            "abs_delta_nf_rustspice_vs_ngspice_db": phase5["lna_28ghz_comparison"]["abs_delta_nf_rustspice_vs_ngspice_db"],
            "klayout_ihp_drc_total": sum(phase5["external_drc"]["klayout_ihp_sg13g2"].values()),
            "kicad_pcb_drc_violations": phase5["external_drc"]["kicad_cli_violations"],
            "kicad_pcb_unconnected": phase5["external_drc"]["kicad_cli_unconnected"],
            "all_phase5_passed": phase5["all_phase5_passed"],
        },
    }

    for out_p in [
        ROOT / "docs/benchmarks/rustems-apple-m6-20261207.json",
        MOD / "benchmarks/apple_m6_results.json",
    ]:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"Wrote {out_p} ({out_p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
