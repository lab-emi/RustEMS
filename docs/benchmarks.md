---
title: RustEMX Apple M6 Benchmarks & 28 GHz LNA Signoff
description: Quiet-host Apple M6 same-host benchmarks for RustEMX against black-box AWS Palace v0.20.0 3D FEM and ngspice-47, with explicit CPU vs Apple M6 Metal GPU attribution and 28 GHz IHP SG13G2 LNA RSI receipts.
---

# Apple M6 Benchmarks & Black-Box External Signoff

All measurements were recorded **same-host on a single quiet Apple M6 Mac** (`12` logical cores, `32 GiB` UMA, `macOS 27.2.1 arm64`, LLVM `rustc 1.100.0`, `#![deny(unsafe_code)]`) via [`benchmarks/run_m6_campaign.py`](../benchmarks/run_m6_campaign.py) and committed in [`benchmarks/apple_m6_results.json`](../benchmarks/apple_m6_results.json) (mirrored in superproject `docs/benchmarks/rustemx-apple-m6-20261207.json`). Every row explicitly states whether compute ran **`0% GPU (pure-Rust CPU f64)`** or **`Apple M6 Metal GPU`**.

## 1. IC Passives, 3D Bondwire & KiCad RF PCB Extraction vs. Black-Box AWS Palace

| Benchmark Case | Domain / Tier | Sweep (`GHz`, pts) | Unknowns (`Nb`) | RustEMX (M6 Median) | Same-Host AWS Palace | Speedup | Compute / GPU | Accuracy / Invariants |
| --- | --- | --- | ---: | ---: | ---: | ---: | :---: | --- |
| **`ihp_lna_lb_oct`** (IHP 1T oct) | IC Full-Wave | `1–55`, 3 | 228 | **42.96 ms** | `112.3 s` (Order-2) | **2,613.5×** | **CPU (0% GPU)** | `ΔS11 = 0.0122`, `ΔS21 = 0.0122`, `0` KL DRC |
| **`ihp_lna_lc_oct`** (IHP 1T oct) | IC Full-Wave | `1–55`, 3 | 258 | **44.69 ms** | `167.9 s` (Order-2) | **3,757.3×** | **CPU (0% GPU)** | `ΔS11 = 0.0109`, `ΔS21 = 0.0198`, `0` KL DRC |
| **`ihp_lna_le_loop`** (IHP emitter L) | IC Full-Wave | `1–55`, 3 | 269 | **49.23 ms** | `119.8 s` (Order-2) | **2,432.5×** | **CPU (0% GPU)** | `ΔS11 = 0.0046`, `ΔS21 = 0.0138`, `0` KL DRC |
| **`jedec4_gold_bondwire`** (3D arch) | Package Full-Wave | `1–55`, 3 | 48 | **59.23 ms** | `55.3 s` (Order-2) | **933.1×** | **CPU (0% GPU)** | `ΔS21 = 0.0298 @ 28 GHz`, passive & reciprocal |
| **`kicad_4l_ro4350b_launch`** (`.kicad_pcb`) | 4L PCB Full-Wave | `1–55`, 3 | 394 | **58.69 ms** | `53.3 s` (Order-2) | **907.7×** | **CPU (0% GPU)** | `|S21|`: `0.9558` vs `0.9604`, `0` KiCad DRC |
| **`gcpw_50ohm_ro4350b`** (`10 mm`, 18 vias) | PCB Full-Wave | `1–40`, 9 | 2,133 | **2,523.2 ms** | `204.8 s` (Order-2) | **81.2×** | **CPU (0% GPU)** | Reciprocal `< 1e-13`, passive `σ_max = 0.9989` |
| **`ihp_ind_1turn_oct`** (`1–40 GHz`) | IC PEEC | `1–40`, 7 | 258 | **54.21 ms** | Palace Order-1 | — | **CPU (0% GPU)** | `L` err **`0.08%`** (`0.2719` vs `0.2721 nH`), `max \|ΔS\| = 0.0070` |
| **`ihp_ind_3turn_oct`** (`1–30 GHz`) | IC PEEC | `1–30`, 11 | 544 | **179.95 ms** | `4.52 s` (Order-1) | **25.1×** | **CPU (0% GPU)** | `L` err **`0.95%`** (`2.5616` vs `2.5861 nH`) |
| **`ihp_xfmr_1to1_balun`** (4-port) | IC PEEC | `1–60`, 9 | 584 | **140.00 ms** | `7.50 s` (Order-1) | **53.6×** | **CPU (0% GPU)** | `max \|ΔS\| = 0.0244` (`≤20 GHz`), reciprocal & passive |
| **`ihp_rfcmim_cap`** (RF MIM cap) | IC PEEC | `1–60`, 9 | 382 | **154.36 ms** | `7.85 s` (Order-1) | **50.8×** | **CPU (0% GPU)** | Reciprocal & passive across `1–60 GHz` |
| **`ihp_cpw_50ohm_tm2`** (`1–110 GHz`) | IC Full-Wave | `1–110`, 11 | 548 | **207.87 ms** | `4.92 s` (Order-1) | **23.7×** | **CPU (0% GPU)** | Passive & causal through `110 GHz` |
| **`microstrip_ro4350b_afs201`** (AFS) | PCB Full-Wave+AFS | `1–40`, 201 | 373 | **217.08 ms** | `18` adaptive solves | — | **CPU (0% GPU)** | 201-pt broadband sweep, passive & causal PASS |

## 2. Apple M6 Metal GPU Blocked Complex LU vs. 12T CPU

Multi-frequency sweeps on small/medium meshes run parallel across CPU cores (`0% GPU`). For large single-frequency dense systems (`Nb ≥ 768`), `--device metal` (and `--device auto` on single-frequency dense problems) dispatches blocked complex Schur-complement LU + `f64` iterative refinement to the **Apple M6 Metal GPU**:

| Kernel & Case | Dimension (`Nb`) | 12T CPU (`f64`) | Apple M6 Metal GPU | Speedup | Max `\|ΔS\|` Parity | Attribution |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`gcpw_50ohm_ro4350b` (`40 GHz`, 1 pt)** | `2,133` | `777.9 ms` | **`411.3 ms`** | **`1.89×`** | **`1.00e-15`** | `metal blocked complex LU Schur-complement + f64 iterative refinement` |

## 3. Parallel Thread Scaling & Bit-Exact Determinism

30-point PEEC sweep on `ihp_ind_1turn_oct` (`1–30 GHz`):

| Configuration | Wall Time | Speedup vs. 1T | Output Touchstone SHA-256 |
| --- | ---: | ---: | --- |
| `1T` (`--device auto`) | `546.68 ms` | `1.00×` | `24ac585bd2e1026b...1b69715` |
| `4T` (`--device auto`) | `202.04 ms` | `2.71×` | `24ac585bd2e1026b...1b69715` *(bit-identical)* |
| `12T` (`--device auto`) | **`128.25 ms`** | **`4.26×`** | `24ac585bd2e1026b...1b69715` *(bit-identical)* |
| `12T` (`--device cpu`) | `128.51 ms` | `4.25×` | `24ac585bd2e1026b...1b69715` *(bit-identical)* |

## 4. Analytical Adjoints, Sim-to-Real Calibration & 28 GHz IHP SG13G2 LNA RSI

- **Analytical Adjoint Accuracy**: CLI 5-parameter FD check (`eps_r`, `tan_delta`, `copper_sigma`, `copper_roughness`, `trace_width`) hits max relative error **`7.54e-8`**; 10-parameter geometric + stackup unit suite passes `< 1e-5`; 20 simultaneous parameters add **`< 15%`** overhead over forward solve; 4-parameter Sim-to-Real calibration recovers hidden process/geometry parameters in `< 20` iterations.
- **28 GHz IHP SG13G2 SiGe Cascode LNA + 3D Gold Bondwire + 4L KiCad RO4350B PCB Launch Closed-Loop RSI** ([`examples/ihp_28ghz_lna_rsi/`](../examples/ihp_28ghz_lna_rsi/)):
  - **106 complete EM + SPICE iterations in `100.04 s`** (`943.7 ms/iter`), chained `RustEMX × RustSpice` analytical gradient verified against central FD to **`2.412e-7`** relative error.
  - **Black-box foundry & PCB DRC**: **0 / 0 / 0** KLayout IHP SG13G2 DRC violations (`L_b.gds`, `L_e.gds`, `L_c.gds`), **0** `kicad-cli pcb drc` violations & **0** unconnected items on `lna_launch_ro4350b.kicad_pcb`.
  - **Broadband Vector-Fitted SPICE Macromodel** (`rustemx fit` on Palace `L_c`): `passive: true`, `σ_max ≤ 1.0`.

| 28 GHz LNA Verification Stack (Unmodified IHP `cornerHBT.lib` + `vbic_1p3_5t.osdi`) | `S21` (dB) | `S11` (dB) | `S22` (dB) | `NF` (dB) | `K_min` (`1–61 GHz`) | Delta vs. Palace + `ngspice-47` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Initial Unoptimized Baseline** (`RustEMX + RustSpice`) | `5.98` | `-2.89` | `-6.17` | `3.90` | `101.29` | — |
| **Evolved (`RustEMX + RustSpice`)** | **`15.71`** | **`-20.01`** | **`-22.24`** | **`2.24`** | **`32.31`** | **`\|ΔS21\| = 0.396 dB`**, **`\|ΔNF\| = 0.026 dB`** |
| **Black-Box Signoff (`AWS Palace Order-2 + RustSpice`)** | `15.31` | `-32.70` | `-15.62` | `2.25` | `33.22` *(28 GHz)* | `\|ΔS21\| = 0.006 dB`, `\|ΔNF\| = 0.024 dB` |
| **Black-Box Signoff (`AWS Palace Order-2 + ngspice-47`)** | **`15.31`** | **`-32.12`** | **`-15.59`** | **`2.27`** | — | **External Referee Baseline** |

## 5. Honest v0.1 Qualification Limits & v0.2 Roadmap

In keeping with RustEDA's policy of reporting exact verification boundaries alongside headline speedups:

- **Thick-metal high-frequency Q / SRF & proximity loss**: v0.1 models `TopMetal2` (`3 µm`) and `1 oz` PCB copper as zero-thickness impedance sheets (`Z_s(ω)`) rather than finite-thickness 3D sidewall volumes. Consequently, while low-to-mid-band inductance matches AWS Palace to **`0.08%–0.95%`**, peak Q and SRF are overpredicted (`ihp_ind_1turn_oct` Q `+18.1%`; `ihp_ind_3turn_oct` Q `+30.8%`, SRF `+20.4%`) and `28–55 GHz` series resistance on LNA spirals is underpredicted (`16%–37%`). In the v0.1 28 GHz LNA RSI showcase, collector tank damping was kept within `r_damp ≤ 380 Ω` so the tank remains well-behaved under sheet-loss error.
- **Distributed transmission-line phase dispersion**: Against AWS Palace Order-2 modal WavePorts, v0.1 lumped-port calibration shows `7.3°` phase error on `10 mm` `microstrip_50ohm_ro4350b` (`1–40 GHz`), `13°–29°` on `10 mm` `gcpw_50ohm_ro4350b` and 4-layer via transitions, and `23.4°` on `ihp_cpw_50ohm_tm2` at `110 GHz`. Phase-sensitive distributed components (couplers, edge-coupled filters, multi-millimeter mmWave lines) still require external 3D FEM signoff in v0.1.
- **Large-board solver scaling & GPU coverage**: Single-frequency Apple Metal GPU blocked LU delivers `1.89×` speedup at `Nb = 2,133`, whereas multi-frequency sweeps run on CPU (`0% GPU`) and `pFFT` is not yet wired into a stratified multi-layer production GMRES preconditioner for `10k–50k`-unknown full KiCad boards.
- **v0.2 Planned Targets**: (1) 3D thick-metal sidewall discretization targeting `|ΔQ_peak| ≤ 5%` and `|ΔSRF| ≤ 4%` against 3D-extruded AWS Palace Order-2; (2) conformal RWG/rooftop MPIE + modal WavePort SOC de-embedding targeting `≤ 2°–3°` distributed phase error across `1–60 GHz`; (3) stratified multi-layer `pFFT` + batched Metal GPU acceleration up to `50,000` unknowns; and (4) algebraic Hamiltonian passivity enforcement for Vector Fitting, public VNA/foundry silicon calibration, and unconstrained high-Q LNA + 28 GHz KiCad coupled-line bandpass filter RSI.
