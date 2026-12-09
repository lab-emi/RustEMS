---
title: RustEMS — Differentiable 2.5D/3D EM & KiCad RF PCB Extraction
description: Clean-room, 100% pure-Rust differentiable layered-medium EM extraction engine (v0.2: 3D thick-metal PEEC, conformal RWG-MPIE, stratified 2D pFFT, AAA AFS, Hamiltonian Vector Fitting, Metal batched LU, and reciprocal adjoints) for RFIC GDSII, 3D bondwires, and native KiCad RF PCBs.
---

# RustEMS

<p align="center">
  <img src="assets/rustems-wordmark.svg" alt="RustEMS wordmark" width="360">
</p>

**RustEMS v0.2** is RustEDA's clean-room, **100% pure-Rust** (`#![deny(unsafe_code)]`, LLVM Rust `1.100.0`) **signoff-grade 2.5D/3D layered-medium electromagnetic extraction and differentiable sensitivity engine** for RFIC passives (`IHP SG13G2`, `SKY130A`, `GF180MCU D` GDSII/OASIS), 3D JEDEC bondwires, and native **KiCad 8/9/10 RF PCBs** (`.kicad_pcb`).

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/rustems-banner.svg">
  <img src="assets/rustems-banner.gif" alt="RustEMS pipeline from GDSII, bondwires, and KiCad RF PCBs through 3D PEEC, conformal RWG-MPIE, stratified pFFT, and reciprocal adjoints to passive Touchstone S-parameters and Hamiltonian Vector-Fitted SPICE macromodels" width="1200">
</picture>

## Headline Verified v0.2 Results (Apple M6 · Same-Host · 2026-12-08)

All results below are backed by machine-readable quiet-host Apple M6 receipts (`docs/benchmarks/rustems-v02-apple-m6-20261208.json`, `examples/ihp_28ghz_lna_rsi/evolved/signoff_receipt.json`, and `examples/kicad_28ghz_bpf_rsi/evolved/bpf_signoff_receipt.json`) with explicit **CPU (`0% GPU`) vs. Apple M6 Metal GPU** attribution:

- **3D Thick-Metal RFIC PEEC (`0% GPU`, `755×–7,175×` vs 3D AWS Palace Order-2)**: Finite-thickness 3D surface panels + 2D `(5×2)` corner-skin filaments + lossy-Si eddy currents cut multi-turn inductor Q/SRF error from `30.8% / 20.4%` (v0.1) down to **`0.69%–3.66%` Q** and **`-0.47%` / `-0.65%` SRF** (`ihp_ind_1turn_oct` `77.5 ms`, `ihp_ind_3turn_oct` `292.8 ms` vs `2,100 s` Palace O2, `max |ΔS| = 0.0048–0.0120`). Evolved LNA spirals match true volumetric **3D-solid AWS Palace O2** to **`ΔS21 = 0.0006–0.0015 @ 28 GHz`** in **`78–108 ms`** (`1,226×–3,285×`).
- **Phase-Accurate Conformal RWG-MPIE + Modal WavePort SOC (`0% GPU`)**: Cuts distributed phase error from `7.3°–23.4°` (v0.1) to **`1.69°`** on `10 mm` RO4350B microstrip (`1.24%` `Z0`, `ΔS = 0.0283`), **`0.32°` (`≤60 GHz`) / `0.84°` (`110 GHz`)** on `ihp_cpw_50ohm_tm2` (`215×`), **`0.16°–0.18°`** on `ihp_tline_ms_50ohm` (`162×`), and **`0.28 dB` / `0.74°`** quadrature balance on a 4-port 28 GHz KiCad branch-line coupler (`57.4×`). Greedy AAA AFS completes 201-pt sweeps in **`1.31 s`** (IC) and **`3.11 s`** (4L PCB).
- **Large-Scale Stratified Multi-Layer 2D `pFFT` (`0% GPU`)**: Verified to **`8.58e-5`** (`< 1e-4`) vs dense LU at `4,234` unknowns, solving a **16-port 4L KiCad Quad SerDes Bus** (`12,188–14,302` unknowns) in **`9.40 s`** (5 GHz, `1,039 MiB` RSS) and **`38.21 s`** (51-pt `1–10 GHz` AFS, `1,169 MiB` RSS), with adjacent-lane crosstalk `ΔS = 0.0077` vs Palace O2 and 2-inductor IC crosstalk `0.10–0.40 dB`.
- **Apple M6 Metal GPU Batched Complex LU (`2.50×–3.39×` vs 12T CPU)**: Batched simdgroup complex LU + `f64` iterative refinement (`batch = 8`, `N = 1,536–2,560`) achieves **`3.39×`** speedup over 12T CPU (`392.5` vs `1,329.1 ms`) at **`3.40e-14`** relative parity.
- **Algebraic Hamiltonian Vector Fitting & Sim-to-Real Calibration**: `11/11` broadband IC/PCB sweeps fit with **`imag_eig_count == 0`** (`-50.9` to `-78.7 dB` RMS) and `11/11` late-time `100 ns RustSpice .tran` stability; 6-parameter L-BFGS-B calibration (`sim2real_ihp_vna`) converges in **`11` iters / `9.58 s`**, cutting blind holdout RMS by **`75.4%`** (`0.0118 → 0.00291`).
- **Two Closed-Loop Differentiable Adjoint RSI Showcases (3D AWS Palace Order-2 Signoff)**:
  - **Unconstrained High-Q 28 GHz IHP SG13G2 LNA RSI (`106` iters, `181.1 s`, `r_damp = 419.8 Ω`)**: Baseline `6.41 dB / -3.28 dB / NF 3.32 dB` → Evolved **`S21 = 17.19 dB, S11 = -36.45 dB, S22 = -32.28 dB, NF = 2.17 dB, K_min = 26.04`** (`2.63e-7` chained adjoint FD, `0/0/0` KLayout DRC, `0/0` KiCad 10.0.8 DRC). Independent **3D-solid Palace O2 + `ngspice-47`** signoff confirms **`S21 = 17.09 dB` (`|ΔS21| = 0.106 dB`)** and **`NF = 2.23 dB` (`|ΔNF| = 0.058 dB`)** (with `Palace+RustSpice` vs `Palace+ngspice-47` at `0.013 dB` `S21` / `0.000 dB` `NF`).
  - **28 GHz Native KiCad `.kicad_pcb` Coupled-Line BPF RSI (`52` iters, `155.0 s`)**: Detuned `f0 = 25.60 GHz / IL(28G) = 34.70 dB` → Evolved live via `rustems backannotate` + RWG-MPIE adjoints to **`f0 = 27.98 GHz, BW = 3.59 GHz, IL(28G) = 1.45 dB, RL(28G) = 21.86 dB, Rej(22/34G) = 31.8 / 43.2 dB`** (`0/0` KiCad DRC). Independent **3D-extruded AWS Palace O2** (`1,439.5 s`) confirms **`f0 = 27.78 GHz` (`|Δf0| = 0.208 GHz`)** and **`IL(28G) = 1.41 dB` (`|ΔS21| = 0.034 dB`)**, with Hamiltonian VF (`-61.59 dB`, `imag_eig_count = 0`) and stable `100 ns RustSpice .tran`.
- **Bit-Exact Parallel Determinism**: `1T == 4T == 12T == --device cpu` produce identical SHA-256 Touchstone hashes across **PEEC** (`5.26×`), **dense RWG-MPIE** (`4.84×`), and **`pFFT` RWG-MPIE** (`4.75×`).

## Documentation Guide

- **[Architecture & Crate Graph](architecture.md)** — Workspace layout (`rustems-stack`, `rustems-geom`, `rustems-frontends`, `rustems-network`, `rustems-solver`, `rustems-cli`) and `RustEDA-Common` / `RustSpice` / `RustLayout` interfaces.
- **[EM Physics & Numerical Methods](physics.md)** — 3D thick-metal PEEC, conformal RWG/rooftop MPIE + modal WavePort SOC, stratified 2D `pFFT`, greedy AAA AFS, algebraic Hamiltonian Vector Fitting, and C1-smooth reciprocal adjoints.
- **[Native KiCad RF PCB Extraction](kicad.md)** — KiCad 8/9/10 S-expression parser, chamfer-normalized antipad zones, pad deduplication, `kicad-cli pcb drc` qualification, and lossless back-annotation (`rustems backannotate`).
- **[CLI Reference](cli.md)** — Unified `rustems` subcommands (`solve`, `adjoint`, `calibrate`, `fit`, `cascade`, `inspect`, `backannotate`, `kicad-edit`, `overlay`, `verify`) and `rusteda.v1` JSON contracts.
- **[Apple M6 v0.2 Benchmarks & Signoff](benchmarks.md)** — Complete same-host Apple M6 v0.1 vs v0.2 tables, Metal GPU vs CPU breakdown, and black-box 3D Palace / `ngspice-47` signoff receipts.
