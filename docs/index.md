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

## Headline Verified v0.2 Results (Apple M6 · Same-Host · 2026-12-22)

All live RustEMS results below were re-verified on Apple M6 (`12` cores, `32 GiB` UMA, `macOS 27.3 arm64`, pinned LLVM `rustc 1.100.0`) against stored converged 3D AWS Palace v0.20.0 Order-2 reference runs (`3d-solid` vs `3d-si` metal models reported separately), with explicit **CPU (`0% GPU`) vs. Apple M6 Metal GPU** attribution:

- **3D Thick-Metal RFIC PEEC (`0% GPU`, `806×–7,767×` vs stored 3D AWS Palace Order-2)**: Finite-thickness 3D surface panels + 2D `(5×2)` corner-skin filaments + lossy-Si eddy currents cut multi-turn inductor Q/SRF error from `30.8% / 20.4%` (v0.1) down to **`+1.23%` / `-0.46%`** on `ihp_ind_3turn_oct` (`270.4 ms` vs `2,100.4 s` stored Palace `3d-solid` O2, `max |ΔS| = 0.0097`) and **`+3.66%` / `-0.65%`** on `ihp_ind_3turn_pgs` (`1,817.4 ms` vs `4,622.9 s`, `max |ΔS| = 0.0120`). On single-turn `ihp_ind_1turn_oct` (`54.9 ms`), Q agrees to `+0.70%` vs Palace `3d-si` and `+19.17%` vs `3d-solid` (disclosed separately). Evolved LNA spirals match true volumetric **3D-solid AWS Palace O2** to **`ΔS21 = 0.0006–0.0015 @ 28 GHz`** (`61.2–90.4 ms`).
- **Phase-Accurate Conformal RWG-MPIE + Modal WavePort SOC (`0% GPU`)**: Cuts distributed phase error from `7.3°–23.4°` (v0.1) to **`1.69°`** on `10 mm` RO4350B microstrip (`1.24%` `Z0`, `ΔS = 0.0283`), **`0.32°` (`≤60 GHz`) / `0.84°` (`110 GHz`)** on `ihp_cpw_50ohm_tm2` (`194×`), **`0.16°–0.18°`** on `ihp_tline_ms_50ohm` (`153×`), and **`0.28 dB` / `0.74°` quadrature (`3.15°` max phase)** on a 4-port 28 GHz KiCad branch-line coupler (`56.1×`). Greedy AAA AFS completes 201-pt sweeps in **`1.28 s`** (IC) and **`3.10 s`** (4L PCB).
- **Large-Scale Stratified Multi-Layer 2D `pFFT` (`0% GPU`)**: Verified to **`8.58e-5`** (`< 1e-4`) vs dense LU on the `4,234`-unknown `dense_vs_pfft_3k` benchmark (note: on other higher-frequency `20–40 GHz` boards, `pFFT` vs dense error can reach `3.6e-4–8.8e-3`). Solves a **16-port 4L KiCad Quad SerDes Bus** (`12,188–14,302` unknowns) in **`9.52 s`** (5 GHz, `1.02 GiB` RSS) and **`39.63 s`** (51-pt `1–10 GHz` AFS, `1.11 GiB` RSS), with adjacent-lane crosstalk `ΔS = 0.0092` vs stored Palace O2 and 2-inductor IC crosstalk `0.10–0.40 dB`. On the 4L differential via pair (`kicad_4l_diff_via_pair`), `ΔSdd21 = 0.0071` holds through `20.5 GHz` (reaching `0.361` by `40 GHz`).
- **Live Apple M6 Metal GPU Batched Complex LU (`2.52×–3.28×` vs `8T` CPU)**: Batched simdgroup complex LU + `f64` iterative refinement (`batch = 8`, `N = 1,536–2,560`) achieves **`3.28×`** live speedup over the `8`-thread CPU `faer` baseline (`411.1` vs `1,349.7 ms`, 1 thread per matrix) at **`3.40e-14`** relative parity.
- **Algebraic Hamiltonian Vector Fitting & Sim-to-Real Calibration**: `11/11` broadband IC/PCB sweeps fit with **`imag_eig_count == 0`** (`-50.9` to `-78.7 dB` RMS) and `11/11` late-time `100 ns RustSpice .tran` stability; 6-parameter L-BFGS-B calibration (`sim2real_ihp_vna`) converges in **`11` iters / `9.58 s`**, cutting blind holdout RMS by **`75.4%`** (`0.0118 → 0.00291`).
- **Two Closed-Loop Differentiable Adjoint RSI Showcases (3D AWS Palace Order-2 Signoff)**:
  - **Unconstrained High-Q 28 GHz IHP SG13G2 LNA RSI (`106` iters, `181.1 s`, `r_damp = 419.8 Ω`)**: Baseline `6.41 dB / -3.28 dB / NF 3.32 dB` → Evolved **`S21 = 17.19 dB, S11 = -36.45 dB, S22 = -32.28 dB, NF = 2.17 dB, K_min = 26.04`** (`2.63e-7` chained adjoint FD, `0/0/0` KLayout DRC, `0/0` KiCad 10.0.8 DRC). Independent **3D-solid Palace O2 + `ngspice-47`** signoff confirms **`S21 = 17.09 dB` (`|ΔS21| = 0.106 dB`)** and **`NF = 2.23 dB` (`|ΔNF| = 0.058 dB`)** (with `Palace+RustSpice` vs `Palace+ngspice-47` at `0.013 dB` `S21` / `0.000 dB` `NF`).
  - **28 GHz Native KiCad `.kicad_pcb` Coupled-Line BPF RSI (`52` iters, `155.0 s`)**: Detuned `f0 = 25.60 GHz / IL(28G) = 34.70 dB` → Evolved live via `rustems backannotate` + RWG-MPIE adjoints to **`f0 = 27.98 GHz, BW = 3.59 GHz, IL(28G) = 1.45 dB, RL(28G) = 21.86 dB, Rej(22/34G) = 31.8 / 43.2 dB`** (`0/0` KiCad DRC). Independent **3D-extruded AWS Palace O2** (`1,439.5 s`) confirms **`f0 = 27.78 GHz` (`|Δf0| = 0.208 GHz`)** and **`IL(28G) = 1.41 dB` (`|ΔS21| = 0.034 dB`)**, with Hamiltonian VF (`-61.59 dB`, `imag_eig_count = 0`) and stable `100 ns RustSpice .tran`.
- **Bit-Exact Parallel Determinism**: `1T == 4T == 12T == --device cpu` produce identical SHA-256 Touchstone hashes across **PEEC** (`5.03×`), **dense RWG-MPIE** (`4.26×`), and **`pFFT` RWG-MPIE** (`4.45×`).

## Documentation Guide

- **[Architecture & Crate Graph](architecture.md)** — Workspace layout (`rustems-stack`, `rustems-geom`, `rustems-frontends`, `rustems-network`, `rustems-solver`, `rustems-cli`) and `RustEDA-Common` / `RustSpice` / `RustLayout` interfaces.
- **[EM Physics & Numerical Methods](physics.md)** — 3D thick-metal PEEC, conformal RWG/rooftop MPIE + modal WavePort SOC, stratified 2D `pFFT`, greedy AAA AFS, algebraic Hamiltonian Vector Fitting, and C1-smooth reciprocal adjoints.
- **[Native KiCad RF PCB Extraction](kicad.md)** — KiCad 8/9/10 S-expression parser, chamfer-normalized antipad zones, pad deduplication, `kicad-cli pcb drc` qualification, and lossless back-annotation (`rustems backannotate`).
- **[CLI Reference](cli.md)** — Unified `rustems` subcommands (`solve`, `adjoint`, `calibrate`, `fit`, `cascade`, `inspect`, `backannotate`, `kicad-edit`, `overlay`, `verify`) and `rusteda.v1` JSON contracts.
- **[Apple M6 v0.2 Benchmarks & Signoff](benchmarks.md)** — Complete same-host Apple M6 v0.1 vs v0.2 tables, Metal GPU vs CPU breakdown, and black-box 3D Palace / `ngspice-47` signoff receipts.
