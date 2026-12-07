---
title: RustEMX — Differentiable 2.5D/3D EM & KiCad RF PCB Extraction
description: Clean-room, 100% pure-Rust differentiable layered-medium EM extraction engine (PEEC, Full-Wave MPIE/MoM, AFS, Vector Fitting, reciprocal adjoints) for RFIC GDSII, 3D bondwires, and native KiCad RF PCBs.
---

# RustEMX

<p align="center">
  <img src="assets/rustemx-wordmark.svg" alt="RustEMX wordmark" width="360">
</p>

**RustEMX** is RustEDA's clean-room, **100% pure-Rust** (`#![deny(unsafe_code)]`, Rust `1.100.0`) **2.5D/3D layered-medium electromagnetic extraction and differentiable sensitivity engine** for RFIC passives (`IHP SG13G2`, `SKY130A`, `GF180MCU D` GDSII/OASIS), 3D JEDEC bondwires, and native **KiCad RF PCBs** (`.kicad_pcb`).

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/rustemx-banner.svg">
  <img src="assets/rustemx-banner.gif" alt="RustEMX pipeline from GDSII, bondwires, and KiCad RF PCBs through stratified Green's function PEEC/MPIE solvers and reciprocal adjoints to passive Touchstone S-parameters and SPICE macromodels" width="1200">
</picture>

## Headline Verified Results (Apple M6 · Same-Host · 2026-12-07)

All results below are backed by machine-readable Apple M6 receipts (`docs/benchmarks/rustemx-apple-m6-20261207.json` and `examples/ihp_28ghz_lna_rsi/evolved/signoff_receipt.json`) with explicit **CPU (`0% GPU`) vs. Apple M6 Metal GPU** attribution:

- **43–59 ms IC, Bondwire & 4-Layer KiCad PCB Extraction (`0% GPU / 100% CPU`)**: **`845×–3,757×` faster** than same-host black-box **AWS Palace v0.20.0 Order-2** 3D FEM (`53.3–167.9 s`) across evolved 28 GHz IHP SG13G2 inductors (`L_b`, `L_c`, `L_e`, `ΔS21 = 0.012–0.020`), 3D gold bondwire (`ΔS21 = 0.0298`), and 4-layer RO4350B KiCad GCPW launch (`0` `kicad-cli pcb drc` violations & `0` unconnected).
- **`0.08%` / `0.95%` IC Inductor Parity (`0% GPU`)**: `ihp_ind_1turn_oct` (`0.2719` vs `0.2721 nH`, `max |ΔS| = 0.0070 ≤ 20 GHz`, `54.2 ms`) and `ihp_ind_3turn_oct` (`2.5616` vs `2.5861 nH`, `180.0 ms`); 10 mm 50 Ω RO4350B GCPW + 18 vias (`1–40 GHz`, `9` pts, `Nb = 2,133`) solves in **`2.52 s` (`81.2×`** vs Palace Order-2 `204.8 s`).
- **Apple M6 Metal GPU Blocked Complex LU (`1.89×` vs 12T CPU)**: For dense single-frequency systems (`gcpw_50ohm_ro4350b`, `40 GHz`, `Nb = 2,133`), Apple M6 Metal blocked complex Schur-complement LU + `f64` iterative refinement finishes in **`411.3 ms`** vs `777.9 ms` CPU (`1.89×` speedup, `max |ΔS| = 1.00e-15`).
- **Zero-Extra-LU Reciprocal Adjoints & 28 GHz SiGe LNA RSI**: Analytical gradients match central finite differences to **`< 1e-6`** (`< 15%` overhead for 20 parameters) and chain with **`RustSpice --sp-adjoint`** (`2.41e-7` error) to close **106 full EM+SPICE design iterations in `100.04 s`** (`0.94 s/iter`):
  - **Baseline → Evolved (`28 GHz`)**: `S21`: `5.98 → 15.71 dB`, `S11`: `-2.89 → -20.01 dB`, `S22`: `-6.17 → -22.24 dB`, `NF`: `3.90 → 2.24 dB`, `K_min(1–61 GHz) = 32.31`, `0` KLayout IHP DRC, `0` KiCad PCB DRC.
  - **Black-Box External Signoff (`AWS Palace Order-2 + ngspice-47 + unmodified IHP cornerHBT.lib / vbic_1p3_5t.osdi`)**: `S21 = 15.31 dB` (**`|ΔS21| = 0.396 dB`**), `NF = 2.27 dB` (**`|ΔNF| = 0.026 dB`**); `Palace + RustSpice` vs `Palace + ngspice-47` matches to **`0.006 dB` `S21`** and **`0.024 dB` `NF`**.
- **Bit-Exact Parallel Determinism**: `1T == 4T == 12T == --device cpu` produce identical Touchstone SHA-256 hashes (`24ac585b...`, `4.26×` thread scaling on 30-pt sweep).

## Documentation Guide

- **[Architecture & Crate Graph](architecture.md)** — Workspace layout (`rustemx-stack`, `rustemx-geom`, `rustemx-frontends`, `rustemx-network`, `rustemx-solver`, `rustemx-cli`) and `RustEDA-Common` / `RustSpice` / `RustLayout` interfaces.
- **[EM Physics & Numerical Methods](physics.md)** — Stratified Sommerfeld/DCIM Green's functions, Djordjevic-Sarkar dispersion, Huray Snowball roughness, PEEC vs. Full-Wave MPIE/MoM, AFS, Vector Fitting, and reciprocal adjoints.
- **[Native KiCad RF PCB Extraction](kicad.md)** — S-expression parser, ROI halo cropping, pad deduplication, antipad holes, `kicad-cli pcb drc` qualification, and lossless back-annotation.
- **[CLI Reference](cli.md)** — Unified `rustemx` subcommands (`solve`, `adjoint`, `calibrate`, `fit`, `cascade`, `inspect`, `backannotate`, `verify-s`) and `rusteda.v1` JSON contracts.
- **[Apple M6 Benchmarks & 28 GHz LNA RSI](benchmarks.md)** — Complete same-host Apple M6 tables, Metal GPU vs. CPU breakdown, and black-box Palace/ngspice-47 signoff receipts.

## v0.1 Qualification Scope, Known Limits & v0.2 Roadmap

RustEMX v0.1 is certified for fast RFIC inductor/transformer/MIM-cap extraction, 3D bondwire modeling, native KiCad RF launch extraction/back-annotation, and closed-loop differentiable EM+SPICE optimization, with the following documented engineering boundaries:

- **Thick-metal high-frequency Q & SRF**: Zero-thickness surface sheets match IC inductance to **`0.08%–0.95%`**, but overpredict high-frequency peak Q and SRF on thick `TopMetal2` spirals (`ihp_ind_1turn_oct` Q `+18.1%`; `ihp_ind_3turn_oct` Q `+30.8%`, SRF `+20.4%`) and underpredict `28–55 GHz` proximity resistance (`16%–37%`). In the v0.1 28 GHz LNA RSI showcase, collector tank damping was correspondingly bounded (`r_damp ≤ 380 Ω`).
- **Electrically long distributed lines & phase velocity**: Against AWS Palace WavePorts, v0.1 exhibits `7°–29°` phase dispersion on electrically long distributed PCB/CPW lines (`10 mm` RO4350B microstrip/GCPW, 4L via transition, and `110 GHz` CPW). Use external 3D FEM (`AWS Palace`) for phase-critical distributed filters or couplers in v0.1.
- **Large-board `pFFT` & GPU batching**: `pFFT` is verified for operator parity and `O(N log N)` scaling, while dense CPU/Metal LU (`Nb ≥ 768` GPU dispatch) remains the production solver for `Nb ≤ 3,000` meshes.
- **v0.2 Development Tracks**: 3D finite-thickness metal sidewalls & volumetric eddy/proximity loss; conformal RWG/rooftop MPIE + modal WavePort SOC de-embedding; stratified multi-layer `pFFT` + batched Metal GPU acceleration (`10k–50k` unknowns); and algebraic Hamiltonian Vector Fitting passivity + real VNA/foundry silicon Sim-to-Real calibration.
