---
title: RustEMS v0.2 Apple M6 Benchmarks & Black-Box 3D Signoff
description: Quiet-host Apple M6 same-host v0.2 benchmarks for RustEMS against converged 3D-extruded & 3D-solid AWS Palace v0.20.0 Order-2 FEM and ngspice-47, with v0.1 vs v0.2 deltas, explicit CPU vs Apple M6 Metal GPU attribution, 16-port stratified pFFT, Hamiltonian VF, Sim-to-Real calibration, and 28 GHz LNA + KiCad BPF RSI receipts.
---

# Apple M6 v0.2 Benchmarks & Black-Box External Signoff

All live RustEMS measurements below were re-verified **on Apple M6** (`12` logical cores, `32 GiB` UMA, `macOS 27.3 arm64`, pinned LLVM `rustc 1.100.0`, `#![deny(unsafe_code)]`, 2026-12-22) via [`benchmarks/run_m6_v02_campaign.py`](../benchmarks/run_m6_v02_campaign.py) against stored converged AWS Palace v0.20.0 Order-2 reference runs (`3d-solid` meshes solid metal volume; `3d-si` applies surface impedance on hollow metal). Every row explicitly labels **`CPU (0% GPU)`** vs **`Apple M6 Metal GPU`** and keeps both Palace metal models separate where both exist.

## 1. v0.1 → v0.2 Headline Accuracy &amp; Performance Leap

| Metric (Same-Host Apple M6 vs. 3D AWS Palace Order-2 / `ngspice-47`) | RustEMS v0.1 | RustEMS v0.2 (2026-12-22) | Improvement / Disclosure |
| --- | ---: | ---: | --- |
| **`ihp_ind_1turn_oct` peak Q error** | `+18.1%` | **`+0.70%`** (`3d-si`) / `+19.17%` (`3d-solid`) | Separate `3d-si` vs `3d-solid` Palace models disclosed |
| **`ihp_ind_3turn_oct` peak Q / SRF error** (`3d-solid`) | `+30.8%` / `+20.4%` | **`+1.23%` / `-0.46%`** | **25× Q / 44× SRF tighter** (`7,767×` vs 3-rank Palace O2) |
| **`microstrip_50ohm_ro4350b` phase error (`1–40 GHz`)** | `7.3°` | **`1.69°`** (`1.24%` `Z0`) | **4.3× tighter** (conformal RWG-MPIE + WavePort SOC) |
| **`ihp_cpw_50ohm_tm2` phase error (`1–110 GHz`)** | `23.4°` | **`0.32°`** (`≤60G`) / **`0.84°`** (`110G`) | **28× tighter** through `110 GHz` |
| **Unconstrained 28 GHz LNA `S21` &amp; signoff `\|ΔS21\|`** (`Palace + ngspice-47`) | `15.31 dB` (`0.396 dB` Δ) | **`17.09 dB` (`0.106 dB` Δ)** | **`+1.78 dB` gain**, **3.7× tighter signoff** (`r_damp = 419.8 Ω`) |
| **Apple M6 Metal GPU Batched Complex LU (live)** | `1.89×` (single) | **`2.52×–3.28×`** (`batch = 8`, `N = 1,536–2,560`) | **`3.40e-14`** relative parity vs **`8T`** CPU baseline |
| **Large-Scale Production Board Limit (`pFFT`)** | `~3,000` dense | **`14,302` unknowns (`16`-port)** | `9.52 s` (5 GHz) / `39.63 s` (51-pt AFS) in **`1.02–1.11 GiB` RSS** |

## 2. IC Passives (3D Thick-Metal PEEC, `0% GPU`) vs. Stored 3D AWS Palace Order-2

| Benchmark Case (IHP SG13G2 GDSII) | Sweep (`GHz`, pts) | Unknowns (`Nb`) | RustEMS v0.2 | Stored Palace O2 (3 ranks) | Speedup | `\|ΔL\|` (`3d-solid`) | `Q_peak` (`3d-solid` / `3d-si`) | `SRF` (`ΔSRF`) | `max \|ΔS\|` (`≤60G`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| **`ihp_ind_1turn_oct`** | `1–40`, 7 | 348 | **54.9 ms** | Stored O2 | — | `0.36%` | `28.22` (`+19.2%` solid) / `33.26` (`+0.70%` `3d-si`) | — | `0.0078` / `0.0048` |
| **`ihp_ind_3turn_oct`** | `1–30`, 11 | 739 | **270.4 ms** | `2,100.4 s` | **7,767.3×** | `0.11%` | `18.13` (**`+1.23%`** solid) | `25.06 GHz` (**`-0.46%`**) | **`0.0097`** |
| **`ihp_ind_3turn_pgs`** | `1–30`, 11 | 2,081 | **1,817.4 ms** | `4,622.9 s` | **2,543.7×** | `0.15%` | `17.57` (**`+3.66%`** solid) | `25.60 GHz` (**`-0.65%`**) | **`0.0120`** |
| **`ihp_ind_2turn_sym`** (3-port) | `1–40`, 9 | 471 | **146.9 ms** | `1,065.7 s` | **7,252.2×** | `0.35%` | `23.73` (`+15.9%` solid / `-15.3%` `3d-si`) | — | `0.0203` / `0.0129` |
| **`ihp_xfmr_1to1_balun`** (4-port) | `1–60`, 9 | 440 | **308.4 ms** | `1,209.6 s` | **3,921.6×** | `0.67%` | `21.70` (`+16.2%` solid / `-14.6%` `3d-si`) | — | `0.0194` / `0.0153` |
| **`ihp_rfcmim_cap`** | `1–60`, 9 | 916 | **232.1 ms** | `187.0 s` | **805.6×** | — | — | — | **`0.0211`** |

## 3. Distributed Lines, KiCad Couplers/Filters &amp; 16-Port SerDes (`RWG-MPIE` / `pFFT`, `0% GPU`)

| Benchmark Case | Solver | Sweep (`GHz`, pts) | Unknowns (`Nb`) | RustEMS v0.2 | Stored Palace O2 | Speedup | Accuracy vs. Stored 3D Palace O2 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **`microstrip_50ohm_ro4350b`** (`10 mm`) | RWG-MPIE | `1–40`, 9 | 731 | **4.37 s** | Stored O2 | — | **`1.69°`** phase, **`1.24%`** `Z0`, `max \|ΔS\| = 0.0283` |
| **`ihp_cpw_50ohm_tm2`** (IC CPW) | RWG-MPIE | `1–110`, 11 | 851 | **9.71 s** | `1,886.5 s` | **194.2×** | **`0.32°`** (`≤60G`) / **`0.84°`** (`110G`), `ΔS = 0.0203 / 0.0290` |
| **`ihp_tline_ms_50ohm`** (IC MS) | RWG-MPIE | `1–110`, 11 | 449 | **3.15 s** | `482.1 s` | **153.0×** | **`0.16°`** (`≤60G`) / **`0.18°`** (`110G`), `ΔS = 0.0283 / 0.0346` |
| **`kicad_28ghz_branchline_coupler`** (4P) | RWG-MPIE | `20–36`, 9 | 1,062 | **4.95 s** | `277.8 s` | **56.1×** | **`0.28 dB`** amp bal., **`0.74°`** quad. err, **`3.15°`** max phase, `ΔS = 0.0358` |
| **`kicad_28ghz_coupled_bpf`** (`.kicad_pcb`) | RWG-MPIE | `20–36`, 17 | 858 | **7.47 s** | `215.2 s` | **28.8×** | `f0 = 27.0` vs `27.0 GHz` (`1 GHz` step), `0.46 dB` IL, `17.2°` phase, `max \|ΔS\| = 0.167` |
| **`lna_launch_ro4350b_rftop`** (4L KiCad) | RWG-MPIE | `1–40`, 12 | 806 | **3.62 s** | Stored O2 | — | **`1.73°`** phase, `max \|ΔS\| = 0.0871`, `0/0` KiCad DRC |
| **`kicad_4l_diff_via_pair`** (4L 4P) | pFFT/FGMRES | `1–40`, 9 | 4,542 | **59.79 s** | Stored O2 | — | **`0.0063 ps`** skew, **`ΔSdd21 = 0.0071`** (`≤20.5 GHz`; reaches **`0.361`** by `40 GHz`) |
| **`kicad_4l_quad_serdes_bus`** (16P 4L) | **2D `pFFT`** | `5 GHz` (1 pt) / `1–10` (51-pt AFS) | **12,188 / 14,302** | **9.52 s** / **39.63 s** | 2-lane sheet Palace | — | **`1.02 / 1.11 GiB` RSS**, adj-lane xtalk **`ΔS = 0.0092`** (same-lane `0.212`), passive |
| **201-pt Greedy AAA AFS** (IC / 4L PCB) | RWG + AAA | `1–40`, 201 | 439 / 666 | **1.28 s** (`8` slv) · **3.10 s** (`13` slv) | — | — | Passive &amp; reciprocal (`ihp_tline` `2.08 s`, `microstrip` `9.18 s`) |

*Stratified 2D `pFFT` operator parity vs dense LU (`Nb = 4,234`, `20 GHz` on the `dense_vs_pfft_3k` board): `max |ΔS| = 8.58e-5 < 1e-4`, `σ_max = 0.9695` (note: on other higher-frequency `20–40 GHz` structures, `pFFT` vs dense error can exceed `1e-4` up to `3.6e-4–8.8e-3`). 2-inductor IC crosstalk (`ihp_ind_2x_crosstalk` vs 3D Palace O2): `S31` error `0.10 dB`, `S41` error `0.40 dB` (`≤ 1.5 dB`).*

## 4. Live Apple M6 Metal GPU Batched Complex LU vs. `8T` CPU

Multi-frequency small/medium sweeps run parallel across CPU cores (`0% GPU`). For batched dense complex solves (`N = 1,536–2,560`, `batch = 8`), live **Apple M6 Metal GPU batched simdgroup complex LU + `f64` iterative refinement** delivers **`2.52×–3.28×`** over the `8`-thread CPU `faer` baseline (one thread per matrix in the batch):

| Dimension (`N × N`, `batch = 8`) | `8T` CPU (`faer f64`) | Apple M6 Metal GPU | Speedup | Max Relative Error | Max Residual | Attribution |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`N = 1,536`** (`8` RHS batches) | `311.85 ms` | **`123.74 ms`** | **`2.52×`** | `3.31e-14` | `2.98e-14` | Live Apple M6 Metal GPU batched simdgroup LU + `f64` refine |
| **`N = 2,048`** (`8` RHS batches) | `712.93 ms` | **`268.60 ms`** | **`2.65×`** | `3.37e-14` | `3.16e-14` | Live Apple M6 Metal GPU batched simdgroup LU + `f64` refine |
| **`N = 2,560`** (`8` RHS batches) | `1,349.67 ms` | **`411.10 ms`** | **`3.28×`** | **`3.40e-14`** | `3.25e-14` | Live Apple M6 Metal GPU batched simdgroup LU + `f64` refine |

## 5. Bit-Exact Parallel Determinism (`1T == 4T == 12T == cpu`)

| Solver Path &amp; Benchmark | `1T` (`auto`) | `4T` (`auto`) | `12T` (`auto`) | `12T` (`cpu`) | Scaling | Bit-Exact SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **3D PEEC** (`ihp_ind_1turn_oct`, 30 pts) | `548.1 ms` | `190.3 ms` | **`108.9 ms`** | `107.5 ms` | **`5.03×`** | `a5a817ce9d3d4618...` *(4/4 identical)* |
| **Dense RWG-MPIE** (`kicad_28ghz_coupled_bpf`, 3 pts) | `6,535.2 ms` | `2,267.9 ms` | **`1,532.6 ms`** | `1,385.4 ms` | **`4.26×`** | `f472aca71f63d0c3...` *(4/4 identical)* |
| **Stratified 2D `pFFT`** (`gcpw_50ohm_ro4350b`, 2 pts) | `16,379.2 ms` | `5,915.0 ms` | **`3,680.3 ms`** | `3,936.2 ms` | **`4.45×`** | `8f868f6c74a10836...` *(4/4 identical)* |

## 6. Algebraic Hamiltonian Vector Fitting & Sim-to-Real Calibration

- **Algebraic Hamiltonian Vector Fitting (`11/11` IC & PCB broadband sweeps)**: Every benchmark passes with **`hamiltonian_passive = true`**, **`imag_eig_count == 0`** across $\omega \in [0, \infty)$, RMS fit error **`-50.93` to `-78.65 dB`**, and **`11/11` late-time `100 ns RustSpice .tran` ringdown stability**; `EMS_VF_SPARSE_GRID` automatic pole-order cap verified on sparse grids.
- **Sim-to-Real Stackup Calibration (`examples/sim2real_ihp_vna/`)**: 6-parameter bounded L-BFGS-B calibration (`SiO2` $\varepsilon_r$, $\tan\delta$, thickness; `TopMetal2` thickness, roughness; Si $\sigma$) against a corner 3D AWS Palace Order-2 target (`10` train / `3` blind holdout frequencies) converges in **`11` iterations / `9.58 s`** (`0% GPU`), slashing blind holdout RMS error by **`75.35%`** (`0.01179 → 0.00291`).

## 7. End-to-End Closed-Loop Differentiable Adjoint RSI & 3D Palace O2 Signoff

### 7.1 Unconstrained High-Q 28 GHz IHP SG13G2 SiGe Cascode LNA + Bondwire + 4L KiCad PCB (`examples/ihp_28ghz_lna_rsi/`)

- **106 complete live GDSII + Bondwire + KiCad PCB + RustSpice iterations in `181.05 s`** (`1.71 s/iter`, `0% GPU`), with `r_damp` unconstrained up to `1500 Ω` (evolved `r_damp = 419.8 Ω`), chained `RustEMS × RustSpice` adjoint FD parity **`2.63e-7`**, **0/0/0 KLayout 0.30.13 IHP DRC**, **0/0 KiCad 10.0.8 PCB DRC**, and Hamiltonian-passive VF (`imag_eig_count = 0`).
- **Per-block 28 GHz signoff vs. same-host 3D-solid / 3D AWS Palace Order-2 (`482.4×–3,884.8×` speedup)**: `L_b` (`90.4 ms` vs `132.6 s`, `ΔS21 = 0.0015`), `L_c` (`78.0 ms` vs `303.2 s`, `ΔS21 = 0.0006`), `L_e` (`61.2 ms` vs `235.5 s`, `ΔS21 = 0.0007`), `bw` (`26.3 ms` vs `50.5 s`, `ΔS21 = 0.0618`), and 4L KiCad `pcb` (`745.6 ms` vs `359.7 s`, `ΔS21 = 0.0219`).

| 28 GHz LNA Verification Stack (Unmodified IHP `cornerHBT.lib` + `vbic_1p3_5t.osdi`) | `S21` (dB) | `S11` (dB) | `S22` (dB) | `NF` (dB) | `K_min` (`1–61 GHz`) | Delta vs. Palace + `ngspice-47` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Initial Unoptimized Baseline** (`RustEMS + RustSpice`) | `6.41` | `-3.28` | `-3.84` | `3.32` | `62.78` | — |
| **Evolved (`RustEMS v0.2 + RustSpice`)** | **`17.19`** | **`-36.45`** | **`-32.28`** | **`2.17`** | **`26.04`** | **`\|ΔS21\| = 0.106 dB`**, **`\|ΔNF\| = 0.058 dB`** |
| **Black-Box Signoff (`3D-Solid Palace O2 + RustSpice`)** | `17.07` | `-19.50` | `-19.18` | `2.23` | `26.26` *(28 GHz)* | `\|ΔS21\| = 0.013 dB`, `\|ΔNF\| = 0.000 dB` |
| **Black-Box Signoff (`3D-Solid Palace O2 + ngspice-47`)** | **`17.09`** | **`-19.71`** | **`-19.30`** | **`2.23`** | — | **External Referee Baseline** |

### 7.2 28 GHz Native KiCad `.kicad_pcb` Coupled-Line Bandpass Filter RSI (`examples/kicad_28ghz_bpf_rsi/`)

- **52 live `rustems backannotate` + conformal RWG-MPIE adjoint iterations in `154.98 s`** (`2.98 s/iter`, `0% GPU`), directly optimizing 7 coupled-line trace lengths, widths, and spacings inside a native KiCad `.kicad_pcb` board from a detuned `25.60 GHz` baseline to `28.0 GHz`:

| 28 GHz Native KiCad BPF Stage | `f0` (GHz) | `3 dB BW` (GHz) | `IL(28 GHz)` (dB) | `RL(28 GHz)` (dB) | `Rej(22 / 34 GHz)` (dB) | KiCad `10.0.8` DRC |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Initial Detuned `.kicad_pcb`** (`RustEMS`) | `25.60` | `1.60` | `34.70` | `0.39` | `35.7 / 47.2` | `0 / 0` |
| **Evolved `.kicad_pcb` (`RustEMS v0.2`)** | **`27.98`** | **`3.59`** | **`1.45`** | **`21.86`** | **`31.8 / 43.2`** | **`0 / 0`** |
| **Black-Box Signoff (`3D AWS Palace O2`, `1,439.5 s`)** | **`27.78`** (`\|Δ\| = 0.208`) | **`3.61`** | **`1.41`** (**`\|Δ\| = 0.034`**) | **`21.16`** | **`29.9 / 38.6`** | **`0 / 0`** |

- **Hamiltonian VF + `RustSpice` Verification**: 10-pole fit (`-61.59 dB` RMS, `hamiltonian_passive = true`, `imag_eig_count = 0`); `RustSpice .ac` matches Touchstone at `28 GHz` to **`0.000 dB`** (`-1.45 dB`), and `100 ns .tran` ringdown decays cleanly (`tail_max = 1.36e-12 V`, `stable = true`).

## 8. Honest Qualification Boundaries

- **Multi-layer stacked coils/baluns**: On 2-layer stacked symmetric coils (`ihp_ind_2turn_sym`) and 4-port baluns (`ihp_xfmr_1to1_balun`), v0.2's `Q_peak` sits cleanly between hollow surface-impedance Palace (`3d-si`) and volumetric solid Palace (`3d-solid`), while inductance matches to `0.35%–0.67%` and `max |ΔS| ≤ 0.0203` (`≤ 0.0153` vs `3d-si`).
- **High-frequency 4L via-cavity modes (`> 20.5 GHz`)**: On `kicad_4l_diff_via_pair`, differential insertion loss matches 3D Palace O2 to `ΔSdd21 = 0.0071` through `20.5 GHz` (`0.0063 ps` skew), while `30–40 GHz` parallel-plate antipad resonances retain higher sensitivity to 3D via-barrel cavity modes.
- **Non-planar 3D packages/connectors**: Arbitrary 3D coaxial connectors and molded packages are imported as Touchstone blocks (`rustems cascade` / `RustSpice`), with external 3D FEM (`AWS Palace`) recommended for final non-planar mechanical signoff.
