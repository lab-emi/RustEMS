<p align="center">
  <img src="docs/assets/rustems-wordmark.svg" alt="RustEMS — Differentiable 2.5D/3D EM &amp; RF PCB extraction" width="360">
</p>

<p align="center">
  <strong>Clean-room, 100% pure-Rust differentiable 2.5D/3D layered-medium EM extraction engine for RFICs (GDSII/OASIS), native KiCad RF PCBs (<code>.kicad_pcb</code>), and 3D bondwires.</strong><br>
  <strong>v0.2</strong>: 3D thick-metal PEEC (<code>0.11%–0.67%</code> L · <code>1.23%</code> Q / <code>-0.46%</code> SRF on 3T solid vs 3D Palace O2 · <code>806×–7,767×</code> IC · 0% GPU) · Conformal RWG-MPIE (<code>0.16°–1.69°</code> tline/CPW, <code>3.15°</code> coupler) · 16-port 12k-unk pFFT (<code>9.52 s</code>, <code>1.02 GiB</code>) · live <code>2.52×–3.28×</code> Metal LU (vs 8T CPU, <code>3.4e-14</code>) · 28 GHz LNA &amp; KiCad BPF RSI<br><br>
  <a href="https://lab-emi.github.io/RustEDA/modules/rustems/">Documentation</a> ·
  <a href="https://github.com/lab-emi/RustEDA">RustEDA Suite</a> ·
  <a href="docs/benchmarks.md">Apple M6 v0.2 Benchmarks</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/physics.md">EM Physics</a> ·
  <a href="docs/kicad.md">KiCad RF PCBs</a> ·
  <a href="docs/cli.md">CLI Guide</a> ·
  <a href="LICENSE">Apache-2.0</a>
</p>

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/rustems-banner.svg">
  <img src="docs/assets/rustems-banner.gif" alt="RustEMS pipeline: GDSII IC passives, 3D bondwires, and native KiCad RF PCBs feed stratified Green's function 3D PEEC / conformal RWG-MPIE / pFFT solvers and reciprocal adjoints to emit passive Touchstone S-parameters, Hamiltonian Vector-Fitted SPICE subcircuits, and layout overlays" width="1200">
</picture>

## Why RustEMS

Legacy RFIC and mmWave PCB electromagnetic workflows either lock engineers into proprietary planar MoM solvers or run 3D tetrahedral FEM jobs taking minutes to hours per geometry without analytical gradients or native KiCad PCB ingestion. **RustEMS v0.2** is a clean-room, **100% pure-Rust** (`#![deny(unsafe_code)]`, LLVM Rust `1.100.0`, zero external runtime libraries) electromagnetic extractor combining **3D thick-metal PEEC + 2D corner-skin filaments**, **conformal RWG/rooftop full-wave Michalski-Mosig MPIE + modal WavePort SOC de-embedding**, **stratified multi-layer 2D `pFFT` + greedy AAA Adaptive Frequency Sampling (AFS)**, **algebraic Hamiltonian-passive Gustavsen Vector Fitting**, **Apple Silicon Metal GPU batched complex LU**, and **zero-extra-LU C1-smooth reciprocal adjoints** across on-chip silicon (`IHP SG13G2`, `SKY130A`, `GF180MCU D`), 3D JEDEC bondwires, and native multi-layer **KiCad 8/9/10 RF PCBs** (`.kicad_pcb` with Djordjevic-Sarkar dispersion and Huray Snowball roughness).

| Benchmark (Apple M6 · 12 Cores · Same-Host LLVM `1.100.0` Release, 2026-12-22) | Compute / GPU | RustEMS v0.2 | Stored Referee (`AWS Palace v0.20` O2) | Speedup &amp; Accuracy |
| --- | :---: | ---: | ---: | --- |
| **IHP SG13G2 1T / 3T / PGS spirals** (`1–40` / `1–30 GHz`) | **CPU (0% GPU)** | **54.9 / 270.4 / 1,817 ms** | 3D Palace O2 (`2,100–4,623 s`, 3 MPI ranks) | **`2,544×–7,767×`**, `L` `0.11%–0.36%`, 3T solid **`Q` `+1.23%` / `SRF` `-0.46%`**, PGS **`Q` `+3.66%`** *(1T: `+0.70%` `3d-si` / `+19.2%` `3d-solid`)* |
| **IHP SG13G2 LNA spirals** (`L_b`, `L_c`, `L_e`, `1–55 GHz`) | **CPU (0% GPU)** | **61.2–90.4 ms** | 3D-Solid Palace O2 (`132.6–303.2 s`, 4 ranks) | **`1,467×–3,885×`**, **`ΔS21 = 0.0006–0.0015 @ 28 GHz`**, `0/0/0` KLayout IHP DRC |
| **Distributed microstrip &amp; 110 GHz IC CPW/MS** (`RWG-MPIE`) | **CPU (0% GPU)** | **3.15–9.71 s** | 3D Palace O2 (`482–1,886 s`, 3 ranks) | **`153×–194×`**, **`0.16°–1.69°` phase error** (`≤60 GHz`), `0.84°` @ `110 GHz`, `1.24%` `Z0` |
| **28 GHz KiCad 4-port branch-line coupler** (`.kicad_pcb`, `20–36 GHz`) | **CPU (0% GPU)** | **4.95 s** | 3D Palace O2 (`277.8 s`, 3 ranks) | **`56.1×`**, **`0.28 dB`** amp bal., **`0.74°`** quad. err, **`3.15°`** max phase, `max \|ΔS\| = 0.0358` |
| **16-port 4L KiCad Quad SerDes Bus** (`Nb = 12,188–14,302`, `pFFT`) | **CPU (0% GPU)** | **9.52 s** (5 GHz) · **39.63 s** (51-pt AFS) | Stratified 2D `pFFT` + FGMRES | **`1.02–1.11 GiB` peak RSS**, adj-lane xtalk `ΔS = 0.0092` vs sheet Palace O2, passive `σ_max < 1` |
| **Live Batched Complex LU (`N = 1,536–2,560`, `batch = 8`)** | **Apple M6 Metal GPU** | **123.7–411.1 ms** | `311.9–1,349.7 ms` (**`8T`** CPU baseline) | **`2.52×–3.28×` vs `8T` CPU**, **`max rel err = 3.40e-14`** (simdgroup LU + f64 refinement) |
| **201-pt Greedy AAA AFS** (`ihp_ind_1turn` / 4L KiCad launch) | **CPU (0% GPU)** | **1.28 s** (`8` solves) · **3.10 s** (`13` solves) | `201`-pt broadband sweeps | Passive &amp; reciprocal (`1–40 GHz`); note two slower cases miss `< 1.5 / 5.0 s` budgets (`ihp_tline` `2.08 s`, `microstrip` `9.18 s`, 18 solves) |
| **Unconstrained 28 GHz IHP SG13G2 LNA RSI** (`106` iters) | **CPU (0% GPU)** | **181.1 s** (`1.71 s/iter`) | 3D-Solid Palace O2 + `ngspice-47` | **`S21 = 17.19` vs `17.09 dB` (`\|ΔS21\| = 0.106 dB`)**, **`NF = 2.17` vs `2.23 dB` (`\|ΔNF\| = 0.058 dB`)**, `0` DRC |
| **28 GHz Native KiCad `.kicad_pcb` Coupled-Line BPF RSI** (`52` iters) | **CPU (0% GPU)** | **155.0 s** (`2.98 s/iter`) | 3D Palace O2 (`1,439.5 s`) + `RustSpice` | `f0 = 27.98` vs `27.78 GHz` (`\|Δf0\| = 0.208 GHz`), **`IL = 1.45` vs `1.41 dB` (`\|ΔS21\| = 0.034 dB`)**, `0/0` KiCad DRC |

## Core Capabilities (v0.2)

- **Multi-Domain Native Frontends (`rustems-frontends`)**: Clean-room **GDSII / `.gds.gz`** importer (`IHP SG13G2`, `SKY130A`, `GF180MCU D`), native **KiCad 8/9/10 S-expression `.kicad_pcb`** parser with arc tessellation, chamfer-normalized filled-zone antipads, pad-stack deduplication, ROI halo cropping, **lossless span-preserving `.kicad_pcb` back-annotation** (`rustems backannotate`), and 3D cubic-Bézier **JEDEC bondwire** arches (`0`-violation `kicad-cli pcb drc` qualification on KiCad `10.0.8`).
- **Signoff-Grade 3D PEEC, Conformal RWG-MPIE & Stratified 2D `pFFT` (`rustems-stack`, `rustems-solver`)**:
  - **Tier-1 3D Thick-Metal PEEC**: Finite-thickness 3D surface panels (bottom + top + sidewalls via exact equipotential Schur complement), 2D `(5×2)` volumetric corner-skin & proximity filaments, and Sommerfeld lossy-silicon eddy-current loss (`Im(G_A^xx)`), slashing multi-turn IC inductor Q/SRF error from `30.8% / 20.4%` (v0.1) to **`+1.23% / -0.46%`** on 3T `3d-solid`.
  - **Tier-2 Conformal RWG/Rooftop MPIE + Modal WavePort SOC**: Exact Michalski-Mosig stratified full-wave Green's functions (`G_A^xx`, `G_A^zz`, `G_q`) with hybrid thick-dielectric DCIM, **Djordjevic-Sarkar** causal dispersion, **Huray Snowball** roughness, and Short-Open Calibration (SOC) modal WavePort de-embedding (`0.16°–1.69°` phase accuracy through `60–110 GHz`; `3.15°` max phase on the 4-port branch-line coupler).
  - **Stratified Multi-Layer 2D `pFFT` + Greedy AAA AFS**: Exact 2D FFT per `(z_i, z_j)` layer pair with near-field precorrection + block-Jacobi GMRES (`8.58e-5` parity vs dense LU on the `4,234`-unknown `dense_vs_pfft_3k` benchmark; note higher-frequency `20–40 GHz` structures can reach `3.6e-4–8.8e-3`), scaling to **16-port, `12,188–14,302`-unknown 4L KiCad boards in `1.02–1.11 GiB` RSS**, paired with greedy Nakatsukasa-Sète-Trefethen AAA AFS.
- **Differentiable C1-Smooth Adjoints &amp; Sim-to-Real Calibration (`rustems adjoint`, `rustems calibrate`)**: Zero-factorization complex-symmetric bilinear contraction across BOTH PEEC and RWG-MPIE (`< 1e-5` FD parity across geometric, bondwire, and stackup parameters, including exact snapped-displacement mixed-angle `shape_width` derivatives; the `8.4%` 20-param overhead figure applies to the RWG solver, while PEEC remesh-adjoint runs incur higher per-parameter assembly overhead), chaining with **`RustSpice --sp-adjoint`** (`2.63e-7` LNA gradient parity) and bounded L-BFGS-B Sim-to-Real stackup calibration (`11` iters, `9.58 s`, **`-75.4%`** blind holdout RMS reduction against 3D Palace corner measurements).
- **Algebraic Hamiltonian-Passive Vector Fitting (`rustems-network`, `rustems fit`)**: True algebraic Hamiltonian eigenvalue passivity enforcement guaranteeing **`imag_eig_count == 0`** across $\omega \in [0, \infty)$ (`11/11` IC/PCB benchmarks `-50.9` to `-78.7 dB` RMS, `11/11` late-time `100 ns RustSpice .tran` stable) with automatic `EMS_VF_SPARSE_GRID` overfitting protection.
- **Unified `--device auto`, Metal Batched LU &amp; Bit-Exact Determinism**: Shares `RustEDA-Common`'s `--device <auto|cpu|gpu|metal|cuda>` contract (safe CPU fallback). `1T == 4T == 12T == cpu` produce **bit-identical SHA-256 Touchstone files** across PEEC (`5.03×` scaling), dense RWG-MPIE (`4.26×`), and `pFFT` RWG-MPIE (`4.45×`), while **Apple M6 Metal GPU batched simdgroup complex LU + `f64` refinement** delivers **`2.52×–3.28×`** speedup over the `8T` CPU baseline at `3.40e-14` relative parity.

## Quick Start

```sh
# Build LLVM release binary (Rust 1.100+, zero unsafe code)
cargo build --release --bin rustems

# Extract broadband 3D thick-metal Touchstone S-parameters + current overlay from IHP SG13G2 GDSII
target/release/rustems solve fixtures/ic/ihp_ind_3turn_oct.gds \
  --stackup ihp-sg13g2 --ports fixtures/ic/ihp_ind_3turn_oct.ports.json \
  --tier peec --f-start-ghz 1 --f-stop-ghz 30 --points 11 \
  --out ind3t.s2p --out-overlay ind3t_j.overlay.json --format json --timing

# Extract a 16-port 4-layer KiCad SerDes bus via stratified 2D pFFT + AAA AFS
target/release/rustems solve fixtures/v02/kicad_4l_quad_serdes_bus.kicad_pcb \
  --stackup ro4350b-4l --ports fixtures/v02/kicad_4l_quad_serdes_bus.ports.json \
  --tier full-wave --f-start-ghz 1 --f-stop-ghz 10 --points 51 --afs \
  --out serdes.s16p --format json --timing

# Fit an algebraically Hamiltonian-passive SPICE .subckt macromodel
target/release/rustems fit ind3t.s2p --out-spice ind3t_vf.sp --format json

# Run Sim-to-Real L-BFGS-B stackup calibration against corner VNA / 3D FEM measurements
python3 examples/sim2real_ihp_vna/run_calibrate.py

# Run both end-to-end RSI showcases & black-box 3D AWS Palace Order-2 signoff
python3 examples/ihp_28ghz_lna_rsi/run_rsi.py --iters 100
python3 examples/ihp_28ghz_lna_rsi/signoff_external.py --order 2
python3 examples/kicad_28ghz_bpf_rsi/run_bpf_rsi.py --iters 52
python3 examples/kicad_28ghz_bpf_rsi/signoff_bpf.py --order 2
```

See [Architecture](docs/architecture.md), [EM Physics](docs/physics.md), [KiCad RF PCB Guide](docs/kicad.md), [CLI Reference](docs/cli.md), and [Apple M6 v0.2 Benchmarks](docs/benchmarks.md).

## Scope & Honest Qualification Boundaries

- **Planar & 2.5D/3D layered structures**: Certified across thick-metal RFIC passives (spirals, PGS inductors, symmetric center-tap coils, baluns, RF MIM caps, 110 GHz CPW/MS), 3D JEDEC bondwires, and native 2L/4L KiCad RF PCBs (microstrips, GCPWs, 28 GHz branch-line couplers, edge-coupled bandpass filters, differential via transitions, and 16-port SerDes buses). Arbitrary non-planar 3D coaxial connectors/packages are imported as Touchstone blocks and cascaded via `rustems cascade` or `RustSpice`.
- **Remaining v0.2 engineering boundaries**: On IC inductors, Q accuracy depends on the Palace metal model: `ihp_ind_3turn_oct` matches `3d-solid` to `+1.23%` (`-0.46%` SRF) and `ihp_ind_1turn_oct` matches `3d-si` to `+0.70%` (but `+19.17%` vs `3d-solid`), while 2-layer stacked symmetric coils/baluns (`ihp_ind_2turn_sym`, `ihp_xfmr_1to1_balun`) sit between `3d-si` (`-14.6%` to `-15.3%`) and `3d-solid` (`+15.9%` to `+16.2%`) while matching `L` to `0.35%–0.67%`. On 4-layer differential via pairs (`kicad_4l_diff_via_pair`), differential insertion loss matches 3D Palace O2 to `ΔSdd21 = 0.0071` through `20.5 GHz` (`0.0063 ps` skew), rising to `0.361` by `40 GHz` due to parallel-plate antipad cavity modes. Mitred meanders now preserve continuity and disconnected geometry errors explicitly; wave-port feedlines keep nominal width during `shape_width` sweeps (documented in `docs/physics.md`). Arbitrary non-planar 3D coaxial connectors/packages remain external Touchstone blocks.
- **External signoff**: All v0.2 accuracy claims are audited against native black-box **AWS Palace v0.20.0** (3D-extruded & 3D-solid Order-2 FEM), **KLayout 0.30.13** (IHP SG13G2 DRC), **KiCad 10.0.8 `kicad-cli pcb drc`**, and **`ngspice-47` + OpenVAF OSDI**.

## License

Apache-2.0 — see [LICENSE](LICENSE). External referees (AWS Palace, Gmsh, KLayout, KiCad, ngspice) and open PDK rules retain their own licenses and are invoked strictly as black-box binaries.
