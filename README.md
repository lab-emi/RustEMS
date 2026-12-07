<p align="center">
  <img src="docs/assets/rustemx-wordmark.svg" alt="RustEMX — Differentiable 2.5D/3D EM &amp; RF PCB extraction" width="360">
</p>

<p align="center">
  <strong>Clean-room, 100% pure-Rust differentiable 2.5D/3D layered-medium EM extraction engine for RFICs (GDSII/OASIS), native KiCad RF PCBs (<code>.kicad_pcb</code>), and 3D bondwires.</strong><br>
  43–59 ms IC &amp; KiCad PCB extraction (81×–3,757× vs same-host AWS Palace Order-2 · 0% GPU) · 1.89× Metal GPU dense LU (1e-15 parity) · 106-iter 28 GHz SiGe LNA closed-loop adjoint RSI in 100 s (|ΔS21| = 0.396 dB vs Palace + ngspice-47)<br><br>
  <a href="https://lab-emi.github.io/RustEDA/modules/rustemx/">Documentation</a> ·
  <a href="https://github.com/lab-emi/RustEDA">RustEDA Suite</a> ·
  <a href="docs/benchmarks.md">Apple M6 Benchmarks</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/physics.md">EM Physics</a> ·
  <a href="docs/kicad.md">KiCad RF PCBs</a> ·
  <a href="docs/cli.md">CLI Guide</a> ·
  <a href="LICENSE">Apache-2.0</a>
</p>

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/rustemx-banner.svg">
  <img src="docs/assets/rustemx-banner.gif" alt="RustEMX pipeline: GDSII IC passives, 3D bondwires, and native KiCad RF PCBs feed stratified Green's function PEEC/MPIE solvers and reciprocal adjoints to emit passive Touchstone S-parameters, Vector-Fitted SPICE subcircuits, and layout overlays" width="1200">
</picture>

## Why RustEMX

Legacy RFIC and mmWave PCB electromagnetic workflows either lock engineers into proprietary planar MoM solvers or run 3D tetrahedral FEM jobs taking minutes per geometry without analytical gradients or native KiCad PCB ingestion. **RustEMX** builds a clean-room, **100% pure-Rust** (`#![deny(unsafe_code)]`, Rust `1.100.0`, zero external runtime libraries) electromagnetic extractor combining **stratified-substrate PEEC**, **full-wave retarded Michalski-Mosig MPIE/MoM + Adaptive Frequency Sampling (AFS)**, **strictly passive Gustavsen Vector Fitting**, and **zero-extra-LU reciprocal adjoint sensitivities** across on-chip silicon (`IHP SG13G2`, `SKY130A`, `GF180MCU D`), 3D JEDEC bondwires, and native multi-layer **KiCad RF PCBs** (`.kicad_pcb` with Djordjevic-Sarkar dispersion and Huray Snowball roughness).

| Benchmark (Apple M6 · 12 Cores · Same-Host LLVM Release) | Compute / GPU | RustEMX | Same-Host Referee (`AWS Palace v0.20`) | Speedup & Accuracy |
| --- | :---: | ---: | ---: | --- |
| **IHP SG13G2 1-turn oct inductor** (`ihp_ind_1turn_oct`, `1–40 GHz`) | **CPU (0% GPU)** | **54.2 ms** | Palace Order-1 | **`0.08%`** L err (`0.2719` vs `0.2721 nH`), `max \|ΔS\| = 0.0070` (`≤20 GHz`) |
| **IHP SG13G2 LNA inductors** (`L_b`, `L_c`, `L_e`, `1–55 GHz`) | **CPU (0% GPU)** | **43.0–49.2 ms** | Palace Order-2 (`112.3–167.9 s`) | **`2,433×–3,757×`**, `ΔS21 = 0.012–0.020`, `0` KLayout IHP DRC |
| **IHP SG13G2 4-port 1:1 Balun & RF MIM Cap** (`1–60 GHz`) | **CPU (0% GPU)** | **140.0 / 154.4 ms** | Palace Order-1 (`7.50 / 7.85 s`) | **`50.8×–53.6×`**, reciprocal `< 1e-13`, passive `σ_max < 1` |
| **3D JEDEC-4 Gold Bondwire** (`1–55 GHz`) | **CPU (0% GPU)** | **59.2 ms** | Palace Order-2 (`55.3 s`) | **`933×`**, `ΔS21 = 0.0298 @ 28 GHz` |
| **4-Layer KiCad RO4350B GCPW Launch** (`.kicad_pcb`, `1–55 GHz`) | **CPU (0% GPU)** | **58.7 ms** | Palace Order-2 (`53.3 s`) | **`908×`**, `0` `kicad-cli pcb drc` violations & `0` unconnected |
| **10 mm 50 Ω RO4350B GCPW + 18 Vias** (`9 pts`, `1–40 GHz`, `Nb = 2,133`) | **CPU (0% GPU)** | **2.52 s** | Palace Order-2 (`204.8 s`) | **`81.2×`**, passive & causal across `1–40 GHz` |
| **Dense Complex LU (`gcpw_50ohm_ro4350b`, `40 GHz`, `Nb = 2,133`)** | **Apple M6 Metal GPU** | **411.3 ms** | `777.9 ms` (12T CPU) | **`1.89×` vs 12T CPU**, `max \|ΔS\| = 1.00e-15` (blocked LU + f64 refinement) |
| **201-pt Broadband Microstrip AFS Sweep** (`1–40 GHz`) | **CPU (0% GPU)** | **217.1 ms** | `18` adaptive solves | Reciprocal `0.0`, passive `σ_max = 0.9989`, causal PASS |
| **28 GHz IHP SG13G2 LNA Closed-Loop Adjoint RSI** (`106` iters) | **CPU (0% GPU)** | **100.04 s** (`0.94 s/iter`) | Palace Order-2 + `ngspice-47` | **`S21 = 15.71` vs `15.31 dB` (`\|ΔS21\| = 0.396 dB`)**, **`NF = 2.24` vs `2.27 dB` (`\|ΔNF\| = 0.026 dB`)** |

## Core Capabilities

- **Multi-Domain Native Frontends (`rustemx-frontends`)**: Native clean-room **GDSII / `.gds.gz`** importer (IHP SG13G2, SKY130A, GF180MCU D), native **KiCad 7/8/9 S-expression `.kicad_pcb`** parser with arc tessellation, zone/antipad clearance holes, pad-stack deduplication, ROI halo cropping, and **lossless span-preserving `.kicad_pcb` back-annotation** (plus `0`-violation `kicad-cli pcb drc` qualification), and 3D cubic-Bézier **JEDEC bondwire** arches.
- **Exact Stratified-Substrate Physics (`rustemx-stack`, `rustemx-solver`)**: Multi-layer spectral-domain Sommerfeld/DCIM Green's functions with lossy silicon eddy-current + substrate capacitance, **Djordjevic-Sarkar** causal dielectric dispersion, **Huray Snowball** / Hammerstad copper roughness, exact vertical lumped-port sheet inductance, port-aligned return-bar discretization, **Tier-1 PEEC**, **Tier-2 Full-Wave Retarded MPIE/MoM** with **AFS**, and **pFFT** matrix-vector scaling.
- **Differentiable Reciprocal Adjoints & Sim-to-Real Calibration (`rustemx adjoint`, `rustemx calibrate`)**: Exact complex-symmetric bilinear contraction (`∂Z/∂θ` with **zero extra LU factorizations**), verified to **`< 1e-6` relative error** vs central finite differences across geometric, bondwire, and stackup parameters (`< 15%` overhead for 20 simultaneous parameters), chaining seamlessly with **`RustSpice --sp-adjoint`** (`2.41e-7` chained LNA gradient parity).
- **Guaranteed Network Integrity & Vector Fitting (`rustemx-network`)**: Touchstone v1.1/v2.0 (`.sNp`), Redheffer star-product and nodal-Y cascades, strict reciprocity (`< 1e-6`), passivity (`σ_max ≤ 1 + 1e-7`), and Hilbert-transform causality gates, plus passive **Gustavsen Vector Fitting** exporting broadband `.subckt` SPICE macromodels (`rustemx fit`).
- **Unified `--device auto` & Determinism**: Shares `RustEDA-Common`'s `--device <auto|cpu|gpu|metal|cuda>` contract (safe CPU fallback when no GPU is present). Multi-frequency sweeps run bit-identically across `1T / 4T / 12T / cpu` (`SHA-256` identical); large single-frequency dense systems (`Nb ≥ 768`) offload blocked complex Schur-complement LU + `f64` iterative refinement to Apple M6 Metal GPU (`1.89×` speedup at `1e-15` parity).

## Quick Start

```sh
# Build LLVM release binary (Rust 1.100+, zero unsafe code)
cargo build --release --bin rustemx

# Extract broadband Touchstone S-parameters + RustLayout current overlay from IHP SG13G2 GDSII
target/release/rustemx solve fixtures/ic/ihp_ind_1turn_oct.gds \
  --stackup ihp-sg13g2 --ports fixtures/ic/ihp_ind_1turn_oct.ports.json \
  --tier full-wave --f-start-ghz 1 --f-stop-ghz 40 --points 40 --afs \
  --out ind.s2p --out-overlay ind_j.overlay.json --format json

# Extract a native 4-layer KiCad RF PCB launch + Vector-Fitted passive SPICE subcircuit
target/release/rustemx solve examples/ihp_28ghz_lna_rsi/evolved/lna_launch_ro4350b.kicad_pcb \
  --stackup examples/ihp_28ghz_lna_rsi/ro4350b_4l_rf_top.json \
  --ports examples/ihp_28ghz_lna_rsi/evolved/lna_launch_ro4350b.ports.json \
  --roi-halo-um 1000 --tier full-wave --f-start-ghz 1 --f-stop-ghz 55 --points 21 \
  --out launch.s2p --out-spice launch_vf.sp --format json

# Compute exact analytical adjoint sensitivities & verify against central finite differences
target/release/rustemx adjoint scene.json --params params.json --verify-fd --out grads.json --format json

# Run the end-to-end 28 GHz IHP SG13G2 LNA + Bondwire + 4L KiCad PCB RSI & external signoff
python3 examples/ihp_28ghz_lna_rsi/run_rsi.py --iters 100
python3 examples/ihp_28ghz_lna_rsi/signoff_external.py --order 2
```

See [Architecture](docs/architecture.md), [EM Physics](docs/physics.md), [KiCad RF PCB Guide](docs/kicad.md), [CLI Reference](docs/cli.md), and [Apple M6 Benchmarks](docs/benchmarks.md).

## Scope, v0.1 Known Limits & v0.2 Roadmap

- **Planar & 2.5D/3D layered structures**: Designed for RFIC passives (spirals, transformers, baluns, MIM caps, CPWs), 3D bondwire arches, and multi-layer RF PCBs (microstrips, GCPWs, via transitions, launches). Arbitrary 3D coaxial connectors (such as 2.92 mm end-launch receptacles) are imported as pre-characterized Touchstone blocks and cascaded via `rustemx cascade` or `RustSpice`.
- **v0.1 Thick-metal high-frequency Q / SRF & distributed phase limits**: While v0.1 matches low-to-mid-band IC inductance to **`0.08%–0.95%`** and closes the 28 GHz LNA signoff to **`|ΔS21| = 0.396 dB`**, its zero-thickness sheet-surface formulation currently overpredicts multi-turn/thick-metal peak Q and SRF (`ihp_ind_1turn_oct` Q `+18.1%`; `ihp_ind_3turn_oct` Q `+30.8%`, SRF `+20.4%`) and exhibits `7°–29°` distributed phase dispersion against AWS Palace WavePorts on electrically long PCB/CPW lines (`10 mm` RO4350B microstrip/GCPW, `4L` via transition, and `110 GHz` CPW). In the v0.1 LNA RSI showcase, collector tank damping was therefore bounded (`r_damp ≤ 380 Ω`).
- **v0.1 Large-board scaling & Sim-to-Real scope**: `pFFT` is verified for operator parity and `O(N log N)` scaling on synthetic/medium benchmarks, while dense direct LU (CPU multi-freq / Apple Metal GPU single-freq for `Nb ≥ 768`) remains the default production solver for `Nb ≤ 3,000`. v0.1 Sim-to-Real calibration is validated on synthetic hidden-parameter recovery rather than measured VNA/foundry silicon datasets.
- **v0.2 Roadmap**: (1) 3D finite-thickness metal sidewall discretization & exact volumetric proximity/eddy loss; (2) conformal RWG/rooftop MPIE with modal WavePort SOC de-embedding & hybrid thick-dielectric DCIM; (3) stratified multi-layer `pFFT` + batched Metal GPU solver for `10k–50k`-unknown KiCad boards; and (4) algebraic Hamiltonian passivity enforcement for Vector Fitting plus public VNA/foundry silicon calibration and unconstrained high-Q LNA / 28 GHz KiCad filter RSI.
- **External signoff**: All accuracy claims are audited against native black-box **AWS Palace v0.20.0** (3D FEM), **KLayout 0.30.13** (IHP SG13G2 DRC), **KiCad 9 `kicad-cli pcb drc`**, and **`ngspice-47` + OpenVAF OSDI**. Use external 3D FEM referees for final non-planar package/connector or phase-critical distributed tapeout signoff.

## License

Apache-2.0 — see [LICENSE](LICENSE). External referees (AWS Palace, Gmsh, KLayout, KiCad, ngspice) and open PDK rules retain their own licenses and are invoked strictly as black-box binaries.
