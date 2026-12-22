# RustEMS Architecture

**RustEMS** is a Rust (`#![deny(unsafe_code)]`, Rust `1.100.0`, edition `2024`) **2.5D/3D layered-medium electromagnetic extraction and differentiable sensitivity engine** for RFIC layouts (GDSII/OASIS), native KiCad 8/9/10 RF PCBs (`.kicad_pcb`), and 3D chip-on-board bondwires.

## Workspace Crate Map

```
modules/RustEMS/
├── crates/
│   ├── rustems-stack/      # Stratified stackups (IHP SG13G2, RO4350B 2L/4L), Djordjevic-Sarkar dispersion,
│   │                       # Huray snowball & Hammerstad copper roughness, surface impedance Zs(omega)
│   ├── rustems-geom/       # Exact i64 nanometer geometry, ROI cropping, 2D/3D conformal rooftop/RWG mesh,
│   │                       # chamfer-normalized antipad zones, 3D JEDEC-4 bondwires, rustems.scene.v1 schema
│   ├── rustems-frontends/  # Native GDSII/OASIS + KiCad 8/9/10 S-expression .kicad_pcb parser,
│   │                       # enclosed-pad deduplication, port resolver, lossless span-preserving backannotate
│   ├── rustems-network/    # Touchstone v1/v2 (.sNp), Redheffer star-product cascade, Reciprocity /
│   │                       # Passivity / Hilbert Causality verifier, algebraic Hamiltonian Vector Fitting
│   ├── rustems-solver/     # Tier-1 3D thick-metal PEEC (2D corner skin + Si eddy), Tier-2 conformal
│   │                       # RWG-MPIE + WavePort SOC, stratified 2D pFFT + GMRES, Apple Metal batched LU,
│   │                       # greedy AAA AFS, C1-smooth reciprocal adjoints, and L-BFGS-B calibration
│   └── rustems-cli/        # Unified rusteda.v1 CLI (`solve`, `adjoint`, `calibrate`, `inspect`, `cascade`,
│                           # `fit`, `backannotate`, `kicad-edit`, `overlay`, `verify`) with JSON receipts
├── fixtures/               # Analytical, IHP SG13G2 RFIC, Rogers RO4350B KiCad PCB, and v0.2 corpora
├── benchmarks/             # Quiet-host Apple M6 benchmark campaigns & black-box AWS Palace referee runners
└── examples/
    ├── ihp_28ghz_lna_rsi/  # Unconstrained 28 GHz IHP SG13G2 SiGe LNA + Bondwire + 4L KiCad PCB gradient co-design
    ├── kicad_28ghz_bpf_rsi/# Native 28 GHz KiCad .kicad_pcb coupled-line BPF closed-loop gradient co-design
    └── sim2real_ihp_vna/   # Bounded L-BFGS-B simulated-corner stackup calibration against corner 3D FEM
```

## End-to-End Dataflow

```mermaid
flowchart LR
    A["GDSII / OASIS\nKiCad .kicad_pcb\n3D Bondwires"] --> B["rustems-frontends\nExact i64 nm Parse\nROI Crop & Pad Dedup"]
    B --> C["rustems-geom\nConformal RWG / Rooftop\n& 3D Thick-Metal Mesh"]
    S["rustems-stack\nStratified Stackup\nDjordjevic-Sarkar + Huray"] --> D
    C --> D["rustems-solver\n3D PEEC / RWG-MPIE\n2D pFFT · AAA AFS · Metal"]
    D --> E["Reciprocal Adjoint\nZero Extra LU Factorizations\ndS/dp · dL/dp · dQ/dp · dZ0/dp"]
    D --> F["rustems-network\nTouchstone .sNp\nHamiltonian Passive VF .sp"]
    E --> G["RustSpice Co-Simulation\n.sp + NYQUIST-TWISS NF +\nExact dS_LNA / dY_EM"]
    F --> G
```

## Core Engineering Invariants

1. **Deterministic Exact Integer Geometry**: All 2D/3D layout coordinates are ingested and stored on an exact `i64` nanometer (`1 nm` DBU) grid (`rustems-geom`) prior to conversion to SI meters (`f64`) at assembly time.
2. **Bit-Exact CPU Parallelism & Verified Metal Parity**: `1T == 4T == 12T == cpu` produce bit-identical Touchstone `.sNp` and JSON SHA-256 hashes across PEEC, dense RWG-MPIE, and stratified 2D `pFFT`. Apple M6 Metal GPU batched complex LU (`N ≥ 1,500`, `batch = 8`) matches `8T` CPU `faer` to `3.40e-14` while reporting honest `gpu_used` and `gpu_kernel_attribution` metadata in every `rusteda.v1` JSON envelope.
3. **Hard Physical Verification**: Every `solve`, `cascade`, and `fit` output is verified against Reciprocity (`||S - S^T||_inf < 1e-6`), Passivity (`sigma_max(S) <= 1 + 1e-7`, plus algebraic Hamiltonian `imag_eig_count == 0` for Vector Fitting), and Broadband Hilbert Causality.
4. **Zero-Safety-Escape Rust**: Every crate in `modules/RustEMS` enforces `#![deny(unsafe_code)]` with zero external runtime C++/Python binaries required.
