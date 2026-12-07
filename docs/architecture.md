# RustEMX Architecture

**RustEMX** is a clean-room, 100% pure-Rust (`#![deny(unsafe_code)]`, Rust `1.100.0`, edition `2024`) **2.5D/3D layered-medium electromagnetic extraction and differentiable sensitivity engine** for RFIC layouts (GDSII/OASIS), native KiCad RF PCBs (`.kicad_pcb`), and 3D chip-on-board bondwires.

## Workspace Crate Map

```
modules/RustEMX/
├── crates/
│   ├── rustemx-stack/      # Stratified stackups (IHP SG13G2, RO4350B 2L/4L), Djordjevic-Sarkar dispersion,
│   │                       # Huray snowball & Hammerstad copper roughness, surface impedance Zs(omega)
│   ├── rustemx-geom/       # Exact i64 nanometer geometry, ROI cropping, 2D/3D conformal meshing,
│   │                       # 3D JEDEC-4 bondwire arches, canonical rustemx.scene.v1 schema
│   ├── rustemx-frontends/  # Native GDSII/OASIS + KiCad 8/9/10 S-expression .kicad_pcb parser,
│   │                       # enclosed-pad deduplication, port resolver, format-preserving kicad-edit
│   ├── rustemx-network/    # Touchstone v1/v2 (.sNp), Redheffer star-product cascade, Reciprocity /
│   │                       # Passivity / Hilbert Causality verifier, passive Gustavsen Vector Fitting
│   ├── rustemx-solver/     # Tier-1 PEEC, Tier-2 Full-Wave MPIE + Michalski-Mosig DCIM Sommerfeld,
│   │                       # 3D pFFT + preconditioned GMRES, Apple Metal GPU blocked LU (Ozaki-II/f64),
│   │                       # passivity-guided AFS, and zero-factorization reciprocal adjoints (dS/dp)
│   └── rustemx-cli/        # Unified rusteda.v1 CLI (`solve`, `adjoint`, `inspect`, `cascade`, `fit`,
│                           # `kicad-edit`, `overlay`, `verify`) with deterministic JSON receipts
├── fixtures/               # Analytical, IHP SG13G2 RFIC, and Rogers RO4350B KiCad PCB corpora
├── benchmarks/             # Clean-room black-box AWS Palace & openEMS referee runners
└── examples/
    └── ihp_28ghz_lna_rsi/  # Closed-loop 28 GHz IHP SG13G2 SiGe LNA + Bondwire + 4L KiCad PCB RSI
```

## End-to-End Dataflow

```mermaid
flowchart LR
    A["GDSII / OASIS\nKiCad .kicad_pcb\n3D Bondwires"] --> B["rustemx-frontends\nExact i64 nm Parse\nROI Crop & Pad Dedup"]
    B --> C["rustemx-geom\nConformal Surface +\nVia + Wire Mesh"]
    S["rustemx-stack\nStratified Stackup\nDjordjevic-Sarkar + Huray"] --> D
    C --> D["rustemx-solver\nTier-1 PEEC / Tier-2 MPIE\nDCIM · pFFT · Metal GPU"]
    D --> E["Reciprocal Adjoint\nZero Extra LU Factorizations\ndS/dp · dL/dp · dQ/dp · dZ0/dp"]
    D --> F["rustemx-network\nTouchstone .sNp\nPassivity / Causality Check\nPassive Vector Fitting .sp"]
    E --> G["RustSpice Co-Simulation\n.sp + NYQUIST-TWISS NF +\nExact dS_LNA / dY_EM"]
    F --> G
```

## Core Engineering Invariants

1. **Deterministic Exact Integer Geometry**: All 2D/3D layout coordinates are ingested and stored on an exact `i64` nanometer (`1 nm` DBU) grid (`rustemx-geom`) prior to conversion to SI meters (`f64`) at assembly time.
2. **Bit-Exact CPU Parallelism & Verified Metal Parity**: Single-threaded (`--threads 1`) and multi-threaded (`--threads 4 / 12`) CPU solves produce bit-identical Touchstone `.sNp` and JSON SHA-256 hashes. Apple Metal GPU dense solves (`Nb >= gpu_crossover`, default `768`) match CPU `faer` to `< 1e-10` while reporting honest `gpu_used` and `gpu_kernel_attribution` metadata in every `rusteda.v1` JSON envelope.
3. **Hard Physical Verification**: Every `solve`, `cascade`, and `fit` output is verified against Reciprocity (`||S - S^T||_inf < 1e-6`), Passivity (`sigma_max(S) <= 1 + 1e-7`), and Broadband Hilbert Causality.
4. **Zero-Safety-Escape Pure Rust**: Every crate in `modules/RustEMX` enforces `#![deny(unsafe_code)]` with zero external runtime C++/Python binaries required.
