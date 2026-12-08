# Provenance — `sim2real_ihp_vna` Sim-to-Real Calibration Target

- **Target file**: `target_corner_palace_o2.s2p`
- **Geometry**: `../../fixtures/ic/ihp_ind_1turn_oct.gds` (`../../fixtures/ic/ihp_ind_1turn_oct.ports.json`) — open-source Apache-2.0 1-turn octagonal `TopMetal2` RFIC spiral inductor in the IHP SG13G2 130 nm BiCMOS stackup.
- **Generator**: Clean-room black-box external 3D FEM referee (**AWS Palace v0.20.0**, Order-2 Nédélec curl-conforming basis functions, `--metal-mode 3d`, conformal Gmsh tetrahedral mesh) invoked strictly via CLI (`../../benchmarks/run_referee.py`).
- **Process Corner Perturbation (Hidden from Nominal Prior)**:
  A physically realistic 6-parameter silicon process-corner shift relative to the nominal `ihp-sg13g2` stackup (`nominal_stackup.json`), held blind during calibration and evaluated on out-of-band held-out frequencies:
  1. Inter-metal dielectric permittivity `SiO2.eps_r`: `4.10 -> 4.75` (`+15.9%`)
  2. Dielectric loss tangent `SiO2.tan_delta`: `0.0005 -> 0.0045`
  3. BEOL oxide height `SiO2.thickness`: `15.73 um -> 13.50 um` (`-14.2%`, shifting `TopMetal2` closer to lossy Si substrate)
  4. Top-metal thickness `TopMetal2.thickness`: `3.00 um -> 2.45 um` (`-18.3%`)
  5. Surface roughness `TopMetal2.rq_um` (Hammerstad-Jensen): `0.08 um -> 0.35 um`
  6. Silicon substrate conductivity `SiSubstrate.sigma`: `2.0 S/m (50 Ohm-cm) -> 10.0 S/m (10 Ohm-cm)` (`5x` corner shift)
- **Frequency Sweep**: `1–61 GHz` (13 linearly spaced samples at 5 GHz intervals; every 3rd interior frequency held out strictly blind from L-BFGS-B training).
- **License**: Apache-2.0 (`SPDX-License-Identifier: Apache-2.0`), 100% self-contained and freely redistributable with zero proprietary foundry measurement files or external source dependencies.
