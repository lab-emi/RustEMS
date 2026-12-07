// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Electromagnetic solvers for `RustEMX`:
//! - Tier-1 Quasi-static Full-Coupled PEEC (`DC–30 GHz` IC / `DC–5 GHz` PCB PDN)
//! - Tier-2 Full-Wave Layered-Medium MPIE/MoM with Two-Level DCIM Green's functions,
//!   pFFT/ACA H-Matrix GMRES, and Adaptive Frequency Sampling (AFS)
//! - Apple Silicon Metal GPU Ozaki-II complex dense LU/ZGEMM acceleration
//! - Analytical Adjoint geometric & stackup sensitivity engine

pub mod config;
pub mod dense_linalg;
pub mod error;
pub mod layered_green;

pub use config::{ExecutionDeviceInfo, FrequencySweep, LinearSolverMode, SolveConfig, SolverTier};
pub use dense_linalg::{
    DenseSolveResult, solve_complex_cpu, solve_complex_dense, zgemm_high_precision,
};
pub use error::{Result, SolverError};
pub use layered_green::{
    DcimExpansion, RadialGreenTable, SpectralGreen, StratifiedMedium, bessel_j0_complex,
    bessel_j0_real,
};
