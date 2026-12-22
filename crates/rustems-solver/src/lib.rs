// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Electromagnetic solvers for `RustEMS`:
//! - Tier-1 Quasi-static Full-Coupled PEEC (`DC–30 GHz` IC / `DC–5 GHz` PCB PDN)
//! - Tier-2 Full-Wave Layered-Medium MPIE/MoM with Two-Level DCIM Green's functions,
//!   pFFT/ACA H-Matrix GMRES, and Adaptive Frequency Sampling (AFS)
//! - Apple Silicon Metal GPU Ozaki-II complex dense LU/ZGEMM acceleration
//! - Analytical Adjoint geometric & stackup sensitivity engine

pub mod adjoint;
pub mod afs;
pub mod calibrate;
pub mod config;
pub mod dc;
pub mod dense_linalg;
pub mod error;
pub mod layered_green;
pub mod mpie;
pub mod peec;
pub mod pfft;
pub mod rwg_adjoint;
pub mod rwg_mpie;
pub(crate) mod rwg_pfft;
#[cfg(test)]
mod test_boards;

pub use adjoint::{
    AdjointParam, AdjointParamKind, AdjointParamSpec, AdjointSolveOutput, ComplexPair,
    FdVerificationEntry, FreqParamGradient, ParamGradientReport, WidthAxis, chain_rule_ds_from_dz,
    solve_with_adjoint, verify_adjoint_vs_fd,
};
pub use afs::{AfsResult, solve_with_afs};
pub use calibrate::{
    CalibrateConfig, CalibrateOutput, CalibrateParam, CalibrateParamSpec, CalibratedParamSummary,
    apply_scene_param, calibrate_scene, read_scene_param,
};
pub use config::{ExecutionDeviceInfo, FrequencySweep, LinearSolverMode, SolveConfig, SolverTier};
pub use dense_linalg::{
    DenseSolveResult, solve_complex_batch_dense, solve_complex_cpu, solve_complex_dense,
    zgemm_high_precision,
};
pub use error::{Result, SolverError};
pub use layered_green::{
    DcimExpansion, RadialGreenTable, SpectralGreen, StratifiedMedium, bessel_j0_complex,
    bessel_j0_real,
};
pub use mpie::{MpieSolveOutput, build_mpie_model, solve_mpie, solve_mpie_single_freq};
pub use peec::{
    BranchKind, PeecBranch, PeecModel, PeecNode, PeecPort, PeecSolveOutput, build_peec_model,
    compute_layer_z_em, solve_peec,
};
pub use pfft::{
    FftPlan1D, GmresStats, KrylovRecycleSpace, MortonBlockJacobi, PfftOperator,
    QuarticLagrange2dStencil, Stratified2dFftEngine, fft_1d_radix2, fft_2d_with_plans,
    fft_3d_radix2, fgmres_recycled, solve_pfft_gmres,
};
pub use rwg_adjoint::{solve_rwg_with_adjoint, verify_rwg_adjoint_vs_fd};
pub use rwg_mpie::{
    WavePortCalibration, build_rwg_current_overlay, build_rwg_mpie_mesh, solve_rwg_mpie,
};

use num_complex::Complex64;
use rusteda_compute::device::DeviceChoice;
use rustems_geom::Scene;
use rustems_network::NetworkData;
use rustems_stack::{C0, NM_TO_M};

/// Unified output of [`solve_scene`] across Tier-1 PEEC and Tier-2 Full-Wave MPIE/MoM.
#[derive(Debug, Clone)]
pub struct UnifiedSolveOutput {
    pub network: NetworkData,
    pub resolved_tier: SolverTier,
    pub num_nodes: usize,
    pub num_branches: usize,
    pub actual_freq_solves: usize,
    pub afs_used: bool,
    pub iterative_pfft_used: bool,
    pub device_info: ExecutionDeviceInfo,
    pub sample_branch_currents: Vec<Complex64>,
    pub sample_freq_hz: f64,
}

/// Top-level solver dispatcher selecting Tier-1 PEEC or Tier-2 Full-Wave MPIE/MoM according to
/// `cfg.tier` (when `Auto`, uses PEEC when electrically small $L_{\max} < \lambda_{\min}/20$ and
/// its mesh joins all drawn metal, Full-Wave MPIE otherwise).
pub fn solve_scene(
    scene: &Scene,
    cfg: &SolveConfig,
    device_choice: DeviceChoice,
) -> Result<UnifiedSolveOutput> {
    let resolved_tier = match cfg.tier {
        SolverTier::Peec => SolverTier::Peec,
        SolverTier::FullWave => SolverTier::FullWave,
        SolverTier::Auto => {
            let f_max = cfg.sweep.f_stop_hz.max(1.0e9);
            let max_eps = scene
                .stackup
                .dielectrics
                .iter()
                .map(|d| d.model.complex_eps_r(f_max).re)
                .fold(1.0_f64, f64::max);
            let lambda_min = C0 / (f_max * max_eps.sqrt());
            let span_m = scene.bbox().map_or(0.0, |b| {
                ((b.width_nm().max(b.height_nm())) as f64) * NM_TO_M
            });
            if span_m < lambda_min / 20.0 && !cfg.sweep.adaptive_afs {
                SolverTier::Peec
            } else {
                SolverTier::FullWave
            }
        }
    };

    match resolved_tier {
        SolverTier::Peec => {
            let out = match solve_peec(scene, cfg, device_choice) {
                // The full-wave mesh follows any outline.
                Err(e) if cfg.tier == SolverTier::Auto && e.code() == "EMS_PEEC_DISCONNECTED" => {
                    let mut full_wave = cfg.clone();
                    full_wave.tier = SolverTier::FullWave;
                    return solve_scene(scene, &full_wave, device_choice);
                }
                out => out?,
            };
            let n_eval = out.network.frequencies_hz.len();
            Ok(UnifiedSolveOutput {
                network: out.network,
                resolved_tier: SolverTier::Peec,
                num_nodes: out.num_nodes,
                num_branches: out.num_branches,
                actual_freq_solves: n_eval,
                afs_used: false,
                iterative_pfft_used: false,
                device_info: out.device_info,
                sample_branch_currents: out.sample_branch_currents,
                sample_freq_hz: out.sample_freq_hz,
            })
        }
        SolverTier::FullWave | SolverTier::Auto => {
            if !scene.bondwires.is_empty() {
                let out = solve_mpie(scene, cfg, device_choice)?;
                Ok(UnifiedSolveOutput {
                    network: out.network,
                    resolved_tier: SolverTier::FullWave,
                    num_nodes: out.num_nodes,
                    num_branches: out.num_branches,
                    actual_freq_solves: out.actual_freq_solves,
                    afs_used: out.afs_used,
                    iterative_pfft_used: out.iterative_pfft_used,
                    device_info: out.device_info,
                    sample_branch_currents: out.sample_branch_currents,
                    sample_freq_hz: out.sample_freq_hz,
                })
            } else {
                let out = solve_rwg_mpie(scene, cfg, device_choice)?;
                Ok(UnifiedSolveOutput {
                    network: out.network,
                    resolved_tier: SolverTier::FullWave,
                    num_nodes: out.num_nodes,
                    num_branches: out.num_branches,
                    actual_freq_solves: out.actual_freq_solves,
                    afs_used: out.afs_used,
                    iterative_pfft_used: out.iterative_pfft_used,
                    device_info: out.device_info,
                    sample_branch_currents: out.sample_branch_currents,
                    sample_freq_hz: out.sample_freq_hz,
                })
            }
        }
    }
}
