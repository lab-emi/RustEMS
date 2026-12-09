// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Solver engine selection, frequency sweep specification, and device execution metadata.

use rusteda_compute::BackendKind;
use rusteda_compute::device::{DeviceChoice, WorkloadProfile, select_device};
use rustems_geom::{MeshConfig, ResourceLimits};
use serde::{Deserialize, Serialize};

use crate::error::{Result, SolverError};

/// Electromagnetic physics tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolverTier {
    /// Tier-1 quasi-static full-coupled PEEC (RLCK + volumetric skin fibers + lossy Si + bondwires).
    Peec,
    /// Tier-2 full-wave layered-medium MPIE/MoM (DCIM Green's functions + RWG + via/bondwire).
    #[default]
    FullWave,
    /// Automatic selection: PEEC when electrically small ($L_{\max} < \lambda/20$), FullWave otherwise.
    Auto,
}

/// Linear algebra backend for dense/large systems.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinearSolverMode {
    /// Automatically chooses Dense LU (`N <= 2500`) or pFFT/ACA GMRES (`N > 2500`).
    #[default]
    Auto,
    /// Direct dense complex LU (CPU `faer` or Metal GPU Ozaki-II when active).
    DenseLu,
    /// Pre-corrected FFT (pFFT) / ACA H-Matrix + preconditioned GMRES.
    IterativeFast,
}

/// Frequency sweep specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrequencySweep {
    pub f_start_hz: f64,
    pub f_stop_hz: f64,
    pub num_points: usize,
    /// Enable Adaptive Frequency Sampling (AFS) rational interpolation across broadband sweeps.
    #[serde(default)]
    pub adaptive_afs: bool,
    /// Optional explicit non-uniform frequency grid in Hz (overrides `f_start..f_stop` when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explicit_freqs_hz: Option<Vec<f64>>,
}

impl FrequencySweep {
    /// Expands the sweep into monotonically increasing frequencies in Hz.
    pub fn frequencies_hz(&self, limits: &ResourceLimits) -> Result<Vec<f64>> {
        if let Some(ref explicit) = self.explicit_freqs_hz {
            if explicit.is_empty() || explicit.iter().any(|&f| !f.is_finite() || f < 0.0) {
                return Err(SolverError::Coded {
                    code: "EMS_SWEEP_INVALID",
                    message:
                        "explicit frequency list is empty or contains non-finite/negative values"
                            .into(),
                });
            }
            if explicit.len() > limits.max_freq_points {
                return Err(SolverError::Coded {
                    code: "EMS_LIMIT_FREQ_POINTS",
                    message: format!(
                        "requested {} frequency points exceeds limit {}",
                        explicit.len(),
                        limits.max_freq_points
                    ),
                });
            }
            return Ok(explicit.clone());
        }
        if !self.f_start_hz.is_finite()
            || !self.f_stop_hz.is_finite()
            || self.f_start_hz < 0.0
            || self.f_stop_hz < self.f_start_hz
            || self.num_points == 0
        {
            return Err(SolverError::Coded {
                code: "EMS_SWEEP_INVALID",
                message: format!(
                    "invalid frequency sweep {}..{} Hz ({} points)",
                    self.f_start_hz, self.f_stop_hz, self.num_points
                ),
            });
        }
        if self.num_points > limits.max_freq_points {
            return Err(SolverError::Coded {
                code: "EMS_LIMIT_FREQ_POINTS",
                message: format!(
                    "requested {} frequency points exceeds limit {}",
                    self.num_points, limits.max_freq_points
                ),
            });
        }
        if self.num_points == 1 || (self.f_stop_hz - self.f_start_hz).abs() <= 1.0e-12 {
            return Ok(vec![self.f_start_hz]);
        }
        let step = (self.f_stop_hz - self.f_start_hz) / ((self.num_points - 1) as f64);
        Ok((0..self.num_points)
            .map(|k| self.f_start_hz + (k as f64) * step)
            .collect())
    }
}

/// Default unknown count threshold above which `LinearSolverMode::Auto` switches to stratified 2D pFFT.
const fn default_iterative_threshold() -> usize {
    2_500
}

/// Top-level solver configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolveConfig {
    pub tier: SolverTier,
    pub linear_mode: LinearSolverMode,
    pub sweep: FrequencySweep,
    pub mesh: MeshConfig,
    pub limits: ResourceLimits,
    /// Minimum dense matrix dimension before offloading to Apple Metal GPU (`default: 768`).
    pub gpu_crossover_n: usize,
    /// Unknown count above which `LinearSolverMode::Auto` activates matrix-free stratified 2D pFFT
    /// + preconditioned restarted FGMRES(60) (`default: 2500`).
    #[serde(default = "default_iterative_threshold")]
    pub iterative_threshold: usize,
}

impl Default for SolveConfig {
    fn default() -> Self {
        Self {
            tier: SolverTier::Auto,
            linear_mode: LinearSolverMode::Auto,
            sweep: FrequencySweep {
                f_start_hz: 1.0e9,
                f_stop_hz: 30.0e9,
                num_points: 30,
                adaptive_afs: false,
                explicit_freqs_hz: None,
            },
            mesh: MeshConfig::default(),
            limits: ResourceLimits::default(),
            gpu_crossover_n: 1500,
            iterative_threshold: default_iterative_threshold(),
        }
    }
}

/// Explicit honest GPU vs CPU execution attribution recorded in every solve receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionDeviceInfo {
    pub requested: String,
    pub resolved: String,
    pub gpu_used: bool,
    pub gpu_kernel_attribution: String,
}

impl ExecutionDeviceInfo {
    /// Resolves device selection cleanly using `rusteda-compute` for an `unknowns`-sized system.
    #[must_use]
    pub fn resolve(choice: DeviceChoice, unknowns: usize, gpu_crossover_n: usize) -> Self {
        let gpu_eligible = unknowns >= gpu_crossover_n;
        let profile = WorkloadProfile::bem3d_solve(unknowns.max(1), 2, 1, 0, gpu_eligible);
        let selected = match select_device(choice, &profile) {
            Ok(dec) => dec.selected,
            Err(_) => BackendKind::Cpu,
        };
        let gpu_used = gpu_eligible && !matches!(selected, BackendKind::Cpu);
        let gpu_kernel_attribution = if gpu_used {
            format!("{} dense complex ZGEMM/LU", selected.name())
        } else {
            "0% GPU (pure-Rust CPU f64)".into()
        };
        Self {
            requested: choice.name().to_owned(),
            resolved: if gpu_used {
                selected.name().to_owned()
            } else {
                "cpu".into()
            },
            gpu_used,
            gpu_kernel_attribution,
        }
    }
}
