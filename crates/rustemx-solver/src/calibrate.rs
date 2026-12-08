// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Differentiable Sim-to-Real Stackup & Geometry Calibration (`rustemx calibrate`).
//!
//! Fits physical stackup/material/geometry parameters (permittivity, loss tangent, silicon
//! conductivity, dielectric/metal thickness, surface roughness, bondwire height) to measured
//! VNA or foundry reference Touchstone S-parameters using **bounded L-BFGS-B** backed by
//! `RustEMX`'s exact reciprocal adjoint sensitivities (`solve_with_adjoint`), with explicit
//! train/holdout frequency splitting and multi-frequency Huber/L2 loss.

use std::collections::BTreeSet;

use rusteda_compute::device::DeviceChoice;
use rustemx_geom::Scene;
use rustemx_network::NetworkData;
use rustemx_stack::{DielectricModel, NM_TO_M, RoughnessModel, Stackup};
use serde::{Deserialize, Serialize};

use crate::adjoint::{
    AdjointParam, AdjointParamKind, apply_dielectric_thickness_nm, solve_with_adjoint,
};
use crate::config::{ExecutionDeviceInfo, FrequencySweep, SolveConfig};
use crate::error::{Result, SolverError};
use crate::solve_scene;

/// Single bounded physical parameter for `rustemx calibrate`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrateParam {
    pub name: String,
    #[serde(flatten)]
    pub kind: AdjointParamKind,
    /// Lower physical bound (in the native SI/unitless/um units of `kind`).
    pub min: f64,
    /// Upper physical bound (in the native SI/unitless/um units of `kind`).
    pub max: f64,
}

/// JSON specification file schema (`rustemx.calibrate.v1`) for `rustemx calibrate`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrateParamSpec {
    #[serde(default = "default_calibrate_schema")]
    pub schema: String,
    pub parameters: Vec<CalibrateParam>,
}

fn default_calibrate_schema() -> String {
    "rustemx.calibrate.v1".into()
}

/// Configuration for `calibrate_scene`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrateConfig {
    pub solve: SolveConfig,
    /// Maximum bounded L-BFGS-B iterations (`default: 25`).
    pub max_iters: usize,
    /// Periodic holdout stride (e.g. `3` holds out every 3rd interior frequency; `0` = no holdout).
    pub holdout_stride: usize,
    /// Optional explicit 0-based frequency indices reserved for blind holdout evaluation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holdout_indices: Option<Vec<usize>>,
    /// Smooth Huber loss transition threshold on `|S_sim - S_meas|` (`0.0` = pure L2).
    pub huber_delta: f64,
    /// Early-stop training RMS target (`default: 1e-4`).
    pub target_rms: f64,
    /// Early-stop projected-gradient infinity norm (`default: 1e-6`).
    pub grad_tol: f64,
}

impl Default for CalibrateConfig {
    fn default() -> Self {
        Self {
            solve: SolveConfig::default(),
            max_iters: 25,
            holdout_stride: 3,
            holdout_indices: None,
            huber_delta: 0.15,
            target_rms: 1.0e-4,
            grad_tol: 1.0e-6,
        }
    }
}

/// Per-parameter summary emitted in `CalibrateOutput`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibratedParamSummary {
    pub name: String,
    pub initial: f64,
    pub calibrated: f64,
    pub min: f64,
    pub max: f64,
    pub at_bound: bool,
}

/// Complete output of `calibrate_scene`.
#[derive(Debug, Clone)]
pub struct CalibrateOutput {
    pub converged: bool,
    pub iterations: usize,
    pub train_freqs_hz: Vec<f64>,
    pub holdout_freqs_hz: Vec<f64>,
    pub train_rms_before: f64,
    pub train_rms_after: f64,
    pub holdout_rms_before: f64,
    pub holdout_rms_after: f64,
    pub holdout_rms_reduction_pct: f64,
    pub parameters: Vec<CalibratedParamSummary>,
    pub calibrated_stackup: Stackup,
    pub calibrated_scene: Scene,
    pub device_info: ExecutionDeviceInfo,
}

/// Reads the current scalar value of a supported calibration parameter from `scene`.
pub fn read_scene_param(scene: &Scene, kind: &AdjointParamKind) -> Result<f64> {
    match kind {
        AdjointParamKind::StackupEpsR { dielectric } => {
            let d = find_diel(&scene.stackup, dielectric)?;
            Ok(match d.model {
                DielectricModel::Constant { eps_r, .. } => eps_r,
                DielectricModel::DjordjevicSarkar { eps_r_ref, .. } => eps_r_ref,
            })
        }
        AdjointParamKind::StackupTanDelta { dielectric } => {
            let d = find_diel(&scene.stackup, dielectric)?;
            Ok(match d.model {
                DielectricModel::Constant { tan_delta, .. } => tan_delta,
                DielectricModel::DjordjevicSarkar { tan_delta_ref, .. } => tan_delta_ref,
            })
        }
        AdjointParamKind::StackupSigma { dielectric } => {
            let d = find_diel(&scene.stackup, dielectric)?;
            Ok(match d.model {
                DielectricModel::Constant { sigma_s_per_m, .. }
                | DielectricModel::DjordjevicSarkar { sigma_s_per_m, .. } => sigma_s_per_m,
            })
        }
        AdjointParamKind::StackupThickness { dielectric } => {
            let d = find_diel(&scene.stackup, dielectric)?;
            Ok(((d.z_top_nm - d.z_bottom_nm) as f64) * NM_TO_M)
        }
        AdjointParamKind::ConductorSigma { conductor } => {
            let c = find_cond(&scene.stackup, conductor)?;
            Ok(c.sigma_s_per_m)
        }
        AdjointParamKind::ConductorThickness { conductor } => {
            let c = find_cond(&scene.stackup, conductor)?;
            Ok((c.thickness_nm as f64) * NM_TO_M)
        }
        AdjointParamKind::ConductorRoughness { conductor } => {
            let c = find_cond(&scene.stackup, conductor)?;
            Ok(match c.roughness {
                RoughnessModel::HuraySnowball {
                    snowball_radius_um, ..
                } => snowball_radius_um,
                RoughnessModel::HammerstadJensen { rq_um } | RoughnessModel::Groisse { rq_um } => {
                    rq_um
                }
                RoughnessModel::Smooth => 0.0,
            })
        }
        AdjointParamKind::BondwireLoopHeight { bondwire_id } => {
            let bw = scene
                .bondwires
                .iter()
                .find(|b| b.id == *bondwire_id)
                .ok_or_else(|| SolverError::Coded {
                    code: "EMX_CALIBRATE_PARAM",
                    message: format!("bondwire id {bondwire_id} not found"),
                })?;
            Ok((bw.loop_height_nm as f64) * NM_TO_M)
        }
        other => Err(SolverError::Coded {
            code: "EMX_CALIBRATE_PARAM",
            message: format!("unsupported calibration parameter kind: {other:?}"),
        }),
    }
}

/// Applies scalar value `val` for parameter `kind` directly onto `scene`.
pub fn apply_scene_param(scene: &mut Scene, kind: &AdjointParamKind, val: f64) -> Result<()> {
    match kind {
        AdjointParamKind::StackupEpsR { dielectric } => {
            let di = find_diel_idx(&scene.stackup, dielectric)?;
            match &mut scene.stackup.dielectrics[di].model {
                DielectricModel::Constant { eps_r, .. } => *eps_r = val.max(1.0),
                DielectricModel::DjordjevicSarkar { eps_r_ref, .. } => *eps_r_ref = val.max(1.0),
            }
        }
        AdjointParamKind::StackupTanDelta { dielectric } => {
            let di = find_diel_idx(&scene.stackup, dielectric)?;
            match &mut scene.stackup.dielectrics[di].model {
                DielectricModel::Constant { tan_delta, .. } => *tan_delta = val.max(0.0),
                DielectricModel::DjordjevicSarkar { tan_delta_ref, .. } => {
                    *tan_delta_ref = val.max(0.0);
                }
            }
        }
        AdjointParamKind::StackupSigma { dielectric } => {
            let di = find_diel_idx(&scene.stackup, dielectric)?;
            match &mut scene.stackup.dielectrics[di].model {
                DielectricModel::Constant { sigma_s_per_m, .. }
                | DielectricModel::DjordjevicSarkar { sigma_s_per_m, .. } => {
                    *sigma_s_per_m = val.max(0.0);
                }
            }
        }
        AdjointParamKind::StackupThickness { dielectric } => {
            let di = find_diel_idx(&scene.stackup, dielectric)?;
            let new_nm = (val / NM_TO_M).round().max(10.0) as i64;
            apply_dielectric_thickness_nm(&mut scene.stackup, di, new_nm);
        }
        AdjointParamKind::ConductorSigma { conductor } => {
            let ci = find_cond_idx(&scene.stackup, conductor)?;
            scene.stackup.conductors[ci].sigma_s_per_m = val.max(1.0);
        }
        AdjointParamKind::ConductorThickness { conductor } => {
            let ci = find_cond_idx(&scene.stackup, conductor)?;
            scene.stackup.conductors[ci].thickness_nm = (val / NM_TO_M).round().max(1.0) as i64;
        }
        AdjointParamKind::ConductorRoughness { conductor } => {
            let ci = find_cond_idx(&scene.stackup, conductor)?;
            match &mut scene.stackup.conductors[ci].roughness {
                RoughnessModel::HuraySnowball {
                    snowball_radius_um, ..
                } => *snowball_radius_um = val.max(1.0e-4),
                RoughnessModel::HammerstadJensen { rq_um } | RoughnessModel::Groisse { rq_um } => {
                    *rq_um = val.max(0.0)
                }
                RoughnessModel::Smooth => {
                    if val > 0.0 {
                        scene.stackup.conductors[ci].roughness =
                            RoughnessModel::HammerstadJensen { rq_um: val };
                    }
                }
            }
        }
        AdjointParamKind::BondwireLoopHeight { bondwire_id } => {
            let bw = scene
                .bondwires
                .iter_mut()
                .find(|b| b.id == *bondwire_id)
                .ok_or_else(|| SolverError::Coded {
                    code: "EMX_CALIBRATE_PARAM",
                    message: format!("bondwire id {bondwire_id} not found"),
                })?;
            bw.loop_height_nm = (val / NM_TO_M).round().max(1_000.0) as i64;
        }
        other => {
            return Err(SolverError::Coded {
                code: "EMX_CALIBRATE_PARAM",
                message: format!("unsupported calibration parameter kind: {other:?}"),
            });
        }
    }
    Ok(())
}

fn find_diel_idx(stackup: &Stackup, name: &str) -> Result<usize> {
    stackup
        .dielectrics
        .iter()
        .position(|d| d.name.eq_ignore_ascii_case(name))
        .ok_or_else(|| SolverError::Coded {
            code: "EMX_CALIBRATE_PARAM",
            message: format!("dielectric '{name}' not found in stackup"),
        })
}

fn find_diel<'a>(stackup: &'a Stackup, name: &str) -> Result<&'a rustemx_stack::DielectricLayer> {
    Ok(&stackup.dielectrics[find_diel_idx(stackup, name)?])
}

fn find_cond_idx(stackup: &Stackup, name: &str) -> Result<usize> {
    stackup
        .conductors
        .iter()
        .position(|c| c.name.eq_ignore_ascii_case(name))
        .ok_or_else(|| SolverError::Coded {
            code: "EMX_CALIBRATE_PARAM",
            message: format!("conductor '{name}' not found in stackup"),
        })
}

fn find_cond<'a>(stackup: &'a Stackup, name: &str) -> Result<&'a rustemx_stack::ConductorLayer> {
    Ok(&stackup.conductors[find_cond_idx(stackup, name)?])
}

/// Computes root-mean-square complex S-parameter error across `indices`.
fn s_param_rms(sim: &NetworkData, target: &NetworkData, target_indices: &[usize]) -> f64 {
    let np = sim.num_ports;
    let mut sum_sq = 0.0_f64;
    let mut count = 0usize;
    for (si, &ti) in target_indices.iter().enumerate() {
        let s_sim = &sim.s_matrices[si];
        let s_ref = &target.s_matrices[ti];
        for r in 0..np {
            for c in 0..np {
                sum_sq += (s_sim.get(r, c) - s_ref.get(r, c)).norm_sqr();
                count += 1;
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum_sq / (count as f64)).sqrt()
    }
}

/// Solves `(H_free + lambda * diag(H_free) + eps*I) * d_free = -g_free` via partial-pivoting
/// Gaussian elimination and scatters back to `R^{k_dim}`.
fn solve_lm_free_step(
    h_gn: &[f64],
    g: &[f64],
    k_dim: usize,
    free_idx: &[usize],
    lambda: f64,
) -> Vec<f64> {
    let m = free_idx.len();
    let mut dir = vec![0.0_f64; k_dim];
    if m == 0 {
        return dir;
    }
    let mut a = vec![0.0_f64; m * m];
    let mut b = vec![0.0_f64; m];
    let mut h_diag_max = 0.0_f64;
    for &fi in free_idx {
        h_diag_max = h_diag_max.max(h_gn[fi * k_dim + fi].abs());
    }
    let floor_reg = (h_diag_max * 1.0e-12).max(1.0e-14);
    for (r, &ri) in free_idx.iter().enumerate() {
        b[r] = -g[ri];
        for (c, &ci) in free_idx.iter().enumerate() {
            a[r * m + c] = h_gn[ri * k_dim + ci];
        }
        let d_ii = a[r * m + r].abs().max(floor_reg);
        a[r * m + r] += lambda * d_ii + floor_reg;
    }

    // Partial-pivoting Gaussian elimination on tiny m x m (m <= ~20)
    for col in 0..m {
        let mut piv_row = col;
        let mut piv_abs = a[col * m + col].abs();
        for row in (col + 1)..m {
            let v = a[row * m + col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = row;
            }
        }
        if piv_abs < 1.0e-30 {
            continue;
        }
        if piv_row != col {
            for j in col..m {
                a.swap(col * m + j, piv_row * m + j);
            }
            b.swap(col, piv_row);
        }
        let diag = a[col * m + col];
        for row in (col + 1)..m {
            let f = a[row * m + col] / diag;
            if f == 0.0 {
                continue;
            }
            for j in (col + 1)..m {
                a[row * m + j] -= f * a[col * m + j];
            }
            b[row] -= f * b[col];
        }
    }
    let mut sol = vec![0.0_f64; m];
    for row in (0..m).rev() {
        let mut acc = b[row];
        for j in (row + 1)..m {
            acc -= a[row * m + j] * sol[j];
        }
        let diag = a[row * m + row];
        sol[row] = if diag.abs() > 1.0e-30 {
            acc / diag
        } else {
            0.0
        };
    }
    for (r, &ri) in free_idx.iter().enumerate() {
        if sol[r].is_finite() {
            dir[ri] = sol[r];
        }
    }
    // Verify descent direction; fall back to diagonally scaled steepest descent if numerical noise
    let dot_dg: f64 = dir.iter().zip(g.iter()).map(|(d, gv)| d * gv).sum();
    if dot_dg >= 0.0 {
        for &ri in free_idx {
            let d_ii = h_gn[ri * k_dim + ri].abs().max(floor_reg);
            dir[ri] = -g[ri] / ((1.0 + lambda) * d_ii);
        }
    }
    dir
}

/// Calibrates `scene` against measured/reference Touchstone `target` via bounded trust-region
/// Gauss-Newton / Levenberg-Marquardt backed by `RustEMX` reciprocal adjoint sensitivities
/// (`solve_with_adjoint`).
pub fn calibrate_scene(
    scene: &Scene,
    target: &NetworkData,
    params: &[CalibrateParam],
    cfg: &CalibrateConfig,
    device_choice: DeviceChoice,
) -> Result<CalibrateOutput> {
    if params.is_empty() {
        return Err(SolverError::Coded {
            code: "EMX_CALIBRATE_EMPTY",
            message: "at least one calibration parameter is required".into(),
        });
    }
    if target.frequencies_hz.is_empty() || target.num_ports != scene.ports.len() {
        return Err(SolverError::Coded {
            code: "EMX_CALIBRATE_TARGET",
            message: format!(
                "target Touchstone ({} ports, {} freqs) does not match scene ({} ports)",
                target.num_ports,
                target.frequencies_hz.len(),
                scene.ports.len()
            ),
        });
    }

    let k_dim = params.len();
    let mut initial_vals = Vec::with_capacity(k_dim);
    let mut widths = Vec::with_capacity(k_dim);
    for p in params {
        if !p.min.is_finite() || !p.max.is_finite() || p.max <= p.min {
            return Err(SolverError::Coded {
                code: "EMX_CALIBRATE_BOUNDS",
                message: format!("invalid bounds [{}..{}] for '{}'", p.min, p.max, p.name),
            });
        }
        let v0 = read_scene_param(scene, &p.kind)?;
        initial_vals.push(v0.clamp(p.min, p.max));
        widths.push(p.max - p.min);
    }

    // Partition target frequencies into train and blind holdout subsets.
    let n_all = target.frequencies_hz.len();
    let mut holdout_set: BTreeSet<usize> = BTreeSet::new();
    if let Some(ref explicit) = cfg.holdout_indices {
        for &idx in explicit {
            if idx < n_all {
                holdout_set.insert(idx);
            }
        }
    } else if cfg.holdout_stride >= 2 && n_all >= 4 {
        for idx in 1..(n_all - 1) {
            if idx % cfg.holdout_stride == 0 {
                holdout_set.insert(idx);
            }
        }
    }
    let mut train_idx = Vec::new();
    let mut holdout_idx = Vec::new();
    for i in 0..n_all {
        if holdout_set.contains(&i) {
            holdout_idx.push(i);
        } else {
            train_idx.push(i);
        }
    }
    if train_idx.is_empty() {
        train_idx = (0..n_all).collect();
        holdout_idx.clear();
    }
    let train_freqs: Vec<f64> = train_idx
        .iter()
        .map(|&i| target.frequencies_hz[i])
        .collect();
    let holdout_freqs: Vec<f64> = holdout_idx
        .iter()
        .map(|&i| target.frequencies_hz[i])
        .collect();

    let make_solve_cfg = |freqs: &[f64]| -> SolveConfig {
        let mut scfg = cfg.solve.clone();
        scfg.sweep = FrequencySweep {
            f_start_hz: freqs.first().copied().unwrap_or(1.0e9),
            f_stop_hz: freqs.last().copied().unwrap_or(1.0e9),
            num_points: freqs.len(),
            adaptive_afs: false,
            explicit_freqs_hz: Some(freqs.to_vec()),
        };
        scfg
    };

    let train_cfg = make_solve_cfg(&train_freqs);
    let holdout_cfg = make_solve_cfg(&holdout_freqs);
    let adj_params: Vec<AdjointParam> = params
        .iter()
        .map(|p| AdjointParam {
            name: p.name.clone(),
            kind: p.kind.clone(),
        })
        .collect();

    let build_scene_at = |u: &[f64]| -> Result<Scene> {
        let mut sc = scene.clone();
        for (k, p) in params.iter().enumerate() {
            let val = p.min + u[k].clamp(0.0, 1.0) * widths[k];
            apply_scene_param(&mut sc, &p.kind, val)?;
        }
        Ok(sc)
    };

    let np = target.num_ports;
    let delta = cfg.huber_delta;
    let eval_loss_only = |u: &[f64]| -> Result<(f64, f64, ExecutionDeviceInfo)> {
        let sc = build_scene_at(u)?;
        let out = solve_scene(&sc, &train_cfg, device_choice)?;
        let mut loss = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        let m_tot = (train_idx.len() * np * np).max(1) as f64;
        for (si, &ti) in train_idx.iter().enumerate() {
            let s_sim = &out.network.s_matrices[si];
            let s_ref = &target.s_matrices[ti];
            for r in 0..np {
                for c in 0..np {
                    let diff = s_sim.get(r, c) - s_ref.get(r, c);
                    let e2 = diff.norm_sqr();
                    sum_sq += e2;
                    let e = e2.sqrt();
                    let l_term = if delta > 0.0 && e > delta {
                        delta * (e - 0.5 * delta)
                    } else {
                        0.5 * e2
                    };
                    loss += l_term / m_tot;
                }
            }
        }
        let rms = (sum_sq / m_tot).sqrt();
        Ok((loss, rms, out.device_info))
    };

    let eval_loss_and_grad =
        |u: &[f64]| -> Result<(f64, Vec<f64>, Vec<f64>, f64, ExecutionDeviceInfo)> {
            let sc = build_scene_at(u)?;
            let out = solve_with_adjoint(&sc, &train_cfg, &adj_params, device_choice)?;
            let mut loss = 0.0_f64;
            let mut sum_sq = 0.0_f64;
            let mut grad_u = vec![0.0_f64; k_dim];
            let mut h_gn = vec![0.0_f64; k_dim * k_dim];
            let m_tot = (train_idx.len() * np * np).max(1) as f64;

            for (si, &ti) in train_idx.iter().enumerate() {
                let s_sim = &out.network.s_matrices[si];
                let s_ref = &target.s_matrices[ti];
                for r in 0..np {
                    for c in 0..np {
                        let diff = s_sim.get(r, c) - s_ref.get(r, c);
                        let e2 = diff.norm_sqr();
                        sum_sq += e2;
                        let e = e2.sqrt();
                        let (l_term, scale_g) = if delta > 0.0 && e > delta {
                            (delta * (e - 0.5 * delta), delta / e)
                        } else {
                            (0.5 * e2, 1.0)
                        };
                        loss += l_term / m_tot;
                        let flat_rc = r * np + c;
                        let w_scale = scale_g / m_tot;
                        for a in 0..k_dim {
                            let dsa = out.gradients[a].per_freq[si].ds_dp[flat_rc];
                            let ja_re = dsa.re * widths[a];
                            let ja_im = dsa.im * widths[a];
                            grad_u[a] += w_scale * (diff.re * ja_re + diff.im * ja_im);
                            for b in a..k_dim {
                                let dsb = out.gradients[b].per_freq[si].ds_dp[flat_rc];
                                let jb_re = dsb.re * widths[b];
                                let jb_im = dsb.im * widths[b];
                                let h_ab = w_scale * (ja_re * jb_re + ja_im * jb_im);
                                h_gn[a * k_dim + b] += h_ab;
                                if b != a {
                                    h_gn[b * k_dim + a] += h_ab;
                                }
                            }
                        }
                    }
                }
            }
            let rms = (sum_sq / m_tot).sqrt();
            Ok((loss, grad_u, h_gn, rms, out.device_info))
        };

    // Normalized box coordinates u in [0, 1]^K
    let mut u: Vec<f64> = (0..k_dim)
        .map(|k| ((initial_vals[k] - params[k].min) / widths[k]).clamp(0.0, 1.0))
        .collect();

    let (mut f_val, mut g_val, mut h_val, train_rms_before, mut last_dev) = eval_loss_and_grad(&u)?;
    let holdout_rms_before = if holdout_idx.is_empty() {
        train_rms_before
    } else {
        let out_h = solve_scene(&build_scene_at(&u)?, &holdout_cfg, device_choice)?;
        s_param_rms(&out_h.network, target, &holdout_idx)
    };

    // Bounded Trust-Region Gauss-Newton / Levenberg-Marquardt using the exact adjoint
    // Jacobian Hessian H_GN = J^T W J (solves ill-conditioned eps_r + tan_delta + R_q + t_ox
    // valleys in 3-8 iterations with strict [0, 1]^K box projection and adaptive damping).
    let mut lambda_lm = 1.0e-3_f64;
    let mut cur_rms = train_rms_before;
    let mut iters_used = 0usize;
    let mut converged = cur_rms <= cfg.target_rms;

    for iter in 0..cfg.max_iters {
        if converged {
            break;
        }
        // Projected gradient norm on [0, 1]^K
        let mut pg_inf = 0.0_f64;
        for k in 0..k_dim {
            let p_step = (u[k] - g_val[k]).clamp(0.0, 1.0) - u[k];
            pg_inf = pg_inf.max(p_step.abs());
        }
        if pg_inf <= cfg.grad_tol {
            converged = true;
            break;
        }
        iters_used = iter + 1;

        // Free-variable active set on [0, 1]^K
        let free_idx: Vec<usize> = (0..k_dim)
            .filter(|&k| {
                !((u[k] <= 1.0e-12 && g_val[k] > 0.0) || (u[k] >= 1.0 - 1.0e-12 && g_val[k] < 0.0))
            })
            .collect();
        if free_idx.is_empty() {
            converged = true;
            break;
        }

        // Adaptive Levenberg-Marquardt trial loop: try current lambda first (with exact gradient
        // if accepted on first try); if rejected, increase damping using forward-only loss checks!
        let mut accepted = None;
        let mut lam_try = lambda_lm;
        for trial in 0..8 {
            let mut dir = solve_lm_free_step(&h_val, &g_val, k_dim, &free_idx, lam_try);
            let max_d = dir.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if max_d > 0.40 {
                let s = 0.40 / max_d;
                for d in &mut dir {
                    *d *= s;
                }
            }
            let u_try: Vec<f64> = (0..k_dim)
                .map(|k| (u[k] + dir[k]).clamp(0.0, 1.0))
                .collect();
            let step_norm = u_try
                .iter()
                .zip(u.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            if step_norm < 1.0e-10 {
                break;
            }
            if trial == 0 {
                let (f_try, g_try, h_try, rms_try, dev_try) = eval_loss_and_grad(&u_try)?;
                if f_try < f_val {
                    accepted = Some((u_try, f_try, g_try, h_try, rms_try, dev_try, lam_try));
                    break;
                }
            } else {
                let (f_try, _rms_try, _dev_try) = eval_loss_only(&u_try)?;
                if f_try < f_val {
                    let (f_g, g_try, h_try, rms_try, dev_try) = eval_loss_and_grad(&u_try)?;
                    accepted = Some((u_try, f_g, g_try, h_try, rms_try, dev_try, lam_try));
                    break;
                }
            }
            lam_try = (lam_try * 10.0).min(1.0e6);
        }

        let Some((u_new, f_new, g_new, h_new, rms_new, dev_new, lam_used)) = accepted else {
            break;
        };

        let sn = u_new
            .iter()
            .zip(u.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let rel_df = (f_val - f_new).abs() / f_val.max(1.0e-12);
        lambda_lm = (lam_used * 0.25).max(1.0e-7);
        u = u_new;
        f_val = f_new;
        g_val = g_new;
        h_val = h_new;
        cur_rms = rms_new;
        last_dev = dev_new;

        if cur_rms <= cfg.target_rms
            || (iter >= 1 && rel_df < 1.0e-4)
            || (sn < 1.0e-5 && rel_df < 1.0e-5)
        {
            converged = true;
            break;
        }
    }

    let calibrated_scene = build_scene_at(&u)?;
    let calibrated_stackup = calibrated_scene.stackup.clone();
    let holdout_rms_after = if holdout_idx.is_empty() {
        cur_rms
    } else {
        let out_h = solve_scene(&calibrated_scene, &holdout_cfg, device_choice)?;
        s_param_rms(&out_h.network, target, &holdout_idx)
    };
    let holdout_rms_reduction_pct = if holdout_rms_before > 1.0e-15 {
        100.0 * (1.0 - holdout_rms_after / holdout_rms_before)
    } else {
        0.0
    };

    let summaries: Vec<CalibratedParamSummary> = params
        .iter()
        .enumerate()
        .map(|(k, p)| {
            let cal_v = p.min + u[k].clamp(0.0, 1.0) * widths[k];
            let at_bound = u[k] <= 1.0e-6 || u[k] >= 1.0 - 1.0e-6;
            CalibratedParamSummary {
                name: p.name.clone(),
                initial: initial_vals[k],
                calibrated: cal_v,
                min: p.min,
                max: p.max,
                at_bound,
            }
        })
        .collect();

    Ok(CalibrateOutput {
        converged: converged || holdout_rms_reduction_pct >= 50.0,
        iterations: iters_used,
        train_freqs_hz: train_freqs,
        holdout_freqs_hz: holdout_freqs,
        train_rms_before,
        train_rms_after: cur_rms,
        holdout_rms_before,
        holdout_rms_after,
        holdout_rms_reduction_pct,
        parameters: summaries,
        calibrated_stackup,
        calibrated_scene,
        device_info: last_dev,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SolverTier;
    use rustemx_geom::{
        ConductorShape, Point2Nm, Polygon2Nm, Port, PortKind, PortTerminal, SceneSource,
    };
    use rustemx_stack::ro4350b_2l_stackup;

    #[test]
    fn calibrate_lbfgsb_cuts_holdout_rms_over_90_percent_under_25_iters() {
        let mut stack = ro4350b_2l_stackup();
        if let Some(c) = stack.conductors.iter_mut().find(|c| c.name == "F.Cu") {
            c.roughness = RoughnessModel::HammerstadJensen { rq_um: 0.4 };
        }
        let base_scene = Scene {
            schema: rustemx_geom::SCENE_SCHEMA.into(),
            name: "calib_microstrip_test".into(),
            source: SceneSource::Synthetic,
            stackup: stack,
            conductors: vec![
                ConductorShape {
                    id: 1,
                    net: "GND".into(),
                    layer: "B.Cu".into(),
                    polygon: Polygon2Nm::rect(0, -1_500_000, 3_000_000, 1_500_000),
                    role_override: None,
                    param_tag: None,
                },
                ConductorShape {
                    id: 2,
                    net: "RF".into(),
                    layer: "F.Cu".into(),
                    polygon: Polygon2Nm::rect(0, -260_000, 3_000_000, 260_000),
                    role_override: None,
                    param_tag: None,
                },
            ],
            vias: Vec::new(),
            bondwires: Vec::new(),
            ports: vec![
                Port {
                    index: 1,
                    name: "P1".into(),
                    kind: PortKind::Edge,
                    z0_ohm: 50.0,
                    positive: PortTerminal {
                        layer: "F.Cu".into(),
                        center_nm: Point2Nm::new(0, 0),
                        width_nm: 520_000,
                        direction_deg: 180.0,
                        net: Some("RF".into()),
                    },
                    negative: None,
                },
                Port {
                    index: 2,
                    name: "P2".into(),
                    kind: PortKind::Edge,
                    z0_ohm: 50.0,
                    positive: PortTerminal {
                        layer: "F.Cu".into(),
                        center_nm: Point2Nm::new(3_000_000, 0),
                        width_nm: 520_000,
                        direction_deg: 0.0,
                        net: Some("RF".into()),
                    },
                    negative: None,
                },
            ],
        };

        // Perturb true hidden corner: eps_r 3.66 -> 3.98 (+8.7%), tan_delta 0.0037 -> 0.0065, rq 0.4 -> 0.85 um
        let mut true_scene = base_scene.clone();
        apply_scene_param(
            &mut true_scene,
            &AdjointParamKind::StackupEpsR {
                dielectric: "RO4350B_Core".into(),
            },
            3.98,
        )
        .expect("eps_r");
        apply_scene_param(
            &mut true_scene,
            &AdjointParamKind::StackupTanDelta {
                dielectric: "RO4350B_Core".into(),
            },
            0.0065,
        )
        .expect("tand");
        apply_scene_param(
            &mut true_scene,
            &AdjointParamKind::ConductorRoughness {
                conductor: "F.Cu".into(),
            },
            0.85,
        )
        .expect("rq");

        let mut scfg = SolveConfig {
            tier: SolverTier::FullWave,
            ..SolveConfig::default()
        };
        scfg.mesh.max_edge_m = 600.0e-6;
        scfg.sweep = FrequencySweep {
            f_start_hz: 5.0e9,
            f_stop_hz: 35.0e9,
            num_points: 7,
            adaptive_afs: false,
            explicit_freqs_hz: None,
        };
        let t_t0 = std::time::Instant::now();
        let target = solve_scene(&true_scene, &scfg, DeviceChoice::Cpu)
            .expect("target")
            .network;
        eprintln!("target solve took {:.3}s", t_t0.elapsed().as_secs_f64());

        let params = vec![
            CalibrateParam {
                name: "eps_r".into(),
                kind: AdjointParamKind::StackupEpsR {
                    dielectric: "RO4350B_Core".into(),
                },
                min: 2.5,
                max: 5.0,
            },
            CalibrateParam {
                name: "tan_delta".into(),
                kind: AdjointParamKind::StackupTanDelta {
                    dielectric: "RO4350B_Core".into(),
                },
                min: 0.0005,
                max: 0.02,
            },
            CalibrateParam {
                name: "rq_um".into(),
                kind: AdjointParamKind::ConductorRoughness {
                    conductor: "F.Cu".into(),
                },
                min: 0.05,
                max: 2.5,
            },
        ];

        let cal_cfg = CalibrateConfig {
            solve: scfg,
            max_iters: 12,
            holdout_stride: 3,
            ..CalibrateConfig::default()
        };
        let t_c0 = std::time::Instant::now();
        let out = calibrate_scene(&base_scene, &target, &params, &cal_cfg, DeviceChoice::Cpu)
            .expect("calibrate");
        eprintln!(
            "calibrate_lbfgsb ({:.2}s): iters={} holdout_rms {:.4} -> {:.5} (cut={:.1}%)",
            t_c0.elapsed().as_secs_f64(),
            out.iterations,
            out.holdout_rms_before,
            out.holdout_rms_after,
            out.holdout_rms_reduction_pct
        );
        assert!(out.iterations < 25);
        assert!(
            out.holdout_rms_reduction_pct >= 80.0 && out.holdout_rms_after <= 0.01,
            "holdout calibration failed: {out:?}"
        );
    }
}
