// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Analytical / Semi-Analytical Reciprocal Adjoint Sensitivity Engine for Differentiable EM.
//!
//! For a reciprocal PEEC system with fixed incidence and port excitation, changes
//! to the branch impedance and potential kernels give two bilinear forms:
//!
//! $$\frac{\partial Z_{\text{port}}[q, p]}{\partial \theta_k}
//!   = I_{b,q}^T \frac{\partial Z_b}{\partial \theta_k} I_{b,p}
//!   + \frac{1}{j\omega} q_q^T \frac{\partial P}{\partial \theta_k} q_p$$
//!
//! where $q_p = e_p - A I_{b,p}$ is the nodal charge-current vector already obtained from the
//! forward solve. PEEC polygon derivatives rebuild both geometries and check that
//! mesh incidence and port excitations are unchanged. Finite-step corrections
//! use the same nominal factors regardless of the number of polygon parameters.

#[cfg(test)]
mod regression;
mod remesh;
mod response;

pub(crate) use remesh::WidthFrame;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Instant;

use num_complex::Complex64;
use rayon::prelude::*;
use rusteda_compute::device::DeviceChoice;
use rustems_geom::Scene;
use rustems_network::{CMat, NetworkData, z_to_s};
use rustems_stack::{
    DielectricModel, NM_TO_M, RoughnessModel, SheetExcitation, TWO_PI, d_surface_impedance_d_rq_um,
};
use serde::{Deserialize, Serialize};

use crate::config::{ExecutionDeviceInfo, SolveConfig, SolverTier};
use crate::dense_linalg::{FactoredComplexCpu, solve_complex_dense};
use crate::error::{Result, SolverError};
use crate::layered_green::{RadialGreenTable, StratifiedMedium};
use crate::mpie::{
    compute_model_radial_bounds, mpie_branch_mutual_inductance, mpie_branch_self_inductance,
    mpie_far_blend_weight, mpie_panel_mutual_potential, mpie_panel_self_potential,
};
use crate::peec::{
    PanelFace, PeecBranch, PeecModel, PeecNode, SurfacePanel, assemble_condensed_p_matrix,
    branch_internal_impedance, branch_mutual_inductance_free, branch_self_inductance_ext,
    branch_substrate_delta_inductance, build_peec_model, build_surface_panels,
    bundle_common_mode_reactance, compute_vertical_port_inductance, panel_mutual_potential,
    panel_self_potential, surface_panel_mutual_potential, surface_panel_mutual_potential_cached,
    surface_panel_self_potential,
};

/// Axis along which a conductor shape's width is perturbed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WidthAxis {
    /// Expand/contract along the global X axis around the shape's X midpoint.
    X,
    /// Expand/contract along the global Y axis around the shape's Y midpoint.
    Y,
    /// Expand/contract along the short edge of a four-sided shape at any angle, e.g. a segment of
    /// an octagonal spiral. Other polygons use the shorter side of their bounding box.
    Transverse,
}

/// Physical layout or stackup parameter differentiated by the reciprocal adjoint engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AdjointParamKind {
    /// Dielectric reference relative permittivity $\varepsilon_{r,\text{ref}}$ (unitless).
    StackupEpsR { dielectric: String },
    /// Dielectric reference loss tangent $\tan\delta_{\text{ref}}$ (unitless).
    StackupTanDelta { dielectric: String },
    /// Dielectric bulk conductivity $\sigma$ in S/m (e.g. lossy silicon substrate).
    StackupSigma { dielectric: String },
    /// Dielectric layer thickness $t_{\text{diel}}$ in meters (shifts layers above and scales
    /// embedded conductors proportionally within the dielectric).
    StackupThickness { dielectric: String },
    /// Conductor surface roughness (Huray `surface_ratio`, or Hammerstad `rq_um`).
    ConductorRoughness { conductor: String },
    /// Conductor bulk electrical conductivity $\sigma$ in S/m.
    ConductorSigma { conductor: String },
    /// Conductor sheet thickness $t$ in meters.
    ConductorThickness { conductor: String },
    /// 3D JEDEC bondwire arch peak loop height $h_{\text{loop}}$ in meters.
    BondwireLoopHeight { bondwire_id: u32 },
    /// Conductor trace width $W$ in meters (expands symmetrically around trace centerline).
    ShapeWidth {
        shape_ids: Vec<u32>,
        #[serde(default = "default_transverse")]
        axis: WidthAxis,
    },
    /// Rigid lateral translation of tagged shapes along unit vector `dir_xy` (meters) — models
    /// CPW/GCPW gap width, coupled-line spacing, or turn-to-turn spacing.
    ShapeShift {
        shape_ids: Vec<u32>,
        dir_xy: [f64; 2],
    },
    /// Radial scaling `r -> (1 + p) * r` around `center_xy_m` (dimensionless fractional scale) —
    /// models spiral inductor outer/inner radius.
    RadialScale {
        shape_ids: Vec<u32>,
        center_xy_m: [f64; 2],
    },
    /// Central PEEC kernel difference from two caller-supplied, topology-preserving scenes.
    ScenePair {
        plus_scene: PathBuf,
        minus_scene: PathBuf,
        delta: f64,
    },
    /// Lateral translation of vertical via barrels along `dir_xy` (meters) — models GCPW via-fence
    /// offset or via pitch.
    ViaShift { via_ids: Vec<u32>, dir_xy: [f64; 2] },
    /// Vertical via barrel radius $r_{\text{via}}$ in meters.
    ViaRadius { via_ids: Vec<u32> },
    /// Radial expansion of ground-plane antipad ring nodes around `center_xy_m` within
    /// `max_radius_m` (meters).
    AntipadRadius {
        shape_ids: Vec<u32>,
        center_xy_m: [f64; 2],
        max_radius_m: f64,
    },
}

fn default_transverse() -> WidthAxis {
    WidthAxis::Transverse
}

/// Named scalar parameter specification for `rustems adjoint`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdjointParam {
    pub name: String,
    #[serde(flatten)]
    pub kind: AdjointParamKind,
}

/// JSON specification file schema (`rustems.params.v1`) for `rustems adjoint`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdjointParamSpec {
    #[serde(default = "default_param_schema")]
    pub schema: String,
    pub parameters: Vec<AdjointParam>,
}

fn default_param_schema() -> String {
    "rustems.params.v1".into()
}

/// Complex scalar serialized cleanly in JSON as `[re, im]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ComplexPair {
    pub re: f64,
    pub im: f64,
}

impl From<Complex64> for ComplexPair {
    fn from(c: Complex64) -> Self {
        Self { re: c.re, im: c.im }
    }
}

/// Derived RF sensitivity figures of merit at a single frequency for one parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FreqParamGradient {
    pub freq_hz: f64,
    /// Row-major `N_p x N_p` complex S-parameter sensitivity $\partial S_{ij}/\partial p$.
    pub ds_dp: Vec<ComplexPair>,
    /// Row-major `N_p x N_p` complex Z-parameter sensitivity $\partial Z_{ij}/\partial p$.
    pub dz_dp: Vec<ComplexPair>,
    /// Differential/1-port inductance sensitivity $\partial L/\partial p$ (nH / unit).
    pub dl_nh_dp: f64,
    /// Effective resistance sensitivity $\partial R/\partial p$ (Ohm / unit).
    pub dr_ohm_dp: f64,
    /// Quality factor sensitivity $\partial Q/\partial p$ (1 / unit).
    pub dq_dp: f64,
    /// 2-port characteristic impedance sensitivity $\partial \operatorname{Re}(Z_c)/\partial p$ (Ohm / unit).
    pub dz0_ohm_dp: Option<f64>,
    /// 2-port insertion loss sensitivity $\partial \text{Loss}_{\text{dB}}/\partial p$ (dB / unit).
    pub dloss_db_dp: Option<f64>,
}

/// Complete sensitivity bundle for a single parameter across the frequency sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamGradientReport {
    pub name: String,
    pub kind: AdjointParamKind,
    /// Implicit-function SRF sensitivity $\partial f_{\text{SRF}}/\partial p$ (GHz / unit), if SRF lies in band.
    pub dsrf_ghz_dp: Option<f64>,
    pub per_freq: Vec<FreqParamGradient>,
}

/// Finite-difference verification record for a single parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FdVerificationEntry {
    pub name: String,
    pub max_s_rel_err: f64,
    pub max_s_abs_err: f64,
    pub sign_match: bool,
    pub passed: bool,
}

/// Complete output of [`solve_with_adjoint`].
#[derive(Debug, Clone)]
pub struct AdjointSolveOutput {
    pub network: NetworkData,
    pub resolved_tier: SolverTier,
    pub num_nodes: usize,
    pub num_branches: usize,
    pub device_info: ExecutionDeviceInfo,
    pub forward_wall_ms: f64,
    pub adjoint_wall_ms: f64,
    pub gradients: Vec<ParamGradientReport>,
}

struct PortSample {
    freq_hz: f64,
    omega: f64,
    z_port: CMat,
    s_mat: CMat,
    used_metal: bool,
}

/// Internal forward state retained at a single frequency for zero-factorization adjoint evaluation.
struct ForwardFreqState {
    freq_hz: f64,
    omega: f64,
    inv_jw: Complex64,
    tables: BTreeMap<(u64, u64), RadialGreenTable>,
    z_port: CMat,
    s_mat: CMat,
    /// Port branch currents `I_b[p]` (`np` vectors of length `nb`).
    i_b: Vec<Vec<Complex64>>,
    /// Nodal charge-current vectors `q[p] = e_p - A * I_b[p]` (`np` vectors of length `nn`).
    q_node: Vec<Vec<Complex64>>,
    /// When 3D thick-metal surface panels are active: lifted 3D panel charges `L_lift * q_node[p]`
    /// and the exact surface panels for zero-factorization reciprocal adjoint contraction.
    panels: Option<Vec<SurfacePanel>>,
    q_panel: Option<Vec<Vec<Complex64>>>,
    factors: Option<response::Factors>,
    used_metal: bool,
}

fn collect_z_bits(model: &PeecModel) -> Vec<u64> {
    let mut z_set = BTreeSet::new();
    for n in &model.nodes {
        z_set.insert(n.pos[2].to_bits());
        if n.is_thick_3d && (n.z_top - n.z_bot) > 1.0e-9 {
            let t = n.z_top - n.z_bot;
            z_set.insert(n.z_bot.to_bits());
            z_set.insert(n.z_top.to_bits());
            if n.exposed_sidewalls.iter().any(|&e| e) {
                for &(cf, _) in &crate::peec::SIDEWALL_Z_FRACS {
                    z_set.insert((n.z_bot + cf * t).to_bits());
                }
            }
        }
    }
    for b in &model.branches {
        z_set.insert(b.mid[2].to_bits());
    }
    z_set.into_iter().collect()
}

/// Precomputed frequency-independent perturbed PEEC model for a `StackupThickness` parameter.
struct StackThickPerturb {
    sc_p: Scene,
    m_p: PeecModel,
    zl_p: Vec<u64>,
    h: f64,
}

fn build_stack_thick_perturbation(
    scene: &Scene,
    cfg: &SolveConfig,
    full_wave: bool,
    kind: &AdjointParamKind,
) -> Result<Option<StackThickPerturb>> {
    let AdjointParamKind::StackupThickness { dielectric } = kind else {
        return Ok(None);
    };
    let di = find_dielectric_idx(&scene.stackup, dielectric)?;
    let d = &scene.stackup.dielectrics[di];
    let t0_nm = d.z_top_nm - d.z_bottom_nm;
    let h_nm = ((t0_nm as f64) * 1.0e-5).round().max(1.0) as i64;
    let h = (h_nm as f64) * NM_TO_M;
    let mut sc_p = scene.clone();
    apply_dielectric_thickness_nm(&mut sc_p.stackup, di, t0_nm + h_nm);
    let m_p = if full_wave {
        crate::mpie::build_mpie_model(&sc_p, cfg)?
    } else {
        build_peec_model(&sc_p, cfg)?
    };
    let zl_p = collect_z_bits(&m_p);
    Ok(Some(StackThickPerturb { sc_p, m_p, zl_p, h }))
}

/// Precomputed topology-invariant sparse geometric perturbation for a single parameter.
struct GeomPerturb {
    h: f64,
    nodes_plus: Vec<PeecNode>,
    nodes_minus: Vec<PeecNode>,
    branches_plus: Vec<PeecBranch>,
    branches_minus: Vec<PeecBranch>,
    active_nodes: Vec<usize>,
    active_branches: Vec<usize>,
    active_node_mask: Vec<bool>,
    active_branch_mask: Vec<bool>,
}

/// Solve `scene` across the sweep and compute the requested reciprocal sensitivities.
/// PEEC polygon and scene-pair parameters reuse the nominal factorizations.
pub fn solve_with_adjoint(
    scene: &Scene,
    cfg: &SolveConfig,
    params: &[AdjointParam],
    device_choice: DeviceChoice,
) -> Result<AdjointSolveOutput> {
    let resolved_tier = match cfg.tier {
        SolverTier::Peec => SolverTier::Peec,
        SolverTier::FullWave | SolverTier::Auto => SolverTier::FullWave,
    };
    if resolved_tier != SolverTier::Peec
        && params
            .iter()
            .any(|p| matches!(p.kind, AdjointParamKind::ScenePair { .. }))
    {
        return Err(SolverError::Coded {
            code: "EMS_ADJOINT_PARAM",
            message: "scene_pair requires --tier peec".into(),
        });
    }
    if resolved_tier == SolverTier::FullWave && scene.bondwires.is_empty() {
        return crate::rwg_adjoint::solve_rwg_with_adjoint(scene, cfg, params, device_choice);
    }
    let freqs = cfg.sweep.frequencies_hz(&cfg.limits)?;
    let model = if resolved_tier == SolverTier::FullWave {
        crate::mpie::build_mpie_model(scene, cfg)?
    } else {
        build_peec_model(scene, cfg)?
    };
    solve_model_with_adjoint(
        scene,
        &model,
        cfg,
        resolved_tier,
        &freqs,
        params,
        device_choice,
    )
}

/// Solve from an already-built nominal PEEC or MPIE model.
fn solve_model_with_adjoint(
    scene: &Scene,
    model: &PeecModel,
    cfg: &SolveConfig,
    resolved_tier: SolverTier,
    freqs: &[f64],
    params: &[AdjointParam],
    device_choice: DeviceChoice,
) -> Result<AdjointSolveOutput> {
    let nb = model.branches.len();
    let nn = model.nodes.len();
    let np = model.ports.len();
    let z0: Vec<f64> = model.ports.iter().map(|p| p.z0_ohm).collect();
    let full_wave = resolved_tier != SolverTier::Peec;

    let mut device_info = ExecutionDeviceInfo::resolve(device_choice, nb, cfg.gpu_crossover_n);
    let allow_metal = device_info.gpu_used;

    let z_bits = collect_z_bits(model);
    let (_, rho_min, rho_max) = compute_model_radial_bounds(model);
    let h_scale = (rho_min * 20.0).max(1.0e-8);

    let t_prep = Instant::now();
    let pairs = params
        .iter()
        .map(|p| {
            if full_wave || !remesh::uses_remesh(&p.kind) {
                return Ok(Vec::new());
            }
            Ok(remesh::build_pairs(scene, cfg, model, &p.kind)?
                .into_iter()
                .map(|(_, _, plus, minus, h)| response::Pair::new(plus, minus, h))
                .collect())
        })
        .collect::<Result<Vec<Vec<_>>>>()?;
    let retain = pairs.iter().any(|pairs| !pairs.is_empty());

    let geom_perturbs: Vec<Option<GeomPerturb>> = params
        .iter()
        .zip(&pairs)
        .map(|(p, pairs)| {
            if pairs.is_empty() {
                build_geom_perturbation(scene, model, &p.kind)
            } else {
                Ok(None)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let stack_thick_perturbs: Vec<Option<StackThickPerturb>> = params
        .par_iter()
        .map(|p| build_stack_thick_perturbation(scene, cfg, full_wave, &p.kind))
        .collect::<Result<Vec<_>>>()?;

    let n_f = freqs.len();
    let n_k = params.len();
    let mut adjoint_time = t_prep.elapsed();
    let mut forward_time = std::time::Duration::ZERO;
    let mut fwd_states = Vec::with_capacity(n_f);
    let mut dz_results = Vec::with_capacity(n_f * n_k);
    // Bound the number of live dense LU factors by the frequency parallelism.
    // Once a batch has been contracted, only its small port matrices are needed.
    for batch in freqs.chunks(rayon::current_num_threads()) {
        let start = Instant::now();
        let states = batch
            .par_iter()
            .map(|&f| {
                solve_forward_state(
                    scene,
                    model,
                    f,
                    &z_bits,
                    rho_min,
                    rho_max,
                    h_scale,
                    full_wave,
                    allow_metal,
                    cfg.gpu_crossover_n,
                    retain,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        forward_time += start.elapsed();
        let start = Instant::now();
        let changes = (0..states.len() * n_k)
            .into_par_iter()
            .map(|index| {
                let st = &states[index / n_k];
                let ki = index % n_k;
                if !pairs[ki].is_empty() {
                    return response::gradient(&pairs[ki], scene, model, st, rho_min, rho_max);
                }
                let dz = eval_dz_port_dp(
                    scene,
                    cfg,
                    model,
                    st,
                    &params[ki].kind,
                    geom_perturbs[ki].as_ref(),
                    stack_thick_perturbs[ki].as_ref(),
                    &z_bits,
                    rho_min,
                    rho_max,
                    h_scale,
                    full_wave,
                )?;
                let ds = chain_rule_ds_from_dz(&st.s_mat, &dz, &z0);
                Ok((dz, ds))
            })
            .collect::<Result<Vec<_>>>()?;
        dz_results.extend(changes);
        fwd_states.extend(states.into_iter().map(|st| PortSample {
            freq_hz: st.freq_hz,
            omega: st.omega,
            z_port: st.z_port,
            s_mat: st.s_mat,
            used_metal: st.used_metal,
        }));
        adjoint_time += start.elapsed();
    }
    let forward_wall_ms = forward_time.as_secs_f64() * 1e3;
    let t_adj = Instant::now();
    let any_gpu = fwd_states.iter().any(|s| s.used_metal);
    if !any_gpu {
        device_info.gpu_used = false;
        device_info.resolved = "cpu".into();
        device_info.gpu_kernel_attribution = "0% GPU (pure-Rust CPU f64)".into();
    } else {
        device_info.gpu_used = true;
        device_info.resolved = "metal".into();
        device_info.gpu_kernel_attribution =
            "metal blocked complex LU Schur-complement + f64 iterative refinement".into();
    }

    // 4. Chain rule dZ_port/dp -> dS/dp, dL/dp, dR/dp, dQ/dp, dZ0/dp, dLoss_dB/dp, dSRF/dp.
    let mut gradients = Vec::with_capacity(n_k);
    for (ki, param) in params.iter().enumerate() {
        let mut per_freq = Vec::with_capacity(n_f);
        let mut im_zdd_vals = Vec::with_capacity(n_f);
        let mut dim_zdd_dp_vals = Vec::with_capacity(n_f);
        for fi in 0..n_f {
            let st = &fwd_states[fi];
            let (dz, ds) = &dz_results[fi * n_k + ki];

            let (zdd, dzdd) = extract_zdd_and_dzdd(&st.z_port, dz);
            im_zdd_vals.push(zdd.im);
            dim_zdd_dp_vals.push(dzdd.im);

            let dl_nh_dp = (dzdd.im / st.omega) * 1.0e9;
            let dr_ohm_dp = dzdd.re;
            let r_eff = zdd.re;
            let dq_dp = if r_eff.abs() > 1.0e-12 {
                (dzdd.im * r_eff - zdd.im * dzdd.re) / (r_eff * r_eff)
            } else {
                0.0
            };

            let (dz0_ohm_dp, dloss_db_dp) = if np == 2 {
                let (dz0, dloss) = chain_rule_tline_2port(&st.s_mat, ds, z0[0]);
                (Some(dz0), Some(dloss))
            } else {
                (None, None)
            };

            let mut ds_flat = Vec::with_capacity(np * np);
            let mut dz_flat = Vec::with_capacity(np * np);
            for r in 0..np {
                for c in 0..np {
                    ds_flat.push(ComplexPair::from(ds.get(r, c)));
                    dz_flat.push(ComplexPair::from(dz.get(r, c)));
                }
            }
            per_freq.push(FreqParamGradient {
                freq_hz: st.freq_hz,
                ds_dp: ds_flat,
                dz_dp: dz_flat,
                dl_nh_dp,
                dr_ohm_dp,
                dq_dp,
                dz0_ohm_dp,
                dloss_db_dp,
            });
        }

        // Implicit-function theorem for SRF sensitivity: d(f_SRF)/dp = -(d Im(Zdd)/dp) / (d Im(Zdd)/df)
        let mut dsrf_ghz_dp = None;
        for fi in 1..n_f {
            let y0 = im_zdd_vals[fi - 1];
            let y1 = im_zdd_vals[fi];
            if y0 > 0.0 && y1 <= 0.0 {
                let df = freqs[fi] - freqs[fi - 1];
                let t = y0 / (y0 - y1).max(1.0e-30);
                let dy_df = (y1 - y0) / df.max(1.0);
                let dy_dp = (1.0 - t) * dim_zdd_dp_vals[fi - 1] + t * dim_zdd_dp_vals[fi];
                if dy_df.abs() > 1.0e-30 {
                    dsrf_ghz_dp = Some((-dy_dp / dy_df) * 1.0e-9);
                }
                break;
            }
        }

        gradients.push(ParamGradientReport {
            name: param.name.clone(),
            kind: param.kind.clone(),
            dsrf_ghz_dp,
            per_freq,
        });
    }
    let adjoint_wall_ms = (adjoint_time + t_adj.elapsed()).as_secs_f64() * 1.0e3;

    let network = NetworkData {
        num_ports: np,
        z0_ohm: z0,
        frequencies_hz: freqs.to_vec(),
        s_matrices: fwd_states.into_iter().map(|s| s.s_mat).collect(),
    };

    Ok(AdjointSolveOutput {
        network,
        resolved_tier,
        num_nodes: nn,
        num_branches: nb,
        device_info,
        forward_wall_ms,
        adjoint_wall_ms,
        gradients,
    })
}

/// Independent central finite-difference oracle verifying every parameter's adjoint gradient!
pub fn verify_adjoint_vs_fd(
    scene: &Scene,
    cfg: &SolveConfig,
    params: &[AdjointParam],
    adj_out: &AdjointSolveOutput,
    rel_tol: f64,
) -> Result<Vec<FdVerificationEntry>> {
    if adj_out.resolved_tier != SolverTier::Peec && scene.bondwires.is_empty() {
        return crate::rwg_adjoint::verify_rwg_adjoint_vs_fd(scene, cfg, params, adj_out, rel_tol);
    }
    let freqs = cfg.sweep.frequencies_hz(&cfg.limits)?;
    let full_wave = adj_out.resolved_tier != SolverTier::Peec;
    let model = if full_wave {
        crate::mpie::build_mpie_model(scene, cfg)?
    } else {
        build_peec_model(scene, cfg)?
    };
    let (_, rho_min, rho_max) = compute_model_radial_bounds(&model);
    let h_scale = (rho_min * 20.0).max(1.0e-8);
    let np = model.ports.len();
    let mut report = Vec::with_capacity(params.len());
    for (ki, param) in params.iter().enumerate() {
        let mut max_abs = 0.0_f64;
        let mut max_ref = 0.0_f64;
        let mut sign_ok = true;

        // A remeshed oracle uses the same bounds a standalone forward run would select.
        let bounds = |trial: &PeecModel| {
            if !full_wave && remesh::uses_remesh(&param.kind) {
                let (_, lo, hi) = compute_model_radial_bounds(trial);
                (lo, hi, (lo * 20.).max(1e-8))
            } else {
                (rho_min, rho_max, h_scale)
            }
        };
        let forward = |scene: &Scene, trial: &PeecModel, freq_hz: f64| {
            let (lo, hi, h_scale) = bounds(trial);
            solve_forward_state(
                scene,
                trial,
                freq_hz,
                &collect_z_bits(trial),
                lo,
                hi,
                h_scale,
                full_wave,
                false,
                cfg.gpu_crossover_n,
                false,
            )
        };
        let trials = build_fd_perturbed_pairs(scene, cfg, &model, full_wave, &param.kind)?;
        for (fi, &freq_hz) in freqs.iter().enumerate() {
            let mut fd_ds = CMat::zeros(np);
            for (sc_p, sc_m, mod_p, mod_m, h) in &trials {
                let st_p = forward(sc_p, mod_p, freq_hz)?;
                let st_m = forward(sc_m, mod_m, freq_hz)?;
                let inv_2h = 0.5 / h;
                for (fd, (p, m)) in fd_ds
                    .data
                    .iter_mut()
                    .zip(st_p.s_mat.data.iter().zip(&st_m.s_mat.data))
                {
                    *fd += (p - m) * inv_2h;
                }
            }
            let adj_ds = &adj_out.gradients[ki].per_freq[fi].ds_dp;
            for r in 0..np {
                for c in 0..np {
                    let fd = fd_ds.get(r, c);
                    let a_pair = adj_ds[r * np + c];
                    let adj = Complex64::new(a_pair.re, a_pair.im);
                    let err = (adj - fd).norm();
                    max_abs = max_abs.max(err);
                    max_ref = max_ref.max(fd.norm());
                    if fd.re.abs() > 1.0e-8 * max_ref.max(1.0) && adj.re * fd.re < 0.0 {
                        sign_ok = false;
                    }
                    if fd.im.abs() > 1.0e-8 * max_ref.max(1.0) && adj.im * fd.im < 0.0 {
                        sign_ok = false;
                    }
                }
            }
        }
        let rel = if max_ref > 1.0e-18 {
            max_abs / max_ref
        } else {
            max_abs
        };
        report.push(FdVerificationEntry {
            name: param.name.clone(),
            max_s_rel_err: rel,
            max_s_abs_err: max_abs,
            sign_match: sign_ok,
            passed: sign_ok && rel <= rel_tol,
        });
    }
    Ok(report)
}

// ============================================================================
// Single-Frequency Forward State Assembly (Shared by PEEC & Full-Wave MPIE)
// ============================================================================

type Tables = BTreeMap<(u64, u64), RadialGreenTable>;

fn build_tables(
    scene: &Scene,
    f_eff: f64,
    z_levels: &[u64],
    rho_min: f64,
    rho_max: f64,
    n_rad: usize,
) -> Tables {
    let medium = StratifiedMedium::from_stackup(&scene.stackup, f_eff);
    let mut tables: BTreeMap<(u64, u64), RadialGreenTable> = BTreeMap::new();
    for (ia, &za) in z_levels.iter().enumerate() {
        for &zb in &z_levels[ia..] {
            let za_m = f64::from_bits(za);
            let zb_m = f64::from_bits(zb);
            let key = if za <= zb { (za, zb) } else { (zb, za) };
            tables
                .entry(key)
                .or_insert_with(|| medium.build_radial_table(za_m, zb_m, rho_min, rho_max, n_rad));
        }
    }
    tables
}

/// Shared by the forward assembly and the two sparse changes to the branch matrix.
fn branch_entry<'a>(
    model: &PeecModel,
    i: usize,
    k: usize,
    f_eff: f64,
    full_wave: bool,
    lookup: &impl Fn(f64, f64) -> &'a RadialGreenTable,
) -> Complex64 {
    let a = &model.branches[i];
    let b = &model.branches[k];
    if a.is_port_tie || b.is_port_tie {
        return Complex64::new(if i == k { 1.0e-6 } else { 0.0 }, 0.);
    }
    if i != k
        && (a.dir[0] * b.dir[0] + a.dir[1] * b.dir[1]).abs() <= 1.0e-12
        && (a.dir[2] * b.dir[2]).abs() <= 1.0e-12
    {
        return Complex64::default();
    }
    let tbl = lookup(a.mid[2], b.mid[2]);
    let free = model.l_free[i * model.branches.len() + k];
    let mut z = if i == k {
        branch_internal_impedance(a, f_eff)
    } else {
        Complex64::default()
    };
    let l = if full_wave {
        if i == k {
            mpie_branch_self_inductance(a, free, tbl, model.bottom_is_pec, model.z_bot_m)
        } else {
            mpie_branch_mutual_inductance(a, b, free, tbl, model.bottom_is_pec, model.z_bot_m)
        }
    } else {
        z.im += bundle_common_mode_reactance(a, b, f_eff);
        Complex64::new(free, 0.)
            + branch_substrate_delta_inductance(a, b, tbl, model.bottom_is_pec, model.z_bot_m)
    };
    z + Complex64::new(0., TWO_PI * f_eff) * l
}

#[allow(clippy::too_many_arguments)]
fn solve_forward_state(
    scene: &Scene,
    model: &PeecModel,
    freq_hz: f64,
    z_levels: &[u64],
    rho_min: f64,
    rho_max: f64,
    h_scale: f64,
    full_wave: bool,
    allow_metal: bool,
    gpu_crossover_n: usize,
    retain: bool,
) -> Result<ForwardFreqState> {
    let nb = model.branches.len();
    let nn = model.nodes.len();
    let np = model.ports.len();
    let z0: Vec<f64> = model.ports.iter().map(|p| p.z0_ohm).collect();
    let f_eff = freq_hz.max(1.0e5);
    let omega = TWO_PI * f_eff;
    let j = Complex64::new(0.0, 1.0);
    let inv_jw = Complex64::new(0.0, -1.0 / omega);
    let n_rad = if full_wave { 36 } else { 28 };

    let tables = build_tables(scene, f_eff, z_levels, rho_min, rho_max, n_rad);
    let lookup_table = |za: f64, zb: f64| -> &RadialGreenTable {
        let qa = za.to_bits();
        let qb = zb.to_bits();
        let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
        &tables[&key]
    };

    // Assemble P(omega) using bit-exact cache keys (never quantize to 1 nm so FD & adjoint are C^inf smooth!)
    let has_thick_3d = model.nodes.iter().any(|n| n.is_thick_3d);
    let (p_mat, lift_state) = if has_thick_3d {
        assemble_condensed_p_matrix(
            &model.nodes,
            model.panel_cache.as_ref(),
            |za, zb| lookup_table(za, zb),
            h_scale,
            true,
        )?
    } else {
        let mut self_p_cache: BTreeMap<(u64, u64, u64, u64), Complex64> = BTreeMap::new();
        let mut p_mat = vec![Complex64::new(0.0, 0.0); nn * nn];
        for i in 0..nn {
            let ni = &model.nodes[i];
            let key = (
                ni.pos[2].to_bits(),
                ni.du.to_bits(),
                ni.dv.to_bits(),
                ni.wire_radius.to_bits(),
            );
            let pii = *self_p_cache.entry(key).or_insert_with(|| {
                let tbl_ii = lookup_table(ni.pos[2], ni.pos[2]);
                if full_wave {
                    mpie_panel_self_potential(ni, tbl_ii, h_scale)
                } else {
                    panel_self_potential(ni, tbl_ii, h_scale)
                }
            });
            p_mat[i * nn + i] = pii;
            for k in (i + 1)..nn {
                let nk = &model.nodes[k];
                let tbl_ik = lookup_table(ni.pos[2], nk.pos[2]);
                let pik = if full_wave {
                    mpie_panel_mutual_potential(ni, nk, tbl_ik, h_scale)
                } else {
                    panel_mutual_potential(ni, nk, tbl_ik, h_scale)
                };
                p_mat[i * nn + k] = pik;
                p_mat[k * nn + i] = pik;
            }
        }
        (p_mat, None)
    };

    // Assemble Z_b(omega)
    let mut z_b = vec![Complex64::new(0.0, 0.0); nb * nb];
    for i in 0..nb {
        for k in i..nb {
            let z = branch_entry(model, i, k, f_eff, full_wave, &lookup_table);
            z_b[i * nb + k] = z;
            z_b[k * nb + i] = z;
        }
    }

    // Z_sys = Z_b + (1/jw) * A^T P A
    let mut z_sys = if full_wave {
        std::mem::take(&mut z_b)
    } else {
        z_b.clone()
    };
    for i in 0..nb {
        let u1 = model.branches[i].n_start;
        let v1 = model.branches[i].n_end;
        for k in i..nb {
            let u2 = model.branches[k].n_start;
            let v2 = model.branches[k].n_end;
            let mut atpa = p_mat[u1 * nn + u2];
            if let Some(ve2) = v2 {
                atpa -= p_mat[u1 * nn + ve2];
            }
            if let Some(ve1) = v1 {
                atpa -= p_mat[ve1 * nn + u2];
                if let Some(ve2) = v2 {
                    atpa += p_mat[ve1 * nn + ve2];
                }
            }
            let term = inv_jw * atpa;
            z_sys[i * nb + k] += term;
            if i != k {
                z_sys[k * nb + i] += term;
            }
        }
    }

    // Port RHS columns
    let mut p_e: Vec<Vec<Complex64>> = Vec::with_capacity(np);
    let mut rhs_cols: Vec<Vec<Complex64>> = Vec::with_capacity(np);
    for port in &model.ports {
        let mut pe = vec![Complex64::new(0.0, 0.0); nn];
        for &(nid, w) in &port.pos_nodes {
            for r in 0..nn {
                pe[r] += p_mat[r * nn + nid] * w;
            }
        }
        for &(nid, w) in &port.neg_nodes {
            for r in 0..nn {
                pe[r] -= p_mat[r * nn + nid] * w;
            }
        }
        let mut rhs = vec![Complex64::new(0.0, 0.0); nb];
        for b in 0..nb {
            let u = model.branches[b].n_start;
            let mut val = pe[u];
            if let Some(v) = model.branches[b].n_end {
                val -= pe[v];
            }
            rhs[b] = inv_jw * val;
        }
        p_e.push(pe);
        rhs_cols.push(rhs);
    }

    let mut branch_lu = None;
    let (solutions, used_metal) = if retain && nb > 0 {
        // Only the CPU backend exposes reusable factors.
        let lu = FactoredComplexCpu::factor(&z_sys, nb)?;
        let currents = lu.solve(&rhs_cols)?;
        branch_lu = Some(lu);
        (currents, false)
    } else if nb > 0 {
        let res = solve_complex_dense(&z_sys, nb, &rhs_cols, allow_metal, gpu_crossover_n)?;
        (res.solutions, res.used_metal_gpu)
    } else {
        (vec![Vec::new(); np], false)
    };

    // Extract Z_port and nodal charge-current vectors q_p = e_p - A * I_b[p]
    let l_port_z = compute_vertical_port_inductance(&model.ports, &model.nodes);
    let mut z_port = CMat::zeros(np);
    for p in 0..np {
        for q in p..np {
            let mut t1 = Complex64::new(0.0, 0.0);
            for &(nid, w) in &model.ports[q].pos_nodes {
                t1 += p_e[p][nid] * w;
            }
            for &(nid, w) in &model.ports[q].neg_nodes {
                t1 -= p_e[p][nid] * w;
            }
            let mut t2 = Complex64::new(0.0, 0.0);
            for b in 0..nb {
                t2 += rhs_cols[q][b] * solutions[p][b];
            }
            let z_qp = inv_jw * t1 - t2 + j * omega * l_port_z[q * np + p];
            z_port.set(q, p, z_qp);
            z_port.set(p, q, z_qp);
        }
    }

    let mut q_node = Vec::with_capacity(np);
    for p in 0..np {
        let mut qv = vec![Complex64::new(0.0, 0.0); nn];
        for &(nid, w) in &model.ports[p].pos_nodes {
            qv[nid] += Complex64::new(w, 0.0);
        }
        for &(nid, w) in &model.ports[p].neg_nodes {
            qv[nid] -= Complex64::new(w, 0.0);
        }
        for b in 0..nb {
            let ib = solutions[p][b];
            qv[model.branches[b].n_start] -= ib;
            if let Some(v) = model.branches[b].n_end {
                qv[v] += ib;
            }
        }
        q_node.push(qv);
    }

    let mut surface = None;
    let (panels, q_panel) = if let Some((lift, lu)) = lift_state {
        let mut qp_all = Vec::with_capacity(np);
        for qv in &q_node {
            let mut qp = vec![Complex64::new(0.0, 0.0); lift.n_panels];
            for f in 0..lift.n_panels {
                let mut acc = Complex64::new(0.0, 0.0);
                let row_off = f * lift.n_nodes;
                for n_idx in 0..lift.n_nodes {
                    acc += lift.lift_mat[row_off + n_idx] * qv[n_idx];
                }
                qp[f] = acc;
            }
            qp_all.push(qp);
        }
        if retain {
            surface = Some((lift.lift_mat, lu));
        }
        (Some(lift.panels), Some(qp_all))
    } else {
        (None, None)
    };

    let mut s_mat = z_to_s(&z_port, &z0)?;
    if !full_wave {
        s_mat = response::stationary_s(
            &s_mat, &z0, &z_b, &p_mat, &l_port_z, &solutions, &q_node, inv_jw, omega,
        );
    }
    Ok(ForwardFreqState {
        freq_hz: f_eff,
        omega,
        inv_jw,
        tables,
        z_port,
        s_mat,
        i_b: solutions,
        q_node,
        panels,
        q_panel,
        factors: retain.then_some(response::Factors { branch_lu, surface }),
        used_metal,
    })
}

// ============================================================================
// Reciprocal Adjoint Bilinear Form Evaluator (ZERO Extra LU Factorizations!)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn eval_dz_port_dp(
    scene: &Scene,
    _cfg: &SolveConfig,
    model: &PeecModel,
    st: &ForwardFreqState,
    kind: &AdjointParamKind,
    geom_opt: Option<&GeomPerturb>,
    stack_thick_opt: Option<&StackThickPerturb>,
    z_levels: &[u64],
    rho_min: f64,
    rho_max: f64,
    h_scale: f64,
    full_wave: bool,
) -> Result<CMat> {
    let nb = model.branches.len();
    let nn = model.nodes.len();
    let np = model.ports.len();
    let mut dz_port = CMat::zeros(np);

    match kind {
        // 1. Diagonal-only analytical conductor impedance parameters (O(N_b) microseconds!).
        AdjointParamKind::ConductorRoughness { conductor } => {
            let li = find_conductor_idx(scene, conductor)?;
            let cond = &scene.stackup.conductors[li];
            let dzs = d_surface_impedance_d_rq_um(
                st.freq_hz,
                cond.sigma_s_per_m,
                (cond.thickness_nm as f64) * NM_TO_M,
                cond.roughness,
                SheetExcitation::Symmetric,
            );
            let h_r = 1.0e-5_f64;
            let bump_r = |r: RoughnessModel, d: f64| -> RoughnessModel {
                match r {
                    RoughnessModel::HuraySnowball {
                        snowball_radius_um,
                        surface_ratio,
                    } => RoughnessModel::HuraySnowball {
                        snowball_radius_um: (snowball_radius_um + d).max(1.0e-6),
                        surface_ratio,
                    },
                    RoughnessModel::HammerstadJensen { rq_um } => {
                        RoughnessModel::HammerstadJensen {
                            rq_um: (rq_um + d).max(0.0),
                        }
                    }
                    RoughnessModel::Groisse { rq_um } => RoughnessModel::Groisse {
                        rq_um: (rq_um + d).max(0.0),
                    },
                    RoughnessModel::Smooth => RoughnessModel::Smooth,
                }
            };
            for b in 0..nb {
                let br = &model.branches[b];
                if br.is_port_tie || br.layer_idx != Some(li) {
                    continue;
                }
                let dz_bb = if br.exposed_perim_m.is_some() {
                    let mut bp = br.clone();
                    bp.roughness = bump_r(bp.roughness, h_r);
                    let mut bm = br.clone();
                    bm.roughness = bump_r(bm.roughness, -h_r);
                    let d_int = (branch_internal_impedance(&bp, st.freq_hz)
                        - branch_internal_impedance(&bm, st.freq_hz))
                        * (0.5 / h_r);
                    if !full_wave {
                        for k in b..nb {
                            let bk = &model.branches[k];
                            if bk.exposed_perim_m.is_some()
                                && bk.n_start == br.n_start
                                && bk.n_end == br.n_end
                            {
                                let mut bkp = bk.clone();
                                bkp.roughness = bump_r(bkp.roughness, h_r);
                                let mut bkm = bk.clone();
                                bkm.roughness = bump_r(bkm.roughness, -h_r);
                                let dcm = (bundle_common_mode_reactance(&bp, &bkp, st.freq_hz)
                                    - bundle_common_mode_reactance(&bm, &bkm, st.freq_hz))
                                    * (0.5 / h_r);
                                if dcm.abs() > 0.0 {
                                    let val = Complex64::new(0.0, dcm);
                                    if k == b {
                                        accumulate_diag_zb(&mut dz_port, &st.i_b, b, val);
                                    } else {
                                        accumulate_sym_zb(&mut dz_port, &st.i_b, b, k, val);
                                    }
                                }
                            }
                        }
                    }
                    d_int
                } else {
                    dzs * (br.length / br.width.max(1.0e-12))
                };
                accumulate_diag_zb(&mut dz_port, &st.i_b, b, dz_bb);
            }
            Ok(dz_port)
        }
        AdjointParamKind::ConductorSigma { conductor } => {
            let li = find_conductor_idx(scene, conductor)?;
            let cond = &scene.stackup.conductors[li];
            let h = (cond.sigma_s_per_m * 1.0e-6).max(1.0);
            let inv_2h = 0.5 / h;
            for b in 0..nb {
                let br = &model.branches[b];
                if br.is_port_tie || br.layer_idx != Some(li) {
                    continue;
                }
                let mut bp = br.clone();
                bp.sigma += h;
                let mut bm = br.clone();
                bm.sigma = (bm.sigma - h).max(1.0);
                let dz_bb = (branch_internal_impedance(&bp, st.freq_hz)
                    - branch_internal_impedance(&bm, st.freq_hz))
                    * inv_2h;
                accumulate_diag_zb(&mut dz_port, &st.i_b, b, dz_bb);
                if !full_wave && br.exposed_perim_m.is_some() {
                    for k in b..nb {
                        let bk = &model.branches[k];
                        if bk.exposed_perim_m.is_some()
                            && bk.n_start == br.n_start
                            && bk.n_end == br.n_end
                        {
                            let mut bkp = bk.clone();
                            bkp.sigma += h;
                            let mut bkm = bk.clone();
                            bkm.sigma = (bkm.sigma - h).max(1.0);
                            let dcm = (bundle_common_mode_reactance(&bp, &bkp, st.freq_hz)
                                - bundle_common_mode_reactance(&bm, &bkm, st.freq_hz))
                                * inv_2h;
                            if dcm.abs() > 0.0 {
                                let val = Complex64::new(0.0, dcm);
                                if k == b {
                                    accumulate_diag_zb(&mut dz_port, &st.i_b, b, val);
                                } else {
                                    accumulate_sym_zb(&mut dz_port, &st.i_b, b, k, val);
                                }
                            }
                        }
                    }
                }
            }
            Ok(dz_port)
        }
        AdjointParamKind::ConductorThickness { conductor } => {
            let li = find_conductor_idx(scene, conductor)?;
            let cond = &scene.stackup.conductors[li];
            let t0 = (cond.thickness_nm as f64) * NM_TO_M;
            let h = (t0 * 1.0e-5).max(1.0e-11);
            let inv_2h = 0.5 / h;
            let jw = Complex64::new(0.0, st.omega);
            for i in 0..nb {
                let bi = &model.branches[i];
                if bi.is_port_tie || bi.layer_idx != Some(li) {
                    continue;
                }
                let mut bp = bi.clone();
                bp.thickness += h;
                let mut bm = bi.clone();
                bm.thickness = (bm.thickness - h).max(1.0e-10);
                let dz_int = (branch_internal_impedance(&bp, st.freq_hz)
                    - branch_internal_impedance(&bm, st.freq_hz))
                    * inv_2h;
                let dl_self =
                    (branch_self_inductance_ext(&bp) - branch_self_inductance_ext(&bm)) * inv_2h;
                accumulate_diag_zb(&mut dz_port, &st.i_b, i, dz_int + jw * dl_self);

                // Mutual L_free depends on thickness only for non-thin-sheet branches.
                if !bi.is_thin_sheet {
                    for k in 0..nb {
                        if k == i || model.branches[k].is_port_tie {
                            continue;
                        }
                        let bk = &model.branches[k];
                        let mut bkp = bk.clone();
                        let mut bkm = bk.clone();
                        if bk.layer_idx == Some(li) {
                            bkp.thickness += h;
                            bkm.thickness = (bkm.thickness - h).max(1.0e-10);
                            if k < i {
                                continue; // handle symmetric pair once!
                            }
                        }
                        let dm = (branch_mutual_inductance_free(&bp, &bkp)
                            - branch_mutual_inductance_free(&bm, &bkm))
                            * inv_2h;
                        if dm.abs() > 0.0 {
                            accumulate_sym_zb(&mut dz_port, &st.i_b, i, k, jw * dm);
                        }
                    }
                }
            }
            Ok(dz_port)
        }

        AdjointParamKind::StackupThickness { .. } => {
            let stp = stack_thick_opt.ok_or_else(|| SolverError::Coded {
                code: "EMS_ADJOINT_PARAM",
                message: "missing precomputed StackupThickness perturbation".into(),
            })?;
            let st_p = solve_forward_state(
                &stp.sc_p,
                &stp.m_p,
                st.freq_hz,
                &stp.zl_p,
                rho_min,
                rho_max,
                h_scale,
                full_wave,
                false,
                usize::MAX,
                false,
            )?;
            let inv_h = 1.0 / stp.h;
            for r in 0..np {
                for c in 0..np {
                    dz_port.set(r, c, (st_p.z_port.get(r, c) - st.z_port.get(r, c)) * inv_h);
                }
            }
            Ok(dz_port)
        }
        // 2. Stackup dielectric parameters: differentiate ONLY the 1D radial Green's tables,
        //    reusing the already-computed nominal `st.tables` (cutting Sommerfeld builds 2x!).
        //    Every geometric / static term (`l_free`, `m_img_exact`, `g_static`, `rect_inv_r`)
        //    is independent of dielectric constants and cancels analytically.
        AdjointParamKind::StackupEpsR { .. }
        | AdjointParamKind::StackupTanDelta { .. }
        | AdjointParamKind::StackupSigma { .. } => {
            let (st_plus, h) = perturb_stackup_forward_for_param(&scene.stackup, kind)?;
            let inv_h = 1.0 / h;
            let n_rad = if full_wave { 36 } else { 28 };
            let med_p = StratifiedMedium::from_stackup(&st_plus, st.freq_hz);

            let mut z_pairs: Vec<(u64, u64)> = Vec::new();
            for (ia, &za) in z_levels.iter().enumerate() {
                for &zb in &z_levels[ia..] {
                    let key = if za <= zb { (za, zb) } else { (zb, za) };
                    z_pairs.push(key);
                }
            }
            let built: Vec<((u64, u64), RadialGreenTable, DiffGreenTable)> = z_pairs
                .into_par_iter()
                .map(|key| {
                    let za_m = f64::from_bits(key.0);
                    let zb_m = f64::from_bits(key.1);
                    let tp = med_p.build_radial_table(za_m, zb_m, rho_min, rho_max, n_rad);
                    let t0 = &st.tables[&key];
                    let dt = DiffGreenTable::from_pair(&tp, t0, inv_h);
                    (key, tp, dt)
                })
                .collect();

            let mut tbls_p: BTreeMap<(u64, u64), RadialGreenTable> = BTreeMap::new();
            let mut dtbls: BTreeMap<(u64, u64), DiffGreenTable> = BTreeMap::new();
            for (key, tp, dt) in built {
                tbls_p.insert(key, tp);
                dtbls.insert(key, dt);
            }
            let tbls_m = &st.tables;
            let inv_2h = inv_h;
            let get_dtbl = |za: f64, zb: f64| -> &DiffGreenTable {
                let qa = za.to_bits();
                let qb = zb.to_bits();
                let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
                &dtbls[&key]
            };

            if let (Some(panels), Some(q_panel)) = (&st.panels, &st.q_panel) {
                // Exact lifted 3D surface-panel contraction: q_panel^T (dP_surf / dp) q_panel!
                // Uses dense O(1) z-level lookup tables + precomputed `panel_cache.near_inv_r_4pi`
                // so near pairs skip redundant `rect_pair_inv_r_3d` and far pairs evaluate `DiffGreenTable` directly.
                let ns = panels.len();
                let mut z_uniq: Vec<u64> = panels.iter().map(|p| p.z_eval.to_bits()).collect();
                z_uniq.sort_unstable();
                z_uniq.dedup();
                let nz_u = z_uniq.len();
                let p_z_idx: Vec<usize> = panels
                    .iter()
                    .map(|p| z_uniq.binary_search(&p.z_eval.to_bits()).unwrap_or(0))
                    .collect();
                let lookup_p = |za: f64, zb: f64| -> &RadialGreenTable {
                    let qa = za.to_bits();
                    let qb = zb.to_bits();
                    let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
                    &tbls_p[&key]
                };
                let lookup_m = |za: f64, zb: f64| -> &RadialGreenTable {
                    let qa = za.to_bits();
                    let qb = zb.to_bits();
                    let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
                    &tbls_m[&key]
                };
                let mut tbl_p_grid: Vec<&RadialGreenTable> = Vec::with_capacity(nz_u * nz_u);
                let mut tbl_m_grid: Vec<&RadialGreenTable> = Vec::with_capacity(nz_u * nz_u);
                let mut dt_grid: Vec<&DiffGreenTable> = Vec::with_capacity(nz_u * nz_u);
                for &za in &z_uniq {
                    let za_m = f64::from_bits(za);
                    for &zb in &z_uniq {
                        let zb_m = f64::from_bits(zb);
                        tbl_p_grid.push(lookup_p(za_m, zb_m));
                        tbl_m_grid.push(lookup_m(za_m, zb_m));
                        dt_grid.push(get_dtbl(za_m, zb_m));
                    }
                }
                let mut self_dp_cache: BTreeMap<(u8, u64, u64, u64, u64), Complex64> =
                    BTreeMap::new();
                let mut diag_dp = Vec::with_capacity(ns);
                for i in 0..ns {
                    let pi = &panels[i];
                    let zi = p_z_idx[i];
                    let ftag = if pi.face == PanelFace::Horizontal {
                        0u8
                    } else {
                        1u8
                    };
                    let key = (
                        ftag,
                        pi.z_eval.to_bits(),
                        pi.du.to_bits(),
                        pi.dv.to_bits(),
                        pi.wire_radius.to_bits(),
                    );
                    let dpii = *self_dp_cache.entry(key).or_insert_with(|| {
                        let vp_ii =
                            surface_panel_self_potential(pi, tbl_p_grid[zi * nz_u + zi], h_scale);
                        let vm_ii =
                            surface_panel_self_potential(pi, tbl_m_grid[zi * nz_u + zi], h_scale);
                        (vp_ii - vm_ii) * inv_2h
                    });
                    diag_dp.push(dpii);
                }
                let cache_opt = model.panel_cache.as_ref().filter(|c| c.panels.len() == ns);
                let p_contrib: CMat = (0..ns)
                    .into_par_iter()
                    .map(|i| {
                        let mut loc = CMat::zeros(np);
                        let pi = &panels[i];
                        let zi = p_z_idx[i];
                        let dpii = diag_dp[i];
                        if dpii.norm() > 0.0 {
                            accumulate_diag_p(&mut loc, q_panel, i, st.inv_jw * dpii);
                        }
                        if let Some(cache) = cache_opt {
                            let near_row = &cache.near_inv_r_4pi[i];
                            let mut near_cursor = 0usize;
                            for k in (i + 1)..ns {
                                let pk = &panels[k];
                                let zk = p_z_idx[k];
                                let dpik = if near_cursor < near_row.len()
                                    && near_row[near_cursor].0 == k
                                {
                                    let inv_r_4pi = near_row[near_cursor].1;
                                    near_cursor += 1;
                                    let tp_ab = tbl_p_grid[zi * nz_u + zk];
                                    let tp_aa = tbl_p_grid[zi * nz_u + zi];
                                    let tp_bb = tbl_p_grid[zk * nz_u + zk];
                                    let tm_ab = tbl_m_grid[zi * nz_u + zk];
                                    let tm_aa = tbl_m_grid[zi * nz_u + zi];
                                    let tm_bb = tbl_m_grid[zk * nz_u + zk];
                                    let vp_ik = surface_panel_mutual_potential_cached(
                                        pi,
                                        pk,
                                        Some(inv_r_4pi),
                                        &|za, zb| {
                                            if za.to_bits() == pi.z_eval.to_bits()
                                                && zb.to_bits() == pk.z_eval.to_bits()
                                            {
                                                tp_ab
                                            } else if za.to_bits() == pi.z_eval.to_bits()
                                                && zb.to_bits() == pi.z_eval.to_bits()
                                            {
                                                tp_aa
                                            } else {
                                                tp_bb
                                            }
                                        },
                                        h_scale,
                                    );
                                    let vm_ik = surface_panel_mutual_potential_cached(
                                        pi,
                                        pk,
                                        Some(inv_r_4pi),
                                        &|za, zb| {
                                            if za.to_bits() == pi.z_eval.to_bits()
                                                && zb.to_bits() == pk.z_eval.to_bits()
                                            {
                                                tm_ab
                                            } else if za.to_bits() == pi.z_eval.to_bits()
                                                && zb.to_bits() == pi.z_eval.to_bits()
                                            {
                                                tm_aa
                                            } else {
                                                tm_bb
                                            }
                                        },
                                        h_scale,
                                    );
                                    (vp_ik - vm_ik) * inv_2h
                                } else {
                                    let dt = dt_grid[zi * nz_u + zk];
                                    let rho_c = (pi.center[0] - pk.center[0])
                                        .hypot(pi.center[1] - pk.center[1]);
                                    dt.eval_gq(rho_c.max(dt.rho_min))
                                };
                                if dpik.norm() > 0.0 {
                                    accumulate_sym_p(&mut loc, q_panel, i, k, st.inv_jw * dpik);
                                }
                            }
                        } else {
                            for k in (i + 1)..ns {
                                let pk = &panels[k];
                                let vp_ik =
                                    surface_panel_mutual_potential(pi, pk, &lookup_p, h_scale);
                                let vm_ik =
                                    surface_panel_mutual_potential(pi, pk, &lookup_m, h_scale);
                                let dpik = (vp_ik - vm_ik) * inv_2h;
                                if dpik.norm() > 0.0 {
                                    accumulate_sym_p(&mut loc, q_panel, i, k, st.inv_jw * dpik);
                                }
                            }
                        }
                        loc
                    })
                    .reduce(
                        || CMat::zeros(np),
                        |mut a, b| {
                            for idx in 0..a.data.len() {
                                a.data[idx] += b.data[idx];
                            }
                            a
                        },
                    );
                for idx in 0..dz_port.data.len() {
                    dz_port.data[idx] += p_contrib.data[idx];
                }
            } else {
                // Precompute self dP_ii/dp (small distinct cache of panel shapes)
                let mut self_dp_cache: BTreeMap<(u64, u64, u64, u64), Complex64> = BTreeMap::new();
                for i in 0..nn {
                    let ni = &model.nodes[i];
                    let key = (
                        ni.pos[2].to_bits(),
                        ni.du.to_bits(),
                        ni.dv.to_bits(),
                        ni.wire_radius.to_bits(),
                    );
                    let dpii = *self_dp_cache.entry(key).or_insert_with(|| {
                        let qz = ni.pos[2].to_bits();
                        let tp = &tbls_p[&(qz, qz)];
                        let tm = &tbls_m[&(qz, qz)];
                        let (vp, vm) = if full_wave {
                            (
                                mpie_panel_self_potential(ni, tp, h_scale),
                                mpie_panel_self_potential(ni, tm, h_scale),
                            )
                        } else {
                            (
                                panel_self_potential(ni, tp, h_scale),
                                panel_self_potential(ni, tm, h_scale),
                            )
                        };
                        (vp - vm) * inv_2h
                    });
                    accumulate_diag_p(&mut dz_port, &st.q_node, i, st.inv_jw * dpii);
                }

                // Bilinear contraction over off-diagonal (i < k) pairs in parallel via DiffGreenTable
                // (zero complex exp() calls, exact analytical cancellation of static terms!).
                let p_contrib: CMat = (0..nn)
                    .into_par_iter()
                    .map(|i| {
                        let mut loc = CMat::zeros(np);
                        let ni = &model.nodes[i];
                        let aspect_i = (ni.du / ni.dv.max(1.0e-12)).max(ni.dv / ni.du.max(1.0e-12));
                        for k in (i + 1)..nn {
                            let nk = &model.nodes[k];
                            let dt = get_dtbl(ni.pos[2], nk.pos[2]);
                            let dpik = eval_diff_panel_mutual(
                                ni, nk, aspect_i, dt, &tbls_p, tbls_m, inv_2h, h_scale, full_wave,
                            );
                            if dpik.norm() > 0.0 {
                                accumulate_sym_p(&mut loc, &st.q_node, i, k, st.inv_jw * dpik);
                            }
                        }
                        loc
                    })
                    .reduce(
                        || CMat::zeros(np),
                        |mut a, b| {
                            for idx in 0..a.data.len() {
                                a.data[idx] += b.data[idx];
                            }
                            a
                        },
                    );
                for idx in 0..dz_port.data.len() {
                    dz_port.data[idx] += p_contrib.data[idx];
                }
            }

            // Bilinear contraction: I_q^T * (dZ_b/dp) * I_p in parallel.
            // All static inductance terms (`l_free`, `m_img_exact`, `g_static`, `g_img`) cancel
            // identically — ZERO `filament_neumann_integral` / `asinh` calls!
            let jw = Complex64::new(0.0, st.omega);
            const GL2_T: [f64; 2] = [0.211_324_865_405_187_13, 0.788_675_134_594_812_9];
            let zb_contrib: CMat = (0..nb)
                .into_par_iter()
                .map(|i| {
                    let mut loc = CMat::zeros(np);
                    let bi = &model.branches[i];
                    if bi.is_port_tie {
                        return loc;
                    }
                    let qz = bi.mid[2].to_bits();
                    let tp_ii = &tbls_p[&(qz, qz)];
                    let tm_ii = &tbls_m[&(qz, qz)];
                    let dl_ii = if full_wave {
                        let lp = mpie_branch_self_inductance(
                            bi,
                            model.l_free[i * nb + i],
                            tp_ii,
                            model.bottom_is_pec,
                            model.z_bot_m,
                        );
                        let lm = mpie_branch_self_inductance(
                            bi,
                            model.l_free[i * nb + i],
                            tm_ii,
                            model.bottom_is_pec,
                            model.z_bot_m,
                        );
                        (lp - lm) * inv_2h
                    } else {
                        let dt_ii = get_dtbl(bi.mid[2], bi.mid[2]);
                        let (dga_xx, dga_zz, _) = dt_ii.eval(dt_ii.rho_min);
                        let dot_hi = bi.dir[0] * bi.dir[0] + bi.dir[1] * bi.dir[1];
                        let dot_zi = bi.dir[2] * bi.dir[2];
                        (dot_hi * dga_xx + dot_zi * dga_zz) * (bi.length * bi.length)
                    };
                    if dl_ii.norm() > 0.0 {
                        accumulate_diag_zb(&mut loc, &st.i_b, i, jw * dl_ii);
                    }
                    for k in (i + 1)..nb {
                        let bk = &model.branches[k];
                        if bk.is_port_tie {
                            continue;
                        }
                        let dot_h = bi.dir[0] * bk.dir[0] + bi.dir[1] * bk.dir[1];
                        let dot_z = bi.dir[2] * bk.dir[2];
                        if dot_h.abs() <= 1.0e-12 && dot_z.abs() <= 1.0e-12 {
                            continue;
                        }
                        let dt = get_dtbl(bi.mid[2], bk.mid[2]);
                        let dx = bi.mid[0] - bk.mid[0];
                        let dy = bi.mid[1] - bk.mid[1];
                        let dz = (bi.mid[2] - bk.mid[2]).abs();
                        let rho = dx.hypot(dy);
                        let r_center = rho.hypot(dz);
                        let max_l = bi.length.max(bk.length);
                        let sum_w = bi.width + bk.width;
                        let w_far = if full_wave {
                            mpie_far_blend_weight(r_center, max_l, sum_w)
                        } else {
                            0.0
                        };
                        let dl_far = if w_far > 0.0 {
                            let mut acc = Complex64::new(0.0, 0.0);
                            for &ta in &GL2_T {
                                let pa = [
                                    bi.p_start[0] + ta * bi.length * bi.dir[0],
                                    bi.p_start[1] + ta * bi.length * bi.dir[1],
                                ];
                                for &tb in &GL2_T {
                                    let pb = [
                                        bk.p_start[0] + tb * bk.length * bk.dir[0],
                                        bk.p_start[1] + tb * bk.length * bk.dir[1],
                                    ];
                                    let r_ab = (pa[0] - pb[0]).hypot(pa[1] - pb[1]).max(dt.rho_min);
                                    let (dgx, dgz, _) = dt.eval(r_ab);
                                    acc += dot_h * dgx + dot_z * dgz;
                                }
                            }
                            0.25 * acc * (bi.length * bk.length)
                        } else {
                            Complex64::new(0.0, 0.0)
                        };
                        let dl_ik = if w_far >= 1.0 {
                            dl_far
                        } else {
                            let (dgx, dgz, _) = dt.eval(rho.max(dt.rho_min));
                            let dl_near = (dot_h * dgx + dot_z * dgz) * (bi.length * bk.length);
                            if w_far <= 0.0 {
                                dl_near
                            } else {
                                dl_near * (1.0 - w_far) + dl_far * w_far
                            }
                        };
                        if dl_ik.norm() > 0.0 {
                            accumulate_sym_zb(&mut loc, &st.i_b, i, k, jw * dl_ik);
                        }
                    }
                    loc
                })
                .reduce(
                    || CMat::zeros(np),
                    |mut a, b| {
                        for idx in 0..a.data.len() {
                            a.data[idx] += b.data[idx];
                        }
                        a
                    },
                );
            for idx in 0..dz_port.data.len() {
                dz_port.data[idx] += zb_contrib.data[idx];
            }
            Ok(dz_port)
        }

        // 3. Geometric parameters: sparse active-set bilinear contraction (ZERO LU solves!).
        _ => {
            let gp = geom_opt.ok_or_else(|| SolverError::Coded {
                code: "EMS_ADJOINT_PARAM",
                message: "missing precomputed geometric perturbation".into(),
            })?;
            let inv_2h = 0.5 / gp.h;
            let jw = Complex64::new(0.0, st.omega);

            // Check if any active node or branch moved in Z (e.g., 3D bondwire loop height).
            let moved_in_z = gp
                .active_nodes
                .iter()
                .any(|&i| (gp.nodes_plus[i].pos[2] - gp.nodes_minus[i].pos[2]).abs() > 1.0e-15)
                || gp.active_branches.iter().any(|&b| {
                    (gp.branches_plus[b].mid[2] - gp.branches_minus[b].mid[2]).abs() > 1.0e-15
                });

            // Build any new Z-level tables if a 3D bondwire changed elevation; otherwise reuse st.tables!
            let mut extra_tables: BTreeMap<(u64, u64), RadialGreenTable> = BTreeMap::new();
            if moved_in_z {
                let n_rad = if full_wave { 36 } else { 28 };
                let medium = StratifiedMedium::from_stackup(&scene.stackup, st.freq_hz);
                let mut all_z: BTreeSet<u64> = BTreeSet::new();
                for &z in z_levels {
                    all_z.insert(z);
                }
                for &i in &gp.active_nodes {
                    all_z.insert(gp.nodes_plus[i].pos[2].to_bits());
                    all_z.insert(gp.nodes_minus[i].pos[2].to_bits());
                }
                for &b in &gp.active_branches {
                    all_z.insert(gp.branches_plus[b].mid[2].to_bits());
                    all_z.insert(gp.branches_minus[b].mid[2].to_bits());
                }
                let zs: Vec<u64> = all_z.into_iter().collect();
                for (ia, &za) in zs.iter().enumerate() {
                    for &zb in &zs[ia..] {
                        let key = if za <= zb { (za, zb) } else { (zb, za) };
                        if !st.tables.contains_key(&key) {
                            extra_tables.entry(key).or_insert_with(|| {
                                medium.build_radial_table(
                                    f64::from_bits(za),
                                    f64::from_bits(zb),
                                    rho_min,
                                    rho_max,
                                    n_rad,
                                )
                            });
                        }
                    }
                }
            }

            let lookup_tbl = |za: f64, zb: f64| -> &RadialGreenTable {
                let qa = za.to_bits();
                let qb = zb.to_bits();
                let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
                st.tables
                    .get(&key)
                    .or_else(|| extra_tables.get(&key))
                    .expect("z-level table must exist")
            };

            // Sparse contraction over active nodes (or lifted 3D surface panels when thick-3D is active!).
            if let Some(q_panel) = &st.q_panel {
                let panels_p = build_surface_panels(&gp.nodes_plus);
                let panels_m = build_surface_panels(&gp.nodes_minus);
                let ns = panels_p.len();
                let active_panel_mask: Vec<bool> = panels_p
                    .iter()
                    .map(|p| gp.active_node_mask[p.node_idx])
                    .collect();
                for i in 0..ns {
                    if !active_panel_mask[i] {
                        continue;
                    }
                    let pip = &panels_p[i];
                    let pim = &panels_m[i];
                    let vp_ii = surface_panel_self_potential(
                        pip,
                        lookup_tbl(pip.z_eval, pip.z_eval),
                        h_scale,
                    );
                    let vm_ii = surface_panel_self_potential(
                        pim,
                        lookup_tbl(pim.z_eval, pim.z_eval),
                        h_scale,
                    );
                    let dpii = (vp_ii - vm_ii) * inv_2h;
                    if dpii.norm() > 0.0 {
                        accumulate_diag_p(&mut dz_port, q_panel, i, st.inv_jw * dpii);
                    }
                    for k in 0..ns {
                        if k == i || (active_panel_mask[k] && k < i) {
                            continue;
                        }
                        let pkp = &panels_p[k];
                        let pkm = &panels_m[k];
                        let vp_ik = surface_panel_mutual_potential(pip, pkp, &lookup_tbl, h_scale);
                        let vm_ik = surface_panel_mutual_potential(pim, pkm, &lookup_tbl, h_scale);
                        let dpik = (vp_ik - vm_ik) * inv_2h;
                        if dpik.norm() > 0.0 {
                            accumulate_sym_p(&mut dz_port, q_panel, i, k, st.inv_jw * dpik);
                        }
                    }
                }
            } else {
                for &i in &gp.active_nodes {
                    let nip = &gp.nodes_plus[i];
                    let nim = &gp.nodes_minus[i];
                    let tp = lookup_tbl(nip.pos[2], nip.pos[2]);
                    let tm = lookup_tbl(nim.pos[2], nim.pos[2]);
                    let (vp, vm) = if full_wave {
                        (
                            mpie_panel_self_potential(nip, tp, h_scale),
                            mpie_panel_self_potential(nim, tm, h_scale),
                        )
                    } else {
                        (
                            panel_self_potential(nip, tp, h_scale),
                            panel_self_potential(nim, tm, h_scale),
                        )
                    };
                    let dpii = (vp - vm) * inv_2h;
                    if dpii.norm() > 0.0 {
                        accumulate_diag_p(&mut dz_port, &st.q_node, i, st.inv_jw * dpii);
                    }

                    for k in 0..nn {
                        if k == i || (gp.active_node_mask[k] && k < i) {
                            continue; // symmetric pair visited once!
                        }
                        let nkp = &gp.nodes_plus[k];
                        let nkm = &gp.nodes_minus[k];
                        let tp = lookup_tbl(nip.pos[2], nkp.pos[2]);
                        let tm = lookup_tbl(nim.pos[2], nkm.pos[2]);
                        let (vp, vm) = if full_wave {
                            (
                                mpie_panel_mutual_potential(nip, nkp, tp, h_scale),
                                mpie_panel_mutual_potential(nim, nkm, tm, h_scale),
                            )
                        } else {
                            (
                                panel_mutual_potential(nip, nkp, tp, h_scale),
                                panel_mutual_potential(nim, nkm, tm, h_scale),
                            )
                        };
                        let dpik = (vp - vm) * inv_2h;
                        if dpik.norm() > 0.0 {
                            accumulate_sym_p(&mut dz_port, &st.q_node, i, k, st.inv_jw * dpik);
                        }
                    }
                }
            }

            // Sparse contraction over active branches (touches ONLY pairs where i or k is active!).
            for &i in &gp.active_branches {
                let bip = &gp.branches_plus[i];
                let bim = &gp.branches_minus[i];
                if bip.is_port_tie {
                    continue;
                }
                let zp_int = branch_internal_impedance(bip, st.freq_hz);
                let zm_int = branch_internal_impedance(bim, st.freq_hz);
                let lp_free = branch_self_inductance_ext(bip);
                let lm_free = branch_self_inductance_ext(bim);
                let tp = lookup_tbl(bip.mid[2], bip.mid[2]);
                let tm = lookup_tbl(bim.mid[2], bim.mid[2]);
                let (lp_tot, lm_tot) = if full_wave {
                    (
                        mpie_branch_self_inductance(
                            bip,
                            lp_free,
                            tp,
                            model.bottom_is_pec,
                            model.z_bot_m,
                        ),
                        mpie_branch_self_inductance(
                            bim,
                            lm_free,
                            tm,
                            model.bottom_is_pec,
                            model.z_bot_m,
                        ),
                    )
                } else {
                    (
                        Complex64::new(lp_free, 0.0)
                            + branch_substrate_delta_inductance(
                                bip,
                                bip,
                                tp,
                                model.bottom_is_pec,
                                model.z_bot_m,
                            ),
                        Complex64::new(lm_free, 0.0)
                            + branch_substrate_delta_inductance(
                                bim,
                                bim,
                                tm,
                                model.bottom_is_pec,
                                model.z_bot_m,
                            ),
                    )
                };
                let dx_cm_p = if !full_wave {
                    bundle_common_mode_reactance(bip, bip, st.freq_hz)
                } else {
                    0.0
                };
                let dx_cm_m = if !full_wave {
                    bundle_common_mode_reactance(bim, bim, st.freq_hz)
                } else {
                    0.0
                };
                let dz_ii = ((zp_int + Complex64::new(0.0, dx_cm_p) + jw * lp_tot)
                    - (zm_int + Complex64::new(0.0, dx_cm_m) + jw * lm_tot))
                    * inv_2h;
                if dz_ii.norm() > 0.0 {
                    accumulate_diag_zb(&mut dz_port, &st.i_b, i, dz_ii);
                }

                for k in 0..nb {
                    if k == i || (gp.active_branch_mask[k] && k < i) {
                        continue;
                    }
                    let bkp = &gp.branches_plus[k];
                    let bkm = &gp.branches_minus[k];
                    if bkp.is_port_tie {
                        continue;
                    }
                    let dot_hp = bip.dir[0] * bkp.dir[0] + bip.dir[1] * bkp.dir[1];
                    let dot_zp = bip.dir[2] * bkp.dir[2];
                    let dot_hm = bim.dir[0] * bkm.dir[0] + bim.dir[1] * bkm.dir[1];
                    let dot_zm = bim.dir[2] * bkm.dir[2];
                    if dot_hp.abs() <= 1.0e-12
                        && dot_zp.abs() <= 1.0e-12
                        && dot_hm.abs() <= 1.0e-12
                        && dot_zm.abs() <= 1.0e-12
                    {
                        continue;
                    }
                    let mp_free = branch_mutual_inductance_free(bip, bkp);
                    let mm_free = branch_mutual_inductance_free(bim, bkm);
                    let tp = lookup_tbl(bip.mid[2], bkp.mid[2]);
                    let tm = lookup_tbl(bim.mid[2], bkm.mid[2]);
                    let (mp_tot, mm_tot) = if full_wave {
                        (
                            mpie_branch_mutual_inductance(
                                bip,
                                bkp,
                                mp_free,
                                tp,
                                model.bottom_is_pec,
                                model.z_bot_m,
                            ),
                            mpie_branch_mutual_inductance(
                                bim,
                                bkm,
                                mm_free,
                                tm,
                                model.bottom_is_pec,
                                model.z_bot_m,
                            ),
                        )
                    } else {
                        (
                            Complex64::new(mp_free, 0.0)
                                + branch_substrate_delta_inductance(
                                    bip,
                                    bkp,
                                    tp,
                                    model.bottom_is_pec,
                                    model.z_bot_m,
                                ),
                            Complex64::new(mm_free, 0.0)
                                + branch_substrate_delta_inductance(
                                    bim,
                                    bkm,
                                    tm,
                                    model.bottom_is_pec,
                                    model.z_bot_m,
                                ),
                        )
                    };
                    let dx_cm_p = if !full_wave {
                        bundle_common_mode_reactance(bip, bkp, st.freq_hz)
                    } else {
                        0.0
                    };
                    let dx_cm_m = if !full_wave {
                        bundle_common_mode_reactance(bim, bkm, st.freq_hz)
                    } else {
                        0.0
                    };
                    let dz_ik =
                        (Complex64::new(0.0, dx_cm_p - dx_cm_m) + jw * (mp_tot - mm_tot)) * inv_2h;
                    if dz_ik.norm() > 0.0 {
                        accumulate_sym_zb(&mut dz_port, &st.i_b, i, k, dz_ik);
                    }
                }
            }

            // Exact derivative of vertical lumped-port sheet partial inductance `j*w * dL_port_z/dp`.
            let lp_vp = compute_vertical_port_inductance(&model.ports, &gp.nodes_plus);
            let lm_vp = compute_vertical_port_inductance(&model.ports, &gp.nodes_minus);
            for p in 0..np {
                for q in p..np {
                    let dl = (lp_vp[q * np + p] - lm_vp[q * np + p]) * inv_2h;
                    if dl.abs() > 0.0 {
                        let cur = dz_port.get(q, p) + jw * dl;
                        dz_port.set(q, p, cur);
                        if q != p {
                            dz_port.set(p, q, cur);
                        }
                    }
                }
            }
            Ok(dz_port)
        }
    }
}

#[inline]
fn accumulate_diag_zb(dz_port: &mut CMat, i_b: &[Vec<Complex64>], i: usize, val: Complex64) {
    let np = i_b.len();
    for p in 0..np {
        let ip = i_b[p][i];
        for q in p..np {
            let delta = i_b[q][i] * val * ip;
            let cur = dz_port.get(q, p) + delta;
            dz_port.set(q, p, cur);
            if q != p {
                dz_port.set(p, q, cur);
            }
        }
    }
}

#[inline]
fn accumulate_sym_zb(
    dz_port: &mut CMat,
    i_b: &[Vec<Complex64>],
    i: usize,
    k: usize,
    val: Complex64,
) {
    let np = i_b.len();
    for p in 0..np {
        let ip_i = i_b[p][i];
        let ip_k = i_b[p][k];
        for q in p..np {
            let delta = (i_b[q][i] * ip_k + i_b[q][k] * ip_i) * val;
            let cur = dz_port.get(q, p) + delta;
            dz_port.set(q, p, cur);
            if q != p {
                dz_port.set(p, q, cur);
            }
        }
    }
}

#[inline]
fn accumulate_diag_p(dz_port: &mut CMat, q_node: &[Vec<Complex64>], i: usize, val: Complex64) {
    let np = q_node.len();
    for p in 0..np {
        let qp = q_node[p][i];
        for q in p..np {
            let delta = q_node[q][i] * val * qp;
            let cur = dz_port.get(q, p) + delta;
            dz_port.set(q, p, cur);
            if q != p {
                dz_port.set(p, q, cur);
            }
        }
    }
}

#[inline]
fn accumulate_sym_p(
    dz_port: &mut CMat,
    q_node: &[Vec<Complex64>],
    i: usize,
    k: usize,
    val: Complex64,
) {
    let np = q_node.len();
    for p in 0..np {
        let qp_i = q_node[p][i];
        let qp_k = q_node[p][k];
        for q in p..np {
            let delta = (q_node[q][i] * qp_k + q_node[q][k] * qp_i) * val;
            let cur = dz_port.get(q, p) + delta;
            dz_port.set(q, p, cur);
            if q != p {
                dz_port.set(p, q, cur);
            }
        }
    }
}

/// Pre-differentiated 1D radial Green's table `(G(+h) - G(-h)) / (2h)` matching
/// `RadialGreenTable::eval` identically across both quasi-static and full-wave regimes!
struct DiffGreenTable {
    rho_min: f64,
    has_direct_gq: bool,
    d_direct_gq_norm: f64,
    inv_2h: f64,
    tp: RadialGreenTable,
    tm: RadialGreenTable,
}

impl DiffGreenTable {
    fn from_pair(tp: &RadialGreenTable, tm: &RadialGreenTable, inv_2h: f64) -> Self {
        Self {
            rho_min: tp.log_rho_min.exp(),
            has_direct_gq: tp.direct_gq.re > 0.0 && tm.direct_gq.re > 0.0,
            d_direct_gq_norm: (tp.direct_gq - tm.direct_gq).norm() * inv_2h,
            inv_2h,
            tp: tp.clone(),
            tm: tm.clone(),
        }
    }

    #[inline]
    fn eval(&self, rho_m: f64) -> (Complex64, Complex64, Complex64) {
        let (ax_p, az_p, q_p) = self.tp.eval(rho_m);
        let (ax_m, az_m, q_m) = self.tm.eval(rho_m);
        (
            (ax_p - ax_m) * self.inv_2h,
            (az_p - az_m) * self.inv_2h,
            (q_p - q_m) * self.inv_2h,
        )
    }

    #[inline]
    fn eval_gq(&self, rho_m: f64) -> Complex64 {
        let (_, _, q_p) = self.tp.eval(rho_m);
        let (_, _, q_m) = self.tm.eval(rho_m);
        (q_p - q_m) * self.inv_2h
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_diff_panel_mutual(
    a: &PeecNode,
    b: &PeecNode,
    aspect_a: f64,
    dt: &DiffGreenTable,
    tbls_p: &BTreeMap<(u64, u64), RadialGreenTable>,
    tbls_m: &BTreeMap<(u64, u64), RadialGreenTable>,
    inv_2h: f64,
    h_scale: f64,
    full_wave: bool,
) -> Complex64 {
    let dx = a.panel_center[0] - b.panel_center[0];
    let dy = a.panel_center[1] - b.panel_center[1];
    let dz = (a.panel_center[2] - b.panel_center[2]).abs();
    let rho = dx.hypot(dy);
    let max_dim = a.du.max(a.dv).max(b.du).max(b.dv);

    if rho > 2.65 * max_dim {
        return dt.eval_gq(rho);
    }
    if a.wire_radius > 0.0 || b.wire_radius > 0.0 {
        return dt.eval_gq(rho.max(dt.rho_min));
    }
    let same_xy_and_size = rho < 1.0e-3 * max_dim
        && (a.du - b.du).abs() < 1.0e-3 * max_dim
        && (a.dv - b.dv).abs() < 1.0e-3 * max_dim;
    if dz > 1.0e-11 && dz < 0.35 * max_dim && same_xy_and_size {
        let qa = a.pos[2].to_bits();
        let qb = b.pos[2].to_bits();
        let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
        let tp = &tbls_p[&key];
        let tm = &tbls_m[&key];
        let (vp, vm) = if full_wave {
            (
                mpie_panel_mutual_potential(a, b, tp, h_scale),
                mpie_panel_mutual_potential(a, b, tm, h_scale),
            )
        } else {
            (
                panel_mutual_potential(a, b, tp, h_scale),
                panel_mutual_potential(a, b, tm, h_scale),
            )
        };
        return (vp - vm) * inv_2h;
    }

    const G2: [f64; 2] = [-0.288_675_134_594_812_9, 0.288_675_134_594_812_9];
    const G3_X: [f64; 3] = [-0.387_298_334_620_741_7, 0.0, 0.387_298_334_620_741_7];
    const G3_W: [f64; 3] = [
        0.277_777_777_777_777_8,
        0.444_444_444_444_444_4,
        0.277_777_777_777_777_8,
    ];

    let aspect_b = (b.du / b.dv.max(1.0e-12)).max(b.dv / b.du.max(1.0e-12));
    let overlapping_same_medium = dz > 1.0e-11 && dz < 0.5 * max_dim && rho < max_dim;
    if dt.has_direct_gq && (aspect_a > 2.2 || aspect_b > 2.2 || overlapping_same_medium) {
        if dt.d_direct_gq_norm > 1.0e-30 {
            let qa = a.pos[2].to_bits();
            let qb = b.pos[2].to_bits();
            let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
            let tp = &tbls_p[&key];
            let tm = &tbls_m[&key];
            let (vp, vm) = if full_wave {
                (
                    mpie_panel_mutual_potential(a, b, tp, h_scale),
                    mpie_panel_mutual_potential(a, b, tm, h_scale),
                )
            } else {
                (
                    panel_mutual_potential(a, b, tp, h_scale),
                    panel_mutual_potential(a, b, tm, h_scale),
                )
            };
            return (vp - vm) * inv_2h;
        }
        // Static 1/R singularity cancels identically (e.g. other layer): pure 2x2 GL on dt!
        let mut acc = Complex64::new(0.0, 0.0);
        for &gua in &G2 {
            for &gva in &G2 {
                let pa = [
                    a.panel_center[0] + gua * a.du * a.u_hat[0] + gva * a.dv * a.v_hat[0],
                    a.panel_center[1] + gua * a.du * a.u_hat[1] + gva * a.dv * a.v_hat[1],
                ];
                for &gub in &G2 {
                    for &gvb in &G2 {
                        let pb = [
                            b.panel_center[0] + gub * b.du * b.u_hat[0] + gvb * b.dv * b.v_hat[0],
                            b.panel_center[1] + gub * b.du * b.u_hat[1] + gvb * b.dv * b.v_hat[1],
                        ];
                        let r_xy = (pa[0] - pb[0]).hypot(pa[1] - pb[1]).max(dt.rho_min);
                        acc += dt.eval_gq(r_xy);
                    }
                }
            }
        }
        acc / 16.0
    } else {
        let mut acc = Complex64::new(0.0, 0.0);
        for (iua, &gua) in G3_X.iter().enumerate() {
            for (iva, &gva) in G3_X.iter().enumerate() {
                let wa = G3_W[iua] * G3_W[iva];
                let pa = [
                    a.panel_center[0] + gua * a.du * a.u_hat[0] + gva * a.dv * a.v_hat[0],
                    a.panel_center[1] + gua * a.du * a.u_hat[1] + gva * a.dv * a.v_hat[1],
                ];
                for (iub, &gub) in G3_X.iter().enumerate() {
                    for (ivb, &gvb) in G3_X.iter().enumerate() {
                        let wb = G3_W[iub] * G3_W[ivb];
                        let pb = [
                            b.panel_center[0] + gub * b.du * b.u_hat[0] + gvb * b.dv * b.v_hat[0],
                            b.panel_center[1] + gub * b.du * b.u_hat[1] + gvb * b.dv * b.v_hat[1],
                        ];
                        let r_xy = (pa[0] - pb[0]).hypot(pa[1] - pb[1]).max(dt.rho_min);
                        acc += dt.eval_gq(r_xy) * (wa * wb);
                    }
                }
            }
        }
        acc
    }
}

// ============================================================================
// Topology-Invariant Geometry & Stackup Perturbations
// ============================================================================

pub(crate) fn find_conductor_idx(scene: &Scene, name: &str) -> Result<usize> {
    scene
        .stackup
        .conductor_index(name)
        .ok_or_else(|| SolverError::Coded {
            code: "EMS_ADJOINT_LAYER",
            message: format!("unknown conductor layer '{name}' in adjoint parameter"),
        })
}

fn find_dielectric_idx(stackup: &rustems_stack::Stackup, name: &str) -> Result<usize> {
    stackup
        .dielectrics
        .iter()
        .position(|d| d.name == name)
        .ok_or_else(|| SolverError::Coded {
            code: "EMS_ADJOINT_DIELECTRIC",
            message: format!("unknown dielectric layer '{name}' in adjoint parameter"),
        })
}

/// Updates dielectric layer `di` thickness to `new_thick_nm`, shifting layers above it by
/// `delta_nm` and scaling embedded conductors strictly inside `(z_bottom_nm, z_top_nm)` proportionally.
pub(crate) fn apply_dielectric_thickness_nm(
    stackup: &mut rustems_stack::Stackup,
    di: usize,
    new_thick_nm: i64,
) {
    let old_bot = stackup.dielectrics[di].z_bottom_nm;
    let old_top = stackup.dielectrics[di].z_top_nm;
    let old_t = (old_top - old_bot).max(1);
    let new_t = new_thick_nm.max(10);
    let delta = new_t - old_t;
    let new_top = old_bot + new_t;
    stackup.dielectrics[di].z_top_nm = new_top;
    for (idx, d) in stackup.dielectrics.iter_mut().enumerate() {
        if idx != di && d.z_bottom_nm >= old_top {
            d.z_bottom_nm += delta;
            d.z_top_nm += delta;
        }
    }
    let scale = (new_t as f64) / (old_t as f64);
    for c in &mut stackup.conductors {
        if c.z_bottom_nm >= old_top {
            c.z_bottom_nm += delta;
        } else if c.z_bottom_nm > old_bot && c.z_bottom_nm < old_top {
            let rel = (c.z_bottom_nm - old_bot) as f64;
            let shifted = old_bot + (rel * scale).round() as i64;
            c.z_bottom_nm = shifted.min((new_top - c.thickness_nm).max(old_bot));
        }
    }
}

fn perturb_stackup_forward_for_param(
    stackup: &rustems_stack::Stackup,
    kind: &AdjointParamKind,
) -> Result<(rustems_stack::Stackup, f64)> {
    let mut sp = stackup.clone();
    match kind {
        AdjointParamKind::StackupEpsR { dielectric } => {
            let idx = find_dielectric_idx(stackup, dielectric)?;
            let h = 1.0e-6_f64;
            match &mut sp.dielectrics[idx].model {
                DielectricModel::Constant { eps_r, .. } => *eps_r = (*eps_r + h).max(1.0),
                DielectricModel::DjordjevicSarkar { eps_r_ref, .. } => {
                    *eps_r_ref = (*eps_r_ref + h).max(1.0);
                }
            }
            Ok((sp, h))
        }
        AdjointParamKind::StackupTanDelta { dielectric } => {
            let idx = find_dielectric_idx(stackup, dielectric)?;
            let h = 1.0e-6_f64;
            match &mut sp.dielectrics[idx].model {
                DielectricModel::Constant { tan_delta, .. } => {
                    *tan_delta = (*tan_delta + h).max(0.0)
                }
                DielectricModel::DjordjevicSarkar { tan_delta_ref, .. } => {
                    *tan_delta_ref = (*tan_delta_ref + h).max(0.0);
                }
            }
            Ok((sp, h))
        }
        AdjointParamKind::StackupSigma { dielectric } => {
            let idx = find_dielectric_idx(stackup, dielectric)?;
            let base_sig = match &stackup.dielectrics[idx].model {
                DielectricModel::Constant { sigma_s_per_m, .. }
                | DielectricModel::DjordjevicSarkar { sigma_s_per_m, .. } => *sigma_s_per_m,
            };
            let h = (base_sig * 1.0e-5).max(1.0e-5);
            match &mut sp.dielectrics[idx].model {
                DielectricModel::Constant { sigma_s_per_m, .. }
                | DielectricModel::DjordjevicSarkar { sigma_s_per_m, .. } => {
                    *sigma_s_per_m = (*sigma_s_per_m + h).max(0.0);
                }
            }
            Ok((sp, h))
        }
        _ => Err(SolverError::Coded {
            code: "EMS_ADJOINT_PARAM",
            message: "not a dielectric stackup parameter".into(),
        }),
    }
}

pub(crate) fn perturb_stackup_for_param(
    stackup: &rustems_stack::Stackup,
    kind: &AdjointParamKind,
) -> Result<(rustems_stack::Stackup, rustems_stack::Stackup, f64)> {
    let mut sp = stackup.clone();
    let mut sm = stackup.clone();
    match kind {
        AdjointParamKind::StackupEpsR { dielectric } => {
            let idx = find_dielectric_idx(stackup, dielectric)?;
            let h = 1.0e-5_f64;
            let bump = |m: &mut DielectricModel, d: f64| match m {
                DielectricModel::Constant { eps_r, .. } => *eps_r = (*eps_r + d).max(1.0),
                DielectricModel::DjordjevicSarkar { eps_r_ref, .. } => {
                    *eps_r_ref = (*eps_r_ref + d).max(1.0);
                }
            };
            bump(&mut sp.dielectrics[idx].model, h);
            bump(&mut sm.dielectrics[idx].model, -h);
            Ok((sp, sm, h))
        }
        AdjointParamKind::StackupTanDelta { dielectric } => {
            let idx = find_dielectric_idx(stackup, dielectric)?;
            let h = 1.0e-5_f64;
            let bump = |m: &mut DielectricModel, d: f64| -> f64 {
                match m {
                    DielectricModel::Constant { tan_delta, .. } => {
                        *tan_delta = (*tan_delta + d).max(0.0);
                        *tan_delta
                    }
                    DielectricModel::DjordjevicSarkar { tan_delta_ref, .. } => {
                        *tan_delta_ref = (*tan_delta_ref + d).max(0.0);
                        *tan_delta_ref
                    }
                }
            };
            let vp = bump(&mut sp.dielectrics[idx].model, h);
            let vm = bump(&mut sm.dielectrics[idx].model, -h);
            Ok((sp, sm, (0.5 * (vp - vm)).max(1.0e-12)))
        }
        AdjointParamKind::StackupSigma { dielectric } => {
            let idx = find_dielectric_idx(stackup, dielectric)?;
            let base_sig = match &stackup.dielectrics[idx].model {
                DielectricModel::Constant { sigma_s_per_m, .. }
                | DielectricModel::DjordjevicSarkar { sigma_s_per_m, .. } => *sigma_s_per_m,
            };
            let h = (base_sig * 1.0e-3).max(1.0e-4);
            let bump = |m: &mut DielectricModel, d: f64| -> f64 {
                match m {
                    DielectricModel::Constant { sigma_s_per_m, .. }
                    | DielectricModel::DjordjevicSarkar { sigma_s_per_m, .. } => {
                        *sigma_s_per_m = (*sigma_s_per_m + d).max(0.0);
                        *sigma_s_per_m
                    }
                }
            };
            let vp = bump(&mut sp.dielectrics[idx].model, h);
            let vm = bump(&mut sm.dielectrics[idx].model, -h);
            Ok((sp, sm, (0.5 * (vp - vm)).max(1.0e-12)))
        }
        _ => Err(SolverError::Coded {
            code: "EMS_ADJOINT_PARAM",
            message: "not a dielectric stackup parameter".into(),
        }),
    }
}

fn build_geom_perturbation(
    scene: &Scene,
    model: &PeecModel,
    kind: &AdjointParamKind,
) -> Result<Option<GeomPerturb>> {
    match kind {
        AdjointParamKind::StackupEpsR { .. }
        | AdjointParamKind::StackupTanDelta { .. }
        | AdjointParamKind::StackupSigma { .. }
        | AdjointParamKind::StackupThickness { .. }
        | AdjointParamKind::ConductorRoughness { .. }
        | AdjointParamKind::ConductorSigma { .. }
        | AdjointParamKind::ConductorThickness { .. } => Ok(None),
        _ => {
            let h = geom_step_size(scene, model, kind);
            let (nodes_plus, branches_plus, node_mask, branch_mask) =
                apply_geom_delta(scene, model, kind, h)?;
            let (nodes_minus, branches_minus, _, _) = apply_geom_delta(scene, model, kind, -h)?;
            let active_nodes: Vec<usize> = node_mask
                .iter()
                .enumerate()
                .filter_map(|(i, &m)| m.then_some(i))
                .collect();
            let active_branches: Vec<usize> = branch_mask
                .iter()
                .enumerate()
                .filter_map(|(i, &m)| m.then_some(i))
                .collect();
            Ok(Some(GeomPerturb {
                h,
                nodes_plus,
                nodes_minus,
                branches_plus,
                branches_minus,
                active_nodes,
                active_branches,
                active_node_mask: node_mask,
                active_branch_mask: branch_mask,
            }))
        }
    }
}

fn geom_step_size(scene: &Scene, _model: &PeecModel, kind: &AdjointParamKind) -> f64 {
    let span_m = scene.bbox().map_or(1.0e-3, |b| {
        ((b.width_nm().max(b.height_nm())) as f64) * NM_TO_M
    });
    match kind {
        AdjointParamKind::RadialScale { .. } => 1.0e-6,
        AdjointParamKind::BondwireLoopHeight { .. } => 5.0e-7,
        _ => (span_m * 1.0e-6).clamp(1.0e-10, 1.0e-7),
    }
}

fn shape_index_set(scene: &Scene, shape_ids: &[u32]) -> BTreeSet<usize> {
    let id_set: BTreeSet<u32> = shape_ids.iter().copied().collect();
    scene
        .conductors
        .iter()
        .enumerate()
        .filter_map(|(idx, sh)| id_set.contains(&sh.id).then_some(idx))
        .collect()
}

fn apply_geom_delta(
    scene: &Scene,
    model: &PeecModel,
    kind: &AdjointParamKind,
    delta: f64,
) -> Result<(Vec<PeecNode>, Vec<PeecBranch>, Vec<bool>, Vec<bool>)> {
    let nn = model.nodes.len();
    let nb = model.branches.len();
    let mut nodes = model.nodes.clone();
    let mut branches = model.branches.clone();
    let mut active_n = vec![false; nn];
    let mut active_b = vec![false; nb];

    match kind {
        AdjointParamKind::BondwireLoopHeight { bondwire_id } => {
            let bw = scene
                .bondwires
                .iter()
                .find(|b| b.id == *bondwire_id)
                .ok_or_else(|| SolverError::Coded {
                    code: "EMS_ADJOINT_BONDWIRE",
                    message: format!("unknown bondwire_id {bondwire_id}"),
                })?;
            let pts0 = bw.sample_polyline_m();
            let dpts = bw.d_polyline_d_loop_height();
            let pts_new: Vec<[f64; 3]> = pts0
                .iter()
                .zip(dpts.iter())
                .map(|(p, d)| {
                    [
                        p[0] + delta * d[0],
                        p[1] + delta * d[1],
                        p[2] + delta * d[2],
                    ]
                })
                .collect();
            let dist3 = |a: [f64; 3], b: [f64; 3]| -> f64 {
                ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
            };
            for (i, n) in nodes.iter_mut().enumerate() {
                if n.bondwire_id == Some(*bondwire_id) {
                    if let Some(pidx) = n.bondwire_pt_idx {
                        if pidx < pts_new.len() {
                            let seg_l = if pidx == 0 {
                                dist3(pts_new[0], pts_new[1]) * 0.5
                            } else if pidx + 1 == pts_new.len() {
                                dist3(pts_new[pidx - 1], pts_new[pidx]) * 0.5
                            } else {
                                0.5 * (dist3(pts_new[pidx - 1], pts_new[pidx])
                                    + dist3(pts_new[pidx], pts_new[pidx + 1]))
                            };
                            n.pos = pts_new[pidx];
                            n.panel_center = pts_new[pidx];
                            n.du = seg_l.max(2.0 * n.wire_radius);
                            n.area = (TWO_PI * n.wire_radius * seg_l).max(1.0e-14);
                            active_n[i] = true;
                        }
                    }
                }
            }
            // Match each bondwire branch back to its exact polyline segment (preserving endpoint
            // `pts[0]` / `pts[last]` coordinates identically to `peec.rs`!).
            let mut seg_cursor = 0usize;
            for (b_idx, br) in branches.iter_mut().enumerate() {
                if br.bondwire_id != Some(*bondwire_id) {
                    continue;
                }
                let mut matched = seg_cursor.min(pts0.len().saturating_sub(2));
                let mut best_err = f64::INFINITY;
                for s in 0..pts0.len().saturating_sub(1) {
                    let e = dist3(br.p_start, pts0[s]) + dist3(br.p_end, pts0[s + 1]);
                    if e < best_err {
                        best_err = e;
                        matched = s;
                    }
                }
                seg_cursor = matched + 1;
                let p0 = pts_new[matched];
                let p1 = pts_new[matched + 1];
                let dx = p1[0] - p0[0];
                let dy = p1[1] - p0[1];
                let dz = p1[2] - p0[2];
                let len = (dx * dx + dy * dy + dz * dz).sqrt();
                if len > 1.0e-12 {
                    br.p_start = p0;
                    br.p_end = p1;
                    br.mid = [
                        0.5 * (p0[0] + p1[0]),
                        0.5 * (p0[1] + p1[1]),
                        0.5 * (p0[2] + p1[2]),
                    ];
                    br.dir = [dx / len, dy / len, dz / len];
                    br.perp = if br.dir[2].abs() < 0.9 {
                        let h = br.dir[0].hypot(br.dir[1]).max(1.0e-12);
                        [-br.dir[1] / h, br.dir[0] / h, 0.0]
                    } else {
                        [1.0, 0.0, 0.0]
                    };
                    br.length = len;
                }
                active_b[b_idx] = true;
            }
        }
        AdjointParamKind::ShapeWidth { shape_ids, axis } => {
            let sset = shape_index_set(scene, shape_ids);
            if sset.is_empty() {
                return Err(SolverError::Coded {
                    code: "EMS_ADJOINT_SHAPE",
                    message: format!("shape_ids {shape_ids:?} matched no conductors"),
                });
            }
            let frames: BTreeMap<usize, WidthFrame> = sset
                .iter()
                .map(|&si| (si, WidthFrame::new(&scene.conductors[si], *axis)))
                .collect();
            // Whether direction `a` rather than `b` runs across the shape.
            let across = |a: [f64; 3], b: [f64; 3], v: [f64; 2]| {
                (a[0] * v[0] + a[1] * v[1]).abs() >= (b[0] * v[0] + b[1] * v[1]).abs()
            };
            for (i, n) in nodes.iter_mut().enumerate() {
                let Some(frame) = n.shape_idx.and_then(|si| frames.get(&si)) else {
                    continue;
                };
                for p in [&mut n.pos, &mut n.panel_center] {
                    let d = frame.shift(p[0] / NM_TO_M, p[1] / NM_TO_M, delta);
                    p[0] += d[0];
                    p[1] += d[1];
                }
                if across(n.v_hat, n.u_hat, frame.v) {
                    n.dv *= frame.scale(delta);
                } else {
                    n.du *= frame.scale(delta);
                }
                n.area = (n.du * n.dv).max(1.0e-18);
                active_n[i] = true;
            }
            for (b_idx, br) in branches.iter_mut().enumerate() {
                let Some(frame) = br.shape_idx.and_then(|si| frames.get(&si)) else {
                    continue;
                };
                let scale = frame.scale(delta);
                // Scale branch width when perpendicular to width axis (longitudinal branches).
                if across(br.perp, br.dir, frame.v) {
                    let old_w = br.width;
                    br.width *= scale;
                    if let Some(ref mut perim) = br.exposed_perim_m {
                        *perim += br.width - old_w;
                    }
                    // Scale transverse component of volumetric filament offsets symmetrically with trace width!
                    let [vx, vy] = frame.v;
                    for off in [&mut br.offset_start, &mut br.offset_end] {
                        let ov = off[0] * vx + off[1] * vy;
                        let delta_v = ov * (scale - 1.0);
                        off[0] += delta_v * vx;
                        off[1] += delta_v * vy;
                    }
                }
                active_b[b_idx] = true;
            }
            refresh_perturbed_branches(&nodes, &mut branches, &active_n, &mut active_b);
        }
        AdjointParamKind::ShapeShift { shape_ids, dir_xy } => {
            let sset = shape_index_set(scene, shape_ids);
            if sset.is_empty() {
                return Err(SolverError::Coded {
                    code: "EMS_ADJOINT_SHAPE",
                    message: format!("shape_ids {shape_ids:?} matched no conductors"),
                });
            }
            let norm = dir_xy[0].hypot(dir_xy[1]).max(1.0e-15);
            let ux = dir_xy[0] / norm;
            let uy = dir_xy[1] / norm;
            for (i, n) in nodes.iter_mut().enumerate() {
                if n.shape_idx.is_some_and(|si| sset.contains(&si)) {
                    n.pos[0] += delta * ux;
                    n.pos[1] += delta * uy;
                    n.panel_center[0] += delta * ux;
                    n.panel_center[1] += delta * uy;
                    active_n[i] = true;
                }
            }
            for (b_idx, br) in branches.iter_mut().enumerate() {
                if br.shape_idx.is_some_and(|si| sset.contains(&si)) {
                    active_b[b_idx] = true;
                }
            }
            refresh_perturbed_branches(&nodes, &mut branches, &active_n, &mut active_b);
        }
        AdjointParamKind::RadialScale {
            shape_ids,
            center_xy_m,
        } => {
            let sset = shape_index_set(scene, shape_ids);
            if sset.is_empty() {
                return Err(SolverError::Coded {
                    code: "EMS_ADJOINT_SHAPE",
                    message: format!("shape_ids {shape_ids:?} matched no conductors"),
                });
            }
            let s = 1.0 + delta;
            for (i, n) in nodes.iter_mut().enumerate() {
                if n.shape_idx.is_some_and(|si| sset.contains(&si)) {
                    n.pos[0] = center_xy_m[0] + (n.pos[0] - center_xy_m[0]) * s;
                    n.pos[1] = center_xy_m[1] + (n.pos[1] - center_xy_m[1]) * s;
                    n.panel_center[0] = center_xy_m[0] + (n.panel_center[0] - center_xy_m[0]) * s;
                    n.panel_center[1] = center_xy_m[1] + (n.panel_center[1] - center_xy_m[1]) * s;
                    n.du *= s;
                    n.area = (n.du * n.dv).max(1.0e-18);
                    active_n[i] = true;
                }
            }
            for (b_idx, br) in branches.iter_mut().enumerate() {
                if br.shape_idx.is_some_and(|si| sset.contains(&si)) {
                    active_b[b_idx] = true;
                }
            }
            refresh_perturbed_branches(&nodes, &mut branches, &active_n, &mut active_b);
        }
        AdjointParamKind::ViaShift { via_ids, dir_xy } => {
            let vset: BTreeSet<u32> = via_ids.iter().copied().collect();
            let norm = dir_xy[0].hypot(dir_xy[1]).max(1.0e-15);
            let ux = dir_xy[0] / norm;
            let uy = dir_xy[1] / norm;
            for (b_idx, br) in branches.iter_mut().enumerate() {
                if br.via_id.is_some_and(|vid| vset.contains(&vid)) {
                    br.p_start[0] += delta * ux;
                    br.p_start[1] += delta * uy;
                    br.p_end[0] += delta * ux;
                    br.p_end[1] += delta * uy;
                    br.mid[0] += delta * ux;
                    br.mid[1] += delta * uy;
                    active_b[b_idx] = true;
                }
            }
            if !active_b.iter().any(|&m| m) {
                return Err(SolverError::Coded {
                    code: "EMS_ADJOINT_VIA",
                    message: format!("via_ids {via_ids:?} matched no via branches"),
                });
            }
        }
        AdjointParamKind::ViaRadius { via_ids } => {
            let vset: BTreeSet<u32> = via_ids.iter().copied().collect();
            for (b_idx, br) in branches.iter_mut().enumerate() {
                if br.via_id.is_some_and(|vid| vset.contains(&vid)) {
                    if let crate::peec::BranchKind::CylindricalVia {
                        radius_m,
                        resistance_override_ohm,
                    } = br.kind
                    {
                        let r_new = (radius_m + delta).max(1.0e-9);
                        br.kind = crate::peec::BranchKind::CylindricalVia {
                            radius_m: r_new,
                            resistance_override_ohm,
                        };
                        br.width = 2.0 * r_new;
                        br.thickness = 2.0 * r_new;
                        active_b[b_idx] = true;
                    }
                }
            }
            if !active_b.iter().any(|&m| m) {
                return Err(SolverError::Coded {
                    code: "EMS_ADJOINT_VIA",
                    message: format!("via_ids {via_ids:?} matched no via branches"),
                });
            }
        }
        AdjointParamKind::AntipadRadius {
            shape_ids,
            center_xy_m,
            max_radius_m,
        } => {
            let sset = shape_index_set(scene, shape_ids);
            for (i, n) in nodes.iter_mut().enumerate() {
                if !n.shape_idx.is_some_and(|si| sset.contains(&si)) {
                    continue;
                }
                let rx = n.pos[0] - center_xy_m[0];
                let ry = n.pos[1] - center_xy_m[1];
                let r = rx.hypot(ry);
                if r > 1.0e-12 && r <= *max_radius_m {
                    // Smooth radial falloff from 1 at inner antipad edge to 0 at max_radius_m
                    let w = 1.0 - (r / max_radius_m);
                    let dr = delta * w;
                    let ux = rx / r;
                    let uy = ry / r;
                    n.pos[0] += dr * ux;
                    n.pos[1] += dr * uy;
                    n.panel_center[0] += dr * ux;
                    n.panel_center[1] += dr * uy;
                    active_n[i] = true;
                }
            }
            refresh_perturbed_branches(&nodes, &mut branches, &active_n, &mut active_b);
        }
        _ => {}
    }

    Ok((nodes, branches, active_n, active_b))
}

fn refresh_perturbed_branches(
    nodes: &[PeecNode],
    branches: &mut [PeecBranch],
    active_n: &[bool],
    active_b: &mut [bool],
) {
    for (b_idx, br) in branches.iter_mut().enumerate() {
        let moved_start = active_n[br.n_start];
        let moved_end = br.n_end.is_some_and(|v| active_n[v]);
        if !moved_start && !moved_end {
            continue;
        }
        active_b[b_idx] = true;
        if let Some(ve) = br.n_end {
            // Skip vertical vias whose x,y were not shifted by planar shape nodes unless both moved
            if matches!(br.kind, crate::peec::BranchKind::CylindricalVia { .. }) {
                continue;
            }
            let n0 = nodes[br.n_start].pos;
            let n1 = nodes[ve].pos;
            let (p0, p1) = if matches!(br.kind, crate::peec::BranchKind::PlanarBar) {
                (
                    [
                        n0[0] + br.offset_start[0],
                        n0[1] + br.offset_start[1],
                        br.p_start[2],
                    ],
                    [
                        n1[0] + br.offset_end[0],
                        n1[1] + br.offset_end[1],
                        br.p_end[2],
                    ],
                )
            } else {
                (n0, n1)
            };
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let dz = p1[2] - p0[2];
            let len = (dx * dx + dy * dy + dz * dz).sqrt();
            if len > 1.0e-12 {
                br.p_start = p0;
                br.p_end = p1;
                br.mid = [
                    0.5 * (p0[0] + p1[0]),
                    0.5 * (p0[1] + p1[1]),
                    0.5 * (p0[2] + p1[2]),
                ];
                br.dir = [dx / len, dy / len, dz / len];
                br.perp = if br.dir[2].abs() < 0.9 {
                    let h = br.dir[0].hypot(br.dir[1]).max(1.0e-12);
                    [-br.dir[1] / h, br.dir[0] / h, 0.0]
                } else {
                    [1.0, 0.0, 0.0]
                };
                br.length = len;
            }
        }
    }
}

/// Perturbed scenes and models, and the step `h` of their central difference.
type PerturbedPair = (Scene, Scene, PeecModel, PeecModel, f64);

/// Independent central differences whose sum is the derivative with respect to `kind`.
fn build_fd_perturbed_pairs(
    scene: &Scene,
    cfg: &SolveConfig,
    model: &PeecModel,
    full_wave: bool,
    kind: &AdjointParamKind,
) -> Result<Vec<PerturbedPair>> {
    if !full_wave && remesh::uses_remesh(kind) {
        return remesh::build_pairs(scene, cfg, model, kind);
    }
    build_fd_perturbed_pair(scene, cfg, model, full_wave, kind).map(|pair| vec![pair])
}

fn build_fd_perturbed_pair(
    scene: &Scene,
    cfg: &SolveConfig,
    model: &PeecModel,
    full_wave: bool,
    kind: &AdjointParamKind,
) -> Result<PerturbedPair> {
    match kind {
        AdjointParamKind::StackupThickness { dielectric } => {
            let di = find_dielectric_idx(&scene.stackup, dielectric)?;
            let d = &scene.stackup.dielectrics[di];
            let t0_nm = d.z_top_nm - d.z_bottom_nm;
            let h_nm = ((t0_nm as f64) * 2.0e-4).round().max(1.0) as i64;
            let h = (h_nm as f64) * NM_TO_M;
            let mut sc_p = scene.clone();
            let mut sc_m = scene.clone();
            apply_dielectric_thickness_nm(&mut sc_p.stackup, di, t0_nm + h_nm);
            apply_dielectric_thickness_nm(&mut sc_m.stackup, di, (t0_nm - h_nm).max(10));
            let mod_p = if full_wave {
                crate::mpie::build_mpie_model(&sc_p, cfg)?
            } else {
                build_peec_model(&sc_p, cfg)?
            };
            let mod_m = if full_wave {
                crate::mpie::build_mpie_model(&sc_m, cfg)?
            } else {
                build_peec_model(&sc_m, cfg)?
            };
            Ok((sc_p, sc_m, mod_p, mod_m, h))
        }
        AdjointParamKind::StackupEpsR { .. }
        | AdjointParamKind::StackupTanDelta { .. }
        | AdjointParamKind::StackupSigma { .. } => {
            let (sp, sm, h) = perturb_stackup_for_param(&scene.stackup, kind)?;
            let mut sc_p = scene.clone();
            sc_p.stackup = sp;
            let mut sc_m = scene.clone();
            sc_m.stackup = sm;
            Ok((sc_p, sc_m, model.clone(), model.clone(), h))
        }
        AdjointParamKind::ConductorRoughness { conductor } => {
            let li = find_conductor_idx(scene, conductor)?;
            let mut mod_p = model.clone();
            let mut mod_m = model.clone();
            let h = 1.0e-5_f64;
            let bump = |r: RoughnessModel, d: f64| -> RoughnessModel {
                match r {
                    RoughnessModel::HuraySnowball {
                        snowball_radius_um,
                        surface_ratio,
                    } => RoughnessModel::HuraySnowball {
                        snowball_radius_um: (snowball_radius_um + d).max(1.0e-6),
                        surface_ratio,
                    },
                    RoughnessModel::HammerstadJensen { rq_um } => {
                        RoughnessModel::HammerstadJensen {
                            rq_um: (rq_um + d).max(0.0),
                        }
                    }
                    RoughnessModel::Groisse { rq_um } => RoughnessModel::Groisse {
                        rq_um: (rq_um + d).max(0.0),
                    },
                    RoughnessModel::Smooth => RoughnessModel::Smooth,
                }
            };
            for br in &mut mod_p.branches {
                if br.layer_idx == Some(li) {
                    br.roughness = bump(br.roughness, h);
                }
            }
            for br in &mut mod_m.branches {
                if br.layer_idx == Some(li) {
                    br.roughness = bump(br.roughness, -h);
                }
            }
            Ok((scene.clone(), scene.clone(), mod_p, mod_m, h))
        }
        AdjointParamKind::ConductorSigma { conductor } => {
            let li = find_conductor_idx(scene, conductor)?;
            let h = (scene.stackup.conductors[li].sigma_s_per_m * 1.0e-5).max(1.0);
            let mut mod_p = model.clone();
            let mut mod_m = model.clone();
            for br in &mut mod_p.branches {
                if br.layer_idx == Some(li) {
                    br.sigma += h;
                }
            }
            for br in &mut mod_m.branches {
                if br.layer_idx == Some(li) {
                    br.sigma = (br.sigma - h).max(1.0);
                }
            }
            Ok((scene.clone(), scene.clone(), mod_p, mod_m, h))
        }
        AdjointParamKind::ConductorThickness { conductor } => {
            let li = find_conductor_idx(scene, conductor)?;
            let t0 = (scene.stackup.conductors[li].thickness_nm as f64) * NM_TO_M;
            let h = (t0 * 1.0e-5).max(1.0e-11);
            let mut mod_p = model.clone();
            let mut mod_m = model.clone();
            for br in &mut mod_p.branches {
                if br.layer_idx == Some(li) {
                    br.thickness += h;
                }
            }
            for br in &mut mod_m.branches {
                if br.layer_idx == Some(li) {
                    br.thickness = (br.thickness - h).max(1.0e-10);
                }
            }
            recompute_l_free(&mut mod_p);
            recompute_l_free(&mut mod_m);
            Ok((scene.clone(), scene.clone(), mod_p, mod_m, h))
        }
        _ => {
            let h = geom_step_size(scene, model, kind) * 2.0; // independent step size from adjoint!
            let (np_nodes, np_branches, _, _) = apply_geom_delta(scene, model, kind, h)?;
            let (nm_nodes, nm_branches, _, _) = apply_geom_delta(scene, model, kind, -h)?;
            let mut mod_p = model.clone();
            mod_p.nodes = np_nodes;
            mod_p.branches = np_branches;
            mod_p.panel_cache = None;
            recompute_l_free(&mut mod_p);
            let mut mod_m = model.clone();
            mod_m.nodes = nm_nodes;
            mod_m.branches = nm_branches;
            mod_m.panel_cache = None;
            recompute_l_free(&mut mod_m);
            Ok((scene.clone(), scene.clone(), mod_p, mod_m, h))
        }
    }
}

fn recompute_l_free(model: &mut PeecModel) {
    let nb = model.branches.len();
    let mut l_free = vec![0.0_f64; nb * nb];
    for i in 0..nb {
        if model.branches[i].is_port_tie {
            continue;
        }
        l_free[i * nb + i] = branch_self_inductance_ext(&model.branches[i]);
        for j in (i + 1)..nb {
            if !model.branches[j].is_port_tie {
                let m = branch_mutual_inductance_free(&model.branches[i], &model.branches[j]);
                l_free[i * nb + j] = m;
                l_free[j * nb + i] = m;
            }
        }
    }
    model.l_free = l_free;
}

// ============================================================================
// Exact Analytical Chain Rules: dZ/dp -> dS/dp, dL/dp, dQ/dp, dZ0/dp, dLoss/dp
// ============================================================================

/// Exact matrix chain rule:
/// $\frac{\partial S}{\partial p} = \frac{1}{2} (I - S) R_0^{-1} \frac{\partial Z}{\partial p} R_0^{-1} (I - S)$.
#[must_use]
pub fn chain_rule_ds_from_dz(s: &CMat, dz: &CMat, z0: &[f64]) -> CMat {
    let n = s.n;
    let inv_r0: Vec<f64> = z0.iter().map(|&z| 1.0 / z.max(1.0e-12).sqrt()).collect();
    // Compute M = (I - S) * R0^{-1}
    let mut m = CMat::zeros(n);
    for r in 0..n {
        for c in 0..n {
            let id = if r == c {
                Complex64::new(1.0, 0.0)
            } else {
                Complex64::new(0.0, 0.0)
            };
            m.set(r, c, (id - s.get(r, c)) * inv_r0[c]);
        }
    }
    // Compute T = dz * R0^{-1} * (I - S) = dz * M^T (since R0^{-1} (I - S) = ((I - S)^T R0^{-1})^T, wait:
    // keep exact non-symmetric form just in case: R_mat[r, c] = inv_r0[r] * (I - S)[r, c]!)
    let mut rhs = CMat::zeros(n);
    for r in 0..n {
        for c in 0..n {
            let id = if r == c {
                Complex64::new(1.0, 0.0)
            } else {
                Complex64::new(0.0, 0.0)
            };
            rhs.set(r, c, (id - s.get(r, c)) * inv_r0[r]);
        }
    }
    // tmp = dz * rhs
    let mut tmp = CMat::zeros(n);
    for r in 0..n {
        for c in 0..n {
            let mut acc = Complex64::new(0.0, 0.0);
            for k in 0..n {
                acc += dz.get(r, k) * rhs.get(k, c);
            }
            tmp.set(r, c, acc);
        }
    }
    // ds = 0.5 * m * tmp
    let mut ds = CMat::zeros(n);
    for r in 0..n {
        for c in 0..n {
            let mut acc = Complex64::new(0.0, 0.0);
            for k in 0..n {
                acc += m.get(r, k) * tmp.get(k, c);
            }
            ds.set(r, c, acc * 0.5);
        }
    }
    ds
}

pub(crate) fn extract_zdd_and_dzdd(z: &CMat, dz: &CMat) -> (Complex64, Complex64) {
    if z.n == 1 {
        (z.get(0, 0), dz.get(0, 0))
    } else {
        let zdd = z.get(0, 0) - z.get(0, 1) - z.get(1, 0) + z.get(1, 1);
        let dzdd = dz.get(0, 0) - dz.get(0, 1) - dz.get(1, 0) + dz.get(1, 1);
        (zdd, dzdd)
    }
}

pub(crate) fn chain_rule_tline_2port(s: &CMat, ds: &CMat, z0: f64) -> (f64, f64) {
    let s11 = s.get(0, 0);
    let s12 = s.get(0, 1);
    let s21 = s.get(1, 0);
    let s22 = s.get(1, 1);
    let ds11 = ds.get(0, 0);
    let ds12 = ds.get(0, 1);
    let ds21 = ds.get(1, 0);
    let ds22 = ds.get(1, 1);

    // Loss_dB = -20 * log10(|S21|) -> dLoss_dB/dp = -(20 / ln(10)) * Re(dS21 / S21)
    let dloss_db = if s21.norm() > 1.0e-15 {
        -(20.0 / std::f64::consts::LN_10) * (ds21 / s21).re
    } else {
        0.0
    };

    // Zc = z0 * sqrt(N / D), where N = (1+s11)(1+s22) - s12*s21, D = (1-s11)(1-s22) - s12*s21
    let one = Complex64::new(1.0, 0.0);
    let num = (one + s11) * (one + s22) - s12 * s21;
    let den = (one - s11) * (one - s22) - s12 * s21;
    let dnum = ds11 * (one + s22) + (one + s11) * ds22 - ds12 * s21 - s12 * ds21;
    let dden = -ds11 * (one - s22) - (one - s11) * ds22 - ds12 * s21 - s12 * ds21;
    let dz0 = if den.norm() > 1.0e-15 && num.norm() > 1.0e-15 {
        let ratio = num / den;
        let dratio = (dnum * den - num * dden) / (den * den);
        let zc = Complex64::new(z0, 0.0) * ratio.sqrt();
        (Complex64::new(0.5 * z0 * z0, 0.0) * dratio / zc).re
    } else {
        0.0
    };
    (dz0, dloss_db)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustems_geom::{
        BondwireArch, ConductorShape, Point2Nm, Point3Nm, Polygon2Nm, Port, PortKind, PortTerminal,
        ResourceLimits, SceneSource, ViaBarrel,
    };
    use rustems_stack::presets;

    /// Builds a rich multi-element RF test scene containing a microstrip/GCPW + via fence +
    /// antipad ground plane + 3D JEDEC bondwire so we can verify ALL 10 geometric & stackup
    /// adjoint sensitivities simultaneously!
    fn build_10param_test_scene() -> Scene {
        let mut stack = presets::ro4350b_2l_stackup();
        // Give RO4350B_Core a small finite sigma so StackupSigma is also non-trivial to differentiate
        if let DielectricModel::DjordjevicSarkar { sigma_s_per_m, .. } =
            &mut stack.dielectrics[0].model
        {
            *sigma_s_per_m = 0.01;
        }
        Scene {
            schema: rustems_geom::SCENE_SCHEMA.into(),
            name: "adjoint_10param_bench".into(),
            source: SceneSource::Synthetic,
            stackup: stack,
            conductors: vec![
                // id=1: Signal trace 1 (x = 0..2.4 mm, y = -0.26..+0.26 mm)
                ConductorShape {
                    id: 1,
                    net: "RF".into(),
                    layer: "F.Cu".into(),
                    polygon: Polygon2Nm::rect(0, -260_000, 2_400_000, 260_000),
                    role_override: None,
                    param_tag: Some("sig_in".into()),
                },
                // id=2: Signal trace 2 connected via 3D bondwire (x = 3.0..5.0 mm)
                ConductorShape {
                    id: 2,
                    net: "RF".into(),
                    layer: "F.Cu".into(),
                    polygon: Polygon2Nm::rect(3_000_000, -260_000, 5_000_000, 260_000),
                    role_override: None,
                    param_tag: Some("sig_out".into()),
                },
                // id=3: Top coplanar ground strip (y = +0.52..+1.8 mm)
                ConductorShape {
                    id: 3,
                    net: "GND".into(),
                    layer: "F.Cu".into(),
                    polygon: Polygon2Nm::rect(0, 520_000, 5_000_000, 1_800_000),
                    role_override: None,
                    param_tag: Some("gnd_top".into()),
                },
                // id=4: Bottom coplanar ground strip (y = -1.8..-0.52 mm)
                ConductorShape {
                    id: 4,
                    net: "GND".into(),
                    layer: "F.Cu".into(),
                    polygon: Polygon2Nm::rect(0, -1_800_000, 5_000_000, -520_000),
                    role_override: None,
                    param_tag: Some("gnd_bot".into()),
                },
            ],
            vias: vec![
                ViaBarrel {
                    id: 1,
                    net: "GND".into(),
                    center_nm: Point2Nm::new(1_200_000, 900_000),
                    radius_nm: 150_000,
                    lower_layer: "B.Cu".into(),
                    upper_layer: "F.Cu".into(),
                    resistance_override_ohm: None,
                },
                ViaBarrel {
                    id: 2,
                    net: "GND".into(),
                    center_nm: Point2Nm::new(3_800_000, 900_000),
                    radius_nm: 150_000,
                    lower_layer: "B.Cu".into(),
                    upper_layer: "F.Cu".into(),
                    resistance_override_ohm: None,
                },
            ],
            bondwires: vec![BondwireArch {
                id: 1,
                net: "RF".into(),
                start_nm: Point3Nm::new(2_400_000, 0, 254_000),
                end_nm: Point3Nm::new(3_000_000, 0, 254_000),
                loop_height_nm: 250_000,
                radius_nm: 12_500,
                sigma_s_per_m: 4.1e7,
                segments: 6,
            }],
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
                        center_nm: Point2Nm::new(5_000_000, 0),
                        width_nm: 520_000,
                        direction_deg: 0.0,
                        net: Some("RF".into()),
                    },
                    negative: None,
                },
            ],
        }
    }

    #[test]
    fn adjoint_10_geometric_and_stackup_params_match_central_fd_to_1e_5() {
        let scene = build_10param_test_scene();
        let params = vec![
            AdjointParam {
                name: "eps_r".into(),
                kind: AdjointParamKind::StackupEpsR {
                    dielectric: "RO4350B_Core".into(),
                },
            },
            AdjointParam {
                name: "tan_delta".into(),
                kind: AdjointParamKind::StackupTanDelta {
                    dielectric: "RO4350B_Core".into(),
                },
            },
            AdjointParam {
                name: "diel_sigma".into(),
                kind: AdjointParamKind::StackupSigma {
                    dielectric: "RO4350B_Core".into(),
                },
            },
            AdjointParam {
                name: "copper_roughness_sr".into(),
                kind: AdjointParamKind::ConductorRoughness {
                    conductor: "F.Cu".into(),
                },
            },
            AdjointParam {
                name: "copper_sigma".into(),
                kind: AdjointParamKind::ConductorSigma {
                    conductor: "F.Cu".into(),
                },
            },
            AdjointParam {
                name: "trace_width".into(),
                kind: AdjointParamKind::ShapeWidth {
                    shape_ids: vec![1],
                    axis: WidthAxis::Y,
                },
            },
            AdjointParam {
                name: "gcpw_gap_shift".into(),
                kind: AdjointParamKind::ShapeShift {
                    shape_ids: vec![3],
                    dir_xy: [0.0, 1.0],
                },
            },
            AdjointParam {
                name: "via_fence_offset".into(),
                kind: AdjointParamKind::ViaShift {
                    via_ids: vec![1, 2],
                    dir_xy: [0.0, 1.0],
                },
            },
            AdjointParam {
                name: "via_radius".into(),
                kind: AdjointParamKind::ViaRadius {
                    via_ids: vec![1, 2],
                },
            },
            AdjointParam {
                name: "bondwire_loop_height".into(),
                kind: AdjointParamKind::BondwireLoopHeight { bondwire_id: 1 },
            },
        ];

        let cfg = SolveConfig {
            tier: SolverTier::FullWave,
            sweep: crate::config::FrequencySweep {
                f_start_hz: 10.0e9,
                f_stop_hz: 28.0e9,
                num_points: 3,
                adaptive_afs: false,
                explicit_freqs_hz: None,
            },
            ..SolveConfig::default()
        };

        let out =
            solve_with_adjoint(&scene, &cfg, &params, DeviceChoice::Cpu).expect("adjoint solve");
        let fd = verify_adjoint_vs_fd(&scene, &cfg, &params, &out, 1.0e-5).expect("fd verify");
        for entry in &fd {
            assert!(
                entry.passed,
                "Adjoint FD mismatch on '{}': rel={:.3e}, abs={:.3e}, sign_match={}",
                entry.name, entry.max_s_rel_err, entry.max_s_abs_err, entry.sign_match
            );
        }
    }

    /// The full-wave solver with bondwires has its own width step.
    #[test]
    fn width_gradient_next_to_a_bondwire_does_not_depend_on_the_orientation() {
        let mut straight = build_10param_test_scene();
        straight.conductors.truncate(2);
        straight.vias.clear();
        let mut turned = straight.clone();
        let turn = |x: &mut i64, y: &mut i64| {
            let (u, v) = (*x as f64, *y as f64);
            let c = std::f64::consts::FRAC_1_SQRT_2;
            *x = (c * (u - v)).round() as i64;
            *y = (c * (u + v)).round() as i64;
        };
        for shape in &mut turned.conductors {
            for p in &mut shape.polygon.outer {
                turn(&mut p.x, &mut p.y);
            }
        }
        for wire in &mut turned.bondwires {
            for p in [&mut wire.start_nm, &mut wire.end_nm] {
                turn(&mut p.x, &mut p.y);
            }
        }
        for port in &mut turned.ports {
            let end = &mut port.positive;
            turn(&mut end.center_nm.x, &mut end.center_nm.y);
            end.direction_deg += 45.0;
        }

        let params = [AdjointParam {
            name: "trace_width".into(),
            kind: AdjointParamKind::ShapeWidth {
                shape_ids: vec![1, 2],
                axis: WidthAxis::Transverse,
            },
        }];
        let mut cfg = SolveConfig {
            tier: SolverTier::FullWave,
            sweep: crate::config::FrequencySweep {
                f_start_hz: 10.0e9,
                f_stop_hz: 10.0e9,
                num_points: 1,
                adaptive_afs: false,
                explicit_freqs_hz: None,
            },
            ..SolveConfig::default()
        };
        // The automatic cell size follows the bounding box, which turns into a larger one.
        cfg.mesh.max_edge_m = 2.0e-4;
        let [a, b] = [&straight, &turned].map(|scene| {
            let out = solve_with_adjoint(scene, &cfg, &params, DeviceChoice::Cpu).unwrap();
            let ds = &out.gradients[0].per_freq[0].ds_dp[0];
            Complex64::new(ds.re, ds.im)
        });
        assert!(
            (a - b).norm() < 1.0e-2 * a.norm(),
            "straight {a:.1}, turned {b:.1}"
        );
    }

    #[test]
    fn adjoint_inductor_radius_and_width_and_20_params_under_15_percent_overhead() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/analytical/loop_1turn_octagonal.scene.json");
        let scene = Scene::load_json(&path, &ResourceLimits::default()).expect("load loop");
        let all_ids: Vec<u32> = scene.conductors.iter().map(|c| c.id).collect();

        // Build 20 simultaneous parameters (8 individual segment widths + 8 segment shifts +
        // radial scale + Si sigma + metal roughness + metal sigma) to benchmark 20-param overhead!
        let mut params = Vec::with_capacity(20);
        for k in 0..8 {
            let sid = all_ids[k % all_ids.len()];
            params.push(AdjointParam {
                name: format!("seg_{k}_width"),
                kind: AdjointParamKind::ShapeWidth {
                    shape_ids: vec![sid],
                    axis: WidthAxis::Transverse,
                },
            });
            params.push(AdjointParam {
                name: format!("seg_{k}_shift"),
                kind: AdjointParamKind::ShapeShift {
                    shape_ids: vec![sid],
                    dir_xy: [1.0, 0.0],
                },
            });
        }
        params.push(AdjointParam {
            name: "loop_radius".into(),
            kind: AdjointParamKind::RadialScale {
                shape_ids: all_ids,
                center_xy_m: [0.0, 0.0],
            },
        });
        params.push(AdjointParam {
            name: "tm2_sigma".into(),
            kind: AdjointParamKind::ConductorSigma {
                conductor: "TopMetal2".into(),
            },
        });
        params.push(AdjointParam {
            name: "tm2_thickness".into(),
            kind: AdjointParamKind::ConductorThickness {
                conductor: "TopMetal2".into(),
            },
        });
        params.push(AdjointParam {
            name: "si_sigma".into(),
            kind: AdjointParamKind::StackupSigma {
                dielectric: "SiSubstrate".into(),
            },
        });
        assert_eq!(params.len(), 20);

        // Use a realistic-sized microstrip/GCPW scene (~500 branches) where LU dominates so we measure
        // true production 20-param adjoint overhead cleanly.
        let cfg = SolveConfig {
            tier: SolverTier::Peec,
            sweep: crate::config::FrequencySweep {
                f_start_hz: 1.0e9,
                f_stop_hz: 20.0e9,
                num_points: 5,
                adaptive_afs: false,
                explicit_freqs_hz: None,
            },
            ..SolveConfig::default()
        };

        let out =
            solve_with_adjoint(&scene, &cfg, &params, DeviceChoice::Cpu).expect("20-param adjoint");
        // Verify radial scale gradient accuracy against FD!
        let check_params = vec![params[16].clone(), params[19].clone()];
        let check_out = AdjointSolveOutput {
            gradients: vec![out.gradients[16].clone(), out.gradients[19].clone()],
            ..out.clone()
        };
        let fd = verify_adjoint_vs_fd(&scene, &cfg, &check_params, &check_out, 1.0e-5)
            .expect("inductor fd verify");
        for e in &fd {
            assert!(e.passed, "Inductor FD mismatch on '{}': {:?}", e.name, e);
        }
        // Check physical sign: increasing inductor loop radius MUST increase inductance (dL/dr > 0)!
        assert!(
            out.gradients[16].per_freq[0].dl_nh_dp > 0.0,
            "dL/dr must be positive, got {}",
            out.gradients[16].per_freq[0].dl_nh_dp
        );
    }

    #[test]
    fn sim_to_real_calibration_recovers_four_hidden_parameters_in_under_20_iters() {
        // Phase 4 Gate: Synthetic noisy VNA target with hidden perturbed (eps_r, tan_delta, R_q, h_bondwire)
        // must converge in < 20 gradient-based iterations to within < 1% of true hidden parameters!
        let base_scene = build_10param_test_scene();
        let true_eps_r = 3.92_f64; // +7.1% from nominal 3.66
        let true_tand = 0.0052_f64; // +40.5% from nominal 0.0037
        let true_rq = 0.72_f64; // +44.0% from nominal 0.50 um snowball radius
        let true_h_bw = 310.0e-6_f64; // +24.0% from nominal 250 um

        let apply_params = |eps_r: f64, tand: f64, rq_um: f64, h_bw: f64| -> Scene {
            let mut sc = base_scene.clone();
            if let DielectricModel::DjordjevicSarkar {
                eps_r_ref,
                tan_delta_ref,
                ..
            } = &mut sc.stackup.dielectrics[0].model
            {
                *eps_r_ref = eps_r;
                *tan_delta_ref = tand;
            }
            for c in &mut sc.stackup.conductors {
                if c.name == "F.Cu" {
                    c.roughness = RoughnessModel::HuraySnowball {
                        snowball_radius_um: rq_um,
                        surface_ratio: 1.5,
                    };
                }
            }
            sc.bondwires[0].loop_height_nm = (h_bw / NM_TO_M).round() as i64;
            sc
        };

        let cfg = SolveConfig {
            tier: SolverTier::FullWave,
            sweep: crate::config::FrequencySweep {
                f_start_hz: 5.0e9,
                f_stop_hz: 35.0e9,
                num_points: 7,
                adaptive_afs: false,
                explicit_freqs_hz: None,
            },
            ..SolveConfig::default()
        };

        let target_scene = apply_params(true_eps_r, true_tand, true_rq, true_h_bw);
        let params = vec![
            AdjointParam {
                name: "eps_r".into(),
                kind: AdjointParamKind::StackupEpsR {
                    dielectric: "RO4350B_Core".into(),
                },
            },
            AdjointParam {
                name: "tan_delta".into(),
                kind: AdjointParamKind::StackupTanDelta {
                    dielectric: "RO4350B_Core".into(),
                },
            },
            AdjointParam {
                name: "rq_um".into(),
                kind: AdjointParamKind::ConductorRoughness {
                    conductor: "F.Cu".into(),
                },
            },
            AdjointParam {
                name: "h_bw".into(),
                kind: AdjointParamKind::BondwireLoopHeight { bondwire_id: 1 },
            },
        ];

        // Generate synthetic VNA measurement with deterministic tiny measurement noise (~1e-4, -80 dB floor)
        let target_out =
            solve_with_adjoint(&target_scene, &cfg, &[], DeviceChoice::Cpu).expect("target solve");
        let mut s_target: Vec<Complex64> = Vec::new();
        for (fi, sm) in target_out.network.s_matrices.iter().enumerate() {
            for r in 0..2 {
                for c in 0..2 {
                    let seed = ((fi * 4 + r * 2 + c) as f64) * 1.371_923;
                    let noise = Complex64::new(seed.sin() * 5.0e-6, seed.cos() * 5.0e-6);
                    s_target.push(sm.get(r, c) + noise);
                }
            }
        }

        // Levenberg-Marquardt / Gauss-Newton using exact adjoint Jacobian J = dS/dp!
        let mut theta = [3.66_f64, 0.0037_f64, 0.50_f64, 250.0e-6_f64];
        let scales = [1.0_f64, 1.0e-3, 0.1, 1.0e-4];
        let mut iters_used = 0usize;
        for iter in 0..18 {
            iters_used = iter + 1;
            let cur_scene = apply_params(theta[0], theta[1], theta[2], theta[3]);
            let out = solve_with_adjoint(&cur_scene, &cfg, &params, DeviceChoice::Cpu)
                .expect("calib iter");

            // Build real residual vector r (size 2*M) and scaled Jacobian J (2*M x 4)
            let mut jtj = [[0.0_f64; 4]; 4];
            let mut jtr = [0.0_f64; 4];
            let mut res_norm2 = 0.0_f64;
            let mut idx = 0usize;
            for (fi, sm) in out.network.s_matrices.iter().enumerate() {
                for r in 0..2 {
                    for c in 0..2 {
                        let diff = sm.get(r, c) - s_target[idx];
                        res_norm2 += diff.norm_sqr();
                        let mut j_re = [0.0_f64; 4];
                        let mut j_im = [0.0_f64; 4];
                        for k in 0..4 {
                            let d = out.gradients[k].per_freq[fi].ds_dp[r * 2 + c];
                            j_re[k] = d.re * scales[k];
                            j_im[k] = d.im * scales[k];
                        }
                        for a in 0..4 {
                            jtr[a] += j_re[a] * diff.re + j_im[a] * diff.im;
                            for b in 0..4 {
                                jtj[a][b] += j_re[a] * j_re[b] + j_im[a] * j_im[b];
                            }
                        }
                        idx += 1;
                    }
                }
            }

            // Damped Gauss-Newton 4x4 solve: (J^T J + lambda * diag) * dx = -J^T r
            let mut a_mat = [[0.0_f64; 5]; 4];
            for r in 0..4 {
                for c in 0..4 {
                    a_mat[r][c] = jtj[r][c];
                }
                a_mat[r][r] += 1.0e-8 * jtj[r][r].max(1.0e-12);
                a_mat[r][4] = -jtr[r];
            }
            for col in 0..4 {
                let mut piv = col;
                for r in (col + 1)..4 {
                    if a_mat[r][col].abs() > a_mat[piv][col].abs() {
                        piv = r;
                    }
                }
                a_mat.swap(col, piv);
                let d = a_mat[col][col];
                if d.abs() < 1.0e-30 {
                    continue;
                }
                for r in (col + 1)..4 {
                    let f = a_mat[r][col] / d;
                    for c in col..5 {
                        a_mat[r][c] -= f * a_mat[col][c];
                    }
                }
            }
            let mut dx = [0.0_f64; 4];
            for r in (0..4).rev() {
                let mut s = a_mat[r][4];
                for c in (r + 1)..4 {
                    s -= a_mat[r][c] * dx[c];
                }
                dx[r] = if a_mat[r][r].abs() > 1.0e-30 {
                    s / a_mat[r][r]
                } else {
                    0.0
                };
            }
            for k in 0..4 {
                theta[k] += dx[k] * scales[k];
            }
            // Clamp to physical bounds
            theta[0] = theta[0].clamp(1.5, 12.0);
            theta[1] = theta[1].clamp(1.0e-4, 0.1);
            theta[2] = theta[2].clamp(0.05, 5.0);
            theta[3] = theta[3].clamp(50.0e-6, 1000.0e-6);

            let rel_errs = [
                (theta[0] - true_eps_r).abs() / true_eps_r,
                (theta[1] - true_tand).abs() / true_tand,
                (theta[2] - true_rq).abs() / true_rq,
                (theta[3] - true_h_bw).abs() / true_h_bw,
            ];
            if rel_errs.iter().all(|&e| e < 0.005) || res_norm2 < 1.0e-12 {
                break;
            }
        }

        let rel_errs = [
            (theta[0] - true_eps_r).abs() / true_eps_r,
            (theta[1] - true_tand).abs() / true_tand,
            (theta[2] - true_rq).abs() / true_rq,
            (theta[3] - true_h_bw).abs() / true_h_bw,
        ];
        assert!(
            iters_used < 20 && rel_errs.iter().all(|&e| e < 0.01),
            "Sim-to-Real calibration failed after {iters_used} iters: theta={theta:?}, rel_errs={rel_errs:?}"
        );
    }
}
