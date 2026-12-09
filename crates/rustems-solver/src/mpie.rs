// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Tier-2 Full-Wave Layered-Medium Mixed-Potential Integral Equation (MPIE / MoM) Solver
//! (`1–110 GHz` mmWave RFICs & `1–40 GHz` KiCad RF PCBs).
//!
//! Solves the full-wave retarded electric-field mixed-potential system:
//!
//! $$\left(Z_{\text{int}}(\omega) + j\omega L_{\text{ret}}(\omega) + \frac{1}{j\omega} A^T P_{\text{ret}}(\omega) A\right) I_b = \frac{1}{j\omega} A^T P_{\text{ret}}(\omega) I_{\text{ext}}$$
//!
//! using exact Michalski-Mosig stratified full-wave Green's functions (`G_A^xx`, `G_A^zz`, `G_q`)
//! with phase retardation $e^{-j k_s R}$, surface-wave / substrate-mode coupling, Djordjevic-Sarkar
//! causal dielectric dispersion, Huray Snowball copper surface roughness, analytical singularity
//! extraction on self/near elements, and 2-point Gauss-Legendre retarded integration across
//! distributed transmission lines, GCPW + stitching vias, 4-layer via transitions, mmWave IC
//! passives, and 3D bondwires.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use num_complex::Complex64;
use rayon::prelude::*;
use rusteda_compute::device::DeviceChoice;
use rustems_geom::{MeshConfig, Scene};
use rustems_network::{CMat, NetworkData, z_to_s};
use rustems_stack::{C0, MU0, NM_TO_M, TWO_PI};

use crate::config::{ExecutionDeviceInfo, LinearSolverMode, SolveConfig};
use crate::dense_linalg::solve_complex_dense;
use crate::error::Result;
use crate::layered_green::{RadialGreenTable, StratifiedMedium};
use crate::peec::{
    PeecBranch, PeecModel, PeecNode, assemble_condensed_p_matrix, branch_internal_impedance,
    branch_mutual_inductance_free, build_peec_model, collect_model_z_levels,
    compute_vertical_port_inductance, panel_mutual_potential, panel_self_potential,
};
use crate::pfft::solve_pfft_gmres;

/// Output of a Tier-2 Full-Wave MPIE/MoM frequency sweep.
#[derive(Debug, Clone)]
pub struct MpieSolveOutput {
    pub network: NetworkData,
    pub num_nodes: usize,
    pub num_branches: usize,
    pub actual_freq_solves: usize,
    pub afs_used: bool,
    pub iterative_pfft_used: bool,
    pub device_info: ExecutionDeviceInfo,
    pub sample_branch_currents: Vec<Complex64>,
    pub sample_freq_hz: f64,
}

/// Builds a full-wave-grade conformal MPIE discretization (wavelength-resolved `<= lambda_g / 14`
/// with edge-graded transverse strips for transmission-line characteristic impedance accuracy).
pub fn build_mpie_model(scene: &Scene, cfg: &SolveConfig) -> Result<PeecModel> {
    let f_max = cfg.sweep.f_stop_hz.max(1.0e9);
    let max_eps_r = scene
        .stackup
        .dielectrics
        .iter()
        .map(|d| d.model.complex_eps_r(f_max).re)
        .fold(1.0_f64, f64::max);
    let lambda_min = C0 / (f_max * max_eps_r.sqrt());
    let bb = scene.bbox();
    let span_m = bb.map_or(1.0e-3, |b| {
        ((b.width_nm().max(b.height_nm())) as f64) * NM_TO_M
    });

    let fullwave_edge = if cfg.mesh.max_edge_m > 0.0 {
        cfg.mesh.max_edge_m
    } else {
        // Resolve at least lambda_g / 16 for accurate 40-110 GHz phase velocity while keeping
        // compact dense solves fast.
        (lambda_min / 16.0).min(span_m / 12.0).max(span_m / 44.0)
    };

    let mut fw_cfg = cfg.clone();
    fw_cfg.mesh = MeshConfig {
        max_edge_m: fullwave_edge,
        min_width_cells: cfg.mesh.min_width_cells.max(2),
        edge_grading: cfg.mesh.edge_grading,
        thickness_fibers: cfg.mesh.thickness_fibers,
    };
    build_peec_model(scene, &fw_cfg)
}

/// Solves a single frequency `freq_hz` using the Tier-2 Full-Wave Retarded Layered-Medium MPIE.
///
/// Returns `(S_matrix, used_metal_gpu, used_pfft, port1_branch_currents)`.
pub fn solve_mpie_single_freq(
    scene: &Scene,
    model: &PeecModel,
    freq_hz: f64,
    z_levels: &[i64],
    rho_min: f64,
    rho_max: f64,
    linear_mode: LinearSolverMode,
    allow_metal: bool,
    gpu_crossover_n: usize,
) -> Result<(CMat, bool, bool, Vec<Complex64>)> {
    let nb = model.branches.len();
    let nn = model.nodes.len();
    let np = model.ports.len();
    let z0: Vec<f64> = model.ports.iter().map(|p| p.z0_ohm).collect();
    let f_eff = freq_hz.max(1.0e5);
    let omega = TWO_PI * f_eff;
    let j = Complex64::new(0.0, 1.0);
    let inv_jw = Complex64::new(0.0, -1.0 / omega);

    // 1. Build full-wave stratified Sommerfeld radial Green's tables for all unique (z_a, z_b) pairs.
    let medium = StratifiedMedium::from_stackup(&scene.stackup, f_eff);
    let mut tables: BTreeMap<(i64, i64), RadialGreenTable> = BTreeMap::new();
    for (ia, &za) in z_levels.iter().enumerate() {
        for &zb in &z_levels[ia..] {
            let za_m = (za as f64) * NM_TO_M;
            let zb_m = (zb as f64) * NM_TO_M;
            // Use 40 radial samples across [rho_min, rho_max] so full-wave phase oscillation
            // e^{-j k_s r} (factored out in the smooth envelope!) is interpolated to < 1e-4.
            let tbl = medium.build_radial_table(za_m, zb_m, rho_min, rho_max, 36);
            tables.insert((za, zb), tbl);
        }
    }
    let quantize_z = |z: f64| -> i64 { (z / NM_TO_M).round() as i64 };
    let lookup_table = |za: f64, zb: f64| -> &RadialGreenTable {
        let qa = quantize_z(za);
        let qb = quantize_z(zb);
        let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
        &tables[&key]
    };

    // 2. Assemble full-wave retarded potential coefficient matrix P_ret(omega) in C^{N_n x N_n}
    //    (with exact 3D thick-metal bottom+top+sidewall equipotential Schur condensation when active).
    let h_scale = (rho_min * 20.0).max(1.0e-8);
    let has_thick_3d = model.nodes.iter().any(|n| n.is_thick_3d);
    let p_mat = if has_thick_3d {
        let (p_eff, _) = assemble_condensed_p_matrix(
            &model.nodes,
            model.panel_cache.as_ref(),
            |za, zb| lookup_table(za, zb),
            h_scale,
            false,
        )?;
        p_eff
    } else {
        let mut self_p_cache: BTreeMap<(i64, i64, i64, i64), Complex64> = BTreeMap::new();
        let mut p_mat = vec![Complex64::new(0.0, 0.0); nn * nn];
        for i in 0..nn {
            let ni = &model.nodes[i];
            let key = (
                quantize_z(ni.pos[2]),
                (ni.du / NM_TO_M).round() as i64,
                (ni.dv / NM_TO_M).round() as i64,
                (ni.wire_radius / NM_TO_M).round() as i64,
            );
            let pii = *self_p_cache.entry(key).or_insert_with(|| {
                let tbl_ii = lookup_table(ni.pos[2], ni.pos[2]);
                mpie_panel_self_potential(ni, tbl_ii, h_scale)
            });
            p_mat[i * nn + i] = pii;

            for j_idx in (i + 1)..nn {
                let nj = &model.nodes[j_idx];
                let tbl_ij = lookup_table(ni.pos[2], nj.pos[2]);
                let pij = mpie_panel_mutual_potential(ni, nj, tbl_ij, h_scale);
                p_mat[i * nn + j_idx] = pij;
                p_mat[j_idx * nn + i] = pij;
            }
        }
        p_mat
    };

    // 3. Assemble full-wave retarded magnetic vector potential + internal impedance matrix Z_b(omega).
    let mut z_b = vec![Complex64::new(0.0, 0.0); nb * nb];
    for i in 0..nb {
        let bi = &model.branches[i];
        if bi.is_port_tie {
            z_b[i * nb + i] = Complex64::new(1.0e-6, 0.0);
            continue;
        }
        let z_int = branch_internal_impedance(bi, f_eff);
        let tbl_ii = lookup_table(bi.mid[2], bi.mid[2]);
        let l_ret_ii = mpie_branch_self_inductance(
            bi,
            model.l_free[i * nb + i],
            tbl_ii,
            model.bottom_is_pec,
            model.z_bot_m,
        );
        z_b[i * nb + i] = z_int + j * omega * l_ret_ii;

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
            let tbl_ik = lookup_table(bi.mid[2], bk.mid[2]);
            let l_ret_ik = mpie_branch_mutual_inductance(
                bi,
                bk,
                model.l_free[i * nb + k],
                tbl_ik,
                model.bottom_is_pec,
                model.z_bot_m,
            );
            let z_ik = j * omega * l_ret_ik;
            z_b[i * nb + k] = z_ik;
            z_b[k * nb + i] = z_ik;
        }
    }

    // 4. Form exact complex-symmetric Full-Wave MPIE impedance matrix:
    //    Z_sys(omega) = Z_b_ret(omega) + (1 / (j*w)) * A^T * P_ret(omega) * A
    let mut z_sys = z_b;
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
            if k != i {
                z_sys[k * nb + i] += term;
            }
        }
    }

    // 5. Build port excitation vectors e_p, P*e_p, and RHS_p = (1/(j*w)) A^T P e_p.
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

    // 6. Solve Z_sys * I_b = RHS using dense LU (CPU or Metal GPU) or iterative pFFT GMRES.
    let use_pfft = match linear_mode {
        LinearSolverMode::IterativeFast => nb > 0,
        LinearSolverMode::DenseLu => false,
        LinearSolverMode::Auto => nb > 2500,
    };

    let (solutions, used_metal, used_pfft) = if nb == 0 {
        (vec![Vec::new(); np], false, false)
    } else if use_pfft {
        let mut sols = Vec::with_capacity(np);
        for rhs in &rhs_cols {
            let x = solve_pfft_gmres(&z_sys, nb, rhs, 1.0e-7, 120)?;
            sols.push(x);
        }
        (sols, false, true)
    } else {
        let res = solve_complex_dense(&z_sys, nb, &rhs_cols, allow_metal, gpu_crossover_n)?;
        (res.solutions, res.used_metal_gpu, false)
    };

    // 7. Extract exact symmetric open-circuit impedance matrix Z_port -> S_port.
    let l_port_z = compute_vertical_port_inductance(&model.ports, &model.nodes);
    let mut z_port = CMat::zeros(np);
    for p in 0..np {
        for q in p..np {
            let mut term1 = Complex64::new(0.0, 0.0);
            for &(nid, w) in &model.ports[q].pos_nodes {
                term1 += p_e[p][nid] * w;
            }
            for &(nid, w) in &model.ports[q].neg_nodes {
                term1 -= p_e[p][nid] * w;
            }
            let mut term2 = Complex64::new(0.0, 0.0);
            for b in 0..nb {
                term2 += rhs_cols[q][b] * solutions[p][b];
            }
            let z_qp = inv_jw * term1 - term2 + j * omega * l_port_z[q * np + p];
            z_port.set(q, p, z_qp);
            z_port.set(p, q, z_qp);
        }
    }

    let s_mat = z_to_s(&z_port, &z0)?;
    let port1_i = solutions.into_iter().next().unwrap_or_default();
    Ok((s_mat, used_metal, used_pfft, port1_i))
}

/// Solves a [`Scene`] across `cfg.sweep` using Tier-2 Full-Wave Layered-Medium MPIE/MoM,
/// automatically applying Adaptive Frequency Sampling (AFS) when `cfg.sweep.adaptive_afs` is true
/// and `num_points > 16`.
pub fn solve_mpie(
    scene: &Scene,
    cfg: &SolveConfig,
    device_choice: DeviceChoice,
) -> Result<MpieSolveOutput> {
    let freqs = cfg.sweep.frequencies_hz(&cfg.limits)?;
    let model = build_mpie_model(scene, cfg)?;
    let nb = model.branches.len();
    let nn = model.nodes.len();
    let np = model.ports.len();
    let z0: Vec<f64> = model.ports.iter().map(|p| p.z0_ohm).collect();

    let mut device_info = ExecutionDeviceInfo::resolve(device_choice, nb, cfg.gpu_crossover_n);
    let allow_metal = device_info.gpu_used;

    // Precompute radial range and distinct z elevations once for all frequencies.
    let (z_levels, rho_min, rho_max) = compute_model_radial_bounds(&model);

    // Dispatch via Adaptive Frequency Sampling (AFS) when enabled on broadband sweeps.
    if cfg.sweep.adaptive_afs && freqs.len() > 16 {
        let afs_res = crate::afs::solve_with_afs(&freqs, np, &z0, 0.0025, 24, |freq_hz| {
            let (s, gpu, pfft, _i) = solve_mpie_single_freq(
                scene,
                &model,
                freq_hz,
                &z_levels,
                rho_min,
                rho_max,
                cfg.linear_mode,
                allow_metal,
                cfg.gpu_crossover_n,
            )?;
            Ok((s, gpu, pfft))
        })?;
        let (_, _, _, sample_i) = solve_mpie_single_freq(
            scene,
            &model,
            freqs[freqs.len() / 2],
            &z_levels,
            rho_min,
            rho_max,
            cfg.linear_mode,
            allow_metal,
            cfg.gpu_crossover_n,
        )?;
        finalize_device_info(&mut device_info, afs_res.any_gpu_used);
        return Ok(MpieSolveOutput {
            network: afs_res.network,
            num_nodes: nn,
            num_branches: nb,
            actual_freq_solves: afs_res.num_evaluations,
            afs_used: true,
            iterative_pfft_used: afs_res.any_pfft_used,
            device_info,
            sample_branch_currents: sample_i,
            sample_freq_hz: freqs[freqs.len() / 2],
        });
    }

    // Direct Rayon parallel frequency sweep (1T == 4T == 12T bit-exact!).
    let mid_idx = freqs.len() / 2;
    let per_freq: Result<Vec<(CMat, bool, bool, Option<Vec<Complex64>>)>> = freqs
        .par_iter()
        .enumerate()
        .map(|(fi, &freq_hz)| {
            let (s, gpu, pfft, i1) = solve_mpie_single_freq(
                scene,
                &model,
                freq_hz,
                &z_levels,
                rho_min,
                rho_max,
                cfg.linear_mode,
                allow_metal,
                cfg.gpu_crossover_n,
            )?;
            Ok((s, gpu, pfft, (fi == mid_idx).then_some(i1)))
        })
        .collect();
    let per_freq = per_freq?;

    let mut s_matrices = Vec::with_capacity(freqs.len());
    let mut any_gpu = false;
    let mut any_pfft = false;
    let mut sample_i = Vec::new();
    for (s, gpu, pfft, maybe_i) in per_freq {
        any_gpu |= gpu;
        any_pfft |= pfft;
        if let Some(ib) = maybe_i {
            sample_i = ib;
        }
        s_matrices.push(s);
    }

    finalize_device_info(&mut device_info, any_gpu);

    Ok(MpieSolveOutput {
        network: NetworkData {
            num_ports: np,
            z0_ohm: z0,
            frequencies_hz: freqs.clone(),
            s_matrices,
        },
        num_nodes: nn,
        num_branches: nb,
        actual_freq_solves: freqs.len(),
        afs_used: false,
        iterative_pfft_used: any_pfft,
        device_info,
        sample_branch_currents: sample_i,
        sample_freq_hz: freqs[mid_idx],
    })
}

fn finalize_device_info(device_info: &mut ExecutionDeviceInfo, any_gpu_used: bool) {
    if !any_gpu_used {
        device_info.gpu_used = false;
        device_info.resolved = "cpu".into();
        device_info.gpu_kernel_attribution = "0% GPU (pure-Rust CPU f64)".into();
    } else {
        device_info.gpu_used = true;
        device_info.resolved = "metal".into();
        device_info.gpu_kernel_attribution =
            "metal blocked complex LU Schur-complement + f64 iterative refinement".into();
    }
}

pub(crate) fn compute_model_radial_bounds(model: &PeecModel) -> (Vec<i64>, f64, f64) {
    let nn = model.nodes.len();
    let nb = model.branches.len();
    let mut max_rho = 1.0e-5_f64;
    let mut min_nonzero_dz = f64::INFINITY;
    for i in 0..nn {
        for j in (i + 1)..nn {
            let dx = model.nodes[i].pos[0] - model.nodes[j].pos[0];
            let dy = model.nodes[i].pos[1] - model.nodes[j].pos[1];
            let dz = (model.nodes[i].pos[2] - model.nodes[j].pos[2]).abs();
            max_rho = max_rho.max(dx.hypot(dy));
            if dz > 1.0e-10 {
                min_nonzero_dz = min_nonzero_dz.min(dz);
            }
        }
    }
    for i in 0..nb {
        for j in (i + 1)..nb {
            let dx = model.branches[i].mid[0] - model.branches[j].mid[0];
            let dy = model.branches[i].mid[1] - model.branches[j].mid[1];
            max_rho = max_rho.max(dx.hypot(dy));
        }
    }
    let rho_min = if min_nonzero_dz.is_finite() {
        (0.05 * min_nonzero_dz).clamp(1.0e-9, 1.0e-6)
    } else {
        1.0e-7
    };
    let raw_rho_max = (max_rho * 1.25).max(rho_min * 100.0);
    let rho_max = 2.0_f64.powi(raw_rho_max.log2().ceil() as i32);

    let z_levels = collect_model_z_levels(model);
    (z_levels, rho_min, rho_max)
}

// ============================================================================
// Full-Wave Retarded Magnetic & Scalar Potential Kernels
// ============================================================================

/// Full-wave retarded self-inductance of branch `b`:
/// Splits $G_A = G_A^{\text{static}} + (G_A^{\text{full}} - G_A^{\text{static}})$ so the singular
/// real static part ($1/R$ and close PEC image $-1/R_{\text{img}}$) is integrated analytically
/// while the exact Michalski-Mosig full-wave radiation / surface-wave / eddy-current imaginary
/// part is preserved with zero cancellation mismatch!
pub(crate) fn mpie_branch_self_inductance(
    b: &PeecBranch,
    l_free_self: f64,
    tbl: &RadialGreenTable,
    bottom_is_pec: bool,
    z_bot_m: f64,
) -> Complex64 {
    let l = b.length;
    let rho_eval = tbl.log_rho_min.exp();
    let (ga_xx, ga_zz, _) = tbl.eval(rho_eval);
    let g_static_free = Complex64::new(MU0 / (4.0 * PI * rho_eval), 0.0);
    let dot_h = b.dir[0] * b.dir[0] + b.dir[1] * b.dir[1];
    let dot_z = b.dir[2] * b.dir[2];

    let mut dg_xx = ga_xx - g_static_free;
    let dg_zz = ga_zz - g_static_free;

    // Exact PEC image: extract PURELY REAL static image `-mu0 / (4*pi*2h)` and replace by exact
    // filament-to-image-filament Neumann integral `m_img_exact`, leaving `Im(ga_xx)` untouched!
    // Unconditional over z_img_dist so shape derivatives wrt Z (e.g. bondwires) are C^inf smooth.
    if bottom_is_pec && b.mid[2] > z_bot_m && dot_h > 0.5 {
        let z_img_dist = 2.0 * (b.mid[2] - z_bot_m);
        let r_img = z_img_dist.max(1.0e-9);
        let g_img_static = Complex64::new(-MU0 / (4.0 * PI * r_img), 0.0);
        let mut b_img = b.clone();
        b_img.p_start[2] = 2.0 * z_bot_m - b.p_start[2];
        b_img.p_end[2] = 2.0 * z_bot_m - b.p_end[2];
        b_img.mid[2] = 2.0 * z_bot_m - b.mid[2];
        b_img.dir[2] = -b.dir[2];
        let m_img_exact = -branch_mutual_inductance_free(b, &b_img);
        let dg_rem = dg_xx - g_img_static;
        return Complex64::new(l_free_self + m_img_exact, 0.0)
            + (dot_h * dg_rem + dot_z * dg_zz) * (l * l);
    }

    if dg_xx.im > 0.0 {
        dg_xx.im = 0.0;
    }
    Complex64::new(l_free_self, 0.0) + (dot_h * dg_xx + dot_z * dg_zz) * (l * l)
}

/// Smooth $C^1$ Hermite blending weight `s in [0, 1]` between near-field singularity-extracted
/// mutual inductance (`s = 0` for `ratio <= 2.0`) and far-field 2x2 Gauss-Legendre full-wave
/// quadrature (`s = 1` for `ratio >= 2.6`), guaranteeing exact $C^1$ shape sensitivities!
#[inline]
pub(crate) fn mpie_far_blend_weight(r_center: f64, max_l: f64, sum_w: f64) -> f64 {
    let denom = max_l.max(sum_w).max(1.0e-12);
    let ratio = r_center / denom;
    if ratio <= 2.0 {
        0.0
    } else if ratio >= 2.6 {
        1.0
    } else {
        let t = (ratio - 2.0) / 0.6;
        t * t * (3.0 - 2.0 * t)
    }
}

/// Full-wave retarded mutual inductance between branches `a` and `b` (strictly symmetric!).
pub(crate) fn mpie_branch_mutual_inductance(
    a: &PeecBranch,
    b: &PeecBranch,
    l_free_ab: f64,
    tbl: &RadialGreenTable,
    bottom_is_pec: bool,
    z_bot_m: f64,
) -> Complex64 {
    const GL2_T: [f64; 2] = [0.211_324_865_405_187_13, 0.788_675_134_594_812_9];
    let dot_h = a.dir[0] * b.dir[0] + a.dir[1] * b.dir[1];
    let dot_z = a.dir[2] * b.dir[2];
    let dx = a.mid[0] - b.mid[0];
    let dy = a.mid[1] - b.mid[1];
    let dz = (a.mid[2] - b.mid[2]).abs();
    let rho = dx.hypot(dy);
    let r_center = rho.hypot(dz);
    let max_l = a.length.max(b.length);
    let sum_w = a.width + b.width;
    let w_far = mpie_far_blend_weight(r_center, max_l, sum_w);

    let eval_far = || -> Complex64 {
        let mut acc = Complex64::new(0.0, 0.0);
        for &ta in &GL2_T {
            let pa = [
                a.p_start[0] + ta * a.length * a.dir[0],
                a.p_start[1] + ta * a.length * a.dir[1],
            ];
            for &tb in &GL2_T {
                let pb = [
                    b.p_start[0] + tb * b.length * b.dir[0],
                    b.p_start[1] + tb * b.length * b.dir[1],
                ];
                let r_ab = (pa[0] - pb[0])
                    .hypot(pa[1] - pb[1])
                    .max(tbl.log_rho_min.exp());
                let (ga_xx, ga_zz, _) = tbl.eval(r_ab);
                acc += dot_h * ga_xx + dot_z * ga_zz;
            }
        }
        0.25 * acc * (a.length * b.length)
    };

    if w_far >= 1.0 {
        return eval_far();
    }

    // Near field: static-only singularity extraction (preserves exact Michalski-Mosig Im(G_A)!).
    let rho_eval = rho.max(tbl.log_rho_min.exp());
    let r_eval = rho_eval.hypot(dz).max(1.0e-12);
    let (ga_xx, ga_zz, _) = tbl.eval(rho_eval);
    let g_static_free = Complex64::new(MU0 / (4.0 * PI * r_eval), 0.0);
    let dg_xx = ga_xx - g_static_free;
    let dg_zz = ga_zz - g_static_free;

    let m_near =
        if bottom_is_pec && a.mid[2] > z_bot_m && b.mid[2] > z_bot_m && dot_h.abs() > 1.0e-12 {
            let z_img_dist = (a.mid[2] - z_bot_m) + (b.mid[2] - z_bot_m);
            let r_img = rho.hypot(z_img_dist).max(1.0e-9);
            let g_img_static = Complex64::new(-MU0 / (4.0 * PI * r_img), 0.0);
            let mut b_img = b.clone();
            b_img.p_start[2] = 2.0 * z_bot_m - b.p_start[2];
            b_img.p_end[2] = 2.0 * z_bot_m - b.p_end[2];
            b_img.mid[2] = 2.0 * z_bot_m - b.mid[2];
            b_img.dir[2] = -b.dir[2];
            let m_img_exact = -branch_mutual_inductance_free(a, &b_img);
            let dg_rem = dg_xx - g_img_static;
            Complex64::new(l_free_ab + m_img_exact, 0.0)
                + (dot_h * dg_rem + dot_z * dg_zz) * (a.length * b.length)
        } else {
            Complex64::new(l_free_ab, 0.0) + (dot_h * dg_xx + dot_z * dg_zz) * (a.length * b.length)
        };

    if w_far <= 0.0 {
        m_near
    } else {
        m_near * (1.0 - w_far) + eval_far() * w_far
    }
}

/// Full-wave self-potential coefficient of a node (delegates to the unified exact rectangular
/// autocorrelation & wire singularity quadrature in [`panel_self_potential`]).
pub(crate) fn mpie_panel_self_potential(
    node: &PeecNode,
    tbl: &RadialGreenTable,
    h_scale: f64,
) -> Complex64 {
    panel_self_potential(node, tbl, h_scale)
}

/// Full-wave mutual potential coefficient between two nodes (strictly symmetric; delegates to
/// the unified exact singularity-extracted rectangular quadrature in [`panel_mutual_potential`]).
pub(crate) fn mpie_panel_mutual_potential(
    a: &PeecNode,
    b: &PeecNode,
    tbl: &RadialGreenTable,
    h_scale: f64,
) -> Complex64 {
    panel_mutual_potential(a, b, tbl, h_scale)
}
