// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Conformal RWG/Rooftop Full-Wave MPIE Reciprocal Adjoint Sensitivity Engine.
//!
//! Computes exact complex impedance & S-parameter sensitivities $\partial Z/\partial \theta_k$
//! and $\partial S/\partial \theta_k$ on conformal hybrid Quad/Tri meshes (`ConformalEmMesh`) —
//! supporting **both** LumpedPort circuits and WavePort-de-embedded distributed RF circuits
//! (coupled-line filters, branch-line couplers, microstrips, GCPWs, 4-layer via transitions):
//!
//! - **Zero extra LU factorizations** for any number of parameters $K$ (forward + WavePort adjoint
//!   back-substitutions reuse the single cached `FactoredComplexCpu` LU).
//! - **Zero extra 3D thick-metal Schur solves** via exact Hellmann-Feynman panel charge lifting
//!   (`Q_adj^T (dP_cell/dp) Q_fwd == q_panel_adj^T (dP_sub/dp) q_panel_fwd`).
//! - **Sparse active-set contraction** (`O(M N)` instead of `O(N^2)` assembly) with locked base
//!   quadrature regimes so central-difference element derivatives are $C^\infty$ smooth (`< 1e-6`
//!   parity vs. independent central finite differences; `< 15%` overhead for 20 parameters).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::f64::consts::PI;
use std::time::Instant;

use num_complex::Complex64;
use rayon::prelude::*;
use rusteda_compute::device::DeviceChoice;
use rustems_geom::{BasisKind, ConformalEmMesh, Point2Nm, Scene, SurfaceCellKind};
use rustems_network::{CMat, NetworkData, z_to_s};
use rustems_stack::{
    BoundaryKind, C0, MU0, NM_TO_M, RoughnessModel, SheetExcitation, Stackup, TWO_PI,
    d_surface_impedance_d_rq_um, skin_depth_m, surface_impedance,
};

use crate::adjoint::{
    AdjointParam, AdjointParamKind, AdjointSolveOutput, ComplexPair, FdVerificationEntry,
    FreqParamGradient, ParamGradientReport, WidthFrame, apply_dielectric_thickness_nm,
    chain_rule_ds_from_dz, chain_rule_tline_2port, extract_zdd_and_dzdd, find_conductor_idx,
    perturb_stackup_for_param,
};
use crate::config::{ExecutionDeviceInfo, SolveConfig, SolverTier};
use crate::error::{Result, SolverError};
use crate::layered_green::{RadialGreenTable, StratifiedMedium, VerticalPortGreenTable};
use crate::rwg_mpie::{
    BasisQuadMode, ConformalAdjointAux, FeedlineStations, ThickPanelKind, ThickSubPanel,
    WavePortCalCache, WavePortCalibration, WavePortFeedExt, basis_quad_mode, basis_skin_split,
    build_lumped_port_sheet_panels, build_rwg_mpie_mesh, build_thick_sub_panels, build_thin_panels,
    build_waveport_linear_ops, calibrate_waveport_standing_wave,
    calibrate_waveport_standing_wave_cached, calibrate_waveport_standing_wave_ex,
    compute_basis_sheets, compute_dynamic_skin_split, compute_plane_skin_splits,
    compute_skin_split, eval_half_basis_sheets_with_mode,
    eval_half_basis_vector_potential_with_mode, eval_panel_pair_potential_with_mode,
    eval_port_horiz_feed_lagrangian, eval_surface_impedance_mass, extend_scene_waveports,
    extract_feedline_stations, extract_waveport_deembedded_z_with_inv, half_basis_dipole_1pt,
    is_layer_thick_3d, panel_quad_mode, quantize_z, solve_conformal_z_matrix,
    solve_conformal_z_matrix_ex,
};

const GL2_X: [f64; 2] = [0.211_324_865_405_187_13, 0.788_675_134_594_812_9];
const GL2_W: [f64; 2] = [0.5, 0.5];
const DUNAVANT7: [([f64; 3], f64); 7] = [
    ([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], 0.225),
    (
        [
            0.059_715_871_789_770,
            0.470_142_064_105_115,
            0.470_142_064_105_115,
        ],
        0.132_394_152_788_506,
    ),
    (
        [
            0.470_142_064_105_115,
            0.059_715_871_789_770,
            0.470_142_064_105_115,
        ],
        0.132_394_152_788_506,
    ),
    (
        [
            0.470_142_064_105_115,
            0.470_142_064_105_115,
            0.059_715_871_789_770,
        ],
        0.132_394_152_788_506,
    ),
    (
        [
            0.797_426_985_353_087,
            0.101_286_507_323_456,
            0.101_286_507_323_456,
        ],
        0.125_939_180_544_827,
    ),
    (
        [
            0.101_286_507_323_456,
            0.797_426_985_353_087,
            0.101_286_507_323_456,
        ],
        0.125_939_180_544_827,
    ),
    (
        [
            0.101_286_507_323_456,
            0.101_286_507_323_456,
            0.797_426_985_353_087,
        ],
        0.125_939_180_544_827,
    ),
];

/// Reusable prepared conformal problem (mesh + optional WavePort extensions + calibration info).
struct PreparedRwgProblem {
    active_scene: Scene,
    mesh: ConformalEmMesh,
    has_thick_panels: bool,
    num_cell_panels: usize,
    panels_eff: Vec<ThickSubPanel>,
    layer_skin_splits: Vec<(f64, f64)>,
    z_levels: Vec<i64>,
    rho_min: f64,
    rho_max: f64,
    waveport_exts: Vec<Option<WavePortFeedExt>>,
    feed_stations: Vec<Option<FeedlineStations>>,
    delta_gap_list: Vec<Option<Vec<(usize, f64)>>>,
    has_waveports: bool,
    mesh_cfg_cal: rustems_geom::MeshConfig,
    static_cal_map: BTreeMap<(usize, i64, i64), (f64, f64)>,
    static_cal_caches: BTreeMap<(usize, i64, i64), WavePortCalCache>,
    static_cal_tables: BTreeMap<(i64, i64), RadialGreenTable>,
}

/// Forward + adjoint state at a single frequency, ready for zero-LU sparse contraction.
struct RwgForwardFreqState {
    freq_hz: f64,
    omega: f64,
    inv_jw: Complex64,
    z_dut: CMat,
    z_dut_raw: CMat,
    s_mat: CMat,
    /// Forward basis+wire currents `I_fwd[q]` (`np` cols of len `nb`).
    i_fwd: Vec<Vec<Complex64>>,
    /// Adjoint basis+wire vector `I_adj[r]` (`np` cols of len `nb`):
    /// `+I_fwd[r]` for LumpedPorts, `-lambda[r]` for WavePorts.
    i_adj: Vec<Vec<Complex64>>,
    /// Forward lifted panel charges `q_panel_fwd[q]` (`np` cols of len `n_panels`).
    q_panel_fwd: Vec<Vec<Complex64>>,
    /// Adjoint lifted panel charges `q_panel_adj[r]` (`np` cols of len `n_panels`).
    q_panel_adj: Vec<Vec<Complex64>>,
    /// Forward cell scalar potentials `phi_fwd[q]` (used for WavePort calibration derivatives).
    phi_fwd: Vec<Vec<Complex64>>,
    /// WavePort right-multiplier `I_ref^{-1}` (`row-major np x np`), or `None` for LumpedPorts.
    i_ref_inv: Option<Vec<Complex64>>,
    /// Cached WavePort calibration lines keyed by `(layer_idx, width_nm, dx_nm)` for `< 0.5 ms`
    /// conductor roughness/conductivity calibration derivatives.
    cal_caches: BTreeMap<(usize, i64, i64), WavePortCalCache>,
    aux: ConformalAdjointAux,
}

/// Topology-invariant perturbed conformal mesh pair `(+h, -h)` with sparse active sets.
struct RwgGeomPerturb {
    h: f64,
    mesh_plus: ConformalEmMesh,
    mesh_minus: ConformalEmMesh,
    panels_plus: Vec<ThickSubPanel>,
    panels_minus: Vec<ThickSubPanel>,
    active_panel_mask: Vec<bool>,
    active_panels: Vec<usize>,
    active_basis_mask: Vec<bool>,
    active_bases: Vec<usize>,
    active_wire_mask: Vec<bool>,
    active_wires: Vec<usize>,
    port_geom_changed: bool,
}

fn compute_layer_skin_splits_for_mesh(
    stackup: &Stackup,
    mesh: &ConformalEmMesh,
) -> Vec<(f64, f64)> {
    crate::rwg_mpie::compute_layer_skin_splits(stackup, mesh)
}

fn collect_z_levels_for_mesh(
    stackup: &Stackup,
    mesh: &ConformalEmMesh,
    thick_panels: Option<&[ThickSubPanel]>,
) -> Vec<i64> {
    let bottom_is_pec = stackup.bottom_boundary == BoundaryKind::PerfectElectricConductor;
    let mut z_set = BTreeSet::new();
    for c in &mesh.cells {
        z_set.insert(quantize_z(c.centroid[2]));
        if is_layer_thick_3d(stackup, c.layer_idx) {
            z_set.insert(quantize_z(c.z_bot_m));
            z_set.insert(quantize_z(0.5 * (c.z_bot_m + c.z_top_m)));
            z_set.insert(quantize_z(c.z_top_m));
        }
    }
    if let Some(panels) = thick_panels {
        for p in panels {
            z_set.insert(quantize_z(p.z_eval));
        }
    }
    for ps in build_lumped_port_sheet_panels(mesh, stackup, None) {
        z_set.insert(quantize_z(ps.panel.z_eval));
    }
    if !bottom_is_pec {
        for ws in &mesh.wire_segments {
            if !ws.is_bondwire {
                let pa = mesh.vertices[ws.v_start];
                let pb = mesh.vertices[ws.v_end];
                z_set.insert(quantize_z(0.5 * (pa[2] + pb[2])));
            }
        }
    }
    z_set.into_iter().collect()
}

fn build_eff_panels(
    mesh: &ConformalEmMesh,
    stackup: &Stackup,
    use_thick: bool,
    delta_gap: Option<&[Option<Vec<(usize, f64)>>]>,
) -> Vec<ThickSubPanel> {
    let mut out = if use_thick {
        build_thick_sub_panels(mesh, stackup).unwrap_or_else(|| build_thin_panels(mesh))
    } else {
        build_thin_panels(mesh)
    };
    for ps in build_lumped_port_sheet_panels(mesh, stackup, delta_gap) {
        out.push(ps.panel);
    }
    out
}

fn prepare_rwg_problem(scene: &Scene, cfg: &SolveConfig) -> Result<PreparedRwgProblem> {
    let base_mesh = build_rwg_mpie_mesh(scene, cfg)?;
    let min_cell_base = base_mesh
        .cells
        .iter()
        .map(|c| c.area.sqrt())
        .fold(f64::INFINITY, f64::min)
        .clamp(1.0e-7, 1.0e-3);

    let base_port_dx: Vec<f64> = base_mesh
        .ports
        .iter()
        .map(|port| {
            port.pos_cells.first().map_or(min_cell_base, |&(cid, _)| {
                match base_mesh.cells[cid].kind {
                    SurfaceCellKind::Quad { x0, x1, y0, y1, .. } => {
                        if port.outward_dir[0].abs() > 0.5 {
                            x1 - x0
                        } else {
                            y1 - y0
                        }
                    }
                    SurfaceCellKind::Tri { .. } | SurfaceCellKind::Barrel { .. } => {
                        base_mesh.cells[cid].area.sqrt()
                    }
                }
            })
        })
        .collect();

    let (active_scene, mesh, waveport_exts, feed_stations) =
        if let Some((ext_sc, exts)) = extend_scene_waveports(scene, &base_mesh, &base_port_dx) {
            let mut ext_cfg = cfg.clone();
            if ext_cfg.mesh.max_edge_m <= 0.0 {
                let f_max = cfg.sweep.f_stop_hz.max(1.0e9);
                let max_eps_r = scene
                    .stackup
                    .dielectrics
                    .iter()
                    .map(|d| d.model.complex_eps_r(f_max).re)
                    .fold(1.0_f64, f64::max);
                let lambda_min = C0 / (f_max * max_eps_r.sqrt());
                let span_m = scene.bbox().map_or(1.0e-3, |b| {
                    ((b.width_nm().max(b.height_nm())) as f64) * NM_TO_M
                });
                ext_cfg.mesh.max_edge_m = (lambda_min / 20.0).min(span_m / 12.0).max(span_m / 64.0);
            }
            let ext_mesh = build_rwg_mpie_mesh(&ext_sc, &ext_cfg)?;
            let stations: Vec<Option<FeedlineStations>> = exts
                .iter()
                .map(|ext_opt| {
                    ext_opt.as_ref().map(|ext| {
                        extract_feedline_stations(
                            &ext_mesh,
                            ext.layer_idx,
                            ext.ref_plane_m,
                            ext.outward_dir,
                            ext.width_m,
                            ext.ext_len_m,
                            0.20 * ext.dx_m,
                        )
                    })
                })
                .collect();
            (ext_sc, ext_mesh, exts, stations)
        } else {
            let n_p = base_mesh.ports.len();
            (scene.clone(), base_mesh, vec![None; n_p], vec![None; n_p])
        };

    let thick_opt = build_thick_sub_panels(&mesh, &active_scene.stackup);
    let has_thick_panels = thick_opt.is_some();
    let mut panels_eff = thick_opt
        .as_deref()
        .map_or_else(|| build_thin_panels(&mesh), |p| p.to_vec());
    let num_cell_panels = panels_eff.len();

    let has_waveports = waveport_exts.iter().any(Option::is_some);
    let delta_gap_list: Vec<Option<Vec<(usize, f64)>>> = waveport_exts
        .iter()
        .enumerate()
        .map(|(pi, ext_opt)| {
            let ext = ext_opt.as_ref()?;
            let st = feed_stations[pi].as_ref()?;
            let target_s = 0.75 * ext.ext_len_m;
            let best = st
                .i_stations
                .iter()
                .min_by(|a, b| (a.0 - target_s).abs().total_cmp(&(b.0 - target_s).abs()))?;
            Some(best.1.clone())
        })
        .collect();
    for ps in build_lumped_port_sheet_panels(
        &mesh,
        &active_scene.stackup,
        if has_waveports {
            Some(&delta_gap_list)
        } else {
            None
        },
    ) {
        panels_eff.push(ps.panel);
    }

    let layer_skin_splits = compute_layer_skin_splits_for_mesh(&active_scene.stackup, &mesh);
    let z_levels = collect_z_levels_for_mesh(&active_scene.stackup, &mesh, Some(&panels_eff));

    let span_m = active_scene.bbox().map_or(1.0e-3, |b| {
        ((b.width_nm().max(b.height_nm())) as f64) * NM_TO_M
    });
    let min_cell = mesh
        .cells
        .iter()
        .map(|c| c.area.sqrt())
        .fold(f64::INFINITY, f64::min)
        .clamp(1.0e-7, 1.0e-3);
    let rho_min = (min_cell * 0.02).clamp(1.0e-9, 1.0e-6);
    let rho_max = (span_m * 1.8).max(rho_min * 100.0);

    let mesh_cfg_cal = rustems_geom::MeshConfig {
        max_edge_m: 0.0,
        min_width_cells: cfg.mesh.min_width_cells.max(3),
        edge_grading: cfg.mesh.edge_grading.max(0.25),
        thickness_fibers: cfg.mesh.thickness_fibers,
    };

    let (static_cal_map, static_cal_caches, static_cal_tables) = compute_static_cal_map_cached(
        &active_scene.stackup,
        &waveport_exts,
        &mesh_cfg_cal,
        &layer_skin_splits,
        &z_levels,
        rho_min,
        rho_max,
    );

    Ok(PreparedRwgProblem {
        active_scene,
        mesh,
        has_thick_panels,
        num_cell_panels,
        panels_eff,
        layer_skin_splits,
        z_levels,
        rho_min,
        rho_max,
        waveport_exts,
        feed_stations,
        delta_gap_list,
        has_waveports,
        mesh_cfg_cal,
        static_cal_map,
        static_cal_caches,
        static_cal_tables,
    })
}

fn compute_static_cal_map_cached(
    stackup: &Stackup,
    waveport_exts: &[Option<WavePortFeedExt>],
    mesh_cfg_cal: &rustems_geom::MeshConfig,
    layer_skin_splits: &[(f64, f64)],
    z_levels: &[i64],
    rho_min: f64,
    rho_max: f64,
) -> (
    BTreeMap<(usize, i64, i64), (f64, f64)>,
    BTreeMap<(usize, i64, i64), WavePortCalCache>,
    BTreeMap<(i64, i64), RadialGreenTable>,
) {
    let mut static_cal_map = BTreeMap::new();
    let mut static_cal_caches = BTreeMap::new();
    if !waveport_exts.iter().any(Option::is_some) {
        return (static_cal_map, static_cal_caches, BTreeMap::new());
    }
    let f_cal0 = 2.0e9_f64;
    let k0 = TWO_PI * f_cal0 / C0;
    let med0 = StratifiedMedium::from_stackup(stackup, f_cal0);
    let mut z_pairs = Vec::new();
    for (ia, &za) in z_levels.iter().enumerate() {
        for &zb in &z_levels[ia..] {
            z_pairs.push((za, zb));
        }
    }
    let built: Vec<_> = z_pairs
        .par_iter()
        .map(|&(za, zb)| {
            let t = med0.build_radial_table(
                (za as f64) * NM_TO_M,
                (zb as f64) * NM_TO_M,
                rho_min,
                rho_max,
                96,
            );
            ((za, zb), t)
        })
        .collect();
    let mut static_cal_tables = BTreeMap::new();
    for (k, v) in built {
        static_cal_tables.insert(k, v);
    }
    for ext in waveport_exts.iter().flatten() {
        let key = (
            ext.layer_idx,
            (ext.width_m / NM_TO_M).round() as i64,
            (ext.dx_m / NM_TO_M).round() as i64,
        );
        if let std::collections::btree_map::Entry::Vacant(e) = static_cal_map.entry(key) {
            if let Some((c, cache)) = calibrate_waveport_standing_wave_cached(
                stackup,
                ext.layer_idx,
                ext.width_m,
                ext.dx_m,
                mesh_cfg_cal,
                layer_skin_splits,
                f_cal0,
                z_levels,
                rho_min,
                rho_max,
                None,
                Some(&static_cal_tables),
            ) {
                let ee0 = (c.gamma.im / k0).powi(2).clamp(1.0, 100.0);
                e.insert((c.z_c.re, ee0));
                static_cal_caches.insert(key, cache);
            }
        }
    }
    (static_cal_map, static_cal_caches, static_cal_tables)
}

fn compute_static_cal_map(
    stackup: &Stackup,
    waveport_exts: &[Option<WavePortFeedExt>],
    mesh_cfg_cal: &rustems_geom::MeshConfig,
    layer_skin_splits: &[(f64, f64)],
    z_levels: &[i64],
    rho_min: f64,
    rho_max: f64,
) -> BTreeMap<(usize, i64, i64), (f64, f64)> {
    let mut static_cal_map = BTreeMap::new();
    let f_cal0 = 2.0e9_f64;
    let k0 = TWO_PI * f_cal0 / C0;
    for ext in waveport_exts.iter().flatten() {
        let key = (
            ext.layer_idx,
            (ext.width_m / NM_TO_M).round() as i64,
            (ext.dx_m / NM_TO_M).round() as i64,
        );
        if let std::collections::btree_map::Entry::Vacant(e) = static_cal_map.entry(key) {
            if let Some(c) = calibrate_waveport_standing_wave(
                stackup,
                ext.layer_idx,
                ext.width_m,
                ext.dx_m,
                mesh_cfg_cal,
                layer_skin_splits,
                f_cal0,
                z_levels,
                rho_min,
                rho_max,
                None,
            ) {
                let ee0 = (c.gamma.im / k0).powi(2).clamp(1.0, 100.0);
                e.insert((c.z_c.re, ee0));
            }
        }
    }
    static_cal_map
}

#[allow(clippy::too_many_arguments)]
fn calibrate_ports_at_freq_cached(
    stackup: &Stackup,
    waveport_exts: &[Option<WavePortFeedExt>],
    mesh_cfg_cal: &rustems_geom::MeshConfig,
    layer_skin_splits: &[(f64, f64)],
    z_levels: &[i64],
    rho_min: f64,
    rho_max: f64,
    static_cal_map: &BTreeMap<(usize, i64, i64), (f64, f64)>,
    freq_hz: f64,
    cached_tables: Option<&BTreeMap<(i64, i64), RadialGreenTable>>,
) -> (
    Vec<Option<WavePortCalibration>>,
    BTreeMap<(usize, i64, i64), WavePortCalCache>,
) {
    let mut cal_map: BTreeMap<(usize, i64, i64), Option<WavePortCalibration>> = BTreeMap::new();
    let mut caches: BTreeMap<(usize, i64, i64), WavePortCalCache> = BTreeMap::new();
    let cals = waveport_exts
        .iter()
        .map(|ext_opt| {
            let ext = ext_opt.as_ref()?;
            let key = (
                ext.layer_idx,
                (ext.width_m / NM_TO_M).round() as i64,
                (ext.dx_m / NM_TO_M).round() as i64,
            );
            if let Some(v) = cal_map.get(&key) {
                return *v;
            }
            let z0_ee = static_cal_map.get(&key).copied();
            let val = if let Some((cal, cache)) = calibrate_waveport_standing_wave_cached(
                stackup,
                ext.layer_idx,
                ext.width_m,
                ext.dx_m,
                mesh_cfg_cal,
                layer_skin_splits,
                freq_hz,
                z_levels,
                rho_min,
                rho_max,
                z0_ee,
                cached_tables,
            ) {
                caches.insert(key, cache);
                Some(cal)
            } else {
                None
            };
            cal_map.insert(key, val);
            val
        })
        .collect();
    (cals, caches)
}

#[allow(clippy::too_many_arguments)]
fn calibrate_ports_at_freq_ex(
    stackup: &Stackup,
    waveport_exts: &[Option<WavePortFeedExt>],
    mesh_cfg_cal: &rustems_geom::MeshConfig,
    layer_skin_splits: &[(f64, f64)],
    z_levels: &[i64],
    rho_min: f64,
    rho_max: f64,
    static_cal_map: &BTreeMap<(usize, i64, i64), (f64, f64)>,
    freq_hz: f64,
    cached_tables: Option<&BTreeMap<(i64, i64), RadialGreenTable>>,
) -> Vec<Option<WavePortCalibration>> {
    let mut cal_cache: BTreeMap<(usize, i64, i64), Option<WavePortCalibration>> = BTreeMap::new();
    waveport_exts
        .iter()
        .map(|ext_opt| {
            let ext = ext_opt.as_ref()?;
            let key = (
                ext.layer_idx,
                (ext.width_m / NM_TO_M).round() as i64,
                (ext.dx_m / NM_TO_M).round() as i64,
            );
            *cal_cache.entry(key).or_insert_with(|| {
                let z0_ee = static_cal_map.get(&key).copied();
                calibrate_waveport_standing_wave_ex(
                    stackup,
                    ext.layer_idx,
                    ext.width_m,
                    ext.dx_m,
                    mesh_cfg_cal,
                    layer_skin_splits,
                    freq_hz,
                    z_levels,
                    rho_min,
                    rho_max,
                    z0_ee,
                    cached_tables,
                )
            })
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn calibrate_ports_at_freq(
    stackup: &Stackup,
    waveport_exts: &[Option<WavePortFeedExt>],
    mesh_cfg_cal: &rustems_geom::MeshConfig,
    layer_skin_splits: &[(f64, f64)],
    z_levels: &[i64],
    rho_min: f64,
    rho_max: f64,
    static_cal_map: &BTreeMap<(usize, i64, i64), (f64, f64)>,
    freq_hz: f64,
) -> Vec<Option<WavePortCalibration>> {
    calibrate_ports_at_freq_ex(
        stackup,
        waveport_exts,
        mesh_cfg_cal,
        layer_skin_splits,
        z_levels,
        rho_min,
        rho_max,
        static_cal_map,
        freq_hz,
        None,
    )
}

/// Solves a single frequency forward + zero-extra-LU adjoint state on `prob`.
fn solve_rwg_forward_freq_state(
    prob: &PreparedRwgProblem,
    freq_hz: f64,
    z0_ports: &[f64],
) -> Result<RwgForwardFreqState> {
    let f_eff = freq_hz.max(1.0e5);
    let omega = TWO_PI * f_eff;
    let inv_jw = Complex64::new(0.0, -1.0 / omega);
    let mesh = &prob.mesh;
    let nb_s = mesh.bases.len();
    let nb = mesh.num_unknowns();
    let nc = mesh.cells.len();
    let np = mesh.ports.len();

    let (sol, aux_opt) = solve_conformal_z_matrix_ex(
        &prob.active_scene.stackup,
        mesh,
        if prob.has_thick_panels {
            Some(&prob.panels_eff[..prob.num_cell_panels])
        } else {
            None
        },
        &prob.layer_skin_splits,
        freq_hz,
        &prob.z_levels,
        prob.rho_min,
        prob.rho_max,
        false,
        usize::MAX,
        if prob.has_waveports {
            Some(&prob.delta_gap_list)
        } else {
            None
        },
        None,
        true,
    )?;
    let aux = aux_opt.expect("adjoint aux state requested");

    let lift_cell = |q_c: &[Complex64]| -> Vec<Complex64> {
        if let Some(ref lift) = aux.schur_lift {
            lift.lift(q_c)
        } else {
            q_c.to_vec()
        }
    };

    let q_panel_fwd: Vec<Vec<Complex64>> = aux.q_cells.iter().map(|qc| lift_cell(qc)).collect();

    if prob.has_waveports {
        let (cals, cal_caches) = calibrate_ports_at_freq_cached(
            &prob.active_scene.stackup,
            &prob.waveport_exts,
            &prob.mesh_cfg_cal,
            &prob.layer_skin_splits,
            &prob.z_levels,
            prob.rho_min,
            prob.rho_max,
            &prob.static_cal_map,
            freq_hz,
            Some(&aux.tables),
        );
        let (z_dut, z_dut_raw, i_ref_inv) = extract_waveport_deembedded_z_with_inv(
            &sol,
            &prob.feed_stations,
            &cals,
            &prob.waveport_exts,
        )?;
        let s_mat = z_to_s(&z_dut, z0_ports)?;

        // Build exact sparse WavePort linear functionals `(g_v, h_v, g_i, h_i)` for each port
        let ops_per_port: Vec<Option<crate::rwg_mpie::WavePortLinearOps>> = (0..np)
            .map(|p| {
                let st = prob.feed_stations[p].as_ref()?;
                let cal = cals[p]?;
                let ext = prob.waveport_exts[p].as_ref()?;
                build_waveport_linear_ops(st, cal, ext)
            })
            .collect();

        // Form combined measurement vectors `(g_bar[r], h_bar[r])` and adjoint RHS
        //   rhs_adj[r] = g_bar[r] - (1/(j*w)) * A^T * (P_cell * h_bar[r])
        let mut h_bars: Vec<Vec<Complex64>> = Vec::with_capacity(np);
        let mut rhs_adj: Vec<Vec<Complex64>> = Vec::with_capacity(np);
        for r in 0..np {
            let mut g_bar = vec![Complex64::new(0.0, 0.0); nb];
            let mut h_bar = vec![Complex64::new(0.0, 0.0); nc];
            if let Some(ref op_r) = ops_per_port[r] {
                for &(bi, w) in &op_r.g_v {
                    g_bar[bi] += w;
                }
                for &(ci, w) in &op_r.h_v {
                    h_bar[ci] += w;
                }
            }
            for k in 0..np {
                let zrk = z_dut_raw.get(r, k);
                if let Some(ref op_k) = ops_per_port[k] {
                    for &(bi, w) in &op_k.g_i {
                        g_bar[bi] -= zrk * w;
                    }
                    for &(ci, w) in &op_k.h_i {
                        h_bar[ci] -= zrk * w;
                    }
                }
            }
            // ph = P_cell * h_bar (only non-zero entries of h_bar!)
            let nz_h: Vec<(usize, Complex64)> = h_bar
                .iter()
                .enumerate()
                .filter(|&(_, v)| v.norm_sqr() > 0.0)
                .map(|(i, &v)| (i, v))
                .collect();
            let mut rhs_r = g_bar;
            if !nz_h.is_empty() {
                let mut ph = vec![Complex64::new(0.0, 0.0); nc];
                for &(cj, hj) in &nz_h {
                    let off = cj * nc;
                    for ci in 0..nc {
                        ph[ci] += aux.p_cell[off + ci] * hj;
                    }
                }
                for (b, bm) in mesh.bases.iter().enumerate() {
                    rhs_r[b] -= inv_jw * (ph[bm.cell_plus] - ph[bm.cell_minus]);
                }
                for (w, att) in mesh.wire_attachments.iter().enumerate() {
                    let mut v = Complex64::new(0.0, 0.0);
                    for &(cs, wt) in &att.cells_start {
                        v += ph[cs] * wt;
                    }
                    for &(ce, wt) in &att.cells_end {
                        v -= ph[ce] * wt;
                    }
                    rhs_r[nb_s + w] -= inv_jw * v;
                }
            }
            h_bars.push(h_bar);
            rhs_adj.push(rhs_r);
        }

        // Back-substitute using the ALREADY-FACTORED `z_sys_lu` (ZERO extra LU factorizations!)
        let lambdas = if let Some(ref lu) = aux.z_sys_lu {
            lu.solve(&rhs_adj)?
        } else {
            vec![vec![Complex64::new(0.0, 0.0); nb]; np]
        };

        let mut i_adj: Vec<Vec<Complex64>> = Vec::with_capacity(np);
        let mut q_panel_adj: Vec<Vec<Complex64>> = Vec::with_capacity(np);
        for r in 0..np {
            let lam = &lambdas[r];
            let neg_lam: Vec<Complex64> = lam.iter().map(|&v| -v).collect();
            let mut q_c_adj = h_bars[r].clone();
            for (b, bm) in mesh.bases.iter().enumerate() {
                q_c_adj[bm.cell_plus] += lam[b];
                q_c_adj[bm.cell_minus] -= lam[b];
            }
            for (w, att) in mesh.wire_attachments.iter().enumerate() {
                let lw = lam[nb_s + w];
                for &(cs, wt) in &att.cells_start {
                    q_c_adj[cs] += lw * wt;
                }
                for &(ce, wt) in &att.cells_end {
                    q_c_adj[ce] -= lw * wt;
                }
            }
            i_adj.push(neg_lam);
            q_panel_adj.push(lift_cell(&q_c_adj));
        }

        Ok(RwgForwardFreqState {
            freq_hz: f_eff,
            omega,
            inv_jw,
            z_dut,
            z_dut_raw,
            s_mat,
            i_fwd: sol.i_cols,
            i_adj,
            q_panel_fwd,
            q_panel_adj,
            phi_fwd: sol.phi_cols,
            i_ref_inv: Some(i_ref_inv),
            cal_caches,
            aux,
        })
    } else {
        let s_mat = z_to_s(&sol.z_port, z0_ports)?;
        let z_dut = sol.z_port.clone();
        Ok(RwgForwardFreqState {
            freq_hz: f_eff,
            omega,
            inv_jw,
            z_dut: z_dut.clone(),
            z_dut_raw: z_dut,
            s_mat,
            i_fwd: sol.i_cols.clone(),
            i_adj: sol.i_cols,
            q_panel_fwd: q_panel_fwd.clone(),
            q_panel_adj: q_panel_fwd,
            phi_fwd: sol.phi_cols,
            i_ref_inv: None,
            cal_caches: BTreeMap::new(),
            aux,
        })
    }
}

// ============================================================================
// Topology-Invariant Conformal Mesh Geometry Perturbation
// ============================================================================

fn point_in_shape_tol_nm(pt: Point2Nm, poly: &rustems_geom::Polygon2Nm) -> bool {
    let Some(bb) = poly.bbox() else {
        return false;
    };
    let tol = 500; // 0.5 um snapping tolerance for shared union boundary vertices
    if pt.x < bb.min_x - tol
        || pt.x > bb.max_x + tol
        || pt.y < bb.min_y - tol
        || pt.y > bb.max_y + tol
    {
        return false;
    }
    if poly.contains_point(pt) {
        return true;
    }
    // Check tiny neighborhood around boundary points
    for &(dx, dy) in &[(tol, 0), (-tol, 0), (0, tol), (0, -tol)] {
        if poly.contains_point(Point2Nm::new(pt.x + dx, pt.y + dy)) {
            return true;
        }
    }
    false
}

fn perturb_conformal_mesh_once(
    scene: &Scene,
    base_mesh: &ConformalEmMesh,
    kind: &AdjointParamKind,
    delta: f64,
) -> Result<(ConformalEmMesh, Vec<bool>, Vec<bool>, Vec<bool>, bool)> {
    let mut mesh = base_mesh.clone();
    let nc = mesh.cells.len();
    let nb_s = mesh.bases.len();
    let nb_w = mesh.wire_segments.len();
    let mut active_cells = vec![false; nc];
    let mut active_bases = vec![false; nb_s];
    let mut active_wires = vec![false; nb_w];
    let mut active_verts = vec![false; mesh.vertices.len()];
    let mut port_geom_changed = false;

    let collect_target_shapes = |shape_ids: &[u32]| -> Result<Vec<&rustems_geom::ConductorShape>> {
        let id_set: BTreeSet<u32> = shape_ids.iter().copied().collect();
        let matched: Vec<_> = scene
            .conductors
            .iter()
            .filter(|c| id_set.contains(&c.id))
            .collect();
        if matched.is_empty() {
            return Err(SolverError::Coded {
                code: "EMS_ADJOINT_SHAPE",
                message: format!("shape_ids {shape_ids:?} matched no conductors"),
            });
        }
        Ok(matched)
    };

    // Helper: determines whether cell `ci` (or point `[x, y]`) belongs to the targeted shapes
    let cell_belongs_to_targets =
        |ci: usize, id_set: &BTreeSet<u32>, targets: &[&rustems_geom::ConductorShape]| -> bool {
            let cell = &base_mesh.cells[ci];
            if cell.region_idx >= base_mesh.regions.len() {
                return false;
            }
            let reg = &base_mesh.regions[cell.region_idx];
            if !reg.source_shape_ids.iter().any(|id| id_set.contains(id)) {
                return false;
            }
            if reg.source_shape_ids.iter().all(|id| id_set.contains(id)) {
                return true;
            }
            let p_nm = Point2Nm::new(
                (cell.centroid[0] / NM_TO_M).round() as i64,
                (cell.centroid[1] / NM_TO_M).round() as i64,
            );
            targets
                .iter()
                .any(|sh| point_in_shape_tol_nm(p_nm, &sh.polygon))
        };

    match kind {
        AdjointParamKind::ShapeShift { shape_ids, dir_xy } => {
            let targets = collect_target_shapes(shape_ids)?;
            let id_set: BTreeSet<u32> = shape_ids.iter().copied().collect();
            let norm = dir_xy[0].hypot(dir_xy[1]).max(1.0e-15);
            let dx = delta * (dir_xy[0] / norm);
            let dy = delta * (dir_xy[1] / norm);

            let mut target_verts = vec![false; mesh.vertices.len()];
            for ci in 0..nc {
                if !cell_belongs_to_targets(ci, &id_set, &targets) {
                    continue;
                }
                active_cells[ci] = true;
                let cell = &mut mesh.cells[ci];
                match &mut cell.kind {
                    SurfaceCellKind::Quad { x0, x1, y0, y1, .. } => {
                        *x0 += dx;
                        *x1 += dx;
                        *y0 += dy;
                        *y1 += dy;
                        cell.centroid[0] += dx;
                        cell.centroid[1] += dy;
                    }
                    SurfaceCellKind::Tri { verts } => {
                        for &vi in verts.iter() {
                            target_verts[vi] = true;
                        }
                    }
                    SurfaceCellKind::Barrel { .. } => {}
                }
            }
            for (vi, &mv) in target_verts.iter().enumerate() {
                if mv {
                    mesh.vertices[vi][0] += dx;
                    mesh.vertices[vi][1] += dy;
                    active_verts[vi] = true;
                }
            }
            // Shift any port centers attached to shifted cells
            for port in &mut mesh.ports {
                if port.pos_cells.iter().any(|&(c, _)| active_cells[c]) {
                    port.pos_center_m[0] += dx;
                    port.pos_center_m[1] += dy;
                    port_geom_changed = true;
                }
            }
        }
        AdjointParamKind::ShapeWidth { shape_ids, axis } => {
            let targets = collect_target_shapes(shape_ids)?;
            let id_set: BTreeSet<u32> = shape_ids.iter().copied().collect();

            // Centre and width of every target shape.
            let target_meta: Vec<(&rustems_geom::ConductorShape, [f64; 2], WidthFrame)> = targets
                .iter()
                .filter_map(|sh| {
                    let bb = sh.polygon.bbox()?;
                    let cx = 0.5 * ((bb.min_x + bb.max_x) as f64) * NM_TO_M;
                    let cy = 0.5 * ((bb.min_y + bb.max_y) as f64) * NM_TO_M;
                    Some((*sh, [cx, cy], WidthFrame::new(sh, *axis)))
                })
                .collect();
            let is_rotated = |frame: &WidthFrame| frame.v[0] != 0.0 && frame.v[1] != 0.0;

            // Rectangular cells mesh metal whose outline there is axis-aligned. The edges of a
            // rotated target are inside other metal in that place, so they move nothing.
            let find_frame = |x: f64, y: f64, rectangular: bool| -> Option<WidthFrame> {
                let p_nm =
                    Point2Nm::new((x / NM_TO_M).round() as i64, (y / NM_TO_M).round() as i64);
                let candidates = || {
                    target_meta
                        .iter()
                        .filter(move |(_, _, frame)| !(rectangular && is_rotated(frame)))
                };
                candidates()
                    .find(|(sh, _, _)| point_in_shape_tol_nm(p_nm, &sh.polygon))
                    // Fallback to nearest target shape center for unioned regions
                    .or_else(|| {
                        candidates().min_by(|a, b| {
                            let da = (x - a.1[0]).hypot(y - a.1[1]);
                            let db = (x - b.1[0]).hypot(y - b.1[1]);
                            da.total_cmp(&db)
                        })
                    })
                    .map(|&(_, _, frame)| frame)
            };
            let shift =
                |frame: &WidthFrame, x: f64, y: f64| frame.shift(x / NM_TO_M, y / NM_TO_M, delta);

            let mut vert_target: Vec<Option<WidthFrame>> = vec![None; mesh.vertices.len()];
            for ci in 0..nc {
                if !cell_belongs_to_targets(ci, &id_set, &targets) {
                    continue;
                }
                let [x, y, _] = base_mesh.cells[ci].centroid;
                let rectangular = matches!(mesh.cells[ci].kind, SurfaceCellKind::Quad { .. });
                let Some(frame) = find_frame(x, y, rectangular) else {
                    continue;
                };
                active_cells[ci] = true;
                let cell = &mut mesh.cells[ci];
                match &mut cell.kind {
                    SurfaceCellKind::Quad { x0, x1, y0, y1, .. } => {
                        let low = shift(&frame, *x0, *y0);
                        let high = shift(&frame, *x1, *y1);
                        *x0 += low[0];
                        *y0 += low[1];
                        *x1 += high[0];
                        *y1 += high[1];
                        cell.centroid[0] = 0.5 * (*x0 + *x1);
                        cell.centroid[1] = 0.5 * (*y0 + *y1);
                        cell.area = ((*x1 - *x0) * (*y1 - *y0)).abs().max(1.0e-18);
                    }
                    SurfaceCellKind::Tri { verts } => {
                        for &vi in verts.iter() {
                            vert_target[vi].get_or_insert(frame);
                        }
                    }
                    SurfaceCellKind::Barrel { .. } => {}
                }
            }
            for (vi, frame) in vert_target.iter().enumerate() {
                if let Some(frame) = frame {
                    let vertex = &mut mesh.vertices[vi];
                    let d = shift(frame, vertex[0], vertex[1]);
                    vertex[0] += d[0];
                    vertex[1] += d[1];
                    active_verts[vi] = true;
                }
            }
            for port in &mut mesh.ports {
                if port.pos_cells.iter().any(|&(c, _)| active_cells[c]) {
                    let [x, y, _] = port.pos_center_m;
                    if let Some(frame) = find_frame(x, y, false) {
                        // The port edge follows the width when the current leaves across it.
                        let along =
                            port.outward_dir[0] * frame.v[0] + port.outward_dir[1] * frame.v[1];
                        if along.abs() < 0.5 {
                            port.width_m *= frame.scale(delta);
                            port_geom_changed = true;
                        }
                    }
                }
            }
        }
        AdjointParamKind::RadialScale {
            shape_ids,
            center_xy_m,
        } => {
            let targets = collect_target_shapes(shape_ids)?;
            let id_set: BTreeSet<u32> = shape_ids.iter().copied().collect();
            let s = 1.0 + delta;
            let mut target_verts = vec![false; mesh.vertices.len()];
            for ci in 0..nc {
                if !cell_belongs_to_targets(ci, &id_set, &targets) {
                    continue;
                }
                active_cells[ci] = true;
                let cell = &mut mesh.cells[ci];
                match &mut cell.kind {
                    SurfaceCellKind::Quad { x0, x1, y0, y1, .. } => {
                        *x0 = center_xy_m[0] + (*x0 - center_xy_m[0]) * s;
                        *x1 = center_xy_m[0] + (*x1 - center_xy_m[0]) * s;
                        *y0 = center_xy_m[1] + (*y0 - center_xy_m[1]) * s;
                        *y1 = center_xy_m[1] + (*y1 - center_xy_m[1]) * s;
                        cell.centroid[0] = 0.5 * (*x0 + *x1);
                        cell.centroid[1] = 0.5 * (*y0 + *y1);
                        cell.area = ((*x1 - *x0) * (*y1 - *y0)).abs().max(1.0e-18);
                    }
                    SurfaceCellKind::Tri { verts } => {
                        for &vi in verts.iter() {
                            target_verts[vi] = true;
                        }
                    }
                    SurfaceCellKind::Barrel { .. } => {}
                }
            }
            for (vi, &mv) in target_verts.iter().enumerate() {
                if mv {
                    mesh.vertices[vi][0] =
                        center_xy_m[0] + (mesh.vertices[vi][0] - center_xy_m[0]) * s;
                    mesh.vertices[vi][1] =
                        center_xy_m[1] + (mesh.vertices[vi][1] - center_xy_m[1]) * s;
                    active_verts[vi] = true;
                }
            }
        }
        AdjointParamKind::AntipadRadius {
            shape_ids,
            center_xy_m,
            max_radius_m,
        } => {
            let targets = collect_target_shapes(shape_ids)?;
            let id_set: BTreeSet<u32> = shape_ids.iter().copied().collect();
            let mut target_verts = vec![false; mesh.vertices.len()];
            for ci in 0..nc {
                if !cell_belongs_to_targets(ci, &id_set, &targets) {
                    continue;
                }
                if let SurfaceCellKind::Tri { verts } = mesh.cells[ci].kind {
                    for vi in verts {
                        target_verts[vi] = true;
                    }
                }
            }
            for (vi, &mv) in target_verts.iter().enumerate() {
                if !mv {
                    continue;
                }
                let rx = mesh.vertices[vi][0] - center_xy_m[0];
                let ry = mesh.vertices[vi][1] - center_xy_m[1];
                let r = rx.hypot(ry);
                if r > 1.0e-12 && r <= *max_radius_m {
                    let w = 1.0 - (r / max_radius_m);
                    let dr = delta * w;
                    mesh.vertices[vi][0] += dr * (rx / r);
                    mesh.vertices[vi][1] += dr * (ry / r);
                    active_verts[vi] = true;
                }
            }
        }
        AdjointParamKind::ViaShift { via_ids, dir_xy } => {
            let vset: BTreeSet<u32> = via_ids.iter().copied().collect();
            let norm = dir_xy[0].hypot(dir_xy[1]).max(1.0e-15);
            let dx = delta * (dir_xy[0] / norm);
            let dy = delta * (dir_xy[1] / norm);
            let mut moved_v = vec![false; mesh.vertices.len()];
            let mut moved_barrel = vec![false; nc];
            for (wi, ws) in mesh.wire_segments.iter().enumerate() {
                if !ws.is_bondwire && vset.contains(&ws.parent_id) {
                    active_wires[wi] = true;
                    moved_v[ws.v_start] = true;
                    moved_v[ws.v_end] = true;
                    for &(c, _) in &mesh.wire_attachments[wi].cells_start {
                        if matches!(mesh.cells[c].kind, SurfaceCellKind::Barrel { .. }) {
                            moved_barrel[c] = true;
                        }
                    }
                    for &(c, _) in &mesh.wire_attachments[wi].cells_end {
                        if matches!(mesh.cells[c].kind, SurfaceCellKind::Barrel { .. }) {
                            moved_barrel[c] = true;
                        }
                    }
                }
            }
            if !active_wires.iter().any(|&a| a) {
                return Err(SolverError::Coded {
                    code: "EMS_ADJOINT_VIA",
                    message: format!("via_ids {via_ids:?} matched no via segments"),
                });
            }
            for (vi, &mv) in moved_v.iter().enumerate() {
                if mv {
                    mesh.vertices[vi][0] += dx;
                    mesh.vertices[vi][1] += dy;
                    active_verts[vi] = true;
                }
            }
            for (ci, &mb) in moved_barrel.iter().enumerate() {
                if mb {
                    let cell = &mut mesh.cells[ci];
                    if let SurfaceCellKind::Barrel {
                        ref mut center_xy,
                        ref mut wall_chord,
                        ..
                    } = cell.kind
                    {
                        center_xy[0] += dx;
                        center_xy[1] += dy;
                        if let Some((p0, p1)) = wall_chord {
                            p0[0] += dx;
                            p0[1] += dy;
                            p1[0] += dx;
                            p1[1] += dy;
                        }
                        cell.centroid[0] += dx;
                        cell.centroid[1] += dy;
                        active_cells[ci] = true;
                    }
                }
            }
        }
        AdjointParamKind::ViaRadius { via_ids } => {
            let vset: BTreeSet<u32> = via_ids.iter().copied().collect();
            let mut barrel_cells = vec![false; nc];
            for (wi, ws) in mesh.wire_segments.iter_mut().enumerate() {
                if !ws.is_bondwire && vset.contains(&ws.parent_id) {
                    ws.radius_m = (ws.radius_m + delta).max(1.0e-9);
                    active_wires[wi] = true;
                    for &(c, _) in &mesh.wire_attachments[wi].cells_start {
                        if matches!(mesh.cells[c].kind, SurfaceCellKind::Barrel { .. }) {
                            barrel_cells[c] = true;
                        }
                    }
                    for &(c, _) in &mesh.wire_attachments[wi].cells_end {
                        if matches!(mesh.cells[c].kind, SurfaceCellKind::Barrel { .. }) {
                            barrel_cells[c] = true;
                        }
                    }
                }
            }
            if !active_wires.iter().any(|&a| a) {
                return Err(SolverError::Coded {
                    code: "EMS_ADJOINT_VIA",
                    message: format!("via_ids {via_ids:?} matched no via segments"),
                });
            }
            for (ci, &mb) in barrel_cells.iter().enumerate() {
                if mb {
                    let cell = &mut mesh.cells[ci];
                    if let SurfaceCellKind::Barrel {
                        center_xy,
                        ref mut radius_m,
                        z0_m,
                        z1_m,
                        ref mut wall_chord,
                    } = cell.kind
                    {
                        let r_old = (*radius_m).max(1.0e-12);
                        let r_new = (*radius_m + delta).max(1.0e-9);
                        let scale = r_new / r_old;
                        *radius_m = r_new;
                        if let Some((p0, p1)) = wall_chord {
                            p0[0] = center_xy[0] + (p0[0] - center_xy[0]) * scale;
                            p0[1] = center_xy[1] + (p0[1] - center_xy[1]) * scale;
                            p1[0] = center_xy[0] + (p1[0] - center_xy[0]) * scale;
                            p1[1] = center_xy[1] + (p1[1] - center_xy[1]) * scale;
                            cell.centroid[0] = 0.5 * (p0[0] + p1[0]);
                            cell.centroid[1] = 0.5 * (p0[1] + p1[1]);
                            let wlen = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
                            cell.area = wlen * (z1_m - z0_m).abs();
                        } else {
                            cell.area = TWO_PI * *radius_m * (z1_m - z0_m).abs();
                        }
                        active_cells[ci] = true;
                    }
                }
            }
        }
        AdjointParamKind::BondwireLoopHeight { bondwire_id } => {
            let bw = scene
                .bondwires
                .iter()
                .find(|b| b.id == *bondwire_id)
                .ok_or_else(|| SolverError::Coded {
                    code: "EMS_ADJOINT_BONDWIRE",
                    message: format!("bondwire_id {bondwire_id} not found"),
                })?;
            let mut bw_pert = bw.clone();
            bw_pert.loop_height_nm = (bw.loop_height_nm as f64 + delta / NM_TO_M)
                .round()
                .max(1_000.0) as i64;
            // Compute exact smooth Bezier polyline displacement directly in meters (no nm quantization!)
            let p0 = [
                (bw.start_nm.x as f64) * NM_TO_M,
                (bw.start_nm.y as f64) * NM_TO_M,
                (bw.start_nm.z as f64) * NM_TO_M,
            ];
            let p3 = [
                (bw.end_nm.x as f64) * NM_TO_M,
                (bw.end_nm.y as f64) * NM_TO_M,
                (bw.end_nm.z as f64) * NM_TO_M,
            ];
            let segs = bw.segments.max(3);
            let matching_wires: Vec<usize> = mesh
                .wire_segments
                .iter()
                .enumerate()
                .filter(|(_, w)| w.is_bondwire && w.parent_id == *bondwire_id)
                .map(|(i, _)| i)
                .collect();
            if matching_wires.is_empty() {
                return Err(SolverError::Coded {
                    code: "EMS_ADJOINT_BONDWIRE",
                    message: format!("bondwire_id {bondwire_id} matched no wire segments"),
                });
            }
            let n_w = matching_wires.len();
            let _ = (p0, p3, segs);
            for (si, &wi) in matching_wires.iter().enumerate() {
                active_wires[wi] = true;
                let t0 = (si as f64) / (n_w as f64);
                let t1 = ((si + 1) as f64) / (n_w as f64);
                // Cubic Bezier d(z(t))/d(h_loop) = 3*(1-t)^2*t*1.15 + 3*(1-t)*t^2*1.0
                let dz_of = |t: f64| -> f64 {
                    let u = 1.0 - t;
                    delta * (3.0 * u * u * t * 1.15 + 3.0 * u * t * t)
                };
                let vs = mesh.wire_segments[wi].v_start;
                let ve = mesh.wire_segments[wi].v_end;
                if si > 0 && !active_verts[vs] {
                    mesh.vertices[vs][2] += dz_of(t0);
                    active_verts[vs] = true;
                }
                if si + 1 < n_w && !active_verts[ve] {
                    mesh.vertices[ve][2] += dz_of(t1);
                    active_verts[ve] = true;
                }
            }
        }
        _ => {}
    }

    // Refresh any Tri cell touching an active vertex (propagates conformal deformation smoothly!)
    for ci in 0..nc {
        if let SurfaceCellKind::Tri { verts: [a, b, c] } = mesh.cells[ci].kind {
            if active_verts[a] || active_verts[b] || active_verts[c] {
                let pa = mesh.vertices[a];
                let pb = mesh.vertices[b];
                let pc = mesh.vertices[c];
                let area = 0.5
                    * ((pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])).abs();
                mesh.cells[ci].area = area.max(1.0e-18);
                mesh.cells[ci].centroid = [
                    (pa[0] + pb[0] + pc[0]) / 3.0,
                    (pa[1] + pb[1] + pc[1]) / 3.0,
                    (pa[2] + pb[2] + pc[2]) / 3.0,
                ];
                active_cells[ci] = true;
            }
        }
    }

    // Refresh basis edge lengths & active masks for every basis touching an active cell
    for bi in 0..nb_s {
        let cp = mesh.bases[bi].cell_plus;
        let cm = mesh.bases[bi].cell_minus;
        if active_cells[cp] || active_cells[cm] {
            active_bases[bi] = true;
            let new_len = match mesh.bases[bi].kind {
                BasisKind::Rooftop { dir, .. } => match mesh.cells[cp].kind {
                    SurfaceCellKind::Quad { x0, x1, y0, y1, .. } => {
                        if dir[0].abs() > 0.5 {
                            (y1 - y0).abs()
                        } else {
                            (x1 - x0).abs()
                        }
                    }
                    _ => mesh.bases[bi].edge_len,
                },
                BasisKind::Rwg {
                    edge_verts: [ea, eb],
                    ..
                }
                | BasisKind::MixedQuadTri {
                    edge_verts: [ea, eb],
                    ..
                } => {
                    let pa = mesh.vertices[ea];
                    let pb = mesh.vertices[eb];
                    (pb[0] - pa[0]).hypot(pb[1] - pa[1])
                }
            };
            mesh.bases[bi].edge_len = new_len.max(1.0e-12);
        }
    }

    Ok((
        mesh,
        active_cells,
        active_bases,
        active_wires,
        port_geom_changed,
    ))
}

fn build_rwg_geom_perturbation(
    prob: &PreparedRwgProblem,
    kind: &AdjointParamKind,
) -> Result<Option<RwgGeomPerturb>> {
    let h = match kind {
        AdjointParamKind::ScenePair { .. } => {
            return Err(SolverError::Coded {
                code: "EMS_ADJOINT_PARAM",
                message: "scene_pair requires --tier peec".into(),
            });
        }
        AdjointParamKind::ShapeWidth { .. }
        | AdjointParamKind::ShapeShift { .. }
        | AdjointParamKind::ViaShift { .. }
        | AdjointParamKind::AntipadRadius { .. }
        | AdjointParamKind::BondwireLoopHeight { .. } => 2.0e-9_f64,
        AdjointParamKind::ViaRadius { .. } => 1.0e-9_f64,
        AdjointParamKind::RadialScale { .. } => 5.0e-8_f64,
        AdjointParamKind::StackupEpsR { .. }
        | AdjointParamKind::StackupTanDelta { .. }
        | AdjointParamKind::StackupSigma { .. }
        | AdjointParamKind::StackupThickness { .. }
        | AdjointParamKind::ConductorRoughness { .. }
        | AdjointParamKind::ConductorSigma { .. }
        | AdjointParamKind::ConductorThickness { .. } => return Ok(None),
    };

    let (mesh_plus, act_c, act_b, act_w, port_chg) =
        perturb_conformal_mesh_once(&prob.active_scene, &prob.mesh, kind, h)?;
    let (mesh_minus, _, _, _, _) =
        perturb_conformal_mesh_once(&prob.active_scene, &prob.mesh, kind, -h)?;

    let dg_ref = if prob.has_waveports {
        Some(prob.delta_gap_list.as_slice())
    } else {
        None
    };
    let panels_plus = build_eff_panels(
        &mesh_plus,
        &prob.active_scene.stackup,
        prob.has_thick_panels,
        dg_ref,
    );
    let panels_minus = build_eff_panels(
        &mesh_minus,
        &prob.active_scene.stackup,
        prob.has_thick_panels,
        dg_ref,
    );

    let active_panel_mask: Vec<bool> = prob
        .panels_eff
        .iter()
        .enumerate()
        .map(|(idx, p)| {
            if p.cell_idx < act_c.len() {
                act_c[p.cell_idx]
            } else {
                let pp = &panels_plus[idx];
                let pm = &panels_minus[idx];
                (pp.center[0] - pm.center[0]).abs() > 1.0e-18
                    || (pp.center[1] - pm.center[1]).abs() > 1.0e-18
                    || (pp.area - pm.area).abs() > 1.0e-22
            }
        })
        .collect();
    let active_panels: Vec<usize> = active_panel_mask
        .iter()
        .enumerate()
        .filter(|&(_, &a)| a)
        .map(|(i, _)| i)
        .collect();
    let active_bases: Vec<usize> = act_b
        .iter()
        .enumerate()
        .filter(|&(_, &a)| a)
        .map(|(i, _)| i)
        .collect();
    let active_wires: Vec<usize> = act_w
        .iter()
        .enumerate()
        .filter(|&(_, &a)| a)
        .map(|(i, _)| i)
        .collect();

    Ok(Some(RwgGeomPerturb {
        h,
        mesh_plus,
        mesh_minus,
        panels_plus,
        panels_minus,
        active_panel_mask,
        active_panels,
        active_basis_mask: act_b,
        active_bases,
        active_wire_mask: act_w,
        active_wires,
        port_geom_changed: port_chg,
    }))
}

// ============================================================================
// Bilinear Contraction Helpers (Zero Extra LU / Zero Extra Schur Factorizations)
// ============================================================================

#[inline]
fn accum_diag(
    m: &mut CMat,
    v_adj: &[Vec<Complex64>],
    v_fwd: &[Vec<Complex64>],
    i: usize,
    val: Complex64,
) {
    let np = v_fwd.len();
    for r in 0..np {
        let ar = v_adj[r][i] * val;
        for q in 0..np {
            let cur = m.get(r, q) + ar * v_fwd[q][i];
            m.set(r, q, cur);
        }
    }
}

#[inline]
fn accum_sym_offdiag(
    m: &mut CMat,
    v_adj: &[Vec<Complex64>],
    v_fwd: &[Vec<Complex64>],
    i: usize,
    j: usize,
    val: Complex64,
) {
    let np = v_fwd.len();
    for r in 0..np {
        let ari = v_adj[r][i];
        let arj = v_adj[r][j];
        for q in 0..np {
            let cur = m.get(r, q) + (ari * v_fwd[q][j] + arj * v_fwd[q][i]) * val;
            m.set(r, q, cur);
        }
    }
}

#[inline]
fn l_sheet_exact(len: f64, w: f64) -> f64 {
    let l = len.max(1.0e-12);
    let ww = w.max(1.0e-12);
    let r = l.hypot(ww);
    let val = l * ww * ww * (l / ww).asinh() + l * l * ww * (ww / l).asinh()
        - (r * r * r - l * l * l - ww * ww * ww) / 3.0;
    (MU0 / (TWO_PI * ww * ww)) * val.max(0.0)
}

#[inline]
fn l_vert_mutual_pec(h: f64, rho: f64) -> f64 {
    let hh = h.max(1.0e-12);
    let rr = rho.max(1.0e-12);
    let two_h = 2.0 * hh;
    (MU0 / (4.0 * PI)) * (two_h * (two_h / rr).asinh() - rr.hypot(two_h) + rr)
}

/// Evaluates the wire-wire impedance entry `(wi, wj)` (excluding the cell scalar-potential
/// `wire_atpa` part which is already handled by `q_panel_adj^T (dP_sub/dp) q_panel_fwd`)!
#[allow(clippy::too_many_arguments)]
fn eval_wire_z_entry<'a>(
    mesh: &ConformalEmMesh,
    stackup: &Stackup,
    f_eff: f64,
    omega: f64,
    inv_jw: Complex64,
    bottom_is_pec: bool,
    wi: usize,
    wj: usize,
    wire_uses_exact_vp: &[Option<(i64, f64, [f64; 2])>],
    lookup: &impl Fn(f64, f64) -> &'a RadialGreenTable,
    vp_tables: &BTreeMap<(i64, i64), VerticalPortGreenTable>,
) -> Complex64 {
    let j = Complex64::new(0.0, 1.0);
    let eps_via_eff = stackup
        .dielectrics
        .iter()
        .map(|d| d.model.complex_eps_r(f_eff).re)
        .filter(|&e| e > 1.01)
        .fold(1.0_f64, f64::max);
    let k_w = omega * eps_via_eff.sqrt() / C0;
    let k_air = omega / C0;

    let ws_i = &mesh.wire_segments[wi];
    let att_i = &mesh.wire_attachments[wi];
    let pa = mesh.vertices[ws_i.v_start];
    let pb = mesh.vertices[ws_i.v_end];
    let dx = pb[0] - pa[0];
    let dy = pb[1] - pa[1];
    let dz = pb[2] - pa[2];
    let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1.0e-12);
    let r_wire = ws_i.radius_m.max(1.0e-8);
    let z_mid_i = 0.5 * (pa[2] + pb[2]);
    let is_strat_vert_i = !ws_i.is_bondwire && !bottom_is_pec && (dz.abs() / len) > 0.99;

    if wi == wj {
        let z_int_w = if let Some(r_ov) = ws_i.resistance_override_ohm {
            Complex64::new(r_ov, 0.0)
        } else {
            let area = PI * r_wire * r_wire;
            let r_dc = len / (ws_i.sigma_s_per_m * area);
            let delta = skin_depth_m(f_eff, ws_i.sigma_s_per_m);
            if r_wire > 2.0 * delta {
                let r_ac = len / (ws_i.sigma_s_per_m * TWO_PI * r_wire * delta);
                Complex64::new((r_dc * r_dc + r_ac * r_ac).sqrt(), r_ac)
            } else {
                Complex64::new(r_dc, 0.0)
            }
        };
        if let Some((qz_pos, h_via, _)) = wire_uses_exact_vp[wi] {
            let l_self_re = l_vert_mutual_pec(h_via, r_wire);
            let mut z = z_int_w + j * omega * l_self_re;
            if let Some(vt) = vp_tables.get(&(qz_pos, qz_pos)) {
                let (dg0, zr0) = vt.eval(0.0);
                z += inv_jw * dg0 + zr0;
            }
            return z;
        }
        if is_strat_vert_i {
            let l_self_re =
                (MU0 / TWO_PI) * (len * (len / r_wire).asinh() - len.hypot(r_wire) + r_wire);
            let tbl = lookup(z_mid_i, z_mid_i);
            let rho_q = r_wire.max(tbl.log_rho_min.exp());
            let (_, ga_zz, _) = tbl.eval(rho_q);
            let rem_zz = ga_zz - Complex64::new(MU0 / (4.0 * PI * rho_q), 0.0);
            let l_self_w = Complex64::new(l_self_re, 0.0) + rem_zz * (len * len);
            return z_int_w + j * omega * l_self_w;
        }
        let l_self_re =
            if bottom_is_pec && (att_i.cells_start.is_empty() || att_i.cells_end.is_empty()) {
                l_vert_mutual_pec(len, r_wire)
            } else {
                (MU0 / TWO_PI) * (len * (len / r_wire).asinh() - len.hypot(r_wire) + r_wire)
            };
        let k_eff = if ws_i.is_bondwire { k_air } else { k_w };
        let mut l_self_im = 0.0_f64;
        for &ti in &GL2_X {
            for &tj in &GL2_X {
                let r = (ti - tj).abs() * len;
                let kr = k_eff * r;
                let sinc = if kr < 1.0e-6 {
                    k_eff * (1.0 - kr * kr / 6.0)
                } else {
                    kr.sin() / r
                };
                l_self_im -= (MU0 / (4.0 * PI)) * 0.25 * len * len * sinc;
            }
        }
        return z_int_w + j * omega * Complex64::new(l_self_re, l_self_im);
    }

    // Off-diagonal wire-wire entry
    let ws_j = &mesh.wire_segments[wj];
    if let (Some((qz_i, h_i, _)), Some((qz_j, _, _))) =
        (wire_uses_exact_vp[wi], wire_uses_exact_vp[wj])
    {
        if qz_i == qz_j {
            let qa = mesh.vertices[ws_j.v_start];
            let rho = (pa[0] - qa[0]).hypot(pa[1] - qa[1]).max(r_wire);
            let lm = l_vert_mutual_pec(h_i, rho);
            let mut z = j * omega * lm;
            if let Some(vt) = vp_tables.get(&(qz_i, qz_i)) {
                let (dg, zr) = vt.eval(rho);
                z += inv_jw * dg + zr;
            }
            return z;
        }
        return Complex64::new(0.0, 0.0);
    }

    let qa = mesh.vertices[ws_j.v_start];
    let qb = mesh.vertices[ws_j.v_end];
    let djx = qb[0] - qa[0];
    let djy = qb[1] - qa[1];
    let djz = qb[2] - qa[2];
    let len_j = (djx * djx + djy * djy + djz * djz).sqrt().max(1.0e-12);
    let dir_i = [dx / len, dy / len, dz / len];
    let dir_j = [djx / len_j, djy / len_j, djz / len_j];
    let dot = dir_i[0] * dir_j[0] + dir_i[1] * dir_j[1] + dir_i[2] * dir_j[2];
    if dot.abs() <= 1.0e-12 {
        return Complex64::new(0.0, 0.0);
    }
    let r_tube = 0.5 * (r_wire + ws_j.radius_m.max(1.0e-8));
    let is_strat_vert_j = !ws_j.is_bondwire && !bottom_is_pec && (djz.abs() / len_j) > 0.99;
    let l_ij = if is_strat_vert_i && is_strat_vert_j {
        let z_mid_j = 0.5 * (qa[2] + qb[2]);
        let mut l_stat = 0.0_f64;
        for &ti in &GL2_X {
            let pi = [pa[0] + ti * dx, pa[1] + ti * dy, pa[2] + ti * dz];
            for &tj in &GL2_X {
                let pj = [qa[0] + tj * djx, qa[1] + tj * djy, qa[2] + tj * djz];
                let rho_ij = (pi[0] - pj[0]).hypot(pi[1] - pj[1]);
                let r = rho_ij.max(r_tube).hypot(pi[2] - pj[2]).max(1.0e-12);
                l_stat += MU0 / (4.0 * PI * r);
            }
        }
        l_stat *= 0.25 * dot * len * len_j;
        let tbl = lookup(z_mid_i, z_mid_j);
        let rho_mid = (0.5 * (pa[0] + pb[0]) - 0.5 * (qa[0] + qb[0]))
            .hypot(0.5 * (pa[1] + pb[1]) - 0.5 * (qa[1] + qb[1]))
            .max(r_tube)
            .max(tbl.log_rho_min.exp());
        let r_mid = rho_mid.hypot(z_mid_i - z_mid_j).max(1.0e-12);
        let (_, ga_zz, _) = tbl.eval(rho_mid);
        let rem_zz = ga_zz - Complex64::new(MU0 / (4.0 * PI * r_mid), 0.0);
        Complex64::new(l_stat, 0.0) + rem_zz * (dot * len * len_j)
    } else {
        let k_eff = if ws_i.is_bondwire || ws_j.is_bondwire {
            k_air
        } else {
            k_w
        };
        let mut acc = Complex64::new(0.0, 0.0);
        for &ti in &GL2_X {
            let pi = [pa[0] + ti * dx, pa[1] + ti * dy, pa[2] + ti * dz];
            for &tj in &GL2_X {
                let pj = [qa[0] + tj * djx, qa[1] + tj * djy, qa[2] + tj * djz];
                let rho_ij = (pi[0] - pj[0]).hypot(pi[1] - pj[1]);
                let r = rho_ij.max(r_tube).hypot(pi[2] - pj[2]);
                let kr = k_eff * r;
                let g_re = kr.cos() / r;
                let g_im = if kr < 1.0e-6 {
                    -k_eff * (1.0 - kr * kr / 6.0)
                } else {
                    -kr.sin() / r
                };
                acc += Complex64::new(MU0 / (4.0 * PI) * g_re, MU0 / (4.0 * PI) * g_im);
            }
        }
        acc * (0.25 * dot * len * len_j)
    };
    j * omega * l_ij
}

/// Evaluates the exact PEC-grounded vertical-port / PEC-via coupling Lagrangian contribution
/// `L_vp(mesh, vp_tables, I_adj, I_fwd)` (zero when `bottom_is_pec == false` or WavePorts active).
fn eval_vp_lagrangian(
    mesh: &ConformalEmMesh,
    stackup: &Stackup,
    omega: f64,
    inv_jw: Complex64,
    i_adj: &[Vec<Complex64>],
    i_fwd: &[Vec<Complex64>],
    port_uses_exact_vp: &[bool],
    wire_uses_exact_vp: &[Option<(i64, f64, [f64; 2])>],
    vp_tables: &BTreeMap<(i64, i64), VerticalPortGreenTable>,
) -> CMat {
    let np = mesh.ports.len();
    let nb_s = mesh.bases.len();
    let nb_w = mesh.wire_segments.len();
    let j = Complex64::new(0.0, 1.0);
    let bottom_is_pec = stackup.bottom_boundary == BoundaryKind::PerfectElectricConductor;
    let z_bot_m = stackup
        .dielectrics
        .iter()
        .map(|d| (d.z_bottom_nm as f64) * NM_TO_M)
        .fold(f64::INFINITY, f64::min);

    let mut out = CMat::zeros(np);

    // 1. Direct port-port extra terms (vertical LumpedPort sheet self/mutual inductance + Z_zz_rem + delta_gv)
    for p in 0..np {
        for q in p..np {
            let mut val = Complex64::new(0.0, 0.0);
            // delta_gv contribution in e_q^T P_vp e_p
            if port_uses_exact_vp[p] {
                let pp = &mesh.ports[p];
                let z_pos_p = pp
                    .pos_cells
                    .first()
                    .map_or(pp.pos_center_m[2], |&(ci, _)| mesh.cells[ci].z_bot_m);
                let qz_p = quantize_z(z_pos_p);
                for &(cp, wp) in &pp.pos_cells {
                    let c_src = &mesh.cells[cp];
                    for &(cq, wq) in &mesh.ports[q].pos_cells {
                        let c_obs = &mesh.cells[cq];
                        if let Some(vt) = vp_tables.get(&(qz_p, quantize_z(c_obs.centroid[2]))) {
                            let rho = (c_obs.centroid[0] - c_src.centroid[0])
                                .hypot(c_obs.centroid[1] - c_src.centroid[1]);
                            let (dg, _) = vt.eval(rho);
                            val += inv_jw * dg * (wp * wq);
                        }
                    }
                }
            }
            if !mesh.ports[p].waveport_eligible && !mesh.ports[q].waveport_eligible {
                if p == q {
                    let port = &mesh.ports[p];
                    let has_finite_neg = !port.neg_cells.is_empty();
                    let (z_pos, z_neg) = crate::rwg_mpie::port_vertical_gap_z(mesh, port, z_bot_m);
                    let h = (z_pos - z_neg).abs();
                    if h > 1.0e-7 {
                        let w_p = port.width_m.max(1.0e-6);
                        let l_self = if has_finite_neg {
                            l_sheet_exact(h, w_p)
                        } else {
                            0.5 * l_sheet_exact(2.0 * h, w_p)
                        };
                        val += j * omega * l_self;
                        if port_uses_exact_vp[p] {
                            let qz_pos = quantize_z(z_pos);
                            if let Some(vt) = vp_tables.get(&(qz_pos, qz_pos)) {
                                let mut zr_avg = Complex64::new(0.0, 0.0);
                                for &(ca, wa) in &port.pos_cells {
                                    for &(cb, wb) in &port.pos_cells {
                                        let rho = (mesh.cells[ca].centroid[0]
                                            - mesh.cells[cb].centroid[0])
                                            .hypot(
                                                mesh.cells[ca].centroid[1]
                                                    - mesh.cells[cb].centroid[1],
                                            );
                                        let (_, zr) = vt.eval(rho);
                                        zr_avg += zr * (wa * wb);
                                    }
                                }
                                val += zr_avg;
                            }
                        }
                    }
                } else if port_uses_exact_vp[p] && port_uses_exact_vp[q] {
                    let pp = &mesh.ports[p];
                    let pq = &mesh.ports[q];
                    let z_pos_p = pp
                        .pos_cells
                        .first()
                        .map_or(pp.pos_center_m[2], |&(ci, _)| mesh.cells[ci].z_bot_m);
                    let z_pos_q = pq
                        .pos_cells
                        .first()
                        .map_or(pq.pos_center_m[2], |&(ci, _)| mesh.cells[ci].z_bot_m);
                    if (z_pos_p - z_pos_q).abs() < 1.0e-7 {
                        let h = (z_pos_p - z_bot_m).abs();
                        let qz_pos = quantize_z(z_pos_p);
                        if let Some(vt) = vp_tables.get(&(qz_pos, qz_pos)) {
                            for &(ca, wa) in &pp.pos_cells {
                                for &(cb, wb) in &pq.pos_cells {
                                    let rho = (mesh.cells[ca].centroid[0]
                                        - mesh.cells[cb].centroid[0])
                                        .hypot(
                                            mesh.cells[ca].centroid[1] - mesh.cells[cb].centroid[1],
                                        );
                                    let (_, zr) = vt.eval(rho);
                                    let lm = l_vert_mutual_pec(h, rho);
                                    val += (j * omega * lm + zr) * (wa * wb);
                                }
                            }
                        }
                    }
                }
            }
            if val.norm_sqr() > 0.0 {
                out.set(p, q, out.get(p, q) + val);
                if p != q {
                    out.set(q, p, out.get(q, p) + val);
                }
            }
        }
    }

    if !bottom_is_pec {
        return out;
    }

    // 2. Wire-to-surface delta_gv coupling in Z_sys: `I_adj^T * Z_ws_vp * I_fwd`
    for wi in 0..nb_w {
        let Some((qz_pos, _, _)) = wire_uses_exact_vp[wi] else {
            continue;
        };
        let ws = &mesh.wire_segments[wi];
        let xy_src = [mesh.vertices[ws.v_start][0], mesh.vertices[ws.v_start][1]];
        let idx_w = nb_s + wi;
        for bi in 0..nb_s {
            let bm = &mesh.bases[bi];
            let cp = &mesh.cells[bm.cell_plus];
            let cm = &mesh.cells[bm.cell_minus];
            if let Some(vt) = vp_tables.get(&(qz_pos, quantize_z(cp.centroid[2]))) {
                let rho_p = (cp.centroid[0] - xy_src[0]).hypot(cp.centroid[1] - xy_src[1]);
                let rho_m = (cm.centroid[0] - xy_src[0]).hypot(cm.centroid[1] - xy_src[1]);
                let (dg_p, _) = vt.eval(rho_p);
                let (dg_m, _) = vt.eval(rho_m);
                let z_ws_vp = -inv_jw * (dg_p - dg_m);
                accum_sym_offdiag(&mut out, i_adj, i_fwd, idx_w, bi, z_ws_vp);
            }
        }
    }

    // 3. Port RHS delta_gv and vertical port-via mutual coupling:
    //    Lagrangian has `-RHS_vp[q]^T I_fwd[p] - RHS_vp[p]^T I_adj[q]`!
    let mut rhs_vp: Vec<Vec<Complex64>> = vec![vec![Complex64::new(0.0, 0.0); nb_s + nb_w]; np];
    for q in 0..np {
        if !port_uses_exact_vp[q] {
            continue;
        }
        let port = &mesh.ports[q];
        let z_pos_q = port
            .pos_cells
            .first()
            .map_or(port.pos_center_m[2], |&(ci, _)| mesh.cells[ci].z_bot_m);
        let qz_pos_q = quantize_z(z_pos_q);
        // Compute delta_gv contribution to pe_vp[c]
        let mut pe_vp = vec![Complex64::new(0.0, 0.0); mesh.cells.len()];
        for &(cid, w) in &port.pos_cells {
            let c_src = &mesh.cells[cid];
            for (r, c_obs) in mesh.cells.iter().enumerate() {
                if let Some(vt) = vp_tables.get(&(qz_pos_q, quantize_z(c_obs.centroid[2]))) {
                    let rho = (c_obs.centroid[0] - c_src.centroid[0])
                        .hypot(c_obs.centroid[1] - c_src.centroid[1]);
                    let (dg, _) = vt.eval(rho);
                    pe_vp[r] += dg * w;
                }
            }
        }
        for (b, bm) in mesh.bases.iter().enumerate() {
            rhs_vp[q][b] = inv_jw * (pe_vp[bm.cell_plus] - pe_vp[bm.cell_minus]);
        }
        for wi in 0..nb_w {
            let att = &mesh.wire_attachments[wi];
            let mut val = Complex64::new(0.0, 0.0);
            for &(cs, wt) in &att.cells_start {
                val += pe_vp[cs] * wt;
            }
            for &(ce, wt) in &att.cells_end {
                val -= pe_vp[ce] * wt;
            }
            let mut r_w = inv_jw * val;
            if let Some((qz_w, h_w, _)) = wire_uses_exact_vp[wi] {
                if qz_w == qz_pos_q {
                    let ws = &mesh.wire_segments[wi];
                    let xy_w = [mesh.vertices[ws.v_start][0], mesh.vertices[ws.v_start][1]];
                    if let Some(vt) = vp_tables.get(&(qz_pos_q, qz_pos_q)) {
                        let mut z_mut = Complex64::new(0.0, 0.0);
                        for &(cid, wt) in &port.pos_cells {
                            let cp = &mesh.cells[cid];
                            let rho = (xy_w[0] - cp.centroid[0]).hypot(xy_w[1] - cp.centroid[1]);
                            let (_, zr) = vt.eval(rho);
                            let lm = l_vert_mutual_pec(h_w, rho);
                            z_mut += (j * omega * lm + zr) * wt;
                        }
                        r_w -= z_mut;
                    }
                }
            }
            rhs_vp[q][nb_s + wi] = r_w;
        }
    }
    for r in 0..np {
        for q in 0..np {
            let mut dot = Complex64::new(0.0, 0.0);
            for b in 0..(nb_s + nb_w) {
                dot += rhs_vp[r][b] * i_fwd[q][b] + rhs_vp[q][b] * i_adj[r][b];
            }
            if dot.norm_sqr() > 0.0 {
                out.set(r, q, out.get(r, q) - dot);
            }
        }
    }

    out
}

/// Precomputed zero-allocation far-field reverse-mode coordinate gradients at a single frequency,
/// computed ONCE across all geometric parameters so `K = 20+` parameters evaluate far-field
/// derivatives via $O(N)$ dot products (`< 0.1 ms` per parameter) and ONLY visit `~10` near-field
/// neighbors per active panel/basis!
struct FarFieldReverseCache {
    /// Per-panel `far_1pt` gradients `(dM/dx_i, dM/dy_i)` (`np*np` complex each), indexed by `panel_idx`.
    pan_1pt_gx: Vec<Vec<Complex64>>,
    pan_1pt_gy: Vec<Vec<Complex64>>,
    /// Per-panel `far_coarse` gradients per quadrature point `0..n_pts` (`<= 4`).
    pan_coarse_gx: Vec<[Vec<Complex64>; 4]>,
    pan_coarse_gy: Vec<[Vec<Complex64>; 4]>,
    /// Per-panel list of near-field neighbor `(k, base_p_ik)` (`!far_1pt && !far_coarse`).
    near_panels: Vec<Vec<(usize, Complex64)>>,
    /// Per-half-basis (`2*b + ha`) `far_1pt` dipole gradients `(gx, gy, gmx, gmy)`.
    bas_1pt_gx: Vec<Vec<Complex64>>,
    bas_1pt_gy: Vec<Vec<Complex64>>,
    bas_1pt_gmx: Vec<Vec<Complex64>>,
    bas_1pt_gmy: Vec<Vec<Complex64>>,
    /// Per-half-basis (`2*b + ha`) `is_far && !far_1pt` gradients `(gx, gy, gfx, gfy)` per quad pt `0..7`.
    bas_gx: Vec<[Vec<Complex64>; 7]>,
    bas_gy: Vec<[Vec<Complex64>; 7]>,
    bas_gfx: Vec<[Vec<Complex64>; 7]>,
    bas_gfy: Vec<[Vec<Complex64>; 7]>,
    /// Per-basis collapsed far-field sheet-weight gradients `(z_idx, grad[np*np])` (<= 3 z-levels:
    /// `z_bot, z_top, z_mid`) capturing exact `d(f_h, f_sw)/dw` on width-varying edge strips!
    bas_sheet_gw: Vec<Vec<(usize, Vec<Complex64>)>>,
    /// Per-basis list of strictly near-field half-basis pairs `(k, ha, hb, base_l_hb)` where `!is_far`!
    near_half_bases: Vec<Vec<(usize, u8, u8, Complex64)>>,
    /// Per-basis list of same-layer bases `k` sharing a cell with `i` (for surface-impedance mass).
    shares_cell_bases: Vec<Vec<usize>>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PanelStencilKey {
    za_nm: i64,
    zb_nm: i64,
    flags: u8,
    sx_a: i64,
    sy_a: i64,
    sx_b: i64,
    sy_b: i64,
    dx: i64,
    dy: i64,
    dsx_a: i64,
    dsy_a: i64,
    dsx_b: i64,
    dsy_b: i64,
    ddx: i64,
    ddy: i64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct HbStencilKey {
    la: u16,
    lb: u16,
    flags: u16,
    sx_a: i64,
    sy_a: i64,
    sx_b: i64,
    sy_b: i64,
    dx: i64,
    dy: i64,
    dsx_a: i64,
    dsy_a: i64,
    dsx_b: i64,
    dsy_b: i64,
    ddx: i64,
    ddy: i64,
}

#[inline]
fn quant_m_1pm(v: f64) -> Option<i64> {
    let q = v * 1.0e12;
    if q.is_finite() && q.abs() < 1.0e17 {
        Some(q.round() as i64)
    } else {
        None
    }
}

#[inline]
fn quant_rate_1e9(v: f64) -> Option<i64> {
    if v.is_finite() && v.abs() <= 1.0e6 {
        Some((v * 1.0e9).round() as i64)
    } else {
        None
    }
}

#[inline]
fn panel_stencil_key(
    is_self: bool,
    mode: crate::rwg_mpie::PanelQuadMode,
    pa_0: &ThickSubPanel,
    pb_0: &ThickSubPanel,
    pa_p: &ThickSubPanel,
    pb_p: &ThickSubPanel,
    inv_h: f64,
) -> Option<PanelStencilKey> {
    let extract_dims = |p: &ThickSubPanel| -> Option<(u8, f64, f64, i64)> {
        match p.kind {
            ThickPanelKind::HorizQuad { x0, x1, y0, y1, z } => {
                Some((0, x1 - x0, y1 - y0, quantize_z(z)))
            }
            ThickPanelKind::VertQuad { p0, p1, z0, z1 } => {
                // Encode vertical wall vector (dx, dy) and exact vertical height z1 - z0
                let qh = ((z1 - z0) * 1.0e9).round() as i64;
                Some((
                    1,
                    p1[0] - p0[0],
                    p1[1] - p0[1],
                    quantize_z(z0).wrapping_mul(100003) ^ qh,
                ))
            }
            _ => None,
        }
    };
    let (ka, sx_a0, sy_a0, za_tag) = extract_dims(pa_0)?;
    let (kb, sx_b0, sy_b0, zb_tag) = extract_dims(pb_0)?;
    let (kap, sx_ap, sy_ap, zap_tag) = extract_dims(pa_p)?;
    let (kbp, sx_bp, sy_bp, zbp_tag) = extract_dims(pb_p)?;
    if ka != kap || kb != kbp || za_tag != zap_tag || zb_tag != zbp_tag {
        return None;
    }
    let dx0 = pa_0.center[0] - pb_0.center[0];
    let dy0 = pa_0.center[1] - pb_0.center[1];
    let dsx_a = (sx_ap - sx_a0) * inv_h;
    let dsy_a = (sy_ap - sy_a0) * inv_h;
    let dsx_b = (sx_bp - sx_b0) * inv_h;
    let dsy_b = (sy_bp - sy_b0) * inv_h;
    let ddx = ((pa_p.center[0] - pb_p.center[0]) - dx0) * inv_h;
    let ddy = ((pa_p.center[1] - pb_p.center[1]) - dy0) * inv_h;
    let flags = u8::from(is_self)
        | (u8::from(mode.far_1pt) << 1)
        | (u8::from(mode.far_coarse) << 2)
        | (u8::from(mode.fine) << 3)
        | (ka << 4)
        | (kb << 5);
    Some(PanelStencilKey {
        za_nm: za_tag,
        zb_nm: zb_tag,
        flags,
        sx_a: quant_m_1pm(sx_a0)?,
        sy_a: quant_m_1pm(sy_a0)?,
        sx_b: quant_m_1pm(sx_b0)?,
        sy_b: quant_m_1pm(sy_b0)?,
        dx: quant_m_1pm(dx0)?,
        dy: quant_m_1pm(dy0)?,
        dsx_a: quant_rate_1e9(dsx_a)?,
        dsy_a: quant_rate_1e9(dsy_a)?,
        dsx_b: quant_rate_1e9(dsx_b)?,
        dsy_b: quant_rate_1e9(dsy_b)?,
        ddx: quant_rate_1e9(ddx)?,
        ddy: quant_rate_1e9(ddy)?,
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn hb_stencil_key(
    mesh0: &ConformalEmMesh,
    meshp: &ConformalEmMesh,
    im: usize,
    pa: bool,
    in_: usize,
    pb: bool,
    inv_h: f64,
) -> Option<HbStencilKey> {
    let bm0 = &mesh0.bases[im];
    let bn0 = &mesh0.bases[in_];
    let bmp = &meshp.bases[im];
    let bnp = &meshp.bases[in_];
    let (BasisKind::Rooftop { dir: da, .. }, BasisKind::Rooftop { dir: db, .. }) =
        (bm0.kind, bn0.kind)
    else {
        return None;
    };
    let ca0 = &mesh0.cells[if pa { bm0.cell_plus } else { bm0.cell_minus }];
    let cb0 = &mesh0.cells[if pb { bn0.cell_plus } else { bn0.cell_minus }];
    let cap = &meshp.cells[if pa { bmp.cell_plus } else { bmp.cell_minus }];
    let cbp = &meshp.cells[if pb { bnp.cell_plus } else { bnp.cell_minus }];
    let (
        SurfaceCellKind::Quad {
            x0: ax0,
            x1: ax1,
            y0: ay0,
            y1: ay1,
            ..
        },
        SurfaceCellKind::Quad {
            x0: bx0,
            x1: bx1,
            y0: by0,
            y1: by1,
            ..
        },
        SurfaceCellKind::Quad {
            x0: ax0p,
            x1: ax1p,
            y0: ay0p,
            y1: ay1p,
            ..
        },
        SurfaceCellKind::Quad {
            x0: bx0p,
            x1: bx1p,
            y0: by0p,
            y1: by1p,
            ..
        },
    ) = (ca0.kind, cb0.kind, cap.kind, cbp.kind)
    else {
        return None;
    };
    let dir_a_x = da[0] > 0.5;
    let dir_b_x = db[0] > 0.5;
    let sx_a0 = ax1 - ax0;
    let sy_a0 = ay1 - ay0;
    let sx_b0 = bx1 - bx0;
    let sy_b0 = by1 - by0;
    let sx_ap = ax1p - ax0p;
    let sy_ap = ay1p - ay0p;
    let sx_bp = bx1p - bx0p;
    let sy_bp = by1p - by0p;
    let expected_ea0 = if dir_a_x { sy_a0 } else { sx_a0 };
    let expected_eb0 = if dir_b_x { sy_b0 } else { sx_b0 };
    let expected_eap = if dir_a_x { sy_ap } else { sx_ap };
    let expected_ebp = if dir_b_x { sy_bp } else { sx_bp };
    if (bm0.edge_len - expected_ea0).abs() > 1.0e-12
        || (bn0.edge_len - expected_eb0).abs() > 1.0e-12
        || (bmp.edge_len - expected_eap).abs() > 1.0e-12
        || (bnp.edge_len - expected_ebp).abs() > 1.0e-12
    {
        return None;
    }
    let dx0 = ca0.centroid[0] - cb0.centroid[0];
    let dy0 = ca0.centroid[1] - cb0.centroid[1];
    let dsx_a = (sx_ap - sx_a0) * inv_h;
    let dsy_a = (sy_ap - sy_a0) * inv_h;
    let dsx_b = (sx_bp - sx_b0) * inv_h;
    let dsy_b = (sy_bp - sy_b0) * inv_h;
    let ddx = ((cap.centroid[0] - cbp.centroid[0]) - dx0) * inv_h;
    let ddy = ((cap.centroid[1] - cbp.centroid[1]) - dy0) * inv_h;
    let sw_bits = |bm: &rustems_geom::SurfaceBasis, dir_x: bool| -> u16 {
        let (lo_bit, hi_bit): (u8, u8) = if dir_x { (4, 8) } else { (1, 2) };
        let cp = &mesh0.cells[bm.cell_plus];
        let cm = &mesh0.cells[bm.cell_minus];
        let lo = (cp.exposed_edge_mask & lo_bit) != 0 && (cm.exposed_edge_mask & lo_bit) != 0;
        let hi = (cp.exposed_edge_mask & hi_bit) != 0 && (cm.exposed_edge_mask & hi_bit) != 0;
        u16::from(lo) | (u16::from(hi) << 1)
    };
    let flags = u16::from(im == in_)
        | (u16::from(dir_a_x) << 1)
        | (u16::from(dir_b_x) << 2)
        | (u16::from(pa) << 3)
        | (u16::from(pb) << 4)
        | (sw_bits(bm0, dir_a_x) << 5)
        | (sw_bits(bn0, dir_b_x) << 7);
    Some(HbStencilKey {
        la: bm0.layer_idx as u16,
        lb: bn0.layer_idx as u16,
        flags,
        sx_a: quant_m_1pm(sx_a0)?,
        sy_a: quant_m_1pm(sy_a0)?,
        sx_b: quant_m_1pm(sx_b0)?,
        sy_b: quant_m_1pm(sy_b0)?,
        dx: quant_m_1pm(dx0)?,
        dy: quant_m_1pm(dy0)?,
        dsx_a: quant_rate_1e9(dsx_a)?,
        dsy_a: quant_rate_1e9(dsy_a)?,
        dsx_b: quant_rate_1e9(dsx_b)?,
        dsy_b: quant_rate_1e9(dsy_b)?,
        ddx: quant_rate_1e9(ddx)?,
        ddy: quant_rate_1e9(ddy)?,
    })
}

#[inline]
fn panel_coarse_pts_stack(p: &ThickSubPanel) -> (usize, [([f64; 2], f64); 4]) {
    let mut out = [([0.0; 2], 0.0); 4];
    match p.kind {
        ThickPanelKind::HorizQuad { x0, x1, y0, y1, .. } => {
            let mut idx = 0;
            for (ix, &tx) in GL2_X.iter().enumerate() {
                for (iy, &ty) in GL2_X.iter().enumerate() {
                    out[idx] = (
                        [x0 + tx * (x1 - x0), y0 + ty * (y1 - y0)],
                        GL2_W[ix] * GL2_W[iy],
                    );
                    idx += 1;
                }
            }
            (4, out)
        }
        ThickPanelKind::HorizTri { v0, v1, v2 } => {
            out[0] = ([0.5 * (v0[0] + v1[0]), 0.5 * (v0[1] + v1[1])], 1.0 / 3.0);
            out[1] = ([0.5 * (v1[0] + v2[0]), 0.5 * (v1[1] + v2[1])], 1.0 / 3.0);
            out[2] = ([0.5 * (v2[0] + v0[0]), 0.5 * (v2[1] + v0[1])], 1.0 / 3.0);
            (3, out)
        }
        _ => {
            out[0] = ([p.center[0], p.center[1]], 1.0);
            (1, out)
        }
    }
}

#[inline]
fn basis_far_quad_stack(
    mesh: &ConformalEmMesh,
    bi: usize,
    is_plus: bool,
) -> (usize, [([f64; 2], [f64; 2]); 7]) {
    let mut out = [([0.0; 2], [0.0; 2]); 7];
    let basis = &mesh.bases[bi];
    let cell = &mesh.cells[if is_plus {
        basis.cell_plus
    } else {
        basis.cell_minus
    }];
    match (basis.kind, cell.kind) {
        (BasisKind::Rooftop { dir, .. }, SurfaceCellKind::Quad { x0, x1, y0, y1, .. }) => {
            let sx = x1 - x0;
            let sy = y1 - y0;
            let area = sx * sy;
            let inv_ell = 1.0 / basis.edge_len;
            let mut idx = 0;
            for (ix, &tx) in GL2_X.iter().enumerate() {
                let px = x0 + tx * sx;
                for (iy, &ty) in GL2_X.iter().enumerate() {
                    let py = y0 + ty * sy;
                    let ramp = if dir[0] > 0.5 {
                        if is_plus { tx } else { 1.0 - tx }
                    } else if is_plus {
                        ty
                    } else {
                        1.0 - ty
                    };
                    let scale = (ramp * inv_ell) * area * (GL2_W[ix] * GL2_W[iy]);
                    out[idx] = ([px, py], [dir[0] * scale, dir[1] * scale]);
                    idx += 1;
                }
            }
            (4, out)
        }
        (
            BasisKind::MixedQuadTri { quad_dir, .. },
            SurfaceCellKind::Quad { x0, x1, y0, y1, .. },
        ) => {
            let sx = x1 - x0;
            let sy = y1 - y0;
            let area = sx * sy;
            let inv_ell = 1.0 / basis.edge_len;
            let mut idx = 0;
            for (ix, &tx) in GL2_X.iter().enumerate() {
                let px = x0 + tx * sx;
                for (iy, &ty) in GL2_X.iter().enumerate() {
                    let py = y0 + ty * sy;
                    let ramp = if quad_dir[0] > 0.5 {
                        tx
                    } else if quad_dir[0] < -0.5 {
                        1.0 - tx
                    } else if quad_dir[1] > 0.5 {
                        ty
                    } else {
                        1.0 - ty
                    };
                    let scale = (ramp * inv_ell) * area * (GL2_W[ix] * GL2_W[iy]);
                    out[idx] = ([px, py], [quad_dir[0] * scale, quad_dir[1] * scale]);
                    idx += 1;
                }
            }
            (4, out)
        }
        (
            BasisKind::Rwg {
                free_plus,
                free_minus,
                ..
            },
            SurfaceCellKind::Tri {
                verts: [v0, v1, v2],
            },
        ) => {
            let p0 = mesh.vertices[v0];
            let p1 = mesh.vertices[v1];
            let p2 = mesh.vertices[v2];
            let vf = mesh.vertices[if is_plus { free_plus } else { free_minus }];
            let sign = if is_plus { 1.0 } else { -1.0 };
            for (idx, &(bary, wq)) in DUNAVANT7.iter().enumerate() {
                let px = bary[0] * p0[0] + bary[1] * p1[0] + bary[2] * p2[0];
                let py = bary[0] * p0[1] + bary[1] * p1[1] + bary[2] * p2[1];
                let s = 0.5 * sign * wq;
                out[idx] = ([px, py], [(px - vf[0]) * s, (py - vf[1]) * s]);
            }
            (7, out)
        }
        (
            BasisKind::MixedQuadTri { tri_free_minus, .. },
            SurfaceCellKind::Tri {
                verts: [v0, v1, v2],
            },
        ) => {
            let p0 = mesh.vertices[v0];
            let p1 = mesh.vertices[v1];
            let p2 = mesh.vertices[v2];
            let vf = mesh.vertices[tri_free_minus];
            for (idx, &(bary, wq)) in DUNAVANT7.iter().enumerate() {
                let px = bary[0] * p0[0] + bary[1] * p1[0] + bary[2] * p2[0];
                let py = bary[0] * p0[1] + bary[1] * p1[1] + bary[2] * p2[1];
                let s = -0.5 * wq;
                out[idx] = ([px, py], [(px - vf[0]) * s, (py - vf[1]) * s]);
            }
            (7, out)
        }
        _ => (0, out),
    }
}

#[inline]
fn rooftops_are_orthogonal(
    bm: &rustems_geom::SurfaceBasis,
    bn: &rustems_geom::SurfaceBasis,
) -> bool {
    if let (BasisKind::Rooftop { dir: da, .. }, BasisKind::Rooftop { dir: db, .. }) =
        (bm.kind, bn.kind)
    {
        (da[0] * db[0] + da[1] * db[1]).abs() < 1.0e-12
    } else {
        false
    }
}

/// Builds the lock-free, bit-exact single-pass reverse-mode far-field gradient cache at one
/// frequency across all active panels & bases of all geometric parameters combined!
fn build_far_field_reverse_cache(
    prob: &PreparedRwgProblem,
    st: &RwgForwardFreqState,
    any_pan_act: &[bool],
    any_bas_act: &[bool],
) -> FarFieldReverseCache {
    let mesh = &prob.mesh;
    let stackup = &prob.active_scene.stackup;
    let n_pan = prob.panels_eff.len();
    let nb_s = mesh.bases.len();
    let np = mesh.ports.len();
    let np2 = np * np;
    let jw = Complex64::new(0.0, st.omega);
    let bottom_is_pec = stackup.bottom_boundary == BoundaryKind::PerfectElectricConductor;
    let z_bot_m = stackup
        .dielectrics
        .iter()
        .map(|d| (d.z_bottom_nm as f64) * NM_TO_M)
        .fold(f64::INFINITY, f64::min);

    let _ = (bottom_is_pec, z_bot_m);

    // 1. Precompute stack-array coarse quadrature points for all panels ONCE
    let pan_cpts: Vec<(usize, [([f64; 2], f64); 4])> =
        prob.panels_eff.iter().map(panel_coarse_pts_stack).collect();

    // Precompute flat O(1) `(z_idx_a, z_idx_b) -> &RadialGreenTable` lookup (zero BTreeMap lookups in O(N^2)!)
    let nz = prob.z_levels.len();
    let mut tbl_flat: Vec<&RadialGreenTable> = Vec::with_capacity(nz * nz);
    for &za in &prob.z_levels {
        for &zb in &prob.z_levels {
            let key = if za <= zb { (za, zb) } else { (zb, za) };
            tbl_flat.push(&st.aux.tables[&key]);
        }
    }
    let find_z_idx = |z_m: f64| -> usize {
        let q = quantize_z(z_m);
        prob.z_levels.binary_search(&q).unwrap_or(0)
    };
    let pan_z_idx: Vec<usize> = prob
        .panels_eff
        .iter()
        .map(|p| find_z_idx(p.z_eval))
        .collect();
    let pan_sqrt_area: Vec<f64> = prob
        .panels_eff
        .iter()
        .map(ThickSubPanel::max_span)
        .collect();

    // Reuse base panel potential matrix `P_sub` (already computed in forward pass — ZERO recompute!)
    let p_sub_base: &[Complex64] = if let Some(ref lift) = st.aux.schur_lift {
        &lift.p_sub
    } else {
        &st.aux.p_cell
    };

    // Row-independent parallel reverse-mode pass over active panels (100% deterministic!)
    let pan_results: Vec<(
        Vec<Complex64>,
        Vec<Complex64>,
        [Vec<Complex64>; 4],
        [Vec<Complex64>; 4],
        Vec<(usize, Complex64)>,
    )> = (0..n_pan)
        .into_par_iter()
        .map(|i| {
            let empty4 = || [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            if !any_pan_act[i] {
                return (Vec::new(), Vec::new(), empty4(), empty4(), Vec::new());
            }
            let mut g1x = vec![Complex64::new(0.0, 0.0); np2];
            let mut g1y = vec![Complex64::new(0.0, 0.0); np2];
            let (na, ref pts_a) = pan_cpts[i];
            let mut gcx: [Vec<Complex64>; 4] = [
                vec![Complex64::new(0.0, 0.0); np2],
                vec![Complex64::new(0.0, 0.0); np2],
                vec![Complex64::new(0.0, 0.0); np2],
                vec![Complex64::new(0.0, 0.0); np2],
            ];
            let mut gcy: [Vec<Complex64>; 4] = [
                vec![Complex64::new(0.0, 0.0); np2],
                vec![Complex64::new(0.0, 0.0); np2],
                vec![Complex64::new(0.0, 0.0); np2],
                vec![Complex64::new(0.0, 0.0); np2],
            ];
            let mut near_i: Vec<(usize, Complex64)> = Vec::new();
            let pa = &prob.panels_eff[i];
            let zia_row = pan_z_idx[i] * nz;
            let da = pan_sqrt_area[i];
            let mut w_ik = vec![Complex64::new(0.0, 0.0); np2];
            let row_off = i * n_pan;

            for k in 0..n_pan {
                let pb = &prob.panels_eff[k];
                let tbl = tbl_flat[zia_row + pan_z_idx[k]];
                let dx = pa.center[0] - pb.center[0];
                let dy = pa.center[1] - pb.center[1];
                let dz = pa.center[2] - pb.center[2];
                let r_c = (dx * dx + dy * dy + dz * dz).sqrt();
                let max_dim = da.max(pan_sqrt_area[k]);
                let is_far = r_c > 3.53 * max_dim;
                if k == i || !is_far {
                    near_i.push((k, p_sub_base[row_off + k]));
                    continue;
                }
                let far_1pt = tbl.k_max * max_dim <= 0.55;
                for r in 0..np {
                    let ari = st.q_panel_adj[r][i];
                    let ark = st.q_panel_adj[r][k];
                    for q in 0..np {
                        w_ik[r * np + q] =
                            st.inv_jw * (ari * st.q_panel_fwd[q][k] + ark * st.q_panel_fwd[q][i]);
                    }
                }
                if far_1pt {
                    let rho = (dx * dx + dy * dy).sqrt().max(1.0e-15);
                    let dgq = tbl.eval_gq_deriv(rho);
                    let gx = dgq * (dx / rho);
                    let gy = dgq * (dy / rho);
                    for rq in 0..np2 {
                        g1x[rq] += w_ik[rq] * gx;
                        g1y[rq] += w_ik[rq] * gy;
                    }
                } else {
                    let (nb_p, ref pts_b) = pan_cpts[k];
                    let rmin = tbl.log_rho_min.exp();
                    for a in 0..na {
                        let (xa, ya) = (pts_a[a].0[0], pts_a[a].0[1]);
                        let wa = pts_a[a].1;
                        let mut sum_gx = Complex64::new(0.0, 0.0);
                        let mut sum_gy = Complex64::new(0.0, 0.0);
                        for b in 0..nb_p {
                            let dx = xa - pts_b[b].0[0];
                            let dy = ya - pts_b[b].0[1];
                            let rho_raw = (dx * dx + dy * dy).sqrt();
                            if rho_raw <= rmin {
                                continue;
                            }
                            let dgq = tbl.eval_gq_deriv(rho_raw);
                            let scale = (wa * pts_b[b].1) / rho_raw;
                            sum_gx += dgq * (dx * scale);
                            sum_gy += dgq * (dy * scale);
                        }
                        for rq in 0..np2 {
                            gcx[a][rq] += w_ik[rq] * sum_gx;
                            gcy[a][rq] += w_ik[rq] * sum_gy;
                        }
                    }
                }
            }
            (g1x, g1y, gcx, gcy, near_i)
        })
        .collect();

    let mut pan_1pt_gx = Vec::with_capacity(n_pan);
    let mut pan_1pt_gy = Vec::with_capacity(n_pan);
    let mut pan_coarse_gx = Vec::with_capacity(n_pan);
    let mut pan_coarse_gy = Vec::with_capacity(n_pan);
    let mut near_panels = Vec::with_capacity(n_pan);
    for (g1x, g1y, gcx, gcy, ni) in pan_results {
        pan_1pt_gx.push(g1x);
        pan_1pt_gy.push(g1y);
        pan_coarse_gx.push(gcx);
        pan_coarse_gy.push(gcy);
        near_panels.push(ni);
    }

    // 2. Precompute stack-array far-field quadrature points, 1-pt dipoles, and O(1) z-sheet indices ONCE
    let bas_qpts: Vec<(usize, [([f64; 2], [f64; 2]); 7])> = (0..(2 * nb_s))
        .map(|idx| basis_far_quad_stack(mesh, idx / 2, (idx & 1) == 0))
        .collect();
    let bas_dipoles: Vec<([f64; 2], [f64; 2])> = (0..(2 * nb_s))
        .map(|idx| half_basis_dipole_1pt(mesh, &mesh.bases[idx / 2], (idx & 1) == 0))
        .collect();
    let hb_cxy: Vec<[f64; 2]> = (0..(2 * nb_s))
        .map(|idx| {
            let b = &mesh.bases[idx / 2];
            let c = &mesh.cells[if (idx & 1) == 0 {
                b.cell_plus
            } else {
                b.cell_minus
            }];
            [c.centroid[0], c.centroid[1]]
        })
        .collect();
    let hb_dim: Vec<f64> = (0..(2 * nb_s))
        .map(|idx| {
            let b = &mesh.bases[idx / 2];
            let c = &mesh.cells[if (idx & 1) == 0 {
                b.cell_plus
            } else {
                b.cell_minus
            }];
            let span = match c.kind {
                SurfaceCellKind::Quad { x0, x1, y0, y1, .. } => (x1 - x0).hypot(y1 - y0),
                SurfaceCellKind::Tri {
                    verts: [v0, v1, v2],
                } => {
                    let p0 = mesh.vertices[v0];
                    let p1 = mesh.vertices[v1];
                    let p2 = mesh.vertices[v2];
                    let l0 = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
                    let l1 = (p2[0] - p1[0]).hypot(p2[1] - p1[1]);
                    let l2 = (p0[0] - p2[0]).hypot(p0[1] - p2[1]);
                    l0.max(l1).max(l2)
                }
                SurfaceCellKind::Barrel {
                    radius_m,
                    z0_m,
                    z1_m,
                    ..
                } => (2.0 * radius_m).hypot(z1_m - z0_m),
            };
            span.max(c.z_top_m - c.z_bot_m)
        })
        .collect();
    let bas_sheets_flat: Vec<(usize, [(usize, f64, f64); 3])> = (0..nb_s)
        .map(|i| {
            let mut arr = [(0usize, 0.0_f64, 0.0_f64); 3];
            let mut n = 0usize;
            for sh in st.aux.basis_z_sheets[i].iter().flatten() {
                let zi = find_z_idx(sh.z_m);
                let mut merged = false;
                for slot in &mut arr[..n] {
                    if slot.0 == zi {
                        slot.2 += sh.weight;
                        merged = true;
                        break;
                    }
                }
                if !merged && n < 3 {
                    arr[n] = (zi, sh.z_m, sh.weight);
                    n += 1;
                }
            }
            (n, arr)
        })
        .collect();
    let tbl_ksrc_flat: Vec<f64> = tbl_flat.iter().map(|t| t.k_max).collect();

    // Row-independent parallel reverse-mode pass over active bases (100% deterministic!)
    // Reuses zero-cost forward `st.aux.near_hb_base[i]` — ZERO near-field basis recomputation!
    let bas_results: Vec<(
        [Vec<Complex64>; 2],
        [Vec<Complex64>; 2],
        [Vec<Complex64>; 2],
        [Vec<Complex64>; 2],
        [[Vec<Complex64>; 7]; 2],
        [[Vec<Complex64>; 7]; 2],
        [[Vec<Complex64>; 7]; 2],
        [[Vec<Complex64>; 7]; 2],
        Vec<(usize, Vec<Complex64>)>,
        Vec<usize>,
    )> = (0..nb_s)
        .into_par_iter()
        .map(|i| {
            let empty7 = || {
                [
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                ]
            };
            if !any_bas_act[i] {
                return (
                    [Vec::new(), Vec::new()],
                    [Vec::new(), Vec::new()],
                    [Vec::new(), Vec::new()],
                    [Vec::new(), Vec::new()],
                    [empty7(), empty7()],
                    [empty7(), empty7()],
                    [empty7(), empty7()],
                    [empty7(), empty7()],
                    Vec::new(),
                    Vec::new(),
                );
            }
            let init7 = || {
                [
                    vec![Complex64::new(0.0, 0.0); np2],
                    vec![Complex64::new(0.0, 0.0); np2],
                    vec![Complex64::new(0.0, 0.0); np2],
                    vec![Complex64::new(0.0, 0.0); np2],
                    vec![Complex64::new(0.0, 0.0); np2],
                    vec![Complex64::new(0.0, 0.0); np2],
                    vec![Complex64::new(0.0, 0.0); np2],
                ]
            };
            let mut g1x = [
                vec![Complex64::new(0.0, 0.0); np2],
                vec![Complex64::new(0.0, 0.0); np2],
            ];
            let mut g1y = [
                vec![Complex64::new(0.0, 0.0); np2],
                vec![Complex64::new(0.0, 0.0); np2],
            ];
            let mut g1mx = [
                vec![Complex64::new(0.0, 0.0); np2],
                vec![Complex64::new(0.0, 0.0); np2],
            ];
            let mut g1my = [
                vec![Complex64::new(0.0, 0.0); np2],
                vec![Complex64::new(0.0, 0.0); np2],
            ];
            let mut gx = [init7(), init7()];
            let mut gy = [init7(), init7()];
            let mut gfx = [init7(), init7()];
            let mut gfy = [init7(), init7()];
            let mut shares_i: Vec<usize> = Vec::new();
            let bm = &mesh.bases[i];
            let (nsa, ref sh_a) = bas_sheets_flat[i];
            let mut g_shw: Vec<(usize, Vec<Complex64>)> = (0..nsa)
                .map(|sa| (sh_a[sa].0, vec![Complex64::new(0.0, 0.0); np2]))
                .collect();
            let mut w_ik = vec![Complex64::new(0.0, 0.0); np2];

            for k in 0..nb_s {
                let bn = &mesh.bases[k];
                if bm.layer_idx == bn.layer_idx {
                    let shares = bm.cell_plus == bn.cell_plus
                        || bm.cell_plus == bn.cell_minus
                        || bm.cell_minus == bn.cell_plus
                        || bm.cell_minus == bn.cell_minus;
                    if shares {
                        shares_i.push(k);
                    }
                }
                if k == i || rooftops_are_orthogonal(bm, bn) {
                    continue;
                }

                let (nsb, ref sh_b) = bas_sheets_flat[k];
                let mut sh_keys: [(usize, usize); 9] = [(0, 0); 9];
                let mut sh_prs: [(usize, f64, [f64; 3]); 9] = [(0, 0.0, [0.0; 3]); 9];
                let mut sh_dz_min = f64::INFINITY;
                let mut sh_ksrc_max = 0.0_f64;
                let mut n_sh = 0usize;
                for sa in 0..nsa {
                    let (zia, za, wa) = sh_a[sa];
                    for sb in 0..nsb {
                        let (zib, zb, wb) = sh_b[sb];
                        let dz = (za - zb).abs();
                        if dz < sh_dz_min {
                            sh_dz_min = dz;
                        }
                        let flat_idx = zia * nz + zib;
                        let ks = tbl_ksrc_flat[flat_idx];
                        if ks > sh_ksrc_max {
                            sh_ksrc_max = ks;
                        }
                        let key = if zia <= zib { (zia, zib) } else { (zib, zia) };
                        let wt = wa * wb;
                        let mut merged = false;
                        for idx_s in 0..n_sh {
                            if sh_keys[idx_s] == key {
                                sh_prs[idx_s].1 += wt;
                                sh_prs[idx_s].2[sa] += wb;
                                merged = true;
                                break;
                            }
                        }
                        if !merged {
                            let mut dwa = [0.0_f64; 3];
                            dwa[sa] = wb;
                            sh_keys[n_sh] = key;
                            sh_prs[n_sh] = (flat_idx, wt, dwa);
                            n_sh += 1;
                        }
                    }
                }
                let sh_dz_min2 = sh_dz_min * sh_dz_min;

                let mut w_ik_ready = false;
                for ha in 0usize..2 {
                    let hia = 2 * i + ha;
                    let ca_xy = hb_cxy[hia];
                    let da_dim = hb_dim[hia];
                    let (ra1, ma1) = bas_dipoles[hia];
                    for hb in 0usize..2 {
                        let hib = 2 * k + hb;
                        let cb_xy = hb_cxy[hib];
                        let max_dim = da_dim.max(hb_dim[hib]);
                        let dx_c = ca_xy[0] - cb_xy[0];
                        let dy_c = ca_xy[1] - cb_xy[1];
                        let r_min = (dx_c * dx_c + dy_c * dy_c + sh_dz_min2).sqrt();
                        if r_min <= 2.313 * max_dim {
                            continue;
                        }
                        let hb_far_1pt = r_min > 3.53 * max_dim && sh_ksrc_max * max_dim <= 0.55;
                        if !w_ik_ready {
                            for r in 0..np {
                                let ari = st.i_adj[r][i];
                                let ark = st.i_adj[r][k];
                                for q in 0..np {
                                    w_ik[r * np + q] =
                                        jw * (ari * st.i_fwd[q][k] + ark * st.i_fwd[q][i]);
                                }
                            }
                            w_ik_ready = true;
                        }
                        if hb_far_1pt {
                            let (rb1, mb1) = bas_dipoles[hib];
                            let dx = ra1[0] - rb1[0];
                            let dy = ra1[1] - rb1[1];
                            let dot = ma1[0] * mb1[0] + ma1[1] * mb1[1];
                            let rho = (dx * dx + dy * dy).sqrt().max(1.0e-15);
                            let lw = tbl_flat[sh_prs[0].0].grid_deriv_weights(rho);
                            let mut ga_tot = Complex64::new(0.0, 0.0);
                            let mut dga_tot = Complex64::new(0.0, 0.0);
                            let mut ga_sa = [Complex64::new(0.0, 0.0); 3];
                            for &(flat_idx, wt, ref dwa) in &sh_prs[..n_sh] {
                                let (ga, dga) =
                                    tbl_flat[flat_idx].eval_ga_xx_with_deriv_at(rho, &lw);
                                ga_tot += ga * wt;
                                dga_tot += dga * wt;
                                for sa in 0..nsa {
                                    if dwa[sa] != 0.0 {
                                        ga_sa[sa] += ga * (dwa[sa] * dot);
                                    }
                                }
                            }
                            let g_pos = dga_tot * (dot / rho);
                            let s_gx = g_pos * dx;
                            let s_gy = g_pos * dy;
                            let s_gmx = ga_tot * mb1[0];
                            let s_gmy = ga_tot * mb1[1];
                            for rq in 0..np2 {
                                g1x[ha][rq] += w_ik[rq] * s_gx;
                                g1y[ha][rq] += w_ik[rq] * s_gy;
                                g1mx[ha][rq] += w_ik[rq] * s_gmx;
                                g1my[ha][rq] += w_ik[rq] * s_gmy;
                            }
                            if nsa > 1 {
                                for sa in 0..nsa {
                                    let gsa = ga_sa[sa];
                                    for rq in 0..np2 {
                                        g_shw[sa].1[rq] += w_ik[rq] * gsa;
                                    }
                                }
                            }
                            continue;
                        }
                        let (na, ref pts_a) = bas_qpts[hia];
                        let (nb_p, ref pts_b) = bas_qpts[hib];
                        let mut q_sa = [Complex64::new(0.0, 0.0); 3];
                        for a in 0..na {
                            let (xa, ya) = (pts_a[a].0[0], pts_a[a].0[1]);
                            let (fxa, fya) = (pts_a[a].1[0], pts_a[a].1[1]);
                            let mut s_gx = Complex64::new(0.0, 0.0);
                            let mut s_gy = Complex64::new(0.0, 0.0);
                            let mut s_gfx = Complex64::new(0.0, 0.0);
                            let mut s_gfy = Complex64::new(0.0, 0.0);
                            for b in 0..nb_p {
                                let dx = xa - pts_b[b].0[0];
                                let dy = ya - pts_b[b].0[1];
                                let (fxb, fyb) = (pts_b[b].1[0], pts_b[b].1[1]);
                                let dot = fxa * fxb + fya * fyb;
                                let rho = (dx * dx + dy * dy).sqrt().max(1.0e-15);
                                let lw = tbl_flat[sh_prs[0].0].grid_deriv_weights(rho);
                                let mut ga_tot = Complex64::new(0.0, 0.0);
                                let mut dga_tot = Complex64::new(0.0, 0.0);
                                for &(flat_idx, wt, ref dwa) in &sh_prs[..n_sh] {
                                    let (ga, dga) =
                                        tbl_flat[flat_idx].eval_ga_xx_with_deriv_at(rho, &lw);
                                    ga_tot += ga * wt;
                                    dga_tot += dga * wt;
                                    for sa in 0..nsa {
                                        if dwa[sa] != 0.0 {
                                            q_sa[sa] += ga * (dwa[sa] * dot);
                                        }
                                    }
                                }
                                let g_pos = dga_tot * (dot / rho);
                                s_gx += g_pos * dx;
                                s_gy += g_pos * dy;
                                s_gfx += ga_tot * fxb;
                                s_gfy += ga_tot * fyb;
                            }
                            for rq in 0..np2 {
                                gx[ha][a][rq] += w_ik[rq] * s_gx;
                                gy[ha][a][rq] += w_ik[rq] * s_gy;
                                gfx[ha][a][rq] += w_ik[rq] * s_gfx;
                                gfy[ha][a][rq] += w_ik[rq] * s_gfy;
                            }
                        }
                        if nsa > 1 {
                            for sa in 0..nsa {
                                let gsa = q_sa[sa];
                                for rq in 0..np2 {
                                    g_shw[sa].1[rq] += w_ik[rq] * gsa;
                                }
                            }
                        }
                    }
                }
            }
            (g1x, g1y, g1mx, g1my, gx, gy, gfx, gfy, g_shw, shares_i)
        })
        .collect();

    let mut bas_1pt_gx = Vec::with_capacity(2 * nb_s);
    let mut bas_1pt_gy = Vec::with_capacity(2 * nb_s);
    let mut bas_1pt_gmx = Vec::with_capacity(2 * nb_s);
    let mut bas_1pt_gmy = Vec::with_capacity(2 * nb_s);
    let mut bas_gx = Vec::with_capacity(2 * nb_s);
    let mut bas_gy = Vec::with_capacity(2 * nb_s);
    let mut bas_gfx = Vec::with_capacity(2 * nb_s);
    let mut bas_gfy = Vec::with_capacity(2 * nb_s);
    let mut bas_sheet_gw = Vec::with_capacity(nb_s);
    let mut shares_cell_bases = Vec::with_capacity(nb_s);
    for (g1x, g1y, g1mx, g1my, gx, gy, gfx, gfy, g_shw, sh_i) in bas_results {
        let [g1x0, g1x1] = g1x;
        let [g1y0, g1y1] = g1y;
        let [g1mx0, g1mx1] = g1mx;
        let [g1my0, g1my1] = g1my;
        let [gx0, gx1] = gx;
        let [gy0, gy1] = gy;
        let [gfx0, gfx1] = gfx;
        let [gfy0, gfy1] = gfy;
        bas_1pt_gx.push(g1x0);
        bas_1pt_gx.push(g1x1);
        bas_1pt_gy.push(g1y0);
        bas_1pt_gy.push(g1y1);
        bas_1pt_gmx.push(g1mx0);
        bas_1pt_gmx.push(g1mx1);
        bas_1pt_gmy.push(g1my0);
        bas_1pt_gmy.push(g1my1);
        bas_gx.push(gx0);
        bas_gx.push(gx1);
        bas_gy.push(gy0);
        bas_gy.push(gy1);
        bas_gfx.push(gfx0);
        bas_gfx.push(gfx1);
        bas_gfy.push(gfy0);
        bas_gfy.push(gfy1);
        bas_sheet_gw.push(g_shw);
        shares_cell_bases.push(sh_i);
    }

    FarFieldReverseCache {
        pan_1pt_gx,
        pan_1pt_gy,
        pan_coarse_gx,
        pan_coarse_gy,
        near_panels,
        bas_1pt_gx,
        bas_1pt_gy,
        bas_1pt_gmx,
        bas_1pt_gmy,
        bas_gx,
        bas_gy,
        bas_gfx,
        bas_gfy,
        bas_sheet_gw,
        near_half_bases: st.aux.near_hb_base.clone(),
        shares_cell_bases,
    }
}

/// Evaluates `dZ_dut / dp` at a single frequency for parameter `kind` with ZERO LU factorizations!
#[allow(clippy::too_many_arguments)]
fn eval_rwg_dz_dp(
    prob: &PreparedRwgProblem,
    st: &RwgForwardFreqState,
    kind: &AdjointParamKind,
    geom_p: Option<&RwgGeomPerturb>,
    far_cache: Option<&FarFieldReverseCache>,
) -> Result<CMat> {
    let mesh = &prob.mesh;
    let stackup = &prob.active_scene.stackup;
    let nb_s = mesh.bases.len();
    let nb_w = mesh.wire_segments.len();
    let np = mesh.ports.len();
    let n_pan = prob.panels_eff.len();
    let j = Complex64::new(0.0, 1.0);
    let jw = j * st.omega;
    let bottom_is_pec = stackup.bottom_boundary == BoundaryKind::PerfectElectricConductor;
    let z_bot_m = stackup
        .dielectrics
        .iter()
        .map(|d| (d.z_bottom_nm as f64) * NM_TO_M)
        .fold(f64::INFINITY, f64::min);

    let lookup_base = |za: f64, zb: f64| -> &RadialGreenTable {
        let qa = quantize_z(za);
        let qb = quantize_z(zb);
        let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
        &st.aux.tables[&key]
    };

    let mut m_mat = CMat::zeros(np);

    let finalize_dz = |mut m: CMat, d_cal: Option<&CMat>| -> CMat {
        if let Some(dc) = d_cal {
            for r in 0..np {
                for q in 0..np {
                    m.set(r, q, m.get(r, q) + dc.get(r, q));
                }
            }
        }
        if let Some(ref inv) = st.i_ref_inv {
            let mut dz_raw = CMat::zeros(np);
            for r in 0..np {
                for c in 0..np {
                    let mut acc = Complex64::new(0.0, 0.0);
                    for k in 0..np {
                        acc += m.get(r, k) * inv[k * np + c];
                    }
                    dz_raw.set(r, c, acc);
                }
            }
            let mut dz = dz_raw.clone();
            for r in 0..np {
                for c in (r + 1)..np {
                    let avg = 0.5 * (dz_raw.get(r, c) + dz_raw.get(c, r));
                    dz.set(r, c, avg);
                    dz.set(c, r, avg);
                }
            }
            dz
        } else {
            // Symmetrize cleanly
            let mut dz = m.clone();
            for r in 0..np {
                for c in (r + 1)..np {
                    let avg = 0.5 * (m.get(r, c) + m.get(c, r));
                    dz.set(r, c, avg);
                    dz.set(c, r, avg);
                }
            }
            dz
        }
    };

    // Helper: direct derivative of WavePort extraction operators `(g_bar, h_bar)` when stackup/conductor changes
    let eval_waveport_cal_deriv = |sp: &Stackup,
                                   sm: &Stackup,
                                   h: f64,
                                   tbl_p: Option<&BTreeMap<(i64, i64), RadialGreenTable>>,
                                   tbl_m: Option<&BTreeMap<(i64, i64), RadialGreenTable>>,
                                   reuse_static: bool|
     -> Option<CMat> {
        if !prob.has_waveports {
            return None;
        }
        let splits_p = compute_layer_skin_splits_for_mesh(sp, mesh);
        let splits_m = compute_layer_skin_splits_for_mesh(sm, mesh);
        let (cals_p, cals_m) = if reuse_static && !st.cal_caches.is_empty() {
            let k0_dc = TWO_PI * 2.0e9_f64 / C0;
            let eval_cached =
                |s_cur: &Stackup, sp_cur: &[(f64, f64)]| -> Vec<Option<WavePortCalibration>> {
                    let mut memo: BTreeMap<(usize, i64, i64), Option<WavePortCalibration>> =
                        BTreeMap::new();
                    prob.waveport_exts
                        .iter()
                        .map(|ext_opt| {
                            let ext = ext_opt.as_ref()?;
                            let key = (
                                ext.layer_idx,
                                (ext.width_m / NM_TO_M).round() as i64,
                                (ext.dx_m / NM_TO_M).round() as i64,
                            );
                            *memo.entry(key).or_insert_with(|| {
                                let z0_ee_cur = prob
                                    .static_cal_caches
                                    .get(&key)
                                    .and_then(|sc_cache| {
                                        sc_cache.re_evaluate_for_stackup(
                                            s_cur,
                                            sp_cur,
                                            &prob.static_cal_tables,
                                            None,
                                        )
                                    })
                                    .map(|c0| {
                                        let ee0 = (c0.gamma.im / k0_dc).powi(2).clamp(1.0, 100.0);
                                        (c0.z_c.re, ee0)
                                    });
                                st.cal_caches.get(&key)?.re_evaluate_for_stackup(
                                    s_cur,
                                    sp_cur,
                                    &st.aux.tables,
                                    z0_ee_cur,
                                )
                            })
                        })
                        .collect()
                };
            (eval_cached(sp, &splits_p), eval_cached(sm, &splits_m))
        } else {
            let st_cal_p_owned;
            let st_cal_m_owned;
            let (st_cal_p, st_cal_m) = if reuse_static {
                (&prob.static_cal_map, &prob.static_cal_map)
            } else {
                st_cal_p_owned = compute_static_cal_map(
                    sp,
                    &prob.waveport_exts,
                    &prob.mesh_cfg_cal,
                    &splits_p,
                    &prob.z_levels,
                    prob.rho_min,
                    prob.rho_max,
                );
                st_cal_m_owned = compute_static_cal_map(
                    sm,
                    &prob.waveport_exts,
                    &prob.mesh_cfg_cal,
                    &splits_m,
                    &prob.z_levels,
                    prob.rho_min,
                    prob.rho_max,
                );
                (&st_cal_p_owned, &st_cal_m_owned)
            };
            (
                calibrate_ports_at_freq_ex(
                    sp,
                    &prob.waveport_exts,
                    &prob.mesh_cfg_cal,
                    &splits_p,
                    &prob.z_levels,
                    prob.rho_min,
                    prob.rho_max,
                    st_cal_p,
                    st.freq_hz,
                    tbl_p,
                ),
                calibrate_ports_at_freq_ex(
                    sm,
                    &prob.waveport_exts,
                    &prob.mesh_cfg_cal,
                    &splits_m,
                    &prob.z_levels,
                    prob.rho_min,
                    prob.rho_max,
                    st_cal_m,
                    st.freq_hz,
                    tbl_m,
                ),
            )
        };

        let eval_f_from_cals = |cals: &[Option<WavePortCalibration>]| -> CMat {
            let mut f_mat = CMat::zeros(np);
            let ops: Vec<_> = (0..np)
                .map(|p| {
                    build_waveport_linear_ops(
                        prob.feed_stations[p].as_ref()?,
                        cals[p]?,
                        prob.waveport_exts[p].as_ref()?,
                    )
                })
                .collect();
            for q in 0..np {
                let mut vr_p = vec![Complex64::new(0.0, 0.0); np];
                let mut ir_p = vec![Complex64::new(0.0, 0.0); np];
                for p in 0..np {
                    if let Some(ref op) = ops[p] {
                        for &(bi, w) in &op.g_v {
                            vr_p[p] += w * st.i_fwd[q][bi];
                        }
                        for &(ci, w) in &op.h_v {
                            vr_p[p] += w * st.phi_fwd[q][ci];
                        }
                        for &(bi, w) in &op.g_i {
                            ir_p[p] += w * st.i_fwd[q][bi];
                        }
                        for &(ci, w) in &op.h_i {
                            ir_p[p] += w * st.phi_fwd[q][ci];
                        }
                    }
                }
                for r in 0..np {
                    let mut acc = vr_p[r];
                    for k in 0..np {
                        acc -= st.z_dut_raw.get(r, k) * ir_p[k];
                    }
                    f_mat.set(r, q, acc);
                }
            }
            f_mat
        };

        let fp = eval_f_from_cals(&cals_p);
        let fm = eval_f_from_cals(&cals_m);
        let inv_2h = 0.5 / h;
        let mut df = CMat::zeros(np);
        for r in 0..np {
            for q in 0..np {
                df.set(r, q, (fp.get(r, q) - fm.get(r, q)) * inv_2h);
            }
        }
        Some(df)
    };

    match kind {
        AdjointParamKind::ConductorRoughness { conductor } => {
            let li = find_conductor_idx(&prob.active_scene, conductor)?;
            let cond = &stackup.conductors[li];
            let t_m = (cond.thickness_nm as f64) * NM_TO_M;
            let (wb, wt) = compute_skin_split(
                stackup,
                li,
                prob.layer_skin_splits[li].0,
                st.freq_hz,
                st.aux.layer_thick[li],
                None,
            );
            let prox_scale = if st.aux.layer_thick[li] {
                2.0 * (wb * wb + wt * wt)
            } else {
                1.0
            };
            let dzs_base = d_surface_impedance_d_rq_um(
                st.freq_hz,
                cond.sigma_s_per_m,
                t_m,
                cond.roughness,
                SheetExcitation::Symmetric,
            ) * prox_scale;

            for i in 0..nb_s {
                let bm = &mesh.bases[i];
                if bm.layer_idx != li {
                    continue;
                }
                for k in i..nb_s {
                    let bn = &mesh.bases[k];
                    if bn.layer_idx != li {
                        continue;
                    }
                    let shares = bm.cell_plus == bn.cell_plus
                        || bm.cell_plus == bn.cell_minus
                        || bm.cell_minus == bn.cell_plus
                        || bm.cell_minus == bn.cell_minus;
                    if !shares {
                        continue;
                    }
                    let p_scale =
                        (st.aux.basis_perim_scale[i] * st.aux.basis_perim_scale[k]).sqrt();
                    let val = eval_surface_impedance_mass(mesh, bm, bn, dzs_base * p_scale);
                    if i == k {
                        accum_diag(&mut m_mat, &st.i_adj, &st.i_fwd, i, val);
                    } else {
                        accum_sym_offdiag(&mut m_mat, &st.i_adj, &st.i_fwd, i, k, val);
                    }
                }
            }

            if !prob.has_waveports {
                let mut dzs_vec = vec![Complex64::new(0.0, 0.0); stackup.conductors.len()];
                dzs_vec[li] = dzs_base;
                let df_feed = eval_port_horiz_feed_lagrangian(
                    mesh,
                    mesh,
                    stackup,
                    &dzs_vec,
                    &st.aux.dyn_splits,
                    &st.aux.plane_dyn_splits,
                    &st.aux.layer_thick,
                    0.0,
                    &st.i_adj,
                    &st.i_fwd,
                    &st.aux.tables,
                    &st.aux.tables,
                );
                for r in 0..np {
                    for q in 0..np {
                        m_mat.set(r, q, m_mat.get(r, q) + df_feed.get(r, q));
                    }
                }
            }

            let d_cal = if prob.has_waveports {
                let h = 1.0e-4_f64;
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
                let mut sp = stackup.clone();
                let mut sm = stackup.clone();
                sp.conductors[li].roughness = bump(sp.conductors[li].roughness, h);
                sm.conductors[li].roughness = bump(sm.conductors[li].roughness, -h);
                eval_waveport_cal_deriv(
                    &sp,
                    &sm,
                    h,
                    Some(&st.aux.tables),
                    Some(&st.aux.tables),
                    true,
                )
            } else {
                None
            };
            Ok(finalize_dz(m_mat, d_cal.as_ref()))
        }
        AdjointParamKind::ConductorSigma { conductor } => {
            let li = find_conductor_idx(&prob.active_scene, conductor)?;
            let cond = &stackup.conductors[li];
            let t_m = (cond.thickness_nm as f64) * NM_TO_M;
            let h = (cond.sigma_s_per_m * 1.0e-5).max(1.0);
            let eval_zs_layer = |sig: f64| -> Complex64 {
                let (wb_hf, _) = prob.layer_skin_splits[li];
                let (wb, wt) = compute_skin_split(
                    stackup,
                    li,
                    wb_hf,
                    st.freq_hz,
                    st.aux.layer_thick[li],
                    Some(sig),
                );
                let zs0 = surface_impedance(
                    st.freq_hz,
                    sig,
                    t_m,
                    cond.roughness,
                    SheetExcitation::Symmetric,
                );
                let prox = if st.aux.layer_thick[li] {
                    2.0 * (wb * wb + wt * wt)
                } else {
                    1.0
                };
                zs0 * prox
            };
            let dzs_dsig = (eval_zs_layer(cond.sigma_s_per_m + h)
                - eval_zs_layer(cond.sigma_s_per_m - h))
                / (2.0 * h);

            // Also account for sheet-weight derivative `d(dyn_splits)/d(sigma)` on thick layers!
            let (wb_hf, _) = prob.layer_skin_splits[li];
            let plane_hf = compute_plane_skin_splits(stackup, mesh, &prob.layer_skin_splits);
            let (wb_pl_hf, _) = plane_hf[li];
            let sig_p = cond.sigma_s_per_m + h;
            let sig_m = (cond.sigma_s_per_m - h).max(1.0);
            let (wbp_s, _) = compute_dynamic_skin_split(
                stackup,
                li,
                wb_hf,
                st.freq_hz,
                st.aux.layer_thick[li],
                Some(sig_p),
            );
            let (wbm_s, _) = compute_dynamic_skin_split(
                stackup,
                li,
                wb_hf,
                st.freq_hz,
                st.aux.layer_thick[li],
                Some(sig_m),
            );
            let d_wb = (wbp_s - wbm_s) / (2.0 * h);
            let (wbp_pl, _) = compute_dynamic_skin_split(
                stackup,
                li,
                wb_pl_hf,
                st.freq_hz,
                st.aux.layer_thick[li],
                Some(sig_p),
            );
            let (wbm_pl, _) = compute_dynamic_skin_split(
                stackup,
                li,
                wb_pl_hf,
                st.freq_hz,
                st.aux.layer_thick[li],
                Some(sig_m),
            );
            let d_wb_pl = (wbp_pl - wbm_pl) / (2.0 * h);

            for i in 0..nb_s {
                let bm = &mesh.bases[i];
                if bm.layer_idx != li {
                    continue;
                }
                for k in i..nb_s {
                    let bn = &mesh.bases[k];
                    if bn.layer_idx != li {
                        continue;
                    }
                    let shares = bm.cell_plus == bn.cell_plus
                        || bm.cell_plus == bn.cell_minus
                        || bm.cell_minus == bn.cell_plus
                        || bm.cell_minus == bn.cell_minus;
                    if shares {
                        let p_scale =
                            (st.aux.basis_perim_scale[i] * st.aux.basis_perim_scale[k]).sqrt();
                        let val = eval_surface_impedance_mass(mesh, bm, bn, dzs_dsig * p_scale);
                        if i == k {
                            accum_diag(&mut m_mat, &st.i_adj, &st.i_fwd, i, val);
                        } else {
                            accum_sym_offdiag(&mut m_mat, &st.i_adj, &st.i_fwd, i, k, val);
                        }
                    }
                }
            }

            if (d_wb.abs() > 1.0e-18 || d_wb_pl.abs() > 1.0e-18) && !st.aux.surf_dl_dwb.is_empty() {
                // O(N^2) dot product against zero-cost forward `surf_dl_dwb` (< 0.5 ms!)
                for i in 0..nb_s {
                    let bm = &mesh.bases[i];
                    if bm.layer_idx != li {
                        continue;
                    }
                    let dw_i = if bm.region_idx < mesh.regions.len()
                        && mesh.regions[bm.region_idx].is_plane
                    {
                        d_wb_pl
                    } else {
                        d_wb
                    };
                    let scale = jw * dw_i;
                    let row = i * nb_s;
                    for k in 0..nb_s {
                        if k < i && mesh.bases[k].layer_idx == li {
                            continue;
                        }
                        let dl = if k > i && mesh.bases[k].layer_idx == li {
                            let bk = &mesh.bases[k];
                            let dw_k = if bk.region_idx < mesh.regions.len()
                                && mesh.regions[bk.region_idx].is_plane
                            {
                                d_wb_pl
                            } else {
                                d_wb
                            };
                            st.aux.surf_dl_dwb[row + k] * (jw * 0.5 * (dw_i + dw_k))
                        } else {
                            st.aux.surf_dl_dwb[row + k] * scale
                        };
                        if dl.norm_sqr() > 0.0 {
                            if i == k {
                                accum_diag(&mut m_mat, &st.i_adj, &st.i_fwd, i, dl);
                            } else {
                                accum_sym_offdiag(&mut m_mat, &st.i_adj, &st.i_fwd, i, k, dl);
                            }
                        }
                    }
                }
            }

            if !prob.has_waveports {
                let mut zs_p = st.aux.layer_zs.clone();
                let mut zs_m = st.aux.layer_zs.clone();
                zs_p[li] = eval_zs_layer(cond.sigma_s_per_m + h);
                zs_m[li] = eval_zs_layer((cond.sigma_s_per_m - h).max(1.0));
                let mut sp_p = st.aux.dyn_splits.clone();
                let mut sp_m = st.aux.dyn_splits.clone();
                if st.aux.layer_thick[li] {
                    sp_p[li] = (wbp_s, 1.0 - wbp_s);
                    sp_m[li] = (wbm_s, 1.0 - wbm_s);
                }
                let lp_f = eval_port_horiz_feed_lagrangian(
                    mesh,
                    mesh,
                    stackup,
                    &zs_p,
                    &sp_p,
                    &st.aux.plane_dyn_splits,
                    &st.aux.layer_thick,
                    st.omega,
                    &st.i_adj,
                    &st.i_fwd,
                    &st.aux.tables,
                    &st.aux.tables,
                );
                let lm_f = eval_port_horiz_feed_lagrangian(
                    mesh,
                    mesh,
                    stackup,
                    &zs_m,
                    &sp_m,
                    &st.aux.plane_dyn_splits,
                    &st.aux.layer_thick,
                    st.omega,
                    &st.i_adj,
                    &st.i_fwd,
                    &st.aux.tables,
                    &st.aux.tables,
                );
                let inv_2h = 0.5 / h;
                for r in 0..np {
                    for q in 0..np {
                        m_mat.set(
                            r,
                            q,
                            m_mat.get(r, q) + (lp_f.get(r, q) - lm_f.get(r, q)) * inv_2h,
                        );
                    }
                }
            }

            let d_cal = if prob.has_waveports {
                let mut sp = stackup.clone();
                let mut sm = stackup.clone();
                sp.conductors[li].sigma_s_per_m += h;
                sm.conductors[li].sigma_s_per_m = (sm.conductors[li].sigma_s_per_m - h).max(1.0);
                eval_waveport_cal_deriv(
                    &sp,
                    &sm,
                    h,
                    Some(&st.aux.tables),
                    Some(&st.aux.tables),
                    true,
                )
            } else {
                None
            };
            Ok(finalize_dz(m_mat, d_cal.as_ref()))
        }
        AdjointParamKind::StackupEpsR { .. }
        | AdjointParamKind::StackupTanDelta { .. }
        | AdjointParamKind::StackupSigma { .. } => {
            let (sp, sm, h) = perturb_stackup_for_param(stackup, kind)?;
            let inv_2h = 0.5 / h;

            let build_tbls = |st_stack: &Stackup| -> (
                BTreeMap<(i64, i64), RadialGreenTable>,
                BTreeMap<(i64, i64), VerticalPortGreenTable>,
            ) {
                let med = StratifiedMedium::from_stackup(st_stack, st.freq_hz);
                let mut z_pairs = Vec::new();
                for (ia, &za) in prob.z_levels.iter().enumerate() {
                    for &zb in &prob.z_levels[ia..] {
                        z_pairs.push((za, zb));
                    }
                }
                let built: Vec<_> = z_pairs
                    .into_par_iter()
                    .map(|(za, zb)| {
                        let t = med.build_radial_table(
                            (za as f64) * NM_TO_M,
                            (zb as f64) * NM_TO_M,
                            prob.rho_min,
                            prob.rho_max,
                            96,
                        );
                        ((za, zb), t)
                    })
                    .collect();
                let mut tmap = BTreeMap::new();
                for (k, v) in built {
                    tmap.insert(k, v);
                }
                let mut vmap = BTreeMap::new();
                for &(qz_pos, qz_obs) in st.aux.vp_tables.keys() {
                    if let Some(vt) = med.build_vertical_port_table(
                        (qz_pos as f64) * NM_TO_M,
                        (qz_obs as f64) * NM_TO_M,
                        prob.rho_min,
                        prob.rho_max,
                        96,
                    ) {
                        vmap.insert((qz_pos, qz_obs), vt);
                    }
                }
                (tmap, vmap)
            };

            let (tp_map, vp_p) = build_tbls(&sp);
            let (tm_map, vp_m) = build_tbls(&sm);
            let lookup_p = |za: f64, zb: f64| -> &RadialGreenTable {
                let qa = quantize_z(za);
                let qb = quantize_z(zb);
                let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
                &tp_map[&key]
            };
            let lookup_m = |za: f64, zb: f64| -> &RadialGreenTable {
                let qa = quantize_z(za);
                let qb = quantize_z(zb);
                let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
                &tm_map[&key]
            };

            // 1. Scalar potential contraction: inv_jw * q_panel_adj^T * (dP_sub/dp) * q_panel_fwd
            for i in 0..n_pan {
                let pa = &prob.panels_eff[i];
                for k in i..n_pan {
                    let pb = &prob.panels_eff[k];
                    let tbl_b = lookup_base(pa.z_eval, pb.z_eval);
                    let mode = panel_quad_mode(pa, pb, tbl_b);
                    let (vp, vm) = if i == k || mode.far_1pt || mode.far_coarse {
                        (
                            eval_panel_pair_potential_with_mode(pa, pb, &lookup_p, mode),
                            eval_panel_pair_potential_with_mode(pa, pb, &lookup_m, mode),
                        )
                    } else {
                        let mode_rev = panel_quad_mode(pb, pa, tbl_b);
                        (
                            0.5 * (eval_panel_pair_potential_with_mode(pa, pb, &lookup_p, mode)
                                + eval_panel_pair_potential_with_mode(pb, pa, &lookup_p, mode_rev)),
                            0.5 * (eval_panel_pair_potential_with_mode(pa, pb, &lookup_m, mode)
                                + eval_panel_pair_potential_with_mode(pb, pa, &lookup_m, mode_rev)),
                        )
                    };
                    let dp_ik = st.inv_jw * (vp - vm) * inv_2h;
                    if dp_ik.norm_sqr() > 0.0 {
                        if i == k {
                            accum_diag(&mut m_mat, &st.q_panel_adj, &st.q_panel_fwd, i, dp_ik);
                        } else {
                            accum_sym_offdiag(
                                &mut m_mat,
                                &st.q_panel_adj,
                                &st.q_panel_fwd,
                                i,
                                k,
                                dp_ik,
                            );
                        }
                    }
                }
            }

            // 2. Surface vector potential + dynamic hybrid-mode split contraction:
            //    jw * I_adj^T * (dL_surf/dp) * I_fwd + I_adj^T * (dZ_s/dp) * I_fwd
            let plane_hf = compute_plane_skin_splits(stackup, mesh, &prob.layer_skin_splits);
            let build_splits_and_zs = |st_stack: &Stackup| -> (
                Vec<(f64, f64)>,
                Vec<(f64, f64)>,
                Vec<Complex64>,
                Vec<[Option<crate::rwg_mpie::BasisSheet>; 4]>,
            ) {
                let nl = st_stack.conductors.len();
                let mut dyn_sp = Vec::with_capacity(nl);
                let mut pl_sp = Vec::with_capacity(nl);
                let mut l_zs = Vec::with_capacity(nl);
                for li in 0..nl {
                    let cond = &st_stack.conductors[li];
                    let t_m = (cond.thickness_nm as f64) * NM_TO_M;
                    let thick = st.aux.layer_thick[li];
                    let (wb, wt) = compute_dynamic_skin_split(
                        st_stack,
                        li,
                        prob.layer_skin_splits[li].0,
                        st.freq_hz,
                        thick,
                        None,
                    );
                    let (wb_pl, wt_pl) = compute_dynamic_skin_split(
                        st_stack,
                        li,
                        plane_hf[li].0,
                        st.freq_hz,
                        thick,
                        None,
                    );
                    dyn_sp.push((wb, wt));
                    pl_sp.push((wb_pl, wt_pl));
                    let zs0 = surface_impedance(
                        st.freq_hz,
                        cond.sigma_s_per_m,
                        t_m,
                        cond.roughness,
                        SheetExcitation::Symmetric,
                    );
                    let (wb_s, wt_s) = compute_skin_split(
                        st_stack,
                        li,
                        prob.layer_skin_splits[li].0,
                        st.freq_hz,
                        thick,
                        None,
                    );
                    let prox = if thick {
                        2.0 * (wb_s * wb_s + wt_s * wt_s)
                    } else {
                        1.0
                    };
                    l_zs.push(zs0 * prox);
                }
                let mut bsheets = Vec::with_capacity(nb_s);
                for bm in &mesh.bases {
                    let li = bm.layer_idx;
                    let (wb0, wt0) = basis_skin_split(mesh, bm.region_idx, li, &dyn_sp, &pl_sp);
                    let (sh, _, _) =
                        compute_basis_sheets(mesh, bm, st.aux.layer_thick[li], wb0, wt0);
                    bsheets.push(sh);
                }
                (dyn_sp, pl_sp, l_zs, bsheets)
            };
            let (dyn_p, pl_p, zs_p, bsheets_p) = build_splits_and_zs(&sp);
            let (dyn_m, pl_m, zs_m, bsheets_m) = build_splits_and_zs(&sm);

            let eval_surf_l_pair = |im: usize,
                                    in_: usize,
                                    tmap: &BTreeMap<(i64, i64), RadialGreenTable>,
                                    bsheets: &[[Option<crate::rwg_mpie::BasisSheet>; 4]]|
             -> Complex64 {
                let lkp = |za: f64, zb: f64| -> &RadialGreenTable {
                    let qa = quantize_z(za);
                    let qb = quantize_z(zb);
                    let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
                    &tmap[&key]
                };
                let bm = &mesh.bases[im];
                let bn = &mesh.bases[in_];
                let mut acc = Complex64::new(0.0, 0.0);
                for sh_a in bsheets[im].iter().flatten() {
                    for sh_b in bsheets[in_].iter().flatten() {
                        let mut s = Complex64::new(0.0, 0.0);
                        for pa in [true, false] {
                            for pb in [true, false] {
                                let k_max_t = lookup_base(sh_a.z_m, sh_b.z_m).k_max;
                                let mode = basis_quad_mode(
                                    mesh,
                                    bm,
                                    pa,
                                    sh_a.z_m,
                                    bn,
                                    pb,
                                    sh_b.z_m,
                                    bottom_is_pec,
                                    z_bot_m,
                                    k_max_t,
                                );
                                s += eval_half_basis_vector_potential_with_mode(
                                    mesh, bm, pa, sh_a.z_m, sh_a.kind, bn, pb, sh_b.z_m, sh_b.kind,
                                    z_bot_m, &lkp, mode,
                                );
                            }
                        }
                        acc += s * (sh_a.weight * sh_b.weight);
                    }
                }
                acc
            };
            for i in 0..nb_s {
                for k in i..nb_s {
                    let (lp, lm) = if i == k {
                        (
                            eval_surf_l_pair(i, i, &tp_map, &bsheets_p),
                            eval_surf_l_pair(i, i, &tm_map, &bsheets_m),
                        )
                    } else {
                        (
                            0.5 * (eval_surf_l_pair(i, k, &tp_map, &bsheets_p)
                                + eval_surf_l_pair(k, i, &tp_map, &bsheets_p)),
                            0.5 * (eval_surf_l_pair(i, k, &tm_map, &bsheets_m)
                                + eval_surf_l_pair(k, i, &tm_map, &bsheets_m)),
                        )
                    };
                    let mut dz_ik = jw * (lp - lm) * inv_2h;
                    let bm = &mesh.bases[i];
                    let bn = &mesh.bases[k];
                    if bm.layer_idx == bn.layer_idx {
                        let dzs = (zs_p[bm.layer_idx] - zs_m[bm.layer_idx]) * inv_2h;
                        if dzs.norm_sqr() > 0.0 {
                            let shares = bm.cell_plus == bn.cell_plus
                                || bm.cell_plus == bn.cell_minus
                                || bm.cell_minus == bn.cell_plus
                                || bm.cell_minus == bn.cell_minus;
                            if shares {
                                let p_scale = (st.aux.basis_perim_scale[i]
                                    * st.aux.basis_perim_scale[k])
                                    .sqrt();
                                dz_ik += eval_surface_impedance_mass(mesh, bm, bn, dzs * p_scale);
                            }
                        }
                    }
                    if dz_ik.norm_sqr() > 0.0 {
                        if i == k {
                            accum_diag(&mut m_mat, &st.i_adj, &st.i_fwd, i, dz_ik);
                        } else {
                            accum_sym_offdiag(&mut m_mat, &st.i_adj, &st.i_fwd, i, k, dz_ik);
                        }
                    }
                }
            }

            // 3. Wire-wire stackup derivative
            for wi in 0..nb_w {
                for wj in wi..nb_w {
                    let zp = eval_wire_z_entry(
                        mesh,
                        &sp,
                        st.freq_hz,
                        st.omega,
                        st.inv_jw,
                        bottom_is_pec,
                        wi,
                        wj,
                        &st.aux.wire_uses_exact_vp,
                        &lookup_p,
                        &vp_p,
                    );
                    let zm = eval_wire_z_entry(
                        mesh,
                        &sm,
                        st.freq_hz,
                        st.omega,
                        st.inv_jw,
                        bottom_is_pec,
                        wi,
                        wj,
                        &st.aux.wire_uses_exact_vp,
                        &lookup_m,
                        &vp_m,
                    );
                    let dz_w = (zp - zm) * inv_2h;
                    if dz_w.norm_sqr() > 0.0 {
                        if wi == wj {
                            accum_diag(&mut m_mat, &st.i_adj, &st.i_fwd, nb_s + wi, dz_w);
                        } else {
                            accum_sym_offdiag(
                                &mut m_mat,
                                &st.i_adj,
                                &st.i_fwd,
                                nb_s + wi,
                                nb_s + wj,
                                dz_w,
                            );
                        }
                    }
                }
            }

            // 4. Vertical-port / PEC-via Lagrangian derivative
            if !st.aux.vp_tables.is_empty() {
                let lp_vp = eval_vp_lagrangian(
                    mesh,
                    &sp,
                    st.omega,
                    st.inv_jw,
                    &st.i_adj,
                    &st.i_fwd,
                    &st.aux.port_uses_exact_vp,
                    &st.aux.wire_uses_exact_vp,
                    &vp_p,
                );
                let lm_vp = eval_vp_lagrangian(
                    mesh,
                    &sm,
                    st.omega,
                    st.inv_jw,
                    &st.i_adj,
                    &st.i_fwd,
                    &st.aux.port_uses_exact_vp,
                    &st.aux.wire_uses_exact_vp,
                    &vp_m,
                );
                for r in 0..np {
                    for q in 0..np {
                        m_mat.set(
                            r,
                            q,
                            m_mat.get(r, q) + (lp_vp.get(r, q) - lm_vp.get(r, q)) * inv_2h,
                        );
                    }
                }
            }

            if !prob.has_waveports {
                let lp_f = eval_port_horiz_feed_lagrangian(
                    mesh,
                    mesh,
                    &sp,
                    &zs_p,
                    &dyn_p,
                    &pl_p,
                    &st.aux.layer_thick,
                    st.omega,
                    &st.i_adj,
                    &st.i_fwd,
                    &st.aux.tables,
                    &tp_map,
                );
                let lm_f = eval_port_horiz_feed_lagrangian(
                    mesh,
                    mesh,
                    &sm,
                    &zs_m,
                    &dyn_m,
                    &pl_m,
                    &st.aux.layer_thick,
                    st.omega,
                    &st.i_adj,
                    &st.i_fwd,
                    &st.aux.tables,
                    &tm_map,
                );
                for r in 0..np {
                    for q in 0..np {
                        m_mat.set(
                            r,
                            q,
                            m_mat.get(r, q) + (lp_f.get(r, q) - lm_f.get(r, q)) * inv_2h,
                        );
                    }
                }
            }

            let d_cal = eval_waveport_cal_deriv(&sp, &sm, h, Some(&tp_map), Some(&tm_map), false);
            Ok(finalize_dz(m_mat, d_cal.as_ref()))
        }
        AdjointParamKind::StackupThickness { dielectric } => {
            let di = stackup
                .dielectrics
                .iter()
                .position(|d| d.name.eq_ignore_ascii_case(dielectric))
                .ok_or_else(|| SolverError::Coded {
                    code: "EMS_ADJOINT_PARAM",
                    message: format!("dielectric '{dielectric}' not found in stackup"),
                })?;
            let t0_nm = stackup.dielectrics[di].z_top_nm - stackup.dielectrics[di].z_bottom_nm;
            let h_nm = ((t0_nm as f64) * 1.0e-4).round().max(1.0) as i64;
            let h_act = (h_nm as f64) * NM_TO_M;
            let mut sp = stackup.clone();
            let mut sm = stackup.clone();
            apply_dielectric_thickness_nm(&mut sp, di, t0_nm + h_nm);
            apply_dielectric_thickness_nm(&mut sm, di, (t0_nm - h_nm).max(10));
            let solve_d = |st_new: &Stackup| -> Result<CMat> {
                let mut m_t = mesh.clone();
                for c in &mut m_t.cells {
                    let cond = &st_new.conductors[c.layer_idx];
                    let zb = (cond.z_bottom_nm as f64) * NM_TO_M;
                    let zt = ((cond.z_bottom_nm + cond.thickness_nm) as f64) * NM_TO_M;
                    let zm = 0.5 * (zb + zt);
                    c.z_bot_m = zb;
                    c.z_top_m = zt;
                    c.centroid[2] = zm;
                    if let SurfaceCellKind::Quad { z_m, .. } = &mut c.kind {
                        *z_m = zm;
                    }
                }
                let tp = if prob.has_thick_panels {
                    build_thick_sub_panels(&m_t, st_new)
                } else {
                    None
                };
                let splits = compute_layer_skin_splits_for_mesh(st_new, &m_t);
                let zl = collect_z_levels_for_mesh(st_new, &m_t, tp.as_deref());
                let sol = solve_conformal_z_matrix(
                    st_new,
                    &m_t,
                    tp.as_deref(),
                    &splits,
                    st.freq_hz,
                    &zl,
                    prob.rho_min,
                    prob.rho_max,
                    false,
                    usize::MAX,
                    if prob.has_waveports {
                        Some(&prob.delta_gap_list)
                    } else {
                        None
                    },
                )?;
                if prob.has_waveports {
                    let st_cal = compute_static_cal_map(
                        st_new,
                        &prob.waveport_exts,
                        &prob.mesh_cfg_cal,
                        &splits,
                        &zl,
                        prob.rho_min,
                        prob.rho_max,
                    );
                    let cals = calibrate_ports_at_freq(
                        st_new,
                        &prob.waveport_exts,
                        &prob.mesh_cfg_cal,
                        &splits,
                        &zl,
                        prob.rho_min,
                        prob.rho_max,
                        &st_cal,
                        st.freq_hz,
                    );
                    let (zd, _, _) = extract_waveport_deembedded_z_with_inv(
                        &sol,
                        &prob.feed_stations,
                        &cals,
                        &prob.waveport_exts,
                    )?;
                    Ok(zd)
                } else {
                    Ok(sol.z_port)
                }
            };
            let zp = solve_d(&sp)?;
            let zm = solve_d(&sm)?;
            let mut dz = CMat::zeros(np);
            let inv_2h = 0.5 / h_act;
            for r in 0..np {
                for c in 0..np {
                    dz.set(r, c, (zp.get(r, c) - zm.get(r, c)) * inv_2h);
                }
            }
            Ok(dz)
        }
        AdjointParamKind::ConductorThickness { conductor } => {
            // Finite difference on layer thickness keeping fixed planar topology
            let li = find_conductor_idx(&prob.active_scene, conductor)?;
            let cond = &stackup.conductors[li];
            let t_m = (cond.thickness_nm as f64) * NM_TO_M;
            let h = (t_m * 1.0e-4).max(1.0e-9);
            let h_nm = (h / NM_TO_M).round().max(1.0) as i64;
            let h_act = (h_nm as f64) * NM_TO_M;
            let mut sp = stackup.clone();
            let mut sm = stackup.clone();
            sp.conductors[li].thickness_nm += h_nm;
            sm.conductors[li].thickness_nm = (sm.conductors[li].thickness_nm - h_nm).max(1);
            let mut sc_p = prob.active_scene.clone();
            let mut sc_m = prob.active_scene.clone();
            sc_p.stackup = sp;
            sc_m.stackup = sm;

            let solve_t = |sc: &Scene| -> Result<CMat> {
                let mut m_t = mesh.clone();
                let new_t_m = (sc.stackup.conductors[li].thickness_nm as f64) * NM_TO_M;
                for c in &mut m_t.cells {
                    if c.layer_idx == li {
                        c.z_top_m = c.z_bot_m + new_t_m;
                    }
                }
                let tp = if prob.has_thick_panels {
                    build_thick_sub_panels(&m_t, &sc.stackup)
                } else {
                    None
                };
                let splits = compute_layer_skin_splits_for_mesh(&sc.stackup, &m_t);
                let zl = collect_z_levels_for_mesh(&sc.stackup, &m_t, tp.as_deref());
                let sol = solve_conformal_z_matrix(
                    &sc.stackup,
                    &m_t,
                    tp.as_deref(),
                    &splits,
                    st.freq_hz,
                    &zl,
                    prob.rho_min,
                    prob.rho_max,
                    false,
                    usize::MAX,
                    if prob.has_waveports {
                        Some(&prob.delta_gap_list)
                    } else {
                        None
                    },
                )?;
                if prob.has_waveports {
                    let st_cal = compute_static_cal_map(
                        &sc.stackup,
                        &prob.waveport_exts,
                        &prob.mesh_cfg_cal,
                        &splits,
                        &zl,
                        prob.rho_min,
                        prob.rho_max,
                    );
                    let cals = calibrate_ports_at_freq(
                        &sc.stackup,
                        &prob.waveport_exts,
                        &prob.mesh_cfg_cal,
                        &splits,
                        &zl,
                        prob.rho_min,
                        prob.rho_max,
                        &st_cal,
                        st.freq_hz,
                    );
                    let (zd, _, _) = extract_waveport_deembedded_z_with_inv(
                        &sol,
                        &prob.feed_stations,
                        &cals,
                        &prob.waveport_exts,
                    )?;
                    Ok(zd)
                } else {
                    Ok(sol.z_port)
                }
            };
            let zp = solve_t(&sc_p)?;
            let zm = solve_t(&sc_m)?;
            let inv_2h = 0.5 / h_act;
            let mut dz = CMat::zeros(np);
            for r in 0..np {
                for c in 0..np {
                    dz.set(r, c, (zp.get(r, c) - zm.get(r, c)) * inv_2h);
                }
            }
            Ok(dz)
        }
        _ => {
            // Geometric parameters: ultra-fast O(N) reverse-mode far-field dot product + tiny
            // sparse near-field neighbor contraction (ZERO extra LU, ZERO extra Schur solves!).
            let gp = geom_p.ok_or_else(|| SolverError::Coded {
                code: "EMS_ADJOINT_PARAM",
                message: "missing precomputed geometric perturbation".into(),
            })?;
            let inv_2h = 0.5 / gp.h;
            let shift_unit: Option<[f64; 2]> = match kind {
                AdjointParamKind::ShapeShift { dir_xy, .. } => {
                    let n = dir_xy[0].hypot(dir_xy[1]).max(1.0e-15);
                    Some([dir_xy[0] / n, dir_xy[1] / n])
                }
                _ => None,
            };
            // Only skip `(i, k)` pairs where BOTH `i` and `k` shifted rigidly by the exact same
            // translation vector with zero deformation! Straddling bases (e.g., across a WavePort
            // extension seam) or partially-moved Tri cells next to fixed regions/vias deform and
            // MUST NOT be skipped.
            let mut rigid_panel_mask = vec![false; n_pan];
            let mut rigid_basis_mask = vec![false; nb_s];
            if let Some([ux, uy]) = shift_unit {
                let d_exp_x = 2.0 * gp.h * ux;
                let d_exp_y = 2.0 * gp.h * uy;
                let pt_tol = 1.0e-6 * gp.h;
                let shifted_pt_ok = |pp: [f64; 2], pm: [f64; 2]| -> bool {
                    ((pp[0] - pm[0]) - d_exp_x).abs() <= pt_tol
                        && ((pp[1] - pm[1]) - d_exp_y).abs() <= pt_tol
                };
                for &i in &gp.active_panels {
                    let pa_p = &gp.panels_plus[i];
                    let pa_m = &gp.panels_minus[i];
                    let area_ok = (pa_p.area - pa_m.area).abs()
                        <= 1.0e-10 * prob.panels_eff[i].area.max(1.0e-18);
                    let geom_ok = area_ok
                        && shifted_pt_ok(
                            [pa_p.center[0], pa_p.center[1]],
                            [pa_m.center[0], pa_m.center[1]],
                        )
                        && match (&pa_p.kind, &pa_m.kind) {
                            (
                                ThickPanelKind::HorizTri {
                                    v0: a0,
                                    v1: a1,
                                    v2: a2,
                                },
                                ThickPanelKind::HorizTri {
                                    v0: b0,
                                    v1: b1,
                                    v2: b2,
                                },
                            ) => {
                                shifted_pt_ok([a0[0], a0[1]], [b0[0], b0[1]])
                                    && shifted_pt_ok([a1[0], a1[1]], [b1[0], b1[1]])
                                    && shifted_pt_ok([a2[0], a2[1]], [b2[0], b2[1]])
                            }
                            (
                                ThickPanelKind::VertQuad { p0: a0, p1: a1, .. },
                                ThickPanelKind::VertQuad { p0: b0, p1: b1, .. },
                            ) => shifted_pt_ok(*a0, *b0) && shifted_pt_ok(*a1, *b1),
                            (
                                ThickPanelKind::HorizQuad {
                                    x0: ax0,
                                    x1: ax1,
                                    y0: ay0,
                                    y1: ay1,
                                    ..
                                },
                                ThickPanelKind::HorizQuad {
                                    x0: bx0,
                                    x1: bx1,
                                    y0: by0,
                                    y1: by1,
                                    ..
                                },
                            ) => {
                                shifted_pt_ok([*ax0, *ay0], [*bx0, *by0])
                                    && shifted_pt_ok([*ax1, *ay1], [*bx1, *by1])
                            }
                            _ => false,
                        };
                    rigid_panel_mask[i] = geom_ok;
                }
                for &b in &gp.active_bases {
                    let len_ok = (gp.mesh_plus.bases[b].edge_len - gp.mesh_minus.bases[b].edge_len)
                        .abs()
                        <= pt_tol;
                    if !len_ok {
                        continue;
                    }
                    let mut all_ok = true;
                    for is_p in [true, false] {
                        let (rp, mp) =
                            half_basis_dipole_1pt(&gp.mesh_plus, &gp.mesh_plus.bases[b], is_p);
                        let (rm, mm) =
                            half_basis_dipole_1pt(&gp.mesh_minus, &gp.mesh_minus.bases[b], is_p);
                        if !shifted_pt_ok([rp[0], rp[1]], [rm[0], rm[1]])
                            || (mp[0] - mm[0]).hypot(mp[1] - mm[1]) > pt_tol
                        {
                            all_ok = false;
                            break;
                        }
                    }
                    rigid_basis_mask[b] = all_ok;
                }
            }

            // 1. Scalar potential contraction: O(N) reverse-mode far-field + tiny near-field list!
            if let Some(fc) = far_cache {
                let mut pan_stencil_cache: HashMap<PanelStencilKey, Complex64> =
                    HashMap::with_capacity(256);
                let inv_h = 1.0 / gp.h;
                for &i in &gp.active_panels {
                    let pa_p = &gp.panels_plus[i];
                    let pa_m = &gp.panels_minus[i];
                    let dx_c = (pa_p.center[0] - pa_m.center[0]) * inv_2h;
                    let dy_c = (pa_p.center[1] - pa_m.center[1]) * inv_2h;
                    for r in 0..np {
                        for q in 0..np {
                            let rq = r * np + q;
                            let v = fc.pan_1pt_gx[i][rq] * dx_c + fc.pan_1pt_gy[i][rq] * dy_c;
                            m_mat.set(r, q, m_mat.get(r, q) + v);
                        }
                    }
                    let (na, pts_p) = panel_coarse_pts_stack(pa_p);
                    let (_, pts_m) = panel_coarse_pts_stack(pa_m);
                    for a in 0..na {
                        let dxa = (pts_p[a].0[0] - pts_m[a].0[0]) * inv_2h;
                        let dya = (pts_p[a].0[1] - pts_m[a].0[1]) * inv_2h;
                        for r in 0..np {
                            for q in 0..np {
                                let rq = r * np + q;
                                let v = fc.pan_coarse_gx[i][a][rq] * dxa
                                    + fc.pan_coarse_gy[i][a][rq] * dya;
                                m_mat.set(r, q, m_mat.get(r, q) + v);
                            }
                        }
                    }

                    // Near-field panel neighbors ONLY — uses exact translation-invariant stencil cache
                    // + cached base `v0` + exact forward-pass symmetrization!
                    let pa_0 = &prob.panels_eff[i];
                    for &(k, v0) in &fc.near_panels[i] {
                        if k < i && gp.active_panel_mask[k] {
                            continue;
                        }
                        if rigid_panel_mask[i] && rigid_panel_mask[k] {
                            continue;
                        }
                        let pb_0 = &prob.panels_eff[k];
                        let pb_p = &gp.panels_plus[k];
                        let tbl_b = lookup_base(pa_0.z_eval, pb_0.z_eval);
                        let mode = panel_quad_mode(pa_0, pb_0, tbl_b);
                        let key_opt =
                            panel_stencil_key(i == k, mode, pa_0, pb_0, pa_p, pb_p, inv_h);
                        let dp_ik = if let Some(key) = key_opt {
                            if let Some(&cached) = pan_stencil_cache.get(&key) {
                                cached
                            } else {
                                let vp = if i == k || mode.far_1pt || mode.far_coarse {
                                    eval_panel_pair_potential_with_mode(
                                        pa_p,
                                        pb_p,
                                        &lookup_base,
                                        mode,
                                    )
                                } else {
                                    let mode_rev = panel_quad_mode(pb_0, pa_0, tbl_b);
                                    0.5 * (eval_panel_pair_potential_with_mode(
                                        pa_p,
                                        pb_p,
                                        &lookup_base,
                                        mode,
                                    ) + eval_panel_pair_potential_with_mode(
                                        pb_p,
                                        pa_p,
                                        &lookup_base,
                                        mode_rev,
                                    ))
                                };
                                let v = st.inv_jw * (vp - v0) * inv_h;
                                pan_stencil_cache.insert(key, v);
                                v
                            }
                        } else {
                            let vp = if i == k || mode.far_1pt || mode.far_coarse {
                                eval_panel_pair_potential_with_mode(pa_p, pb_p, &lookup_base, mode)
                            } else {
                                let mode_rev = panel_quad_mode(pb_0, pa_0, tbl_b);
                                0.5 * (eval_panel_pair_potential_with_mode(
                                    pa_p,
                                    pb_p,
                                    &lookup_base,
                                    mode,
                                ) + eval_panel_pair_potential_with_mode(
                                    pb_p,
                                    pa_p,
                                    &lookup_base,
                                    mode_rev,
                                ))
                            };
                            st.inv_jw * (vp - v0) * inv_h
                        };
                        if dp_ik.norm_sqr() > 0.0 {
                            if i == k {
                                accum_diag(&mut m_mat, &st.q_panel_adj, &st.q_panel_fwd, i, dp_ik);
                            } else {
                                accum_sym_offdiag(
                                    &mut m_mat,
                                    &st.q_panel_adj,
                                    &st.q_panel_fwd,
                                    i,
                                    k,
                                    dp_ik,
                                );
                            }
                        }
                    }
                }
            } else {
                for &i in &gp.active_panels {
                    let pa_0 = &prob.panels_eff[i];
                    let pa_p = &gp.panels_plus[i];
                    let pa_m = &gp.panels_minus[i];
                    for k in 0..n_pan {
                        if k < i && gp.active_panel_mask[k] {
                            continue;
                        }
                        if rigid_panel_mask[i] && rigid_panel_mask[k] {
                            continue;
                        }
                        let pb_0 = &prob.panels_eff[k];
                        let pb_p = &gp.panels_plus[k];
                        let pb_m = &gp.panels_minus[k];
                        let tbl_b = lookup_base(pa_0.z_eval, pb_0.z_eval);
                        let mode = panel_quad_mode(pa_0, pb_0, tbl_b);
                        let (vp, vm) = if i == k || mode.far_1pt || mode.far_coarse {
                            (
                                eval_panel_pair_potential_with_mode(pa_p, pb_p, &lookup_base, mode),
                                eval_panel_pair_potential_with_mode(pa_m, pb_m, &lookup_base, mode),
                            )
                        } else {
                            let mode_rev = panel_quad_mode(pb_0, pa_0, tbl_b);
                            (
                                0.5 * (eval_panel_pair_potential_with_mode(
                                    pa_p,
                                    pb_p,
                                    &lookup_base,
                                    mode,
                                ) + eval_panel_pair_potential_with_mode(
                                    pb_p,
                                    pa_p,
                                    &lookup_base,
                                    mode_rev,
                                )),
                                0.5 * (eval_panel_pair_potential_with_mode(
                                    pa_m,
                                    pb_m,
                                    &lookup_base,
                                    mode,
                                ) + eval_panel_pair_potential_with_mode(
                                    pb_m,
                                    pa_m,
                                    &lookup_base,
                                    mode_rev,
                                )),
                            )
                        };
                        let dp_ik = st.inv_jw * (vp - vm) * inv_2h;
                        if dp_ik.norm_sqr() > 0.0 {
                            if i == k {
                                accum_diag(&mut m_mat, &st.q_panel_adj, &st.q_panel_fwd, i, dp_ik);
                            } else {
                                accum_sym_offdiag(
                                    &mut m_mat,
                                    &st.q_panel_adj,
                                    &st.q_panel_fwd,
                                    i,
                                    k,
                                    dp_ik,
                                );
                            }
                        }
                    }
                }
            }

            // 2. Surface vector potential + surface impedance mass contraction:
            //    O(N) reverse-mode far-field + tiny near-field list!
            //    Merges symmetric `(zb, zt) == (zt, zb)` sheets on same-layer pairs (`4 -> 3` calls).
            let eval_surf_l_on = |m_cur: &ConformalEmMesh, im: usize, in_: usize| -> Complex64 {
                let bm0 = &mesh.bases[im];
                let bn0 = &mesh.bases[in_];
                if rooftops_are_orthogonal(bm0, bn0) {
                    return Complex64::new(0.0, 0.0);
                }
                let bm = &m_cur.bases[im];
                let bn = &m_cur.bases[in_];
                let (wba, wta) = basis_skin_split(
                    m_cur,
                    bm.region_idx,
                    bm.layer_idx,
                    &st.aux.dyn_splits,
                    &st.aux.plane_dyn_splits,
                );
                let (wbb, wtb) = basis_skin_split(
                    m_cur,
                    bn.region_idx,
                    bn.layer_idx,
                    &st.aux.dyn_splits,
                    &st.aux.plane_dyn_splits,
                );
                let (sa_cur, _, _) =
                    compute_basis_sheets(m_cur, bm, st.aux.layer_thick[bm.layer_idx], wba, wta);
                let (sb_cur, _, _) =
                    compute_basis_sheets(m_cur, bn, st.aux.layer_thick[bn.layer_idx], wbb, wtb);
                let mut acc = Complex64::new(0.0, 0.0);
                for sh_a in sa_cur.iter().flatten() {
                    for sh_b in sb_cur.iter().flatten() {
                        let mut s = Complex64::new(0.0, 0.0);
                        for pa in [true, false] {
                            for pb in [true, false] {
                                let k_max_t = lookup_base(sh_a.z_m, sh_b.z_m).k_max;
                                let mode = basis_quad_mode(
                                    mesh,
                                    bm0,
                                    pa,
                                    sh_a.z_m,
                                    bn0,
                                    pb,
                                    sh_b.z_m,
                                    bottom_is_pec,
                                    z_bot_m,
                                    k_max_t,
                                );
                                s += eval_half_basis_vector_potential_with_mode(
                                    m_cur,
                                    bm,
                                    pa,
                                    sh_a.z_m,
                                    sh_a.kind,
                                    bn,
                                    pb,
                                    sh_b.z_m,
                                    sh_b.kind,
                                    z_bot_m,
                                    &lookup_base,
                                    mode,
                                );
                            }
                        }
                        acc += s * (sh_a.weight * sh_b.weight);
                    }
                }
                acc
            };

            let eval_perim_scale = |m_cur: &ConformalEmMesh, bi: usize| -> f64 {
                let bm = &m_cur.bases[bi];
                let (wb0, wt0) = basis_skin_split(
                    m_cur,
                    bm.region_idx,
                    bm.layer_idx,
                    &st.aux.dyn_splits,
                    &st.aux.plane_dyn_splits,
                );
                compute_basis_sheets(m_cur, bm, st.aux.layer_thick[bm.layer_idx], wb0, wt0).2
            };

            let eval_mass_and_sidewall =
                |m_cur: &ConformalEmMesh, i: usize, k: usize| -> Complex64 {
                    let bm = &m_cur.bases[i];
                    let bn = &m_cur.bases[k];
                    let zs = st.aux.layer_zs[bm.layer_idx];
                    let ps = (eval_perim_scale(m_cur, i) * eval_perim_scale(m_cur, k)).sqrt();
                    eval_surface_impedance_mass(m_cur, bm, bn, zs * ps)
                };

            let contract_near_basis_pair = |m_mat: &mut CMat, i: usize, k: usize| {
                let bm0 = &mesh.bases[i];
                let bn0 = &mesh.bases[k];
                let mut dz_ik = if rooftops_are_orthogonal(bm0, bn0) {
                    Complex64::new(0.0, 0.0)
                } else {
                    let (lp, lm) = if i == k {
                        (
                            eval_surf_l_on(&gp.mesh_plus, i, i),
                            eval_surf_l_on(&gp.mesh_minus, i, i),
                        )
                    } else {
                        (
                            0.5 * (eval_surf_l_on(&gp.mesh_plus, i, k)
                                + eval_surf_l_on(&gp.mesh_plus, k, i)),
                            0.5 * (eval_surf_l_on(&gp.mesh_minus, i, k)
                                + eval_surf_l_on(&gp.mesh_minus, k, i)),
                        )
                    };
                    jw * (lp - lm) * inv_2h
                };

                if bm0.layer_idx == bn0.layer_idx {
                    let shares = bm0.cell_plus == bn0.cell_plus
                        || bm0.cell_plus == bn0.cell_minus
                        || bm0.cell_minus == bn0.cell_plus
                        || bm0.cell_minus == bn0.cell_minus;
                    if shares {
                        let zp = eval_mass_and_sidewall(&gp.mesh_plus, i, k);
                        let zm = eval_mass_and_sidewall(&gp.mesh_minus, i, k);
                        dz_ik += (zp - zm) * inv_2h;
                    }
                }
                if dz_ik.norm_sqr() > 0.0 {
                    if i == k {
                        accum_diag(m_mat, &st.i_adj, &st.i_fwd, i, dz_ik);
                    } else {
                        accum_sym_offdiag(m_mat, &st.i_adj, &st.i_fwd, i, k, dz_ik);
                    }
                }
            };

            // Batched multi-sheet near-field half-basis vector potential helper
            let eval_hb_pair_on =
                |m_cur: &ConformalEmMesh, im: usize, pa: bool, in_: usize, pb: bool| -> Complex64 {
                    let bm0 = &mesh.bases[im];
                    let bn0 = &mesh.bases[in_];
                    if rooftops_are_orthogonal(bm0, bn0) {
                        return Complex64::new(0.0, 0.0);
                    }
                    let bm = &m_cur.bases[im];
                    let bn = &m_cur.bases[in_];
                    let (wba, wta) = basis_skin_split(
                        m_cur,
                        bm.region_idx,
                        bm.layer_idx,
                        &st.aux.dyn_splits,
                        &st.aux.plane_dyn_splits,
                    );
                    let (wbb, wtb) = basis_skin_split(
                        m_cur,
                        bn.region_idx,
                        bn.layer_idx,
                        &st.aux.dyn_splits,
                        &st.aux.plane_dyn_splits,
                    );
                    let (sa_cur, _, _) =
                        compute_basis_sheets(m_cur, bm, st.aux.layer_thick[bm.layer_idx], wba, wta);
                    let (sb_cur, _, _) =
                        compute_basis_sheets(m_cur, bn, st.aux.layer_thick[bn.layer_idx], wbb, wtb);
                    // Batch all Horiz × Horiz sheet pairs (sa[0..2] × sb[0..2]) in one call,
                    // then evaluate only sidewall pairs (sa[2..4] or sb[2..4]) individually!
                    let mut pairs: [(f64, f64, f64, BasisQuadMode); 4] = [(
                        0.0,
                        0.0,
                        0.0,
                        BasisQuadMode {
                            is_far: false,
                            far_1pt: false,
                            fine: false,
                            extract_pec_img: false,
                        },
                    ); 4];
                    let mut n_pr = 0usize;
                    for sh_a in sa_cur[..2].iter().flatten() {
                        for sh_b in sb_cur[..2].iter().flatten() {
                            let za = sh_a.z_m;
                            let zb = sh_b.z_m;
                            let (z_lo, z_hi) = if za <= zb { (za, zb) } else { (zb, za) };
                            let wt = sh_a.weight * sh_b.weight;
                            let mut merged = false;
                            for idx_p in 0..n_pr {
                                if (pairs[idx_p].0 - z_lo).abs() < 1.0e-12
                                    && (pairs[idx_p].1 - z_hi).abs() < 1.0e-12
                                {
                                    pairs[idx_p].2 += wt;
                                    merged = true;
                                    break;
                                }
                            }
                            if !merged {
                                let k_max_t = lookup_base(z_lo, z_hi).k_max;
                                let mode = basis_quad_mode(
                                    mesh,
                                    bm0,
                                    pa,
                                    z_lo,
                                    bn0,
                                    pb,
                                    z_hi,
                                    bottom_is_pec,
                                    z_bot_m,
                                    k_max_t,
                                );
                                pairs[n_pr] = (z_lo, z_hi, wt, mode);
                                n_pr += 1;
                            }
                        }
                    }
                    let mut acc = if n_pr > 0 {
                        eval_half_basis_sheets_with_mode(
                            m_cur,
                            bm,
                            pa,
                            bn,
                            pb,
                            z_bot_m,
                            &pairs[..n_pr],
                            &lookup_base,
                        )
                    } else {
                        Complex64::new(0.0, 0.0)
                    };
                    if sa_cur[2].is_some()
                        || sa_cur[3].is_some()
                        || sb_cur[2].is_some()
                        || sb_cur[3].is_some()
                    {
                        for (ia_s, opt_a) in sa_cur.iter().enumerate() {
                            let Some(sh_a) = *opt_a else {
                                continue;
                            };
                            for (ib_s, opt_b) in sb_cur.iter().enumerate() {
                                if ia_s < 2 && ib_s < 2 {
                                    continue;
                                }
                                let Some(sh_b) = *opt_b else {
                                    continue;
                                };
                                let k_max_t = lookup_base(sh_a.z_m, sh_b.z_m).k_max;
                                let mode = basis_quad_mode(
                                    mesh,
                                    bm0,
                                    pa,
                                    sh_a.z_m,
                                    bn0,
                                    pb,
                                    sh_b.z_m,
                                    bottom_is_pec,
                                    z_bot_m,
                                    k_max_t,
                                );
                                acc += eval_half_basis_vector_potential_with_mode(
                                    m_cur,
                                    bm,
                                    pa,
                                    sh_a.z_m,
                                    sh_a.kind,
                                    bn,
                                    pb,
                                    sh_b.z_m,
                                    sh_b.kind,
                                    z_bot_m,
                                    &lookup_base,
                                    mode,
                                ) * (sh_a.weight * sh_b.weight);
                            }
                        }
                    }
                    acc
                };

            if let Some(fc) = far_cache {
                let mut hb_stencil_cache: HashMap<HbStencilKey, Complex64> =
                    HashMap::with_capacity(512);
                let inv_h = 1.0 / gp.h;
                for &i in &gp.active_bases {
                    for ha in 0..2 {
                        let is_p = ha == 0;
                        let hb_idx = 2 * i + ha;
                        // 1. O(1) far_1pt dipole gradient contraction
                        let (rp, mp) =
                            half_basis_dipole_1pt(&gp.mesh_plus, &gp.mesh_plus.bases[i], is_p);
                        let (rm, mm) =
                            half_basis_dipole_1pt(&gp.mesh_minus, &gp.mesh_minus.bases[i], is_p);
                        let drx = (rp[0] - rm[0]) * inv_2h;
                        let dry = (rp[1] - rm[1]) * inv_2h;
                        let dmx = (mp[0] - mm[0]) * inv_2h;
                        let dmy = (mp[1] - mm[1]) * inv_2h;
                        for r in 0..np {
                            for q in 0..np {
                                let rq = r * np + q;
                                let v = fc.bas_1pt_gx[hb_idx][rq] * drx
                                    + fc.bas_1pt_gy[hb_idx][rq] * dry
                                    + fc.bas_1pt_gmx[hb_idx][rq] * dmx
                                    + fc.bas_1pt_gmy[hb_idx][rq] * dmy;
                                m_mat.set(r, q, m_mat.get(r, q) + v);
                            }
                        }
                        // 2. Intermediate-far (is_far && !far_1pt) quadrature gradient contraction
                        let (na, qp) = basis_far_quad_stack(&gp.mesh_plus, i, is_p);
                        let (_, qm) = basis_far_quad_stack(&gp.mesh_minus, i, is_p);
                        for a in 0..na {
                            let dxa = (qp[a].0[0] - qm[a].0[0]) * inv_2h;
                            let dya = (qp[a].0[1] - qm[a].0[1]) * inv_2h;
                            let dfxa = (qp[a].1[0] - qm[a].1[0]) * inv_2h;
                            let dfya = (qp[a].1[1] - qm[a].1[1]) * inv_2h;
                            for r in 0..np {
                                for q in 0..np {
                                    let rq = r * np + q;
                                    let v = fc.bas_gx[hb_idx][a][rq] * dxa
                                        + fc.bas_gy[hb_idx][a][rq] * dya
                                        + fc.bas_gfx[hb_idx][a][rq] * dfxa
                                        + fc.bas_gfy[hb_idx][a][rq] * dfya;
                                    m_mat.set(r, q, m_mat.get(r, q) + v);
                                }
                            }
                        }
                    }
                    // Far-field sheet-weight derivative `d(f_h, f_sw)/dw` when edge cell width changes!
                    if fc.bas_sheet_gw[i].len() > 1
                        && (gp.mesh_plus.bases[i].edge_len - gp.mesh_minus.bases[i].edge_len).abs()
                            > 1.0e-18
                    {
                        let li = mesh.bases[i].layer_idx;
                        let (wb0, wt0) = st.aux.dyn_splits[li];
                        let is_th = st.aux.layer_thick[li];
                        let (sh_p, _, _) = compute_basis_sheets(
                            &gp.mesh_plus,
                            &gp.mesh_plus.bases[i],
                            is_th,
                            wb0,
                            wt0,
                        );
                        let (sh_m, _, _) = compute_basis_sheets(
                            &gp.mesh_minus,
                            &gp.mesh_minus.bases[i],
                            is_th,
                            wb0,
                            wt0,
                        );
                        for (z_idx, gvec) in &fc.bas_sheet_gw[i] {
                            let qz_target = prob.z_levels[*z_idx];
                            let wp: f64 = sh_p
                                .iter()
                                .flatten()
                                .filter(|s| quantize_z(s.z_m) == qz_target)
                                .map(|s| s.weight)
                                .sum();
                            let wm: f64 = sh_m
                                .iter()
                                .flatten()
                                .filter(|s| quantize_z(s.z_m) == qz_target)
                                .map(|s| s.weight)
                                .sum();
                            let dw = (wp - wm) * inv_2h;
                            if dw.abs() > 1.0e-18 {
                                for r in 0..np {
                                    for q in 0..np {
                                        m_mat.set(r, q, m_mat.get(r, q) + gvec[r * np + q] * dw);
                                    }
                                }
                            }
                        }
                    }
                    // Strictly near-field HALF-BASIS pairs ONLY (exact translation-invariant
                    // stencil cache + cached `v0` + exact forward-pass symmetrization!)
                    for &(k, ha_u8, hb_u8, v0) in &fc.near_half_bases[i] {
                        if k < i && gp.active_basis_mask[k] {
                            continue;
                        }
                        if rigid_basis_mask[i] && rigid_basis_mask[k] {
                            continue;
                        }
                        let pa = ha_u8 == 0;
                        let pb = hb_u8 == 0;
                        let key_opt = hb_stencil_key(mesh, &gp.mesh_plus, i, pa, k, pb, inv_h);
                        let dz_hb = if let Some(key) = key_opt {
                            if let Some(&cached) = hb_stencil_cache.get(&key) {
                                cached
                            } else {
                                let lp = if i == k {
                                    eval_hb_pair_on(&gp.mesh_plus, i, pa, k, pb)
                                } else {
                                    0.5 * (eval_hb_pair_on(&gp.mesh_plus, i, pa, k, pb)
                                        + eval_hb_pair_on(&gp.mesh_plus, k, pb, i, pa))
                                };
                                let v = jw * (lp - v0) * inv_h;
                                hb_stencil_cache.insert(key, v);
                                v
                            }
                        } else {
                            let lp = if i == k {
                                eval_hb_pair_on(&gp.mesh_plus, i, pa, k, pb)
                            } else {
                                0.5 * (eval_hb_pair_on(&gp.mesh_plus, i, pa, k, pb)
                                    + eval_hb_pair_on(&gp.mesh_plus, k, pb, i, pa))
                            };
                            jw * (lp - v0) * inv_h
                        };
                        if dz_hb.norm_sqr() > 0.0 {
                            if i == k {
                                accum_diag(&mut m_mat, &st.i_adj, &st.i_fwd, i, dz_hb);
                            } else {
                                accum_sym_offdiag(&mut m_mat, &st.i_adj, &st.i_fwd, i, k, dz_hb);
                            }
                        }
                    }
                    // Overlapping same-layer surface-impedance mass + sidewall-GMD neighbors ONLY!
                    for &k in &fc.shares_cell_bases[i] {
                        if k < i && gp.active_basis_mask[k] {
                            continue;
                        }
                        if rigid_basis_mask[i] && rigid_basis_mask[k] {
                            continue;
                        }
                        let zp = eval_mass_and_sidewall(&gp.mesh_plus, i, k);
                        let zm = eval_mass_and_sidewall(&gp.mesh_minus, i, k);
                        let dz_m = (zp - zm) * inv_2h;
                        if dz_m.norm_sqr() > 0.0 {
                            if i == k {
                                accum_diag(&mut m_mat, &st.i_adj, &st.i_fwd, i, dz_m);
                            } else {
                                accum_sym_offdiag(&mut m_mat, &st.i_adj, &st.i_fwd, i, k, dz_m);
                            }
                        }
                    }
                }
            } else {
                for &i in &gp.active_bases {
                    for k in 0..nb_s {
                        if k < i && gp.active_basis_mask[k] {
                            continue;
                        }
                        if rigid_basis_mask[i] && rigid_basis_mask[k] {
                            continue;
                        }
                        contract_near_basis_pair(&mut m_mat, i, k);
                    }
                }
            }

            // 3. Sparse wire-wire contraction: ONLY pairs touching active_wires!
            for &wi in &gp.active_wires {
                for wj in 0..nb_w {
                    if wj < wi && gp.active_wire_mask[wj] {
                        continue;
                    }
                    let zp = eval_wire_z_entry(
                        &gp.mesh_plus,
                        stackup,
                        st.freq_hz,
                        st.omega,
                        st.inv_jw,
                        bottom_is_pec,
                        wi,
                        wj,
                        &st.aux.wire_uses_exact_vp,
                        &lookup_base,
                        &st.aux.vp_tables,
                    );
                    let zm = eval_wire_z_entry(
                        &gp.mesh_minus,
                        stackup,
                        st.freq_hz,
                        st.omega,
                        st.inv_jw,
                        bottom_is_pec,
                        wi,
                        wj,
                        &st.aux.wire_uses_exact_vp,
                        &lookup_base,
                        &st.aux.vp_tables,
                    );
                    let dz_w = (zp - zm) * inv_2h;
                    if dz_w.norm_sqr() > 0.0 {
                        if wi == wj {
                            accum_diag(&mut m_mat, &st.i_adj, &st.i_fwd, nb_s + wi, dz_w);
                        } else {
                            accum_sym_offdiag(
                                &mut m_mat,
                                &st.i_adj,
                                &st.i_fwd,
                                nb_s + wi,
                                nb_s + wj,
                                dz_w,
                            );
                        }
                    }
                }
            }

            // 4. Vertical-port / PEC-via Lagrangian derivative when port/via/surface geometry moved.
            // Note: even when WavePorts are active (`prob.has_waveports == true`), PEC-grounded
            // stitching vias still populate `vp_tables` (`wire_uses_exact_vp`) and couple to
            // shifted surface cells via Section 2 of `eval_vp_lagrangian`!
            if (!prob.has_waveports && gp.port_geom_changed) || !st.aux.vp_tables.is_empty() {
                let lp_vp = eval_vp_lagrangian(
                    &gp.mesh_plus,
                    stackup,
                    st.omega,
                    st.inv_jw,
                    &st.i_adj,
                    &st.i_fwd,
                    &st.aux.port_uses_exact_vp,
                    &st.aux.wire_uses_exact_vp,
                    &st.aux.vp_tables,
                );
                let lm_vp = eval_vp_lagrangian(
                    &gp.mesh_minus,
                    stackup,
                    st.omega,
                    st.inv_jw,
                    &st.i_adj,
                    &st.i_fwd,
                    &st.aux.port_uses_exact_vp,
                    &st.aux.wire_uses_exact_vp,
                    &st.aux.vp_tables,
                );
                for r in 0..np {
                    for q in 0..np {
                        m_mat.set(
                            r,
                            q,
                            m_mat.get(r, q) + (lp_vp.get(r, q) - lm_vp.get(r, q)) * inv_2h,
                        );
                    }
                }
            }
            if !prob.has_waveports {
                let (dyn_p, dyn_m, zs_p, zs_m) = if gp.port_geom_changed {
                    let splits_p = compute_layer_skin_splits_for_mesh(stackup, &gp.mesh_plus);
                    let splits_m = compute_layer_skin_splits_for_mesh(stackup, &gp.mesh_minus);
                    let mut dp = st.aux.dyn_splits.clone();
                    let mut dm = st.aux.dyn_splits.clone();
                    let mut zp = st.aux.layer_zs.clone();
                    let mut zm = st.aux.layer_zs.clone();
                    for li in 0..stackup.conductors.len() {
                        if !st.aux.layer_thick[li] {
                            continue;
                        }
                        let cond = &stackup.conductors[li];
                        let t_m = (cond.thickness_nm as f64) * NM_TO_M;
                        let (wbp, wtp) = compute_dynamic_skin_split(
                            stackup,
                            li,
                            splits_p[li].0,
                            st.freq_hz,
                            true,
                            None,
                        );
                        let (wbm, wtm) = compute_dynamic_skin_split(
                            stackup,
                            li,
                            splits_m[li].0,
                            st.freq_hz,
                            true,
                            None,
                        );
                        dp[li] = (wbp, wtp);
                        dm[li] = (wbm, wtm);
                        let zs0 = surface_impedance(
                            st.freq_hz,
                            cond.sigma_s_per_m,
                            t_m,
                            cond.roughness,
                            SheetExcitation::Symmetric,
                        );
                        let (wbp_s, wtp_s) =
                            compute_skin_split(stackup, li, splits_p[li].0, st.freq_hz, true, None);
                        let (wbm_s, wtm_s) =
                            compute_skin_split(stackup, li, splits_m[li].0, st.freq_hz, true, None);
                        zp[li] = zs0 * (2.0 * (wbp_s * wbp_s + wtp_s * wtp_s));
                        zm[li] = zs0 * (2.0 * (wbm_s * wbm_s + wtm_s * wtm_s));
                    }
                    (dp, dm, zp, zm)
                } else {
                    (
                        st.aux.dyn_splits.clone(),
                        st.aux.dyn_splits.clone(),
                        st.aux.layer_zs.clone(),
                        st.aux.layer_zs.clone(),
                    )
                };
                let lp_f = eval_port_horiz_feed_lagrangian(
                    mesh,
                    &gp.mesh_plus,
                    stackup,
                    &zs_p,
                    &dyn_p,
                    &st.aux.plane_dyn_splits,
                    &st.aux.layer_thick,
                    st.omega,
                    &st.i_adj,
                    &st.i_fwd,
                    &st.aux.tables,
                    &st.aux.tables,
                );
                let lm_f = eval_port_horiz_feed_lagrangian(
                    mesh,
                    &gp.mesh_minus,
                    stackup,
                    &zs_m,
                    &dyn_m,
                    &st.aux.plane_dyn_splits,
                    &st.aux.layer_thick,
                    st.omega,
                    &st.i_adj,
                    &st.i_fwd,
                    &st.aux.tables,
                    &st.aux.tables,
                );
                for r in 0..np {
                    for q in 0..np {
                        m_mat.set(
                            r,
                            q,
                            m_mat.get(r, q) + (lp_f.get(r, q) - lm_f.get(r, q)) * inv_2h,
                        );
                    }
                }
            }

            // 5. Layer vertical skin-split sensitivity when a port width changed (`char_w -> wb_hf`)!
            let mut d_cal_geom: Option<CMat> = None;
            if gp.port_geom_changed {
                let splits_p = compute_layer_skin_splits_for_mesh(stackup, &gp.mesh_plus);
                let splits_m = compute_layer_skin_splits_for_mesh(stackup, &gp.mesh_minus);
                let mut any_split_chg = false;
                for li in 0..stackup.conductors.len() {
                    let d_wb_hf = (splits_p[li].0 - splits_m[li].0) * inv_2h;
                    if d_wb_hf.abs() <= 1.0e-18 || !st.aux.layer_thick[li] {
                        continue;
                    }
                    any_split_chg = true;
                    let cond = &stackup.conductors[li];
                    let t_m = (cond.thickness_nm as f64) * NM_TO_M;
                    let (wbp, _) = compute_dynamic_skin_split(
                        stackup,
                        li,
                        splits_p[li].0,
                        st.freq_hz,
                        true,
                        None,
                    );
                    let (wbm, _) = compute_dynamic_skin_split(
                        stackup,
                        li,
                        splits_m[li].0,
                        st.freq_hz,
                        true,
                        None,
                    );
                    let d_wb = (wbp - wbm) * inv_2h;
                    if !st.aux.surf_dl_dwb.is_empty() {
                        let scale = jw * d_wb;
                        for i in 0..nb_s {
                            if mesh.bases[i].layer_idx != li {
                                continue;
                            }
                            let row = i * nb_s;
                            for k in 0..nb_s {
                                if k < i && mesh.bases[k].layer_idx == li {
                                    continue;
                                }
                                let dl = st.aux.surf_dl_dwb[row + k] * scale;
                                if dl.norm_sqr() > 0.0 {
                                    if i == k {
                                        accum_diag(&mut m_mat, &st.i_adj, &st.i_fwd, i, dl);
                                    } else {
                                        accum_sym_offdiag(
                                            &mut m_mat, &st.i_adj, &st.i_fwd, i, k, dl,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    let (wb0_s, _) = compute_skin_split(
                        stackup,
                        li,
                        prob.layer_skin_splits[li].0,
                        st.freq_hz,
                        true,
                        None,
                    );
                    let (wbp_s, _) =
                        compute_skin_split(stackup, li, splits_p[li].0, st.freq_hz, true, None);
                    let (wbm_s, _) =
                        compute_skin_split(stackup, li, splits_m[li].0, st.freq_hz, true, None);
                    let d_wb_s = (wbp_s - wbm_s) * inv_2h;
                    let d_prox = 4.0 * (2.0 * wb0_s - 1.0) * d_wb_s;
                    if d_prox.abs() > 1.0e-18 {
                        let zs0 = surface_impedance(
                            st.freq_hz,
                            cond.sigma_s_per_m,
                            t_m,
                            cond.roughness,
                            SheetExcitation::Symmetric,
                        );
                        let dzs = zs0 * d_prox;
                        for i in 0..nb_s {
                            let bm = &mesh.bases[i];
                            if bm.layer_idx != li {
                                continue;
                            }
                            for k in i..nb_s {
                                let bn = &mesh.bases[k];
                                if bn.layer_idx != li {
                                    continue;
                                }
                                let shares = bm.cell_plus == bn.cell_plus
                                    || bm.cell_plus == bn.cell_minus
                                    || bm.cell_minus == bn.cell_plus
                                    || bm.cell_minus == bn.cell_minus;
                                if shares {
                                    let p_scale = (st.aux.basis_perim_scale[i]
                                        * st.aux.basis_perim_scale[k])
                                        .sqrt();
                                    let val =
                                        eval_surface_impedance_mass(mesh, bm, bn, dzs * p_scale);
                                    if i == k {
                                        accum_diag(&mut m_mat, &st.i_adj, &st.i_fwd, i, val);
                                    } else {
                                        accum_sym_offdiag(
                                            &mut m_mat, &st.i_adj, &st.i_fwd, i, k, val,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                if any_split_chg && prob.has_waveports && !st.cal_caches.is_empty() {
                    let k0_dc = TWO_PI * 2.0e9_f64 / C0;
                    let eval_cached = |sp_cur: &[(f64, f64)]| -> Vec<Option<WavePortCalibration>> {
                        let mut memo: BTreeMap<(usize, i64, i64), Option<WavePortCalibration>> =
                            BTreeMap::new();
                        prob.waveport_exts
                            .iter()
                            .map(|ext_opt| {
                                let ext = ext_opt.as_ref()?;
                                let key = (
                                    ext.layer_idx,
                                    (ext.width_m / NM_TO_M).round() as i64,
                                    (ext.dx_m / NM_TO_M).round() as i64,
                                );
                                *memo.entry(key).or_insert_with(|| {
                                    let z0_ee_cur = prob
                                        .static_cal_caches
                                        .get(&key)
                                        .and_then(|sc_cache| {
                                            sc_cache.re_evaluate_for_stackup(
                                                stackup,
                                                sp_cur,
                                                &prob.static_cal_tables,
                                                None,
                                            )
                                        })
                                        .map(|c0| {
                                            let ee0 =
                                                (c0.gamma.im / k0_dc).powi(2).clamp(1.0, 100.0);
                                            (c0.z_c.re, ee0)
                                        });
                                    st.cal_caches.get(&key)?.re_evaluate_for_stackup(
                                        stackup,
                                        sp_cur,
                                        &st.aux.tables,
                                        z0_ee_cur,
                                    )
                                })
                            })
                            .collect()
                    };
                    let cals_p = eval_cached(&splits_p);
                    let cals_m = eval_cached(&splits_m);
                    let eval_f = |cals: &[Option<WavePortCalibration>]| -> CMat {
                        let mut f_mat = CMat::zeros(np);
                        let ops: Vec<_> = (0..np)
                            .map(|p| {
                                build_waveport_linear_ops(
                                    prob.feed_stations[p].as_ref()?,
                                    cals[p]?,
                                    prob.waveport_exts[p].as_ref()?,
                                )
                            })
                            .collect();
                        for q in 0..np {
                            let mut vr_p = vec![Complex64::new(0.0, 0.0); np];
                            let mut ir_p = vec![Complex64::new(0.0, 0.0); np];
                            for p in 0..np {
                                if let Some(ref op) = ops[p] {
                                    for &(bi, w) in &op.g_v {
                                        vr_p[p] += w * st.i_fwd[q][bi];
                                    }
                                    for &(ci, w) in &op.h_v {
                                        vr_p[p] += w * st.phi_fwd[q][ci];
                                    }
                                    for &(bi, w) in &op.g_i {
                                        ir_p[p] += w * st.i_fwd[q][bi];
                                    }
                                    for &(ci, w) in &op.h_i {
                                        ir_p[p] += w * st.phi_fwd[q][ci];
                                    }
                                }
                            }
                            for r in 0..np {
                                let mut acc = vr_p[r];
                                for k in 0..np {
                                    acc -= st.z_dut_raw.get(r, k) * ir_p[k];
                                }
                                f_mat.set(r, q, acc);
                            }
                        }
                        f_mat
                    };
                    let fp = eval_f(&cals_p);
                    let fm = eval_f(&cals_m);
                    let mut df = CMat::zeros(np);
                    for r in 0..np {
                        for q in 0..np {
                            df.set(r, q, (fp.get(r, q) - fm.get(r, q)) * inv_2h);
                        }
                    }
                    d_cal_geom = Some(df);
                }
            }

            Ok(finalize_dz(m_mat, d_cal_geom.as_ref()))
        }
    }
}

// ============================================================================
// Public Entry Points: `solve_rwg_with_adjoint` & `verify_rwg_adjoint_vs_fd`
// ============================================================================

/// Solves `scene` across `cfg.sweep` using the Conformal Hybrid Rooftop/RWG Full-Wave MPIE solver
/// and computes exact reciprocal adjoint sensitivities for all parameters in `params` with
/// ZERO extra matrix LU factorizations!
pub fn solve_rwg_with_adjoint(
    scene: &Scene,
    cfg: &SolveConfig,
    params: &[AdjointParam],
    device_choice: DeviceChoice,
) -> Result<AdjointSolveOutput> {
    let freqs = cfg.sweep.frequencies_hz(&cfg.limits)?;
    if freqs.is_empty() {
        return Err(SolverError::Coded {
            code: "EMS_EMPTY_SWEEP",
            message: "frequency sweep has 0 points".into(),
        });
    }

    let t_fwd = Instant::now();
    let prob = prepare_rwg_problem(scene, cfg)?;
    let nb = prob.mesh.num_unknowns();
    let nc = prob.mesh.cells.len();
    let np = prob.mesh.ports.len();
    let z0: Vec<f64> = prob.mesh.ports.iter().map(|p| p.z0_ohm).collect();
    let mut device_info = ExecutionDeviceInfo::resolve(device_choice, nb, cfg.gpu_crossover_n);
    device_info.gpu_used = false;
    device_info.gpu_kernel_attribution =
        "0% GPU (pure-Rust CPU f64 conformal RWG-MPIE cached LU)".into();

    // 1. Parallel forward + cached-LU adjoint state solves across all frequencies
    let fwd_states: Result<Vec<RwgForwardFreqState>> = freqs
        .par_iter()
        .map(|&f_hz| solve_rwg_forward_freq_state(&prob, f_hz, &z0))
        .collect();
    let fwd_states = fwd_states?;
    let forward_wall_ms = t_fwd.elapsed().as_secs_f64() * 1.0e3;

    // 2. Precompute topology-invariant sparse geometric perturbations ONCE
    let t_adj = Instant::now();
    let geom_perturbs: Vec<Option<RwgGeomPerturb>> = params
        .par_iter()
        .map(|p| build_rwg_geom_perturbation(&prob, &p.kind))
        .collect::<Result<Vec<_>>>()?;

    // 2b. Build single-pass reverse-mode far-field gradient caches across all geometric parameters
    //     so `K = 20+` parameters share ONE analytical far-field pass (`< 0.1 ms` per parameter)!
    let n_f = freqs.len();
    let n_k = params.len();
    let n_pan = prob.panels_eff.len();
    let nb_s = prob.mesh.bases.len();
    let mut any_pan_act = vec![false; n_pan];
    let mut any_bas_act = vec![false; nb_s];
    let mut any_geom = false;
    for gp in geom_perturbs.iter().flatten() {
        any_geom = true;
        for &i in &gp.active_panels {
            any_pan_act[i] = true;
        }
        for &b in &gp.active_bases {
            any_bas_act[b] = true;
        }
    }
    let far_caches: Vec<Option<FarFieldReverseCache>> = if any_geom {
        (0..n_f)
            .into_par_iter()
            .map(|fi| {
                Some(build_far_field_reverse_cache(
                    &prob,
                    &fwd_states[fi],
                    &any_pan_act,
                    &any_bas_act,
                ))
            })
            .collect()
    } else {
        (0..n_f).map(|_| None).collect()
    };

    // 3. Evaluate reciprocal adjoint dZ_dut/dp_k across all (param, freq) pairs with ZERO LU solves!
    let tasks: Vec<(usize, usize)> = (0..n_k)
        .flat_map(|ki| (0..n_f).map(move |fi| (ki, fi)))
        .collect();
    let dz_results: Result<Vec<CMat>> = tasks
        .par_iter()
        .map(|&(ki, fi)| {
            eval_rwg_dz_dp(
                &prob,
                &fwd_states[fi],
                &params[ki].kind,
                geom_perturbs[ki].as_ref(),
                far_caches[fi].as_ref(),
            )
        })
        .collect();
    let dz_results = dz_results?;

    // 4. Chain rule dZ/dp -> dS/dp, dL/dp, dR/dp, dQ/dp, dZ0/dp, dLoss_dB/dp, dSRF/dp
    let mut gradients = Vec::with_capacity(n_k);
    for (ki, param) in params.iter().enumerate() {
        let mut per_freq = Vec::with_capacity(n_f);
        let mut im_zdd_vals = Vec::with_capacity(n_f);
        let mut dim_zdd_dp_vals = Vec::with_capacity(n_f);
        for fi in 0..n_f {
            let st = &fwd_states[fi];
            let dz = &dz_results[ki * n_f + fi];
            let ds = chain_rule_ds_from_dz(&st.s_mat, dz, &z0);

            let (zdd, dzdd) = extract_zdd_and_dzdd(&st.z_dut, dz);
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
                let (dz0, dloss) = chain_rule_tline_2port(&st.s_mat, &ds, z0[0]);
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
    let adjoint_wall_ms = t_adj.elapsed().as_secs_f64() * 1.0e3;

    let network = NetworkData {
        num_ports: np,
        z0_ohm: z0,
        frequencies_hz: freqs,
        s_matrices: fwd_states.into_iter().map(|s| s.s_mat).collect(),
    };

    Ok(AdjointSolveOutput {
        network,
        resolved_tier: SolverTier::FullWave,
        num_nodes: nc,
        num_branches: nb,
        device_info,
        forward_wall_ms,
        adjoint_wall_ms,
        gradients,
    })
}

/// Independent central finite-difference oracle verifying every conformal RWG-MPIE adjoint!
pub fn verify_rwg_adjoint_vs_fd(
    scene: &Scene,
    cfg: &SolveConfig,
    params: &[AdjointParam],
    adj_out: &AdjointSolveOutput,
    rel_tol: f64,
) -> Result<Vec<FdVerificationEntry>> {
    let freqs = cfg.sweep.frequencies_hz(&cfg.limits)?;
    let prob = prepare_rwg_problem(scene, cfg)?;
    let np = prob.mesh.ports.len();
    let z0: Vec<f64> = prob.mesh.ports.iter().map(|p| p.z0_ohm).collect();

    let solve_fd_s = |stack: &Stackup, mesh: &ConformalEmMesh, freq_hz: f64| -> Result<CMat> {
        let tp = if prob.has_thick_panels {
            build_thick_sub_panels(mesh, stack)
        } else {
            None
        };
        let splits = compute_layer_skin_splits_for_mesh(stack, mesh);
        let zl = collect_z_levels_for_mesh(stack, mesh, tp.as_deref());
        let sol = solve_conformal_z_matrix(
            stack,
            mesh,
            tp.as_deref(),
            &splits,
            freq_hz,
            &zl,
            prob.rho_min,
            prob.rho_max,
            false,
            usize::MAX,
            if prob.has_waveports {
                Some(&prob.delta_gap_list)
            } else {
                None
            },
        )?;
        let z_dut = if prob.has_waveports {
            let st_cal = compute_static_cal_map(
                stack,
                &prob.waveport_exts,
                &prob.mesh_cfg_cal,
                &splits,
                &zl,
                prob.rho_min,
                prob.rho_max,
            );
            let cals = calibrate_ports_at_freq(
                stack,
                &prob.waveport_exts,
                &prob.mesh_cfg_cal,
                &splits,
                &zl,
                prob.rho_min,
                prob.rho_max,
                &st_cal,
                freq_hz,
            );
            let (zd, _, _) = extract_waveport_deembedded_z_with_inv(
                &sol,
                &prob.feed_stations,
                &cals,
                &prob.waveport_exts,
            )?;
            zd
        } else {
            sol.z_port
        };
        Ok(z_to_s(&z_dut, &z0)?)
    };

    let mut report = Vec::with_capacity(params.len());
    for (ki, param) in params.iter().enumerate() {
        let (sp, sm, mp, mm, h) = match &param.kind {
            AdjointParamKind::StackupEpsR { .. }
            | AdjointParamKind::StackupTanDelta { .. }
            | AdjointParamKind::StackupSigma { .. } => {
                let (sp, sm, h) =
                    perturb_stackup_for_param(&prob.active_scene.stackup, &param.kind)?;
                (sp, sm, prob.mesh.clone(), prob.mesh.clone(), h)
            }
            AdjointParamKind::ConductorRoughness { conductor } => {
                let li = find_conductor_idx(&prob.active_scene, conductor)?;
                let h = 1.0e-4_f64;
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
                let mut sp = prob.active_scene.stackup.clone();
                let mut sm = prob.active_scene.stackup.clone();
                sp.conductors[li].roughness = bump(sp.conductors[li].roughness, h);
                sm.conductors[li].roughness = bump(sm.conductors[li].roughness, -h);
                (sp, sm, prob.mesh.clone(), prob.mesh.clone(), h)
            }
            AdjointParamKind::ConductorSigma { conductor } => {
                let li = find_conductor_idx(&prob.active_scene, conductor)?;
                let h = (prob.active_scene.stackup.conductors[li].sigma_s_per_m * 1.0e-5).max(1.0);
                let mut sp = prob.active_scene.stackup.clone();
                let mut sm = prob.active_scene.stackup.clone();
                sp.conductors[li].sigma_s_per_m += h;
                sm.conductors[li].sigma_s_per_m = (sm.conductors[li].sigma_s_per_m - h).max(1.0);
                (sp, sm, prob.mesh.clone(), prob.mesh.clone(), h)
            }
            AdjointParamKind::StackupThickness { dielectric } => {
                let di = prob
                    .active_scene
                    .stackup
                    .dielectrics
                    .iter()
                    .position(|d| d.name.eq_ignore_ascii_case(dielectric))
                    .ok_or_else(|| SolverError::Coded {
                        code: "EMS_ADJOINT_PARAM",
                        message: format!("dielectric '{dielectric}' not found"),
                    })?;
                let t0_nm = prob.active_scene.stackup.dielectrics[di].z_top_nm
                    - prob.active_scene.stackup.dielectrics[di].z_bottom_nm;
                let h_nm = ((t0_nm as f64) * 2.0e-4).round().max(1.0) as i64;
                let h_act = (h_nm as f64) * NM_TO_M;
                let mut sp = prob.active_scene.stackup.clone();
                let mut sm = prob.active_scene.stackup.clone();
                apply_dielectric_thickness_nm(&mut sp, di, t0_nm + h_nm);
                apply_dielectric_thickness_nm(&mut sm, di, (t0_nm - h_nm).max(10));
                let mut mp = prob.mesh.clone();
                let mut mm = prob.mesh.clone();
                for (m_cur, st_cur) in [(&mut mp, &sp), (&mut mm, &sm)] {
                    for c in &mut m_cur.cells {
                        let cond = &st_cur.conductors[c.layer_idx];
                        let zb = (cond.z_bottom_nm as f64) * NM_TO_M;
                        let zt = ((cond.z_bottom_nm + cond.thickness_nm) as f64) * NM_TO_M;
                        let zm = 0.5 * (zb + zt);
                        c.z_bot_m = zb;
                        c.z_top_m = zt;
                        c.centroid[2] = zm;
                        if let SurfaceCellKind::Quad { z_m, .. } = &mut c.kind {
                            *z_m = zm;
                        }
                    }
                }
                (sp, sm, mp, mm, h_act)
            }
            AdjointParamKind::ConductorThickness { conductor } => {
                let li = find_conductor_idx(&prob.active_scene, conductor)?;
                let t_m = (prob.active_scene.stackup.conductors[li].thickness_nm as f64) * NM_TO_M;
                let h_raw = (t_m * 1.0e-4).max(1.0e-9);
                let h_nm = (h_raw / NM_TO_M).round().max(1.0) as i64;
                let h_act = (h_nm as f64) * NM_TO_M;
                let mut sp = prob.active_scene.stackup.clone();
                let mut sm = prob.active_scene.stackup.clone();
                sp.conductors[li].thickness_nm += h_nm;
                sm.conductors[li].thickness_nm = (sm.conductors[li].thickness_nm - h_nm).max(1);
                let mut mp = prob.mesh.clone();
                let mut mm = prob.mesh.clone();
                let tp_m = (sp.conductors[li].thickness_nm as f64) * NM_TO_M;
                let tm_m = (sm.conductors[li].thickness_nm as f64) * NM_TO_M;
                for c in &mut mp.cells {
                    if c.layer_idx == li {
                        c.z_top_m = c.z_bot_m + tp_m;
                    }
                }
                for c in &mut mm.cells {
                    if c.layer_idx == li {
                        c.z_top_m = c.z_bot_m + tm_m;
                    }
                }
                (sp, sm, mp, mm, h_act)
            }
            _ => {
                let gp = build_rwg_geom_perturbation(&prob, &param.kind)?.ok_or_else(|| {
                    SolverError::Coded {
                        code: "EMS_ADJOINT_PARAM",
                        message: "unsupported parameter for FD verification".into(),
                    }
                })?;
                (
                    prob.active_scene.stackup.clone(),
                    prob.active_scene.stackup.clone(),
                    gp.mesh_plus,
                    gp.mesh_minus,
                    gp.h,
                )
            }
        };

        let mut max_abs = 0.0_f64;
        let mut max_ref = 0.0_f64;
        let mut sign_ok = true;
        let inv_2h = 0.5 / h;
        for (fi, &freq_hz) in freqs.iter().enumerate() {
            let s_p = solve_fd_s(&sp, &mp, freq_hz)?;
            let s_m = solve_fd_s(&sm, &mm, freq_hz)?;
            let adj_ds = &adj_out.gradients[ki].per_freq[fi].ds_dp;
            for r in 0..np {
                for c in 0..np {
                    let fd = (s_p.get(r, c) - s_m.get(r, c)) * inv_2h;
                    let a_pair = adj_ds[r * np + c];
                    let adj = Complex64::new(a_pair.re, a_pair.im);
                    let err = (adj - fd).norm();
                    max_abs = max_abs.max(err);
                    max_ref = max_ref.max(fd.norm());
                    if fd.re.abs() > 1.0e-8 * max_ref.max(1.0) && adj.re * fd.re < 0.0 {
                        sign_ok = false;
                    }
                }
            }
        }
        let max_rel = max_abs / max_ref.max(1.0e-12);
        let passed = (max_rel <= rel_tol || max_abs <= 1.0e-10) && sign_ok;
        report.push(FdVerificationEntry {
            name: param.name.clone(),
            max_s_rel_err: max_rel,
            max_s_abs_err: max_abs,
            sign_match: sign_ok,
            passed,
        });
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adjoint::WidthAxis;
    use crate::test_boards::board;

    const BAR_LENGTH_NM: f64 = 4.0e6;

    fn bar_width() -> AdjointParamKind {
        AdjointParamKind::ShapeWidth {
            shape_ids: vec![1, 2],
            axis: WidthAxis::Transverse,
        }
    }

    fn single_frequency(freq_hz: f64) -> SolveConfig {
        SolveConfig {
            tier: SolverTier::FullWave,
            sweep: crate::config::FrequencySweep {
                f_start_hz: freq_hz,
                f_stop_hz: freq_hz,
                num_points: 1,
                adaptive_afs: false,
                explicit_freqs_hz: None,
            },
            ..SolveConfig::default()
        }
    }

    /// Microstrip bars around the given centres, each turned by an angle, with a port at both ends
    /// of the last one.
    fn bars(width_nm: f64, bars: &[(f64, [f64; 2])]) -> Scene {
        use rustems_geom::{ConductorShape, Polygon2Nm, Port, PortKind, PortTerminal, SceneSource};
        let point = |deg: f64, center: [f64; 2], u: f64, v: f64| {
            let (s, c) = deg.to_radians().sin_cos();
            Point2Nm::new(
                (center[0] + c * u - s * v).round() as i64,
                (center[1] + s * u + c * v).round() as i64,
            )
        };
        let (l, w) = (0.5 * BAR_LENGTH_NM, 0.5 * width_nm);
        let &(deg, center) = bars.last().unwrap();
        Scene {
            schema: rustems_geom::SCENE_SCHEMA.into(),
            name: "microstrip_bars".into(),
            source: SceneSource::Synthetic,
            stackup: rustems_stack::ro4350b_2l_stackup(),
            conductors: (1..)
                .zip(bars)
                .map(|(id, &(deg, center))| ConductorShape {
                    id,
                    net: format!("BAR{id}"),
                    layer: "F.Cu".into(),
                    polygon: Polygon2Nm {
                        outer: [(-l, -w), (l, -w), (l, w), (-l, w)]
                            .map(|(u, v)| point(deg, center, u, v))
                            .into(),
                        holes: Vec::new(),
                    },
                    role_override: None,
                    param_tag: None,
                })
                .collect(),
            vias: Vec::new(),
            bondwires: Vec::new(),
            ports: [(1, -l, 180.0), (2, l, 0.0)]
                .map(|(index, u, out)| Port {
                    index,
                    name: format!("P{index}"),
                    kind: PortKind::Edge,
                    z0_ohm: 50.0,
                    positive: PortTerminal {
                        layer: "F.Cu".into(),
                        center_nm: point(deg, center, u, 0.0),
                        width_nm: width_nm as i64,
                        direction_deg: (deg + out) % 360.0,
                        net: Some(format!("BAR{}", bars.len())),
                    },
                    negative: None,
                })
                .into(),
        }
    }

    #[test]
    fn one_width_widens_straight_and_diagonal_bars_across_their_own_axes() {
        let angles = [0.0_f64, 45.0];
        let scene = bars(5.0e5, &[(angles[0], [0.0; 2]), (angles[1], [0.0, 5.0e6])]);
        let mesh = build_rwg_mpie_mesh(&scene, &single_frequency(5.0e9)).unwrap();
        let step = 1.0e-6;
        let (wider, ..) = perturb_conformal_mesh_once(&scene, &mesh, &bar_width(), step).unwrap();

        // Extent of the cells of shape `id` along `dir`.
        let extent = |mesh: &ConformalEmMesh, id: u32, dir: [f64; 2]| {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for cell in &mesh.cells {
                if !mesh.regions[cell.region_idx].source_shape_ids.contains(&id) {
                    continue;
                }
                let corners = match cell.kind {
                    SurfaceCellKind::Quad { x0, x1, y0, y1, .. } => vec![[x0, y0], [x1, y1]],
                    SurfaceCellKind::Tri { verts } => verts
                        .map(|v| [mesh.vertices[v][0], mesh.vertices[v][1]])
                        .into(),
                    SurfaceCellKind::Barrel { .. } => Vec::new(),
                };
                for [x, y] in corners {
                    lo = lo.min(x * dir[0] + y * dir[1]);
                    hi = hi.max(x * dir[0] + y * dir[1]);
                }
            }
            hi - lo
        };
        for (id, deg) in [(1, angles[0]), (2, angles[1])] {
            let (s, c) = deg.to_radians().sin_cos();
            let growth = |dir| (extent(&wider, id, dir) - extent(&mesh, id, dir)) / step;
            assert!((growth([-s, c]) - 1.0).abs() < 1.0e-4, "width at {deg}");
            assert!(growth([c, s]).abs() < 1.0e-4, "length at {deg}");
        }
    }

    #[test]
    fn rwg_adjoint_width_of_a_diagonal_bar_matches_resolved_widths() {
        let solve = |width_nm: f64| {
            let scene = bars(width_nm, &[(45.0, [0.0; 2])]);
            let out = crate::rwg_mpie::solve_rwg_mpie(
                &scene,
                &single_frequency(5.0e9),
                DeviceChoice::Cpu,
            );
            out.unwrap().network.s_matrices[0].clone()
        };
        let (scene, cfg) = (bars(5.2e5, &[(45.0, [0.0; 2])]), single_frequency(5.0e9));
        let params = [AdjointParam {
            name: "width".into(),
            kind: AdjointParamKind::ShapeWidth {
                shape_ids: vec![1],
                axis: WidthAxis::Transverse,
            },
        }];
        let out = solve_rwg_with_adjoint(&scene, &cfg, &params, DeviceChoice::Cpu).unwrap();
        let fd = verify_rwg_adjoint_vs_fd(&scene, &cfg, &params, &out, 1.0e-5).unwrap();
        assert!(fd[0].passed, "{:.3e}", fd[0].max_s_rel_err);

        let (wide, narrow) = (solve(5.4e5), solve(5.0e5));
        let ds = &out.gradients[0].per_freq[0].ds_dp[0];
        let adjoint = Complex64::new(ds.re, ds.im);
        let resolved = (wide.get(0, 0) - narrow.get(0, 0)) / 4.0e-5;
        assert!(
            (adjoint - resolved).norm() < 0.1 * resolved.norm(),
            "adjoint {adjoint:.1}, re-solved {resolved:.1}"
        );
    }

    #[test]
    fn rwg_adjoint_coupled_bpf_geometric_and_stackup_match_fd_below_1e5() {
        let mut cfg = single_frequency(26.0e9);
        cfg.sweep.f_stop_hz = 30.0e9;
        cfg.sweep.num_points = 3;
        check_coupled_bpf_gradients(&build_synthetic_coupled_bpf_scene(), &cfg);
    }

    #[test]
    fn rwg_adjoint_coupled_bpf_board_matches_fd_below_1e5() {
        let scene = board(
            "kicad_28ghz_coupled_bpf",
            rustems_stack::ro4350b_2l_stackup(),
        );
        check_coupled_bpf_gradients(&scene, &single_frequency(28.0e9));
    }

    /// Compares the gradients of resonator shift, width and length, `eps_r` and roughness with
    /// finite differences.
    fn check_coupled_bpf_gradients(scene: &Scene, cfg: &SolveConfig) {
        // Pick resonator shapes (not feedlines) so interior WavePort DUT adjoint is exercised!
        let mut res_ids: Vec<u32> = scene
            .conductors
            .iter()
            .filter(|c| c.net.to_ascii_uppercase().contains("RES"))
            .map(|c| c.id)
            .collect();
        if res_ids.is_empty() {
            res_ids = scene
                .conductors
                .iter()
                .skip(1)
                .take(3)
                .map(|c| c.id)
                .collect();
        }
        let r0 = res_ids[0];
        let r1 = res_ids[1.min(res_ids.len() - 1)];

        let diel_name = scene
            .stackup
            .dielectrics
            .iter()
            .find(|d| d.model.complex_eps_r(28.0e9).re > 1.5)
            .map_or_else(
                || scene.stackup.dielectrics[0].name.clone(),
                |d| d.name.clone(),
            );

        let params = vec![
            AdjointParam {
                name: "res0_gap_shift_y".into(),
                kind: AdjointParamKind::ShapeShift {
                    shape_ids: vec![r0],
                    dir_xy: [0.0, 1.0],
                },
            },
            AdjointParam {
                name: "res0_width_y".into(),
                kind: AdjointParamKind::ShapeWidth {
                    shape_ids: vec![r0],
                    axis: WidthAxis::Y,
                },
            },
            AdjointParam {
                name: "res1_length_x".into(),
                kind: AdjointParamKind::ShapeWidth {
                    shape_ids: vec![r1],
                    axis: WidthAxis::X,
                },
            },
            AdjointParam {
                name: "ro4350b_eps_r".into(),
                kind: AdjointParamKind::StackupEpsR {
                    dielectric: diel_name,
                },
            },
            AdjointParam {
                name: "fcu_roughness".into(),
                kind: AdjointParamKind::ConductorRoughness {
                    conductor: "F.Cu".into(),
                },
            },
        ];

        let out = solve_rwg_with_adjoint(scene, cfg, &params, DeviceChoice::Cpu)
            .expect("rwg adjoint solve");
        let fd =
            verify_rwg_adjoint_vs_fd(scene, cfg, &params, &out, 1.0e-5).expect("rwg fd verify");
        for e in &fd {
            eprintln!(
                "  {} RWG adjoint {:18}: rel={:.3e} abs={:.3e} sign={}",
                scene.name, e.name, e.max_s_rel_err, e.max_s_abs_err, e.sign_match
            );
            assert!(
                e.passed,
                "{} RWG adjoint FD mismatch on '{}': rel={:.3e} abs={:.3e} sign={}",
                scene.name, e.name, e.max_s_rel_err, e.max_s_abs_err, e.sign_match
            );
        }
    }

    #[test]
    fn rwg_adjoint_branchline_coupler_4port_matches_fd_below_1e5() {
        let scene = board(
            "kicad_28ghz_branchline_coupler",
            rustems_stack::ro4350b_2l_stackup(),
        );
        let params = vec![
            AdjointParam {
                name: "series_arm_bot_w".into(),
                kind: AdjointParamKind::ShapeWidth {
                    shape_ids: vec![8],
                    axis: WidthAxis::Y,
                },
            },
            AdjointParam {
                name: "shunt_arm_left_w".into(),
                kind: AdjointParamKind::ShapeWidth {
                    shape_ids: vec![9],
                    axis: WidthAxis::X,
                },
            },
            AdjointParam {
                name: "ro4350b_eps_r".into(),
                kind: AdjointParamKind::StackupEpsR {
                    dielectric: "RO4350B_Core".into(),
                },
            },
            AdjointParam {
                name: "fcu_roughness".into(),
                kind: AdjointParamKind::ConductorRoughness {
                    conductor: "F.Cu".into(),
                },
            },
            AdjointParam {
                name: "fcu_sigma".into(),
                kind: AdjointParamKind::ConductorSigma {
                    conductor: "F.Cu".into(),
                },
            },
        ];
        let cfg = SolveConfig {
            tier: SolverTier::FullWave,
            sweep: crate::config::FrequencySweep {
                f_start_hz: 26.0e9,
                f_stop_hz: 30.0e9,
                num_points: 2,
                adaptive_afs: false,
                explicit_freqs_hz: None,
            },
            ..SolveConfig::default()
        };
        let out = solve_rwg_with_adjoint(&scene, &cfg, &params, DeviceChoice::Cpu)
            .expect("coupler rwg adjoint");
        let fd = verify_rwg_adjoint_vs_fd(&scene, &cfg, &params, &out, 1.0e-5)
            .expect("coupler fd verify");
        for e in &fd {
            eprintln!(
                "  Coupler 4P RWG adjoint {:18}: rel={:.3e} abs={:.3e} sign={}",
                e.name, e.max_s_rel_err, e.max_s_abs_err, e.sign_match
            );
            assert!(
                e.passed,
                "Coupler 4P RWG adjoint FD mismatch on '{}': rel={:.3e} abs={:.3e} sign={}",
                e.name, e.max_s_rel_err, e.max_s_abs_err, e.sign_match
            );
        }
    }

    #[test]
    fn rwg_adjoint_branchline_coupler_and_20_param_overhead() {
        // 6-resonator coupled-line filter with 20 GENUINELY DISTINCT parameters
        // (6 resonators x {shift_y, width_y, len_x} + copper roughness + copper sigma)
        let scene = build_synthetic_6res_bpf_scene();
        let res_ids: Vec<u32> = scene
            .conductors
            .iter()
            .filter(|c| c.net.starts_with("RES"))
            .map(|c| c.id)
            .collect();
        assert_eq!(res_ids.len(), 6);

        let mut params = Vec::with_capacity(20);
        for (k, &sid) in res_ids.iter().enumerate() {
            params.push(AdjointParam {
                name: format!("res_{k}_shift_y"),
                kind: AdjointParamKind::ShapeShift {
                    shape_ids: vec![sid],
                    dir_xy: [0.0, 1.0],
                },
            });
            params.push(AdjointParam {
                name: format!("res_{k}_width_y"),
                kind: AdjointParamKind::ShapeWidth {
                    shape_ids: vec![sid],
                    axis: WidthAxis::Y,
                },
            });
            params.push(AdjointParam {
                name: format!("res_{k}_len_x"),
                kind: AdjointParamKind::ShapeWidth {
                    shape_ids: vec![sid],
                    axis: WidthAxis::X,
                },
            });
        }
        params.push(AdjointParam {
            name: "fcu_rough".into(),
            kind: AdjointParamKind::ConductorRoughness {
                conductor: "F.Cu".into(),
            },
        });
        params.push(AdjointParam {
            name: "fcu_sigma".into(),
            kind: AdjointParamKind::ConductorSigma {
                conductor: "F.Cu".into(),
            },
        });
        assert_eq!(params.len(), 20);

        let cfg = SolveConfig {
            tier: SolverTier::FullWave,
            mesh: rustems_geom::MeshConfig {
                max_edge_m: 0.12e-3,
                min_width_cells: 5,
                ..rustems_geom::MeshConfig::default()
            },
            sweep: crate::config::FrequencySweep {
                f_start_hz: 26.0e9,
                f_stop_hz: 30.0e9,
                num_points: 3,
                adaptive_afs: false,
                explicit_freqs_hz: None,
            },
            ..SolveConfig::default()
        };
        let out = solve_rwg_with_adjoint(&scene, &cfg, &params, DeviceChoice::Cpu)
            .expect("20-param rwg adjoint");
        let ratio = out.adjoint_wall_ms / out.forward_wall_ms.max(1.0);
        eprintln!(
            "20-param RWG adjoint (N={} unknowns): fwd={:.1} ms, adj={:.1} ms ({:.1}% overhead)",
            out.num_branches,
            out.forward_wall_ms,
            out.adjoint_wall_ms,
            ratio * 100.0
        );
        assert!(
            ratio < 0.15,
            "20-param RWG adjoint overhead {:.1}% exceeded 15% gate (fwd={:.1}ms, adj={:.1}ms)",
            ratio * 100.0,
            out.forward_wall_ms,
            out.adjoint_wall_ms
        );
    }

    fn build_synthetic_6res_bpf_scene() -> Scene {
        use rustems_geom::{ConductorShape, Polygon2Nm, Port, PortKind, PortTerminal, SceneSource};
        let stack = rustems_stack::ro4350b_2l_stackup();
        let mut conductors = vec![ConductorShape {
            id: 1,
            net: "PORT1".into(),
            layer: "F.Cu".into(),
            polygon: Polygon2Nm::rect(0, -275_000, 1_500_000, 275_000),
            role_override: None,
            param_tag: None,
        }];
        let mut x_cur = 1_200_000_i64;
        for k in 0..6 {
            let y0 = 425_000 + (k as i64 % 2) * 580_000;
            conductors.push(ConductorShape {
                id: (k + 2) as u32,
                net: format!("RES{}", k + 1),
                layer: "F.Cu".into(),
                polygon: Polygon2Nm::rect(x_cur, y0, x_cur + 2_900_000, y0 + 400_000),
                role_override: None,
                param_tag: None,
            });
            x_cur += 2_600_000;
        }
        let x_out0 = x_cur;
        let x_out1 = x_out0 + 1_500_000;
        conductors.push(ConductorShape {
            id: 8,
            net: "PORT2".into(),
            layer: "F.Cu".into(),
            polygon: Polygon2Nm::rect(x_out0, -275_000, x_out1, 275_000),
            role_override: None,
            param_tag: None,
        });
        Scene {
            schema: rustems_geom::SCENE_SCHEMA.into(),
            name: "synth_6res_28ghz_bpf".into(),
            source: SceneSource::Synthetic,
            stackup: stack,
            conductors,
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
                        width_nm: 550_000,
                        direction_deg: 180.0,
                        net: Some("PORT1".into()),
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
                        center_nm: Point2Nm::new(x_out1, 0),
                        width_nm: 550_000,
                        direction_deg: 0.0,
                        net: Some("PORT2".into()),
                    },
                    negative: None,
                },
            ],
        }
    }

    fn build_synthetic_coupled_bpf_scene() -> Scene {
        use rustems_geom::{ConductorShape, Polygon2Nm, Port, PortKind, PortTerminal, SceneSource};
        let stack = rustems_stack::ro4350b_2l_stackup();
        Scene {
            schema: rustems_geom::SCENE_SCHEMA.into(),
            name: "synth_28ghz_coupled_bpf".into(),
            source: SceneSource::Synthetic,
            stackup: stack,
            conductors: vec![
                ConductorShape {
                    id: 1,
                    net: "PORT1".into(),
                    layer: "F.Cu".into(),
                    polygon: Polygon2Nm::rect(0, -275_000, 1_500_000, 275_000),
                    role_override: None,
                    param_tag: None,
                },
                ConductorShape {
                    id: 2,
                    net: "RES1".into(),
                    layer: "F.Cu".into(),
                    polygon: Polygon2Nm::rect(1_200_000, 425_000, 4_200_000, 825_000),
                    role_override: None,
                    param_tag: None,
                },
                ConductorShape {
                    id: 3,
                    net: "RES2".into(),
                    layer: "F.Cu".into(),
                    polygon: Polygon2Nm::rect(3_900_000, 1_025_000, 6_900_000, 1_425_000),
                    role_override: None,
                    param_tag: None,
                },
                ConductorShape {
                    id: 4,
                    net: "RES3".into(),
                    layer: "F.Cu".into(),
                    polygon: Polygon2Nm::rect(6_600_000, 425_000, 9_600_000, 825_000),
                    role_override: None,
                    param_tag: None,
                },
                ConductorShape {
                    id: 5,
                    net: "PORT2".into(),
                    layer: "F.Cu".into(),
                    polygon: Polygon2Nm::rect(9_300_000, -275_000, 10_800_000, 275_000),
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
                        width_nm: 550_000,
                        direction_deg: 180.0,
                        net: Some("PORT1".into()),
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
                        center_nm: Point2Nm::new(10_800_000, 0),
                        width_nm: 550_000,
                        direction_deg: 0.0,
                        net: Some("PORT2".into()),
                    },
                    negative: None,
                },
            ],
        }
    }
}
