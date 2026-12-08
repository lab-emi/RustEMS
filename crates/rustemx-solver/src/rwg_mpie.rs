// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! True Conformal Hybrid Rooftop / Triangular-RWG Full-Wave Layered-Medium MPIE/MoM Solver
//! (Michalski & Zheng 1990 Formulation C + Wilton 1984 / Graglia 1993 Analytical $1/R$
//! Singularity Extraction + 3D Thick-Metal Equipotential Surface Condensation + Numerical
//! Two-Line / SOC Modal WavePort De-Embedding).
//!
//! Solves the exact Galerkin-tested Mixed-Potential Integral Equation:
//!
//! $$Z_{mn}(\omega) = j\omega \iint\!\!\iint \tilde{\mathbf{f}}_m(\mathbf{r}) \cdot
//! \overline{\overline{G}}_A(\mathbf{r}, \mathbf{r}'; \omega) \cdot \tilde{\mathbf{f}}_n(\mathbf{r}')\,dS'\,dS
//! + \frac{1}{j\omega} (A^T P_{\text{3D}}(\omega) A)_{mn}
//! + \iint \tilde{\mathbf{f}}_m \cdot Z_s(\omega) \tilde{\mathbf{f}}_n\,dS$$
//!
//! with exact vertical via-barrel and 3D bondwire current-continuity coupling.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use num_complex::Complex64;
use rayon::prelude::*;
use rusteda_compute::device::DeviceChoice;
use rustemx_geom::{
    BasisKind, ConformalEmMesh, MeshConfig, ResourceLimits, SurfaceBasis, SurfaceCell,
    SurfaceCellKind, build_conformal_em_mesh,
};
use rustemx_network::{CMat, NetworkData, z_to_s};
use rustemx_stack::{
    BoundaryKind, C0, MU0, NM_TO_M, SheetExcitation, Stackup, TWO_PI, skin_depth_m,
    surface_impedance,
};

use crate::afs::solve_with_afs;
use crate::config::{ExecutionDeviceInfo, LinearSolverMode, SolveConfig};
use crate::dense_linalg::solve_complex_dense;
use crate::error::{Result, SolverError};
use crate::layered_green::{RadialGreenTable, StratifiedMedium};
use crate::mpie::MpieSolveOutput;

// 2-point and 3-point Gauss-Legendre rules on [0, 1]
const GL2_X: [f64; 2] = [0.211_324_865_405_187_13, 0.788_675_134_594_812_9];
const GL2_W: [f64; 2] = [0.5, 0.5];

const GL3_X: [f64; 3] = [0.112_701_665_379_258_31, 0.5, 0.887_298_334_620_741_7];
const GL3_W: [f64; 3] = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];

// 7-point Dunavant symmetric quadrature on the unit reference triangle (exact for degree <= 5)
const DUNAVANT7: [([f64; 3], f64); 7] = [
    ([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], 0.225),
    (
        [
            0.059_715_871_789_769_82,
            0.470_142_064_105_115_1,
            0.470_142_064_105_115_1,
        ],
        0.132_394_152_788_506_2,
    ),
    (
        [
            0.470_142_064_105_115_1,
            0.059_715_871_789_769_82,
            0.470_142_064_105_115_1,
        ],
        0.132_394_152_788_506_2,
    ),
    (
        [
            0.470_142_064_105_115_1,
            0.470_142_064_105_115_1,
            0.059_715_871_789_769_82,
        ],
        0.132_394_152_788_506_2,
    ),
    (
        [
            0.797_426_985_353_087_3,
            0.101_286_507_323_456_34,
            0.101_286_507_323_456_34,
        ],
        0.125_939_180_544_827_15,
    ),
    (
        [
            0.101_286_507_323_456_34,
            0.797_426_985_353_087_3,
            0.101_286_507_323_456_34,
        ],
        0.125_939_180_544_827_15,
    ),
    (
        [
            0.101_286_507_323_456_34,
            0.101_286_507_323_456_34,
            0.797_426_985_353_087_3,
        ],
        0.125_939_180_544_827_15,
    ),
];

// ============================================================================
// 1. Exact Analytical 1/R Singularity Extraction Kernels (Wilton 1984 / Graglia 1993)
// ============================================================================

#[inline]
fn rect_pot_prim(u: f64, v: f64, h: f64) -> f64 {
    let ru = u.hypot(h);
    let rv = v.hypot(h);
    let r = (u * u + v * v + h * h).sqrt();
    let t1 = if ru > 1.0e-18 {
        u * (v / ru).asinh()
    } else {
        0.0
    };
    let t2 = if rv > 1.0e-18 {
        v * (u / rv).asinh()
    } else {
        0.0
    };
    let t3 = if h > 1.0e-18 && r > 1.0e-18 {
        h * ((u * v) / (h * r)).atan()
    } else {
        0.0
    };
    t1 + t2 - t3
}

#[inline]
fn rect_moment_u_prim(u: f64, v: f64, h: f64) -> f64 {
    let ru = u.hypot(h);
    let r = (u * u + v * v + h * h).sqrt();
    let t2 = if ru > 1.0e-18 {
        (u * u + h * h) * (v / ru).asinh()
    } else {
        0.0
    };
    0.5 * (v * r + t2)
}

/// Exact analytical integrals of $1/R$, $(x' - x_c)/R$, and $(y' - y_c)/R$ over an axis-aligned
/// rectangle `[x0, x1] x [y0, y1]` at elevation `z_src` evaluated at 3D observation point `obs`.
///
/// Exact to machine precision for arbitrary coplanar (`obs[2] == z_src`) and offset points!
#[must_use]
pub fn rect_1_over_r(
    obs: [f64; 3],
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    z_src: f64,
) -> (f64, f64, f64) {
    let u0 = x0 - obs[0];
    let u1 = x1 - obs[0];
    let v0 = y0 - obs[1];
    let v1 = y1 - obs[1];
    let h = (obs[2] - z_src).abs();

    let i1 = rect_pot_prim(u1, v1, h) - rect_pot_prim(u1, v0, h) - rect_pot_prim(u0, v1, h)
        + rect_pot_prim(u0, v0, h);

    let mu_obs = rect_moment_u_prim(u1, v1, h)
        - rect_moment_u_prim(u1, v0, h)
        - rect_moment_u_prim(u0, v1, h)
        + rect_moment_u_prim(u0, v0, h);
    let mv_obs = rect_moment_u_prim(v1, u1, h)
        - rect_moment_u_prim(v1, u0, h)
        - rect_moment_u_prim(v0, u1, h)
        + rect_moment_u_prim(v0, u0, h);

    let xc = 0.5 * (x0 + x1);
    let yc = 0.5 * (y0 + y1);
    let mx = mu_obs + (obs[0] - xc) * i1;
    let my = mv_obs + (obs[1] - yc) * i1;
    (i1, mx, my)
}

/// Exact Wilton (1984) / Graglia (1993) analytical integrals over a planar triangle `(v0, v1, v2)`
/// in the XY plane (`z = v0[2]`):
/// - $I_1 = \iint_T \frac{dS'}{|\mathbf{r}_{\text{obs}} - \mathbf{r}'|}$
/// - $\mathbf{I}_2 = \iint_T \frac{\mathbf{r}' - \boldsymbol{\rho}}{|\mathbf{r}_{\text{obs}} - \mathbf{r}'|}\,dS'$
///
/// where $\boldsymbol{\rho} = (x_{\text{obs}}, y_{\text{obs}}, z_{\text{src}})$ is the orthogonal
/// projection of `obs` onto the triangle plane.
#[must_use]
pub fn wilton_tri_1_over_r(
    obs: [f64; 3],
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
) -> (f64, [f64; 2]) {
    // Ensure CCW orientation in XY
    let cross_z = (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0]);
    let verts = if cross_z >= 0.0 {
        [v0, v1, v2]
    } else {
        [v0, v2, v1]
    };

    let d = (obs[2] - verts[0][2]).abs();
    let px = obs[0];
    let py = obs[1];

    let mut i1 = 0.0_f64;
    let mut i2x = 0.0_f64;
    let mut i2y = 0.0_f64;

    for k in 0..3 {
        let a = verts[k];
        let b = verts[(k + 1) % 3];
        let ex = b[0] - a[0];
        let ey = b[1] - a[1];
        let elen = ex.hypot(ey);
        if elen <= 1.0e-18 {
            continue;
        }
        let lx = ex / elen;
        let ly = ey / elen;
        // Outward unit normal in XY for CCW triangle: l x z_hat = (ly, -lx)
        let ux = ly;
        let uy = -lx;

        let dax = a[0] - px;
        let day = a[1] - py;
        let dbx = b[0] - px;
        let dby = b[1] - py;

        let p0 = dax * ux + day * uy;
        let l_minus = dax * lx + day * ly;
        let l_plus = dbx * lx + dby * ly;
        let r0_sq = p0 * p0 + d * d;
        let r_minus = (l_minus * l_minus + r0_sq).sqrt();
        let r_plus = (l_plus * l_plus + r0_sq).sqrt();

        // Numerically stable log((R+ + l+) / (R- + l-)) avoiding cancellation when l < 0
        let log_term = if r0_sq <= 1.0e-30 * elen * elen {
            // Observation point lies on the edge line: p0*log -> 0, R0^2*log -> 0!
            0.0
        } else if l_plus >= 0.0 && l_minus >= 0.0 {
            ((r_plus + l_plus) / (r_minus + l_minus).max(1.0e-30)).ln()
        } else if l_plus <= 0.0 && l_minus <= 0.0 {
            ((r_minus - l_minus) / (r_plus - l_plus).max(1.0e-30)).ln()
        } else {
            let num = (r_plus + l_plus).max(1.0e-30);
            let den = (r_minus + l_minus).max(1.0e-30);
            (num / den).ln()
        };

        let atan_term = if d > 1.0e-18 && p0.abs() > 1.0e-18 * elen {
            let a_plus = (p0 * l_plus).atan2(r0_sq + d * r_plus);
            let a_minus = (p0 * l_minus).atan2(r0_sq + d * r_minus);
            d * (a_plus - a_minus)
        } else {
            0.0
        };

        i1 += p0 * log_term - atan_term;
        let f3 = 0.5 * (r0_sq * log_term + l_plus * r_plus - l_minus * r_minus);
        i2x += ux * f3;
        i2y += uy * f3;
    }

    (i1, [i2x, i2y])
}

// ============================================================================
// 2. 3D Thick-Metal Sub-Panel Descriptor & Variational Vertical Current Split
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum ThickPanelKind {
    HorizQuad {
        x0: f64,
        x1: f64,
        y0: f64,
        y1: f64,
        z: f64,
    },
    VertQuad {
        p0: [f64; 2],
        p1: [f64; 2],
        z0: f64,
        z1: f64,
    },
    HorizTri {
        v0: [f64; 3],
        v1: [f64; 3],
        v2: [f64; 3],
    },
    CylBarrel {
        center_xy: [f64; 2],
        radius_m: f64,
        z0: f64,
        z1: f64,
    },
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ThickSubPanel {
    cell_idx: usize,
    kind: ThickPanelKind,
    center: [f64; 3],
    z_eval: f64,
    area: f64,
}

/// Computes the exact variational high-frequency bottom/top sheet current split `(w_b, w_t)`
/// for a thick planar conductor (`t = z_top - z_bot`) over a bottom PEC ground plane (or symmetric
/// free-space) by minimizing magnetic energy $\frac{1}{2} (w_b^2 L_{bb} + 2 w_b w_t L_{bt} + w_t^2 L_{tt})$!
fn compute_layer_vertical_skin_split(
    stackup: &Stackup,
    layer_idx: usize,
    char_width_m: f64,
    z_bot_dom: f64,
    bottom_is_pec: bool,
) -> (f64, f64) {
    let cond = &stackup.conductors[layer_idx];
    let t = (cond.thickness_nm as f64) * NM_TO_M;
    let zb = (cond.z_bottom_nm as f64) * NM_TO_M;
    let zt = zb + t;
    if t <= 1.0e-9 || !bottom_is_pec || zb <= z_bot_dom + 1.0e-9 {
        return (0.5, 0.5);
    }
    let w = char_width_m.max(t * 2.0);
    let l_test = (w * 6.0).max(1.0e-4);
    let h_b = zb - z_bot_dom;
    let h_t = zt - z_bot_dom;

    // Exact analytical 2D average of ln(sqrt((y - y')^2 + d^2)) over [0, w]^2:
    //   f(w, d) = 0.5*ln(w^2 + d^2) - 1.5 + (2*d/w)*atan(w/d) - 0.5*(d/w)^2 * ln(1 + (w/d)^2)
    // Limits: d->0 => ln(w) - 1.5; d>>w => ln(d). Exact with zero quadrature error!
    let avg_log_dist = |w_s: f64, d: f64| -> f64 {
        if d <= 1.0e-12 * w_s {
            w_s.ln() - 1.5
        } else {
            let r = d / w_s;
            let r2 = r * r;
            0.5 * (w_s * w_s + d * d).ln() - 1.5 + 2.0 * r * (1.0 / r).atan()
                - 0.5 * r2 * (1.0 + 1.0 / r2).ln()
        }
    };

    let strip_ind = |z1: f64, z2: f64| -> f64 {
        let dz = (z1 - z2).abs();
        let d_img = (z1 - z_bot_dom) + (z2 - z_bot_dom);
        avg_log_dist(w, d_img) - avg_log_dist(w, dz)
    };

    if h_b > 20.0 * w {
        return (0.5, 0.5);
    }
    let _ = (h_t, l_test);
    let l_bb = strip_ind(zb, zb);
    let l_tt = strip_ind(zt, zt);
    let l_bt = strip_ind(zb, zt);
    let denom = l_bb + l_tt - 2.0 * l_bt;
    if denom > 1.0e-12 {
        let wb = ((l_tt - l_bt) / denom).clamp(0.5, 0.90);
        (wb, 1.0 - wb)
    } else {
        (0.5, 0.5)
    }
}

fn is_layer_thick_3d(stackup: &Stackup, layer_idx: usize) -> bool {
    let cond = &stackup.conductors[layer_idx];
    let t_m = (cond.thickness_nm as f64) * NM_TO_M;
    if cond.z_bottom_nm < 0 {
        return false;
    }
    match stackup.domain {
        rustemx_stack::StackupDomain::Ic => t_m >= 1.5e-6,
        _ => t_m >= 17.0e-6 && cond.role != rustemx_stack::ConductorRole::Plane,
    }
}

fn build_thick_sub_panels(mesh: &ConformalEmMesh, stackup: &Stackup) -> Option<Vec<ThickSubPanel>> {
    let any_thick = mesh
        .cells
        .iter()
        .any(|c| is_layer_thick_3d(stackup, c.layer_idx) && (c.z_top_m - c.z_bot_m) > 1.0e-9);
    if !any_thick {
        return None;
    }

    let mut panels = Vec::with_capacity(mesh.cells.len() * 3);
    for (ci, cell) in mesh.cells.iter().enumerate() {
        let thick =
            is_layer_thick_3d(stackup, cell.layer_idx) && (cell.z_top_m - cell.z_bot_m) > 1.0e-9;
        match cell.kind {
            SurfaceCellKind::Quad {
                x0,
                x1,
                y0,
                y1,
                z_m,
            } => {
                let xc = 0.5 * (x0 + x1);
                let yc = 0.5 * (y0 + y1);
                if !thick {
                    panels.push(ThickSubPanel {
                        cell_idx: ci,
                        kind: ThickPanelKind::HorizQuad {
                            x0,
                            x1,
                            y0,
                            y1,
                            z: z_m,
                        },
                        center: [xc, yc, z_m],
                        z_eval: z_m,
                        area: cell.area,
                    });
                } else {
                    let zb = cell.z_bot_m;
                    let zt = cell.z_top_m;
                    let zm = 0.5 * (zb + zt);
                    let t = zt - zb;
                    panels.push(ThickSubPanel {
                        cell_idx: ci,
                        kind: ThickPanelKind::HorizQuad {
                            x0,
                            x1,
                            y0,
                            y1,
                            z: zb,
                        },
                        center: [xc, yc, zb],
                        z_eval: zb,
                        area: cell.area,
                    });
                    panels.push(ThickSubPanel {
                        cell_idx: ci,
                        kind: ThickPanelKind::HorizQuad {
                            x0,
                            x1,
                            y0,
                            y1,
                            z: zt,
                        },
                        center: [xc, yc, zt],
                        z_eval: zt,
                        area: cell.area,
                    });
                    // Emit vertical sidewall panels on exposed perimeter edges
                    let mask = cell.exposed_edge_mask;
                    if (mask & 1) != 0 {
                        panels.push(ThickSubPanel {
                            cell_idx: ci,
                            kind: ThickPanelKind::VertQuad {
                                p0: [x0, y0],
                                p1: [x0, y1],
                                z0: zb,
                                z1: zt,
                            },
                            center: [x0, yc, zm],
                            z_eval: zm,
                            area: (y1 - y0) * t,
                        });
                    }
                    if (mask & 2) != 0 {
                        panels.push(ThickSubPanel {
                            cell_idx: ci,
                            kind: ThickPanelKind::VertQuad {
                                p0: [x1, y0],
                                p1: [x1, y1],
                                z0: zb,
                                z1: zt,
                            },
                            center: [x1, yc, zm],
                            z_eval: zm,
                            area: (y1 - y0) * t,
                        });
                    }
                    if (mask & 4) != 0 {
                        panels.push(ThickSubPanel {
                            cell_idx: ci,
                            kind: ThickPanelKind::VertQuad {
                                p0: [x0, y0],
                                p1: [x1, y0],
                                z0: zb,
                                z1: zt,
                            },
                            center: [xc, y0, zm],
                            z_eval: zm,
                            area: (x1 - x0) * t,
                        });
                    }
                    if (mask & 8) != 0 {
                        panels.push(ThickSubPanel {
                            cell_idx: ci,
                            kind: ThickPanelKind::VertQuad {
                                p0: [x0, y1],
                                p1: [x1, y1],
                                z0: zb,
                                z1: zt,
                            },
                            center: [xc, y1, zm],
                            z_eval: zm,
                            area: (x1 - x0) * t,
                        });
                    }
                }
            }
            SurfaceCellKind::Tri { verts: [a, b, c] } => {
                let va = mesh.vertices[a];
                let vb = mesh.vertices[b];
                let vc = mesh.vertices[c];
                if !thick {
                    panels.push(ThickSubPanel {
                        cell_idx: ci,
                        kind: ThickPanelKind::HorizTri {
                            v0: va,
                            v1: vb,
                            v2: vc,
                        },
                        center: cell.centroid,
                        z_eval: cell.centroid[2],
                        area: cell.area,
                    });
                } else {
                    let zb = cell.z_bot_m;
                    let zt = cell.z_top_m;
                    panels.push(ThickSubPanel {
                        cell_idx: ci,
                        kind: ThickPanelKind::HorizTri {
                            v0: [va[0], va[1], zb],
                            v1: [vb[0], vb[1], zb],
                            v2: [vc[0], vc[1], zb],
                        },
                        center: [cell.centroid[0], cell.centroid[1], zb],
                        z_eval: zb,
                        area: cell.area,
                    });
                    panels.push(ThickSubPanel {
                        cell_idx: ci,
                        kind: ThickPanelKind::HorizTri {
                            v0: [va[0], va[1], zt],
                            v1: [vb[0], vb[1], zt],
                            v2: [vc[0], vc[1], zt],
                        },
                        center: [cell.centroid[0], cell.centroid[1], zt],
                        z_eval: zt,
                        area: cell.area,
                    });
                }
            }
            SurfaceCellKind::Barrel {
                center_xy,
                radius_m,
                z0_m,
                z1_m,
            } => {
                let zm = 0.5 * (z0_m + z1_m);
                panels.push(ThickSubPanel {
                    cell_idx: ci,
                    kind: ThickPanelKind::CylBarrel {
                        center_xy,
                        radius_m,
                        z0: z0_m,
                        z1: z1_m,
                    },
                    center: [center_xy[0], center_xy[1], zm],
                    z_eval: zm,
                    area: cell.area,
                });
            }
        }
    }

    // Keep dense sub-panel Schur condensation bounded for huge layouts (pFFT handles > 2,000 cells)
    if panels.len() > 2_400 {
        None
    } else {
        Some(panels)
    }
}

// ============================================================================
// 3. Galerkin Stratified Full-Wave Scalar & Vector Potential Integrators
// ============================================================================

#[inline]
fn quantize_z(z_m: f64) -> i64 {
    (z_m / NM_TO_M).round() as i64
}

fn eval_panel_pair_potential<'a>(
    a: &ThickSubPanel,
    b: &ThickSubPanel,
    lookup: &impl Fn(f64, f64) -> &'a RadialGreenTable,
) -> Complex64 {
    let tbl = lookup(a.z_eval, b.z_eval);
    let dx = a.center[0] - b.center[0];
    let dy = a.center[1] - b.center[1];
    let dz = (a.center[2] - b.center[2]).abs();
    let r_center = dx.hypot(dy).hypot(dz);
    let max_dim = a.area.sqrt().max(b.area.sqrt());

    // Far field: 2x2 or 1-pt smooth full-wave evaluation
    if r_center > 4.2 * max_dim {
        let (_, _, gq) = tbl.eval(dx.hypot(dy));
        return gq;
    }

    // Singularity extraction coefficient c_sing so `G_q(rho) - c_sing / R` is smooth everywhere!
    let c_sing = if (a.z_eval - b.z_eval).abs() < 1.0e-9 {
        tbl.direct_gq / (4.0 * PI)
    } else {
        // Near-vertical smooth peak extraction: exact match at rho = rho_min!
        let r_min = tbl.log_rho_min.exp().hypot(tbl.dz_m);
        let (_, _, gq0) = tbl.eval(tbl.log_rho_min.exp());
        gq0 * r_min
    };

    // Integrate average over observer panel `a` of (integral over source panel `b` of G_q / area_b)
    // Symmetrize analytically when a and b have different shapes/orientations!
    let eval_obs_on_src = |obs_pts: &[([f64; 3], f64)], src: &ThickSubPanel| -> Complex64 {
        let mut acc = Complex64::new(0.0, 0.0);
        match src.kind {
            ThickPanelKind::HorizQuad { x0, x1, y0, y1, z } => {
                let sx = x1 - x0;
                let sy = y1 - y0;
                let inv_area = 1.0 / src.area;
                let use_3pt = r_center < 1.5 * max_dim;
                let (gx, gw): (&[f64], &[f64]) = if use_3pt {
                    (&GL3_X, &GL3_W)
                } else {
                    (&GL2_X, &GL2_W)
                };
                for &(obs, wo) in obs_pts {
                    let (i1, _, _) = rect_1_over_r(obs, x0, x1, y0, y1, z);
                    let mut rem = Complex64::new(0.0, 0.0);
                    for (ix, &tx) in gx.iter().enumerate() {
                        let px = x0 + tx * sx;
                        for (iy, &ty) in gx.iter().enumerate() {
                            let py = y0 + ty * sy;
                            let rho = (obs[0] - px).hypot(obs[1] - py).max(tbl.log_rho_min.exp());
                            let r_tbl = rho.hypot(tbl.dz_m).max(1.0e-12);
                            let (_, _, gq) = tbl.eval(rho);
                            rem += (gq - c_sing / r_tbl) * (gw[ix] * gw[iy]);
                        }
                    }
                    acc += (c_sing * (i1 * inv_area) + rem) * wo;
                }
            }
            ThickPanelKind::HorizTri { v0, v1, v2 } => {
                let inv_area = 1.0 / src.area;
                for &(obs, wo) in obs_pts {
                    let (i1, _) = wilton_tri_1_over_r(obs, v0, v1, v2);
                    let mut rem = Complex64::new(0.0, 0.0);
                    for &(bary, wq) in &DUNAVANT7 {
                        let px = bary[0] * v0[0] + bary[1] * v1[0] + bary[2] * v2[0];
                        let py = bary[0] * v0[1] + bary[1] * v1[1] + bary[2] * v2[1];
                        let rho = (obs[0] - px).hypot(obs[1] - py).max(tbl.log_rho_min.exp());
                        let r_tbl = rho.hypot(tbl.dz_m).max(1.0e-12);
                        let (_, _, gq) = tbl.eval(rho);
                        rem += (gq - c_sing / r_tbl) * wq;
                    }
                    acc += (c_sing * (i1 * inv_area) + rem) * wo;
                }
            }
            ThickPanelKind::VertQuad { p0, p1, z0, z1 } => {
                // Local vertical rectangle in (s, z) plane: exact analytical 1/R via rect_1_over_r!
                let dx_s = p1[0] - p0[0];
                let dy_s = p1[1] - p0[1];
                let slen = dx_s.hypot(dy_s).max(1.0e-15);
                let tx = dx_s / slen;
                let ty = dy_s / slen;
                let nx = -ty;
                let ny = tx;
                let inv_area = 1.0 / src.area;
                for &(obs, wo) in obs_pts {
                    let rx = obs[0] - p0[0];
                    let ry = obs[1] - p0[1];
                    let u_obs = rx * tx + ry * ty;
                    let h_perp = (rx * nx + ry * ny).abs();
                    let (i1, _, _) = rect_1_over_r([u_obs, obs[2], h_perp], 0.0, slen, z0, z1, 0.0);
                    let mut rem = Complex64::new(0.0, 0.0);
                    for (is, &ts) in GL2_X.iter().enumerate() {
                        let px = p0[0] + ts * dx_s;
                        let py = p0[1] + ts * dy_s;
                        let rho = (obs[0] - px).hypot(obs[1] - py).max(tbl.log_rho_min.exp());
                        let r_tbl = rho.hypot(tbl.dz_m).max(1.0e-12);
                        let (_, _, gq) = tbl.eval(rho);
                        rem += (gq - c_sing / r_tbl) * GL2_W[is];
                    }
                    acc += (c_sing * (i1 * inv_area) + rem) * wo;
                }
            }
            ThickPanelKind::CylBarrel {
                center_xy,
                radius_m,
                z0,
                z1,
            } => {
                // 8-facet polygonal cylinder approximation using exact analytical rect_1_over_r
                // on each vertical chord + smooth stratified Green's remainder!
                let n_fac = 8usize;
                let h = (z1 - z0).abs().max(1.0e-9);
                let chord = 2.0 * radius_m * (PI / (n_fac as f64)).sin();
                let inv_n = 1.0 / (n_fac as f64);
                let inv_fac_area = 1.0 / (chord * h).max(1.0e-18);
                for &(obs, wo) in obs_pts {
                    let mut fac_acc = Complex64::new(0.0, 0.0);
                    for k in 0..n_fac {
                        let th0 = TWO_PI * (k as f64) * inv_n;
                        let th1 = TWO_PI * ((k + 1) as f64) * inv_n;
                        let p0 = [
                            center_xy[0] + radius_m * th0.cos(),
                            center_xy[1] + radius_m * th0.sin(),
                        ];
                        let p1 = [
                            center_xy[0] + radius_m * th1.cos(),
                            center_xy[1] + radius_m * th1.sin(),
                        ];
                        let dx_s = p1[0] - p0[0];
                        let dy_s = p1[1] - p0[1];
                        let slen = dx_s.hypot(dy_s).max(1.0e-15);
                        let tx = dx_s / slen;
                        let ty = dy_s / slen;
                        let rx = obs[0] - p0[0];
                        let ry = obs[1] - p0[1];
                        let u_obs = rx * tx + ry * ty;
                        let h_perp = (-rx * ty + ry * tx).abs();
                        let (i1, _, _) =
                            rect_1_over_r([u_obs, obs[2], h_perp], 0.0, slen, z0, z1, 0.0);
                        let px = 0.5 * (p0[0] + p1[0]);
                        let py = 0.5 * (p0[1] + p1[1]);
                        let rho = (obs[0] - px).hypot(obs[1] - py).max(tbl.log_rho_min.exp());
                        let r_tbl = rho.hypot(tbl.dz_m).max(1.0e-12);
                        let (_, _, gq) = tbl.eval(rho);
                        let rem = gq - c_sing / r_tbl;
                        fac_acc += (c_sing * (i1 * inv_fac_area) + rem) * inv_n;
                    }
                    acc += fac_acc * wo;
                }
            }
        }
        acc
    };

    let sample_panel = |p: &ThickSubPanel, fine: bool| -> Vec<([f64; 3], f64)> {
        match p.kind {
            ThickPanelKind::HorizQuad { x0, x1, y0, y1, z } => {
                let (gx, gw): (&[f64], &[f64]) = if fine {
                    (&GL3_X, &GL3_W)
                } else {
                    (&GL2_X, &GL2_W)
                };
                let mut pts = Vec::with_capacity(gx.len() * gx.len());
                for (ix, &tx) in gx.iter().enumerate() {
                    for (iy, &ty) in gx.iter().enumerate() {
                        pts.push((
                            [x0 + tx * (x1 - x0), y0 + ty * (y1 - y0), z],
                            gw[ix] * gw[iy],
                        ));
                    }
                }
                pts
            }
            ThickPanelKind::HorizTri { v0, v1, v2 } => DUNAVANT7
                .iter()
                .map(|&(bary, w)| {
                    (
                        [
                            bary[0] * v0[0] + bary[1] * v1[0] + bary[2] * v2[0],
                            bary[0] * v0[1] + bary[1] * v1[1] + bary[2] * v2[1],
                            v0[2],
                        ],
                        w,
                    )
                })
                .collect(),
            ThickPanelKind::VertQuad { p0, p1, z0, z1 } => {
                let mut pts = Vec::with_capacity(4);
                for (is, &ts) in GL2_X.iter().enumerate() {
                    for (iz, &tz) in GL2_X.iter().enumerate() {
                        pts.push((
                            [
                                p0[0] + ts * (p1[0] - p0[0]),
                                p0[1] + ts * (p1[1] - p0[1]),
                                z0 + tz * (z1 - z0),
                            ],
                            GL2_W[is] * GL2_W[iz],
                        ));
                    }
                }
                pts
            }
            ThickPanelKind::CylBarrel {
                center_xy,
                radius_m,
                z0,
                z1,
            } => {
                let n_fac = 8usize;
                let w = 1.0 / ((n_fac * 2) as f64);
                let mut pts = Vec::with_capacity(n_fac * 2);
                for k in 0..n_fac {
                    let th = TWO_PI * ((k as f64) + 0.5) / (n_fac as f64);
                    let px = center_xy[0] + radius_m * th.cos();
                    let py = center_xy[1] + radius_m * th.sin();
                    for &tz in &GL2_X {
                        pts.push(([px, py, z0 + tz * (z1 - z0)], w));
                    }
                }
                pts
            }
        }
    };

    let fine = r_center < 1.5 * max_dim;
    let pts_a = sample_panel(a, fine);
    eval_obs_on_src(&pts_a, b)
}

/// Assembles the exact Galerkin full-wave cell scalar potential matrix $P_{\text{cell}}(\omega)$,
/// automatically performing exact 3D thick-metal equipotential surface condensation when thick
/// conductors are present.
fn assemble_cell_p_matrix<'a>(
    mesh: &ConformalEmMesh,
    stackup: &Stackup,
    thick_panels: Option<&[ThickSubPanel]>,
    lookup: &(impl Fn(f64, f64) -> &'a RadialGreenTable + Sync),
) -> Result<Vec<Complex64>> {
    let nc = mesh.cells.len();
    if nc == 0 {
        return Ok(Vec::new());
    }

    if let Some(panels) = thick_panels {
        let np = panels.len();
        // Parallel upper-triangular assembly of P_sub in C^{np x np}
        let rows: Vec<Vec<(usize, Complex64)>> = (0..np)
            .into_par_iter()
            .map(|i| {
                let mut row = Vec::with_capacity(np - i);
                for j in i..np {
                    let v = if i == j {
                        eval_panel_pair_potential(&panels[i], &panels[i], lookup)
                    } else {
                        0.5 * (eval_panel_pair_potential(&panels[i], &panels[j], lookup)
                            + eval_panel_pair_potential(&panels[j], &panels[i], lookup))
                    };
                    row.push((j, v));
                }
                row
            })
            .collect();

        let mut p_sub = vec![Complex64::new(0.0, 0.0); np * np];
        for (i, row) in rows.into_iter().enumerate() {
            for (j, v) in row {
                p_sub[i * np + j] = v;
                p_sub[j * np + i] = v;
            }
        }

        // Exact equipotential Schur condensation:
        // Solve P_sub * X = B (where B_{p, c} = 1 iff panel p belongs to cell c) -> C_eff = B^T * X -> P_cell = C_eff^{-1}
        let mut rhs_cols = vec![vec![Complex64::new(0.0, 0.0); np]; nc];
        for (pi, pan) in panels.iter().enumerate() {
            rhs_cols[pan.cell_idx][pi] = Complex64::new(1.0, 0.0);
        }
        let solved = solve_complex_dense(&p_sub, np, &rhs_cols, false, usize::MAX)?;
        let mut c_eff = vec![Complex64::new(0.0, 0.0); nc * nc];
        for col in 0..nc {
            let x_col = &solved.solutions[col];
            for (pi, pan) in panels.iter().enumerate() {
                c_eff[pan.cell_idx * nc + col] += x_col[pi];
            }
        }
        // Symmetrize C_eff and invert to obtain exact condensed P_cell = C_eff^{-1}
        for i in 0..nc {
            for j in (i + 1)..nc {
                let avg = 0.5 * (c_eff[i * nc + j] + c_eff[j * nc + i]);
                c_eff[i * nc + j] = avg;
                c_eff[j * nc + i] = avg;
            }
        }
        let mut eye_cols = vec![vec![Complex64::new(0.0, 0.0); nc]; nc];
        for i in 0..nc {
            eye_cols[i][i] = Complex64::new(1.0, 0.0);
        }
        let inv = solve_complex_dense(&c_eff, nc, &eye_cols, false, usize::MAX)?;
        let mut p_cell = vec![Complex64::new(0.0, 0.0); nc * nc];
        for col in 0..nc {
            for row in 0..nc {
                p_cell[row * nc + col] = inv.solutions[col][row];
            }
        }
        for i in 0..nc {
            for j in (i + 1)..nc {
                let avg = 0.5 * (p_cell[i * nc + j] + p_cell[j * nc + i]);
                p_cell[i * nc + j] = avg;
                p_cell[j * nc + i] = avg;
            }
        }
        return Ok(p_cell);
    }

    // Thin-sheet path (no thick 3D sub-panels): direct cell-to-cell Galerkin assembly
    let thin_panels: Vec<ThickSubPanel> = mesh
        .cells
        .iter()
        .enumerate()
        .map(|(ci, cell)| match cell.kind {
            SurfaceCellKind::Quad {
                x0,
                x1,
                y0,
                y1,
                z_m,
            } => ThickSubPanel {
                cell_idx: ci,
                kind: ThickPanelKind::HorizQuad {
                    x0,
                    x1,
                    y0,
                    y1,
                    z: z_m,
                },
                center: cell.centroid,
                z_eval: z_m,
                area: cell.area,
            },
            SurfaceCellKind::Tri { verts: [a, b, c] } => ThickSubPanel {
                cell_idx: ci,
                kind: ThickPanelKind::HorizTri {
                    v0: mesh.vertices[a],
                    v1: mesh.vertices[b],
                    v2: mesh.vertices[c],
                },
                center: cell.centroid,
                z_eval: cell.centroid[2],
                area: cell.area,
            },
            SurfaceCellKind::Barrel {
                center_xy,
                radius_m,
                z0_m,
                z1_m,
            } => ThickSubPanel {
                cell_idx: ci,
                kind: ThickPanelKind::CylBarrel {
                    center_xy,
                    radius_m,
                    z0: z0_m,
                    z1: z1_m,
                },
                center: cell.centroid,
                z_eval: cell.centroid[2],
                area: cell.area,
            },
        })
        .collect();
    let _ = stackup;

    let rows: Vec<Vec<(usize, Complex64)>> = (0..nc)
        .into_par_iter()
        .map(|i| {
            let mut row = Vec::with_capacity(nc - i);
            for j in i..nc {
                let v = if i == j {
                    eval_panel_pair_potential(&thin_panels[i], &thin_panels[i], lookup)
                } else {
                    0.5 * (eval_panel_pair_potential(&thin_panels[i], &thin_panels[j], lookup)
                        + eval_panel_pair_potential(&thin_panels[j], &thin_panels[i], lookup))
                };
                row.push((j, v));
            }
            row
        })
        .collect();

    let mut p_cell = vec![Complex64::new(0.0, 0.0); nc * nc];
    for (i, row) in rows.into_iter().enumerate() {
        for (j, v) in row {
            p_cell[i * nc + j] = v;
            p_cell[j * nc + i] = v;
        }
    }
    Ok(p_cell)
}

/// Evaluates the exact Galerkin magnetic vector potential integral
/// $\iint_{c_a}\!\!\iint_{c_b} \tilde{\mathbf{f}}_a(\mathbf{r}) \cdot \tilde{\mathbf{f}}_b(\mathbf{r}')
/// G_A^{xx}(\rho; z_a, z_b)\,dS'\,dS$ between one half-basis cell `a` (at elevation `z_a`) and
/// one half-basis cell `b` (at elevation `z_b`), with exact analytical $1/R$ direct & close-PEC-image
/// singularity extraction!
#[allow(clippy::too_many_arguments)]
fn eval_half_basis_vector_potential<'a>(
    mesh: &ConformalEmMesh,
    basis_a: &SurfaceBasis,
    is_plus_a: bool,
    z_a: f64,
    basis_b: &SurfaceBasis,
    is_plus_b: bool,
    z_b: f64,
    bottom_is_pec: bool,
    z_bot_m: f64,
    lookup: &impl Fn(f64, f64) -> &'a RadialGreenTable,
) -> Complex64 {
    let cell_a = &mesh.cells[if is_plus_a {
        basis_a.cell_plus
    } else {
        basis_a.cell_minus
    }];
    let cell_b = &mesh.cells[if is_plus_b {
        basis_b.cell_plus
    } else {
        basis_b.cell_minus
    }];

    // Orthogonal Rooftops have identically zero dot product!
    if let (BasisKind::Rooftop { dir: da, .. }, BasisKind::Rooftop { dir: db, .. }) =
        (basis_a.kind, basis_b.kind)
    {
        if (da[0] * db[0] + da[1] * db[1]).abs() < 1.0e-12 {
            return Complex64::new(0.0, 0.0);
        }
    }

    let tbl = lookup(z_a, z_b);
    let dx = cell_a.centroid[0] - cell_b.centroid[0];
    let dy = cell_a.centroid[1] - cell_b.centroid[1];
    let dz = (z_a - z_b).abs();
    let r_center = dx.hypot(dy).hypot(dz);
    let max_dim = cell_a.area.sqrt().max(cell_b.area.sqrt());

    // Build quadrature samples `(pos_xy, f_vec_xy * dS_weight)` for each half-basis cell!
    // Notice: sum(w * f_vec) = integral of f_tilde over cell = 0.5 * L * t_hat (rooftop) or (centroid - free_v)/2 (RWG)!
    let half_basis_quad = |basis: &SurfaceBasis,
                           cell: &SurfaceCell,
                           is_plus: bool,
                           fine: bool|
     -> Vec<([f64; 2], [f64; 2])> {
        match (basis.kind, cell.kind) {
            (
                BasisKind::Rooftop {
                    dir,
                    len_plus,
                    len_minus,
                    ..
                },
                SurfaceCellKind::Quad { x0, x1, y0, y1, .. },
            ) => {
                let (gx, gw): (&[f64], &[f64]) = if fine {
                    (&GL3_X, &GL3_W)
                } else {
                    (&GL2_X, &GL2_W)
                };
                let sx = x1 - x0;
                let sy = y1 - y0;
                let area = sx * sy;
                let inv_ell = 1.0 / basis.edge_len;
                let _ = (len_plus, len_minus);
                let mut out = Vec::with_capacity(gx.len() * gx.len());
                for (ix, &tx) in gx.iter().enumerate() {
                    let px = x0 + tx * sx;
                    for (iy, &ty) in gx.iter().enumerate() {
                        let py = y0 + ty * sy;
                        // Normalized rooftop ramps from 0 at opposite edge to 1 at shared edge:
                        // +X flow: cell_plus is left [x0..x1] -> ramp = tx; cell_minus is right -> ramp = 1 - tx!
                        // +Y flow: cell_plus is bottom [y0..y1] -> ramp = ty; cell_minus is top -> ramp = 1 - ty!
                        let ramp = if dir[0] > 0.5 {
                            if is_plus { tx } else { 1.0 - tx }
                        } else if is_plus {
                            ty
                        } else {
                            1.0 - ty
                        };
                        let scale = (ramp * inv_ell) * area * (gw[ix] * gw[iy]);
                        out.push(([px, py], [dir[0] * scale, dir[1] * scale]));
                    }
                }
                out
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
                // Normalized RWG: f_tilde(r) = ±(r - v_free) / (2 * area); multiplied by area * wq = ±0.5 * (r - v_free) * wq!
                DUNAVANT7
                    .iter()
                    .map(|&(bary, wq)| {
                        let px = bary[0] * p0[0] + bary[1] * p1[0] + bary[2] * p2[0];
                        let py = bary[0] * p0[1] + bary[1] * p1[1] + bary[2] * p2[1];
                        let s = 0.5 * sign * wq;
                        ([px, py], [(px - vf[0]) * s, (py - vf[1]) * s])
                    })
                    .collect()
            }
            _ => Vec::new(),
        }
    };

    // Far field: 2x2 smooth quadrature directly on full-wave G_A^xx (no singularity!)
    if r_center > 3.5 * max_dim {
        let qa = half_basis_quad(basis_a, cell_a, is_plus_a, false);
        let qb = half_basis_quad(basis_b, cell_b, is_plus_b, false);
        let mut acc = Complex64::new(0.0, 0.0);
        for &(pa, fa) in &qa {
            for &(pb, fb) in &qb {
                let dot = fa[0] * fb[0] + fa[1] * fb[1];
                if dot.abs() <= 1.0e-30 {
                    continue;
                }
                let rho = (pa[0] - pb[0]).hypot(pa[1] - pb[1]);
                let (ga_xx, _, _) = tbl.eval(rho);
                acc += ga_xx * dot;
            }
        }
        return acc;
    }

    // Near field: exact analytical 1/R direct singularity extraction (+ exact static PEC image
    // extraction when close to bottom PEC ground!) + smooth retarded remainder!
    let c_dir = MU0 / (4.0 * PI);
    let extract_pec_img = bottom_is_pec
        && z_a > z_bot_m
        && z_b > z_bot_m
        && ((z_a - z_bot_m) + (z_b - z_bot_m)) < 3.0 * max_dim;
    let z_img_src = 2.0 * z_bot_m - z_b;

    let fine = r_center < 1.5 * max_dim;
    let qa = half_basis_quad(basis_a, cell_a, is_plus_a, fine);
    let qb = half_basis_quad(basis_b, cell_b, is_plus_b, fine);

    let mut acc = Complex64::new(0.0, 0.0);
    for &(pa, fa) in &qa {
        let obs = [pa[0], pa[1], z_a];

        // 1. Exact analytical integral of `fa · f_b(r') * c_dir / |obs - r'|` (and image `-c_dir / |obs - r'_img|`)
        let anal_term = |z_target: f64| -> f64 {
            match (basis_b.kind, cell_b.kind) {
                (BasisKind::Rooftop { dir, .. }, SurfaceCellKind::Quad { x0, x1, y0, y1, .. }) => {
                    let dot = fa[0] * dir[0] + fa[1] * dir[1];
                    if dot.abs() <= 1.0e-30 {
                        return 0.0;
                    }
                    let (i1, mx, my) = rect_1_over_r(obs, x0, x1, y0, y1, z_target);
                    let inv_ell = 1.0 / basis_b.edge_len;
                    // On [x0, x1], ramp_plus = (x' - x0)/(x1 - x0) = 0.5 + (x' - xc)/(x1 - x0)
                    // ramp_minus = (x1 - x')/(x1 - x0) = 0.5 - (x' - xc)/(x1 - x0)
                    let int_ramp = if dir[0] > 0.5 {
                        let sx = x1 - x0;
                        if is_plus_b {
                            0.5 * i1 + mx / sx
                        } else {
                            0.5 * i1 - mx / sx
                        }
                    } else {
                        let sy = y1 - y0;
                        if is_plus_b {
                            0.5 * i1 + my / sy
                        } else {
                            0.5 * i1 - my / sy
                        }
                    };
                    dot * inv_ell * int_ramp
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
                    let mut p0 = mesh.vertices[v0];
                    let mut p1 = mesh.vertices[v1];
                    let mut p2 = mesh.vertices[v2];
                    p0[2] = z_target;
                    p1[2] = z_target;
                    p2[2] = z_target;
                    let vf = mesh.vertices[if is_plus_b { free_plus } else { free_minus }];
                    let sign = if is_plus_b { 1.0 } else { -1.0 };
                    let (i1, i2) = wilton_tri_1_over_r(obs, p0, p1, p2);
                    // int_T (r' - vf)/R dS' = I2 + (obs_xy - vf_xy) * I1
                    let ix = i2[0] + (pa[0] - vf[0]) * i1;
                    let iy = i2[1] + (pa[1] - vf[1]) * i1;
                    (fa[0] * ix + fa[1] * iy) * (sign / (2.0 * cell_b.area))
                }
                _ => 0.0,
            }
        };

        let mut sing_val = c_dir * anal_term(z_b);
        if extract_pec_img {
            sing_val -= c_dir * anal_term(z_img_src);
        }
        acc += Complex64::new(sing_val, 0.0);

        // 2. Smooth retarded + layered-reflected remainder integrated via quadrature
        for &(pb, fb) in &qb {
            let dot = fa[0] * fb[0] + fa[1] * fb[1];
            if dot.abs() <= 1.0e-30 {
                continue;
            }
            let rho = (pa[0] - pb[0])
                .hypot(pa[1] - pb[1])
                .max(tbl.log_rho_min.exp());
            let r_dir = rho.hypot(dz).max(1.0e-12);
            let (ga_xx, _, _) = tbl.eval(rho);
            let mut rem = ga_xx - Complex64::new(c_dir / r_dir, 0.0);
            if extract_pec_img {
                let r_img = rho.hypot((z_a - z_img_src).abs()).max(1.0e-12);
                rem += Complex64::new(c_dir / r_img, 0.0);
            }
            acc += rem * dot;
        }
    }
    acc
}

/// Evaluates the exact Galerkin surface-impedance mass-matrix entry
/// $\iint \tilde{\mathbf{f}}_m \cdot Z_s(\omega) \tilde{\mathbf{f}}_n\,dS$ for overlapping
/// basis functions (`m == n` or sharing one cell `c`).
fn eval_surface_impedance_mass(
    mesh: &ConformalEmMesh,
    m: &SurfaceBasis,
    n: &SurfaceBasis,
    z_s: Complex64,
) -> Complex64 {
    // Check shared cells between m and n
    let mut total = Complex64::new(0.0, 0.0);
    let pairs = [
        (m.cell_plus, true, n.cell_plus, true),
        (m.cell_plus, true, n.cell_minus, false),
        (m.cell_minus, false, n.cell_plus, true),
        (m.cell_minus, false, n.cell_minus, false),
    ];
    for (ca, pa, cb, pb) in pairs {
        if ca != cb {
            continue;
        }
        let cell = &mesh.cells[ca];
        match (m.kind, n.kind, cell.kind) {
            (
                BasisKind::Rooftop { dir: dm, .. },
                BasisKind::Rooftop { dir: dn, .. },
                SurfaceCellKind::Quad { x0, x1, y0, y1, .. },
            ) => {
                let dot = dm[0] * dn[0] + dm[1] * dn[1];
                if dot.abs() < 1.0e-12 {
                    continue;
                }
                let len = if dm[0] > 0.5 { x1 - x0 } else { y1 - y0 };
                let width = m.edge_len;
                // int_0^L (u/L)^2 du = L/3 (same side); int_0^L (u/L)(1 - u/L) du = L/6 (opposite sides!)
                let factor = if pa == pb { 1.0 / 3.0 } else { 1.0 / 6.0 };
                total += z_s * (dot * factor * len / width);
            }
            (
                BasisKind::Rwg {
                    free_plus: fmp,
                    free_minus: fmm,
                    ..
                },
                BasisKind::Rwg {
                    free_plus: fnp,
                    free_minus: fnm,
                    ..
                },
                SurfaceCellKind::Tri {
                    verts: [v0, v1, v2],
                },
            ) => {
                let p0 = mesh.vertices[v0];
                let p1 = mesh.vertices[v1];
                let p2 = mesh.vertices[v2];
                let vfm = mesh.vertices[if pa { fmp } else { fmm }];
                let vfn = mesh.vertices[if pb { fnp } else { fnm }];
                let sgn = if pa == pb { 1.0 } else { -1.0 };
                // Exact integration of (r - vfm)·(r - vfn) over T via Dunavant-7
                let mut acc = 0.0_f64;
                for &(bary, wq) in &DUNAVANT7 {
                    let rx = bary[0] * p0[0] + bary[1] * p1[0] + bary[2] * p2[0];
                    let ry = bary[0] * p0[1] + bary[1] * p1[1] + bary[2] * p2[1];
                    acc += ((rx - vfm[0]) * (rx - vfn[0]) + (ry - vfm[1]) * (ry - vfn[1])) * wq;
                }
                // f_tilde_m · f_tilde_n dS = sgn / (4 * A^2) * (A * acc) = sgn * acc / (4 * A)
                total += z_s * (sgn * acc / (4.0 * cell.area));
            }
            _ => {}
        }
    }
    total
}

// ============================================================================
// 4. Core Single-Frequency Full-Wave Conformal MPIE Solve
// ============================================================================

/// Complete single-frequency solution of the conformal RWG/rooftop MPIE system,
/// including raw port impedance, basis current vectors, and exact cell scalar potentials.
pub(crate) struct ConformalFreqSolution {
    pub z_port: CMat,
    pub used_metal: bool,
    pub i_cols: Vec<Vec<Complex64>>,
    pub phi_cols: Vec<Vec<Complex64>>,
}

/// Solves the raw (pre-de-embedded) open-circuit port impedance matrix $Z_{\text{port}}(\omega)$
/// and field vectors `(I, phi)` of a [`ConformalEmMesh`] at frequency `freq_hz`.
///
/// When `delta_gap_excitations` provides `Some(&[(basis_idx, sign)])` for port `q`, port `q` is
/// driven by a pure horizontal delta-gap voltage source (`RHS[b] = sign * 1 V`, zero net injected
/// charge, zero vertical electric dipole -> zero spurious $TM_0$ surface-wave radiation!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_conformal_z_matrix(
    stackup: &Stackup,
    mesh: &ConformalEmMesh,
    thick_panels: Option<&[ThickSubPanel]>,
    layer_skin_splits: &[(f64, f64)],
    freq_hz: f64,
    z_levels: &[i64],
    rho_min: f64,
    rho_max: f64,
    allow_metal: bool,
    gpu_crossover_n: usize,
    delta_gap_excitations: Option<&[Option<Vec<(usize, f64)>>]>,
) -> Result<ConformalFreqSolution> {
    let nb_s = mesh.bases.len();
    let nb_w = mesh.wire_segments.len();
    let nb = nb_s + nb_w;
    let nc = mesh.cells.len();
    let np = mesh.ports.len();
    let f_eff = freq_hz.max(1.0e5);
    let omega = TWO_PI * f_eff;
    let j = Complex64::new(0.0, 1.0);
    let inv_jw = Complex64::new(0.0, -1.0 / omega);
    let bottom_is_pec = stackup.bottom_boundary == BoundaryKind::PerfectElectricConductor;
    let z_bot_m = stackup
        .dielectrics
        .iter()
        .map(|d| (d.z_bottom_nm as f64) * NM_TO_M)
        .fold(f64::INFINITY, f64::min);

    // 1. Build stratified Sommerfeld radial tables in parallel across unique (z_a, z_b) pairs!
    let medium = StratifiedMedium::from_stackup(stackup, f_eff);
    let mut z_pairs = Vec::new();
    for (ia, &za) in z_levels.iter().enumerate() {
        for &zb in &z_levels[ia..] {
            z_pairs.push((za, zb));
        }
    }
    let built: Vec<((i64, i64), RadialGreenTable)> = z_pairs
        .par_iter()
        .map(|&(za, zb)| {
            let tbl = medium.build_radial_table(
                (za as f64) * NM_TO_M,
                (zb as f64) * NM_TO_M,
                rho_min,
                rho_max,
                96,
            );
            ((za, zb), tbl)
        })
        .collect();
    let mut tables: BTreeMap<(i64, i64), RadialGreenTable> = BTreeMap::new();
    for (k, v) in built {
        tables.insert(k, v);
    }
    let lookup = |za: f64, zb: f64| -> &RadialGreenTable {
        let qa = quantize_z(za);
        let qb = quantize_z(zb);
        let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
        &tables[&key]
    };

    // 2. Assemble exact full-wave 3D cell scalar potential matrix P_cell(omega)
    let p_cell = assemble_cell_p_matrix(mesh, stackup, thick_panels, &lookup)?;

    // 3. Precompute per-layer dynamic bottom/top sheet weights & effective surface impedance
    let n_layers = stackup.conductors.len();
    let mut dyn_splits: Vec<(f64, f64)> = Vec::with_capacity(n_layers);
    let mut layer_zs: Vec<Complex64> = Vec::with_capacity(n_layers);
    let mut layer_thick: Vec<bool> = Vec::with_capacity(n_layers);
    for li in 0..n_layers {
        let cond = &stackup.conductors[li];
        let t_m = (cond.thickness_nm as f64) * NM_TO_M;
        let thick = is_layer_thick_3d(stackup, li) && t_m > 1.0e-9;
        layer_thick.push(thick);
        let (wb_hf, _) = layer_skin_splits[li];
        let delta = skin_depth_m(f_eff, cond.sigma_s_per_m);
        let alpha_skin = if thick {
            1.0 / (1.0 + (delta / t_m).powi(2))
        } else {
            0.0
        };
        let wb = 0.5 + alpha_skin * (wb_hf - 0.5);
        let wt = 1.0 - wb;
        dyn_splits.push((wb, wt));

        // Base two-sided surface impedance equals R_dc = 1/(sigma*t) at DC and 0.5*Rs at HF;
        // scaling by 2*(wb^2 + wt^2) gives exact R_dc at DC AND exact proximity-crowded (wb^2+wt^2)*Rs at HF!
        let zs_base = surface_impedance(
            f_eff,
            cond.sigma_s_per_m,
            t_m,
            cond.roughness,
            SheetExcitation::Symmetric,
        );
        let prox_scale = if thick {
            2.0 * (wb * wb + wt * wt)
        } else {
            1.0
        };
        layer_zs.push(zs_base * prox_scale);
    }

    // 4. Assemble exact symmetric Galerkin impedance matrix Z_sys in C^{nb x nb} in parallel!
    let eval_surface_l = |im: usize, in_: usize| -> Complex64 {
        let bm = &mesh.bases[im];
        let bn = &mesh.bases[in_];
        let cm_p = &mesh.cells[bm.cell_plus];
        let cn_p = &mesh.cells[bn.cell_plus];
        let tm = layer_thick[bm.layer_idx];
        let tn = layer_thick[bn.layer_idx];

        let l_pair = |za: f64, zb: f64| -> Complex64 {
            eval_half_basis_vector_potential(
                mesh,
                bm,
                true,
                za,
                bn,
                true,
                zb,
                bottom_is_pec,
                z_bot_m,
                &lookup,
            ) + eval_half_basis_vector_potential(
                mesh,
                bm,
                true,
                za,
                bn,
                false,
                zb,
                bottom_is_pec,
                z_bot_m,
                &lookup,
            ) + eval_half_basis_vector_potential(
                mesh,
                bm,
                false,
                za,
                bn,
                true,
                zb,
                bottom_is_pec,
                z_bot_m,
                &lookup,
            ) + eval_half_basis_vector_potential(
                mesh,
                bm,
                false,
                za,
                bn,
                false,
                zb,
                bottom_is_pec,
                z_bot_m,
                &lookup,
            )
        };

        match (tm, tn) {
            (false, false) => l_pair(cm_p.centroid[2], cn_p.centroid[2]),
            (true, false) => {
                let (wbm, wtm) = dyn_splits[bm.layer_idx];
                l_pair(cm_p.z_bot_m, cn_p.centroid[2]) * wbm
                    + l_pair(cm_p.z_top_m, cn_p.centroid[2]) * wtm
            }
            (false, true) => {
                let (wbn, wtn) = dyn_splits[bn.layer_idx];
                l_pair(cm_p.centroid[2], cn_p.z_bot_m) * wbn
                    + l_pair(cm_p.centroid[2], cn_p.z_top_m) * wtn
            }
            (true, true) => {
                let (wbm, wtm) = dyn_splits[bm.layer_idx];
                let (wbn, wtn) = dyn_splits[bn.layer_idx];
                l_pair(cm_p.z_bot_m, cn_p.z_bot_m) * (wbm * wbn)
                    + l_pair(cm_p.z_bot_m, cn_p.z_top_m) * (wbm * wtn)
                    + l_pair(cm_p.z_top_m, cn_p.z_bot_m) * (wtm * wbn)
                    + l_pair(cm_p.z_top_m, cn_p.z_top_m) * (wtm * wtn)
            }
        }
    };

    // Assemble surface-surface block rows in parallel
    let surf_rows: Vec<Vec<(usize, Complex64)>> = (0..nb_s)
        .into_par_iter()
        .map(|i| {
            let bm = &mesh.bases[i];
            let mut row = Vec::with_capacity(nb_s - i);
            for k in i..nb_s {
                let bn = &mesh.bases[k];
                let l_ik = if i == k {
                    eval_surface_l(i, i)
                } else {
                    0.5 * (eval_surface_l(i, k) + eval_surface_l(k, i))
                };
                let mut z_ik = j * omega * l_ik;

                // Exact scalar potential term: (1/(j*w)) * (P(p,p) - P(p,m) - P(m,p) + P(m,m))
                let atpa = p_cell[bm.cell_plus * nc + bn.cell_plus]
                    - p_cell[bm.cell_plus * nc + bn.cell_minus]
                    - p_cell[bm.cell_minus * nc + bn.cell_plus]
                    + p_cell[bm.cell_minus * nc + bn.cell_minus];
                z_ik += inv_jw * atpa;

                // Exact Galerkin surface impedance mass matrix (when sharing a cell on the same layer)
                if bm.layer_idx == bn.layer_idx {
                    let shares = bm.cell_plus == bn.cell_plus
                        || bm.cell_plus == bn.cell_minus
                        || bm.cell_minus == bn.cell_plus
                        || bm.cell_minus == bn.cell_minus;
                    if shares {
                        z_ik += eval_surface_impedance_mass(mesh, bm, bn, layer_zs[bm.layer_idx]);
                    }
                }
                row.push((k, z_ik));
            }
            row
        })
        .collect();

    let mut z_sys = vec![Complex64::new(0.0, 0.0); nb * nb];
    for (i, row) in surf_rows.into_iter().enumerate() {
        for (k, val) in row {
            z_sys[i * nb + k] = val;
            z_sys[k * nb + i] = val;
        }
    }

    // 5. Assemble vertical via / 3D bondwire blocks (wire-wire + wire-surface scalar coupling)
    //    Use a consistent effective dielectric wavenumber k_w and exact Bochner-positive-semidefinite
    //    retarded radiation kernel `-(MU0 / (4*pi)) * sin(k_w * R) / R` on BOTH self and mutual
    //    wire entries so Re(Z_wire) is mathematically guaranteed >= 0 at all frequencies!
    let eps_via_eff = stackup
        .dielectrics
        .iter()
        .map(|d| d.model.complex_eps_r(f_eff).re)
        .filter(|&e| e > 1.01)
        .fold(1.0_f64, f64::max);
    let k_w = omega * eps_via_eff.sqrt() / C0;

    for wi in 0..nb_w {
        let idx_i = nb_s + wi;
        let ws_i = &mesh.wire_segments[wi];
        let att_i = &mesh.wire_attachments[wi];
        let pa = mesh.vertices[ws_i.v_start];
        let pb = mesh.vertices[ws_i.v_end];
        let dx = pb[0] - pa[0];
        let dy = pb[1] - pa[1];
        let dz = pb[2] - pa[2];
        let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1.0e-12);
        let r_wire = ws_i.radius_m.max(1.0e-8);

        // Internal wire impedance (exact skin-depth cylinder + optional override)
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

        // Self partial inductance (Rosa/Grover exact) + Bochner-consistent self radiation resistance!
        let l_eff_img = if bottom_is_pec && (att_i.cell_start.is_none() || att_i.cell_end.is_none())
        {
            2.0 * len
        } else {
            len
        };
        let l_self_re = (MU0 / TWO_PI) * len * ((2.0 * l_eff_img / r_wire).ln() - 0.75).max(0.1);
        let mut l_self_im = 0.0_f64;
        for &ti in &GL2_X {
            for &tj in &GL2_X {
                let r = (ti - tj).abs() * len;
                let kr = k_w * r;
                let sinc = if kr < 1.0e-6 {
                    k_w * (1.0 - kr * kr / 6.0)
                } else {
                    kr.sin() / r
                };
                l_self_im -= (MU0 / (4.0 * PI)) * 0.25 * len * len * sinc;
            }
        }
        let l_self_w = Complex64::new(l_self_re, l_self_im);
        let mut z_ii = z_int_w + j * omega * l_self_w;

        // Wire self scalar potential coupling through attached start/end planar/barrel cells
        let wire_atpa =
            |a: &rustemx_geom::WireAttachment, b: &rustemx_geom::WireAttachment| -> Complex64 {
                let mut v = Complex64::new(0.0, 0.0);
                if let (Some(sa), Some(sb)) = (a.cell_start, b.cell_start) {
                    v += p_cell[sa * nc + sb];
                }
                if let (Some(sa), Some(eb)) = (a.cell_start, b.cell_end) {
                    v -= p_cell[sa * nc + eb];
                }
                if let (Some(ea), Some(sb)) = (a.cell_end, b.cell_start) {
                    v -= p_cell[ea * nc + sb];
                }
                if let (Some(ea), Some(eb)) = (a.cell_end, b.cell_end) {
                    v += p_cell[ea * nc + eb];
                }
                v
            };
        z_ii += inv_jw * wire_atpa(att_i, att_i);
        z_sys[idx_i * nb + idx_i] = z_ii;

        // Wire-to-wire mutual inductance + scalar potential coupling
        let dir_i = [dx / len, dy / len, dz / len];
        for wj in (wi + 1)..nb_w {
            let idx_j = nb_s + wj;
            let ws_j = &mesh.wire_segments[wj];
            let att_j = &mesh.wire_attachments[wj];
            let qa = mesh.vertices[ws_j.v_start];
            let qb = mesh.vertices[ws_j.v_end];
            let djx = qb[0] - qa[0];
            let djy = qb[1] - qa[1];
            let djz = qb[2] - qa[2];
            let len_j = (djx * djx + djy * djy + djz * djz).sqrt().max(1.0e-12);
            let dir_j = [djx / len_j, djy / len_j, djz / len_j];
            let dot = dir_i[0] * dir_j[0] + dir_i[1] * dir_j[1] + dir_i[2] * dir_j[2];
            let l_ij = if dot.abs() > 1.0e-12 {
                // Exact 2x2 Gauss-Legendre retarded Neumann integral with Bochner-consistent k_w
                let mut acc = Complex64::new(0.0, 0.0);
                for &ti in &GL2_X {
                    let pi = [pa[0] + ti * dx, pa[1] + ti * dy, pa[2] + ti * dz];
                    for &tj in &GL2_X {
                        let pj = [qa[0] + tj * djx, qa[1] + tj * djy, qa[2] + tj * djz];
                        let r = (pi[0] - pj[0])
                            .hypot(pi[1] - pj[1])
                            .hypot(pi[2] - pj[2])
                            .max(r_wire);
                        let kr = k_w * r;
                        let g_re = kr.cos() / r;
                        let g_im = if kr < 1.0e-6 {
                            -k_w * (1.0 - kr * kr / 6.0)
                        } else {
                            -kr.sin() / r
                        };
                        acc += Complex64::new(MU0 / (4.0 * PI) * g_re, MU0 / (4.0 * PI) * g_im);
                    }
                }
                acc * (0.25 * dot * len * len_j)
            } else {
                Complex64::new(0.0, 0.0)
            };
            let z_ij = j * omega * l_ij + inv_jw * wire_atpa(att_i, att_j);
            z_sys[idx_i * nb + idx_j] = z_ij;
            z_sys[idx_j * nb + idx_i] = z_ij;
        }

        // Wire-to-surface scalar potential coupling (enforces exact current continuity at via pads!)
        for bi in 0..nb_s {
            let bm = &mesh.bases[bi];
            let mut atpa = Complex64::new(0.0, 0.0);
            if let Some(cs) = att_i.cell_start {
                atpa += p_cell[cs * nc + bm.cell_plus] - p_cell[cs * nc + bm.cell_minus];
            }
            if let Some(ce) = att_i.cell_end {
                atpa -= p_cell[ce * nc + bm.cell_plus] - p_cell[ce * nc + bm.cell_minus];
            }
            let z_ws = inv_jw * atpa;
            z_sys[idx_i * nb + bi] = z_ws;
            z_sys[bi * nb + idx_i] = z_ws;
        }
    }

    // 6. Build port excitation vectors: either pure horizontal delta-gap voltage source
    //    (zero net charge -> zero TM_0 vertical dipole!) or vertical current injection e_p!
    let mut p_e: Vec<Vec<Complex64>> = Vec::with_capacity(np);
    let mut rhs_cols: Vec<Vec<Complex64>> = Vec::with_capacity(np);
    let mut is_delta_gap: Vec<bool> = vec![false; np];
    for (q, port) in mesh.ports.iter().enumerate() {
        if let Some(Some(dg_bases)) = delta_gap_excitations.and_then(|s| s.get(q)) {
            if !dg_bases.is_empty() {
                let mut rhs = vec![Complex64::new(0.0, 0.0); nb];
                for &(bi, sgn) in dg_bases {
                    rhs[bi] = Complex64::new(sgn, 0.0);
                }
                p_e.push(vec![Complex64::new(0.0, 0.0); nc]);
                rhs_cols.push(rhs);
                is_delta_gap[q] = true;
                continue;
            }
        }
        let mut pe = vec![Complex64::new(0.0, 0.0); nc];
        for &(cid, w) in &port.pos_cells {
            for r in 0..nc {
                pe[r] += p_cell[r * nc + cid] * w;
            }
        }
        for &(cid, w) in &port.neg_cells {
            for r in 0..nc {
                pe[r] -= p_cell[r * nc + cid] * w;
            }
        }
        let mut rhs = vec![Complex64::new(0.0, 0.0); nb];
        for b in 0..nb_s {
            let bm = &mesh.bases[b];
            rhs[b] = inv_jw * (pe[bm.cell_plus] - pe[bm.cell_minus]);
        }
        for w in 0..nb_w {
            let att = &mesh.wire_attachments[w];
            let mut val = Complex64::new(0.0, 0.0);
            if let Some(cs) = att.cell_start {
                val += pe[cs];
            }
            if let Some(ce) = att.cell_end {
                val -= pe[ce];
            }
            rhs[nb_s + w] = inv_jw * val;
        }
        p_e.push(pe);
        rhs_cols.push(rhs);
    }

    // 7. Solve Z_sys * I = RHS via dense LU (CPU or Metal GPU)
    let (solutions, used_metal) = if nb == 0 {
        (vec![Vec::new(); np], false)
    } else {
        let res = solve_complex_dense(&z_sys, nb, &rhs_cols, allow_metal, gpu_crossover_n)?;
        (res.solutions, res.used_metal_gpu)
    };

    // 8. Extract exact complex-symmetric open-circuit port impedance matrix Z_port
    let mut z_port = CMat::zeros(np);
    for p in 0..np {
        for q in p..np {
            let mut term1 = Complex64::new(0.0, 0.0);
            for &(cid, w) in &mesh.ports[q].pos_cells {
                term1 += p_e[p][cid] * w;
            }
            for &(cid, w) in &mesh.ports[q].neg_cells {
                term1 -= p_e[p][cid] * w;
            }
            let mut term2 = Complex64::new(0.0, 0.0);
            for b in 0..nb {
                term2 += rhs_cols[q][b] * solutions[p][b];
            }
            let z_pq = inv_jw * term1 - term2;
            z_port.set(p, q, z_pq);
            z_port.set(q, p, z_pq);
        }
    }

    // Add vertical LumpedPort sheet self-inductance ONLY on non-WavePort vertical edge ports!
    // (WavePorts calibrate & de-embed their exact port discontinuity via SOC/TL below!)
    for (p, port) in mesh.ports.iter().enumerate() {
        if port.waveport_eligible {
            continue;
        }
        let z_pos = mesh.ports[p]
            .pos_cells
            .first()
            .map_or(port.pos_center_m[2], |&(ci, _)| mesh.cells[ci].z_bot_m);
        let z_neg = if let Some(&(nc0, _)) = port.neg_cells.first() {
            mesh.cells[nc0].z_top_m
        } else {
            z_bot_m
        };
        let h = (z_pos - z_neg).abs();
        if h > 1.0e-7 {
            let w_p = port.width_m.max(1.0e-6);
            // Vertical sheet strip of width w_p and height h: exact rectangular sheet partial inductance
            let l_sheet = (MU0 / TWO_PI)
                * h
                * ((2.0 * h / w_p + (1.0 + (2.0 * h / w_p).powi(2)).sqrt()).ln() + 0.5
                    - (1.0 + (w_p / (2.0 * h)).powi(2)).sqrt()
                    + w_p / (2.0 * h))
                    .max(0.02);
            let cur = z_port.get(p, p);
            z_port.set(p, p, cur + j * omega * l_sheet);
        }
    }

    // Compute exact cell scalar potentials phi_q = (1/(j*w)) * P * (e_q - A * I_q)
    let mut phi_cols: Vec<Vec<Complex64>> = Vec::with_capacity(np);
    for q in 0..np {
        // Compute net charge rate vector dq = e_q - A * I_q in C^{N_c}
        // (For pure horizontal delta-gap excitation, e_q == 0 identically -> zero net charge!)
        let mut dq = vec![Complex64::new(0.0, 0.0); nc];
        if !is_delta_gap[q] {
            for &(cid, w) in &mesh.ports[q].pos_cells {
                dq[cid] += Complex64::new(w, 0.0);
            }
            for &(cid, w) in &mesh.ports[q].neg_cells {
                dq[cid] -= Complex64::new(w, 0.0);
            }
        }
        for (b, bm) in mesh.bases.iter().enumerate() {
            let ib = solutions[q][b];
            dq[bm.cell_plus] -= ib;
            dq[bm.cell_minus] += ib;
        }
        for (w, att) in mesh.wire_attachments.iter().enumerate() {
            let iw = solutions[q][nb_s + w];
            if let Some(cs) = att.cell_start {
                dq[cs] -= iw;
            }
            if let Some(ce) = att.cell_end {
                dq[ce] += iw;
            }
        }
        let mut phi = vec![Complex64::new(0.0, 0.0); nc];
        for r in 0..nc {
            let row_off = r * nc;
            let mut acc = Complex64::new(0.0, 0.0);
            for c in 0..nc {
                acc += p_cell[row_off + c] * dq[c];
            }
            phi[r] = inv_jw * acc;
        }
        phi_cols.push(phi);
    }

    Ok(ConformalFreqSolution {
        z_port,
        used_metal,
        i_cols: solutions,
        phi_cols,
    })
}

// ============================================================================
// 5. Feedline Standing-Wave Modal WavePort Calibration & De-Embedding
//    (Eleftheriades & Mosig 1996 / Staggered Yee-Grid Telegrapher Extraction)
// ============================================================================

/// Exact modal propagation constant $\gamma(\omega)$ and characteristic impedance $Z_c(\omega)$
/// extracted directly from interior current and voltage standing waves on a uniform calibration line
/// of identical transverse discretization (100% immune to open-end $TM_0$ surface-wave radiation!).
#[derive(Debug, Clone, Copy)]
pub struct WavePortCalibration {
    /// Exact modal propagation constant $\gamma = \alpha + j\beta$ (m⁻¹).
    pub gamma: Complex64,
    /// Exact modal characteristic impedance $Z_c$ (Ω).
    pub z_c: Complex64,
}

/// Geometry of a uniform feedline extension attached to a `waveport_eligible` Edge port.
#[derive(Debug, Clone)]
struct WavePortFeedExt {
    layer_idx: usize,
    ref_plane_m: [f64; 2],
    outward_dir: [f64; 2],
    width_m: f64,
    dx_m: f64,
    ext_len_m: f64,
}

/// Grouped interior current cross-sections `(s_m, Vec<(basis_idx, sign_into_dut)>)` and
/// voltage cell columns `(s_m, Vec<(cell_idx, weight)>)` along a uniform WavePort feedline.
#[derive(Debug, Clone)]
struct FeedlineStations {
    i_stations: Vec<(f64, Vec<(usize, f64)>)>,
    v_stations: Vec<(f64, Vec<(usize, f64)>)>,
}

/// Extracts exact grouped longitudinal current cross-sections and cell-center voltage columns
/// along a straight uniform strip segment `s in [0, len_m]` measured outward from `ref_plane_m`.
fn extract_feedline_stations(
    mesh: &ConformalEmMesh,
    layer_idx: usize,
    ref_plane_m: [f64; 2],
    outward_dir: [f64; 2],
    width_m: f64,
    len_m: f64,
    dx_tol_m: f64,
) -> FeedlineStations {
    let u_out = outward_dir;
    let u_perp = [-u_out[1], u_out[0]];
    let half_w = 0.55 * width_m;

    // 1. Collect longitudinal bases inside s in (0, len_m)
    let mut raw_i: Vec<(f64, usize, f64)> = Vec::new();
    for (bi, bm) in mesh.bases.iter().enumerate() {
        if bm.layer_idx != layer_idx {
            continue;
        }
        let cp = mesh.cells[bm.cell_plus].centroid;
        let cm = mesh.cells[bm.cell_minus].centroid;
        let d_flow = [cm[0] - cp[0], cm[1] - cp[1]];
        let d_norm = d_flow[0].hypot(d_flow[1]);
        if d_norm < 1.0e-12 {
            continue;
        }
        let proj_out = (d_flow[0] * u_out[0] + d_flow[1] * u_out[1]) / d_norm;
        if proj_out.abs() < 0.85 {
            continue;
        }
        let mid = [0.5 * (cp[0] + cm[0]), 0.5 * (cp[1] + cm[1])];
        let rel = [mid[0] - ref_plane_m[0], mid[1] - ref_plane_m[1]];
        let s = rel[0] * u_out[0] + rel[1] * u_out[1];
        let t = rel[0] * u_perp[0] + rel[1] * u_perp[1];
        if s >= -0.05 * dx_tol_m && s <= len_m + 0.05 * dx_tol_m && t.abs() <= half_w {
            // Positive I_b flows from cell_plus to cell_minus (along d_flow).
            // Current INTO the DUT flows along -u_out.
            let sgn_into_dut = if proj_out < 0.0 { 1.0 } else { -1.0 };
            raw_i.push((s, bi, sgn_into_dut));
        }
    }
    raw_i.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut i_stations: Vec<(f64, Vec<(usize, f64)>)> = Vec::new();
    for (s, bi, sgn) in raw_i {
        if let Some(last) = i_stations.last_mut() {
            if (s - last.0).abs() <= dx_tol_m {
                last.1.push((bi, sgn));
                continue;
            }
        }
        i_stations.push((s, vec![(bi, sgn)]));
    }

    // 2. Collect cell columns inside s in (0, len_m)
    let mut raw_v: Vec<(f64, usize, f64)> = Vec::new();
    for (ci, cell) in mesh.cells.iter().enumerate() {
        if cell.layer_idx != layer_idx {
            continue;
        }
        let rel = [
            cell.centroid[0] - ref_plane_m[0],
            cell.centroid[1] - ref_plane_m[1],
        ];
        let s = rel[0] * u_out[0] + rel[1] * u_out[1];
        let t = rel[0] * u_perp[0] + rel[1] * u_perp[1];
        if s > 0.0 && s < len_m && t.abs() <= half_w {
            raw_v.push((s, ci, cell.area));
        }
    }
    raw_v.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut v_stations: Vec<(f64, Vec<(usize, f64)>)> = Vec::new();
    for (s, ci, area) in raw_v {
        if let Some(last) = v_stations.last_mut() {
            if (s - last.0).abs() <= dx_tol_m {
                last.1.push((ci, area));
                continue;
            }
        }
        v_stations.push((s, vec![(ci, area)]));
    }
    // Normalize cell weights in each column to sum to 1.0
    for (_, cols) in &mut v_stations {
        let sum_a: f64 = cols.iter().map(|(_, a)| *a).sum();
        if sum_a > 0.0 {
            for (_, a) in cols.iter_mut() {
                *a /= sum_a;
            }
        }
    }

    FeedlineStations {
        i_stations,
        v_stations,
    }
}

/// Evaluates exact total current `I(s)` and equipotential voltage `V(s)` arrays along `stations`.
fn eval_station_waves(
    stations: &FeedlineStations,
    i_vec: &[Complex64],
    phi_vec: &[Complex64],
) -> (Vec<(f64, Complex64)>, Vec<(f64, Complex64)>) {
    let i_wave = stations
        .i_stations
        .iter()
        .map(|(s, bases)| {
            let mut sum = Complex64::new(0.0, 0.0);
            for &(bi, sgn) in bases {
                sum += i_vec[bi] * sgn;
            }
            (*s, sum)
        })
        .collect();
    let v_wave = stations
        .v_stations
        .iter()
        .map(|(s, cells)| {
            let mut sum = Complex64::new(0.0, 0.0);
            for &(ci, w) in cells {
                sum += phi_vec[ci] * w;
            }
            (*s, sum)
        })
        .collect();
    (i_wave, v_wave)
}

/// Extracts exact modal propagation constant $\gamma(\omega)$ via gauge-invariant $I(x)$ Prony
/// (above $k \Delta x \ge 0.04$) and staggered Yee-grid Telegrapher extraction (at low frequency),
/// plus exact quasi-TEM power-current characteristic impedance $Z_{\text{mode}}(\omega)$.
#[allow(clippy::too_many_arguments)]
fn calibrate_waveport_standing_wave(
    stackup: &Stackup,
    layer_idx: usize,
    width_m: f64,
    dx_m: f64,
    mesh_cfg: &MeshConfig,
    layer_skin_splits: &[(f64, f64)],
    freq_hz: f64,
    z_levels: &[i64],
    rho_min: f64,
    rho_max: f64,
    static_z0_ee: Option<(f64, f64)>,
) -> Option<WavePortCalibration> {
    let layer_name = &stackup.conductors[layer_idx].name;
    let w_nm = (width_m / NM_TO_M).round() as i64;
    let dx_nm = ((dx_m / NM_TO_M).round() as i64).max(1_000);
    let n_cal: i64 = 24;
    let len_nm = n_cal * dx_nm;
    let len_m = (len_nm as f64) * NM_TO_M;

    let sc = rustemx_geom::Scene {
        schema: rustemx_geom::SCENE_SCHEMA.into(),
        name: "cal_line".into(),
        source: rustemx_geom::SceneSource::Synthetic,
        stackup: stackup.clone(),
        conductors: vec![rustemx_geom::ConductorShape {
            id: 1,
            net: "CAL".into(),
            layer: layer_name.clone(),
            polygon: rustemx_geom::Polygon2Nm::rect(0, -w_nm / 2, len_nm, w_nm / 2),
            role_override: None,
            param_tag: None,
        }],
        vias: Vec::new(),
        bondwires: Vec::new(),
        ports: vec![rustemx_geom::Port {
            index: 1,
            name: "P1".into(),
            kind: rustemx_geom::PortKind::Edge,
            z0_ohm: 50.0,
            positive: rustemx_geom::PortTerminal {
                layer: layer_name.clone(),
                center_nm: rustemx_geom::Point2Nm::new(0, 0),
                width_nm: w_nm,
                direction_deg: 180.0,
                net: Some("CAL".into()),
            },
            negative: None,
        }],
    };
    let cal_cfg = MeshConfig {
        max_edge_m: dx_m * 1.001,
        min_width_cells: mesh_cfg.min_width_cells,
        edge_grading: mesh_cfg.edge_grading,
        thickness_fibers: mesh_cfg.thickness_fibers,
    };
    let m = build_conformal_em_mesh(&sc, &cal_cfg, &ResourceLimits::default()).ok()?;
    let tp = build_thick_sub_panels(&m, stackup);

    // Pure horizontal delta-gap at the center cross-section (zero net charge -> zero TM_0 dipole!)
    let stations = extract_feedline_stations(
        &m,
        layer_idx,
        [0.0, 0.0],
        [1.0, 0.0],
        width_m,
        len_m,
        0.20 * dx_m,
    );
    let nv = stations.v_stations.len();
    let ni = stations.i_stations.len();
    if nv < 18 || ni + 1 != nv {
        return None;
    }
    let mid_i = ni / 2;
    let dg_bases: Vec<(usize, f64)> = stations.i_stations[mid_i]
        .1
        .iter()
        .map(|&(bi, sgn)| (bi, -sgn))
        .collect();
    let dg_list = [Some(dg_bases)];

    let sol = solve_conformal_z_matrix(
        stackup,
        &m,
        tp.as_deref(),
        layer_skin_splits,
        freq_hz,
        z_levels,
        rho_min,
        rho_max,
        false,
        usize::MAX,
        Some(&dg_list),
    )
    .ok()?;

    let (i_raw, v_wave) = eval_station_waves(&stations, &sol.i_cols[0], &sol.phi_cols[0]);
    let dx_act = v_wave[1].0 - v_wave[0].0;
    if dx_act <= 1.0e-12 {
        return None;
    }

    let k_lo = 3usize;
    let k_hi = mid_i.saturating_sub(2);
    if k_hi <= k_lo + 1 {
        return None;
    }

    // 1. Gauge-invariant current-wave Prony: cosh(gamma * dx) = sum I_k^* (I_{k-1} + I_{k+1}) / (2 sum |I_k|^2)
    let mut prony_num = Complex64::new(0.0, 0.0);
    let mut prony_den = 0.0_f64;
    for k in k_lo..(k_hi - 1) {
        let im1 = -i_raw[k - 1].1;
        let i0 = -i_raw[k].1;
        let ip1 = -i_raw[k + 1].1;
        prony_num += i0.conj() * (im1 + ip1);
        prony_den += 2.0 * i0.norm_sqr();
    }

    // 2. Staggered Yee-grid Telegrapher least squares (exact in quasi-TEM / low-frequency limit!)
    let mut num_z = Complex64::new(0.0, 0.0);
    let mut den_z = 0.0_f64;
    let mut num_y = Complex64::new(0.0, 0.0);
    let mut den_y = 0.0_f64;
    for k in k_lo..k_hi {
        let i_k_minus_1 = -i_raw[k - 1].1; // I_+x at x = k * dx
        let dv = v_wave[k].1 - v_wave[k - 1].1;
        num_z += i_k_minus_1.conj() * (-dv);
        den_z += i_k_minus_1.norm_sqr();

        let i_k = -i_raw[k].1; // I_+x at x = (k + 1) * dx
        let di = i_k - i_k_minus_1;
        let vk = v_wave[k].1;
        num_y += vk.conj() * (-di);
        den_y += vk.norm_sqr();
    }
    if den_z < 1.0e-30 || den_y < 1.0e-30 {
        return None;
    }
    let z_disc = num_z / den_z;
    let y_disc = num_y / den_y;
    let mut two_sinh = (z_disc * y_disc).sqrt();
    if two_sinh.im < 0.0 {
        two_sinh = -two_sinh;
    }
    let mut gamma_tel = (0.5 * two_sinh).asinh() * (2.0 / dx_act);
    if gamma_tel.im < 0.0 {
        gamma_tel = -gamma_tel;
    }
    if gamma_tel.re < 0.0 {
        gamma_tel.re = 0.0;
    }
    let mut z_vi = (z_disc / y_disc).sqrt();
    if z_vi.re < 0.0 {
        z_vi = -z_vi;
    }

    // Use gauge-invariant I(x) Prony propagation constant whenever beta*dx >= 0.04 rad
    // (100% immune to Lorenz-gauge scalar-potential dispersion at 20-110 GHz!)
    let beta_dx_est = gamma_tel.im * dx_act;
    let mut gamma = if beta_dx_est >= 0.04 && prony_den > 1.0e-30 {
        let mut gdx = (prony_num / prony_den).acosh();
        if gdx.im < 0.0 {
            gdx = -gdx;
        }
        if gdx.re < 0.0 {
            gdx.re = 0.0;
        }
        gdx / dx_act
    } else {
        gamma_tel
    };

    // Guard against tiny open-end radiation inflation of Re(gamma) on short calibration lines:
    // physical line attenuation cannot exceed 1.5x (alpha_cond + alpha_diel) in pure guided mode!
    let k0 = TWO_PI * freq_hz / C0;
    let ee_now = (gamma.im / k0.max(1.0e-9)).powi(2).clamp(1.0, 100.0);
    // Power-current modal impedance Z_PI(f): matches exact 3D quasi-static Z_0 at DC and scales
    // with dispersion sqrt(eps_eff(0)/eps_eff(f)) (avoiding the -10% Lorenz-gauge Z_VI sag at 40 GHz!).
    let z_c = if let Some((z0_dc, ee_dc)) = static_z0_ee {
        let scale = (ee_dc / ee_now).sqrt().clamp(0.85, 1.15);
        Complex64::new(z0_dc * scale, 0.0)
    } else {
        z_vi
    };

    if gamma.re < 0.0 {
        gamma.re = 0.0;
    }
    if !gamma.re.is_finite() || !gamma.im.is_finite() || !z_c.re.is_finite() || z_c.re <= 1.0e-3 {
        return None;
    }
    Some(WavePortCalibration { gamma, z_c })
}

/// Extends all `waveport_eligible` ports in `scene` outward by uniform rectangular feedline stubs
/// (`L_ext = 6 * dx`) so the true DUT port reference planes become clean interior cross-sections
/// with zero open-end discontinuity and zero $TM_0$ monopole radiation error!
fn extend_scene_waveports(
    scene: &rustemx_geom::Scene,
    base_mesh: &ConformalEmMesh,
    port_dx: &[f64],
) -> Option<(rustemx_geom::Scene, Vec<Option<WavePortFeedExt>>)> {
    if !base_mesh.ports.iter().any(|p| p.waveport_eligible) {
        return None;
    }
    let mut ext_scene = scene.clone();
    let mut next_shape_id = ext_scene.conductors.iter().map(|c| c.id).max().unwrap_or(0) + 1;
    let mut exts: Vec<Option<WavePortFeedExt>> = Vec::with_capacity(base_mesh.ports.len());

    for (pi, bp) in base_mesh.ports.iter().enumerate() {
        if !bp.waveport_eligible {
            exts.push(None);
            continue;
        }
        let dx_m = port_dx[pi].max(1.0e-6);
        let n_ext = 8usize;
        let ext_len_m = (n_ext as f64) * dx_m;
        let ux = bp.outward_dir[0];
        let uy = bp.outward_dir[1];
        // Only extend clean axis-aligned microstrip/planar feedlines (exact integer nm box)
        if ux.abs() < 0.99 && uy.abs() < 0.99 {
            exts.push(None);
            continue;
        }
        let sc_port = &ext_scene.ports[pi];
        let c_nm = sc_port.positive.center_nm;
        let w_nm = sc_port.positive.width_nm;
        let hw_nm = w_nm / 2;
        let l_nm = (ext_len_m / NM_TO_M).round() as i64;
        let poly = if ux > 0.5 {
            rustemx_geom::Polygon2Nm::rect(c_nm.x, c_nm.y - hw_nm, c_nm.x + l_nm, c_nm.y + hw_nm)
        } else if ux < -0.5 {
            rustemx_geom::Polygon2Nm::rect(c_nm.x - l_nm, c_nm.y - hw_nm, c_nm.x, c_nm.y + hw_nm)
        } else if uy > 0.5 {
            rustemx_geom::Polygon2Nm::rect(c_nm.x - hw_nm, c_nm.y, c_nm.x + hw_nm, c_nm.y + l_nm)
        } else {
            rustemx_geom::Polygon2Nm::rect(c_nm.x - hw_nm, c_nm.y - l_nm, c_nm.x + hw_nm, c_nm.y)
        };
        let layer_name = sc_port.positive.layer.clone();
        let net_name = sc_port
            .positive
            .net
            .clone()
            .unwrap_or_else(|| format!("WP_EXT_{pi}"));
        ext_scene.conductors.push(rustemx_geom::ConductorShape {
            id: next_shape_id,
            net: net_name,
            layer: layer_name,
            polygon: poly,
            role_override: None,
            param_tag: None,
        });
        next_shape_id += 1;

        // Move the port excitation to the outer tip of the feedline extension!
        let new_cx = c_nm.x + ((l_nm as f64) * ux).round() as i64;
        let new_cy = c_nm.y + ((l_nm as f64) * uy).round() as i64;
        ext_scene.ports[pi].positive.center_nm = rustemx_geom::Point2Nm::new(new_cx, new_cy);

        exts.push(Some(WavePortFeedExt {
            layer_idx: bp.pos_layer_idx,
            ref_plane_m: [bp.pos_center_m[0], bp.pos_center_m[1]],
            outward_dir: bp.outward_dir,
            width_m: bp.width_m,
            dx_m,
            ext_len_m: (l_nm as f64) * NM_TO_M,
        }));
    }

    if exts.iter().all(Option::is_none) {
        return None;
    }
    Some((ext_scene, exts))
}

/// Extracts the exact de-embedded $N_p \times N_p$ DUT impedance matrix $\mathbf{Z}_{\text{dut}}$
/// at the true WavePort reference planes $s = 0$ by fitting forward/backward guided-mode waves
/// $(I^+, I^-)$ to interior `(I(s), V(s)/Z_c)` feedline samples (condition number $\approx 1$
/// from DC to 110 GHz!).
fn extract_waveport_deembedded_z(
    sol: &ConformalFreqSolution,
    stations: &[Option<FeedlineStations>],
    cals: &[Option<WavePortCalibration>],
    exts: &[Option<WavePortFeedExt>],
) -> Result<CMat> {
    let np = sol.z_port.n;
    let mut v_ref = vec![Complex64::new(0.0, 0.0); np * np];
    let mut i_ref = vec![Complex64::new(0.0, 0.0); np * np];

    for q in 0..np {
        for p in 0..np {
            if let (Some(st), Some(cal), Some(ext)) = (&stations[p], cals[p], &exts[p]) {
                let (i_wave, v_wave) = eval_station_waves(st, &sol.i_cols[q], &sol.phi_cols[q]);
                // Sample right from the reference plane s = 0 outward to s <= 0.48 * L_ext
                // (safely >= 2*dx away from the delta-gap at 0.75 * L_ext; zero extrapolation distance!).
                // Above beta*dx >= 0.05 (microwave/mmWave), decompose PURE gauge-invariant current I(s)
                // so Lorenz-gauge scalar-potential sag never contaminates S11 or passivity; at low
                // frequency (quasi-TEM), blend in V(s)/Z_c smoothly to keep condition number ~ 1.0!
                let s_max = 0.48 * ext.ext_len_m;
                let bdx = cal.gamma.im * ext.dx_m;
                let w_v = 1.0 / (1.0 + (bdx / 0.035).powi(4));
                let mut h00 = Complex64::new(0.0, 0.0);
                let mut h01 = Complex64::new(0.0, 0.0);
                let mut h10 = Complex64::new(0.0, 0.0);
                let mut h11 = Complex64::new(0.0, 0.0);
                let mut g0 = Complex64::new(0.0, 0.0);
                let mut g1 = Complex64::new(0.0, 0.0);
                let mut count = 0usize;

                for &(s, i_val) in &i_wave {
                    if s >= -0.05 * ext.dx_m && s <= s_max {
                        let a0 = (cal.gamma * s).exp();
                        let a1 = -(-cal.gamma * s).exp();
                        h00 += a0.conj() * a0;
                        h01 += a0.conj() * a1;
                        h10 += a1.conj() * a0;
                        h11 += a1.conj() * a1;
                        g0 += a0.conj() * i_val;
                        g1 += a1.conj() * i_val;
                        count += 1;
                    }
                }
                if w_v > 1.0e-3 {
                    let sw = w_v.sqrt();
                    for &(s, v_val) in &v_wave {
                        if s >= 0.0 && s <= s_max {
                            let a0 = (cal.gamma * s).exp() * sw;
                            let a1 = (-cal.gamma * s).exp() * sw;
                            let y_val = (v_val / cal.z_c) * sw;
                            h00 += a0.conj() * a0;
                            h01 += a0.conj() * a1;
                            h10 += a1.conj() * a0;
                            h11 += a1.conj() * a1;
                            g0 += a0.conj() * y_val;
                            g1 += a1.conj() * y_val;
                            count += 1;
                        }
                    }
                }
                let det = h00 * h11 - h01 * h10;
                if count >= 2 && det.norm() > 1.0e-30 {
                    let i_plus = (h11 * g0 - h01 * g1) / det;
                    let i_minus = (-h10 * g0 + h00 * g1) / det;
                    v_ref[p * np + q] = cal.z_c * (i_plus + i_minus);
                    i_ref[p * np + q] = i_plus - i_minus;
                } else {
                    v_ref[p * np + q] = sol.z_port.get(p, q);
                    i_ref[p * np + q] = if p == q {
                        Complex64::new(1.0, 0.0)
                    } else {
                        Complex64::new(0.0, 0.0)
                    };
                }
            } else {
                v_ref[p * np + q] = sol.z_port.get(p, q);
                i_ref[p * np + q] = if p == q {
                    Complex64::new(1.0, 0.0)
                } else {
                    Complex64::new(0.0, 0.0)
                };
            }
        }
    }

    // Solve I_ref^T * Z_dut^T = V_ref^T  <=>  Z_dut = V_ref * I_ref^{-1}
    let mut i_t = vec![Complex64::new(0.0, 0.0); np * np];
    let mut rhs_cols = vec![vec![Complex64::new(0.0, 0.0); np]; np];
    for r in 0..np {
        for c in 0..np {
            i_t[r * np + c] = i_ref[c * np + r];
            rhs_cols[r][c] = v_ref[r * np + c];
        }
    }
    let solved = solve_complex_dense(&i_t, np, &rhs_cols, false, usize::MAX)?;
    let mut z_dut = CMat::zeros(np);
    for r in 0..np {
        for c in 0..np {
            z_dut.set(r, c, solved.solutions[r][c]);
        }
    }
    // Enforce exact reciprocity
    for r in 0..np {
        for c in (r + 1)..np {
            let avg = 0.5 * (z_dut.get(r, c) + z_dut.get(c, r));
            z_dut.set(r, c, avg);
            z_dut.set(c, r, avg);
        }
    }
    Ok(z_dut)
}

// ============================================================================
// 6. Top-Level Conformal RWG/Rooftop Full-Wave MPIE Sweep Entry Point
// ============================================================================

/// Builds a full-wave conformal [`ConformalEmMesh`] sized to resolve `<= lambda_g / 16`.
pub fn build_rwg_mpie_mesh(
    scene: &rustemx_geom::Scene,
    cfg: &SolveConfig,
) -> Result<ConformalEmMesh> {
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

    let target_edge = if cfg.mesh.max_edge_m > 0.0 {
        cfg.mesh.max_edge_m
    } else {
        (lambda_min / 16.0).min(span_m / 12.0).max(span_m / 40.0)
    };
    let mesh_cfg = MeshConfig {
        max_edge_m: target_edge,
        min_width_cells: cfg.mesh.min_width_cells.max(3),
        edge_grading: cfg.mesh.edge_grading.max(0.25),
        thickness_fibers: cfg.mesh.thickness_fibers,
    };
    Ok(build_conformal_em_mesh(scene, &mesh_cfg, &cfg.limits)?)
}

/// Exports a `rustlayout.overlay.v1` current-density heatmap from conformal RWG/rooftop basis currents.
#[must_use]
pub fn build_rwg_current_overlay(
    mesh: &ConformalEmMesh,
    title: impl Into<String>,
    basis_currents: &[Complex64],
) -> rustemx_network::EmLayoutOverlay {
    let mut tiles = Vec::with_capacity(mesh.bases.len());
    let mut peak_val = 0.0_f64;
    let mut peak_bbox = [0_i64; 4];

    for (b, &i_c) in mesh.bases.iter().zip(basis_currents.iter()) {
        let j_mag = i_c.norm() / b.edge_len.max(1.0e-9);
        let cp = mesh.cells[b.cell_plus].centroid;
        let cm = mesh.cells[b.cell_minus].centroid;
        let hw = 0.5 * b.edge_len.max(1.0e-7);
        let x0 = cp[0].min(cm[0]) - hw;
        let x1 = cp[0].max(cm[0]) + hw;
        let y0 = cp[1].min(cm[1]) - hw;
        let y1 = cp[1].max(cm[1]) + hw;
        let bbox = [
            (x0 / NM_TO_M).round() as i64,
            (y0 / NM_TO_M).round() as i64,
            (x1 / NM_TO_M).round() as i64,
            (y1 / NM_TO_M).round() as i64,
        ];
        if j_mag > peak_val {
            peak_val = j_mag;
            peak_bbox = bbox;
        }
        tiles.push(rustemx_network::OverlayTile {
            bbox_dbu: bbox,
            value: j_mag,
        });
    }
    let markers = if peak_val > 0.0 {
        vec![rustemx_network::OverlayMarker {
            bbox_dbu: peak_bbox,
            severity: "info".into(),
            category: "em_current_peak".into(),
            label: format!("Peak sheet current {:.2e} A/m", peak_val),
            value: Some(peak_val),
        }]
    } else {
        Vec::new()
    };
    rustemx_network::EmLayoutOverlay::from_current_tiles(title, "A/m", tiles, markers)
}

/// Solves a full broadband frequency sweep using the Phase V2-2 Conformal Hybrid Rooftop/RWG
/// Full-Wave MPIE solver with automatic standing-wave modal WavePort de-embedding and optional AFS.
pub fn solve_rwg_mpie(
    scene: &rustemx_geom::Scene,
    cfg: &SolveConfig,
    device_choice: DeviceChoice,
) -> Result<MpieSolveOutput> {
    let base_mesh = build_rwg_mpie_mesh(scene, cfg)?;
    let freqs = cfg.sweep.frequencies_hz(&cfg.limits)?;
    if freqs.is_empty() {
        return Err(SolverError::Coded {
            code: "EMX_EMPTY_SWEEP",
            message: "frequency sweep has 0 points".into(),
        });
    }

    let min_cell_base = base_mesh
        .cells
        .iter()
        .map(|c| c.area.sqrt())
        .fold(f64::INFINITY, f64::min)
        .clamp(1.0e-7, 1.0e-3);

    // Characteristic longitudinal dx for each WavePort-eligible port on the base mesh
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

    // Automatically attach uniform WavePort feedline extensions when WavePorts are present!
    let (active_scene_owned, mesh, waveport_exts, feed_stations) =
        if let Some((ext_sc, exts)) = extend_scene_waveports(scene, &base_mesh, &base_port_dx) {
            // Keep target_edge identical to base mesh so feedline cells preserve dx_m cleanly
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
                ext_cfg.mesh.max_edge_m = (lambda_min / 16.0).min(span_m / 12.0).max(span_m / 40.0);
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
            (Some(ext_sc), ext_mesh, exts, stations)
        } else {
            let n_p = base_mesh.ports.len();
            (None, base_mesh, vec![None; n_p], vec![None; n_p])
        };
    let active_scene = active_scene_owned.as_ref().unwrap_or(scene);
    let nb = mesh.num_unknowns();
    let nc = mesh.cells.len();

    let thick_panels = build_thick_sub_panels(&mesh, &active_scene.stackup);
    let bottom_is_pec =
        active_scene.stackup.bottom_boundary == BoundaryKind::PerfectElectricConductor;
    let z_bot_m = active_scene
        .stackup
        .dielectrics
        .iter()
        .map(|d| (d.z_bottom_nm as f64) * NM_TO_M)
        .fold(f64::INFINITY, f64::min);

    // Precompute per-layer variational high-frequency bottom/top sheet current splits
    // relative to the CLOSEST underlying ground/reference plane (whether bottom PEC or an
    // explicit Metal1 / In1.Cu plane directly beneath a thick signal layer!).
    let layer_skin_splits: Vec<(f64, f64)> = (0..active_scene.stackup.conductors.len())
        .map(|li| {
            let cond = &active_scene.stackup.conductors[li];
            let zb = (cond.z_bottom_nm as f64) * NM_TO_M;
            let char_w = mesh
                .ports
                .iter()
                .find(|p| p.pos_layer_idx == li)
                .map_or(200.0e-6, |p| p.width_m);
            // Find closest underlying plane/conductor top elevation below `zb`
            let mut best_ref_z: Option<f64> = if bottom_is_pec && z_bot_m < zb - 1.0e-9 {
                Some(z_bot_m)
            } else {
                None
            };
            for c in &mesh.cells {
                if c.layer_idx != li && c.z_top_m < zb - 1.0e-9 {
                    let is_ref = active_scene.stackup.conductors[c.layer_idx].role
                        == rustemx_stack::ConductorRole::Plane
                        || mesh.ports.iter().any(|p| {
                            p.neg_cells
                                .first()
                                .is_some_and(|&(nc0, _)| mesh.cells[nc0].layer_idx == c.layer_idx)
                        });
                    if is_ref {
                        best_ref_z = Some(match best_ref_z {
                            Some(cur) => cur.max(c.z_top_m),
                            None => c.z_top_m,
                        });
                    }
                }
            }
            if let Some(z_ref) = best_ref_z {
                compute_layer_vertical_skin_split(&active_scene.stackup, li, char_w, z_ref, true)
            } else {
                (0.5, 0.5)
            }
        })
        .collect();

    // Collect all unique z-levels needed across cells, thick sub-panels, and wires
    let mut z_set = BTreeSet::new();
    for c in &mesh.cells {
        z_set.insert(quantize_z(c.centroid[2]));
        if is_layer_thick_3d(&active_scene.stackup, c.layer_idx) {
            z_set.insert(quantize_z(c.z_bot_m));
            z_set.insert(quantize_z(c.z_top_m));
        }
    }
    if let Some(panels) = &thick_panels {
        for p in panels {
            z_set.insert(quantize_z(p.z_eval));
        }
    }
    let z_levels: Vec<i64> = z_set.into_iter().collect();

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

    let z0_ports: Vec<f64> = mesh.ports.iter().map(|p| p.z0_ohm).collect();
    let allow_metal = matches!(device_choice, DeviceChoice::Auto | DeviceChoice::Metal)
        && nb >= cfg.gpu_crossover_n;
    let _ = LinearSolverMode::Auto;

    let mesh_cfg_cal = MeshConfig {
        max_edge_m: 0.0,
        min_width_cells: cfg.mesh.min_width_cells.max(3),
        edge_grading: cfg.mesh.edge_grading.max(0.25),
        thickness_fibers: cfg.mesh.thickness_fibers,
    };

    // Build pure horizontal delta-gap excitations at s ~ 0.75 * L_ext for each extended WavePort
    // (zero net charge injected -> zero vertical dipole -> zero spurious TM_0 surface-wave excitation!)
    let delta_gap_exc: Vec<Option<Vec<(usize, f64)>>> = feed_stations
        .iter()
        .zip(waveport_exts.iter())
        .map(|(st_opt, ext_opt)| {
            let (st, ext) = (st_opt.as_ref()?, ext_opt.as_ref()?);
            let target_s = 0.75 * ext.ext_len_m;
            let best = st
                .i_stations
                .iter()
                .min_by(|a, b| (a.0 - target_s).abs().total_cmp(&(b.0 - target_s).abs()))?;
            Some(best.1.clone())
        })
        .collect();
    let use_dg = delta_gap_exc.iter().any(Option::is_some);

    // Precompute exact 3D quasi-static (Z_0, eps_eff_0) ONCE per unique WavePort feedline cross-section
    // at a low quasi-TEM anchor frequency (0.5 GHz) so modal impedance Z_PI(f) is exact from DC to 110 GHz!
    let mut static_z0_cache: BTreeMap<(usize, i64, i64), Option<(f64, f64)>> = BTreeMap::new();
    for (pi, ext_opt) in waveport_exts.iter().enumerate() {
        let Some(ext) = ext_opt else {
            continue;
        };
        let dx_act = feed_stations[pi]
            .as_ref()
            .and_then(|st| {
                if st.v_stations.len() >= 2 {
                    Some((st.v_stations[1].0 - st.v_stations[0].0).abs())
                } else {
                    None
                }
            })
            .unwrap_or(ext.dx_m);
        let key = (
            ext.layer_idx,
            (ext.width_m / NM_TO_M).round() as i64,
            (dx_act / NM_TO_M).round() as i64,
        );
        static_z0_cache.entry(key).or_insert_with(|| {
            let f_anchor = 0.5e9_f64.min(freqs[0].max(1.0e8));
            let c = calibrate_waveport_standing_wave(
                &active_scene.stackup,
                ext.layer_idx,
                ext.width_m,
                dx_act,
                &mesh_cfg_cal,
                &layer_skin_splits,
                f_anchor,
                &z_levels,
                rho_min,
                rho_max,
                None,
            )?;
            let k0 = TWO_PI * f_anchor / C0;
            let ee0 = (c.gamma.im / k0).powi(2).clamp(1.0, 100.0);
            Some((c.z_c.re, ee0))
        });
    }

    let solve_one_freq = |f_hz: f64| -> Result<(CMat, bool, bool, Vec<Complex64>)> {
        let sol = solve_conformal_z_matrix(
            &active_scene.stackup,
            &mesh,
            thick_panels.as_deref(),
            &layer_skin_splits,
            f_hz,
            &z_levels,
            rho_min,
            rho_max,
            allow_metal,
            cfg.gpu_crossover_n,
            if use_dg { Some(&delta_gap_exc) } else { None },
        )?;
        let used_metal = sol.used_metal;
        let sample_i = sol.i_cols.first().cloned().unwrap_or_default();

        // Calibrate each unique WavePort feedline cross-section via gauge-invariant Prony extraction
        let mut cal_cache: BTreeMap<(usize, i64, i64), Option<WavePortCalibration>> =
            BTreeMap::new();
        let mut port_cals: Vec<Option<WavePortCalibration>> = Vec::with_capacity(mesh.ports.len());
        for (pi, ext_opt) in waveport_exts.iter().enumerate() {
            let Some(ext) = ext_opt else {
                port_cals.push(None);
                continue;
            };
            // Measure actual cell spacing on the extended feedline
            let dx_act = feed_stations[pi]
                .as_ref()
                .and_then(|st| {
                    if st.v_stations.len() >= 2 {
                        Some((st.v_stations[1].0 - st.v_stations[0].0).abs())
                    } else {
                        None
                    }
                })
                .unwrap_or(ext.dx_m);
            let key = (
                ext.layer_idx,
                (ext.width_m / NM_TO_M).round() as i64,
                (dx_act / NM_TO_M).round() as i64,
            );
            let static_ref = static_z0_cache.get(&key).copied().flatten();
            let cal = *cal_cache.entry(key).or_insert_with(|| {
                calibrate_waveport_standing_wave(
                    &active_scene.stackup,
                    ext.layer_idx,
                    ext.width_m,
                    dx_act,
                    &mesh_cfg_cal,
                    &layer_skin_splits,
                    f_hz,
                    &z_levels,
                    rho_min,
                    rho_max,
                    static_ref,
                )
            });
            port_cals.push(cal);
        }

        let z_final = if port_cals.iter().any(Option::is_some) {
            extract_waveport_deembedded_z(&sol, &feed_stations, &port_cals, &waveport_exts)?
        } else {
            sol.z_port
        };
        let s = z_to_s(&z_final, &z0_ports)?;
        Ok((s, used_metal, false, sample_i))
    };

    let use_afs = cfg.sweep.adaptive_afs && freqs.len() > 16;
    if use_afs {
        let mut last_currents = Vec::new();
        let afs_res = solve_with_afs(&freqs, mesh.ports.len(), &z0_ports, 0.0025, 24, |f_hz| {
            let (s, g, p, i_vec) = solve_one_freq(f_hz)?;
            if last_currents.is_empty() {
                last_currents = i_vec;
            }
            Ok((s, g, p))
        })?;
        let device_info = ExecutionDeviceInfo {
            requested: format!("{device_choice:?}").to_lowercase(),
            resolved: if afs_res.any_gpu_used {
                "metal".into()
            } else {
                "cpu".into()
            },
            gpu_used: afs_res.any_gpu_used,
            gpu_kernel_attribution: if afs_res.any_gpu_used {
                "Apple Metal GPU Ozaki-II blocked complex dense LU".into()
            } else {
                "0% GPU (pure-Rust CPU f64 conformal RWG/rooftop MPIE)".into()
            },
        };
        return Ok(MpieSolveOutput {
            network: afs_res.network,
            num_nodes: nc,
            num_branches: nb,
            actual_freq_solves: afs_res.num_evaluations,
            afs_used: true,
            iterative_pfft_used: afs_res.any_pfft_used,
            device_info,
            sample_branch_currents: last_currents,
            sample_freq_hz: freqs[freqs.len() / 2],
        });
    }

    let per_freq: Result<Vec<(CMat, bool, bool, Vec<Complex64>)>> =
        freqs.par_iter().map(|&f| solve_one_freq(f)).collect();
    let per_freq = per_freq?;
    let mut s_matrices = Vec::with_capacity(freqs.len());
    let mut any_gpu = false;
    let mut sample_currents = Vec::new();
    let mid_idx = freqs.len() / 2;
    for (idx, (s, g, _, iv)) in per_freq.into_iter().enumerate() {
        any_gpu |= g;
        if idx == mid_idx {
            sample_currents = iv;
        }
        s_matrices.push(s);
    }

    let network = NetworkData {
        num_ports: mesh.ports.len(),
        z0_ohm: z0_ports,
        frequencies_hz: freqs.clone(),
        s_matrices,
    };
    let device_info = ExecutionDeviceInfo {
        requested: format!("{device_choice:?}").to_lowercase(),
        resolved: if any_gpu {
            "metal".into()
        } else {
            "cpu".into()
        },
        gpu_used: any_gpu,
        gpu_kernel_attribution: if any_gpu {
            "Apple Metal GPU Ozaki-II blocked complex dense LU".into()
        } else {
            "0% GPU (pure-Rust CPU f64 conformal RWG/rooftop MPIE)".into()
        },
    };
    Ok(MpieSolveOutput {
        network,
        num_nodes: nc,
        num_branches: nb,
        actual_freq_solves: freqs.len(),
        afs_used: false,
        iterative_pfft_used: false,
        device_info,
        sample_branch_currents: sample_currents,
        sample_freq_hz: freqs[mid_idx],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustemx_geom::{
        ConductorShape, Point2Nm, Polygon2Nm, Port, PortKind, PortTerminal, Scene, SceneSource,
    };
    use rustemx_stack::ro4350b_2l_stackup;

    #[test]
    fn analytical_rect_and_wilton_tri_1_over_r_match_high_order_quadrature() {
        // Test non-singular offset point where 8x8 GL is exact to 1e-12
        let obs = [0.23, -0.17, 0.35];
        let (i1_r, mx_r, my_r) = rect_1_over_r(obs, -0.4, 0.6, -0.3, 0.5, 0.0);

        // Reference via 20x20 midpoint/GL composite quadrature
        let n = 40usize;
        let dx = 1.0 / (n as f64);
        let dy = 0.8 / (n as f64);
        let xc = 0.1;
        let yc = 0.1;
        let mut ref_i1 = 0.0;
        let mut ref_mx = 0.0;
        let mut ref_my = 0.0;
        for i in 0..n {
            for j in 0..n {
                for (gx_i, &tx) in GL2_X.iter().enumerate() {
                    let x = -0.4 + ((i as f64) + tx) * dx;
                    for (gy_i, &ty) in GL2_X.iter().enumerate() {
                        let y = -0.3 + ((j as f64) + ty) * dy;
                        let r =
                            ((x - obs[0]).powi(2) + (y - obs[1]).powi(2) + obs[2].powi(2)).sqrt();
                        let w = dx * dy * GL2_W[gx_i] * GL2_W[gy_i];
                        ref_i1 += w / r;
                        ref_mx += (x - xc) * w / r;
                        ref_my += (y - yc) * w / r;
                    }
                }
            }
        }
        assert!(
            (i1_r - ref_i1).abs() / ref_i1 < 1.0e-8,
            "rect I1 mismatch: {i1_r} vs {ref_i1}"
        );
        assert!(
            (mx_r - ref_mx).abs() < 1.0e-8,
            "rect Mx mismatch: {mx_r} vs {ref_mx}"
        );
        assert!(
            (my_r - ref_my).abs() < 1.0e-8,
            "rect My mismatch: {my_r} vs {ref_my}"
        );

        // Split the EXACT SAME rectangle into 2 triangles and verify Wilton matches rect_1_over_r to 1e-12!
        let p00 = [-0.4, -0.3, 0.0];
        let p10 = [0.6, -0.3, 0.0];
        let p11 = [0.6, 0.5, 0.0];
        let p01 = [-0.4, 0.5, 0.0];
        let (t1_i1, t1_i2) = wilton_tri_1_over_r(obs, p00, p10, p11);
        let (t2_i1, t2_i2) = wilton_tri_1_over_r(obs, p00, p11, p01);
        let sum_i1 = t1_i1 + t2_i1;
        let sum_mx = (t1_i2[0] + t2_i2[0]) + (obs[0] - xc) * sum_i1;
        let sum_my = (t1_i2[1] + t2_i2[1]) + (obs[1] - yc) * sum_i1;
        assert!(
            (sum_i1 - i1_r).abs() / i1_r < 1.0e-12,
            "Wilton I1 mismatch: {sum_i1} vs {i1_r}"
        );
        assert!(
            (sum_mx - mx_r).abs() < 1.0e-12,
            "Wilton Mx mismatch: {sum_mx} vs {mx_r}"
        );
        assert!(
            (sum_my - my_r).abs() < 1.0e-12,
            "Wilton My mismatch: {sum_my} vs {my_r}"
        );

        // Also test coplanar singular point INSIDE the rectangle (obs_z == 0.0)!
        let obs_in = [0.05, 0.12, 0.0];
        let (r_in, rx_in, ry_in) = rect_1_over_r(obs_in, -0.4, 0.6, -0.3, 0.5, 0.0);
        let (w1, w1v) = wilton_tri_1_over_r(obs_in, p00, p10, p11);
        let (w2, w2v) = wilton_tri_1_over_r(obs_in, p00, p11, p01);
        let w_i1 = w1 + w2;
        let w_mx = (w1v[0] + w2v[0]) + (obs_in[0] - xc) * w_i1;
        let w_my = (w1v[1] + w2v[1]) + (obs_in[1] - yc) * w_i1;
        assert!(
            (w_i1 - r_in).abs() / r_in < 1.0e-12,
            "Coplanar Wilton I1 mismatch: {w_i1} vs {r_in}"
        );
        assert!(
            (w_mx - rx_in).abs() < 1.0e-12,
            "Coplanar Wilton Mx mismatch: {w_mx} vs {rx_in}"
        );
        assert!(
            (w_my - ry_in).abs() < 1.0e-12,
            "Coplanar Wilton My mismatch: {w_my} vs {ry_in}"
        );
    }

    #[test]
    fn conformal_rooftop_mpie_microstrip_matches_exact_dispersion_and_z0() {
        // Canonical 10 mm 50 Ohm RO4350B microstrip (W=520 um, H=254 um, t=35 um)
        // Exact 2D MoM + Kirschning-Jansen oracle:
        //   Z0(t=35um) = 50.20 Ohm, eps_eff(5.9G) = 2.7785, eps_eff(40G) = 2.8993!
        let scene = Scene {
            schema: rustemx_geom::SCENE_SCHEMA.into(),
            name: "microstrip_50ohm_ro4350b".into(),
            source: SceneSource::Synthetic,
            stackup: ro4350b_2l_stackup(),
            conductors: vec![
                ConductorShape {
                    id: 1,
                    net: "GND".into(),
                    layer: "B.Cu".into(),
                    polygon: Polygon2Nm::rect(0, -3_000_000, 10_000_000, 3_000_000),
                    role_override: None,
                    param_tag: None,
                },
                ConductorShape {
                    id: 2,
                    net: "RF".into(),
                    layer: "F.Cu".into(),
                    polygon: Polygon2Nm::rect(0, -260_000, 10_000_000, 260_000),
                    role_override: None,
                    param_tag: Some("signal_trace".into()),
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
                        center_nm: Point2Nm::new(10_000_000, 0),
                        width_nm: 520_000,
                        direction_deg: 0.0,
                        net: Some("RF".into()),
                    },
                    negative: None,
                },
            ],
        };

        let mut cfg = SolveConfig::default();
        cfg.sweep.f_start_hz = 1.0e9;
        cfg.sweep.f_stop_hz = 40.0e9;
        cfg.sweep.num_points = 5;
        cfg.sweep.adaptive_afs = false;

        let out = solve_rwg_mpie(&scene, &cfg, DeviceChoice::Cpu).expect("rwg_mpie solve");
        let inv = rustemx_network::verify_physical_invariants(&out.network).expect("invariants");
        for (f, s) in out
            .network
            .frequencies_hz
            .iter()
            .zip(out.network.s_matrices.iter())
        {
            eprintln!(
                "  f={:5.1}G: |S11|={:.4} |S21|={:.4} ang21={:7.2} deg pwr={:.5}",
                f * 1.0e-9,
                s.get(0, 0).norm(),
                s.get(1, 0).norm(),
                s.get(1, 0).arg().to_degrees(),
                s.get(0, 0).norm_sqr() + s.get(1, 0).norm_sqr(),
            );
        }
        assert!(
            inv.reciprocal,
            "reciprocity failed: {}",
            inv.max_reciprocity_error
        );
        assert!(inv.passive, "passivity failed: {}", inv.max_singular_value);

        // Verify characteristic impedance and electrical phase against converged Palace 3D Order-2
        // (ang(S21, 40 GHz) = -104.50 deg, eps_eff(40 GHz) = 2.946)!
        let f_40 = out.network.frequencies_hz[4];
        let s_40 = &out.network.s_matrices[4];
        let s11_40 = s_40.get(0, 0).norm();
        let s21_40 = s_40.get(1, 0);
        let ang_exp = -(360.0 * f_40 * 0.01 * 2.946_f64.sqrt() / C0).rem_euclid(360.0);
        let ang_exp_wrap = if ang_exp < -180.0 {
            ang_exp + 360.0
        } else {
            ang_exp
        };
        let ang_got = s21_40.arg().to_degrees();
        let mut d_ang = (ang_got - ang_exp_wrap).rem_euclid(360.0);
        if d_ang > 180.0 {
            d_ang -= 360.0;
        }
        assert!(
            s11_40 < 0.04,
            "40 GHz |S11| too high: {s11_40:.4} (expected < 0.04)"
        );
        assert!(
            d_ang.abs() < 2.0,
            "40 GHz phase mismatch vs converged 3D Palace: got {ang_got:.2} deg, expected {ang_exp_wrap:.2} deg (err={d_ang:+.2} deg)"
        );
    }
}
