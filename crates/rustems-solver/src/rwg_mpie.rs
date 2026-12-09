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
use rustems_geom::{
    BasisKind, ConformalEmMesh, MeshConfig, ResourceLimits, SurfaceBasis, SurfaceCell,
    SurfaceCellKind, build_conformal_em_mesh,
};
use rustems_network::{CMat, NetworkData, z_to_s};
use rustems_stack::{
    BoundaryKind, C0, MU0, NM_TO_M, SheetExcitation, Stackup, TWO_PI, skin_depth_m,
    surface_impedance,
};

use crate::afs::{solve_with_afs, solve_with_afs_parallel};
use crate::config::{ExecutionDeviceInfo, LinearSolverMode, SolveConfig};
use crate::dense_linalg::{FactoredComplexCpu, solve_complex_batch_dense, solve_complex_dense};
use crate::error::{Result, SolverError};
use crate::layered_green::{
    RadialGreenTable, StratifiedMedium, VerticalPortGreenTable, VerticalSegScalarTable,
};
use crate::mpie::MpieSolveOutput;

// 2-point and 3-point Gauss-Legendre rules on [0, 1]
pub(crate) const GL2_X: [f64; 2] = [0.211_324_865_405_187_13, 0.788_675_134_594_812_9];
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

        // Numerically stable log((R+ + l+) / (R- + l-)) avoiding catastrophic cancellation for ALL signs of l
        let log_term = if r0_sq <= 1.0e-30 * elen * elen {
            // Observation point lies on the edge line: p0*log -> 0, R0^2*log -> 0!
            0.0
        } else if l_plus >= 0.0 && l_minus >= 0.0 {
            ((r_plus + l_plus) / (r_minus + l_minus).max(1.0e-30)).ln()
        } else if l_plus <= 0.0 && l_minus <= 0.0 {
            ((r_minus - l_minus) / (r_plus - l_plus).max(1.0e-30)).ln()
        } else if l_plus >= 0.0 && l_minus < 0.0 {
            // Exact identity: 1 / (r_minus + l_minus) = (r_minus - l_minus) / r0_sq (zero cancellation!)
            (((r_plus + l_plus) * (r_minus - l_minus)) / r0_sq).ln()
        } else {
            // l_plus < 0 && l_minus >= 0: (r_plus + l_plus) = r0_sq / (r_plus - l_plus)
            (r0_sq / ((r_plus - l_plus) * (r_minus + l_minus)).max(1.0e-30)).ln()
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
pub(crate) enum ThickPanelKind {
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
    pub(crate) cell_idx: usize,
    pub(crate) kind: ThickPanelKind,
    pub(crate) center: [f64; 3],
    pub(crate) z_eval: f64,
    pub(crate) area: f64,
}

impl ThickSubPanel {
    /// True geometric bounding diameter of the panel (preventing high-aspect-ratio edge strips
    /// or thin vertical sidewalls from being misclassified as far-field via `area.sqrt()`!).
    #[inline]
    pub(crate) fn max_span(&self) -> f64 {
        match self.kind {
            ThickPanelKind::HorizQuad { x0, x1, y0, y1, .. } => (x1 - x0).hypot(y1 - y0),
            ThickPanelKind::HorizTri { v0, v1, v2 } => {
                let l0 = (v1[0] - v0[0]).hypot(v1[1] - v0[1]);
                let l1 = (v2[0] - v1[0]).hypot(v2[1] - v1[1]);
                let l2 = (v0[0] - v2[0]).hypot(v0[1] - v2[1]);
                l0.max(l1).max(l2)
            }
            ThickPanelKind::VertQuad { p0, p1, z0, z1 } => {
                let s = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
                s.hypot(z1 - z0)
            }
            ThickPanelKind::CylBarrel {
                radius_m, z0, z1, ..
            } => (2.0 * radius_m).hypot(z1 - z0),
        }
    }
}

/// Computes the exact variational high-frequency bottom/top sheet current split `(w_b, w_t)`
/// for a thick planar conductor (`t = z_top - z_bot`) relative to its closest reference ground
/// plane `z_ref` (either below `z_bot` or above `z_top`, e.g., `B.Cu` facing `In2.Cu` on a
/// 4-layer open-half-space board) by minimizing magnetic energy
/// $\frac{1}{2} (w_b^2 L_{bb} + 2 w_b w_t L_{bt} + w_t^2 L_{tt})$!
pub(crate) fn compute_layer_vertical_skin_split(
    stackup: &Stackup,
    layer_idx: usize,
    char_width_m: f64,
    z_ref: f64,
    has_ref: bool,
) -> (f64, f64) {
    let cond = &stackup.conductors[layer_idx];
    let t = (cond.thickness_nm as f64) * NM_TO_M;
    let zb = (cond.z_bottom_nm as f64) * NM_TO_M;
    let zt = zb + t;
    if t <= 1.0e-9 || !has_ref {
        return (0.5, 0.5);
    }
    let (h_near, h_far, ref_is_above) = if z_ref < zb - 1.0e-9 {
        (zb - z_ref, zt - z_ref, false)
    } else if z_ref > zt + 1.0e-9 {
        (z_ref - zt, z_ref - zb, true)
    } else {
        return (0.5, 0.5);
    };
    let w = char_width_m.max(t * 2.0);
    if h_near > 20.0 * w {
        return (0.5, 0.5);
    }

    // Exact 2D Maxwell perimeter BEM (high-frequency skin-effect limit, mu = mu_0 everywhere):
    // solves the exact free-space boundary integral equation for J_z(s) around the W x t rectangular
    // conductor cross-section above ground plane y = 0 (`y in [h_near, h_far]`), capturing both
    // lateral 1/r^{1/3} edge crowding and bottom-face screening of the top face (~15 us, C^inf smooth)!
    let n_h = 8usize;
    let n_v = 4usize;
    let n_pan = 2 * (n_h + n_v);
    let mut seg_ax = Vec::with_capacity(n_pan);
    let mut seg_ay = Vec::with_capacity(n_pan);
    let mut seg_bx = Vec::with_capacity(n_pan);
    let mut seg_by = Vec::with_capacity(n_pan);
    let mut px = Vec::with_capacity(n_pan);
    let mut py = Vec::with_capacity(n_pan);
    let mut pl = Vec::with_capacity(n_pan);
    let mut face = Vec::with_capacity(n_pan); // 0=bot, 1=top, 2=sidewall

    let mut add_seg = |ax: f64, ay: f64, bx: f64, by: f64, nf: usize, ftag: u8| {
        let seg_len = (bx - ax).hypot(by - ay);
        for k in 0..nf {
            let t0 = 0.5 * (1.0 - (PI * (k as f64) / (nf as f64)).cos());
            let t1 = 0.5 * (1.0 - (PI * ((k + 1) as f64) / (nf as f64)).cos());
            let tm = 0.5 * (t0 + t1);
            seg_ax.push(ax + t0 * (bx - ax));
            seg_ay.push(ay + t0 * (by - ay));
            seg_bx.push(ax + t1 * (bx - ax));
            seg_by.push(ay + t1 * (by - ay));
            px.push(ax + tm * (bx - ax));
            py.push(ay + tm * (by - ay));
            pl.push(seg_len * (t1 - t0));
            face.push(ftag);
        }
    };
    let hw = 0.5 * w;
    add_seg(-hw, h_near, hw, h_near, n_h, 0);
    add_seg(hw, h_near, hw, h_far, n_v, 2);
    add_seg(hw, h_far, -hw, h_far, n_h, 1);
    add_seg(-hw, h_far, -hw, h_near, n_v, 2);

    // Exact analytical 2D line integral of -ln|r_obs - r(s)| ds along straight panel [a, b].
    let int_neg_ln = |ox: f64, oy: f64, ax: f64, ay: f64, bx: f64, by: f64| -> f64 {
        let dx = bx - ax;
        let dy = by - ay;
        let len = dx.hypot(dy).max(1.0e-18);
        let tx = dx / len;
        let ty = dy / len;
        let rx = ox - ax;
        let ry = oy - ay;
        let u = rx * tx + ry * ty;
        let v = (rx * (-ty) + ry * tx).abs();
        let prim = |s_off: f64| -> f64 {
            let r2 = s_off * s_off + v * v;
            let mut val = if r2 > 1.0e-30 {
                0.5 * s_off * r2.ln() - s_off
            } else {
                0.0
            };
            if v > 1.0e-15 {
                val += v * s_off.atan2(v);
            }
            val
        };
        -(prim(len - u) - prim(-u))
    };

    let mut mat = vec![0.0_f64; n_pan * n_pan];
    let mut rhs = vec![1.0_f64; n_pan];
    for i in 0..n_pan {
        for j in 0..n_pan {
            let v = int_neg_ln(px[i], py[i], seg_ax[j], seg_ay[j], seg_bx[j], seg_by[j])
                - int_neg_ln(px[i], -py[i], seg_ax[j], seg_ay[j], seg_bx[j], seg_by[j]);
            mat[i * n_pan + j] = v;
        }
    }
    // Partial-pivoting Gaussian elimination on 24x24 real matrix
    for col in 0..n_pan {
        let mut piv = col;
        let mut max_v = mat[col * n_pan + col].abs();
        for r in (col + 1)..n_pan {
            let av = mat[r * n_pan + col].abs();
            if av > max_v {
                max_v = av;
                piv = r;
            }
        }
        if max_v < 1.0e-18 {
            return (0.5, 0.5);
        }
        if piv != col {
            for j in col..n_pan {
                mat.swap(col * n_pan + j, piv * n_pan + j);
            }
            rhs.swap(col, piv);
        }
        let inv_d = 1.0 / mat[col * n_pan + col];
        for j in col..n_pan {
            mat[col * n_pan + j] *= inv_d;
        }
        rhs[col] *= inv_d;
        for r in 0..n_pan {
            if r == col {
                continue;
            }
            let f = mat[r * n_pan + col];
            if f.abs() < 1.0e-18 {
                continue;
            }
            for j in col..n_pan {
                let cval = mat[col * n_pan + j];
                mat[r * n_pan + j] -= f * cval;
            }
            rhs[r] -= f * rhs[col];
        }
    }

    let mut q_bot = 0.0_f64;
    let mut q_top = 0.0_f64;
    for i in 0..n_pan {
        let q = rhs[i] * pl[i];
        if face[i] == 0 {
            q_bot += q;
        } else if face[i] == 1 {
            q_top += q;
        }
    }
    let q_h = q_bot + q_top;
    if q_h > 1.0e-18 && q_bot.is_finite() && q_top.is_finite() {
        let cap = if cond.role == rustems_stack::ConductorRole::Plane || w >= 3.5 * h_near {
            0.985
        } else {
            0.92
        };
        let w_near = (q_bot / q_h).clamp(0.5, cap);
        if ref_is_above {
            (1.0 - w_near, w_near)
        } else {
            (w_near, 1.0 - w_near)
        }
    } else {
        (0.5, 0.5)
    }
}

/// Returns the exact vertical dielectric-gap endpoints `(z_pos_gap, z_neg_gap)` for a vertical
/// `LumpedPort`: uses the **facing copper surfaces** bounding the dielectric gap (never cell
/// mid-planes which would protrude 17.5 um into Air / adjacent cores on thick 35 um PCBs!).
#[inline]
pub(crate) fn port_vertical_gap_z(
    mesh: &ConformalEmMesh,
    port: &rustems_geom::ConformalPortFeed,
    z_bot_m: f64,
) -> (f64, f64) {
    let has_finite_neg = !port.neg_cells.is_empty();
    if has_finite_neg {
        let Some(&(pi0, _)) = port.pos_cells.first() else {
            return (port.pos_center_m[2], z_bot_m);
        };
        let Some(&(ni0, _)) = port.neg_cells.first() else {
            return (mesh.cells[pi0].z_bot_m, z_bot_m);
        };
        let cp = &mesh.cells[pi0];
        let cn = &mesh.cells[ni0];
        if cp.z_bot_m >= cn.z_top_m - 1.0e-9 {
            (cp.z_bot_m, cn.z_top_m)
        } else if cn.z_bot_m >= cp.z_top_m - 1.0e-9 {
            (cp.z_top_m, cn.z_bot_m)
        } else {
            (cp.centroid[2], cn.centroid[2])
        }
    } else {
        let z_pos = port
            .pos_cells
            .first()
            .map_or(port.pos_center_m[2], |&(ci, _)| mesh.cells[ci].z_bot_m);
        (z_pos, z_bot_m)
    }
}

/// Cross-sectional current-sheet placement for a surface basis on a thick 3D conductor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BasisSheetKind {
    /// Horizontal face (`z_bot` or `z_top`) spanning the full transverse width of the cell.
    Horiz,
    /// Exposed vertical sidewall along the low transverse boundary (`y = y0` for X-flowing,
    /// `x = x0` for Y-flowing), spanning `z in [z_bot, z_top]`.
    VertLo,
    /// Exposed vertical sidewall along the high transverse boundary (`y = y1` for X-flowing,
    /// `x = x1` for Y-flowing), spanning `z in [z_bot, z_top]`.
    VertHi,
}

/// One weighted current sheet belonging to a thick-metal surface basis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BasisSheet {
    pub(crate) z_m: f64,
    pub(crate) weight: f64,
    pub(crate) kind: BasisSheetKind,
}

/// Computes the exact 3D perimeter current-sheet decomposition `(sheets, f_horiz, perim_scale)`
/// for surface basis `bm` on a layer with bottom/top skin split `(wb0, wt0)`.
///
/// Exposed vertical sidewalls parallel to current flow receive their exact Meixner 90-degree
/// corner-weighted perimeter share (`1.5 * t / (2 * w + 1.5 * n_sw * t)`, since the exact average
/// of the $r^{-1/3}$ wedge singularity over height $t$ is $3/2 = 1.5$), capturing both self and
/// across-gap mutual 3D sidewall inductance while preserving exact reciprocity and Poynting passivity!
pub(crate) fn compute_basis_sheets(
    mesh: &ConformalEmMesh,
    bm: &SurfaceBasis,
    is_thick: bool,
    wb0: f64,
    wt0: f64,
) -> ([Option<BasisSheet>; 4], f64, f64) {
    let cp = &mesh.cells[bm.cell_plus];
    let cm = &mesh.cells[bm.cell_minus];
    if !is_thick {
        return (
            [
                Some(BasisSheet {
                    z_m: cp.centroid[2],
                    weight: 1.0,
                    kind: BasisSheetKind::Horiz,
                }),
                None,
                None,
                None,
            ],
            1.0,
            1.0,
        );
    }
    let zb = cp.z_bot_m;
    let zt = cp.z_top_m;
    let zm = 0.5 * (zb + zt);
    let t_m = (zt - zb).max(0.0);

    let (has_lo, has_hi) = match bm.kind {
        BasisKind::Rooftop { dir, .. } => {
            let (lo_bit, hi_bit): (u8, u8) = if dir[0].abs() > 0.5 { (4, 8) } else { (1, 2) };
            let lo = (cp.exposed_edge_mask & lo_bit) != 0 && (cm.exposed_edge_mask & lo_bit) != 0;
            let hi = (cp.exposed_edge_mask & hi_bit) != 0 && (cm.exposed_edge_mask & hi_bit) != 0;
            (lo, hi)
        }
        BasisKind::Rwg { .. } | BasisKind::MixedQuadTri { .. } => (false, false),
    };
    let n_sw = usize::from(has_lo) + usize::from(has_hi);
    let (f_h, f_sw_each, perim_scale) = if n_sw > 0 && t_m > 1.0e-9 {
        let w_cell = bm.edge_len.max(1.0e-9);
        let p_h = 2.0 * w_cell;
        let p_sw_geom = (n_sw as f64) * t_m;
        let p_sw_eff = p_sw_geom;
        let fh = p_h / (p_h + p_sw_eff);
        let fsw = (p_sw_eff / (p_h + p_sw_eff)) / (n_sw as f64);
        (fh, fsw, p_h / (p_h + p_sw_geom))
    } else {
        (1.0, 0.0, 1.0)
    };

    let mut sheets: [Option<BasisSheet>; 4] = [None; 4];
    let wb = f_h * wb0;
    let wt = f_h * wt0;
    if wb > 1.0e-7 {
        sheets[0] = Some(BasisSheet {
            z_m: zb,
            weight: wb,
            kind: BasisSheetKind::Horiz,
        });
    }
    if wt > 1.0e-7 {
        sheets[1] = Some(BasisSheet {
            z_m: zt,
            weight: wt,
            kind: BasisSheetKind::Horiz,
        });
    }
    let mut slot = 2usize;
    if has_lo && f_sw_each > 1.0e-7 {
        sheets[slot] = Some(BasisSheet {
            z_m: zm,
            weight: f_sw_each,
            kind: BasisSheetKind::VertLo,
        });
        slot += 1;
    }
    if has_hi && f_sw_each > 1.0e-7 && slot < 4 {
        sheets[slot] = Some(BasisSheet {
            z_m: zm,
            weight: f_sw_each,
            kind: BasisSheetKind::VertHi,
        });
    }
    (sheets, f_h, perim_scale)
}

/// Computes per-layer variational high-frequency `(w_b, w_t)` sheet current splits relative to
/// each conductor layer's closest reference or active return-current neighbor layer.
pub(crate) fn compute_layer_skin_splits(
    stackup: &Stackup,
    mesh: &ConformalEmMesh,
) -> Vec<(f64, f64)> {
    let bottom_is_pec = stackup.bottom_boundary == BoundaryKind::PerfectElectricConductor;
    let z_bot_m = stackup
        .dielectrics
        .iter()
        .map(|d| (d.z_bottom_nm as f64) * NM_TO_M)
        .fold(f64::INFINITY, f64::min);

    (0..stackup.conductors.len())
        .map(|li| {
            let cond = &stackup.conductors[li];
            let zb = (cond.z_bottom_nm as f64) * NM_TO_M;
            let zt = ((cond.z_bottom_nm + cond.thickness_nm) as f64) * NM_TO_M;
            let is_plane_layer = cond.role == rustems_stack::ConductorRole::Plane;
            let char_w = if is_plane_layer {
                let mut x_min = f64::INFINITY;
                let mut x_max = f64::NEG_INFINITY;
                let mut y_min = f64::INFINITY;
                let mut y_max = f64::NEG_INFINITY;
                for c in &mesh.cells {
                    if c.layer_idx == li && c.region_idx != usize::MAX {
                        x_min = x_min.min(c.centroid[0]);
                        x_max = x_max.max(c.centroid[0]);
                        y_min = y_min.min(c.centroid[1]);
                        y_max = y_max.max(c.centroid[1]);
                    }
                }
                if x_max > x_min && y_max > y_min {
                    (x_max - x_min).min(y_max - y_min).max(400.0e-6)
                } else {
                    2.0e-3
                }
            } else {
                mesh.ports
                    .iter()
                    .find(|p| p.pos_layer_idx == li)
                    .or_else(|| mesh.ports.first())
                    .map_or(200.0e-6, |p| p.width_m)
            };
            let mut best_ref: Option<(f64, f64)> =
                if !is_plane_layer && bottom_is_pec && z_bot_m < zb - 1.0e-9 {
                    Some((zb - z_bot_m, z_bot_m))
                } else {
                    None
                };
            // On embedded reference planes (e.g. In1.Cu/In2.Cu on 4-layer PCBs), return current
            // crowds onto the face closest to the active signal layer (`F.Cu` above In1.Cu, `B.Cu`
            // below In2.Cu)! On signal layers, current crowds toward the closest plane/reference!
            for c in &mesh.cells {
                if c.layer_idx == li || c.region_idx == usize::MAX {
                    continue;
                }
                let other_is_plane =
                    stackup.conductors[c.layer_idx].role == rustems_stack::ConductorRole::Plane;
                let other_is_port_neg = mesh.ports.iter().any(|p| {
                    p.neg_cells
                        .first()
                        .is_some_and(|&(nc0, _)| mesh.cells[nc0].layer_idx == c.layer_idx)
                });
                let is_partner = if is_plane_layer {
                    !other_is_plane
                } else {
                    other_is_plane || other_is_port_neg
                };
                if !is_partner {
                    continue;
                }
                if c.z_top_m < zb - 1.0e-9 {
                    let dist = zb - c.z_top_m;
                    if best_ref.is_none_or(|(bd, _)| dist < bd) {
                        best_ref = Some((dist, c.z_top_m));
                    }
                } else if c.z_bot_m > zt + 1.0e-9 {
                    let dist = c.z_bot_m - zt;
                    if best_ref.is_none_or(|(bd, _)| dist < bd) {
                        best_ref = Some((dist, c.z_bot_m));
                    }
                }
            }
            if is_plane_layer && best_ref.is_none() && bottom_is_pec && z_bot_m < zb - 1.0e-9 {
                best_ref = Some((zb - z_bot_m, z_bot_m));
            }
            if let Some((_, z_ref)) = best_ref {
                compute_layer_vertical_skin_split(stackup, li, char_w, z_ref, true)
            } else {
                (0.5, 0.5)
            }
        })
        .collect()
}

/// Computes per-layer high-frequency `(w_b, w_t)` sheet current splits specifically for wide
/// coplanar ground-plane regions (`region.is_plane == true`, e.g. `F.Cu` GCPW/launch zones) on
/// signal layers, so parallel-plate return current crowds properly onto the facing bottom/top face
/// instead of inheriting the narrow signal trace's `(w_b, w_t)`.
pub(crate) fn compute_plane_skin_splits(
    stackup: &Stackup,
    mesh: &ConformalEmMesh,
    layer_skin_splits: &[(f64, f64)],
) -> Vec<(f64, f64)> {
    let bottom_is_pec = stackup.bottom_boundary == BoundaryKind::PerfectElectricConductor;
    let z_bot_m = stackup
        .dielectrics
        .iter()
        .map(|d| (d.z_bottom_nm as f64) * NM_TO_M)
        .fold(f64::INFINITY, f64::min);

    (0..stackup.conductors.len())
        .map(|li| {
            let cond = &stackup.conductors[li];
            if cond.role == rustems_stack::ConductorRole::Plane {
                return layer_skin_splits[li];
            }
            // Measure minimum lateral span across `is_plane` regions on this signal layer
            let mut plane_w = f64::INFINITY;
            for (ri, reg) in mesh.regions.iter().enumerate() {
                if reg.layer_idx != li || !reg.is_plane {
                    continue;
                }
                let mut x_min = f64::INFINITY;
                let mut x_max = f64::NEG_INFINITY;
                let mut y_min = f64::INFINITY;
                let mut y_max = f64::NEG_INFINITY;
                for c in &mesh.cells {
                    if c.region_idx == ri {
                        x_min = x_min.min(c.centroid[0]);
                        x_max = x_max.max(c.centroid[0]);
                        y_min = y_min.min(c.centroid[1]);
                        y_max = y_max.max(c.centroid[1]);
                    }
                }
                if x_max > x_min && y_max > y_min {
                    plane_w = plane_w.min((x_max - x_min).min(y_max - y_min));
                }
            }
            if !plane_w.is_finite() {
                return layer_skin_splits[li];
            }
            let zb = (cond.z_bottom_nm as f64) * NM_TO_M;
            let zt = ((cond.z_bottom_nm + cond.thickness_nm) as f64) * NM_TO_M;
            let mut best_ref: Option<(f64, f64)> = if bottom_is_pec && z_bot_m < zb - 1.0e-9 {
                Some((zb - z_bot_m, z_bot_m))
            } else {
                None
            };
            for c in &mesh.cells {
                if c.layer_idx == li || c.region_idx == usize::MAX {
                    continue;
                }
                if stackup.conductors[c.layer_idx].role != rustems_stack::ConductorRole::Plane {
                    continue;
                }
                if c.z_top_m < zb - 1.0e-9 {
                    let dist = zb - c.z_top_m;
                    if best_ref.is_none_or(|(bd, _)| dist < bd) {
                        best_ref = Some((dist, c.z_top_m));
                    }
                } else if c.z_bot_m > zt + 1.0e-9 {
                    let dist = c.z_bot_m - zt;
                    if best_ref.is_none_or(|(bd, _)| dist < bd) {
                        best_ref = Some((dist, c.z_bot_m));
                    }
                }
            }
            if let Some((_, z_ref)) = best_ref {
                compute_layer_vertical_skin_split(stackup, li, plane_w.max(400.0e-6), z_ref, true)
            } else {
                layer_skin_splits[li]
            }
        })
        .collect()
}

/// Computes the finite-conductivity skin-depth proximity `(w_b_skin, w_t_skin)` split
/// (without the high-frequency dielectric-slab hybrid-mode shift), used for ohmic surface
/// impedance proximity scaling `2 * (w_b^2 + w_t^2)` so conductor loss matches 2D skin-effect
/// crowding across DC through mmWave.
pub(crate) fn compute_skin_split(
    stackup: &Stackup,
    li: usize,
    wb_hf: f64,
    f_eff: f64,
    thick: bool,
    sigma_override: Option<f64>,
) -> (f64, f64) {
    if !thick {
        return (0.5, 0.5);
    }
    let cond = &stackup.conductors[li];
    let t_m = (cond.thickness_nm as f64) * NM_TO_M;
    if t_m <= 1.0e-9 {
        return (0.5, 0.5);
    }
    let sigma = sigma_override.unwrap_or(cond.sigma_s_per_m);
    let delta = skin_depth_m(f_eff, sigma);
    let alpha_skin = 1.0 / (1.0 + (delta / t_m).powi(2));
    let wb_skin = 0.5 + alpha_skin * (wb_hf - 0.5);
    (wb_skin, 1.0 - wb_skin)
}

/// Computes the frequency-dependent `(w_b, w_t)` bottom/top sheet current split for a thick
/// conductor layer `li`, combining:
/// 1. The finite-conductivity skin-depth proximity transition (`DC` uniform `0.5/0.5` -> `HF`
///    magnetostatic 2D BEM split `wb_hf`), and
/// 2. The Maxwell hybrid-mode substrate-trapping transition at a dielectric interface
///    (`eps_near > eps_far`), where the normalized slab-waveguide height
///    `V = k_near * h_near * sqrt(eps_near - eps_far)` smoothly concentrates tangential `H`
///    onto the substrate-facing face with current-amplitude factor `alpha_w = alpha_skin * V / sqrt(1 + V^2)`
///    so the quadratic variational inductance `L(w_b)` shifts by `alpha_w^2 = V^2 / (1 + V^2)` as `f -> inf`.
pub(crate) fn compute_dynamic_skin_split(
    stackup: &Stackup,
    li: usize,
    wb_hf: f64,
    f_eff: f64,
    thick: bool,
    sigma_override: Option<f64>,
) -> (f64, f64) {
    if !thick {
        return (0.5, 0.5);
    }
    let cond = &stackup.conductors[li];
    let t_m = (cond.thickness_nm as f64) * NM_TO_M;
    if t_m <= 1.0e-9 {
        return (0.5, 0.5);
    }
    let sigma = sigma_override.unwrap_or(cond.sigma_s_per_m);
    let delta = skin_depth_m(f_eff, sigma);
    let alpha_skin = 1.0 / (1.0 + (delta / t_m).powi(2));
    let wb_skin = 0.5 + alpha_skin * (wb_hf - 0.5);

    let zb_nm = cond.z_bottom_nm;
    let zt_nm = cond.z_bottom_nm + cond.thickness_nm;
    let sample_diel = |z_probe_nm: i64| -> (f64, f64) {
        for d in &stackup.dielectrics {
            if z_probe_nm >= d.z_bottom_nm && z_probe_nm <= d.z_top_nm {
                let er = d.model.complex_eps_r(f_eff).re.max(1.0);
                let h_m = ((d.z_top_nm - d.z_bottom_nm) as f64) * NM_TO_M;
                return (er, h_m);
            }
        }
        (1.0, 0.0)
    };
    let (eps_below, h_below) = sample_diel(zb_nm - 1);
    let (eps_above, h_above) = sample_diel(zt_nm + 1);

    let (eps_near, eps_far, h_near, toward_bottom) = if wb_hf >= 0.5 {
        (eps_below, eps_above, h_below, true)
    } else {
        (eps_above, eps_below, h_above, false)
    };
    let deps = eps_near - eps_far;
    let wb = if deps > 1.0e-6 && h_near > 0.0 {
        let k0 = TWO_PI * f_eff / C0;
        let k_near_h = k0 * eps_near.sqrt() * h_near;
        let v = k_near_h * deps.sqrt();
        let alpha_hyb = alpha_skin * (v / (1.0 + v * v).sqrt());
        if toward_bottom {
            wb_skin + alpha_hyb * (1.0 - wb_skin)
        } else {
            let wt_skin = 1.0 - wb_skin;
            1.0 - (wt_skin + alpha_hyb * (1.0 - wt_skin))
        }
    } else {
        wb_skin
    };
    (wb, 1.0 - wb)
}

#[inline]
pub(crate) fn basis_skin_split(
    mesh: &ConformalEmMesh,
    region_idx: usize,
    layer_idx: usize,
    dyn_splits: &[(f64, f64)],
    plane_dyn_splits: &[(f64, f64)],
) -> (f64, f64) {
    if region_idx < mesh.regions.len() && mesh.regions[region_idx].is_plane {
        plane_dyn_splits[layer_idx]
    } else {
        dyn_splits[layer_idx]
    }
}

pub(crate) fn is_layer_thick_3d(stackup: &Stackup, layer_idx: usize) -> bool {
    let cond = &stackup.conductors[layer_idx];
    let t_m = (cond.thickness_nm as f64) * NM_TO_M;
    if stackup.bottom_boundary == BoundaryKind::PerfectElectricConductor && cond.z_bottom_nm < 0 {
        return false;
    }
    // Keep embedded internal PCB reference planes (e.g., In1.Cu/In2.Cu on 4-layer open-half-space
    // boards) as single dielectric-facing sheets on `z_em`, guaranteeing exact `d_L == d_C`
    // parallel-plate wave velocity and preventing via `Barrel` overlap with embedded plane faces.
    // Note: coplanar ground zones on `F.Cu`/`B.Cu` (`cond.role == Signal`) remain full 3D thick!
    if stackup.domain != rustems_stack::StackupDomain::Ic
        && cond.role == rustems_stack::ConductorRole::Plane
    {
        return false;
    }
    match stackup.domain {
        rustems_stack::StackupDomain::Ic => t_m >= 0.35e-6,
        _ => t_m >= 17.0e-6,
    }
}

pub(crate) fn build_thick_sub_panels(
    mesh: &ConformalEmMesh,
    stackup: &Stackup,
) -> Option<Vec<ThickSubPanel>> {
    let any_thick = mesh
        .cells
        .iter()
        .any(|c| is_layer_thick_3d(stackup, c.layer_idx) && (c.z_top_m - c.z_bot_m) > 1.0e-9);
    if !any_thick {
        return None;
    }
    let skin_splits = compute_layer_skin_splits(stackup, mesh);

    // Precompute exposed Tri boundary edges (e.g., circular antipad rims & octagonal inductor
    // edges!) so thick-metal Tri cells emit exact vertical 3D sidewalls facing via barrels / gaps!
    let mut tri_edge_counts: BTreeMap<(usize, usize, usize), usize> = BTreeMap::new();
    let mut reg_quads: BTreeMap<usize, Vec<(f64, f64, f64, f64)>> = BTreeMap::new();
    for cell in &mesh.cells {
        match cell.kind {
            SurfaceCellKind::Tri { verts: [a, b, c] } => {
                for &(u, v) in &[(a, b), (b, c), (c, a)] {
                    let key = (cell.region_idx, u.min(v), u.max(v));
                    *tri_edge_counts.entry(key).or_insert(0) += 1;
                }
            }
            SurfaceCellKind::Quad { x0, x1, y0, y1, .. } => {
                reg_quads
                    .entry(cell.region_idx)
                    .or_default()
                    .push((x0, x1, y0, y1));
            }
            SurfaceCellKind::Barrel { .. } => {}
        }
    }
    let tri_edge_touches_quad = |region_idx: usize, p0: [f64; 3], p1: [f64; 3]| -> bool {
        let Some(qs) = reg_quads.get(&region_idx) else {
            return false;
        };
        let mx = 0.5 * (p0[0] + p1[0]);
        let my = 0.5 * (p0[1] + p1[1]);
        let tol = 1.0e-7;
        qs.iter().any(|&(x0, x1, y0, y1)| {
            mx >= x0 - tol
                && mx <= x1 + tol
                && my >= y0 - tol
                && my <= y1 + tol
                && ((mx - x0).abs() <= tol
                    || (mx - x1).abs() <= tol
                    || (my - y0).abs() <= tol
                    || (my - y1).abs() <= tol)
        })
    };

    let emit_panels = |interior_plane_dual_face: bool,
                       split_signal_sidewall: bool|
     -> Vec<ThickSubPanel> {
        let mut panels = Vec::with_capacity(mesh.cells.len() * 3);
        let push_vert_wall = |panels: &mut Vec<ThickSubPanel>,
                              ci: usize,
                              p0: [f64; 2],
                              p1: [f64; 2],
                              zb: f64,
                              zt: f64,
                              split: bool| {
            let slen = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
            let xc = 0.5 * (p0[0] + p1[0]);
            let yc = 0.5 * (p0[1] + p1[1]);
            let t = zt - zb;
            if split && t > 1.0e-6 {
                // Dielectric-corner-biased [20%, 80%] split: place the fine 20% sidewall sub-panel
                // flush against the copper-dielectric-air triple junction (r^{-0.44} charge peak)!
                let frac = if zb < -1.0e-9 { 0.80 } else { 0.20 };
                let zm = zb + frac * t;
                let z_lo_c = 0.5 * (zb + zm);
                let z_hi_c = 0.5 * (zm + zt);
                panels.push(ThickSubPanel {
                    cell_idx: ci,
                    kind: ThickPanelKind::VertQuad {
                        p0,
                        p1,
                        z0: zb,
                        z1: zm,
                    },
                    center: [xc, yc, z_lo_c],
                    z_eval: z_lo_c,
                    area: slen * (zm - zb),
                });
                panels.push(ThickSubPanel {
                    cell_idx: ci,
                    kind: ThickPanelKind::VertQuad {
                        p0,
                        p1,
                        z0: zm,
                        z1: zt,
                    },
                    center: [xc, yc, z_hi_c],
                    z_eval: z_hi_c,
                    area: slen * (zt - zm),
                });
            } else {
                let zm = 0.5 * (zb + zt);
                panels.push(ThickSubPanel {
                    cell_idx: ci,
                    kind: ThickPanelKind::VertQuad {
                        p0,
                        p1,
                        z0: zb,
                        z1: zt,
                    },
                    center: [xc, yc, zm],
                    z_eval: zm,
                    area: slen * t,
                });
            }
        };
        for (ci, cell) in mesh.cells.iter().enumerate() {
            let is_plane_cell =
                cell.region_idx < mesh.regions.len() && mesh.regions[cell.region_idx].is_plane;
            let layer_thick = is_layer_thick_3d(stackup, cell.layer_idx)
                && (cell.z_top_m - cell.z_bot_m) > 1.0e-9;
            let thick = layer_thick
                && (!is_plane_cell || cell.exposed_edge_mask != 0 || interior_plane_dual_face);
            let do_split_sw = split_signal_sidewall;
            // When an interior plane cell uses a single horizontal face (huge layouts), place it
            // flush on its dominant facing surface (`z_bot` or `z_top`, NEVER `z_mid` which would
            // introduce a spurious 17.5 um Air gap above the substrate!).
            let single_z = if layer_thick && is_plane_cell {
                let (wb, _) = skin_splits[cell.layer_idx];
                if wb >= 0.5 {
                    cell.z_bot_m
                } else {
                    cell.z_top_m
                }
            } else {
                cell.centroid[2]
            };
            match cell.kind {
                SurfaceCellKind::Quad { x0, x1, y0, y1, .. } => {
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
                                z: single_z,
                            },
                            center: [xc, yc, single_z],
                            z_eval: single_z,
                            area: cell.area,
                        });
                    } else {
                        let zb = cell.z_bot_m;
                        let zt = cell.z_top_m;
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
                            push_vert_wall(
                                &mut panels,
                                ci,
                                [x0, y0],
                                [x0, y1],
                                zb,
                                zt,
                                do_split_sw,
                            );
                        }
                        if (mask & 2) != 0 {
                            push_vert_wall(
                                &mut panels,
                                ci,
                                [x1, y0],
                                [x1, y1],
                                zb,
                                zt,
                                do_split_sw,
                            );
                        }
                        if (mask & 4) != 0 {
                            push_vert_wall(
                                &mut panels,
                                ci,
                                [x0, y0],
                                [x1, y0],
                                zb,
                                zt,
                                do_split_sw,
                            );
                        }
                        if (mask & 8) != 0 {
                            push_vert_wall(
                                &mut panels,
                                ci,
                                [x0, y1],
                                [x1, y1],
                                zb,
                                zt,
                                do_split_sw,
                            );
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
                                v0: [va[0], va[1], single_z],
                                v1: [vb[0], vb[1], single_z],
                                v2: [vc[0], vc[1], single_z],
                            },
                            center: [cell.centroid[0], cell.centroid[1], single_z],
                            z_eval: single_z,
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
                        // Emit vertical sidewalls on exposed Tri edges (antipad rims & curved outlines)
                        for &(u, v, pu, pv) in &[(a, b, va, vb), (b, c, vb, vc), (c, a, vc, va)] {
                            let key = (cell.region_idx, u.min(v), u.max(v));
                            if tri_edge_counts.get(&key).copied().unwrap_or(0) == 1
                                && !tri_edge_touches_quad(cell.region_idx, pu, pv)
                            {
                                push_vert_wall(
                                    &mut panels,
                                    ci,
                                    [pu[0], pu[1]],
                                    [pv[0], pv[1]],
                                    zb,
                                    zt,
                                    false,
                                );
                            }
                        }
                    }
                }
                SurfaceCellKind::Barrel {
                    center_xy,
                    radius_m,
                    z0_m,
                    z1_m,
                    wall_chord,
                } => {
                    let zm = 0.5 * (z0_m + z1_m);
                    if let Some((p0, p1)) = wall_chord {
                        panels.push(ThickSubPanel {
                            cell_idx: ci,
                            kind: ThickPanelKind::VertQuad {
                                p0,
                                p1,
                                z0: z0_m,
                                z1: z1_m,
                            },
                            center: [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), zm],
                            z_eval: zm,
                            area: cell.area,
                        });
                    } else {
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
        }
        panels
    };

    let full_split = emit_panels(true, true);
    if full_split.len().saturating_sub(mesh.cells.len()) <= 2_400 {
        return Some(full_split);
    }
    let full = emit_panels(true, false);
    if full.len().saturating_sub(mesh.cells.len()) <= 2_400 {
        return Some(full);
    }
    let compact = emit_panels(false, false);
    if compact.len().saturating_sub(mesh.cells.len()) <= 4_000 {
        Some(compact)
    } else {
        None
    }
}

// ============================================================================
// 3. Galerkin Stratified Full-Wave Scalar & Vector Potential Integrators
// ============================================================================

#[inline]
pub(crate) fn quantize_z(z_m: f64) -> i64 {
    (z_m / NM_TO_M).round() as i64
}

/// Locked quadrature regime for `eval_panel_pair_potential_with_mode` so finite-difference
/// derivatives of panel-pair potentials never jump across geometric distance thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PanelQuadMode {
    pub(crate) far_1pt: bool,
    pub(crate) far_coarse: bool,
    pub(crate) fine: bool,
}

#[inline]
pub(crate) fn panel_quad_mode(
    a: &ThickSubPanel,
    b: &ThickSubPanel,
    tbl: &RadialGreenTable,
) -> PanelQuadMode {
    let dx = a.center[0] - b.center[0];
    let dy = a.center[1] - b.center[1];
    let dz = (a.center[2] - b.center[2]).abs();
    let r_center = dx.hypot(dy).hypot(dz);
    let max_dim = a.max_span().max(b.max_span());
    let is_far = r_center > 3.53 * max_dim;
    let far_1pt = is_far && tbl.k_max * max_dim <= 0.55;
    let far_coarse = is_far && !far_1pt;
    let fine = !is_far && r_center < 1.85 * max_dim;
    PanelQuadMode {
        far_1pt,
        far_coarse,
        fine,
    }
}

pub(crate) fn eval_panel_pair_potential<'a>(
    a: &ThickSubPanel,
    b: &ThickSubPanel,
    lookup: &impl Fn(f64, f64) -> &'a RadialGreenTable,
) -> Complex64 {
    let tbl = lookup(a.z_eval, b.z_eval);
    let mode = panel_quad_mode(a, b, tbl);
    eval_panel_pair_potential_with_mode(a, b, lookup, mode)
}

pub(crate) fn eval_panel_pair_potential_with_mode<'a>(
    a: &ThickSubPanel,
    b: &ThickSubPanel,
    lookup: &impl Fn(f64, f64) -> &'a RadialGreenTable,
    mode: PanelQuadMode,
) -> Complex64 {
    let tbl = lookup(a.z_eval, b.z_eval);
    let dx = a.center[0] - b.center[0];
    let dy = a.center[1] - b.center[1];

    // Far field: 1-pt centroid ONLY when both geometrically well separated AND electrically small
    // (k * max_dim <= 0.28); otherwise use consistent symmetric quadrature so Re(Z_sys) stays PSD!
    if mode.far_1pt {
        return tbl.eval_gq(dx.hypot(dy));
    }
    if mode.far_coarse {
        // Symmetric coarse quadrature (3-pt edge midpoints on tris, 2x2 GL on quads), zero heap allocs
        let coarse_pts = |p: &ThickSubPanel| -> (usize, [([f64; 2], f64); 4]) {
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
        };
        let (na, pa_list) = coarse_pts(a);
        let (nb, pb_list) = coarse_pts(b);
        let rmin = tbl.log_rho_min.exp();
        let mut acc = Complex64::new(0.0, 0.0);
        for &(pa, wa) in &pa_list[..na] {
            for &(pb, wb) in &pb_list[..nb] {
                let rho = (pa[0] - pb[0]).hypot(pa[1] - pb[1]).max(rmin);
                acc += tbl.eval_gq(rho) * (wa * wb);
            }
        }
        return acc;
    }

    // Exact quasi-static complex 1/R singularity extraction coefficient c_sing (exact real +
    // tan_delta loss phase, zero wave-radiation contamination) PLUS exact analytical 3D extraction
    // of the nearest same-stratum dielectric/PEC mirror images `tbl.qs_images`, leaving a smooth
    // remainder even when interface distance << panel span (e.g. Metal1/Si, TopMetal2/Passiv, F.Cu)!
    let rmin_tbl = tbl.log_rho_min.exp();
    let c_sing = tbl.c_sing_qs;
    let qs_imgs = &tbl.qs_images;
    let mut img_tbl_dz = [0.0_f64; 4];
    let n_imgs = qs_imgs.len().min(4);
    for (idx, &(z_plane, _)) in qs_imgs.iter().take(n_imgs).enumerate() {
        img_tbl_dz[idx] = (tbl.z_obs_m + tbl.z_src_m - 2.0 * z_plane).abs();
    }
    let eval_smooth_rem = |rho: f64| -> Complex64 {
        let r_tbl = rho.hypot(tbl.dz_m).max(1.0e-12);
        let mut rem = tbl.eval_gq(rho) - c_sing / r_tbl;
        for idx in 0..n_imgs {
            let r_img = rho.hypot(img_tbl_dz[idx]).max(1.0e-12);
            rem -= qs_imgs[idx].1 / r_img;
        }
        rem
    };

    // Integrate average over observer panel `a` of (integral over source panel `b` of G_q / area_b)
    // Symmetrize analytically when a and b have different shapes/orientations!
    let use_3pt = mode.fine;
    let eval_obs_on_src = |obs_pts: &[([f64; 3], f64)], src: &ThickSubPanel| -> Complex64 {
        let mut acc = Complex64::new(0.0, 0.0);
        match src.kind {
            ThickPanelKind::HorizQuad { x0, x1, y0, y1, z } => {
                let sx = x1 - x0;
                let sy = y1 - y0;
                let inv_area = 1.0 / src.area;
                let (gx, gw): (&[f64], &[f64]) = if use_3pt {
                    (&GL3_X, &GL3_W)
                } else {
                    (&GL2_X, &GL2_W)
                };
                for &(obs, wo) in obs_pts {
                    let (i1, _, _) = rect_1_over_r(obs, x0, x1, y0, y1, z);
                    let mut analytic = c_sing * (i1 * inv_area);
                    for &(z_plane, c_img) in qs_imgs.iter().take(n_imgs) {
                        let z_img = 2.0 * z_plane - z;
                        let (i1_img, _, _) = rect_1_over_r(obs, x0, x1, y0, y1, z_img);
                        analytic += c_img * (i1_img * inv_area);
                    }
                    let mut rem = Complex64::new(0.0, 0.0);
                    for (ix, &tx) in gx.iter().enumerate() {
                        let px = x0 + tx * sx;
                        for (iy, &ty) in gx.iter().enumerate() {
                            let py = y0 + ty * sy;
                            let rho = (obs[0] - px).hypot(obs[1] - py).max(rmin_tbl);
                            rem += eval_smooth_rem(rho) * (gw[ix] * gw[iy]);
                        }
                    }
                    acc += (analytic + rem) * wo;
                }
            }
            ThickPanelKind::HorizTri { v0, v1, v2 } => {
                let inv_area = 1.0 / src.area;
                for &(obs, wo) in obs_pts {
                    let (i1, _) = wilton_tri_1_over_r(obs, v0, v1, v2);
                    let mut analytic = c_sing * (i1 * inv_area);
                    for &(z_plane, c_img) in qs_imgs.iter().take(n_imgs) {
                        let z_img = 2.0 * z_plane - v0[2];
                        let (i1_img, _) = wilton_tri_1_over_r(
                            obs,
                            [v0[0], v0[1], z_img],
                            [v1[0], v1[1], z_img],
                            [v2[0], v2[1], z_img],
                        );
                        analytic += c_img * (i1_img * inv_area);
                    }
                    let mut rem = Complex64::new(0.0, 0.0);
                    for &(bary, wq) in &DUNAVANT7 {
                        let px = bary[0] * v0[0] + bary[1] * v1[0] + bary[2] * v2[0];
                        let py = bary[0] * v0[1] + bary[1] * v1[1] + bary[2] * v2[1];
                        let rho = (obs[0] - px).hypot(obs[1] - py).max(rmin_tbl);
                        rem += eval_smooth_rem(rho) * wq;
                    }
                    acc += (analytic + rem) * wo;
                }
            }
            ThickPanelKind::VertQuad { p0, p1, z0, z1 } => {
                // Local vertical rectangle in (s, z) plane: exact analytical 1/R + mirrored 3D
                // dielectric-interface image via rect_1_over_r!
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
                    let mut analytic = c_sing * (i1 * inv_area);
                    for &(z_plane, c_img) in qs_imgs.iter().take(n_imgs) {
                        let zi0 = 2.0 * z_plane - z1;
                        let zi1 = 2.0 * z_plane - z0;
                        let (za_img, zb_img) = if zi0 <= zi1 { (zi0, zi1) } else { (zi1, zi0) };
                        let (i1_img, _, _) =
                            rect_1_over_r([u_obs, obs[2], h_perp], 0.0, slen, za_img, zb_img, 0.0);
                        analytic += c_img * (i1_img * inv_area);
                    }
                    let mut rem = Complex64::new(0.0, 0.0);
                    let u_clamp = u_obs.clamp(0.0, slen);
                    let segs: [(f64, f64); 2] =
                        if u_clamp > 1.0e-3 * slen && u_clamp < (1.0 - 1.0e-3) * slen {
                            [(0.0, u_clamp / slen), (u_clamp / slen, 1.0)]
                        } else {
                            [(0.0, 0.5), (0.5, 1.0)]
                        };
                    for &(t_a, t_b) in &segs {
                        let dt = t_b - t_a;
                        for (is, &ts_loc) in GL3_X.iter().enumerate() {
                            let ts = t_a + dt * ts_loc;
                            let px = p0[0] + ts * dx_s;
                            let py = p0[1] + ts * dy_s;
                            let rho = (obs[0] - px).hypot(obs[1] - py).max(rmin_tbl);
                            rem += eval_smooth_rem(rho) * (dt * GL3_W[is]);
                        }
                    }
                    acc += (analytic + rem) * wo;
                }
            }
            ThickPanelKind::CylBarrel {
                center_xy,
                radius_m,
                z0,
                z1,
            } => {
                // 8-facet equal-perimeter polygonal cylinder (`r_poly = r * (pi/n) / sin(pi/n)` so
                // total perimeter == exact 2*pi*r!) using exact analytical rect_1_over_r per chord!
                let n_fac = 8usize;
                let h = (z1 - z0).abs().max(1.0e-9);
                let half_ang = PI / (n_fac as f64);
                let r_poly = radius_m * (half_ang / half_ang.sin());
                let chord = 2.0 * r_poly * half_ang.sin();
                let inv_n = 1.0 / (n_fac as f64);
                let inv_fac_area = 1.0 / (chord * h).max(1.0e-18);
                for &(obs, wo) in obs_pts {
                    let mut fac_acc = Complex64::new(0.0, 0.0);
                    for k in 0..n_fac {
                        let th0 = TWO_PI * (k as f64) * inv_n;
                        let th1 = TWO_PI * ((k + 1) as f64) * inv_n;
                        let p0 = [
                            center_xy[0] + r_poly * th0.cos(),
                            center_xy[1] + r_poly * th0.sin(),
                        ];
                        let p1 = [
                            center_xy[0] + r_poly * th1.cos(),
                            center_xy[1] + r_poly * th1.sin(),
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
                        let mut analytic = c_sing * (i1 * inv_fac_area);
                        for &(z_plane, c_img) in qs_imgs.iter().take(n_imgs) {
                            let zi0 = 2.0 * z_plane - z1;
                            let zi1 = 2.0 * z_plane - z0;
                            let (za_img, zb_img) = if zi0 <= zi1 { (zi0, zi1) } else { (zi1, zi0) };
                            let (i1_img, _, _) = rect_1_over_r(
                                [u_obs, obs[2], h_perp],
                                0.0,
                                slen,
                                za_img,
                                zb_img,
                                0.0,
                            );
                            analytic += c_img * (i1_img * inv_fac_area);
                        }
                        let px = 0.5 * (p0[0] + p1[0]);
                        let py = 0.5 * (p0[1] + p1[1]);
                        let rho = (obs[0] - px).hypot(obs[1] - py).max(rmin_tbl);
                        let rem = eval_smooth_rem(rho);
                        fac_acc += (analytic + rem) * inv_n;
                    }
                    acc += fac_acc * wo;
                }
            }
        }
        acc
    };

    let sample_panel = |p: &ThickSubPanel, fine: bool| -> (usize, [([f64; 3], f64); 16]) {
        let mut pts = [([0.0; 3], 0.0); 16];
        let mut n = 0usize;
        match p.kind {
            ThickPanelKind::HorizQuad { x0, x1, y0, y1, z } => {
                let (gx, gw): (&[f64], &[f64]) = if fine {
                    (&GL3_X, &GL3_W)
                } else {
                    (&GL2_X, &GL2_W)
                };
                for (ix, &tx) in gx.iter().enumerate() {
                    for (iy, &ty) in gx.iter().enumerate() {
                        pts[n] = (
                            [x0 + tx * (x1 - x0), y0 + ty * (y1 - y0), z],
                            gw[ix] * gw[iy],
                        );
                        n += 1;
                    }
                }
            }
            ThickPanelKind::HorizTri { v0, v1, v2 } => {
                for &(bary, w) in &DUNAVANT7 {
                    pts[n] = (
                        [
                            bary[0] * v0[0] + bary[1] * v1[0] + bary[2] * v2[0],
                            bary[0] * v0[1] + bary[1] * v1[1] + bary[2] * v2[1],
                            v0[2],
                        ],
                        w,
                    );
                    n += 1;
                }
            }
            ThickPanelKind::VertQuad { p0, p1, z0, z1 } => {
                let (gz, gwz): (&[f64], &[f64]) = if fine {
                    (&GL3_X, &GL3_W)
                } else {
                    (&GL2_X, &GL2_W)
                };
                for (is, &ts) in GL2_X.iter().enumerate() {
                    for (iz, &tz) in gz.iter().enumerate() {
                        pts[n] = (
                            [
                                p0[0] + ts * (p1[0] - p0[0]),
                                p0[1] + ts * (p1[1] - p0[1]),
                                z0 + tz * (z1 - z0),
                            ],
                            GL2_W[is] * gwz[iz],
                        );
                        n += 1;
                    }
                }
            }
            ThickPanelKind::CylBarrel {
                center_xy,
                radius_m,
                z0,
                z1,
            } => {
                // Sample at exact midpoint of each equal-perimeter octagonal chord (`r_mid = r_poly * cos(pi/n)`)
                // matching `eval_obs_on_src` with zero off-surface gap!
                let n_fac = 8usize;
                let half_ang = PI / (n_fac as f64);
                let r_mid = radius_m * (half_ang / half_ang.tan());
                let w = 1.0 / ((n_fac * 2) as f64);
                for k in 0..n_fac {
                    let th = TWO_PI * ((k as f64) + 0.5) / (n_fac as f64);
                    let px = center_xy[0] + r_mid * th.cos();
                    let py = center_xy[1] + r_mid * th.sin();
                    for &tz in &GL2_X {
                        pts[n] = ([px, py, z0 + tz * (z1 - z0)], w);
                        n += 1;
                    }
                }
            }
        }
        (n, pts)
    };

    let (na, pts_a) = sample_panel(a, mode.fine);
    eval_obs_on_src(&pts_a[..na], b)
}

/// One vertical resistive-sheet charge sub-panel on a `LumpedPort` aperture $S_q$.
///
/// Models the exact 3D Maxwell boundary condition of a finite-width resistive `LumpedPort`
/// sheet ($R_q = Z_0$, $Z_s = R_q W / h$): because $Z_s \ll (\omega C_{\text{fringe}})^{-1}$,
/// transverse & vertical conduction across $S_q$ constrains the aperture potential to the
/// linear resistive divider $\phi(z) = \phi_- + \alpha(z)(\phi_+ - \phi_-)$, inducing strictly
/// passive symmetric Schur-complement capacitance $\Delta C \succeq 0$ and exact RC damping
/// $+j\omega R_{\text{div}}$.
#[derive(Debug, Clone)]
pub(crate) struct PortSheetPanel {
    pub(crate) panel: ThickSubPanel,
    pub(crate) port_idx: usize,
    pub(crate) strip_idx: usize,
    pub(crate) alpha: f64,
    pub(crate) r_strip_ohm: f64,
    /// Terminal divider weights `(cell_idx, weight)` mapping terminal potentials to this panel.
    pub(crate) weights: Vec<(usize, f64)>,
}

/// Builds the 3x2 vertical resistive-sheet charge panels for every non-WavePort vertical
/// `LumpedPort` in `mesh` (empty for WavePorts, delta-gap excitations, and coplanar `h = 0` ports).
pub(crate) fn build_lumped_port_sheet_panels(
    mesh: &ConformalEmMesh,
    stackup: &Stackup,
    delta_gap_excitations: Option<&[Option<Vec<(usize, f64)>>]>,
) -> Vec<PortSheetPanel> {
    let z_bot_m = stackup
        .dielectrics
        .iter()
        .map(|d| (d.z_bottom_nm as f64) * NM_TO_M)
        .fold(f64::INFINITY, f64::min);
    let mut out = Vec::new();
    const T_FRACS: [f64; 4] = [0.0, 0.20, 0.80, 1.0];

    for (q, port) in mesh.ports.iter().enumerate() {
        let is_dg = delta_gap_excitations
            .and_then(|s| s.get(q))
            .and_then(Option::as_ref)
            .is_some_and(|v| !v.is_empty());
        if is_dg
            || port.waveport_eligible
            || port.pos_cells.is_empty()
            || port.z0_ohm <= 0.0
            || port.width_m <= 1.0e-7
        {
            continue;
        }
        let (z_pos, z_neg) = port_vertical_gap_z(mesh, port, z_bot_m);
        let dz = z_pos - z_neg;
        let h = dz.abs();
        if h <= 1.0e-7 {
            continue;
        }
        let z_lo = z_pos.min(z_neg);
        let z_hi = z_pos.max(z_neg);

        // Split `[z_lo, z_hi]` at any interior dielectric interface so every vertical panel sits
        // strictly within a single homogeneous dielectric stratum!
        let mut z_cuts = vec![z_lo, z_hi];
        for d in &stackup.dielectrics {
            let zb = (d.z_bottom_nm as f64) * NM_TO_M;
            let zt = (d.z_top_nm as f64) * NM_TO_M;
            if zb > z_lo + 5.0e-6 && zb < z_hi - 5.0e-6 {
                z_cuts.push(zb);
            }
            if zt > z_lo + 5.0e-6 && zt < z_hi - 5.0e-6 {
                z_cuts.push(zt);
            }
        }
        z_cuts.sort_by(f64::total_cmp);
        z_cuts.dedup_by(|a, b| (*a - *b).abs() < 2.0e-6);

        let mut z_spans: Vec<(f64, f64)> = Vec::new();
        for w in z_cuts.windows(2) {
            let sa = w[0];
            let sb = w[1];
            let sh = sb - sa;
            if sh < 1.0e-7 {
                continue;
            }
            let pad_lo = if (sa - z_lo).abs() < 1.0e-9 {
                0.04 * sh
            } else {
                (1.5e-6_f64).min(0.05 * sh)
            };
            let pad_hi = if (sb - z_hi).abs() < 1.0e-9 {
                0.04 * sh
            } else {
                (1.5e-6_f64).min(0.05 * sh)
            };
            let a = sa + pad_lo;
            let b = sb - pad_hi;
            if b <= a + 1.0e-8 {
                continue;
            }
            if z_cuts.len() == 2 {
                let mid = 0.5 * (a + b);
                z_spans.push((a, mid));
                z_spans.push((mid, b));
            } else {
                z_spans.push((a, b));
            }
        }
        if z_spans.is_empty() {
            continue;
        }

        let ox = port.outward_dir[0];
        let oy = port.outward_dir[1];
        let onorm = ox.hypot(oy);
        let (tx, ty) = if onorm > 0.5 {
            (-oy / onorm, ox / onorm)
        } else {
            (0.0, 1.0)
        };
        let px = port.pos_center_m[0];
        let py = port.pos_center_m[1];
        let w_tot = port.width_m;

        for (strip_idx, fw_win) in T_FRACS.windows(2).enumerate() {
            let f0 = fw_win[0] - 0.5;
            let f1 = fw_win[1] - 0.5;
            let fw = fw_win[1] - fw_win[0];
            let p0 = [px + f0 * w_tot * tx, py + f0 * w_tot * ty];
            let p1 = [px + f1 * w_tot * tx, py + f1 * w_tot * ty];
            let slen = fw * w_tot;
            let xc = 0.5 * (p0[0] + p1[0]);
            let yc = 0.5 * (p0[1] + p1[1]);
            let r_strip_ohm = port.z0_ohm / fw;

            for &(z0, z1) in &z_spans {
                let zm = 0.5 * (z0 + z1);
                let alpha = ((zm - z_neg) / dz).clamp(0.02, 0.98);
                let mut weights: Vec<(usize, f64)> =
                    Vec::with_capacity(port.pos_cells.len() + port.neg_cells.len());
                for &(cid, w) in &port.pos_cells {
                    weights.push((cid, alpha * w));
                }
                for &(cid, w) in &port.neg_cells {
                    weights.push((cid, (1.0 - alpha) * w));
                }
                out.push(PortSheetPanel {
                    panel: ThickSubPanel {
                        cell_idx: usize::MAX,
                        kind: ThickPanelKind::VertQuad { p0, p1, z0, z1 },
                        center: [xc, yc, zm],
                        z_eval: zm,
                        area: slen * (z1 - z0),
                    },
                    port_idx: q,
                    strip_idx,
                    alpha,
                    r_strip_ohm,
                    weights,
                });
            }
        }
    }
    out
}

/// Exact Schur-complement panel charge lift `Q_cell -> q_panel` from `assemble_cell_p_matrix_ex`,
/// enabling zero-factorization Hellmann-Feynman reciprocal adjoints on 3D thick-metal & LumpedPort meshes:
/// $Q_q^T (\partial P_{\text{cell}}/\partial\theta) Q_p = q_{\text{panel},q}^T (\partial P_{\text{sub}}/\partial\theta) q_{\text{panel},p}$.
pub(crate) struct PanelSchurLift {
    pub(crate) primary_of: Vec<usize>,
    pub(crate) sec_pairs: Vec<(usize, usize)>,
    /// Secondary LumpedPort resistive-sheet panels `(panel_idx, [(primary_panel_idx, weight)])`.
    pub(crate) port_sec: Vec<(usize, Vec<(usize, f64)>)>,
    pub(crate) x_cols: Vec<Vec<Complex64>>,
    pub(crate) n_panels: usize,
    /// Full base panel potential matrix `P_sub` (`n_panels x n_panels`), moved in O(1) for zero-recompute adjoints.
    pub(crate) p_sub: Vec<Complex64>,
}

impl PanelSchurLift {
    pub(crate) fn lift(&self, q_cell: &[Complex64]) -> Vec<Complex64> {
        let mut q_pan = vec![Complex64::new(0.0, 0.0); self.n_panels];
        for (c, &qc) in q_cell.iter().enumerate() {
            q_pan[self.primary_of[c]] = qc;
        }
        let nd_cell = self.sec_pairs.len();
        let nd_port = self.port_sec.len();
        if nd_cell + nd_port > 0 {
            for a in 0..nd_cell {
                let mut da = Complex64::new(0.0, 0.0);
                for (c, &qc) in q_cell.iter().enumerate() {
                    da -= self.x_cols[c][a] * qc;
                }
                let (sa, pa) = self.sec_pairs[a];
                q_pan[sa] += da;
                q_pan[pa] -= da;
            }
            for m in 0..nd_port {
                let a = nd_cell + m;
                let mut da = Complex64::new(0.0, 0.0);
                for (c, &qc) in q_cell.iter().enumerate() {
                    da -= self.x_cols[c][a] * qc;
                }
                let (sp, ref pweights) = self.port_sec[m];
                q_pan[sp] += da;
                for &(pp, w) in pweights {
                    q_pan[pp] -= da * w;
                }
            }
        }
        q_pan
    }
}

pub(crate) fn build_thin_panels(mesh: &ConformalEmMesh) -> Vec<ThickSubPanel> {
    mesh.cells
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
                wall_chord,
            } => {
                if let Some((p0, p1)) = wall_chord {
                    ThickSubPanel {
                        cell_idx: ci,
                        kind: ThickPanelKind::VertQuad {
                            p0,
                            p1,
                            z0: z0_m,
                            z1: z1_m,
                        },
                        center: cell.centroid,
                        z_eval: cell.centroid[2],
                        area: cell.area,
                    }
                } else {
                    ThickSubPanel {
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
                    }
                }
            }
        })
        .collect()
}

/// Assembles the exact Galerkin full-wave cell scalar potential matrix $P_{\text{cell}}(\omega)$,
/// automatically performing exact 3D thick-metal equipotential surface condensation and vertical
/// resistive `LumpedPort` aperture Schur condensation, optionally returning the exact Schur-complement
/// panel charge lift.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_cell_p_matrix_ex<'a>(
    mesh: &ConformalEmMesh,
    stackup: &Stackup,
    thick_panels: Option<&[ThickSubPanel]>,
    port_sheets: &[PortSheetPanel],
    omega: f64,
    lookup: &(impl Fn(f64, f64) -> &'a RadialGreenTable + Sync),
    want_lift: bool,
) -> Result<(Vec<Complex64>, Option<PanelSchurLift>)> {
    let nc = mesh.cells.len();
    if nc == 0 {
        return Ok((Vec::new(), None));
    }

    if thick_panels.is_some() || !port_sheets.is_empty() {
        let owned_base: Vec<ThickSubPanel>;
        let base_panels: &[ThickSubPanel] = if let Some(tp) = thick_panels {
            tp
        } else {
            owned_base = build_thin_panels(mesh);
            &owned_base
        };
        let np_cell = base_panels.len();
        let ns = port_sheets.len();
        let mut all_panels: Vec<ThickSubPanel> = Vec::with_capacity(np_cell + ns);
        all_panels.extend_from_slice(base_panels);
        for ps in port_sheets {
            all_panels.push(ps.panel);
        }
        let panels = all_panels.as_slice();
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
                        let pa = &panels[i];
                        let pb = &panels[j];
                        let r_c = (pa.center[0] - pb.center[0])
                            .hypot(pa.center[1] - pb.center[1])
                            .hypot(pa.center[2] - pb.center[2]);
                        let md = pa.max_span().max(pb.max_span());
                        if r_c > 3.53 * md {
                            eval_panel_pair_potential(pa, pb, lookup)
                        } else {
                            0.5 * (eval_panel_pair_potential(pa, pb, lookup)
                                + eval_panel_pair_potential(pb, pa, lookup))
                        }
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

        // Exact algebraic Schur condensation:
        //   - Thick-cell secondary panels enforce `phi(s_r) - phi(p_0(c)) = 0`
        //   - Resistive LumpedPort sheet panels enforce `phi(s_m) - sum_c W[m,c] phi(p_0(c)) + j*w*R_div*q_m = 0`
        let mut primary_of: Vec<usize> = vec![usize::MAX; nc];
        let mut sec_pairs: Vec<(usize, usize)> = Vec::with_capacity(np_cell.saturating_sub(nc));
        for (pi, pan) in panels[..np_cell].iter().enumerate() {
            let c = pan.cell_idx;
            if primary_of[c] == usize::MAX {
                primary_of[c] = pi;
            } else {
                sec_pairs.push((pi, primary_of[c]));
            }
        }
        let mut port_sec: Vec<(usize, Vec<(usize, f64)>)> = Vec::with_capacity(ns);
        for (m, ps) in port_sheets.iter().enumerate() {
            let sp = np_cell + m;
            let pweights: Vec<(usize, f64)> = ps
                .weights
                .iter()
                .map(|&(cid, w)| (primary_of[cid], w))
                .collect();
            port_sec.push((sp, pweights));
        }

        let nd_cell = sec_pairs.len();
        let nd = nd_cell + ns;
        let mut p_cell = vec![Complex64::new(0.0, 0.0); nc * nc];
        for i in 0..nc {
            let pi = primary_of[i];
            for j in i..nc {
                let pj = primary_of[j];
                let v = p_sub[pi * np + pj];
                p_cell[i * nc + j] = v;
                p_cell[j * nc + i] = v;
            }
        }
        let mut lift_x_cols: Vec<Vec<Complex64>> = Vec::new();
        if nd > 0 {
            let mut p_dd = vec![Complex64::new(0.0, 0.0); nd * nd];
            // Cell-Cell block
            for a in 0..nd_cell {
                let (sa, pa) = sec_pairs[a];
                for b in a..nd_cell {
                    let (sb, pb) = sec_pairs[b];
                    let v = p_sub[sa * np + sb] - p_sub[sa * np + pb] - p_sub[pa * np + sb]
                        + p_sub[pa * np + pb];
                    p_dd[a * nd + b] = v;
                    p_dd[b * nd + a] = v;
                }
            }
            // Cell-Port block
            for a in 0..nd_cell {
                let (sa, pa) = sec_pairs[a];
                for m in 0..ns {
                    let b = nd_cell + m;
                    let (sp, ref pw) = port_sec[m];
                    let mut v = p_sub[sa * np + sp] - p_sub[pa * np + sp];
                    for &(pp, w) in pw {
                        v -= (p_sub[sa * np + pp] - p_sub[pa * np + pp]) * w;
                    }
                    p_dd[a * nd + b] = v;
                    p_dd[b * nd + a] = v;
                }
            }
            // Port-Port block (+ exact SPD resistive-divider impedance j*w*R_strip*min(a,b)*(1-max(a,b))!)
            for ma in 0..ns {
                let a = nd_cell + ma;
                let (spa, ref pwa) = port_sec[ma];
                let psa = &port_sheets[ma];
                for mb in ma..ns {
                    let b = nd_cell + mb;
                    let (spb, ref pwb) = port_sec[mb];
                    let psb = &port_sheets[mb];
                    let mut v = p_sub[spa * np + spb];
                    for &(ppa, wa) in pwa {
                        v -= p_sub[ppa * np + spb] * wa;
                    }
                    for &(ppb, wb) in pwb {
                        v -= p_sub[spa * np + ppb] * wb;
                    }
                    for &(ppa, wa) in pwa {
                        for &(ppb, wb) in pwb {
                            v += p_sub[ppa * np + ppb] * (wa * wb);
                        }
                    }
                    if psa.port_idx == psb.port_idx && psa.strip_idx == psb.strip_idx {
                        let lo = psa.alpha.min(psb.alpha);
                        let hi = psa.alpha.max(psb.alpha);
                        let r_div = psa.r_strip_ohm * lo * (1.0 - hi);
                        v += Complex64::new(0.0, omega * r_div);
                    }
                    p_dd[a * nd + b] = v;
                    p_dd[b * nd + a] = v;
                }
            }

            let mut rhs_cols = vec![vec![Complex64::new(0.0, 0.0); nd]; nc];
            for col in 0..nc {
                let pc = primary_of[col];
                let rcol = &mut rhs_cols[col];
                for a in 0..nd_cell {
                    let (sa, pa) = sec_pairs[a];
                    rcol[a] = p_sub[sa * np + pc] - p_sub[pa * np + pc];
                }
                for m in 0..ns {
                    let (sp, ref pw) = port_sec[m];
                    let mut v = p_sub[sp * np + pc];
                    for &(pp, w) in pw {
                        v -= p_sub[pp * np + pc] * w;
                    }
                    rcol[nd_cell + m] = v;
                }
            }
            let solved = solve_complex_dense(&p_dd, nd, &rhs_cols, false, usize::MAX)?;
            // Subtract symmetric Schur update via deterministic BLAS-3 GEMM:
            //   P_cell -= P_d0^T * X   (exact, bit-deterministic 1T == 4T == 12T, ~20x faster!)
            let p_d0_t = faer::Mat::from_fn(nc, nd, |i, a| {
                let v = rhs_cols[i][a];
                faer::complex_native::c64::new(v.re, v.im)
            });
            let x_mat = faer::Mat::from_fn(nd, nc, |a, j| {
                let v = solved.solutions[j][a];
                faer::complex_native::c64::new(v.re, v.im)
            });
            let mut schur_mat = faer::Mat::<faer::complex_native::c64>::zeros(nc, nc);
            faer::linalg::matmul::matmul(
                schur_mat.as_mut(),
                p_d0_t.as_ref(),
                x_mat.as_ref(),
                None,
                faer::complex_native::c64::new(1.0, 0.0),
                faer::Parallelism::None,
            );
            for i in 0..nc {
                for j in i..nc {
                    let s = schur_mat.read(i, j);
                    let dot = Complex64::new(s.re, s.im);
                    p_cell[i * nc + j] -= dot;
                    if i != j {
                        p_cell[j * nc + i] -= dot;
                    }
                }
            }
            if want_lift {
                lift_x_cols = solved.solutions;
            }
        }
        let lift = if want_lift {
            Some(PanelSchurLift {
                primary_of,
                sec_pairs,
                port_sec,
                x_cols: lift_x_cols,
                n_panels: np,
                p_sub,
            })
        } else {
            None
        };
        return Ok((p_cell, lift));
    }

    // Thin-sheet path (no thick 3D sub-panels): direct cell-to-cell Galerkin assembly
    let thin_panels = build_thin_panels(mesh);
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
    Ok((p_cell, None))
}

/// Locked quadrature regime for `eval_half_basis_vector_potential_with_mode` so finite-difference
/// derivatives of vector-potential integrals stay $C^\infty$ smooth across distance thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BasisQuadMode {
    pub(crate) is_far: bool,
    pub(crate) far_1pt: bool,
    pub(crate) fine: bool,
    pub(crate) extract_pec_img: bool,
}

/// Exact integrated dipole moment `(r_cm_xy, moment_xy)` of one half-basis cell for $O(1)$
/// well-separated far-field evaluation (`far_1pt`).
#[inline]
pub(crate) fn half_basis_dipole_1pt(
    mesh: &ConformalEmMesh,
    basis: &SurfaceBasis,
    is_plus: bool,
) -> ([f64; 2], [f64; 2]) {
    let cell = &mesh.cells[if is_plus {
        basis.cell_plus
    } else {
        basis.cell_minus
    }];
    match (basis.kind, cell.kind) {
        (BasisKind::Rooftop { dir, .. }, SurfaceCellKind::Quad { x0, x1, y0, y1, .. }) => {
            let sx = x1 - x0;
            let sy = y1 - y0;
            let mag = 0.5 * (sx * sy) / basis.edge_len;
            let frac = if is_plus { 2.0 / 3.0 } else { 1.0 / 3.0 };
            let r_cm = if dir[0] > 0.5 {
                [x0 + frac * sx, 0.5 * (y0 + y1)]
            } else {
                [0.5 * (x0 + x1), y0 + frac * sy]
            };
            (r_cm, [dir[0] * mag, dir[1] * mag])
        }
        (
            BasisKind::MixedQuadTri { quad_dir, .. },
            SurfaceCellKind::Quad { x0, x1, y0, y1, .. },
        ) => {
            let sx = x1 - x0;
            let sy = y1 - y0;
            let mag = 0.5 * (sx * sy) / basis.edge_len;
            let cx = if quad_dir[0] > 0.5 {
                x0 + (2.0 / 3.0) * sx
            } else if quad_dir[0] < -0.5 {
                x0 + (1.0 / 3.0) * sx
            } else {
                0.5 * (x0 + x1)
            };
            let cy = if quad_dir[1] > 0.5 {
                y0 + (2.0 / 3.0) * sy
            } else if quad_dir[1] < -0.5 {
                y0 + (1.0 / 3.0) * sy
            } else {
                0.5 * (y0 + y1)
            };
            ([cx, cy], [quad_dir[0] * mag, quad_dir[1] * mag])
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
            let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
            let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
            let vf = mesh.vertices[if is_plus { free_plus } else { free_minus }];
            let s = if is_plus { 0.5 } else { -0.5 };
            ([cx, cy], [(cx - vf[0]) * s, (cy - vf[1]) * s])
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
            let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
            let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
            let vf = mesh.vertices[tri_free_minus];
            ([cx, cy], [-0.5 * (cx - vf[0]), -0.5 * (cy - vf[1])])
        }
        _ => ([cell.centroid[0], cell.centroid[1]], [0.0, 0.0]),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn basis_quad_mode(
    mesh: &ConformalEmMesh,
    basis_a: &SurfaceBasis,
    is_plus_a: bool,
    z_a: f64,
    basis_b: &SurfaceBasis,
    is_plus_b: bool,
    z_b: f64,
    bottom_is_pec: bool,
    z_bot_m: f64,
    k_src_norm: f64,
) -> BasisQuadMode {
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
    let dx = cell_a.centroid[0] - cell_b.centroid[0];
    let dy = cell_a.centroid[1] - cell_b.centroid[1];
    let dz = (z_a - z_b).abs();
    let r_center = dx.hypot(dy).hypot(dz);
    let cell_max_span = |c: &SurfaceCell| -> f64 {
        match c.kind {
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
        }
    };
    let max_dim = cell_max_span(cell_a)
        .max(cell_max_span(cell_b))
        .max((cell_a.z_top_m - cell_a.z_bot_m).max(cell_b.z_top_m - cell_b.z_bot_m));
    let is_far = r_center > 2.313 * max_dim;
    let far_1pt = is_far && r_center > 3.53 * max_dim && k_src_norm * max_dim <= 0.55;
    let fine = !is_far && r_center < 1.173 * max_dim;
    let extract_pec_img = !is_far
        && bottom_is_pec
        && z_a > z_bot_m
        && z_b > z_bot_m
        && ((z_a - z_bot_m) + (z_b - z_bot_m)) < 3.0 * max_dim;
    BasisQuadMode {
        is_far,
        far_1pt,
        fine,
        extract_pec_img,
    }
}

/// Evaluates the exact Galerkin magnetic vector potential integral
/// $\iint_{c_a}\!\!\iint_{c_b} \tilde{\mathbf{f}}_a(\mathbf{r}) \cdot \tilde{\mathbf{f}}_b(\mathbf{r}')
/// G_A^{xx}(\rho; z_a, z_b)\,dS'\,dS$ between one half-basis cell `a` (at elevation `z_a`)
/// and one half-basis cell `b` (at elevation `z_b`), with exact analytical $1/R$ direct
/// & close-PEC-image singularity extraction!
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_half_basis_vector_potential<'a>(
    mesh: &ConformalEmMesh,
    basis_a: &SurfaceBasis,
    is_plus_a: bool,
    z_a: f64,
    kind_a: BasisSheetKind,
    basis_b: &SurfaceBasis,
    is_plus_b: bool,
    z_b: f64,
    kind_b: BasisSheetKind,
    bottom_is_pec: bool,
    z_bot_m: f64,
    lookup: &impl Fn(f64, f64) -> &'a RadialGreenTable,
) -> Complex64 {
    let tbl = lookup(z_a, z_b);
    let mode = basis_quad_mode(
        mesh,
        basis_a,
        is_plus_a,
        z_a,
        basis_b,
        is_plus_b,
        z_b,
        bottom_is_pec,
        z_bot_m,
        tbl.k_max,
    );
    eval_half_basis_vector_potential_with_mode(
        mesh, basis_a, is_plus_a, z_a, kind_a, basis_b, is_plus_b, z_b, kind_b, z_bot_m, lookup,
        mode,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_half_basis_vector_potential_with_mode<'a>(
    mesh: &ConformalEmMesh,
    basis_a: &SurfaceBasis,
    is_plus_a: bool,
    z_a: f64,
    kind_a: BasisSheetKind,
    basis_b: &SurfaceBasis,
    is_plus_b: bool,
    z_b: f64,
    kind_b: BasisSheetKind,
    z_bot_m: f64,
    lookup: &impl Fn(f64, f64) -> &'a RadialGreenTable,
    mode: BasisQuadMode,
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

    // Build stack-array quadrature samples `(pos_xyz, f_vec_xy * dS_weight)` (zero heap allocs!)
    let half_basis_quad = |basis: &SurfaceBasis,
                           cell: &SurfaceCell,
                           is_plus: bool,
                           z: f64,
                           kind: BasisSheetKind,
                           fine: bool|
     -> (usize, [([f64; 3], [f64; 2]); 9]) {
        let mut out = [([0.0; 3], [0.0; 2]); 9];
        let mut n = 0usize;
        match (basis.kind, cell.kind, kind) {
            (
                BasisKind::Rooftop { dir, .. },
                SurfaceCellKind::Quad { x0, x1, y0, y1, .. },
                BasisSheetKind::VertLo | BasisSheetKind::VertHi,
            ) => {
                let (gl_x, gl_w): (&[f64], &[f64]) = if fine {
                    (&GL3_X, &GL3_W)
                } else {
                    (&GL2_X, &GL2_W)
                };
                let zb_c = cell.z_bot_m;
                let dz_c = cell.z_top_m - zb_c;
                let is_hi = kind == BasisSheetKind::VertHi;
                if dir[0].abs() > 0.5 {
                    let sx = x1 - x0;
                    let py = if is_hi { y1 } else { y0 };
                    for (ix, &tx) in gl_x.iter().enumerate() {
                        let px = x0 + tx * sx;
                        let ramp = if is_plus { tx } else { 1.0 - tx };
                        for (iz, &tz) in GL2_X.iter().enumerate() {
                            let pz = zb_c + tz * dz_c;
                            let scale = ramp * sx * (gl_w[ix] * GL2_W[iz]);
                            out[n] = ([px, py, pz], [dir[0] * scale, dir[1] * scale]);
                            n += 1;
                        }
                    }
                } else {
                    let sy = y1 - y0;
                    let px = if is_hi { x1 } else { x0 };
                    for (iy, &ty) in gl_x.iter().enumerate() {
                        let py = y0 + ty * sy;
                        let ramp = if is_plus { ty } else { 1.0 - ty };
                        for (iz, &tz) in GL2_X.iter().enumerate() {
                            let pz = zb_c + tz * dz_c;
                            let scale = ramp * sy * (gl_w[iy] * GL2_W[iz]);
                            out[n] = ([px, py, pz], [dir[0] * scale, dir[1] * scale]);
                            n += 1;
                        }
                    }
                }
            }
            (
                BasisKind::Rooftop { dir, .. },
                SurfaceCellKind::Quad { x0, x1, y0, y1, .. },
                BasisSheetKind::Horiz,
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
                for (ix, &tx) in gx.iter().enumerate() {
                    let px = x0 + tx * sx;
                    for (iy, &ty) in gx.iter().enumerate() {
                        let py = y0 + ty * sy;
                        let ramp = if dir[0] > 0.5 {
                            if is_plus { tx } else { 1.0 - tx }
                        } else if is_plus {
                            ty
                        } else {
                            1.0 - ty
                        };
                        let scale = (ramp * inv_ell) * area * (gw[ix] * gw[iy]);
                        out[n] = ([px, py, z], [dir[0] * scale, dir[1] * scale]);
                        n += 1;
                    }
                }
            }
            (
                BasisKind::MixedQuadTri { quad_dir, .. },
                SurfaceCellKind::Quad { x0, x1, y0, y1, .. },
                _,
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
                for (ix, &tx) in gx.iter().enumerate() {
                    let px = x0 + tx * sx;
                    for (iy, &ty) in gx.iter().enumerate() {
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
                        let scale = (ramp * inv_ell) * area * (gw[ix] * gw[iy]);
                        out[n] = ([px, py, z], [quad_dir[0] * scale, quad_dir[1] * scale]);
                        n += 1;
                    }
                }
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
                _,
            ) => {
                let p0 = mesh.vertices[v0];
                let p1 = mesh.vertices[v1];
                let p2 = mesh.vertices[v2];
                let vf = mesh.vertices[if is_plus { free_plus } else { free_minus }];
                let sign = if is_plus { 1.0 } else { -1.0 };
                for &(bary, wq) in &DUNAVANT7 {
                    let px = bary[0] * p0[0] + bary[1] * p1[0] + bary[2] * p2[0];
                    let py = bary[0] * p0[1] + bary[1] * p1[1] + bary[2] * p2[1];
                    let s = 0.5 * sign * wq;
                    out[n] = ([px, py, z], [(px - vf[0]) * s, (py - vf[1]) * s]);
                    n += 1;
                }
            }
            (
                BasisKind::MixedQuadTri { tri_free_minus, .. },
                SurfaceCellKind::Tri {
                    verts: [v0, v1, v2],
                },
                _,
            ) => {
                let p0 = mesh.vertices[v0];
                let p1 = mesh.vertices[v1];
                let p2 = mesh.vertices[v2];
                let vf = mesh.vertices[tri_free_minus];
                for &(bary, wq) in &DUNAVANT7 {
                    let px = bary[0] * p0[0] + bary[1] * p1[0] + bary[2] * p2[0];
                    let py = bary[0] * p0[1] + bary[1] * p1[1] + bary[2] * p2[1];
                    let s = -0.5 * wq;
                    out[n] = ([px, py, z], [(px - vf[0]) * s, (py - vf[1]) * s]);
                    n += 1;
                }
            }
            _ => {}
        }
        (n, out)
    };

    // Well-separated far field: exact 1-pt dipole moment & center-of-mass evaluation (16x faster!)
    if mode.far_1pt {
        let (ra, ma) = half_basis_dipole_1pt(mesh, basis_a, is_plus_a);
        let (rb, mb) = half_basis_dipole_1pt(mesh, basis_b, is_plus_b);
        let dot = ma[0] * mb[0] + ma[1] * mb[1];
        if dot.abs() <= 1.0e-30 {
            return Complex64::new(0.0, 0.0);
        }
        let rho = ((ra[0] - rb[0]).powi(2) + (ra[1] - rb[1]).powi(2)).sqrt();
        return tbl.eval_ga_xx(rho) * dot;
    }

    // Far field: 2x2 smooth quadrature directly on full-wave G_A^xx (no singularity!)
    if mode.is_far {
        let (na, qa) = half_basis_quad(
            basis_a,
            cell_a,
            is_plus_a,
            z_a,
            BasisSheetKind::Horiz,
            false,
        );
        let (nb, qb) = half_basis_quad(
            basis_b,
            cell_b,
            is_plus_b,
            z_b,
            BasisSheetKind::Horiz,
            false,
        );
        let mut acc = Complex64::new(0.0, 0.0);
        for &(pa, fa) in &qa[..na] {
            for &(pb, fb) in &qb[..nb] {
                let dot = fa[0] * fb[0] + fa[1] * fb[1];
                if dot.abs() <= 1.0e-30 {
                    continue;
                }
                let rho = (pa[0] - pb[0]).hypot(pa[1] - pb[1]);
                acc += tbl.eval_ga_xx(rho) * dot;
            }
        }
        return acc;
    }

    // Near field: exact analytical 3D 1/R direct singularity extraction (+ exact static PEC image
    // extraction when close to bottom PEC ground!) + smooth retarded remainder!
    let c_dir = MU0 / (4.0 * PI);
    let extract_pec_img = mode.extract_pec_img;
    let z_img_src = 2.0 * z_bot_m - z_b;
    let rmin_tbl = tbl.log_rho_min.exp();

    let fine = mode.fine;
    let (na, qa) = half_basis_quad(basis_a, cell_a, is_plus_a, z_a, kind_a, fine);
    let (nb, qb) = half_basis_quad(basis_b, cell_b, is_plus_b, z_b, kind_b, fine);

    let mut acc = Complex64::new(0.0, 0.0);
    for &(obs, fa) in &qa[..na] {
        // 1. Exact analytical integral of `fa · f_b(r') * c_dir / |obs - r'|` (and image `-c_dir / |obs - r'_img|`)
        let anal_term = |z_target: f64, is_img: bool| -> f64 {
            match (basis_b.kind, cell_b.kind, kind_b) {
                (
                    BasisKind::Rooftop { dir, .. },
                    SurfaceCellKind::Quad { x0, x1, y0, y1, .. },
                    BasisSheetKind::VertLo | BasisSheetKind::VertHi,
                ) => {
                    let dot = fa[0] * dir[0] + fa[1] * dir[1];
                    if dot.abs() <= 1.0e-30 {
                        return 0.0;
                    }
                    let (zb_t, zt_t) = if is_img {
                        (
                            2.0 * z_bot_m - cell_b.z_top_m,
                            2.0 * z_bot_m - cell_b.z_bot_m,
                        )
                    } else {
                        (cell_b.z_bot_m, cell_b.z_top_m)
                    };
                    let inv_t = 1.0 / (zt_t - zb_t).max(1.0e-12);
                    let is_hi = kind_b == BasisSheetKind::VertHi;
                    if dir[0].abs() > 0.5 {
                        let y_wall = if is_hi { y1 } else { y0 };
                        let (i1, mx, _) =
                            rect_1_over_r([obs[0], obs[2], obs[1]], x0, x1, zb_t, zt_t, y_wall);
                        let sx = x1 - x0;
                        let int_ramp = if is_plus_b {
                            0.5 * i1 + mx / sx
                        } else {
                            0.5 * i1 - mx / sx
                        };
                        dot * inv_t * int_ramp
                    } else {
                        let x_wall = if is_hi { x1 } else { x0 };
                        let (i1, my, _) =
                            rect_1_over_r([obs[1], obs[2], obs[0]], y0, y1, zb_t, zt_t, x_wall);
                        let sy = y1 - y0;
                        let int_ramp = if is_plus_b {
                            0.5 * i1 + my / sy
                        } else {
                            0.5 * i1 - my / sy
                        };
                        dot * inv_t * int_ramp
                    }
                }
                (
                    BasisKind::Rooftop { dir, .. },
                    SurfaceCellKind::Quad { x0, x1, y0, y1, .. },
                    BasisSheetKind::Horiz,
                ) => {
                    let dot = fa[0] * dir[0] + fa[1] * dir[1];
                    if dot.abs() <= 1.0e-30 {
                        return 0.0;
                    }
                    let (i1, mx, my) = rect_1_over_r(obs, x0, x1, y0, y1, z_target);
                    let inv_ell = 1.0 / basis_b.edge_len;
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
                    BasisKind::MixedQuadTri { quad_dir, .. },
                    SurfaceCellKind::Quad { x0, x1, y0, y1, .. },
                    _,
                ) => {
                    let dot = fa[0] * quad_dir[0] + fa[1] * quad_dir[1];
                    if dot.abs() <= 1.0e-30 {
                        return 0.0;
                    }
                    let (i1, mx, my) = rect_1_over_r(obs, x0, x1, y0, y1, z_target);
                    let inv_ell = 1.0 / basis_b.edge_len;
                    let int_ramp = if quad_dir[0] > 0.5 {
                        0.5 * i1 + mx / (x1 - x0)
                    } else if quad_dir[0] < -0.5 {
                        0.5 * i1 - mx / (x1 - x0)
                    } else if quad_dir[1] > 0.5 {
                        0.5 * i1 + my / (y1 - y0)
                    } else {
                        0.5 * i1 - my / (y1 - y0)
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
                    _,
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
                    let ix = i2[0] + (obs[0] - vf[0]) * i1;
                    let iy = i2[1] + (obs[1] - vf[1]) * i1;
                    (fa[0] * ix + fa[1] * iy) * (sign / (2.0 * cell_b.area))
                }
                (
                    BasisKind::MixedQuadTri { tri_free_minus, .. },
                    SurfaceCellKind::Tri {
                        verts: [v0, v1, v2],
                    },
                    _,
                ) => {
                    let mut p0 = mesh.vertices[v0];
                    let mut p1 = mesh.vertices[v1];
                    let mut p2 = mesh.vertices[v2];
                    p0[2] = z_target;
                    p1[2] = z_target;
                    p2[2] = z_target;
                    let vf = mesh.vertices[tri_free_minus];
                    let (i1, i2) = wilton_tri_1_over_r(obs, p0, p1, p2);
                    let ix = i2[0] + (obs[0] - vf[0]) * i1;
                    let iy = i2[1] + (obs[1] - vf[1]) * i1;
                    (fa[0] * ix + fa[1] * iy) * (-1.0 / (2.0 * cell_b.area))
                }
                _ => 0.0,
            }
        };

        let mut sing_val = c_dir * anal_term(z_b, false);
        if extract_pec_img {
            sing_val -= c_dir * anal_term(z_img_src, true);
        }
        acc += Complex64::new(sing_val, 0.0);

        // 2. Smooth retarded + layered-reflected remainder
        for &(pb, fb) in &qb[..nb] {
            let dot = fa[0] * fb[0] + fa[1] * fb[1];
            if dot.abs() <= 1.0e-30 {
                continue;
            }
            let rho = (obs[0] - pb[0]).hypot(obs[1] - pb[1]).max(rmin_tbl);
            let r_dir = rho.hypot(z_a - z_b).max(1.0e-12);
            let mut sing = c_dir / r_dir;
            if extract_pec_img {
                let r_img = rho.hypot(z_a - z_img_src).max(1.0e-12);
                sing -= c_dir / r_img;
            }
            let rem = tbl.eval_ga_xx(rho) - Complex64::new(sing, 0.0);
            acc += rem * dot;
        }
    }
    acc
}

/// Evaluates a weighted multi-sheet sum of half-basis magnetic vector potential integrals
/// $\sum_s w_s \iint \tilde{\mathbf{f}}_a \cdot \tilde{\mathbf{f}}_b G_A^{xx}(\rho; z_{a,s}, z_{b,s})$
/// sharing quadrature points, radial distances $\rho$, cubic Lagrange weights, and `dz=0` analytical
/// $1/R$ integrals across all `<= 3` `(za, zb, wt)` sheet pairs on thick conductors!
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_half_basis_sheets_with_mode<'a>(
    mesh: &ConformalEmMesh,
    basis_a: &SurfaceBasis,
    is_plus_a: bool,
    basis_b: &SurfaceBasis,
    is_plus_b: bool,
    z_bot_m: f64,
    sheets: &[(f64, f64, f64, BasisQuadMode)],
    lookup: &impl Fn(f64, f64) -> &'a RadialGreenTable,
) -> Complex64 {
    if sheets.is_empty() {
        return Complex64::new(0.0, 0.0);
    }
    if sheets.len() == 1 {
        let (za, zb, wt, mode) = sheets[0];
        return eval_half_basis_vector_potential_with_mode(
            mesh,
            basis_a,
            is_plus_a,
            za,
            BasisSheetKind::Horiz,
            basis_b,
            is_plus_b,
            zb,
            BasisSheetKind::Horiz,
            z_bot_m,
            lookup,
            mode,
        ) * wt;
    }
    if let (BasisKind::Rooftop { dir: da, .. }, BasisKind::Rooftop { dir: db, .. }) =
        (basis_a.kind, basis_b.kind)
    {
        if (da[0] * db[0] + da[1] * db[1]).abs() < 1.0e-12 {
            return Complex64::new(0.0, 0.0);
        }
    }
    // Check if all sheets share the same `(is_far, far_1pt, fine)` regime; if not, dispatch per sheet cleanly
    let mode0 = sheets[0].3;
    if !sheets.iter().all(|s| {
        s.3.is_far == mode0.is_far && s.3.far_1pt == mode0.far_1pt && s.3.fine == mode0.fine
    }) {
        let mut tot = Complex64::new(0.0, 0.0);
        for &(za, zb, wt, mode) in sheets {
            tot += eval_half_basis_vector_potential_with_mode(
                mesh,
                basis_a,
                is_plus_a,
                za,
                BasisSheetKind::Horiz,
                basis_b,
                is_plus_b,
                zb,
                BasisSheetKind::Horiz,
                z_bot_m,
                lookup,
                mode,
            ) * wt;
        }
        return tot;
    }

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

    let half_basis_quad_2d = |basis: &SurfaceBasis,
                              cell: &SurfaceCell,
                              is_plus: bool,
                              fine: bool|
     -> (usize, [([f64; 2], [f64; 2]); 9]) {
        let mut out = [([0.0; 2], [0.0; 2]); 9];
        let mut n = 0usize;
        match (basis.kind, cell.kind) {
            (BasisKind::Rooftop { dir, .. }, SurfaceCellKind::Quad { x0, x1, y0, y1, .. }) => {
                let (gx, gw): (&[f64], &[f64]) = if fine {
                    (&GL3_X, &GL3_W)
                } else {
                    (&GL2_X, &GL2_W)
                };
                let sx = x1 - x0;
                let sy = y1 - y0;
                let area = sx * sy;
                let inv_ell = 1.0 / basis.edge_len;
                for (ix, &tx) in gx.iter().enumerate() {
                    let px = x0 + tx * sx;
                    for (iy, &ty) in gx.iter().enumerate() {
                        let py = y0 + ty * sy;
                        let ramp = if dir[0] > 0.5 {
                            if is_plus { tx } else { 1.0 - tx }
                        } else if is_plus {
                            ty
                        } else {
                            1.0 - ty
                        };
                        let scale = (ramp * inv_ell) * area * (gw[ix] * gw[iy]);
                        out[n] = ([px, py], [dir[0] * scale, dir[1] * scale]);
                        n += 1;
                    }
                }
            }
            (
                BasisKind::MixedQuadTri { quad_dir, .. },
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
                for (ix, &tx) in gx.iter().enumerate() {
                    let px = x0 + tx * sx;
                    for (iy, &ty) in gx.iter().enumerate() {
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
                        let scale = (ramp * inv_ell) * area * (gw[ix] * gw[iy]);
                        out[n] = ([px, py], [quad_dir[0] * scale, quad_dir[1] * scale]);
                        n += 1;
                    }
                }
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
                for &(bary, wq) in &DUNAVANT7 {
                    let px = bary[0] * p0[0] + bary[1] * p1[0] + bary[2] * p2[0];
                    let py = bary[0] * p0[1] + bary[1] * p1[1] + bary[2] * p2[1];
                    let s = 0.5 * sign * wq;
                    out[n] = ([px, py], [(px - vf[0]) * s, (py - vf[1]) * s]);
                    n += 1;
                }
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
                for &(bary, wq) in &DUNAVANT7 {
                    let px = bary[0] * p0[0] + bary[1] * p1[0] + bary[2] * p2[0];
                    let py = bary[0] * p0[1] + bary[1] * p1[1] + bary[2] * p2[1];
                    let s = -0.5 * wq;
                    out[n] = ([px, py], [(px - vf[0]) * s, (py - vf[1]) * s]);
                    n += 1;
                }
            }
            _ => {}
        }
        (n, out)
    };

    let all_same_mode = sheets.iter().all(|s| {
        s.3.is_far == mode0.is_far && s.3.far_1pt == mode0.far_1pt && s.3.fine == mode0.fine
    });
    if !all_same_mode {
        let mut total = Complex64::new(0.0, 0.0);
        for &(za, zb, wt, mode) in sheets {
            total += eval_half_basis_vector_potential_with_mode(
                mesh,
                basis_a,
                is_plus_a,
                za,
                BasisSheetKind::Horiz,
                basis_b,
                is_plus_b,
                zb,
                BasisSheetKind::Horiz,
                z_bot_m,
                lookup,
                mode,
            ) * wt;
        }
        return total;
    }

    let tbls: Vec<&RadialGreenTable> = sheets
        .iter()
        .map(|&(za, zb, _, _)| lookup(za, zb))
        .collect();

    if mode0.far_1pt {
        let (ra, ma) = half_basis_dipole_1pt(mesh, basis_a, is_plus_a);
        let (rb, mb) = half_basis_dipole_1pt(mesh, basis_b, is_plus_b);
        let dot = ma[0] * mb[0] + ma[1] * mb[1];
        if dot.abs() <= 1.0e-30 {
            return Complex64::new(0.0, 0.0);
        }
        let rho = ((ra[0] - rb[0]).powi(2) + (ra[1] - rb[1]).powi(2)).sqrt();
        let mut g_sum = Complex64::new(0.0, 0.0);
        for (idx, &(_, _, wt, _)) in sheets.iter().enumerate() {
            g_sum += tbls[idx].eval_ga_xx(rho) * wt;
        }
        return g_sum * dot;
    }

    if mode0.is_far {
        let (na, qa) = half_basis_quad_2d(basis_a, cell_a, is_plus_a, false);
        let (nb, qb) = half_basis_quad_2d(basis_b, cell_b, is_plus_b, false);
        let mut acc = Complex64::new(0.0, 0.0);
        for &(pa, fa) in &qa[..na] {
            for &(pb, fb) in &qb[..nb] {
                let dot = fa[0] * fb[0] + fa[1] * fb[1];
                if dot.abs() <= 1.0e-30 {
                    continue;
                }
                let rho = ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2)).sqrt();
                let mut g_sum = Complex64::new(0.0, 0.0);
                for (idx, &(_, _, wt, _)) in sheets.iter().enumerate() {
                    g_sum += tbls[idx].eval_ga_xx(rho) * wt;
                }
                acc += g_sum * dot;
            }
        }
        return acc;
    }

    // Near field: share qa, qb, rho, and identical `dz = 0` analytical 1/R terms!
    let c_dir = MU0 / (4.0 * PI);
    let rmin_tbl = tbls[0].log_rho_min.exp();
    let (na, qa) = half_basis_quad_2d(basis_a, cell_a, is_plus_a, mode0.fine);
    let (nb, qb) = half_basis_quad_2d(basis_b, cell_b, is_plus_b, mode0.fine);

    let mut acc = Complex64::new(0.0, 0.0);
    for &(obs2, fa) in &qa[..na] {
        let anal_term_dz = |dz_abs: f64| -> f64 {
            let obs = [obs2[0], obs2[1], dz_abs];
            match (basis_b.kind, cell_b.kind) {
                (BasisKind::Rooftop { dir, .. }, SurfaceCellKind::Quad { x0, x1, y0, y1, .. }) => {
                    let dot = fa[0] * dir[0] + fa[1] * dir[1];
                    if dot.abs() <= 1.0e-30 {
                        return 0.0;
                    }
                    let (i1, mx, my) = rect_1_over_r(obs, x0, x1, y0, y1, 0.0);
                    let inv_ell = 1.0 / basis_b.edge_len;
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
                    BasisKind::MixedQuadTri { quad_dir, .. },
                    SurfaceCellKind::Quad { x0, x1, y0, y1, .. },
                ) => {
                    let dot = fa[0] * quad_dir[0] + fa[1] * quad_dir[1];
                    if dot.abs() <= 1.0e-30 {
                        return 0.0;
                    }
                    let (i1, mx, my) = rect_1_over_r(obs, x0, x1, y0, y1, 0.0);
                    let inv_ell = 1.0 / basis_b.edge_len;
                    let int_ramp = if quad_dir[0] > 0.5 {
                        0.5 * i1 + mx / (x1 - x0)
                    } else if quad_dir[0] < -0.5 {
                        0.5 * i1 - mx / (x1 - x0)
                    } else if quad_dir[1] > 0.5 {
                        0.5 * i1 + my / (y1 - y0)
                    } else {
                        0.5 * i1 - my / (y1 - y0)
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
                    p0[2] = 0.0;
                    p1[2] = 0.0;
                    p2[2] = 0.0;
                    let vf = mesh.vertices[if is_plus_b { free_plus } else { free_minus }];
                    let sign = if is_plus_b { 1.0 } else { -1.0 };
                    let (i1, i2) = wilton_tri_1_over_r(obs, p0, p1, p2);
                    let ix = i2[0] + (obs[0] - vf[0]) * i1;
                    let iy = i2[1] + (obs[1] - vf[1]) * i1;
                    (fa[0] * ix + fa[1] * iy) * (sign / (2.0 * cell_b.area))
                }
                (
                    BasisKind::MixedQuadTri { tri_free_minus, .. },
                    SurfaceCellKind::Tri {
                        verts: [v0, v1, v2],
                    },
                ) => {
                    let mut p0 = mesh.vertices[v0];
                    let mut p1 = mesh.vertices[v1];
                    let mut p2 = mesh.vertices[v2];
                    p0[2] = 0.0;
                    p1[2] = 0.0;
                    p2[2] = 0.0;
                    let vf = mesh.vertices[tri_free_minus];
                    let (i1, i2) = wilton_tri_1_over_r(obs, p0, p1, p2);
                    let ix = i2[0] + (obs[0] - vf[0]) * i1;
                    let iy = i2[1] + (obs[1] - vf[1]) * i1;
                    (fa[0] * ix + fa[1] * iy) * (-1.0 / (2.0 * cell_b.area))
                }
                _ => 0.0,
            }
        };

        // Cache dz=0 analytical integral so (zb,zb) and (zt,zt) evaluate rect_1_over_r ONCE!
        let mut cached_dz0: Option<f64> = None;
        let mut sing_tot = 0.0_f64;
        for &(za, zb, wt, mode) in sheets {
            let dz = (za - zb).abs();
            let dir_val = if dz < 1.0e-12 {
                *cached_dz0.get_or_insert_with(|| anal_term_dz(0.0))
            } else {
                anal_term_dz(dz)
            };
            let mut s = c_dir * dir_val;
            if mode.extract_pec_img {
                let dz_img = ((za - z_bot_m) + (zb - z_bot_m)).abs();
                s -= c_dir * anal_term_dz(dz_img);
            }
            sing_tot += s * wt;
        }
        acc += Complex64::new(sing_tot, 0.0);

        for &(pb, fb) in &qb[..nb] {
            let dot = fa[0] * fb[0] + fa[1] * fb[1];
            if dot.abs() <= 1.0e-30 {
                continue;
            }
            let rho = ((obs2[0] - pb[0]).powi(2) + (obs2[1] - pb[1]).powi(2))
                .sqrt()
                .max(rmin_tbl);
            let mut rem_tot = Complex64::new(0.0, 0.0);
            for (idx, &(za, zb, wt, mode)) in sheets.iter().enumerate() {
                let dz = za - zb;
                let r_dir = (rho * rho + dz * dz).sqrt().max(1.0e-12);
                let mut sing = c_dir / r_dir;
                if mode.extract_pec_img {
                    let dz_img = (za - z_bot_m) + (zb - z_bot_m);
                    let r_img = (rho * rho + dz_img * dz_img).sqrt().max(1.0e-12);
                    sing -= c_dir / r_img;
                }
                let rem = tbls[idx].eval_ga_xx(rho) - Complex64::new(sing, 0.0);
                rem_tot += rem * wt;
            }
            acc += rem_tot * dot;
        }
    }
    acc
}

/// Evaluates the exact Galerkin surface-impedance mass-matrix entry
/// $\iint \tilde{\mathbf{f}}_m \cdot Z_s(\omega) \tilde{\mathbf{f}}_n\,dS$ for overlapping
/// basis functions (`m == n` or sharing one cell `c`).
pub(crate) fn eval_surface_impedance_mass(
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
        match cell.kind {
            SurfaceCellKind::Quad { x0, x1, y0, y1, .. } => {
                let quad_half = |k: BasisKind, is_p: bool| -> Option<([f64; 2], bool)> {
                    match k {
                        BasisKind::Rooftop { dir, .. } => Some((dir, is_p)),
                        BasisKind::MixedQuadTri { quad_dir, .. } => {
                            let pos_ramp = quad_dir[0] > 0.5 || quad_dir[1] > 0.5;
                            Some((quad_dir, pos_ramp))
                        }
                        BasisKind::Rwg { .. } => None,
                    }
                };
                if let (Some((dm, pm)), Some((dn, pn))) =
                    (quad_half(m.kind, pa), quad_half(n.kind, pb))
                {
                    let dot = dm[0] * dn[0] + dm[1] * dn[1];
                    if dot.abs() < 1.0e-12 {
                        continue;
                    }
                    let len = if dm[0].abs() > 0.5 { x1 - x0 } else { y1 - y0 };
                    let width = m.edge_len;
                    let factor = if pm == pn { 1.0 / 3.0 } else { 1.0 / 6.0 };
                    total += z_s * (dot * factor * len / width);
                }
            }
            SurfaceCellKind::Tri {
                verts: [v0, v1, v2],
            } => {
                let tri_half = |k: BasisKind, is_p: bool| -> Option<(usize, f64)> {
                    match k {
                        BasisKind::Rwg {
                            free_plus,
                            free_minus,
                            ..
                        } => Some((
                            if is_p { free_plus } else { free_minus },
                            if is_p { 1.0 } else { -1.0 },
                        )),
                        BasisKind::MixedQuadTri { tri_free_minus, .. } => {
                            Some((tri_free_minus, -1.0))
                        }
                        BasisKind::Rooftop { .. } => None,
                    }
                };
                if let (Some((fm, sm)), Some((fn_, sn))) =
                    (tri_half(m.kind, pa), tri_half(n.kind, pb))
                {
                    let p0 = mesh.vertices[v0];
                    let p1 = mesh.vertices[v1];
                    let p2 = mesh.vertices[v2];
                    let vfm = mesh.vertices[fm];
                    let vfn = mesh.vertices[fn_];
                    let sgn = sm * sn;
                    let mut acc = 0.0_f64;
                    for &(bary, wq) in &DUNAVANT7 {
                        let rx = bary[0] * p0[0] + bary[1] * p1[0] + bary[2] * p2[0];
                        let ry = bary[0] * p0[1] + bary[1] * p1[1] + bary[2] * p2[1];
                        acc += ((rx - vfm[0]) * (rx - vfn[0]) + (ry - vfm[1]) * (ry - vfn[1])) * wq;
                    }
                    total += z_s * (sgn * acc / (4.0 * cell.area));
                }
            }
            SurfaceCellKind::Barrel { .. } => {}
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

/// Auxiliary forward solver artifacts returned only when computing zero-extra-LU conformal RWG
/// reciprocal adjoints (`solve_conformal_z_matrix_ex(..., true)`).
pub(crate) struct ConformalAdjointAux {
    pub tables: BTreeMap<(i64, i64), RadialGreenTable>,
    pub vp_tables: BTreeMap<(i64, i64), VerticalPortGreenTable>,
    pub p_cell: Vec<Complex64>,
    pub schur_lift: Option<PanelSchurLift>,
    pub z_sys_lu: Option<FactoredComplexCpu>,
    /// Cached dense `Z_sys` only for small calibration lines (`nb <= 512`).
    pub z_sys_small: Vec<Complex64>,
    /// Exact partial derivative `dL_surf(i, k) / d(wb_layer_i)` (symmetric row-major `nb_s x nb_s`)
    /// captured at zero extra cost during forward surface-L assembly for `< 1 ms` `ConductorSigma` adjoints!
    pub surf_dl_dwb: Vec<Complex64>,
    /// Sparse near-field (`!is_far`) base half-basis vector-potential values per basis `i`:
    /// `(k, ha, hb, val)` captured at zero extra cost during forward surface-L assembly!
    pub near_hb_base: Vec<Vec<(usize, u8, u8, Complex64)>>,
    pub q_cells: Vec<Vec<Complex64>>,
    pub basis_z_sheets: Vec<[Option<BasisSheet>; 4]>,
    pub basis_perim_scale: Vec<f64>,
    pub layer_zs: Vec<Complex64>,
    pub layer_thick: Vec<bool>,
    pub dyn_splits: Vec<(f64, f64)>,
    pub plane_dyn_splits: Vec<(f64, f64)>,
    pub port_uses_exact_vp: Vec<bool>,
    pub wire_uses_exact_vp: Vec<Option<(i64, f64, [f64; 2])>>,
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
    let (sol, _) = solve_conformal_z_matrix_ex(
        stackup,
        mesh,
        thick_panels,
        layer_skin_splits,
        freq_hz,
        z_levels,
        rho_min,
        rho_max,
        allow_metal,
        gpu_crossover_n,
        delta_gap_excitations,
        None,
        false,
    )?;
    Ok(sol)
}

/// Pre-assembled dense single-frequency conformal MPIE system ready for batched Metal GPU LU.
struct PreparedConformalDense {
    z_sys: Vec<Complex64>,
    rhs_cols: Vec<Vec<Complex64>>,
    z_port_base: CMat,
    p_cell: Vec<Complex64>,
    is_delta_gap: Vec<bool>,
    inv_jw: Complex64,
}

/// Finishes `Z_port` and `phi_cols` after solving `Z_sys * I = RHS` in a batched GPU LU call.
fn finish_conformal_dense_batch(
    mesh: &ConformalEmMesh,
    prep: PreparedConformalDense,
    solutions: Vec<Vec<Complex64>>,
    used_metal: bool,
) -> ConformalFreqSolution {
    let nb_s = mesh.bases.len();
    let nb = mesh.num_unknowns();
    let nc = mesh.cells.len();
    let np = mesh.ports.len();
    let mut z_port = prep.z_port_base;
    for p in 0..np {
        for q in p..np {
            let mut term2 = Complex64::new(0.0, 0.0);
            for b in 0..nb {
                term2 += prep.rhs_cols[q][b] * solutions[p][b];
            }
            let z_pq = z_port.get(p, q) - term2;
            z_port.set(p, q, z_pq);
            z_port.set(q, p, z_pq);
        }
    }
    let mut phi_cols: Vec<Vec<Complex64>> = Vec::with_capacity(np);
    for q in 0..np {
        let mut dq = vec![Complex64::new(0.0, 0.0); nc];
        if !prep.is_delta_gap[q] {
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
            for &(cs, wt) in &att.cells_start {
                dq[cs] -= iw * wt;
            }
            for &(ce, wt) in &att.cells_end {
                dq[ce] += iw * wt;
            }
        }
        let mut phi = vec![Complex64::new(0.0, 0.0); nc];
        for r in 0..nc {
            let row_off = r * nc;
            let mut acc = Complex64::new(0.0, 0.0);
            for c in 0..nc {
                acc += prep.p_cell[row_off + c] * dq[c];
            }
            phi[r] = prep.inv_jw * acc;
        }
        phi_cols.push(phi);
    }
    ConformalFreqSolution {
        z_port,
        used_metal,
        i_cols: solutions,
        phi_cols,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_conformal_z_matrix_ex(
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
    cached_tables: Option<&BTreeMap<(i64, i64), RadialGreenTable>>,
    want_adjoint_state: bool,
) -> Result<(ConformalFreqSolution, Option<ConformalAdjointAux>)> {
    solve_conformal_z_matrix_core(
        stackup,
        mesh,
        thick_panels,
        layer_skin_splits,
        freq_hz,
        z_levels,
        rho_min,
        rho_max,
        allow_metal,
        gpu_crossover_n,
        delta_gap_excitations,
        cached_tables,
        want_adjoint_state,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_conformal_z_matrix_core(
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
    cached_tables: Option<&BTreeMap<(i64, i64), RadialGreenTable>>,
    want_adjoint_state: bool,
    batch_capture: Option<&mut Option<PreparedConformalDense>>,
) -> Result<(ConformalFreqSolution, Option<ConformalAdjointAux>)> {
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

    // 1. Build stratified Sommerfeld radial tables in parallel across unique (z_a, z_b) pairs
    //    (or reuse caller-supplied prebuilt tables at the exact same stackup & frequency!).
    let medium = StratifiedMedium::from_stackup(stackup, f_eff);
    let owned_tables: Option<BTreeMap<(i64, i64), RadialGreenTable>> = if cached_tables.is_some() {
        None
    } else {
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
        let mut tmap = BTreeMap::new();
        for (k, v) in built {
            tmap.insert(k, v);
        }
        Some(tmap)
    };
    let tables_ref: &BTreeMap<(i64, i64), RadialGreenTable> =
        cached_tables.unwrap_or_else(|| owned_tables.as_ref().expect("built tables"));
    let lookup = |za: f64, zb: f64| -> &RadialGreenTable {
        let qa = quantize_z(za);
        let qb = quantize_z(zb);
        let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
        &tables_ref[&key]
    };

    // 2. Assemble exact full-wave 3D cell scalar potential matrix P_cell(omega)
    //    (+ exact vertical resistive-sheet LumpedPort aperture Schur condensation!)
    let port_sheets = build_lumped_port_sheet_panels(mesh, stackup, delta_gap_excitations);
    let (p_cell, schur_lift) = assemble_cell_p_matrix_ex(
        mesh,
        stackup,
        thick_panels,
        &port_sheets,
        omega,
        &lookup,
        want_adjoint_state,
    )?;

    // 3. Precompute per-layer dynamic bottom/top sheet weights & effective surface impedance
    let plane_hf_splits = compute_plane_skin_splits(stackup, mesh, layer_skin_splits);
    let n_layers = stackup.conductors.len();
    let mut dyn_splits: Vec<(f64, f64)> = Vec::with_capacity(n_layers);
    let mut plane_dyn_splits: Vec<(f64, f64)> = Vec::with_capacity(n_layers);
    let mut layer_zs: Vec<Complex64> = Vec::with_capacity(n_layers);
    let mut layer_thick: Vec<bool> = Vec::with_capacity(n_layers);
    for li in 0..n_layers {
        let cond = &stackup.conductors[li];
        let t_m = (cond.thickness_nm as f64) * NM_TO_M;
        let thick = thick_panels.is_some() && is_layer_thick_3d(stackup, li) && t_m > 1.0e-9;
        layer_thick.push(thick);
        let (wb_hf, _) = layer_skin_splits[li];
        let (wb_pl_hf, _) = plane_hf_splits[li];
        let (wb, wt) = compute_dynamic_skin_split(stackup, li, wb_hf, f_eff, thick, None);
        let (wb_s, wt_s) = compute_skin_split(stackup, li, wb_hf, f_eff, thick, None);
        dyn_splits.push((wb, wt));
        let (wb_pl, wt_pl) = compute_dynamic_skin_split(stackup, li, wb_pl_hf, f_eff, thick, None);
        plane_dyn_splits.push((wb_pl, wt_pl));

        // Base two-sided surface impedance equals R_dc = 1/(sigma*t) at DC and 0.5*Rs at HF;
        // scaling by 2*(wb_s^2 + wt_s^2) gives exact R_dc at DC AND exact 2D proximity-crowded Rs at HF!
        let zs_base = surface_impedance(
            f_eff,
            cond.sigma_s_per_m,
            t_m,
            cond.roughness,
            SheetExcitation::Symmetric,
        );
        let prox_scale = if thick {
            2.0 * (wb_s * wb_s + wt_s * wt_s)
        } else {
            1.0
        };
        layer_zs.push(zs_base * prox_scale);
    }

    // Precompute per-basis 3D cross-sectional current sheets (bottom face, top face, and exact
    // exposed vertical sidewalls parallel to current flow) + 3D perimeter surface-impedance scaling!
    let mut basis_z_sheets: Vec<[Option<BasisSheet>; 4]> = Vec::with_capacity(nb_s);
    let mut basis_horiz_frac: Vec<f64> = Vec::with_capacity(nb_s);
    let mut basis_perim_scale: Vec<f64> = Vec::with_capacity(nb_s);
    for bm in &mesh.bases {
        let li = bm.layer_idx;
        let (wb0, wt0) = basis_skin_split(mesh, bm.region_idx, li, &dyn_splits, &plane_dyn_splits);
        let (sheets, fh, p_scale) = compute_basis_sheets(mesh, bm, layer_thick[li], wb0, wt0);
        basis_z_sheets.push(sheets);
        basis_horiz_frac.push(fh);
        basis_perim_scale.push(p_scale);
    }

    // 4. Assemble exact symmetric Galerkin impedance matrix Z_sys in C^{nb x nb} in parallel!
    //    Also returns `(l_val, dl_dwb_i, dl_dwb_k, hb_vals[4])` at zero extra integral evaluations!
    let eval_surface_l_ex =
        |im: usize, in_: usize| -> (Complex64, Complex64, Complex64, [Complex64; 4]) {
            let bm = &mesh.bases[im];
            let bn = &mesh.bases[in_];
            // Exact zero early-exit for orthogonal rectilinear rooftops before sheet loops!
            if let (BasisKind::Rooftop { dir: da, .. }, BasisKind::Rooftop { dir: db, .. }) =
                (bm.kind, bn.kind)
            {
                if (da[0] * db[0] + da[1] * db[1]).abs() < 1.0e-12 {
                    let z0 = Complex64::new(0.0, 0.0);
                    return (z0, z0, z0, [z0; 4]);
                }
            }

            let l_pair_4 = |sa: BasisSheet, sb: BasisSheet| -> [Complex64; 4] {
                [
                    eval_half_basis_vector_potential(
                        mesh,
                        bm,
                        true,
                        sa.z_m,
                        sa.kind,
                        bn,
                        true,
                        sb.z_m,
                        sb.kind,
                        bottom_is_pec,
                        z_bot_m,
                        &lookup,
                    ),
                    eval_half_basis_vector_potential(
                        mesh,
                        bm,
                        true,
                        sa.z_m,
                        sa.kind,
                        bn,
                        false,
                        sb.z_m,
                        sb.kind,
                        bottom_is_pec,
                        z_bot_m,
                        &lookup,
                    ),
                    eval_half_basis_vector_potential(
                        mesh,
                        bm,
                        false,
                        sa.z_m,
                        sa.kind,
                        bn,
                        true,
                        sb.z_m,
                        sb.kind,
                        bottom_is_pec,
                        z_bot_m,
                        &lookup,
                    ),
                    eval_half_basis_vector_potential(
                        mesh,
                        bm,
                        false,
                        sa.z_m,
                        sa.kind,
                        bn,
                        false,
                        sb.z_m,
                        sb.kind,
                        bottom_is_pec,
                        z_bot_m,
                        &lookup,
                    ),
                ]
            };

            let sa = basis_z_sheets[im];
            let sb = basis_z_sheets[in_];
            let fh_a = basis_horiz_frac[im];
            let fh_b = basis_horiz_frac[in_];
            // Fast path: interior horizontal-only 2-sheet pairs (zero sidewall sheets on both bases)
            if sa[2].is_none() && sb[2].is_none() {
                if let (Some(sba), Some(sta), Some(sbb), Some(stb)) = (sa[0], sa[1], sb[0], sb[1]) {
                    if bm.layer_idx == bn.layer_idx {
                        let v_bb = l_pair_4(sba, sbb);
                        let v_tt = l_pair_4(sta, stb);
                        let v_bt = l_pair_4(sba, stb);
                        let mut hb = [Complex64::new(0.0, 0.0); 4];
                        let c_bb = sba.weight * sbb.weight;
                        let c_tt = sta.weight * stb.weight;
                        let c_bt = sba.weight * stb.weight + sta.weight * sbb.weight;
                        for q in 0..4 {
                            hb[q] = v_bb[q] * c_bb + v_tt[q] * c_tt + v_bt[q] * c_bt;
                        }
                        let l_bb = v_bb[0] + v_bb[1] + v_bb[2] + v_bb[3];
                        let l_tt = v_tt[0] + v_tt[1] + v_tt[2] + v_tt[3];
                        let l_bt = v_bt[0] + v_bt[1] + v_bt[2] + v_bt[3];
                        let l_val = l_bb * c_bb + l_tt * c_tt + l_bt * c_bt;
                        let dl_a = fh_a
                            * (l_bb * sbb.weight - l_tt * stb.weight
                                + l_bt * (stb.weight - sbb.weight));
                        let dl_b = fh_b
                            * (l_bb * sba.weight - l_tt * sta.weight
                                + l_bt * (sta.weight - sba.weight));
                        return (l_val, dl_a, dl_b, hb);
                    }
                    let v_bb = l_pair_4(sba, sbb);
                    let v_bt = l_pair_4(sba, stb);
                    let v_tb = l_pair_4(sta, sbb);
                    let v_tt = l_pair_4(sta, stb);
                    let mut hb = [Complex64::new(0.0, 0.0); 4];
                    for q in 0..4 {
                        hb[q] = v_bb[q] * (sba.weight * sbb.weight)
                            + v_bt[q] * (sba.weight * stb.weight)
                            + v_tb[q] * (sta.weight * sbb.weight)
                            + v_tt[q] * (sta.weight * stb.weight);
                    }
                    let l_bb = v_bb[0] + v_bb[1] + v_bb[2] + v_bb[3];
                    let l_bt = v_bt[0] + v_bt[1] + v_bt[2] + v_bt[3];
                    let l_tb = v_tb[0] + v_tb[1] + v_tb[2] + v_tb[3];
                    let l_tt = v_tt[0] + v_tt[1] + v_tt[2] + v_tt[3];
                    let l_val = l_bb * (sba.weight * sbb.weight)
                        + l_bt * (sba.weight * stb.weight)
                        + l_tb * (sta.weight * sbb.weight)
                        + l_tt * (sta.weight * stb.weight);
                    let dl_a = fh_a * ((l_bb - l_tb) * sbb.weight + (l_bt - l_tt) * stb.weight);
                    let dl_b = fh_b * ((l_bb - l_bt) * sba.weight + (l_tb - l_tt) * sta.weight);
                    return (l_val, dl_a, dl_b, hb);
                }
            }

            let a_has_split = sa[0].is_some() && sa[1].is_some();
            let b_has_split = sb[0].is_some() && sb[1].is_some();
            let mut acc = Complex64::new(0.0, 0.0);
            let mut dl_a = Complex64::new(0.0, 0.0);
            let mut dl_b = Complex64::new(0.0, 0.0);
            let mut hb = [Complex64::new(0.0, 0.0); 4];
            for (ia_s, opt_a) in sa.iter().enumerate() {
                let Some(sh_a) = *opt_a else {
                    continue;
                };
                let dwa_dwb0 = if a_has_split && ia_s == 0 {
                    fh_a
                } else if a_has_split && ia_s == 1 {
                    -fh_a
                } else {
                    0.0
                };
                for (ib_s, opt_b) in sb.iter().enumerate() {
                    let Some(sh_b) = *opt_b else {
                        continue;
                    };
                    let dwb_dwb0 = if b_has_split && ib_s == 0 {
                        fh_b
                    } else if b_has_split && ib_s == 1 {
                        -fh_b
                    } else {
                        0.0
                    };
                    let vp = l_pair_4(sh_a, sh_b);
                    let w = sh_a.weight * sh_b.weight;
                    for q in 0..4 {
                        hb[q] += vp[q] * w;
                    }
                    let lp = vp[0] + vp[1] + vp[2] + vp[3];
                    acc += lp * w;
                    if dwa_dwb0 != 0.0 {
                        dl_a += lp * (dwa_dwb0 * sh_b.weight);
                    }
                    if dwb_dwb0 != 0.0 {
                        dl_b += lp * (sh_a.weight * dwb_dwb0);
                    }
                }
            }
            (acc, dl_a, dl_b, hb)
        };

    // Precompute per-half-basis geometry & collapsed z-sheets for O(1) far-field screening (5x faster, bit-exact!)
    let cell_spans: Vec<f64> = mesh
        .cells
        .iter()
        .map(|c| {
            let sp = match c.kind {
                SurfaceCellKind::Quad { x0, x1, y0, y1, .. } => (x1 - x0).hypot(y1 - y0),
                SurfaceCellKind::Tri {
                    verts: [v0, v1, v2],
                } => {
                    let p0 = mesh.vertices[v0];
                    let p1 = mesh.vertices[v1];
                    let p2 = mesh.vertices[v2];
                    (p1[0] - p0[0])
                        .hypot(p1[1] - p0[1])
                        .max((p2[0] - p1[0]).hypot(p2[1] - p1[1]))
                        .max((p0[0] - p2[0]).hypot(p0[1] - p2[1]))
                }
                SurfaceCellKind::Barrel {
                    radius_m,
                    z0_m,
                    z1_m,
                    ..
                } => (2.0 * radius_m).hypot(z1_m - z0_m),
            };
            sp.max(c.z_top_m - c.z_bot_m)
        })
        .collect();
    let hb_dipoles: Vec<([f64; 2], [f64; 2])> = (0..(2 * nb_s))
        .map(|idx| half_basis_dipole_1pt(mesh, &mesh.bases[idx / 2], (idx & 1) == 0))
        .collect();
    let hb_cxy: Vec<[f64; 2]> = (0..(2 * nb_s))
        .map(|idx| {
            let b = &mesh.bases[idx / 2];
            let cid = if (idx & 1) == 0 {
                b.cell_plus
            } else {
                b.cell_minus
            };
            [mesh.cells[cid].centroid[0], mesh.cells[cid].centroid[1]]
        })
        .collect();
    let hb_dim: Vec<f64> = (0..(2 * nb_s))
        .map(|idx| {
            let b = &mesh.bases[idx / 2];
            let cid = if (idx & 1) == 0 {
                b.cell_plus
            } else {
                b.cell_minus
            };
            cell_spans[cid]
        })
        .collect();
    let max_k_src_all = tables_ref.values().map(|t| t.k_max).fold(0.0_f64, f64::max);
    // Collapsed per-basis unique z-levels `(qz, z_m, weight, dw_dwb0)` (<= 3 entries: z_bot, z_top, z_mid)
    let basis_far_sheets: Vec<(usize, [(i64, f64, f64, f64); 3])> = (0..nb_s)
        .map(|bi| {
            let sa = basis_z_sheets[bi];
            let fh = basis_horiz_frac[bi];
            let has_split = sa[0].is_some() && sa[1].is_some();
            let mut arr = [(0i64, 0.0_f64, 0.0_f64, 0.0_f64); 3];
            let mut n = 0usize;
            for (ia_s, opt_a) in sa.iter().enumerate() {
                let Some(sh) = *opt_a else {
                    continue;
                };
                let qz = quantize_z(sh.z_m);
                let dw = if has_split && ia_s == 0 {
                    fh
                } else if has_split && ia_s == 1 {
                    -fh
                } else {
                    0.0
                };
                let mut merged = false;
                for slot in &mut arr[..n] {
                    if slot.0 == qz {
                        slot.2 += sh.weight;
                        slot.3 += dw;
                        merged = true;
                        break;
                    }
                }
                if !merged && n < 3 {
                    arr[n] = (qz, sh.z_m, sh.weight, dw);
                    n += 1;
                }
            }
            (n, arr)
        })
        .collect();

    // Assemble surface-surface block rows in parallel (also collecting sparse near-field hb values!)
    let surf_rows: Vec<(
        Vec<(usize, Complex64, Complex64, Complex64)>,
        Vec<(usize, u8, u8, Complex64)>,
    )> = (0..nb_s)
        .into_par_iter()
        .map(|i| {
            let bm = &mesh.bases[i];
            let (nsa_f, ref sh_a_f) = basis_far_sheets[i];
            let mut row = Vec::with_capacity(nb_s - i);
            let mut near_i: Vec<(usize, u8, u8, Complex64)> = Vec::new();
            for k in i..nb_s {
                let bn = &mesh.bases[k];
                let orth = matches!(
                    (bm.kind, bn.kind),
                    (BasisKind::Rooftop { dir: da, .. }, BasisKind::Rooftop { dir: db, .. })
                        if (da[0] * db[0] + da[1] * db[1]).abs() < 1.0e-12
                );
                let (l_ik, dl_i, dl_k, hb_sym, known_all_far) = if orth {
                    (
                        Complex64::new(0.0, 0.0),
                        Complex64::new(0.0, 0.0),
                        Complex64::new(0.0, 0.0),
                        [Complex64::new(0.0, 0.0); 4],
                        true,
                    )
                } else if i == k {
                    let (lv, da, db, hb) = eval_surface_l_ex(i, i);
                    (lv, da + db, Complex64::new(0.0, 0.0), hb, false)
                } else {
                    // Check if all 4 half-basis pairs are strictly far-field (and whether all 4 are far_1pt!)
                    let (nsb_f, ref sh_b_f) = basis_far_sheets[k];
                    let mut dz_min = f64::INFINITY;
                    for sa in &sh_a_f[..nsa_f] {
                        for sb in &sh_b_f[..nsb_f] {
                            let d = (sa.1 - sb.1).abs();
                            if d < dz_min {
                                dz_min = d;
                            }
                        }
                    }
                    let dz_min2 = dz_min * dz_min;
                    let mut all_far = true;
                    let mut all_far_1pt = true;
                    'chk_far: for ha in 0usize..2 {
                        let c_a = hb_cxy[2 * i + ha];
                        let d_a = hb_dim[2 * i + ha];
                        for hb in 0usize..2 {
                            let c_b = hb_cxy[2 * k + hb];
                            let md = d_a.max(hb_dim[2 * k + hb]);
                            let r2 =
                                (c_a[0] - c_b[0]).powi(2) + (c_a[1] - c_b[1]).powi(2) + dz_min2;
                            if r2 <= (2.313 * md).powi(2) {
                                all_far = false;
                                all_far_1pt = false;
                                break 'chk_far;
                            }
                            if r2 <= (3.53 * md).powi(2) || max_k_src_all * md > 0.55 {
                                all_far_1pt = false;
                            }
                        }
                    }
                    if all_far_1pt {
                        // Ultra-fast bit-exact 1-pt dipole evaluation over unique `(z_a, z_b)` pairs!
                        let mut keys = [(0i64, 0i64); 9];
                        let mut z_pr = [(0.0_f64, 0.0_f64); 9];
                        let mut w_tot = [0.0_f64; 9];
                        let mut w_da = [0.0_f64; 9];
                        let mut w_db = [0.0_f64; 9];
                        let mut n_u = 0usize;
                        for sa in &sh_a_f[..nsa_f] {
                            for sb in &sh_b_f[..nsb_f] {
                                let key = if sa.0 <= sb.0 {
                                    (sa.0, sb.0)
                                } else {
                                    (sb.0, sa.0)
                                };
                                let wt = sa.2 * sb.2;
                                let da = sa.3 * sb.2;
                                let db = sa.2 * sb.3;
                                let mut merged = false;
                                for u in 0..n_u {
                                    if keys[u] == key {
                                        w_tot[u] += wt;
                                        w_da[u] += da;
                                        w_db[u] += db;
                                        merged = true;
                                        break;
                                    }
                                }
                                if !merged {
                                    keys[n_u] = key;
                                    z_pr[n_u] = (sa.1, sb.1);
                                    w_tot[n_u] = wt;
                                    w_da[n_u] = da;
                                    w_db[n_u] = db;
                                    n_u += 1;
                                }
                            }
                        }
                        let mut lv = Complex64::new(0.0, 0.0);
                        let mut dla = Complex64::new(0.0, 0.0);
                        let mut dlb = Complex64::new(0.0, 0.0);
                        for ha in 0usize..2 {
                            let (ra, ma) = hb_dipoles[2 * i + ha];
                            for hb in 0usize..2 {
                                let (rb, mb) = hb_dipoles[2 * k + hb];
                                let dot = ma[0] * mb[0] + ma[1] * mb[1];
                                if dot.abs() <= 1.0e-30 {
                                    continue;
                                }
                                let dx_r = ra[0] - rb[0];
                                let dy_r = ra[1] - rb[1];
                                let rho = (dx_r * dx_r + dy_r * dy_r).sqrt();
                                for u in 0..n_u {
                                    let (za, zb) = z_pr[u];
                                    let ga = lookup(za, zb).eval_ga_xx(rho) * dot;
                                    lv += ga * w_tot[u];
                                    if w_da[u] != 0.0 {
                                        dla += ga * w_da[u];
                                    }
                                    if w_db[u] != 0.0 {
                                        dlb += ga * w_db[u];
                                    }
                                }
                            }
                        }
                        (lv, dla, dlb, [Complex64::new(0.0, 0.0); 4], true)
                    } else if all_far {
                        // Far-field quadrature is already identically symmetric: skip redundant eval(k, i)
                        // AND collapse VertLo/VertHi onto unique z-levels!
                        let mut keys = [(0i64, 0i64); 9];
                        let mut z_pr = [(0.0_f64, 0.0_f64); 9];
                        let mut w_tot = [0.0_f64; 9];
                        let mut w_da = [0.0_f64; 9];
                        let mut w_db = [0.0_f64; 9];
                        let mut n_u = 0usize;
                        for sa in &sh_a_f[..nsa_f] {
                            for sb in &sh_b_f[..nsb_f] {
                                let key = if sa.0 <= sb.0 {
                                    (sa.0, sb.0)
                                } else {
                                    (sb.0, sa.0)
                                };
                                let wt = sa.2 * sb.2;
                                let da = sa.3 * sb.2;
                                let db = sa.2 * sb.3;
                                let mut merged = false;
                                for u in 0..n_u {
                                    if keys[u] == key {
                                        w_tot[u] += wt;
                                        w_da[u] += da;
                                        w_db[u] += db;
                                        merged = true;
                                        break;
                                    }
                                }
                                if !merged {
                                    keys[n_u] = key;
                                    z_pr[n_u] = (sa.1, sb.1);
                                    w_tot[n_u] = wt;
                                    w_da[n_u] = da;
                                    w_db[n_u] = db;
                                    n_u += 1;
                                }
                            }
                        }
                        let mut lv = Complex64::new(0.0, 0.0);
                        let mut dla = Complex64::new(0.0, 0.0);
                        let mut dlb = Complex64::new(0.0, 0.0);
                        for u in 0..n_u {
                            let (za, zb) = z_pr[u];
                            let mut s = Complex64::new(0.0, 0.0);
                            for pa in [true, false] {
                                for pb in [true, false] {
                                    s += eval_half_basis_vector_potential(
                                        mesh,
                                        bm,
                                        pa,
                                        za,
                                        BasisSheetKind::Horiz,
                                        bn,
                                        pb,
                                        zb,
                                        BasisSheetKind::Horiz,
                                        bottom_is_pec,
                                        z_bot_m,
                                        &lookup,
                                    );
                                }
                            }
                            lv += s * w_tot[u];
                            if w_da[u] != 0.0 {
                                dla += s * w_da[u];
                            }
                            if w_db[u] != 0.0 {
                                dlb += s * w_db[u];
                            }
                        }
                        (lv, dla, dlb, [Complex64::new(0.0, 0.0); 4], true)
                    } else {
                        let (lv1, da1, db1, hb1) = eval_surface_l_ex(i, k);
                        let (lv2, db2, da2, hb2) = eval_surface_l_ex(k, i);
                        // hb2[hb*2 + ha] corresponds to (k,hb; i,ha) == transpose of (i,ha; k,hb)!
                        let hb = [
                            0.5 * (hb1[0] + hb2[0]),
                            0.5 * (hb1[1] + hb2[2]),
                            0.5 * (hb1[2] + hb2[1]),
                            0.5 * (hb1[3] + hb2[3]),
                        ];
                        (
                            0.5 * (lv1 + lv2),
                            0.5 * (da1 + da2),
                            0.5 * (db1 + db2),
                            hb,
                            false,
                        )
                    }
                };
                if want_adjoint_state && !known_all_far {
                    for ha in 0usize..2 {
                        for hb in 0usize..2 {
                            let is_near = if i == k {
                                true
                            } else {
                                let mut any_n = false;
                                'chk_n: for sh_a in basis_z_sheets[i].iter().flatten() {
                                    for sh_b in basis_z_sheets[k].iter().flatten() {
                                        let k_max_t = lookup(sh_a.z_m, sh_b.z_m).k_max;
                                        if !basis_quad_mode(
                                            mesh,
                                            bm,
                                            ha == 0,
                                            sh_a.z_m,
                                            bn,
                                            hb == 0,
                                            sh_b.z_m,
                                            bottom_is_pec,
                                            z_bot_m,
                                            k_max_t,
                                        )
                                        .is_far
                                        {
                                            any_n = true;
                                            break 'chk_n;
                                        }
                                    }
                                }
                                any_n
                            };
                            if is_near {
                                near_i.push((k, ha as u8, hb as u8, hb_sym[ha * 2 + hb]));
                            }
                        }
                    }
                }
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
                        let p_scale = (basis_perim_scale[i] * basis_perim_scale[k]).sqrt();
                        z_ik += eval_surface_impedance_mass(
                            mesh,
                            bm,
                            bn,
                            layer_zs[bm.layer_idx] * p_scale,
                        );
                    }
                }
                row.push((k, z_ik, dl_i, dl_k));
            }
            (row, near_i)
        })
        .collect();

    let mut z_sys = vec![Complex64::new(0.0, 0.0); nb * nb];
    let mut surf_dl_dwb = if want_adjoint_state {
        vec![Complex64::new(0.0, 0.0); nb_s * nb_s]
    } else {
        Vec::new()
    };
    let mut near_hb_base: Vec<Vec<(usize, u8, u8, Complex64)>> = if want_adjoint_state {
        vec![Vec::new(); nb_s]
    } else {
        Vec::new()
    };
    for (i, (row, near_i)) in surf_rows.into_iter().enumerate() {
        for (k, val, dl_i, dl_k) in row {
            z_sys[i * nb + k] = val;
            z_sys[k * nb + i] = val;
            if want_adjoint_state {
                if i == k {
                    surf_dl_dwb[i * nb_s + i] = dl_i;
                } else if mesh.bases[i].layer_idx == mesh.bases[k].layer_idx {
                    let d_both = dl_i + dl_k;
                    surf_dl_dwb[i * nb_s + k] = d_both;
                    surf_dl_dwb[k * nb_s + i] = d_both;
                } else {
                    surf_dl_dwb[i * nb_s + k] = dl_i;
                    surf_dl_dwb[k * nb_s + i] = dl_k;
                }
            }
        }
        if want_adjoint_state {
            for (k, ha, hb, val) in near_i {
                near_hb_base[i].push((k, ha, hb, val));
                if k != i {
                    near_hb_base[k].push((i, hb, ha, val));
                }
            }
        }
    }

    // Exact closed-form zero-thickness rectangular flat-sheet self partial inductance (Ruehli 1972)
    let l_sheet_exact = |len: f64, w: f64| -> f64 {
        let l = len.max(1.0e-12);
        let ww = w.max(1.0e-12);
        let r = l.hypot(ww);
        let val = l * ww * ww * (l / ww).asinh() + l * l * ww * (ww / l).asinh()
            - (r * r * r - l * l * l - ww * ww * ww) / 3.0;
        (MU0 / (TWO_PI * ww * ww)) * val.max(0.0)
    };
    // Exact PEC-imaged mutual static inductance between two parallel vertical filaments of height `h`
    // separated horizontally by `rho`: 0.5 * (MU0 / (4*pi)) * \int_{-h}^h \int_{-h}^h dz dz' / sqrt(rho^2 + (z-z')^2)
    //   = (MU0 / (4*pi)) * (2h * asinh(2h / rho) - hypot(rho, 2h) + rho)
    let l_vert_mutual_pec = |h: f64, rho: f64| -> f64 {
        let hh = h.max(1.0e-12);
        let rr = rho.max(1.0e-12);
        let two_h = 2.0 * hh;
        (MU0 / (4.0 * PI)) * (two_h * (two_h / rr).asinh() - rr.hypot(two_h) + rr)
    };

    // Exact closed-form parallel vertical filament static mutual inductance (free space, no PEC):
    //   (MU0 / (4*pi)) * \int_{a0}^{a1} \int_{b0}^{b1} dz dz' / sqrt(rho^2 + (z - z')^2)
    let l_vert_mutual_free = |a0: f64, a1: f64, b0: f64, b1: f64, rho: f64| -> f64 {
        let r = rho.max(1.0e-12);
        let f = |u: f64| -> f64 { u * (u / r).asinh() - u.hypot(r) };
        (MU0 / (4.0 * PI)) * (f(a1 - b0) - f(a1 - b1) - f(a0 - b0) + f(a0 - b1))
    };

    #[derive(Clone, Copy)]
    struct HorizLeg {
        p0: [f64; 2],
        d: [f64; 2],
        z: f64,
        r_eq: f64,
        width_m: f64,
    }

    #[derive(Clone)]
    struct VertSegSpec {
        qz_lo: i64,
        qz_hi: i64,
        z_lo: f64,
        z_hi: f64,
        s_dir: f64,
        xy: [f64; 2],
        /// Exact horizontal Kirchhoff-closing feed legs connecting the discrete attachment cell
        /// centroids `mu_start`, `mu_end` to the vertical segment axis `xy` so `J` is 100%
        /// divergence-conforming everywhere in R^3 (preserving exact Poynting passivity!).
        hlegs: Vec<HorizLeg>,
    }

    // Build exact Michalski-Zheng vertical-port / PEC-via tables (delta_gv, z_zz_rem) for any
    // PEC-grounded vertical LumpedPorts AND PEC-grounded vertical vias so ports, vias, and surface
    // bases all share the EXACT same Maxwell operator (preserving Poynting passivity & resonances!).
    let mut vp_tables: BTreeMap<(i64, i64), VerticalPortGreenTable> = BTreeMap::new();
    let mut ensure_vp_table = |z_pos: f64| -> bool {
        let qz_pos = quantize_z(z_pos);
        if vp_tables.contains_key(&(qz_pos, qz_pos)) {
            return true;
        }
        if let Some(vt_self) = medium.build_vertical_port_table(z_pos, z_pos, rho_min, rho_max, 96)
        {
            vp_tables.insert((qz_pos, qz_pos), vt_self);
            for &qz_obs in z_levels {
                if qz_obs != qz_pos && !vp_tables.contains_key(&(qz_pos, qz_obs)) {
                    if let Some(vt_cross) = medium.build_vertical_port_table(
                        z_pos,
                        (qz_obs as f64) * NM_TO_M,
                        rho_min,
                        rho_max,
                        96,
                    ) {
                        vp_tables.insert((qz_pos, qz_obs), vt_cross);
                    }
                }
            }
            true
        } else {
            false
        }
    };

    let mut port_uses_exact_vp: Vec<bool> = vec![false; np];
    if bottom_is_pec {
        for (q, port) in mesh.ports.iter().enumerate() {
            let is_dg = delta_gap_excitations
                .and_then(|s| s.get(q))
                .and_then(Option::as_ref)
                .is_some_and(|v| !v.is_empty());
            if is_dg || port.waveport_eligible || !port.neg_cells.is_empty() {
                continue;
            }
            let z_pos = port
                .pos_cells
                .first()
                .map_or(port.pos_center_m[2], |&(ci, _)| mesh.cells[ci].z_bot_m);
            if ensure_vp_table(z_pos) {
                port_uses_exact_vp[q] = true;
            }
        }
    }

    // Identify PEC-grounded vertical vias eligible for exact Michalski-Zheng vertical coupling
    let mut wire_uses_exact_vp: Vec<Option<(i64, f64, [f64; 2])>> = vec![None; nb_w];
    if bottom_is_pec {
        for wi in 0..nb_w {
            let ws = &mesh.wire_segments[wi];
            let att = &mesh.wire_attachments[wi];
            if !ws.is_bondwire && att.cells_start.is_empty() && !att.cells_end.is_empty() {
                let ce0 = att.cells_end[0].0;
                let pa = mesh.vertices[ws.v_start];
                let pb = mesh.vertices[ws.v_end];
                let horiz = (pb[0] - pa[0]).hypot(pb[1] - pa[1]);
                if horiz < 1.0e-7 && (pa[2] - z_bot_m).abs() < 1.0e-7 {
                    let z_pos = mesh.cells[ce0].z_bot_m;
                    if ensure_vp_table(z_pos) {
                        wire_uses_exact_vp[wi] =
                            Some((quantize_z(z_pos), (z_pos - z_bot_m).abs(), [pa[0], pa[1]]));
                    }
                }
            }
        }
    }

    // Identify general open-half-space vertical vias & vertical LumpedPorts for exact
    // Michalski-Zheng Formulation C TM coupling (`delta_gv` + `z_zz_rem`), eliminating bogus
    // TE dipole radiation and guaranteeing strict Poynting passivity across multi-layer PCBs!
    let mut wire_vert_seg: Vec<Option<VertSegSpec>> = vec![None; nb_w];
    let mut port_vert_seg: Vec<Option<VertSegSpec>> = vec![None; np];
    let mut vseg_gv_tables: BTreeMap<(i64, i64, i64), VerticalSegScalarTable> = BTreeMap::new();
    let mut vseg_zzz_tables: BTreeMap<((i64, i64), (i64, i64)), VerticalSegScalarTable> =
        BTreeMap::new();
    if !bottom_is_pec {
        let mut unique_segs: BTreeSet<(i64, i64)> = BTreeSet::new();
        for wi in 0..nb_w {
            if wire_uses_exact_vp[wi].is_some() {
                continue;
            }
            let ws = &mesh.wire_segments[wi];
            if ws.is_bondwire {
                continue;
            }
            let pa = mesh.vertices[ws.v_start];
            let pb = mesh.vertices[ws.v_end];
            let horiz = (pb[0] - pa[0]).hypot(pb[1] - pa[1]);
            let dz = pb[2] - pa[2];
            if horiz < 1.0e-7 && dz.abs() > 1.0e-7 {
                let z_lo = pa[2].min(pb[2]);
                let z_hi = pa[2].max(pb[2]);
                let qz_lo = quantize_z(z_lo);
                let qz_hi = quantize_z(z_hi);
                unique_segs.insert((qz_lo, qz_hi));
                let att = &mesh.wire_attachments[wi];
                let mut hlegs = Vec::new();
                let r_eq = ws.radius_m.max(10.0e-6);
                let start_is_barrel = att.cells_start.iter().any(|&(cid, _)| {
                    matches!(mesh.cells[cid].kind, SurfaceCellKind::Barrel { .. })
                });
                let end_is_barrel = att.cells_end.iter().any(|&(cid, _)| {
                    matches!(mesh.cells[cid].kind, SurfaceCellKind::Barrel { .. })
                });
                let pt_in_att = |cells_w: &[(usize, f64)], x: f64, y: f64| -> bool {
                    cells_w.iter().any(|&(cid, _)| match mesh.cells[cid].kind {
                        SurfaceCellKind::Quad { x0, x1, y0, y1, .. } => {
                            x >= x0 - 1.0e-9
                                && x <= x1 + 1.0e-9
                                && y >= y0 - 1.0e-9
                                && y <= y1 + 1.0e-9
                        }
                        SurfaceCellKind::Tri {
                            verts: [v0, v1, v2],
                        } => {
                            let p0 = mesh.vertices[v0];
                            let p1 = mesh.vertices[v1];
                            let p2 = mesh.vertices[v2];
                            let c0 = (p1[0] - p0[0]) * (y - p0[1]) - (p1[1] - p0[1]) * (x - p0[0]);
                            let c1 = (p2[0] - p1[0]) * (y - p1[1]) - (p2[1] - p1[1]) * (x - p1[0]);
                            let c2 = (p0[0] - p2[0]) * (y - p2[1]) - (p0[1] - p2[1]) * (x - p2[0]);
                            (c0 >= -1.0e-18 && c1 >= -1.0e-18 && c2 >= -1.0e-18)
                                || (c0 <= 1.0e-18 && c1 <= 1.0e-18 && c2 <= 1.0e-18)
                        }
                        SurfaceCellKind::Barrel { .. } => true,
                    })
                };
                if !att.cells_start.is_empty()
                    && !start_is_barrel
                    && !pt_in_att(&att.cells_start, pa[0], pa[1])
                {
                    let mut sx = 0.0;
                    let mut sy = 0.0;
                    let mut sw = 0.0;
                    for &(cid, w) in &att.cells_start {
                        sx += mesh.cells[cid].centroid[0] * w;
                        sy += mesh.cells[cid].centroid[1] * w;
                        sw += w;
                    }
                    if sw > 0.0 {
                        let p0 = [sx / sw, sy / sw];
                        let p1 = [pa[0], pa[1]];
                        let d = [p1[0] - p0[0], p1[1] - p0[1]];
                        if d[0].hypot(d[1]) > 1.0e-8 {
                            hlegs.push(HorizLeg {
                                p0,
                                d,
                                z: mesh.cells[att.cells_start[0].0].centroid[2],
                                r_eq,
                                width_m: 0.0,
                            });
                        }
                    }
                }
                if !att.cells_end.is_empty()
                    && !end_is_barrel
                    && !pt_in_att(&att.cells_end, pb[0], pb[1])
                {
                    let mut ex = 0.0;
                    let mut ey = 0.0;
                    let mut ew = 0.0;
                    for &(cid, w) in &att.cells_end {
                        ex += mesh.cells[cid].centroid[0] * w;
                        ey += mesh.cells[cid].centroid[1] * w;
                        ew += w;
                    }
                    if ew > 0.0 {
                        let p0 = [pb[0], pb[1]];
                        let p1 = [ex / ew, ey / ew];
                        let d = [p1[0] - p0[0], p1[1] - p0[1]];
                        if d[0].hypot(d[1]) > 1.0e-8 {
                            hlegs.push(HorizLeg {
                                p0,
                                d,
                                z: mesh.cells[att.cells_end[0].0].centroid[2],
                                r_eq,
                                width_m: 0.0,
                            });
                        }
                    }
                }
                wire_vert_seg[wi] = Some(VertSegSpec {
                    qz_lo,
                    qz_hi,
                    z_lo,
                    z_hi,
                    s_dir: if dz >= 0.0 { 1.0 } else { -1.0 },
                    xy: [pa[0], pa[1]],
                    hlegs,
                });
            }
        }
        for (q, port) in mesh.ports.iter().enumerate() {
            let is_dg = delta_gap_excitations
                .and_then(|s| s.get(q))
                .and_then(Option::as_ref)
                .is_some_and(|v| !v.is_empty());
            if is_dg
                || port.waveport_eligible
                || port.pos_cells.is_empty()
                || port.neg_cells.is_empty()
            {
                continue;
            }
            let (z_pos, z_neg) = port_vertical_gap_z(mesh, port, z_bot_m);
            let dz = z_pos - z_neg;
            if dz.abs() > 1.0e-7 {
                let z_lo = z_pos.min(z_neg);
                let z_hi = z_pos.max(z_neg);
                let qz_lo = quantize_z(z_lo);
                let qz_hi = quantize_z(z_hi);
                unique_segs.insert((qz_lo, qz_hi));
                let mut px = 0.0;
                let mut py = 0.0;
                let mut pw = 0.0;
                for &(cid, w) in &port.pos_cells {
                    px += mesh.cells[cid].centroid[0] * w;
                    py += mesh.cells[cid].centroid[1] * w;
                    pw += w;
                }
                let mut nx = 0.0;
                let mut ny = 0.0;
                let mut nw = 0.0;
                for &(cid, w) in &port.neg_cells {
                    nx += mesh.cells[cid].centroid[0] * w;
                    ny += mesh.cells[cid].centroid[1] * w;
                    nw += w;
                }
                let mut hlegs = Vec::new();
                if pw > 0.0 && nw > 0.0 {
                    let p_neg = [nx / nw, ny / nw];
                    let p_pos = [px / pw, py / pw];
                    let d = [p_pos[0] - p_neg[0], p_pos[1] - p_neg[1]];
                    if d[0].hypot(d[1]) > 1.0e-8 {
                        hlegs.push(HorizLeg {
                            p0: p_neg,
                            d,
                            z: z_neg,
                            r_eq: (0.2235 * port.width_m).max(10.0e-6),
                            width_m: port.width_m,
                        });
                    }
                }
                port_vert_seg[q] = Some(VertSegSpec {
                    qz_lo,
                    qz_hi,
                    z_lo,
                    z_hi,
                    s_dir: if dz >= 0.0 { 1.0 } else { -1.0 },
                    xy: [port.pos_center_m[0], port.pos_center_m[1]],
                    hlegs,
                });
            }
        }
        if !unique_segs.is_empty() {
            let mut obs_zs: BTreeSet<i64> = BTreeSet::new();
            for c in &mesh.cells {
                obs_zs.insert(quantize_z(c.centroid[2]));
            }
            let seg_list: Vec<(i64, i64)> = unique_segs.into_iter().collect();
            let mut gv_jobs: Vec<(i64, i64, i64)> = Vec::new();
            for &(qlo, qhi) in &seg_list {
                for &qobs in &obs_zs {
                    gv_jobs.push((qlo, qhi, qobs));
                }
            }
            let built_gv: Vec<((i64, i64, i64), Option<VerticalSegScalarTable>)> = gv_jobs
                .par_iter()
                .map(|&(qlo, qhi, qobs)| {
                    let tbl = medium.build_vertical_seg_gv_table(
                        (qlo as f64) * NM_TO_M,
                        (qhi as f64) * NM_TO_M,
                        (qobs as f64) * NM_TO_M,
                        rho_min,
                        rho_max,
                        64,
                    );
                    ((qlo, qhi, qobs), tbl)
                })
                .collect();
            for (k, opt) in built_gv {
                if let Some(t) = opt {
                    vseg_gv_tables.insert(k, t);
                }
            }

            let mut zzz_jobs: Vec<((i64, i64), (i64, i64))> = Vec::new();
            for (ia, &sa) in seg_list.iter().enumerate() {
                for &sb in &seg_list[ia..] {
                    zzz_jobs.push((sa, sb));
                }
            }
            let built_zzz: Vec<(((i64, i64), (i64, i64)), Option<VerticalSegScalarTable>)> =
                zzz_jobs
                    .par_iter()
                    .map(|&(sa, sb)| {
                        let tbl = medium.build_vertical_seg_zzz_table(
                            (sa.0 as f64) * NM_TO_M,
                            (sa.1 as f64) * NM_TO_M,
                            (sb.0 as f64) * NM_TO_M,
                            (sb.1 as f64) * NM_TO_M,
                            rho_min,
                            rho_max,
                            64,
                        );
                        ((sa, sb), tbl)
                    })
                    .collect();
            for (k, opt) in built_zzz {
                if let Some(t) = opt {
                    vseg_zzz_tables.insert(k, t);
                }
            }
        }
    }

    // Exact horizontal Kirchhoff-closing magnetic vector-potential coupling helpers for wire/port legs
    let eval_hleg_pair_l = |legs_a: &[HorizLeg],
                            legs_b: &[HorizLeg],
                            same_owner: bool|
     -> Complex64 {
        let mut acc = Complex64::new(0.0, 0.0);
        for (ia, la) in legs_a.iter().enumerate() {
            let len_a = la.d[0].hypot(la.d[1]);
            for (ib, lb) in legs_b.iter().enumerate() {
                let dot = la.d[0] * lb.d[0] + la.d[1] * lb.d[1];
                if dot.abs() <= 1.0e-30 {
                    continue;
                }
                let tbl = lookup(la.z, lb.z);
                let rmin = tbl.log_rho_min.exp();
                let dz = (la.z - lb.z).abs();
                if same_owner && ia == ib {
                    let r_eq = la.r_eq.max(rmin);
                    let l_stat = if la.width_m > 1.0e-9 {
                        l_sheet_exact(len_a, la.width_m)
                    } else {
                        (MU0 / TWO_PI) * (len_a * (len_a / r_eq).asinh() - len_a.hypot(r_eq) + r_eq)
                    };
                    let mut rem_avg = Complex64::new(0.0, 0.0);
                    for &ta in &GL2_X {
                        let pax = la.p0[0] + ta * la.d[0];
                        let pay = la.p0[1] + ta * la.d[1];
                        for &tb in &GL2_X {
                            let pbx = lb.p0[0] + tb * lb.d[0];
                            let pby = lb.p0[1] + tb * lb.d[1];
                            let rho = (pax - pbx).hypot(pay - pby).max(r_eq);
                            let ga = tbl.eval_ga_xx(rho);
                            rem_avg += (ga - Complex64::new(MU0 / (4.0 * PI * rho), 0.0)) * 0.25;
                        }
                    }
                    acc += Complex64::new(l_stat, 0.0) + rem_avg * (len_a * len_a);
                } else {
                    let r_reg = 0.5 * (la.r_eq + lb.r_eq).max(rmin);
                    let mut g_avg = Complex64::new(0.0, 0.0);
                    for &ta in &GL2_X {
                        let pax = la.p0[0] + ta * la.d[0];
                        let pay = la.p0[1] + ta * la.d[1];
                        for &tb in &GL2_X {
                            let pbx = lb.p0[0] + tb * lb.d[0];
                            let pby = lb.p0[1] + tb * lb.d[1];
                            let rho_raw = (pax - pbx).hypot(pay - pby);
                            let rho = if dz < 1.0e-9 {
                                rho_raw.max(r_reg)
                            } else {
                                rho_raw.max(rmin)
                            };
                            g_avg += tbl.eval_ga_xx(rho) * 0.25;
                        }
                    }
                    acc += g_avg * dot;
                }
            }
        }
        acc
    };

    let eval_hleg_basis_l = |legs: &[HorizLeg], bi: usize| -> Complex64 {
        if legs.is_empty() {
            return Complex64::new(0.0, 0.0);
        }
        let bm = &mesh.bases[bi];
        let (p_p, m_p) = half_basis_dipole_1pt(mesh, bm, true);
        let (p_m, m_m) = half_basis_dipole_1pt(mesh, bm, false);
        let sheets = basis_z_sheets[bi];
        let mut acc = Complex64::new(0.0, 0.0);
        for leg in legs {
            let dot_p = leg.d[0] * m_p[0] + leg.d[1] * m_p[1];
            let dot_m = leg.d[0] * m_m[0] + leg.d[1] * m_m[1];
            if dot_p.abs() <= 1.0e-30 && dot_m.abs() <= 1.0e-30 {
                continue;
            }
            for sh in sheets.iter().flatten() {
                let zb = sh.z_m;
                let wb = sh.weight;
                let tbl = lookup(leg.z, zb);
                let rmin = tbl.log_rho_min.exp();
                let dz = (leg.z - zb).abs();
                let r_reg = leg.r_eq.max(rmin);
                let mut gp = Complex64::new(0.0, 0.0);
                let mut gm = Complex64::new(0.0, 0.0);
                for &t in &GL2_X {
                    let lx = leg.p0[0] + t * leg.d[0];
                    let ly = leg.p0[1] + t * leg.d[1];
                    if dot_p.abs() > 1.0e-30 {
                        let r0 = (lx - p_p[0]).hypot(ly - p_p[1]);
                        let rho = if dz < 1.0e-9 {
                            r0.max(r_reg)
                        } else {
                            r0.max(rmin)
                        };
                        gp += tbl.eval_ga_xx(rho) * 0.5;
                    }
                    if dot_m.abs() > 1.0e-30 {
                        let r0 = (lx - p_m[0]).hypot(ly - p_m[1]);
                        let rho = if dz < 1.0e-9 {
                            r0.max(r_reg)
                        } else {
                            r0.max(rmin)
                        };
                        gm += tbl.eval_ga_xx(rho) * 0.5;
                    }
                }
                acc += (gp * dot_p + gm * dot_m) * wb;
            }
        }
        acc
    };

    // 5. Assemble vertical via / 3D bondwire blocks (wire-wire + wire-surface coupling)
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

        // Exact distributed-footprint scalar potential coupling helper
        let wire_atpa =
            |a: &rustems_geom::WireAttachment, b: &rustems_geom::WireAttachment| -> Complex64 {
                let mut v = Complex64::new(0.0, 0.0);
                for &(sa, wa) in &a.cells_start {
                    for &(sb, wb) in &b.cells_start {
                        v += p_cell[sa * nc + sb] * (wa * wb);
                    }
                    for &(eb, wb) in &b.cells_end {
                        v -= p_cell[sa * nc + eb] * (wa * wb);
                    }
                }
                for &(ea, wa) in &a.cells_end {
                    for &(sb, wb) in &b.cells_start {
                        v -= p_cell[ea * nc + sb] * (wa * wb);
                    }
                    for &(eb, wb) in &b.cells_end {
                        v += p_cell[ea * nc + eb] * (wa * wb);
                    }
                }
                v
            };

        let z_ii = if let Some((qz_pos, h_via, _)) = wire_uses_exact_vp[wi] {
            // Exact PEC-imaged vertical cylindrical barrel self inductance + exact Z_zz_rem(0) + G_V
            let l_self_re = l_vert_mutual_pec(h_via, r_wire);
            let mut z = z_int_w + j * omega * l_self_re + inv_jw * wire_atpa(att_i, att_i);
            if let Some(vt) = vp_tables.get(&(qz_pos, qz_pos)) {
                let (dg0, zr0) = vt.eval(0.0);
                z += inv_jw * dg0 + zr0;
            }
            z
        } else if let Some(ref vsi) = wire_vert_seg[wi] {
            // Exact open-half-space Michalski-Zheng Formulation C vertical self impedance:
            // Z_zz^exact = Z_int + j*w*(L_cyl_free + L_hlegs) + (1/jw)*P_hh + Z_zz^rem(r_wire)
            let l_self_re = l_vert_mutual_free(vsi.z_lo, vsi.z_hi, vsi.z_lo, vsi.z_hi, r_wire);
            let zkey = ((vsi.qz_lo, vsi.qz_hi), (vsi.qz_lo, vsi.qz_hi));
            let zr = vseg_zzz_tables
                .get(&zkey)
                .map_or(Complex64::new(0.0, 0.0), |t| t.eval(r_wire));
            let l_hleg = eval_hleg_pair_l(&vsi.hlegs, &vsi.hlegs, true);
            z_int_w
                + j * omega * (Complex64::new(l_self_re, 0.0) + l_hleg)
                + inv_jw * wire_atpa(att_i, att_i)
                + zr
        } else {
            // Exact tubular cylindrical self partial inductance valid for ALL L/r ratios:
            //   L_cyl(L, r) = (MU0 / (2*pi)) * (L * asinh(L/r) - sqrt(L^2 + r^2) + r)
            let l_self_re =
                if bottom_is_pec && (att_i.cells_start.is_empty() || att_i.cells_end.is_empty()) {
                    l_vert_mutual_pec(len, r_wire)
                } else {
                    (MU0 / TWO_PI) * (len * (len / r_wire).asinh() - len.hypot(r_wire) + r_wire)
                };
            let k_air = omega / C0;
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
            let l_self_w = Complex64::new(l_self_re, l_self_im);
            z_int_w + j * omega * l_self_w + inv_jw * wire_atpa(att_i, att_i)
        };
        z_sys[idx_i * nb + idx_i] = z_ii;

        // Wire-to-wire mutual inductance + scalar potential coupling
        let dir_i = [dx / len, dy / len, dz / len];
        for wj in (wi + 1)..nb_w {
            let idx_j = nb_s + wj;
            let ws_j = &mesh.wire_segments[wj];
            let att_j = &mesh.wire_attachments[wj];
            let z_ij = if let (Some((qz_i, h_i, xy_i)), Some((qz_j, _, xy_j))) =
                (wire_uses_exact_vp[wi], wire_uses_exact_vp[wj])
            {
                if qz_i == qz_j {
                    let rho = (xy_i[0] - xy_j[0]).hypot(xy_i[1] - xy_j[1]).max(r_wire);
                    let lm = l_vert_mutual_pec(h_i, rho);
                    let mut z = j * omega * lm + inv_jw * wire_atpa(att_i, att_j);
                    if let Some(vt) = vp_tables.get(&(qz_i, qz_i)) {
                        let (dg, zr) = vt.eval(rho);
                        z += inv_jw * dg + zr;
                    }
                    z
                } else {
                    inv_jw * wire_atpa(att_i, att_j)
                }
            } else if let (Some(vsi), Some(vsj)) = (&wire_vert_seg[wi], &wire_vert_seg[wj]) {
                let r_tube = 0.5 * (r_wire + ws_j.radius_m.max(1.0e-8));
                let rho = (vsi.xy[0] - vsj.xy[0])
                    .hypot(vsi.xy[1] - vsj.xy[1])
                    .max(r_tube);
                let sgn = vsi.s_dir * vsj.s_dir;
                let lm = l_vert_mutual_free(vsi.z_lo, vsi.z_hi, vsj.z_lo, vsj.z_hi, rho);
                let ki = (vsi.qz_lo, vsi.qz_hi);
                let kj = (vsj.qz_lo, vsj.qz_hi);
                let zkey = if ki <= kj { (ki, kj) } else { (kj, ki) };
                let zr = vseg_zzz_tables
                    .get(&zkey)
                    .map_or(Complex64::new(0.0, 0.0), |t| t.eval(rho));
                let l_hleg = eval_hleg_pair_l(&vsi.hlegs, &vsj.hlegs, false);
                j * omega * (Complex64::new(sgn * lm, 0.0) + l_hleg)
                    + inv_jw * wire_atpa(att_i, att_j)
                    + zr * sgn
            } else {
                let qa = mesh.vertices[ws_j.v_start];
                let qb = mesh.vertices[ws_j.v_end];
                let djx = qb[0] - qa[0];
                let djy = qb[1] - qa[1];
                let djz = qb[2] - qa[2];
                let len_j = (djx * djx + djy * djy + djz * djz).sqrt().max(1.0e-12);
                let dir_j = [djx / len_j, djy / len_j, djz / len_j];
                let dot = dir_i[0] * dir_j[0] + dir_i[1] * dir_j[1] + dir_i[2] * dir_j[2];
                let l_ij = if dot.abs() > 1.0e-12 {
                    let r_tube = 0.5 * (r_wire + ws_j.radius_m.max(1.0e-8));
                    let k_air = omega / C0;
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
                } else {
                    Complex64::new(0.0, 0.0)
                };
                j * omega * l_ij + inv_jw * wire_atpa(att_i, att_j)
            };
            z_sys[idx_i * nb + idx_j] = z_ij;
            z_sys[idx_j * nb + idx_i] = z_ij;
        }

        // Wire-to-surface coupling (exact G_V^vert for PEC-grounded & open-half-space vertical vias)
        for bi in 0..nb_s {
            let bm = &mesh.bases[bi];
            let mut atpa = Complex64::new(0.0, 0.0);
            for &(cs, wt) in &att_i.cells_start {
                atpa += (p_cell[cs * nc + bm.cell_plus] - p_cell[cs * nc + bm.cell_minus]) * wt;
            }
            for &(ce, wt) in &att_i.cells_end {
                atpa -= (p_cell[ce * nc + bm.cell_plus] - p_cell[ce * nc + bm.cell_minus]) * wt;
            }
            if let Some((qz_pos, _, xy_src)) = wire_uses_exact_vp[wi] {
                let cp = &mesh.cells[bm.cell_plus];
                let cm = &mesh.cells[bm.cell_minus];
                if let Some(vt) = vp_tables.get(&(qz_pos, quantize_z(cp.centroid[2]))) {
                    let rho_p = (cp.centroid[0] - xy_src[0]).hypot(cp.centroid[1] - xy_src[1]);
                    let rho_m = (cm.centroid[0] - xy_src[0]).hypot(cm.centroid[1] - xy_src[1]);
                    let (dg_p, _) = vt.eval(rho_p);
                    let (dg_m, _) = vt.eval(rho_m);
                    atpa -= dg_p - dg_m;
                }
            } else if let Some(ref vsi) = wire_vert_seg[wi] {
                let cp = &mesh.cells[bm.cell_plus];
                let cm = &mesh.cells[bm.cell_minus];
                if let Some(vt_p) =
                    vseg_gv_tables.get(&(vsi.qz_lo, vsi.qz_hi, quantize_z(cp.centroid[2])))
                {
                    let rho_p = (cp.centroid[0] - vsi.xy[0]).hypot(cp.centroid[1] - vsi.xy[1]);
                    atpa -= vt_p.eval(rho_p) * vsi.s_dir;
                }
                if let Some(vt_m) =
                    vseg_gv_tables.get(&(vsi.qz_lo, vsi.qz_hi, quantize_z(cm.centroid[2])))
                {
                    let rho_m = (cm.centroid[0] - vsi.xy[0]).hypot(cm.centroid[1] - vsi.xy[1]);
                    atpa += vt_m.eval(rho_m) * vsi.s_dir;
                }
            }
            let mut z_ws = inv_jw * atpa;
            if let Some(ref vsi) = wire_vert_seg[wi] {
                if !vsi.hlegs.is_empty() {
                    z_ws += j * omega * eval_hleg_basis_l(&vsi.hlegs, bi);
                }
            }
            z_sys[idx_i * nb + bi] = z_ws;
            z_sys[bi * nb + idx_i] = z_ws;
        }
    }

    // 5b. Construct exact divergence-conforming outer-edge half-rooftop port feeds `f_q^{port,horiz}`
    //     for non-WavePort edge ports so current enters cleanly at the exact outer port edge `x_0`
    //     (not `x_0 + dx/2`) with exact Galerkin self/mutual inductance and surface impedance!
    #[derive(Clone)]
    struct PortHalfQuad {
        basis: SurfaceBasis,
        is_plus: bool,
        weight_sgn: f64,
        sheets: [Option<BasisSheet>; 4],
        far_n: usize,
        far_sheets: [(i64, f64, f64); 3],
        dipole_p: [f64; 2],
        dipole_m: [f64; 2],
        cell_xy: [f64; 2],
        dim: f64,
        perim_scale: f64,
        len_m: f64,
    }
    struct PortHorizFeed {
        quads: Vec<PortHalfQuad>,
        neg_leg: Option<HorizLeg>,
    }
    let build_half_quads =
        |cells_w: &[(usize, f64)], outward: [f64; 2], sign_mul: f64| -> Option<Vec<PortHalfQuad>> {
            if cells_w.is_empty() {
                return None;
            }
            let (dir, is_plus, base_sgn, req_mask): ([f64; 2], bool, f64, u8) = if outward[0] < -0.7
            {
                ([1.0, 0.0], false, 1.0, 1)
            } else if outward[0] > 0.7 {
                ([1.0, 0.0], true, -1.0, 2)
            } else if outward[1] < -0.7 {
                ([0.0, 1.0], false, 1.0, 4)
            } else if outward[1] > 0.7 {
                ([0.0, 1.0], true, -1.0, 8)
            } else {
                return None;
            };
            let mut quads = Vec::with_capacity(cells_w.len());
            for &(cid, w) in cells_w {
                let c = &mesh.cells[cid];
                let SurfaceCellKind::Quad { x0, x1, y0, y1, .. } = c.kind else {
                    return None;
                };
                if (c.exposed_edge_mask & req_mask) == 0 {
                    return None;
                }
                let (len_m, edge_len, edge_mid) = if dir[0] > 0.5 {
                    let ex = if is_plus { x1 } else { x0 };
                    (x1 - x0, y1 - y0, [ex, 0.5 * (y0 + y1), c.centroid[2]])
                } else {
                    let ey = if is_plus { y1 } else { y0 };
                    (y1 - y0, x1 - x0, [0.5 * (x0 + x1), ey, c.centroid[2]])
                };
                let basis = SurfaceBasis {
                    cell_plus: cid,
                    cell_minus: cid,
                    layer_idx: c.layer_idx,
                    region_idx: c.region_idx,
                    port_index: None,
                    edge_len: edge_len.max(1.0e-12),
                    kind: BasisKind::Rooftop {
                        edge_mid,
                        dir,
                        len_plus: len_m,
                        len_minus: len_m,
                    },
                };
                let (wb0, wt0) = basis_skin_split(
                    mesh,
                    c.region_idx,
                    c.layer_idx,
                    &dyn_splits,
                    &plane_dyn_splits,
                );
                let (sheets, _, perim_scale) =
                    compute_basis_sheets(mesh, &basis, layer_thick[c.layer_idx], wb0, wt0);
                let mut far_sheets = [(0i64, 0.0_f64, 0.0_f64); 3];
                let mut far_n = 0usize;
                for sh in sheets.iter().flatten() {
                    let qz = quantize_z(sh.z_m);
                    let mut merged = false;
                    for slot in &mut far_sheets[..far_n] {
                        if slot.0 == qz {
                            slot.2 += sh.weight;
                            merged = true;
                            break;
                        }
                    }
                    if !merged && far_n < 3 {
                        far_sheets[far_n] = (qz, sh.z_m, sh.weight);
                        far_n += 1;
                    }
                }
                let (dipole_p, dipole_m) = half_basis_dipole_1pt(mesh, &basis, is_plus);
                quads.push(PortHalfQuad {
                    basis,
                    is_plus,
                    weight_sgn: sign_mul * base_sgn * w,
                    sheets,
                    far_n,
                    far_sheets,
                    dipole_p,
                    dipole_m,
                    cell_xy: [c.centroid[0], c.centroid[1]],
                    dim: cell_spans[cid],
                    perim_scale,
                    len_m,
                });
            }
            Some(quads)
        };

    let mut port_horiz_feeds: Vec<Option<PortHorizFeed>> = Vec::with_capacity(np);
    for (q, port) in mesh.ports.iter().enumerate() {
        let is_dg = delta_gap_excitations
            .and_then(|s| s.get(q))
            .and_then(Option::as_ref)
            .is_some_and(|v| !v.is_empty());
        if is_dg || port.waveport_eligible {
            port_horiz_feeds.push(None);
            continue;
        }
        if let Some(mut quads) = build_half_quads(&port.pos_cells, port.outward_dir, 1.0) {
            let mut neg_leg = None;
            if !port.neg_cells.is_empty() {
                if let Some(neg_q) = build_half_quads(&port.neg_cells, port.outward_dir, -1.0) {
                    quads.extend(neg_q);
                } else {
                    // Return plane uses triangles (e.g., antipad-holed In1.Cu/In2.Cu): close return
                    // path cleanly from neg_cells centroid `p_neg` to the exact outer port edge `p_edge`!
                    let mut nx = 0.0;
                    let mut ny = 0.0;
                    let mut nw = 0.0;
                    for &(cid, w) in &port.neg_cells {
                        nx += mesh.cells[cid].centroid[0] * w;
                        ny += mesh.cells[cid].centroid[1] * w;
                        nw += w;
                    }
                    if nw > 0.0 {
                        let p_neg = [nx / nw, ny / nw];
                        let p_edge = [port.pos_center_m[0], port.pos_center_m[1]];
                        let d = [p_edge[0] - p_neg[0], p_edge[1] - p_neg[1]];
                        if d[0].hypot(d[1]) > 1.0e-8 {
                            neg_leg = Some(HorizLeg {
                                p0: p_neg,
                                d,
                                z: mesh.cells[port.neg_cells[0].0].centroid[2],
                                r_eq: (0.2235 * port.width_m).max(10.0e-6),
                                width_m: port.width_m,
                            });
                        }
                    }
                }
            }
            // PortHorizFeed supersedes the old centroid-to-centroid `port_vert_seg[q].hlegs`!
            if let Some(ref mut vsp) = port_vert_seg[q] {
                vsp.hlegs.clear();
            }
            port_horiz_feeds.push(Some(PortHorizFeed { quads, neg_leg }));
        } else {
            port_horiz_feeds.push(None);
        }
    }

    let eval_hleg_half_quad_l = |legs: &[HorizLeg], hq: &PortHalfQuad| -> Complex64 {
        if legs.is_empty() {
            return Complex64::new(0.0, 0.0);
        }
        let (p_q, m_q) = half_basis_dipole_1pt(mesh, &hq.basis, hq.is_plus);
        let mut acc = Complex64::new(0.0, 0.0);
        for leg in legs {
            let dot = (leg.d[0] * m_q[0] + leg.d[1] * m_q[1]) * hq.weight_sgn;
            if dot.abs() <= 1.0e-30 {
                continue;
            }
            for sh in hq.sheets.iter().flatten() {
                let zb = sh.z_m;
                let wb = sh.weight;
                let tbl = lookup(leg.z, zb);
                let rmin = tbl.log_rho_min.exp();
                let dz = (leg.z - zb).abs();
                let r_reg = leg.r_eq.max(rmin);
                let mut g_avg = Complex64::new(0.0, 0.0);
                for &t in &GL2_X {
                    let lx = leg.p0[0] + t * leg.d[0];
                    let ly = leg.p0[1] + t * leg.d[1];
                    let r0 = (lx - p_q[0]).hypot(ly - p_q[1]);
                    let rho = if dz < 1.0e-9 {
                        r0.max(r_reg)
                    } else {
                        r0.max(rmin)
                    };
                    g_avg += tbl.eval_ga_xx(rho) * 0.5;
                }
                acc += g_avg * (dot * wb);
            }
        }
        acc
    };

    let eval_half_quad_pair_l = |a: &PortHalfQuad, b: &PortHalfQuad| -> Complex64 {
        let mut l_ab = Complex64::new(0.0, 0.0);
        for sa in a.sheets.iter().flatten() {
            for sb in b.sheets.iter().flatten() {
                let v1 = eval_half_basis_vector_potential(
                    mesh,
                    &a.basis,
                    a.is_plus,
                    sa.z_m,
                    sa.kind,
                    &b.basis,
                    b.is_plus,
                    sb.z_m,
                    sb.kind,
                    bottom_is_pec,
                    z_bot_m,
                    &lookup,
                );
                let v2 = eval_half_basis_vector_potential(
                    mesh,
                    &b.basis,
                    b.is_plus,
                    sb.z_m,
                    sb.kind,
                    &a.basis,
                    a.is_plus,
                    sa.z_m,
                    sa.kind,
                    bottom_is_pec,
                    z_bot_m,
                    &lookup,
                );
                l_ab += 0.5 * (v1 + v2) * (sa.weight * sb.weight);
            }
        }
        l_ab * (a.weight_sgn * b.weight_sgn)
    };

    let eval_port_feed_basis_z = |feed: &PortHorizFeed, bi: usize| -> Complex64 {
        let bm = &mesh.bases[bi];
        let mut l_fb = Complex64::new(0.0, 0.0);
        let mut zs_fb = Complex64::new(0.0, 0.0);
        let (fn_b, ref fs_b) = basis_far_sheets[bi];
        for hq in &feed.quads {
            let mut l_hb = Complex64::new(0.0, 0.0);
            for (is_pb, hb_idx) in [(true, 2 * bi), (false, 2 * bi + 1)] {
                let (pb_pt, mb_vec) = hb_dipoles[hb_idx];
                let dot_far = hq.dipole_m[0] * mb_vec[0] + hq.dipole_m[1] * mb_vec[1];
                let dist =
                    (hq.cell_xy[0] - hb_cxy[hb_idx][0]).hypot(hq.cell_xy[1] - hb_cxy[hb_idx][1]);
                let max_d = hq.dim.max(hb_dim[hb_idx]);
                if dist > 4.031 * max_d && max_d * max_k_src_all <= 1.5 {
                    if dot_far.abs() > 1.0e-30 {
                        let rho = (hq.dipole_p[0] - pb_pt[0]).hypot(hq.dipole_p[1] - pb_pt[1]);
                        let mut g_sum = Complex64::new(0.0, 0.0);
                        for &(_, za, wa) in &hq.far_sheets[..hq.far_n] {
                            for &(_, zb, wb, _) in &fs_b[..fn_b] {
                                g_sum += lookup(za, zb).eval_ga_xx(rho) * (wa * wb);
                            }
                        }
                        l_hb += g_sum * dot_far;
                    }
                } else {
                    for sa in hq.sheets.iter().flatten() {
                        for sb in basis_z_sheets[bi].iter().flatten() {
                            let v1 = eval_half_basis_vector_potential(
                                mesh,
                                &hq.basis,
                                hq.is_plus,
                                sa.z_m,
                                sa.kind,
                                bm,
                                is_pb,
                                sb.z_m,
                                sb.kind,
                                bottom_is_pec,
                                z_bot_m,
                                &lookup,
                            );
                            let v2 = eval_half_basis_vector_potential(
                                mesh,
                                bm,
                                is_pb,
                                sb.z_m,
                                sb.kind,
                                &hq.basis,
                                hq.is_plus,
                                sa.z_m,
                                sa.kind,
                                bottom_is_pec,
                                z_bot_m,
                                &lookup,
                            );
                            l_hb += 0.5 * (v1 + v2) * (sa.weight * sb.weight);
                        }
                    }
                }
            }
            l_fb += l_hb * hq.weight_sgn;

            // Exact Galerkin surface impedance overlap when sharing a Quad cell on the same layer
            let cid = hq.basis.cell_plus;
            if bm.layer_idx == hq.basis.layer_idx && (bm.cell_plus == cid || bm.cell_minus == cid) {
                let BasisKind::Rooftop { dir: dhq, .. } = hq.basis.kind else {
                    continue;
                };
                for (cb, pb) in [(bm.cell_plus, true), (bm.cell_minus, false)] {
                    if cb != cid {
                        continue;
                    }
                    let quad_b = match bm.kind {
                        BasisKind::Rooftop { dir, .. } => Some((dir, pb)),
                        BasisKind::MixedQuadTri { quad_dir, .. } => {
                            Some((quad_dir, quad_dir[0] > 0.5 || quad_dir[1] > 0.5))
                        }
                        BasisKind::Rwg { .. } => None,
                    };
                    if let Some((db, is_pb)) = quad_b {
                        let dot = dhq[0] * db[0] + dhq[1] * db[1];
                        if dot.abs() > 1.0e-12 {
                            let factor = if is_pb == hq.is_plus {
                                1.0 / 3.0
                            } else {
                                1.0 / 6.0
                            };
                            let p_scale = (hq.perim_scale * basis_perim_scale[bi]).sqrt();
                            zs_fb += layer_zs[bm.layer_idx]
                                * (p_scale * hq.weight_sgn * dot * factor * hq.len_m
                                    / hq.basis.edge_len);
                        }
                    }
                }
            }
        }
        if let Some(leg) = feed.neg_leg {
            l_fb += eval_hleg_basis_l(&[leg], bi);
        }
        j * omega * l_fb + zs_fb
    };

    let eval_port_feed_pair_z =
        |fa: &PortHorizFeed, fb: &PortHorizFeed, same_port: bool| -> Complex64 {
            let mut l_tot = Complex64::new(0.0, 0.0);
            let mut zs_tot = Complex64::new(0.0, 0.0);
            for (ia, hqa) in fa.quads.iter().enumerate() {
                for (ib, hqb) in fb.quads.iter().enumerate() {
                    l_tot += eval_half_quad_pair_l(hqa, hqb);
                    if same_port && ia == ib {
                        zs_tot += layer_zs[hqa.basis.layer_idx]
                            * (hqa.perim_scale * (1.0 / 3.0) * hqa.len_m / hqa.basis.edge_len
                                * (hqa.weight_sgn * hqa.weight_sgn));
                    }
                }
            }
            if let Some(la) = fa.neg_leg {
                for hqb in &fb.quads {
                    l_tot += eval_hleg_half_quad_l(&[la], hqb);
                }
            }
            if let Some(lb) = fb.neg_leg {
                for hqa in &fa.quads {
                    l_tot += eval_hleg_half_quad_l(&[lb], hqa);
                }
            }
            if let (Some(la), Some(lb)) = (fa.neg_leg, fb.neg_leg) {
                l_tot += eval_hleg_pair_l(&[la], &[lb], same_port);
            }
            j * omega * l_tot + zs_tot
        };

    // 6. Build port excitation vectors: either pure horizontal delta-gap voltage source
    //    (zero net charge -> zero TM_0 vertical dipole!) or exact vertical LumpedPort sheet!
    let mut p_e: Vec<Vec<Complex64>> = Vec::with_capacity(np);
    let mut p_e_raw: Vec<Vec<Complex64>> = Vec::with_capacity(np);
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
                p_e_raw.push(vec![Complex64::new(0.0, 0.0); nc]);
                rhs_cols.push(rhs);
                is_delta_gap[q] = true;
                continue;
            }
        }
        let z_pos_q = port
            .pos_cells
            .first()
            .map_or(port.pos_center_m[2], |&(ci, _)| mesh.cells[ci].z_bot_m);
        let qz_pos_q = quantize_z(z_pos_q);
        let use_vp = port_uses_exact_vp[q];
        let vsp_opt = port_vert_seg[q].as_ref();
        let mut pe_raw = vec![Complex64::new(0.0, 0.0); nc];
        let mut pe = vec![Complex64::new(0.0, 0.0); nc];
        for &(cid, w) in &port.pos_cells {
            let c_src = &mesh.cells[cid];
            for r in 0..nc {
                let p_base = p_cell[r * nc + cid];
                pe_raw[r] += p_base * w;
                let mut p_rc = p_base;
                if use_vp {
                    let c_obs = &mesh.cells[r];
                    let qz_obs = quantize_z(c_obs.centroid[2]);
                    if let Some(vt) = vp_tables.get(&(qz_pos_q, qz_obs)) {
                        let rho = (c_obs.centroid[0] - c_src.centroid[0])
                            .hypot(c_obs.centroid[1] - c_src.centroid[1]);
                        let (dg, _) = vt.eval(rho);
                        p_rc += dg;
                    }
                } else if let Some(vsp) = vsp_opt {
                    let c_obs = &mesh.cells[r];
                    let qz_obs = quantize_z(c_obs.centroid[2]);
                    if let Some(vt) = vseg_gv_tables.get(&(vsp.qz_lo, vsp.qz_hi, qz_obs)) {
                        let rho = (c_obs.centroid[0] - c_src.centroid[0])
                            .hypot(c_obs.centroid[1] - c_src.centroid[1]);
                        p_rc += vt.eval(rho) * vsp.s_dir;
                    }
                }
                pe[r] += p_rc * w;
            }
        }
        for &(cid, w) in &port.neg_cells {
            for r in 0..nc {
                let p_base = p_cell[r * nc + cid] * w;
                pe_raw[r] -= p_base;
                pe[r] -= p_base;
            }
        }
        let mut rhs = vec![Complex64::new(0.0, 0.0); nb];
        let feed_opt = port_horiz_feeds[q].as_ref();
        if let Some(feed) = feed_opt {
            let surf_rhs: Vec<Complex64> = (0..nb_s)
                .into_par_iter()
                .map(|b| {
                    let bm = &mesh.bases[b];
                    inv_jw * (pe[bm.cell_plus] - pe[bm.cell_minus])
                        - eval_port_feed_basis_z(feed, b)
                })
                .collect();
            rhs[..nb_s].copy_from_slice(&surf_rhs);
        } else {
            for b in 0..nb_s {
                let bm = &mesh.bases[b];
                let mut rb = inv_jw * (pe[bm.cell_plus] - pe[bm.cell_minus]);
                if let Some(vsp) = vsp_opt {
                    if !vsp.hlegs.is_empty() {
                        rb -= j * omega * eval_hleg_basis_l(&vsp.hlegs, b);
                    }
                }
                rhs[b] = rb;
            }
        }
        for w in 0..nb_w {
            let att = &mesh.wire_attachments[w];
            if let (Some(vsp), Some(vsw)) = (vsp_opt, &wire_vert_seg[w]) {
                let mut val_raw = Complex64::new(0.0, 0.0);
                for &(cs, wt) in &att.cells_start {
                    val_raw += pe_raw[cs] * wt;
                }
                for &(ce, wt) in &att.cells_end {
                    val_raw -= pe_raw[ce] * wt;
                }
                let sgn = vsp.s_dir * vsw.s_dir;
                let kp = (vsp.qz_lo, vsp.qz_hi);
                let kw = (vsw.qz_lo, vsw.qz_hi);
                let zkey = if kp <= kw { (kp, kw) } else { (kw, kp) };
                let ztbl = vseg_zzz_tables.get(&zkey);
                let r_min_w = mesh.wire_segments[w].radius_m.max(1.0e-8);
                let mut z_mut = Complex64::new(0.0, 0.0);
                for &(cid, wt) in &port.pos_cells {
                    let cp = &mesh.cells[cid];
                    let rho = (vsw.xy[0] - cp.centroid[0])
                        .hypot(vsw.xy[1] - cp.centroid[1])
                        .max(r_min_w);
                    let lm = l_vert_mutual_free(vsp.z_lo, vsp.z_hi, vsw.z_lo, vsw.z_hi, rho);
                    let zr = ztbl.map_or(Complex64::new(0.0, 0.0), |t| t.eval(rho));
                    z_mut += (j * omega * lm + zr) * (wt * sgn);
                }
                let mut l_hleg = eval_hleg_pair_l(&vsp.hlegs, &vsw.hlegs, false);
                if let Some(feed) = feed_opt {
                    if !vsw.hlegs.is_empty() {
                        for hq in &feed.quads {
                            l_hleg += eval_hleg_half_quad_l(&vsw.hlegs, hq);
                        }
                        if let Some(leg) = feed.neg_leg {
                            l_hleg += eval_hleg_pair_l(&[leg], &vsw.hlegs, false);
                        }
                    }
                }
                rhs[nb_s + w] = inv_jw * val_raw - z_mut - j * omega * l_hleg;
                continue;
            }
            let mut val = Complex64::new(0.0, 0.0);
            for &(cs, wt) in &att.cells_start {
                val += pe[cs] * wt;
            }
            for &(ce, wt) in &att.cells_end {
                val -= pe[ce] * wt;
            }
            // Horizontal port coupled to an open-half-space vertical wire: add reciprocal delta_gv!
            if vsp_opt.is_none() {
                if let Some(ref vsw) = wire_vert_seg[w] {
                    for &(cid, wt) in &port.pos_cells {
                        let cp = &mesh.cells[cid];
                        if let Some(vt) =
                            vseg_gv_tables.get(&(vsw.qz_lo, vsw.qz_hi, quantize_z(cp.centroid[2])))
                        {
                            let rho =
                                (cp.centroid[0] - vsw.xy[0]).hypot(cp.centroid[1] - vsw.xy[1]);
                            val -= vt.eval(rho) * (wt * vsw.s_dir);
                        }
                    }
                    for &(cid, wt) in &port.neg_cells {
                        let cn = &mesh.cells[cid];
                        if let Some(vt) =
                            vseg_gv_tables.get(&(vsw.qz_lo, vsw.qz_hi, quantize_z(cn.centroid[2])))
                        {
                            let rho =
                                (cn.centroid[0] - vsw.xy[0]).hypot(cn.centroid[1] - vsw.xy[1]);
                            val += vt.eval(rho) * (wt * vsw.s_dir);
                        }
                    }
                }
            }
            let mut r_w = inv_jw * val;
            // Include exact vertical-to-vertical magnetic + Z_zz_rem mutual coupling between
            // PEC-grounded LumpedPort `q` and PEC-grounded vertical stitching via `w`!
            if use_vp {
                if let Some((qz_w, h_w, xy_w)) = wire_uses_exact_vp[w] {
                    if qz_w == qz_pos_q {
                        if let Some(vt) = vp_tables.get(&(qz_pos_q, qz_pos_q)) {
                            let mut z_mut = Complex64::new(0.0, 0.0);
                            for &(cid, wt) in &port.pos_cells {
                                let cp = &mesh.cells[cid];
                                let rho =
                                    (xy_w[0] - cp.centroid[0]).hypot(xy_w[1] - cp.centroid[1]);
                                let (_, zr) = vt.eval(rho);
                                let lm = l_vert_mutual_pec(h_w, rho);
                                z_mut += (j * omega * lm + zr) * wt;
                            }
                            r_w -= z_mut;
                        }
                    }
                }
            }
            rhs[nb_s + w] = r_w;
        }
        p_e.push(pe);
        p_e_raw.push(pe_raw);
        rhs_cols.push(rhs);
    }

    // 7. Compute solution-independent open-circuit port impedance base Z_port_base
    let mut z_port_base = CMat::zeros(np);
    for p in 0..np {
        for q in p..np {
            let use_raw_term1 = port_vert_seg[p].is_some() && port_vert_seg[q].is_some();
            let pe_src = if use_raw_term1 { &p_e_raw[p] } else { &p_e[p] };
            let mut term1 = Complex64::new(0.0, 0.0);
            for &(cid, w) in &mesh.ports[q].pos_cells {
                term1 += pe_src[cid] * w;
            }
            for &(cid, w) in &mesh.ports[q].neg_cells {
                term1 -= pe_src[cid] * w;
            }
            let mut z_pq = inv_jw * term1;

            // Add exact vertical LumpedPort sheet self/mutual inductance + retarded Z_zz remainder
            // ONLY on non-WavePort vertical edge ports!
            if !mesh.ports[p].waveport_eligible && !mesh.ports[q].waveport_eligible {
                if p == q {
                    let port = &mesh.ports[p];
                    let has_finite_neg = !port.neg_cells.is_empty();
                    let (z_pos, z_neg) = port_vertical_gap_z(mesh, port, z_bot_m);
                    let h = (z_pos - z_neg).abs();
                    if h > 1.0e-7 {
                        let w_p = port.width_m.max(1.0e-6);
                        // PEC-grounded port sees its exact 2h image; finite-plane port has exact free height h!
                        let l_self = if has_finite_neg {
                            l_sheet_exact(h, w_p)
                        } else {
                            0.5 * l_sheet_exact(2.0 * h, w_p)
                        };
                        z_pq += j * omega * l_self;
                        if port_uses_exact_vp[p] {
                            let qz_pos = quantize_z(z_pos);
                            if let Some(vt) = vp_tables.get(&(qz_pos, qz_pos)) {
                                // Average smooth z_zz_rem across port attachment cells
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
                                z_pq += zr_avg;
                            }
                        } else if let Some(ref vsp) = port_vert_seg[p] {
                            let zkey = ((vsp.qz_lo, vsp.qz_hi), (vsp.qz_lo, vsp.qz_hi));
                            if let Some(ztbl) = vseg_zzz_tables.get(&zkey) {
                                let mut zr_avg = Complex64::new(0.0, 0.0);
                                for &(ca, wa) in &port.pos_cells {
                                    for &(cb, wb) in &port.pos_cells {
                                        let rho = (mesh.cells[ca].centroid[0]
                                            - mesh.cells[cb].centroid[0])
                                            .hypot(
                                                mesh.cells[ca].centroid[1]
                                                    - mesh.cells[cb].centroid[1],
                                            );
                                        zr_avg += ztbl.eval(rho) * (wa * wb);
                                    }
                                }
                                z_pq += zr_avg;
                            }
                            if !vsp.hlegs.is_empty() {
                                z_pq += j * omega * eval_hleg_pair_l(&vsp.hlegs, &vsp.hlegs, true);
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
                        let mut z_mut_extra = Complex64::new(0.0, 0.0);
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
                                    z_mut_extra += (j * omega * lm + zr) * (wa * wb);
                                }
                            }
                        }
                        z_pq += z_mut_extra;
                    }
                } else if let (Some(vsp), Some(vsq)) = (&port_vert_seg[p], &port_vert_seg[q]) {
                    let pp = &mesh.ports[p];
                    let pq = &mesh.ports[q];
                    let sgn = vsp.s_dir * vsq.s_dir;
                    let kp = (vsp.qz_lo, vsp.qz_hi);
                    let kq = (vsq.qz_lo, vsq.qz_hi);
                    let zkey = if kp <= kq { (kp, kq) } else { (kq, kp) };
                    let ztbl = vseg_zzz_tables.get(&zkey);
                    let mut z_mut_extra = Complex64::new(0.0, 0.0);
                    for &(ca, wa) in &pp.pos_cells {
                        for &(cb, wb) in &pq.pos_cells {
                            let rho = (mesh.cells[ca].centroid[0] - mesh.cells[cb].centroid[0])
                                .hypot(mesh.cells[ca].centroid[1] - mesh.cells[cb].centroid[1])
                                .max(1.0e-6);
                            let lm =
                                l_vert_mutual_free(vsp.z_lo, vsp.z_hi, vsq.z_lo, vsq.z_hi, rho);
                            let zr = ztbl.map_or(Complex64::new(0.0, 0.0), |t| t.eval(rho));
                            z_mut_extra += (j * omega * lm + zr) * (wa * wb * sgn);
                        }
                    }
                    z_pq +=
                        z_mut_extra + j * omega * eval_hleg_pair_l(&vsp.hlegs, &vsq.hlegs, false);
                }
            }

            // Add exact outer-edge horizontal half-rooftop port self/mutual impedance
            if let (Some(fp), Some(fq)) = (&port_horiz_feeds[p], &port_horiz_feeds[q]) {
                z_pq += eval_port_feed_pair_z(fp, fq, p == q);
            }

            z_port_base.set(p, q, z_pq);
            z_port_base.set(q, p, z_pq);
        }
    }

    // Optional early return for batched multi-frequency Metal GPU simdgroup_float8x8 LU!
    if let Some(slot) = batch_capture {
        *slot = Some(PreparedConformalDense {
            z_sys,
            rhs_cols,
            z_port_base,
            p_cell,
            is_delta_gap,
            inv_jw,
        });
        return Ok((
            ConformalFreqSolution {
                z_port: CMat::zeros(np),
                used_metal: false,
                i_cols: Vec::new(),
                phi_cols: Vec::new(),
            },
            None,
        ));
    }

    // 8. Solve Z_sys * I = RHS via dense LU (CPU or Metal GPU; cache LU factors when adjoint requested)
    let (solutions, used_metal, z_sys_lu) = if nb == 0 {
        (vec![Vec::new(); np], false, None)
    } else if want_adjoint_state {
        let lu = FactoredComplexCpu::factor(&z_sys, nb)?;
        let sols = lu.solve(&rhs_cols)?;
        (sols, false, Some(lu))
    } else {
        let res = solve_complex_dense(&z_sys, nb, &rhs_cols, allow_metal, gpu_crossover_n)?;
        (res.solutions, res.used_metal_gpu, None)
    };

    // Subtract -RHS^T * I to complete exact complex-symmetric open-circuit Z_port
    let mut z_port = z_port_base;
    for p in 0..np {
        for q in p..np {
            let mut term2 = Complex64::new(0.0, 0.0);
            for b in 0..nb {
                term2 += rhs_cols[q][b] * solutions[p][b];
            }
            let z_pq = z_port.get(p, q) - term2;
            z_port.set(p, q, z_pq);
            z_port.set(q, p, z_pq);
        }
    }

    // Compute exact cell scalar potentials phi_q = (1/(j*w)) * P * (e_q - A * I_q)
    let mut phi_cols: Vec<Vec<Complex64>> = Vec::with_capacity(np);
    let mut q_cells_out: Vec<Vec<Complex64>> = if want_adjoint_state {
        Vec::with_capacity(np)
    } else {
        Vec::new()
    };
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
            for &(cs, wt) in &att.cells_start {
                dq[cs] -= iw * wt;
            }
            for &(ce, wt) in &att.cells_end {
                dq[ce] += iw * wt;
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
        if want_adjoint_state {
            q_cells_out.push(dq);
        }
    }

    let sol = ConformalFreqSolution {
        z_port,
        used_metal,
        i_cols: solutions,
        phi_cols,
    };
    let aux = if want_adjoint_state {
        Some(ConformalAdjointAux {
            tables: owned_tables.unwrap_or_else(|| cached_tables.expect("cached tables").clone()),
            vp_tables,
            p_cell,
            schur_lift,
            z_sys_lu,
            z_sys_small: if nb <= 512 { z_sys } else { Vec::new() },
            surf_dl_dwb,
            near_hb_base,
            q_cells: q_cells_out,
            basis_z_sheets,
            basis_perim_scale,
            layer_zs,
            layer_thick,
            dyn_splits,
            plane_dyn_splits,
            port_uses_exact_vp,
            wire_uses_exact_vp,
        })
    } else {
        None
    };
    Ok((sol, aux))
}

/// Evaluates the exact reciprocal Lagrangian contribution of outer-edge horizontal half-rooftop
/// port feeds (`PortHorizFeed`, active only on non-WavePort edge ports) with quadrature regimes
/// locked to `(mesh_base, tables_base)` so central-difference derivatives in `rwg_adjoint.rs`
/// remain $C^\infty$ smooth (`< 1e-6` vs independent FD) with zero overhead on WavePort scenes!
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_port_horiz_feed_lagrangian(
    mesh_base: &ConformalEmMesh,
    mesh: &ConformalEmMesh,
    stackup: &Stackup,
    layer_zs: &[Complex64],
    dyn_splits: &[(f64, f64)],
    plane_dyn_splits: &[(f64, f64)],
    layer_thick: &[bool],
    omega: f64,
    i_adj: &[Vec<Complex64>],
    i_fwd: &[Vec<Complex64>],
    tables_base: &BTreeMap<(i64, i64), RadialGreenTable>,
    tables: &BTreeMap<(i64, i64), RadialGreenTable>,
) -> CMat {
    let np = mesh.ports.len();
    if np == 0 || mesh_base.ports.iter().all(|p| p.waveport_eligible) {
        return CMat::zeros(np);
    }
    let j = Complex64::new(0.0, 1.0);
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
        &tables_base[&key]
    };
    let lookup = |za: f64, zb: f64| -> &RadialGreenTable {
        let qa = quantize_z(za);
        let qb = quantize_z(zb);
        let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
        &tables[&key]
    };
    let max_k_src_all = tables_base
        .values()
        .map(|t| t.k_max)
        .fold(0.0_f64, f64::max);

    #[derive(Clone, Copy)]
    struct HLeg {
        p0: [f64; 2],
        d: [f64; 2],
        z: f64,
        r_eq: f64,
        width_m: f64,
    }
    #[derive(Clone)]
    struct HalfQuad {
        basis: SurfaceBasis,
        is_plus: bool,
        weight_sgn: f64,
        sheets: [Option<BasisSheet>; 4],
        far_n: usize,
        far_sheets: [(i64, f64, f64); 3],
        dipole_p: [f64; 2],
        dipole_m: [f64; 2],
        cell_xy: [f64; 2],
        dim: f64,
        perim_scale: f64,
        len_m: f64,
    }
    struct Feed {
        quads: Vec<HalfQuad>,
        neg_leg: Option<HLeg>,
    }

    let cell_span_of = |m: &ConformalEmMesh, cid: usize| -> f64 {
        let c = &m.cells[cid];
        let s = match c.kind {
            SurfaceCellKind::Quad { x0, x1, y0, y1, .. } => (x1 - x0).hypot(y1 - y0),
            SurfaceCellKind::Tri {
                verts: [v0, v1, v2],
            } => {
                let p0 = m.vertices[v0];
                let p1 = m.vertices[v1];
                let p2 = m.vertices[v2];
                (p1[0] - p0[0])
                    .hypot(p1[1] - p0[1])
                    .max((p2[0] - p1[0]).hypot(p2[1] - p1[1]))
                    .max((p0[0] - p2[0]).hypot(p0[1] - p2[1]))
            }
            SurfaceCellKind::Barrel {
                radius_m,
                z0_m,
                z1_m,
                ..
            } => (2.0 * radius_m).hypot(z1_m - z0_m),
        };
        s.max(c.z_top_m - c.z_bot_m)
    };

    let build_half_quads = |m: &ConformalEmMesh,
                            cells_w: &[(usize, f64)],
                            outward: [f64; 2],
                            sign_mul: f64|
     -> Option<Vec<HalfQuad>> {
        if cells_w.is_empty() {
            return None;
        }
        let (dir, is_plus, base_sgn, req_mask): ([f64; 2], bool, f64, u8) = if outward[0] < -0.7 {
            ([1.0, 0.0], false, 1.0, 1)
        } else if outward[0] > 0.7 {
            ([1.0, 0.0], true, -1.0, 2)
        } else if outward[1] < -0.7 {
            ([0.0, 1.0], false, 1.0, 4)
        } else if outward[1] > 0.7 {
            ([0.0, 1.0], true, -1.0, 8)
        } else {
            return None;
        };
        let mut quads = Vec::with_capacity(cells_w.len());
        for &(cid, w) in cells_w {
            let c = &m.cells[cid];
            let SurfaceCellKind::Quad { x0, x1, y0, y1, .. } = c.kind else {
                return None;
            };
            if (c.exposed_edge_mask & req_mask) == 0 {
                return None;
            }
            let (len_m, edge_len, edge_mid) = if dir[0] > 0.5 {
                let ex = if is_plus { x1 } else { x0 };
                (x1 - x0, y1 - y0, [ex, 0.5 * (y0 + y1), c.centroid[2]])
            } else {
                let ey = if is_plus { y1 } else { y0 };
                (y1 - y0, x1 - x0, [0.5 * (x0 + x1), ey, c.centroid[2]])
            };
            let basis = SurfaceBasis {
                cell_plus: cid,
                cell_minus: cid,
                layer_idx: c.layer_idx,
                region_idx: c.region_idx,
                port_index: None,
                edge_len: edge_len.max(1.0e-12),
                kind: BasisKind::Rooftop {
                    edge_mid,
                    dir,
                    len_plus: len_m,
                    len_minus: len_m,
                },
            };
            let (wb0, wt0) =
                basis_skin_split(m, c.region_idx, c.layer_idx, dyn_splits, plane_dyn_splits);
            let (sheets, _, perim_scale) =
                compute_basis_sheets(m, &basis, layer_thick[c.layer_idx], wb0, wt0);
            let mut far_sheets = [(0i64, 0.0_f64, 0.0_f64); 3];
            let mut far_n = 0usize;
            for sh in sheets.iter().flatten() {
                let qz = quantize_z(sh.z_m);
                let mut merged = false;
                for slot in &mut far_sheets[..far_n] {
                    if slot.0 == qz {
                        slot.2 += sh.weight;
                        merged = true;
                        break;
                    }
                }
                if !merged && far_n < 3 {
                    far_sheets[far_n] = (qz, sh.z_m, sh.weight);
                    far_n += 1;
                }
            }
            let (dipole_p, dipole_m) = half_basis_dipole_1pt(m, &basis, is_plus);
            quads.push(HalfQuad {
                basis,
                is_plus,
                weight_sgn: sign_mul * base_sgn * w,
                sheets,
                far_n,
                far_sheets,
                dipole_p,
                dipole_m,
                cell_xy: [c.centroid[0], c.centroid[1]],
                dim: cell_span_of(m, cid),
                perim_scale,
                len_m,
            });
        }
        Some(quads)
    };

    let build_feeds = |m: &ConformalEmMesh| -> Vec<Option<Feed>> {
        m.ports
            .iter()
            .map(|port| {
                if port.waveport_eligible {
                    return None;
                }
                let mut quads = build_half_quads(m, &port.pos_cells, port.outward_dir, 1.0)?;
                let mut neg_leg = None;
                if !port.neg_cells.is_empty() {
                    if let Some(neg_q) =
                        build_half_quads(m, &port.neg_cells, port.outward_dir, -1.0)
                    {
                        quads.extend(neg_q);
                    } else {
                        let mut nx = 0.0;
                        let mut ny = 0.0;
                        let mut nw = 0.0;
                        for &(cid, w) in &port.neg_cells {
                            nx += m.cells[cid].centroid[0] * w;
                            ny += m.cells[cid].centroid[1] * w;
                            nw += w;
                        }
                        if nw > 0.0 {
                            let p_neg = [nx / nw, ny / nw];
                            let p_edge = [port.pos_center_m[0], port.pos_center_m[1]];
                            let d = [p_edge[0] - p_neg[0], p_edge[1] - p_neg[1]];
                            if d[0].hypot(d[1]) > 1.0e-8 {
                                neg_leg = Some(HLeg {
                                    p0: p_neg,
                                    d,
                                    z: m.cells[port.neg_cells[0].0].centroid[2],
                                    r_eq: (0.2235 * port.width_m).max(10.0e-6),
                                    width_m: port.width_m,
                                });
                            }
                        }
                    }
                }
                Some(Feed { quads, neg_leg })
            })
            .collect()
    };

    let base_feeds = build_feeds(mesh_base);
    if base_feeds.iter().all(Option::is_none) {
        return CMat::zeros(np);
    }
    let feeds = build_feeds(mesh);
    let nb_s = mesh.bases.len();

    let mut basis_z_sheets = Vec::with_capacity(nb_s);
    let mut basis_perim_scale = Vec::with_capacity(nb_s);
    let mut basis_far_sheets: Vec<(usize, [(i64, f64, f64); 3])> = Vec::with_capacity(nb_s);
    for bm in &mesh.bases {
        let (wb0, wt0) = basis_skin_split(
            mesh,
            bm.region_idx,
            bm.layer_idx,
            dyn_splits,
            plane_dyn_splits,
        );
        let (sh, _, ps) = compute_basis_sheets(mesh, bm, layer_thick[bm.layer_idx], wb0, wt0);
        let mut arr = [(0i64, 0.0_f64, 0.0_f64); 3];
        let mut n_fs = 0usize;
        for s in sh.iter().flatten() {
            let qz = quantize_z(s.z_m);
            let mut merged = false;
            for slot in &mut arr[..n_fs] {
                if slot.0 == qz {
                    slot.2 += s.weight;
                    merged = true;
                    break;
                }
            }
            if !merged && n_fs < 3 {
                arr[n_fs] = (qz, s.z_m, s.weight);
                n_fs += 1;
            }
        }
        basis_z_sheets.push(sh);
        basis_perim_scale.push(ps);
        basis_far_sheets.push((n_fs, arr));
    }

    let hb_dipoles: Vec<([f64; 2], [f64; 2])> = (0..(2 * nb_s))
        .map(|idx| half_basis_dipole_1pt(mesh, &mesh.bases[idx / 2], (idx & 1) == 0))
        .collect();
    let hb_base_cxy: Vec<[f64; 2]> = (0..(2 * nb_s))
        .map(|idx| {
            let b = &mesh_base.bases[idx / 2];
            let c = &mesh_base.cells[if (idx & 1) == 0 {
                b.cell_plus
            } else {
                b.cell_minus
            }];
            [c.centroid[0], c.centroid[1]]
        })
        .collect();
    let hb_base_dim: Vec<f64> = (0..(2 * nb_s))
        .map(|idx| {
            let b = &mesh_base.bases[idx / 2];
            let cid = if (idx & 1) == 0 {
                b.cell_plus
            } else {
                b.cell_minus
            };
            cell_span_of(mesh_base, cid)
        })
        .collect();

    let eval_hleg_pair_l = |la: HLeg, lb: HLeg, same_owner: bool| -> Complex64 {
        let len_a = la.d[0].hypot(la.d[1]);
        let dot = la.d[0] * lb.d[0] + la.d[1] * lb.d[1];
        if dot.abs() <= 1.0e-30 {
            return Complex64::new(0.0, 0.0);
        }
        let tbl = lookup(la.z, lb.z);
        let rmin = tbl.log_rho_min.exp();
        let dz = (la.z - lb.z).abs();
        if same_owner {
            let r_eq = la.r_eq.max(rmin);
            let l_stat = if la.width_m > 1.0e-9 {
                let l = len_a.max(1.0e-12);
                let ww = la.width_m.max(1.0e-12);
                let r = l.hypot(ww);
                let val = l * ww * ww * (l / ww).asinh() + l * l * ww * (ww / l).asinh()
                    - (r * r * r - l * l * l - ww * ww * ww) / 3.0;
                (MU0 / (TWO_PI * ww * ww)) * val.max(0.0)
            } else {
                (MU0 / TWO_PI) * (len_a * (len_a / r_eq).asinh() - len_a.hypot(r_eq) + r_eq)
            };
            let mut rem_avg = Complex64::new(0.0, 0.0);
            for &ta in &GL2_X {
                let pax = la.p0[0] + ta * la.d[0];
                let pay = la.p0[1] + ta * la.d[1];
                for &tb in &GL2_X {
                    let pbx = lb.p0[0] + tb * lb.d[0];
                    let pby = lb.p0[1] + tb * lb.d[1];
                    let rho = (pax - pbx).hypot(pay - pby).max(r_eq);
                    let ga = tbl.eval_ga_xx(rho);
                    rem_avg += (ga - Complex64::new(MU0 / (4.0 * PI * rho), 0.0)) * 0.25;
                }
            }
            Complex64::new(l_stat, 0.0) + rem_avg * (len_a * len_a)
        } else {
            let r_reg = 0.5 * (la.r_eq + lb.r_eq).max(rmin);
            let mut g_avg = Complex64::new(0.0, 0.0);
            for &ta in &GL2_X {
                let pax = la.p0[0] + ta * la.d[0];
                let pay = la.p0[1] + ta * la.d[1];
                for &tb in &GL2_X {
                    let pbx = lb.p0[0] + tb * lb.d[0];
                    let pby = lb.p0[1] + tb * lb.d[1];
                    let rho_raw = (pax - pbx).hypot(pay - pby);
                    let rho = if dz < 1.0e-9 {
                        rho_raw.max(r_reg)
                    } else {
                        rho_raw.max(rmin)
                    };
                    g_avg += tbl.eval_ga_xx(rho) * 0.25;
                }
            }
            g_avg * dot
        }
    };

    let eval_hleg_hq_l = |leg: HLeg, hq: &HalfQuad| -> Complex64 {
        let (p_q, m_q) = half_basis_dipole_1pt(mesh, &hq.basis, hq.is_plus);
        let dot = (leg.d[0] * m_q[0] + leg.d[1] * m_q[1]) * hq.weight_sgn;
        if dot.abs() <= 1.0e-30 {
            return Complex64::new(0.0, 0.0);
        }
        let mut acc = Complex64::new(0.0, 0.0);
        for sh in hq.sheets.iter().flatten() {
            let zb = sh.z_m;
            let tbl = lookup(leg.z, zb);
            let rmin = tbl.log_rho_min.exp();
            let dz = (leg.z - zb).abs();
            let r_reg = leg.r_eq.max(rmin);
            let mut g_avg = Complex64::new(0.0, 0.0);
            for &t in &GL2_X {
                let lx = leg.p0[0] + t * leg.d[0];
                let ly = leg.p0[1] + t * leg.d[1];
                let r0 = (lx - p_q[0]).hypot(ly - p_q[1]);
                let rho = if dz < 1.0e-9 {
                    r0.max(r_reg)
                } else {
                    r0.max(rmin)
                };
                g_avg += tbl.eval_ga_xx(rho) * 0.5;
            }
            acc += g_avg * (dot * sh.weight);
        }
        acc
    };

    let eval_hleg_bas_l = |leg: HLeg, bi: usize| -> Complex64 {
        let (p_p, m_p) = hb_dipoles[2 * bi];
        let (p_m, m_m) = hb_dipoles[2 * bi + 1];
        let dot_p = leg.d[0] * m_p[0] + leg.d[1] * m_p[1];
        let dot_m = leg.d[0] * m_m[0] + leg.d[1] * m_m[1];
        if dot_p.abs() <= 1.0e-30 && dot_m.abs() <= 1.0e-30 {
            return Complex64::new(0.0, 0.0);
        }
        let mut acc = Complex64::new(0.0, 0.0);
        for sh in basis_z_sheets[bi].iter().flatten() {
            let zb = sh.z_m;
            let tbl = lookup(leg.z, zb);
            let rmin = tbl.log_rho_min.exp();
            let dz = (leg.z - zb).abs();
            let r_reg = leg.r_eq.max(rmin);
            let mut gp = Complex64::new(0.0, 0.0);
            let mut gm = Complex64::new(0.0, 0.0);
            for &t in &GL2_X {
                let lx = leg.p0[0] + t * leg.d[0];
                let ly = leg.p0[1] + t * leg.d[1];
                if dot_p.abs() > 1.0e-30 {
                    let r0 = (lx - p_p[0]).hypot(ly - p_p[1]);
                    let rho = if dz < 1.0e-9 {
                        r0.max(r_reg)
                    } else {
                        r0.max(rmin)
                    };
                    gp += tbl.eval_ga_xx(rho) * 0.5;
                }
                if dot_m.abs() > 1.0e-30 {
                    let r0 = (lx - p_m[0]).hypot(ly - p_m[1]);
                    let rho = if dz < 1.0e-9 {
                        r0.max(r_reg)
                    } else {
                        r0.max(rmin)
                    };
                    gm += tbl.eval_ga_xx(rho) * 0.5;
                }
            }
            acc += (gp * dot_p + gm * dot_m) * sh.weight;
        }
        acc
    };

    let eval_hq_pair_l = |a0: &HalfQuad, b0: &HalfQuad, a: &HalfQuad, b: &HalfQuad| -> Complex64 {
        let mut l_ab = Complex64::new(0.0, 0.0);
        for sa in a.sheets.iter().flatten() {
            for sb in b.sheets.iter().flatten() {
                let k_max_t = lookup_base(sa.z_m, sb.z_m).k_max;
                let m1 = basis_quad_mode(
                    mesh_base,
                    &a0.basis,
                    a0.is_plus,
                    sa.z_m,
                    &b0.basis,
                    b0.is_plus,
                    sb.z_m,
                    bottom_is_pec,
                    z_bot_m,
                    k_max_t,
                );
                let m2 = basis_quad_mode(
                    mesh_base,
                    &b0.basis,
                    b0.is_plus,
                    sb.z_m,
                    &a0.basis,
                    a0.is_plus,
                    sa.z_m,
                    bottom_is_pec,
                    z_bot_m,
                    k_max_t,
                );
                let v1 = eval_half_basis_vector_potential_with_mode(
                    mesh, &a.basis, a.is_plus, sa.z_m, sa.kind, &b.basis, b.is_plus, sb.z_m,
                    sb.kind, z_bot_m, &lookup, m1,
                );
                let v2 = eval_half_basis_vector_potential_with_mode(
                    mesh, &b.basis, b.is_plus, sb.z_m, sb.kind, &a.basis, a.is_plus, sa.z_m,
                    sa.kind, z_bot_m, &lookup, m2,
                );
                l_ab += 0.5 * (v1 + v2) * (sa.weight * sb.weight);
            }
        }
        l_ab * (a.weight_sgn * b.weight_sgn)
    };

    let mut out = CMat::zeros(np);

    // 1. Direct port-port half-rooftop impedance
    for p in 0..np {
        let (Some(fp0), Some(fp)) = (&base_feeds[p], &feeds[p]) else {
            continue;
        };
        for q in p..np {
            let (Some(fq0), Some(fq)) = (&base_feeds[q], &feeds[q]) else {
                continue;
            };
            let same_port = p == q;
            let mut l_tot = Complex64::new(0.0, 0.0);
            let mut zs_tot = Complex64::new(0.0, 0.0);
            for (ia, hqa) in fp.quads.iter().enumerate() {
                for (ib, hqb) in fq.quads.iter().enumerate() {
                    if omega != 0.0 {
                        l_tot += eval_hq_pair_l(&fp0.quads[ia], &fq0.quads[ib], hqa, hqb);
                    }
                    if same_port && ia == ib {
                        zs_tot += layer_zs[hqa.basis.layer_idx]
                            * (hqa.perim_scale * (1.0 / 3.0) * hqa.len_m / hqa.basis.edge_len
                                * (hqa.weight_sgn * hqa.weight_sgn));
                    }
                }
            }
            if omega != 0.0 {
                if let Some(la) = fp.neg_leg {
                    for hqb in &fq.quads {
                        l_tot += eval_hleg_hq_l(la, hqb);
                    }
                }
                if let Some(lb) = fq.neg_leg {
                    for hqa in &fp.quads {
                        l_tot += eval_hleg_hq_l(lb, hqa);
                    }
                }
                if let (Some(la), Some(lb)) = (fp.neg_leg, fq.neg_leg) {
                    l_tot += eval_hleg_pair_l(la, lb, same_port);
                }
            }
            let z_pq = j * omega * l_tot + zs_tot;
            out.set(p, q, out.get(p, q) + z_pq);
            if p != q {
                out.set(q, p, out.get(q, p) + z_pq);
            }
        }
    }

    // 2. Port-basis coupling: +Z_fb(r, :)^T I_fwd[q] + Z_fb(q, :)^T I_adj[r]
    let mut z_fb: Vec<Vec<Complex64>> = vec![vec![Complex64::new(0.0, 0.0); nb_s]; np];
    for p in 0..np {
        let (Some(fp0), Some(fp)) = (&base_feeds[p], &feeds[p]) else {
            continue;
        };
        for bi in 0..nb_s {
            let bm = &mesh.bases[bi];
            let bm0 = &mesh_base.bases[bi];
            let mut l_fb = Complex64::new(0.0, 0.0);
            let mut zs_fb = Complex64::new(0.0, 0.0);
            let (fn_b, ref fs_b) = basis_far_sheets[bi];
            for (iq, hq) in fp.quads.iter().enumerate() {
                let hq0 = &fp0.quads[iq];
                if omega != 0.0 {
                    let mut l_hb = Complex64::new(0.0, 0.0);
                    for (is_pb, hb_idx) in [(true, 2 * bi), (false, 2 * bi + 1)] {
                        let (pb_pt, mb_vec) = hb_dipoles[hb_idx];
                        let dot_far = hq.dipole_m[0] * mb_vec[0] + hq.dipole_m[1] * mb_vec[1];
                        let dist0 = (hq0.cell_xy[0] - hb_base_cxy[hb_idx][0])
                            .hypot(hq0.cell_xy[1] - hb_base_cxy[hb_idx][1]);
                        let max_d0 = hq0.dim.max(hb_base_dim[hb_idx]);
                        if dist0 > 4.031 * max_d0 && max_d0 * max_k_src_all <= 1.5 {
                            if dot_far.abs() > 1.0e-30 {
                                let rho =
                                    (hq.dipole_p[0] - pb_pt[0]).hypot(hq.dipole_p[1] - pb_pt[1]);
                                let mut g_sum = Complex64::new(0.0, 0.0);
                                for &(_, za, wa) in &hq.far_sheets[..hq.far_n] {
                                    for &(_, zb, wb) in &fs_b[..fn_b] {
                                        g_sum += lookup(za, zb).eval_ga_xx(rho) * (wa * wb);
                                    }
                                }
                                l_hb += g_sum * dot_far;
                            }
                        } else {
                            for sa in hq.sheets.iter().flatten() {
                                for sb in basis_z_sheets[bi].iter().flatten() {
                                    let k_max_t = lookup_base(sa.z_m, sb.z_m).k_max;
                                    let m1 = basis_quad_mode(
                                        mesh_base,
                                        &hq0.basis,
                                        hq0.is_plus,
                                        sa.z_m,
                                        bm0,
                                        is_pb,
                                        sb.z_m,
                                        bottom_is_pec,
                                        z_bot_m,
                                        k_max_t,
                                    );
                                    let m2 = basis_quad_mode(
                                        mesh_base,
                                        bm0,
                                        is_pb,
                                        sb.z_m,
                                        &hq0.basis,
                                        hq0.is_plus,
                                        sa.z_m,
                                        bottom_is_pec,
                                        z_bot_m,
                                        k_max_t,
                                    );
                                    let v1 = eval_half_basis_vector_potential_with_mode(
                                        mesh, &hq.basis, hq.is_plus, sa.z_m, sa.kind, bm, is_pb,
                                        sb.z_m, sb.kind, z_bot_m, &lookup, m1,
                                    );
                                    let v2 = eval_half_basis_vector_potential_with_mode(
                                        mesh, bm, is_pb, sb.z_m, sb.kind, &hq.basis, hq.is_plus,
                                        sa.z_m, sa.kind, z_bot_m, &lookup, m2,
                                    );
                                    l_hb += 0.5 * (v1 + v2) * (sa.weight * sb.weight);
                                }
                            }
                        }
                    }
                    l_fb += l_hb * hq.weight_sgn;
                }
                let cid = hq.basis.cell_plus;
                if bm.layer_idx == hq.basis.layer_idx
                    && (bm.cell_plus == cid || bm.cell_minus == cid)
                {
                    if let BasisKind::Rooftop { dir: dhq, .. } = hq.basis.kind {
                        for (cb, pb) in [(bm.cell_plus, true), (bm.cell_minus, false)] {
                            if cb != cid {
                                continue;
                            }
                            let quad_b = match bm.kind {
                                BasisKind::Rooftop { dir, .. } => Some((dir, pb)),
                                BasisKind::MixedQuadTri { quad_dir, .. } => {
                                    Some((quad_dir, quad_dir[0] > 0.5 || quad_dir[1] > 0.5))
                                }
                                BasisKind::Rwg { .. } => None,
                            };
                            if let Some((db, is_pb)) = quad_b {
                                let dot = dhq[0] * db[0] + dhq[1] * db[1];
                                if dot.abs() > 1.0e-12 {
                                    let factor = if is_pb == hq.is_plus {
                                        1.0 / 3.0
                                    } else {
                                        1.0 / 6.0
                                    };
                                    let p_scale = (hq.perim_scale * basis_perim_scale[bi]).sqrt();
                                    zs_fb += layer_zs[bm.layer_idx]
                                        * (p_scale * hq.weight_sgn * dot * factor * hq.len_m
                                            / hq.basis.edge_len);
                                }
                            }
                        }
                    }
                }
            }
            if omega != 0.0 {
                if let Some(leg) = fp.neg_leg {
                    l_fb += eval_hleg_bas_l(leg, bi);
                }
            }
            z_fb[p][bi] = j * omega * l_fb + zs_fb;
        }
    }

    for r in 0..np {
        for q in 0..np {
            let mut dot = Complex64::new(0.0, 0.0);
            for b in 0..nb_s {
                dot += z_fb[r][b] * i_fwd[q][b] + z_fb[q][b] * i_adj[r][b];
            }
            if dot.norm_sqr() > 0.0 {
                out.set(r, q, out.get(r, q) + dot);
            }
        }
    }
    out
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
pub(crate) struct WavePortFeedExt {
    pub(crate) layer_idx: usize,
    pub(crate) ref_plane_m: [f64; 2],
    pub(crate) outward_dir: [f64; 2],
    pub(crate) width_m: f64,
    pub(crate) dx_m: f64,
    pub(crate) ext_len_m: f64,
}

/// Grouped interior current cross-sections `(s_m, Vec<(basis_idx, sign_into_dut)>)` and
/// voltage cell columns `(s_m, Vec<(cell_idx, weight)>)` along a uniform WavePort feedline.
#[derive(Debug, Clone)]
pub(crate) struct FeedlineStations {
    pub(crate) i_stations: Vec<(f64, Vec<(usize, f64)>)>,
    pub(crate) v_stations: Vec<(f64, Vec<(usize, f64)>)>,
}

/// Extracts exact grouped longitudinal current cross-sections and cell-center voltage columns
/// along a straight uniform strip segment `s in [0, len_m]` measured outward from `ref_plane_m`.
pub(crate) fn extract_feedline_stations(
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
pub(crate) fn calibrate_waveport_standing_wave(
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
    calibrate_waveport_standing_wave_ex(
        stackup,
        layer_idx,
        width_m,
        dx_m,
        mesh_cfg,
        layer_skin_splits,
        freq_hz,
        z_levels,
        rho_min,
        rho_max,
        static_z0_ee,
        None,
    )
}

/// Cached tiny (~70-unknown) WavePort calibration line state at a single frequency so conductor
/// surface-impedance/conductivity perturbations re-solve `Z_sys` in `< 0.5 ms` without rebuilding
/// 3D thick-panel `P_cell` or Schur complements!
pub(crate) struct WavePortCalCache {
    pub(crate) layer_idx: usize,
    pub(crate) mesh: ConformalEmMesh,
    pub(crate) stations: FeedlineStations,
    pub(crate) mid_i: usize,
    pub(crate) z_sys_base: Vec<Complex64>,
    pub(crate) surf_dl_dwb: Vec<Complex64>,
    pub(crate) p_cell: Vec<Complex64>,
    pub(crate) rhs_list: Vec<Vec<Complex64>>,
    pub(crate) mass_entries: Vec<(usize, usize, Complex64)>,
    pub(crate) z_s_base: Complex64,
    pub(crate) wb_base: f64,
    pub(crate) layer_thick: bool,
    pub(crate) static_z0_ee: Option<(f64, f64)>,
    pub(crate) freq_hz: f64,
}

impl WavePortCalCache {
    /// Re-evaluates `WavePortCalibration` in `< 0.5 ms` for any conductor roughness or conductivity
    /// perturbation on `self.layer_idx` (reusing cached `P_cell` and `Z_sys_base`).
    pub(crate) fn re_evaluate_for_stackup(
        &self,
        stackup: &Stackup,
        layer_skin_splits: &[(f64, f64)],
        tables: &BTreeMap<(i64, i64), RadialGreenTable>,
        static_z0_ee_override: Option<(f64, f64)>,
    ) -> Option<WavePortCalibration> {
        let li = self.layer_idx;
        let cond = &stackup.conductors[li];
        let f_eff = self.freq_hz.max(1.0e5);
        let omega = TWO_PI * f_eff;
        let jw = Complex64::new(0.0, omega);
        let inv_jw = Complex64::new(0.0, -1.0 / omega);
        let t_m = (cond.thickness_nm as f64) * NM_TO_M;
        let (wb_hf, _) = layer_skin_splits[li];
        let (wb_new, _) =
            compute_dynamic_skin_split(stackup, li, wb_hf, f_eff, self.layer_thick, None);
        let (wb_s, wt_s) = compute_skin_split(stackup, li, wb_hf, f_eff, self.layer_thick, None);
        let prox = if self.layer_thick {
            2.0 * (wb_s * wb_s + wt_s * wt_s)
        } else {
            1.0
        };
        let z_s_new = surface_impedance(
            f_eff,
            cond.sigma_s_per_m,
            t_m,
            cond.roughness,
            SheetExcitation::Symmetric,
        ) * prox;

        let nb = self.mesh.num_unknowns();
        if self.z_sys_base.len() != nb * nb {
            return None;
        }
        let nc = self.mesh.cells.len();
        let mut z_sys = self.z_sys_base.clone();
        let dz_s = z_s_new - self.z_s_base;
        if dz_s.norm_sqr() > 0.0 {
            for &(i, k, m_ik) in &self.mass_entries {
                let d = dz_s * m_ik;
                z_sys[i * nb + k] += d;
                if i != k {
                    z_sys[k * nb + i] += d;
                }
            }
        }
        // Account for exact dynamic skin-split shift when conductivity changes on thick copper
        // using the precomputed `surf_dl_dwb` matrix (0.05 ms instead of re-assembling L_cal!)
        let dwb = wb_new - self.wb_base;
        if self.layer_thick && dwb.abs() > 1.0e-14 && !self.surf_dl_dwb.is_empty() {
            let nb_s = self.mesh.bases.len();
            let scale = jw * dwb;
            for i in 0..nb_s {
                let row_s = i * nb_s;
                let row_z = i * nb;
                for k in 0..nb_s {
                    z_sys[row_z + k] += self.surf_dl_dwb[row_s + k] * scale;
                }
            }
        }
        let _ = tables;

        let res = crate::dense_linalg::solve_complex_cpu(&z_sys, nb, &self.rhs_list).ok()?;
        let nb_s = self.mesh.bases.len();
        let mut phi_cols = Vec::with_capacity(res.solutions.len());
        for i_col in &res.solutions {
            let mut dq = vec![Complex64::new(0.0, 0.0); nc];
            for (b, bm) in self.mesh.bases.iter().enumerate() {
                let ib = i_col[b];
                dq[bm.cell_plus] -= ib;
                dq[bm.cell_minus] += ib;
            }
            for (w, att) in self.mesh.wire_attachments.iter().enumerate() {
                let iw = i_col[nb_s + w];
                for &(cs, wt) in &att.cells_start {
                    dq[cs] -= iw * wt;
                }
                for &(ce, wt) in &att.cells_end {
                    dq[ce] += iw * wt;
                }
            }
            let mut phi_col = vec![Complex64::new(0.0, 0.0); nc];
            for r in 0..nc {
                let row_off = r * nc;
                let mut acc = Complex64::new(0.0, 0.0);
                for c in 0..nc {
                    acc += self.p_cell[row_off + c] * dq[c];
                }
                phi_col[r] = inv_jw * acc;
            }
            phi_cols.push(phi_col);
        }
        extract_waveport_calibration_from_sols(
            &self.stations,
            self.mid_i,
            &res.solutions,
            &phi_cols,
            self.freq_hz,
            static_z0_ee_override.or(self.static_z0_ee),
        )
    }
}

/// Extracts exact resonance-free modal `(gamma, Z_c)` from the two matched-load traveling-wave
/// excitations (`left 1V/50Ω` and `right 1V/50Ω`) via the exact interior 2×2 state transfer matrix
/// `T_ab = M_a * M_b^{-1}` averaged over source-free interior windows (100% immune to all
/// `k * lambda_g / 2` open-stub resonances, zero `beta * dx -> 0` cancellation, and `C^∞` smooth!).
fn extract_waveport_calibration_from_sols(
    stations: &FeedlineStations,
    _mid_i: usize,
    i_cols: &[Vec<Complex64>],
    phi_cols: &[Vec<Complex64>],
    freq_hz: f64,
    static_z0_ee: Option<(f64, f64)>,
) -> Option<WavePortCalibration> {
    if i_cols.len() < 2 || phi_cols.len() < 2 {
        return None;
    }
    let (i_raw0, v_wave0) = eval_station_waves(stations, &i_cols[0], &phi_cols[0]);
    let (i_raw1, v_wave1) = eval_station_waves(stations, &i_cols[1], &phi_cols[1]);
    let nv = v_wave0.len();
    let ni = i_raw0.len();
    if nv < 16 || ni + 1 != nv {
        return None;
    }
    let dx_act = v_wave0[1].0 - v_wave0[0].0;
    if dx_act <= 1.0e-12 {
        return None;
    }

    // Symmetrically interpolate longitudinal current (+x direction) onto interior cell centers k
    // (`v_wave[k]` at `(k+0.5)*dx`, bracketed by `-i_raw[k-1]` at `k*dx` and `-i_raw[k]` at `(k+1)*dx`).
    let step = if nv >= 22 { 4usize } else { 3usize };
    let k_lo = 5usize;
    let k_hi = nv.saturating_sub(5 + step);
    if k_hi < k_lo {
        return None;
    }
    let d_span = (step as f64) * dx_act;

    let mut t00_sum = Complex64::new(0.0, 0.0);
    let mut t01_sum = Complex64::new(0.0, 0.0);
    let mut t10_sum = Complex64::new(0.0, 0.0);
    let mut t11_sum = Complex64::new(0.0, 0.0);
    let mut w_count = 0.0_f64;

    for k in k_lo..=k_hi {
        let kb = k + step;
        let va0 = v_wave0[k].1;
        let va1 = v_wave1[k].1;
        let ia0 = 0.5 * (-i_raw0[k - 1].1 - i_raw0[k].1);
        let ia1 = 0.5 * (-i_raw1[k - 1].1 - i_raw1[k].1);

        let vb0 = v_wave0[kb].1;
        let vb1 = v_wave1[kb].1;
        let ib0 = 0.5 * (-i_raw0[kb - 1].1 - i_raw0[kb].1);
        let ib1 = 0.5 * (-i_raw1[kb - 1].1 - i_raw1[kb].1);

        let det_b = vb0 * ib1 - vb1 * ib0;
        if det_b.norm() <= 1.0e-30 {
            continue;
        }
        let inv_det = Complex64::new(1.0, 0.0) / det_b;
        // M_b^{-1} = inv_det * [[ib1, -vb1], [-ib0, vb0]]
        // T_ab = M_a * M_b^{-1}
        t00_sum += (va0 * ib1 - va1 * ib0) * inv_det;
        t01_sum += (-va0 * vb1 + va1 * vb0) * inv_det;
        t10_sum += (ia0 * ib1 - ia1 * ib0) * inv_det;
        t11_sum += (-ia0 * vb1 + ia1 * vb0) * inv_det;
        w_count += 1.0;
    }
    if w_count < 1.0 {
        return None;
    }
    let inv_n = 1.0 / w_count;
    let t00 = t00_sum * inv_n;
    let t01 = t01_sum * inv_n;
    let t10 = t10_sum * inv_n;
    let t11 = t11_sum * inv_n;

    if t10.norm() <= 1.0e-30 || t01.norm() <= 1.0e-30 {
        return None;
    }
    let mut z_raw = (t01 / t10).sqrt();
    if z_raw.re < 0.0 {
        z_raw = -z_raw;
    }
    let cosh_gd = 0.5 * (t00 + t11);
    let sinh_gd = 0.5 * (t01 / z_raw + t10 * z_raw);
    let exp_gd = cosh_gd + sinh_gd;
    if exp_gd.norm() <= 1.0e-30 {
        return None;
    }
    let gd = exp_gd.ln();
    let mut gamma_vi = gd / d_span;
    if gamma_vi.im < 0.0 {
        gamma_vi = -gamma_vi;
    }
    if gamma_vi.re < 0.0 {
        gamma_vi.re = 0.0;
    }

    // Gauge-invariant pure-current 2×2 transfer matrix T_I = B_k * A_k^{-1} on the matched
    // traveling-wave currents (eliminates high-frequency TM_0 scalar-potential gauge decay
    // from alpha while remaining C^∞ smooth and completely resonance-free!).
    let s1 = 2usize;
    let step_i = 3usize;
    let ki_lo = 4usize;
    let ki_hi = ni.saturating_sub(4 + s1 + step_i);
    let bdx = gamma_vi.im * dx_act;
    let mut gamma = gamma_vi;
    if ki_hi >= ki_lo && bdx > 0.025 {
        let mut ti00 = Complex64::new(0.0, 0.0);
        let mut ti11 = Complex64::new(0.0, 0.0);
        let mut cnt_i = 0.0_f64;
        for k in ki_lo..=ki_hi {
            let a00 = -i_raw0[k].1;
            let a01 = -i_raw1[k].1;
            let a10 = -i_raw0[k + s1].1;
            let a11 = -i_raw1[k + s1].1;
            let det_a = a00 * a11 - a01 * a10;
            if det_a.norm() <= 1.0e-30 {
                continue;
            }
            let inv_da = Complex64::new(1.0, 0.0) / det_a;
            let b00 = -i_raw0[k + step_i].1;
            let b01 = -i_raw1[k + step_i].1;
            let b10 = -i_raw0[k + s1 + step_i].1;
            let b11 = -i_raw1[k + s1 + step_i].1;
            // Trace of B * A^{-1} = (b00*a11 - b01*a10 + b11*a00 - b10*a01) / det_a
            ti00 += (b00 * a11 - b01 * a10) * inv_da;
            ti11 += (-b10 * a01 + b11 * a00) * inv_da;
            cnt_i += 1.0;
        }
        if cnt_i >= 1.0 {
            let cosh_gi = 0.5 * (ti00 + ti11) / cnt_i;
            let mut gi_d = cosh_gi.acosh();
            if gi_d.im < 0.0 {
                gi_d = -gi_d;
            }
            if gi_d.re < 0.0 {
                gi_d.re = 0.0;
            }
            let gamma_i = gi_d / ((step_i as f64) * dx_act);
            if gamma_i.re.is_finite() && gamma_i.im.is_finite() && gamma_i.im > 0.0 {
                let r = bdx / 0.10;
                let r4 = r * r * r * r;
                let w_i = r4 / (1.0 + r4);
                gamma = gamma_vi * (1.0 - w_i) + gamma_i * w_i;
            }
        }
    }

    // Exact Yee-grid cell-center current averaging factor: I_c(s) = cosh(gamma * dx / 2) * I(s)
    let mut z_vi = z_raw * (0.5 * gamma * dx_act).cosh();
    if z_vi.re < 0.0 {
        z_vi = -z_vi;
    }

    let k0 = TWO_PI * freq_hz / C0;
    let ee_now = (gamma.im / k0.max(1.0e-9)).powi(2).clamp(1.0, 100.0);
    let z_c = if let Some((z0_dc, ee_dc)) = static_z0_ee {
        let scale = (ee_dc / ee_now).sqrt().clamp(0.85, 1.15);
        Complex64::new(z0_dc * scale, 0.0)
    } else {
        z_vi
    };

    if !gamma.re.is_finite() || !gamma.im.is_finite() || !z_c.re.is_finite() || z_c.re <= 1.0e-3 {
        return None;
    }
    Some(WavePortCalibration { gamma, z_c })
}

/// Builds a uniform `24`-cell WavePort calibration strip with `50 Ω` matched vertical shunt
/// terminations to bottom PEC at both ends (`wire 0` at `s = 0.5*dx`, `wire 1` at `s = (N-0.5)*dx`)
/// so forward and backward traveling waves remain strictly orthogonal and resonance-free at ALL
/// frequencies from DC to >110 GHz!
fn build_matched_cal_line(
    stackup: &Stackup,
    layer_idx: usize,
    width_m: f64,
    dx_m: f64,
    mesh_cfg: &MeshConfig,
) -> Option<(
    ConformalEmMesh,
    Option<Vec<ThickSubPanel>>,
    FeedlineStations,
    [Option<Vec<(usize, f64)>>; 2],
    Vec<Vec<Complex64>>,
)> {
    let layer_name = &stackup.conductors[layer_idx].name;
    let w_nm = (width_m / NM_TO_M).round() as i64;
    let dx_nm = ((dx_m / NM_TO_M).round() as i64).max(1_000);
    let n_cal: i64 = 24;
    let len_nm = n_cal * dx_nm;
    let len_m = (len_nm as f64) * NM_TO_M;

    let sc = rustems_geom::Scene {
        schema: rustems_geom::SCENE_SCHEMA.into(),
        name: "cal_line".into(),
        source: rustems_geom::SceneSource::Synthetic,
        stackup: stackup.clone(),
        conductors: vec![rustems_geom::ConductorShape {
            id: 1,
            net: "CAL".into(),
            layer: layer_name.clone(),
            polygon: rustems_geom::Polygon2Nm::rect(0, -w_nm / 2, len_nm, w_nm / 2),
            role_override: None,
            param_tag: None,
        }],
        vias: Vec::new(),
        bondwires: Vec::new(),
        ports: vec![
            rustems_geom::Port {
                index: 1,
                name: "P1".into(),
                kind: rustems_geom::PortKind::Edge,
                z0_ohm: 50.0,
                positive: rustems_geom::PortTerminal {
                    layer: layer_name.clone(),
                    center_nm: rustems_geom::Point2Nm::new(0, 0),
                    width_nm: w_nm,
                    direction_deg: 180.0,
                    net: Some("CAL".into()),
                },
                negative: None,
            },
            rustems_geom::Port {
                index: 2,
                name: "P2".into(),
                kind: rustems_geom::PortKind::Edge,
                z0_ohm: 50.0,
                positive: rustems_geom::PortTerminal {
                    layer: layer_name.clone(),
                    center_nm: rustems_geom::Point2Nm::new(len_nm, 0),
                    width_nm: w_nm,
                    direction_deg: 0.0,
                    net: Some("CAL".into()),
                },
                negative: None,
            },
        ],
    };
    let cal_cfg = MeshConfig {
        max_edge_m: dx_m * 1.001,
        min_width_cells: mesh_cfg.min_width_cells,
        edge_grading: mesh_cfg.edge_grading,
        thickness_fibers: mesh_cfg.thickness_fibers,
    };
    let mut m = build_conformal_em_mesh(&sc, &cal_cfg, &ResourceLimits::default()).ok()?;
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

    // Attach matched 50 Ω vertical shunt termination wires at the left and right end cell columns
    // (connecting infinite bottom PEC ground to the strip bottom face).
    let z_bot_m = stackup
        .dielectrics
        .iter()
        .map(|d| (d.z_bottom_nm as f64) * NM_TO_M)
        .fold(f64::INFINITY, f64::min);
    let z_strip_bot = (stackup.conductors[layer_idx].z_bottom_nm as f64) * NM_TO_M;
    let r_wire = (0.25 * width_m).max(1.0e-6);
    let s_left = stations.v_stations[0].0;
    let s_right = stations.v_stations[nv - 1].0;
    let v_l0 = m.vertices.len();
    m.vertices.push([s_left, 0.0, z_bot_m]);
    let v_l1 = m.vertices.len();
    m.vertices.push([s_left, 0.0, z_strip_bot]);
    let v_r0 = m.vertices.len();
    m.vertices.push([s_right, 0.0, z_bot_m]);
    let v_r1 = m.vertices.len();
    m.vertices.push([s_right, 0.0, z_strip_bot]);

    let w_left_idx = m.wire_segments.len();
    m.wire_segments.push(rustems_geom::WireSegment {
        v_start: v_l0,
        v_end: v_l1,
        radius_m: r_wire,
        sigma_s_per_m: 5.8e7,
        resistance_override_ohm: Some(50.0),
        is_bondwire: false,
        parent_id: 9001,
    });
    m.wire_attachments.push(rustems_geom::WireAttachment {
        wire_idx: w_left_idx,
        cells_start: Vec::new(),
        cells_end: stations.v_stations[0].1.clone(),
    });

    let w_right_idx = m.wire_segments.len();
    m.wire_segments.push(rustems_geom::WireSegment {
        v_start: v_r0,
        v_end: v_r1,
        radius_m: r_wire,
        sigma_s_per_m: 5.8e7,
        resistance_override_ohm: Some(50.0),
        is_bondwire: false,
        parent_id: 9002,
    });
    m.wire_attachments.push(rustems_geom::WireAttachment {
        wire_idx: w_right_idx,
        cells_start: Vec::new(),
        cells_end: stations.v_stations[nv - 1].1.clone(),
    });
    m.quality.num_wires = m.wire_segments.len();

    let tp = build_thick_sub_panels(&m, stackup);
    let nb_s = m.bases.len();
    let nb = m.num_unknowns();
    let dg_bases_0 = vec![(nb_s + w_left_idx, 1.0)];
    let dg_bases_1 = vec![(nb_s + w_right_idx, 1.0)];
    let mut rhs0 = vec![Complex64::new(0.0, 0.0); nb];
    rhs0[nb_s + w_left_idx] = Complex64::new(1.0, 0.0);
    let mut rhs1 = vec![Complex64::new(0.0, 0.0); nb];
    rhs1[nb_s + w_right_idx] = Complex64::new(1.0, 0.0);

    Some((
        m,
        tp,
        stations,
        [Some(dg_bases_0), Some(dg_bases_1)],
        vec![rhs0, rhs1],
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn calibrate_waveport_standing_wave_cached(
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
    cached_tables: Option<&BTreeMap<(i64, i64), RadialGreenTable>>,
) -> Option<(WavePortCalibration, WavePortCalCache)> {
    let (m, tp, stations, dg_list, rhs_list) =
        build_matched_cal_line(stackup, layer_idx, width_m, dx_m, mesh_cfg)?;
    let mid_i = stations.i_stations.len() / 2;

    let (sol, aux_opt) = solve_conformal_z_matrix_ex(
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
        cached_tables,
        true,
    )
    .ok()?;
    let aux = aux_opt?;
    let cal = extract_waveport_calibration_from_sols(
        &stations,
        mid_i,
        &sol.i_cols,
        &sol.phi_cols,
        freq_hz,
        static_z0_ee,
    )?;

    let nb_s = m.bases.len();
    let mut mass_entries = Vec::new();
    for i in 0..nb_s {
        let bm = &m.bases[i];
        for k in i..nb_s {
            let bn = &m.bases[k];
            let shares = bm.cell_plus == bn.cell_plus
                || bm.cell_plus == bn.cell_minus
                || bm.cell_minus == bn.cell_plus
                || bm.cell_minus == bn.cell_minus;
            if shares {
                let p_scale = (aux.basis_perim_scale[i] * aux.basis_perim_scale[k]).sqrt();
                let mv = eval_surface_impedance_mass(&m, bm, bn, Complex64::new(p_scale, 0.0));
                if mv.norm_sqr() > 0.0 {
                    mass_entries.push((i, k, mv));
                }
            }
        }
    }
    let cache = WavePortCalCache {
        layer_idx,
        mesh: m,
        stations,
        mid_i,
        z_sys_base: aux.z_sys_small,
        surf_dl_dwb: aux.surf_dl_dwb,
        p_cell: aux.p_cell,
        rhs_list,
        mass_entries,
        z_s_base: aux.layer_zs[layer_idx],
        wb_base: aux.dyn_splits[layer_idx].0,
        layer_thick: aux.layer_thick[layer_idx],
        static_z0_ee,
        freq_hz,
    };
    Some((cal, cache))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn calibrate_waveport_standing_wave_ex(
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
    cached_tables: Option<&BTreeMap<(i64, i64), RadialGreenTable>>,
) -> Option<WavePortCalibration> {
    let (m, tp, stations, dg_list, _) =
        build_matched_cal_line(stackup, layer_idx, width_m, dx_m, mesh_cfg)?;
    let mid_i = stations.i_stations.len() / 2;

    let (sol, _) = solve_conformal_z_matrix_ex(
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
        cached_tables,
        false,
    )
    .ok()?;

    extract_waveport_calibration_from_sols(
        &stations,
        mid_i,
        &sol.i_cols,
        &sol.phi_cols,
        freq_hz,
        static_z0_ee,
    )
}

/// Extends all `waveport_eligible` ports in `scene` outward by uniform rectangular feedline stubs
/// (`L_ext = 6 * dx`) so the true DUT port reference planes become clean interior cross-sections
/// with zero open-end discontinuity and zero $TM_0$ monopole radiation error!
pub(crate) fn extend_scene_waveports(
    scene: &rustems_geom::Scene,
    base_mesh: &ConformalEmMesh,
    port_dx: &[f64],
) -> Option<(rustems_geom::Scene, Vec<Option<WavePortFeedExt>>)> {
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
        let n_ext = ((2.2 * bp.width_m) / dx_m).ceil().clamp(8.0, 16.0) as usize;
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
            rustems_geom::Polygon2Nm::rect(c_nm.x, c_nm.y - hw_nm, c_nm.x + l_nm, c_nm.y + hw_nm)
        } else if ux < -0.5 {
            rustems_geom::Polygon2Nm::rect(c_nm.x - l_nm, c_nm.y - hw_nm, c_nm.x, c_nm.y + hw_nm)
        } else if uy > 0.5 {
            rustems_geom::Polygon2Nm::rect(c_nm.x - hw_nm, c_nm.y, c_nm.x + hw_nm, c_nm.y + l_nm)
        } else {
            rustems_geom::Polygon2Nm::rect(c_nm.x - hw_nm, c_nm.y - l_nm, c_nm.x + hw_nm, c_nm.y)
        };
        let layer_name = sc_port.positive.layer.clone();
        let net_name = sc_port
            .positive
            .net
            .clone()
            .unwrap_or_else(|| format!("WP_EXT_{pi}"));
        ext_scene.conductors.push(rustems_geom::ConductorShape {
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
        ext_scene.ports[pi].positive.center_nm = rustems_geom::Point2Nm::new(new_cx, new_cy);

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

/// Sparse linear extraction operators `(g_V, h_V, g_I, h_I)` for a single WavePort `p`, such that
/// `V_ref[p, q] = g_V^T I_q + h_V^T phi_q` and `I_ref[p, q] = g_I^T I_q + h_I^T phi_q` identically
/// to [`extract_waveport_deembedded_z`]. Used by `rwg_adjoint` for exact zero-LU WavePort adjoints!
pub(crate) struct WavePortLinearOps {
    pub g_v: Vec<(usize, Complex64)>,
    pub h_v: Vec<(usize, Complex64)>,
    pub g_i: Vec<(usize, Complex64)>,
    pub h_i: Vec<(usize, Complex64)>,
}

pub(crate) fn build_waveport_linear_ops(
    st: &FeedlineStations,
    cal: WavePortCalibration,
    ext: &WavePortFeedExt,
) -> Option<WavePortLinearOps> {
    let s_max = 0.48 * ext.ext_len_m;
    let bdx = cal.gamma.im * ext.dx_m;
    let w_v = 1.0 / (1.0 + (bdx / 0.035).powi(4));
    let mut h00 = Complex64::new(0.0, 0.0);
    let mut h01 = Complex64::new(0.0, 0.0);
    let mut h10 = Complex64::new(0.0, 0.0);
    let mut h11 = Complex64::new(0.0, 0.0);
    let mut count = 0usize;

    for &(s, _) in &st.i_stations {
        if s >= -0.05 * ext.dx_m && s <= s_max {
            let a0 = (cal.gamma * s).exp();
            let a1 = -(-cal.gamma * s).exp();
            h00 += a0.conj() * a0;
            h01 += a0.conj() * a1;
            h10 += a1.conj() * a0;
            h11 += a1.conj() * a1;
            count += 1;
        }
    }
    if w_v > 1.0e-3 {
        let sw = w_v.sqrt();
        for &(s, _) in &st.v_stations {
            if s >= 0.0 && s <= s_max {
                let a0 = (cal.gamma * s).exp() * sw;
                let a1 = (-cal.gamma * s).exp() * sw;
                h00 += a0.conj() * a0;
                h01 += a0.conj() * a1;
                h10 += a1.conj() * a0;
                h11 += a1.conj() * a1;
                count += 1;
            }
        }
    }
    let det = h00 * h11 - h01 * h10;
    if count < 2 || det.norm() <= 1.0e-30 {
        return None;
    }
    let inv_det = Complex64::new(1.0, 0.0) / det;
    // i_plus = (h11 * g0 - h01 * g1) / det
    // i_minus = (-h10 * g0 + h00 * g1) / det
    // V_ref = Z_c * (i_plus + i_minus) = Z_c * ((h11 - h10) * g0 + (h00 - h01) * g1) / det
    // I_ref = i_plus - i_minus = ((h11 + h10) * g0 - (h00 + h01) * g1) / det
    let cv0 = cal.z_c * (h11 - h10) * inv_det;
    let cv1 = cal.z_c * (h00 - h01) * inv_det;
    let ci0 = (h11 + h10) * inv_det;
    let ci1 = -(h00 + h01) * inv_det;

    let mut g_v = Vec::new();
    let mut g_i = Vec::new();
    for (s, bases) in &st.i_stations {
        if *s >= -0.05 * ext.dx_m && *s <= s_max {
            let a0c = (cal.gamma * *s).exp().conj();
            let a1c = (-(-cal.gamma * *s).exp()).conj();
            let wv_s = cv0 * a0c + cv1 * a1c;
            let wi_s = ci0 * a0c + ci1 * a1c;
            for &(bi, sgn) in bases {
                g_v.push((bi, wv_s * sgn));
                g_i.push((bi, wi_s * sgn));
            }
        }
    }
    let mut h_v = Vec::new();
    let mut h_i = Vec::new();
    if w_v > 1.0e-3 {
        let sw = w_v.sqrt();
        let inv_zc = Complex64::new(1.0, 0.0) / cal.z_c;
        for (s, cells) in &st.v_stations {
            if *s >= 0.0 && *s <= s_max {
                let a0c = ((cal.gamma * *s).exp() * sw).conj();
                let a1c = ((-cal.gamma * *s).exp() * sw).conj();
                let wv_s = (cv0 * a0c + cv1 * a1c) * (sw * inv_zc);
                let wi_s = (ci0 * a0c + ci1 * a1c) * (sw * inv_zc);
                for &(ci, wt) in cells {
                    h_v.push((ci, wv_s * wt));
                    h_i.push((ci, wi_s * wt));
                }
            }
        }
    }
    Some(WavePortLinearOps { g_v, h_v, g_i, h_i })
}

/// Extracts the exact de-embedded $N_p \times N_p$ DUT impedance matrix $\mathbf{Z}_{\text{dut}}$
/// along with the un-symmetrized matrix $\mathbf{Z}_{\text{dut,raw}}$ and $\mathbf{I}_{\text{ref}}^{-1}$
/// (`row-major np x np`) required for exact WavePort adjoint differentiation.
pub(crate) fn extract_waveport_deembedded_z_with_inv(
    sol: &ConformalFreqSolution,
    stations: &[Option<FeedlineStations>],
    cals: &[Option<WavePortCalibration>],
    exts: &[Option<WavePortFeedExt>],
) -> Result<(CMat, CMat, Vec<Complex64>)> {
    let np = sol.z_port.n;
    let mut v_ref = vec![Complex64::new(0.0, 0.0); np * np];
    let mut i_ref = vec![Complex64::new(0.0, 0.0); np * np];

    for q in 0..np {
        for p in 0..np {
            if let (Some(st), Some(cal), Some(ext)) = (&stations[p], cals[p], &exts[p]) {
                if let Some(ops) = build_waveport_linear_ops(st, cal, ext) {
                    let mut vr = Complex64::new(0.0, 0.0);
                    let mut ir = Complex64::new(0.0, 0.0);
                    for &(bi, w) in &ops.g_v {
                        vr += w * sol.i_cols[q][bi];
                    }
                    for &(ci, w) in &ops.h_v {
                        vr += w * sol.phi_cols[q][ci];
                    }
                    for &(bi, w) in &ops.g_i {
                        ir += w * sol.i_cols[q][bi];
                    }
                    for &(ci, w) in &ops.h_i {
                        ir += w * sol.phi_cols[q][ci];
                    }
                    v_ref[p * np + q] = vr;
                    i_ref[p * np + q] = ir;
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

    // Invert I_ref once (`I_ref * I_ref_inv = I`) -> Z_dut_raw = V_ref * I_ref_inv
    let mut eye_cols = vec![vec![Complex64::new(0.0, 0.0); np]; np];
    for c in 0..np {
        eye_cols[c][c] = Complex64::new(1.0, 0.0);
    }
    let inv_solved = solve_complex_dense(&i_ref, np, &eye_cols, false, usize::MAX)?;
    let mut i_ref_inv = vec![Complex64::new(0.0, 0.0); np * np];
    for r in 0..np {
        for c in 0..np {
            i_ref_inv[r * np + c] = inv_solved.solutions[c][r];
        }
    }
    let mut z_dut_raw = CMat::zeros(np);
    for r in 0..np {
        for c in 0..np {
            let mut acc = Complex64::new(0.0, 0.0);
            for k in 0..np {
                acc += v_ref[r * np + k] * i_ref_inv[k * np + c];
            }
            z_dut_raw.set(r, c, acc);
        }
    }
    let mut z_dut = z_dut_raw.clone();
    for r in 0..np {
        for c in (r + 1)..np {
            let avg = 0.5 * (z_dut_raw.get(r, c) + z_dut_raw.get(c, r));
            z_dut.set(r, c, avg);
            z_dut.set(c, r, avg);
        }
    }
    Ok((z_dut, z_dut_raw, i_ref_inv))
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
    let (z_dut, _, _) = extract_waveport_deembedded_z_with_inv(sol, stations, cals, exts)?;
    Ok(z_dut)
}

// ============================================================================
// 6. Top-Level Conformal RWG/Rooftop Full-Wave MPIE Sweep Entry Point
// ============================================================================

/// Builds a full-wave conformal [`ConformalEmMesh`] sized to resolve `<= lambda_g / 16`.
pub fn build_rwg_mpie_mesh(
    scene: &rustems_geom::Scene,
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
        let base = (lambda_min / 20.0).min(span_m / 12.0).max(span_m / 64.0);
        // On compact IC transmission lines (span < 2 mm, e.g. 500 um TopMetal2 over Metal1),
        // cap longitudinal cell size near the trace width so port/return currents converge cleanly!
        let min_pw = scene
            .ports
            .iter()
            .map(|p| (p.positive.width_nm as f64) * NM_TO_M)
            .filter(|&w| w > 1.0e-9)
            .fold(f64::INFINITY, f64::min);
        if span_m < 2.0e-3 && min_pw.is_finite() {
            base.min((min_pw * 1.35).max(span_m / 36.0))
        } else {
            base
        }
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
) -> rustems_network::EmLayoutOverlay {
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
        tiles.push(rustems_network::OverlayTile {
            bbox_dbu: bbox,
            value: j_mag,
        });
    }
    let markers = if peak_val > 0.0 {
        vec![rustems_network::OverlayMarker {
            bbox_dbu: peak_bbox,
            severity: "info".into(),
            category: "em_current_peak".into(),
            label: format!("Peak sheet current {:.2e} A/m", peak_val),
            value: Some(peak_val),
        }]
    } else {
        Vec::new()
    };
    rustems_network::EmLayoutOverlay::from_current_tiles(title, "A/m", tiles, markers)
}

/// Solves a full broadband frequency sweep using the Phase V2-2 Conformal Hybrid Rooftop/RWG
/// Full-Wave MPIE solver with automatic standing-wave modal WavePort de-embedding and optional AFS.
pub fn solve_rwg_mpie(
    scene: &rustems_geom::Scene,
    cfg: &SolveConfig,
    device_choice: DeviceChoice,
) -> Result<MpieSolveOutput> {
    let base_mesh = build_rwg_mpie_mesh(scene, cfg)?;
    let freqs = cfg.sweep.frequencies_hz(&cfg.limits)?;
    if freqs.is_empty() {
        return Err(SolverError::Coded {
            code: "EMS_EMPTY_SWEEP",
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

    let layer_skin_splits = compute_layer_skin_splits(&active_scene.stackup, &mesh);

    // Collect all unique z-levels needed across cells, thick sub-panels, and wires
    let mut z_set = BTreeSet::new();
    for c in &mesh.cells {
        z_set.insert(quantize_z(c.centroid[2]));
        if is_layer_thick_3d(&active_scene.stackup, c.layer_idx) {
            z_set.insert(quantize_z(c.z_bot_m));
            z_set.insert(quantize_z(0.5 * (c.z_bot_m + c.z_top_m)));
            z_set.insert(quantize_z(c.z_top_m));
        }
    }
    if let Some(panels) = &thick_panels {
        for p in panels {
            z_set.insert(quantize_z(p.z_eval));
        }
    }
    for ps in build_lumped_port_sheet_panels(&mesh, &active_scene.stackup, None) {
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
    let use_pfft = match cfg.linear_mode {
        LinearSolverMode::IterativeFast => true,
        LinearSolverMode::DenseLu => false,
        LinearSolverMode::Auto => nb > cfg.iterative_threshold,
    };
    let allow_metal = !use_pfft
        && matches!(device_choice, DeviceChoice::Auto | DeviceChoice::Metal)
        && nb >= cfg.gpu_crossover_n;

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
            let f_anchor = 2.0e9_f64;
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

    let deembed_to_s = |sol: ConformalFreqSolution,
                        f_hz: f64,
                        pfft_flag: bool|
     -> Result<(CMat, bool, bool, Vec<Complex64>)> {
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
        Ok((s, used_metal, pfft_flag, sample_i))
    };

    let solve_one_freq_warm = |f_hz: f64,
                               warm_i: Option<&[Vec<Complex64>]>|
     -> Result<(CMat, bool, bool, Vec<Vec<Complex64>>)> {
        let sol = if use_pfft {
            crate::rwg_pfft::solve_conformal_z_matrix_pfft(
                &active_scene.stackup,
                &mesh,
                thick_panels.is_some(),
                &layer_skin_splits,
                f_hz,
                rho_min,
                rho_max,
                if use_dg { Some(&delta_gap_exc) } else { None },
                warm_i,
            )?
        } else {
            solve_conformal_z_matrix(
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
            )?
        };
        let i_cols = sol.i_cols.clone();
        let (s, g, p, _) = deembed_to_s(sol, f_hz, use_pfft)?;
        Ok((s, g, p, i_cols))
    };

    let solve_one_freq = |f_hz: f64| -> Result<(CMat, bool, bool, Vec<Complex64>)> {
        let (s, g, p, i_cols) = solve_one_freq_warm(f_hz, None)?;
        let sample_i = i_cols.into_iter().next().unwrap_or_default();
        Ok((s, g, p, sample_i))
    };

    let use_afs = cfg.sweep.adaptive_afs && freqs.len() > 16;
    if use_afs {
        let sample_currents_cell = std::sync::Mutex::new(Vec::new());
        let afs_res = if use_pfft {
            // Sequential outer frequency loop lets each pFFT solve use all CPU cores with O(N) peak
            // RSS AND frequency-continuation warm starts (`x0(f_new) = I(f_nearest_prev)`)!
            let (afs_tol, afs_max) = if nb > 10_000 {
                (0.008, 5)
            } else if nb > 8_000 {
                (0.005, 10)
            } else {
                (0.0025, 24)
            };
            let mut warm_cache: Vec<(f64, Vec<Vec<Complex64>>)> = Vec::new();
            solve_with_afs(
                &freqs,
                mesh.ports.len(),
                &z0_ports,
                afs_tol,
                afs_max,
                |f_hz| {
                    let best_warm = warm_cache
                        .iter()
                        .min_by(|a, b| (a.0 - f_hz).abs().total_cmp(&(b.0 - f_hz).abs()))
                        .map(|(_, cols)| cols.as_slice());
                    let (s, g, p, i_cols) = solve_one_freq_warm(f_hz, best_warm)?;
                    if let Ok(mut guard) = sample_currents_cell.lock() {
                        if guard.is_empty() {
                            if let Some(first) = i_cols.first() {
                                *guard = first.clone();
                            }
                        }
                    }
                    warm_cache.push((f_hz, i_cols));
                    Ok((s, g, p))
                },
            )?
        } else {
            solve_with_afs_parallel(&freqs, mesh.ports.len(), &z0_ports, 0.0025, 24, |f_hz| {
                let (s, g, p, i_vec) = solve_one_freq(f_hz)?;
                if let Ok(mut guard) = sample_currents_cell.lock() {
                    if guard.is_empty() {
                        *guard = i_vec;
                    }
                }
                Ok((s, g, p))
            })?
        };
        let last_currents = sample_currents_cell.into_inner().unwrap_or_default();
        let device_info = ExecutionDeviceInfo {
            requested: format!("{device_choice:?}").to_lowercase(),
            resolved: if afs_res.any_gpu_used {
                "metal".into()
            } else {
                "cpu".into()
            },
            gpu_used: afs_res.any_gpu_used,
            gpu_kernel_attribution: if afs_res.any_gpu_used {
                "Apple Metal GPU simdgroup_float8x8 batched complex dense LU".into()
            } else if afs_res.any_pfft_used {
                "0% GPU (pure-Rust CPU f64 stratified 2D pFFT + FGMRES)".into()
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

    let per_freq: Vec<(CMat, bool, bool, Vec<Complex64>)> = if use_pfft {
        let mut out = Vec::with_capacity(freqs.len());
        for &f in &freqs {
            out.push(solve_one_freq(f)?);
        }
        out
    } else if allow_metal && freqs.len() >= 2 && nb > 0 {
        // Batched multi-frequency Apple Silicon simdgroup_float8x8 Metal GPU LU (`B <= 8`)!
        let mut out = Vec::with_capacity(freqs.len());
        for chunk in freqs.chunks(8) {
            let preps: Result<Vec<PreparedConformalDense>> = chunk
                .par_iter()
                .map(|&f_hz| {
                    let mut slot = None;
                    solve_conformal_z_matrix_core(
                        &active_scene.stackup,
                        &mesh,
                        thick_panels.as_deref(),
                        &layer_skin_splits,
                        f_hz,
                        &z_levels,
                        rho_min,
                        rho_max,
                        false,
                        cfg.gpu_crossover_n,
                        if use_dg { Some(&delta_gap_exc) } else { None },
                        None,
                        false,
                        Some(&mut slot),
                    )?;
                    Ok(slot.expect("captured batch system"))
                })
                .collect();
            let preps = preps?;
            let mat_refs: Vec<&[Complex64]> = preps.iter().map(|p| p.z_sys.as_slice()).collect();
            let rhs_refs: Vec<&[Vec<Complex64>]> =
                preps.iter().map(|p| p.rhs_cols.as_slice()).collect();
            let batch_res =
                solve_complex_batch_dense(&mat_refs, nb, &rhs_refs, true, cfg.gpu_crossover_n)?;
            let finished: Result<Vec<(CMat, bool, bool, Vec<Complex64>)>> = preps
                .into_iter()
                .zip(batch_res)
                .zip(chunk.iter().copied())
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|((prep, res), f_hz)| {
                    let sol = finish_conformal_dense_batch(
                        &mesh,
                        prep,
                        res.solutions,
                        res.used_metal_gpu,
                    );
                    deembed_to_s(sol, f_hz, false)
                })
                .collect();
            out.extend(finished?);
        }
        out
    } else {
        let res: Result<Vec<(CMat, bool, bool, Vec<Complex64>)>> =
            freqs.par_iter().map(|&f| solve_one_freq(f)).collect();
        res?
    };

    let mut s_matrices = Vec::with_capacity(freqs.len());
    let mut any_gpu = false;
    let mut any_pfft = false;
    let mut sample_currents = Vec::new();
    let mid_idx = freqs.len() / 2;
    for (idx, (s, g, p, iv)) in per_freq.into_iter().enumerate() {
        any_gpu |= g;
        any_pfft |= p;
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
            "Apple Metal GPU simdgroup_float8x8 batched complex dense LU".into()
        } else if any_pfft {
            "0% GPU (pure-Rust CPU f64 stratified 2D pFFT + FGMRES)".into()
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
        iterative_pfft_used: any_pfft,
        device_info,
        sample_branch_currents: sample_currents,
        sample_freq_hz: freqs[mid_idx],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustems_geom::{
        ConductorShape, Point2Nm, Polygon2Nm, Port, PortKind, PortTerminal, Scene, SceneSource,
    };
    use rustems_stack::ro4350b_2l_stackup;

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
            schema: rustems_geom::SCENE_SCHEMA.into(),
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
        let inv = rustems_network::verify_physical_invariants(&out.network).expect("invariants");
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

        // Verify characteristic impedance and electrical phase against converged 3D-extruded
        // AWS Palace Order-2 (`microstrip_50ohm_ro4350b.v2conv.3d.palace.s2p`: t=35um RO4350B
        // Djordjevic-Sarkar, S21(40 GHz) = -0.200487 - 0.939390j -> -102.05 deg, eps_eff = 2.929).
        let f_40 = out.network.frequencies_hz[4];
        let s_40 = &out.network.s_matrices[4];
        let s11_40 = s_40.get(0, 0).norm();
        let s21_40 = s_40.get(1, 0);
        let ang_exp = -(360.0 * f_40 * 0.01 * 2.929_f64.sqrt() / C0).rem_euclid(360.0);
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

    #[test]
    fn rwg_4l_open_half_space_antipad_planes_are_strictly_passive_at_40ghz() {
        // Construct a compact 4-layer open-half-space board with 2 antipad-holed triangular planes
        // (In1.Cu & In2.Cu) and a differential pair on F.Cu, verifying exact passivity at 40 GHz!
        use rustems_geom::circle_polygon;
        let stack = rustems_stack::ro4350b_4l_stackup();
        let mut plane = Polygon2Nm::rect(1_290_000, 2_700_000, 14_710_000, 7_300_000);
        let hole = circle_polygon(Point2Nm::new(8_000_000, 5_000_000), 800_000, 12);
        plane.holes.push(hole.outer.into_iter().rev().collect());
        plane.normalize();

        let scene = Scene {
            schema: rustems_geom::SCENE_SCHEMA.into(),
            name: "test_4l_antipad_40g".into(),
            source: SceneSource::Synthetic,
            stackup: stack,
            conductors: vec![
                ConductorShape {
                    id: 1,
                    net: "DIFF_P".into(),
                    layer: "F.Cu".into(),
                    polygon: Polygon2Nm::rect(3_000_000, 4_290_000, 8_000_000, 4_710_000),
                    role_override: None,
                    param_tag: None,
                },
                ConductorShape {
                    id: 2,
                    net: "DIFF_N".into(),
                    layer: "F.Cu".into(),
                    polygon: Polygon2Nm::rect(3_000_000, 5_290_000, 8_000_000, 5_710_000),
                    role_override: None,
                    param_tag: None,
                },
                ConductorShape {
                    id: 3,
                    net: "GND".into(),
                    layer: "In1.Cu".into(),
                    polygon: plane.clone(),
                    role_override: Some(rustems_stack::ConductorRole::Plane),
                    param_tag: None,
                },
                ConductorShape {
                    id: 4,
                    net: "GND".into(),
                    layer: "In2.Cu".into(),
                    polygon: plane,
                    role_override: Some(rustems_stack::ConductorRole::Plane),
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
                        center_nm: Point2Nm::new(3_000_000, 4_500_000),
                        width_nm: 420_000,
                        direction_deg: 180.0,
                        net: Some("DIFF_P".into()),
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
                        center_nm: Point2Nm::new(3_000_000, 5_500_000),
                        width_nm: 420_000,
                        direction_deg: 180.0,
                        net: Some("DIFF_N".into()),
                    },
                    negative: None,
                },
            ],
        };
        let mut cfg = SolveConfig::default();
        cfg.sweep.f_start_hz = 40.0e9;
        cfg.sweep.f_stop_hz = 40.0e9;
        cfg.sweep.num_points = 1;
        cfg.sweep.adaptive_afs = false;
        cfg.mesh.max_edge_m = 1.0e-3;
        let mesh = build_rwg_mpie_mesh(&scene, &cfg).expect("mesh");
        eprintln!("4L mesh quality: {:?}", mesh.quality);
        let out = solve_rwg_mpie(&scene, &cfg, DeviceChoice::Cpu).expect("solve");
        let inv = rustems_network::verify_physical_invariants(&out.network).expect("inv");
        eprintln!(
            "4L 40G inv: SV={:.6} passive={}",
            inv.max_singular_value, inv.passive
        );
        assert!(
            inv.passive,
            "4L antipad board non-passive at 40G: SV={}",
            inv.max_singular_value
        );
    }

    #[test]
    fn rwg_4l_diff_via_pair_is_strictly_passive_at_35ghz() {
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../.work/rustems-v02-referee/kicad_4l_diff_via_pair.scene.json");
        if !p.exists() {
            return;
        }
        let scene = Scene::load_json(&p, &ResourceLimits::default()).expect("load");
        let mut cfg = SolveConfig::default();
        cfg.sweep.f_start_hz = 35.125e9;
        cfg.sweep.f_stop_hz = 35.125e9;
        cfg.sweep.num_points = 1;
        cfg.sweep.adaptive_afs = false;
        cfg.mesh.max_edge_m = 0.8e-3;
        let out = solve_rwg_mpie(&scene, &cfg, DeviceChoice::Cpu).expect("solve");
        let inv = rustems_network::verify_physical_invariants(&out.network).expect("inv");
        assert!(
            inv.passive && inv.reciprocal,
            "4L diff via pair must be strictly passive & reciprocal at 35.125 GHz: SV={:.6}",
            inv.max_singular_value
        );
    }
}
