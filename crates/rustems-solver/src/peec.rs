// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Tier-1 Quasi-Static Stratified-Substrate Full-Coupled PEEC Engine (`DC–30 GHz` IC / `DC–5 GHz` PCB PDN).
//!
//! Discretizes arbitrary `rustems.scene.v1` geometries (planar traces, octagonal spirals,
//! multi-layer plates/MIM capacitors, ground planes with antipads, vertical vias, and 3D JEDEC
//! bondwires) into coupled inductive filaments (`Z_b(omega)`) and capacitive charge panels
//! (`P(omega)`), solving the exact complex-symmetric Mixed-Potential PEEC system:
//!
//! $$\left(Z_b(\omega) + \frac{1}{j\omega} A^T P(\omega) A\right) I_b = \frac{1}{j\omega} A^T P(\omega) I_{\text{ext}}$$
//!
//! which algebraically guarantees:
//! - Exact reciprocity ($Z_{\text{port}} = Z_{\text{port}}^T$, $\|S - S^T\|_\infty < 10^{-12}$)
//! - Passivity ($\sigma_{\max}(S) \le 1 + 10^{-7}$)
//! - Exact stratified dielectric + lossy silicon substrate capacitance/conductance ($P(\omega)$)
//!   and magnetic eddy-current + PEC image losses ($\Delta Z_{\text{mag}}(\omega)$) via
//!   [`StratifiedMedium`] and [`RadialGreenTable`]
//! - Bit-exact deterministic multi-threaded frequency sweeps (`1T == 4T == 12T`).

use std::collections::BTreeMap;
use std::f64::consts::PI;

use faer::Mat;
use faer::complex_native::c64;
use faer::prelude::SpSolver;
use num_complex::Complex64;
use rayon::prelude::*;
use rusteda_compute::device::DeviceChoice;
use rustems_geom::{ConductorShape, Point2Nm, Polygon2Nm, Scene, ring_contains_segment};
use rustems_network::{CMat, EmLayoutOverlay, NetworkData, OverlayMarker, OverlayTile, z_to_s};
use rustems_stack::{
    BoundaryKind, ConductorRole, MU0, NM_TO_M, RoughnessModel, SheetExcitation, Stackup, TWO_PI,
    surface_impedance,
};

use crate::config::{ExecutionDeviceInfo, SolveConfig};
use crate::dc::Islands;
use crate::dense_linalg::{FactoredComplexCpu, solve_complex_dense};
use crate::error::{Result, SolverError};
use crate::layered_green::{RadialGreenTable, StratifiedMedium};

/// Exact dielectric-facing EM elevation `z` (meters) for each stackup conductor layer.
///
/// Places bottom-side copper (`z_bottom < 0`, e.g. `B.Cu`) at its top dielectric interface (`z = 0`),
/// plates whose top face directly bounds a thin/high-k dielectric slab (e.g. `Metal5` beneath
/// `MIM_Si3N4`, or internal PCB planes touching a core above) at their top face, and all other
/// conductors at their bottom dielectric interface so dielectric thicknesses match the stackup
/// exactly.
#[must_use]
pub fn compute_layer_z_em(stackup: &Stackup) -> Vec<f64> {
    stackup
        .conductors
        .iter()
        .map(|cond| {
            let z_bot = cond.z_bottom_nm;
            let z_top = cond.z_bottom_nm + cond.thickness_nm;
            if z_bot < 0 {
                return (z_top as f64) * NM_TO_M;
            }
            // Check if z_top directly touches the bottom of a thin/high-k dielectric slab (e.g. MIM_Si3N4)
            // or an upper core above a plane layer (e.g. In1.Cu at 727..762um touching RO4350B_Top at 762um).
            let touches_special_upper = stackup.dielectrics.iter().any(|d| {
                if d.z_bottom_nm != z_top {
                    return false;
                }
                let slab_t_nm = d.z_top_nm - d.z_bottom_nm;
                let eps = d.model.complex_eps_r(10.0e9).re;
                (slab_t_nm > 0 && slab_t_nm <= 1_000 && eps > 4.5)
                    || (cond.role == ConductorRole::Plane && eps > 1.5)
            });
            let touches_lower_diel = stackup
                .dielectrics
                .iter()
                .any(|d| d.z_top_nm == z_bot && d.model.complex_eps_r(10.0e9).re > 1.5);
            if touches_special_upper && !touches_lower_diel {
                (z_top as f64) * NM_TO_M
            } else {
                (z_bot as f64) * NM_TO_M
            }
        })
        .collect()
}

/// Orientation of a 3D electrostatic surface charge panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanelFace {
    Horizontal,
    VerticalSidewall,
}

/// A 3D rectangular electrostatic surface charge sub-panel attached to an equipotential [`PeecNode`].
#[derive(Debug, Clone, PartialEq)]
pub struct SurfacePanel {
    /// Owning electrical node index (`0..nodes.len()`).
    pub node_idx: usize,
    pub center: [f64; 3],
    pub u_hat: [f64; 3],
    pub v_hat: [f64; 3],
    pub n_hat: [f64; 3],
    pub du: f64,
    pub dv: f64,
    pub face: PanelFace,
    pub wire_radius: f64,
    /// Quantized vertical sampling elevation (for `Horizontal` panels = `center[2]`; for
    /// `VerticalSidewall` panels = `center[2]`, which coincides with `z_q1`/`z_q3` table levels).
    pub z_eval: f64,
}

/// Equipotential Schur-complement lift state mapping nodal charges `q_node` to exact 3D surface
/// panel charges `q_panel = L_lift * q_node` for zero-factorization reciprocal adjoints.
#[derive(Debug, Clone)]
pub struct PanelLiftState {
    pub panels: Vec<SurfacePanel>,
    /// Row-major `N_panels x N_nodes` matrix `L_lift = P_surf^{-1} B P_eff`.
    pub lift_mat: Vec<Complex64>,
    pub n_panels: usize,
    pub n_nodes: usize,
}

/// A capacitive charge cell (node) in the PEEC discretization.
#[derive(Debug, Clone, PartialEq)]
pub struct PeecNode {
    /// Topological node position in meters (branch/port attachment point).
    pub pos: [f64; 3],
    /// Exact geometric centroid of the capacitive charge panel in meters (equals `pos` on interior
    /// cells; shifted inward by `0.25 * du` on boundary half-cells `iu = 0, nu` so panels tile
    /// `[0, L]` with zero overhang and zero port-end capacitive gap!).
    pub panel_center: [f64; 3],
    pub u_hat: [f64; 3],
    pub v_hat: [f64; 3],
    pub du: f64,
    pub dv: f64,
    pub area: f64,
    /// Bottom elevation of the 3D conductor volume (meters; equals `pos[2]` for thin/wire nodes).
    pub z_bot: f64,
    /// Top elevation of the 3D conductor volume (meters; equals `pos[2]` for thin/wire nodes).
    pub z_top: f64,
    /// `true` when this node carries a 3D thick-metal surface charge enclosure (bottom + top +
    /// exposed vertical sidewalls condensed via exact equipotential Schur complement).
    pub is_thick_3d: bool,
    /// Which of the 4 horizontal perimeter faces `[neg_v, pos_v, neg_u, pos_u]` are exposed to
    /// dielectric (not buried inside an overlapping same-layer polygon).
    pub exposed_sidewalls: [bool; 4],
    pub layer_idx: Option<usize>,
    pub shape_idx: Option<usize>,
    pub bondwire_id: Option<u32>,
    pub bondwire_pt_idx: Option<usize>,
    pub wire_radius: f64,
    pub net: String,
}

/// Physical cross-section type of an inductive PEEC branch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BranchKind {
    PlanarBar,
    CylindricalVia {
        radius_m: f64,
        resistance_override_ohm: Option<f64>,
    },
    Bondwire {
        radius_m: f64,
    },
}

/// An inductive + resistive current filament connecting `n_start` to `n_end` (or PEC ground if `None`).
#[derive(Debug, Clone, PartialEq)]
pub struct PeecBranch {
    pub n_start: usize,
    /// `None` means the branch terminates directly on the stackup PEC bottom ground plane (`V = 0`).
    pub n_end: Option<usize>,
    pub p_start: [f64; 3],
    pub p_end: [f64; 3],
    pub mid: [f64; 3],
    pub dir: [f64; 3],
    pub perp: [f64; 3],
    pub length: f64,
    pub width: f64,
    pub thickness: f64,
    /// When `true` (thin subdivided 2D planar sheet with `t << W`), external inductance uses exact
    /// 2D zero-thickness sheet GMD (`0.22313 * w`) to maintain exact `L * C = eps_eff / c0^2`
    /// duality with 2D zero-thickness charge panels (while `surface_impedance` still uses `thickness`).
    pub is_thin_sheet: bool,
    /// When `true` (branch lies along an equipotential port terminal edge connecting parallel strips
    /// of the same port), enforces equipotential voltage across the port width without artificial
    /// transverse spreading inductance.
    pub is_port_tie: bool,
    /// Transverse/miter endpoint offsets `[dx, dy]` (m) from `nodes[n_start].pos` and `nodes[n_end].pos`
    /// for parallel 2D `(w x t)` volumetric filaments sharing equipotential cross-section nodes.
    pub offset_start: [f64; 2],
    pub offset_end: [f64; 2],
    /// For 2D `(w x t)` volumetric skin/proximity sub-filaments: exposed exterior perimeter (m)
    /// along which high-frequency skin current crowds (`Some(perim)` uses exact one-sided hydraulic
    /// surface resistance without double-counting GMD internal inductance; `None` uses symmetric slab).
    pub exposed_perim_m: Option<f64>,
    pub sigma: f64,
    pub roughness: RoughnessModel,
    pub layer_idx: Option<usize>,
    pub shape_idx: Option<usize>,
    pub via_id: Option<u32>,
    pub bondwire_id: Option<u32>,
    pub kind: BranchKind,
}

/// Port terminal node attachments.
#[derive(Debug, Clone)]
pub struct PeecPort {
    pub index: usize,
    pub z0_ohm: f64,
    pub width_m: f64,
    pub direction_deg: f64,
    /// `true` when the scene explicitly defines a two-terminal vertical lumped port (`negative`
    /// terminal on a distinct layer elevation), whose vertical current sheet carries physical
    /// vertical self & mutual partial inductance `L_port_z`.
    pub is_explicit_lumped: bool,
    pub pos_nodes: Vec<(usize, f64)>,
    pub neg_nodes: Vec<(usize, f64)>,
}

/// Precomputed frequency-independent 3D surface panels and near-field analytical `1/(4*pi*R)`
/// geometric integrals shared across all frequencies in a sweep (built once in parallel).
#[derive(Debug, Clone)]
pub struct PanelGeomCache {
    pub panels: Vec<SurfacePanel>,
    /// Exact analytical `1/(4*pi*R)` double-average for each panel `(i, i)`.
    pub self_inv_r_4pi: Vec<f64>,
    /// Sorted list of `(k, inv_r_over_4pi)` for all near-field pairs `k > i` within `d3 <= 2.85 * max_dim`.
    pub near_inv_r_4pi: Vec<Vec<(usize, f64)>>,
}

/// Complete geometry-discretized Tier-1 PEEC model.
#[derive(Debug, Clone)]
pub struct PeecModel {
    pub nodes: Vec<PeecNode>,
    pub branches: Vec<PeecBranch>,
    pub ports: Vec<PeecPort>,
    pub layer_z_em: Vec<f64>,
    /// Precomputed frequency-independent symmetric `N_b x N_b` free-space partial inductance (H).
    pub l_free: Vec<f64>,
    /// Precomputed 3D thick-metal surface panels & near-field `1/(4*pi*R)` cache (when thick 3D active).
    pub panel_cache: Option<PanelGeomCache>,
    pub bottom_is_pec: bool,
    pub z_bot_m: f64,
}

/// Output of a Tier-1 PEEC frequency sweep.
#[derive(Debug, Clone)]
pub struct PeecSolveOutput {
    pub network: NetworkData,
    pub num_nodes: usize,
    pub num_branches: usize,
    pub device_info: ExecutionDeviceInfo,
    /// Branch current phasors (A) for Port 1 excitation at the mid-band frequency (for overlay export).
    pub sample_branch_currents: Vec<Complex64>,
    pub sample_freq_hz: f64,
}

impl PeecModel {
    /// Exports a `rustlayout.overlay.v1` current-density heatmap from branch current phasors.
    #[must_use]
    pub fn build_current_overlay(
        &self,
        title: impl Into<String>,
        branch_currents: &[Complex64],
    ) -> EmLayoutOverlay {
        self.build_current_overlay_for_layer(title, branch_currents, None)
    }

    /// Exports a `rustlayout.overlay.v1` current-density heatmap optionally restricted to a
    /// single stackup conductor `layer_idx`.
    #[must_use]
    pub fn build_current_overlay_for_layer(
        &self,
        title: impl Into<String>,
        branch_currents: &[Complex64],
        layer_filter: Option<usize>,
    ) -> EmLayoutOverlay {
        let mut tiles = Vec::with_capacity(self.branches.len());
        let mut peak_val = 0.0_f64;
        let mut peak_bbox = [0_i64; 4];

        for (b, &i_c) in self.branches.iter().zip(branch_currents.iter()) {
            if let Some(want) = layer_filter
                && b.layer_idx != Some(want)
            {
                continue;
            }
            let j_mag = i_c.norm() / b.width.max(1.0e-9);
            let hw = 0.5 * b.width.max(1.0e-7);
            let x0 = b.p_start[0].min(b.p_end[0]) - hw;
            let x1 = b.p_start[0].max(b.p_end[0]) + hw;
            let y0 = b.p_start[1].min(b.p_end[1]) - hw;
            let y1 = b.p_start[1].max(b.p_end[1]) + hw;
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
            tiles.push(OverlayTile {
                bbox_dbu: bbox,
                value: j_mag,
            });
        }
        let markers = if peak_val > 0.0 {
            vec![OverlayMarker {
                bbox_dbu: peak_bbox,
                severity: "info".into(),
                category: "em_current_peak".into(),
                label: format!("Peak sheet current {:.2e} A/m", peak_val),
                value: Some(peak_val),
            }]
        } else {
            Vec::new()
        };
        EmLayoutOverlay::from_current_tiles(title, "A/m", tiles, markers)
    }
}

/// One piece of a ribbon conductor.
#[derive(Debug, Clone, PartialEq)]
struct RibbonCell {
    /// Rectangle whose first edge is the direction of current flow.
    rect: [Point2Nm; 4],
    /// Turns the current past a corner that is cut on its outer side only. Its flow direction
    /// can be the shorter edge.
    corner: bool,
}

/// Piece of a ribbon between two rungs `(l0, r0)` and `(l1, r1)`, which join its two sides.
struct RibbonPiece {
    l0: Point2Nm,
    l1: Point2Nm,
    r0: Point2Nm,
    r1: Point2Nm,
    /// Unit direction of flow, and the width across it.
    u: [f64; 2],
    w: f64,
    len: f64,
    area2: i128,
}

impl RibbonPiece {
    fn is_corner(&self) -> bool {
        self.l0 == self.l1 || self.r0 == self.r1
    }

    /// Straight piece between two parallel sides.
    fn arm(l0: Point2Nm, l1: Point2Nm, r0: Point2Nm, r1: Point2Nm) -> Option<Self> {
        let cross_i128 = |a: Point2Nm, b: Point2Nm, c: Point2Nm| -> i128 {
            i128::from(b.x - a.x) * i128::from(c.y - a.y)
                - i128::from(b.y - a.y) * i128::from(c.x - a.x)
        };
        let dlx = (l1.x - l0.x) as f64;
        let dly = (l1.y - l0.y) as f64;
        let drx = (r1.x - r0.x) as f64;
        let dry = (r1.y - r0.y) as f64;
        let ll = dlx.hypot(dly);
        let rl = drx.hypot(dry);
        if ll < 1.0 || rl < 1.0 {
            return None;
        }
        let dot = dlx * drx + dly * dry;
        let cross = dlx * dry - dly * drx;
        if dot <= 0.0 || cross.abs() > 3.0e-3 * ll * rl {
            return None;
        }
        let ux = dlx / ll;
        let uy = dly / ll;
        let w = ((r0.x - l0.x) as f64) * -uy + ((r0.y - l0.y) as f64) * ux;
        if !w.is_finite() || w <= 1.0 {
            return None;
        }
        let q = [l0, l1, r1, r0];
        let area2 = Polygon2Nm::ring_signed_area2(&q);
        if area2 <= 0 || (0..4).any(|i| cross_i128(q[i], q[(i + 1) % 4], q[(i + 2) % 4]) <= 0) {
            return None;
        }
        Some(Self {
            l0,
            l1,
            r0,
            r1,
            u: [ux, uy],
            w,
            len: 0.5 * (ll + rl),
            area2,
        })
    }

    /// Triangle at a corner that only one side cuts, with the other side at a single vertex.
    /// The current crosses it between the midpoints of the two rungs, parallel to the cut.
    fn corner(l0: Point2Nm, l1: Point2Nm, r0: Point2Nm, r1: Point2Nm) -> Option<Self> {
        let (cut, area2) = if r0 == r1 {
            ([l0, l1], Polygon2Nm::ring_signed_area2(&[l0, l1, r0]))
        } else {
            ([r0, r1], Polygon2Nm::ring_signed_area2(&[l0, r1, r0]))
        };
        let dx = (cut[1].x - cut[0].x) as f64;
        let dy = (cut[1].y - cut[0].y) as f64;
        let len = dx.hypot(dy);
        let w = area2 as f64 / len;
        if area2 <= 0 || !w.is_finite() || w <= 1.0 {
            return None;
        }
        Some(Self {
            l0,
            l1,
            r0,
            r1,
            u: [dx / len, dy / len],
            w,
            len: 0.5 * len,
            area2,
        })
    }
}

/// Decomposes a constant-width (`w_max <= 1.5 * w_min`) single-centerline Manhattan or 45°/octagonal
/// ribbon polygon (such as a merged multi-turn spiral inductor, transformer winding, or meandered
/// trace) into strictly orthogonal oriented 4-vertex rectangles along its centerline.
///
/// The two sides of the ribbon are walked together. Where they run in parallel they bound an arm.
/// Where a chamfer cuts only the outer side of a turn, the sides have unequal vertex counts, and
/// the triangle between the cut and the inner vertex becomes a corner cell of the same area.
///
/// Returns `None` for any 4-vertex shape, polygon with holes, broad plate (`total_len < 1.5 * w`),
/// or polygon whose exact `i128` signed area does not equal the sum of its pieces, so existing
/// 4-vertex scenes and broad ground planes with antipads remain bit-exact unchanged.
fn try_decompose_ribbon_rects(poly: &Polygon2Nm) -> Option<Vec<RibbonCell>> {
    if !poly.holes.is_empty() || poly.outer.len() < 6 {
        return None;
    }
    let n = poly.outer.len();
    let raw_area2 = Polygon2Nm::ring_signed_area2(&poly.outer);
    if raw_area2 == 0 {
        return None;
    }
    let mut pts = poly.outer.clone();
    let tot_a2 = if raw_area2 < 0 {
        pts.reverse();
        -raw_area2
    } else {
        raw_area2
    };
    let rung = |a: Point2Nm, b: Point2Nm| ((b.x - a.x) as f64).hypot((b.y - a.y) as f64);

    // Fewest corner cells first, so a ribbon whose sides pair up exactly never gets one.
    let mut best: Option<((usize, i128, i128, usize), Vec<RibbonPiece>)> = None;
    for c in 0..n {
        let left = |i: usize| pts[(c + 1 + i) % n];
        let right = |j: usize| pts[(c + n - j) % n];
        let (mut i, mut j) = (0, 0);
        let mut pieces: Vec<RibbonPiece> = Vec::new();
        let mut w_min = f64::INFINITY;
        let mut w_max = 0.0_f64;
        while i + j < n - 2 {
            let (l0, r0) = (left(i), right(j));
            if i + j + 2 <= n - 2 {
                if let Some(arm) = RibbonPiece::arm(l0, left(i + 1), r0, right(j + 1)) {
                    w_min = w_min.min(arm.w);
                    w_max = w_max.max(arm.w);
                    pieces.push(arm);
                    i += 1;
                    j += 1;
                    continue;
                }
            }
            // Only one side has a vertex here. It is the side that leaves the shorter rung.
            let (l1, r1) = (left(i + 1), right(j + 1));
            let (next_l, next_r) = (rung(l1, r0), rung(l0, r1));
            let limit = 1.5 * w_max;
            if rung(l0, r0) > limit || next_l.min(next_r) > limit {
                break;
            }
            let corner = if next_l < next_r {
                i += 1;
                RibbonPiece::corner(l0, l1, r0, r0)
            } else {
                j += 1;
                RibbonPiece::corner(l0, l0, r0, r1)
            };
            let Some(corner) = corner else { break };
            pieces.push(corner);
        }

        let ends_in_arms = pieces.first().is_some_and(|p| !p.is_corner())
            && pieces.last().is_some_and(|p| !p.is_corner());
        let sum_a2: i128 = pieces.iter().map(|p| p.area2).sum();
        let total_len: f64 = pieces.iter().map(|p| p.len).sum();
        if i + j != n - 2
            || !ends_in_arms
            || sum_a2 != tot_a2
            || w_max > 1.5 * w_min
            || total_len < 1.5 * w_max
        {
            continue;
        }
        let c1 = (c + 1) % n;
        let key = (
            pieces.iter().filter(|p| p.is_corner()).count(),
            i128::from(pts[c].x) + i128::from(pts[c1].x),
            i128::from(pts[c].y) + i128::from(pts[c1].y),
            c,
        );
        if best.as_ref().is_none_or(|(bk, _)| key < *bk) {
            best = Some((key, pieces));
        }
    }

    let (_, pieces) = best?;
    // Two arms that meet at a corner overlap up to its outer vertex, and the mesher trims them
    // at the miter. An arm next to a corner cell ends where the cell begins.
    let overlap = |k: usize, next: Option<usize>, a: Point2Nm, b: Point2Nm| {
        let piece = &pieces[k];
        if piece.is_corner() || next.is_none_or(|k| pieces[k].is_corner()) {
            return 0.0;
        }
        (0.5 * (((b.x - a.x) as f64) * piece.u[0] + ((b.y - a.y) as f64) * piece.u[1]).abs())
            .min(0.5 * piece.w)
    };
    let mut cells = Vec::with_capacity(pieces.len());
    for (k, piece) in pieces.iter().enumerate() {
        let &RibbonPiece { l0, l1, r0, r1, .. } = piece;
        let [ux, uy] = piece.u;
        let (nx, ny) = (-uy, ux);
        let m0x = 0.5 * (l0.x as f64 + r0.x as f64);
        let m0y = 0.5 * (l0.y as f64 + r0.y as f64);
        let m1x = 0.5 * (l1.x as f64 + r1.x as f64);
        let m1y = 0.5 * (l1.y as f64 + r1.y as f64);
        let e0 = overlap(k, k.checked_sub(1), l0, r0);
        let e1 = overlap(k, Some(k + 1).filter(|&k| k < pieces.len()), l1, r1);
        let p0x = m0x - e0 * ux;
        let p0y = m0y - e0 * uy;
        let p1x = m1x + e1 * ux;
        let p1y = m1y + e1 * uy;
        let hw = 0.5 * piece.w;
        let rect = [
            Point2Nm::new(
                (p0x - hw * nx).round() as i64,
                (p0y - hw * ny).round() as i64,
            ),
            Point2Nm::new(
                (p1x - hw * nx).round() as i64,
                (p1y - hw * ny).round() as i64,
            ),
            Point2Nm::new(
                (p1x + hw * nx).round() as i64,
                (p1y + hw * ny).round() as i64,
            ),
            Point2Nm::new(
                (p0x + hw * nx).round() as i64,
                (p0y + hw * ny).round() as i64,
            ),
        ];
        cells.push(RibbonCell {
            rect,
            corner: piece.is_corner(),
        });
    }
    Some(cells)
}

/// A scene whose ribbon conductors are split into cells.
struct ExpandedScene {
    scene: Scene,
    /// Index of the original conductor behind each conductor of `scene`.
    source: Vec<usize>,
    /// Conductors of `scene` that are corner cells.
    corner: Vec<bool>,
}

/// Expands decomposable ribbon conductors into per-segment oriented rectangles so PEEC routes them
/// through `discretize_oriented_quad` (thick-metal volumetric filaments + miter stitching) instead
/// of the coarse 12x12 general-plane grid. Returns `None` when nothing needs expansion.
fn expand_ribbon_conductors(scene: &Scene) -> Option<ExpandedScene> {
    let cells: Vec<_> = scene
        .conductors
        .iter()
        .map(|c| try_decompose_ribbon_rects(&c.polygon))
        .collect();
    if cells.iter().all(Option::is_none) {
        return None;
    }
    let mut conductors: Vec<ConductorShape> = Vec::with_capacity(scene.conductors.len());
    let mut source = Vec::with_capacity(scene.conductors.len());
    let mut corner = Vec::with_capacity(scene.conductors.len());
    let mut push = |shape: ConductorShape, orig_idx: usize, is_corner: bool| {
        let id = conductors.len() as u32 + 1;
        conductors.push(ConductorShape { id, ..shape });
        source.push(orig_idx);
        corner.push(is_corner);
    };
    for (orig_idx, (shape, cells)) in scene.conductors.iter().zip(cells).enumerate() {
        let Some(cells) = cells else {
            push(shape.clone(), orig_idx, false);
            continue;
        };
        for cell in cells {
            let mut segment = shape.clone();
            segment.polygon = Polygon2Nm {
                outer: cell.rect.to_vec(),
                holes: Vec::new(),
            };
            push(segment, orig_idx, cell.corner);
        }
    }
    let mut scene = scene.clone();
    scene.conductors = conductors;
    Some(ExpandedScene {
        scene,
        source,
        corner,
    })
}

/// Builds a conformal stratified PEEC model from a validated [`Scene`].
///
/// Returns `EMS_PEEC_DISCONNECTED` when the mesh would leave drawn metal open.
pub fn build_peec_model(scene: &Scene, cfg: &SolveConfig) -> Result<PeecModel> {
    let layout = scene;
    let expanded = expand_ribbon_conductors(layout);
    let scene = expanded.as_ref().map_or(layout, |e| &e.scene);
    let is_corner = |shape_idx: usize| expanded.as_ref().is_some_and(|e| e.corner[shape_idx]);
    let source = |shape_idx: usize| expanded.as_ref().map_or(shape_idx, |e| e.source[shape_idx]);
    let layer_z_em = compute_layer_z_em(&scene.stackup);
    let bottom_is_pec = scene.stackup.bottom_boundary == BoundaryKind::PerfectElectricConductor;
    let z_bot_m = scene
        .stackup
        .dielectrics
        .first()
        .map_or(0.0, |d| (d.z_bottom_nm as f64) * NM_TO_M);

    // Determine target segment length based on scene span and max frequency.
    let bb = scene.bbox().ok_or_else(|| SolverError::Coded {
        code: "EMS_PEEC_EMPTY",
        message: "cannot build PEEC model for an empty scene".into(),
    })?;
    let span_m = ((bb.width_nm().max(bb.height_nm())) as f64) * NM_TO_M;
    let f_max = cfg.sweep.f_stop_hz.max(1.0e9);
    let max_eps_r = scene
        .stackup
        .dielectrics
        .iter()
        .map(|d| d.model.complex_eps_r(f_max).re)
        .fold(1.0_f64, f64::max);
    let lambda_min = rustems_stack::C0 / (f_max * max_eps_r.sqrt());
    let auto_seg = if cfg.mesh.max_edge_m > 0.0 {
        cfg.mesh.max_edge_m
    } else {
        (span_m / 12.0).min(lambda_min / 15.0).max(span_m / 48.0)
    };
    // For thick 3D volumetric traces, size longitudinal stations from total 3D trace length so
    // complex multi-turn spirals stay <250 ms without coarsening compact 1-2 bar benchmarks.
    let total_3d_len_m: f64 = scene
        .conductors
        .iter()
        .enumerate()
        .filter(|&(shape_idx, _)| !is_corner(shape_idx))
        .filter_map(|(_, shape)| {
            let li = scene.stackup.conductor_index(&shape.layer)?;
            let cond = &scene.stackup.conductors[li];
            let t_m = (cond.thickness_nm as f64) * NM_TO_M;
            if cond.z_bottom_nm < 0 || t_m < 1.5e-6 {
                return None;
            }
            let (_, _, _, len_u, len_v) = oriented_quad_frame(shape)?;
            if len_u / len_v.max(1.0e-12) >= 1.5 && len_v <= 2.0 * auto_seg {
                Some(len_u)
            } else {
                None
            }
        })
        .sum();
    let vol_seg = if cfg.mesh.max_edge_m > 0.0 {
        cfg.mesh.max_edge_m
    } else {
        (total_3d_len_m / 24.0)
            .max(auto_seg)
            .min((lambda_min / 20.0).min(auto_seg * 3.5))
    };

    let mut nodes: Vec<PeecNode> = Vec::new();
    let mut branches: Vec<PeecBranch> = Vec::new();
    // Track which layers are identically on the infinite PEC bottom boundary (no floating nodes needed).
    let is_pec_ground_layer =
        |li: usize| -> bool { bottom_is_pec && (layer_z_em[li] - z_bot_m).abs() <= 1.0e-9 };

    // Compute narrowest port/signal feature width so wide reference planes resolve return current
    // directly underneath narrow microstrip/CPW lines cleanly.
    let min_port_w = scene
        .ports
        .iter()
        .map(|p| (p.positive.width_nm as f64) * NM_TO_M)
        .filter(|&w| w > 0.0)
        .fold(f64::INFINITY, f64::min);

    // 1. Discretize every non-PEC-bottom conductor shape into nodes & branches.
    for (shape_idx, shape) in scene.conductors.iter().enumerate() {
        let li = scene
            .stackup
            .conductor_index(&shape.layer)
            .ok_or_else(|| SolverError::Coded {
                code: "EMS_UNKNOWN_LAYER",
                message: format!("unknown conductor layer '{}'", shape.layer),
            })?;
        if is_pec_ground_layer(li) {
            continue;
        }
        let cond = &scene.stackup.conductors[li];
        let z_em = layer_z_em[li];
        let t_m = (cond.thickness_nm as f64) * NM_TO_M;

        if shape.polygon.outer.len() == 4 && shape.polygon.holes.is_empty() {
            // Collect exact port coordinates lying inside this shape on this layer so return bars
            // (e.g., Metal1 GSG ground bars beneath IC ports) always place a mesh node exactly at
            // each port center regardless of mesh size. Also anchor strictly-interior vias (like
            // symmetric inductor center-taps) while skipping end-of-bar vias that already sit at
            // bar endpoints so we never create tiny end slivers!
            let mut port_anchors_m: Vec<[f64; 2]> = Vec::new();
            for p in &scene.ports {
                if p.positive.layer == shape.layer
                    && shape.polygon.contains_point(p.positive.center_nm)
                {
                    port_anchors_m.push(p.positive.center_nm.to_meters());
                }
                if let Some(neg) = &p.negative {
                    if neg.layer == shape.layer && shape.polygon.contains_point(neg.center_nm) {
                        port_anchors_m.push(neg.center_nm.to_meters());
                    }
                }
            }
            for via in &scene.vias {
                if (via.lower_layer == shape.layer || via.upper_layer == shape.layer)
                    && shape.polygon.contains_point(via.center_nm)
                {
                    port_anchors_m.push(via.center_nm.to_meters());
                }
            }
            for bw in &scene.bondwires {
                for end_pt in [bw.start_nm, bw.end_nm] {
                    let pt2 = Point2Nm {
                        x: end_pt.x,
                        y: end_pt.y,
                    };
                    let ez_m = (end_pt.z as f64) * NM_TO_M;
                    if (ez_m - z_em).abs() <= t_m + 50.0e-6 && shape.polygon.contains_point(pt2) {
                        port_anchors_m.push(pt2.to_meters());
                    }
                }
            }
            discretize_oriented_quad(
                scene,
                &layer_z_em,
                shape_idx,
                li,
                shape,
                is_corner(shape_idx),
                z_em,
                t_m,
                cond.sigma_s_per_m,
                cond.roughness,
                auto_seg,
                vol_seg,
                min_port_w,
                cfg.mesh.min_width_cells,
                &port_anchors_m,
                &mut nodes,
                &mut branches,
            );
        } else {
            let drawn = &layout.conductors[source(shape_idx)];
            discretize_general_polygon(
                shape_idx,
                li,
                drawn,
                is_plane(drawn, cond.role),
                z_em,
                t_m,
                cond.sigma_s_per_m,
                cond.roughness,
                auto_seg,
                &mut nodes,
                &mut branches,
            )?;
        }
    }

    // 2. Galvanically stitch overlapping shapes on the same layer (mitered corners, T-junctions,
    //    KiCad pad-to-trace joins) WITHOUT double-counting overlapping resistance or capacitance.
    let owner: Vec<Option<usize>> = nodes.iter().map(|n| n.shape_idx).collect();
    let merged = stitch_same_layer_overlaps(scene, &mut nodes, &mut branches);
    let mut nodes_of: Vec<Vec<usize>> = vec![Vec::new(); layout.conductors.len()];
    for (owner, &node) in owner.into_iter().zip(&merged) {
        if let Some(shape_idx) = owner {
            nodes_of[source(shape_idx)].push(node);
        }
    }

    // 3. Recompute branch geometry after node merging and remove degenerate zero-length branches.
    clean_and_refresh_branches(&nodes, &mut branches);

    // 4. Add vertical via branches connecting lower_layer to upper_layer (and piercing any
    //    intermediate layers whose conductor polygon contains the via center without an antipad hole!).
    for via in &scene.vias {
        let li_lo = scene
            .stackup
            .conductor_index(&via.lower_layer)
            .ok_or_else(|| SolverError::Coded {
                code: "EMS_VIA_LAYER",
                message: format!("unknown via lower layer '{}'", via.lower_layer),
            })?;
        let li_hi = scene
            .stackup
            .conductor_index(&via.upper_layer)
            .ok_or_else(|| SolverError::Coded {
                code: "EMS_VIA_LAYER",
                message: format!("unknown via upper layer '{}'", via.upper_layer),
            })?;
        let cx = (via.center_nm.x as f64) * NM_TO_M;
        let cy = (via.center_nm.y as f64) * NM_TO_M;
        let r_m = (via.radius_nm as f64) * NM_TO_M;
        let z_lo_end = layer_z_em[li_lo].min(layer_z_em[li_hi]);
        let z_hi_end = layer_z_em[li_lo].max(layer_z_em[li_hi]);
        if (z_hi_end - z_lo_end) <= 1.0e-11 {
            continue;
        }
        let via_sigma = scene
            .stackup
            .vias
            .iter()
            .find(|v| {
                (v.lower_layer == via.lower_layer && v.upper_layer == via.upper_layer)
                    || (v.lower_layer == via.upper_layer && v.upper_layer == via.lower_layer)
            })
            .map_or(scene.stackup.conductors[li_hi].sigma_s_per_m, |v| {
                v.sigma_s_per_m
            });

        // Collect all layers along [z_lo_end, z_hi_end] that the via actually contacts:
        // always include endpoint layers (if they have copper or PEC), plus any intermediate layer
        // that has a same-net conductor polygon containing `via.center_nm` (not in an antipad hole).
        let mut contact_layers: Vec<(f64, usize)> = Vec::new();
        for (li, &z_l) in layer_z_em.iter().enumerate() {
            if z_l < z_lo_end - 1.0e-9 || z_l > z_hi_end + 1.0e-9 {
                continue;
            }
            let is_endpoint = li == li_lo || li == li_hi;
            let hits_copper = scene.conductors.iter().any(|sh| {
                scene.stackup.conductor_index(&sh.layer) == Some(li)
                    && (is_endpoint || sh.net == via.net || via.net.is_empty())
                    && sh.polygon.contains_point(via.center_nm)
            });
            let should_contact = if is_endpoint {
                is_pec_ground_layer(li)
                    || hits_copper
                    || find_nearest_node_on_layer(&nodes, scene, li, via.center_nm).is_some()
            } else {
                hits_copper
            };
            if should_contact {
                contact_layers.push((z_l, li));
            }
        }
        contact_layers.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        contact_layers.dedup_by_key(|&mut (_, li)| li);

        let total_h = (z_hi_end - z_lo_end).max(1.0e-11);
        for seg in contact_layers.windows(2) {
            let (z0, l0) = seg[0];
            let (z1, l1) = seg[1];
            let h_seg = (z1 - z0).abs();
            if h_seg <= 1.0e-11 {
                continue;
            }
            let l0_pec = is_pec_ground_layer(l0);
            let l1_pec = is_pec_ground_layer(l1);
            let n0 = if l0_pec {
                None
            } else {
                find_nearest_node_on_layer(&nodes, scene, l0, via.center_nm)
            };
            let n1 = if l1_pec {
                None
            } else {
                find_nearest_node_on_layer(&nodes, scene, l1, via.center_nm)
            };
            let (start_idx, end_opt, p_start, p_end) = match (n1, n0) {
                (Some(nh), Some(nl)) => (nh, Some(nl), [cx, cy, z1], [cx, cy, z0]),
                (Some(nh), None) if l0_pec => (nh, None, [cx, cy, z1], [cx, cy, z0]),
                (None, Some(nl)) if l1_pec => (nl, None, [cx, cy, z0], [cx, cy, z1]),
                _ => continue,
            };
            let (dir, len) = unit_vec_and_len(p_start, p_end);
            // Physical dielectric-gap height of the via cut between upper metal bottom and lower metal top
            let c_lo = &scene.stackup.conductors[l0];
            let c_hi = &scene.stackup.conductors[l1];
            let z_lo_top = ((c_lo.z_bottom_nm + c_lo.thickness_nm) as f64) * NM_TO_M;
            let z_hi_bot = (c_hi.z_bottom_nm as f64) * NM_TO_M;
            let phys_via_h = (z_hi_bot - z_lo_top).abs();
            let eff_via_len = if phys_via_h > 1.0e-8 && phys_via_h < len {
                phys_via_h
            } else {
                len.max(h_seg)
            };
            let seg_r_ov = via.resistance_override_ohm.map(|r| r * (h_seg / total_h));
            branches.push(PeecBranch {
                n_start: start_idx,
                n_end: end_opt,
                p_start,
                p_end,
                mid: midpoint(p_start, p_end),
                dir,
                perp: [1.0, 0.0, 0.0],
                length: eff_via_len,
                width: 2.0 * r_m,
                thickness: 2.0 * r_m,
                is_thin_sheet: false,
                is_port_tie: false,
                offset_start: [0.0, 0.0],
                offset_end: [0.0, 0.0],
                exposed_perim_m: None,
                sigma: via_sigma,
                roughness: RoughnessModel::Smooth,
                layer_idx: None,
                shape_idx: None,
                via_id: Some(via.id),
                bondwire_id: None,
                kind: BranchKind::CylindricalVia {
                    radius_m: r_m,
                    resistance_override_ohm: seg_r_ov,
                },
            });
        }
    }

    // 5. Add 3D JEDEC bondwire arches.
    for bw in &scene.bondwires {
        let pts = bw.sample_polyline_m();
        let r_m = (bw.radius_nm as f64) * NM_TO_M;
        if pts.len() < 2 {
            continue;
        }
        let mut bw_nodes: Vec<usize> = Vec::with_capacity(pts.len());
        for (idx, &p) in pts.iter().enumerate() {
            if idx == 0 || idx + 1 == pts.len() {
                // Stitch to nearest existing conductor node if within 4*radius or 40um
                let attach_tol = (6.0 * r_m).max(40.0e-6);
                if let Some(near) = find_nearest_node_3d(&nodes, p, attach_tol) {
                    bw_nodes.push(near);
                    continue;
                }
            }
            let seg_l = if idx == 0 {
                dist3(pts[0], pts[1]) * 0.5
            } else if idx + 1 == pts.len() {
                dist3(pts[idx - 1], pts[idx]) * 0.5
            } else {
                0.5 * (dist3(pts[idx - 1], pts[idx]) + dist3(pts[idx], pts[idx + 1]))
            };
            let nid = nodes.len();
            nodes.push(PeecNode {
                pos: p,
                panel_center: p,
                u_hat: [1.0, 0.0, 0.0],
                v_hat: [0.0, 1.0, 0.0],
                du: seg_l.max(2.0 * r_m),
                dv: TWO_PI * r_m,
                area: (TWO_PI * r_m * seg_l).max(1.0e-14),
                z_bot: p[2],
                z_top: p[2],
                is_thick_3d: false,
                exposed_sidewalls: [false; 4],
                layer_idx: None,
                shape_idx: None,
                bondwire_id: Some(bw.id),
                bondwire_pt_idx: Some(idx),
                wire_radius: r_m,
                net: bw.net.clone(),
            });
            bw_nodes.push(nid);
        }
        for i in 0..(pts.len() - 1) {
            let u = bw_nodes[i];
            let v = bw_nodes[i + 1];
            if u == v {
                continue;
            }
            let (dir, len) = unit_vec_and_len(pts[i], pts[i + 1]);
            let perp = orthogonal_unit(dir);
            branches.push(PeecBranch {
                n_start: u,
                n_end: Some(v),
                p_start: pts[i],
                p_end: pts[i + 1],
                mid: midpoint(pts[i], pts[i + 1]),
                dir,
                perp,
                length: len,
                width: 2.0 * r_m,
                thickness: 2.0 * r_m,
                is_thin_sheet: false,
                is_port_tie: false,
                offset_start: [0.0, 0.0],
                offset_end: [0.0, 0.0],
                exposed_perim_m: None,
                sigma: bw.sigma_s_per_m,
                roughness: RoughnessModel::Smooth,
                layer_idx: None,
                shape_idx: None,
                via_id: None,
                bondwire_id: Some(bw.id),
                kind: BranchKind::Bondwire { radius_m: r_m },
            });
        }
    }

    // Check resource limits.
    if branches.len() > cfg.limits.max_unknowns {
        return Err(SolverError::Coded {
            code: "EMS_LIMIT_UNKNOWNS",
            message: format!(
                "PEEC branch count {} exceeds max_unknowns {}",
                branches.len(),
                cfg.limits.max_unknowns
            ),
        });
    }

    // 6. Attach ports deterministically.
    let mut ports = Vec::with_capacity(scene.ports.len());
    for port in &scene.ports {
        let li_pos = scene
            .stackup
            .conductor_index(&port.positive.layer)
            .ok_or_else(|| SolverError::Coded {
                code: "EMS_PORT_LAYER",
                message: format!(
                    "port '{}' unknown layer '{}'",
                    port.name, port.positive.layer
                ),
            })?;
        let pos_nodes = attach_port_terminal(
            &nodes,
            scene,
            li_pos,
            port.positive.center_nm,
            port.positive.width_nm,
            port.positive.direction_deg,
        )?;

        let neg_nodes =
            if let Some(neg) = &port.negative {
                let li_neg = scene.stackup.conductor_index(&neg.layer).ok_or_else(|| {
                    SolverError::Coded {
                        code: "EMS_PORT_LAYER",
                        message: format!(
                            "port '{}' unknown negative layer '{}'",
                            port.name, neg.layer
                        ),
                    }
                })?;
                if is_pec_ground_layer(li_neg) {
                    Vec::new()
                } else {
                    attach_port_terminal(
                        &nodes,
                        scene,
                        li_neg,
                        neg.center_nm,
                        neg.width_nm,
                        neg.direction_deg,
                    )?
                }
            } else if !bottom_is_pec {
                // Non-PEC stackup (e.g. 4L PCB): reference the nearest explicit Plane layer in Z!
                let z_pos = layer_z_em[li_pos];
                let best_plane = scene
                    .stackup
                    .conductors
                    .iter()
                    .enumerate()
                    .filter(|&(idx, c)| idx != li_pos && c.role == ConductorRole::Plane)
                    .min_by(|&(ia, _), &(ib, _)| {
                        (layer_z_em[ia] - z_pos)
                            .abs()
                            .total_cmp(&(layer_z_em[ib] - z_pos).abs())
                    })
                    .map(|(idx, _)| idx);
                if let Some(li_ref) = best_plane {
                    attach_port_terminal(
                        &nodes,
                        scene,
                        li_ref,
                        port.positive.center_nm,
                        port.positive.width_nm,
                        port.positive.direction_deg,
                    )
                    .unwrap_or_default()
                } else {
                    Vec::new()
                }
            } else {
                // Bottom PEC ground plane IS V = 0 reference.
                Vec::new()
            };

        ports.push(PeecPort {
            index: port.index,
            z0_ohm: port.z0_ohm,
            width_m: ((port.positive.width_nm as f64) * NM_TO_M).max(1.0e-7),
            direction_deg: port.positive.direction_deg,
            is_explicit_lumped: port.negative.is_some(),
            pos_nodes,
            neg_nodes,
        });
    }

    check_continuity(layout, &nodes_of, nodes.len(), &branches, &ports, &|li| {
        is_pec_ground_layer(li)
    })?;

    // Identify shared negative-terminal return shapes (e.g., a single Metal1 ground bar carrying
    // physical return current between P1 and P2). Never turn branches on a shared return bar into
    // zero-impedance port ties, which would artificially short-circuit its return inductance/R!
    let mut neg_shape_ports: BTreeMap<usize, std::collections::BTreeSet<usize>> = BTreeMap::new();
    for (pi, port) in ports.iter().enumerate() {
        for &(nid, _) in &port.neg_nodes {
            if let Some(si) = nodes[nid].shape_idx {
                neg_shape_ports.entry(si).or_default().insert(pi);
            }
        }
    }
    let shared_neg_shapes: std::collections::BTreeSet<usize> = neg_shape_ports
        .into_iter()
        .filter(|(_, pset)| pset.len() >= 2)
        .map(|(si, _)| si)
        .collect();

    // Mark transverse branches whose both endpoints belong to the same port terminal as
    // equipotential port-edge ties so RF current enters parallel edge-graded strips naturally
    // in the true Maxwell eigenmode with zero spurious transverse spreading inductance!
    for b in &mut branches {
        let Some(ne) = b.n_end else { continue };
        let is_shared_return = b
            .shape_idx
            .is_some_and(|si| shared_neg_shapes.contains(&si));
        for port in &ports {
            let in_pos = port.pos_nodes.iter().any(|&(n, _)| n == b.n_start)
                && port.pos_nodes.iter().any(|&(n, _)| n == ne);
            let in_neg = !is_shared_return
                && port.neg_nodes.iter().any(|&(n, _)| n == b.n_start)
                && port.neg_nodes.iter().any(|&(n, _)| n == ne);
            if in_pos || in_neg {
                b.is_port_tie = true;
                break;
            }
        }
    }

    // 7. Precompute frequency-independent symmetric free-space partial inductance matrix L_0 in parallel.
    let nb = branches.len();
    let row_vecs: Vec<Vec<f64>> = (0..nb)
        .into_par_iter()
        .map(|i| {
            let mut row = vec![0.0_f64; nb];
            if branches[i].is_port_tie {
                return row;
            }
            row[i] = branch_self_inductance_ext(&branches[i]);
            for j in (i + 1)..nb {
                if !branches[j].is_port_tie {
                    row[j] = branch_mutual_inductance_free(&branches[i], &branches[j]);
                }
            }
            row
        })
        .collect();
    let mut l_free = vec![0.0_f64; nb * nb];
    for i in 0..nb {
        l_free[i * nb + i] = row_vecs[i][i];
        for j in (i + 1)..nb {
            let m = row_vecs[i][j];
            l_free[i * nb + j] = m;
            l_free[j * nb + i] = m;
        }
    }

    // 8. Precompute frequency-independent 3D surface panels & near-field 1/(4*pi*R) cache ONCE in parallel!
    let panel_cache = if nodes.iter().any(|n| n.is_thick_3d) {
        Some(build_panel_geom_cache(&nodes))
    } else {
        None
    };

    if let Some(ExpandedScene { source, .. }) = &expanded {
        for n in &mut nodes {
            n.shape_idx = n.shape_idx.map(|i| source[i]);
        }
        for b in &mut branches {
            b.shape_idx = b.shape_idx.map(|i| source[i]);
        }
    }

    Ok(PeecModel {
        nodes,
        branches,
        ports,
        layer_z_em,
        l_free,
        panel_cache,
        bottom_is_pec,
        z_bot_m,
    })
}

/// Solves a [`Scene`] across `cfg.sweep` using the Tier-1 Stratified-Substrate Full-Coupled PEEC engine.
pub fn solve_peec(
    scene: &Scene,
    cfg: &SolveConfig,
    device_choice: DeviceChoice,
) -> Result<PeecSolveOutput> {
    let freqs = cfg.sweep.frequencies_hz(&cfg.limits)?;
    let t_p0 = std::time::Instant::now();
    let model = build_peec_model(scene, cfg)?;
    let t_model_ms = t_p0.elapsed().as_secs_f64() * 1000.0;
    let nb = model.branches.len();
    let nn = model.nodes.len();
    let np = model.ports.len();
    let z0: Vec<f64> = model.ports.iter().map(|p| p.z0_ohm).collect();

    let mut device_info = ExecutionDeviceInfo::resolve(device_choice, nb, cfg.gpu_crossover_n);
    let allow_metal = device_info.gpu_used;

    // Precompute bounding radial range for stratified Green's function tables.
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
    let rho_max = (max_rho * 1.25).max(rho_min * 100.0);

    // Collect distinct quantized z elevations (1 nm resolution) separated by panels vs branches
    // so non-anchor frequencies never build unused panel Sommerfeld tables!
    let quantize_z = |z: f64| -> i64 { (z / NM_TO_M).round() as i64 };
    let z_levels_all = collect_model_z_levels(&model);
    let mut branch_z_set = std::collections::BTreeSet::new();
    for b in &model.branches {
        branch_z_set.insert(quantize_z(b.mid[2]));
    }
    let z_levels_branch: Vec<i64> = branch_z_set.into_iter().collect();

    // Electrically small thick-metal sweeps can reuse three panel condensations
    // at the endpoints and midpoint of log(f). The adjoint needs the panel
    // fields at each frequency and therefore does its own full condensations.
    let has_3d_panels = model
        .panel_cache
        .as_ref()
        .is_some_and(|c| c.panels.len() > nn);
    let f_max = freqs.iter().copied().fold(1.0e9_f64, f64::max);
    let max_eps_r = scene
        .stackup
        .dielectrics
        .iter()
        .map(|d| d.model.complex_eps_r(f_max).re)
        .fold(1.0_f64, f64::max);
    let lambda_min = rustems_stack::C0 / (f_max * max_eps_r.sqrt());
    let span_m = scene.bbox().map_or(max_rho, |b| {
        ((b.width_nm().max(b.height_nm())) as f64) * NM_TO_M
    });
    let use_anchor_p = has_3d_panels && freqs.len() > 4 && span_m < 0.12 * lambda_min;

    let t_p1 = std::time::Instant::now();
    let precomputed_p: Option<Vec<Vec<Complex64>>> = if use_anchor_p {
        let f_lo = freqs
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .max(1.0e5);
        let f_hi = freqs.iter().copied().fold(1.0e5_f64, f64::max);
        let l0 = f_lo.ln();
        let l1 = f_hi.ln();
        // 3 Chebyshev-Lobatto anchor nodes in log(f) (exact endpoints + midpoint)
        let anchor_logs = [l0, 0.5 * (l0 + l1), l1];
        let mut panel_z_set = std::collections::BTreeSet::new();
        if let Some(cache) = &model.panel_cache {
            for p in &cache.panels {
                panel_z_set.insert(quantize_z(p.z_eval));
            }
        }
        let z_levels_panel: Vec<i64> = panel_z_set.into_iter().collect();
        let mut z_pairs: Vec<(i64, i64)> = Vec::new();
        for (ia, &za) in z_levels_panel.iter().enumerate() {
            for &zb in &z_levels_panel[ia..] {
                z_pairs.push((za, zb));
            }
        }
        let media: Vec<StratifiedMedium> = anchor_logs
            .iter()
            .map(|&lf| StratifiedMedium::from_stackup(&scene.stackup, lf.exp()))
            .collect();
        let work_items: Vec<(usize, i64, i64)> = (0..3)
            .flat_map(|ai| z_pairs.iter().map(move |&(za, zb)| (ai, za, zb)))
            .collect();
        let built_tables: Vec<(usize, (i64, i64), RadialGreenTable)> = work_items
            .par_iter()
            .map(|&(ai, za, zb)| {
                let za_m = (za as f64) * NM_TO_M;
                let zb_m = (zb as f64) * NM_TO_M;
                let tbl = media[ai].build_radial_table(za_m, zb_m, rho_min, rho_max, 24);
                (ai, (za, zb), tbl)
            })
            .collect();
        let mut anchor_tables: Vec<BTreeMap<(i64, i64), RadialGreenTable>> =
            (0..3).map(|_| BTreeMap::new()).collect();
        for (ai, key, tbl) in built_tables {
            anchor_tables[ai].insert(key, tbl);
        }
        let h_scale = (rho_min * 20.0).max(1.0e-8);
        let anchor_ps: Result<Vec<Vec<Complex64>>> = (0..3)
            .into_par_iter()
            .map(|ai| {
                let tables = &anchor_tables[ai];
                let lookup = |za: f64, zb: f64| -> &RadialGreenTable {
                    let qa = quantize_z(za);
                    let qb = quantize_z(zb);
                    let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
                    &tables[&key]
                };
                let (pm, _) = assemble_condensed_p_matrix(
                    &model.nodes,
                    model.panel_cache.as_ref(),
                    lookup,
                    h_scale,
                    false,
                )?;
                Ok(pm)
            })
            .collect();
        let anchor_ps = anchor_ps?;
        let interp_ps: Vec<Vec<Complex64>> = freqs
            .iter()
            .map(|&freq_hz| {
                let lf = freq_hz.max(1.0e5).ln();
                let mut w = [0.0_f64; 3];
                for a in 0..3 {
                    let mut num = 1.0_f64;
                    let mut den = 1.0_f64;
                    for b in 0..3 {
                        if a != b {
                            num *= lf - anchor_logs[b];
                            den *= anchor_logs[a] - anchor_logs[b];
                        }
                    }
                    w[a] = if den.abs() > 1.0e-30 { num / den } else { 0.0 };
                }
                let mut pm = vec![Complex64::new(0.0, 0.0); nn * nn];
                for idx in 0..(nn * nn) {
                    pm[idx] = anchor_ps[0][idx] * w[0]
                        + anchor_ps[1][idx] * w[1]
                        + anchor_ps[2][idx] * w[2];
                }
                pm
            })
            .collect();
        Some(interp_ps)
    } else {
        None
    };

    let t_anchor_ms = t_p1.elapsed().as_secs_f64() * 1000.0;
    let t_p2 = std::time::Instant::now();
    let mid_idx = freqs.len() / 2;

    // Parallel frequency sweep (each frequency is completely independent and deterministic -> 1T == NT!).
    let per_freq: Result<Vec<(CMat, bool, Option<Vec<Complex64>>)>> = freqs
        .par_iter()
        .enumerate()
        .map(|(fi, &freq_hz)| {
            let capture_currents = fi == mid_idx;
            let p_override = precomputed_p.as_ref().map(|v| v[fi].as_slice());
            let zl = if p_override.is_some() {
                &z_levels_branch
            } else {
                &z_levels_all
            };
            solve_peec_single_freq(
                scene,
                &model,
                freq_hz,
                zl,
                rho_min,
                rho_max,
                allow_metal,
                cfg.gpu_crossover_n,
                capture_currents,
                p_override,
            )
        })
        .collect();
    let per_freq = per_freq?;
    let _ = (t_model_ms, t_anchor_ms, t_p2);

    let mut s_params = Vec::with_capacity(freqs.len());
    let mut any_gpu_used = false;
    let mut sample_branch_currents = Vec::new();
    for (z_port, used_gpu, maybe_i) in per_freq {
        any_gpu_used |= used_gpu;
        if let Some(ib) = maybe_i {
            sample_branch_currents = ib;
        }
        let s = z_to_s(&z_port, &z0)?;
        s_params.push(s);
    }

    // Honest GPU attribution: report Metal GPU only if Metal kernels actually executed.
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

    let network = NetworkData {
        num_ports: np,
        z0_ohm: z0,
        frequencies_hz: freqs.clone(),
        s_matrices: s_params,
    };

    Ok(PeecSolveOutput {
        network,
        num_nodes: nn,
        num_branches: nb,
        device_info,
        sample_branch_currents,
        sample_freq_hz: freqs[mid_idx],
    })
}

/// Solves the exact complex-symmetric PEEC system at a single frequency `freq_hz`.
#[allow(clippy::too_many_arguments)]
fn solve_peec_single_freq(
    scene: &Scene,
    model: &PeecModel,
    freq_hz: f64,
    z_levels: &[i64],
    rho_min: f64,
    rho_max: f64,
    allow_metal: bool,
    gpu_crossover_n: usize,
    capture_port1_currents: bool,
    p_mat_override: Option<&[Complex64]>,
) -> Result<(CMat, bool, Option<Vec<Complex64>>)> {
    let nb = model.branches.len();
    let nn = model.nodes.len();
    let np = model.ports.len();
    let f_eff = freq_hz.max(1.0e5); // guard f=0 Hz -> quasi-DC 100 kHz
    let omega = TWO_PI * f_eff;
    let j = Complex64::new(0.0, 1.0);
    let inv_jw = Complex64::new(0.0, -1.0 / omega);

    // 1. Build stratified radial Green's tables for all distinct unordered (z_a, z_b) pairs.
    //    When P(omega) is already provided via 3D anchor condensation, only smooth G_A eddy/image
    //    tables are needed for branches, so 18 radial samples achieve < 1e-6 accuracy 35% faster.
    let n_rad_tbl = if p_mat_override.is_some() { 18 } else { 28 };
    let medium = StratifiedMedium::from_stackup(&scene.stackup, f_eff);
    let mut tables: BTreeMap<(i64, i64), RadialGreenTable> = BTreeMap::new();
    for (ia, &za) in z_levels.iter().enumerate() {
        for &zb in &z_levels[ia..] {
            let za_m = (za as f64) * NM_TO_M;
            let zb_m = (zb as f64) * NM_TO_M;
            let tbl = medium.build_radial_table(za_m, zb_m, rho_min, rho_max, n_rad_tbl);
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

    // 2. Assemble complex-symmetric potential coefficient matrix P(omega) in C^{N_n x N_n}
    //    (with exact 3D thick-metal bottom+top+sidewall equipotential Schur condensation when active).
    let owned_p_mat;
    let p_mat: &[Complex64] = if let Some(pm) = p_mat_override {
        pm
    } else {
        let h_scale = (rho_min * 20.0).max(1.0e-8);
        let (pm, _) = assemble_condensed_p_matrix(
            &model.nodes,
            model.panel_cache.as_ref(),
            |za, zb| lookup_table(za, zb),
            h_scale,
            false,
        )?;
        owned_p_mat = pm;
        &owned_p_mat
    };

    // 3. Assemble complex-symmetric branch impedance matrix Z_b(omega) in C^{N_b x N_b}.
    //    Pre-index distinct branch z-levels into a flat O(1) lookup grid (eliminating O(nb^2 log nz) BTreeMap searches!).
    let mut bz_uniq: Vec<i64> = model
        .branches
        .iter()
        .map(|b| quantize_z(b.mid[2]))
        .collect();
    bz_uniq.sort_unstable();
    bz_uniq.dedup();
    let nbz = bz_uniq.len();
    let b_z_idx: Vec<usize> = model
        .branches
        .iter()
        .map(|b| bz_uniq.binary_search(&quantize_z(b.mid[2])).unwrap_or(0))
        .collect();
    let mut b_tbl_grid: Vec<&RadialGreenTable> = Vec::with_capacity(nbz * nbz);
    for &za in &bz_uniq {
        let za_m = (za as f64) * NM_TO_M;
        for &zb in &bz_uniq {
            b_tbl_grid.push(lookup_table(za_m, (zb as f64) * NM_TO_M));
        }
    }
    let mut z_b = vec![Complex64::new(0.0, 0.0); nb * nb];
    for i in 0..nb {
        let bi = &model.branches[i];
        if bi.is_port_tie {
            z_b[i * nb + i] = Complex64::new(1.0e-6, 0.0);
            continue;
        }
        let zi = b_z_idx[i];
        let z_int = branch_internal_impedance(bi, f_eff);
        let tbl_ii = b_tbl_grid[zi * nbz + zi];
        let dl_sub_ii =
            branch_substrate_delta_inductance(bi, bi, tbl_ii, model.bottom_is_pec, model.z_bot_m);
        let dx_cm_ii = bundle_common_mode_reactance(bi, bi, f_eff);
        z_b[i * nb + i] = z_int
            + Complex64::new(0.0, dx_cm_ii)
            + j * omega * (Complex64::new(model.l_free[i * nb + i], 0.0) + dl_sub_ii);

        for k in (i + 1)..nb {
            let bk = &model.branches[k];
            if bk.is_port_tie {
                continue;
            }
            let dot = dot3(bi.dir, bk.dir);
            if dot.abs() <= 1.0e-12 {
                continue;
            }
            let tbl_ik = b_tbl_grid[zi * nbz + b_z_idx[k]];
            let dl_sub_ik = branch_substrate_delta_inductance(
                bi,
                bk,
                tbl_ik,
                model.bottom_is_pec,
                model.z_bot_m,
            );
            let dx_cm_ik = bundle_common_mode_reactance(bi, bk, f_eff);
            let z_ik = Complex64::new(0.0, dx_cm_ik)
                + j * omega * (Complex64::new(model.l_free[i * nb + k], 0.0) + dl_sub_ik);
            z_b[i * nb + k] = z_ik;
            z_b[k * nb + i] = z_ik;
        }
    }

    // 4. Form exact complex-symmetric Mixed-Potential PEEC matrix:
    //    Z_sys = Z_b + (1 / (j*w)) * A^T * P * A
    //    Note: branch i has A[n_start, i] = +1, A[n_end, i] = -1 (if n_end is Some).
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

    // 5. Build port excitation vectors e_p (in R^{N_n}), P * e_p, and RHS_p = (1/(j*w)) A^T P e_p.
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

    // 6. Solve Z_sys * I_b = RHS (CPU faer or Apple Metal GPU when nb >= gpu_crossover_n).
    let (solutions, used_metal) = if nb > 0 {
        let res = solve_complex_dense(&z_sys, nb, &rhs_cols, allow_metal, gpu_crossover_n)?;
        (res.solutions, res.used_metal_gpu)
    } else {
        (vec![Vec::new(); np], false)
    };

    // 7. Extract exact symmetric open-circuit impedance matrix:
    //    Z_port[q, p] = (1/(j*w)) e_q^T P e_p - rhs_q^T * I_{b,p} + j*w * L_port_z[q, p]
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

    let sample_i = if capture_port1_currents && !solutions.is_empty() {
        Some(solutions[0].clone())
    } else {
        None
    };

    Ok((z_port, used_metal, sample_i))
}

// ============================================================================
// Geometry Discretization & Galvanic Overlap Stitching
// ============================================================================

fn is_plane(shape: &ConductorShape, layer_role: ConductorRole) -> bool {
    shape.role_override.unwrap_or(layer_role) == ConductorRole::Plane
}

/// Error for metal that the PEEC mesh would leave open.
fn disconnected(shape: &ConductorShape, problem: &str) -> SolverError {
    SolverError::Coded {
        code: "EMS_PEEC_DISCONNECTED",
        message: format!(
            "conductor {} (net '{}') on layer '{}': {problem}; draw it as straight arms that each \
             end on the metal they join, or solve without bondwires with `--tier full-wave`",
            shape.id, shape.net, shape.layer
        ),
    }
}

/// Checks that the mesh conducts wherever the drawn metal does. An open in the mesh solves without
/// complaint, as a broken trace.
///
/// Metal of the same layer must join all nodes of a signal conductor, and signal conductors that
/// overlap. The grid of a plane is coarse by design and may leave a cell on its own, so on a plane
/// only the port terminals must be joined.
fn check_continuity(
    layout: &Scene,
    nodes_of: &[Vec<usize>],
    num_nodes: usize,
    branches: &[PeecBranch],
    ports: &[PeecPort],
    is_pec_ground_layer: &dyn Fn(usize) -> bool,
) -> Result<()> {
    let mut islands = Islands::new(num_nodes);
    for b in branches {
        if let (BranchKind::PlanarBar, Some(end)) = (&b.kind, b.n_end) {
            islands.join(b.n_start, end);
        }
    }
    let terminals: std::collections::BTreeSet<usize> = ports
        .iter()
        .flat_map(|p| p.pos_nodes.iter().chain(&p.neg_nodes))
        .map(|&(node, _)| node)
        .collect();

    let mut signals: Vec<(&ConductorShape, usize)> = Vec::new();
    for (shape, nodes) in layout.conductors.iter().zip(nodes_of) {
        let Some(li) = layout.stackup.conductor_index(&shape.layer) else {
            continue;
        };
        if is_pec_ground_layer(li) {
            continue;
        }
        let Some(&first) = nodes.first() else {
            return Err(disconnected(shape, "the mesh misses it"));
        };
        if is_plane(shape, layout.stackup.conductors[li].role) {
            let mut on_plane = nodes.iter().filter(|n| terminals.contains(n));
            if let Some(&a) = on_plane.next() {
                let a = islands.root(a);
                if on_plane.any(|&b| islands.root(b) != a) {
                    return Err(disconnected(shape, "the mesh leaves its ports apart"));
                }
            }
            continue;
        }
        let island = islands.root(first);
        if nodes.iter().any(|&n| islands.root(n) != island) {
            return Err(disconnected(
                shape,
                "the mesh splits it into separate parts",
            ));
        }
        for &(other, other_island) in &signals {
            if other_island != island
                && other.layer == shape.layer
                && other.polygon.joins(&shape.polygon)
            {
                return Err(disconnected(
                    shape,
                    &format!("the mesh does not join it to conductor {}", other.id),
                ));
            }
        }
        signals.push((shape, island));
    }
    Ok(())
}

/// Computes the oriented frame `(origin, u2, v2, len_u, len_v)` of a 4-vertex quad.
pub(crate) fn oriented_quad_frame(
    shape: &ConductorShape,
) -> Option<([f64; 2], [f64; 2], [f64; 2], f64, f64)> {
    if shape.polygon.outer.len() != 4 || !shape.polygon.holes.is_empty() {
        return None;
    }
    let pts: [[f64; 2]; 4] = [
        shape.polygon.outer[0].to_meters(),
        shape.polygon.outer[1].to_meters(),
        shape.polygon.outer[2].to_meters(),
        shape.polygon.outer[3].to_meters(),
    ];
    let e01 = [pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]];
    let e12 = [pts[2][0] - pts[1][0], pts[2][1] - pts[1][1]];
    let l01 = e01[0].hypot(e01[1]);
    let l12 = e12[0].hypot(e12[1]);
    if l01 <= 1.0e-12 || l12 <= 1.0e-12 {
        return None;
    }
    if l01 >= l12 {
        Some((
            pts[0],
            [e01[0] / l01, e01[1] / l01],
            [e12[0] / l12, e12[1] / l12],
            l01,
            l12,
        ))
    } else {
        let e30 = [pts[0][0] - pts[3][0], pts[0][1] - pts[3][1]];
        let l30 = e30[0].hypot(e30[1]).max(1.0e-12);
        Some((
            pts[1],
            [e12[0] / l12, e12[1] / l12],
            [-e01[0] / l01, -e01[1] / l01],
            l12,
            l01.min(l30).max(l01),
        ))
    }
}

/// Frame of a corner cell, whose first edge is the direction of current flow at any length.
fn corner_cell_frame(shape: &ConductorShape) -> Option<([f64; 2], [f64; 2], [f64; 2], f64, f64)> {
    let [p0, p1, p2, _] = shape.polygon.outer[..] else {
        return None;
    };
    let unit = |a: Point2Nm, b: Point2Nm| {
        let (a, b) = (a.to_meters(), b.to_meters());
        let len = (b[0] - a[0]).hypot(b[1] - a[1]);
        (len > 1.0e-12).then(|| ([(b[0] - a[0]) / len, (b[1] - a[1]) / len], len))
    };
    let (u2, len_u) = unit(p0, p1)?;
    let (v2, len_v) = unit(p1, p2)?;
    Some((p0.to_meters(), u2, v2, len_u, len_v))
}

/// Exact Euclidean distance (meters) from 2D point `(x_m, y_m)` to `poly` (`0.0` if inside).
/// Eliminates integer 1 nm rounding false-negatives on 45° diagonal polygon boundaries!
fn point_dist_to_polygon_m(poly: &Polygon2Nm, x_m: f64, y_m: f64) -> f64 {
    let pt_nm = Point2Nm::new(
        (x_m / NM_TO_M).round() as i64,
        (y_m / NM_TO_M).round() as i64,
    );
    if poly.contains_point(pt_nm) {
        return 0.0;
    }
    let ring = &poly.outer;
    let m = ring.len();
    if m == 0 {
        return f64::INFINITY;
    }
    let mut best_d2 = f64::INFINITY;
    for k in 0..m {
        let a = ring[k].to_meters();
        let b = ring[(k + 1) % m].to_meters();
        let abx = b[0] - a[0];
        let aby = b[1] - a[1];
        let apx = x_m - a[0];
        let apy = y_m - a[1];
        let denom = abx * abx + aby * aby;
        let t = if denom > 1.0e-30 {
            ((apx * abx + apy * aby) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dx = apx - t * abx;
        let dy = apy - t * aby;
        best_d2 = best_d2.min(dx * dx + dy * dy);
    }
    best_d2.sqrt()
}

/// Checks if a 2D point (meters) lies inside any OTHER conductor polygon on `layer_idx`.
fn point_inside_other_same_layer(
    scene: &Scene,
    layer_idx: usize,
    shape_idx: usize,
    x_m: f64,
    y_m: f64,
) -> bool {
    let pt_nm = Point2Nm::new(
        (x_m / NM_TO_M).round() as i64,
        (y_m / NM_TO_M).round() as i64,
    );
    for (sj, sh) in scene.conductors.iter().enumerate() {
        if sj == shape_idx {
            continue;
        }
        if scene.stackup.conductor_index(&sh.layer) != Some(layer_idx) {
            continue;
        }
        if sh.polygon.contains_point(pt_nm) {
            return true;
        }
    }
    false
}

/// Computes exact miter-bisector end trims `(u_start, u_end)` for each transverse strip center
/// `v_off = v_pos - 0.5 * len_v` so overlapping rectangular segments at 135°/90°/45° bends meet
/// flush along the true miter bisector with zero double-counted resistance or capacitance.
fn compute_miter_strip_bounds(
    scene: &Scene,
    shape_idx: usize,
    layer_idx: usize,
    origin: [f64; 2],
    u2: [f64; 2],
    v2: [f64; 2],
    len_u: f64,
    len_v: f64,
    strip_centers: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let nv = strip_centers.len();
    let mut u_starts = vec![0.0_f64; nv];
    let mut u_ends = vec![len_u; nv];
    let Some(bb_a) = scene.conductors[shape_idx].polygon.bbox() else {
        return (u_starts, u_ends);
    };
    let ca0 = [
        origin[0] + 0.5 * len_v * v2[0],
        origin[1] + 0.5 * len_v * v2[1],
    ];

    for (sj, other) in scene.conductors.iter().enumerate() {
        if sj == shape_idx {
            continue;
        }
        if scene.stackup.conductor_index(&other.layer) != Some(layer_idx) {
            continue;
        }
        if let Some(bb_b) = other.polygon.bbox() {
            if !bb_a.intersects(bb_b) {
                continue;
            }
        }
        let Some((orig_b, ub, vb, len_ub, len_vb)) = oriented_quad_frame(other) else {
            continue;
        };
        let w_max = len_v.max(len_vb);
        if (len_v - len_vb).abs() > 0.40 * w_max {
            continue;
        }
        let cross = u2[0] * ub[1] - u2[1] * ub[0];
        if cross.abs() <= 0.15 {
            continue;
        }
        let cb0 = [
            orig_b[0] + 0.5 * len_vb * vb[0],
            orig_b[1] + 0.5 * len_vb * vb[1],
        ];
        let dx = cb0[0] - ca0[0];
        let dy = cb0[1] - ca0[1];
        let s = (dx * ub[1] - dy * ub[0]) / cross;
        let t = (dx * u2[1] - dy * u2[0]) / cross;

        let near_a0 = s.abs() <= 0.75 * w_max;
        let near_a1 = (s - len_u).abs() <= 0.75 * w_max;
        let near_b0 = t.abs() <= 0.75 * w_max;
        let near_b1 = (t - len_ub).abs() <= 0.75 * w_max;
        if !(near_a0 || near_a1) || !(near_b0 || near_b1) {
            continue;
        }
        // Inward rays away from the corner vertex P_*
        let da = if near_a0 && !near_a1 {
            u2
        } else if near_a1 && !near_a0 {
            [-u2[0], -u2[1]]
        } else if s < 0.5 * len_u {
            u2
        } else {
            [-u2[0], -u2[1]]
        };
        let db = if near_b0 && !near_b1 {
            ub
        } else if near_b1 && !near_b0 {
            [-ub[0], -ub[1]]
        } else if t < 0.5 * len_ub {
            ub
        } else {
            [-ub[0], -ub[1]]
        };
        let mx = da[0] + db[0];
        let my = da[1] + db[1];
        let mlen = mx.hypot(my);
        if mlen < 1.0e-4 {
            continue;
        }
        let m = [mx / mlen, my / mlen];
        let m_da = m[0] * da[0] + m[1] * da[1];
        let m_v = m[0] * v2[0] + m[1] * v2[1];
        let m_db = m[0] * db[0] + m[1] * db[1];
        let m_vb = m[0] * vb[0] + m[1] * vb[1];
        if m_v.abs() < 0.15 || m_vb.abs() < 0.15 {
            continue;
        }
        // Only apply a full-width miter trim when BOTH polygons actually cover the outer miter
        // corners (half-overlap 90° L-junctions where one bar stops at the centerline are stitched
        // cleanly by `stitch_same_layer_overlaps` instead of clamping outer strips apart!).
        let half_shift_a = (0.5 * len_v / m_v.abs()) * m_da.abs();
        let half_shift_b = (0.5 * len_vb / m_vb.abs()) * m_db.abs();
        let is_start_a = da[0] * u2[0] + da[1] * u2[1] > 0.0;
        let is_start_b = db[0] * ub[0] + db[1] * ub[1] > 0.0;
        let margin_a = if is_start_a { s } else { len_u - s };
        let margin_b = if is_start_b { t } else { len_ub - t };
        if margin_a < 0.80 * half_shift_a || margin_b < 0.80 * half_shift_b {
            continue;
        }

        // On sharp 90° bends (|m_da / m_v| -> 1.0), exact Hall (1968) conformal mapping gives
        // 0.559 squares of corner resistance (vs 0.500 for an equipotential 45° miter whose
        // innermost filament shrinks to 0 length). Rounding the inner-corner miter tilt to <= 0.72
        // preserves exact 45° octagonal bends (tan 22.5° = 0.414 < 0.72) while fixing 90° corners!
        let miter_slope = (m_da / m_v).clamp(-0.72, 0.72);
        for iv in 0..nv {
            let v_off = strip_centers[iv] - 0.5 * len_v;
            let shift = v_off * miter_slope;
            if is_start_a {
                let cand = (s + shift).clamp(0.0, 0.45 * len_u);
                u_starts[iv] = u_starts[iv].max(cand);
            } else {
                let cand = (s - shift).clamp(0.55 * len_u, len_u);
                u_ends[iv] = u_ends[iv].min(cand);
            }
        }
    }
    (u_starts, u_ends)
}

#[allow(clippy::too_many_arguments)]
fn discretize_oriented_quad(
    scene: &Scene,
    layer_z_em: &[f64],
    shape_idx: usize,
    layer_idx: usize,
    shape: &ConductorShape,
    is_corner: bool,
    z_em: f64,
    t_m: f64,
    sigma: f64,
    roughness: RoughnessModel,
    seg_target: f64,
    vol_seg: f64,
    min_port_w: f64,
    min_width_cells: usize,
    port_anchors_m: &[[f64; 2]],
    nodes: &mut Vec<PeecNode>,
    branches: &mut Vec<PeecBranch>,
) {
    let frame = if is_corner {
        corner_cell_frame(shape)
    } else {
        oriented_quad_frame(shape)
    };
    let Some((origin, u2, v2, len_u, len_v)) = frame else {
        return;
    };
    let u_hat = [u2[0], u2[1], 0.0];
    let v_hat = [v2[0], v2[1], 0.0];

    // The current crosses a corner cell lengthwise however short the cell is, so it is meshed like
    // the arms it joins and never like a plate.
    let aspect = if is_corner {
        f64::INFINITY
    } else {
        len_u / len_v.max(1.0e-12)
    };
    let nu = ((len_u / seg_target).ceil() as usize).clamp(1, 48);
    let is_wide_plane =
        shape.role_override == Some(ConductorRole::Plane) || len_v > 2.0 * seg_target;
    let cond_layer = &scene.stackup.conductors[layer_idx];
    let is_thick_3d = !is_wide_plane
        && cond_layer.z_bottom_nm >= 0
        && t_m >= 1.5e-6
        && (t_m / len_v.max(1.0e-12)) >= 0.025;
    let z_bot = if is_thick_3d {
        (cond_layer.z_bottom_nm as f64) * NM_TO_M
    } else {
        z_em
    };
    let z_top = if is_thick_3d { z_bot + t_m } else { z_em };

    // Detect closely stacked parallel-plate overlaps (e.g. Metal5 / MIM / TopMetal1 capacitor plates
    // with vertical separation dz < 0.15 * plate width) BEFORE `is_wide_plane` so MIM / capacitor
    // plates always receive exact conformal overlap-aligned cell boundaries!
    let mut close_u_cuts: Vec<f64> = Vec::new();
    let mut close_v_cuts: Vec<f64> = Vec::new();
    let mut min_close_dz = f64::INFINITY;
    let mut has_close_plate_overlap = false;
    if shape.role_override != Some(ConductorRole::Plane) && aspect < 2.5 {
        let min_dim = len_u.min(len_v);
        for (oi, other) in scene.conductors.iter().enumerate() {
            if oi == shape_idx {
                continue;
            }
            let Some(oli) = scene.stackup.conductor_index(&other.layer) else {
                continue;
            };
            if oli == layer_idx {
                continue;
            }
            let dz = (layer_z_em[oli] - z_em).abs();
            if dz <= 1.0e-11 || dz >= 0.15 * min_dim {
                continue;
            }
            let mut o_umin = f64::INFINITY;
            let mut o_umax = f64::NEG_INFINITY;
            let mut o_vmin = f64::INFINITY;
            let mut o_vmax = f64::NEG_INFINITY;
            for pt in &other.polygon.outer {
                let pm = pt.to_meters();
                let pu = (pm[0] - origin[0]) * u2[0] + (pm[1] - origin[1]) * u2[1];
                let pv = (pm[0] - origin[0]) * v2[0] + (pm[1] - origin[1]) * v2[1];
                o_umin = o_umin.min(pu);
                o_umax = o_umax.max(pu);
                o_vmin = o_vmin.min(pv);
                o_vmax = o_vmax.max(pv);
            }
            let ov_u = (o_umax.min(len_u) - o_umin.max(0.0)).max(0.0);
            let ov_v = (o_vmax.min(len_v) - o_vmin.max(0.0)).max(0.0);
            if ov_u * ov_v > 0.15 * len_u * len_v {
                has_close_plate_overlap = true;
                min_close_dz = min_close_dz.min(dz);
                for &c in &[o_umin, o_umax] {
                    if c > 1.0e-3 * len_u && c < (1.0 - 1.0e-3) * len_u {
                        close_u_cuts.push(c);
                    }
                }
                for &c in &[o_vmin, o_vmax] {
                    if c > 1.0e-3 * len_v && c < (1.0 - 1.0e-3) * len_v {
                        close_v_cuts.push(c);
                    }
                }
            }
        }
    }

    if has_close_plate_overlap
        && min_close_dz >= 1.0e-7
        && (!close_u_cuts.is_empty() || !close_v_cuts.is_empty())
    {
        let is_plate_3d = cond_layer.z_bottom_nm >= 0 && t_m >= 1.5e-6;
        let z_bot_p = if is_plate_3d {
            (cond_layer.z_bottom_nm as f64) * NM_TO_M
        } else {
            z_em
        };
        let z_top_p = if is_plate_3d { z_bot_p + t_m } else { z_em };
        // Build conformal edge-aligned 2D tile grid matching overlapping plate edges exactly,
        // with narrow rim sub-cells along plate/overlap boundaries to capture the r^{-1/2}
        // edge-fringing charge singularity accurately on stacked MIM capacitors!
        let build_axis_edges = |len: f64, mut cuts: Vec<f64>, target: f64| -> Vec<f64> {
            cuts.push(0.0);
            cuts.push(len);
            cuts.sort_by(f64::total_cmp);
            cuts.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-3 * len);
            let mut edges = vec![cuts[0]];
            for win in cuts.windows(2) {
                let a = win[0];
                let b = win[1];
                let span = b - a;
                let rim = (0.10 * span).max(1.2 * min_close_dz).min(0.16 * span);
                if span > 4.0 * rim
                    && rim > 1.0e-9
                    && (a <= 1.0e-9 || (len - b).abs() <= 1.0e-9 || span > 6.0 * min_close_dz)
                {
                    edges.push(a + rim);
                    let mid_span = span - 2.0 * rim;
                    let k = ((mid_span / target).ceil() as usize).clamp(1, 3);
                    for s in 1..=k {
                        edges.push((a + rim) + mid_span * (s as f64) / (k as f64));
                    }
                    edges.push(b);
                } else {
                    let k = ((span / target).ceil() as usize).clamp(1, 2);
                    for s in 1..=k {
                        edges.push(a + span * (s as f64) / (k as f64));
                    }
                }
            }
            edges
        };
        let plate_target = seg_target
            .min((len_u.min(len_v) / 3.0).max(4.0 * min_close_dz))
            .max(len_u.max(len_v) / 8.0);
        let u_edges = build_axis_edges(len_u, close_u_cuts, plate_target);
        let v_edges = build_axis_edges(len_v, close_v_cuts, plate_target);
        let nu_p = u_edges.len() - 1;
        let nv_p = v_edges.len() - 1;
        let mut grid = vec![vec![0usize; nv_p]; nu_p];
        let is_near_port = |x_m: f64, y_m: f64| -> bool {
            let tol = (0.20 * len_v).max(1.0e-7);
            scene.ports.iter().any(|p| {
                if p.positive.layer == shape.layer {
                    let pc = p.positive.center_nm.to_meters();
                    if (x_m - pc[0]).hypot(y_m - pc[1])
                        <= tol + 0.55 * (p.positive.width_nm as f64) * NM_TO_M
                    {
                        return true;
                    }
                }
                if let Some(neg) = &p.negative {
                    if neg.layer == shape.layer {
                        let nc = neg.center_nm.to_meters();
                        if (x_m - nc[0]).hypot(y_m - nc[1])
                            <= tol + 0.55 * (neg.width_nm as f64) * NM_TO_M
                        {
                            return true;
                        }
                    }
                }
                false
            })
        };
        for iu in 0..nu_p {
            let du = (u_edges[iu + 1] - u_edges[iu]).max(1.0e-12);
            let uc = 0.5 * (u_edges[iu] + u_edges[iu + 1]);
            for iv in 0..nv_p {
                let dv = (v_edges[iv + 1] - v_edges[iv]).max(1.0e-12);
                let vc = 0.5 * (v_edges[iv] + v_edges[iv + 1]);
                let pos = [
                    origin[0] + uc * u2[0] + vc * v2[0],
                    origin[1] + uc * u2[1] + vc * v2[1],
                    z_em,
                ];
                let mut exposed_sidewalls = [false; 4];
                if is_plate_3d {
                    let probe_eps = (0.04 * len_v).max(50.0e-9);
                    if iv == 0 {
                        let px = pos[0] - (0.5 * dv + probe_eps) * v2[0];
                        let py = pos[1] - (0.5 * dv + probe_eps) * v2[1];
                        exposed_sidewalls[0] =
                            !point_inside_other_same_layer(scene, layer_idx, shape_idx, px, py);
                    }
                    if iv + 1 == nv_p {
                        let px = pos[0] + (0.5 * dv + probe_eps) * v2[0];
                        let py = pos[1] + (0.5 * dv + probe_eps) * v2[1];
                        exposed_sidewalls[1] =
                            !point_inside_other_same_layer(scene, layer_idx, shape_idx, px, py);
                    }
                    if iu == 0 {
                        let px = pos[0] - (0.5 * du + probe_eps) * u2[0];
                        let py = pos[1] - (0.5 * du + probe_eps) * u2[1];
                        exposed_sidewalls[2] =
                            !point_inside_other_same_layer(scene, layer_idx, shape_idx, px, py)
                                && !is_near_port(pos[0], pos[1]);
                    }
                    if iu + 1 == nu_p {
                        let px = pos[0] + (0.5 * du + probe_eps) * u2[0];
                        let py = pos[1] + (0.5 * du + probe_eps) * u2[1];
                        exposed_sidewalls[3] =
                            !point_inside_other_same_layer(scene, layer_idx, shape_idx, px, py)
                                && !is_near_port(pos[0], pos[1]);
                    }
                }
                let nid = nodes.len();
                nodes.push(PeecNode {
                    pos,
                    panel_center: pos,
                    u_hat,
                    v_hat,
                    du,
                    dv,
                    area: (du * dv).max(1.0e-18),
                    z_bot: z_bot_p,
                    z_top: z_top_p,
                    is_thick_3d: is_plate_3d,
                    exposed_sidewalls,
                    layer_idx: Some(layer_idx),
                    shape_idx: Some(shape_idx),
                    bondwire_id: None,
                    bondwire_pt_idx: None,
                    wire_radius: 0.0,
                    net: shape.net.clone(),
                });
                grid[iu][iv] = nid;
            }
        }
        let z_fil = if is_plate_3d {
            0.5 * (z_bot_p + z_top_p)
        } else {
            z_em
        };
        let is_thin_sheet = !is_plate_3d && t_m < 0.15 * len_v;
        for iu in 0..nu_p {
            for iv in 0..nv_p {
                let n0 = grid[iu][iv];
                if iu + 1 < nu_p {
                    let n1 = grid[iu + 1][iv];
                    let p0 = [nodes[n0].pos[0], nodes[n0].pos[1], z_fil];
                    let p1 = [nodes[n1].pos[0], nodes[n1].pos[1], z_fil];
                    let (dir, len) = unit_vec_and_len(p0, p1);
                    if len > 1.0e-12 {
                        branches.push(PeecBranch {
                            n_start: n0,
                            n_end: Some(n1),
                            p_start: p0,
                            p_end: p1,
                            mid: midpoint(p0, p1),
                            dir,
                            perp: v_hat,
                            length: len,
                            width: nodes[n0].dv,
                            thickness: t_m,
                            is_thin_sheet,
                            is_port_tie: false,
                            offset_start: [0.0, 0.0],
                            offset_end: [0.0, 0.0],
                            exposed_perim_m: None,
                            sigma,
                            roughness,
                            layer_idx: Some(layer_idx),
                            shape_idx: Some(shape_idx),
                            via_id: None,
                            bondwire_id: None,
                            kind: BranchKind::PlanarBar,
                        });
                    }
                }
                if iv + 1 < nv_p {
                    let n1 = grid[iu][iv + 1];
                    let p0 = [nodes[n0].pos[0], nodes[n0].pos[1], z_fil];
                    let p1 = [nodes[n1].pos[0], nodes[n1].pos[1], z_fil];
                    let (dir, len) = unit_vec_and_len(p0, p1);
                    if len > 1.0e-12 {
                        branches.push(PeecBranch {
                            n_start: n0,
                            n_end: Some(n1),
                            p_start: p0,
                            p_end: p1,
                            mid: midpoint(p0, p1),
                            dir,
                            perp: u_hat,
                            length: len,
                            width: nodes[n0].du,
                            thickness: t_m,
                            is_thin_sheet,
                            is_port_tie: false,
                            offset_start: [0.0, 0.0],
                            offset_end: [0.0, 0.0],
                            exposed_perim_m: None,
                            sigma,
                            roughness,
                            layer_idx: Some(layer_idx),
                            shape_idx: Some(shape_idx),
                            via_id: None,
                            bondwire_id: None,
                            kind: BranchKind::PlanarBar,
                        });
                    }
                }
            }
        }
        return;
    }

    // Check whether any port touching this quad launches current transversely along `v_hat`
    // (e.g. a wide bondwire launch pad fed across its short axis `len_v`). Equipotential
    // cross-section collapse along `v_hat` (`use_2d_volumetric`) assumes longitudinal flow along
    // `u_hat` and must NOT be used when a port feeds along `v_hat`!
    let has_transverse_port = scene.ports.iter().any(|p| {
        let check = |term: &rustems_geom::PortTerminal| -> bool {
            if term.layer != shape.layer {
                return false;
            }
            let d_rad = term.direction_deg.to_radians();
            let pdir = [d_rad.cos(), d_rad.sin()];
            if (pdir[0] * v2[0] + pdir[1] * v2[1]).abs() <= 0.5 {
                return false;
            }
            let pm = term.center_nm.to_meters();
            let pu = (pm[0] - origin[0]) * u2[0] + (pm[1] - origin[1]) * u2[1];
            let pv = (pm[0] - origin[0]) * v2[0] + (pm[1] - origin[1]) * v2[1];
            let tol = 0.05 * len_u.max(len_v) + 1.0e-6;
            pu >= -tol && pu <= len_u + tol && pv >= -tol && pv <= len_v + tol
        };
        check(&p.positive) || p.negative.as_ref().is_some_and(check)
    });

    let use_2d_volumetric = is_thick_3d
        && !has_transverse_port
        && aspect >= 1.5
        && len_v >= 1.2 * t_m
        && min_width_cells >= 2;
    if use_2d_volumetric {
        // Phase V2-1 Breakthrough: Equipotential Cross-Section Nodes + 2D (5 x 2) Volumetric Filaments!
        // - 1 equipotential node per longitudinal station (cuts N_n by 5x, eliminates all corner
        //   strip-pinching / open-circuit bugs, and condenses 3D bottom+top+sidewall surface panels).
        // - 5 edge-graded horizontal strips [8.5%, 16.5%, 50%, 16.5%, 8.5%] x 2 vertical filament
        //   rows between each station pair, resolving skin & multi-turn proximity across 1-60 GHz!
        let nu_vol = ((len_u / vol_seg.min(5.5 * len_v)).ceil() as usize).clamp(1, 48);
        let fil_widths = [
            0.085 * len_v,
            0.165 * len_v,
            0.500 * len_v,
            0.165 * len_v,
            0.085 * len_v,
        ];
        let mut fil_centers = [0.0_f64; 5];
        let mut acc_v = 0.0_f64;
        for iv in 0..5 {
            fil_centers[iv] = acc_v + 0.5 * fil_widths[iv];
            acc_v += fil_widths[iv];
        }

        let mut interior_anchors: Vec<f64> = Vec::new();
        for &pa in port_anchors_m {
            let proj_u = (pa[0] - origin[0]) * u2[0] + (pa[1] - origin[1]) * u2[1];
            if proj_u > 0.02 * len_u && proj_u < 0.98 * len_u {
                interior_anchors.push(proj_u);
            }
        }
        interior_anchors.sort_by(f64::total_cmp);
        interior_anchors.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-4 * len_u);

        let (mut u_strip_starts, mut u_strip_ends) = if is_corner {
            (vec![0.0; 5], vec![len_u; 5])
        } else {
            compute_miter_strip_bounds(
                scene,
                shape_idx,
                layer_idx,
                origin,
                u2,
                v2,
                len_u,
                len_v,
                &fil_centers,
            )
        };
        if let Some(&first_a) = interior_anchors.first() {
            for us in &mut u_strip_starts {
                if *us > 0.85 * first_a {
                    *us = 0.0;
                }
            }
        }
        if let Some(&last_a) = interior_anchors.last() {
            for ue in &mut u_strip_ends {
                if *ue < last_a + 0.15 * (len_u - last_a) {
                    *ue = len_u;
                }
            }
        }

        let u_grid: Vec<[f64; 5]> = if interior_anchors.is_empty() {
            (0..=nu_vol)
                .map(|iu| {
                    let t = (iu as f64) / (nu_vol as f64);
                    let mut row = [0.0_f64; 5];
                    for iv in 0..5 {
                        row[iv] = u_strip_starts[iv] + t * (u_strip_ends[iv] - u_strip_starts[iv]);
                    }
                    row
                })
                .collect()
        } else {
            let mut sub_counts: Vec<usize> = Vec::with_capacity(interior_anchors.len() + 1);
            let mut knots_ref = Vec::with_capacity(interior_anchors.len() + 2);
            knots_ref.push(0.0_f64);
            knots_ref.extend_from_slice(&interior_anchors);
            knots_ref.push(len_u);
            let eff_seg = vol_seg.min(5.5 * len_v);
            for win in knots_ref.windows(2) {
                let k = (((win[1] - win[0]) / eff_seg).ceil() as usize).clamp(1, 16);
                sub_counts.push(k);
            }
            let n_rows: usize = 1 + sub_counts.iter().sum::<usize>();
            let mut grid_u = vec![[0.0_f64; 5]; n_rows];
            for iv in 0..5 {
                let mut ks = Vec::with_capacity(interior_anchors.len() + 2);
                ks.push(u_strip_starts[iv]);
                ks.extend_from_slice(&interior_anchors);
                ks.push(u_strip_ends[iv]);
                grid_u[0][iv] = ks[0];
                let mut r = 1usize;
                for (seg_i, win) in ks.windows(2).enumerate() {
                    let k = sub_counts[seg_i];
                    for s in 1..=k {
                        grid_u[r][iv] = win[0] + (win[1] - win[0]) * (s as f64) / (k as f64);
                        r += 1;
                    }
                }
            }
            grid_u
        };
        let nu_eff = u_grid.len() - 1;
        let u_center_start = u_strip_starts[2];
        let u_center_end = u_strip_ends[2];

        let is_near_port = |x_m: f64, y_m: f64| -> bool {
            let tol = (0.20 * len_v).max(1.0e-7);
            scene.ports.iter().any(|p| {
                if p.positive.layer == shape.layer {
                    let pc = p.positive.center_nm.to_meters();
                    if (x_m - pc[0]).hypot(y_m - pc[1])
                        <= tol + 0.55 * (p.positive.width_nm as f64) * NM_TO_M
                    {
                        return true;
                    }
                }
                if let Some(neg) = &p.negative {
                    if neg.layer == shape.layer {
                        let nc = neg.center_nm.to_meters();
                        if (x_m - nc[0]).hypot(y_m - nc[1])
                            <= tol + 0.55 * (neg.width_nm as f64) * NM_TO_M
                        {
                            return true;
                        }
                    }
                }
                false
            })
        };

        let mut center_nodes = Vec::with_capacity(nu_eff + 1);
        for iu in 0..=nu_eff {
            let uc = u_grid[iu][2];
            let u_lo = if iu == 0 {
                u_center_start
            } else {
                0.5 * (u_grid[iu - 1][2] + uc)
            };
            let u_hi = if iu == nu_eff {
                u_center_end
            } else {
                0.5 * (uc + u_grid[iu + 1][2])
            };
            let cell_du = (u_hi - u_lo).max(1.0e-12);
            let u_panel = 0.5 * (u_lo + u_hi);
            let v_mid = 0.5 * len_v;
            let pos = [
                origin[0] + uc * u2[0] + v_mid * v2[0],
                origin[1] + uc * u2[1] + v_mid * v2[1],
                z_em,
            ];
            let panel_center = [
                origin[0] + u_panel * u2[0] + v_mid * v2[0],
                origin[1] + u_panel * u2[1] + v_mid * v2[1],
                z_em,
            ];

            let probe_eps = (0.04 * len_v).max(50.0e-9);
            let mut exposed_sidewalls = [false; 4];
            let p_neg_v = [
                panel_center[0] - (0.5 * len_v + probe_eps) * v2[0],
                panel_center[1] - (0.5 * len_v + probe_eps) * v2[1],
            ];
            exposed_sidewalls[0] =
                !point_inside_other_same_layer(scene, layer_idx, shape_idx, p_neg_v[0], p_neg_v[1]);
            let p_pos_v = [
                panel_center[0] + (0.5 * len_v + probe_eps) * v2[0],
                panel_center[1] + (0.5 * len_v + probe_eps) * v2[1],
            ];
            exposed_sidewalls[1] =
                !point_inside_other_same_layer(scene, layer_idx, shape_idx, p_pos_v[0], p_pos_v[1]);
            if iu == 0 && u_center_start <= 1.0e-9 {
                let px = panel_center[0] - (0.5 * cell_du + probe_eps) * u2[0];
                let py = panel_center[1] - (0.5 * cell_du + probe_eps) * u2[1];
                exposed_sidewalls[2] =
                    !point_inside_other_same_layer(scene, layer_idx, shape_idx, px, py)
                        && !is_near_port(pos[0], pos[1]);
            }
            if iu == nu_eff && (len_u - u_center_end) <= 1.0e-9 {
                let px = panel_center[0] + (0.5 * cell_du + probe_eps) * u2[0];
                let py = panel_center[1] + (0.5 * cell_du + probe_eps) * u2[1];
                exposed_sidewalls[3] =
                    !point_inside_other_same_layer(scene, layer_idx, shape_idx, px, py)
                        && !is_near_port(pos[0], pos[1]);
            }

            let nid = nodes.len();
            nodes.push(PeecNode {
                pos,
                panel_center,
                u_hat,
                v_hat,
                du: cell_du,
                dv: len_v,
                area: (cell_du * len_v).max(1.0e-18),
                z_bot,
                z_top,
                is_thick_3d: true,
                exposed_sidewalls,
                layer_idx: Some(layer_idx),
                shape_idx: Some(shape_idx),
                bondwire_id: None,
                bondwire_pt_idx: None,
                wire_radius: 0.0,
                net: shape.net.clone(),
            });
            center_nodes.push(nid);
        }

        let dz = 0.5 * t_m;
        for iu in 0..nu_eff {
            let n0 = center_nodes[iu];
            let n1 = center_nodes[iu + 1];
            let c0 = nodes[n0].pos;
            let c1 = nodes[n1].pos;
            let left_exposed = nodes[n0].exposed_sidewalls[0] || nodes[n1].exposed_sidewalls[0];
            let right_exposed = nodes[n0].exposed_sidewalls[1] || nodes[n1].exposed_sidewalls[1];
            for iv in 0..5 {
                let sw = fil_widths[iv];
                let v_pos = fil_centers[iv];
                let p0_xy = [
                    origin[0] + u_grid[iu][iv] * u2[0] + v_pos * v2[0],
                    origin[1] + u_grid[iu][iv] * u2[1] + v_pos * v2[1],
                ];
                let p1_xy = [
                    origin[0] + u_grid[iu + 1][iv] * u2[0] + v_pos * v2[0],
                    origin[1] + u_grid[iu + 1][iv] * u2[1] + v_pos * v2[1],
                ];
                let off0 = [p0_xy[0] - c0[0], p0_xy[1] - c0[1]];
                let off1 = [p1_xy[0] - c1[0], p1_xy[1] - c1[1]];
                let side_perim = (if iv == 0 && left_exposed { dz } else { 0.0 })
                    + (if iv == 4 && right_exposed { dz } else { 0.0 });
                for iz in 0..2usize {
                    let z_fil = z_bot + (0.25 + 0.5 * (iz as f64)) * t_m;
                    let p0 = [p0_xy[0], p0_xy[1], z_fil];
                    let p1 = [p1_xy[0], p1_xy[1], z_fil];
                    let (dir, len) = unit_vec_and_len(p0, p1);
                    if len <= 1.0e-12 {
                        continue;
                    }
                    branches.push(PeecBranch {
                        n_start: n0,
                        n_end: Some(n1),
                        p_start: p0,
                        p_end: p1,
                        mid: midpoint(p0, p1),
                        dir,
                        perp: v_hat,
                        length: len,
                        width: sw,
                        thickness: dz,
                        is_thin_sheet: false,
                        is_port_tie: false,
                        offset_start: off0,
                        offset_end: off1,
                        exposed_perim_m: Some(sw + side_perim),
                        sigma,
                        roughness,
                        layer_idx: Some(layer_idx),
                        shape_idx: Some(shape_idx),
                        via_id: None,
                        bondwire_id: None,
                        kind: BranchKind::PlanarBar,
                    });
                }
            }
        }
        return;
    }

    let strip_widths: Vec<f64> = if is_wide_plane {
        // Wide ground/reference plane: odd number of symmetric edge-graded transverse cells
        // resolves BOTH coplanar slot edge crowding (GCPW/CPW side grounds) AND centered return
        // currents underneath narrow traces (Metal1 under TopMetal2 CPW) with zero extra unknowns!
        let target_w = if min_port_w.is_finite() && min_port_w > 0.0 {
            seg_target.min(min_port_w.max(len_v / 11.0))
        } else {
            seg_target
        };
        let mut nv = ((len_v / target_w).ceil() as usize).clamp(5, 11);
        if nv.is_multiple_of(2) {
            nv = (nv + 1).min(11);
        }
        if aspect >= 1.8 {
            let fracs: &[f64] = match nv {
                5 => &[0.06, 0.16, 0.56, 0.16, 0.06],
                7 => &[0.04, 0.09, 0.18, 0.38, 0.18, 0.09, 0.04],
                9 => &[0.03, 0.07, 0.13, 0.18, 0.18, 0.18, 0.13, 0.07, 0.03],
                _ => &[
                    0.025, 0.055, 0.10, 0.14, 0.12, 0.12, 0.12, 0.14, 0.10, 0.055, 0.025,
                ],
            };
            fracs.iter().map(|&f| f * len_v).collect()
        } else {
            vec![len_v / (nv as f64); nv]
        }
    } else if aspect < 1.8 {
        // Plate-like shape (MIM plate, pad): uniform 2D grid resolving edge fringing.
        let nv = ((len_v / seg_target).ceil() as usize).clamp(3, 10);
        vec![len_v / (nv as f64); nv]
    } else if aspect >= 4.0 && len_v >= 3.0 * t_m && min_width_cells >= 2 {
        // Edge-graded 5-strip transverse discretization [8%, 17%, 50%, 17%, 8%] resolves the
        // 1/sqrt(1-(2y/W)^2) edge-charge & lateral skin singularity on thin microstrip/GCPW lines!
        vec![
            0.08 * len_v,
            0.17 * len_v,
            0.50 * len_v,
            0.17 * len_v,
            0.08 * len_v,
        ]
    } else if len_v >= 1.2 * t_m && min_width_cells >= 2 {
        // Edge-graded 3-strip transverse discretization [20%, 60%, 20%] captures lateral
        // high-frequency skin crowding and adjacent-turn proximity losses cleanly!
        vec![0.20 * len_v, 0.60 * len_v, 0.20 * len_v]
    } else {
        vec![len_v]
    };
    let nv = strip_widths.len();
    let is_thin_sheet = !is_thick_3d && nv > 1 && t_m < 0.15 * len_v;

    let mut strip_centers = Vec::with_capacity(nv);
    let mut acc_v = 0.0_f64;
    for &sw in &strip_widths {
        strip_centers.push(acc_v + 0.5 * sw);
        acc_v += sw;
    }

    // Build longitudinal stations along u in [u_start(iv), u_end(iv)].
    let mut interior_anchors: Vec<f64> = Vec::new();
    for &pa in port_anchors_m {
        let proj_u = (pa[0] - origin[0]) * u2[0] + (pa[1] - origin[1]) * u2[1];
        if proj_u > 0.02 * len_u && proj_u < 0.98 * len_u {
            interior_anchors.push(proj_u);
        }
    }
    interior_anchors.sort_by(f64::total_cmp);
    interior_anchors.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-4 * len_u);

    let (mut u_strip_starts, mut u_strip_ends) = if !is_wide_plane && !is_corner && aspect >= 1.5 {
        compute_miter_strip_bounds(
            scene,
            shape_idx,
            layer_idx,
            origin,
            u2,
            v2,
            len_u,
            len_v,
            &strip_centers,
        )
    } else {
        (vec![0.0; nv], vec![len_u; nv])
    };
    if let Some(&first_a) = interior_anchors.first() {
        for us in &mut u_strip_starts {
            if *us > 0.85 * first_a {
                *us = 0.0;
            }
        }
    }
    if let Some(&last_a) = interior_anchors.last() {
        for ue in &mut u_strip_ends {
            if *ue < last_a + 0.15 * (len_u - last_a) {
                *ue = len_u;
            }
        }
    }

    // Build structured u_grid[iu][iv] preserving exact transverse interior_anchors across all strips
    // AND exact miter bisector endpoints at iu = 0 and iu = nu_eff!
    let u_grid: Vec<Vec<f64>> = if interior_anchors.is_empty() {
        (0..=nu)
            .map(|iu| {
                let t = (iu as f64) / (nu as f64);
                (0..nv)
                    .map(|iv| u_strip_starts[iv] + t * (u_strip_ends[iv] - u_strip_starts[iv]))
                    .collect()
            })
            .collect()
    } else {
        let mut sub_counts: Vec<usize> = Vec::with_capacity(interior_anchors.len() + 1);
        let mut knots_ref = Vec::with_capacity(interior_anchors.len() + 2);
        knots_ref.push(0.0_f64);
        knots_ref.extend_from_slice(&interior_anchors);
        knots_ref.push(len_u);
        for win in knots_ref.windows(2) {
            let k = (((win[1] - win[0]) / seg_target).ceil() as usize).clamp(1, 16);
            sub_counts.push(k);
        }
        let n_rows: usize = 1 + sub_counts.iter().sum::<usize>();
        let mut grid_u = vec![vec![0.0_f64; nv]; n_rows];
        for iv in 0..nv {
            let mut ks = Vec::with_capacity(interior_anchors.len() + 2);
            ks.push(u_strip_starts[iv]);
            ks.extend_from_slice(&interior_anchors);
            ks.push(u_strip_ends[iv]);
            grid_u[0][iv] = ks[0];
            let mut r = 1usize;
            for (seg_i, win) in ks.windows(2).enumerate() {
                let k = sub_counts[seg_i];
                for s in 1..=k {
                    grid_u[r][iv] = win[0] + (win[1] - win[0]) * (s as f64) / (k as f64);
                    r += 1;
                }
            }
        }
        grid_u
    };
    let nu_eff = u_grid.len() - 1;

    // Helper checking whether an end-cap lies on a port plane (no metal end-cap inside WavePort).
    let is_near_port = |x_m: f64, y_m: f64| -> bool {
        let tol = (0.20 * len_v).max(1.0e-7);
        scene.ports.iter().any(|p| {
            if p.positive.layer == shape.layer {
                let pc = p.positive.center_nm.to_meters();
                if (x_m - pc[0]).hypot(y_m - pc[1])
                    <= tol + 0.55 * (p.positive.width_nm as f64) * NM_TO_M
                {
                    return true;
                }
            }
            if let Some(neg) = &p.negative {
                if neg.layer == shape.layer {
                    let nc = neg.center_nm.to_meters();
                    if (x_m - nc[0]).hypot(y_m - nc[1])
                        <= tol + 0.55 * (neg.width_nm as f64) * NM_TO_M
                    {
                        return true;
                    }
                }
            }
            false
        })
    };

    let mut grid = vec![vec![0usize; nv]; nu_eff + 1];
    for iu in 0..=nu_eff {
        for iv in 0..nv {
            let u_pos = u_grid[iu][iv];
            let u_lo = if iu == 0 {
                u_strip_starts[iv]
            } else {
                0.5 * (u_grid[iu - 1][iv] + u_pos)
            };
            let u_hi = if iu == nu_eff {
                u_strip_ends[iv]
            } else {
                0.5 * (u_pos + u_grid[iu + 1][iv])
            };
            let cell_du = (u_hi - u_lo).max(1.0e-12);
            let u_panel = 0.5 * (u_lo + u_hi);
            let v_pos = strip_centers[iv];
            let dv = strip_widths[iv];
            let pos = [
                origin[0] + u_pos * u2[0] + v_pos * v2[0],
                origin[1] + u_pos * u2[1] + v_pos * v2[1],
                z_em,
            ];
            let panel_center = [
                origin[0] + u_panel * u2[0] + v_pos * v2[0],
                origin[1] + u_panel * u2[1] + v_pos * v2[1],
                z_em,
            ];

            let mut exposed_sidewalls = [false; 4];
            if is_thick_3d {
                let probe_eps = (0.04 * len_v).max(50.0e-9);
                if iv == 0 {
                    let px = panel_center[0] - (0.5 * dv + probe_eps) * v2[0];
                    let py = panel_center[1] - (0.5 * dv + probe_eps) * v2[1];
                    exposed_sidewalls[0] =
                        !point_inside_other_same_layer(scene, layer_idx, shape_idx, px, py)
                            && !(has_transverse_port && is_near_port(pos[0], pos[1]));
                }
                if iv + 1 == nv {
                    let px = panel_center[0] + (0.5 * dv + probe_eps) * v2[0];
                    let py = panel_center[1] + (0.5 * dv + probe_eps) * v2[1];
                    exposed_sidewalls[1] =
                        !point_inside_other_same_layer(scene, layer_idx, shape_idx, px, py)
                            && !(has_transverse_port && is_near_port(pos[0], pos[1]));
                }
                if iu == 0 && u_strip_starts[iv] <= 1.0e-9 {
                    let px = panel_center[0] - (0.5 * cell_du + probe_eps) * u2[0];
                    let py = panel_center[1] - (0.5 * cell_du + probe_eps) * u2[1];
                    exposed_sidewalls[2] =
                        !point_inside_other_same_layer(scene, layer_idx, shape_idx, px, py)
                            && !is_near_port(pos[0], pos[1]);
                }
                if iu == nu_eff && (len_u - u_strip_ends[iv]) <= 1.0e-9 {
                    let px = panel_center[0] + (0.5 * cell_du + probe_eps) * u2[0];
                    let py = panel_center[1] + (0.5 * cell_du + probe_eps) * u2[1];
                    exposed_sidewalls[3] =
                        !point_inside_other_same_layer(scene, layer_idx, shape_idx, px, py)
                            && !is_near_port(pos[0], pos[1]);
                }
            }

            let nid = nodes.len();
            nodes.push(PeecNode {
                pos,
                panel_center,
                u_hat,
                v_hat,
                du: cell_du,
                dv,
                area: (cell_du * dv).max(1.0e-18),
                z_bot,
                z_top,
                is_thick_3d,
                exposed_sidewalls,
                layer_idx: Some(layer_idx),
                shape_idx: Some(shape_idx),
                bondwire_id: None,
                bondwire_pt_idx: None,
                wire_radius: 0.0,
                net: shape.net.clone(),
            });
            grid[iu][iv] = nid;
        }
    }

    // Longitudinal branches along u_hat (thin-sheet / plate / non-volumetric conductors).
    for iu in 0..nu_eff {
        for iv in 0..nv {
            let n0 = grid[iu][iv];
            let n1 = grid[iu + 1][iv];
            let p0_base = nodes[n0].pos;
            let p1_base = nodes[n1].pos;
            let sw = strip_widths[iv];
            let z_fil = if is_thick_3d {
                0.5 * (z_bot + z_top)
            } else {
                z_em
            };
            let p0 = [p0_base[0], p0_base[1], z_fil];
            let p1 = [p1_base[0], p1_base[1], z_fil];
            let (dir, len) = unit_vec_and_len(p0, p1);
            if len <= 1.0e-12 {
                continue;
            }
            branches.push(PeecBranch {
                n_start: n0,
                n_end: Some(n1),
                p_start: p0,
                p_end: p1,
                mid: midpoint(p0, p1),
                dir,
                perp: v_hat,
                length: len,
                width: sw,
                thickness: t_m,
                is_thin_sheet,
                is_port_tie: false,
                offset_start: [0.0, 0.0],
                offset_end: [0.0, 0.0],
                exposed_perim_m: None,
                sigma,
                roughness,
                layer_idx: Some(layer_idx),
                shape_idx: Some(shape_idx),
                via_id: None,
                bondwire_id: None,
                kind: BranchKind::PlanarBar,
            });
        }
    }

    // Transverse branches along v_hat tying parallel strips together cleanly at every longitudinal
    // station so ports, vias, and corners spread across the full conductor width without artificial bottlenecks.
    if nv > 1 {
        let z_trans = if is_thick_3d {
            0.5 * (z_bot + z_top)
        } else {
            z_em
        };
        for iu in 0..=nu_eff {
            for iv in 0..(nv - 1) {
                let n0 = grid[iu][iv];
                let n1 = grid[iu][iv + 1];
                let eff_w = 0.5 * (nodes[n0].du + nodes[n1].du).max(1.0e-12);
                let p0 = [nodes[n0].pos[0], nodes[n0].pos[1], z_trans];
                let p1 = [nodes[n1].pos[0], nodes[n1].pos[1], z_trans];
                let (dir, len) = unit_vec_and_len(p0, p1);
                if len <= 1.0e-12 {
                    continue;
                }
                branches.push(PeecBranch {
                    n_start: n0,
                    n_end: Some(n1),
                    p_start: p0,
                    p_end: p1,
                    mid: midpoint(p0, p1),
                    dir,
                    perp: u_hat,
                    length: len,
                    width: eff_w,
                    thickness: t_m,
                    is_thin_sheet,
                    is_port_tie: false,
                    offset_start: [0.0, 0.0],
                    offset_end: [0.0, 0.0],
                    exposed_perim_m: None,
                    sigma,
                    roughness,
                    layer_idx: Some(layer_idx),
                    shape_idx: Some(shape_idx),
                    via_id: None,
                    bondwire_id: None,
                    kind: BranchKind::PlanarBar,
                });
            }
        }
    }
}

/// Meshes any other polygon on a uniform grid of at most 13 x 13 nodes.
///
/// That suits planes and pads. A signal conductor with an arm the grid misses is an error.
fn discretize_general_polygon(
    shape_idx: usize,
    layer_idx: usize,
    shape: &ConductorShape,
    is_plane: bool,
    z_em: f64,
    t_m: f64,
    sigma: f64,
    roughness: RoughnessModel,
    seg_target: f64,
    nodes: &mut Vec<PeecNode>,
    branches: &mut Vec<PeecBranch>,
) -> Result<()> {
    let Some(bb) = shape.polygon.bbox() else {
        return Ok(());
    };
    let w_m = (bb.width_nm() as f64) * NM_TO_M;
    let h_m = (bb.height_nm() as f64) * NM_TO_M;
    if w_m <= 1.0e-12 || h_m <= 1.0e-12 {
        return Ok(());
    }
    let mut nx = ((w_m / seg_target).ceil() as usize).clamp(2, 12);
    let mut ny = ((h_m / seg_target).ceil() as usize).clamp(2, 12);
    if !nx.is_multiple_of(2) {
        nx = (nx + 1).min(12);
    }
    if !ny.is_multiple_of(2) {
        ny = (ny + 1).min(12);
    }
    let dx = w_m / (nx as f64);
    let dy = h_m / (ny as f64);
    let x0 = (bb.min_x as f64) * NM_TO_M;
    let y0 = (bb.min_y as f64) * NM_TO_M;

    // Boundary-aligned (nx+1) x (ny+1) finite-volume dual grid so ports on plane edges align
    // exactly with signal trace ports (zero spurious horizontal offset) and symmetric centerlines
    // lie directly underneath signal traces.
    let mut cell_id = vec![vec![None::<usize>; ny + 1]; nx + 1];
    for ix in 0..=nx {
        let px = x0 + (ix as f64) * dx;
        let cell_dx = if ix == 0 || ix == nx { 0.5 * dx } else { dx };
        let cx = if ix == 0 {
            x0 + 0.25 * dx
        } else if ix == nx {
            x0 + w_m - 0.25 * dx
        } else {
            px
        };
        for iy in 0..=ny {
            let py = y0 + (iy as f64) * dy;
            let cell_dy = if iy == 0 || iy == ny { 0.5 * dy } else { dy };
            let cy = if iy == 0 {
                y0 + 0.25 * dy
            } else if iy == ny {
                y0 + h_m - 0.25 * dy
            } else {
                py
            };
            let p_nm = Point2Nm::new((cx / NM_TO_M).round() as i64, (cy / NM_TO_M).round() as i64);
            if shape.polygon.contains_point(p_nm) {
                let nid = nodes.len();
                nodes.push(PeecNode {
                    pos: [px, py, z_em],
                    panel_center: [cx, cy, z_em],
                    u_hat: [1.0, 0.0, 0.0],
                    v_hat: [0.0, 1.0, 0.0],
                    du: cell_dx,
                    dv: cell_dy,
                    area: (cell_dx * cell_dy).max(1.0e-18),
                    z_bot: z_em,
                    z_top: z_em,
                    is_thick_3d: false,
                    exposed_sidewalls: [false; 4],
                    layer_idx: Some(layer_idx),
                    shape_idx: Some(shape_idx),
                    bondwire_id: None,
                    bondwire_pt_idx: None,
                    wire_radius: 0.0,
                    net: shape.net.clone(),
                });
                cell_id[ix][iy] = Some(nid);
            }
        }
    }

    // An arm of a signal conductor that is narrower than the pitch can fall between the grid
    // lines. Then no cell lies within one pitch of its far corners.
    if !is_plane {
        let nearby = |at: f64, last: usize| {
            let first = (at - 1.0 - 1.0e-9).ceil().max(0.0) as usize;
            first..=((at + 1.0 + 1.0e-9) as usize).min(last)
        };
        let missed = shape.polygon.outer.iter().find(|corner| {
            let [x, y] = corner.to_meters();
            !nearby((x - x0) / dx, nx)
                .any(|ix| nearby((y - y0) / dy, ny).any(|iy| cell_id[ix][iy].is_some()))
        });
        if let Some(corner) = missed {
            return Err(disconnected(
                shape,
                &format!(
                    "the mesh misses the part near ({}, {}) nm",
                    corner.x, corner.y
                ),
            ));
        }
    }
    // Neighboring cells on both sides of a gap in the outline are not joined.
    let joined = |a: &PeecNode, b: &PeecNode| {
        let at = |n: &PeecNode| {
            Point2Nm::new(
                (n.panel_center[0] / NM_TO_M).round() as i64,
                (n.panel_center[1] / NM_TO_M).round() as i64,
            )
        };
        is_plane || ring_contains_segment(&shape.polygon.outer, at(a), at(b))
    };

    for ix in 0..=nx {
        let cell_dx = if ix == 0 || ix == nx { 0.5 * dx } else { dx };
        for iy in 0..=ny {
            let cell_dy = if iy == 0 || iy == ny { 0.5 * dy } else { dy };
            let Some(n0) = cell_id[ix][iy] else {
                continue;
            };
            if ix < nx {
                if let Some(n1) = cell_id[ix + 1][iy].filter(|&n1| joined(&nodes[n0], &nodes[n1])) {
                    let p0 = nodes[n0].pos;
                    let p1 = nodes[n1].pos;
                    branches.push(PeecBranch {
                        n_start: n0,
                        n_end: Some(n1),
                        p_start: p0,
                        p_end: p1,
                        mid: midpoint(p0, p1),
                        dir: [1.0, 0.0, 0.0],
                        perp: [0.0, 1.0, 0.0],
                        length: dx,
                        width: cell_dy,
                        thickness: t_m,
                        is_thin_sheet: t_m < 0.15 * cell_dy,
                        is_port_tie: false,
                        offset_start: [0.0, 0.0],
                        offset_end: [0.0, 0.0],
                        exposed_perim_m: None,
                        sigma,
                        roughness,
                        layer_idx: Some(layer_idx),
                        shape_idx: Some(shape_idx),
                        via_id: None,
                        bondwire_id: None,
                        kind: BranchKind::PlanarBar,
                    });
                }
            }
            if iy < ny {
                if let Some(n1) = cell_id[ix][iy + 1].filter(|&n1| joined(&nodes[n0], &nodes[n1])) {
                    let p0 = nodes[n0].pos;
                    let p1 = nodes[n1].pos;
                    branches.push(PeecBranch {
                        n_start: n0,
                        n_end: Some(n1),
                        p_start: p0,
                        p_end: p1,
                        mid: midpoint(p0, p1),
                        dir: [0.0, 1.0, 0.0],
                        perp: [1.0, 0.0, 0.0],
                        length: dy,
                        width: cell_dx,
                        thickness: t_m,
                        is_thin_sheet: t_m < 0.15 * cell_dx,
                        is_port_tie: false,
                        offset_start: [0.0, 0.0],
                        offset_end: [0.0, 0.0],
                        exposed_perim_m: None,
                        sigma,
                        roughness,
                        layer_idx: Some(layer_idx),
                        shape_idx: Some(shape_idx),
                        via_id: None,
                        bondwire_id: None,
                        kind: BranchKind::PlanarBar,
                    });
                }
            }
        }
    }
    Ok(())
}

/// Merges overlapping nodes from distinct polygons on the same stackup layer (e.g. mitered
/// octagon segments, spiral crossovers, or pad-to-trace joins) so current flows seamlessly
/// without double-counting miter resistance or capacitance.
///
/// Returns the index of each old node among the merged ones.
fn stitch_same_layer_overlaps(
    scene: &Scene,
    nodes: &mut Vec<PeecNode>,
    branches: &mut Vec<PeecBranch>,
) -> Vec<usize> {
    let n = nodes.len();
    if n < 2 {
        return (0..n).collect();
    }
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let union = |parent: &mut [usize], a: usize, b: usize| {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            if ra < rb {
                parent[rb] = ra;
            } else {
                parent[ra] = rb;
            }
        }
    };

    // Precompute shape bounding boxes in nm for fast rejection.
    let shape_bbs: Vec<_> = scene.conductors.iter().map(|c| c.polygon.bbox()).collect();

    for i in 0..n {
        let (Some(li), Some(si)) = (nodes[i].layer_idx, nodes[i].shape_idx) else {
            continue;
        };
        for j in (i + 1)..n {
            let (Some(lj), Some(sj)) = (nodes[j].layer_idx, nodes[j].shape_idx) else {
                continue;
            };
            if li != lj || si == sj {
                continue;
            }
            // Fast bbox overlap check on the two shapes.
            if let (Some(bi), Some(bj)) = (shape_bbs[si], shape_bbs[sj]) {
                if !bi.intersects(bj) {
                    continue;
                }
            }
            let d = (nodes[i].pos[0] - nodes[j].pos[0]).hypot(nodes[i].pos[1] - nodes[j].pos[1]);
            // Merge strictly strip-to-strip using transverse cell scale `dv` (never longitudinal
            // `du`!) and exact Euclidean polygon distance so 45° diagonal miter bisectors NEVER
            // drop outer strips due to 1 nm integer rounding!
            let min_dv = nodes[i].dv.min(nodes[j].dv);
            let max_dv = nodes[i].dv.max(nodes[j].dv);
            if d > 0.48 * max_dv {
                continue;
            }
            let tol_edge = (0.25 * min_dv).max(80.0e-9);
            let touching = point_dist_to_polygon_m(
                &scene.conductors[sj].polygon,
                nodes[i].pos[0],
                nodes[i].pos[1],
            ) <= tol_edge
                && point_dist_to_polygon_m(
                    &scene.conductors[si].polygon,
                    nodes[j].pos[0],
                    nodes[j].pos[1],
                ) <= tol_edge;
            if touching && d <= 0.45 * min_dv {
                union(&mut parent, i, j);
            }
        }
    }

    // Check if any merges happened; also stitch T-junctions & L-junctions where a node touches
    // another same-layer shape but wasn't close enough to merge directly.
    let mut extra_stitches: Vec<(usize, usize)> = Vec::new();
    for i in 0..n {
        let (Some(li), Some(si)) = (nodes[i].layer_idx, nodes[i].shape_idx) else {
            continue;
        };
        let tol_edge = (0.25 * nodes[i].dv).max(80.0e-9);
        for sj in 0..scene.conductors.len() {
            if sj == si {
                continue;
            }
            let Some(lj) = scene.stackup.conductor_index(&scene.conductors[sj].layer) else {
                continue;
            };
            if lj != li {
                continue;
            }
            if let (Some(bi), Some(bj)) = (shape_bbs[si], shape_bbs[sj]) {
                if !bi.intersects(bj) {
                    continue;
                }
            }
            if point_dist_to_polygon_m(
                &scene.conductors[sj].polygon,
                nodes[i].pos[0],
                nodes[i].pos[1],
            ) > tol_edge
            {
                continue;
            }
            // Find closest node on shape sj.
            let mut best: Option<(usize, f64)> = None;
            for j in 0..n {
                if nodes[j].shape_idx == Some(sj) {
                    let d = (nodes[i].pos[0] - nodes[j].pos[0])
                        .hypot(nodes[i].pos[1] - nodes[j].pos[1]);
                    if best.is_none_or(|(_, bd)| d < bd) {
                        best = Some((j, d));
                    }
                }
            }
            if let Some((j, d)) = best {
                if find(&mut parent, i) != find(&mut parent, j) {
                    if d <= 0.45 * nodes[i].dv.min(nodes[j].dv) {
                        union(&mut parent, i, j);
                    } else {
                        extra_stitches.push((i, j));
                    }
                }
            }
        }
    }

    // Compact merged nodes deterministically.
    let mut root_to_new: BTreeMap<usize, usize> = BTreeMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for i in 0..n {
        let r = find(&mut parent, i);
        let gid = *root_to_new.entry(r).or_insert_with(|| {
            let id = groups.len();
            groups.push(Vec::new());
            id
        });
        groups[gid].push(i);
    }

    let mut old_to_new = vec![0usize; n];
    let mut new_nodes = Vec::with_capacity(groups.len());
    for (new_id, grp) in groups.iter().enumerate() {
        for &old_id in grp {
            old_to_new[old_id] = new_id;
        }
        let k = grp.len() as f64;
        let mut avg = [0.0; 3];
        let mut sum_area = 0.0_f64;
        let mut max_du = 0.0_f64;
        let mut max_dv = 0.0_f64;
        for &old_id in grp {
            avg[0] += nodes[old_id].pos[0];
            avg[1] += nodes[old_id].pos[1];
            avg[2] += nodes[old_id].pos[2];
            sum_area += nodes[old_id].area;
            max_du = max_du.max(nodes[old_id].du);
            max_dv = max_dv.max(nodes[old_id].dv);
        }
        avg[0] /= k;
        avg[1] /= k;
        avg[2] /= k;
        let mut rep = nodes[grp[0]].clone();
        rep.pos = avg;
        if grp.len() > 1 {
            rep.panel_center = avg;
            // Merged miter-corner nodes are interior junctions, never open end-caps;
            // preserve any exposed lateral sidewall along the outer/inner perimeter!
            rep.exposed_sidewalls[2] = false;
            rep.exposed_sidewalls[3] = false;
            for &old_id in grp {
                rep.exposed_sidewalls[0] |= nodes[old_id].exposed_sidewalls[0];
                rep.exposed_sidewalls[1] |= nodes[old_id].exposed_sidewalls[1];
            }
            // Non-overlapping mitered half-cells sum cleanly in length along `u_hat`.
            let eff_dv = max_dv.max(1.0e-12);
            rep.dv = eff_dv;
            rep.du = (sum_area / eff_dv).max(max_du);
            rep.area = (rep.du * rep.dv).max(1.0e-18);
        }
        new_nodes.push(rep);
    }

    // Remap all existing branches.
    for b in branches.iter_mut() {
        b.n_start = old_to_new[b.n_start];
        if let Some(ne) = b.n_end {
            b.n_end = Some(old_to_new[ne]);
        }
    }

    // Add T-junction galvanic stitch branches if any remained unmerged.
    let mut seen_pairs = std::collections::BTreeSet::new();
    for b in branches.iter() {
        if let Some(ne) = b.n_end {
            let key = if b.n_start < ne {
                (b.n_start, ne)
            } else {
                (ne, b.n_start)
            };
            seen_pairs.insert(key);
        }
    }
    for (a_old, b_old) in extra_stitches {
        let a = old_to_new[a_old];
        let b = old_to_new[b_old];
        if a == b {
            continue;
        }
        let key = if a < b { (a, b) } else { (b, a) };
        if !seen_pairs.insert(key) {
            continue;
        }
        let li = new_nodes[a].layer_idx.unwrap_or(0);
        let cond = &scene.stackup.conductors[li];
        let p0 = new_nodes[a].pos;
        let p1 = new_nodes[b].pos;
        let (dir, len) = unit_vec_and_len(p0, p1);
        if len <= 1.0e-12 {
            continue;
        }
        let w = new_nodes[a].dv.min(new_nodes[b].dv).max(1.0e-7);
        branches.push(PeecBranch {
            n_start: a,
            n_end: Some(b),
            p_start: p0,
            p_end: p1,
            mid: midpoint(p0, p1),
            dir,
            perp: [-dir[1], dir[0], 0.0],
            length: len,
            width: w,
            thickness: (cond.thickness_nm as f64) * NM_TO_M,
            is_thin_sheet: false,
            is_port_tie: false,
            offset_start: [0.0, 0.0],
            offset_end: [0.0, 0.0],
            exposed_perim_m: None,
            sigma: cond.sigma_s_per_m,
            roughness: cond.roughness,
            layer_idx: Some(li),
            shape_idx: new_nodes[a].shape_idx,
            via_id: None,
            bondwire_id: None,
            kind: BranchKind::PlanarBar,
        });
    }

    *nodes = new_nodes;
    old_to_new
}

fn clean_and_refresh_branches(nodes: &[PeecNode], branches: &mut Vec<PeecBranch>) {
    branches.retain_mut(|b| {
        if let Some(ne) = b.n_end {
            if b.n_start == ne {
                return false;
            }
            let n0 = nodes[b.n_start].pos;
            let n1 = nodes[ne].pos;
            // Preserve true 3D vertical filament elevation AND transverse/miter offsets on volumetric sub-filaments!
            let (p0, p1) = if matches!(b.kind, BranchKind::PlanarBar) {
                (
                    [
                        n0[0] + b.offset_start[0],
                        n0[1] + b.offset_start[1],
                        b.p_start[2],
                    ],
                    [n1[0] + b.offset_end[0], n1[1] + b.offset_end[1], b.p_end[2]],
                )
            } else {
                (n0, n1)
            };
            let (dir, len) = unit_vec_and_len(p0, p1);
            if len <= 1.0e-11 {
                return false;
            }
            b.p_start = p0;
            b.p_end = p1;
            b.mid = midpoint(p0, p1);
            b.dir = dir;
            b.perp = orthogonal_unit(dir);
            b.length = len;
        }
        true
    });
}

fn find_nearest_node_on_layer(
    nodes: &[PeecNode],
    scene: &Scene,
    layer_idx: usize,
    center_nm: Point2Nm,
) -> Option<usize> {
    let target = center_nm.to_meters();
    // Prefer nodes belonging to a polygon containing center_nm.
    let mut best_in: Option<(usize, f64)> = None;
    let mut best_any: Option<(usize, f64)> = None;
    for (idx, n) in nodes.iter().enumerate() {
        if n.layer_idx != Some(layer_idx) {
            continue;
        }
        let d = (n.pos[0] - target[0]).hypot(n.pos[1] - target[1]);
        if best_any.is_none_or(|(_, bd)| d < bd) {
            best_any = Some((idx, d));
        }
        if let Some(si) = n.shape_idx {
            if scene.conductors[si].polygon.contains_point(center_nm)
                && best_in.is_none_or(|(_, bd)| d < bd)
            {
                best_in = Some((idx, d));
            }
        }
    }
    best_in.or(best_any).map(|(i, _)| i)
}

fn find_nearest_node_3d(nodes: &[PeecNode], p: [f64; 3], max_dist: f64) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for (idx, n) in nodes.iter().enumerate() {
        let d = dist3(n.pos, p);
        if d <= max_dist && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((idx, d));
        }
    }
    best.map(|(i, _)| i)
}

fn attach_port_terminal(
    nodes: &[PeecNode],
    scene: &Scene,
    layer_idx: usize,
    center_nm: Point2Nm,
    width_nm: i64,
    direction_deg: f64,
) -> Result<Vec<(usize, f64)>> {
    let target = center_nm.to_meters();
    let half_w = 0.55 * ((width_nm as f64) * NM_TO_M).max(1.0e-7);
    let ang = direction_deg.to_radians();
    let dir = [ang.cos(), ang.sin()];
    let trans = [-ang.sin(), ang.cos()];

    // Find closest node on this layer to anchor the exact longitudinal port reference plane.
    let mut best_anchor: Option<(usize, f64)> = None;
    for (idx, n) in nodes.iter().enumerate() {
        if n.layer_idx == Some(layer_idx) {
            let d = (n.pos[0] - target[0]).hypot(n.pos[1] - target[1]);
            if best_anchor.is_none_or(|(_, bd)| d < bd) {
                best_anchor = Some((idx, d));
            }
        }
    }
    let Some((anchor_idx, _)) = best_anchor else {
        return Err(SolverError::Coded {
            code: "EMS_PORT_UNATTACHED",
            message: format!(
                "no PEEC nodes on layer '{}' for port attachment",
                scene.stackup.conductors[layer_idx].name
            ),
        });
    };
    let anchor = &nodes[anchor_idx];
    // Longitudinal plane tolerance: strictly tighter than one longitudinal cell step so fine
    // meshes NEVER accidentally attach to `iu = 1` behind the port plane!
    let long_tol = (0.20 * anchor.du).max(1.0e-8);

    let mut cluster: Vec<(usize, f64)> = Vec::new();
    for (idx, n) in nodes.iter().enumerate() {
        if n.layer_idx != Some(layer_idx) {
            continue;
        }
        let d_long =
            ((n.pos[0] - anchor.pos[0]) * dir[0] + (n.pos[1] - anchor.pos[1]) * dir[1]).abs();
        let d_trans = ((n.pos[0] - target[0]) * trans[0] + (n.pos[1] - target[1]) * trans[1]).abs();
        if d_long <= long_tol && d_trans <= half_w {
            cluster.push((idx, d_trans));
        }
    }
    cluster.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    let cluster: Vec<usize> = cluster.into_iter().take(8).map(|(i, _)| i).collect();
    if cluster.is_empty() {
        return Ok(vec![(anchor_idx, 1.0)]);
    }
    let total_dv: f64 = cluster.iter().map(|&i| nodes[i].dv.max(1.0e-12)).sum();
    Ok(cluster
        .into_iter()
        .map(|i| (i, nodes[i].dv.max(1.0e-12) / total_dv))
        .collect())
}

// ============================================================================
// Exact Electromagnetic Kernel Formulas (Inductance, Internal Impedance, Potential)
// ============================================================================

/// Exact symmetric vertical lumped-port sheet partial inductance matrix `L_port_z` (H, `np x np`).
///
/// For any explicit two-terminal vertical lumped port connecting `neg_nodes` (`z_neg`) to
/// `pos_nodes` (`z_pos`) with `|z_pos - z_neg| > 1 nm`, the vertical port feed carries uniform
/// current `J_z` orthogonal to planar `J_xy` conductors, contributing strictly symmetric,
/// positive-semidefinite vertical self and port-to-port mutual inductance `j * omega * L_port_z`.
/// De-embedded WavePorts (`is_explicit_lumped == false`) and coplanar delta-gap ports (`dz == 0`)
/// contribute identically zero.
#[must_use]
pub fn compute_vertical_port_inductance(ports: &[PeecPort], nodes: &[PeecNode]) -> Vec<f64> {
    let np = ports.len();
    let mut l_mat = vec![0.0_f64; np * np];
    let mut sheets: Vec<Option<PeecBranch>> = Vec::with_capacity(np);
    for port in ports {
        if !port.is_explicit_lumped || port.pos_nodes.is_empty() || port.neg_nodes.is_empty() {
            sheets.push(None);
            continue;
        }
        let mut p_pos = [0.0_f64; 3];
        let mut p_pos_bot = 0.0_f64;
        let mut p_pos_top = 0.0_f64;
        let mut w_pos = 0.0_f64;
        for &(nid, w) in &port.pos_nodes {
            let n = &nodes[nid];
            let p = n.pos;
            p_pos[0] += p[0] * w;
            p_pos[1] += p[1] * w;
            p_pos[2] += p[2] * w;
            p_pos_bot += n.z_bot * w;
            p_pos_top += n.z_top * w;
            w_pos += w;
        }
        let mut p_neg = [0.0_f64; 3];
        let mut p_neg_bot = 0.0_f64;
        let mut p_neg_top = 0.0_f64;
        let mut w_neg = 0.0_f64;
        for &(nid, w) in &port.neg_nodes {
            let n = &nodes[nid];
            let p = n.pos;
            p_neg[0] += p[0] * w;
            p_neg[1] += p[1] * w;
            p_neg[2] += p[2] * w;
            p_neg_bot += n.z_bot * w;
            p_neg_top += n.z_top * w;
            w_neg += w;
        }
        if w_pos <= 0.0 || w_neg <= 0.0 {
            sheets.push(None);
            continue;
        }
        for c in 0..3 {
            p_pos[c] /= w_pos;
            p_neg[c] /= w_neg;
        }
        p_pos_bot /= w_pos;
        p_pos_top /= w_pos;
        p_neg_bot /= w_neg;
        p_neg_top /= w_neg;
        // Exact physical vertical gap between thick 3D metal faces (top of lower metal to bottom of
        // upper metal), matching 3D extruded port geometry while falling back cleanly for thin sheets.
        let (z_lo, z_hi, z_sign) = if p_pos[2] >= p_neg[2] {
            let gap = p_pos_bot - p_neg_top;
            if gap > 1.0e-9 {
                (p_neg_top, p_pos_bot, 1.0)
            } else {
                (p_neg[2], p_pos[2], 1.0)
            }
        } else {
            let gap = p_neg_bot - p_pos_top;
            if gap > 1.0e-9 {
                (p_pos_top, p_neg_bot, -1.0)
            } else {
                (p_pos[2], p_neg[2], -1.0)
            }
        };
        let dz_abs = z_hi - z_lo;
        if dz_abs <= 1.0e-9 {
            sheets.push(None);
            continue;
        }
        let p_start = [p_pos[0], p_pos[1], z_lo];
        let p_end = [p_pos[0], p_pos[1], z_hi];
        let ang = port.direction_deg.to_radians();
        let perp = [-ang.sin(), ang.cos(), 0.0];
        sheets.push(Some(PeecBranch {
            n_start: 0,
            n_end: None,
            p_start,
            p_end,
            mid: midpoint(p_start, p_end),
            dir: [0.0, 0.0, z_sign],
            perp,
            length: dz_abs,
            width: port.width_m.max(1.0e-7),
            thickness: 0.0,
            is_thin_sheet: true,
            is_port_tie: false,
            offset_start: [0.0, 0.0],
            offset_end: [0.0, 0.0],
            exposed_perim_m: None,
            sigma: 0.0,
            roughness: RoughnessModel::Smooth,
            layer_idx: None,
            shape_idx: None,
            via_id: None,
            bondwire_id: None,
            kind: BranchKind::PlanarBar,
        }));
    }

    for p in 0..np {
        let Some(ref sp) = sheets[p] else {
            continue;
        };
        l_mat[p * np + p] = branch_self_inductance_ext(sp);
        for q in (p + 1)..np {
            if let Some(ref sq) = sheets[q] {
                let m = branch_mutual_inductance_free(sp, sq);
                l_mat[p * np + q] = m;
                l_mat[q * np + p] = m;
            }
        }
    }
    l_mat
}

/// Exact external self partial inductance of a PEEC branch (H).
///
/// - Planar bars: Grover/Hoer-Love exact rectangular bar formula (external part; internal
///   inductance is carried seamlessly by `surface_impedance`).
/// - Cylindrical vias & bondwires: exact cylindrical straight-wire external inductance
///   (internal inductance is carried seamlessly by Kelvin/Bessel `cylindrical_internal_impedance`).
#[must_use]
pub fn branch_self_inductance_ext(b: &PeecBranch) -> f64 {
    let l = b.length.max(1.0e-12);
    match b.kind {
        BranchKind::PlanarBar => {
            let wt = if b.is_thin_sheet {
                b.width.max(1.0e-12)
            } else {
                (b.width + b.thickness).max(1.0e-12)
            };
            // Exact Rosa/Hoer-Love rectangular bar (or zero-thickness 2D sheet) partial self-inductance:
            // L_self = (mu0 * l / (2*pi)) * [ ln(2*l / wt) + 0.5 + 0.2235 * wt / l ]
            // Using exact asinh form avoids negative values for very short fat segments (l < wt).
            let u = 0.223_130_16 * wt;
            let ratio = l / u;
            let term = ratio.asinh() - (1.0 + 1.0 / (ratio * ratio)).sqrt() + 1.0 / ratio;
            (MU0 * l / TWO_PI) * term.max(1.0e-6)
        }
        BranchKind::CylindricalVia { radius_m, .. } | BranchKind::Bondwire { radius_m } => {
            let r = radius_m.max(1.0e-12);
            let ratio = l / r;
            let term = ratio.asinh() - (1.0 + 1.0 / (ratio * ratio)).sqrt() + 1.0 / ratio;
            (MU0 * l / TWO_PI) * term.max(1.0e-6)
        }
    }
}

/// Exact 3D free-space mutual partial inductance between two branches `a` and `b` (H).
///
/// Uses analytical inner filament integration (`asinh`) + 3-point Gauss-Legendre outer integration,
/// with 2-point transverse width Gauss quadrature when `dist < 3 * (w_a + w_b)` for `< 0.1%`
/// accuracy on closely spaced parallel spiral turns and skin strips. Strictly symmetric!
#[must_use]
pub fn branch_mutual_inductance_free(a: &PeecBranch, b: &PeecBranch) -> f64 {
    let dot = dot3(a.dir, b.dir);
    if dot.abs() <= 1.0e-12 {
        return 0.0;
    }
    let dist = dist3(a.mid, b.mid);
    let max_l = a.length.max(b.length);
    let sum_w = a.width + b.width;

    // Far-field monopole approximation when well separated (non-integer 6.37 avoids exact integer
    // grid-multiple thresholds like 4*L where finite-difference / adjoint perturbations could jump!).
    if dist > 6.37 * max_l && dist > 6.37 * sum_w {
        return (MU0 / (4.0 * PI)) * dot * a.length * b.length / dist;
    }

    // Near/medium field: symmetric analytical-line + Gauss-Legendre filament integral.
    // For close 3D rectangular volumetric filaments (`!is_thin_sheet`), use full 2x2 (width x thickness)
    // cross-section Gauss quadrature for `< 0.1%` Hoer-Love/Ruehli mutual inductance accuracy!
    let max_cross = a.width.max(a.thickness).max(b.width).max(b.thickness);
    let is_planar_pair =
        matches!(a.kind, BranchKind::PlanarBar) && matches!(b.kind, BranchKind::PlanarBar);
    let use_3d_cross_quad = is_planar_pair
        && !a.is_thin_sheet
        && !b.is_thin_sheet
        && a.thickness > 1.0e-9
        && b.thickness > 1.0e-9
        && dist < 2.6 * max_cross;
    let use_width_quad = !use_3d_cross_quad && is_planar_pair && dist < 3.15 * sum_w;

    if use_3d_cross_quad {
        let g2 = 1.0 / (2.0 * 3.0_f64.sqrt());
        let off_wa = g2 * a.width;
        let off_ta = g2 * a.thickness;
        let off_wb = g2 * b.width;
        let off_tb = g2 * b.thickness;
        let z_hat = [0.0, 0.0, 1.0];
        let mut acc = 0.0_f64;
        for &swa in &[-1.0_f64, 1.0] {
            for &sta in &[-1.0_f64, 1.0] {
                let a0 = add_scaled3(
                    add_scaled3(a.p_start, a.perp, swa * off_wa),
                    z_hat,
                    sta * off_ta,
                );
                let a1 = add_scaled3(
                    add_scaled3(a.p_end, a.perp, swa * off_wa),
                    z_hat,
                    sta * off_ta,
                );
                for &swb in &[-1.0_f64, 1.0] {
                    for &stb in &[-1.0_f64, 1.0] {
                        let b0 = add_scaled3(
                            add_scaled3(b.p_start, b.perp, swb * off_wb),
                            z_hat,
                            stb * off_tb,
                        );
                        let b1 = add_scaled3(
                            add_scaled3(b.p_end, b.perp, swb * off_wb),
                            z_hat,
                            stb * off_tb,
                        );
                        acc += filament_neumann_integral(
                            a0, a1, a.dir, a.length, b0, b1, b.dir, b.length, 1.0e-9,
                        );
                    }
                }
            }
        }
        (MU0 / (4.0 * PI)) * dot * (acc / 16.0)
    } else if use_width_quad {
        let off_a = a.width / (2.0 * 3.0_f64.sqrt());
        let off_b = b.width / (2.0 * 3.0_f64.sqrt());
        let reg = if a.is_thin_sheet && b.is_thin_sheet {
            1.0e-9
        } else {
            0.25 * a.thickness.max(b.thickness)
        };
        let mut acc = 0.0_f64;
        for &sa in &[-1.0_f64, 1.0] {
            let a0 = add_scaled3(a.p_start, a.perp, sa * off_a);
            let a1 = add_scaled3(a.p_end, a.perp, sa * off_a);
            for &sb in &[-1.0_f64, 1.0] {
                let b0 = add_scaled3(b.p_start, b.perp, sb * off_b);
                let b1 = add_scaled3(b.p_end, b.perp, sb * off_b);
                acc += filament_neumann_integral(
                    a0, a1, a.dir, a.length, b0, b1, b.dir, b.length, reg,
                );
            }
        }
        (MU0 / (4.0 * PI)) * dot * 0.25 * acc
    } else {
        let gmd_reg = if a.is_thin_sheet && b.is_thin_sheet {
            1.0e-9
        } else {
            0.2235 * (a.thickness + b.thickness) * 0.5
        };
        let val = filament_neumann_integral(
            a.p_start, a.p_end, a.dir, a.length, b.p_start, b.p_end, b.dir, b.length, gmd_reg,
        );
        (MU0 / (4.0 * PI)) * dot * val
    }
}

/// Symmetrized double line integral $\int_0^{L_a}\int_0^{L_b} \frac{ds_a\,ds_b}{\sqrt{|\mathbf{r}_a - \mathbf{r}_b|^2 + a_{\text{reg}}^2}}$.
fn filament_neumann_integral(
    a0: [f64; 3],
    _a1: [f64; 3],
    ua: [f64; 3],
    la: f64,
    b0: [f64; 3],
    _b1: [f64; 3],
    ub: [f64; 3],
    lb: f64,
    reg: f64,
) -> f64 {
    // 3-point Gauss-Legendre nodes/weights on [0, 1]
    const GL3_T: [f64; 3] = [0.112_701_665_379_258_31, 0.5, 0.887_298_334_620_741_7];
    const GL3_W: [f64; 3] = [
        0.277_777_777_777_777_8,
        0.444_444_444_444_444_4,
        0.277_777_777_777_777_8,
    ];

    let one_way =
        |p0: [f64; 3], up: [f64; 3], lp: f64, q0: [f64; 3], uq: [f64; 3], lq: f64| -> f64 {
            let mut acc = 0.0_f64;
            for (&t, &w) in GL3_T.iter().zip(GL3_W.iter()) {
                let pt = add_scaled3(p0, up, t * lp);
                let v = [pt[0] - q0[0], pt[1] - q0[1], pt[2] - q0[2]];
                let proj = dot3(v, uq);
                let d2 = (dot3(v, v) - proj * proj).max(0.0);
                let d_perp = (d2 + reg * reg).sqrt().max(1.0e-12);
                let seg_int = ((lq - proj) / d_perp).asinh() - (-proj / d_perp).asinh();
                acc += w * lp * seg_int;
            }
            acc
        };

    0.5 * (one_way(a0, ua, la, b0, ub, lb) + one_way(b0, ub, lb, a0, ua, la))
}

/// Exact rank-1 common-mode sub-filament high-frequency internal inductance drop (Ohms) for
/// parallel `5 x 2` volumetric filaments sharing equipotential endpoints `(n_start, n_end)`.
///
/// Adding the same negative reactance `Delta X_cm = (omega * mu0 / (24*pi)) * (Im(Z_s(h))/(w*mu0*h/3) - 1) * L`
/// to every entry `(i, k)` of the `10 x 10` bundle removes the exact residual internal magnetic
/// flux inside the `h = t/2` half-thickness sub-filaments as skin depth shrinks below `t/2`
/// (vanishing identically at DC) without altering the transverse current distribution `I_1..I_10`!
#[inline]
#[must_use]
pub(crate) fn bundle_common_mode_reactance(a: &PeecBranch, b: &PeecBranch, freq_hz: f64) -> f64 {
    if a.exposed_perim_m.is_none()
        || b.exposed_perim_m.is_none()
        || a.n_start != b.n_start
        || a.n_end != b.n_end
        || a.sigma <= 0.0
        || freq_hz <= 0.0
    {
        return 0.0;
    }
    let h = 0.5 * (a.thickness + b.thickness);
    if h <= 1.0e-12 {
        return 0.0;
    }
    let omega = TWO_PI * freq_hz;
    let x_dc = omega * MU0 * h / 3.0;
    if x_dc <= 1.0e-30 {
        return 0.0;
    }
    let sigma = 0.5 * (a.sigma + b.sigma);
    let zs_v = surface_impedance(freq_hz, sigma, h, a.roughness, SheetExcitation::OneSided);
    let frac = (zs_v.im / x_dc - 1.0).min(0.0);
    let l_avg = 0.5 * (a.length + b.length);
    omega * (MU0 / (24.0 * PI)) * frac * l_avg
}

/// Frequency-dependent internal impedance $Z_{\text{int}}(\omega)$ of a PEEC branch (Ohms),
/// seamlessly capturing DC resistance + internal inductance + high-frequency skin effect +
/// Huray/Hammerstad surface roughness.
#[must_use]
pub fn branch_internal_impedance(b: &PeecBranch, freq_hz: f64) -> Complex64 {
    match b.kind {
        BranchKind::PlanarBar => {
            if let Some(perim) = b.exposed_perim_m {
                let w = b.width.max(1.0e-12);
                let h = b.thickness.max(1.0e-12);
                let side_exposed = (perim - w).max(0.0);
                let zs_v =
                    surface_impedance(freq_hz, b.sigma, h, b.roughness, SheetExcitation::OneSided);
                // Real 2D skin resistance only: 2D (w x t) volumetric GMD mutual/self filaments
                // already carry internal inductance and its HF drop without double-counting!
                // Using exact 1D diffusion depths dz_eff <= h and dx_eff <= w gives the exact
                // inclusion-exclusion L-shaped corner skin area `w*dz + side*dx - dx*dz`, which
                // equals `w*h` at DC and `(w + side - delta)*delta` at HF (never double-counting
                // the delta^2 corner overlap!).
                let r = if b.sigma > 0.0 && zs_v.re > 0.0 {
                    let dz_eff = 1.0 / (b.sigma * zs_v.re);
                    let side_h = side_exposed.min(h);
                    let a_eff = if side_h > 1.0e-12 {
                        let zs_h = surface_impedance(
                            freq_hz,
                            b.sigma,
                            w,
                            b.roughness,
                            SheetExcitation::OneSided,
                        );
                        let dx_eff = if zs_h.re > 0.0 {
                            1.0 / (b.sigma * zs_h.re)
                        } else {
                            w
                        };
                        (w * dz_eff + side_h * dx_eff - dx_eff * dz_eff).max(1.0e-24)
                    } else {
                        (w * dz_eff).max(1.0e-24)
                    };
                    b.length / (b.sigma * a_eff)
                } else {
                    0.0
                };
                Complex64::new(r, 0.0)
            } else {
                let zs = surface_impedance(
                    freq_hz,
                    b.sigma,
                    b.thickness,
                    b.roughness,
                    SheetExcitation::Symmetric,
                );
                zs * (b.length / b.width.max(1.0e-12))
            }
        }
        BranchKind::CylindricalVia {
            radius_m,
            resistance_override_ohm,
        } => {
            let z_cyl = cylindrical_internal_impedance(b.length, radius_m, b.sigma, freq_hz);
            if let Some(r_ov) = resistance_override_ohm {
                // Scale DC resistance to match foundry via-cut resistance while preserving AC skin ratio.
                let r_dc_cyl = b.length / (b.sigma * PI * radius_m * radius_m).max(1.0e-30);
                let scale = if r_dc_cyl > 0.0 { r_ov / r_dc_cyl } else { 1.0 };
                z_cyl * scale
            } else {
                z_cyl
            }
        }
        BranchKind::Bondwire { radius_m } => {
            cylindrical_internal_impedance(b.length, radius_m, b.sigma, freq_hz)
        }
    }
}

/// Exact cylindrical round-wire internal impedance via modified Bessel ratio
/// $Z_{\text{int}}(\omega) = R_{\text{dc}} \cdot \frac{\gamma r}{2} \frac{I_0(\gamma r)}{I_1(\gamma r)}$
/// where $\gamma = \sqrt{j\omega\mu_0\sigma}$. Smoothly transitions from
/// $R_{\text{dc}} + j\omega \frac{\mu_0 l}{8\pi}$ at DC to $\frac{l}{2\pi r}\sqrt{\frac{j\omega\mu_0}{\sigma}}$ at HF.
#[must_use]
pub fn cylindrical_internal_impedance(
    length_m: f64,
    radius_m: f64,
    sigma: f64,
    freq_hz: f64,
) -> Complex64 {
    let r_dc = length_m / (sigma * PI * radius_m * radius_m).max(1.0e-30);
    if freq_hz <= 0.0 || sigma <= 0.0 {
        return Complex64::new(r_dc, 0.0);
    }
    let omega = TWO_PI * freq_hz;
    let delta = (2.0 / (omega * MU0 * sigma)).sqrt();
    let x = radius_m / delta; // gamma * r = x * (1 + j)
    if x < 0.05 {
        let x2 = x * x;
        // Exact low-frequency Taylor expansion: 1 + (j/4) x^2 + (1/48) x^4
        let re = 1.0 + (x2 * x2) / 48.0;
        let im = 0.25 * x2;
        return Complex64::new(r_dc * re, r_dc * im);
    }
    if x > 12.0 {
        // Exact high-frequency Kelvin asymptotic expansion:
        // (gamma r / 2) * I0/I1 = 0.5*(1+j)*x + 0.25 + 3/(32*(1+j)*x)
        let z = Complex64::new(x, x);
        let ratio = 0.5 * z + Complex64::new(0.25, 0.0) + Complex64::new(3.0 / 32.0, 0.0) / z;
        return Complex64::new(r_dc, 0.0) * ratio;
    }
    // Power series for I0(z) and I1(z) converges rapidly to machine precision for |z| <= 17.
    let z = Complex64::new(x, x);
    let half_z = 0.5 * z;
    let hz2 = half_z * half_z;
    let mut i0 = Complex64::new(1.0, 0.0);
    let mut i1 = half_z;
    let mut term0 = Complex64::new(1.0, 0.0);
    let mut term1 = half_z;
    for k in 1..40 {
        let kf = k as f64;
        term0 = term0 * hz2 / (kf * kf);
        term1 = term1 * hz2 / (kf * (kf + 1.0));
        i0 += term0;
        i1 += term1;
        if term0.norm() <= 1.0e-16 * i0.norm() && term1.norm() <= 1.0e-16 * i1.norm() {
            break;
        }
    }
    Complex64::new(r_dc, 0.0) * half_z * (i0 / i1)
}

/// Stratified substrate + PEC backside magnetic image / eddy-current correction $\Delta L_{\text{sub}}(\omega)$
/// (complex Henries: real part = image inductance reduction, imaginary part = $-\text{R}_{\text{eddy}}/\omega$).
pub(crate) fn branch_substrate_delta_inductance(
    a: &PeecBranch,
    b: &PeecBranch,
    tbl: &RadialGreenTable,
    bottom_is_pec: bool,
    z_bot_m: f64,
) -> Complex64 {
    let dot_h = a.dir[0] * b.dir[0] + a.dir[1] * b.dir[1];
    let dot_z = a.dir[2] * b.dir[2];
    if dot_h.abs() <= 1.0e-12 && dot_z.abs() <= 1.0e-12 {
        return Complex64::new(0.0, 0.0);
    }

    let rho = (a.mid[0] - b.mid[0]).hypot(a.mid[1] - b.mid[1]);
    let dz = (a.mid[2] - b.mid[2]).abs();
    let rho_eval = rho.max(tbl.log_rho_min.exp());
    let r_eval = rho_eval.hypot(dz).max(1.0e-12);
    let (ga_xx, ga_zz, _) = tbl.eval(rho_eval);
    let g_free = Complex64::new(MU0 / (4.0 * PI * r_eval), 0.0);

    // Subtract direct quasi-static free-space kernel already integrated exactly in `l_free`.
    let mut dg_xx = ga_xx - g_free;
    let dg_zz = ga_zz - g_free;

    // For close PEC image (e.g. 2L PCB microstrip h = 254 um), use exact 3D image filament mutual
    // inductance when bottom is PEC and there is no conductive substrate between them, OR combine
    // cleanly with the Sommerfeld eddy-current remainder!
    if bottom_is_pec && a.mid[2] > z_bot_m && b.mid[2] > z_bot_m {
        let z_img_dist = (a.mid[2] - z_bot_m) + (b.mid[2] - z_bot_m);
        if z_img_dist < 2.0 * a.length.max(b.length) && dot_h.abs() > 1.0e-12 {
            // Replace point-approximated PEC image with exact filament-to-image-filament Neumann integral!
            let r_img = rho.hypot(z_img_dist).max(1.0e-9);
            let g_img_pt = Complex64::new(-MU0 / (4.0 * PI * r_img), 0.0);
            let mut b_img = b.clone();
            b_img.p_start[2] = 2.0 * z_bot_m - b.p_start[2];
            b_img.p_end[2] = 2.0 * z_bot_m - b.p_end[2];
            b_img.mid[2] = 2.0 * z_bot_m - b.mid[2];
            b_img.dir[2] = -b.dir[2];
            let m_img_exact = -branch_mutual_inductance_free(a, &b_img);
            let dg_eddy = dg_xx - g_img_pt;
            return Complex64::new(m_img_exact, 0.0)
                + (dot_h * dg_eddy + dot_z * dg_zz) * (a.length * b.length);
        }
    }

    // Enforce passive sign on magnetic eddy losses: Im(dg) <= 0 => Re(j*w*dg) >= 0.
    if dg_xx.im > 0.0 {
        dg_xx.im = 0.0;
    }
    (dot_h * dg_xx + dot_z * dg_zz) * (a.length * b.length)
}

/// Exact analytical integral of $1/\sqrt{x^2 + y^2 + z^2}$ over $[x_1, x_2] \times [y_1, y_2]$.
#[must_use]
pub fn rect_inv_r_integral(x1: f64, x2: f64, y1: f64, y2: f64, z_abs: f64) -> f64 {
    let f = |x: f64, y: f64| -> f64 {
        let r = (x * x + y * y + z_abs * z_abs).sqrt();
        let t1 = if x.abs() > 1.0e-18 {
            x * (y + r).max(1.0e-30).ln()
        } else {
            0.0
        };
        let t2 = if y.abs() > 1.0e-18 {
            y * (x + r).max(1.0e-30).ln()
        } else {
            0.0
        };
        let t3 = if z_abs > 1.0e-18 {
            -z_abs * (x * y).atan2(z_abs * r)
        } else {
            0.0
        };
        t1 + t2 + t3
    };
    f(x2, y2) - f(x1, y2) - f(x2, y1) + f(x1, y1)
}

/// Self potential coefficient $P_{ii}(\omega) = \frac{1}{A_i^2}\iint G_q\,dS\,dS'$ for a panel or wire node.
/// Uses exact composite Gauss-Legendre polar autocorrelation integration (where the Jacobian
/// $\rho$ cancels the $1/\rho$ singularity identically!) plus the real rectangular aspect-ratio
/// correction, using the exact same radial quadrature grid as [`panel_mutual_potential`] so
/// common-mode substrate loss cancels to machine precision.
pub(crate) fn panel_self_potential(
    node: &PeecNode,
    tbl: &RadialGreenTable,
    h_scale: f64,
) -> Complex64 {
    if node.wire_radius > 0.0 {
        let r_eff = node.wire_radius.max(1.0e-9);
        let l = node.du.max(2.0 * r_eff);
        let c_sing = tbl.env_gq[0];
        let self_1_over_r = 2.0 * ((0.5 * l / r_eff).asinh()) / l;
        let (_, _, gq_mid) = tbl.eval(r_eff.max(tbl.log_rho_min.exp()));
        let gq_rem = gq_mid - c_sing / (4.0 * PI * r_eff);
        return c_sing * (self_1_over_r / (4.0 * PI)) + gq_rem;
    }

    let du = node.du.max(1.0e-10);
    let dv = node.dv.max(1.0e-10);
    let aspect = (du / dv).max(dv / du);
    if (aspect > 2.2 || du.min(dv) < 8.0 * h_scale) && tbl.direct_gq.re > 0.0 {
        return rect_autocorr_potential(du, dv, 0.0, tbl);
    }
    let area = du * dv;
    let r_eq = (area / PI).sqrt();
    radial_disk_autocorr_full_gq(tbl, r_eq, h_scale)
}

/// Exact 2D rectangular autocorrelation potential for a panel `du x dv` at vertical offset `dz >= 0`
/// in a homogeneous stratum with `tbl.direct_gq.re > 0.0`:
/// - Singular $1/R$ direct term integrated analytically via [`rect_panel_inv_r_avg`].
/// - Smooth layered-image remainder $G_q(\rho) - c_{\text{sing}}/(4\pi\sqrt{\rho^2+dz^2})$
///   integrated on $[0, du] \times [0, dv]$ using quadratic-clustered 6-point Gauss-Legendre
///   ($u = du \cdot t^2$, exact weight $4(1-u/du)(1-v/dv)$), eliminating disk/rectangle image mismatch
///   even for high-aspect strips closely spaced above a substrate ($h \ll du$).
pub(crate) fn rect_autocorr_potential(
    du: f64,
    dv: f64,
    dz: f64,
    tbl: &RadialGreenTable,
) -> Complex64 {
    const GL6_X: [f64; 6] = [
        0.033_765_242_898_424,
        0.169_395_306_766_868,
        0.380_690_406_958_402,
        0.619_309_593_041_598,
        0.830_604_693_233_132,
        0.966_234_757_101_576,
    ];
    const GL6_W: [f64; 6] = [
        0.085_662_246_189_585,
        0.180_380_786_524_069,
        0.233_956_967_286_346,
        0.233_956_967_286_346,
        0.180_380_786_524_069,
        0.085_662_246_189_585,
    ];
    let c_sing = tbl.direct_gq;
    let direct = c_sing * (rect_panel_inv_r_avg(du, dv, dz) / (4.0 * PI));
    let rho_floor = tbl.log_rho_min.exp();
    let mut rem = Complex64::new(0.0, 0.0);
    for (&tx, &wx) in GL6_X.iter().zip(GL6_W.iter()) {
        let tx2 = tx * tx;
        let u = du * tx2;
        let ju = 2.0 * tx * (1.0 - tx2) * wx;
        for (&ty, &wy) in GL6_X.iter().zip(GL6_W.iter()) {
            let ty2 = ty * ty;
            let v = dv * ty2;
            let jv = 2.0 * ty * (1.0 - ty2) * wy;
            let rho = u.hypot(v).max(rho_floor);
            let r_3d = rho.hypot(dz).max(1.0e-12);
            let (_, _, gq) = tbl.eval(rho);
            rem += (gq - c_sing / (4.0 * PI * r_3d)) * (4.0 * ju * jv);
        }
    }
    direct + rem
}

/// Mutual potential coefficient $P_{ij}(\omega)$ between nodes `a` and `b` (strictly symmetric!).
pub(crate) fn panel_mutual_potential(
    a: &PeecNode,
    b: &PeecNode,
    tbl: &RadialGreenTable,
    h_scale: f64,
) -> Complex64 {
    let dx = a.panel_center[0] - b.panel_center[0];
    let dy = a.panel_center[1] - b.panel_center[1];
    let dz = (a.panel_center[2] - b.panel_center[2]).abs();
    let rho = dx.hypot(dy);
    let max_dim = a.du.max(a.dv).max(b.du).max(b.dv);

    // Far-field point-to-point evaluation (smooth Green's function; 2.65 avoids exact 2.5*du grid ratios).
    if rho > 2.65 * max_dim {
        let (_, _, gq) = tbl.eval(rho);
        return gq;
    }

    // Identical stacked coaxial panels (e.g. uniform parallel-plate MIM capacitor or bottom/top faces
    // of a 3D thick metal node): evaluate on the exact rectangular autocorrelation grid when the
    // dielectric gap is resolved, or geometrically graded disk autocorrelation for ultra-thin MIM!
    let same_xy_and_size = rho < 1.0e-3 * max_dim
        && (a.du - b.du).abs() < 1.0e-3 * max_dim
        && (a.dv - b.dv).abs() < 1.0e-3 * max_dim;
    if dz > 1.0e-11 && same_xy_and_size {
        let du = 0.5 * (a.du + b.du);
        let dv = 0.5 * (a.dv + b.dv);
        let aspect = (du / dv).max(dv / du);
        if (aspect > 2.2 || dz >= 0.20 * du.min(dv)) && tbl.direct_gq.re > 0.0 {
            return rect_autocorr_potential(du, dv, dz, tbl);
        }
        if dz < 0.35 * max_dim {
            let r_eq = (0.5 * (a.area + b.area) / PI).sqrt();
            return radial_disk_autocorr_full_gq(tbl, r_eq, h_scale);
        }
    }

    // Near-field pair (adjacent strips, shifted/unequal stacked MIM plates, or cross-layer pads):
    // Whenever both panels share a dielectric stratum (`tbl.direct_gq.re > 0.0`), extract the
    // sharp 1/R singularity analytically via `rect_pair_inv_r_exact` (exact closed-form inner rect
    // integral + 3x3 or 2x2 outer Gauss) and integrate only the smooth layered-image remainder!
    const G2: [f64; 2] = [-0.288_675_134_594_812_9, 0.288_675_134_594_812_9];
    const G3_X: [f64; 3] = [-0.387_298_334_620_741_7, 0.0, 0.387_298_334_620_741_7];
    const G3_W: [f64; 3] = [
        0.277_777_777_777_777_8,
        0.444_444_444_444_444_4,
        0.277_777_777_777_777_8,
    ];
    if a.wire_radius == 0.0 && b.wire_radius == 0.0 {
        let aspect_a = (a.du / a.dv.max(1.0e-12)).max(a.dv / a.du.max(1.0e-12));
        let aspect_b = (b.du / b.dv.max(1.0e-12)).max(b.dv / b.du.max(1.0e-12));
        let overlapping_same_medium = dz > 1.0e-11 && dz < 0.5 * max_dim && rho < max_dim;
        let c_sing = tbl.direct_gq;
        if c_sing.re > 0.0 && (aspect_a > 2.2 || aspect_b > 2.2 || overlapping_same_medium) {
            let inv_r_exact =
                0.5 * (rect_pair_inv_r_exact(a, b, dz) + rect_pair_inv_r_exact(b, a, dz));
            let mut rem_acc = Complex64::new(0.0, 0.0);
            for &gua in &G2 {
                for &gva in &G2 {
                    let pa = [
                        a.panel_center[0] + gua * a.du * a.u_hat[0] + gva * a.dv * a.v_hat[0],
                        a.panel_center[1] + gua * a.du * a.u_hat[1] + gva * a.dv * a.v_hat[1],
                    ];
                    for &gub in &G2 {
                        for &gvb in &G2 {
                            let pb = [
                                b.panel_center[0]
                                    + gub * b.du * b.u_hat[0]
                                    + gvb * b.dv * b.v_hat[0],
                                b.panel_center[1]
                                    + gub * b.du * b.u_hat[1]
                                    + gvb * b.dv * b.v_hat[1],
                            ];
                            let r_xy = (pa[0] - pb[0])
                                .hypot(pa[1] - pb[1])
                                .max(tbl.log_rho_min.exp());
                            let r_3d = r_xy.hypot(dz).max(1.0e-12);
                            let (_, _, gq) = tbl.eval(r_xy);
                            rem_acc += gq - c_sing / (4.0 * PI * r_3d);
                        }
                    }
                }
            }
            c_sing * (inv_r_exact / (4.0 * PI)) + rem_acc / 16.0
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
                                b.panel_center[0]
                                    + gub * b.du * b.u_hat[0]
                                    + gvb * b.dv * b.v_hat[0],
                                b.panel_center[1]
                                    + gub * b.du * b.u_hat[1]
                                    + gvb * b.dv * b.v_hat[1],
                            ];
                            let r_xy = (pa[0] - pb[0])
                                .hypot(pa[1] - pb[1])
                                .max(tbl.log_rho_min.exp());
                            let (_, _, gq) = tbl.eval(r_xy);
                            acc += gq * (wa * wb);
                        }
                    }
                }
            }
            acc
        }
    } else {
        let (_, _, gq) = tbl.eval(rho.max(tbl.log_rho_min.exp()));
        gq
    }
}

/// Exact analytical $1/R$ double-average between two arbitrary oriented rectangles `obs` and `src`
/// separated vertically by `dz` using 3x3 Gauss-Legendre on `obs` against closed-form
/// [`rect_inv_r_integral`] on `src`. Eliminates quadrature aliasing on touching strips and
/// closely spaced overlapping parallel plates (e.g. MIM capacitors).
pub(crate) fn rect_pair_inv_r_exact(obs: &PeecNode, src: &PeecNode, dz: f64) -> f64 {
    const G3_X: [f64; 3] = [-0.387_298_334_620_741_7, 0.0, 0.387_298_334_620_741_7];
    const G3_W: [f64; 3] = [
        0.277_777_777_777_777_8,
        0.444_444_444_444_444_4,
        0.277_777_777_777_777_8,
    ];
    let area_src = (src.du * src.dv).max(1.0e-18);
    let mut acc = 0.0_f64;
    for (iu, &gu) in G3_X.iter().enumerate() {
        for (iv, &gv) in G3_X.iter().enumerate() {
            let w = G3_W[iu] * G3_W[iv];
            let p_obs = [
                obs.panel_center[0] + gu * obs.du * obs.u_hat[0] + gv * obs.dv * obs.v_hat[0],
                obs.panel_center[1] + gu * obs.du * obs.u_hat[1] + gv * obs.dv * obs.v_hat[1],
            ];
            let rel = [
                p_obs[0] - src.panel_center[0],
                p_obs[1] - src.panel_center[1],
            ];
            let u0 = rel[0] * src.u_hat[0] + rel[1] * src.u_hat[1];
            let v0 = rel[0] * src.v_hat[0] + rel[1] * src.v_hat[1];
            acc += w * rect_inv_r_integral(
                -0.5 * src.du - u0,
                0.5 * src.du - u0,
                -0.5 * src.dv - v0,
                0.5 * src.dv - v0,
                dz,
            );
        }
    }
    acc / area_src
}

/// Exact closed-form 4D double-averaged $1/\sqrt{(x-x')^2 + (y-y')^2 + dz^2}$ over a rectangle
/// `du x dv` (Ruehli 1973 / Eibert-Hansen) for ALL `dz >= 0` — zero quadrature error!
pub(crate) fn rect_panel_inv_r_avg(du: f64, dv: f64, dz: f64) -> f64 {
    let a = du.max(1.0e-12);
    let b = dv.max(1.0e-12);
    let z = dz.abs();
    if z <= 1.0e-14 {
        let d = a.hypot(b);
        return (2.0 / (3.0 * a * a * b * b))
            * (a.powi(3) + b.powi(3) - d.powi(3)
                + 3.0 * a * b * b * (a / b).asinh()
                + 3.0 * a * a * b * (b / a).asinh());
    }
    let a2 = a * a;
    let b2 = b * b;
    let z2 = z * z;
    let d = (a2 + b2 + z2).sqrt();
    let ra = (a2 + z2).sqrt();
    let rb = (b2 + z2).sqrt();
    let i00 = a * ((b + d) / ra).ln() + b * ((a + d) / rb).ln() - z * (a * b).atan2(z * d);
    let i01 = 0.5 * (a * d + (b2 + z2) * (a / rb).asinh() - a * ra - z2 * (a / z).asinh());
    let i10 = 0.5 * (b * d + (a2 + z2) * (b / ra).asinh() - b * rb - z2 * (b / z).asinh());
    let i11 = (d.powi(3) - ra.powi(3) - rb.powi(3) + z.powi(3)) / 3.0;
    (4.0 / (a2 * b2)) * (a * b * i00 - a * i01 - b * i10 + i11)
}

/// Exact double-averaged full stratified potential integral over a disk of radius `r_eq`:
/// $\frac{1}{A^2}\iint_{D\times D} G_q(|\mathbf{r}-\mathbf{r}'|)\,dS\,dS' = \int_0^{2R} \frac{4\rho}{\pi R^2}\left[\arccos\frac{\rho}{2R} - \frac{\rho}{2R}\sqrt{1-(\frac{\rho}{2R})^2}\right] G_q(\rho)\,d\rho$.
/// Notice $\rho G_q(\rho)$ is completely finite at $\rho \to 0$ even when $dz = 0$!
/// Uses composite 8-point Gauss-Legendre on geometrically graded sub-intervals determined ONLY by
/// `(h_scale, 2*r_eq)`, guaranteeing identical quadrature points across `(z_a, z_a)`, `(z_b, z_b)`,
/// and `(z_a, z_b)` for exact common-mode loss cancellation and $< 0.2\%$ MIM accuracy.
fn radial_disk_autocorr_full_gq(tbl: &RadialGreenTable, r_eq: f64, h_scale: f64) -> Complex64 {
    // 8-point Gauss-Legendre nodes/weights on [-1, 1]
    const GL8_X: [f64; 8] = [
        -0.960_289_856_497_536_3,
        -0.796_666_477_413_626_7,
        -0.525_532_409_916_329,
        -0.183_434_642_495_649_8,
        0.183_434_642_495_649_8,
        0.525_532_409_916_329,
        0.796_666_477_413_626_7,
        0.960_289_856_497_536_3,
    ];
    const GL8_W: [f64; 8] = [
        0.101_228_536_290_376_26,
        0.222_381_034_453_374_48,
        0.313_706_645_877_887_3,
        0.362_683_783_378_362,
        0.362_683_783_378_362,
        0.313_706_645_877_887_3,
        0.222_381_034_453_374_48,
        0.101_228_536_290_376_26,
    ];

    let r_max = (2.0 * r_eq).max(1.0e-9);
    // Build geometric breakpoints from 0 to r_max independent of dz!
    let mut breaks = Vec::with_capacity(14);
    breaks.push(0.0_f64);
    let mut b = h_scale.min(r_max * 0.25).max(1.0e-9);
    while b < r_max * 0.99 {
        breaks.push(b);
        b *= 3.0;
    }
    breaks.push(r_max);

    let inv_r2 = 1.0 / (r_eq * r_eq);
    let rho_min_tbl = tbl.log_rho_min.exp();
    let dz = tbl.dz_m;
    let c_sing_0 = tbl.env_gq[0];

    let mut acc = Complex64::new(0.0, 0.0);
    for seg in breaks.windows(2) {
        let a = seg[0];
        let b_end = seg[1];
        let mid = 0.5 * (a + b_end);
        let half = 0.5 * (b_end - a);
        for (&gx, &gw) in GL8_X.iter().zip(GL8_W.iter()) {
            let rho = mid + half * gx;
            let t = (rho / r_max).clamp(0.0, 1.0);
            let w_ac = (2.0 / PI) * (t.acos() - t * (1.0 - t * t).max(0.0).sqrt());
            // Evaluate rho * G_q(rho) cleanly without 1/0 blowup when rho < rho_min_tbl & dz == 0.
            let rho_gq = if rho < rho_min_tbl && dz <= 1.0e-12 {
                c_sing_0 / (4.0 * PI)
            } else {
                let (_, _, gq) = tbl.eval(rho.max(rho_min_tbl));
                gq * rho
            };
            acc += rho_gq * (2.0 * inv_r2 * w_ac * half * gw);
        }
    }
    acc
}

// ============================================================================
// Phase V2-1: 3D Thick-Metal Surface Charge Panels & Equipotential Schur Condensation
// ============================================================================

/// Single source of truth for vertical sidewall sub-panel `(center_frac, height_frac)` layout.
/// 3 edge-graded strips `[12%, 76%, 12%]` resolve top/bottom 90-deg corner charge singularities
/// to `<= 1.5%` on closely-spaced facing sidewalls while keeping 3-turn spiral sweeps `< 230 ms`.
pub(crate) const SIDEWALL_Z_FRACS: [(f64, f64); 3] = [(0.06, 0.12), (0.50, 0.76), (0.94, 0.12)];

/// Collects all distinct quantized vertical elevations (1 nm resolution) required across
/// 3D surface panels (`z_bot`, sidewall strip centers, `z_top`) and 3D volumetric branches.
#[must_use]
pub(crate) fn collect_model_z_levels(model: &PeecModel) -> Vec<i64> {
    let quantize_z = |z: f64| -> i64 { (z / NM_TO_M).round() as i64 };
    let mut z_set = std::collections::BTreeSet::new();
    for n in &model.nodes {
        z_set.insert(quantize_z(n.pos[2]));
        if n.is_thick_3d && (n.z_top - n.z_bot) > 1.0e-9 {
            let t = n.z_top - n.z_bot;
            z_set.insert(quantize_z(n.z_bot));
            z_set.insert(quantize_z(n.z_top));
            if n.exposed_sidewalls.iter().any(|&e| e) {
                for &(cf, _) in &SIDEWALL_Z_FRACS {
                    z_set.insert(quantize_z(n.z_bot + cf * t));
                }
            }
        }
    }
    for b in &model.branches {
        z_set.insert(quantize_z(b.mid[2]));
    }
    z_set.into_iter().collect()
}

/// Expands electrical [`PeecNode`]s into their physical 3D electrostatic [`SurfacePanel`]s
/// (1-to-1 for thin sheets/wires; bottom + top + split exposed vertical sidewalls for 3D thick metals).
#[must_use]
pub(crate) fn build_surface_panels(nodes: &[PeecNode]) -> Vec<SurfacePanel> {
    let mut panels = Vec::with_capacity(nodes.len() * 2);
    for (ni, n) in nodes.iter().enumerate() {
        let t = n.z_top - n.z_bot;
        if !n.is_thick_3d || n.wire_radius > 0.0 || t <= 1.0e-9 {
            panels.push(SurfacePanel {
                node_idx: ni,
                center: n.panel_center,
                u_hat: n.u_hat,
                v_hat: n.v_hat,
                n_hat: [0.0, 0.0, 1.0],
                du: n.du,
                dv: n.dv,
                face: PanelFace::Horizontal,
                wire_radius: n.wire_radius,
                z_eval: n.pos[2],
            });
            continue;
        }
        // Bottom & top horizontal faces: for full-width equipotential 3D trace nodes (both lateral
        // sidewalls exposed, or width >= 1.2*t), subdivide transversely into 5 edge-graded strips
        // [3%, 11%, 72%, 11%, 3%] to resolve the exact r^{-1/3} 90-deg corner charge singularity!
        let h_fracs: &[f64] = if n.exposed_sidewalls[0] && n.exposed_sidewalls[1] && n.dv >= 1.2 * t
        {
            &[0.03, 0.11, 0.72, 0.11, 0.03]
        } else {
            &[1.0]
        };
        let mut v_cursor = -0.5 * n.dv;
        for &frac in h_fracs {
            let sub_dv = frac * n.dv;
            let v_off = v_cursor + 0.5 * sub_dv;
            v_cursor += sub_dv;
            let cx = n.panel_center[0] + v_off * n.v_hat[0];
            let cy = n.panel_center[1] + v_off * n.v_hat[1];
            // Bottom horizontal face at z_bot
            panels.push(SurfacePanel {
                node_idx: ni,
                center: [cx, cy, n.z_bot],
                u_hat: n.u_hat,
                v_hat: n.v_hat,
                n_hat: [0.0, 0.0, 1.0],
                du: n.du,
                dv: sub_dv,
                face: PanelFace::Horizontal,
                wire_radius: 0.0,
                z_eval: n.z_bot,
            });
            // Top horizontal face at z_top
            panels.push(SurfacePanel {
                node_idx: ni,
                center: [cx, cy, n.z_top],
                u_hat: n.u_hat,
                v_hat: n.v_hat,
                n_hat: [0.0, 0.0, 1.0],
                du: n.du,
                dv: sub_dv,
                face: PanelFace::Horizontal,
                wire_radius: 0.0,
                z_eval: n.z_top,
            });
        }
        // Split exposed vertical sidewalls into 3 edge-graded vertical strips [12%, 76%, 12%].
        let v_strips: [(f64, f64); 3] = SIDEWALL_Z_FRACS.map(|(cf, hf)| (n.z_bot + cf * t, hf * t));
        // neg_v and pos_v lateral sidewalls
        for &(flag, sign) in &[
            (n.exposed_sidewalls[0], -0.5),
            (n.exposed_sidewalls[1], 0.5),
        ] {
            if !flag {
                continue;
            }
            let cx = n.panel_center[0] + sign * n.dv * n.v_hat[0];
            let cy = n.panel_center[1] + sign * n.dv * n.v_hat[1];
            for &(zc, dz_s) in &v_strips {
                panels.push(SurfacePanel {
                    node_idx: ni,
                    center: [cx, cy, zc],
                    u_hat: n.u_hat,
                    v_hat: [0.0, 0.0, 1.0],
                    n_hat: n.v_hat,
                    du: n.du,
                    dv: dz_s,
                    face: PanelFace::VerticalSidewall,
                    wire_radius: 0.0,
                    z_eval: zc,
                });
            }
        }
        // neg_u and pos_u exposed end-cap sidewalls
        for &(flag, sign) in &[
            (n.exposed_sidewalls[2], -0.5),
            (n.exposed_sidewalls[3], 0.5),
        ] {
            if !flag {
                continue;
            }
            let cx = n.panel_center[0] + sign * n.du * n.u_hat[0];
            let cy = n.panel_center[1] + sign * n.du * n.u_hat[1];
            for &(zc, dz_s) in &v_strips {
                panels.push(SurfacePanel {
                    node_idx: ni,
                    center: [cx, cy, zc],
                    u_hat: n.v_hat,
                    v_hat: [0.0, 0.0, 1.0],
                    n_hat: n.u_hat,
                    du: n.dv,
                    dv: dz_s,
                    face: PanelFace::VerticalSidewall,
                    wire_radius: 0.0,
                    z_eval: zc,
                });
            }
        }
    }
    panels
}

/// Exact analytical $1/R$ double-average between two arbitrary 3D oriented rectangles `obs` and `src`
/// (horizontal-horizontal, vertical-vertical, or touching orthogonal horizontal-vertical!).
pub(crate) fn rect_pair_inv_r_3d(obs: &SurfacePanel, src: &SurfacePanel, use_g5: bool) -> f64 {
    const G3_X: [f64; 3] = [-0.387_298_334_620_741_7, 0.0, 0.387_298_334_620_741_7];
    const G3_W: [f64; 3] = [
        0.277_777_777_777_777_8,
        0.444_444_444_444_444_4,
        0.277_777_777_777_777_8,
    ];
    const G5_X: [f64; 5] = [
        -0.453_089_922_969_331_9,
        -0.269_234_655_052_841_6,
        0.0,
        0.269_234_655_052_841_6,
        0.453_089_922_969_331_9,
    ];
    const G5_W: [f64; 5] = [
        0.118_463_442_528_094_54,
        0.239_314_335_249_683_24,
        0.284_444_444_444_444_44,
        0.239_314_335_249_683_24,
        0.118_463_442_528_094_54,
    ];
    let (gx, gw): (&[f64], &[f64]) = if use_g5 {
        (&G5_X, &G5_W)
    } else {
        (&G3_X, &G3_W)
    };
    let area_src = (src.du * src.dv).max(1.0e-18);
    let mut acc = 0.0_f64;
    for (&gu, &wu) in gx.iter().zip(gw.iter()) {
        for (&gv, &wv) in gx.iter().zip(gw.iter()) {
            let po = [
                obs.center[0] + gu * obs.du * obs.u_hat[0] + gv * obs.dv * obs.v_hat[0],
                obs.center[1] + gu * obs.du * obs.u_hat[1] + gv * obs.dv * obs.v_hat[1],
                obs.center[2] + gu * obs.du * obs.u_hat[2] + gv * obs.dv * obs.v_hat[2],
            ];
            let rel = [
                po[0] - src.center[0],
                po[1] - src.center[1],
                po[2] - src.center[2],
            ];
            let u0 = dot3(rel, src.u_hat);
            let v0 = dot3(rel, src.v_hat);
            let d_norm = dot3(rel, src.n_hat).abs();
            acc += wu
                * wv
                * rect_inv_r_integral(
                    -0.5 * src.du - u0,
                    0.5 * src.du - u0,
                    -0.5 * src.dv - v0,
                    0.5 * src.dv - v0,
                    d_norm,
                );
        }
    }
    acc / area_src
}

/// Self potential coefficient $P_{ii}(\omega)$ for a 3D horizontal or vertical surface panel.
pub(crate) fn surface_panel_self_potential(
    p: &SurfacePanel,
    tbl: &RadialGreenTable,
    h_scale: f64,
) -> Complex64 {
    if p.wire_radius == 0.0 && p.face == PanelFace::Horizontal && tbl.direct_gq.re > 0.0 {
        return rect_autocorr_potential(p.du.max(1.0e-10), p.dv.max(1.0e-10), 0.0, tbl);
    }
    if p.wire_radius > 0.0 || p.face == PanelFace::Horizontal {
        // Delegate to exact horizontal/wire kernel without allocating.
        let dummy = PeecNode {
            pos: p.center,
            panel_center: p.center,
            u_hat: p.u_hat,
            v_hat: p.v_hat,
            du: p.du,
            dv: p.dv,
            area: (p.du * p.dv).max(1.0e-18),
            z_bot: p.center[2],
            z_top: p.center[2],
            is_thick_3d: false,
            exposed_sidewalls: [false; 4],
            layer_idx: None,
            shape_idx: None,
            bondwire_id: None,
            bondwire_pt_idx: None,
            wire_radius: p.wire_radius,
            net: String::new(),
        };
        return panel_self_potential(&dummy, tbl, h_scale);
    }
    // Vertical sidewall self-potential: exact closed-form 4D 1/R average + smooth image remainder!
    const GL6_X: [f64; 6] = [
        0.033_765_242_898_424,
        0.169_395_306_766_868,
        0.380_690_406_958_402,
        0.619_309_593_041_598,
        0.830_604_693_233_132,
        0.966_234_757_101_576,
    ];
    const GL6_W: [f64; 6] = [
        0.085_662_246_189_585,
        0.180_380_786_524_069,
        0.233_956_967_286_346,
        0.233_956_967_286_346,
        0.180_380_786_524_069,
        0.085_662_246_189_585,
    ];
    let c_sing = tbl.direct_gq;
    let direct = c_sing * (rect_panel_inv_r_avg(p.du, p.dv, 0.0) / (4.0 * PI));
    let rho_floor = tbl.log_rho_min.exp();
    let mut rem = Complex64::new(0.0, 0.0);
    for (&tx, &wx) in GL6_X.iter().zip(GL6_W.iter()) {
        let tx2 = tx * tx;
        let u = p.du * tx2;
        let ju = 2.0 * tx * (1.0 - tx2) * wx;
        let rho = u.max(rho_floor);
        let (_, _, gq) = tbl.eval(rho);
        rem += (gq - c_sing / (4.0 * PI * rho)) * (2.0 * ju);
    }
    direct + rem
}

/// Precomputes all frequency-independent 3D surface panels and near-field analytical `1/(4*pi*R)`
/// integrals ONCE in parallel across all CPU threads!
#[must_use]
pub(crate) fn build_panel_geom_cache(nodes: &[PeecNode]) -> PanelGeomCache {
    let panels = build_surface_panels(nodes);
    let ns = panels.len();
    let self_inv_r_4pi: Vec<f64> = panels
        .iter()
        .map(|p| {
            if p.wire_radius > 0.0 {
                let r_eff = p.wire_radius.max(1.0e-9);
                let l = p.du.max(2.0 * r_eff);
                (2.0 * (0.5 * l / r_eff).asinh() / l) / (4.0 * PI)
            } else {
                rect_panel_inv_r_avg(p.du.max(1.0e-10), p.dv.max(1.0e-10), 0.0) / (4.0 * PI)
            }
        })
        .collect();

    let near_inv_r_4pi: Vec<Vec<(usize, f64)>> = (0..ns)
        .into_par_iter()
        .map(|i| {
            let a = &panels[i];
            let mut row = Vec::new();
            for k in (i + 1)..ns {
                let b = &panels[k];
                let d3 = dist3(a.center, b.center);
                let max_dim = a.du.max(a.dv).max(b.du).max(b.dv);
                if d3 > 2.85 * max_dim {
                    continue;
                }
                if a.wire_radius > 0.0 || b.wire_radius > 0.0 {
                    continue;
                }
                let inv_r = if a.face == PanelFace::Horizontal && b.face == PanelFace::Horizontal {
                    let rho = (a.center[0] - b.center[0]).hypot(a.center[1] - b.center[1]);
                    let dz = (a.center[2] - b.center[2]).abs();
                    let same_xy = rho < 1.0e-3 * max_dim
                        && (a.du - b.du).abs() < 1.0e-3 * max_dim
                        && (a.dv - b.dv).abs() < 1.0e-3 * max_dim;
                    if dz > 1.0e-11 && same_xy {
                        rect_panel_inv_r_avg(0.5 * (a.du + b.du), 0.5 * (a.dv + b.dv), dz)
                    } else {
                        let close_overlap =
                            dz > 1.0e-11 && dz < 0.35 * max_dim && rho < 0.85 * max_dim;
                        0.5 * (rect_pair_inv_r_3d(a, b, close_overlap)
                            + rect_pair_inv_r_3d(b, a, close_overlap))
                    }
                } else {
                    // Use 5x5 Gauss ONLY for topologically touching orthogonal faces on the same node!
                    let touching_ortho = a.face != b.face && a.node_idx == b.node_idx;
                    0.5 * (rect_pair_inv_r_3d(a, b, touching_ortho)
                        + rect_pair_inv_r_3d(b, a, touching_ortho))
                };
                row.push((k, inv_r / (4.0 * PI)));
            }
            row
        })
        .collect();

    PanelGeomCache {
        panels,
        self_inv_r_4pi,
        near_inv_r_4pi,
    }
}

/// Mutual potential coefficient $P_{ij}(\omega)$ between two 3D surface panels (strictly symmetric!),
/// reusing precomputed `inv_r_4pi_opt` when available for >30x faster frequency sweeps.
pub(crate) fn surface_panel_mutual_potential_cached<'a, F>(
    a: &SurfacePanel,
    b: &SurfacePanel,
    inv_r_4pi_opt: Option<f64>,
    lookup_table: &F,
    h_scale: f64,
) -> Complex64
where
    F: Fn(f64, f64) -> &'a RadialGreenTable,
{
    let tbl_ab = lookup_table(a.z_eval, b.z_eval);
    let d3 = dist3(a.center, b.center);
    let rho_c = (a.center[0] - b.center[0]).hypot(a.center[1] - b.center[1]);
    let max_dim = a.du.max(a.dv).max(b.du).max(b.dv);
    if a.wire_radius > 0.0
        || b.wire_radius > 0.0
        || (inv_r_4pi_opt.is_none() && d3 > 2.85 * max_dim)
    {
        let (_, _, gq) = tbl_ab.eval(rho_c.max(tbl_ab.log_rho_min.exp()));
        return gq;
    }

    // Coaxial stacked horizontal faces (bottom/top of same thick 3D node or MIM plate):
    if a.face == PanelFace::Horizontal && b.face == PanelFace::Horizontal {
        let dz = (a.center[2] - b.center[2]).abs();
        let same_xy_and_size = rho_c < 1.0e-3 * max_dim
            && (a.du - b.du).abs() < 1.0e-3 * max_dim
            && (a.dv - b.dv).abs() < 1.0e-3 * max_dim;
        if dz > 1.0e-11 && same_xy_and_size && tbl_ab.direct_gq.re > 0.0 {
            return rect_autocorr_potential(0.5 * (a.du + b.du), 0.5 * (a.dv + b.dv), dz, tbl_ab);
        }
    }

    // Determine exact short-range 1/R singularity amplitude (handles interface-touching pairs cleanly!).
    let tbl_aa = lookup_table(a.z_eval, a.z_eval);
    let tbl_bb = lookup_table(b.z_eval, b.z_eval);
    let c_ab = tbl_ab.direct_gq;
    let c_sing = if c_ab.re > 0.0 {
        if (tbl_aa.direct_gq.re - c_ab.re).abs() > 1.0e-3 * c_ab.re {
            tbl_aa.direct_gq
        } else if (tbl_bb.direct_gq.re - c_ab.re).abs() > 1.0e-3 * c_ab.re {
            tbl_bb.direct_gq
        } else {
            c_ab
        }
    } else {
        Complex64::new(0.0, 0.0)
    };

    const G2: [f64; 2] = [-0.288_675_134_594_812_9, 0.288_675_134_594_812_9];
    let dz_eval = (a.z_eval - b.z_eval).abs();
    if c_sing.re > 0.0 && a.wire_radius == 0.0 && b.wire_radius == 0.0 {
        let inv_r_4pi = inv_r_4pi_opt.unwrap_or_else(|| {
            let use_g5 = if a.face == PanelFace::Horizontal && b.face == PanelFace::Horizontal {
                dz_eval > 1.0e-11 && dz_eval < 0.35 * max_dim && rho_c < 0.85 * max_dim
            } else {
                a.face != b.face && a.node_idx == b.node_idx
            };
            0.5 * (rect_pair_inv_r_3d(a, b, use_g5) + rect_pair_inv_r_3d(b, a, use_g5)) / (4.0 * PI)
        });
        // Smooth layered-image remainder quadrature: since the singular 1/R direct kernel has
        // already been integrated analytically via `inv_r_4pi`, the remainder varies on the
        // dielectric-interface distance scale (~2*h_iface). Use 2-pt (or 3-pt near z=0) Gauss
        // along long axes and 1-pt midpoint along narrow transverse axes (`dv < 0.35 * du` or
        // vertical sidewalls), cutting redundant `tbl.eval()` calls by 15x with <1e-5 error!
        const G1_X: [f64; 1] = [0.0];
        const G1_W: [f64; 1] = [1.0];
        const G2_W: [f64; 2] = [0.5, 0.5];
        const G3_X: [f64; 3] = [-0.387_298_334_620_741_7, 0.0, 0.387_298_334_620_741_7];
        const G3_W: [f64; 3] = [
            0.277_777_777_777_777_8,
            0.444_444_444_444_444_4,
            0.277_777_777_777_777_8,
        ];
        let near_iface = a.z_eval.abs() < 3.0e-6 || b.z_eval.abs() < 3.0e-6;
        let axis_rule = |len: f64, other: f64, is_vert: bool| -> (&'static [f64], &'static [f64]) {
            if is_vert || len < 0.35 * other {
                (&G1_X, &G1_W)
            } else if near_iface && len > 4.0e-6 {
                (&G3_X, &G3_W)
            } else {
                (&G2, &G2_W)
            }
        };
        let (gux_a, guw_a) = axis_rule(a.du, a.dv, false);
        let (gvx_a, gvw_a) = axis_rule(a.dv, a.du, a.face == PanelFace::VerticalSidewall);
        let (gux_b, guw_b) = axis_rule(b.du, b.dv, false);
        let (gvx_b, gvw_b) = axis_rule(b.dv, b.du, b.face == PanelFace::VerticalSidewall);
        let mut rem_acc = Complex64::new(0.0, 0.0);
        for (&gua, &wua) in gux_a.iter().zip(guw_a.iter()) {
            for (&gva, &wva) in gvx_a.iter().zip(gvw_a.iter()) {
                let wa = wua * wva;
                let pa = [
                    a.center[0] + gua * a.du * a.u_hat[0] + gva * a.dv * a.v_hat[0],
                    a.center[1] + gua * a.du * a.u_hat[1] + gva * a.dv * a.v_hat[1],
                ];
                for (&gub, &wub) in gux_b.iter().zip(guw_b.iter()) {
                    for (&gvb, &wvb) in gvx_b.iter().zip(gvw_b.iter()) {
                        let pb = [
                            b.center[0] + gub * b.du * b.u_hat[0] + gvb * b.dv * b.v_hat[0],
                            b.center[1] + gub * b.du * b.u_hat[1] + gvb * b.dv * b.v_hat[1],
                        ];
                        let r_xy = (pa[0] - pb[0])
                            .hypot(pa[1] - pb[1])
                            .max(tbl_ab.log_rho_min.exp());
                        let r_3d = r_xy.hypot(dz_eval).max(1.0e-12);
                        let (_, _, gq) = tbl_ab.eval(r_xy);
                        rem_acc += (gq - c_sing / (4.0 * PI * r_3d)) * (wa * wub * wvb);
                    }
                }
            }
        }
        c_sing * inv_r_4pi + rem_acc
    } else if a.face == PanelFace::Horizontal && b.face == PanelFace::Horizontal {
        let da = PeecNode {
            pos: a.center,
            panel_center: a.center,
            u_hat: a.u_hat,
            v_hat: a.v_hat,
            du: a.du,
            dv: a.dv,
            area: (a.du * a.dv).max(1.0e-18),
            z_bot: a.center[2],
            z_top: a.center[2],
            is_thick_3d: false,
            exposed_sidewalls: [false; 4],
            layer_idx: None,
            shape_idx: None,
            bondwire_id: None,
            bondwire_pt_idx: None,
            wire_radius: a.wire_radius,
            net: String::new(),
        };
        let db = PeecNode {
            pos: b.center,
            panel_center: b.center,
            u_hat: b.u_hat,
            v_hat: b.v_hat,
            du: b.du,
            dv: b.dv,
            area: (b.du * b.dv).max(1.0e-18),
            z_bot: b.center[2],
            z_top: b.center[2],
            is_thick_3d: false,
            exposed_sidewalls: [false; 4],
            layer_idx: None,
            shape_idx: None,
            bondwire_id: None,
            bondwire_pt_idx: None,
            wire_radius: b.wire_radius,
            net: String::new(),
        };
        panel_mutual_potential(&da, &db, tbl_ab, h_scale)
    } else {
        let mut acc = Complex64::new(0.0, 0.0);
        for &gua in &G2 {
            for &gva in &G2 {
                let pa = [
                    a.center[0] + gua * a.du * a.u_hat[0] + gva * a.dv * a.v_hat[0],
                    a.center[1] + gua * a.du * a.u_hat[1] + gva * a.dv * a.v_hat[1],
                ];
                for &gub in &G2 {
                    for &gvb in &G2 {
                        let pb = [
                            b.center[0] + gub * b.du * b.u_hat[0] + gvb * b.dv * b.v_hat[0],
                            b.center[1] + gub * b.du * b.u_hat[1] + gvb * b.dv * b.v_hat[1],
                        ];
                        let r_xy = (pa[0] - pb[0])
                            .hypot(pa[1] - pb[1])
                            .max(tbl_ab.log_rho_min.exp());
                        let (_, _, gq) = tbl_ab.eval(r_xy);
                        acc += gq;
                    }
                }
            }
        }
        acc / 16.0
    }
}

/// Mutual potential coefficient $P_{ij}(\omega)$ between two 3D surface panels (strictly symmetric!).
pub(crate) fn surface_panel_mutual_potential<'a, F>(
    a: &SurfacePanel,
    b: &SurfacePanel,
    lookup_table: &F,
    h_scale: f64,
) -> Complex64
where
    F: Fn(f64, f64) -> &'a RadialGreenTable,
{
    surface_panel_mutual_potential_cached(a, b, None, lookup_table, h_scale)
}

/// Assembles the exact complex-symmetric nodal potential matrix $P_{\text{eff}}(\omega) \in \mathbb{C}^{N_n \times N_n}$.
///
/// When 3D thick-metal surface panels are present (`panels.len() > nodes.len()`), builds the full
/// 3D surface potential matrix $P_{\text{surf}}$ (bottom + top + exposed vertical sidewalls) and
/// applies exact equipotential Schur condensation $P_{\text{eff}} = (B^T P_{\text{surf}}^{-1} B)^{-1}$,
/// optionally returning [`PanelLiftState`] (`L_lift = P_surf^{-1} B P_eff`) for exact reciprocal adjoints.
pub(crate) fn assemble_condensed_p_matrix<'a, F>(
    nodes: &[PeecNode],
    panel_cache: Option<&PanelGeomCache>,
    lookup_table: F,
    h_scale: f64,
    need_lift_state: bool,
) -> Result<(Vec<Complex64>, Option<(PanelLiftState, FactoredComplexCpu)>)>
where
    F: Fn(f64, f64) -> &'a RadialGreenTable + Sync,
{
    let nn = nodes.len();
    if nn == 0 {
        return Ok((Vec::new(), None));
    }
    let owned_panels;
    let panels: &[SurfacePanel] = if let Some(cache) = panel_cache {
        &cache.panels
    } else {
        owned_panels = build_surface_panels(nodes);
        &owned_panels
    };
    let ns = panels.len();

    // Fast path: 1-to-1 thin sheet / wire model (zero Schur condensation overhead!).
    if ns == nn {
        let mut self_p_cache: BTreeMap<(u64, u64, u64, u64), Complex64> = BTreeMap::new();
        let mut p_mat = vec![Complex64::new(0.0, 0.0); nn * nn];
        for i in 0..nn {
            let ni = &nodes[i];
            let key = (
                ni.pos[2].to_bits(),
                ni.du.to_bits(),
                ni.dv.to_bits(),
                ni.wire_radius.to_bits(),
            );
            let pii = *self_p_cache.entry(key).or_insert_with(|| {
                let tbl_ii = lookup_table(ni.pos[2], ni.pos[2]);
                panel_self_potential(ni, tbl_ii, h_scale)
            });
            p_mat[i * nn + i] = pii;
            for k in (i + 1)..nn {
                let nk = &nodes[k];
                let tbl_ik = lookup_table(ni.pos[2], nk.pos[2]);
                let pik = panel_mutual_potential(ni, nk, tbl_ik, h_scale);
                p_mat[i * nn + k] = pik;
                p_mat[k * nn + i] = pik;
            }
        }
        return Ok((p_mat, None));
    }

    // Pre-index distinct panel z-levels into a tiny dense O(1) table matrix (eliminating O(ns^2)
    // BTreeMap searches in the inner far-field loop!).
    let mut z_uniq: Vec<u64> = panels.iter().map(|p| p.z_eval.to_bits()).collect();
    z_uniq.sort_unstable();
    z_uniq.dedup();
    let nz_u = z_uniq.len();
    let p_z_idx: Vec<usize> = panels
        .iter()
        .map(|p| z_uniq.binary_search(&p.z_eval.to_bits()).unwrap_or(0))
        .collect();
    let mut tbl_grid: Vec<&RadialGreenTable> = Vec::with_capacity(nz_u * nz_u);
    for &za in &z_uniq {
        let za_m = f64::from_bits(za);
        for &zb in &z_uniq {
            tbl_grid.push(lookup_table(za_m, f64::from_bits(zb)));
        }
    }

    // 3D thick-metal path: assemble full symmetric P_surf (ns x ns) in deterministic parallel rows,
    // reusing cached 1/(4*pi*R) when available!
    let mut self_cache: BTreeMap<(u8, u64, u64, u64, u64), Complex64> = BTreeMap::new();
    let mut diag_vals = Vec::with_capacity(ns);
    for i in 0..ns {
        let pi = &panels[i];
        let zi = p_z_idx[i];
        let face_tag = if pi.face == PanelFace::Horizontal {
            0u8
        } else {
            1u8
        };
        let key = (
            face_tag,
            pi.z_eval.to_bits(),
            pi.du.to_bits(),
            pi.dv.to_bits(),
            pi.wire_radius.to_bits(),
        );
        let pii = *self_cache.entry(key).or_insert_with(|| {
            let tbl_ii = tbl_grid[zi * nz_u + zi];
            surface_panel_self_potential(pi, tbl_ii, h_scale)
        });
        diag_vals.push(c64::new(pii.re, pii.im));
    }

    let upper_rows: Vec<Vec<c64>> = (0..ns)
        .into_par_iter()
        .map(|i| {
            let pi = &panels[i];
            let zi = p_z_idx[i];
            let mut row = Vec::with_capacity(ns - 1 - i);
            if let Some(cache) = panel_cache {
                let near_row = &cache.near_inv_r_4pi[i];
                let mut near_cursor = 0usize;
                for k in (i + 1)..ns {
                    let pk = &panels[k];
                    let pik = if near_cursor < near_row.len() && near_row[near_cursor].0 == k {
                        let inv_r_4pi = near_row[near_cursor].1;
                        near_cursor += 1;
                        let zk = p_z_idx[k];
                        let tbl_ab = tbl_grid[zi * nz_u + zk];
                        let tbl_aa = tbl_grid[zi * nz_u + zi];
                        let tbl_bb = tbl_grid[zk * nz_u + zk];
                        surface_panel_mutual_potential_cached(
                            pi,
                            pk,
                            Some(inv_r_4pi),
                            &|za, zb| {
                                if za.to_bits() == pi.z_eval.to_bits()
                                    && zb.to_bits() == pk.z_eval.to_bits()
                                {
                                    tbl_ab
                                } else if za.to_bits() == pi.z_eval.to_bits()
                                    && zb.to_bits() == pi.z_eval.to_bits()
                                {
                                    tbl_aa
                                } else {
                                    tbl_bb
                                }
                            },
                            h_scale,
                        )
                    } else {
                        let tbl_ik = tbl_grid[zi * nz_u + p_z_idx[k]];
                        let rho_c =
                            (pi.center[0] - pk.center[0]).hypot(pi.center[1] - pk.center[1]);
                        let (_, _, gq) = tbl_ik.eval(rho_c.max(tbl_ik.log_rho_min.exp()));
                        gq
                    };
                    row.push(c64::new(pik.re, pik.im));
                }
            } else {
                for k in (i + 1)..ns {
                    let pk = &panels[k];
                    let pik = surface_panel_mutual_potential(pi, pk, &lookup_table, h_scale);
                    row.push(c64::new(pik.re, pik.im));
                }
            }
            row
        })
        .collect();

    let mut p_surf = Mat::<c64>::zeros(ns, ns);
    for (i, row) in upper_rows.into_iter().enumerate() {
        p_surf.write(i, i, diag_vals[i]);
        for (off, cval) in row.into_iter().enumerate() {
            let k = i + 1 + off;
            p_surf.write(i, k, cval);
            p_surf.write(k, i, cval);
        }
    }

    // Build sparse incidence matrix B (ns x nn): B[f, panels[f].node_idx] = 1.0
    let mut b_mat = Mat::<c64>::zeros(ns, nn);
    for (f, p) in panels.iter().enumerate() {
        b_mat.write(f, p.node_idx, c64::new(1.0, 0.0));
    }

    // Solve P_surf * X = B  =>  X = P_surf^{-1} B (ns x nn)
    #[cfg(test)]
    crate::dense_linalg::TEST_LU_COUNT.update(|n| n + 1);
    let lu_surf = p_surf.partial_piv_lu();
    let x_mat = lu_surf.solve(&b_mat);

    // Form condensed symmetric capacitance matrix C_node = B^T X (nn x nn)
    let mut c_node = Mat::<c64>::zeros(nn, nn);
    for (f, p) in panels.iter().enumerate() {
        let row_n = p.node_idx;
        for col_n in 0..nn {
            let cur = c_node.read(row_n, col_n);
            let add = x_mat.read(f, col_n);
            c_node.write(row_n, col_n, c64::new(cur.re + add.re, cur.im + add.im));
        }
    }
    // Symmetrize C_node to machine precision
    for i in 0..nn {
        for k in (i + 1)..nn {
            let a = c_node.read(i, k);
            let b = c_node.read(k, i);
            let sym = c64::new(0.5 * (a.re + b.re), 0.5 * (a.im + b.im));
            c_node.write(i, k, sym);
            c_node.write(k, i, sym);
        }
    }

    // Invert P_eff = C_node^{-1} (nn x nn)
    let mut eye = Mat::<c64>::zeros(nn, nn);
    for i in 0..nn {
        eye.write(i, i, c64::new(1.0, 0.0));
    }
    #[cfg(test)]
    crate::dense_linalg::TEST_LU_COUNT.update(|n| n + 1);
    let p_eff_mat = c_node.partial_piv_lu().solve(&eye);
    let mut p_eff = vec![Complex64::new(0.0, 0.0); nn * nn];
    for i in 0..nn {
        let diag = p_eff_mat.read(i, i);
        if !diag.re.is_finite() || !diag.im.is_finite() {
            return Err(SolverError::Coded {
                code: "EMS_PEEC_SINGULAR_CAP",
                message: "singular 3D surface capacitance matrix during Schur condensation".into(),
            });
        }
        p_eff[i * nn + i] = Complex64::new(diag.re, diag.im);
        for k in (i + 1)..nn {
            let a = p_eff_mat.read(i, k);
            let b = p_eff_mat.read(k, i);
            let sym = Complex64::new(0.5 * (a.re + b.re), 0.5 * (a.im + b.im));
            p_eff[i * nn + k] = sym;
            p_eff[k * nn + i] = sym;
        }
    }

    let lift_state = if need_lift_state {
        // L_lift = X * P_eff (ns x nn)
        let mut p_eff_faer = Mat::<c64>::zeros(nn, nn);
        for i in 0..nn {
            for k in 0..nn {
                let v = p_eff[i * nn + k];
                p_eff_faer.write(i, k, c64::new(v.re, v.im));
            }
        }
        let lift_faer = &x_mat * &p_eff_faer;
        let mut lift_mat = vec![Complex64::new(0.0, 0.0); ns * nn];
        for f in 0..ns {
            for col in 0..nn {
                let v = lift_faer.read(f, col);
                lift_mat[f * nn + col] = Complex64::new(v.re, v.im);
            }
        }
        Some((
            PanelLiftState {
                panels: panels.to_vec(),
                lift_mat,
                n_panels: ns,
                n_nodes: nn,
            },
            FactoredComplexCpu::from_lu(ns, lu_surf),
        ))
    } else {
        None
    };

    Ok((p_eff, lift_state))
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[inline]
fn midpoint(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        0.5 * (a[0] + b[0]),
        0.5 * (a[1] + b[1]),
        0.5 * (a[2] + b[2]),
    ]
}

#[inline]
fn add_scaled3(a: [f64; 3], d: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] + s * d[0], a[1] + s * d[1], a[2] + s * d[2]]
}

#[inline]
fn unit_vec_and_len(a: [f64; 3], b: [f64; 3]) -> ([f64; 3], f64) {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dz = b[2] - a[2];
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    if len <= 1.0e-18 {
        ([1.0, 0.0, 0.0], 0.0)
    } else {
        ([dx / len, dy / len, dz / len], len)
    }
}

#[inline]
fn orthogonal_unit(d: [f64; 3]) -> [f64; 3] {
    if d[2].abs() < 0.9 {
        let len = d[0].hypot(d[1]).max(1.0e-12);
        [-d[1] / len, d[0] / len, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    }
}

#[cfg(test)]
mod continuity;

#[cfg(test)]
mod tests {
    use super::*;
    use rustems_geom::{Polygon2Nm, Port, PortKind, PortTerminal, ResourceLimits, SceneSource};
    use rustems_network::verify_physical_invariants;
    use rustems_stack::{analytical, presets};

    #[test]
    fn rect_inv_r_integral_matches_numerical_quadrature() {
        let z = 0.05;
        let analytic = rect_inv_r_integral(-0.3, 0.7, -0.2, 0.4, z);
        // 40x40 midpoint rule verification
        let nx = 80;
        let ny = 80;
        let dx = 1.0 / (nx as f64);
        let dy = 0.6 / (ny as f64);
        let mut num = 0.0;
        for ix in 0..nx {
            let x = -0.3 + ((ix as f64) + 0.5) * dx;
            for iy in 0..ny {
                let y = -0.2 + ((iy as f64) + 0.5) * dy;
                num += dx * dy / (x * x + y * y + z * z).sqrt();
            }
        }
        let rel = (analytic - num).abs() / num;
        assert!(rel < 2.0e-4, "analytic={analytic}, num={num}, rel={rel}");
    }

    #[test]
    fn cylindrical_internal_impedance_hits_dc_and_hf_limits() {
        let l = 500.0e-6;
        let r = 12.5e-6;
        let sigma = 4.1e7;
        let r_dc = l / (sigma * PI * r * r);
        let l_int_dc = MU0 * l / (8.0 * PI);

        let z_low = cylindrical_internal_impedance(l, r, sigma, 1.0e5);
        assert!((z_low.re - r_dc).abs() / r_dc < 1.0e-5);
        let l_ext = z_low.im / (TWO_PI * 1.0e5);
        assert!((l_ext - l_int_dc).abs() / l_int_dc < 1.0e-4);

        let f_hi = 100.0e9;
        let delta = (2.0 / (TWO_PI * f_hi * MU0 * sigma)).sqrt();
        let r_hf = l / (TWO_PI * r * sigma * delta);
        let z_hi = cylindrical_internal_impedance(l, r, sigma, f_hi);
        assert!((z_hi.re - r_hf).abs() / r_hf < 0.05);
    }

    #[test]
    fn peec_mim_cap_matches_palmer_analytical_within_5_percent() {
        let mut stack = presets::ihp_sg13g2_stackup();
        // Insert exact 40 nm Si3N4 MIM dielectric (eps_r = 7.0) between Metal5 top (5580 nm) and MIM bottom (5620 nm)
        let m5_top = 5_580_i64;
        let mim_bot = 5_620_i64;
        stack.dielectrics = vec![
            rustems_stack::DielectricLayer {
                name: "SiSubstrate".into(),
                z_bottom_nm: -200_000,
                z_top_nm: 0,
                model: rustems_stack::DielectricModel::Constant {
                    eps_r: 11.9,
                    tan_delta: 0.0,
                    sigma_s_per_m: 2.0,
                },
            },
            rustems_stack::DielectricLayer {
                name: "IMD_Low".into(),
                z_bottom_nm: 0,
                z_top_nm: m5_top,
                model: rustems_stack::DielectricModel::Constant {
                    eps_r: 4.1,
                    tan_delta: 0.0005,
                    sigma_s_per_m: 0.0,
                },
            },
            rustems_stack::DielectricLayer {
                name: "MIM_Si3N4".into(),
                z_bottom_nm: m5_top,
                z_top_nm: mim_bot,
                model: rustems_stack::DielectricModel::Constant {
                    eps_r: 7.0,
                    tan_delta: 0.001,
                    sigma_s_per_m: 0.0,
                },
            },
            rustems_stack::DielectricLayer {
                name: "IMD_High".into(),
                z_bottom_nm: mim_bot,
                z_top_nm: 16_130,
                model: rustems_stack::DielectricModel::Constant {
                    eps_r: 4.1,
                    tan_delta: 0.0005,
                    sigma_s_per_m: 0.0,
                },
            },
            rustems_stack::DielectricLayer {
                name: "Air".into(),
                z_bottom_nm: 16_130,
                z_top_nm: 500_000,
                model: rustems_stack::DielectricModel::Constant {
                    eps_r: 1.0,
                    tan_delta: 0.0,
                    sigma_s_per_m: 0.0,
                },
            },
        ];
        for c in &mut stack.conductors {
            if c.name == "MIM" {
                c.z_bottom_nm = mim_bot;
            }
        }
        let scene = Scene {
            schema: rustems_geom::SCENE_SCHEMA.into(),
            name: "test_mim_20x20".into(),
            source: SceneSource::Synthetic,
            stackup: stack,
            conductors: vec![
                ConductorShape {
                    id: 1,
                    net: "BOT".into(),
                    layer: "Metal5".into(),
                    polygon: Polygon2Nm::rect(-10_000, -10_000, 10_000, 10_000),
                    role_override: None,
                    param_tag: None,
                },
                ConductorShape {
                    id: 2,
                    net: "TOP".into(),
                    layer: "MIM".into(),
                    polygon: Polygon2Nm::rect(-10_000, -10_000, 10_000, 10_000),
                    role_override: None,
                    param_tag: None,
                },
            ],
            vias: Vec::new(),
            bondwires: Vec::new(),
            ports: vec![Port {
                index: 1,
                name: "P1".into(),
                kind: PortKind::DeltaGap,
                z0_ohm: 50.0,
                positive: PortTerminal {
                    layer: "MIM".into(),
                    center_nm: Point2Nm::new(0, 0),
                    width_nm: 20_000,
                    direction_deg: 0.0,
                    net: Some("TOP".into()),
                },
                negative: Some(PortTerminal {
                    layer: "Metal5".into(),
                    center_nm: Point2Nm::new(0, 0),
                    width_nm: 20_000,
                    direction_deg: 0.0,
                    net: Some("BOT".into()),
                }),
            }],
        };

        let mut cfg = SolveConfig::default();
        cfg.sweep.f_start_hz = 1.0e9;
        cfg.sweep.f_stop_hz = 5.0e9;
        cfg.sweep.num_points = 3;
        let out = solve_peec(&scene, &cfg, DeviceChoice::Cpu).expect("peec mim solve");
        let inv = verify_physical_invariants(&out.network).expect("invariants");
        assert!(inv.reciprocal && inv.passive, "inv={inv:?}");

        let s11 = out.network.s_matrices[0].get(0, 0);
        let z11 = Complex64::new(50.0, 0.0) * (Complex64::new(1.0, 0.0) + s11)
            / (Complex64::new(1.0, 0.0) - s11);
        let c_peec = -1.0 / (TWO_PI * 1.0e9 * z11.im);
        let c_ref = analytical::parallel_plate_cap_f(20.0e-6, 20.0e-6, 40.0e-9, 7.0);
        let rel = (c_peec - c_ref).abs() / c_ref;
        assert!(
            rel < 0.02,
            "MIM cap mismatch: c_peec={:.2} fF, c_ref={:.2} fF, rel={rel:.4}",
            c_peec * 1e15,
            c_ref * 1e15
        );
    }

    #[test]
    fn peec_octagonal_loop_matches_grover_and_is_passive_reciprocal() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/analytical/loop_1turn_octagonal.scene.json");
        let scene = Scene::load_json(&path, &ResourceLimits::default()).expect("load loop");
        let mut cfg = SolveConfig::default();
        cfg.sweep.f_start_hz = 1.0e9;
        cfg.sweep.f_stop_hz = 10.0e9;
        cfg.sweep.num_points = 5;
        let out = solve_peec(&scene, &cfg, DeviceChoice::Cpu).expect("peec loop solve");
        let inv = verify_physical_invariants(&out.network).expect("invariants");
        assert!(inv.reciprocal, "reciprocity failed: {:?}", inv);
        assert!(inv.passive, "passivity failed: {:?}", inv);

        let metrics = out.network.extract_passive_metrics().expect("metrics");
        // Compare against exact 3D open-octagon Neumann integral oracle:
        // Closed equal-perimeter Grover loop (R_eq = 48.725 um, perimeter = 306.15 um) is 0.2000 nH;
        // removing the 12 um open port gap (active metal = 294.15 um) plus the 200 um PEC backside
        // image yields an exact 3D uniform-J Neumann inductance of 0.1818 nH.
        let l_1ghz = metrics.points[0].l_nh;
        let r_eq_oct = (16.0 * 50.0e-6 * (22.5_f64.to_radians()).sin()) / TWO_PI;
        let l_grover_closed =
            analytical::circular_loop_inductance_h(r_eq_oct, 6.0e-6, 3.0e-6) * 1.0e9;
        let l_open_oracle = 0.1818_f64;
        assert!(l_open_oracle < l_grover_closed);
        let rel = (l_1ghz - l_open_oracle).abs() / l_open_oracle;
        assert!(
            rel < 0.015,
            "1-turn open octagonal loop L={l_1ghz:.4} nH vs 3D Neumann oracle={l_open_oracle:.4} nH (rel={rel:.4})"
        );
        // Active metal length 294.15 um of 6 x 3 um TopMetal2 (sigma=3.0303e7 S/m):
        // R_dc = 0.5393 Ohm, with 1 GHz skin/corner crowding ~0.547 Ohm.
        let r_dc_bar = (306.15e-6 - 12.0e-6) / (3.030_303e7 * 6.0e-6 * 3.0e-6);
        let r_rel = (metrics.points[0].r_eff_ohm - r_dc_bar).abs() / r_dc_bar;
        assert!(
            r_rel < 0.05,
            "1-turn loop R={:.4} Ohm vs DC={r_dc_bar:.4} Ohm (rel={r_rel:.4})",
            metrics.points[0].r_eff_ohm
        );
    }

    #[test]
    fn peec_straight_bar_matches_exact_dc_resistance_within_0_5_percent() {
        let stack = presets::ihp_sg13g2_stackup();
        // Straight TopMetal2 bar: L = 200 um, W = 10 um, t = 3 um, R_sq = 0.011 Ohm/sq -> R_dc = 0.2200 Ohm
        let scene = Scene {
            schema: rustems_geom::SCENE_SCHEMA.into(),
            name: "straight_bar_dc".into(),
            source: SceneSource::Synthetic,
            stackup: stack,
            conductors: vec![ConductorShape {
                id: 1,
                net: "BAR".into(),
                layer: "TopMetal2".into(),
                polygon: Polygon2Nm::rect(0, -5_000, 200_000, 5_000),
                role_override: None,
                param_tag: None,
            }],
            vias: Vec::new(),
            bondwires: Vec::new(),
            ports: vec![
                Port {
                    index: 1,
                    name: "P1".into(),
                    kind: PortKind::Edge,
                    z0_ohm: 50.0,
                    positive: PortTerminal {
                        layer: "TopMetal2".into(),
                        center_nm: Point2Nm::new(0, 0),
                        width_nm: 10_000,
                        direction_deg: 180.0,
                        net: Some("BAR".into()),
                    },
                    negative: None,
                },
                Port {
                    index: 2,
                    name: "P2".into(),
                    kind: PortKind::Edge,
                    z0_ohm: 50.0,
                    positive: PortTerminal {
                        layer: "TopMetal2".into(),
                        center_nm: Point2Nm::new(200_000, 0),
                        width_nm: 10_000,
                        direction_deg: 0.0,
                        net: Some("BAR".into()),
                    },
                    negative: None,
                },
            ],
        };
        let mut cfg = SolveConfig::default();
        cfg.sweep.f_start_hz = 1.0e6;
        cfg.sweep.f_stop_hz = 1.0e6;
        cfg.sweep.num_points = 1;
        let out = solve_peec(&scene, &cfg, DeviceChoice::Cpu).expect("bar dc solve");
        let metrics = out.network.extract_passive_metrics().expect("metrics");
        let r_exact = 200.0e-6 / (3.030_303e7 * 10.0e-6 * 3.0e-6);
        let rel = (metrics.points[0].r_eff_ohm - r_exact).abs() / r_exact;
        assert!(
            rel < 0.005,
            "straight bar DC R={:.5} Ohm vs exact {r_exact:.5} Ohm (rel={rel:.5})",
            metrics.points[0].r_eff_ohm
        );
    }

    #[test]
    fn peec_two_parallel_thick_bars_sidewall_cap_matches_3d_palace_within_1_5_pct() {
        // Phase V2-1 Sidewall Capacitance Control Gate:
        // Two parallel 100 x 8 x 3 um TopMetal2 bars separated by s = 6 um in IHP SiO2 (eps_r=4.1,
        // h_ox=16.13 um) over PEC ground at z=0, Air above z=16.13 um.
        // Verified black-box 3D-extruded Palace Order-2 Electrostatic SuperLU oracle:
        //   C11 = 12.2389 fF, Cm12 = 4.3108 fF, C1g = 7.9281 fF.
        let mut stack = presets::ihp_sg13g2_stackup();
        stack.dielectrics = vec![
            rustems_stack::DielectricLayer {
                name: "IMD_SiO2".into(),
                z_bottom_nm: 0,
                z_top_nm: 16_130,
                model: rustems_stack::DielectricModel::Constant {
                    eps_r: 4.1,
                    tan_delta: 0.0,
                    sigma_s_per_m: 0.0,
                },
            },
            rustems_stack::DielectricLayer {
                name: "Air".into(),
                z_bottom_nm: 16_130,
                z_top_nm: 500_000,
                model: rustems_stack::DielectricModel::Constant {
                    eps_r: 1.0,
                    tan_delta: 0.0,
                    sigma_s_per_m: 0.0,
                },
            },
        ];
        stack.bottom_boundary = BoundaryKind::PerfectElectricConductor;

        let scene = Scene {
            schema: rustems_geom::SCENE_SCHEMA.into(),
            name: "two_thick_bars_sidewall_oracle".into(),
            source: SceneSource::Synthetic,
            stackup: stack,
            conductors: vec![
                ConductorShape {
                    id: 1,
                    net: "BAR1".into(),
                    layer: "TopMetal2".into(),
                    polygon: Polygon2Nm::rect(0, -11_000, 100_000, -3_000),
                    role_override: None,
                    param_tag: None,
                },
                ConductorShape {
                    id: 2,
                    net: "BAR2".into(),
                    layer: "TopMetal2".into(),
                    polygon: Polygon2Nm::rect(0, 3_000, 100_000, 11_000),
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
                        layer: "TopMetal2".into(),
                        center_nm: Point2Nm::new(50_000, -7_000),
                        width_nm: 8_000,
                        direction_deg: 0.0,
                        net: Some("BAR1".into()),
                    },
                    negative: None,
                },
                Port {
                    index: 2,
                    name: "P2".into(),
                    kind: PortKind::Edge,
                    z0_ohm: 50.0,
                    positive: PortTerminal {
                        layer: "TopMetal2".into(),
                        center_nm: Point2Nm::new(50_000, 7_000),
                        width_nm: 8_000,
                        direction_deg: 0.0,
                        net: Some("BAR2".into()),
                    },
                    negative: None,
                },
            ],
        };

        let mut cfg = SolveConfig::default();
        cfg.sweep.f_start_hz = 1.0e8;
        cfg.sweep.f_stop_hz = 1.0e8;
        cfg.sweep.num_points = 1;
        let out = solve_peec(&scene, &cfg, DeviceChoice::Cpu).expect("two-bar sidewall solve");
        let y = rustems_network::s_to_y(&out.network.s_matrices[0], &[50.0, 50.0]).expect("s_to_y");
        let omega = TWO_PI * 1.0e8;
        let c11_ff = (y.get(0, 0).im / omega) * 1.0e15;
        let cm12_ff = (-y.get(0, 1).im / omega) * 1.0e15;
        let c1g_ff = c11_ff - cm12_ff;
        let rel_c11 = (c11_ff - 12.2389).abs() / 12.2389;
        let rel_cm12 = (cm12_ff - 4.3108).abs() / 4.3108;
        let rel_c1g = (c1g_ff - 7.9281).abs() / 7.9281;
        assert!(
            rel_c11 <= 0.015 && rel_cm12 <= 0.015 && rel_c1g <= 0.015,
            "3D sidewall cap mismatch vs Palace O2: C11={c11_ff:.4} fF ({:.2}%), Cm12={cm12_ff:.4} fF ({:.2}%), C1g={c1g_ff:.4} fF ({:.2}%)",
            (c11_ff - 12.2389) / 12.2389 * 100.0,
            (cm12_ff - 4.3108) / 4.3108 * 100.0,
            (c1g_ff - 7.9281) / 7.9281 * 100.0,
        );
    }

    #[test]
    fn ribbon_decomposer_splits_mitered_l_and_skips_rects() {
        // 4-vertex rectangle must stay untouched.
        assert!(try_decompose_ribbon_rects(&Polygon2Nm::rect(0, 0, 50_000, 6_000)).is_none());

        // 6-vertex 90-degree mitered L-bend (width 6 um, two 40 um legs).
        let l_bend = Polygon2Nm {
            outer: vec![
                Point2Nm::new(0, 0),
                Point2Nm::new(40_000, 0),
                Point2Nm::new(40_000, 40_000),
                Point2Nm::new(34_000, 40_000),
                Point2Nm::new(34_000, 6_000),
                Point2Nm::new(0, 6_000),
            ],
            holes: Vec::new(),
        };
        let rects = try_decompose_ribbon_rects(&l_bend).expect("L-bend ribbon decomposes");
        assert_eq!(rects.len(), 2);
        // Reversed winding yields the exact same canonical decomposition.
        let mut rev = l_bend.clone();
        rev.outer.reverse();
        assert_eq!(try_decompose_ribbon_rects(&rev).unwrap(), rects);

        // Polygon with a hole must not be treated as a ribbon.
        let mut with_hole = l_bend;
        with_hole
            .holes
            .push(Polygon2Nm::rect(2_000, 2_000, 4_000, 4_000).outer);
        assert!(try_decompose_ribbon_rects(&with_hole).is_none());
    }
}
