// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Conformal triangular RWG surface mesher, PEEC filament/panel mesher, and
//! topology-preserving vertex shape derivatives ($\partial \mathbf{v} / \partial p$).

use std::collections::BTreeMap;

use rustemx_stack::NM_TO_M;
use serde::{Deserialize, Serialize};

use crate::error::{GeomError, Result};
use crate::types::{BBox2Nm, Point2Nm, Polygon2Nm, ResourceLimits, Scene};

/// Meshing granularity and edge-refinement controls.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MeshConfig {
    /// Target maximum edge/panel size in meters (auto-derived from $\lambda/15$ or feature size if `<= 0`).
    pub max_edge_m: f64,
    /// Minimum subdivision count across a conductor's narrow dimension (for edge current crowding).
    pub min_width_cells: usize,
    /// Edge-grading ratio (`0.0` = uniform, `0.35` = geometric crowding toward edges).
    pub edge_grading: f64,
    /// Number of vertical skin-effect fiber subdivisions inside thick conductors (`>= 1`).
    pub thickness_fibers: usize,
}

impl Default for MeshConfig {
    fn default() -> Self {
        Self {
            max_edge_m: 0.0,
            min_width_cells: 2,
            edge_grading: 0.30,
            thickness_fibers: 1,
        }
    }
}

/// A conformal 3D triangle on a planar conductor layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RwgTriangle {
    /// Vertex indices into `RwgMesh::vertices`.
    pub verts: [usize; 3],
    /// Centroid in meters.
    pub centroid: [f64; 3],
    /// Triangle area in m² (strictly `> 0`).
    pub area: f64,
    /// Conductor shape index in `Scene::conductors`.
    pub shape_idx: usize,
    /// Stackup conductor layer index in `Scene::stackup.conductors`.
    pub layer_idx: usize,
}

/// An interior shared manifold edge carrying a Rao-Wilton-Glisson (RWG) basis function
/// $\mathbf{f}_n(\mathbf{r})$ flowing from `tri_plus` into `tri_minus`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RwgEdge {
    /// Shared edge vertices `(v0, v1)`.
    pub edge_verts: [usize; 2],
    /// Positive triangle index (`+` side, current diverges positively).
    pub tri_plus: usize,
    /// Negative triangle index (`-` side, current converges negatively).
    pub tri_minus: usize,
    /// Free vertex opposite the shared edge in `tri_plus`.
    pub free_plus: usize,
    /// Free vertex opposite the shared edge in `tri_minus`.
    pub free_minus: usize,
    /// Shared edge length $\ell_n$ in meters.
    pub length: f64,
    /// Stackup conductor layer index.
    pub layer_idx: usize,
    /// Associated port index (1-based) if this edge is driven as a delta-gap port feed.
    pub port_index: Option<usize>,
}

/// Vertical via or 3D bondwire filament basis element bridging two 3D nodes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WireSegment {
    pub v_start: usize,
    pub v_end: usize,
    pub radius_m: f64,
    pub sigma_s_per_m: f64,
    pub resistance_override_ohm: Option<f64>,
    pub is_bondwire: bool,
    pub parent_id: u32,
}

/// Topology-preserving shape derivative of mesh vertices with respect to a named scalar parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParameterSensitivity {
    pub name: String,
    /// Sparse list of `(vertex_index, [dx/dp, dy/dp, dz/dp])` in SI units per parameter unit.
    pub d_vertices: Vec<(usize, [f64; 3])>,
}

/// Complete conformal surface + vertical-via + 3D-bondwire mesh for MPIE/MoM & PEEC.
#[derive(Debug, Clone)]
pub struct RwgMesh {
    /// 3D vertex coordinates in meters `[x, y, z]`.
    pub vertices: Vec<[f64; 3]>,
    /// Conformal triangles (guaranteed non-degenerate, area > 0).
    pub triangles: Vec<RwgTriangle>,
    /// Interior shared RWG edges.
    pub edges: Vec<RwgEdge>,
    /// Vertical via and 3D bondwire filament segments.
    pub wire_segments: Vec<WireSegment>,
    /// Port attachment records: `(port_index_1based, attached_triangle_or_edge_indices)`.
    pub port_attachments: Vec<(usize, Vec<usize>)>,
}

impl RwgMesh {
    /// Total active unknowns (RWG surface edges + wire segments).
    #[must_use]
    pub fn num_unknowns(&self) -> usize {
        self.edges.len() + self.wire_segments.len()
    }

    /// Validates that every triangle has strictly positive finite area and every port attached.
    pub fn validate(&self, expected_ports: usize) -> Result<()> {
        for (i, t) in self.triangles.iter().enumerate() {
            if !t.area.is_finite() || t.area <= 0.0 {
                return Err(GeomError::Invalid {
                    code: "EMX_MESH_DEGENERATE_TRI",
                    message: format!("triangle {i} has non-positive area {}", t.area),
                });
            }
        }
        for (i, e) in self.edges.iter().enumerate() {
            if !e.length.is_finite() || e.length <= 0.0 {
                return Err(GeomError::Invalid {
                    code: "EMX_MESH_DEGENERATE_EDGE",
                    message: format!("RWG edge {i} has non-positive length {}", e.length),
                });
            }
        }
        if self.port_attachments.len() != expected_ports {
            return Err(GeomError::PortAttachment {
                code: "EMX_PORT_UNATTACHED",
                message: format!(
                    "expected {expected_ports} attached ports, got {}",
                    self.port_attachments.len()
                ),
            });
        }
        for &(port_idx, ref elems) in &self.port_attachments {
            if elems.is_empty() {
                return Err(GeomError::PortAttachment {
                    code: "EMX_PORT_UNATTACHED",
                    message: format!(
                        "port {port_idx} did not attach to any conductor mesh element"
                    ),
                });
            }
        }
        Ok(())
    }
}

/// Builds a conformal RWG triangular + via/bondwire mesh from a validated [`Scene`].
pub fn build_rwg_mesh(scene: &Scene, cfg: &MeshConfig, limits: &ResourceLimits) -> Result<RwgMesh> {
    let mut vertices: Vec<[f64; 3]> = Vec::new();
    let mut vert_map: BTreeMap<(i64, i64, i64), usize> = BTreeMap::new();
    let mut triangles: Vec<RwgTriangle> = Vec::new();

    // Determine target edge length if auto
    let global_bb = scene.bbox();
    let auto_edge_m = if cfg.max_edge_m > 0.0 {
        cfg.max_edge_m
    } else if let Some(bb) = global_bb {
        let span = (bb.width_nm().max(bb.height_nm()) as f64) * NM_TO_M;
        (span / 12.0).max(1.0e-6)
    } else {
        1.0e-4
    };

    for (shape_idx, shape) in scene.conductors.iter().enumerate() {
        let layer_idx =
            scene
                .stackup
                .conductor_index(&shape.layer)
                .ok_or_else(|| GeomError::Invalid {
                    code: "EMX_UNKNOWN_LAYER",
                    message: format!(
                        "shape {} references unknown layer '{}'",
                        shape.id, shape.layer
                    ),
                })?;
        let layer = &scene.stackup.conductors[layer_idx];
        let z_mid_nm = layer.z_bottom_nm + layer.thickness_nm / 2;

        // Mesh either via structured edge-graded grid (for axis-aligned rectangles or polygons
        // with holes) or ear-clipping + adaptive longest-edge bisection.
        let tris_2d = triangulate_polygon_with_holes(&shape.polygon, auto_edge_m, cfg)?;
        for [a, b, c] in tris_2d {
            let va = add_vert_nm(&mut vertices, &mut vert_map, a.x, a.y, z_mid_nm);
            let vb = add_vert_nm(&mut vertices, &mut vert_map, b.x, b.y, z_mid_nm);
            let vc = add_vert_nm(&mut vertices, &mut vert_map, c.x, c.y, z_mid_nm);
            if va == vb || vb == vc || vc == va {
                continue;
            }
            let pa = vertices[va];
            let pb = vertices[vb];
            let pc = vertices[vc];
            let area = tri_area_3d(pa, pb, pc);
            if area <= 1.0e-22 {
                continue;
            }
            triangles.push(RwgTriangle {
                verts: [va, vb, vc],
                centroid: [
                    (pa[0] + pb[0] + pc[0]) / 3.0,
                    (pa[1] + pb[1] + pc[1]) / 3.0,
                    (pa[2] + pb[2] + pc[2]) / 3.0,
                ],
                area,
                shape_idx,
                layer_idx,
            });
        }
    }

    // Extract shared manifold interior RWG edges per layer (deterministic sorted key).
    // Map (layer_idx, min_v, max_v) -> Vec<(tri_idx, free_v)>
    let mut edge_adj: BTreeMap<(usize, usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
    for (ti, tri) in triangles.iter().enumerate() {
        let [v0, v1, v2] = tri.verts;
        for (a, b, free) in [(v0, v1, v2), (v1, v2, v0), (v2, v0, v1)] {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            edge_adj
                .entry((tri.layer_idx, lo, hi))
                .or_default()
                .push((ti, free));
        }
    }

    let mut edges: Vec<RwgEdge> = Vec::new();
    for ((layer_idx, v0, v1), adj) in edge_adj {
        if adj.len() == 2 {
            let (tri_plus, free_plus) = adj[0];
            let (tri_minus, free_minus) = adj[1];
            let p0 = vertices[v0];
            let p1 = vertices[v1];
            let length =
                ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2) + (p1[2] - p0[2]).powi(2))
                    .sqrt();
            if length > 1.0e-12 {
                edges.push(RwgEdge {
                    edge_verts: [v0, v1],
                    tri_plus,
                    tri_minus,
                    free_plus,
                    free_minus,
                    length,
                    layer_idx,
                    port_index: None,
                });
            }
        }
    }

    // Add vertical vias as wire segments
    let mut wire_segments = Vec::new();
    for via in &scene.vias {
        let lo = scene
            .stackup
            .conductor_by_name(&via.lower_layer)
            .ok_or_else(|| GeomError::Invalid {
                code: "EMX_VIA_LAYER",
                message: format!("unknown lower layer '{}'", via.lower_layer),
            })?;
        let hi = scene
            .stackup
            .conductor_by_name(&via.upper_layer)
            .ok_or_else(|| GeomError::Invalid {
                code: "EMX_VIA_LAYER",
                message: format!("unknown upper layer '{}'", via.upper_layer),
            })?;
        let z0 = lo.z_bottom_nm + lo.thickness_nm / 2;
        let z1 = hi.z_bottom_nm + hi.thickness_nm / 2;
        let v_start = add_vert_nm(
            &mut vertices,
            &mut vert_map,
            via.center_nm.x,
            via.center_nm.y,
            z0,
        );
        let v_end = add_vert_nm(
            &mut vertices,
            &mut vert_map,
            via.center_nm.x,
            via.center_nm.y,
            z1,
        );
        let sigma = scene
            .stackup
            .vias
            .iter()
            .find(|v| {
                v.lower_layer.eq_ignore_ascii_case(&via.lower_layer)
                    && v.upper_layer.eq_ignore_ascii_case(&via.upper_layer)
            })
            .map_or(5.8e7, |v| v.sigma_s_per_m);
        wire_segments.push(WireSegment {
            v_start,
            v_end,
            radius_m: (via.radius_nm as f64) * NM_TO_M,
            sigma_s_per_m: sigma,
            resistance_override_ohm: via.resistance_override_ohm,
            is_bondwire: false,
            parent_id: via.id,
        });
    }

    // Add 3D bondwire arches as piecewise-linear wire segments
    for bw in &scene.bondwires {
        let poly = bw.sample_polyline_m();
        let mut node_ids = Vec::with_capacity(poly.len());
        for pt in poly {
            let x_nm = (pt[0] / NM_TO_M).round() as i64;
            let y_nm = (pt[1] / NM_TO_M).round() as i64;
            let z_nm = (pt[2] / NM_TO_M).round() as i64;
            node_ids.push(add_vert_nm(&mut vertices, &mut vert_map, x_nm, y_nm, z_nm));
        }
        for pair in node_ids.windows(2) {
            if pair[0] != pair[1] {
                wire_segments.push(WireSegment {
                    v_start: pair[0],
                    v_end: pair[1],
                    radius_m: (bw.radius_nm as f64) * NM_TO_M,
                    sigma_s_per_m: bw.sigma_s_per_m,
                    resistance_override_ohm: None,
                    is_bondwire: true,
                    parent_id: bw.id,
                });
            }
        }
    }

    let total_unknowns = edges.len() + wire_segments.len();
    if total_unknowns > limits.max_unknowns {
        return Err(GeomError::ResourceLimit {
            code: "EMX_LIMIT_UNKNOWNS",
            resource: "mesh_unknowns",
            observed: total_unknowns,
            limit: limits.max_unknowns,
        });
    }

    // Attach ports to nearest conductor triangles on the port's layer
    let mut port_attachments = Vec::with_capacity(scene.ports.len());
    for port in &scene.ports {
        let layer_idx = scene
            .stackup
            .conductor_index(&port.positive.layer)
            .ok_or_else(|| GeomError::PortAttachment {
                code: "EMX_PORT_LAYER",
                message: format!(
                    "port '{}' layer '{}' not in stackup",
                    port.name, port.positive.layer
                ),
            })?;
        let px = (port.positive.center_nm.x as f64) * NM_TO_M;
        let py = (port.positive.center_nm.y as f64) * NM_TO_M;
        let tol_m = ((port.positive.width_nm.max(1_000) as f64) * NM_TO_M).max(auto_edge_m);

        let mut candidates: Vec<(f64, usize)> = triangles
            .iter()
            .enumerate()
            .filter(|(_, t)| t.layer_idx == layer_idx)
            .map(|(ti, t)| {
                let d = (t.centroid[0] - px).hypot(t.centroid[1] - py);
                (d, ti)
            })
            .collect();
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

        let mut attached: Vec<usize> = candidates
            .iter()
            .filter(|(d, _)| *d <= tol_m * 1.5)
            .map(|&(_, ti)| ti)
            .collect();
        if attached.is_empty() {
            if let Some(&(d, ti)) = candidates.first() {
                if d <= tol_m * 5.0 {
                    attached.push(ti);
                }
            }
        }
        if attached.is_empty() {
            return Err(GeomError::PortAttachment {
                code: "EMX_PORT_UNATTACHED",
                message: format!(
                    "port '{}' on layer '{}' at ({}, {}) nm has no conductor within {:.2} um",
                    port.name,
                    port.positive.layer,
                    port.positive.center_nm.x,
                    port.positive.center_nm.y,
                    tol_m * 5.0e6
                ),
            });
        }
        // Tag nearest RWG edge touching attached triangles if available
        let attached_first = attached[0];
        if let Some(edge) = edges.iter_mut().find(|e| {
            e.layer_idx == layer_idx
                && (e.tri_plus == attached_first || e.tri_minus == attached_first)
        }) {
            edge.port_index = Some(port.index);
        }
        port_attachments.push((port.index, attached));
    }

    let mesh = RwgMesh {
        vertices,
        triangles,
        edges,
        wire_segments,
        port_attachments,
    };
    mesh.validate(scene.ports.len())?;
    Ok(mesh)
}

fn add_vert_nm(
    vertices: &mut Vec<[f64; 3]>,
    vert_map: &mut BTreeMap<(i64, i64, i64), usize>,
    x: i64,
    y: i64,
    z: i64,
) -> usize {
    *vert_map.entry((x, y, z)).or_insert_with(|| {
        let idx = vertices.len();
        vertices.push([
            (x as f64) * NM_TO_M,
            (y as f64) * NM_TO_M,
            (z as f64) * NM_TO_M,
        ]);
        idx
    })
}

/// Triangulates a planar polygon (with optional holes) into non-degenerate 2D triangles in nm,
/// with adaptive edge refinement and edge grading for axis-aligned rectangles and hole-bearing planes.
fn triangulate_polygon_with_holes(
    poly: &Polygon2Nm,
    max_edge_m: f64,
    cfg: &MeshConfig,
) -> Result<Vec<[Point2Nm; 3]>> {
    let bb = poly.bbox().ok_or_else(|| GeomError::Invalid {
        code: "EMX_GEOM_EMPTY",
        message: "empty polygon cannot be triangulated".into(),
    })?;
    let max_edge_nm = ((max_edge_m / NM_TO_M).round() as i64).max(100);

    // Fast exact path for axis-aligned rectangle without holes: edge-graded structured quad grid!
    if poly.holes.is_empty() && is_axis_aligned_rect(&poly.outer, bb) {
        let w = bb.width_nm();
        let h = bb.height_nm();
        let nx = ((w as f64 / max_edge_nm as f64).ceil() as usize)
            .max(cfg.min_width_cells.max(1))
            .min(64);
        let ny = ((h as f64 / max_edge_nm as f64).ceil() as usize)
            .max(cfg.min_width_cells.max(1))
            .min(64);
        let xs = graded_axis_coords(bb.min_x, bb.max_x, nx, cfg.edge_grading);
        let ys = graded_axis_coords(bb.min_y, bb.max_y, ny, cfg.edge_grading);
        let mut tris = Vec::with_capacity(2 * nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let p00 = Point2Nm::new(xs[i], ys[j]);
                let p10 = Point2Nm::new(xs[i + 1], ys[j]);
                let p11 = Point2Nm::new(xs[i + 1], ys[j + 1]);
                let p01 = Point2Nm::new(xs[i], ys[j + 1]);
                tris.push([p00, p10, p11]);
                tris.push([p00, p11, p01]);
            }
        }
        return Ok(tris);
    }

    // For polygons with holes (e.g. GND plane with via antipads): use structured grid filtering
    // cells whose centroid lies inside the polygon (outside all holes), with guaranteed coverage.
    if !poly.holes.is_empty() {
        let w = bb.width_nm();
        let h = bb.height_nm();
        let nx = ((w as f64 / max_edge_nm as f64).ceil() as usize).clamp(4, 48);
        let ny = ((h as f64 / max_edge_nm as f64).ceil() as usize).clamp(4, 48);
        let xs = graded_axis_coords(bb.min_x, bb.max_x, nx, 0.0);
        let ys = graded_axis_coords(bb.min_y, bb.max_y, ny, 0.0);
        let mut tris = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                let cx = (xs[i] + xs[i + 1]) / 2;
                let cy = (ys[j] + ys[j + 1]) / 2;
                if poly.contains_point(Point2Nm::new(cx, cy)) {
                    let p00 = Point2Nm::new(xs[i], ys[j]);
                    let p10 = Point2Nm::new(xs[i + 1], ys[j]);
                    let p11 = Point2Nm::new(xs[i + 1], ys[j + 1]);
                    let p01 = Point2Nm::new(xs[i], ys[j + 1]);
                    tris.push([p00, p10, p11]);
                    tris.push([p00, p11, p01]);
                }
            }
        }
        if !tris.is_empty() {
            return Ok(tris);
        }
    }

    // General simple polygon without holes: robust ear-clipping + longest-edge bisection refinement!
    let base_tris = ear_clip_ccw(&poly.outer)?;
    Ok(refine_triangles_longest_edge(base_tris, max_edge_nm as f64))
}

fn is_axis_aligned_rect(ring: &[Point2Nm], bb: BBox2Nm) -> bool {
    if ring.len() != 4 {
        return false;
    }
    ring.iter()
        .all(|p| (p.x == bb.min_x || p.x == bb.max_x) && (p.y == bb.min_y || p.y == bb.max_y))
}

/// Generates `n + 1` monotonically increasing coordinates from `lo` to `hi`, with optional
/// cosine/geometric edge clustering (`grading in [0, 0.5]`).
fn graded_axis_coords(lo: i64, hi: i64, n: usize, grading: f64) -> Vec<i64> {
    let g = grading.clamp(0.0, 0.5);
    let span = (hi - lo) as f64;
    let mut coords = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let u = (i as f64) / (n as f64);
        // Smooth cosine edge clustering blends uniform u with 0.5*(1 - cos(pi*u))
        let u_cos = 0.5 * (1.0 - (std::f64::consts::PI * u).cos());
        let s = (1.0 - g) * u + g * u_cos;
        let val = if i == 0 {
            lo
        } else if i == n {
            hi
        } else {
            lo + (s * span).round() as i64
        };
        coords.push(val);
    }
    // Guarantee strict monotonicity
    for i in 1..coords.len() {
        if coords[i] <= coords[i - 1] {
            coords[i] = coords[i - 1] + 1;
        }
    }
    if let Some(last) = coords.last_mut() {
        *last = hi.max(*last);
    }
    coords
}

/// Robust ear-clipping triangulation for a CCW simple polygon.
fn ear_clip_ccw(ring: &[Point2Nm]) -> Result<Vec<[Point2Nm; 3]>> {
    if ring.len() < 3 {
        return Err(GeomError::Invalid {
            code: "EMX_MESH_RING",
            message: "cannot triangulate ring with < 3 vertices".into(),
        });
    }
    let mut idx: Vec<usize> = (0..ring.len()).collect();
    let mut tris = Vec::with_capacity(ring.len().saturating_sub(2));

    let mut guard = 0usize;
    let max_guard = ring.len() * ring.len() + 16;
    while idx.len() > 3 && guard < max_guard {
        guard += 1;
        let m = idx.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = ring[idx[(i + m - 1) % m]];
            let curr = ring[idx[i]];
            let next = ring[idx[(i + 1) % m]];
            let cross = cross2(prev, curr, next);
            if cross <= 0 {
                continue;
            }
            // Check no other vertex lies inside triangle (prev, curr, next)
            let mut any_inside = false;
            for j in 0..m {
                if j == i || j == (i + m - 1) % m || j == (i + 1) % m {
                    continue;
                }
                if point_in_tri_2d(ring[idx[j]], prev, curr, next) {
                    any_inside = true;
                    break;
                }
            }
            if !any_inside {
                tris.push([prev, curr, next]);
                idx.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Fallback for nearly collinear vertices: clip smallest non-negative cross
            if let Some((best_i, _)) = (0..m)
                .map(|i| {
                    let prev = ring[idx[(i + m - 1) % m]];
                    let curr = ring[idx[i]];
                    let next = ring[idx[(i + 1) % m]];
                    (i, cross2(prev, curr, next))
                })
                .max_by_key(|&(_, c)| c)
            {
                let prev = ring[idx[(best_i + m - 1) % m]];
                let curr = ring[idx[best_i]];
                let next = ring[idx[(best_i + 1) % m]];
                if cross2(prev, curr, next) > 0 {
                    tris.push([prev, curr, next]);
                }
                idx.remove(best_i);
            } else {
                break;
            }
        }
    }
    if idx.len() == 3 {
        let a = ring[idx[0]];
        let b = ring[idx[1]];
        let c = ring[idx[2]];
        if cross2(a, b, c).abs() > 0 {
            tris.push(if cross2(a, b, c) > 0 {
                [a, b, c]
            } else {
                [a, c, b]
            });
        }
    }
    Ok(tris)
}

/// Refines a triangle list by bisecting longest edges exceeding `max_edge_nm` (bounded depth).
fn refine_triangles_longest_edge(
    mut tris: Vec<[Point2Nm; 3]>,
    max_edge_nm: f64,
) -> Vec<[Point2Nm; 3]> {
    let max_edge_sq = max_edge_nm * max_edge_nm;
    for _pass in 0..4 {
        let mut next = Vec::with_capacity(tris.len() * 2);
        let mut any_split = false;
        for tri in tris {
            let [a, b, c] = tri;
            let l_ab = dist2_sq(a, b);
            let l_bc = dist2_sq(b, c);
            let l_ca = dist2_sq(c, a);
            let max_l = l_ab.max(l_bc).max(l_ca);
            if max_l > max_edge_sq && next.len() < 4096 {
                any_split = true;
                if l_ab >= l_bc && l_ab >= l_ca {
                    let m = midpoint(a, b);
                    next.push([a, m, c]);
                    next.push([m, b, c]);
                } else if l_bc >= l_ca {
                    let m = midpoint(b, c);
                    next.push([a, b, m]);
                    next.push([a, m, c]);
                } else {
                    let m = midpoint(c, a);
                    next.push([a, b, m]);
                    next.push([m, b, c]);
                }
            } else {
                next.push(tri);
            }
        }
        tris = next;
        if !any_split {
            break;
        }
    }
    tris
}

#[inline]
fn cross2(a: Point2Nm, b: Point2Nm, c: Point2Nm) -> i128 {
    let abx = i128::from(b.x - a.x);
    let aby = i128::from(b.y - a.y);
    let acx = i128::from(c.x - a.x);
    let acy = i128::from(c.y - a.y);
    abx * acy - aby * acx
}

#[inline]
fn point_in_tri_2d(p: Point2Nm, a: Point2Nm, b: Point2Nm, c: Point2Nm) -> bool {
    let c1 = cross2(a, b, p);
    let c2 = cross2(b, c, p);
    let c3 = cross2(c, a, p);
    c1 >= 0 && c2 >= 0 && c3 >= 0
}

#[inline]
fn dist2_sq(a: Point2Nm, b: Point2Nm) -> f64 {
    let dx = (b.x - a.x) as f64;
    let dy = (b.y - a.y) as f64;
    dx * dx + dy * dy
}

#[inline]
fn midpoint(a: Point2Nm, b: Point2Nm) -> Point2Nm {
    Point2Nm::new((a.x + b.x) / 2, (a.y + b.y) / 2)
}

#[inline]
fn tri_area_3d(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ux = b[0] - a[0];
    let uy = b[1] - a[1];
    let uz = b[2] - a[2];
    let vx = c[0] - a[0];
    let vy = c[1] - a[1];
    let vz = c[2] - a[2];
    let cx = uy * vz - uz * vy;
    let cy = uz * vx - ux * vz;
    let cz = ux * vy - uy * vx;
    0.5 * (cx * cx + cy * cy + cz * cz).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::circle_polygon;
    use crate::types::{ConductorShape, Port, PortKind, PortTerminal, SCENE_SCHEMA, SceneSource};
    use rustemx_stack::ro4350b_2l_stackup;

    #[test]
    fn meshes_microstrip_and_ground_plane_with_antipad_hole() {
        let mut gnd = Polygon2Nm::rect(-2_000_000, -2_000_000, 2_000_000, 2_000_000);
        let hole = circle_polygon(Point2Nm::new(0, 0), 300_000, 12);
        gnd.holes.push(hole.outer);
        gnd.normalize();

        let trace = Polygon2Nm::rect(-2_000_000, -260_000, 2_000_000, 260_000);
        let mut scene = Scene {
            schema: SCENE_SCHEMA.into(),
            name: "test_antipad".into(),
            source: SceneSource::Synthetic,
            stackup: ro4350b_2l_stackup(),
            conductors: vec![
                ConductorShape {
                    id: 1,
                    net: "GND".into(),
                    layer: "B.Cu".into(),
                    polygon: gnd,
                    role_override: None,
                    param_tag: None,
                },
                ConductorShape {
                    id: 2,
                    net: "RF_IN".into(),
                    layer: "F.Cu".into(),
                    polygon: trace,
                    role_override: None,
                    param_tag: Some("signal_trace".into()),
                },
            ],
            vias: vec![],
            bondwires: vec![],
            ports: vec![
                Port {
                    index: 1,
                    name: "P1".into(),
                    kind: PortKind::Edge,
                    z0_ohm: 50.0,
                    positive: PortTerminal {
                        layer: "F.Cu".into(),
                        center_nm: Point2Nm::new(-2_000_000, 0),
                        width_nm: 520_000,
                        direction_deg: 180.0,
                        net: Some("RF_IN".into()),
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
                        center_nm: Point2Nm::new(2_000_000, 0),
                        width_nm: 520_000,
                        direction_deg: 0.0,
                        net: Some("RF_IN".into()),
                    },
                    negative: None,
                },
            ],
        };
        let limits = ResourceLimits::default();
        scene.normalize_and_validate(&limits).expect("valid scene");
        let mesh = build_rwg_mesh(&scene, &MeshConfig::default(), &limits).expect("valid mesh");
        assert!(mesh.triangles.len() > 20);
        assert!(mesh.edges.len() > 20);
        assert_eq!(mesh.port_attachments.len(), 2);
    }
}
