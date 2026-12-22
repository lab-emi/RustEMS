// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Unified layered-medium exact integer-nanometer geometry IR (`rustems.scene.v1`).

use std::fs;
use std::path::Path;

use rustems_stack::{ConductorRole, NM_TO_M, Stackup};
use serde::{Deserialize, Serialize};

use crate::error::{GeomError, Result};

/// Schema identifier for canonical `RustEMS` geometry scenes.
pub const SCENE_SCHEMA: &str = "rustems.scene.v1";

/// Explicit resource caps enforced across frontends, meshing, and solvers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceLimits {
    /// Maximum solver unknowns (PEEC branches/nodes or RWG edges).
    pub max_unknowns: usize,
    /// Maximum frequency sweep points.
    pub max_freq_points: usize,
    /// Maximum allowed working-set memory in MiB.
    pub max_memory_mib: usize,
    /// Maximum wall-clock runtime budget in seconds.
    pub max_wall_secs: u64,
    /// Maximum input polygons.
    pub max_polygons: usize,
    /// Maximum total vertices across all polygons.
    pub max_vertices: usize,
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            max_unknowns: 100_000,
            max_freq_points: 10_000,
            max_memory_mib: 16_384,
            max_wall_secs: 600,
            max_polygons: 250_000,
            max_vertices: 5_000_000,
        }
    }
}

/// Exact 2D point in integer nanometers (`1 nm` resolution, covers ±9.2e9 m).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Point2Nm {
    pub x: i64,
    pub y: i64,
}

impl Point2Nm {
    #[must_use]
    pub const fn new(x: i64, y: i64) -> Self {
        Self { x, y }
    }

    #[must_use]
    pub fn to_meters(self) -> [f64; 2] {
        [(self.x as f64) * NM_TO_M, (self.y as f64) * NM_TO_M]
    }
}

/// Exact 3D point in integer nanometers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Point3Nm {
    pub x: i64,
    pub y: i64,
    pub z: i64,
}

impl Point3Nm {
    #[must_use]
    pub const fn new(x: i64, y: i64, z: i64) -> Self {
        Self { x, y, z }
    }

    #[must_use]
    pub fn to_meters(self) -> [f64; 3] {
        [
            (self.x as f64) * NM_TO_M,
            (self.y as f64) * NM_TO_M,
            (self.z as f64) * NM_TO_M,
        ]
    }
}

/// Exact 2D axis-aligned bounding box in integer nanometers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BBox2Nm {
    pub min_x: i64,
    pub min_y: i64,
    pub max_x: i64,
    pub max_y: i64,
}

impl BBox2Nm {
    #[must_use]
    pub const fn new(min_x: i64, min_y: i64, max_x: i64, max_y: i64) -> Self {
        Self {
            min_x,
            min_y,
            max_x,
            max_y,
        }
    }

    #[must_use]
    pub fn from_points(pts: &[Point2Nm]) -> Option<Self> {
        let first = *pts.first()?;
        let mut bb = Self::new(first.x, first.y, first.x, first.y);
        for &p in &pts[1..] {
            bb.min_x = bb.min_x.min(p.x);
            bb.min_y = bb.min_y.min(p.y);
            bb.max_x = bb.max_x.max(p.x);
            bb.max_y = bb.max_y.max(p.y);
        }
        Some(bb)
    }

    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            min_x: self.min_x.min(other.min_x),
            min_y: self.min_y.min(other.min_y),
            max_x: self.max_x.max(other.max_x),
            max_y: self.max_y.max(other.max_y),
        }
    }

    #[must_use]
    pub const fn expand(self, margin_nm: i64) -> Self {
        Self {
            min_x: self.min_x.saturating_sub(margin_nm),
            min_y: self.min_y.saturating_sub(margin_nm),
            max_x: self.max_x.saturating_add(margin_nm),
            max_y: self.max_y.saturating_add(margin_nm),
        }
    }

    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        self.min_x <= other.max_x
            && self.max_x >= other.min_x
            && self.min_y <= other.max_y
            && self.max_y >= other.min_y
    }

    #[must_use]
    pub const fn contains_point(self, p: Point2Nm) -> bool {
        p.x >= self.min_x && p.x <= self.max_x && p.y >= self.min_y && p.y <= self.max_y
    }

    #[must_use]
    pub const fn width_nm(self) -> i64 {
        self.max_x - self.min_x
    }

    #[must_use]
    pub const fn height_nm(self) -> i64 {
        self.max_y - self.min_y
    }
}

/// Planar simple polygon with optional interior cutouts/antipads (`holes`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Polygon2Nm {
    /// Outer boundary ring (CCW after normalization, no duplicate closing vertex).
    pub outer: Vec<Point2Nm>,
    /// Interior hole rings (CW after normalization, e.g. GND plane via antipads).
    #[serde(default)]
    pub holes: Vec<Vec<Point2Nm>>,
}

impl Polygon2Nm {
    /// Creates an axis-aligned rectangle polygon.
    #[must_use]
    pub fn rect(min_x: i64, min_y: i64, max_x: i64, max_y: i64) -> Self {
        Self {
            outer: vec![
                Point2Nm::new(min_x, min_y),
                Point2Nm::new(max_x, min_y),
                Point2Nm::new(max_x, max_y),
                Point2Nm::new(min_x, max_y),
            ],
            holes: Vec::new(),
        }
    }

    /// Computes exact twice-signed area of a ring in `i128` nm². Positive = CCW.
    #[must_use]
    pub fn ring_signed_area2(ring: &[Point2Nm]) -> i128 {
        if ring.len() < 3 {
            return 0;
        }
        let mut acc: i128 = 0;
        for i in 0..ring.len() {
            let a = ring[i];
            let b = ring[(i + 1) % ring.len()];
            acc += i128::from(a.x) * i128::from(b.y) - i128::from(b.x) * i128::from(a.y);
        }
        acc
    }

    /// Net unsigned area in nm² (outer minus holes).
    #[must_use]
    pub fn net_area_nm2(&self) -> f64 {
        let outer = Self::ring_signed_area2(&self.outer).abs() as f64 * 0.5;
        let holes: f64 = self
            .holes
            .iter()
            .map(|h| Self::ring_signed_area2(h).abs() as f64 * 0.5)
            .sum();
        (outer - holes).max(0.0)
    }

    /// Bounding box of outer boundary.
    #[must_use]
    pub fn bbox(&self) -> Option<BBox2Nm> {
        BBox2Nm::from_points(&self.outer)
    }

    /// Removes consecutive duplicate vertices, removes closing duplicate, and canonicalizes
    /// orientation (CCW outer, CW holes).
    pub fn normalize(&mut self) {
        clean_ring(&mut self.outer);
        if Self::ring_signed_area2(&self.outer) < 0 {
            self.outer.reverse();
        }
        for hole in &mut self.holes {
            clean_ring(hole);
            if Self::ring_signed_area2(hole) > 0 {
                hole.reverse();
            }
        }
        self.holes
            .retain(|h| h.len() >= 3 && Self::ring_signed_area2(h).abs() > 0);
    }

    /// Validates that the polygon has a non-degenerate positive area.
    pub fn validate(&self, label: &str) -> Result<()> {
        if self.outer.len() < 3 {
            return Err(GeomError::Invalid {
                code: "EMS_GEOM_TOO_FEW_VERTICES",
                message: format!("polygon '{label}' has fewer than 3 vertices"),
            });
        }
        if Self::ring_signed_area2(&self.outer).abs() == 0 {
            return Err(GeomError::Invalid {
                code: "EMS_GEOM_ZERO_AREA",
                message: format!("polygon '{label}' has zero area"),
            });
        }
        Ok(())
    }

    /// Exact point-in-polygon test (including hole exclusion).
    #[must_use]
    pub fn contains_point(&self, p: Point2Nm) -> bool {
        if !ring_contains_point(&self.outer, p) {
            return false;
        }
        for hole in &self.holes {
            if ring_contains_point(hole, p) {
                return false;
            }
        }
        true
    }

    /// Whether two polygons share an area or a stretch of boundary, so that current can pass
    /// between them. Touching in single points does not count.
    #[must_use]
    pub fn joins(&self, other: &Self) -> bool {
        // Doubled coordinates keep the midpoints of edges on the grid.
        let double = |polygon: &Self| {
            let ring = |r: &Vec<Point2Nm>| -> Vec<Point2Nm> {
                r.iter().map(|p| Point2Nm::new(2 * p.x, 2 * p.y)).collect()
            };
            Self {
                outer: ring(&polygon.outer),
                holes: polygon.holes.iter().map(ring).collect(),
            }
        };
        let edges = |polygon: &Self| -> Vec<(Point2Nm, Point2Nm)> {
            std::iter::once(&polygon.outer)
                .chain(&polygon.holes)
                .flat_map(|r| (0..r.len()).map(move |i| (r[i], r[(i + 1) % r.len()])))
                .collect()
        };
        let (a, b) = (double(self), double(other));
        let (edges_a, edges_b) = (edges(&a), edges(&b));
        let meet = edges_a.iter().any(|&(a0, a1)| {
            edges_b.iter().any(|&(b0, b1)| {
                let sides = [
                    turn(b0, b1, a0),
                    turn(b0, b1, a1),
                    turn(a0, a1, b0),
                    turn(a0, a1, b1),
                ];
                if sides == [0; 4] {
                    let along = |p: Point2Nm| (p.x, p.y);
                    let start = along(a0).min(along(a1)).max(along(b0).min(along(b1)));
                    let end = along(a0).max(along(a1)).min(along(b0).max(along(b1)));
                    return start < end;
                }
                sides[0] * sides[1] < 0 && sides[2] * sides[3] < 0
            })
        });
        let reaches_into = |edges: &[(Point2Nm, Point2Nm)],
                            polygon: &Self,
                            outline: &[(Point2Nm, Point2Nm)]| {
            edges
                .iter()
                .flat_map(|&(p, q)| [p, Point2Nm::new((p.x + q.x) / 2, (p.y + q.y) / 2)])
                .any(|p| {
                    polygon.contains_point(p) && !outline.iter().any(|&(u, v)| on_segment(p, u, v))
                })
        };
        meet || reaches_into(&edges_a, &b, &edges_b) || reaches_into(&edges_b, &a, &edges_a)
    }
}

/// Side of the line `a -> b` on which `c` lies: 1 left, -1 right, 0 on the line.
fn turn(a: Point2Nm, b: Point2Nm, c: Point2Nm) -> i32 {
    let cross = i128::from(b.x - a.x) * i128::from(c.y - a.y)
        - i128::from(b.y - a.y) * i128::from(c.x - a.x);
    cross.signum() as i32
}

fn on_segment(p: Point2Nm, a: Point2Nm, b: Point2Nm) -> bool {
    turn(a, b, p) == 0
        && p.x >= a.x.min(b.x)
        && p.x <= a.x.max(b.x)
        && p.y >= a.y.min(b.y)
        && p.y <= a.y.max(b.y)
}

/// Whether the straight line between two points stays inside a ring or on its boundary.
#[must_use]
pub fn ring_contains_segment(ring: &[Point2Nm], a: Point2Nm, b: Point2Nm) -> bool {
    let (dx, dy) = ((b.x - a.x) as f64, (b.y - a.y) as f64);
    let len2 = dx * dx + dy * dy;
    if len2 <= 0.0 {
        return ring_contains_point(ring, a);
    }
    // The line can only leave the ring where it meets an edge, so one point of each stretch
    // between two such places decides. `t` runs from 0 at `a` to 1 at `b`.
    let t = |x: f64, y: f64| ((x - a.x as f64) * dx + (y - a.y as f64) * dy) / len2;
    let mut stops = vec![0.0, 1.0];
    for i in 0..ring.len() {
        let (p, q) = (ring[i], ring[(i + 1) % ring.len()]);
        let off = |c: Point2Nm| (c.y - a.y) as f64 * dx - (c.x - a.x) as f64 * dy;
        let (off_p, off_q) = (off(p), off(q));
        let (px, py, qx, qy) = (p.x as f64, p.y as f64, q.x as f64, q.y as f64);
        if turn(a, b, p) != turn(a, b, q) {
            let r = off_p / (off_p - off_q);
            stops.push(t(px + r * (qx - px), py + r * (qy - py)));
        } else if turn(a, b, p) == 0 {
            stops.extend([t(px, py), t(qx, qy)]);
        }
    }
    stops.retain(|t| (0.0..=1.0).contains(t));
    stops.sort_by(f64::total_cmp);
    stops.windows(2).all(|w| {
        // Rounding to the grid could push the middle of a shorter stretch over the boundary.
        let mid = 0.5 * (w[0] + w[1]);
        (w[1] - w[0]) * len2.sqrt() < 2.0
            || ring_contains_point(
                ring,
                Point2Nm::new(
                    a.x + (mid * dx).round() as i64,
                    a.y + (mid * dy).round() as i64,
                ),
            )
    })
}

fn clean_ring(ring: &mut Vec<Point2Nm>) {
    ring.dedup();
    while ring.len() > 1 && ring.first() == ring.last() {
        ring.pop();
    }
}

/// Ray-casting + boundary point-in-ring test.
#[must_use]
pub fn ring_contains_point(ring: &[Point2Nm], p: Point2Nm) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let px = p.x as f64;
    let py = p.y as f64;
    let mut j = n - 1;
    for i in 0..n {
        let xi = ring[i].x as f64;
        let yi = ring[i].y as f64;
        let xj = ring[j].x as f64;
        let yj = ring[j].y as f64;
        // Boundary hit check
        if point_on_segment(px, py, xi, yi, xj, yj) {
            return true;
        }
        let crosses = (yi > py) != (yj > py);
        if crosses {
            let x_int = xj + (py - yj) * (xi - xj) / (yi - yj);
            if px < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn point_on_segment(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> bool {
    let min_x = ax.min(bx) - 1.0e-3;
    let max_x = ax.max(bx) + 1.0e-3;
    let min_y = ay.min(by) - 1.0e-3;
    let max_y = ay.max(by) + 1.0e-3;
    if px < min_x || px > max_x || py < min_y || py > max_y {
        return false;
    }
    let dx = bx - ax;
    let dy = by - ay;
    let len = dx.hypot(dy);
    if len <= 1.0e-9 {
        return (px - ax).hypot(py - ay) <= 1.0;
    }
    let cross = ((px - ax) * dy - (py - ay) * dx).abs();
    cross / len <= 1.0
}

/// A planar conductor polygon on a named stackup layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConductorShape {
    pub id: u32,
    pub net: String,
    pub layer: String,
    pub polygon: Polygon2Nm,
    /// Optional role override (e.g. marking a KiCad filled GND zone as `Plane`).
    #[serde(default)]
    pub role_override: Option<ConductorRole>,
    /// Optional semantic tag for parametric shape derivatives (e.g. `"signal_trace"`, `"spiral_arm"`).
    #[serde(default)]
    pub param_tag: Option<String>,
}

/// A vertical cylindrical/polygonal via barrel connecting two stackup conductor layers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViaBarrel {
    pub id: u32,
    pub net: String,
    pub center_nm: Point2Nm,
    /// Barrel outer radius in nanometers (`> 0`).
    pub radius_nm: i64,
    pub lower_layer: String,
    pub upper_layer: String,
    /// Optional explicit DC resistance override (e.g. clustered IC via array).
    #[serde(default)]
    pub resistance_override_ohm: Option<f64>,
}

/// A 3D bondwire arch connecting an IC pad to a PCB / package landing pad.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BondwireArch {
    pub id: u32,
    pub net: String,
    /// Start point (typically top of IC bond pad) in nm.
    pub start_nm: Point3Nm,
    /// End point (typically top of PCB / package landing pad) in nm.
    pub end_nm: Point3Nm,
    /// Peak loop height above `max(start.z, end.z)` in nm.
    pub loop_height_nm: i64,
    /// Wire radius in nm (e.g. `12_500` nm for 25 µm Au/Cu bondwire).
    pub radius_nm: i64,
    /// Wire conductivity in S/m (default Au `4.1e7` S/m or Cu `5.8e7` S/m).
    pub sigma_s_per_m: f64,
    /// Number of piecewise-linear 3D segments along JEDEC 4-point arch (default `8`).
    #[serde(default = "default_bondwire_segments")]
    pub segments: usize,
}

const fn default_bondwire_segments() -> usize {
    8
}

impl BondwireArch {
    /// Generates deterministic JEDEC-4-point smooth cubic Bezier polyline nodes in meters.
    #[must_use]
    pub fn sample_polyline_m(&self) -> Vec<[f64; 3]> {
        let segs = self.segments.max(3);
        let p0 = self.start_nm.to_meters();
        let p3 = self.end_nm.to_meters();
        let z_peak = p0[2].max(p3[2]) + (self.loop_height_nm as f64) * NM_TO_M;
        // JEDEC-like asymmetric arch: steep ball-bond lift at start, gentle wedge descent at end.
        let p1 = [
            p0[0] + 0.15 * (p3[0] - p0[0]),
            p0[1] + 0.15 * (p3[1] - p0[1]),
            z_peak + 0.15 * (self.loop_height_nm as f64) * NM_TO_M,
        ];
        let p2 = [
            p0[0] + 0.65 * (p3[0] - p0[0]),
            p0[1] + 0.65 * (p3[1] - p0[1]),
            z_peak,
        ];

        let mut pts = Vec::with_capacity(segs + 1);
        for i in 0..=segs {
            let t = (i as f64) / (segs as f64);
            let u = 1.0 - t;
            let b0 = u * u * u;
            let b1 = 3.0 * u * u * t;
            let b2 = 3.0 * u * t * t;
            let b3 = t * t * t;
            pts.push([
                b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
                b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
                b0 * p0[2] + b1 * p1[2] + b2 * p2[2] + b3 * p3[2],
            ]);
        }
        pts
    }

    /// Exact analytical derivative $\partial \mathbf{r}_i / \partial h_{\text{loop}}$ (dimensionless
    /// meters per meter of `loop_height`) for each sampled polyline node.
    #[must_use]
    pub fn d_polyline_d_loop_height(&self) -> Vec<[f64; 3]> {
        let segs = self.segments.max(3);
        let mut dpts = Vec::with_capacity(segs + 1);
        for i in 0..=segs {
            let t = (i as f64) / (segs as f64);
            let u = 1.0 - t;
            let b1 = 3.0 * u * u * t;
            let b2 = 3.0 * u * t * t;
            dpts.push([0.0, 0.0, 1.15 * b1 + b2]);
        }
        dpts
    }
}

/// Port excitation topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PortKind {
    /// Edge-fed microstrip / CPW / trace port against nearest ground reference.
    Edge,
    /// Internal delta-gap port between positive and negative terminals (e.g. series SMD pad or inductor).
    #[serde(alias = "lumped_gap")]
    DeltaGap,
    /// Coaxial / vertical port between signal pad and reference ground plane.
    CoaxialRef,
    /// Chip-on-Board bondwire launch port.
    CobBondwire,
    /// Balanced differential port paired with a partner terminal via `pair_port`.
    Differential,
    /// Co-calibrated internal port embedded inside a coupled multi-block passive EM layout.
    CoCalibratedInternal,
}

/// One physical terminal of an EM port.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortTerminal {
    pub layer: String,
    pub center_nm: Point2Nm,
    pub width_nm: i64,
    /// Outward propagation / feed normal direction in degrees (`0` = +X, `90` = +Y).
    #[serde(default)]
    pub direction_deg: f64,
    #[serde(default)]
    pub net: Option<String>,
}

/// A calibrated EM network port.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Port {
    /// 1-based Touchstone port index.
    pub index: usize,
    pub name: String,
    pub kind: PortKind,
    /// Port reference impedance in Ohms (typically `50.0`).
    #[serde(default = "default_z0")]
    pub z0_ohm: f64,
    pub positive: PortTerminal,
    /// Optional explicit negative/return terminal (if `None`, references global GND / stackup ground).
    #[serde(default)]
    pub negative: Option<PortTerminal>,
}

const fn default_z0() -> f64 {
    50.0
}

/// Origin frontend of a scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SceneSource {
    Synthetic,
    IcGds,
    KicadPcb,
}

/// Canonical unified layered-medium EM scene (`rustems.scene.v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scene {
    pub schema: String,
    pub name: String,
    pub source: SceneSource,
    pub stackup: Stackup,
    pub conductors: Vec<ConductorShape>,
    #[serde(default)]
    pub vias: Vec<ViaBarrel>,
    #[serde(default)]
    pub bondwires: Vec<BondwireArch>,
    pub ports: Vec<Port>,
}

impl Scene {
    /// Loads and validates a canonical `rustems.scene.v1` JSON file.
    pub fn load_json(path: impl AsRef<Path>, limits: &ResourceLimits) -> Result<Self> {
        let path_ref = path.as_ref();
        let text = fs::read_to_string(path_ref).map_err(|source| GeomError::Io {
            path: path_ref.display().to_string(),
            source,
        })?;
        let mut scene: Self = serde_json::from_str(&text)?;
        scene.normalize_and_validate(limits)?;
        Ok(scene)
    }

    /// Saves this scene as deterministic pretty JSON.
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<()> {
        let path_ref = path.as_ref();
        let text = serde_json::to_string_pretty(self)?;
        fs::write(path_ref, text).map_err(|source| GeomError::Io {
            path: path_ref.display().to_string(),
            source,
        })?;
        Ok(())
    }

    /// Normalizes polygon winding, checks resource limits, validates stackup references and ports.
    pub fn normalize_and_validate(&mut self, limits: &ResourceLimits) -> Result<()> {
        if self.schema != SCENE_SCHEMA {
            return Err(GeomError::Invalid {
                code: "EMS_SCENE_SCHEMA",
                message: format!("expected schema '{SCENE_SCHEMA}', got '{}'", self.schema),
            });
        }
        self.stackup.validate()?;
        if self.conductors.len() > limits.max_polygons {
            return Err(GeomError::ResourceLimit {
                code: "EMS_LIMIT_POLYGONS",
                resource: "polygons",
                observed: self.conductors.len(),
                limit: limits.max_polygons,
            });
        }
        let mut total_verts = 0usize;
        for shape in &mut self.conductors {
            shape.polygon.normalize();
            shape.polygon.validate(&format!("conductor#{}", shape.id))?;
            if self.stackup.conductor_by_name(&shape.layer).is_none() {
                return Err(GeomError::Invalid {
                    code: "EMS_UNKNOWN_LAYER",
                    message: format!(
                        "conductor shape {} references unknown stackup layer '{}'",
                        shape.id, shape.layer
                    ),
                });
            }
            total_verts +=
                shape.polygon.outer.len() + shape.polygon.holes.iter().map(Vec::len).sum::<usize>();
        }
        if total_verts > limits.max_vertices {
            return Err(GeomError::ResourceLimit {
                code: "EMS_LIMIT_VERTICES",
                resource: "vertices",
                observed: total_verts,
                limit: limits.max_vertices,
            });
        }
        for via in &self.vias {
            if via.radius_nm <= 0 {
                return Err(GeomError::Invalid {
                    code: "EMS_VIA_RADIUS",
                    message: format!("via {} has non-positive radius {}", via.id, via.radius_nm),
                });
            }
            if self.stackup.conductor_by_name(&via.lower_layer).is_none()
                || self.stackup.conductor_by_name(&via.upper_layer).is_none()
            {
                return Err(GeomError::Invalid {
                    code: "EMS_VIA_LAYER",
                    message: format!(
                        "via {} references unknown layer ('{}' -> '{}')",
                        via.id, via.lower_layer, via.upper_layer
                    ),
                });
            }
        }
        for bw in &self.bondwires {
            if bw.radius_nm <= 0 || bw.sigma_s_per_m <= 0.0 || !bw.sigma_s_per_m.is_finite() {
                return Err(GeomError::Invalid {
                    code: "EMS_BONDWIRE_PARAM",
                    message: format!("bondwire {} has invalid radius or conductivity", bw.id),
                });
            }
        }
        // Validate ports: unique 1..=N indices, valid stackup layers, positive z0.
        for (idx, port) in self.ports.iter().enumerate() {
            if port.index != idx + 1 {
                return Err(GeomError::PortAttachment {
                    code: "EMS_PORT_INDEX",
                    message: format!(
                        "port '{}' has index {}, expected sequential 1-based index {}",
                        port.name,
                        port.index,
                        idx + 1
                    ),
                });
            }
            if !port.z0_ohm.is_finite() || port.z0_ohm <= 0.0 {
                return Err(GeomError::PortAttachment {
                    code: "EMS_PORT_Z0",
                    message: format!("port '{}' has invalid z0={}", port.name, port.z0_ohm),
                });
            }
            if self
                .stackup
                .conductor_by_name(&port.positive.layer)
                .is_none()
            {
                return Err(GeomError::PortAttachment {
                    code: "EMS_PORT_LAYER",
                    message: format!(
                        "port '{}' positive terminal references unknown layer '{}'",
                        port.name, port.positive.layer
                    ),
                });
            }
            if let Some(neg) = &port.negative {
                if self.stackup.conductor_by_name(&neg.layer).is_none() {
                    return Err(GeomError::PortAttachment {
                        code: "EMS_PORT_LAYER",
                        message: format!(
                            "port '{}' negative terminal references unknown layer '{}'",
                            port.name, neg.layer
                        ),
                    });
                }
            }
        }
        // Deterministic ordering by (layer, id) for reproducibility.
        self.conductors.sort_by_key(|a| a.id);
        self.vias.sort_by_key(|a| a.id);
        self.bondwires.sort_by_key(|a| a.id);
        Ok(())
    }

    /// Computes global 2D bounding box across all conductors, vias, bondwires, and ports.
    #[must_use]
    pub fn bbox(&self) -> Option<BBox2Nm> {
        let mut bb: Option<BBox2Nm> = None;
        let mut extend = |b: BBox2Nm| {
            bb = Some(match bb {
                Some(cur) => cur.union(b),
                None => b,
            });
        };
        for c in &self.conductors {
            if let Some(b) = c.polygon.bbox() {
                extend(b);
            }
        }
        for v in &self.vias {
            extend(BBox2Nm::new(
                v.center_nm.x - v.radius_nm,
                v.center_nm.y - v.radius_nm,
                v.center_nm.x + v.radius_nm,
                v.center_nm.y + v.radius_nm,
            ));
        }
        for bw in &self.bondwires {
            extend(BBox2Nm::new(
                bw.start_nm.x.min(bw.end_nm.x),
                bw.start_nm.y.min(bw.end_nm.y),
                bw.start_nm.x.max(bw.end_nm.x),
                bw.start_nm.y.max(bw.end_nm.y),
            ));
        }
        for p in &self.ports {
            let half = p.positive.width_nm / 2;
            extend(BBox2Nm::new(
                p.positive.center_nm.x - half,
                p.positive.center_nm.y - half,
                p.positive.center_nm.x + half,
                p.positive.center_nm.y + half,
            ));
        }
        bb
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(points: &[(i64, i64)]) -> Vec<Point2Nm> {
        points.iter().map(|&(x, y)| Point2Nm::new(x, y)).collect()
    }

    fn polygon(points: &[(i64, i64)]) -> Polygon2Nm {
        Polygon2Nm {
            outer: ring(points),
            holes: Vec::new(),
        }
    }

    #[test]
    fn polygons_join_through_an_area_or_an_edge_but_not_a_point() {
        let square = Polygon2Nm::rect(0, 0, 10, 10);
        let mut frame = Polygon2Nm::rect(-30, -30, 40, 40);
        frame
            .holes
            .push(ring(&[(0, 0), (0, 10), (10, 10), (10, 0)]));
        let mut wide_frame = Polygon2Nm::rect(-30, -30, 40, 40);
        wide_frame
            .holes
            .push(ring(&[(-5, -5), (-5, 15), (15, 15), (15, -5)]));
        for (name, other, joined) in [
            ("itself", square.clone(), true),
            ("corner overlap", Polygon2Nm::rect(9, 9, 20, 20), true),
            ("crossing bar", Polygon2Nm::rect(4, -20, 6, 30), true),
            ("inside", Polygon2Nm::rect(3, 3, 5, 5), true),
            (
                "inscribed",
                polygon(&[(5, 0), (10, 5), (5, 10), (0, 5)]),
                true,
            ),
            ("one shared edge", Polygon2Nm::rect(10, 2, 20, 8), true),
            ("frame that fits", frame, true),
            ("one shared corner", Polygon2Nm::rect(10, 10, 20, 20), false),
            (
                "tip on an edge",
                polygon(&[(10, 5), (20, 0), (20, 9)]),
                false,
            ),
            ("beside", Polygon2Nm::rect(11, 0, 20, 10), false),
            ("frame with a gap", wide_frame, false),
        ] {
            assert_eq!(square.joins(&other), joined, "{name}");
            assert_eq!(other.joins(&square), joined, "{name}, reversed");
        }
    }

    #[test]
    fn a_line_leaves_a_ring_only_across_a_gap() {
        // Plate with a slit from the top and a notch whose tip points up.
        let plate = ring(&[
            (0, 0),
            (30, 0),
            (40, 20),
            (50, 0),
            (100, 0),
            (100, 100),
            (72, 100),
            (72, 40),
            (68, 40),
            (68, 100),
            (0, 100),
        ]);
        for (name, a, b, inside) in [
            ("across the slit", (10, 60), (90, 60), false),
            ("below the slit", (10, 30), (90, 30), true),
            ("along the end of the slit", (10, 40), (90, 40), true),
            ("across the notch", (10, 10), (60, 10), false),
            ("over the tip of the notch", (10, 20), (60, 20), true),
            ("along an edge", (0, 100), (68, 100), true),
            ("along the top", (0, 100), (100, 100), false),
            ("a single point", (5, 5), (5, 5), true),
        ] {
            let (a, b) = (Point2Nm::new(a.0, a.1), Point2Nm::new(b.0, b.1));
            assert_eq!(ring_contains_segment(&plate, a, b), inside, "{name}");
            assert_eq!(ring_contains_segment(&plate, b, a), inside, "{name}, back");
        }
    }
}
