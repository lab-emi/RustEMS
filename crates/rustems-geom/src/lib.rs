// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Unified layered-medium exact integer-nanometer geometry IR, bondwire arches,
//! ROI cropping, via-array clustering, conformal RWG meshing, and shape derivatives.

pub mod error;
pub mod mesh;
pub mod ops;
pub mod rwg_mesh;
pub mod types;

pub use error::{GeomError, Result};
pub use mesh::{
    MeshConfig, ParameterSensitivity, RwgEdge, RwgMesh, RwgTriangle, WireSegment, build_rwg_mesh,
};
pub use ops::{
    circle_polygon, clip_ring_to_bbox, cluster_via_arrays, crop_scene_to_roi, polyline_to_polygon,
    tessellate_arc_3pt,
};
pub use rwg_mesh::{
    BasisKind, ConformalEmMesh, ConformalPortFeed, MeshQualityReport, SurfaceBasis, SurfaceCell,
    SurfaceCellKind, UnionedRegion, WireAttachment, boolean_union_general,
    boolean_union_rectilinear, build_conformal_em_mesh, union_scene_conductors,
};
pub use types::{
    BBox2Nm, BondwireArch, ConductorShape, Point2Nm, Point3Nm, Polygon2Nm, Port, PortKind,
    PortTerminal, ResourceLimits, SCENE_SCHEMA, Scene, SceneSource, ViaBarrel, ring_contains_point,
    ring_contains_segment,
};
