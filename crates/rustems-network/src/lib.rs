// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Network parameter transforms (`S/Y/Z`), Touchstone v1.1/v2.0 I/O, multi-port cascading,
//! strict physical invariant verification, Gustavsen Vector Fitting + SPICE macromodel export,
//! and `rustlayout.overlay.v1` current-density heatmap generation.

pub mod cascade;
pub mod error;
pub mod invariants;
pub mod matrix;
pub mod overlay;
pub mod stitch;
pub mod touchstone;
pub mod transformer;
pub mod vector_fit;
pub use transformer::TransformerMetrics;

pub use cascade::{cascade_2port_chain, interconnect_nodal_y, redheffer_star_2port};
pub use error::{NetworkError, Result};
pub use invariants::{
    PASSIVITY_TOL, PhysicalInvariantReport, RECIPROCITY_TOL, verify_physical_invariants,
};
pub use matrix::{
    CMat, NetworkData, PassiveFreqPoint, PassiveMetrics, s_to_y, s_to_z, y_to_s, z_to_s,
};
pub use overlay::{
    EmLayoutOverlay, OverlayFrame, OverlayHeatmap, OverlayMarker, OverlayTile,
    RUSTLAYOUT_OVERLAY_SCHEMA,
};
pub use stitch::{
    STITCH_TOPOLOGY_SCHEMA, StitchBlockSpec, StitchExternalPort, StitchTermination, StitchTopology,
    renormalize_s, stitch_networks,
};
pub use touchstone::{
    TouchstoneFormat, format_touchstone, parse_touchstone_str, read_touchstone_file,
    write_touchstone_file,
};
pub use vector_fit::{
    HamiltonianPassivityReport, RationalModel, VectorFitConfig, check_hamiltonian_passivity,
    infer_dc, vector_fit_network, vector_fit_with_dc,
};
