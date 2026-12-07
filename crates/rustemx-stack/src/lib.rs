// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Stratified dielectric and conductor stackup IR, causal broadband dispersion,
//! skin-effect impedance, copper surface roughness, embedded presets, and
//! closed-form analytical EM reference models.

pub mod analytical;
pub mod conductor;
pub mod constants;
pub mod dispersion;
pub mod error;
pub mod presets;
pub mod stackup;

pub use conductor::{
    RoughnessModel, SheetExcitation, d_surface_impedance_d_rq_um, skin_depth_m, surface_impedance,
};
pub use constants::{C0, EPS0, ETA0, MU0, NM_TO_M, NM_TO_UM, TWO_PI};
pub use dispersion::DielectricModel;
pub use error::{Result, StackError};
pub use presets::{
    fr4_4l_stackup, gf180mcud_stackup, ihp_sg13g2_stackup, preset_names, preset_stackup,
    ro4350b_2l_stackup, ro4350b_4l_stackup, sky130a_stackup,
};
pub use stackup::{
    BoundaryKind, ConductorLayer, ConductorRole, DielectricLayer, GdsLayerPair, STACKUP_SCHEMA,
    Stackup, StackupDomain, ViaLayer,
};
