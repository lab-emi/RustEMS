// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Fundamental electromagnetic constants in SI units.

use std::f64::consts::PI;

/// Speed of light in vacuum (m/s, exact SI).
pub const C0: f64 = 299_792_458.0;

/// Permeability of free space (H/m).
pub const MU0: f64 = 4.0 * PI * 1.0e-7;

/// Permittivity of free space (F/m), satisfying `1 / sqrt(MU0 * EPS0) == C0`.
pub const EPS0: f64 = 1.0 / (MU0 * C0 * C0);

/// Intrinsic impedance of free space (Ohm), satisfying `ETA0 == sqrt(MU0 / EPS0)`.
pub const ETA0: f64 = MU0 * C0;

/// Two pi.
pub const TWO_PI: f64 = 2.0 * PI;

/// Conversion from integer nanometers to meters.
pub const NM_TO_M: f64 = 1.0e-9;

/// Conversion from integer nanometers to micrometers.
pub const NM_TO_UM: f64 = 1.0e-3;
