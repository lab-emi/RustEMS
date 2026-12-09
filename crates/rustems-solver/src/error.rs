// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Error types for `rustems-solver`.

use thiserror::Error;

/// Errors raised during EM solve, DCIM construction, pFFT/H-Matrix iteration, or adjoint evaluation.
#[derive(Debug, Error)]
pub enum SolverError {
    /// Coded solver error.
    #[error("{code}: {message}")]
    Coded { code: &'static str, message: String },

    /// Geometry or meshing error.
    #[error(transparent)]
    Geom(#[from] rustems_geom::GeomError),

    /// Network/invariant error.
    #[error(transparent)]
    Network(#[from] rustems_network::NetworkError),

    /// Stackup error.
    #[error(transparent)]
    Stack(#[from] rustems_stack::StackError),

    /// Compute / GPU backend error.
    #[error("EMS_COMPUTE_ERROR: {0}")]
    Compute(#[from] rusteda_compute::ComputeError),
}

impl SolverError {
    /// Stable diagnostic code (`EMS_*`).
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::Coded { code, .. } => code,
            Self::Geom(g) => match g {
                rustems_geom::GeomError::Invalid { code, .. }
                | rustems_geom::GeomError::ResourceLimit { code, .. }
                | rustems_geom::GeomError::PortAttachment { code, .. } => code,
                _ => "EMS_GEOM_ERROR",
            },
            Self::Network(_) => "EMS_NET_ERROR",
            Self::Stack(_) => "EMS_STACK_ERROR",
            Self::Compute(_) => "EMS_COMPUTE_ERROR",
        }
    }
}

/// Convenience result alias for `rustems-solver`.
pub type Result<T> = std::result::Result<T, SolverError>;
